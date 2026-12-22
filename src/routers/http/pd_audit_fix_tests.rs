//! Audit fixes S11 (2026-12-07): regression tests against fake Mooncake
//! engines and the real router (the `dafterp_tests` harness, static pools).
//!
//! * S11-F3: `VLLM_ROUTER_DECODE_FAILURE_COOLDOWN_SECS` > 0 keeps a D engine
//!   whose leg failed on its connection out of the deferred D choice for that
//!   long (default 0 = off), so an unreachable D does not attract the legs.
//! * S11-F4: the deferred admission's provisional D pick does not advance the
//!   kv_aware tie cursor, so the committed D rotates over every tied rank.
//! * S11-F5: a failed request's log line names the D actually used, not the
//!   provisional admission pick.
//! * Static pools pass a D leg's 409 through with its body, once: verl's
//!   aborted answer carrying the tokens generated so far
//!   (`verl_pd_generated_tokens`) reaches its client, nothing is re-run.

use super::dafterp_tests::{
    build_router, build_router_env, fake_engine, send, set_decode_healthy, while_prefill_runs,
    FakeEngine,
};
use super::pleg_retry_tests::{raw_engine, OnPost};
use super::*;
use crate::policies::ConsistentHashPolicy;
use axum::{extract::State, routing::post};
use std::sync::atomic::{AtomicUsize, Ordering};

/// These tests set process environment and a thread-scoped log subscriber:
/// each holds this lock so they never overlap one another (each test restores
/// what it set).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct EnvGuard(&'static str);

impl EnvGuard {
    fn set(name: &'static str, value: &str) -> Self {
        std::env::set_var(name, value);
        Self(name)
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        std::env::remove_var(self.0);
    }
}

async fn kv_router(prefill: &[&Arc<FakeEngine>], decode: &[&Arc<FakeEngine>]) -> Arc<VllmPDRouter> {
    build_router(
        prefill,
        decode,
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
    )
    .await
    .unwrap()
}

/// A D engine that answers /health but closes every leg's connection without
/// a response (an unreachable D, as the router sees it).
async fn dead_decode(name: &str) -> Arc<FakeEngine> {
    let (url, _) = raw_engine(OnPost::DropFirst(usize::MAX)).await;
    Arc::new(FakeEngine {
        name: name.to_string(),
        url,
        ..Default::default()
    })
}

fn d_ranks(engine: &Arc<FakeEngine>) -> HashSet<Option<usize>> {
    engine
        .legs
        .lock()
        .iter()
        .filter(|leg| leg.role == "D")
        .map(|leg| leg.dp_rank)
        .collect()
}

// ---------------------------------------------------------------- S11-F4

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn s11_f4_deferred_decode_rotation_reaches_every_tied_rank() {
    let _serial = serial();
    let (a, b, c) = (
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
    );
    let router = kv_router(&[&a], &[&b, &c]).await;
    // Sequential requests: every D choice is a tie over the 8 idle D ranks.
    for turn in 0..16 {
        let (status, body) =
            send(&router, &format!("turn {turn}"), Some(&format!("s{turn}"))).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let used = d_ranks(&b).len() + d_ranks(&c).len();
    assert_eq!(
        used,
        8,
        "16 tied D choices must rotate over all 8 D ranks (B {:?}, C {:?})",
        d_ranks(&b),
        d_ranks(&c)
    );
}

// ---------------------------------------------------------------- S11-F5

#[derive(Clone, Default)]
struct Captured(Arc<parking_lot::Mutex<Vec<u8>>>);

impl std::io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Captured {
    type Writer = Captured;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

#[tokio::test]
async fn s11_f5_failed_request_log_names_the_decode_actually_used() {
    let _serial = serial();
    let captured = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(captured.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    // Other test threads (no subscriber) may have cached "never" for the
    // router's callsites: recompute with this thread's subscriber registered.
    tracing::callsite::rebuild_interest_cache();
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let z_engine = dead_decode("Z").await;
    let z = z_engine.url.clone();
    let router = kv_router(&[&a], &[&b, &z_engine]).await;
    // Hold A's P leg; while it runs B goes down, so the D chosen after P is
    // the unreachable Z (whichever D the admission picked provisionally).
    let (status, _) = while_prefill_runs(&router, &a, Some("s"), || {
        set_decode_healthy(&router, &b, false)
    })
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let log = String::from_utf8_lossy(&captured.0.lock()).into_owned();
    let line = log
        .lines()
        .find(|l| l.contains("Transparent proxy request failed"))
        .unwrap_or_else(|| panic!("no failure line in {log}"));
    assert!(
        line.contains(&format!("decode={z}")),
        "the failure line must name the D actually used ({z}): {line}"
    );
}

// ---------------------------------------------------------------- S11-F3

async fn dead_decode_failures(router: &VllmPDRouter, n: usize) -> usize {
    let mut failed = 0;
    for turn in 0..n {
        let (status, _) = send(router, &format!("turn {turn}"), Some(&format!("s{turn}"))).await;
        if status != StatusCode::OK {
            failed += 1;
        }
    }
    failed
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn s11_f3_failure_cooldown_steers_legs_off_an_unreachable_decode() {
    let _serial = serial();
    // Off (default): today's behaviour, the dead D keeps getting tied legs.
    std::env::remove_var("VLLM_ROUTER_DECODE_FAILURE_COOLDOWN_SECS");
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let off = kv_router(&[&a], &[&b, &dead_decode("Z1").await]).await;
    let failed_off = dead_decode_failures(&off, 8).await;
    assert!(
        failed_off >= 2,
        "off: the dead D still takes legs ({failed_off} of 8 failed)"
    );
    // On: after its first connection failure the dead D is skipped.
    let _env = EnvGuard::set("VLLM_ROUTER_DECODE_FAILURE_COOLDOWN_SECS", "60");
    let (c, d) = (fake_engine("C").await, fake_engine("D").await);
    let on = kv_router(&[&c], &[&d, &dead_decode("Z2").await]).await;
    let failed_on = dead_decode_failures(&on, 8).await;
    assert!(
        failed_on <= 1,
        "on: at most the first leg may hit the dead D ({failed_on} of 8 failed)"
    );
    assert!(on.pd_router.pd_load.snapshot().is_empty());
}

// ------------------------------------------- D-leg 409 pass-through

#[derive(Default)]
struct TokenD {
    legs: AtomicUsize,
    /// Answer this many D legs with a 409 that carries generated tokens.
    partial_409: AtomicUsize,
}

async fn token_d_leg(
    State(d): State<Arc<TokenD>>,
    axum::Json(_body): axum::Json<Value>,
) -> Response {
    d.legs.fetch_add(1, Ordering::SeqCst);
    if d.partial_409
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
    {
        return (
            StatusCode::CONFLICT,
            axum::Json(json!({"verl_pd_aborted": "cGFydGlhbA==", "verl_pd_generated_tokens": 3})),
        )
            .into_response();
    }
    axum::Json(json!({"choices": [{"text": "full", "index": 0}]})).into_response()
}

/// A D engine (its bootstrap from a stock fake engine) whose legs answer per
/// `TokenD`.
async fn token_decode(name: &str) -> (Arc<FakeEngine>, Arc<TokenD>) {
    let base = fake_engine(name).await;
    let state = Arc::new(TokenD::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new()
        .route("/health", axum::routing::get(|| async { "ok" }))
        .route("/v1/completions", post(token_d_leg))
        .with_state(state.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let engine = Arc::new(FakeEngine {
        name: name.to_string(),
        url,
        boot_port: base.boot_port,
        ..Default::default()
    });
    (engine, state)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decode_409_with_tokens_is_returned_with_its_body_once() {
    let a = fake_engine("A").await;
    let (b, bd) = token_decode("B").await;
    let router = kv_router(&[&a], &[&b]).await;
    bd.partial_409.store(1, Ordering::SeqCst);
    let (status, body) = send(&router, "r1", Some("s1")).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(body.contains("verl_pd_generated_tokens"), "{body}");
    assert_eq!(bd.legs.load(Ordering::SeqCst), 1, "no re-run of a D 409");
    // The next request is served normally.
    let (status, body) = send(&router, "r2", Some("s1")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

// ------------------------------- the layout-C / 18n wrapper's environment

/// `VLLM_ROUTER_*` of the static-PD wrapper
/// (pd-fixed-minimal-20261221/static/vllm-router-jwmc23-dfresh-3n.sh, value
/// for value; it unsets PREFIX_TTL_SECS and FAILURE_THRESHOLD) plus the
/// admin key verl sets.
const WRAPPER_ENV: [(&str, &str); 13] = [
    ("VLLM_ROUTER_MOONCAKE_DECODE_AFTER_PREFILL", "1"),
    ("VLLM_ROUTER_DECODE_PREFIX_AWARE", "1"),
    ("VLLM_ROUTER_DECODE_PREFIX_BLOCK_SIZE", "64"),
    ("VLLM_ROUTER_DECODE_OVERLAP_SCORE_CREDIT", "1.0"),
    ("VLLM_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT", "0.0"),
    ("VLLM_ROUTER_DECODE_PREFIX_CAPACITY_TOKENS", "4941595"),
    ("VLLM_ROUTER_DECODE_LONG_MODE", "off"),
    ("VLLM_ROUTER_DECODE_LONG_CTX_TOKENS", "120000"),
    ("VLLM_ROUTER_DECODE_LONG_ENGINES", "3"),
    ("VLLM_ROUTER_DECODE_LONG_FRAC", "0.3"),
    ("VLLM_ROUTER_PD_409_WITH_TOKENS", "return"),
    ("VLLM_ROUTER_DECODE_FAILURE_COOLDOWN_SECS", "30"),
    ("VLLM_ROUTER_ADMIN_API_KEY", "t3st-admin"),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layout_c_wrapper_env_starts_this_build_with_the_same_settings() {
    let _serial = serial();
    let _env: Vec<EnvGuard> = WRAPPER_ENV
        .iter()
        .map(|(name, value)| EnvGuard::set(name, value))
        .collect();
    for name in [
        "VLLM_ROUTER_DECODE_PREFIX_TTL_SECS",
        "VLLM_ROUTER_DECODE_FAILURE_THRESHOLD",
    ] {
        std::env::remove_var(name);
    }
    let (a, c) = (fake_engine("A").await, fake_engine("C").await);
    let (b, bd) = token_decode("B").await;
    // VllmPDRouter::new reads the process environment (D after P, breaker,
    // 409 policy); the harness rebuilds the prefix table and tuning from the
    // same values.
    let router = build_router_env(
        &[&a],
        &[&b, &c],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        &WRAPPER_ENV,
    )
    .await
    .expect("the wrapper environment starts this build");
    let breaker = router.decode_breaker.as_ref().expect("S11-F3 on");
    assert_eq!(
        (breaker.cool_down, breaker.threshold),
        (std::time::Duration::from_secs(30), 1)
    );
    let table = router.decode_prefix.clone().expect("prefix-aware D on");
    assert_eq!(table.config().block_size, 64);
    assert_eq!(table.config().capacity_blocks, Some(4941595 / 64));
    let params = router.pd_params(Some("t3st-admin"));
    assert_eq!(params.status(), StatusCode::OK);
    let body = axum::body::to_bytes(params.into_body(), usize::MAX)
        .await
        .unwrap();
    let got: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        got["params"],
        json!({"prefix_aware": true, "overlap_score_credit": 1.0, "long_mode": "off",
               "long_ctx_tokens": 120000, "long_engines": 3, "long_frac": 0.3,
               // KVBAL (this branch): the KV balance keys at their defaults -- off, the wrapper sets none
               "kv_balance": false, "kv_balance_alpha": 0.5, "kv_balance_engine_beta": 0.5,
               "kv_balance_output_tokens": 0, "kv_balance_capacity_tokens": null,
               "kv_balance_rank_ref": "max"})
    );
    // D after P serves; a D 409 with tokens reaches the client once.
    for turn in 0..4 {
        let (status, body) = send(&router, &format!("t{turn}"), Some("s")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let before = bd.legs.load(Ordering::SeqCst);
    bd.partial_409.store(1, Ordering::SeqCst);
    let mut conflict = false;
    for turn in 0..8 {
        let (status, body) = send(&router, &format!("r{turn}"), Some("s2")).await;
        if status == StatusCode::CONFLICT {
            assert!(body.contains("verl_pd_generated_tokens"), "{body}");
            conflict = true;
            break;
        }
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    assert!(
        conflict,
        "no D leg reached B ({} legs)",
        bd.legs.load(Ordering::SeqCst) - before
    );
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

// ---------------------------------------------------------------- PADMIT

/// One `token_ids` request of `n` tokens in session `session`, end to end.
async fn send_tokens(router: &VllmPDRouter, n: usize, session: &str) -> StatusCode {
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", session.parse().unwrap());
    router
        .route_transparent(
            Some(&headers),
            "/v1/completions",
            &Method::POST,
            json!({"model": "m", "token_ids": vec![1; n], "max_tokens": 2}),
        )
        .await
        .status()
}

/// [PADMIT] Static Mooncake pools, sticky_least_loaded P, kv_aware D after P:
/// with `VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS=1000`, while the session's
/// 900-token P leg is still running a 200-token leg of the same session goes
/// to another P rank; the next leg returns to the pinned rank; every pending
/// token is released when the requests finish. Unset: the pinned rank always.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn padmit_overflows_a_leg_while_the_pinned_prefill_runs() {
    let _serial = serial();
    for cap in [None, Some("1000")] {
        let _env = cap.map(|cap| EnvGuard::set("VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS", cap));
        let (a, b) = (fake_engine("A").await, fake_engine("B").await);
        let router = build_router(
            &[&a],
            &[&b],
            Arc::new(crate::policies::StickyLeastLoadedPolicy::new()),
            Arc::new(crate::policies::KvAwarePolicy::default()),
            true,
        )
        .await
        .unwrap();
        *a.hold_role.lock() = "P";
        a.hold.store(1, Ordering::SeqCst);
        let entered = a.entered.notified();
        let first = tokio::spawn({
            let router = router.clone();
            async move { send_tokens(&router, 900, "s").await }
        });
        entered.await;
        assert_eq!(send_tokens(&router, 200, "s").await, StatusCode::OK);
        a.release.notify_one();
        assert_eq!(first.await.unwrap(), StatusCode::OK);
        assert_eq!(send_tokens(&router, 200, "s").await, StatusCode::OK);
        let ranks: Vec<Option<usize>> = a
            .legs
            .lock()
            .iter()
            .filter(|leg| leg.role == "P")
            .map(|leg| leg.dp_rank)
            .collect();
        assert_eq!(ranks.len(), 3);
        let pinned = ranks[0];
        assert_eq!(ranks[2], pinned, "the session pin was not rewritten");
        if cap.is_some() {
            assert_ne!(
                ranks[1], pinned,
                "900 + 200 > 1000: the second leg overflows"
            );
        } else {
            assert_eq!(ranks[1], pinned, "off: the pinned rank");
        }
        assert!(router.pd_router.pd_load.snapshot().is_empty());
    }
}

// ---------------------------------------------------------------- SGLBAL

fn p_legs(engine: &Arc<FakeEngine>) -> usize {
    engine
        .legs
        .lock()
        .iter()
        .filter(|leg| leg.role == "P")
        .count()
}

/// [SGLBAL] Static Mooncake pools of two P engines (DP4 each), sticky_least_loaded
/// P, kv_aware D after P, `VLLM_ROUTER_PREFILL_AFFINITY_MODE=prefer` with
/// `VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS=1500`: while the session's
/// 2000-token leg (1900 uncached past its 100-token first leg) runs on its
/// engine, that engine is rejected (1900 >= 1500), so the next leg goes to the
/// other engine and the session is rebound there: the leg after it stays on
/// the new engine (sglang `session_rebound`). Off: every leg on the pinned P.
/// Every pending token is released at the end. The switches come through the
/// harness's tuning environment, never the process environment.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sglbal_rejected_owner_moves_and_rebinds_the_session() {
    let _serial = serial();
    for on in [false, true] {
        let env: &[(&str, &str)] = if on {
            &[
                ("VLLM_ROUTER_PREFILL_AFFINITY_MODE", "prefer"),
                ("VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS", "1500"),
            ]
        } else {
            &[]
        };
        let (a1, a2, b) = (
            fake_engine("A1").await,
            fake_engine("A2").await,
            fake_engine("B").await,
        );
        let router = build_router_env(
            &[&a1, &a2],
            &[&b],
            Arc::new(crate::policies::StickyLeastLoadedPolicy::new()),
            Arc::new(crate::policies::KvAwarePolicy::default()),
            true,
            env,
        )
        .await
        .unwrap();
        assert_eq!(router.prefill_affinity.is_some(), on);
        assert_eq!(send_tokens(&router, 100, "s").await, StatusCode::OK);
        let (owner, other) = if p_legs(&a1) == 1 {
            (&a1, &a2)
        } else {
            (&a2, &a1)
        };
        *owner.hold_role.lock() = "P";
        owner.hold.store(1, Ordering::SeqCst);
        let entered = owner.entered.notified();
        let held = tokio::spawn({
            let router = router.clone();
            async move { send_tokens(&router, 2000, "s").await }
        });
        entered.await;
        assert_eq!(send_tokens(&router, 2100, "s").await, StatusCode::OK);
        owner.release.notify_one();
        assert_eq!(held.await.unwrap(), StatusCode::OK);
        assert_eq!(send_tokens(&router, 2200, "s").await, StatusCode::OK);
        if on {
            assert_eq!(
                (p_legs(owner), p_legs(other)),
                (2, 2),
                "legs 3 and 4 on the new engine"
            );
        } else {
            assert_eq!((p_legs(owner), p_legs(other)), (4, 0), "off: the pinned P");
        }
        assert!(router.pd_router.pd_load.snapshot().is_empty());
    }
}

/// [SGLBAL] A malformed switch, or the affinity on a P policy without a
/// session table, refuses to build the router.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sglbal_bad_switch_or_policy_refuses_the_router() {
    let _serial = serial();
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let error = build_router_env(
        &[&a],
        &[&b],
        Arc::new(crate::policies::StickyLeastLoadedPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        &[
            ("VLLM_ROUTER_PREFILL_AFFINITY_MODE", "balanced"),
            ("VLLM_ROUTER_PREFILL_AFFINITY_LOAD_GAP", "1k"),
        ],
    )
    .await
    .err()
    .unwrap();
    assert!(
        error.contains("VLLM_ROUTER_PREFILL_AFFINITY_LOAD_GAP"),
        "{error}"
    );
    let error = build_router_env(
        &[&a],
        &[&b],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        &[("VLLM_ROUTER_PREFILL_AFFINITY_MODE", "prefer")],
    )
    .await
    .err()
    .unwrap();
    assert!(error.contains("sticky_least_loaded"), "{error}");
}
