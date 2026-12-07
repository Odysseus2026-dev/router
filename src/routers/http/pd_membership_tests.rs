//! Runtime P/D membership (jwmc2) against fake Mooncake engines: one HTTP
//! server and one bootstrap server per engine, DP 4, the real router.

use super::*;
use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
use crate::policies::{ConsistentHashPolicy, StickyLeastLoadedPolicy};
use axum::{
    extract::State,
    routing::{get, post},
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const DP: usize = 4;

#[derive(Debug, Clone)]
pub(super) struct Leg {
    pub(super) role: &'static str,
    pub(super) revision: Option<u64>,
    pub(super) remote_engine_id: Option<String>,
    /// [jwmc2.2] The leg's X-Request-Id.
    pub(super) request_id: Option<String>,
    /// [jwmc2.2] The leg's X-data-parallel-rank.
    pub(super) dp_rank: Option<usize>,
}

#[derive(Default)]
pub(super) struct FakeEngine {
    pub(super) name: String,
    pub(super) url: String,
    pub(super) boot_port: u16,
    pub(super) legs: parking_lot::Mutex<Vec<Leg>>,
    /// Answer this many D legs with 409.
    pub(super) reject_decode: AtomicUsize,
    /// Hold this many legs of `hold_role` until `release`.
    pub(super) hold: AtomicUsize,
    pub(super) hold_role: parking_lot::Mutex<&'static str>,
    pub(super) entered: tokio::sync::Notify,
    pub(super) release: tokio::sync::Notify,
    pub(super) boot_ready: AtomicBool,
    pub(super) boot_queries: AtomicUsize,
}

async fn engine_leg(
    State(e): State<Arc<FakeEngine>>,
    headers: HeaderMap,
    axum::Json(body): axum::Json<Value>,
) -> Response {
    let kv = &body["kv_transfer_params"];
    let role = if kv["do_remote_decode"] == true {
        "P"
    } else {
        "D"
    };
    let revision = headers
        .get(PD_MEMBERSHIP_REVISION_HEADER)
        .map(|v| v.to_str().unwrap().parse::<u64>().unwrap());
    e.legs.lock().push(Leg {
        role,
        revision,
        remote_engine_id: kv["remote_engine_id"].as_str().map(str::to_string),
        request_id: headers
            .get("x-request-id")
            .map(|v| v.to_str().unwrap().to_string()),
        dp_rank: headers
            .get("x-data-parallel-rank")
            .map(|v| v.to_str().unwrap().parse().unwrap()),
    });
    let held = *e.hold_role.lock() == role
        && e.hold
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok();
    if held {
        e.entered.notify_one();
        e.release.notified().await;
    }
    let reject = role == "D"
        && e.reject_decode
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok();
    if reject {
        return (StatusCode::CONFLICT, "not a decode").into_response();
    }
    if role == "P" {
        axum::Json(json!({"kv_transfer_params": {}})).into_response()
    } else {
        axum::Json(json!({"choices": [{"text": e.name, "index": 0}]})).into_response()
    }
}

async fn boot_query(State(e): State<Arc<FakeEngine>>) -> Response {
    e.boot_queries.fetch_add(1, Ordering::SeqCst);
    if !e.boot_ready.load(Ordering::SeqCst) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let ranks: serde_json::Map<String, Value> = (0..DP)
        .map(|r| {
            (
                r.to_string(),
                json!({"engine_id": format!("eid-{}-{r}", e.name)}),
            )
        })
        .collect();
    axum::Json(Value::Object(ranks)).into_response()
}

pub(super) async fn fake_engine(name: &str, boot_ready: bool) -> Arc<FakeEngine> {
    let engine_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let boot_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let engine = Arc::new(FakeEngine {
        name: name.to_string(),
        url: format!("http://{}", engine_listener.local_addr().unwrap()),
        boot_port: boot_listener.local_addr().unwrap().port(),
        boot_ready: AtomicBool::new(boot_ready),
        ..Default::default()
    });
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/completions", post(engine_leg))
        .with_state(engine.clone());
    tokio::spawn(async move { axum::serve(engine_listener, app).await.unwrap() });
    let boot = axum::Router::new()
        .route("/query", get(boot_query))
        .with_state(engine.clone());
    tokio::spawn(async move { axum::serve(boot_listener, boot).await.unwrap() });
    engine
}

/// The router as `VLLM_ROUTER_PD_MEMBERSHIP=1` builds it (without touching the
/// process environment): `standby` engines are in neither pool but their
/// bootstrap is queried at startup. `membership: false` = today's router.
pub(super) async fn router(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    standby: &[&Arc<FakeEngine>],
    prefill_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    membership: bool,
    concurrent: bool,
) -> Arc<VllmPDRouter> {
    build_router(
        prefill,
        decode,
        standby,
        prefill_policy,
        Arc::new(ConsistentHashPolicy::new()),
        membership,
        concurrent,
        true,
    )
    .await
    .unwrap()
}

/// [jwmc2.2] `router` with the decode policy and the D-after-P switch
/// (`VLLM_ROUTER_MOONCAKE_DECODE_AFTER_PREFILL`) explicit; a membership
/// startup refusal comes back as the error.
#[allow(clippy::too_many_arguments)]
pub(super) async fn build_router(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    standby: &[&Arc<FakeEngine>],
    prefill_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    decode_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    membership: bool,
    concurrent: bool,
    decode_after_prefill: bool,
) -> Result<Arc<VllmPDRouter>, String> {
    build_router_env(
        prefill,
        decode,
        standby,
        prefill_policy,
        decode_policy,
        membership,
        concurrent,
        decode_after_prefill,
        &[],
    )
    .await
}

/// [jwmc2.3] `build_router` with the PD tuning environment
/// (`VLLM_ROUTER_DECODE_LONG_*`, `VLLM_ROUTER_ADMIN_API_KEY`) given.
#[allow(clippy::too_many_arguments)]
pub(super) async fn build_router_env(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    standby: &[&Arc<FakeEngine>],
    prefill_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    decode_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    membership: bool,
    concurrent: bool,
    decode_after_prefill: bool,
    tuning_env: &[(&str, &str)],
) -> Result<Arc<VllmPDRouter>, String> {
    let prefill_urls: Vec<(String, Option<u16>)> = prefill
        .iter()
        .map(|e| (e.url.clone(), Some(e.boot_port)))
        .collect();
    let decode_urls: Vec<String> = decode.iter().map(|e| e.url.clone()).collect();
    let config = RouterConfig {
        kv_connector: KvConnector::Mooncake,
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefill_urls.clone(),
            decode_urls: decode_urls.clone(),
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        policy: PolicyConfig::ConsistentHash { virtual_nodes: 160 },
        intra_node_data_parallel_size: DP,
        worker_startup_timeout_secs: 5,
        // [jwmc2.3] the router's --api-key (the admin key's fallback)
        api_key: tuning_env
            .iter()
            .find(|(n, _)| *n == "--api-key")
            .map(|(_, v)| v.to_string()),
        ..RouterConfig::default()
    };
    let ctx = Arc::new(
        crate::server::AppContext::new(config, reqwest::Client::new(), 256, None, vec![]).unwrap(),
    );
    ctx.policy_registry.set_prefill_policy(prefill_policy);
    ctx.policy_registry.set_decode_policy(decode_policy);
    let mut router = VllmPDRouter::new(prefill_urls.clone(), decode_urls, None, &ctx)
        .await
        .unwrap();
    router.mooncake_concurrent = concurrent;
    router.mooncake_decode_after_prefill = decode_after_prefill;
    let lookup = |name: &str| {
        tuning_env
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.to_string())
    };
    (router.decode_prefix, router.pd_tuning) = VllmPDRouter::decode_tuning(
        DecodePrefixConfig::from_env_with_switch(lookup).unwrap(),
        lookup,
        &ctx,
        KvConnector::Mooncake,
        concurrent,
        decode_after_prefill,
    )?;
    if membership {
        let config = MembershipConfig {
            initial_revision: 0,
            bootstrap_ports: decode
                .iter()
                .chain(standby)
                .map(|e| (e.url.clone(), e.boot_port))
                .collect(),
        };
        let membership = VllmPDRouter::start_membership(
            config,
            &router.pd_router,
            &prefill_urls,
            None,
            &ctx,
            &router.mooncake_prefill_info,
        )
        .await?;
        router.membership = Some(membership);
    }
    Ok(Arc::new(router))
}

fn urls(engines: &[&Arc<FakeEngine>]) -> Vec<Value> {
    engines.iter().map(|e| json!(e.url)).collect()
}

async fn post_membership(
    router: &VllmPDRouter,
    expected: u64,
    prefill: Vec<Value>,
    decode: Vec<Value>,
) -> (StatusCode, Value) {
    let response = router
        .update_pd_membership(json!({
            "expected_revision": expected, "prefill": prefill, "decode": decode,
        }))
        .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

pub(super) async fn send(
    router: &VllmPDRouter,
    prompt: &str,
    session: Option<&str>,
) -> (StatusCode, String) {
    let mut headers = HeaderMap::new();
    if let Some(session) = session {
        headers.insert("x-session-id", session.parse().unwrap());
    }
    let response = router
        .route_transparent(
            Some(&headers),
            "/v1/completions",
            &Method::POST,
            json!({"model": "m", "prompt": prompt, "max_tokens": 2}),
        )
        .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

fn pool_set(workers: &[Arc<dyn Worker>]) -> HashSet<String> {
    base_urls(workers).into_iter().collect()
}

fn set_of(engines: &[&Arc<FakeEngine>]) -> HashSet<String> {
    engines.iter().map(|e| e.url.clone()).collect()
}

/// Admission snapshots and real requests race whole-set replaces that move
/// engines between pools: every snapshot is exactly one revision's pools
/// with all 4 ranks of each engine, and every leg went to an engine of the
/// pool its revision header names, with Mooncake params on every D leg.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_route_and_replace_never_see_a_mixed_membership() {
    for concurrent in [false, true] {
        let (a, b, c) = (
            fake_engine("A", true).await,
            fake_engine("B", true).await,
            fake_engine("C", true).await,
        );
        let ch = Arc::new(ConsistentHashPolicy::new());
        let router = router(&[&a], &[&b], &[&c], ch, true, concurrent).await;
        let states = [
            (vec![&a, &c], vec![&b]),
            (vec![&a], vec![&b, &c]),
            (vec![&c], vec![&a, &b]),
            (vec![&a], vec![&b]),
        ];
        let expected: Arc<parking_lot::Mutex<HashMap<u64, (HashSet<String>, HashSet<String>)>>> =
            Arc::default();
        expected.lock().insert(0, (set_of(&[&a]), set_of(&[&b])));
        let stop = Arc::new(AtomicBool::new(false));
        let mut tasks = Vec::new();
        for _ in 0..2 {
            let (router, expected, stop) = (router.clone(), expected.clone(), stop.clone());
            tasks.push(tokio::spawn(async move {
                let mut seen = 0usize;
                while !stop.load(Ordering::SeqCst) {
                    let (p, d, revision) = router.snapshot_pools();
                    let revision = revision.unwrap();
                    let want = expected.lock().get(&revision).cloned().unwrap();
                    assert_eq!((pool_set(&p), pool_set(&d)), want, "revision {revision}");
                    assert_eq!((p.len(), d.len()), (want.0.len() * DP, want.1.len() * DP));
                    seen += 1;
                    tokio::task::yield_now().await;
                }
                seen
            }));
        }
        for t in 0..4 {
            let (router, stop) = (router.clone(), stop.clone());
            tasks.push(tokio::spawn(async move {
                let mut sent = 0usize;
                while !stop.load(Ordering::SeqCst) {
                    let (status, body) = send(&router, &format!("t{t}-{sent}"), None).await;
                    assert_eq!(status, StatusCode::OK, "{body}");
                    sent += 1;
                }
                sent
            }));
        }
        let mut revision = 0;
        for round in 0..20 {
            let (p, d) = &states[round % states.len()];
            expected.lock().insert(revision + 1, (set_of(p), set_of(d)));
            let (status, body) = post_membership(&router, revision, urls(p), urls(d)).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            revision = body["revision"].as_u64().unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }
        stop.store(true, Ordering::SeqCst);
        for task in tasks {
            assert!(task.await.unwrap() > 0);
        }
        let expected = expected.lock();
        let mut legs = 0;
        for engine in [&a, &b, &c] {
            for leg in engine.legs.lock().iter() {
                let revision = leg.revision.expect("every leg carries the revision header");
                let (p, d) = &expected[&revision];
                let pool = if leg.role == "P" { p } else { d };
                assert!(pool.contains(&engine.url), "{} {leg:?}", engine.name);
                if leg.role == "D" {
                    let eid = leg.remote_engine_id.as_deref().unwrap();
                    assert!(
                        eid.starts_with("eid-A-") || eid.starts_with("eid-C-"),
                        "{eid}"
                    );
                }
                legs += 1;
            }
        }
        assert!(legs > 40, "concurrent={concurrent}: only {legs} legs");
    }
}

/// CAS on the revision, validation without side effects, GET, no-op replace.
#[tokio::test]
async fn stale_revision_gets_409_and_nothing_changes() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = router(&[&a], &[&b], &[&c], ch, true, false).await;
    assert_eq!(
        router.pd_membership().unwrap(),
        json!({"revision": 0, "prefill": [a.url], "decode": [b.url]})
    );
    let (status, body) = post_membership(&router, 0, urls(&[&a, &c]), urls(&[&b])).await;
    assert_eq!(
        (status, body["revision"].as_u64()),
        (StatusCode::OK, Some(1))
    );
    // A second controller that read revision 0 loses.
    let (status, body) = post_membership(&router, 0, urls(&[&a]), urls(&[&b, &c])).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["revision"], 1);
    for (prefill, decode) in [
        (vec![], urls(&[&b])),
        (urls(&[&a]), urls(&[&a])),
        (vec![json!(format!("{}@0", c.url))], urls(&[&b])),
    ] {
        let (status, _) = post_membership(&router, 1, prefill, decode).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    let response = router.update_pd_membership(json!({"prefill": []})).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    // The same sets in another order are not a change.
    let (status, body) = post_membership(&router, 1, urls(&[&c, &a]), urls(&[&b])).await;
    assert_eq!(
        (status, body["revision"].as_u64()),
        (StatusCode::OK, Some(1))
    );
    let got = router.pd_membership().unwrap();
    assert_eq!(got["revision"], 1);
    assert_eq!(got["decode"], json!([b.url]));
    let p: HashSet<String> = serde_json::from_value(got["prefill"].clone()).unwrap();
    assert_eq!(p, set_of(&[&a, &c]));
    assert_eq!(
        router.pd_router.worker_registry.get_prefill_workers().len(),
        2 * DP
    );
    // The decode ring follows the replace, not the next request.
    let (status, _) = post_membership(&router, 1, urls(&[&a]), urls(&[&b, &c])).await;
    assert_eq!(status, StatusCode::OK);
    let decode_policy = router.policy_registry.get_decode_policy();
    let ch = decode_policy
        .as_any()
        .downcast_ref::<ConsistentHashPolicy>()
        .unwrap();
    let ring: HashSet<String> = ch.ring_workers().into_iter().collect();
    let want: HashSet<String> = router
        .pd_router
        .worker_registry
        .get_decode_workers()
        .iter()
        .map(|w| w.url().to_string())
        .collect();
    assert_eq!((ring.len(), ring), (2 * DP, want));
    // The legacy per-rank removal is refused while membership owns the pools.
    router.remove_worker(&format!("{}@3", c.url));
    assert_eq!(router.pd_membership().unwrap()["revision"], 2);
    let decode_workers = router.pd_router.worker_registry.get_decode_workers();
    assert_eq!(decode_workers.len(), 2 * DP);
}

/// A P becomes routable only after its bootstrap answered for every rank;
/// engines named at startup are queried once and never again on a join.
#[tokio::test]
async fn prefill_join_is_gated_on_bootstrap() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let (x, y) = (fake_engine("X", false).await, fake_engine("Y", true).await);
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = router(&[&a], &[&b], &[&c], ch, true, false).await;
    assert_eq!(c.boot_queries.load(Ordering::SeqCst), 1);
    // No bootstrap port known for Y: refused, nothing changes.
    let (status, body) = post_membership(&router, 0, urls(&[&a, &y]), urls(&[&b])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["error"].as_str().unwrap().contains("bootstrap port"));
    // X's bootstrap is not up yet: 503 after a few attempts, nothing changes.
    let x_spec = json!({"url": x.url, "bootstrap_port": x.boot_port});
    let (status, _) =
        post_membership(&router, 0, vec![json!(a.url), x_spec.clone()], urls(&[&b])).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(x.boot_queries.load(Ordering::SeqCst), 3);
    assert_eq!(router.pd_membership().unwrap()["revision"], 0);
    assert!(router
        .pd_router
        .worker_registry
        .get_all()
        .iter()
        .all(|w| w.base_url() != x.url));
    // The failed POST did not even record X's port.
    let (status, _) = post_membership(&router, 0, urls(&[&a, &x]), urls(&[&b])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // Up: X joins (and A leaves) in one replace; every D leg names X's engines.
    x.boot_ready.store(true, Ordering::SeqCst);
    let (status, _) = post_membership(&router, 0, vec![x_spec], urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    for i in 0..8 {
        assert_eq!(
            send(&router, &format!("x{i}"), None).await.0,
            StatusCode::OK
        );
    }
    let d_legs: Vec<Leg> = b
        .legs
        .lock()
        .iter()
        .filter(|l| l.role == "D")
        .cloned()
        .collect();
    assert_eq!(d_legs.len(), 8);
    assert!(d_legs
        .iter()
        .all(|l| l.revision == Some(1)
            && l.remote_engine_id.as_deref().unwrap().starts_with("eid-X-")));
    // C was cached at startup: joining as P does not query it again.
    let (status, _) = post_membership(&router, 1, urls(&[&x, &c]), urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(c.boot_queries.load(Ordering::SeqCst), 1);
    // refresh_bootstrap re-queries a cached engine.
    let refresh = json!({"url": c.url, "refresh_bootstrap": true});
    let (status, _) = post_membership(&router, 2, vec![json!(x.url), refresh], urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(c.boot_queries.load(Ordering::SeqCst), 2);
    // A different bootstrap port is a refresh too (here Y's bootstrap answers).
    let moved = json!({"url": c.url, "bootstrap_port": y.boot_port});
    let (status, _) = post_membership(&router, 3, vec![json!(x.url), moved], urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(y.boot_queries.load(Ordering::SeqCst), 1);
    let same = json!({"url": c.url, "bootstrap_port": y.boot_port});
    let (status, body) = post_membership(&router, 4, vec![json!(x.url), same], urls(&[&b])).await;
    assert_eq!(
        (status, body["revision"].as_u64()),
        (StatusCode::OK, Some(4))
    );
    assert_eq!(y.boot_queries.load(Ordering::SeqCst), 1);
}

/// Removing a P drops its SLL pins and counts, so the URL coming back later
/// does not revive them; pins on the other P are untouched.
#[tokio::test]
async fn removed_prefill_loses_its_sll_pins() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let sll = Arc::new(StickyLeastLoadedPolicy::with_expiration_secs(3600));
    let router = router(&[&a, &c], &[&b], &[], sll.clone(), true, false).await;
    for s in 0..16 {
        let session = format!("s{s}");
        assert_eq!(send(&router, "hi", Some(&session)).await.0, StatusCode::OK);
    }
    let on = |engine: &FakeEngine| -> usize {
        (0..DP)
            .map(|r| sll.active_count_for(&format!("{}@{r}", engine.url)))
            .sum()
    };
    let (on_a, on_c) = (on(&a), on(&c));
    assert_eq!((on_a + on_c, sll.active_session_count()), (16, 16));
    assert!(on_c > 0);
    let (status, _) = post_membership(&router, 0, urls(&[&a]), urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        (on(&a), on(&c), sll.active_session_count()),
        (on_a, 0, on_a)
    );
    let (status, _) = post_membership(&router, 1, urls(&[&a, &c]), urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!((on(&c), sll.active_session_count()), (0, on_a));
}

/// An engine's 409 is retried once on the pools current at the retry; a
/// second 409 reaches the client. With membership off nothing is retried and
/// no leg carries the header.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_409_is_retried_once_on_the_current_membership() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = || Arc::new(ConsistentHashPolicy::new());
    let router_on = router(&[&a], &[&b], &[&c], ch(), true, false).await;
    // Once: the retry succeeds on the same pools.
    b.reject_decode.store(1, Ordering::SeqCst);
    assert_eq!(send(&router_on, "r1", None).await.0, StatusCode::OK);
    assert_eq!(b.legs.lock().len(), 2);
    // Twice: surfaced after exactly one retry.
    b.reject_decode.store(5, Ordering::SeqCst);
    let (status, body) = send(&router_on, "r2", None).await;
    assert_eq!(
        (status, body.as_str()),
        (StatusCode::CONFLICT, "not a decode")
    );
    assert_eq!(b.legs.lock().len(), 4);
    assert_eq!(a.legs.lock().len(), 4);
    // The membership changes while B's leg is in flight: B's leg keeps its
    // pick and old revision, the retry goes to C under the new revision.
    b.reject_decode.store(1, Ordering::SeqCst);
    b.legs.lock().clear();
    *b.hold_role.lock() = "D";
    b.hold.store(1, Ordering::SeqCst);
    let entered = b.entered.notified();
    let request = tokio::spawn({
        let router = router_on.clone();
        async move { send(&router, "r3", None).await }
    });
    entered.await;
    let (status, _) = post_membership(&router_on, 0, urls(&[&a]), urls(&[&c])).await;
    assert_eq!(status, StatusCode::OK);
    b.release.notify_one();
    let (status, body) = request.await.unwrap();
    assert_eq!(
        (status, body.contains("\"C\"")),
        (StatusCode::OK, true),
        "{body}"
    );
    assert_eq!(b.legs.lock()[0].revision, Some(0));
    let c_leg = c.legs.lock().last().cloned().unwrap();
    assert_eq!((c_leg.role, c_leg.revision), ("D", Some(1)));
    // Concurrent dispatch: a D refusal does not wait for its P leg (held
    // forever here); the retry gets a fresh P leg.
    let (p2, d2) = (fake_engine("P2", true).await, fake_engine("D2", true).await);
    let router_cc = router(&[&p2], &[&d2], &[], ch(), true, true).await;
    *p2.hold_role.lock() = "P";
    p2.hold.store(1, Ordering::SeqCst);
    d2.reject_decode.store(1, Ordering::SeqCst);
    let sent = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        send(&router_cc, "r5", None),
    );
    assert_eq!(
        sent.await.expect("D's 409 must not wait for P").0,
        StatusCode::OK
    );
    assert_eq!((p2.legs.lock().len(), d2.legs.lock().len()), (2, 2));
    // Off: one attempt, no header.
    let (d, e) = (fake_engine("D", true).await, fake_engine("E", true).await);
    let router_off = router(&[&d], &[&e], &[], ch(), false, false).await;
    assert!(router_off.pd_membership().is_none());
    e.reject_decode.store(1, Ordering::SeqCst);
    assert_eq!(send(&router_off, "r4", None).await.0, StatusCode::CONFLICT);
    let legs: Vec<Leg> = d
        .legs
        .lock()
        .iter()
        .chain(e.legs.lock().iter())
        .cloned()
        .collect();
    assert_eq!(legs.len(), 2);
    assert!(legs.iter().all(|l| l.revision.is_none()));
}

/// A request admitted before a replace finishes on the engines it picked,
/// with the Mooncake params of a P that has left the prefill pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_flight_request_keeps_its_pair_across_a_replace() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = router(&[&a], &[&b], &[&c], ch, true, false).await;
    *a.hold_role.lock() = "P";
    a.hold.store(1, Ordering::SeqCst);
    let entered = a.entered.notified();
    let request = tokio::spawn({
        let router = router.clone();
        async move { send(&router, "inflight", None).await }
    });
    entered.await;
    // A moves to D, C becomes the only P, B leaves.
    let (status, _) = post_membership(&router, 0, urls(&[&c]), urls(&[&a])).await;
    assert_eq!(status, StatusCode::OK);
    a.release.notify_one();
    let (status, body) = request.await.unwrap();
    assert_eq!(
        (status, body.contains("\"B\"")),
        (StatusCode::OK, true),
        "{body}"
    );
    let d_leg = b.legs.lock()[0].clone();
    assert_eq!(d_leg.revision, Some(0));
    assert!(d_leg.remote_engine_id.unwrap().starts_with("eid-A-"));
    // New requests use the new pools.
    assert_eq!(send(&router, "after", None).await.0, StatusCode::OK);
    let last = a.legs.lock().last().cloned().unwrap();
    assert_eq!((last.role, last.revision), ("D", Some(1)));
    assert!(last.remote_engine_id.unwrap().starts_with("eid-C-"));
}

// ---- [jwmc2.2] Mooncake sequential dispatch: D chosen after P returned ----

/// Hold A's P leg, replace the pools while it runs, release, and return the
/// request's answer.
async fn replace_while_prefill_runs(
    router: &Arc<VllmPDRouter>,
    a: &Arc<FakeEngine>,
    prefill: Vec<Value>,
    decode: Vec<Value>,
    before_release: impl FnOnce(),
) -> (StatusCode, String) {
    *a.hold_role.lock() = "P";
    a.hold.store(1, Ordering::SeqCst);
    let entered = a.entered.notified();
    let request = tokio::spawn({
        let router = router.clone();
        async move { send(&router, "inflight", None).await }
    });
    entered.await;
    let (status, _) = post_membership(router, 0, prefill, decode).await;
    assert_eq!(status, StatusCode::OK);
    before_release();
    a.release.notify_one();
    request.await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_decode_uses_the_membership_current_when_prefill_returns() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = router(&[&a], &[&b], &[&c], ch, true, false).await;
    // While A prefills, B leaves D and C (standby) becomes the only D.
    let (status, body) =
        replace_while_prefill_runs(&router, &a, urls(&[&a]), urls(&[&c]), || {}).await;
    assert_eq!(
        (status, body.contains("\"C\"")),
        (StatusCode::OK, true),
        "{body}"
    );
    assert!(b.legs.lock().is_empty(), "the provisional D got a leg");
    let p_leg = a.legs.lock()[0].clone();
    let d_leg = c.legs.lock()[0].clone();
    assert_eq!((p_leg.role, p_leg.revision), ("P", Some(0)));
    // D carries the revision of the pool it was chosen from, and pulls from A.
    assert_eq!((d_leg.role, d_leg.revision), ("D", Some(1)));
    assert!(d_leg.remote_engine_id.unwrap().starts_with("eid-A-"));
    // P's request id names no decode; D's names C; same uuid.
    let p_id = p_leg.request_id.unwrap();
    let d_id = d_leg.request_id.unwrap();
    assert!(p_id.contains("___decode_addr_deferred_"), "{p_id}");
    let c_addr = c.url.trim_start_matches("http://");
    assert!(
        d_id.contains(&format!("___decode_addr_{c_addr}_")),
        "{d_id}"
    );
    assert_eq!(p_id.rsplit('_').next(), d_id.rsplit('_').next());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decode_after_prefill_off_keeps_the_admission_pair() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = build_router(
        &[&a],
        &[&b],
        &[&c],
        ch,
        Arc::new(ConsistentHashPolicy::new()),
        true,
        false,
        false,
    )
    .await
    .unwrap();
    let (status, body) =
        replace_while_prefill_runs(&router, &a, urls(&[&a]), urls(&[&c]), || {}).await;
    assert_eq!(
        (status, body.contains("\"B\"")),
        (StatusCode::OK, true),
        "{body}"
    );
    assert!(c.legs.lock().is_empty());
    let d_leg = b.legs.lock()[0].clone();
    assert_eq!(d_leg.revision, Some(0));
    let b_addr = b.url.trim_start_matches("http://");
    assert!(d_leg
        .request_id
        .unwrap()
        .contains(&format!("___decode_addr_{b_addr}_")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_decode_never_pulls_from_its_own_prefill_engine_and_503s_without_a_decode() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = router(&[&a], &[&b], &[&c], ch, true, false).await;
    // A moves to D (the only D), C becomes P, and the provisional B is down.
    let old_decode = router.pd_router.worker_registry.get_decode_workers();
    let (status, body) = replace_while_prefill_runs(&router, &a, urls(&[&c]), urls(&[&a]), || {
        for worker in &old_decode {
            worker.set_healthy(false);
        }
    })
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(
        body.contains("No eligible decode worker after prefill"),
        "{body}"
    );
    // A only ever saw its own P leg; B got nothing.
    assert_eq!(a.legs.lock().len(), 1);
    assert!(b.legs.lock().is_empty());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_decode_spreads_by_committed_legs_with_kv_aware_under_membership() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = build_router(
        &[&a],
        &[&b, &c],
        &[],
        ch,
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        false,
        true,
    )
    .await
    .expect("kv_aware D without session affinity is accepted with runtime membership");
    for turn in 0..16 {
        let (status, body) = send(&router, &format!("turn {turn}"), Some("one-session")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    // 2 engines x DP 4 = 8 D ranks, one session: least occupancy with
    // rotating ties spreads the legs over both engines.
    assert_eq!(b.legs.lock().len() + c.legs.lock().len(), 16);
    assert!(!b.legs.lock().is_empty() && !c.legs.lock().is_empty());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test]
async fn membership_refuses_kv_aware_prefill_and_decode_session_affinity() {
    let (a, b) = (fake_engine("A", true).await, fake_engine("B", true).await);
    let affinity = crate::policies::KvAwarePolicy::default().with_shared_affinity(Arc::new(
        crate::policies::KvAffinityTable::with_ttl(Some(std::time::Duration::from_secs(60))),
    ));
    let error = build_router(
        &[&a],
        &[&b],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(affinity),
        true,
        false,
        true,
    )
    .await
    .err()
    .expect("decode session affinity keeps per-worker bindings");
    assert!(
        error.contains("kv_aware P/D policy not supported"),
        "{error}"
    );
    let error = build_router(
        &[&a],
        &[&b],
        &[],
        Arc::new(crate::policies::KvAwarePolicy::default()),
        Arc::new(ConsistentHashPolicy::new()),
        true,
        false,
        true,
    )
    .await
    .err()
    .expect("kv_aware on P keeps a KV index of the startup pools");
    assert!(
        error.contains("kv_aware P/D policy not supported"),
        "{error}"
    );
}

// ---- [jwmc2.2] prefix-aware Decode choice after P ----

async fn send_tokens(router: &VllmPDRouter, tokens: &[u64], session: &str) -> (StatusCode, String) {
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", session.parse().unwrap());
    let response = router
        .route_transparent(
            Some(&headers),
            "/v1/completions",
            &Method::POST,
            json!({"model": "m", "prompt": "x", "token_ids": tokens, "max_tokens": 2}),
        )
        .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn kv_aware_router(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    standby: &[&Arc<FakeEngine>],
) -> Arc<VllmPDRouter> {
    build_router(
        prefill,
        decode,
        standby,
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        false,
        true,
    )
    .await
    .unwrap()
}

fn d_legs(engines: &[&Arc<FakeEngine>]) -> Vec<(String, Option<usize>)> {
    engines
        .iter()
        .flat_map(|e| {
            e.legs
                .lock()
                .iter()
                .filter(|leg| leg.role == "D")
                .map(|leg| (e.name.clone(), leg.dp_rank))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn d_endpoint(e: &Arc<FakeEngine>, rank: Option<usize>) -> PdEndpoint {
    PdEndpoint {
        http_url: e.url.clone(),
        dp_rank: rank,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_aware_decode_keeps_a_growing_session_on_its_rank_until_finish_session() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let router = kv_aware_router(&[&a], &[&b, &c], &[]).await;
    let table = router
        .decode_prefix
        .clone()
        .expect("prefix-aware kv_aware D is on by default");
    let mut tokens: Vec<u64> = (0..300).collect();
    for turn in 0..6 {
        let (status, body) = send_tokens(&router, &tokens, "s").await;
        assert_eq!(status, StatusCode::OK, "turn {turn}: {body}");
        tokens.extend((0..100).map(|i| 10_000 * (turn + 1) + i));
    }
    let legs = d_legs(&[&b, &c]);
    assert_eq!(legs.len(), 6);
    assert!(legs.iter().all(|leg| leg == &legs[0]), "{legs:?}");
    let (name, rank) = legs[0].clone();
    let engine = if name == "B" { &b } else { &c };
    let endpoint = d_endpoint(engine, rank);
    assert_eq!(table.record_len("s", &endpoint), Some(800 / 64));
    // Plain kv_aware without the table would rotate the session over ranks.
    // A sync's /finish_session forgets the session's prefix (new cache salt).
    router.policy_registry.finish_session("s");
    assert_eq!(table.record_len("s", &endpoint), None);
    assert_eq!(table.resident_blocks(&endpoint), 0);
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_aware_decode_forgets_an_engine_that_leaves_decode() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let router = kv_aware_router(&[&a], &[&b], &[&c]).await;
    let table = router.decode_prefix.clone().unwrap();
    let tokens: Vec<u64> = (0..256).collect();
    assert_eq!(send_tokens(&router, &tokens, "s").await.0, StatusCode::OK);
    let rank = b
        .legs
        .lock()
        .iter()
        .find(|l| l.role == "D")
        .unwrap()
        .dp_rank;
    let on_b = d_endpoint(&b, rank);
    assert_eq!(table.resident_blocks(&on_b), 4);
    // Role switch: B leaves D (D -> P), C joins D; B's records go.
    let (status, _) = post_membership(&router, 0, urls(&[&a, &b]), urls(&[&c])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(table.resident_blocks(&on_b), 0);
    assert_eq!(table.record_len("s", &on_b), None);
    // And back: an engine re-joining D starts empty too.
    assert_eq!(send_tokens(&router, &tokens, "s").await.0, StatusCode::OK);
    let (status, _) = post_membership(&router, 1, urls(&[&a]), urls(&[&b])).await;
    assert_eq!(status, StatusCode::OK);
    let rank_c = c
        .legs
        .lock()
        .iter()
        .find(|l| l.role == "D")
        .unwrap()
        .dp_rank;
    assert_eq!(table.resident_blocks(&d_endpoint(&c, rank_c)), 0);
    assert_eq!(table.resident_blocks(&on_b), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_aware_decode_is_off_with_the_switch_or_without_kv_aware() {
    let (a, b) = (fake_engine("A", true).await, fake_engine("B", true).await);
    let ch = build_router(
        &[&a],
        &[&b],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(ConsistentHashPolicy::new()),
        true,
        false,
        true,
    )
    .await
    .unwrap();
    assert!(ch.decode_prefix.is_none());
    let no_dafterp = build_router(
        &[&a],
        &[&b],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        false,
        false,
    )
    .await
    .unwrap();
    assert!(no_dafterp.decode_prefix.is_none());
}

// ---- [jwmc2.3] long-context placement + runtime PD params ----

const ADMIN_KEY: &str = "t3st-admin";

async fn tuned_router(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    standby: &[&Arc<FakeEngine>],
    env: &[(&str, &str)],
) -> Arc<VllmPDRouter> {
    build_router_env(
        prefill,
        decode,
        standby,
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        false,
        true,
        env,
    )
    .await
    .unwrap()
}

async fn body_json(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

async fn post_params(router: &VllmPDRouter, key: Option<&str>, body: &str) -> (StatusCode, Value) {
    body_json(router.update_pd_params(key, body.as_bytes())).await
}

/// The engine names of the D legs, in arrival order over `engines`.
fn d_names(engines: &[&Arc<FakeEngine>]) -> Vec<String> {
    d_legs(engines).into_iter().map(|(name, _)| name).collect()
}

fn clear_legs(engines: &[&Arc<FakeEngine>]) {
    for e in engines {
        e.legs.lock().clear();
    }
}

/// `n` tokens unique to `seed`.
fn prompt(n: u64, seed: u64) -> Vec<u64> {
    (0..n).map(|i| seed * 1_000_000 + i).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_bucket_routes_long_prompts_to_the_long_engine_and_short_ones_elsewhere() {
    let (a, b, c, d) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
        fake_engine("D", true).await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c, &d],
        &[],
        &[
            ("VLLM_ROUTER_DECODE_LONG_MODE", "bucket"),
            ("VLLM_ROUTER_DECODE_LONG_CTX_TOKENS", "4096"),
            ("VLLM_ROUTER_DECODE_LONG_ENGINES", "1"),
        ],
    )
    .await;
    for i in 0..6 {
        let (status, body) = send_tokens(&router, &prompt(5000, i), &format!("long{i}")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) =
            send_tokens(&router, &prompt(500, 100 + i), &format!("short{i}")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    // No legs held anywhere at the first choice: the long engine is the first
    // D engine of the pool (B); every long leg went there, no short one did.
    let tuning = router.pd_tuning.clone().unwrap();
    assert_eq!(tuning.long_set(), vec![b.url.clone()]);
    assert_eq!(d_names(&[&b]).len(), 6);
    let others = d_names(&[&c, &d]);
    assert_eq!(others.len(), 6);
    // short legs spread over both normal engines (kv_aware rotation)
    assert!(
        others.contains(&"C".to_string()) && others.contains(&"D".to_string()),
        "{others:?}"
    );
    // the exact threshold is long
    clear_legs(&[&b, &c, &d]);
    assert_eq!(
        send_tokens(&router, &prompt(4096, 50), "edge").await.0,
        StatusCode::OK
    );
    assert_eq!(
        send_tokens(&router, &prompt(4095, 51), "edge2").await.0,
        StatusCode::OK
    );
    assert_eq!(d_names(&[&b]).len(), 1);
    assert_eq!(d_names(&[&c, &d]).len(), 1);
    // every leg finished: nothing left on the ledger or the leg view
    assert!(router.pd_router.pd_load.snapshot().is_empty());
    assert!(tuning.engine_view(4096).is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_bucket_set_follows_membership_and_stays_stable() {
    let (a, b, c, d) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
        fake_engine("D", true).await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c, &d],
        &[],
        &[
            ("VLLM_ROUTER_DECODE_LONG_MODE", "bucket"),
            ("VLLM_ROUTER_DECODE_LONG_CTX_TOKENS", "4096"),
            ("VLLM_ROUTER_DECODE_LONG_ENGINES", "1"),
        ],
    )
    .await;
    let tuning = router.pd_tuning.clone().unwrap();
    assert_eq!(
        send_tokens(&router, &prompt(5000, 1), "s1").await.0,
        StatusCode::OK
    );
    assert_eq!(tuning.long_set(), vec![b.url.clone()]);
    // Role switch: B (the long engine) leaves D. The next long request picks a
    // new long engine from the current D pool (C: pool order, all idle).
    let (status, _) = post_membership(&router, 0, urls(&[&a, &b]), urls(&[&c, &d])).await;
    assert_eq!(status, StatusCode::OK);
    clear_legs(&[&b, &c, &d]);
    assert_eq!(
        send_tokens(&router, &prompt(5000, 2), "s2").await.0,
        StatusCode::OK
    );
    assert_eq!(tuning.long_set(), vec![c.url.clone()]);
    assert_eq!(d_names(&[&b, &c, &d]), ["C"]);
    // B comes back to D at the head of the pool: C stays the long engine (no
    // reshuffle of a member that stayed D).
    let (status, _) = post_membership(&router, 1, urls(&[&a]), urls(&[&b, &c, &d])).await;
    assert_eq!(status, StatusCode::OK);
    clear_legs(&[&b, &c, &d]);
    for i in 0..3 {
        assert_eq!(
            send_tokens(&router, &prompt(5000, 10 + i), "s3").await.0,
            StatusCode::OK
        );
        assert_eq!(
            send_tokens(&router, &prompt(300, 20 + i), "t3").await.0,
            StatusCode::OK
        );
    }
    assert_eq!(tuning.long_set(), vec![c.url.clone()]);
    assert_eq!(d_names(&[&c]).len(), 3);
    assert_eq!(d_names(&[&b, &d]).len(), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_bucket_falls_back_to_every_engine_when_the_long_engine_is_full() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    // 100 blocks a rank; a 5000-token prompt is 79 blocks: one per rank
    let router = tuned_router(
        &[&a],
        &[&b, &c],
        &[],
        &[
            ("VLLM_ROUTER_DECODE_PREFIX_CAPACITY_TOKENS", "6400"),
            ("VLLM_ROUTER_DECODE_LONG_MODE", "bucket"),
            ("VLLM_ROUTER_DECODE_LONG_CTX_TOKENS", "4096"),
            ("VLLM_ROUTER_DECODE_LONG_ENGINES", "1"),
        ],
    )
    .await;
    let tuning = router.pd_tuning.clone().unwrap();
    // Hold 4 long D legs: they fill B's 4 ranks.
    *b.hold_role.lock() = "D";
    b.hold.store(DP, Ordering::SeqCst);
    let mut held = Vec::new();
    for i in 0..DP as u64 {
        let entered = b.entered.notified();
        held.push(tokio::spawn({
            let router = router.clone();
            async move { send_tokens(&router, &prompt(5000, i), &format!("h{i}")).await }
        }));
        entered.await;
    }
    let ranks: HashSet<Option<usize>> = d_legs(&[&b]).into_iter().map(|(_, r)| r).collect();
    assert_eq!(ranks.len(), DP, "one long leg per rank of B");
    assert_eq!(
        tuning.engine_view(4096).get(&b.url).copied(),
        Some(pd_decode_bucket::EngineCtx {
            max_tokens: 5000,
            long_legs: DP
        })
    );
    // B has no room for a fifth: it falls back to the normal scoring (C).
    assert_eq!(
        send_tokens(&router, &prompt(5000, 9), "s9").await.0,
        StatusCode::OK
    );
    assert_eq!(d_names(&[&c]), ["C"]);
    // Notify keeps one permit at most: release until every held leg is out.
    let releaser = tokio::spawn({
        let b = b.clone();
        async move {
            loop {
                b.release.notify_one();
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }
    });
    for request in held {
        assert_eq!(request.await.unwrap().0, StatusCode::OK);
    }
    releaser.abort();
    assert!(tuning.engine_view(4096).is_empty());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_match_puts_a_long_prompt_with_the_running_long_leg() {
    let (a, b, c, d) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
        fake_engine("D", true).await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c, &d],
        &[],
        &[("VLLM_ROUTER_ADMIN_API_KEY", ADMIN_KEY)],
    )
    .await;
    // switched on at runtime
    let (status, body) = post_params(
        &router,
        Some(ADMIN_KEY),
        r#"{"long_mode": "match", "long_ctx_tokens": 4096}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Hold one 9000-token D leg wherever it lands.
    for e in [&b, &c, &d] {
        *e.hold_role.lock() = "D";
        e.hold.store(1, Ordering::SeqCst);
    }
    let notified: Vec<_> = [&b, &c, &d].iter().map(|e| e.entered.notified()).collect();
    let held = tokio::spawn({
        let router = router.clone();
        async move { send_tokens(&router, &prompt(9000, 1), "long-held").await }
    });
    let (_, which, _) = futures_util::future::select_all(notified.into_iter().map(Box::pin)).await;
    let holder = [&b, &c, &d][which].clone();
    let others: Vec<&Arc<FakeEngine>> = [&b, &c, &d]
        .into_iter()
        .filter(|e| e.name != holder.name)
        .collect();
    for e in &others {
        e.hold.store(0, Ordering::SeqCst);
    }
    // Long prompts shorter than the held one go with it (it does not raise
    // that engine's step time); short prompts stay off it.
    for i in 0..3 {
        assert_eq!(
            send_tokens(&router, &prompt(6000, 10 + i), &format!("l{i}"))
                .await
                .0,
            StatusCode::OK
        );
        assert_eq!(
            send_tokens(&router, &prompt(300, 20 + i), &format!("s{i}"))
                .await
                .0,
            StatusCode::OK
        );
    }
    let holder_legs = d_names(&[&holder]);
    assert_eq!(holder_legs.len(), 1 + 3, "{holder_legs:?}");
    assert_eq!(d_names(&others).len(), 3);
    holder.release.notify_one();
    assert_eq!(held.await.unwrap().0, StatusCode::OK);
    // with nothing held, a long prompt has no engine "as long" -> any (the
    // closest below = all at 0): no restriction
    assert!(router
        .pd_tuning
        .as_ref()
        .unwrap()
        .engine_view(4096)
        .is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pd_params_need_the_admin_key_and_refuse_bad_values_whole() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c],
        &[],
        &[("VLLM_ROUTER_ADMIN_API_KEY", ADMIN_KEY)],
    )
    .await;
    // auth
    for key in [None, Some(""), Some("wrong"), Some("t3st-admin ")] {
        assert_eq!(
            body_json(router.pd_params(key)).await.0,
            StatusCode::UNAUTHORIZED,
            "{key:?}"
        );
        assert_eq!(
            post_params(&router, key, r#"{"overlap_score_credit": 0}"#)
                .await
                .0,
            StatusCode::UNAUTHORIZED
        );
    }
    let (status, got) = body_json(router.pd_params(Some(ADMIN_KEY))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(got["applies"], true);
    assert_eq!(
        got["params"],
        json!({"prefix_aware": true, "overlap_score_credit": 1.0, "long_mode": "off",
               "long_ctx_tokens": 120000, "long_engines": 3, "long_frac": 0.3})
    );
    // refused whole: one bad key, unknown key, non-JSON, wrong type
    for bad in [
        r#"{"overlap_score_credit": 0.5, "long_ctx_tokens": 5}"#,
        r#"{"overlap_score_credit": 0.5, "credit": 1}"#,
        r#"{"long_mode": "on"}"#,
        r#"{"long_engines": 0}"#,
        r#"{"long_frac": 1.5}"#,
        r#"{"prefix_aware": "false"}"#,
        r#"not json"#,
        r#"[]"#,
    ] {
        let (status, body) = post_params(&router, Some(ADMIN_KEY), bad).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        assert!(body["error"].as_str().is_some(), "{bad}: {body}");
    }
    assert_eq!(
        body_json(router.pd_params(Some(ADMIN_KEY))).await.1["params"],
        got["params"]
    );
    // accepted: answer says what changed
    let (status, body) = post_params(
        &router,
        Some(ADMIN_KEY),
        r#"{"overlap_score_credit": 0.25, "long_mode": "bucket", "long_engines": null, "long_frac": 0.5}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["changed"]["overlap_score_credit"],
        json!({"old": 1.0, "new": 0.25})
    );
    assert_eq!(
        body["changed"]["long_engines"],
        json!({"old": 3, "new": null})
    );
    assert_eq!(body["params"]["long_frac"], 0.5);
    assert!(body["changed"].get("prefix_aware").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pd_params_admin_key_falls_back_to_api_key_and_is_refused_without_any() {
    let (a, b) = (fake_engine("A", true).await, fake_engine("B", true).await);
    let with_api_key = tuned_router(&[&a], &[&b], &[], &[("--api-key", "verl-pd")]).await;
    assert_eq!(
        body_json(with_api_key.pd_params(Some("verl-pd"))).await.0,
        StatusCode::OK
    );
    assert_eq!(
        body_json(with_api_key.pd_params(Some("x"))).await.0,
        StatusCode::UNAUTHORIZED
    );
    // the admin key wins over --api-key
    let both = tuned_router(
        &[&a],
        &[&b],
        &[],
        &[
            ("--api-key", "verl-pd"),
            ("VLLM_ROUTER_ADMIN_API_KEY", ADMIN_KEY),
        ],
    )
    .await;
    assert_eq!(
        body_json(both.pd_params(Some("verl-pd"))).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        body_json(both.pd_params(Some(ADMIN_KEY))).await.0,
        StatusCode::OK
    );
    // no key at all: refused (403), never open
    let open = tuned_router(&[&a], &[&b], &[], &[]).await;
    assert_eq!(
        body_json(open.pd_params(Some("anything"))).await.0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        post_params(&open, Some("anything"), r#"{"overlap_score_credit": 0}"#)
            .await
            .0,
        StatusCode::FORBIDDEN
    );
    // not applicable (consistent_hash D): 404
    let ch = build_router_env(
        &[&a],
        &[&b],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(ConsistentHashPolicy::new()),
        true,
        false,
        true,
        &[("VLLM_ROUTER_ADMIN_API_KEY", ADMIN_KEY)],
    )
    .await
    .unwrap();
    assert!(ch.pd_tuning.is_none());
    assert_eq!(
        body_json(ch.pd_params(Some(ADMIN_KEY))).await.0,
        StatusCode::NOT_FOUND
    );
    // a malformed tuning environment is a startup error
    let error = build_router_env(
        &[&a],
        &[&b],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
        false,
        true,
        &[("VLLM_ROUTER_DECODE_LONG_MODE", "sometimes")],
    )
    .await
    .err()
    .expect("refused at startup");
    assert!(error.contains("long_mode"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runtime_prefix_switch_and_credit_change_the_decode_choice() {
    let (a, b, c) = (
        fake_engine("A", true).await,
        fake_engine("B", true).await,
        fake_engine("C", true).await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c],
        &[],
        &[("VLLM_ROUTER_ADMIN_API_KEY", ADMIN_KEY)],
    )
    .await;
    let table = router.decode_prefix.clone().unwrap();
    let grow = |turns: u64, seed: u64| {
        let router = router.clone();
        async move {
            let mut tokens = prompt(300, seed);
            for turn in 0..turns {
                assert_eq!(
                    send_tokens(&router, &tokens, &format!("s{seed}")).await.0,
                    StatusCode::OK
                );
                tokens.extend((0..100).map(|i| seed * 1_000_000 + 900_000 + turn * 100 + i));
            }
        }
    };
    // credit 1 (default): the growing session sticks to one rank
    grow(5, 1).await;
    let legs = d_legs(&[&b, &c]);
    assert!(legs.iter().all(|leg| leg == &legs[0]), "{legs:?}");
    // prefix awareness off: the table is cleared, the legs rotate over ranks
    let (status, body) = post_params(&router, Some(ADMIN_KEY), r#"{"prefix_aware": false}"#).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (name, rank) = legs[0].clone();
    let endpoint = d_endpoint(if name == "B" { &b } else { &c }, rank);
    assert_eq!(table.record_len("s1", &endpoint), None);
    clear_legs(&[&b, &c]);
    grow(5, 2).await;
    let legs: HashSet<_> = d_legs(&[&b, &c]).into_iter().collect();
    assert!(legs.len() > 1, "{legs:?}");
    assert_eq!(
        table.record_len("s2", &endpoint),
        None,
        "nothing recorded while off"
    );
    // back on with credit 0: the cache credit is ignored -> rotation as well
    let (status, _) = post_params(
        &router,
        Some(ADMIN_KEY),
        r#"{"prefix_aware": true, "overlap_score_credit": 0}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    clear_legs(&[&b, &c]);
    grow(5, 3).await;
    let legs: HashSet<_> = d_legs(&[&b, &c]).into_iter().collect();
    assert!(legs.len() > 1, "{legs:?}");
    // and credit 1 again: sticky
    let (status, _) = post_params(&router, Some(ADMIN_KEY), r#"{"overlap_score_credit": 1}"#).await;
    assert_eq!(status, StatusCode::OK);
    clear_legs(&[&b, &c]);
    grow(5, 4).await;
    let legs = d_legs(&[&b, &c]);
    assert!(legs.iter().all(|leg| leg == &legs[0]), "{legs:?}");
}
