//! Static Mooncake P/D pools against fake engines (one HTTP server and one
//! bootstrap server per engine, DP 4, the real router): the Decode chosen after
//! Prefill returned and the prefix-aware Decode choice (jwmc2.2), the
//! long-context D placement and the runtime PD params (jwmc2.3).

use super::*;
use crate::config::{PolicyConfig, RouterConfig, RoutingMode};
use crate::policies::ConsistentHashPolicy;
use axum::{
    extract::State,
    routing::{get, post},
};
use std::sync::atomic::{AtomicUsize, Ordering};

const DP: usize = 4;

#[derive(Debug, Clone)]
pub(super) struct Leg {
    pub(super) role: &'static str,
    pub(super) remote_engine_id: Option<String>,
    /// The leg's X-Request-Id.
    pub(super) request_id: Option<String>,
    /// The leg's X-data-parallel-rank.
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
    e.legs.lock().push(Leg {
        role,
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

pub(super) async fn fake_engine(name: &str) -> Arc<FakeEngine> {
    let engine_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let boot_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let engine = Arc::new(FakeEngine {
        name: name.to_string(),
        url: format!("http://{}", engine_listener.local_addr().unwrap()),
        boot_port: boot_listener.local_addr().unwrap().port(),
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

/// The router (static `--prefill` / `--decode` pools, Mooncake, DP 4) with a
/// consistent_hash decode policy and the D chosen after P.
pub(super) async fn router(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    prefill_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
) -> Arc<VllmPDRouter> {
    build_router(
        prefill,
        decode,
        prefill_policy,
        Arc::new(ConsistentHashPolicy::new()),
        true,
    )
    .await
    .unwrap()
}

/// `router` with the decode policy and the D-after-P switch
/// (`VLLM_ROUTER_MOONCAKE_DECODE_AFTER_PREFILL`) explicit. The prefix-aware
/// D choice and the PD tuning take their defaults (the process environment is
/// not read).
pub(super) async fn build_router(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    prefill_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    decode_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    decode_after_prefill: bool,
) -> Result<Arc<VllmPDRouter>, String> {
    build_router_env(
        prefill,
        decode,
        prefill_policy,
        decode_policy,
        decode_after_prefill,
        &[],
    )
    .await
}

/// [jwmc2.3] `build_router` with the PD tuning environment
/// (`VLLM_ROUTER_DECODE_*`, `VLLM_ROUTER_ADMIN_API_KEY`, and `--api-key`)
/// given; a malformed one comes back as the error.
pub(super) async fn build_router_env(
    prefill: &[&Arc<FakeEngine>],
    decode: &[&Arc<FakeEngine>],
    prefill_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    decode_policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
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
        // the router's --api-key (the admin key's fallback)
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
    let mut router = VllmPDRouter::new(prefill_urls, decode_urls, None, &ctx).await?;
    router.mooncake_decode_after_prefill = decode_after_prefill;
    let lookup = |name: &str| {
        tuning_env
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.to_string())
    };
    // [SGLBAL] the P affinity switches from `tuning_env` (process env stays unset)
    let cap = lookup("VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS")
        .map(|cap| super::pd_prefill_admit::cap_from_env(Some(&cap)))
        .transpose()?
        .flatten()
        .or(router.prefill_max_pending_tokens);
    if let Some(config) = VllmPDRouter::prefill_affinity(
        lookup,
        cap,
        ctx.policy_registry.get_prefill_policy().name(),
    )? {
        router.prefill_affinity = Some(config);
    }
    (router.decode_prefix, router.pd_tuning) = VllmPDRouter::decode_tuning(
        DecodePrefixConfig::from_env_with_switch(lookup).unwrap(),
        lookup,
        &ctx,
        KvConnector::Mooncake,
        decode_after_prefill,
    )?;
    Ok(Arc::new(router))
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

/// Mark every DP rank of `engine` in the router's decode pool (un)healthy.
pub(super) fn set_decode_healthy(router: &VllmPDRouter, engine: &FakeEngine, healthy: bool) {
    for worker in router.pd_router.worker_registry.get_decode_workers() {
        if worker.base_url() == engine.url {
            worker.set_healthy(healthy);
        }
    }
}

/// Hold `prefill`'s P leg, run `while_prefill_runs` while it is held, release,
/// and return the request's answer.
pub(super) async fn while_prefill_runs(
    router: &Arc<VllmPDRouter>,
    prefill: &Arc<FakeEngine>,
    session: Option<&'static str>,
    while_prefill_runs: impl FnOnce(),
) -> (StatusCode, String) {
    *prefill.hold_role.lock() = "P";
    prefill.hold.store(1, Ordering::SeqCst);
    let entered = prefill.entered.notified();
    let request = tokio::spawn({
        let router = router.clone();
        async move { send(&router, "inflight", session).await }
    });
    entered.await;
    while_prefill_runs();
    prefill.release.notify_one();
    request.await.unwrap()
}

// ---- [jwmc2.2] Mooncake sequential dispatch: D chosen after P returned ----

/// Whichever D the admission picked provisionally, the D leg goes to the D
/// that is live when P returns.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_decode_is_chosen_from_the_pool_live_when_prefill_returns() {
    for down_first in [true, false] {
        let (a, b, c) = (
            fake_engine("A").await,
            fake_engine("B").await,
            fake_engine("C").await,
        );
        let router = router(&[&a], &[&b, &c], Arc::new(ConsistentHashPolicy::new())).await;
        let (down, up) = if down_first { (&b, &c) } else { (&c, &b) };
        let (status, body) = while_prefill_runs(&router, &a, None, || {
            set_decode_healthy(&router, down, false)
        })
        .await;
        assert_eq!(
            (status, body.contains(&format!("\"{}\"", up.name))),
            (StatusCode::OK, true),
            "{body}"
        );
        assert!(down.legs.lock().is_empty(), "a D that left got a leg");
        let p_leg = a.legs.lock()[0].clone();
        let d_leg = up.legs.lock()[0].clone();
        assert_eq!((p_leg.role, d_leg.role), ("P", "D"));
        assert!(d_leg.remote_engine_id.unwrap().starts_with("eid-A-"));
        // P's request id names no decode; D's names the chosen one; same uuid.
        let p_id = p_leg.request_id.unwrap();
        let d_id = d_leg.request_id.unwrap();
        assert!(p_id.contains("___decode_addr_deferred_"), "{p_id}");
        let up_addr = up.url.trim_start_matches("http://");
        assert!(
            d_id.contains(&format!("___decode_addr_{up_addr}_")),
            "{d_id}"
        );
        assert_eq!(p_id.rsplit('_').next(), d_id.rsplit('_').next());
        assert!(router.pd_router.pd_load.snapshot().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decode_after_prefill_off_keeps_the_admission_pair() {
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let router = build_router(
        &[&a],
        &[&b],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(ConsistentHashPolicy::new()),
        false,
    )
    .await
    .unwrap();
    let (status, body) =
        while_prefill_runs(&router, &a, None, || set_decode_healthy(&router, &b, false)).await;
    assert_eq!(
        (status, body.contains("\"B\"")),
        (StatusCode::OK, true),
        "{body}"
    );
    let b_addr = b.url.trim_start_matches("http://");
    assert!(b.legs.lock()[0]
        .request_id
        .clone()
        .unwrap()
        .contains(&format!("___decode_addr_{b_addr}_")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_decode_503s_at_once_without_a_live_decode() {
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let router = router(&[&a], &[&b], Arc::new(ConsistentHashPolicy::new())).await;
    let (status, body) =
        while_prefill_runs(&router, &a, None, || set_decode_healthy(&router, &b, false)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(
        body.contains("No eligible decode worker after prefill"),
        "{body}"
    );
    assert_eq!(a.legs.lock().len(), 1);
    assert!(b.legs.lock().is_empty(), "the provisional D got a leg");
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deferred_decode_spreads_by_committed_legs_with_kv_aware() {
    let (a, b, c) = (
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
    );
    let router = build_router(
        &[&a],
        &[&b, &c],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
        true,
    )
    .await
    .expect("kv_aware D without session affinity");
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

/// Static pools never re-run a request: a D leg's 409 (verl's refusal or its
/// aborted answer with the tokens generated so far) reaches the client as is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decode_409_is_returned_once() {
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let router = router(&[&a], &[&b], Arc::new(ConsistentHashPolicy::new())).await;
    b.reject_decode.store(1, Ordering::SeqCst);
    assert_eq!(send(&router, "r", None).await.0, StatusCode::CONFLICT);
    assert_eq!((a.legs.lock().len(), b.legs.lock().len()), (1, 1));
    assert!(router.pd_router.pd_load.snapshot().is_empty());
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
) -> Arc<VllmPDRouter> {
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
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
    );
    let router = kv_aware_router(&[&a], &[&b, &c]).await;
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
async fn prefix_aware_decode_is_off_with_the_switch_or_without_kv_aware() {
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let ch = build_router(
        &[&a],
        &[&b],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(ConsistentHashPolicy::new()),
        true,
    )
    .await
    .unwrap();
    assert!(ch.decode_prefix.is_none());
    let no_dafterp = build_router(
        &[&a],
        &[&b],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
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
    env: &[(&str, &str)],
) -> Arc<VllmPDRouter> {
    build_router_env(
        prefill,
        decode,
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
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
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
        fake_engine("D").await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c, &d],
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

/// The long set follows the D pool: a long engine retired through the stock
/// `POST /remove_worker` (verl cell_health, one call per DP rank) leaves it,
/// the next long request takes a new long engine from the current pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_bucket_set_follows_a_removed_decode_engine() {
    let (a, b, c, d) = (
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
        fake_engine("D").await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c, &d],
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
    for rank in 0..DP {
        router.remove_worker(&format!("{}@{rank}", b.url));
    }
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
    assert_eq!(d_names(&[&d]).len(), 3);
    assert!(d_names(&[&b]).is_empty());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_bucket_falls_back_to_every_engine_when_the_long_engine_is_full() {
    let (a, b, c) = (
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
    );
    // 100 blocks a rank; a 5000-token prompt is 79 blocks: one per rank
    let router = tuned_router(
        &[&a],
        &[&b, &c],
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
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
        fake_engine("D").await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c, &d],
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
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c],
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
               "long_ctx_tokens": 120000, "long_engines": 3, "long_frac": 0.3,
               "kv_balance": false, "kv_balance_alpha": 0.5, "kv_balance_engine_beta": 0.5,
               "kv_balance_output_tokens": 0, "kv_balance_capacity_tokens": null,
               "kv_balance_rank_ref": "max"})
    );
    // refused whole: one bad key, unknown key, non-JSON, wrong type
    for bad in [
        r#"{"overlap_score_credit": 0.5, "long_ctx_tokens": 5}"#,
        r#"{"overlap_score_credit": 0.5, "credit": 1}"#,
        r#"{"long_mode": "on"}"#,
        r#"{"long_engines": 0}"#,
        r#"{"long_frac": 1.5}"#,
        r#"{"prefix_aware": "false"}"#,
        r#"{"kv_balance": 1}"#,
        r#"{"kv_balance": true, "kv_balance_alpha": 65}"#,
        r#"{"kv_balance_capacity_tokens": 0}"#,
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
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let with_api_key = tuned_router(&[&a], &[&b], &[("--api-key", "verl-pd")]).await;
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
    let open = tuned_router(&[&a], &[&b], &[]).await;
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
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(ConsistentHashPolicy::new()),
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
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(crate::policies::KvAwarePolicy::default()),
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
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
    );
    let router = tuned_router(
        &[&a],
        &[&b, &c],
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

// ---- [KVBAL] KV balance of the Decode choice after P ----

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kv_balance_keeps_new_legs_off_the_kv_heavy_rank_and_switches_at_runtime() {
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    // least committed legs as the base cost (prefix-aware off), balance on
    let router = tuned_router(
        &[&a],
        &[&b],
        &[
            ("VLLM_ROUTER_ADMIN_API_KEY", ADMIN_KEY),
            ("VLLM_ROUTER_DECODE_PREFIX_AWARE", "0"),
            ("VLLM_ROUTER_KV_BALANCE", "1"),
            ("VLLM_ROUTER_KV_BALANCE_ENGINE_BETA", "0"),
        ],
    )
    .await;
    // One held leg per rank of B: a 5000-token one first, then 300-token ones.
    *b.hold_role.lock() = "D";
    b.hold.store(DP, Ordering::SeqCst);
    let mut held = Vec::new();
    for i in 0..DP as u64 {
        let entered = b.entered.notified();
        let tokens = prompt(if i == 0 { 5000 } else { 300 }, i);
        held.push(tokio::spawn({
            let router = router.clone();
            async move { send_tokens(&router, &tokens, &format!("h{i}")).await }
        }));
        entered.await;
    }
    let legs = d_legs(&[&b]);
    let heavy = legs[0].1;
    let ranks: HashSet<Option<usize>> = legs.iter().map(|(_, rank)| *rank).collect();
    assert_eq!(ranks.len(), DP, "one held leg per rank: {legs:?}");
    // Every rank has one leg (a tie for kv_aware); the balance never picks the
    // rank holding 79 blocks against 5 elsewhere.
    clear_legs(&[&b]);
    for i in 0..DP as u64 {
        let (status, _) = send_tokens(&router, &prompt(300, 10 + i), &format!("on{i}")).await;
        assert_eq!(status, StatusCode::OK);
    }
    let on: Vec<Option<usize>> = d_legs(&[&b]).into_iter().map(|(_, r)| r).collect();
    assert_eq!(on.len(), DP);
    assert!(!on.contains(&heavy), "heavy rank {heavy:?} picked: {on:?}");
    // Off at runtime: kv_aware's rotating tie visits every rank once.
    let (status, body) = post_params(&router, Some(ADMIN_KEY), r#"{"kv_balance": false}"#).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    clear_legs(&[&b]);
    for i in 0..DP as u64 {
        let (status, _) = send_tokens(&router, &prompt(300, 20 + i), &format!("off{i}")).await;
        assert_eq!(status, StatusCode::OK);
    }
    let off: HashSet<Option<usize>> = d_legs(&[&b]).into_iter().map(|(_, r)| r).collect();
    assert_eq!(off.len(), DP, "{off:?}");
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
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}
