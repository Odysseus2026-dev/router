//! [PD-VL 2026-12-25] Length accounting of image-bearing verl requests: the
//! request's `token_ids` keep one placeholder per image, `verl.prompt_len` is
//! the expanded prompt the engines prefill. Every length / load count of the
//! router (PADMIT leg tokens, D prompt blocks, the KV-balance / intra-engine
//! prompt tokens, the D leg lease and the long-context choice) uses the
//! expanded length; the prefix hashes stay on `token_ids`. Without
//! `verl.prompt_len` every count is the `token_ids` count, as before.

use super::super::pd_types::{PdLoadSample, Stage};
use super::dafterp_tests::{build_router_env, fake_engine, FakeEngine};
use super::*;
use crate::policies::{ConsistentHashPolicy, KvAwarePolicy};
use std::sync::atomic::Ordering;

/// A verl request of `raw` unexpanded token ids (unique to `seed`), with the
/// image payload in `verl.kwargs.pd_mm` and the expanded `verl.prompt_len`.
fn vl_request(raw: u64, seed: u64, prompt_len: Option<u64>) -> Value {
    let mut verl = json!({
        "session_id": format!("s{seed}"),
        "kwargs": {"pd_mm": {"v": 1, "raw": ["aW1n"], "transparency": [false],
                             "sha1": ["0"], "prompt_len": prompt_len}},
    });
    if let Some(len) = prompt_len {
        verl["prompt_len"] = json!(len);
    }
    json!({
        "model": "m",
        "prompt": "x",
        "token_ids": (0..raw).map(|i| seed * 1_000_000 + i).collect::<Vec<u64>>(),
        "max_tokens": 2,
        "verl": verl,
    })
}

async fn send(router: &VllmPDRouter, request: Value) -> StatusCode {
    let mut headers = HeaderMap::new();
    let session = request["verl"]["session_id"].as_str().unwrap().to_string();
    headers.insert("x-session-id", session.parse().unwrap());
    let response = router
        .route_transparent(Some(&headers), "/v1/completions", &Method::POST, request)
        .await;
    let status = response.status();
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    status
}

/// Hold `engine`'s next `role` leg of `request`, run `check` while it is
/// held, then release it and return the request's status.
async fn while_held(
    router: &Arc<VllmPDRouter>,
    engine: &Arc<FakeEngine>,
    role: &'static str,
    request: Value,
    check: impl FnOnce(),
) -> StatusCode {
    *engine.hold_role.lock() = role;
    engine.hold.store(1, Ordering::SeqCst);
    let entered = engine.entered.notified();
    let task = tokio::spawn({
        let router = router.clone();
        async move { send(&router, request).await }
    });
    entered.await;
    check();
    engine.release.notify_one();
    task.await.unwrap()
}

fn stage_load(router: &VllmPDRouter, stage: Stage) -> PdLoadSample {
    let loads: Vec<_> = router
        .pd_router
        .pd_load
        .snapshot()
        .into_iter()
        .filter(|((s, _), _)| *s == stage)
        .map(|(_, load)| load)
        .collect();
    assert_eq!(loads.len(), 1, "one {stage:?} rank holds the leg");
    loads[0]
}

/// D after P with KV balance and the intra-engine balance on: the D ledger's
/// prompt blocks and prompt tokens and the D leg lease are the expanded
/// prompt's (1000 raw ids, 5000 expanded); a text request keeps its count.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vl_decode_blocks_balance_tokens_and_leg_lease_use_prompt_len() {
    let (a, b) = (fake_engine("A").await, fake_engine("B").await);
    let router = build_router_env(
        &[&a],
        &[&b],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(KvAwarePolicy::default()),
        true,
        &[
            ("VLLM_ROUTER_KV_BALANCE", "1"),
            ("VLLM_ROUTER_PD_INTRA_ENGINE_BALANCE", "1"),
        ],
    )
    .await
    .unwrap();
    let tuning = router.pd_tuning.clone().unwrap();
    assert!(tuning.params().kv_balance.intra_engine);
    let bs = tuning.block_size() as u64;
    for (seed, prompt_len, expected) in [(1, Some(5000), 5000), (2, None, 1000)] {
        let status = while_held(&router, &b, "D", vl_request(1000, seed, prompt_len), || {
            let load = stage_load(&router, Stage::Decode);
            assert_eq!(load.decode_prompt_tokens, expected, "{prompt_len:?}");
            assert_eq!(load.decode_blocks, expected.div_ceil(bs), "{prompt_len:?}");
            let view = tuning.engine_view(1);
            assert_eq!(view[&b.url].max_tokens, expected, "{prompt_len:?}");
        })
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    assert!(router.pd_router.pd_load.snapshot().is_empty());
    assert!(tuning.engine_view(1).is_empty());
}

/// The long-context D choice (`bucket`, 4096 tokens, 1 long engine) reads
/// the expanded length: 100 raw ids expanding to 5000 go to the long engine,
/// the same ids without `verl.prompt_len` do not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vl_long_context_choice_uses_prompt_len() {
    let (a, b, c, d) = (
        fake_engine("A").await,
        fake_engine("B").await,
        fake_engine("C").await,
        fake_engine("D").await,
    );
    let router = build_router_env(
        &[&a],
        &[&b, &c, &d],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(KvAwarePolicy::default()),
        true,
        &[
            ("VLLM_ROUTER_DECODE_LONG_MODE", "bucket"),
            ("VLLM_ROUTER_DECODE_LONG_CTX_TOKENS", "4096"),
            ("VLLM_ROUTER_DECODE_LONG_ENGINES", "1"),
        ],
    )
    .await
    .unwrap();
    let d_legs = |e: &FakeEngine| e.legs.lock().iter().filter(|l| l.role == "D").count();
    for i in 0..4 {
        assert_eq!(
            send(&router, vl_request(100, 10 + i, Some(5000))).await,
            StatusCode::OK
        );
        assert_eq!(
            send(&router, vl_request(100, 20 + i, None)).await,
            StatusCode::OK
        );
    }
    let tuning = router.pd_tuning.clone().unwrap();
    assert_eq!(tuning.long_set(), vec![b.url.clone()]);
    assert_eq!(
        d_legs(&b),
        4,
        "every expanded-long request on the long engine"
    );
    assert_eq!(d_legs(&c) + d_legs(&d), 4, "no short one");
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

/// PADMIT (cap 1000) counts a leg's expanded tokens: 900 + 200 expanded
/// overflows the pinned rank although the raw ids (100 + 100) fit, and the
/// pinned rank's pending prefill tokens are the expanded 900.
#[tokio::test]
async fn vl_prefill_admission_counts_the_expanded_leg_tokens() {
    use crate::policies::StickyLeastLoadedPolicy;
    let ctx = Arc::new(
        crate::server::AppContext::new(
            crate::config::RouterConfig::default(),
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap(),
    );
    ctx.policy_registry
        .set_prefill_policy(Arc::new(StickyLeastLoadedPolicy::new()));
    ctx.policy_registry
        .set_decode_policy(Arc::new(StickyLeastLoadedPolicy::new()));
    let mut router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
    router.prefill_max_pending_tokens = Some(1000);
    let prefill: Vec<Arc<dyn Worker>> = (0..2)
        .map(|rank| {
            Arc::new(DPAwareWorker::new(
                "http://prefill".into(),
                rank,
                2,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )) as Arc<dyn Worker>
        })
        .collect();
    let decode = [
        Arc::new(BasicWorker::new("http://decode".into(), WorkerType::Decode)) as Arc<dyn Worker>,
    ];
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", "s".parse().unwrap());
    let admit = |prompt_len: Option<u64>| {
        let mut request = json!({"model": "m", "token_ids": vec![1; 100]});
        if let Some(len) = prompt_len {
            request["verl"] = json!({"prompt_len": len});
        }
        let (router, decode, prefill, headers) = (&router, &decode, &prefill, &headers);
        async move {
            let (selection, attempt) = router
                .admit_pair(
                    prefill,
                    decode,
                    &request,
                    "/v1/completions",
                    Some(headers),
                    true,
                )
                .await
                .unwrap();
            (selection.prefill, attempt)
        }
    };
    let (pinned, first) = admit(Some(900)).await;
    assert_eq!(pinned.new_prefill_tokens, Some(900));
    let pending = router.pd_router.pd_load.snapshot()[&(Stage::Prefill, pinned.endpoint.clone())]
        .active_prefill_tokens;
    assert_eq!(pending, 900);
    let (raw_fits, raw) = admit(None).await;
    assert_eq!(
        (raw_fits.worker_index, raw_fits.new_prefill_tokens),
        (pinned.worker_index, Some(100)),
        "text: 900 + 100 fits"
    );
    drop(raw);
    let (second, second_attempt) = admit(Some(200)).await;
    assert_ne!(
        second.worker_index, pinned.worker_index,
        "900 + 200 expanded > 1000: this leg overflows"
    );
    assert_eq!(second.new_prefill_tokens, Some(200));
    drop((first, second_attempt));
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}
