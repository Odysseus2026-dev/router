//! [RSS 2026-12-22] The D reply of verl's `/inference/v1/generate` (R3 rows:
//! tens of MB) is relayed as it arrives instead of being collected whole, and
//! the leg JSON is freed once sent. Through the real router (static Mooncake
//! P/D, D chosen after P) against fake engines that answer the generate route:
//! every reply (200 with R3-sized rows, small 200, 409 with generated tokens,
//! 503 transport error) reaches the client byte for byte, both legs carry the
//! original prompt and sampling parameters (P: max_tokens 1), the D occupancy
//! is held until the client has read the relayed body and released after it,
//! and a D reply cut mid-body fails the client's read and still releases.

use super::dafterp_tests::{router, FakeEngine};
use super::*;
use crate::policies::ConsistentHashPolicy;
use axum::{
    extract::State,
    routing::{get, post},
};

/// What the fake D answers: status, body, and whether to cut the body after
/// its first half (Content-Length still announcing the whole).
#[derive(Clone)]
struct Reply {
    status: u16,
    body: Bytes,
    cut: bool,
}

#[derive(Default)]
struct Engine {
    /// The leg bodies received (P and D), as JSON.
    legs: parking_lot::Mutex<Vec<Value>>,
    reply: parking_lot::Mutex<Option<Reply>>,
}

async fn generate(State(e): State<Arc<Engine>>, axum::Json(body): axum::Json<Value>) -> Response {
    let is_p = body["kv_transfer_params"]["do_remote_decode"] == true;
    e.legs.lock().push(body);
    if is_p {
        return axum::Json(json!({"kv_transfer_params": {}})).into_response();
    }
    let reply = e.reply.lock().clone().expect("a D reply is configured");
    let len = reply.body.len();
    let stream: futures_util::stream::BoxStream<'static, Result<Bytes, std::io::Error>> = if reply
        .cut
    {
        let half = reply.body.slice(..len / 2);
        futures_util::stream::iter([Ok(half), Err(std::io::Error::other("engine died"))]).boxed()
    } else {
        // several chunks, like a large uvicorn answer read off the socket
        let chunks: Vec<_> = (0..len)
            .step_by(1 << 20)
            .map(|at| Ok(reply.body.slice(at..(at + (1 << 20)).min(len))))
            .collect();
        futures_util::stream::iter(chunks).boxed()
    };
    Response::builder()
        .status(reply.status)
        .header("content-type", "application/json")
        .header("content-length", len)
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn boot() -> Response {
    let ranks: serde_json::Map<String, Value> = (0..4)
        .map(|r| (r.to_string(), json!({"engine_id": format!("eid-rss-{r}")})))
        .collect();
    axum::Json(Value::Object(ranks)).into_response()
}

async fn engine(name: &str) -> (Arc<FakeEngine>, Arc<Engine>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let boot_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let state = Arc::new(Engine::default());
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/inference/v1/generate", post(generate))
        .with_state(state.clone());
    let fake = Arc::new(FakeEngine {
        name: name.to_string(),
        url: format!("http://{}", listener.local_addr().unwrap()),
        boot_port: boot_listener.local_addr().unwrap().port(),
        ..Default::default()
    });
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let boot_app = axum::Router::new().route("/query", get(boot));
    tokio::spawn(async move { axum::serve(boot_listener, boot_app).await.unwrap() });
    (fake, state)
}

/// verl's request body (pd_http.encode_request): token ids, sampling params,
/// stream false, the verl block.
fn verl_request(tokens: usize) -> Value {
    json!({
        "request_id": "rid-1",
        "token_ids": (0..tokens as u32).map(|t| t * 7 % 151_000).collect::<Vec<u32>>(),
        "sampling_params": {"max_tokens": 4096, "temperature": 1.0, "logprobs": 0},
        "stream": false,
        "verl": {"session_id": "sess-1", "priority": 0, "kwargs": {}},
    })
}

/// A verl answer body: `{"verl_pd_output": "<base64>"}` of `n` payload bytes.
fn verl_answer(key: &str, n: usize, extra: &str) -> Bytes {
    let mut body = format!("{{\"{key}\":\"").into_bytes();
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    body.extend((0..n).map(|i| alphabet[(i * 31 + i / 7) % 64]));
    body.extend_from_slice(format!("\"{extra}}}").as_bytes());
    Bytes::from(body)
}

async fn send_generate(router: &VllmPDRouter, request: Value) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", "sess-1".parse().unwrap());
    router
        .route_transparent(
            Some(&headers),
            "/inference/v1/generate",
            &Method::POST,
            request,
        )
        .await
}

fn decode_load(router: &VllmPDRouter) -> usize {
    router
        .pd_router
        .pd_load
        .snapshot()
        .iter()
        .filter(|((stage, _), _)| *stage == super::super::pd_types::Stage::Decode)
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_replies_reach_the_client_byte_for_byte() {
    let (p, p_state) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = router(&[&p], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    let replies = [
        // R3-sized answer: above the 8 MiB rewrite limit, below the 64 MiB buffer
        (
            "r3_rows_12MiB",
            200,
            verl_answer("verl_pd_output", 12 << 20, ""),
        ),
        ("small", 200, verl_answer("verl_pd_output", 1000, "")),
        (
            "conflict_with_tokens",
            409,
            verl_answer(
                "verl_pd_aborted",
                3 << 20,
                ",\"verl_pd_generated_tokens\":17",
            ),
        ),
        (
            "transport_error",
            503,
            Bytes::from_static(b"{\"verl_pd_transport_error\":true,\"error\":\"KV load failed\"}"),
        ),
    ];
    for (name, status, body) in replies {
        *d_state.reply.lock() = Some(Reply {
            status,
            body: body.clone(),
            cut: false,
        });
        let request = verl_request(100_000);
        let response = send_generate(&router, request.clone()).await;
        assert_eq!(response.status().as_u16(), status, "{name}");
        let relayed = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(relayed == body, "{name}: the relayed body differs");
        assert_eq!(decode_load(&router), 0, "{name}: D occupancy not released");
        // both legs carry the original prompt; P the prefill sampling params,
        // D the original ones; only kv_transfer_params is added
        let p_leg = p_state.legs.lock().pop().unwrap();
        let d_leg = d_state.legs.lock().pop().unwrap();
        for (leg, role) in [(&p_leg, "P"), (&d_leg, "D")] {
            assert_eq!(leg["token_ids"], request["token_ids"], "{name} {role}");
            assert_eq!(leg["verl"], request["verl"], "{name} {role}");
            assert_eq!(leg["request_id"], request["request_id"], "{name} {role}");
        }
        assert_eq!(p_leg["sampling_params"]["max_tokens"], 1, "{name}");
        let mut expected_d = request.clone();
        expected_d["kv_transfer_params"] = d_leg["kv_transfer_params"].clone();
        assert_eq!(
            d_leg, expected_d,
            "{name}: the D leg is the original + kv_transfer_params"
        );
        assert_eq!(
            d_leg["kv_transfer_params"]["do_remote_prefill"], true,
            "{name}"
        );
        assert!(d_leg["kv_transfer_params"]["remote_engine_id"]
            .as_str()
            .is_some_and(|eid| eid.starts_with("eid-rss-")));
    }
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

/// The relayed R3 answer keeps D occupied until the client has read it (as
/// answers above 64 MiB always did), then releases it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relayed_generate_reply_holds_decode_until_read() {
    let (p, _) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = router(&[&p], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    let body = verl_answer("verl_pd_output", 12 << 20, "");
    *d_state.reply.lock() = Some(Reply {
        status: 200,
        body: body.clone(),
        cut: false,
    });
    let response = send_generate(&router, verl_request(1000)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        decode_load(&router),
        1,
        "D released before the client read the reply"
    );
    let relayed = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(relayed == body);
    assert_eq!(decode_load(&router), 0);
    // a client that drops the reply unread releases D too
    let response = send_generate(&router, verl_request(1000)).await;
    assert_eq!(decode_load(&router), 1);
    drop(response);
    assert_eq!(decode_load(&router), 0);
}

/// A D reply cut mid-body: the client's read fails (it is never taken for a
/// complete answer) and D is released.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cut_generate_reply_fails_the_read_and_releases_decode() {
    let (p, _) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = router(&[&p], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    *d_state.reply.lock() = Some(Reply {
        status: 200,
        body: verl_answer("verl_pd_output", 12 << 20, ""),
        cut: true,
    });
    let response = send_generate(&router, verl_request(1000)).await;
    let read = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    assert!(read.is_err(), "a cut reply must not read as complete");
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

/// [PD-VL 2026-12-25] An image-bearing verl request through the server's
/// typed body (`InferenceGenerateRequest`, `verl` kept by its flattened
/// fields) and the router: both legs carry `verl.prompt_len` and the image
/// payload `verl.kwargs.pd_mm` unchanged (P re-decodes the images for
/// prefill, D for its own multimodal layout); P differs from the original
/// only by the prefill sampling params, `stream` and `kv_transfer_params`; D
/// is the original + `kv_transfer_params`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vl_generate_legs_keep_prompt_len_and_pd_mm() {
    let (p, p_state) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = router(&[&p], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    *d_state.reply.lock() = Some(Reply {
        status: 200,
        body: verl_answer("verl_pd_output", 1000, ""),
        cut: false,
    });
    let mut request = verl_request(1000);
    let pd_mm = json!({
        "v": 1,
        "raw": ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg=="],
        "transparency": [false],
        "sha1": ["3f1c3e8f0e6d2d1e1d8b9f6a0c7f8e9d0a1b2c3d"],
        "prompt_len": 2027,
    });
    request["verl"]["prompt_len"] = json!(2027);
    request["verl"]["kwargs"]["pd_mm"] = pd_mm.clone();
    let typed: crate::protocols::spec::InferenceGenerateRequest =
        serde_json::from_value(request.clone()).unwrap();
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", "sess-1".parse().unwrap());
    let response = router
        .route_inference_generate(Some(&headers), &typed, None)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let p_leg = p_state.legs.lock().pop().unwrap();
    let d_leg = d_state.legs.lock().pop().unwrap();
    for (leg, role) in [(&p_leg, "P"), (&d_leg, "D")] {
        assert_eq!(leg["verl"], request["verl"], "{role}");
        assert_eq!(leg["verl"]["prompt_len"], 2027, "{role}");
        assert_eq!(leg["verl"]["kwargs"]["pd_mm"], pd_mm, "{role}");
        assert_eq!(leg["token_ids"], request["token_ids"], "{role}");
    }
    let mut expected_p = request.clone();
    expected_p["sampling_params"]["max_tokens"] = json!(1);
    expected_p["sampling_params"]["min_tokens"] = json!(1);
    expected_p["kv_transfer_params"] = p_leg["kv_transfer_params"].clone();
    assert_eq!(p_leg, expected_p, "P: original + prefill params");
    let mut expected_d = request.clone();
    expected_d["kv_transfer_params"] = d_leg["kv_transfer_params"].clone();
    assert_eq!(d_leg, expected_d, "D: original + kv_transfer_params");
    // the concurrent (NIXL / MoRI-IO write) P body is built the same way
    let p_body = VllmPDRouter::prepare_prefill_request(request.clone(), "/inference/v1/generate");
    assert_eq!(p_body["verl"], request["verl"]);
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}
