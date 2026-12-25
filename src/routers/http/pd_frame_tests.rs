//! [V2-WIRE 2026-12-25] verl's binary frame through the real router (static Mooncake P/D, D
//! chosen after P) against fake engines that record each leg's raw body: both legs are frames
//! whose payload (token ids, image blobs) is the client's byte for byte and whose header is
//! exactly the header the JSON path sends for the same request (P: prefill sampling params +
//! kv_transfer_params; D: original + kv_transfer_params); the D answer is relayed unchanged;
//! the D prefix inputs read the frame's ids (same D choice as JSON); a dispatch without the
//! D chosen after P answers 415 and sends nothing; a malformed frame is a 400.

use super::dafterp_tests::{build_router, router, FakeEngine};
use super::pd_frame::{self, FRAME_KEY, FRAME_MEDIA};
use super::*;
use crate::policies::ConsistentHashPolicy;
use axum::{
    extract::State,
    routing::{get, post},
};

#[derive(Default)]
struct Engine {
    /// (content type, raw body) of each leg received
    legs: parking_lot::Mutex<Vec<(String, Bytes)>>,
}

const ANSWER: &[u8] = b"\x80\x04answer-pickle-bytes";

async fn generate(
    State(e): State<Arc<Engine>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctype = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let header: Value = if ctype == FRAME_MEDIA {
        pd_frame::parse(body.clone()).expect("a well-formed frame leg").0
    } else {
        serde_json::from_slice(&body).unwrap()
    };
    e.legs.lock().push((ctype, body));
    if header["kv_transfer_params"]["do_remote_decode"] == true {
        return axum::Json(json!({"kv_transfer_params": {}})).into_response();
    }
    Response::builder()
        .header("content-type", "application/x-verl-pickle")
        .body(Body::from(ANSWER))
        .unwrap()
}

async fn boot() -> Response {
    let ranks: serde_json::Map<String, Value> = (0..4)
        .map(|r| (r.to_string(), json!({"engine_id": format!("eid-frame-{r}")})))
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
        .layer(axum::extract::DefaultBodyLimit::disable())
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

/// verl's JSON request (pd_http.encode_request) with `n` ids and, optionally, images.
fn verl_request(n: usize, images: &[&str]) -> Value {
    let mut request = json!({
        "request_id": "rid-1",
        "token_ids": (0..n as u32).map(|t| t * 7 % 151_000).collect::<Vec<u32>>(),
        "sampling_params": {"max_tokens": 4096, "min_tokens": 3, "temperature": 1.0, "logprobs": 0},
        "stream": false,
        "verl": {"session_id": "sess-1", "priority": 0, "kwargs": {}, "answer": "pickle",
                 "prompt_len": n + 100 * images.len()},
    });
    if !images.is_empty() {
        request["verl"]["kwargs"]["pd_mm"] = json!({
            "v": 1, "raw": images, "transparency": vec!["convert_rgb"; images.len()],
            "sha1": vec!["0"; images.len()], "prompt_len": n + 100 * images.len()});
    }
    request
}

/// The frame verl's pd_http.encode_frame makes of `request`.
fn verl_frame(request: &Value) -> (Bytes, Bytes) {
    let mut header = request.clone();
    let ids = header.as_object_mut().unwrap().remove("token_ids").unwrap();
    let mut payload: Vec<u8> = ids
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|t| (t.as_i64().unwrap() as i32).to_le_bytes())
        .collect();
    let mut lens = vec![];
    let mm = header
        .pointer_mut("/verl/kwargs/pd_mm")
        .and_then(Value::as_object_mut);
    if let Some(mm) = mm {
        for raw in mm.remove("raw").unwrap().as_array().unwrap() {
            let raw = raw.as_str().unwrap().as_bytes();
            lens.push(raw.len());
            payload.extend_from_slice(raw);
        }
    }
    header[FRAME_KEY] = json!({"n_tokens": ids.as_array().unwrap().len(), "mm_raw": lens});
    let head = serde_json::to_vec(&header).unwrap();
    let mut body = pd_frame::FRAME_MAGIC.to_vec();
    body.extend_from_slice(&(head.len() as u32).to_le_bytes());
    body.extend_from_slice(&head);
    body.extend_from_slice(&payload);
    (Bytes::from(body), Bytes::from(payload))
}

fn session_headers(frame: bool) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", "sess-1".parse().unwrap());
    if frame {
        headers.insert("content-type", FRAME_MEDIA.parse().unwrap());
    }
    headers
}

/// A frame leg's header as the JSON leg it stands for: the frame key dropped, the payload's
/// ids (and image blobs) put back.
fn as_json_leg(body: &Bytes) -> Value {
    let (mut header, frame) = pd_frame::parse(body.clone()).unwrap();
    let fr = header.as_object_mut().unwrap().remove(FRAME_KEY).unwrap();
    let n = fr["n_tokens"].as_u64().unwrap() as usize;
    let payload = body.slice(8 + u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize..);
    header["token_ids"] = json!(frame.token_ids().unwrap());
    let mut pos = 4 * n;
    let lens: Vec<usize> = fr["mm_raw"].as_array().unwrap().iter().map(|l| l.as_u64().unwrap() as usize).collect();
    if !lens.is_empty() {
        let raw: Vec<String> = lens
            .iter()
            .map(|&l| {
                let s = String::from_utf8(payload[pos..pos + l].to_vec()).unwrap();
                pos += l;
                s
            })
            .collect();
        header["verl"]["kwargs"]["pd_mm"]["raw"] = json!(raw);
    }
    header
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frame_legs_carry_the_payload_unchanged_and_the_json_headers() {
    let (p, p_state) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = router(&[&p], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    let images = ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB", "R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw=="];
    for (n, imgs) in [(100_000, &images[..0]), (3000, &images[..]), (0, &images[..0])] {
        let request = verl_request(n, imgs);
        // the JSON path of the same request (the reference legs)
        let response = router
            .route_transparent(Some(&session_headers(false)), "/inference/v1/generate", &Method::POST, request.clone())
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let (_, p_json) = p_state.legs.lock().pop().unwrap();
        let (_, d_json) = d_state.legs.lock().pop().unwrap();
        let p_json: Value = serde_json::from_slice(&p_json).unwrap();
        let d_json: Value = serde_json::from_slice(&d_json).unwrap();

        let (body, payload) = verl_frame(&request);
        let response = router
            .route_inference_generate_frame(Some(&session_headers(true)), body)
            .await;
        assert_eq!(response.status(), StatusCode::OK, "n={n}");
        let answer = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&answer[..], ANSWER, "the D answer is relayed unchanged");
        let (p_ctype, p_frame) = p_state.legs.lock().pop().unwrap();
        let (d_ctype, d_frame) = d_state.legs.lock().pop().unwrap();
        assert_eq!((p_ctype.as_str(), d_ctype.as_str()), (FRAME_MEDIA, FRAME_MEDIA));
        for leg in [&p_frame, &d_frame] {
            assert!(leg.ends_with(&payload), "n={n}: the payload is forwarded byte for byte");
        }
        let mut p_leg = as_json_leg(&p_frame);
        let mut d_leg = as_json_leg(&d_frame);
        // transfer ids are fresh per request: same parameter names, the rest equal
        for (leg, reference) in [(&mut p_leg, &p_json), (&mut d_leg, &d_json)] {
            let keys = |v: &Value| {
                v["kv_transfer_params"]
                    .as_object()
                    .map(|o| o.keys().cloned().collect::<Vec<_>>())
            };
            assert_eq!(keys(leg), keys(reference), "n={n}");
            assert!(keys(leg).is_some_and(|k| !k.is_empty()), "n={n}");
            leg["kv_transfer_params"] = reference["kv_transfer_params"].clone();
        }
        assert_eq!(p_leg, p_json, "n={n}: P frame = the JSON P leg");
        assert_eq!(d_leg, d_json, "n={n}: D frame = the JSON D leg");
        assert_eq!(p_leg["sampling_params"]["max_tokens"], 1);
        assert_eq!(d_leg["sampling_params"], request["sampling_params"]);
    }
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frame_without_d_after_p_is_415_and_sends_nothing() {
    let (p, p_state) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = build_router(
        &[&p],
        &[&d],
        Arc::new(ConsistentHashPolicy::new()),
        Arc::new(ConsistentHashPolicy::new()),
        false,
    )
    .await
    .unwrap();
    let (body, _) = verl_frame(&verl_request(1000, &[]));
    let response = router
        .route_inference_generate_frame(Some(&session_headers(true)), body)
        .await;
    assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(p_state.legs.lock().is_empty() && d_state.legs.lock().is_empty());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_frame_is_400_and_sends_nothing() {
    let (p, p_state) = engine("P").await;
    let (d, d_state) = engine("D").await;
    let router = router(&[&p], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    let (body, _) = verl_frame(&verl_request(1000, &[]));
    for bad in [body.slice(..body.len() - 1), Bytes::from_static(b"{\"token_ids\":[1]}")] {
        let response = router
            .route_inference_generate_frame(Some(&session_headers(true)), bad)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
    assert!(p_state.legs.lock().is_empty() && d_state.legs.lock().is_empty());
    assert!(router.pd_router.pd_load.snapshot().is_empty());
}
