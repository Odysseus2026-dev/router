//! A P leg that fails on its connection before any response is resent once on
//! a new connection (sequential Mooncake dispatch: D is never sent before P
//! succeeded).

use super::dafterp_tests::{fake_engine, router, send, FakeEngine};
use super::*;
use crate::policies::ConsistentHashPolicy;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// What a raw engine does with a POST.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum OnPost {
    /// Close the connection without any response (a server that closed a
    /// pooled keep-alive connection, or reset it), for the first `n` POSTs.
    DropFirst(usize),
    /// Answer 503.
    Status503,
    /// Never answer; count the client's disconnect.
    HoldUntilDisconnect,
}

#[derive(Default)]
pub(super) struct RawStats {
    pub(super) posts: AtomicUsize,
    pub(super) disconnects: AtomicUsize,
    pub(super) bodies: parking_lot::Mutex<Vec<Value>>,
}

/// Read one HTTP/1 request (head and Content-Length body).
async fn read_request(stream: &mut tokio::net::TcpStream) -> Option<(String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..end]).to_string();
            let len = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())?
                })
                .unwrap_or(0);
            while buf.len() < end + 4 + len {
                let n = stream.read(&mut chunk).await.ok()?;
                if n == 0 {
                    return None;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            return Some((head, buf[end + 4..end + 4 + len].to_vec()));
        }
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

async fn reply(stream: &mut tokio::net::TcpStream, status: &str, body: &str) {
    let msg = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(msg.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// An engine on a raw socket: GETs (/health, /metrics) are answered, POSTs
/// follow `on_post`. Returns its URL and stats.
pub(super) async fn raw_engine(on_post: OnPost) -> (String, Arc<RawStats>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let stats = Arc::new(RawStats::default());
    let shared = stats.clone();
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let stats = shared.clone();
            tokio::spawn(async move {
                let Some((head, body)) = read_request(&mut stream).await else {
                    return;
                };
                if head.starts_with("GET /health") {
                    return reply(&mut stream, "200 OK", "{}").await;
                }
                if head.starts_with("GET") {
                    return reply(&mut stream, "404 Not Found", "{}").await;
                }
                let n = stats.posts.fetch_add(1, Ordering::SeqCst);
                stats
                    .bodies
                    .lock()
                    .push(serde_json::from_slice(&body).unwrap_or(Value::Null));
                match on_post {
                    OnPost::DropFirst(k) if n < k => drop(stream),
                    OnPost::DropFirst(_) => {
                        reply(&mut stream, "200 OK", r#"{"kv_transfer_params":{}}"#).await
                    }
                    OnPost::Status503 => reply(&mut stream, "503 Service Unavailable", "{}").await,
                    OnPost::HoldUntilDisconnect => {
                        let mut byte = [0u8; 1];
                        while matches!(stream.read(&mut byte).await, Ok(n) if n > 0) {}
                        stats.disconnects.fetch_add(1, Ordering::SeqCst);
                    }
                }
            });
        }
    });
    (url, stats)
}

/// A prefill whose HTTP server is `url` and whose bootstrap is `boot`'s.
fn prefill_at(url: &str, boot: &FakeEngine) -> Arc<FakeEngine> {
    Arc::new(FakeEngine {
        name: "P".into(),
        url: url.to_string(),
        boot_port: boot.boot_port,
        ..Default::default()
    })
}

fn transfer_ids(stats: &RawStats) -> Vec<String> {
    stats
        .bodies
        .lock()
        .iter()
        .map(|b| {
            b["kv_transfer_params"]["transfer_id"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_prefill_connection_is_resent_once() {
    let boot = fake_engine("P").await;
    let (p_url, p) = raw_engine(OnPost::DropFirst(1)).await;
    let d = fake_engine("D").await;
    let prefill = prefill_at(&p_url, &boot);
    let ch = Arc::new(ConsistentHashPolicy::new());
    let router = router(&[&prefill], &[&d], ch).await;
    let (status, body) = send(&router, "x", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(p.posts.load(Ordering::SeqCst), 2);
    let ids = transfer_ids(&p);
    assert_eq!(ids[0], ids[1], "the resend keeps the leg's transfer_id");
    let d_legs = d.legs.lock().clone();
    assert_eq!(d_legs.len(), 1);
    assert!(d_legs[0]
        .remote_engine_id
        .as_deref()
        .unwrap()
        .starts_with("eid-P-"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_status_from_prefill_is_not_resent() {
    let boot = fake_engine("P").await;
    let (p_url, p) = raw_engine(OnPost::Status503).await;
    let d = fake_engine("D").await;
    let prefill = prefill_at(&p_url, &boot);
    let router = router(&[&prefill], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    let (status, _) = send(&router, "x", None).await;
    assert!(status.is_server_error());
    assert_eq!(p.posts.load(Ordering::SeqCst), 1);
    // Sequential dispatch never sends D before P succeeded.
    assert!(d.legs.lock().is_empty());
}

#[tokio::test]
async fn only_connection_failures_count() {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(200))
        .build()
        .unwrap();
    let (drop_url, _) = raw_engine(OnPost::DropFirst(usize::MAX)).await;
    let err = client.post(&drop_url).body("{}").send().await.unwrap_err();
    assert!(is_connection_failure(&err), "{err:?}");
    let (hold_url, _) = raw_engine(OnPost::HoldUntilDisconnect).await;
    let err = client.post(&hold_url).body("{}").send().await.unwrap_err();
    assert!(err.is_timeout() && !is_connection_failure(&err), "{err:?}");
    let refused = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let err = client.post(&refused).body("{}").send().await.unwrap_err();
    assert!(is_connection_failure(&err), "{err:?}");
}

/// [S11-F2] The resend's log line names the leg's body request_id and
/// transfer_id (both repeated by the resend), so an engine-side duplicate can
/// be matched afterwards.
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
async fn s11_f2_prefill_resend_log_names_request_and_transfer_ids() {
    let captured = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(captured.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    tracing::callsite::rebuild_interest_cache();
    let boot = fake_engine("P").await;
    let (p_url, p) = raw_engine(OnPost::DropFirst(1)).await;
    let d = fake_engine("D").await;
    let prefill = prefill_at(&p_url, &boot);
    let router = router(&[&prefill], &[&d], Arc::new(ConsistentHashPolicy::new())).await;
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", "s".parse().unwrap());
    let response = router
        .route_transparent(
            Some(&headers),
            "/v1/completions",
            &Method::POST,
            json!({"model": "m", "prompt": "x", "max_tokens": 2, "request_id": "rid-s11-f2"}),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let tid = transfer_ids(&p)[0].clone();
    let log = String::from_utf8_lossy(&captured.0.lock()).into_owned();
    let line = log
        .lines()
        .find(|l| l.contains("resending once"))
        .unwrap_or_else(|| panic!("no resend line in {log}"));
    assert!(
        line.contains("rid-s11-f2") && line.contains(&tid),
        "the resend line must name request_id rid-s11-f2 and transfer_id {tid}: {line}"
    );
}
