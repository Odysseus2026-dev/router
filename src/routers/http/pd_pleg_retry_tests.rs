//! A P leg that fails on its connection before any response is resent once on
//! a new connection; when the P leg fails for good, the D leg is dropped at
//! once (its engine sees the disconnect) instead of waiting for the KV.

use super::membership_tests::{fake_engine, router, send, FakeEngine};
use super::*;
use crate::policies::ConsistentHashPolicy;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// What a raw engine does with a POST.
#[derive(Clone, Copy, PartialEq)]
enum OnPost {
    /// Close the connection without any response (a server that closed a
    /// pooled keep-alive connection, or reset it), for the first `n` POSTs.
    DropFirst(usize),
    /// Answer 503.
    Status503,
    /// Never answer; count the client's disconnect.
    HoldUntilDisconnect,
}

#[derive(Default)]
struct RawStats {
    posts: AtomicUsize,
    disconnects: AtomicUsize,
    bodies: parking_lot::Mutex<Vec<Value>>,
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
async fn raw_engine(on_post: OnPost) -> (String, Arc<RawStats>) {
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
async fn dropped_prefill_connection_is_resent_once_in_both_dispatch_modes() {
    for concurrent in [false, true] {
        let boot = fake_engine("P", true).await;
        let (p_url, p) = raw_engine(OnPost::DropFirst(1)).await;
        let d = fake_engine("D", true).await;
        let prefill = prefill_at(&p_url, &boot);
        let ch = Arc::new(ConsistentHashPolicy::new());
        let router = router(&[&prefill], &[&d], &[], ch, false, concurrent).await;
        let (status, body) = send(&router, "x", None).await;
        assert_eq!(status, StatusCode::OK, "concurrent={concurrent}: {body}");
        assert_eq!(p.posts.load(Ordering::SeqCst), 2);
        let ids = transfer_ids(&p);
        assert_eq!(ids[0], ids[1], "the resend keeps the transfer D waits for");
        let d_legs = d.legs.lock().clone();
        assert_eq!(d_legs.len(), 1, "concurrent={concurrent}");
        assert!(d_legs[0]
            .remote_engine_id
            .as_deref()
            .unwrap()
            .starts_with("eid-P-"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_status_from_prefill_is_not_resent() {
    let boot = fake_engine("P", true).await;
    let (p_url, p) = raw_engine(OnPost::Status503).await;
    let d = fake_engine("D", true).await;
    let prefill = prefill_at(&p_url, &boot);
    let router = router(
        &[&prefill],
        &[&d],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        false,
        false,
    )
    .await;
    let (status, _) = send(&router, "x", None).await;
    assert!(status.is_server_error());
    assert_eq!(p.posts.load(Ordering::SeqCst), 1);
    // Sequential dispatch never sends D before P succeeded.
    assert!(d.legs.lock().is_empty());
}

/// Concurrent Mooncake dispatch: P fails on its connection twice (the resend
/// too). The client gets the error at once and D's engine sees its
/// connection closed, well before any KV timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_prefill_drops_the_waiting_decode_leg_at_once() {
    let boot = fake_engine("P", true).await;
    let (p_url, p) = raw_engine(OnPost::DropFirst(usize::MAX)).await;
    let (d_url, d) = raw_engine(OnPost::HoldUntilDisconnect).await;
    let prefill = prefill_at(&p_url, &boot);
    let decode = Arc::new(FakeEngine {
        name: "D".into(),
        url: d_url,
        ..Default::default()
    });
    let router = router(
        &[&prefill],
        &[&decode],
        &[],
        Arc::new(ConsistentHashPolicy::new()),
        false,
        true,
    )
    .await;
    let started = std::time::Instant::now();
    let (status, _) =
        tokio::time::timeout(std::time::Duration::from_secs(10), send(&router, "x", None))
            .await
            .expect("a failed P must not wait for D");
    assert!(status.is_server_error());
    assert_eq!(
        p.posts.load(Ordering::SeqCst),
        2,
        "one resend, then give up"
    );
    for _ in 0..100 {
        if d.disconnects.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(d.posts.load(Ordering::SeqCst), 1);
    assert_eq!(
        d.disconnects.load(Ordering::SeqCst),
        1,
        "D's connection must be closed"
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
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
