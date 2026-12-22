//! [DFRESH 2026-12-11] Every D leg goes out on a new, unpooled connection.
//!
//! The live failure: a D engine's HTTP server (uvicorn keep-alive 5 s) closed
//! a keep-alive connection it considered idle while the router (pool idle
//! timeout 2 s, but its clock starts only after it finished reading a 100+ MB
//! R3 response) had just reused it for the next D leg; the unread request was
//! discarded with a RST and the router answered 500 "Decode request failed
//! ... Connection reset by peer". The engine below reproduces that race
//! deterministically: it answers the first request of a connection with a
//! keep-alive response and drops any later POST on the same connection
//! unanswered.

use super::dafterp_tests::{fake_engine, router, send, FakeEngine};
use super::*;
use crate::policies::ConsistentHashPolicy;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Default)]
struct KeepAliveStats {
    /// POSTs answered (each the first POST of its connection).
    answered: AtomicUsize,
    /// POSTs that arrived on a reused connection (dropped unanswered).
    reused: AtomicUsize,
}

/// Read one HTTP/1 request (head and Content-Length body).
async fn read_request(stream: &mut tokio::net::TcpStream) -> Option<String> {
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
            return Some(head);
        }
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

/// A keep-alive response (no `Connection: close`): the client may pool it.
async fn reply_keep_alive(stream: &mut tokio::net::TcpStream, body: &str) -> bool {
    let msg = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(msg.as_bytes()).await.is_ok()
}

/// A D engine whose server closes a reused connection without reading the
/// request (what the uvicorn idle close does to a request it never read).
async fn idle_closing_decode() -> (String, Arc<KeepAliveStats>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let stats = Arc::new(KeepAliveStats::default());
    let shared = stats.clone();
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let stats = shared.clone();
            tokio::spawn(async move {
                let mut posts_here = 0usize;
                while let Some(head) = read_request(&mut stream).await {
                    if head.starts_with("GET") {
                        if !reply_keep_alive(&mut stream, "{}").await {
                            return;
                        }
                        continue;
                    }
                    posts_here += 1;
                    if posts_here > 1 {
                        stats.reused.fetch_add(1, Ordering::SeqCst);
                        return; // dropped unanswered: the client sees the connection fail
                    }
                    stats.answered.fetch_add(1, Ordering::SeqCst);
                    if !reply_keep_alive(&mut stream, r#"{"choices":[{"text":"D","index":0}]}"#)
                        .await
                    {
                        return;
                    }
                }
            });
        }
    });
    (url, stats)
}

/// The stub reproduces the race: a pooled client's second request reuses the
/// connection and fails on it; the router's unpooled client never does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pooled_reuse_fails_on_an_idle_closing_engine_fresh_does_not() {
    let (d_url, d) = idle_closing_decode().await;
    let pooled = reqwest::Client::new();
    let post = |client: &reqwest::Client| client.post(format!("{d_url}/v1/completions")).body("{}");
    let first = post(&pooled).send().await.unwrap();
    assert_eq!(first.status(), reqwest::StatusCode::OK);
    first.bytes().await.unwrap();
    let err = post(&pooled).send().await.unwrap_err();
    assert!(is_connection_failure(&err), "{err:?}");
    assert_eq!(d.reused.load(Ordering::SeqCst), 1);

    let p = fake_engine("P").await;
    let decode = Arc::new(FakeEngine {
        name: "D".into(),
        url: d_url.clone(),
        ..Default::default()
    });
    let router = router(&[&p], &[&decode], Arc::new(ConsistentHashPolicy::new())).await;
    for _ in 0..3 {
        let response = post(&router.fresh_client).send().await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        response.bytes().await.unwrap();
    }
    assert_eq!(d.reused.load(Ordering::SeqCst), 1, "fresh never reuses");
    assert_eq!(d.answered.load(Ordering::SeqCst), 4);
}

/// Back-to-back D legs to one engine each open their own connection, so the
/// idle close cannot hit them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decode_legs_never_reuse_a_connection() {
    let p = fake_engine("P").await;
    let (d_url, d) = idle_closing_decode().await;
    let decode = Arc::new(FakeEngine {
        name: "D".into(),
        url: d_url,
        ..Default::default()
    });
    let router = router(&[&p], &[&decode], Arc::new(ConsistentHashPolicy::new())).await;
    for i in 0..4 {
        let (status, body) = send(&router, &format!("x{i}"), None).await;
        assert_eq!(status, StatusCode::OK, "leg {i}: {body}");
    }
    assert_eq!(
        d.reused.load(Ordering::SeqCst),
        0,
        "a D leg went out on a reused connection"
    );
    assert_eq!(d.answered.load(Ordering::SeqCst), 4);
    // P legs keep the pooled client (unchanged): every P leg reached P.
    assert_eq!(p.legs.lock().iter().filter(|l| l.role == "P").count(), 4);
}
