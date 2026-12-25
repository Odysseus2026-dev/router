//! [ROUTER-V2 2026-12-25] Misprediction handling of the KV index.
//!
//! The exact KV index is eventually consistent (events lag; the Mooncake
//! Store evicts without an event), so a P choice made on "rank r / the Store
//! holds this prefix" can be stale. Two mechanisms, both keyed by the verl
//! body's `request_id`:
//!
//! 1. Verify (always, when the index was consulted): the choice's prediction
//!    is kept until the P leg answers; verl's P answer reports what the engine
//!    actually found (`verl_pd_psrc: {"local": n, "external": m}`, the P-LEG-OBS
//!    split). Found less than predicted by at least one block: the stale
//!    claims past what was found are dropped from the index (the next choice
//!    does not repeat the mistake) and the outcome is counted
//!    (`vllm_router_pd_kv_prediction_total{outcome}`). Without the field the
//!    outcome is `unverified`. A stale prediction here costs only time (the
//!    engine recomputes what is missing); nothing is skipped on its strength.
//! 2. Fail fast (opt-in per request, for decisions that DO depend on the
//!    prefix, e.g. skipping an image encode / metadata-only legs): a body with
//!    `verl.kv_expect_strict: true` gets `verl.kv_expect: {"cached_tokens": N}`
//!    on its P leg (N = the predicted cached prefix on the chosen rank). A P
//!    server that finds fewer cached tokens at admission answers 412 with
//!    `verl_pd_kv_expect_failed` before computing anything; the router drops
//!    the stale claims and answers 503 (retriable: verl's PD client re-sends
//!    once, `pd_ft.py`), and the re-sent request no longer carries the stale
//!    prediction. Never a silent wrong answer: the leg either has its prefix
//!    or fails before it runs.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use dashmap::DashMap;
use serde_json::{json, Value};

use crate::kv_index::exact::{ExactKvIndex, PrefixMatch};
use crate::kv_index::RoutableTarget;

pub const EXPECT_FAILED_KEY: &str = "verl_pd_kv_expect_failed";
pub const PSRC_KEY: &str = "verl_pd_psrc";
const MAX_PENDING: usize = 200_000;
const MAX_AGE: Duration = Duration::from_secs(900);

#[derive(Debug, Clone)]
pub struct Prediction {
    pub keys: Vec<u64>,
    pub matched: PrefixMatch,
    pub block_size: u64,
    pub at: Instant,
}

impl Prediction {
    /// (local, Store) tokens predicted on `target`.
    pub fn split(&self, target: &RoutableTarget) -> (u64, u64) {
        let local = u64::from(self.matched.device_blocks(target)) * self.block_size;
        let store = u64::from(self.matched.store_blocks) * self.block_size;
        (local, store.saturating_sub(local))
    }
}

fn pending() -> &'static DashMap<String, Prediction> {
    static PENDING: OnceLock<DashMap<String, Prediction>> = OnceLock::new();
    PENDING.get_or_init(DashMap::new)
}

pub fn request_id(request: &Value) -> Option<&str> {
    request.get("request_id").and_then(Value::as_str).filter(|id| !id.is_empty())
}

/// Keep the choice's prediction until its P leg answers (bounded: old or
/// excess entries -- legs that never answered -- are swept).
pub fn remember(request: &Value, prediction: Prediction) {
    let Some(id) = request_id(request) else {
        return;
    };
    let map = pending();
    if map.len() >= MAX_PENDING {
        let now = Instant::now();
        map.retain(|_, p| now.duration_since(p.at) < MAX_AGE);
        if map.len() >= MAX_PENDING {
            map.clear();
        }
    }
    map.insert(id.to_owned(), prediction);
}

pub fn peek(request: &Value) -> Option<Prediction> {
    pending().get(request_id(request)?).map(|p| p.clone())
}

pub fn take(request: &Value) -> Option<Prediction> {
    pending().remove(request_id(request)?).map(|(_, p)| p)
}

/// `verl.kv_expect` for a strict request's P leg (`None` = not strict / no
/// prediction).
pub fn expect_field(request: &Value, target: &RoutableTarget) -> Option<Value> {
    let strict = request
        .get("verl")
        .and_then(|v| v.get("kv_expect_strict"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !strict {
        return None;
    }
    let (local, store) = peek(request)?.split(target);
    Some(json!({"cached_tokens": local + store}))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    DeviceStale,
    StoreStale,
    Unverified,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::DeviceStale => "device_stale",
            Self::StoreStale => "store_stale",
            Self::Unverified => "unverified",
        }
    }
}

/// Compare the prediction with the P answer's `verl_pd_psrc`; drop the stale
/// claims from `index`.
pub fn verify(
    index: &ExactKvIndex,
    prediction: &Prediction,
    target: &RoutableTarget,
    answer: &Value,
) -> Outcome {
    let Some(psrc) = answer.get(PSRC_KEY) else {
        return Outcome::Unverified;
    };
    let (Some(local), Some(external)) = (
        psrc.get("local").and_then(Value::as_u64),
        psrc.get("external").and_then(Value::as_u64),
    ) else {
        return Outcome::Unverified;
    };
    let (want_local, want_store) = prediction.split(target);
    let bs = prediction.block_size.max(1);
    let mut outcome = Outcome::Ok;
    if local + bs <= want_local {
        index.report_miss(Some(target), &prediction.keys, (local / bs) as usize, false);
        outcome = Outcome::DeviceStale;
    }
    if local + external + bs <= want_local + want_store && external + bs <= want_store {
        index.report_miss(None, &prediction.keys, ((local + external) / bs) as usize, true);
        if outcome == Outcome::Ok {
            outcome = Outcome::StoreStale;
        }
    }
    outcome
}

/// A strict leg's 412: everything predicted past block 0 on this rank and in
/// the Store is dropped (the server found less than the prediction at
/// admission; it does not say how much less).
pub fn expect_failed(index: &ExactKvIndex, prediction: &Prediction, target: &RoutableTarget) {
    index.report_miss(Some(target), &prediction.keys, 0, true);
}

pub fn is_expect_failure(status: u16, body: &[u8]) -> bool {
    status == 412
        && serde_json::from_slice::<Value>(body)
            .ok()
            .is_some_and(|v| v.get(EXPECT_FAILED_KEY).is_some())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn target(r: u32) -> RoutableTarget {
        RoutableTarget { instance_id: Arc::from("http://p"), dp_rank: r }
    }

    fn setup() -> (ExactKvIndex, Prediction) {
        let index = ExactKvIndex::new(Duration::from_secs(600));
        let keys: Vec<u64> = (1..=10).collect();
        index.store_device(&target(0), &keys[..8]);
        index.store_pool(&keys);
        let matched = index.match_prefix(&keys);
        (index, Prediction { keys, matched, block_size: 16, at: Instant::now() })
    }

    #[test]
    fn verify_counts_and_drops_stale_claims() {
        let (index, p) = setup();
        assert_eq!(p.split(&target(0)), (128, 32));
        let ok = json!({PSRC_KEY: {"local": 128, "external": 32}});
        assert_eq!(verify(&index, &p, &target(0), &ok), Outcome::Ok);
        assert_eq!(verify(&index, &p, &target(0), &json!({})), Outcome::Unverified);
        // the rank had only 3 blocks: its claims past block 3 go
        let stale = json!({PSRC_KEY: {"local": 48, "external": 112}});
        assert_eq!(verify(&index, &p, &target(0), &stale), Outcome::DeviceStale);
        let m = index.match_prefix(&p.keys);
        assert_eq!((m.device_blocks(&target(0)), m.store_blocks), (3, 10));
        // the Store had lost blocks 5..: dropped there
        let (index, p) = setup();
        let store_stale = json!({PSRC_KEY: {"local": 128, "external": 0}});
        assert_eq!(verify(&index, &p, &target(0), &store_stale), Outcome::StoreStale);
        assert_eq!(index.match_prefix(&p.keys).store_blocks, 8);
    }

    #[test]
    fn strict_requests_get_an_expectation_and_a_412_drops_the_prediction() {
        let (index, p) = setup();
        let body = json!({"request_id": "r1", "verl": {"kv_expect_strict": true}});
        let lax = json!({"request_id": "r2"});
        remember(&body, p.clone());
        remember(&lax, p.clone());
        assert_eq!(expect_field(&body, &target(0)), Some(json!({"cached_tokens": 160})));
        assert_eq!(expect_field(&lax, &target(0)), None);
        assert!(is_expect_failure(412, br#"{"verl_pd_kv_expect_failed": {"cached": 10}}"#));
        assert!(!is_expect_failure(412, b"{}"));
        assert!(!is_expect_failure(503, br#"{"verl_pd_kv_expect_failed": 1}"#));
        let p = take(&body).unwrap();
        expect_failed(&index, &p, &target(0));
        let m = index.match_prefix(&p.keys);
        assert_eq!((m.device_blocks(&target(0)), m.store_blocks), (0, 0));
        assert!(take(&body).is_none());
        assert!(take(&lax).is_some());
    }
}
