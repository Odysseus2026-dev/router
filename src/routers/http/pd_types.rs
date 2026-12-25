use crate::core::Worker;
use crate::policies::{AffinityKey, AffinityRecord, RequestHeaders};
use axum::body::Body;
use futures_util::StreamExt;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

// Custom error type for PD router operations
#[derive(Debug, thiserror::Error)]
pub enum PDRouterError {
    #[error("Worker already exists: {url}")]
    WorkerAlreadyExists { url: String },

    #[error("Worker not found: {url}")]
    WorkerNotFound { url: String },

    #[error("Lock acquisition failed: {operation}")]
    LockError { operation: String },

    #[error("Health check failed for worker: {url}")]
    HealthCheckFailed { url: String },

    #[error("Invalid worker configuration: {reason}")]
    InvalidConfiguration { reason: String },

    #[error("Network error: {message}")]
    NetworkError { message: String },

    #[error("Timeout waiting for worker: {url}")]
    Timeout { url: String },
}

/// Format a full error chain for debugging (walks source() recursively).
/// Produces output like: "outer error caused by: middle error caused by: root cause"
pub fn error_chain(err: &dyn std::error::Error) -> String {
    let mut chain = vec![err.to_string()];
    let mut source = err.source();
    while let Some(s) = source {
        chain.push(s.to_string());
        source = s.source();
    }
    chain.join(" caused by: ")
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PdEndpoint {
    pub http_url: String,
    pub dp_rank: Option<usize>,
}

impl PdEndpoint {
    pub(super) fn for_worker(worker: &dyn Worker) -> Self {
        Self {
            http_url: worker.base_url().to_owned(),
            dp_rank: worker.dp_rank(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Stage {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct PdLoadSample {
    pub prefill_requests: usize,
    pub active_prefill_tokens: u64,
    /// Sum of per-leg uncached tokens times the full prompt length.
    pub prefill_work: u128,
    /// Unrounded prompt lengths for pending and active D legs.
    pub decode_prompt_tokens: u64,
    pub measured_decode_requests: usize,
    pub unknown_prefill_requests: usize,
    pub pending_decode_requests: usize,
    pub active_decode_requests: usize,
    /// [jwmc2.2] Prompt blocks of the committed (pending + active) D legs
    /// (charged only by the deferred commit with prefix awareness on).
    pub decode_blocks: u64,
}

// Preserve the existing admission trace format when the extra accounting
// is inactive. Non-zero charges remain visible in diagnostics.
impl std::fmt::Debug for PdLoadSample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("PdLoadSample");
        s.field("prefill_requests", &self.prefill_requests)
            .field("active_prefill_tokens", &self.active_prefill_tokens)
            .field("unknown_prefill_requests", &self.unknown_prefill_requests)
            .field("pending_decode_requests", &self.pending_decode_requests)
            .field("active_decode_requests", &self.active_decode_requests)
            .field("decode_blocks", &self.decode_blocks);
        if self.prefill_work != 0 {
            s.field("prefill_work", &self.prefill_work);
        }
        if self.measured_decode_requests != 0 || self.decode_prompt_tokens != 0 {
            s.field("decode_prompt_tokens", &self.decode_prompt_tokens)
                .field("measured_decode_requests", &self.measured_decode_requests);
        }
        s.finish()
    }
}

impl PdLoadSample {
    fn charge_prefill(&mut self, prefill: &StageDecision) -> u128 {
        self.prefill_requests += 1;
        let Some(uncached) = prefill.new_prefill_tokens else {
            self.unknown_prefill_requests += 1;
            return 0;
        };
        self.active_prefill_tokens += uncached;
        self.prefill_work += prefill.prefill_work;
        prefill.prefill_work
    }

    fn publish(self, stage: Stage, endpoint: &PdEndpoint) {
        let rank = endpoint
            .dp_rank
            .map_or_else(|| "aggregate".to_owned(), |rank| rank.to_string());
        let record = |name: &'static str, value: f64| {
            metrics::gauge!(name, "worker" => endpoint.http_url.clone(), "rank" => rank.clone())
                .set(value);
        };
        match stage {
            Stage::Prefill => {
                record(
                    "vllm_router_pd_prefill_occupancy",
                    self.prefill_requests as f64,
                );
                record(
                    "vllm_router_pd_active_prefill_tokens",
                    self.active_prefill_tokens as f64,
                );
                record(
                    "vllm_router_pd_unknown_prefill_requests",
                    self.unknown_prefill_requests as f64,
                );
            }
            Stage::Decode => {
                record(
                    "vllm_router_pd_pending_decode_requests",
                    self.pending_decode_requests as f64,
                );
                record(
                    "vllm_router_pd_active_decode_requests",
                    self.active_decode_requests as f64,
                );
                // [KVBAL] committed prompt blocks (x block size = KV tokens)
                record(
                    "vllm_router_pd_decode_committed_blocks",
                    self.decode_blocks as f64,
                );
            }
        }
    }

    pub(super) fn occupancy(self, stage: Stage) -> usize {
        match stage {
            Stage::Prefill => self.prefill_requests,
            Stage::Decode => self.pending_decode_requests + self.active_decode_requests,
        }
    }

    fn idle(self) -> bool {
        self.prefill_requests == 0
            && self.active_prefill_tokens == 0
            && self.prefill_work == 0
            && self.decode_prompt_tokens == 0
            && self.measured_decode_requests == 0
            && self.unknown_prefill_requests == 0
            && self.pending_decode_requests == 0
            && self.active_decode_requests == 0
            && self.decode_blocks == 0
    }
}

pub(super) type Loads = HashMap<(Stage, PdEndpoint), PdLoadSample>;

/// [PD-VL 2026-12-25] verl's expanded prompt length (`verl.prompt_len`, a
/// positive integer): the prompt as the engine prefills it, each image
/// placeholder expanded to its image tokens. `token_ids` keep the unexpanded
/// placeholders. `None` when absent (text requests, older verl).
pub fn verl_prompt_len(request: &serde_json::Value) -> Option<u64> {
    request
        .get("verl")?
        .get("prompt_len")?
        .as_u64()
        .filter(|&len| len > 0)
}

/// [PD-VL] The prompt length of length / load accounting (P pending tokens,
/// D prompt blocks, leg leases, long-context and KV balance): `verl.prompt_len`,
/// else the length of `token_ids` (0 without either). KV hashes keep using
/// `token_ids`.
pub fn request_prompt_len(request: &serde_json::Value) -> usize {
    verl_prompt_len(request)
        .map(|len| len as usize)
        .or_else(|| {
            request
                .get("token_ids")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len)
        })
        .unwrap_or(0)
}

/// Backend-effective tokens prepared outside the admission transaction.
#[derive(Debug, Clone)]
pub struct PdPrefillInput {
    pub prompts: Option<Arc<[Vec<u32>]>>,
    /// Per-rank placement snapshot.
    /// Hashing and index queries are completed before the admission lock.
    pub work_by_rank: HashMap<Option<usize>, crate::policies::PrefillWorkEstimate>,
    pub allow_credit: bool,
    pub fallback_reason: Option<&'static str>,
    /// [PD-VL] The request's `verl.prompt_len` ([`verl_prompt_len`]): the
    /// prompt length P prefills when `prompts` (the unexpanded `token_ids`)
    /// is shorter. Token counts use it; hashes use `prompts`.
    pub prompt_len: Option<u64>,
}

/// Token inputs are keyed by the P base URL: each backend renders its own
/// effective input, so different tokenizer/template configurations never mix.
pub struct PdRequestContext<'a> {
    pub prefill_inputs: Option<&'a HashMap<String, PdPrefillInput>>,
    pub model_id: Option<&'a str>,
    pub legacy_policy_input: Option<&'a str>,
    pub(crate) prefill_cache: Option<&'a crate::policies::PreparedCacheSelection>,
    pub(crate) decode_cache: Option<&'a crate::policies::PreparedCacheSelection>,
    pub headers: Option<&'a RequestHeaders>,
    /// Stable session identity for the optional kv_aware decode binding.
    /// Resolved at request entry, only when the affinity switch is on;
    /// `None` selects per request on both stages.
    pub affinity_key: Option<AffinityKey>,
    /// Request cache salt scoping the binding digest.
    pub cache_salt: Option<&'a str>,
    pub route: &'a str,
    /// [PADMIT] Cap on the chosen P rank's pending prefill tokens and this
    /// leg's tokens (`VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS`); `None` = off.
    pub prefill_admission: Option<super::pd_prefill_admit::PrefillAdmission>,
    /// [SGLBAL] sglang session affinity of the P choice
    /// (`VLLM_ROUTER_PREFILL_AFFINITY_MODE`) and this leg's tokens; `None` = off.
    pub prefill_affinity: Option<super::pd_prefill_affinity::PrefillAffinity>,
}

#[derive(Debug, Clone)]
pub struct StageDecision {
    pub fallback_reason: Option<&'static str>,
    pub credited_prefix_tokens: Option<u64>,
    pub worker_index: usize,
    pub endpoint: PdEndpoint,
    pub score: Option<f64>,
    /// Immutable token work charged to this attempt after KV credit.
    pub new_prefill_tokens: Option<u64>,
    /// Immutable per-leg estimate for intra-engine affinity only.
    pub prefill_work: u128,
    /// How session affinity shaped this stage's choice: bind / sticky_hit /
    /// no_session / capacity_bypass, set only while the switch is on.
    pub affinity_outcome: Option<&'static str>,
    /// Held binding reference for this stage's decision; the admission
    /// attempt releases it on cleanup.
    pub affinity: Option<Arc<AffinityRecord>>,
}

#[derive(Debug, Clone)]
pub struct PdSelection {
    pub prefill: StageDecision,
    pub decode: StageDecision,
}

#[derive(Debug, Default)]
pub struct PdLoadManager {
    loads: Arc<Mutex<Loads>>,
}

impl PdLoadManager {
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Loads {
        self.loads.lock().clone()
    }

    /// The router supplies selection; this manager owns only admission and
    /// lifecycle state. No policy, worker registry, or connector lives here.
    pub(super) fn admit(
        &self,
        select: impl FnOnce(&Loads) -> Option<PdSelection>,
    ) -> Option<(PdSelection, PdAttempt)> {
        let mut loads = self.loads.lock();
        let selection = select(&loads)?;
        let prefill = &selection.prefill;
        let decode = &selection.decode;
        // Neither stage is charged until both selections have succeeded.
        let p = loads
            .entry((Stage::Prefill, prefill.endpoint.clone()))
            .or_default();
        let prefill_work = p.charge_prefill(prefill);
        p.publish(Stage::Prefill, &prefill.endpoint);
        let d = loads
            .entry((Stage::Decode, decode.endpoint.clone()))
            .or_default();
        d.pending_decode_requests += 1;
        d.publish(Stage::Decode, &decode.endpoint);
        let attempt = self.new_attempt(
            selection.prefill.endpoint.clone(),
            selection.prefill.new_prefill_tokens,
            prefill_work,
            Some((
                selection.decode.endpoint.clone(),
                selection.decode.affinity.clone(),
            )),
        );
        Some((selection, attempt))
    }

    /// [jwmc2.2 D-after-P] Admit the Prefill stage only and leave the Decode
    /// commitment open (`DecodeState::Unbound`).
    ///
    /// The selection still carries a Decode decision, but it is provisional:
    /// nothing is charged for it and its affinity binding (if the policy took
    /// one) is released at once. The provisional pick only proves that an
    /// eligible Decode existed at admission; it must never be dispatched.
    /// [`PdAttempt::commit_decode`] charges the Decode chosen after Prefill.
    /// Same shape as upstream vllm-project/router `admit_deferred` (#500).
    pub(super) fn admit_deferred(
        &self,
        select: impl FnOnce(&Loads) -> Option<PdSelection>,
    ) -> Option<(PdSelection, PdAttempt)> {
        let mut loads = self.loads.lock();
        let selection = select(&loads)?;
        let prefill = &selection.prefill;
        let p = loads
            .entry((Stage::Prefill, prefill.endpoint.clone()))
            .or_default();
        let prefill_work = p.charge_prefill(prefill);
        p.publish(Stage::Prefill, &prefill.endpoint);
        if let Some(record) = &selection.decode.affinity {
            record.release_ref();
        }
        let attempt = self.new_attempt(
            selection.prefill.endpoint.clone(),
            selection.prefill.new_prefill_tokens,
            prefill_work,
            None,
        );
        Some((selection, attempt))
    }

    fn new_attempt(
        &self,
        prefill: PdEndpoint,
        prefill_tokens: Option<u64>,
        prefill_work: u128,
        decode: Option<(PdEndpoint, Option<Arc<AffinityRecord>>)>,
    ) -> PdAttempt {
        let now = std::time::Instant::now();
        let (decode_state, decode_endpoint, affinity) = match decode {
            Some((endpoint, affinity)) => (DecodeState::Pending, Some(endpoint), affinity),
            None => (DecodeState::Unbound, None, None),
        };
        PdAttempt(Arc::new(AttemptInner {
            admitted_at: now,
            loads: self.loads.clone(),
            prefill,
            prefill_worker: Mutex::new(None),
            decode_worker: Mutex::new(None),
            prefill_tokens,
            prefill_work,
            state: Mutex::new(AttemptState {
                prefill: true,
                decode: decode_state,
                decode_endpoint,
                affinity,
                pending_since: now,
                decode_blocks: 0,
                decode_prompt_tokens: None,
                prefix_lease: None,
                leg_lease: None,
            }),
        }))
    }

    /// Charge a P/D pair the caller already bound.
    ///
    /// Program scheduling picks the decode engine by affinity before dispatch,
    /// so it cannot go through policy selection, but its occupancy must stay
    /// visible to native admission and to `/metrics`. The prefill token count is
    /// unknown here, so the attempt is charged as an unknown-size prefill.
    pub(super) fn admit_bound(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
    ) -> PdAttempt {
        let prefill = PdEndpoint::for_worker(prefill_worker.as_ref());
        let decode = PdEndpoint::for_worker(decode_worker.as_ref());
        {
            let mut loads = self.loads.lock();
            let p = loads.entry((Stage::Prefill, prefill.clone())).or_default();
            p.prefill_requests += 1;
            p.unknown_prefill_requests += 1;
            p.publish(Stage::Prefill, &prefill);
            let d = loads.entry((Stage::Decode, decode.clone())).or_default();
            d.pending_decode_requests += 1;
            d.publish(Stage::Decode, &decode);
        }
        let attempt = self.new_attempt(prefill, None, 0, Some((decode, None)));
        attempt.attach_workers(prefill_worker, decode_worker);
        attempt
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeState {
    /// [jwmc2.2] Admitted by `admit_deferred`: no Decode is charged yet.
    Unbound,
    Pending,
    Active,
    Finished,
}

#[derive(Debug)]
struct AttemptState {
    prefill: bool,
    decode: DecodeState,
    /// The charged Decode endpoint; `None` while `Unbound` (and after a
    /// deferred attempt finished without a commitment).
    decode_endpoint: Option<PdEndpoint>,
    /// Decode binding held alive until this attempt finishes.
    affinity: Option<Arc<AffinityRecord>>,
    /// When the Decode charge started (admission, or the deferred commit).
    pending_since: std::time::Instant,
    /// [jwmc2.2] Prompt blocks charged to the Decode endpoint.
    decode_blocks: u64,
    decode_prompt_tokens: Option<u64>,
    /// [jwmc2.2] Lease on the D rank's prefix record, held while D runs.
    prefix_lease: Option<super::pd_decode_prefix::DecodePrefixLease>,
    /// [jwmc2.3] The leg's prompt length on its D engine, held while D runs.
    leg_lease: Option<super::pd_decode_bucket::DecodeLegLease>,
}

struct AttemptInner {
    admitted_at: std::time::Instant,
    loads: Arc<Mutex<Loads>>,
    prefill: PdEndpoint,
    prefill_worker: Mutex<Option<Arc<dyn Worker>>>,
    decode_worker: Mutex<Option<Arc<dyn Worker>>>,
    prefill_tokens: Option<u64>,
    prefill_work: u128,
    state: Mutex<AttemptState>,
}

impl AttemptInner {
    fn finish_prefill(&self) {
        let mut state = self.state.lock();
        if !state.prefill {
            return;
        }
        let mut loads = self.loads.lock();
        let key = (Stage::Prefill, self.prefill.clone());
        if let Some(load) = loads.get_mut(&key) {
            load.prefill_requests -= 1;
            load.prefill_work -= self.prefill_work;
            if let Some(tokens) = self.prefill_tokens {
                load.active_prefill_tokens -= tokens;
            } else {
                load.unknown_prefill_requests -= 1;
            }
            load.publish(Stage::Prefill, &self.prefill);
            if load.idle() {
                loads.remove(&key);
            }
        }
        if let Some(worker) = self.prefill_worker.lock().as_ref() {
            worker.decrement_load();
        }
        state.prefill = false;
    }

    fn begin_decode(&self) {
        let mut state = self.state.lock();
        if state.decode != DecodeState::Pending {
            return;
        }
        let endpoint = state
            .decode_endpoint
            .clone()
            .expect("pending decode endpoint");
        let mut loads = self.loads.lock();
        let load = loads
            .get_mut(&(Stage::Decode, endpoint.clone()))
            .expect("admitted decode");
        load.pending_decode_requests -= 1;
        load.active_decode_requests += 1;
        load.publish(Stage::Decode, &endpoint);
        metrics::histogram!("vllm_router_pd_decode_pending_seconds")
            .record(state.pending_since.elapsed().as_secs_f64());
        state.decode = DecodeState::Active;
    }

    fn finish_decode(&self) {
        let mut state = self.state.lock();
        if state.decode == DecodeState::Finished {
            return;
        }
        if state.decode == DecodeState::Unbound {
            // Deferred attempt that never committed a Decode: nothing charged.
            state.decode = DecodeState::Finished;
            return;
        }
        let endpoint = state
            .decode_endpoint
            .clone()
            .expect("charged decode endpoint");
        let mut loads = self.loads.lock();
        let key = (Stage::Decode, endpoint.clone());
        if let Some(load) = loads.get_mut(&key) {
            match state.decode {
                DecodeState::Pending => load.pending_decode_requests -= 1,
                DecodeState::Active => load.active_decode_requests -= 1,
                DecodeState::Unbound | DecodeState::Finished => unreachable!(),
            }
            load.decode_blocks -= state.decode_blocks;
            if let Some(tokens) = state.decode_prompt_tokens {
                load.decode_prompt_tokens -= tokens;
                load.measured_decode_requests -= 1;
            }
            load.publish(Stage::Decode, &endpoint);
            if load.idle() {
                loads.remove(&key);
            }
        }
        if let Some(worker) = self.decode_worker.lock().as_ref() {
            worker.decrement_load();
        }
        state.decode = DecodeState::Finished;
        // Releases the prefix record (inactive) once D is done.
        state.prefix_lease = None;
        state.leg_lease = None;
    }
}

impl Drop for AttemptInner {
    fn drop(&mut self) {
        self.finish_prefill();
        self.finish_decode();
        // Restart the binding's idle clock after this attempt finishes.
        if let Some(record) = &self.state.get_mut().affinity {
            record.release_ref();
        }
    }
}

#[derive(Clone)]
pub struct PdAttempt(Arc<AttemptInner>);

impl std::fmt::Debug for AttemptInner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AttemptInner")
            .field("prefill", &self.prefill)
            .field("state", &self.state)
            .finish()
    }
}

impl std::fmt::Debug for PdAttempt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, formatter)
    }
}

/// Body ownership releases D even when a producer still holds another clone
/// of the attempt handle. The last attempt clone separately cleans up P.
struct DecodeBodyGuard(PdAttempt);

impl Drop for DecodeBodyGuard {
    fn drop(&mut self) {
        self.0.finish_decode();
    }
}

impl PdAttempt {
    pub(super) fn attach_workers(
        &self,
        prefill_worker: Arc<dyn Worker>,
        decode_worker: Arc<dyn Worker>,
    ) {
        self.attach_prefill_worker(prefill_worker);
        self.attach_decode_worker(decode_worker);
    }

    pub(super) fn attach_prefill_worker(&self, prefill_worker: Arc<dyn Worker>) {
        prefill_worker.increment_load();
        *self.0.prefill_worker.lock() = Some(prefill_worker);
    }

    /// [S11-F5] URL of the Decode this attempt was dispatched to (or
    /// committed to); `None` while no D is bound (a deferred attempt before
    /// its commit).
    pub(super) fn decode_worker_url(&self) -> Option<String> {
        self.0
            .decode_worker
            .lock()
            .as_ref()
            .map(|worker| worker.url().to_string())
    }

    pub(super) fn attach_decode_worker(&self, decode_worker: Arc<dyn Worker>) {
        decode_worker.increment_load();
        *self.0.decode_worker.lock() = Some(decode_worker);
    }

    /// [jwmc2.2] Hold `lease` until D finishes; dropped at once when the
    /// attempt's Decode already finished (released by a racing cleanup).
    pub(super) fn attach_prefix_lease(&self, lease: super::pd_decode_prefix::DecodePrefixLease) {
        let mut state = self.0.state.lock();
        if matches!(state.decode, DecodeState::Pending | DecodeState::Active) {
            state.prefix_lease = Some(lease);
        }
    }

    /// [jwmc2.3] Hold `lease` until D finishes (as `attach_prefix_lease`).
    pub(super) fn attach_leg_lease(&self, lease: super::pd_decode_bucket::DecodeLegLease) {
        let mut state = self.0.state.lock();
        if matches!(state.decode, DecodeState::Pending | DecodeState::Active) {
            state.leg_lease = Some(lease);
        }
    }

    /// [jwmc2.2 D-after-P] Charge and bind the Decode chosen at dispatch time
    /// (after Prefill returned) against the live ledger. Only legs already
    /// committed to a Decode are in that ledger, so a least-occupancy policy
    /// sees the legs sent (or about to be sent) to each Decode.
    ///
    /// The attempt state lock serializes this against the release paths: a
    /// concurrent release either finishes first, so this finds a
    /// non-`Unbound` state and charges nothing, or it waits and then releases
    /// what was charged. Returns `None` when the attempt is not `Unbound` or
    /// the selector refused every candidate (nothing is charged then).
    /// Same shape as upstream vllm-project/router `commit_decode` (#500).
    pub(super) fn commit_decode(
        &self,
        decode_blocks: u64,
        prompt_tokens: Option<u64>,
        select: impl FnOnce(&Loads) -> Option<StageDecision>,
    ) -> Option<StageDecision> {
        let inner = &self.0;
        let mut state = inner.state.lock();
        if state.decode != DecodeState::Unbound {
            return None;
        }
        let mut loads = inner.loads.lock();
        let decision = select(&loads)?;
        let d = loads
            .entry((Stage::Decode, decision.endpoint.clone()))
            .or_default();
        d.pending_decode_requests += 1;
        d.decode_blocks += decode_blocks;
        if let Some(tokens) = prompt_tokens {
            d.decode_prompt_tokens += tokens;
            d.measured_decode_requests += 1;
        }
        state.decode_prompt_tokens = prompt_tokens;
        d.publish(Stage::Decode, &decision.endpoint);
        state.decode_blocks = decode_blocks;
        state.decode_endpoint = Some(decision.endpoint.clone());
        state.affinity = decision.affinity.clone();
        state.pending_since = std::time::Instant::now();
        state.decode = DecodeState::Pending;
        metrics::histogram!("vllm_router_pd_decode_selection_gap_seconds")
            .record(inner.admitted_at.elapsed().as_secs_f64());
        Some(decision)
    }

    pub fn finish_prefill(&self) {
        self.0.finish_prefill();
    }
    pub fn begin_decode(&self) {
        self.0.begin_decode();
    }
    pub fn finish_decode(&self) {
        self.0.finish_decode();
    }
    pub fn release(&self) {
        self.finish_prefill();
        self.finish_decode();
    }

    pub fn track_response(self, response: axum::response::Response) -> axum::response::Response {
        if self.0.state.lock().decode != DecodeState::Active {
            self.release();
            return response;
        }
        let (parts, body) = response.into_parts();
        axum::response::Response::from_parts(parts, self.track_body(body))
    }

    /// Own occupancy through EOF, stream failure, or early client body drop.
    /// Capturing the guard in unfold's state also covers an unpolled body.
    pub fn track_body(self, body: Body) -> Body {
        let stream = futures_util::stream::unfold(
            (body.into_data_stream(), DecodeBodyGuard(self)),
            |(mut stream, attempt)| async move {
                match stream.next().await {
                    Some(Ok(bytes)) => Some((Ok(bytes), (stream, attempt))),
                    Some(Err(error)) => {
                        attempt.0.finish_decode();
                        Some((Err(error), (stream, attempt)))
                    }
                    None => {
                        attempt.0.finish_decode();
                        None
                    }
                }
            },
        );
        Body::from_stream(stream)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use std::fmt;

    // Simple custom error for testing error chains
    #[derive(Debug)]
    struct TestError {
        msg: String,
        source: Option<Box<dyn std::error::Error>>,
    }

    impl fmt::Display for TestError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{}", self.msg)
        }
    }

    impl std::error::Error for TestError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source.as_deref()
        }
    }

    #[test]
    fn test_error_chain_single_error() {
        let err = TestError {
            msg: "something broke".into(),
            source: None,
        };
        assert_eq!(error_chain(&err), "something broke");
    }

    #[test]
    fn test_error_chain_nested_errors() {
        let inner = TestError {
            msg: "root cause".into(),
            source: None,
        };
        let outer = TestError {
            msg: "outer error".into(),
            source: Some(Box::new(inner)),
        };
        assert_eq!(error_chain(&outer), "outer error caused by: root cause");
    }

    #[test]
    fn test_error_chain_triple_nested() {
        let root = TestError {
            msg: "connection reset".into(),
            source: None,
        };
        let middle = TestError {
            msg: "HTTP send failed".into(),
            source: Some(Box::new(root)),
        };
        let top = TestError {
            msg: "prefill request failed".into(),
            source: Some(Box::new(middle)),
        };
        assert_eq!(
            error_chain(&top),
            "prefill request failed caused by: HTTP send failed caused by: connection reset"
        );
    }

    /// [PD-VL] `verl.prompt_len` (> 0) wins; else the `token_ids` count;
    /// else 0. A zero / non-integer `prompt_len` is ignored.
    #[test]
    fn vl_request_prompt_len_prefers_verl_prompt_len() {
        let vl = serde_json::json!({"token_ids": [1, 2, 3], "verl": {"prompt_len": 1027}});
        assert_eq!(verl_prompt_len(&vl), Some(1027));
        assert_eq!(request_prompt_len(&vl), 1027);
        let text = serde_json::json!({"token_ids": [1, 2, 3], "verl": {"session_id": "s"}});
        assert_eq!(verl_prompt_len(&text), None);
        assert_eq!(request_prompt_len(&text), 3);
        for bad in [
            serde_json::json!(0),
            serde_json::json!(-5),
            serde_json::json!(12.5),
            serde_json::json!("1027"),
            serde_json::Value::Null,
        ] {
            let request = serde_json::json!({"token_ids": [1, 2, 3], "verl": {"prompt_len": bad}});
            assert_eq!(request_prompt_len(&request), 3, "{request}");
        }
        assert_eq!(request_prompt_len(&serde_json::json!({"prompt": "x"})), 0);
        assert_eq!(
            request_prompt_len(&serde_json::json!({"verl": {"prompt_len": 9}})),
            9
        );
    }
}
