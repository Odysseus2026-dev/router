//! [jwmc2.2] Router-side estimate of the prompt prefix each Decode DP rank
//! still holds in its local prefix cache, for the prefix-aware Decode choice
//! made after Prefill returned (Mooncake sequential dispatch).
//!
//! Why: with the Mooncake connector a D leg pulls from P only the full blocks
//! its own prefix cache lacks (vLLM `get_num_new_matched_tokens` returns the
//! remote count minus the local hit; P sends the tail blocks only), so a D
//! rank that served the session's previous turn moves fewer blocks.
//!
//! Model (after Dynamo's router-owned approximate indexer, ai-dynamo/dynamo
//! @612d6002 `lib/router/kv-indexer/src/approximate_lru.rs:605-650`): every
//! committed D leg records its prompt's full-block hash chain under
//! (session, D rank) and holds a lease on it while the leg runs. A released
//! record turns inactive. When a rank's resident blocks exceed its capacity,
//! the oldest inactive record is evicted tail-first, block by block; leased
//! records are never evicted. Without a capacity the records expire after a
//! TTL instead (Dynamo's default approximate mode, 120 s:
//! `lib/router/kv-router/src/scheduling/config.rs:680`).
//!
//! Invalidation: a session's records are dropped on `/finish_session` (verl
//! releases every session that ran a P leg at each keep-mode weight sync,
//! `router_prefill_rebalance_on_sync`, so the old-version prefixes -- which
//! the new cache salt can no longer hit -- are forgotten); an engine that
//! leaves or joins the Decode pool (role switch) loses all its records.
//!
//! Shared prefixes across sessions are not deduplicated (a coarser model
//! than Dynamo's per-block copies); the estimate errs toward fewer hits.

use super::pd_types::PdEndpoint;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

pub const PREFIX_AWARE_ENV: &str = "VLLM_ROUTER_DECODE_PREFIX_AWARE";
pub const BLOCK_SIZE_ENV: &str = "VLLM_ROUTER_DECODE_PREFIX_BLOCK_SIZE";
pub const OVERLAP_CREDIT_ENV: &str = "VLLM_ROUTER_DECODE_OVERLAP_SCORE_CREDIT";
pub const ACTIVE_REQUEST_WEIGHT_ENV: &str = "VLLM_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT";
pub const CAPACITY_TOKENS_ENV: &str = "VLLM_ROUTER_DECODE_PREFIX_CAPACITY_TOKENS";
pub const TTL_SECS_ENV: &str = "VLLM_ROUTER_DECODE_PREFIX_TTL_SECS";

/// Scoring and retention parameters. Defaults follow Dynamo
/// (`overlap_score_credit` 1.0, `decode_active_request_weight` 0.0,
/// temperature 0 = argmin, TTL 120 s) and the engines' KV block size (64).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodePrefixConfig {
    pub block_size: usize,
    pub overlap_score_credit: f64,
    pub active_request_weight: f64,
    /// Per D DP rank, in blocks; `None` = TTL retention.
    pub capacity_blocks: Option<usize>,
    pub ttl: Duration,
}

impl Default for DecodePrefixConfig {
    fn default() -> Self {
        Self {
            block_size: 64,
            overlap_score_credit: 1.0,
            active_request_weight: 0.0,
            capacity_blocks: None,
            ttl: Duration::from_secs(120),
        }
    }
}

impl DecodePrefixConfig {
    /// `None` when switched off (`VLLM_ROUTER_DECODE_PREFIX_AWARE=0`).
    /// Unset = on. Malformed values are startup errors.
    #[cfg(test)]
    pub fn from_env(env: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let (on, config) = Self::from_env_with_switch(env)?;
        Ok(on.then_some(config))
    }

    /// [jwmc2.3] The switch (the initial value of the runtime `prefix_aware`)
    /// and the config, which is parsed (and checked) either way.
    pub fn from_env_with_switch(
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<(bool, Self), String> {
        let get = |name: &str| {
            env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let on = match get(PREFIX_AWARE_ENV).as_deref() {
            None | Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            Some(other) => {
                return Err(format!(
                    "{PREFIX_AWARE_ENV}={other:?}: expected one of 0, 1, false, true"
                ))
            }
        };
        let mut config = Self::default();
        let num = |name: &str| -> Result<Option<f64>, String> {
            get(name)
                .map(|v| {
                    v.parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite() && *x >= 0.0)
                        .ok_or_else(|| format!("{name}={v:?}: expected a finite number >= 0"))
                })
                .transpose()
        };
        if let Some(bs) = num(BLOCK_SIZE_ENV)? {
            if bs < 1.0 || bs.fract() != 0.0 {
                return Err(format!(
                    "{BLOCK_SIZE_ENV}={bs}: expected a positive integer"
                ));
            }
            config.block_size = bs as usize;
        }
        if let Some(credit) = num(OVERLAP_CREDIT_ENV)? {
            config.overlap_score_credit = credit;
        }
        if let Some(weight) = num(ACTIVE_REQUEST_WEIGHT_ENV)? {
            config.active_request_weight = weight;
        }
        if let Some(tokens) = num(CAPACITY_TOKENS_ENV)? {
            if tokens.fract() != 0.0 {
                return Err(format!(
                    "{CAPACITY_TOKENS_ENV}={tokens}: expected an integer"
                ));
            }
            config.capacity_blocks = (tokens > 0.0).then(|| tokens as usize / config.block_size);
        }
        if let Some(ttl) = num(TTL_SECS_ENV)? {
            config.ttl = Duration::from_secs_f64(ttl);
        }
        Ok((on, config))
    }
}

/// Chained hashes of the full blocks of `tokens` (block i covers
/// `tokens[i*bs..(i+1)*bs]` and every block before it).
pub fn block_hashes(tokens: &[u64], block_size: usize) -> Vec<u64> {
    let mut parent = 0_u64;
    tokens
        .chunks_exact(block_size.max(1))
        .map(|block| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            parent.hash(&mut hasher);
            block.hash(&mut hasher);
            parent = hasher.finish();
            parent
        })
        .collect()
}

/// [ROUTER-V2] [`block_hashes`] with the images' identities: a block an
/// image overlaps also hashes each `(identifier, offset in the block)` (the
/// engine's `("mm", identifier, offset)` extra keys), so two prompts whose
/// expanded placeholder tokens agree but whose images differ no longer share
/// a block. A block without images hashes exactly as [`block_hashes`] does
/// (text requests are unchanged).
pub fn block_hashes_mm(
    tokens: &[u32],
    block_size: usize,
    mm: &[crate::engine_block_hash::MmItem],
) -> Vec<u64> {
    let block_size = block_size.max(1);
    let mut parent = 0_u64;
    let mut mm_index = 0;
    tokens
        .chunks_exact(block_size)
        .enumerate()
        .map(|(b, chunk)| {
            let start = b * block_size;
            let (keys, next) =
                crate::engine_block_hash::mm_keys_in_window(mm, start, start + block_size, mm_index);
            mm_index = next;
            let block: Vec<u64> = chunk.iter().map(|&t| u64::from(t)).collect();
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            parent.hash(&mut hasher);
            block.as_slice().hash(&mut hasher);
            for (item, offset) in keys {
                mm[item].identifier.hash(&mut hasher);
                offset.hash(&mut hasher);
            }
            parent = hasher.finish();
            parent
        })
        .collect()
}

/// Prefix inputs of one Decode choice.
#[derive(Debug, Clone)]
pub struct DecodePrefixScores {
    /// Blocks of the request's prompt (`ceil(len / block_size)`).
    pub request_blocks: u64,
    /// Estimated locally cached leading blocks per D rank (absent = 0),
    /// capped at the blocks the D leg would otherwise pull from P.
    pub overlap_blocks: HashMap<PdEndpoint, u64>,
    pub overlap_score_credit: f64,
    pub active_request_weight: f64,
}

impl DecodePrefixScores {
    /// Dynamo's decode cost with cache credit (conditional disagg,
    /// `lib/router/plugins/builtin/src/default/scorer.rs:175-176`):
    /// `max(0, active_blocks + request_blocks - credit * overlap)
    ///  + active_request_weight * active_requests`. Lower is better.
    pub fn cost(&self, endpoint: &PdEndpoint, active_blocks: u64, active_requests: usize) -> f64 {
        let overlap = self.overlap_blocks.get(endpoint).copied().unwrap_or(0) as f64;
        let decode_blocks = (active_blocks + self.request_blocks) as f64;
        (decode_blocks - self.overlap_score_credit * overlap).max(0.0)
            + self.active_request_weight * active_requests as f64
    }
}

#[derive(Debug)]
struct Record {
    hashes: Vec<u64>,
    /// Leases of the D legs still running on this record.
    leases: HashSet<u64>,
    release_epoch: u64,
    released_at: Instant,
}

#[derive(Debug, Default)]
struct RankState {
    resident_blocks: usize,
    /// (release epoch, session) of every record with no lease, oldest first.
    inactive: BTreeSet<(u64, String)>,
}

#[derive(Debug, Default)]
struct Inner {
    records: HashMap<String, HashMap<PdEndpoint, Record>>,
    ranks: HashMap<PdEndpoint, RankState>,
    next_id: u64,
    next_epoch: u64,
}

impl Inner {
    fn remove(&mut self, session: &str, endpoint: &PdEndpoint) {
        let Some(per_session) = self.records.get_mut(session) else {
            return;
        };
        let Some(record) = per_session.remove(endpoint) else {
            return;
        };
        if per_session.is_empty() {
            self.records.remove(session);
        }
        if let Some(rank) = self.ranks.get_mut(endpoint) {
            rank.resident_blocks -= record.hashes.len();
            if record.leases.is_empty() {
                rank.inactive
                    .remove(&(record.release_epoch, session.to_owned()));
            }
            if rank.resident_blocks == 0 && rank.inactive.is_empty() {
                self.ranks.remove(endpoint);
            }
        }
    }

    /// Evict the oldest inactive records tail-first until the rank fits.
    fn reconcile(&mut self, endpoint: &PdEndpoint, capacity: Option<usize>) {
        let Some(capacity) = capacity else {
            return;
        };
        loop {
            let Some(rank) = self.ranks.get(endpoint) else {
                return;
            };
            if rank.resident_blocks <= capacity {
                return;
            }
            let Some((epoch, session)) = rank.inactive.first().cloned() else {
                return; // only leased records left: over capacity until a release
            };
            let excess = rank.resident_blocks - capacity;
            let record = self
                .records
                .get_mut(&session)
                .and_then(|per_session| per_session.get_mut(endpoint))
                .expect("inactive index names a live record");
            debug_assert_eq!(record.release_epoch, epoch);
            if excess >= record.hashes.len() {
                self.remove(&session, endpoint);
            } else {
                let keep = record.hashes.len() - excess;
                record.hashes.truncate(keep);
                if let Some(rank) = self.ranks.get_mut(endpoint) {
                    rank.resident_blocks -= excess;
                }
            }
        }
    }
}

/// See the module documentation.
#[derive(Debug)]
pub struct DecodePrefixTable {
    config: DecodePrefixConfig,
    inner: parking_lot::Mutex<Inner>,
}

/// Held by a committed D leg; dropping it releases the record (inactive).
#[derive(Debug)]
pub struct DecodePrefixLease {
    table: Weak<DecodePrefixTable>,
    session: String,
    endpoint: PdEndpoint,
    id: u64,
}

impl Drop for DecodePrefixLease {
    fn drop(&mut self) {
        if let Some(table) = self.table.upgrade() {
            table.release(&self.session, &self.endpoint, self.id);
        }
    }
}

impl DecodePrefixTable {
    pub fn new(config: DecodePrefixConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            inner: parking_lot::Mutex::new(Inner::default()),
        })
    }

    pub fn config(&self) -> &DecodePrefixConfig {
        &self.config
    }

    /// The scoring inputs for `hashes` (the request's full-block chain of a
    /// `prompt_len`-token prompt) over the candidate ranks of `session`.
    pub fn scores(
        &self,
        session: &str,
        hashes: &[u64],
        prompt_len: usize,
        candidates: &[PdEndpoint],
    ) -> DecodePrefixScores {
        let bs = self.config.block_size;
        // The D leg pulls the blocks of (len - 1) // bs * bs tokens (the last
        // token is always recomputed on D): a local hit beyond that saves nothing.
        let pullable = (prompt_len.saturating_sub(1) / bs) as u64;
        let mut overlap_blocks = HashMap::new();
        let mut inner = self.inner.lock();
        let expired: Vec<PdEndpoint> =
            match (self.config.capacity_blocks, inner.records.get(session)) {
                (None, Some(per_session)) => per_session
                    .iter()
                    .filter(|(_, r)| {
                        r.leases.is_empty() && r.released_at.elapsed() > self.config.ttl
                    })
                    .map(|(endpoint, _)| endpoint.clone())
                    .collect(),
                _ => Vec::new(),
            };
        for endpoint in &expired {
            inner.remove(session, endpoint);
        }
        if let Some(per_session) = inner.records.get(session) {
            for endpoint in candidates {
                if let Some(record) = per_session.get(endpoint) {
                    let matched = record
                        .hashes
                        .iter()
                        .zip(hashes)
                        .take_while(|(a, b)| a == b)
                        .count() as u64;
                    if matched > 0 {
                        overlap_blocks.insert(endpoint.clone(), matched.min(pullable));
                    }
                }
            }
        }
        DecodePrefixScores {
            request_blocks: prompt_len.div_ceil(bs) as u64,
            overlap_blocks,
            overlap_score_credit: self.config.overlap_score_credit,
            active_request_weight: self.config.active_request_weight,
        }
    }

    /// Record the committed D leg's prompt under (session, endpoint) and lease
    /// it until the leg finishes.
    pub fn record(
        self: &Arc<Self>,
        session: &str,
        endpoint: &PdEndpoint,
        hashes: Vec<u64>,
    ) -> DecodePrefixLease {
        let mut inner = self.inner.lock();
        // A later leg of the session on the same rank replaces the prompt but
        // keeps the earlier legs' leases.
        let mut leases = inner
            .records
            .get(session)
            .and_then(|per_session| per_session.get(endpoint))
            .map(|record| record.leases.clone())
            .unwrap_or_default();
        inner.remove(session, endpoint);
        inner.next_id += 1;
        let id = inner.next_id;
        leases.insert(id);
        let blocks = hashes.len();
        inner
            .ranks
            .entry(endpoint.clone())
            .or_default()
            .resident_blocks += blocks;
        inner.records.entry(session.to_owned()).or_default().insert(
            endpoint.clone(),
            Record {
                hashes,
                leases,
                release_epoch: 0,
                released_at: Instant::now(),
            },
        );
        inner.reconcile(endpoint, self.config.capacity_blocks);
        DecodePrefixLease {
            table: Arc::downgrade(self),
            session: session.to_owned(),
            endpoint: endpoint.clone(),
            id,
        }
    }

    fn release(&self, session: &str, endpoint: &PdEndpoint, id: u64) {
        let mut inner = self.inner.lock();
        inner.next_epoch += 1;
        let epoch = inner.next_epoch;
        let Some(record) = inner
            .records
            .get_mut(session)
            .and_then(|per_session| per_session.get_mut(endpoint))
        else {
            return; // forgotten meanwhile (finish_session / role switch)
        };
        // Not ours: the record was forgotten and recreated after this lease.
        if !record.leases.remove(&id) {
            return;
        }
        if record.leases.is_empty() {
            record.release_epoch = epoch;
            record.released_at = Instant::now();
            inner
                .ranks
                .entry(endpoint.clone())
                .or_default()
                .inactive
                .insert((epoch, session.to_owned()));
            inner.reconcile(endpoint, self.config.capacity_blocks);
        }
    }

    /// [jwmc2.3] Forget every record (prefix awareness switched off at
    /// runtime: nothing is recorded meanwhile, so a later switch-on must not
    /// trust records older than that). Leases of running legs stay valid: a
    /// late release of a forgotten record is a no-op.
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.records.clear();
        inner.ranks.clear();
    }

    /// `/finish_session`: forget every record of `session`.
    pub fn forget_session(&self, session: &str) {
        let mut inner = self.inner.lock();
        let endpoints: Vec<PdEndpoint> = inner
            .records
            .get(session)
            .map(|per_session| per_session.keys().cloned().collect())
            .unwrap_or_default();
        for endpoint in &endpoints {
            inner.remove(session, endpoint);
        }
    }

    #[cfg(test)]
    pub(crate) fn resident_blocks(&self, endpoint: &PdEndpoint) -> usize {
        self.inner
            .lock()
            .ranks
            .get(endpoint)
            .map_or(0, |rank| rank.resident_blocks)
    }

    #[cfg(test)]
    pub(crate) fn record_len(&self, session: &str, endpoint: &PdEndpoint) -> Option<usize> {
        self.inner
            .lock()
            .records
            .get(session)
            .and_then(|per_session| per_session.get(endpoint))
            .map(|record| record.hashes.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(url: &str, rank: usize) -> PdEndpoint {
        PdEndpoint {
            http_url: url.to_owned(),
            dp_rank: Some(rank),
        }
    }

    fn tokens(n: usize, seed: u64) -> Vec<u64> {
        (0..n as u64).map(|i| i * 7 + seed).collect()
    }

    fn table(capacity_blocks: Option<usize>, ttl: Duration) -> Arc<DecodePrefixTable> {
        DecodePrefixTable::new(DecodePrefixConfig {
            block_size: 4,
            capacity_blocks,
            ttl,
            ..Default::default()
        })
    }

    #[test]
    fn env_defaults_follow_dynamo_and_reject_garbage() {
        let none = |_: &str| None;
        let config = DecodePrefixConfig::from_env(none).unwrap().unwrap();
        assert_eq!(config, DecodePrefixConfig::default());
        assert_eq!(
            (
                config.block_size,
                config.overlap_score_credit,
                config.active_request_weight
            ),
            (64, 1.0, 0.0)
        );
        assert_eq!(
            (config.capacity_blocks, config.ttl),
            (None, Duration::from_secs(120))
        );
        let off = |name: &str| (name == PREFIX_AWARE_ENV).then(|| "0".to_string());
        assert!(DecodePrefixConfig::from_env(off).unwrap().is_none());
        let cap = |name: &str| (name == CAPACITY_TOKENS_ENV).then(|| "1553222".to_string());
        let config = DecodePrefixConfig::from_env(cap).unwrap().unwrap();
        assert_eq!(config.capacity_blocks, Some(1553222 / 64));
        for (name, bad) in [
            (PREFIX_AWARE_ENV, "yes"),
            (BLOCK_SIZE_ENV, "0"),
            (BLOCK_SIZE_ENV, "1.5"),
            (OVERLAP_CREDIT_ENV, "-1"),
            (CAPACITY_TOKENS_ENV, "abc"),
        ] {
            let env = |n: &str| (n == name).then(|| bad.to_string());
            assert!(DecodePrefixConfig::from_env(env).is_err(), "{name}={bad}");
        }
    }

    #[test]
    fn overlap_is_the_matching_leading_blocks_capped_at_the_pullable_blocks() {
        let t = table(None, Duration::from_secs(60));
        let (a, b) = (ep("http://d0", 0), ep("http://d0", 1));
        let turn1 = tokens(10, 1); // 2 full blocks of 4
        drop(t.record("s", &a, block_hashes(&turn1, 4)));
        let mut turn2 = turn1.clone();
        turn2.extend(tokens(7, 99)); // 17 tokens: 4 full blocks, first 2 shared
        let scores = t.scores(
            "s",
            &block_hashes(&turn2, 4),
            turn2.len(),
            &[a.clone(), b.clone()],
        );
        assert_eq!(scores.request_blocks, 5);
        assert_eq!(scores.overlap_blocks.get(&a), Some(&2));
        assert_eq!(scores.overlap_blocks.get(&b), None);
        // Another session or a diverged prompt gets no credit.
        assert!(t
            .scores("other", &block_hashes(&turn2, 4), 17, &[a.clone()])
            .overlap_blocks
            .is_empty());
        let diverged = tokens(17, 5);
        assert!(t
            .scores("s", &block_hashes(&diverged, 4), 17, &[a.clone()])
            .overlap_blocks
            .is_empty());
        // Same 8-token prompt again: only (8-1)/4 = 1 block would be pulled.
        let scores = t.scores("s", &block_hashes(&turn1[..8], 4), 8, &[a.clone()]);
        assert_eq!(scores.overlap_blocks.get(&a), Some(&1));
    }

    #[test]
    fn cost_is_dynamo_conditional_disagg_decode_formula() {
        let a = ep("http://d0", 0);
        let mut scores = DecodePrefixScores {
            request_blocks: 10,
            overlap_blocks: HashMap::from([(a.clone(), 8)]),
            overlap_score_credit: 1.0,
            active_request_weight: 0.0,
        };
        assert_eq!(scores.cost(&a, 5, 3), 7.0); // 5 + 10 - 8
        assert_eq!(scores.cost(&ep("http://d1", 0), 5, 3), 15.0);
        scores.overlap_blocks.insert(a.clone(), 100);
        assert_eq!(scores.cost(&a, 5, 3), 0.0); // clamped at 0
        scores.active_request_weight = 2.0;
        assert_eq!(scores.cost(&a, 5, 3), 6.0);
    }

    #[test]
    fn leased_records_survive_capacity_and_released_ones_evict_oldest_tail_first() {
        let t = table(Some(5), Duration::from_secs(60));
        let a = ep("http://d0", 0);
        let s1 = t.record("s1", &a, block_hashes(&tokens(12, 1), 4)); // 3 blocks
        let s2 = t.record("s2", &a, block_hashes(&tokens(12, 2), 4)); // 3 blocks
                                                                      // 6 > 5 but both leased: nothing evicted.
        assert_eq!(t.resident_blocks(&a), 6);
        drop(s1); // s1 inactive -> evict 1 block from its tail
        assert_eq!(
            (t.resident_blocks(&a), t.record_len("s1", &a)),
            (5, Some(2))
        );
        let s3 = t.record("s3", &a, block_hashes(&tokens(8, 3), 4)); // 2 blocks
                                                                     // 7 > 5: s1 (oldest inactive) loses its last 2 blocks and goes.
        assert_eq!((t.resident_blocks(&a), t.record_len("s1", &a)), (5, None));
        drop(s2);
        drop(s3);
        assert_eq!(t.resident_blocks(&a), 5);
        // A new leg on another session evicts s2 (released before s3) first.
        let _s4 = t.record("s4", &a, block_hashes(&tokens(8, 4), 4));
        assert_eq!(
            (t.record_len("s2", &a), t.record_len("s3", &a)),
            (Some(1), Some(2))
        );
    }

    #[test]
    fn ttl_retention_expires_released_records_only() {
        let t = table(None, Duration::from_millis(30));
        let a = ep("http://d0", 0);
        let hashes = block_hashes(&tokens(8, 1), 4);
        let lease = t.record("s", &a, hashes.clone());
        std::thread::sleep(Duration::from_millis(50));
        // Leased: never expires.
        assert_eq!(
            t.scores("s", &hashes, 9, &[a.clone()])
                .overlap_blocks
                .get(&a),
            Some(&2)
        );
        drop(lease);
        assert_eq!(
            t.scores("s", &hashes, 9, &[a.clone()])
                .overlap_blocks
                .get(&a),
            Some(&2)
        );
        std::thread::sleep(Duration::from_millis(50));
        assert!(t
            .scores("s", &hashes, 9, &[a.clone()])
            .overlap_blocks
            .is_empty());
        assert_eq!(t.resident_blocks(&a), 0);
    }

    #[test]
    fn finish_session_forgets_the_old_version_prefix() {
        let t = table(Some(100), Duration::from_secs(60));
        let (a, b) = (ep("http://d0", 0), ep("http://d1", 0));
        let hashes = block_hashes(&tokens(8, 1), 4);
        drop(t.record("s", &a, hashes.clone()));
        let lease = t.record("s", &b, hashes.clone());
        drop(t.record("other", &a, hashes.clone()));
        t.forget_session("s");
        assert!(t
            .scores("s", &hashes, 9, &[a.clone(), b.clone()])
            .overlap_blocks
            .is_empty());
        assert_eq!((t.resident_blocks(&a), t.resident_blocks(&b)), (2, 0));
        // The forgotten leg's late release must not resurrect or corrupt anything.
        drop(lease);
        assert_eq!(t.resident_blocks(&b), 0);
        assert_eq!(t.record_len("other", &a), Some(2));
    }

    #[test]
    fn a_repeated_leg_replaces_the_record_and_keeps_its_lease_count() {
        let t = table(Some(3), Duration::from_secs(60));
        let a = ep("http://d0", 0);
        let first = t.record("s", &a, block_hashes(&tokens(8, 1), 4));
        let second = t.record("s", &a, block_hashes(&tokens(12, 1), 4));
        assert_eq!((t.resident_blocks(&a), t.record_len("s", &a)), (3, Some(3)));
        drop(first);
        // Still leased by the second leg: a newcomer cannot evict it.
        let _other = t.record("o", &a, block_hashes(&tokens(4, 9), 4));
        assert_eq!(t.record_len("s", &a), Some(3));
        drop(second);
        assert_eq!(t.resident_blocks(&a), 3);
        assert_eq!(t.record_len("s", &a), Some(2));
    }

    /// [ROUTER-V2] Text blocks hash as before; image blocks also hash the
    /// image identity, so a swapped image breaks the shared prefix there.
    #[test]
    fn mm_block_hashes_keep_text_and_separate_images() {
        use crate::engine_block_hash::MmItem;
        let tokens: Vec<u32> = (0..64).map(|t| if (20..40).contains(&t) { 9 } else { t }).collect();
        let wide: Vec<u64> = tokens.iter().map(|&t| u64::from(t)).collect();
        assert_eq!(block_hashes_mm(&tokens, 16, &[]), block_hashes(&wide, 16));
        let img = |id: &str| vec![MmItem { identifier: id.into(), offset: 20, length: 20 }];
        let a = block_hashes_mm(&tokens, 16, &img("uuid:a"));
        let b = block_hashes_mm(&tokens, 16, &img("uuid:b"));
        assert_eq!(a[0], b[0], "block 0 has no image");
        assert_eq!(a[0], block_hashes(&wide, 16)[0]);
        assert_ne!(a[1], b[1]);
        assert_ne!(a[3], b[3], "the chain carries the difference");
    }
}
