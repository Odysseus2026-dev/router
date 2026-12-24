//! [KVBAL 2026-12-21] DeepSeek-style KV balance of the Decode choice made
//! after Prefill returned (Mooncake sequential dispatch). Default off.
//!
//! Why: a Decode engine with DP attention + EP MoE (DEP) runs its DP ranks in
//! lockstep; every MoE all-to-all waits for the slowest rank, and a rank's
//! attention time grows with the KV it holds. Two ranks with the same request
//! count can hold several times different KV when prompts range from a few
//! thousand to 192k tokens. DeepSeek's decode load balancer (open-infra-index
//! day 6, "Decode Load Balancer") balances KVCache usage across GPUs (core
//! attention) and request counts (dispatch).
//!
//! Committed KV of a D rank (router-local, the P/D ledger at (engine, rank)
//! granularity): the prompt blocks of its committed (pending + running) D legs
//! times the block size, plus `output_tokens` per committed leg (an output
//! reserve; 0 = prompt only -- the router does not see a leg's generated
//! tokens before it finishes).
//!
//! Cost, for a candidate rank r of engine e, with q = the request's prompt
//! tokens + `output_tokens`, kv(r) the committed KV of r, S(e) the sum over
//! the ranks of e (every rank in the ledger or among the candidates), n(e)
//! its rank count, and the pool = the candidates' engines (with the
//! long-context placement: its preferred engines):
//!
//! ```text
//! mean(e)   = (S(e) + q) / n(e)                   e's rank mean after placing on e
//! pool      = (sum_pool S + q) / sum_pool n       the pool's rank mean after placing
//! ref(e)    = max over e's ranks of kv            rank_ref "max" (default)
//!           | mean(e)                             rank_ref "mean"
//! rank(r)   = max(0, kv(r) + q - ref(e)) / pool   r against its lockstep group
//! engine(e) = max(0, mean(e) - pool) / pool       e's excess over the pool
//! cost(r)   = base(r) * (1 + alpha * rank(r) + beta * engine(e))
//! ```
//!
//! With `max` the rank term is how much the leg raises the engine's busiest
//! rank -- the lockstep step-time increase if a rank's attention time is
//! linear in its KV; a leg that fills a rank below the busiest one costs
//! nothing extra, so ranks equalize upward and a prefix rank that is not the
//! engine's busiest keeps its session. `mean` charges any excess over the
//! group mean (closer to the literal (kv / mean - 1)+ form). Both terms are
//! normalized by the pool mean, so one request placed on an idle engine is
//! not treated as a badly imbalanced group, and the factor is scale-free.
//!
//! `base` is the D choice's own cost: the prefix-aware Dynamo cost (prompt
//! blocks minus the credited local prefix) when it applies, else the
//! projected leg count (committed legs + 1). The factor is >= 1 and only
//! penalizes a leg that pushes its rank above the engine's reference and an
//! engine above the pool's mean, so a rank holding the session's prefix keeps
//! it unless it is clearly heavier than its siblings (prefix affinity), and
//! the busiest rank of a lockstep group is avoided first.
//!
//! Hard guard: a rank whose committed KV + q exceeds the per-rank capacity
//! (`capacity_tokens`, else the D prefix capacity) is never chosen while one
//! that fits exists. When none fits the leg is not refused (the engine would
//! queue it): the rank with the least overflow is chosen (`all_full`), except
//! inside the long-context placement's preferred set, which then falls back
//! to every candidate.
//!
//! Off (the default) leaves the D choice byte-identical: nothing here runs.

use super::pd_types::{Loads, PdEndpoint, Stage};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap};

pub const ENABLE_ENV: &str = "VLLM_ROUTER_KV_BALANCE";
pub const ALPHA_ENV: &str = "VLLM_ROUTER_KV_BALANCE_ALPHA";
pub const BETA_ENV: &str = "VLLM_ROUTER_KV_BALANCE_ENGINE_BETA";
pub const OUTPUT_TOKENS_ENV: &str = "VLLM_ROUTER_KV_BALANCE_OUTPUT_TOKENS";
pub const CAPACITY_TOKENS_ENV: &str = "VLLM_ROUTER_KV_BALANCE_CAPACITY_TOKENS";
pub const RANK_REF_ENV: &str = "VLLM_ROUTER_KV_BALANCE_RANK_REF";

/// Runtime keys (`/admin/pd_params`), in this order.
pub const KEYS: [&str; 6] = [
    "kv_balance",
    "kv_balance_alpha",
    "kv_balance_engine_beta",
    "kv_balance_output_tokens",
    "kv_balance_capacity_tokens",
    "kv_balance_rank_ref",
];
pub const WEIGHT_RANGE: (f64, f64) = (0.0, 64.0);
pub const OUTPUT_TOKENS_RANGE: (u64, u64) = (0, 1_048_576);
pub const CAPACITY_TOKENS_RANGE: (u64, u64) = (1, 1 << 40);

pub const DEFAULT_ALPHA: f64 = 0.5;
pub const DEFAULT_BETA: f64 = 0.5;

/// What a rank's KV is compared with inside its engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RankRef {
    /// The engine's busiest rank: only a leg that raises the lockstep
    /// group's maximum is charged, by how much it raises it.
    Max,
    /// The engine's rank mean after placing the leg.
    Mean,
}

impl RankRef {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "max" => Some(Self::Max),
            "mean" => Some(Self::Mean),
            _ => None,
        }
    }
}

/// The KV balance values (part of the runtime PD tuning).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KvBalanceParams {
    /// Startup-only, independent of the live KV tuning keys.
    #[serde(skip)]
    pub intra_engine: bool,
    #[serde(skip)]
    pub graph_sizes: std::sync::Arc<[usize]>,
    #[serde(rename = "kv_balance")]
    pub enabled: bool,
    /// Weight of a rank's excess over its engine's (lockstep group's) mean.
    #[serde(rename = "kv_balance_alpha")]
    pub alpha: f64,
    /// Weight of an engine's excess over the candidate pool's mean.
    #[serde(rename = "kv_balance_engine_beta")]
    pub beta: f64,
    /// Output reserve per committed leg, in tokens (0 = prompt only).
    #[serde(rename = "kv_balance_output_tokens")]
    pub output_tokens: u64,
    /// Per-rank KV capacity in tokens; `None` = the D prefix capacity
    /// (`VLLM_ROUTER_DECODE_PREFIX_CAPACITY_TOKENS`), none = no guard.
    #[serde(rename = "kv_balance_capacity_tokens")]
    pub capacity_tokens: Option<u64>,
    /// The rank term's reference inside the engine.
    #[serde(rename = "kv_balance_rank_ref")]
    pub rank_ref: RankRef,
}

impl Default for KvBalanceParams {
    fn default() -> Self {
        Self {
            enabled: false,
            intra_engine: false,
            graph_sizes: Default::default(),
            alpha: DEFAULT_ALPHA,
            beta: DEFAULT_BETA,
            output_tokens: 0,
            capacity_tokens: None,
            rank_ref: RankRef::Max,
        }
    }
}

fn number_in(value: &Value, (lo, hi): (f64, f64)) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && (lo..=hi).contains(v))
        .ok_or_else(|| format!("expected a number in [{lo}, {hi}]"))
}

fn integer_in(value: &Value, (lo, hi): (u64, u64)) -> Result<u64, String> {
    value
        .as_u64()
        .filter(|v| (lo..=hi).contains(v))
        .ok_or_else(|| format!("expected an integer in [{lo}, {hi}]"))
}

impl KvBalanceParams {
    /// Apply one runtime key; `None` when `key` is not a KV balance key.
    pub fn apply(&mut self, key: &str, value: &Value) -> Option<Result<(), String>> {
        Some(match key {
            "kv_balance" => value
                .as_bool()
                .map(|v| self.enabled = v)
                .ok_or_else(|| "expected true or false".into()),
            "kv_balance_alpha" => number_in(value, WEIGHT_RANGE).map(|v| self.alpha = v),
            "kv_balance_engine_beta" => number_in(value, WEIGHT_RANGE).map(|v| self.beta = v),
            "kv_balance_output_tokens" => {
                integer_in(value, OUTPUT_TOKENS_RANGE).map(|v| self.output_tokens = v)
            }
            "kv_balance_capacity_tokens" if value.is_null() => {
                self.capacity_tokens = None;
                Ok(())
            }
            "kv_balance_capacity_tokens" => integer_in(value, CAPACITY_TOKENS_RANGE)
                .map(|v| self.capacity_tokens = Some(v))
                .map_err(|e| format!("{e} or null (= the D prefix capacity)")),
            "kv_balance_rank_ref" => value
                .as_str()
                .and_then(RankRef::parse)
                .map(|v| self.rank_ref = v)
                .ok_or_else(|| "expected \"max\" or \"mean\"".into()),
            _ => return None,
        })
    }

    /// Add the startup values of the environment to an update body (checked
    /// with every other key by the caller's update).
    pub fn env_body(
        env: &impl Fn(&str) -> Option<String>,
        body: &mut Map<String, Value>,
    ) -> Result<(), String> {
        let get = |name: &str| {
            env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        if let Some(raw) = get(ENABLE_ENV) {
            let on = match raw.as_str() {
                "1" | "true" => true,
                "0" | "false" => false,
                other => {
                    return Err(format!(
                        "{ENABLE_ENV}={other:?}: expected one of 0, 1, false, true"
                    ))
                }
            };
            body.insert("kv_balance".into(), json!(on));
        }
        if let Some(raw) = get(RANK_REF_ENV) {
            body.insert("kv_balance_rank_ref".into(), json!(raw));
        }
        for (name, key) in [
            (ALPHA_ENV, "kv_balance_alpha"),
            (BETA_ENV, "kv_balance_engine_beta"),
            (OUTPUT_TOKENS_ENV, "kv_balance_output_tokens"),
            (CAPACITY_TOKENS_ENV, "kv_balance_capacity_tokens"),
        ] {
            if let Some(raw) = get(name) {
                let value: Value = serde_json::from_str(&raw)
                    .ok()
                    .filter(Value::is_number)
                    .ok_or_else(|| format!("{name}={raw:?}: expected a number"))?;
                body.insert(key.into(), value);
            }
        }
        Ok(())
    }

    pub fn ranges() -> Value {
        json!({
            "kv_balance_alpha": [WEIGHT_RANGE.0, WEIGHT_RANGE.1],
            "kv_balance_engine_beta": [WEIGHT_RANGE.0, WEIGHT_RANGE.1],
            "kv_balance_output_tokens": [OUTPUT_TOKENS_RANGE.0, OUTPUT_TOKENS_RANGE.1],
            "kv_balance_capacity_tokens": [CAPACITY_TOKENS_RANGE.0, CAPACITY_TOKENS_RANGE.1],
            "kv_balance_rank_ref": ["max", "mean"],
        })
    }

    pub fn publish(&self) {
        let set = |name: &'static str, value: f64| {
            metrics::gauge!("vllm_router_pd_param", "name" => name).set(value);
        };
        set("kv_balance", f64::from(u8::from(self.enabled)));
        set("kv_balance_alpha", self.alpha);
        set("kv_balance_engine_beta", self.beta);
        set("kv_balance_output_tokens", self.output_tokens as f64);
        set(
            "kv_balance_capacity_tokens",
            self.capacity_tokens.map_or(-1.0, |c| c as f64),
        );
        set(
            "kv_balance_rank_ref_max",
            f64::from(u8::from(self.rank_ref == RankRef::Max)),
        );
    }
}

/// The KV balance inputs of one D choice; exists only while it is on.
#[derive(Debug, Clone, PartialEq)]
pub struct KvBalanceRequest {
    pub intra_engine: bool,
    pub graph_sizes: std::sync::Arc<[usize]>,
    pub alpha: f64,
    pub beta: f64,
    pub block_size: u64,
    pub output_tokens: u64,
    /// Tokens the chosen rank is charged: prompt blocks x block size + the
    /// output reserve.
    pub request_tokens: u64,
    /// Per-rank capacity in tokens; `None` = no guard.
    pub capacity_tokens: Option<u64>,
    pub rank_ref: RankRef,
}

impl KvBalanceRequest {
    /// `None` when the balance is off. `default_capacity_tokens` is the D
    /// prefix capacity, used when `capacity_tokens` is unset.
    pub fn new(
        params: &KvBalanceParams,
        block_size: u64,
        request_blocks: u64,
        default_capacity_tokens: Option<u64>,
    ) -> Option<Self> {
        params.enabled.then(|| Self {
            intra_engine: params.intra_engine,
            graph_sizes: params.graph_sizes.clone(),
            alpha: params.alpha,
            beta: params.beta,
            block_size: block_size.max(1),
            output_tokens: params.output_tokens,
            request_tokens: request_blocks
                .saturating_mul(block_size.max(1))
                .saturating_add(params.output_tokens),
            capacity_tokens: params.capacity_tokens.or(default_capacity_tokens),
            rank_ref: params.rank_ref,
        })
    }

    /// Committed KV tokens of one D rank in the ledger.
    pub(super) fn committed(&self, loads: &Loads, endpoint: &PdEndpoint) -> u64 {
        loads
            .get(&(Stage::Decode, endpoint.clone()))
            .map_or(0, |load| {
                load.decode_blocks
                    .saturating_mul(self.block_size)
                    .saturating_add(
                        self.output_tokens
                            .saturating_mul(load.occupancy(Stage::Decode) as u64),
                    )
            })
    }
}

/// Per-engine view: every rank of the engine in the ledger or among the
/// candidates, with its committed KV tokens.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineKv {
    pub ranks: Vec<(Option<usize>, u64)>,
    pub sum: u64,
}

impl EngineKv {
    pub fn max_mean_ratio(&self) -> f64 {
        let mean = self.sum as f64 / self.ranks.len().max(1) as f64;
        let max = self.ranks.iter().map(|(_, kv)| *kv).max().unwrap_or(0);
        if mean > 0.0 {
            max as f64 / mean
        } else {
            1.0
        }
    }
}

/// The balanced costs of one candidate set (same order as the candidates).
#[derive(Debug, Clone)]
pub struct Balanced {
    pub base: Vec<f64>,
    pub costs: Vec<f64>,
    pub committed: Vec<u64>,
    pub fits: Vec<bool>,
    /// Tokens over capacity after placing the request (0 when it fits).
    pub overflow: Vec<u64>,
    pub engines: HashMap<String, EngineKv>,
}

/// Balance `base` (the D choice's own cost per candidate).
pub(super) fn balance(
    request: &KvBalanceRequest,
    loads: &Loads,
    candidates: &[PdEndpoint],
    base: &[f64],
) -> Balanced {
    // Every rank of every candidate engine: candidates and ledger entries.
    let mut ranks: HashMap<&str, BTreeSet<Option<usize>>> = HashMap::new();
    for endpoint in candidates {
        ranks
            .entry(endpoint.http_url.as_str())
            .or_default()
            .insert(endpoint.dp_rank);
    }
    for (stage, endpoint) in loads.keys() {
        if *stage == Stage::Decode {
            if let Some(set) = ranks.get_mut(endpoint.http_url.as_str()) {
                set.insert(endpoint.dp_rank);
            }
        }
    }
    let engines: HashMap<String, EngineKv> = ranks
        .into_iter()
        .map(|(url, set)| {
            let ranks: Vec<(Option<usize>, u64)> = set
                .into_iter()
                .map(|dp_rank| {
                    let endpoint = PdEndpoint {
                        http_url: url.to_owned(),
                        dp_rank,
                    };
                    (dp_rank, request.committed(loads, &endpoint))
                })
                .collect();
            let sum = ranks.iter().map(|(_, kv)| *kv).sum();
            (url.to_owned(), EngineKv { ranks, sum })
        })
        .collect();
    let q = request.request_tokens as f64;
    let pool_sum: f64 = engines.values().map(|engine| engine.sum as f64).sum();
    let pool_ranks: usize = engines.values().map(|engine| engine.ranks.len()).sum();
    let pool_mean = (pool_sum + q) / pool_ranks.max(1) as f64;
    let mut out = Balanced {
        base: base.to_vec(),
        costs: Vec::with_capacity(candidates.len()),
        committed: Vec::with_capacity(candidates.len()),
        fits: Vec::with_capacity(candidates.len()),
        overflow: Vec::with_capacity(candidates.len()),
        engines: HashMap::new(),
    };
    for (endpoint, &base) in candidates.iter().zip(base) {
        let engine = &engines[endpoint.http_url.as_str()];
        let kv = request.committed(loads, endpoint);
        let engine_mean = (engine.sum as f64 + q) / engine.ranks.len().max(1) as f64;
        let reference = match request.rank_ref {
            RankRef::Max => engine.ranks.iter().map(|(_, kv)| *kv).max().unwrap_or(0) as f64,
            RankRef::Mean => engine_mean,
        };
        let (rank_term, engine_term) = if pool_mean > 0.0 {
            (
                (kv as f64 + q - reference).max(0.0) / pool_mean,
                (engine_mean - pool_mean).max(0.0) / pool_mean,
            )
        } else {
            (0.0, 0.0)
        };
        let factor = 1.0 + request.alpha * rank_term + request.beta * engine_term;
        let after = kv.saturating_add(request.request_tokens);
        let overflow = request
            .capacity_tokens
            .map_or(0, |capacity| after.saturating_sub(capacity));
        out.costs.push(base * factor);
        out.committed.push(kv);
        out.fits.push(overflow == 0);
        out.overflow.push(overflow);
    }
    out.engines = engines;
    out
}

/// How the balance shaped one D choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The pick is among the base cost's minima (same class as without).
    Kept,
    /// The balance moved the pick off the base cost's minima.
    Changed,
    /// Every base-cost minimum would overflow its capacity.
    CapacityGuard,
    /// No candidate fits; the least overflow was chosen.
    AllFull,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kept => "kept",
            Self::Changed => "changed",
            Self::CapacityGuard => "capacity_guard",
            Self::AllFull => "all_full",
        }
    }
}

/// Milli resolution integer ranks for the rotating-tie picker.
fn milli(cost: f64) -> usize {
    (cost * 1000.0).round() as usize
}

impl Balanced {
    /// The chosen candidate (index into the candidates). `pick_decode` is the
    /// kv_aware argmin with rotating ties; called only over the fitting
    /// candidates. `strict` refuses (None) when no candidate fits.
    pub fn pick(
        &self,
        strict: bool,
        pick_decode: impl FnOnce(&[usize]) -> Option<usize>,
    ) -> Option<(usize, Outcome)> {
        if self.costs.is_empty() {
            return None;
        }
        let fitting: Vec<usize> = (0..self.costs.len()).filter(|&i| self.fits[i]).collect();
        let (picked, all_full) = if fitting.is_empty() {
            if strict {
                return None;
            }
            let picked = (0..self.costs.len()).min_by(|&a, &b| {
                self.overflow[a]
                    .cmp(&self.overflow[b])
                    .then_with(|| self.costs[a].total_cmp(&self.costs[b]))
            })?;
            (picked, true)
        } else {
            let ranks: Vec<usize> = fitting.iter().map(|&i| milli(self.costs[i])).collect();
            (fitting[pick_decode(&ranks)?], false)
        };
        Some((picked, self.outcome(picked, all_full)))
    }

    /// Refine only the engine selected by KV balance. Never sacrifice an
    /// estimated prefix hit or displace the least-overflow fallback.
    pub(super) fn refine_rank(
        &self,
        picked: usize,
        outcome: Outcome,
        graph_sizes: &[usize],
        loads: &Loads,
        candidates: &[PdEndpoint],
        prefix: Option<&super::pd_decode_prefix::DecodePrefixScores>,
    ) -> (usize, Outcome) {
        let original = &candidates[picked];
        if !self.fits[picked] || original.dp_rank.is_none() {
            return (picked, outcome);
        }
        let overlap = |ep: &PdEndpoint| {
            prefix
                .and_then(|p| p.overlap_blocks.get(ep))
                .copied()
                .unwrap_or(0)
        };
        let credited = overlap(original);
        let load = |ep: &PdEndpoint| {
            loads
                .get(&(Stage::Decode, ep.clone()))
                .copied()
                .unwrap_or_default()
        };
        let current = load(original);
        if current.measured_decode_requests != current.occupancy(Stage::Decode) {
            return (picked, outcome);
        }
        // Include siblings outside the candidate set. They still participate
        // in the engine's common graph. A rank below the current peak can
        // accept a request without raising it.
        let peak = if graph_sizes.is_empty() {
            0
        } else {
            loads
                .iter()
                .filter(|((stage, ep), _)| {
                    *stage == Stage::Decode && ep.http_url == original.http_url
                })
                .map(|(_, l)| l.occupancy(Stage::Decode))
                .max()
                .unwrap_or(0)
        };
        let score = |n: usize, prompt_tokens: u64| {
            let tier =
                super::pd_intra_engine::graph_tier(graph_sizes, peak.max(n.saturating_add(1)));
            // The incoming length is common to all siblings. Compare the
            // sum of their live prompt lengths, including cached tokens.
            (tier, prompt_tokens)
        };
        let mut chosen = picked;
        let mut best = score(
            current.measured_decode_requests,
            current.decode_prompt_tokens,
        );
        for (i, ep) in candidates.iter().enumerate() {
            if i == picked
                || ep.http_url != original.http_url
                || ep.dp_rank.is_none()
                || !self.fits[i]
                || overlap(ep) < credited
            {
                continue;
            }
            let sample = load(ep);
            if sample.measured_decode_requests != sample.occupancy(Stage::Decode) {
                continue;
            }
            let value = score(sample.measured_decode_requests, sample.decode_prompt_tokens);
            if value < best {
                chosen = i;
                best = value;
            }
        }
        if chosen == picked {
            return (picked, outcome);
        }
        metrics::counter!("vllm_router_pd_intra_engine_moves_total", "stage" => "decode")
            .increment(1);
        (chosen, self.outcome(chosen, false))
    }

    fn outcome(&self, picked: usize, all_full: bool) -> Outcome {
        let base_min = self
            .base
            .iter()
            .map(|b| milli(*b))
            .min()
            .expect("nonempty candidates");
        if all_full {
            Outcome::AllFull
        } else if milli(self.base[picked]) == base_min {
            Outcome::Kept
        } else if (0..self.base.len())
            .filter(|&i| milli(self.base[i]) == base_min)
            .all(|i| !self.fits[i])
        {
            Outcome::CapacityGuard
        } else {
            Outcome::Changed
        }
    }

    /// Metrics of one balanced D choice: the outcome, and the committed KV
    /// of the chosen engine's ranks (before this leg) with its max/mean.
    pub(super) fn publish(&self, outcome: Outcome, chosen: &PdEndpoint) {
        metrics::counter!("vllm_router_pd_kv_balance_decisions_total",
            "outcome" => outcome.as_str())
        .increment(1);
        if let Some(engine) = self.engines.get(&chosen.http_url) {
            for (rank, kv) in &engine.ranks {
                let rank = rank.map_or_else(|| "aggregate".to_owned(), |r| r.to_string());
                metrics::gauge!("vllm_router_pd_kv_balance_committed_tokens",
                    "worker" => chosen.http_url.clone(), "rank" => rank)
                .set(*kv as f64);
            }
            metrics::gauge!("vllm_router_pd_kv_balance_engine_max_mean",
                "worker" => chosen.http_url.clone())
            .set(engine.max_mean_ratio());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routers::http::pd_types::PdLoadSample;

    fn ep(engine: usize, rank: usize) -> PdEndpoint {
        PdEndpoint {
            http_url: format!("http://d{engine}"),
            dp_rank: Some(rank),
        }
    }

    fn loads(entries: &[(PdEndpoint, u64, usize)]) -> Loads {
        entries
            .iter()
            .map(|(endpoint, blocks, legs)| {
                (
                    (Stage::Decode, endpoint.clone()),
                    PdLoadSample {
                        active_decode_requests: *legs,
                        decode_blocks: *blocks,
                        ..Default::default()
                    },
                )
            })
            .collect()
    }

    fn request(alpha: f64, beta: f64, blocks: u64, capacity: Option<u64>) -> KvBalanceRequest {
        let params = KvBalanceParams {
            enabled: true,
            alpha,
            beta,
            ..Default::default()
        };
        KvBalanceRequest::new(&params, 64, blocks, capacity).unwrap()
    }

    fn first(ranks: &[usize]) -> Option<usize> {
        ranks
            .iter()
            .enumerate()
            .min_by_key(|(_, r)| **r)
            .map(|(i, _)| i)
    }

    #[test]
    fn off_builds_no_request_and_params_parse() {
        assert!(KvBalanceRequest::new(&KvBalanceParams::default(), 64, 10, None).is_none());
        let mut p = KvBalanceParams::default();
        assert!(p.apply("long_mode", &json!("off")).is_none());
        assert!(p.apply("kv_balance_alpha", &json!(65.0)).unwrap().is_err());
        assert!(p.apply("kv_balance", &json!("true")).unwrap().is_err());
        assert!(p
            .apply("kv_balance_capacity_tokens", &json!(0))
            .unwrap()
            .is_err());
        p.apply("kv_balance_capacity_tokens", &json!(1000))
            .unwrap()
            .unwrap();
        assert_eq!(p.capacity_tokens, Some(1000));
        p.apply("kv_balance_capacity_tokens", &Value::Null)
            .unwrap()
            .unwrap();
        assert_eq!(p.capacity_tokens, None);
        let env = |name: &str| {
            match name {
                ENABLE_ENV => Some("1"),
                ALPHA_ENV => Some("2.5"),
                OUTPUT_TOKENS_ENV => Some("2048"),
                _ => None,
            }
            .map(String::from)
        };
        let mut body = Map::new();
        KvBalanceParams::env_body(&env, &mut body).unwrap();
        assert_eq!(
            Value::Object(body),
            json!({"kv_balance": true, "kv_balance_alpha": 2.5, "kv_balance_output_tokens": 2048})
        );
        let bad = |name: &str| (name == ENABLE_ENV).then(|| "yes".to_string());
        assert!(KvBalanceParams::env_body(&bad, &mut Map::new()).is_err());
        // capacity falls back to the D prefix capacity
        let on = KvBalanceParams {
            enabled: true,
            output_tokens: 100,
            ..Default::default()
        };
        let r = KvBalanceRequest::new(&on, 64, 10, Some(5000)).unwrap();
        assert_eq!((r.request_tokens, r.capacity_tokens), (740, Some(5000)));
    }

    #[test]
    fn equal_requests_unequal_kv_prefers_the_lighter_rank_of_the_engine() {
        // Two ranks with 3 legs each; d0/0 holds 3x the KV of d0/1.
        let l = loads(&[(ep(0, 0), 3000, 3), (ep(0, 1), 1000, 3)]);
        let c = [ep(0, 0), ep(0, 1)];
        let base = [4.0, 4.0]; // occupancy + 1: equal
        let b = balance(&request(1.0, 0.0, 100, None), &l, &c, &base);
        assert!(b.costs[0] > b.costs[1], "{:?}", b.costs);
        assert_eq!(b.pick(false, first), Some((1, Outcome::Kept)));
        assert_eq!(b.engines["http://d0"].max_mean_ratio(), 1.5);
    }

    #[test]
    fn a_strong_prefix_hit_still_wins_when_the_imbalance_is_small() {
        // The request has 1100 blocks; d0/0 holds 1000 of them locally
        // (Dynamo cost: active + request - overlap).
        let c = [ep(0, 0), ep(0, 1)];
        let cost = |a0: u64, a1: u64| {
            let l = loads(&[(ep(0, 0), a0, 5), (ep(0, 1), a1, 5)]);
            let base = [(a0 + 1_100 - 1_000) as f64, (a1 + 1_100) as f64];
            balance(&request(1.0, 1.0, 1_100, None), &l, &c, &base).pick(false, first)
        };
        // 2% above its sibling: the prefix keeps the leg.
        assert_eq!(cost(10_200, 10_000), Some((0, Outcome::Kept)));
        // 6% above: still the cheaper base cost, but clearly heavier -> moved.
        assert_eq!(cost(10_600, 10_000), Some((1, Outcome::Changed)));
        // 20% above: the base cost alone already avoids it.
        assert_eq!(cost(12_000, 10_000), Some((1, Outcome::Kept)));
    }

    #[test]
    fn capacity_guard_never_picks_an_overflowing_rank_while_one_fits() {
        // capacity 64k tokens = 1000 blocks; d0/0 at 990 blocks cannot take 20.
        let l = loads(&[(ep(0, 0), 990, 1), (ep(0, 1), 500, 9)]);
        let c = [ep(0, 0), ep(0, 1)];
        let base = [2.0, 10.0];
        let b = balance(&request(0.0, 0.0, 20, Some(64_000)), &l, &c, &base);
        assert_eq!(b.fits, vec![false, true]);
        assert_eq!(b.pick(false, first), Some((1, Outcome::CapacityGuard)));
        // none fits: strict refuses, non-strict takes the least overflow
        let l = loads(&[(ep(0, 0), 990, 1), (ep(0, 1), 995, 1)]);
        let b = balance(&request(0.0, 0.0, 20, Some(64_000)), &l, &c, &base);
        assert_eq!(b.pick(true, first), None);
        assert_eq!(b.pick(false, first), Some((0, Outcome::AllFull)));
    }

    #[test]
    fn max_reference_charges_only_a_raise_of_the_busiest_rank() {
        let l = loads(&[
            (ep(0, 0), 3000, 1),
            (ep(0, 1), 2000, 1),
            (ep(0, 2), 1000, 1),
        ]);
        let c = [ep(0, 0), ep(0, 1), ep(0, 2)];
        let base = [2.0; 3];
        let mut r = request(1.0, 0.0, 500, None);
        assert_eq!(r.rank_ref, RankRef::Max);
        let b = balance(&r, &l, &c, &base);
        // 2000 + 500 and 1000 + 500 stay below the busiest rank (3000)
        assert_eq!(b.costs[1..], [2.0, 2.0]);
        assert!(b.costs[0] > 2.0);
        // mean: 2000 + 500 is above the group mean (6500 / 3) and is charged
        r.rank_ref = RankRef::Mean;
        let b = balance(&r, &l, &c, &base);
        assert!(b.costs[1] > 2.0 && b.costs[2] == 2.0, "{:?}", b.costs);
    }

    #[test]
    fn engine_term_compares_whole_lockstep_groups() {
        // d0 is twice as loaded as d1, evenly inside; the ranks tie on base.
        let l = loads(&[
            (ep(0, 0), 2000, 2),
            (ep(0, 1), 2000, 2),
            (ep(1, 0), 1000, 2),
            (ep(1, 1), 1000, 2),
        ]);
        let c = [ep(0, 0), ep(0, 1), ep(1, 0), ep(1, 1)];
        let base = [3.0; 4];
        let b = balance(&request(1.0, 1.0, 10, None), &l, &c, &base);
        assert!(b.costs[2] < b.costs[0] && b.costs[3] < b.costs[1]);
        // beta 0: the engine level does not matter, only the rank in its group
        let b = balance(&request(1.0, 0.0, 10, None), &l, &c, &base);
        assert!((b.costs[0] - b.costs[2]).abs() < 1e-9, "{:?}", b.costs);
        // ranks of an engine that are not candidates still count in its mean
        let b = balance(&request(1.0, 0.0, 10, None), &l, &c[..1], &base[..1]);
        assert_eq!(b.engines["http://d0"].ranks.len(), 2);
    }

    // ---- through the D choice (pd_router::select_decode_stage*) ----

    use crate::core::{DPAwareWorker, Worker, WorkerType};
    use crate::policies::KvAwarePolicy;
    use crate::routers::http::pd_decode_prefix::DecodePrefixScores;
    use crate::routers::http::pd_router::{select_decode_stage, select_decode_stage_kv};
    use crate::routers::http::pd_types::PdRequestContext;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::sync::Arc;

    pub(crate) fn dep_workers(engines: usize, dp: usize) -> Vec<Arc<dyn Worker>> {
        (0..engines)
            .flat_map(|e| {
                (0..dp).map(move |rank| {
                    Arc::new(DPAwareWorker::new(
                        format!("http://d{e}"),
                        rank,
                        dp,
                        WorkerType::Decode,
                    )) as Arc<dyn Worker>
                })
            })
            .collect()
    }

    pub(crate) fn context() -> PdRequestContext<'static> {
        PdRequestContext {
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            cache_salt: None,
            route: "/v1/completions",
            prefill_admission: None,
            prefill_affinity: None,
        }
    }

    fn charge(loads: &mut Loads, endpoint: &PdEndpoint, blocks: u64, sign: i64) {
        let key = (Stage::Decode, endpoint.clone());
        let load = loads.entry(key.clone()).or_default();
        if sign > 0 {
            load.active_decode_requests += 1;
            load.decode_blocks += blocks;
        } else {
            load.active_decode_requests -= 1;
            load.decode_blocks -= blocks;
            if load.active_decode_requests == 0 && load.decode_blocks == 0 {
                loads.remove(&key);
            }
        }
    }

    /// With both weights 0 and no capacity the balanced path keeps exactly
    /// the kv_aware D choice (same costs, same rotating ties), and with the
    /// balance off nothing of it runs: a randomized arrival/finish trace over
    /// 3 DEP4 engines, prefix-aware and plain, picks identically.
    #[test]
    fn zero_weights_and_off_pick_exactly_like_kv_aware_on_a_random_trace() {
        let workers = dep_workers(3, 4);
        let endpoints: Vec<PdEndpoint> = workers
            .iter()
            .map(|w| PdEndpoint::for_worker(w.as_ref()))
            .collect();
        for with_prefix in [false, true] {
            let reference = KvAwarePolicy::default();
            let balanced = KvAwarePolicy::default();
            let off = KvAwarePolicy::default();
            let zero = KvBalanceRequest::new(
                &KvBalanceParams {
                    enabled: true,
                    alpha: 0.0,
                    beta: 0.0,
                    ..Default::default()
                },
                64,
                0,
                None,
            )
            .unwrap();
            let mut rng = StdRng::seed_from_u64(7 + u64::from(with_prefix));
            let mut loads = Loads::new();
            let mut live: Vec<(PdEndpoint, u64)> = Vec::new();
            for step in 0..3000 {
                if !live.is_empty() && rng.random_bool(0.45) {
                    let (endpoint, blocks) = live.swap_remove(rng.random_range(0..live.len()));
                    charge(&mut loads, &endpoint, blocks, -1);
                    continue;
                }
                let blocks = rng.random_range(1..3000u64);
                let prefix = with_prefix.then(|| DecodePrefixScores {
                    request_blocks: blocks,
                    overlap_blocks: (0..rng.random_range(0..3usize))
                        .map(|_| {
                            (
                                endpoints[rng.random_range(0..endpoints.len())].clone(),
                                rng.random_range(0..=blocks),
                            )
                        })
                        .collect(),
                    overlap_score_credit: 1.0,
                    active_request_weight: 0.0,
                });
                let want =
                    select_decode_stage(&loads, &workers, &reference, &context(), prefix.as_ref())
                        .unwrap();
                let got = select_decode_stage_kv(
                    &loads,
                    &workers,
                    &balanced,
                    &context(),
                    prefix.as_ref(),
                    Some((&zero, false)),
                )
                .unwrap();
                let plain = select_decode_stage_kv(
                    &loads,
                    &workers,
                    &off,
                    &context(),
                    prefix.as_ref(),
                    None,
                )
                .unwrap();
                assert_eq!(
                    want.endpoint, got.endpoint,
                    "step {step} prefix {with_prefix}"
                );
                assert_eq!(
                    want.endpoint, plain.endpoint,
                    "step {step} prefix {with_prefix}"
                );
                assert_eq!(want.score, plain.score);
                charge(&mut loads, &want.endpoint, blocks, 1);
                live.push((want.endpoint, blocks));
            }
        }
    }

    #[test]
    fn decode_stage_balances_kv_inside_the_engine_and_guards_capacity() {
        let workers = dep_workers(1, 2);
        let ep0 = PdEndpoint::for_worker(workers[0].as_ref());
        let ep1 = PdEndpoint::for_worker(workers[1].as_ref());
        let policy = KvAwarePolicy::default();
        // equal legs (2 each), rank 0 holds 4x the prompt blocks of rank 1
        let mut l = Loads::new();
        charge(&mut l, &ep0, 2000, 1);
        charge(&mut l, &ep0, 2000, 1);
        charge(&mut l, &ep1, 500, 1);
        charge(&mut l, &ep1, 500, 1);
        let on = KvBalanceRequest::new(
            &KvBalanceParams {
                enabled: true,
                ..Default::default()
            },
            64,
            100,
            None,
        )
        .unwrap();
        for _ in 0..4 {
            // kv_aware alone rotates between the tied ranks; balanced never
            // sends the leg to the heavy rank
            let d =
                select_decode_stage_kv(&l, &workers, &policy, &context(), None, Some((&on, false)))
                    .unwrap();
            assert_eq!(d.endpoint, ep1);
        }
        // capacity 2050 blocks: rank 1 (1000 + 100) fits, rank 0 does not,
        // even with a full local prefix on rank 0
        let guarded = KvBalanceRequest {
            capacity_tokens: Some(2050 * 64),
            alpha: 0.0,
            beta: 0.0,
            ..on.clone()
        };
        let prefix = DecodePrefixScores {
            request_blocks: 100,
            overlap_blocks: [(ep0.clone(), 100)].into_iter().collect(),
            overlap_score_credit: 1.0,
            active_request_weight: 0.0,
        };
        let without =
            select_decode_stage(&l, &workers, &policy, &context(), Some(&prefix)).unwrap();
        assert_eq!(without.endpoint, ep1, "Dynamo cost: 4000 vs 1100");
        let mut heavy = l.clone();
        heavy
            .get_mut(&(Stage::Decode, ep1.clone()))
            .unwrap()
            .decode_blocks = 2000;
        heavy
            .get_mut(&(Stage::Decode, ep0.clone()))
            .unwrap()
            .decode_blocks = 1990;
        let without =
            select_decode_stage(&heavy, &workers, &policy, &context(), Some(&prefix)).unwrap();
        assert_eq!(
            without.endpoint, ep0,
            "the prefix wins on cost: 1990 vs 2100"
        );
        // ... but rank 0 cannot take 100 more blocks; rank 1 cannot either:
        // non-strict takes the least overflow, strict refuses
        let both_full = select_decode_stage_kv(
            &heavy,
            &workers,
            &policy,
            &context(),
            Some(&prefix),
            Some((&guarded, true)),
        );
        assert!(both_full.is_none());
        heavy
            .get_mut(&(Stage::Decode, ep1.clone()))
            .unwrap()
            .decode_blocks = 1900;
        let d = select_decode_stage_kv(
            &heavy,
            &workers,
            &policy,
            &context(),
            Some(&prefix),
            Some((&guarded, true)),
        )
        .unwrap();
        assert_eq!(d.endpoint, ep1, "only rank 1 fits (1900 + 100 <= 2050)");
    }

    #[test]
    fn intra_engine_decode_uses_length_within_the_shared_graph_tier() {
        use crate::routers::http::pd_decode_bucket::PdTuningParams;
        let workers = dep_workers(2, 4);
        let endpoints: Vec<_> = workers
            .iter()
            .map(|w| PdEndpoint::for_worker(w.as_ref()))
            .collect();
        let pick = |counts: [usize; 4],
                    graph: Option<&str>,
                    credit: u64,
                    capacity: Option<u64>,
                    enabled: bool| {
            let mut l = Loads::new();
            // Ranks 0 and 1 have 100 and 120 blocks. Another engine has a
            // shorter alternative than rank 1, but the base pick is on d0.
            for (i, blocks) in [100, 120, 130, 180, 110, 170, 180, 210]
                .into_iter()
                .enumerate()
            {
                let n = if i < 4 { counts[i] } else { 1 };
                let x = l.entry((Stage::Decode, endpoints[i].clone())).or_default();
                x.active_decode_requests = n;
                x.measured_decode_requests = n;
                x.decode_blocks = blocks;
                x.decode_prompt_tokens = blocks * 64;
            }
            let params = PdTuningParams::from_env(
                |key| match key {
                    ENABLE_ENV => Some("1".into()),
                    "VLLM_ROUTER_PD_INTRA_ENGINE_BALANCE" if enabled => Some("1".into()),
                    "VLLM_ROUTER_PD_DECODE_GRAPH_SIZES" => graph.map(str::to_owned),
                    _ => None,
                },
                true,
                1.0,
            )
            .unwrap();
            let req = KvBalanceRequest::new(&params.kv_balance, 64, 20, capacity).unwrap();
            let prefix = DecodePrefixScores {
                request_blocks: 20,
                overlap_blocks: [(endpoints[0].clone(), credit)].into_iter().collect(),
                overlap_score_credit: 1.0,
                active_request_weight: 0.0,
            };
            select_decode_stage_kv(
                &l,
                &workers,
                &KvAwarePolicy::default(),
                &context(),
                Some(&prefix),
                Some((&req, false)),
            )
            .unwrap()
            .worker_index
        };
        let sizes = Some("26,52,103,154");
        // Count alone would choose rank 3. Away from a boundary length wins.
        assert_eq!(pick([51, 40, 35, 1], sizes, 0, None, true), 0);
        assert_eq!(pick([52, 40, 35, 1], None, 0, None, true), 0);
        assert_eq!(pick([52, 40, 35, 1], sizes, 0, None, false), 0);
        assert_eq!(pick([52, 40, 35, 1], sizes, 0, None, true), 1);
        assert_eq!(pick([52, 40, 35, 1], Some("26,56,103"), 0, None, true), 0);
        assert_eq!(pick([154, 140, 135, 1], sizes, 0, None, true), 1);
        // A sibling already needs the larger graph. No additional tier cost.
        assert_eq!(pick([52, 53, 35, 1], sizes, 0, None, true), 0);
        assert_eq!(pick([52; 4], sizes, 0, None, true), 0);
        // Prefix and capacity remain hard guards, including all-full fallback.
        assert_eq!(pick([52, 40, 35, 1], sizes, 1, None, true), 0);
        assert_eq!(pick([52, 40, 35, 1], sizes, 0, Some(125 * 64), true), 0);
        assert_eq!(pick([52, 40, 35, 1], sizes, 0, Some(99 * 64), true), 0);
    }

    #[test]
    fn intra_engine_decode_prefers_shorter_unrounded_lengths() {
        let workers = dep_workers(1, 2);
        let mut l = Loads::new();
        for (i, w) in workers.iter().enumerate() {
            let x = l
                .entry((Stage::Decode, PdEndpoint::for_worker(w.as_ref())))
                .or_default();
            x.active_decode_requests = 1;
            x.pending_decode_requests = i;
            x.measured_decode_requests = 1 + i;
            x.decode_blocks = 20;
            x.decode_prompt_tokens = if i == 0 { 1279 } else { 1200 };
        }
        let mut req = request(0.5, 0.5, 1, None);
        req.intra_engine = true;
        let choose = |l: &Loads| {
            select_decode_stage_kv(
                l,
                &workers,
                &KvAwarePolicy::default(),
                &context(),
                None,
                Some((&req, false)),
            )
            .unwrap()
            .worker_index
        };
        assert_eq!(choose(&l), 1);
        l.get_mut(&(Stage::Decode, PdEndpoint::for_worker(workers[1].as_ref())))
            .unwrap()
            .measured_decode_requests -= 1;
        assert_eq!(choose(&l), 0);
    }

    #[test]
    fn intra_engine_dp4_length_replay_avoids_graph_expansion() {
        // Cold traffic, one engine. Reuse identical arrivals and retirements
        // while keeping 196 requests live near the 52-request boundary.
        let workers = dep_workers(1, 4);
        let replay = |sizes: &[usize]| {
            let policy = KvAwarePolicy::default();
            let mut loads = Loads::new();
            let mut live = std::collections::VecDeque::<(PdEndpoint, u64)>::new();
            let mut rng = StdRng::seed_from_u64(42);
            let (mut expanded, mut peak_sum) = (0, 0u64);
            for i in 0..2196 {
                if live.len() == 196 {
                    let (ep, n) = live.pop_front().unwrap();
                    let x = loads.get_mut(&(Stage::Decode, ep)).unwrap();
                    x.active_decode_requests -= 1;
                    x.measured_decode_requests -= 1;
                    x.decode_blocks -= n.div_ceil(64);
                    x.decode_prompt_tokens -= n;
                }
                let n: u64 = rng.random_range(1..=160_000);
                let blocks = n.div_ceil(64);
                let mut req = request(0.5, 0.5, blocks, None);
                req.intra_engine = true;
                req.graph_sizes = sizes.into();
                let prefix = DecodePrefixScores {
                    request_blocks: blocks,
                    overlap_blocks: HashMap::new(),
                    overlap_score_credit: 1.0,
                    active_request_weight: 0.0,
                };
                let d = select_decode_stage_kv(
                    &loads,
                    &workers,
                    &policy,
                    &context(),
                    Some(&prefix),
                    Some((&req, false)),
                )
                .unwrap();
                let x = loads
                    .entry((Stage::Decode, d.endpoint.clone()))
                    .or_default();
                x.active_decode_requests += 1;
                x.measured_decode_requests += 1;
                x.decode_blocks += blocks;
                x.decode_prompt_tokens += n;
                live.push_back((d.endpoint, n));
                if i >= 196 {
                    expanded += usize::from(loads.values().any(|l| l.active_decode_requests > 52));
                    peak_sum += loads
                        .values()
                        .map(|l| l.decode_prompt_tokens)
                        .max()
                        .unwrap();
                }
            }
            (expanded, peak_sum / 2000)
        };
        let lengths = replay(&[]);
        let guarded = replay(&[1, 2, 4, 7, 13, 26, 52, 103, 154]);
        println!("DP4 (above 52 of 2000, mean peak prompt tokens): {lengths:?} -> {guarded:?}");
        assert!(lengths.0 > 0);
        assert_eq!(guarded.0, 0);
    }
}
