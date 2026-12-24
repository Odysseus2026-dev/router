//! [jwmc2.3] Long-context placement of the Decode choice made after Prefill
//! returned (Mooncake sequential dispatch), and the PD tuning parameters an
//! operator may change at runtime (`GET`/`POST /admin/pd_params`).
//!
//! Why: a Decode engine runs its DP ranks in lock-step, and each step takes
//! as long as the attention of the longest context on the engine needs
//! (single-split FA4 with YOCO + MXFP8). Measured on the production recipe
//! (pd-dslow-ab AB2, 2026-12-07): 20 x 80k per rank 43.1 ms a step; any rank
//! with one 170k context 54.4-54.8 ms for the whole engine; 9 x 170k per
//! rank 47.0 ms -- about 0.13 ms per 1k tokens of the longest context. One
//! long request on an engine slows every sequence on it.
//!
//! Two modes (`long_mode`), both choosing among candidate D ranks before the
//! usual scoring (Dynamo decode cost with prefix credit, or least committed
//! legs) and both falling back to that scoring over every candidate when
//! their preferred ranks are missing or full:
//!
//! * `bucket`: k "long" D engines (`long_engines`, or `round(long_frac x
//!   the D engines)`, at least 1 and at most half of them). A request whose
//!   prompt has at least `long_ctx_tokens` tokens prefers them, any other
//!   request prefers the rest. The long set is sticky: an engine stays long
//!   while it is a D engine and k does not shrink; a vacancy (an engine left
//!   Decode, k grew) is filled by the D engine holding the most long legs,
//!   then the fewest committed blocks (most KV room), then pool order -- so
//!   a role switch moves as few long sessions as possible and never reshuffles
//!   the engines that stayed.
//! * `match` ("long with long"): no fixed set. A long request prefers the
//!   engines whose longest committed context already is (nearly, within
//!   [`MATCH_SLACK_TOKENS`]) at least its own -- it does not raise their
//!   step time -- or else those whose longest context is the closest below
//!   it; a normal request prefers the engines holding no long leg.
//!
//! "Full" is a D rank whose committed prompt blocks plus the request's would
//! exceed the per-rank KV capacity (`VLLM_ROUTER_DECODE_PREFIX_CAPACITY_TOKENS`;
//! no capacity = no room check). Lengths are prompt lengths at the D commit
//! (the output tokens of a turn are small against 100k+ contexts).

use super::pd_decode_kvbal::{self, KvBalanceParams};
use super::pd_types::{Loads, PdEndpoint, Stage};
use crate::core::Worker;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Weak};
use tracing::warn;

pub const LONG_MODE_ENV: &str = "VLLM_ROUTER_DECODE_LONG_MODE";
pub const LONG_CTX_TOKENS_ENV: &str = "VLLM_ROUTER_DECODE_LONG_CTX_TOKENS";
pub const LONG_ENGINES_ENV: &str = "VLLM_ROUTER_DECODE_LONG_ENGINES";
pub const LONG_FRAC_ENV: &str = "VLLM_ROUTER_DECODE_LONG_FRAC";
/// Bearer key of `/admin/pd_params`; the router's `--api-key` when unset.
pub const ADMIN_API_KEY_ENV: &str = "VLLM_ROUTER_ADMIN_API_KEY";

/// `match`: an engine whose longest context is at most this many tokens
/// shorter than the request counts as "already as long" (~0.5 ms a step).
pub const MATCH_SLACK_TOKENS: u64 = 4096;

pub const DEFAULT_LONG_CTX_TOKENS: u64 = 120_000;
/// Default long engines: 3 (estimate/estimate.md: at 120k the long legs need
/// about 3 engines of KV whatever the D count; 3 is best or near best for 8-14
/// D engines, about +9-10% per-sequence decode speed at 10-14).
pub const DEFAULT_LONG_ENGINES: Option<u64> = Some(3);
/// Used only when `long_engines` is null.
pub const DEFAULT_LONG_FRAC: f64 = 0.3;

/// Accepted ranges (inclusive) of the runtime-settable values.
pub const CREDIT_RANGE: (f64, f64) = (0.0, 16.0);
pub const LONG_CTX_TOKENS_RANGE: (u64, u64) = (4_096, 1_048_576);
pub const LONG_ENGINES_RANGE: (u64, u64) = (1, 64);
pub const LONG_FRAC_RANGE: (f64, f64) = (0.01, 0.9);

pub const KEYS: [&str; 6] = [
    "prefix_aware",
    "overlap_score_credit",
    "long_mode",
    "long_ctx_tokens",
    "long_engines",
    "long_frac",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LongMode {
    Off,
    Bucket,
    Match,
}

impl LongMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "bucket" => Some(Self::Bucket),
            "match" => Some(Self::Match),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Bucket => "bucket",
            Self::Match => "match",
        }
    }

    fn gauge(self) -> f64 {
        match self {
            Self::Off => 0.0,
            Self::Bucket => 1.0,
            Self::Match => 2.0,
        }
    }
}

/// The runtime-settable PD tuning values.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PdTuningParams {
    /// Prefix-aware D choice (Dynamo decode cost with cache credit).
    pub prefix_aware: bool,
    /// Dynamo `overlap_score_credit` of that cost.
    pub overlap_score_credit: f64,
    pub long_mode: LongMode,
    /// A request with at least this many prompt tokens is long.
    pub long_ctx_tokens: u64,
    /// `bucket`: the number of long D engines; `None` = `long_frac`.
    pub long_engines: Option<u64>,
    /// `bucket`: the long share of the D engines when `long_engines` is unset.
    pub long_frac: f64,
    /// [KVBAL] The KV balance of the D choice (`kv_balance*` keys).
    #[serde(flatten)]
    pub kv_balance: KvBalanceParams,
}

impl Default for PdTuningParams {
    fn default() -> Self {
        Self {
            prefix_aware: true,
            overlap_score_credit: 1.0,
            long_mode: LongMode::Off,
            long_ctx_tokens: DEFAULT_LONG_CTX_TOKENS,
            long_engines: DEFAULT_LONG_ENGINES,
            long_frac: DEFAULT_LONG_FRAC,
            kv_balance: KvBalanceParams::default(),
        }
    }
}

/// Every runtime key: the PD tuning keys, then the KV balance keys.
pub fn all_keys() -> impl Iterator<Item = &'static str> {
    KEYS.iter().chain(pd_decode_kvbal::KEYS.iter()).copied()
}

/// One changed value: (name, old, new).
pub type ParamChange = (&'static str, Value, Value);

impl PdTuningParams {
    /// Long D engines among `n` D engines (`bucket`): none below 2 engines,
    /// else `long_engines` or `round(long_frac x n)` (half away from zero),
    /// within [1, n / 2] -- the normal requests always keep at least half.
    pub fn long_engine_count(&self, n: usize) -> usize {
        if n < 2 {
            return 0;
        }
        let want = match self.long_engines {
            Some(k) => k as usize,
            None => (self.long_frac * n as f64).round() as usize,
        };
        want.clamp(1, n / 2)
    }

    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).expect("params serialize")
    }

    /// Startup values: the prefix switch and credit of the prefix config, the
    /// long-context values from the environment, all checked as an update.
    pub fn from_env(
        env: impl Fn(&str) -> Option<String>,
        prefix_aware: bool,
        overlap_score_credit: f64,
    ) -> Result<Self, String> {
        let get = |name: &str| {
            env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let mut body = Map::new();
        body.insert("prefix_aware".into(), json!(prefix_aware));
        body.insert("overlap_score_credit".into(), json!(overlap_score_credit));
        if let Some(mode) = get(LONG_MODE_ENV) {
            body.insert("long_mode".into(), json!(mode));
        }
        for (name, key) in [
            (LONG_CTX_TOKENS_ENV, "long_ctx_tokens"),
            (LONG_ENGINES_ENV, "long_engines"),
            (LONG_FRAC_ENV, "long_frac"),
        ] {
            if let Some(raw) = get(name) {
                let value: Value = serde_json::from_str(&raw)
                    .ok()
                    .filter(Value::is_number)
                    .ok_or_else(|| format!("{name}={raw:?}: expected a number"))?;
                body.insert(key.into(), value);
            }
        }
        KvBalanceParams::env_body(&env, &mut body)?;
        let mut initial = Self::default();
        initial.kv_balance.intra_engine = super::pd_intra_engine::enabled(&env)?;
        if initial.kv_balance.intra_engine {
            initial.kv_balance.graph_sizes =
                super::pd_intra_engine::graph_sizes(env(super::pd_intra_engine::GRAPH_ENV))?;
        }
        initial
            .updated(&Value::Object(body))
            .map(|(params, _)| params)
            .map_err(|error| format!("PD tuning environment: {error}"))
    }

    /// The values after applying `body` (a JSON object of some of [`KEYS`]),
    /// and what changed. Every key is checked; any error refuses the whole
    /// update.
    pub fn updated(&self, body: &Value) -> Result<(Self, Vec<ParamChange>), String> {
        let Some(object) = body.as_object() else {
            return Err("expected a JSON object".into());
        };
        let mut next = self.clone();
        let mut errors = Vec::new();
        for (key, value) in object {
            let result: Result<(), String> = match key.as_str() {
                "prefix_aware" => value
                    .as_bool()
                    .map(|v| next.prefix_aware = v)
                    .ok_or_else(|| "expected true or false".into()),
                "overlap_score_credit" => {
                    number_in(value, CREDIT_RANGE).map(|v| next.overlap_score_credit = v)
                }
                "long_mode" => value
                    .as_str()
                    .and_then(LongMode::parse)
                    .map(|v| next.long_mode = v)
                    .ok_or_else(|| "expected \"off\", \"bucket\" or \"match\"".into()),
                "long_ctx_tokens" => {
                    integer_in(value, LONG_CTX_TOKENS_RANGE).map(|v| next.long_ctx_tokens = v)
                }
                "long_engines" if value.is_null() => {
                    next.long_engines = None;
                    Ok(())
                }
                "long_engines" => integer_in(value, LONG_ENGINES_RANGE)
                    .map(|v| next.long_engines = Some(v))
                    .map_err(|e| format!("{e} or null (= long_frac)")),
                "long_frac" => number_in(value, LONG_FRAC_RANGE).map(|v| next.long_frac = v),
                _ => match next.kv_balance.apply(key, value) {
                    Some(result) => result,
                    None => Err(format!(
                        "unknown key (known: {})",
                        all_keys().collect::<Vec<_>>().join(", ")
                    )),
                },
            };
            if let Err(error) = result {
                errors.push(format!("{key}={value}: {error}"));
            }
        }
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        let (old, new) = (self.to_json(), next.to_json());
        let changes = all_keys()
            .filter(|key| old[*key] != new[*key])
            .map(|key| (key, old[key].clone(), new[key].clone()))
            .collect();
        Ok((next, changes))
    }

    fn publish(&self) {
        let set = |name: &'static str, value: f64| {
            metrics::gauge!("vllm_router_pd_param", "name" => name).set(value);
        };
        set("prefix_aware", f64::from(u8::from(self.prefix_aware)));
        set("overlap_score_credit", self.overlap_score_credit);
        set("long_mode", self.long_mode.gauge());
        set("long_ctx_tokens", self.long_ctx_tokens as f64);
        set("long_engines", self.long_engines.map_or(-1.0, |k| k as f64));
        set("long_frac", self.long_frac);
        self.kv_balance.publish();
    }
}

/// Engine base URLs of a pool, in registration order (the placement's
/// universe).
pub(super) fn base_urls(workers: &[Arc<dyn Worker>]) -> Vec<String> {
    let mut seen = HashSet::new();
    workers
        .iter()
        .map(|worker| worker.base_url().to_string())
        .filter(|url| seen.insert(url.clone()))
        .collect()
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

/// Committed legs on one D engine, as the long-context placement sees them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineCtx {
    /// Longest prompt among the engine's committed (pending or running) legs.
    pub max_tokens: u64,
    /// Committed legs with at least `long_ctx_tokens` prompt tokens.
    pub long_legs: usize,
}

/// Outcome of the admin key check.
#[derive(Debug, PartialEq, Eq)]
pub enum AdminAuth {
    Ok,
    /// Neither `VLLM_ROUTER_ADMIN_API_KEY` nor `--api-key` is set.
    NotConfigured,
    Denied,
}

/// Runtime PD tuning state of a router whose D choice is made after P by
/// kv_aware without session affinity (see the module documentation).
#[derive(Debug)]
pub struct PdTuning {
    params: parking_lot::RwLock<PdTuningParams>,
    block_size: usize,
    /// Per D DP rank, in blocks; `None` = no room check.
    capacity_blocks: Option<u64>,
    /// `bucket`: the long D engines in force (oldest member first).
    long_set: parking_lot::Mutex<Vec<String>>,
    /// Prompt lengths of the committed legs per D engine (length -> count).
    legs: parking_lot::Mutex<HashMap<String, BTreeMap<u64, usize>>>,
    admin_key: Option<String>,
}

/// Held by a committed D leg; dropping it removes the leg from its engine.
#[derive(Debug)]
pub struct DecodeLegLease {
    tuning: Weak<PdTuning>,
    engine: String,
    tokens: u64,
}

impl Drop for DecodeLegLease {
    fn drop(&mut self) {
        if let Some(tuning) = self.tuning.upgrade() {
            let mut legs = tuning.legs.lock();
            if let Some(lengths) = legs.get_mut(&self.engine) {
                if let Some(count) = lengths.get_mut(&self.tokens) {
                    *count -= 1;
                    if *count == 0 {
                        lengths.remove(&self.tokens);
                    }
                }
                if lengths.is_empty() {
                    legs.remove(&self.engine);
                }
            }
        }
    }
}

/// Where the long-context rule wants one request's Decode.
#[derive(Debug, Clone, PartialEq)]
pub struct LongPlacement {
    pub mode: LongMode,
    /// "long" or "normal".
    pub class: &'static str,
    /// Preferred D engines (base URLs).
    pub preferred: HashSet<String>,
}

/// The long-context inputs of one deferred D choice.
#[derive(Debug, Clone)]
pub struct LongRequest {
    pub tuning: Arc<PdTuning>,
    pub params: PdTuningParams,
    /// The D engines of the current pool, in pool order (unavailable included:
    /// a transient health blip must not reshuffle the long set).
    pub universe: Vec<String>,
    pub prompt_tokens: u64,
    pub request_blocks: u64,
    /// Snapshot of the committed legs per engine.
    pub view: HashMap<String, EngineCtx>,
}

impl PdTuning {
    pub fn new(
        params: PdTuningParams,
        block_size: usize,
        capacity_blocks: Option<u64>,
        admin_key: Option<String>,
    ) -> Arc<Self> {
        params.publish();
        Arc::new(Self {
            params: parking_lot::RwLock::new(params),
            block_size: block_size.max(1),
            capacity_blocks,
            long_set: parking_lot::Mutex::new(Vec::new()),
            legs: parking_lot::Mutex::new(HashMap::new()),
            admin_key: admin_key.filter(|key| !key.is_empty()),
        })
    }

    pub fn params(&self) -> PdTuningParams {
        self.params.read().clone()
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// [KVBAL] The D prefix capacity per rank in tokens (the KV balance's
    /// default capacity).
    pub fn capacity_tokens(&self) -> Option<u64> {
        self.capacity_blocks
            .map(|blocks| blocks.saturating_mul(self.block_size as u64))
    }

    /// Check `bearer` against the admin key in constant time.
    pub fn check_admin(&self, bearer: Option<&str>) -> AdminAuth {
        let Some(key) = &self.admin_key else {
            return AdminAuth::NotConfigured;
        };
        let Some(bearer) = bearer else {
            return AdminAuth::Denied;
        };
        let (a, b) = (key.as_bytes(), bearer.as_bytes());
        let diff = a
            .iter()
            .zip(b)
            .fold(u8::from(a.len() != b.len()), |acc, (x, y)| acc | (x ^ y));
        if diff == 0 {
            AdminAuth::Ok
        } else {
            AdminAuth::Denied
        }
    }

    /// Validate and apply `body` atomically; returns (old, new, changes).
    pub fn update(
        &self,
        body: &Value,
    ) -> Result<(PdTuningParams, PdTuningParams, Vec<ParamChange>), String> {
        let mut params = self.params.write();
        let (next, changes) = params.updated(body)?;
        let old = std::mem::replace(&mut *params, next.clone());
        next.publish();
        Ok((old, next, changes))
    }

    /// Record a committed D leg of `tokens` prompt tokens on `engine`.
    pub fn record_leg(self: &Arc<Self>, engine: &str, tokens: u64) -> DecodeLegLease {
        *self
            .legs
            .lock()
            .entry(engine.to_owned())
            .or_default()
            .entry(tokens)
            .or_default() += 1;
        DecodeLegLease {
            tuning: Arc::downgrade(self),
            engine: engine.to_owned(),
            tokens,
        }
    }

    /// The committed legs per engine, long legs counted at `long_ctx_tokens`.
    pub fn engine_view(&self, long_ctx_tokens: u64) -> HashMap<String, EngineCtx> {
        self.legs
            .lock()
            .iter()
            .map(|(engine, lengths)| {
                (
                    engine.clone(),
                    EngineCtx {
                        max_tokens: lengths.keys().next_back().copied().unwrap_or(0),
                        long_legs: lengths.range(long_ctx_tokens..).map(|(_, n)| n).sum(),
                    },
                )
            })
            .collect()
    }

    /// The long D engines in force (`bucket`; last reconciled at a D choice).
    pub fn long_set(&self) -> Vec<String> {
        self.long_set.lock().clone()
    }

    /// The `/admin/pd_params` view.
    pub fn snapshot(&self) -> Value {
        let params = self.params();
        let view = self.engine_view(params.long_ctx_tokens);
        let mut engines: Vec<_> = view.iter().collect();
        engines.sort_by(|a, b| a.0.cmp(b.0));
        let mut ranges = json!({
            "overlap_score_credit": [CREDIT_RANGE.0, CREDIT_RANGE.1],
            "long_mode": ["off", "bucket", "match"],
            "long_ctx_tokens": [LONG_CTX_TOKENS_RANGE.0, LONG_CTX_TOKENS_RANGE.1],
            "long_engines": [LONG_ENGINES_RANGE.0, LONG_ENGINES_RANGE.1],
            "long_frac": [LONG_FRAC_RANGE.0, LONG_FRAC_RANGE.1],
        });
        if let (Some(ranges), Value::Object(kv)) =
            (ranges.as_object_mut(), KvBalanceParams::ranges())
        {
            ranges.extend(kv);
        }
        json!({
            "applies": true,
            "params": params.to_json(),
            "ranges": ranges,
            "long_engines_in_force": if params.long_mode == LongMode::Bucket {
                json!(self.long_set())
            } else {
                json!([])
            },
            "match_slack_tokens": MATCH_SLACK_TOKENS,
            "block_size": self.block_size,
            "kv_capacity_blocks_per_rank": self.capacity_blocks,
            "kv_balance_capacity_tokens_in_force": params
                .kv_balance
                .capacity_tokens
                .or(self.capacity_tokens()),
            "decode_engines_with_legs": engines.iter().map(|(engine, ctx)| json!({
                "engine": engine,
                "max_prompt_tokens": ctx.max_tokens,
                "long_legs": ctx.long_legs,
            })).collect::<Vec<_>>(),
        })
    }

    /// `bucket`: keep the long set stable against `universe` and `k`.
    /// Members that are still D engines stay (oldest first; a shrinking k
    /// drops the newest); vacancies go to the engine with the most long legs,
    /// then the fewest committed blocks, then pool order. Returns the set.
    fn reconcile_long_set(
        &self,
        universe: &[String],
        k: usize,
        view: &HashMap<String, EngineCtx>,
        blocks: &HashMap<&str, u64>,
    ) -> Vec<String> {
        let mut current = self.long_set.lock();
        let before = current.clone();
        current.retain(|engine| universe.contains(engine));
        current.truncate(k);
        while current.len() < k {
            let next = universe
                .iter()
                .enumerate()
                .filter(|(_, engine)| !current.contains(engine))
                .min_by_key(|(index, engine)| {
                    (
                        Reverse(view.get(*engine).map_or(0, |ctx| ctx.long_legs)),
                        blocks.get(engine.as_str()).copied().unwrap_or(0),
                        *index,
                    )
                })
                .map(|(_, engine)| engine.clone());
            match next {
                Some(engine) => current.push(engine),
                None => break,
            }
        }
        if *current != before {
            warn!(
                "Decode long-context bucket: long engines {:?} -> {:?} (k {k} of {} D engines)",
                before,
                *current,
                universe.len()
            );
            metrics::counter!("vllm_router_pd_decode_long_set_changes_total").increment(1);
            metrics::gauge!("vllm_router_pd_decode_long_engines").set(current.len() as f64);
        }
        current.clone()
    }
}

impl LongRequest {
    pub fn class(&self) -> &'static str {
        if self.prompt_tokens >= self.params.long_ctx_tokens {
            "long"
        } else {
            "normal"
        }
    }

    /// Where this request should go; `None` = no long-context preference
    /// (mode off, fewer than 2 D engines).
    pub fn placement(&self, loads: &Loads) -> Option<LongPlacement> {
        let class = self.class();
        let long = class == "long";
        let preferred: HashSet<String> = match self.params.long_mode {
            LongMode::Off => return None,
            LongMode::Bucket => {
                let k = self.params.long_engine_count(self.universe.len());
                if k == 0 {
                    return None;
                }
                let mut blocks: HashMap<&str, u64> = HashMap::new();
                for ((stage, endpoint), load) in loads {
                    if *stage == Stage::Decode {
                        *blocks.entry(endpoint.http_url.as_str()).or_default() +=
                            load.decode_blocks;
                    }
                }
                let long_set =
                    self.tuning
                        .reconcile_long_set(&self.universe, k, &self.view, &blocks);
                self.universe
                    .iter()
                    .filter(|engine| long_set.contains(engine) == long)
                    .cloned()
                    .collect()
            }
            LongMode::Match => {
                if self.universe.len() < 2 {
                    return None;
                }
                let max = |engine: &String| self.view.get(engine).map_or(0, |ctx| ctx.max_tokens);
                if long {
                    let deficit = |engine: &String| self.prompt_tokens.saturating_sub(max(engine));
                    let best = self.universe.iter().map(deficit).min()?;
                    self.universe
                        .iter()
                        .filter(|engine| deficit(engine) <= best + MATCH_SLACK_TOKENS)
                        .cloned()
                        .collect()
                } else {
                    self.universe
                        .iter()
                        .filter(|engine| max(engine) < self.params.long_ctx_tokens)
                        .cloned()
                        .collect()
                }
            }
        };
        Some(LongPlacement {
            mode: self.params.long_mode,
            class,
            preferred,
        })
    }

    /// Indices of `workers` on a preferred engine with KV room for this
    /// request, or the fallback outcome when there is none.
    pub fn preferred_indices(
        &self,
        placement: &LongPlacement,
        loads: &Loads,
        workers: &[Arc<dyn Worker>],
    ) -> Result<Vec<usize>, &'static str> {
        let on_preferred: Vec<usize> = workers
            .iter()
            .enumerate()
            .filter(|(_, worker)| placement.preferred.contains(worker.base_url()))
            .map(|(index, _)| index)
            .collect();
        if on_preferred.is_empty() {
            return Err("fallback_no_candidate");
        }
        let Some(capacity) = self.tuning.capacity_blocks else {
            return Ok(on_preferred);
        };
        let with_room: Vec<usize> = on_preferred
            .into_iter()
            .filter(|&index| {
                let endpoint = PdEndpoint::for_worker(workers[index].as_ref());
                let committed = loads
                    .get(&(Stage::Decode, endpoint))
                    .map_or(0, |load| load.decode_blocks);
                committed + self.request_blocks <= capacity
            })
            .collect();
        if with_room.is_empty() {
            Err("fallback_no_room")
        } else {
            Ok(with_room)
        }
    }
}

pub fn record_long_decision(mode: LongMode, class: &'static str, outcome: &'static str) {
    metrics::counter!("vllm_router_pd_decode_long_total",
        "mode" => mode.as_str(), "class" => class, "outcome" => outcome)
    .increment(1);
}

pub fn record_params_update(outcome: &'static str) {
    metrics::counter!("vllm_router_pd_params_updates_total", "outcome" => outcome).increment(1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DPAwareWorker, WorkerType};

    fn tuning(capacity_blocks: Option<u64>) -> Arc<PdTuning> {
        PdTuning::new(
            PdTuningParams::default(),
            64,
            capacity_blocks,
            Some("k3y".into()),
        )
    }

    fn engines(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("http://d{i}")).collect()
    }

    fn workers(urls: &[String], dp: usize) -> Vec<Arc<dyn Worker>> {
        urls.iter()
            .flat_map(|url| {
                (0..dp).map(move |rank| {
                    Arc::new(DPAwareWorker::new(
                        url.clone(),
                        rank,
                        dp,
                        WorkerType::Decode,
                    )) as Arc<dyn Worker>
                })
            })
            .collect()
    }

    fn request(
        tuning: &Arc<PdTuning>,
        params: PdTuningParams,
        universe: &[String],
        tokens: u64,
    ) -> LongRequest {
        LongRequest {
            tuning: tuning.clone(),
            view: tuning.engine_view(params.long_ctx_tokens),
            params,
            universe: universe.to_vec(),
            prompt_tokens: tokens,
            request_blocks: tokens.div_ceil(64),
        }
    }

    fn bucket(k: Option<u64>) -> PdTuningParams {
        PdTuningParams {
            long_mode: LongMode::Bucket,
            long_engines: k,
            ..Default::default()
        }
    }

    fn sorted(set: &HashSet<String>) -> Vec<String> {
        let mut v: Vec<_> = set.iter().cloned().collect();
        v.sort();
        v
    }

    #[test]
    fn defaults_and_env_and_long_engine_count() {
        let p = PdTuningParams::default();
        assert_eq!(
            (p.prefix_aware, p.overlap_score_credit, p.long_mode),
            (true, 1.0, LongMode::Off)
        );
        assert_eq!(
            (p.long_ctx_tokens, p.long_engines, p.long_frac),
            (120_000, Some(3), 0.3)
        );
        // 3 within [1, n / 2]; none below 2 engines
        assert_eq!(
            [0, 1, 2, 3, 4, 6, 7, 10, 14].map(|n| p.long_engine_count(n)),
            [0, 0, 1, 1, 2, 3, 3, 3, 3]
        );
        // null: round(0.3 n), half away from zero (n = 5: 1.5 -> 2)
        let frac = PdTuningParams {
            long_engines: None,
            ..Default::default()
        };
        assert_eq!(
            [2, 5, 7, 8, 10, 12, 14].map(|n| frac.long_engine_count(n)),
            [1, 2, 2, 2, 3, 4, 4]
        );
        let env = |name: &str| {
            match name {
                LONG_MODE_ENV => Some("match"),
                LONG_CTX_TOKENS_ENV => Some("150000"),
                LONG_ENGINES_ENV => Some("3"),
                LONG_FRAC_ENV => Some("0.25"),
                _ => None,
            }
            .map(String::from)
        };
        let p = PdTuningParams::from_env(env, false, 0.5).unwrap();
        assert_eq!(
            p,
            PdTuningParams {
                prefix_aware: false,
                overlap_score_credit: 0.5,
                long_mode: LongMode::Match,
                long_ctx_tokens: 150_000,
                long_engines: Some(3),
                long_frac: 0.25,
                kv_balance: KvBalanceParams::default(),
            }
        );
        assert_eq!(
            PdTuningParams::from_env(|_| None, true, 1.0).unwrap(),
            PdTuningParams::default()
        );
        for (name, bad) in [
            (LONG_MODE_ENV, "on"),
            (LONG_CTX_TOKENS_ENV, "12e"),
            (LONG_CTX_TOKENS_ENV, "100"),
            (LONG_CTX_TOKENS_ENV, "120000.5"),
            (LONG_ENGINES_ENV, "0"),
            (LONG_FRAC_ENV, "1.0"),
        ] {
            let env = |n: &str| (n == name).then(|| bad.to_string());
            assert!(
                PdTuningParams::from_env(env, true, 1.0).is_err(),
                "{name}={bad}"
            );
        }
        // a credit beyond the runtime range is a startup error too
        assert!(PdTuningParams::from_env(|_| None, true, 17.0).is_err());
    }

    #[test]
    fn kv_balance_keys_parse_from_env_and_update_with_the_rest() {
        use crate::routers::http::pd_decode_kvbal::{ALPHA_ENV, CAPACITY_TOKENS_ENV, ENABLE_ENV};
        let env = |name: &str| {
            match name {
                ENABLE_ENV => Some("true"),
                ALPHA_ENV => Some("2"),
                CAPACITY_TOKENS_ENV => Some("3000000"),
                LONG_MODE_ENV => Some("bucket"),
                _ => None,
            }
            .map(String::from)
        };
        let p = PdTuningParams::from_env(env, true, 1.0).unwrap();
        assert_eq!(p.long_mode, LongMode::Bucket);
        assert_eq!(
            p.kv_balance,
            KvBalanceParams {
                enabled: true,
                alpha: 2.0,
                capacity_tokens: Some(3_000_000),
                ..Default::default()
            }
        );
        let bad = |name: &str| (name == ALPHA_ENV).then(|| "-1".to_string());
        assert!(PdTuningParams::from_env(bad, true, 1.0).is_err());
        let t = tuning(Some(1000));
        assert_eq!(t.capacity_tokens(), Some(64_000));
        // one bad KV balance key refuses the whole update
        assert!(t
            .update(&json!({"long_mode": "bucket", "kv_balance_engine_beta": 99}))
            .is_err());
        assert_eq!(t.params(), PdTuningParams::default());
        let (_, new, changes) = t
            .update(&json!({"kv_balance": true, "kv_balance_output_tokens": 1024}))
            .unwrap();
        assert!(new.kv_balance.enabled);
        assert_eq!(
            changes.iter().map(|c| c.0).collect::<Vec<_>>(),
            ["kv_balance", "kv_balance_output_tokens"]
        );
        let snapshot = t.snapshot();
        assert_eq!(snapshot["params"]["kv_balance"], true);
        assert_eq!(snapshot["kv_balance_capacity_tokens_in_force"], 64_000);
        assert_eq!(snapshot["ranges"]["kv_balance_alpha"], json!([0.0, 64.0]));
    }

    #[test]
    fn update_validates_everything_before_applying_anything() {
        let t = tuning(None);
        let (old, new, changes) = t
            .update(&json!({"overlap_score_credit": 0.5, "long_mode": "bucket", "long_engines": 4}))
            .unwrap();
        assert_eq!(old, PdTuningParams::default());
        assert_eq!(
            (new.overlap_score_credit, new.long_mode, new.long_engines),
            (0.5, LongMode::Bucket, Some(4))
        );
        assert_eq!(
            changes.iter().map(|c| c.0).collect::<Vec<_>>(),
            ["overlap_score_credit", "long_mode", "long_engines"]
        );
        assert_eq!(changes[2].1, json!(3));
        assert_eq!(changes[2].2, json!(4));
        // one bad key refuses the whole update
        for bad in [
            json!({"overlap_score_credit": 0.1, "long_ctx_tokens": 10}),
            json!({"long_frac": 0.3, "long_frac_typo": 1}),
            json!({"overlap_score_credit": -0.1}),
            json!({"overlap_score_credit": 16.5}),
            json!({"overlap_score_credit": "1"}),
            json!({"prefix_aware": 1}),
            json!({"long_mode": "Bucket"}),
            json!({"long_ctx_tokens": 120000.5}),
            json!({"long_ctx_tokens": 2_000_000}),
            json!({"long_engines": 0}),
            json!({"long_engines": 65}),
            json!({"long_frac": 0.0}),
            json!({"long_frac": 0.95}),
            json!([1, 2]),
        ] {
            assert!(t.update(&bad).is_err(), "{bad}");
        }
        assert_eq!(t.params(), new);
        // null puts long_engines on long_frac; a no-op changes nothing
        let (_, after, changes) = t.update(&json!({"long_engines": null})).unwrap();
        assert_eq!((after.long_engines, changes.len()), (None, 1));
        assert!(t.update(&json!({})).unwrap().2.is_empty());
        // integral floats are numbers for the float keys
        assert_eq!(
            t.update(&json!({"overlap_score_credit": 2}))
                .unwrap()
                .1
                .overlap_score_credit,
            2.0
        );
    }

    #[test]
    fn admin_key_is_required_and_compared_exactly() {
        let t = tuning(None);
        assert_eq!(t.check_admin(Some("k3y")), AdminAuth::Ok);
        for bad in [None, Some(""), Some("k3"), Some("k3y "), Some("K3Y")] {
            assert_eq!(t.check_admin(bad), AdminAuth::Denied, "{bad:?}");
        }
        let open = PdTuning::new(PdTuningParams::default(), 64, None, Some(String::new()));
        assert_eq!(open.check_admin(Some("")), AdminAuth::NotConfigured);
        let none = PdTuning::new(PdTuningParams::default(), 64, None, None);
        assert_eq!(none.check_admin(Some("anything")), AdminAuth::NotConfigured);
    }

    #[test]
    fn leg_leases_track_the_longest_context_and_long_legs_per_engine() {
        let t = tuning(None);
        let a = t.record_leg("http://d0", 170_000);
        let b = t.record_leg("http://d0", 80_000);
        let c = t.record_leg("http://d0", 170_000);
        let _d = t.record_leg("http://d1", 130_000);
        let view = t.engine_view(120_000);
        assert_eq!(
            view["http://d0"],
            EngineCtx {
                max_tokens: 170_000,
                long_legs: 2
            }
        );
        assert_eq!(
            view["http://d1"],
            EngineCtx {
                max_tokens: 130_000,
                long_legs: 1
            }
        );
        assert_eq!(t.engine_view(150_000)["http://d1"].long_legs, 0);
        drop(a);
        assert_eq!(t.engine_view(120_000)["http://d0"].max_tokens, 170_000);
        drop(c);
        assert_eq!(
            t.engine_view(120_000)["http://d0"],
            EngineCtx {
                max_tokens: 80_000,
                long_legs: 0
            }
        );
        drop(b);
        assert!(!t.engine_view(120_000).contains_key("http://d0"));
    }

    #[test]
    fn bucket_sends_long_requests_to_the_long_engines_and_normal_ones_elsewhere() {
        let t = tuning(None);
        let u = engines(5);
        let loads = Loads::new();
        // k = round(0.3 x 5) = 2; no legs anywhere: pool order picks d0, d1
        let long = request(&t, bucket(None), &u, 150_000)
            .placement(&loads)
            .unwrap();
        assert_eq!(
            (long.class, sorted(&long.preferred)),
            ("long", u[..2].to_vec())
        );
        let normal = request(&t, bucket(None), &u, 50_000)
            .placement(&loads)
            .unwrap();
        assert_eq!(normal.class, "normal");
        assert_eq!(sorted(&normal.preferred), u[2..].to_vec());
        // exactly the threshold is long
        assert_eq!(request(&t, bucket(None), &u, 120_000).class(), "long");
        assert_eq!(request(&t, bucket(None), &u, 119_999).class(), "normal");
        // off, or a single D engine: no preference
        assert!(request(&t, PdTuningParams::default(), &u, 150_000)
            .placement(&loads)
            .is_none());
        assert!(request(&t, bucket(None), &u[..1], 150_000)
            .placement(&loads)
            .is_none());
    }

    #[test]
    fn bucket_set_is_filled_by_long_legs_then_room_and_stays_stable() {
        let t = tuning(None);
        let u = engines(6);
        // d3 holds two long legs, d4 one; d1 has the fewest committed blocks
        let _l = [
            t.record_leg("http://d3", 150_000),
            t.record_leg("http://d3", 130_000),
            t.record_leg("http://d4", 125_000),
        ];
        let mut loads = Loads::new();
        for (url, blocks) in [("http://d0", 900), ("http://d2", 500), ("http://d5", 700)] {
            loads
                .entry((
                    Stage::Decode,
                    PdEndpoint {
                        http_url: url.into(),
                        dp_rank: Some(0),
                    },
                ))
                .or_default()
                .decode_blocks = blocks;
        }
        let place = |params: PdTuningParams, universe: &[String]| {
            request(&t, params, universe, 150_000)
                .placement(&loads)
                .unwrap()
        };
        assert_eq!(
            sorted(&place(bucket(Some(3)), &u).preferred),
            ["http://d1", "http://d3", "http://d4"]
        );
        assert_eq!(t.long_set(), ["http://d3", "http://d4", "http://d1"]);
        // the legs move on; the members stay (no reshuffle while they are D)
        drop(_l);
        assert_eq!(t.long_set(), ["http://d3", "http://d4", "http://d1"]);
        place(bucket(Some(3)), &u);
        assert_eq!(t.long_set(), ["http://d3", "http://d4", "http://d1"]);
        // k shrinks: the newest member goes
        place(bucket(Some(2)), &u);
        assert_eq!(t.long_set(), ["http://d3", "http://d4"]);
        // membership: d4 leaves Decode (D -> P), d6 joins; the vacancy goes to
        // the emptiest engine in pool order (d1, d6, d3 kept)
        let u2: Vec<String> = [
            "http://d0",
            "http://d1",
            "http://d2",
            "http://d3",
            "http://d5",
            "http://d6",
        ]
        .map(String::from)
        .to_vec();
        place(bucket(Some(2)), &u2);
        assert_eq!(t.long_set(), ["http://d3", "http://d1"]);
        // k grows back: one more, the remaining one with the fewest blocks
        place(bucket(Some(3)), &u2);
        assert_eq!(t.long_set(), ["http://d3", "http://d1", "http://d6"]);
    }

    #[test]
    fn match_prefers_engines_already_as_long_and_keeps_normal_requests_off_long_ones() {
        let t = tuning(None);
        let u = engines(4);
        let _l = [
            t.record_leg("http://d0", 170_000),
            t.record_leg("http://d1", 150_000),
            t.record_leg("http://d2", 90_000),
        ];
        let params = PdTuningParams {
            long_mode: LongMode::Match,
            ..Default::default()
        };
        let loads = Loads::new();
        let place = |tokens| {
            request(&t, params.clone(), &u, tokens)
                .placement(&loads)
                .unwrap()
        };
        // 140k: d0 and d1 are already longer
        assert_eq!(
            sorted(&place(140_000).preferred),
            ["http://d0", "http://d1"]
        );
        // 168k: d0 (170k), not d1 (18k short > slack)
        assert_eq!(sorted(&place(168_000).preferred), ["http://d0"]);
        // 173k: within the slack of d0
        assert_eq!(sorted(&place(173_000).preferred), ["http://d0"]);
        // 200k: nobody is that long; the closest below (d0) wins
        assert_eq!(sorted(&place(200_000).preferred), ["http://d0"]);
        // normal: the engines holding no long leg (d2 at 90k, d3 empty)
        let normal = place(60_000);
        assert_eq!(
            (normal.class, sorted(&normal.preferred)),
            (
                "normal",
                vec!["http://d2".to_string(), "http://d3".to_string()]
            )
        );
    }

    #[test]
    fn preferred_indices_check_kv_room_per_rank_and_report_the_fallback() {
        let t = tuning(Some(1000));
        let u = engines(3);
        let w = workers(&u, 2);
        let req = request(&t, bucket(Some(1)), &u, 150_000); // 2344 blocks > 1000
        let mut loads = Loads::new();
        let place = req.placement(&loads).unwrap();
        assert_eq!(
            req.preferred_indices(&place, &loads, &w),
            Err("fallback_no_room")
        );
        let small = request(&t, bucket(Some(1)), &u, 30_000); // 469 blocks, normal
        let place = small.placement(&loads).unwrap();
        assert_eq!(
            small.preferred_indices(&place, &loads, &w),
            Ok(vec![2, 3, 4, 5])
        );
        // d1 rank 1 nearly full: it drops out
        loads
            .entry((
                Stage::Decode,
                PdEndpoint {
                    http_url: "http://d1".into(),
                    dp_rank: Some(1),
                },
            ))
            .or_default()
            .decode_blocks = 600;
        assert_eq!(
            small.preferred_indices(&place, &loads, &w),
            Ok(vec![2, 4, 5])
        );
        // the preferred engines are not among the candidates
        assert_eq!(
            small.preferred_indices(&place, &loads, &w[..2]),
            Err("fallback_no_candidate")
        );
        // no capacity configured: no room check
        let t2 = tuning(None);
        let big = request(&t2, bucket(Some(1)), &u, 150_000);
        let place = big.placement(&loads).unwrap();
        assert_eq!(big.preferred_indices(&place, &loads, &w), Ok(vec![0, 1]));
    }
}
