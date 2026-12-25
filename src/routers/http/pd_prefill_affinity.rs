//! [SGLBAL 2026-12-22] The P choice of sglang's reorg session affinity, ported
//! onto `sticky_least_loaded` P and the router's P/D ledger. Off unless
//! `VLLM_ROUTER_PREFILL_AFFINITY_MODE` is `prefer` or `balanced`; off, nothing
//! here runs and the P choice is the policy's (plus PADMIT) as before.
//!
//! sglang sgl-router @d939836 (`/mnt/pvc/jw/work/sglang-router-survey-20261222/
//! sglang-latest/sgl-router`), the default ("reorg") routing path:
//! - `policies_reorg/session_aware.rs:77-167` `SessionAwarePolicy::pick`: a bound
//!   session keeps its engine when admitted (prefer); otherwise / in balanced
//!   mode the alternative is power-of-two over the admitted other engines, the
//!   affinity rule decides, and a move rebinds the session (`session_rebound`).
//!   A new session takes power-of-two over the admitted engines and is bound
//!   (`assigned`); a request without a session is not bound (`no_session`).
//! - `policies_reorg/affinity.rs:11-68` `choose` / `prefer_alternative`: move
//!   only when `owner - alt > gap && owner > factor * alt`, each side's load
//!   being the engine's waiting uncached tokens plus the tokens this request
//!   would prefill there (`BalancedBy::PrefillTokens`), or its running
//!   requests (`BalancedBy::RunningRequests`); an unknown side never moves.
//! - `policies_reorg/cache_aware.rs:366-371`: the owner is charged only its
//!   uncached share, any other engine the whole prompt.
//! - `policies_reorg/power_of_two.rs:37-75`: two distinct admitted engines at
//!   random, the better by `compare_prefill_engines`
//!   (`state/load_monitor/engine_ranking.rs:14-65`: estimated queue time, then
//!   (waiting uncached tokens, waiting requests, running requests), then the
//!   router's in-flight count).
//! - `policies_reorg/admission.rs:85-162` `AdmissionLimits`
//!   (`max_pending_prefill_tokens`): an engine is rejected when its pending
//!   (waiting uncached) prefill tokens `>= max`, this request not counted;
//!   unknown load fails open. No admitted engine = `NoAdmissibleEngine` (HTTP
//!   503, `ARCHITECTURE.md:44-47`).
//! - `policies/dp_rank.rs:98-157` `select_dp_rank` (`--dp-aware`), the rank
//!   inside the chosen engine: a session key hashes to a fixed rank
//!   (`SHA256(key) % ranks`, `:110-114`); else the deepest cached prefix; else
//!   the fewest router in-flight requests from a random start.
//! - `config/types.rs:693-709, 782-821` defaults: factor 4.0, gap 1024 tokens
//!   (4 requests by running requests); `config/cli.rs:640-647` prefer by default.
//!
//! Where this router differs (every row in
//! `experiment-results/2026-12-22/pd15n-best/ROUTER-SGLBAL.md` sec. 3):
//! - Engine = the P DP ranks sharing one base URL; its load is the sum of the
//!   router's P ledger over those ranks (`pd_types.rs` `PdLoadSample`), not an
//!   engine report: pending = tokens charged to legs whose P response has not
//!   returned (queued + running), in-flight = those legs. A rank holding a leg
//!   of unknown size makes the engine's pending unknown (sglang: no fresh,
//!   complete report).
//! - Uncached tokens are estimated from the session table: on the bound rank
//!   this prompt minus the session's previous prompt (the previous leg's prefix
//!   is cached there), anywhere else the whole prompt. Each leg is charged its
//!   estimate in the ledger, so pending is in uncached tokens like sglang's.
//! - The session table is `sticky_least_loaded`'s (TTL, `finish_session`,
//!   per-replica counts); bindings are kept at the (engine, rank) the leg went to.
//! - No engine admitted: by default the session keeps its owner (a new session
//!   takes power-of-two over all engines), as PADMIT keeps the policy's choice,
//!   because a 503 is a rollout failure in verl (`pd_ft.py` retries once).
//!   `VLLM_ROUTER_PREFILL_AFFINITY_NO_ADMISSIBLE=reject` gives sglang's 503.

use std::cmp::Ordering;
use std::sync::Arc;

use rand::Rng;
use sha2::{Digest, Sha256};
use tracing::{debug, info};

use super::pd_prefill_cost::{Charge, CostModel};
use super::pd_types::{Loads, PdEndpoint, PdRequestContext, Stage, StageDecision};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use crate::policies::{hash_key, SessionBinding, StickyLeastLoadedPolicy};

/// `prefer` | `balanced`; unset / empty / `off` / `0` = off.
pub const MODE_ENV: &str = "VLLM_ROUTER_PREFILL_AFFINITY_MODE";
/// `prefill_tokens` (default) | `running_requests` (sglang `--affinity-balanced-by`).
pub const BALANCED_BY_ENV: &str = "VLLM_ROUTER_PREFILL_AFFINITY_BALANCED_BY";
/// >= 1, default 4 (sglang `--affinity-load-factor`).
pub const LOAD_FACTOR_ENV: &str = "VLLM_ROUTER_PREFILL_AFFINITY_LOAD_FACTOR";
/// Default 1024 tokens / 4 requests (sglang `--affinity-load-gap`).
pub const LOAD_GAP_ENV: &str = "VLLM_ROUTER_PREFILL_AFFINITY_LOAD_GAP";
/// `session_hash` (default) | `least_in_flight` (sglang `--dp-aware` rank rule).
pub const DP_RANK_POLICY_ENV: &str = "VLLM_ROUTER_PREFILL_DP_RANK_POLICY";
/// `keep` (default) | `reject` (sglang: 503).
pub const NO_ADMISSIBLE_ENV: &str = "VLLM_ROUTER_PREFILL_AFFINITY_NO_ADMISSIBLE";
/// `engine` (default, sglang) | `rank` | `engine_rank` (see [`Scope`]).
pub const SCOPE_ENV: &str = "VLLM_ROUTER_PREFILL_AFFINITY_SCOPE";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffinityMode {
    Prefer,
    Balanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalancedBy {
    PrefillTokens,
    RunningRequests,
}

impl BalancedBy {
    /// sglang `BalancedBy::default_gap` (`config/types.rs:702-709`).
    pub fn default_gap(self) -> u64 {
        match self {
            Self::PrefillTokens => 1_024,
            Self::RunningRequests => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpRankPolicy {
    /// `--dp-aware` with a session key: `SHA256(session) % ranks`.
    SessionHash,
    /// `--dp-aware` without a key: the session's rank on its own engine (the
    /// deepest prefix), else the fewest in-flight legs from a random start.
    LeastInFlight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoAdmissible {
    Keep,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffinityConfig {
    pub mode: AffinityMode,
    pub balanced_by: BalancedBy,
    pub load_factor: f64,
    pub load_gap: Option<u64>,
    pub dp_rank: DpRankPolicy,
    pub no_admissible: NoAdmissible,
    /// `VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS`, per unit (engine or rank), in
    /// uncached tokens.
    pub max_pending_prefill_tokens: Option<u64>,
    pub scope: Scope,
    pub intra_engine: bool,
    /// [ROUTER-V2] `VLLM_ROUTER_PREFILL_COST_MODEL`: charges in eq-tokens of
    /// the prefill cost model; `None` = the token charges of before.
    pub cost: Option<super::pd_prefill_cost::CostModel>,
}

impl AffinityConfig {
    pub fn new(mode: AffinityMode) -> Self {
        Self {
            mode,
            balanced_by: BalancedBy::PrefillTokens,
            load_factor: 4.0,
            load_gap: None,
            dp_rank: DpRankPolicy::SessionHash,
            no_admissible: NoAdmissible::Keep,
            max_pending_prefill_tokens: None,
            scope: Scope::Engine,
            intra_engine: false,
            cost: None,
        }
    }

    /// sglang `AffinityConfig::load_gap` (`config/types.rs:818-821`).
    pub fn load_gap(&self) -> u64 {
        self.load_gap.unwrap_or(self.balanced_by.default_gap())
    }

    /// Parse the switches (`get` = the environment). `Ok(None)` = off.
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        max_pending_prefill_tokens: Option<u64>,
    ) -> Result<Option<Self>, String> {
        let read = |name: &str| {
            get(name)
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        };
        let bad =
            |name: &str, value: &str, want: &str| format!("{name}='{value}': expected {want}");
        let mode = match read(MODE_ENV).as_deref() {
            None | Some("off") | Some("0") => return Ok(None),
            Some("prefer") => AffinityMode::Prefer,
            Some("balanced") => AffinityMode::Balanced,
            Some(other) => return Err(bad(MODE_ENV, other, "prefer, balanced or off")),
        };
        let mut config = Self::new(mode);
        config.max_pending_prefill_tokens = max_pending_prefill_tokens;
        match read(BALANCED_BY_ENV).as_deref() {
            None | Some("prefill_tokens") | Some("prefill-tokens") => {}
            Some("running_requests") | Some("running-requests") => {
                config.balanced_by = BalancedBy::RunningRequests
            }
            Some(other) => {
                return Err(bad(
                    BALANCED_BY_ENV,
                    other,
                    "prefill_tokens or running_requests",
                ))
            }
        }
        if let Some(value) = read(LOAD_FACTOR_ENV) {
            // sglang CacheAwarePolicy::new: finite and >= 1 (cache_aware.rs:201-202)
            config.load_factor = value
                .parse::<f64>()
                .ok()
                .filter(|factor| factor.is_finite() && *factor >= 1.0)
                .ok_or_else(|| bad(LOAD_FACTOR_ENV, &value, "a number >= 1"))?;
        }
        if let Some(value) = read(LOAD_GAP_ENV) {
            config.load_gap = Some(
                value
                    .parse::<u64>()
                    .map_err(|_| bad(LOAD_GAP_ENV, &value, "a non-negative integer"))?,
            );
        }
        match read(DP_RANK_POLICY_ENV).as_deref() {
            None | Some("session_hash") => {}
            Some("least_in_flight") => config.dp_rank = DpRankPolicy::LeastInFlight,
            Some(other) => {
                return Err(bad(
                    DP_RANK_POLICY_ENV,
                    other,
                    "session_hash or least_in_flight",
                ))
            }
        }
        match read(NO_ADMISSIBLE_ENV).as_deref() {
            None | Some("keep") => {}
            Some("reject") => config.no_admissible = NoAdmissible::Reject,
            Some(other) => return Err(bad(NO_ADMISSIBLE_ENV, other, "keep or reject")),
        }
        match read(SCOPE_ENV).as_deref() {
            None | Some("engine") => {}
            Some("rank") => config.scope = Scope::Rank,
            Some("engine_rank") => config.scope = Scope::EngineRank,
            Some(other) => return Err(bad(SCOPE_ENV, other, "engine, rank or engine_rank")),
        }
        config.intra_engine = super::pd_intra_engine::enabled(&get)?;
        config.cost = super::pd_prefill_cost::CostModel::from_env(&get)?;
        Ok(Some(config))
    }
}

/// The affinity input of one P leg; `None` in the request context = off.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillAffinity {
    pub config: AffinityConfig,
    /// This leg's prompt tokens (`pd_prefill_admit::leg_tokens`).
    pub leg_tokens: Option<u64>,
    /// [ROUTER-V2] The exact KV index's (local, Store) prompt tokens per P
    /// worker URL (`VLLM_ROUTER_KV_EXACT_INDEX`, read by the cost model only);
    /// `None` = no index.
    pub cache: Option<Arc<std::collections::HashMap<String, (u64, u64)>>>,
}

/// One P engine: the eligible P ranks sharing a base URL, in caller order.
#[derive(Debug)]
struct Engine<'a> {
    url: &'a str,
    members: Vec<usize>,
}

/// An engine's load from the ledger (sglang `EngineMetrics`, admission.rs:26-56).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct EngineLoad {
    /// Pending prefill tokens; `None` while any of its ranks holds a leg of
    /// unknown size.
    pending: Option<u64>,
    /// P legs in flight (the router's in-flight count).
    inflight: u64,
}

fn engine_load(loads: &Loads, url: &str) -> EngineLoad {
    let mut load = EngineLoad {
        pending: Some(0),
        inflight: 0,
    };
    for ((stage, endpoint), sample) in loads {
        if *stage != Stage::Prefill || endpoint.http_url != url {
            continue;
        }
        load.inflight += sample.prefill_requests as u64;
        load.pending = if sample.unknown_prefill_requests > 0 {
            None
        } else {
            load.pending
                .map(|pending| pending.saturating_add(sample.active_prefill_tokens))
        };
    }
    load
}

fn rank_inflight(loads: &Loads, endpoint: &PdEndpoint) -> usize {
    loads
        .get(&(Stage::Prefill, endpoint.clone()))
        .map_or(0, |sample| sample.prefill_requests)
}

/// sglang `prefill_queue_ms` without a throughput estimate
/// (`engine_ranking.rs:46-53`): nothing waiting = 0, waiting work = unknown.
fn queue_ms(pending: u64) -> f64 {
    if pending == 0 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// sglang `compare_prefill_engines` (`engine_ranking.rs:14-65`) on the ledger:
/// with both pendings known, queue time, then pending tokens (the waiting /
/// running request split is not visible to the router), then in-flight legs;
/// otherwise in-flight legs only.
fn compare_engines(left: EngineLoad, right: EngineLoad) -> Ordering {
    match (left.pending, right.pending) {
        (Some(l), Some(r)) => queue_ms(l)
            .total_cmp(&queue_ms(r))
            .then(l.cmp(&r))
            .then(left.inflight.cmp(&right.inflight)),
        _ => left.inflight.cmp(&right.inflight),
    }
}

/// sglang `PowerOfTwoPolicy::pick` (`power_of_two.rs:49-66`) over `candidates`
/// (engine positions): two distinct at random, the better-ranked; the left one
/// on a tie.
fn power_of_two(candidates: &[usize], loads: &[EngineLoad], rng: &mut impl Rng) -> Option<usize> {
    match candidates {
        [] => None,
        [only] => Some(*only),
        _ => {
            let i = rng.random_range(0..candidates.len());
            let mut j = rng.random_range(0..candidates.len() - 1);
            if j >= i {
                j += 1;
            }
            let (left, right) = (candidates[i], candidates[j]);
            Some(if compare_engines(loads[left], loads[right]).is_gt() {
                right
            } else {
                left
            })
        }
    }
}

/// sglang `select_dp_rank` step 1 (`dp_rank.rs:110-114`).
pub(crate) fn session_hash_rank(session: &str, ranks: usize) -> usize {
    let digest = Sha256::digest(session.as_bytes());
    let hash = u64::from_be_bytes(digest[..8].try_into().unwrap());
    (hash % ranks.max(1) as u64) as usize
}

/// The worker index of the rank inside `engine` (sglang `select_dp_rank`,
/// `dp_rank.rs:98-157`). `bound` = the session's rank, the only prefix this
/// router knows of.
#[allow(clippy::too_many_arguments)]
fn choose_rank(
    engine: &Engine<'_>,
    workers: &[Arc<dyn Worker>],
    endpoints: &[PdEndpoint],
    loads: &Loads,
    session: Option<&str>,
    bound: Option<usize>,
    policy: DpRankPolicy,
    rng: &mut impl Rng,
) -> usize {
    let members = &engine.members;
    if members.len() == 1 {
        return members[0];
    }
    if let (DpRankPolicy::SessionHash, Some(session)) = (policy, session) {
        let ranks = workers[members[0]].dp_size().unwrap_or(members.len());
        let rank = session_hash_rank(session, ranks);
        if let Some(index) = members
            .iter()
            .copied()
            .find(|&index| endpoints[index].dp_rank == Some(rank))
        {
            return index;
        }
        // The hashed rank is not eligible (unavailable): sglang has no rank
        // health filter; take the remaining rules.
    }
    if let Some(index) = bound.filter(|index| members.contains(index)) {
        return index;
    }
    let start = rng.random_range(0..members.len());
    members[start..]
        .iter()
        .chain(&members[..start])
        .copied()
        .min_by_key(|&index| rank_inflight(loads, &endpoints[index]))
        .unwrap_or(members[0])
}

/// This prompt's uncached tokens on the session's own rank: minus the previous
/// prompt (cached there), the whole prompt when it did not grow. The same
/// length as the last leg is a re-selection of that leg.
fn owner_uncached(binding: &SessionBinding, prompt: u64) -> u64 {
    let (previous, last) = binding.prompt_lens;
    let base = if last == Some(prompt) { previous } else { last };
    match base {
        Some(base) if prompt >= base => prompt - base,
        _ => prompt,
    }
}

/// [ROUTER-V2] The session's previous prompt (the prefix it left on its
/// rank), as [`owner_uncached`] reads the table.
fn binding_base(binding: &SessionBinding, prompt: u64) -> Option<u64> {
    let (previous, last) = binding.prompt_lens;
    if last == Some(prompt) {
        previous
    } else {
        last
    }
}

/// Which unit the affinity places, compares and admits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// sglang: an engine (its ranks' ledger summed); the rank is chosen after
    /// by the DP rank policy.
    Engine,
    /// Every (engine, rank) is a unit, as this router registers P DP ranks
    /// (`url@rank`) -- sglang's policy with each DP rank as an engine.
    Rank,
    /// Engine first, then rank: the alternative is power-of-two over engines
    /// by summed load (the owner's engine too, when it has another admitted
    /// rank), then that engine's least-loaded admitted rank; owner and
    /// alternative are compared and admitted by rank load.
    EngineRank,
}

/// Unit loads of one pick: engines (positions) and eligible ranks (worker
/// indices), all from the same ledger snapshot.
struct View<'a> {
    engines: Vec<Engine<'a>>,
    engine_load: Vec<EngineLoad>,
    rank_load: std::collections::HashMap<usize, EngineLoad>,
    config: AffinityConfig,
}

impl View<'_> {
    fn engine_admitted(&self, position: usize) -> bool {
        admits(self.config, self.engine_load[position])
    }

    fn rank_admitted(&self, index: usize) -> bool {
        admits(self.config, self.rank_load[&index])
    }

    fn engine_of(&self, index: usize) -> usize {
        self.engines
            .iter()
            .position(|engine| engine.members.contains(&index))
            .expect("eligible rank")
    }

    /// The least-loaded rank of `members` (random start on ties).
    fn least_loaded(&self, members: &[usize], rng: &mut impl Rng) -> Option<usize> {
        if members.is_empty() {
            return None;
        }
        let start = rng.random_range(0..members.len());
        members[start..]
            .iter()
            .chain(&members[..start])
            .copied()
            .min_by(|&l, &r| compare_engines(self.rank_load[&l], self.rank_load[&r]))
    }

    /// Engine first, then rank (EngineRank): power-of-two over the engines
    /// with a (admitted, when `admitted_only`) rank other than `except`, by
    /// summed load, then the least-loaded such rank of the chosen engine.
    fn engine_then_rank(
        &self,
        except: Option<usize>,
        admitted_only: bool,
        rng: &mut impl Rng,
    ) -> Option<usize> {
        let ranks_of = |position: usize| -> Vec<usize> {
            self.engines[position]
                .members
                .iter()
                .copied()
                .filter(|&index| {
                    Some(index) != except && (!admitted_only || self.rank_admitted(index))
                })
                .collect()
        };
        let candidates: Vec<usize> = (0..self.engines.len())
            .filter(|&position| !ranks_of(position).is_empty())
            .collect();
        let position = power_of_two(&candidates, &self.engine_load, rng)?;
        self.least_loaded(&ranks_of(position), rng)
    }

    /// Power-of-two over single ranks (Rank scope).
    fn rank_power_of_two(&self, candidates: &[usize], rng: &mut impl Rng) -> Option<usize> {
        let loads: Vec<EngineLoad> = candidates
            .iter()
            .map(|index| self.rank_load[index])
            .collect();
        let positions: Vec<usize> = (0..candidates.len()).collect();
        power_of_two(&positions, &loads, rng).map(|position| candidates[position])
    }
}

/// sglang `AdmissionLimits::check` for `max_pending_prefill_tokens`
/// (admission.rs:131-162): reject at `pending >= max`; unknown admits.
fn admits(config: AffinityConfig, load: EngineLoad) -> bool {
    config
        .max_pending_prefill_tokens
        .is_none_or(|max| load.pending.is_none_or(|pending| pending < max))
}

/// The P decision under the sglang session affinity, or `None` (no eligible P,
/// or no admitted unit with `reject`).
#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    loads: &Loads,
    workers: &[Arc<dyn Worker>],
    endpoints: &[PdEndpoint],
    indices: &[usize],
    sll: &StickyLeastLoadedPolicy,
    context: &PdRequestContext<'_>,
    input: PrefillAffinity,
    rng: &mut impl Rng,
) -> Option<StageDecision> {
    let config = input.config;
    let leg = input.leg_tokens;
    let mut engines: Vec<Engine<'_>> = Vec::new();
    for &index in indices {
        let url = endpoints[index].http_url.as_str();
        match engines.iter_mut().find(|engine| engine.url == url) {
            Some(engine) => engine.members.push(index),
            None => engines.push(Engine {
                url,
                members: vec![index],
            }),
        }
    }
    if engines.is_empty() {
        return None;
    }
    let view = View {
        engine_load: engines
            .iter()
            .map(|engine| engine_load(loads, engine.url))
            .collect(),
        rank_load: indices
            .iter()
            .map(|&index| {
                let sample = loads
                    .get(&(Stage::Prefill, endpoints[index].clone()))
                    .copied()
                    .unwrap_or_default();
                let load = EngineLoad {
                    pending: (sample.unknown_prefill_requests == 0)
                        .then_some(sample.active_prefill_tokens),
                    inflight: sample.prefill_requests as u64,
                };
                (index, load)
            })
            .collect(),
        engines,
        config,
    };
    let engines = &view.engines;
    let scope = config.scope;
    let session = hash_key::extract_session_id(context.legacy_policy_input, context.headers);
    let session = session.as_deref();
    let binding = session.and_then(|session| sll.affinity_binding(session));
    // sglang binds engines: the bound engine is the one of the bound rank.
    // The rank scopes bind the rank itself, which must still be eligible.
    let bound = binding.as_ref().and_then(|binding| {
        let worker = workers.iter().find(|w| w.url() == binding.worker_url)?;
        let position = engines.iter().position(|e| e.url == worker.base_url())?;
        let rank = engines[position]
            .members
            .iter()
            .copied()
            .find(|&index| workers[index].url() == binding.worker_url);
        (scope == Scope::Engine || rank.is_some()).then_some((position, rank))
    });
    // The load a unit is compared and admitted by.
    let unit_load = |index: usize| match scope {
        Scope::Engine => view.engine_load[view.engine_of(index)],
        Scope::Rank | Scope::EngineRank => view.rank_load[&index],
    };
    let local_balance = config.intra_engine && scope == Scope::EngineRank;
    let work = |i: usize| {
        loads
            .get(&(Stage::Prefill, endpoints[i].clone()))
            .map_or(0, |load| load.prefill_work)
    };
    let least_work = |index: usize, bound: bool| {
        if leg.is_none()
            || endpoints[index].dp_rank.is_none()
            || view.rank_load[&index].pending.is_none()
        {
            return index;
        }
        let ranks = &engines[view.engine_of(index)].members;
        let owner_work = work(index);
        let mut selected = index;
        let mut minimum = owner_work;
        for &i in ranks {
            if i == index || endpoints[i].dp_rank.is_none() {
                continue;
            }
            if view.rank_load[&i].pending.is_none() {
                if bound {
                    return index;
                }
                continue;
            }
            let load = work(i);
            // Only the busiest owner can move, even when two other ranks
            // in this engine are very far apart.
            if bound && load > owner_work {
                return index;
            }
            if load < minimum && view.rank_admitted(i) {
                selected = i;
                minimum = load;
            }
        }
        // Strictly above 2:1. Positive vs zero can move; zero vs zero stays.
        if bound && owner_work <= minimum.saturating_mul(2) {
            return index;
        }
        if selected != index {
            metrics::counter!("vllm_router_pd_intra_engine_moves_total", "stage" => "prefill")
                .increment(1);
        }
        selected
    };
    // [ROUTER-V2] Off, a charge is the token count (pending = miss); on, the
    // ledger gets the leg's cost in eq-tokens and `miss` its recomputed part.
    let cost = config.cost;
    let finish = |index: usize, charge: Option<Charge>, outcome: &'static str| {
        if let Some(session) = session {
            sll.affinity_commit(session, workers[index].url(), leg);
        }
        sll.record_affinity_selection(&workers[index]);
        RouterMetrics::record_pd_prefill_affinity(outcome);
        if leg.is_none() {
            RouterMetrics::record_pd_prefill_affinity("unknown_tokens");
        }
        let load = unit_load(index);
        debug!(
            version = 1,
            outcome,
            session = ?session,
            prefill = ?endpoints[index],
            charge = ?charge.map(|charge| charge.pending),
            pending = ?load.pending,
            inflight = load.inflight,
            "P affinity"
        );
        StageDecision {
            fallback_reason: (outcome == "session_rebound").then_some("prefill_affinity_rebound"),
            prefill_work: if local_balance {
                leg.zip(charge).map_or(0, |(length, charge)| match cost {
                    None => u128::from(length) * u128::from(charge.miss),
                    Some(_) => u128::from(charge.pending),
                })
            } else {
                0
            },
            credited_prefix_tokens: if local_balance {
                leg.zip(charge)
                    .map(|(total, charge)| total.saturating_sub(charge.miss))
            } else {
                None
            },
            worker_index: index,
            endpoint: endpoints[index].clone(),
            score: None,
            new_prefill_tokens: charge.map(|charge| charge.pending),
            affinity_outcome: None,
            affinity: None,
        }
    };
    // [ROUTER-V2] The charge of the leg on a rank that does not hold the
    // session (off: its whole prompt, as before).
    // With the exact KV index (`input.cache`), a rank's split is what the
    // index holds for it; without, the estimates below.
    let exact = |index: usize, prompt: u64| {
        let (local, store) = *input.cache.as_ref()?.get(workers[index].url())?;
        let local = local.min(prompt);
        let store = store.min(prompt - local);
        Some(super::pd_prefill_cost::Split {
            local,
            store,
            miss: prompt - local - store,
        })
    };
    let other_charge = |index: usize, prompt: u64, binding: Option<&SessionBinding>| match cost
        .as_ref()
    {
        None => Charge::tokens(prompt),
        Some(model) => Charge::of(
            Some(model),
            exact(index, prompt).unwrap_or_else(|| {
                model.other_split(prompt, binding.and_then(|b| binding_base(b, prompt)))
            }),
        ),
    };
    // A new session / no session (or its unit is gone): cold everywhere.
    let new_charge = |index: usize| leg.map(|prompt| other_charge(index, prompt, None));
    let rank_on = |position: usize, bound_rank: Option<usize>, rng: &mut _| {
        choose_rank(
            &engines[position],
            workers,
            endpoints,
            loads,
            session,
            bound_rank,
            config.dp_rank,
            rng,
        )
    };

    if let (Some((owner, bound_rank)), Some(binding)) = (bound, binding.as_ref()) {
        let owner_index = match scope {
            Scope::Engine => rank_on(owner, bound_rank, rng),
            Scope::Rank | Scope::EngineRank => bound_rank.expect("rank scopes bind ranks"),
        };
        let rejected = !admits(config, unit_load(owner_index));
        let owner_charge = leg.map(|prompt| {
            if Some(owner_index) == bound_rank {
                Charge::of(
                    cost.as_ref(),
                    cost.and(exact(owner_index, prompt)).unwrap_or_else(|| {
                        CostModel::owner_split(prompt, owner_uncached(binding, prompt))
                    }),
                )
            } else {
                other_charge(owner_index, prompt, Some(binding))
            }
        });
        // [ROUTER-V2] What the leg costs on a rank but its own.
        let moved_charge =
            |index: usize| leg.map(|prompt| other_charge(index, prompt, Some(binding)));
        // [PR46-FIX] The engine is decided first, exactly as without the
        // switch (keep / balanced move / PADMIT overflow / NO_ADMISSIBLE);
        // the intra-engine rank balance then runs only inside the engine
        // that decision kept. Sibling ranks use the same Mooncake pool:
        // preserve the session estimate; actual local/remote hits are known
        // only after dispatch. Existing legs keep their original charges.
        let keep = |outcome: &'static str| {
            if local_balance {
                let selected = least_work(owner_index, true);
                if selected != owner_index {
                    return finish(selected, owner_charge, "session_rebound");
                }
            }
            finish(owner_index, owner_charge, outcome)
        };
        if !rejected && config.mode != AffinityMode::Balanced {
            return Some(keep("session_primary"));
        }
        // The alternative: power-of-two over the admitted other units.
        let alternative = match scope {
            Scope::Engine => {
                let others: Vec<usize> = (0..engines.len())
                    .filter(|&p| p != owner && view.engine_admitted(p))
                    .collect();
                power_of_two(&others, &view.engine_load, rng).map(|p| rank_on(p, None, rng))
            }
            Scope::Rank => {
                let others: Vec<usize> = indices
                    .iter()
                    .copied()
                    .filter(|&index| index != owner_index && view.rank_admitted(index))
                    .collect();
                view.rank_power_of_two(&others, rng)
            }
            Scope::EngineRank => view.engine_then_rank(Some(owner_index), true, rng),
        };
        let moved = |alt: usize, reason: &'static str, a: Option<u64>, b: Option<u64>| {
            RouterMetrics::record_pd_prefill_affinity_move(reason, a, b);
            info!(
                version = 1,
                reason,
                session = ?session,
                from = ?endpoints[owner_index],
                to = ?endpoints[alt],
                owner_load = ?a,
                alt_load = ?b,
                load_factor = config.load_factor,
                load_gap = config.load_gap(),
                scope = ?scope,
                leg_tokens = ?leg,
                "P affinity: session moved to another P unit (rebound)"
            );
            // [PR46-FIX] A new placement inside the engine the move chose:
            // the same incoming charge on every admitted sibling.
            let chosen = if local_balance {
                least_work(alt, false)
            } else {
                alt
            };
            finish(chosen, moved_charge(chosen), "session_rebound")
        };
        if rejected {
            return match alternative {
                Some(alt) => Some(moved(
                    alt,
                    "owner_rejected",
                    unit_load(owner_index).pending,
                    unit_load(alt).pending,
                )),
                None => no_admissible(config, || keep("no_admissible_kept")),
            };
        }
        // Balanced (affinity.rs:44-68): each side carries what this leg would
        // prefill there; a side of unknown load never moves.
        let Some(alt) = alternative else {
            return Some(keep("balanced_keep"));
        };
        let metric = |index: usize, charge: Option<Charge>| match config.balanced_by {
            BalancedBy::PrefillTokens => unit_load(index)
                .pending
                .zip(charge)
                .map(|(pending, charge)| pending.saturating_add(charge.pending)),
            BalancedBy::RunningRequests => Some(unit_load(index).inflight),
        };
        let (a, b) = (metric(owner_index, owner_charge), metric(alt, moved_charge(alt)));
        return Some(match (a, b) {
            (Some(a), Some(b))
                if a.saturating_sub(b) > config.load_gap()
                    && a as f64 > b as f64 * config.load_factor =>
            {
                moved(alt, "balanced", Some(a), Some(b))
            }
            (Some(_), Some(_)) => keep("balanced_keep"),
            _ => keep("balanced_unknown"),
        });
    }

    // New session (or its unit is gone) / no session (session_aware.rs:141-165).
    let pick = |admitted_only: bool, rng: &mut _| match scope {
        Scope::Engine => {
            let candidates: Vec<usize> = (0..engines.len())
                .filter(|&p| !admitted_only || view.engine_admitted(p))
                .collect();
            power_of_two(&candidates, &view.engine_load, rng).map(|p| rank_on(p, None, rng))
        }
        Scope::Rank => {
            let candidates: Vec<usize> = indices
                .iter()
                .copied()
                .filter(|&index| !admitted_only || view.rank_admitted(index))
                .collect();
            view.rank_power_of_two(&candidates, rng)
        }
        Scope::EngineRank => view.engine_then_rank(None, admitted_only, rng),
    };
    let outcome = if session.is_some() {
        "assigned"
    } else {
        "no_session"
    };
    if let Some(index) = pick(true, rng) {
        // New sessions have the same incoming charge on each sibling.
        let chosen = if local_balance {
            least_work(index, false)
        } else {
            index
        };
        return Some(finish(chosen, new_charge(chosen), outcome));
    }
    match config.no_admissible {
        NoAdmissible::Reject => {
            RouterMetrics::record_pd_prefill_affinity("no_admissible_rejected");
            None
        }
        NoAdmissible::Keep => {
            pick(false, rng).map(|index| finish(index, new_charge(index), "no_admissible_kept"))
        }
    }
}

fn no_admissible(
    config: AffinityConfig,
    keep: impl FnOnce() -> StageDecision,
) -> Option<StageDecision> {
    match config.no_admissible {
        NoAdmissible::Keep => Some(keep()),
        NoAdmissible::Reject => {
            RouterMetrics::record_pd_prefill_affinity("no_admissible_rejected");
            None
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    //! Ports of sgl-router d939836 `tests/component/policies_reorg_session_aware.rs`
    //! (SA), `tests/component/policies_reorg_cache_aware.rs` (CA) and
    //! `src/policies/dp_rank.rs` tests (DR), on this router's ledger, plus the
    //! 15n workload scenarios (one rank piling 40+ legs).
    use super::*;
    use crate::core::{DPAwareWorker, WorkerType};
    use crate::policies::{LoadBalancingPolicy, RequestHeaders};
    use crate::routers::http::pd_router::select_pd_pair;
    use crate::routers::http::pd_types::{PdLoadManager, PdLoadSample};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn prefill(engines: usize, ranks: usize) -> Vec<Arc<dyn Worker>> {
        (0..engines)
            .flat_map(|engine| {
                (0..ranks).map(move |rank| {
                    Arc::new(DPAwareWorker::new(
                        format!("http://p{engine}"),
                        rank,
                        ranks,
                        WorkerType::Prefill {
                            bootstrap_port: None,
                        },
                    )) as Arc<dyn Worker>
                })
            })
            .collect()
    }

    fn headers(session: Option<&str>) -> RequestHeaders {
        let mut headers = RequestHeaders::new();
        if let Some(session) = session {
            headers.insert("x-session-id".to_owned(), session.to_owned());
        }
        headers
    }

    fn context<'a>(headers: &'a RequestHeaders) -> PdRequestContext<'a> {
        PdRequestContext {
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: Some("{}"),
            prefill_cache: None,
            decode_cache: None,
            headers: Some(headers),
            affinity_key: None,
            cache_salt: None,
            route: "/v1/completions",
            prefill_admission: None,
            prefill_affinity: None,
        }
    }

    fn config(mode: AffinityMode) -> AffinityConfig {
        AffinityConfig::new(mode)
    }

    struct Fleet {
        ranks: usize,
        workers: Vec<Arc<dyn Worker>>,
        endpoints: Vec<PdEndpoint>,
        loads: Loads,
        sll: StickyLeastLoadedPolicy,
        cache: Option<Arc<std::collections::HashMap<String, (u64, u64)>>>,
    }

    impl Fleet {
        fn new(engines: usize, ranks: usize) -> Self {
            let workers = prefill(engines, ranks);
            let endpoints = workers
                .iter()
                .map(|worker| PdEndpoint::for_worker(worker.as_ref()))
                .collect();
            Self {
                ranks,
                workers,
                endpoints,
                loads: Loads::new(),
                sll: StickyLeastLoadedPolicy::with_expiration_secs(3600),
                cache: None,
            }
        }

        fn index(&self, engine: usize, rank: usize) -> usize {
            engine * self.ranks + rank
        }

        /// The ledger of one rank: `legs` P legs holding `pending` tokens.
        fn set(&mut self, engine: usize, rank: usize, pending: u64, legs: usize) {
            let endpoint = self.endpoints[self.index(engine, rank)].clone();
            self.loads.insert(
                (Stage::Prefill, endpoint),
                PdLoadSample {
                    prefill_requests: legs,
                    active_prefill_tokens: pending,
                    ..Default::default()
                },
            );
        }

        /// One more leg of unknown size on the rank.
        fn unknown(&mut self, engine: usize, rank: usize) {
            let endpoint = self.endpoints[self.index(engine, rank)].clone();
            let sample = self.loads.entry((Stage::Prefill, endpoint)).or_default();
            sample.prefill_requests += 1;
            sample.unknown_prefill_requests += 1;
        }

        fn bind(&self, session: &str, engine: usize, rank: usize, prompt: Option<u64>) {
            let url = self.workers[self.index(engine, rank)].url().to_owned();
            self.sll.affinity_commit(session, &url, prompt);
        }

        fn pick_seeded(
            &self,
            session: Option<&str>,
            config: AffinityConfig,
            leg: Option<u64>,
            seed: u64,
        ) -> Option<StageDecision> {
            let headers = headers(session);
            let context = context(&headers);
            let indices: Vec<usize> = (0..self.workers.len()).collect();
            select(
                &self.loads,
                &self.workers,
                &self.endpoints,
                &indices,
                &self.sll,
                &context,
                PrefillAffinity {
                    config,
                    leg_tokens: leg,
                    cache: self.cache.clone(),
                },
                &mut StdRng::seed_from_u64(seed),
            )
        }

        fn pick(
            &self,
            session: Option<&str>,
            config: AffinityConfig,
            leg: Option<u64>,
        ) -> Option<StageDecision> {
            self.pick_seeded(session, config, leg, 7)
        }

        /// (engine, rank) of a decision.
        fn at(&self, decision: &StageDecision) -> (usize, usize) {
            (
                decision.worker_index / self.ranks,
                decision.worker_index % self.ranks,
            )
        }

        fn bound(&self, session: &str) -> Option<(usize, usize)> {
            let binding = self.sll.affinity_binding(session)?;
            let index = self
                .workers
                .iter()
                .position(|worker| worker.url() == binding.worker_url)?;
            Some((index / self.ranks, index % self.ranks))
        }
    }

    #[test]
    fn env_switches_parse_sglang_defaults_and_refuse_garbage() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| value.to_string())
            }
        };
        for off in [
            &[][..],
            &[(MODE_ENV, "")],
            &[(MODE_ENV, "off")],
            &[(MODE_ENV, "0")],
        ] {
            assert_eq!(AffinityConfig::from_env(env(off), Some(5)).unwrap(), None);
        }
        // sglang config/types.rs:782-796 + cli.rs:640-647: factor 4, gap 1024
        // tokens (4 requests by running requests), prefer.
        let prefer = AffinityConfig::from_env(env(&[(MODE_ENV, "prefer")]), None)
            .unwrap()
            .unwrap();
        assert_eq!(prefer, AffinityConfig::new(AffinityMode::Prefer));
        assert_eq!((prefer.load_factor, prefer.load_gap()), (4.0, 1024));
        assert_eq!(prefer.dp_rank, DpRankPolicy::SessionHash);
        assert_eq!(prefer.no_admissible, NoAdmissible::Keep);
        let balanced = AffinityConfig::from_env(
            env(&[
                (MODE_ENV, " balanced "),
                (BALANCED_BY_ENV, "running_requests"),
                (LOAD_FACTOR_ENV, "8"),
                (DP_RANK_POLICY_ENV, "least_in_flight"),
                (NO_ADMISSIBLE_ENV, "reject"),
            ]),
            Some(4096),
        )
        .unwrap()
        .unwrap();
        assert_eq!(balanced.mode, AffinityMode::Balanced);
        assert_eq!((balanced.load_factor, balanced.load_gap()), (8.0, 4));
        assert_eq!(balanced.max_pending_prefill_tokens, Some(4096));
        assert_eq!(balanced.dp_rank, DpRankPolicy::LeastInFlight);
        assert_eq!(balanced.no_admissible, NoAdmissible::Reject);
        let gap = AffinityConfig::from_env(
            env(&[(MODE_ENV, "balanced"), (LOAD_GAP_ENV, "32768")]),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(gap.load_gap(), 32768);
        for bad in [
            &[(MODE_ENV, "strict")][..],
            &[(MODE_ENV, "balanced"), (LOAD_FACTOR_ENV, "0.5")],
            &[(MODE_ENV, "balanced"), (LOAD_FACTOR_ENV, "inf")],
            &[(MODE_ENV, "balanced"), (LOAD_GAP_ENV, "1k")],
            &[(MODE_ENV, "balanced"), (BALANCED_BY_ENV, "tokens")],
            &[(MODE_ENV, "balanced"), (DP_RANK_POLICY_ENV, "random")],
            &[(MODE_ENV, "balanced"), (NO_ADMISSIBLE_ENV, "queue")],
        ] {
            assert!(AffinityConfig::from_env(env(bad), None).is_err(), "{bad:?}");
        }
    }

    /// DR `affinity_then_prefix_then_load` (dp_rank.rs:193-210): the same
    /// SHA-256 mapping ("session-42" -> rank 1 of 4) and the least in-flight
    /// rank when 0, 1, 3 are busy.
    #[test]
    fn dp_rank_matches_sglang_hash_and_least_in_flight() {
        assert_eq!(session_hash_rank("session-42", 4), 1);
        let mut fleet = Fleet::new(1, 4);
        for rank in [0, 1, 3] {
            fleet.set(0, rank, 0, 1);
        }
        let engine = Engine {
            url: "http://p0",
            members: (0..4).collect(),
        };
        for seed in 0..8 {
            let rng = &mut StdRng::seed_from_u64(seed);
            let pick = |session, bound, policy, rng: &mut StdRng| {
                choose_rank(
                    &engine,
                    &fleet.workers,
                    &fleet.endpoints,
                    &fleet.loads,
                    session,
                    bound,
                    policy,
                    rng,
                )
            };
            assert_eq!(
                pick(Some("session-42"), Some(3), DpRankPolicy::SessionHash, rng),
                1
            );
            assert_eq!(pick(None, None, DpRankPolicy::SessionHash, rng), 2);
            assert_eq!(
                pick(Some("session-42"), None, DpRankPolicy::LeastInFlight, rng),
                2
            );
            // the session's own rank is the deepest prefix (DR step 2)
            assert_eq!(
                pick(
                    Some("session-42"),
                    Some(3),
                    DpRankPolicy::LeastInFlight,
                    rng
                ),
                3
            );
        }
    }

    /// SA `new_sessions_choose_lower_pressure_then_reuse_binding` (:73-89).
    #[test]
    fn new_sessions_choose_lower_pressure_then_reuse_binding() {
        let mut fleet = Fleet::new(2, 1);
        fleet.set(1, 0, 9, 9);
        let first = fleet
            .pick(Some("session"), config(AffinityMode::Prefer), Some(8))
            .unwrap();
        assert_eq!(fleet.at(&first), (0, 0));
        assert_eq!(fleet.sll.active_session_count(), 1);
        fleet.set(0, 0, 100, 100);
        for seed in 0..5 {
            let pick = fleet
                .pick_seeded(Some("session"), config(AffinityMode::Prefer), Some(8), seed)
                .unwrap();
            assert_eq!(fleet.at(&pick), (0, 0));
            assert_eq!(pick.fallback_reason, None);
        }
        assert_eq!(fleet.sll.active_session_count(), 1);
    }

    /// SA `missing_and_empty_keys_use_admitted_power_of_two_without_binding`
    /// (:91-115): no session = lower pressure, never bound; nothing admitted =
    /// sglang's NoAdmissibleEngine with `reject`, the fail-open pick with `keep`.
    #[test]
    fn missing_sessions_use_power_of_two_without_binding() {
        let mut fleet = Fleet::new(2, 1);
        fleet.set(0, 0, 9, 9);
        let mut cfg = config(AffinityMode::Prefer);
        for session in [None, Some("")] {
            let pick = fleet.pick(session, cfg, Some(8)).unwrap();
            assert_eq!(fleet.at(&pick), (1, 0));
        }
        cfg.max_pending_prefill_tokens = Some(1);
        fleet.set(1, 0, 1, 1);
        cfg.no_admissible = NoAdmissible::Reject;
        assert!(fleet.pick(None, cfg, Some(8)).is_none());
        cfg.no_admissible = NoAdmissible::Keep;
        assert_eq!(fleet.at(&fleet.pick(None, cfg, Some(8)).unwrap()), (1, 0));
        assert_eq!(fleet.sll.active_session_count(), 0);
    }

    /// SA `failed_fallback_preserves_existing_binding` (:117-146): with
    /// `reject`, a rejected owner and no admitted alternative fail the pick
    /// and keep the binding; once admitted again the owner serves.
    #[test]
    fn failed_fallback_preserves_existing_binding() {
        let mut fleet = Fleet::new(2, 1);
        let mut cfg = config(AffinityMode::Prefer);
        cfg.no_admissible = NoAdmissible::Reject;
        cfg.max_pending_prefill_tokens = Some(50);
        fleet.set(1, 0, 9, 1);
        let first = fleet.pick(Some("session"), cfg, Some(8)).unwrap();
        assert_eq!(fleet.at(&first), (0, 0));
        fleet.set(0, 0, 100, 10);
        fleet.set(1, 0, 100, 10);
        assert!(fleet.pick(Some("session"), cfg, Some(8)).is_none());
        assert_eq!(fleet.bound("session"), Some((0, 0)));
        fleet.set(0, 0, 0, 0);
        assert_eq!(
            fleet.at(&fleet.pick(Some("session"), cfg, Some(8)).unwrap()),
            (0, 0)
        );
        // keep (default): the owner keeps the leg even when nothing is admitted
        fleet.set(0, 0, 100, 10);
        cfg.no_admissible = NoAdmissible::Keep;
        assert_eq!(
            fleet.at(&fleet.pick(Some("session"), cfg, Some(8)).unwrap()),
            (0, 0)
        );
        assert_eq!(fleet.sll.active_session_count(), 1);
    }

    /// SA `rejection_and_load_switches_rebind_the_session` (:148-204): prefer
    /// moves on the owner's admission rejection, balanced on load; both rebind,
    /// and the session stays on the new engine after the owner recovers.
    #[test]
    fn rejection_and_load_switches_rebind_the_session() {
        for mode in [AffinityMode::Prefer, AffinityMode::Balanced] {
            let mut fleet = Fleet::new(2, 1);
            let mut cfg = config(mode);
            cfg.load_gap = Some(10);
            cfg.max_pending_prefill_tokens = Some(1000);
            fleet.set(1, 0, 0, 1);
            assert_eq!(
                fleet.at(&fleet.pick(Some("session"), cfg, Some(8)).unwrap()),
                (0, 0)
            );
            if mode == AffinityMode::Prefer {
                fleet.set(0, 0, 1000, 10);
            } else {
                fleet.set(0, 0, 100, 1);
                fleet.set(1, 0, 0, 1);
            }
            let pick = fleet.pick(Some("session"), cfg, Some(8)).unwrap();
            assert_eq!(fleet.at(&pick), (1, 0));
            assert_eq!(pick.fallback_reason, Some("prefill_affinity_rebound"));
            assert_eq!(
                pick.new_prefill_tokens,
                Some(8),
                "a move prefills the whole prompt"
            );
            assert_eq!(fleet.bound("session"), Some((1, 0)));
            assert_eq!(fleet.sll.active_count_for(fleet.workers[0].url()), 0);
            assert_eq!(fleet.sll.active_count_for(fleet.workers[1].url()), 1);
            fleet.set(0, 0, 0, 0);
            assert_eq!(
                fleet.at(&fleet.pick(Some("session"), cfg, Some(8)).unwrap()),
                (1, 0)
            );
        }
    }

    /// SA `balanced_sessions_count_every_prompt_in_a_batch` (:206-255): 10,000
    /// pending against 0, factor 2: a 10,000-token leg is 20,000 vs 10,000
    /// (stays), a 1,000-token leg 11,000 vs 1,000 (moves).
    #[test]
    fn balanced_counts_the_leg_on_both_sides() {
        for (leg, expected) in [(10_000, 0), (1_000, 1)] {
            let mut fleet = Fleet::new(2, 1);
            let mut cfg = config(AffinityMode::Balanced);
            cfg.load_factor = 2.0;
            fleet.set(1, 0, 0, 1);
            assert_eq!(
                fleet.at(&fleet.pick(Some("session"), cfg, Some(leg)).unwrap()),
                (0, 0)
            );
            fleet.set(0, 0, 10_000, 1);
            fleet.set(1, 0, 0, 0);
            // a re-selection of the same leg: the owner is charged it whole too
            assert_eq!(
                fleet
                    .at(&fleet.pick(Some("session"), cfg, Some(leg)).unwrap())
                    .0,
                expected
            );
        }
    }

    /// CA `balanced_affinity_requires_both_thresholds_and_fresh_load`
    /// (:377-428), factor 2 / gap 10, a 16-token leg whose first 8 tokens the
    /// owner holds (the session's previous prompt): owner A + 8, alternative
    /// B + 16. (100, 45) stays because the alternative prefills the owner's 8
    /// cached tokens too; (20, 5) stays because the owner is charged only its
    /// 8 uncached tokens; an unknown alternative never moves (CA's stale row).
    #[test]
    fn balanced_requires_both_thresholds_and_known_load() {
        for (mode, a, b, unknown, expected) in [
            (AffinityMode::Prefer, 100, 1, false, 0),
            (AffinityMode::Balanced, 100, 42, false, 0),
            (AffinityMode::Balanced, 10, 0, false, 0),
            (AffinityMode::Balanced, 100, 30, false, 1),
            (AffinityMode::Balanced, 100, 45, false, 0),
            (AffinityMode::Balanced, 20, 5, false, 0),
            (AffinityMode::Balanced, 100, 30, true, 0),
        ] {
            let mut fleet = Fleet::new(2, 1);
            let mut cfg = config(mode);
            cfg.load_factor = 2.0;
            cfg.load_gap = Some(10);
            fleet.bind("session", 0, 0, Some(8));
            fleet.set(0, 0, a, 5);
            fleet.set(1, 0, b, 1);
            if unknown {
                fleet.unknown(1, 0);
            }
            let pick = fleet.pick(Some("session"), cfg, Some(16)).unwrap();
            assert_eq!(fleet.at(&pick).0, expected, "{mode:?} {a} {b} {unknown}");
            assert_eq!(
                pick.new_prefill_tokens,
                Some(if expected == 0 { 8 } else { 16 })
            );
        }
    }

    /// CA `balanced_by_running_requests_uses_basic_load_and_default_gap`
    /// (:496-546): by in-flight legs, default gap 4, the owner's cache not
    /// counted. (CA's unknown-running row has no equivalent: the router always
    /// knows its in-flight legs.)
    #[test]
    fn balanced_by_running_requests_uses_default_gap() {
        for (owner, other, expected) in [(10, 2, 1), (10, 6, 0), (4, 0, 0)] {
            let mut fleet = Fleet::new(2, 1);
            let mut cfg = config(AffinityMode::Balanced);
            cfg.balanced_by = BalancedBy::RunningRequests;
            fleet.bind("session", 0, 0, Some(8));
            fleet.set(0, 0, 0, owner);
            fleet.set(1, 0, 0, other);
            let pick = fleet.pick(Some("session"), cfg, Some(16)).unwrap();
            assert_eq!(fleet.at(&pick).0, expected, "{owner} vs {other}");
        }
    }

    /// CA `rejected_owner_falls_back_but_rejected_alternative_preserves_affinity`
    /// (:548-578).
    #[test]
    fn rejected_owner_moves_but_rejected_alternative_keeps_affinity() {
        for (owner, other, expected) in [(100, 0, 1), (40, 60, 0)] {
            let mut fleet = Fleet::new(2, 1);
            let mut cfg = config(AffinityMode::Balanced);
            cfg.load_gap = Some(10);
            cfg.max_pending_prefill_tokens = Some(50);
            fleet.bind("session", 0, 0, Some(8));
            fleet.set(0, 0, owner, 5);
            fleet.set(1, 0, other, 1);
            let pick = fleet.pick(Some("session"), cfg, Some(8)).unwrap();
            assert_eq!(fleet.at(&pick).0, expected, "{owner} vs {other}");
        }
    }

    /// The 15n workload: 6 DEP4 P engines; the session's rank holds 40 legs
    /// (400K pending uncached tokens), everything else idle; a 65K-token leg
    /// whose 63K prefix is on its rank. balanced (sglang defaults, 4 / 1024):
    /// 402K > 4 x 65K -> moves to another engine, rebinds, charged 65K; the
    /// next leg (67K) stays on the new rank charged 2K. prefer, factor 8
    /// (402K < 520K) and a loaded fleet (402K < 4 x 365K) keep the owner.
    #[test]
    fn hot_rank_with_40_legs_moves_only_under_balanced_and_rebinds() {
        let fresh = || {
            let mut fleet = Fleet::new(6, 4);
            fleet.bind("s", 0, 1, Some(63_000));
            fleet.set(0, 1, 400_000, 40);
            fleet
        };
        let fleet = fresh();
        let pick = fleet
            .pick(Some("s"), config(AffinityMode::Prefer), Some(65_000))
            .unwrap();
        assert_eq!(
            (fleet.at(&pick), pick.new_prefill_tokens),
            ((0, 1), Some(2_000))
        );

        let mut factor8 = config(AffinityMode::Balanced);
        factor8.load_factor = 8.0;
        let fleet = fresh();
        let pick = fleet.pick(Some("s"), factor8, Some(65_000)).unwrap();
        assert_eq!(fleet.at(&pick), (0, 1), "402K < 8 x 65K");

        let mut fleet = fresh();
        for engine in 1..6 {
            fleet.set(engine, 0, 300_000, 30);
        }
        let pick = fleet
            .pick(Some("s"), config(AffinityMode::Balanced), Some(65_000))
            .unwrap();
        assert_eq!(fleet.at(&pick), (0, 1), "402K < 4 x (300K + 65K)");

        for policy in [DpRankPolicy::SessionHash, DpRankPolicy::LeastInFlight] {
            for seed in 0..6 {
                let mut fleet = fresh();
                // every other engine: ranks 0, 1, 3 hold a cached (0-token) leg
                for engine in 1..6 {
                    for rank in [0, 1, 3] {
                        fleet.set(engine, rank, 0, 1);
                    }
                }
                let mut cfg = config(AffinityMode::Balanced);
                cfg.dp_rank = policy;
                let pick = fleet
                    .pick_seeded(Some("s"), cfg, Some(65_000), seed)
                    .unwrap();
                let (engine, rank) = fleet.at(&pick);
                assert_ne!(engine, 0, "moved off the hot engine");
                assert_eq!(pick.new_prefill_tokens, Some(65_000));
                let want = match policy {
                    DpRankPolicy::SessionHash => session_hash_rank("s", 4),
                    DpRankPolicy::LeastInFlight => 2,
                };
                assert_eq!(rank, want, "{policy:?}");
                assert_eq!(fleet.bound("s"), Some((engine, rank)), "rebound");
                assert_eq!(fleet.sll.active_count_for(fleet.workers[1].url()), 0);
                let next = fleet
                    .pick_seeded(Some("s"), cfg, Some(67_000), seed)
                    .unwrap();
                assert_eq!(
                    (fleet.at(&next), next.new_prefill_tokens),
                    ((engine, rank), Some(2_000)),
                    "the next leg stays on the new rank, charged its uncached part"
                );
            }
        }
    }

    /// Balanced engines, unbalanced ranks (INFER-PERF-r2 sec. 5: engines even,
    /// the rank pin concentrates the queue): every engine has one rank with
    /// 40 legs. Engine scope (sglang) sees equal engines and never moves; the
    /// rank scopes move the leg to an idle rank -- also another rank of the
    /// same engine (a single-engine fleet), where engine scope has no
    /// alternative at all.
    #[test]
    fn rank_scopes_balance_ranks_inside_balanced_engines() {
        let hot = |engines: usize| {
            let mut fleet = Fleet::new(engines, 4);
            for engine in 0..engines {
                fleet.set(engine, 1, 400_000, 40);
            }
            fleet.bind("s", 0, 1, Some(63_000));
            fleet
        };
        for scope in [Scope::Engine, Scope::Rank, Scope::EngineRank] {
            for engines in [1, 6] {
                let mut moves = 0;
                for seed in 0..6 {
                    let fleet = hot(engines);
                    let mut cfg = config(AffinityMode::Balanced);
                    cfg.scope = scope;
                    let pick = fleet
                        .pick_seeded(Some("s"), cfg, Some(65_000), seed)
                        .unwrap();
                    let at = fleet.at(&pick);
                    if scope == Scope::Engine {
                        assert_eq!(at, (0, 1), "engine sums are equal: sglang keeps the owner");
                    } else if at != (0, 1) {
                        // Rank-scope power-of-two can sample two hot ranks and
                        // keep the owner; a move always lands on an idle rank.
                        moves += 1;
                        assert_ne!(at.1, 1, "{scope:?}: moved to an idle rank");
                        assert_eq!(fleet.bound("s"), Some(at), "rank pin moved");
                        if engines == 1 {
                            assert_eq!(at.0, 0, "the same engine's idle rank");
                        }
                        let next = fleet
                            .pick_seeded(Some("s"), cfg, Some(67_000), seed)
                            .unwrap();
                        assert_eq!(
                            (fleet.at(&next), next.new_prefill_tokens),
                            (at, Some(2_000))
                        );
                    }
                }
                if scope != Scope::Engine {
                    assert!(moves >= 5, "{scope:?} {engines} engines: {moves}/6 moved");
                }
            }
        }
    }

    /// Rank scopes admit per rank: the cap rejects the hot rank only, and a
    /// new session goes to an admitted rank (engine first under EngineRank).
    #[test]
    fn rank_scopes_admit_per_rank() {
        for scope in [Scope::Rank, Scope::EngineRank] {
            let mut fleet = Fleet::new(2, 2);
            fleet.set(0, 0, 900, 3);
            fleet.set(0, 1, 100, 1);
            fleet.set(1, 0, 500, 2);
            fleet.set(1, 1, 500, 2);
            fleet.bind("s", 0, 0, Some(100));
            let mut cfg = config(AffinityMode::Prefer);
            cfg.scope = scope;
            cfg.max_pending_prefill_tokens = Some(800);
            for seed in 0..6 {
                let pick = fleet.pick_seeded(Some("s"), cfg, Some(200), seed).unwrap();
                assert_ne!(
                    fleet.at(&pick),
                    (0, 0),
                    "{scope:?}: the owner rank is over the cap"
                );
                fleet.bind("s", 0, 0, Some(100));
                let fresh = fleet
                    .pick_seeded(Some(&format!("n{seed}")), cfg, Some(200), seed)
                    .unwrap();
                assert_ne!(fleet.at(&fresh), (0, 0));
            }
            if scope == Scope::EngineRank {
                // engine 0 sums 1000 < engine 1's 1000? equal: tie -> either;
                // make engine 1 heavier: the new session lands on engine 0 rank 1
                fleet.set(1, 0, 5_000, 2);
                for seed in 0..6 {
                    let fresh = fleet
                        .pick_seeded(Some(&format!("m{seed}")), cfg, Some(200), seed)
                        .unwrap();
                    assert_eq!(fleet.at(&fresh), (0, 1));
                }
            }
        }
    }

    /// Replay of the live 15n r2 P rank distribution: router P occupancy per
    /// (engine, rank) in the 9 non-empty snapshots of
    /// `experiment-results/2026-12-22/pd15n-best/infer-perf-r2/snap/`
    /// (07:31:21-07:32:30 UTC), each leg charged the r2 mean computed tokens
    /// (6.15K, INFER-PERF-r2 sec. 4). For every rank holding >= 3 legs, a
    /// session pinned there sends its next 68K-token leg (2K uncached). Under
    /// balanced (factor 4, gap 1024) a leg moves exactly when
    /// legs x 6.15K + 2K > 4 x 68K, i.e. from ranks with >= 45 legs, always to
    /// a rank holding fewer legs; prefer never moves.
    #[test]
    fn replay_r2_rank_distribution() {
        const SNAPSHOTS: [[[usize; 4]; 6]; 9] = [
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 98, 0, 63],
                [0, 0, 0, 0],
                [0, 82, 35, 0],
                [0, 0, 2, 15],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 98, 0, 43],
                [0, 0, 0, 0],
                [0, 56, 40, 0],
                [0, 0, 0, 13],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 97, 21, 29],
                [0, 0, 0, 0],
                [0, 34, 62, 0],
                [0, 0, 0, 11],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 96, 12, 14],
                [0, 0, 0, 0],
                [0, 19, 61, 0],
                [0, 0, 0, 8],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 95, 0, 14],
                [0, 1, 0, 0],
                [0, 11, 60, 0],
                [0, 0, 0, 7],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 95, 0, 13],
                [0, 1, 0, 0],
                [0, 11, 60, 0],
                [0, 0, 0, 7],
            ],
            [
                [0, 0, 11, 0],
                [0, 0, 0, 5],
                [19, 124, 0, 11],
                [0, 0, 30, 0],
                [0, 3, 54, 0],
                [0, 0, 22, 0],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 111, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 48, 0],
                [0, 0, 0, 0],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 104, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
        ];
        const PER_LEG: u64 = 6_150;
        const LEG: u64 = 68_000;
        let mut table = String::new();
        for scope in [Scope::Engine, Scope::Rank, Scope::EngineRank] {
            for (mode, factor) in [
                (AffinityMode::Prefer, 4.0),
                (AffinityMode::Balanced, 4.0),
                (AffinityMode::Balanced, 2.0),
                (AffinityMode::Balanced, 8.0),
            ] {
                let (mut hot, mut moved, mut moved_legs) = (0, 0, 0);
                for (shot, snapshot) in SNAPSHOTS.iter().enumerate() {
                    let mut fleet = Fleet::new(6, 4);
                    for (engine, ranks) in snapshot.iter().enumerate() {
                        for (rank, &legs) in ranks.iter().enumerate() {
                            fleet.set(engine, rank, legs as u64 * PER_LEG, legs);
                        }
                    }
                    for (engine, ranks) in snapshot.iter().enumerate() {
                        for (rank, &legs) in ranks.iter().enumerate() {
                            if legs < 3 {
                                continue;
                            }
                            hot += 1;
                            let session = format!("r2-{shot}-{engine}-{rank}");
                            fleet.bind(&session, engine, rank, Some(LEG - 2_000));
                            let mut cfg = config(mode);
                            cfg.scope = scope;
                            cfg.load_factor = factor;
                            cfg.dp_rank = DpRankPolicy::LeastInFlight;
                            let pick = fleet
                                .pick_seeded(Some(&session), cfg, Some(LEG), shot as u64)
                                .unwrap();
                            let at = fleet.at(&pick);
                            let owner = legs as u64 * PER_LEG + 2_000;
                            if at != (engine, rank) {
                                moved += 1;
                                moved_legs += legs;
                                let target = snapshot[at.0][at.1];
                                assert!(target < legs, "{scope:?} moved {legs} -> {target}");
                                assert_eq!(mode, AffinityMode::Balanced);
                                // the rule held against the chosen unit
                                let alt = match scope {
                                    Scope::Engine => snapshot[at.0].iter().sum::<usize>(),
                                    _ => target,
                                } as u64
                                    * PER_LEG
                                    + LEG;
                                let own = match scope {
                                    Scope::Engine => {
                                        snapshot[engine].iter().sum::<usize>() as u64 * PER_LEG
                                            + 2_000
                                    }
                                    _ => owner,
                                };
                                assert!(own as f64 > factor * alt as f64, "{scope:?} f{factor}");
                            } else if mode == AffinityMode::Balanced
                                && scope == Scope::EngineRank
                                && owner as f64 > factor * LEG as f64
                            {
                                // engine first: an engine with an idle rank always exists here
                                panic!("{scope:?} f{factor}: {legs} legs stayed");
                            }
                        }
                    }
                }
                table.push_str(&format!(
                    "{scope:?} {mode:?} factor {factor}: {moved}/{hot} hot ranks move (mean legs there {:.0})\n",
                    moved_legs as f64 / moved.max(1) as f64
                ));
            }
        }
        println!("SGLBAL_R2_REPLAY\n{table}");
    }

    /// Engine first: the alternative is the engine with the lower summed
    /// pending, even when another engine has an idle rank (sglang sums the
    /// ranks of an engine, engine_reported_load.rs:556-620).
    #[test]
    fn the_alternative_engine_is_chosen_by_its_summed_load() {
        let mut fleet = Fleet::new(3, 4);
        fleet.bind("s", 0, 0, Some(63_000));
        fleet.set(0, 0, 2_000_000, 50);
        // engine 1: rank 0 idle, the rest 100K each (300K); engine 2: 50K each (200K)
        for rank in 1..4 {
            fleet.set(1, rank, 100_000, 5);
        }
        for rank in 0..4 {
            fleet.set(2, rank, 50_000, 2);
        }
        for seed in 0..8 {
            let mut cfg = config(AffinityMode::Balanced);
            cfg.dp_rank = DpRankPolicy::LeastInFlight;
            fleet.bind("s", 0, 0, Some(63_000));
            let pick = fleet
                .pick_seeded(Some("s"), cfg, Some(65_000), seed)
                .unwrap();
            assert_eq!(fleet.at(&pick).0, 2, "move target = lighter engine by sum");
        }
    }

    /// The uncached estimate: prompt minus the previous prompt on the bound
    /// rank; a re-selection of the same leg (same length) is charged against
    /// the leg before; a prompt that did not grow is charged whole.
    #[test]
    fn owner_uncached_estimate_from_the_session_table() {
        let binding = |previous, last| SessionBinding {
            worker_url: String::new(),
            prompt_lens: (previous, last),
        };
        assert_eq!(owner_uncached(&binding(None, None), 500), 500);
        assert_eq!(owner_uncached(&binding(None, Some(400)), 500), 100);
        assert_eq!(owner_uncached(&binding(Some(300), Some(500)), 500), 200);
        assert_eq!(owner_uncached(&binding(None, Some(500)), 500), 500);
        assert_eq!(owner_uncached(&binding(Some(300), Some(400)), 450), 50);
        assert_eq!(owner_uncached(&binding(Some(300), Some(400)), 350), 350);
        let fleet = Fleet::new(1, 2);
        fleet.bind("s", 0, 1, Some(400));
        fleet.bind("s", 0, 1, Some(500));
        fleet.bind("s", 0, 1, Some(500));
        assert_eq!(
            fleet.sll.affinity_binding("s").unwrap().prompt_lens,
            (Some(400), Some(500))
        );
    }

    /// Through the real P/D selection and ledger: legs are charged their
    /// uncached estimate and released on finish / error / abort; a leg of
    /// unknown size makes its engine's pending unknown (no move, admission
    /// open). Off (`prefill_affinity: None`) the ledger and the pin are the
    /// old path's.
    #[test]
    fn ledger_charges_uncached_estimates_and_releases_them() {
        let manager = PdLoadManager::default();
        let p = prefill(2, 2);
        let d: Vec<Arc<dyn Worker>> = vec![Arc::new(DPAwareWorker::new(
            "http://d".into(),
            0,
            1,
            WorkerType::Decode,
        ))];
        let policy = StickyLeastLoadedPolicy::with_expiration_secs(3600);
        // separate D policy instance, as in production (one SLL table per stage)
        let decode_policy = StickyLeastLoadedPolicy::with_expiration_secs(3600);
        let admit = |session: &str, leg: Option<u64>, on: bool| {
            let headers = headers(Some(session));
            let mut ctx = context(&headers);
            ctx.prefill_affinity = on.then_some(PrefillAffinity {
                config: config(AffinityMode::Balanced),
                leg_tokens: leg,
                cache: None,
            });
            let (policy, decode_policy): (&dyn LoadBalancingPolicy, &dyn LoadBalancingPolicy) =
                (&policy, &decode_policy);
            manager
                .admit(|loads| select_pd_pair(loads, &p, &d, policy, decode_policy, &ctx))
                .unwrap()
        };
        let pending = |index: usize| {
            manager
                .snapshot()
                .get(&(Stage::Prefill, PdEndpoint::for_worker(p[index].as_ref())))
                .map_or((0, 0, 0), |s| {
                    (
                        s.prefill_requests,
                        s.active_prefill_tokens,
                        s.unknown_prefill_requests,
                    )
                })
        };
        let (s1, a) = admit("s", Some(1000), true);
        let rank = s1.prefill.worker_index;
        assert_eq!(s1.prefill.new_prefill_tokens, Some(1000));
        let (s2, b) = admit("s", Some(1500), true);
        assert_eq!(
            (s2.prefill.worker_index, s2.prefill.new_prefill_tokens),
            (rank, Some(500))
        );
        let (s3, c) = admit("s", None, true);
        assert_eq!(
            (s3.prefill.worker_index, s3.prefill.new_prefill_tokens),
            (rank, None)
        );
        assert_eq!(pending(rank), (3, 1500, 1));
        a.finish_prefill();
        assert_eq!(pending(rank), (2, 500, 1));
        b.release();
        drop(c);
        assert_eq!(pending(rank), (0, 0, 0));
        drop((a, b));
        assert!(manager.snapshot().is_empty());
        // off: the old path (SLL pin, unknown-size legs, no token charge)
        let (o1, x) = admit("t", Some(1000), false);
        let (o2, y) = admit("t", Some(1000), false);
        assert_eq!(o1.prefill.worker_index, o2.prefill.worker_index);
        assert_eq!(o1.prefill.new_prefill_tokens, None);
        assert_eq!(pending(o1.prefill.worker_index), (2, 0, 2));
        drop((x, y));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn intra_engine_prefill_charges_per_leg_and_releases_once() {
        let manager = PdLoadManager::default();
        let f = Fleet::new(1, 2);
        let d: Vec<Arc<dyn Worker>> = vec![Arc::new(DPAwareWorker::new(
            "http://d".into(),
            0,
            1,
            WorkerType::Decode,
        ))];
        let dp = StickyLeastLoadedPolicy::with_expiration_secs(3600);
        let mut cfg = config(AffinityMode::Prefer);
        cfg.scope = Scope::EngineRank;
        cfg.intra_engine = true;
        f.bind("warm", 0, 0, Some(9900));
        f.bind("cold", 0, 1, None);
        let admit = |session, tokens, deferred| {
            let hdr = headers(Some(session));
            let mut ctx = context(&hdr);
            ctx.prefill_affinity = Some(PrefillAffinity {
                config: cfg,
                leg_tokens: Some(tokens),
                cache: None,
            });
            let select = |l: &Loads| select_pd_pair(l, &f.workers, &d, &f.sll, &dp, &ctx);
            if deferred {
                manager.admit_deferred(select)
            } else {
                manager.admit(select)
            }
            .unwrap()
        };
        let (_, c) = admit("cold", 800, true);
        let (_, a) = admit("warm", 10000, true);
        let (_, b) = admit("warm", 10100, false);

        let work = |rank: usize| {
            manager
                .snapshot()
                .get(&(Stage::Prefill, f.endpoints[rank].clone()))
                .map_or(0, |l| l.prefill_work)
        };
        assert_eq!(work(0), 100 * 10000 + 100 * 10100);
        assert_eq!(work(1), 800 * 800);
        let (pick, leg) = admit("fresh", 1024, true);
        assert_eq!(pick.prefill.worker_index, 1); // more uncached tokens, less work
        drop(leg);
        b.finish_prefill();
        b.finish_prefill();
        assert_eq!(work(0), 100 * 10000);
        drop((a, b, c));
        assert!(manager.snapshot().is_empty());
    }

    #[test]
    fn intra_engine_prefill_only_moves_known_admissible_new_legs() {
        let mut f = Fleet::new(2, 4);
        for (rank, (pending, work, n)) in [
            (100, 900_000, 1),
            (150, 50_000, 8),
            (190, 100_000, 1),
            (500, 300_000, 1),
        ]
        .into_iter()
        .enumerate()
        {
            f.set(0, rank, pending, n);
            f.set(1, rank, 900, 1);
            let key = (Stage::Prefill, f.endpoints[rank].clone());
            f.loads.get_mut(&key).unwrap().prefill_work = work;
        }
        let parse = |switch: &str| {
            AffinityConfig::from_env(
                |key| match key {
                    MODE_ENV => Some("prefer".into()),
                    SCOPE_ENV => Some("engine_rank".into()),
                    "VLLM_ROUTER_PD_INTRA_ENGINE_BALANCE" => Some(switch.into()),
                    _ => None,
                },
                None,
            )
            .unwrap()
            .unwrap()
        };
        let mut on = parse("1");
        assert_eq!(f.at(&f.pick(None, parse("0"), Some(100)).unwrap()), (0, 0));
        assert_eq!(f.at(&f.pick(None, on, None).unwrap()), (0, 0));
        assert_eq!(f.at(&f.pick(Some("new"), on, Some(100)).unwrap()), (0, 1));
        f.bind("bound", 0, 2, Some(1000));
        assert_eq!(
            f.at(&f.pick(Some("bound"), on, Some(1100)).unwrap()),
            (0, 2)
        );
        on.max_pending_prefill_tokens = Some(150);
        assert_eq!(f.at(&f.pick(None, on, Some(100)).unwrap()), (0, 0));
    }

    #[test]
    fn intra_engine_migration_keeps_mooncake_credit_and_respects_two_to_one() {
        for (high, low, expected) in [(200, 100, 0), (201, 100, 1), (1, 0, 1), (0, 0, 0)] {
            let mut f = Fleet::new(2, 2);
            let mut cfg = config(AffinityMode::Balanced);
            cfg.scope = Scope::EngineRank;
            cfg.intra_engine = true;
            f.bind("s", 0, 0, Some(10_000));
            for (i, work) in [high, low].into_iter().enumerate() {
                let key = (Stage::Prefill, f.endpoints[i].clone());
                f.loads.entry(key).or_default().prefill_work = work;
            }
            let pick = f.pick(Some("s"), cfg, Some(10_128)).unwrap();
            assert_eq!(f.at(&pick), (0, expected));
            assert_eq!(f.bound("s"), Some((0, expected)));
            assert_eq!(pick.new_prefill_tokens, Some(128));
            assert_eq!(pick.prefill_work, 128 * 10_128);
            assert_eq!(pick.credited_prefix_tokens, Some(10_000));
        }
    }

    /// [PR46-FIX 12-24] Seeded replay of the P choice over random fleets, bindings and affinity / PADMIT
    /// settings (only fields that exist before PR 46). The digest was produced by this same test on the
    /// unpatched c8f629fa; with the intra-engine switch off (default) the patched choice must be identical.
    fn affinity_replay_digest() -> (usize, u64) {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(20261224);
        let mut out: Vec<u64> = Vec::new();
        for _round in 0..400 {
            let engines = rng.random_range(1..4usize);
            let ranks = rng.random_range(1..5usize);
            let mut f = Fleet::new(engines, ranks);
            for e in 0..engines {
                for r in 0..ranks {
                    if rng.random_bool(0.8) {
                        let pending = rng.random_range(0..400_000u64);
                        let legs = rng.random_range(0..6usize);
                        f.set(e, r, pending, legs);
                    }
                    if rng.random_bool(0.05) {
                        f.unknown(e, r);
                    }
                }
            }
            let mode = [AffinityMode::Prefer, AffinityMode::Balanced][rng.random_range(0..2usize)];
            let mut cfg = config(mode);
            cfg.scope = [Scope::Engine, Scope::Rank, Scope::EngineRank][rng.random_range(0..3usize)];
            cfg.load_factor = [1.5, 4.0, 8.0][rng.random_range(0..3usize)];
            cfg.max_pending_prefill_tokens = if rng.random_bool(0.5) {
                Some([120_000u64, 200_000, 400_000][rng.random_range(0..3usize)])
            } else {
                None
            };
            cfg.no_admissible = if rng.random_bool(0.8) {
                NoAdmissible::Keep
            } else {
                NoAdmissible::Reject
            };
            for _k in 0..4 {
                let session = format!("s{}", rng.random_range(0..3u32));
                if rng.random_bool(0.5) {
                    let e = rng.random_range(0..engines);
                    let r = rng.random_range(0..ranks);
                    let prompt = if rng.random_bool(0.8) {
                        Some(rng.random_range(1000..90_000u64))
                    } else {
                        None
                    };
                    f.bind(&session, e, r, prompt);
                }
                let leg = if rng.random_bool(0.9) {
                    Some(rng.random_range(1000..100_000u64))
                } else {
                    None
                };
                let sess = if rng.random_bool(0.9) {
                    Some(session.as_str())
                } else {
                    None
                };
                let seed = rng.random::<u64>();
                match f.pick_seeded(sess, cfg, leg, seed) {
                    Some(d) => {
                        out.push(d.worker_index as u64);
                        out.push(d.new_prefill_tokens.unwrap_or(u64::MAX));
                        out.push(u64::from(d.fallback_reason.is_some()));
                    }
                    None => out.push(u64::MAX - 1),
                }
                if let Some(s) = sess {
                    out.push(f.bound(s).map_or(u64::MAX, |(e, r)| (e * 16 + r) as u64));
                }
            }
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for x in &out {
            for b in x.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        (out.len(), h)
    }

    #[test]
    fn affinity_seeded_replay_golden() {
        let (n, h) = affinity_replay_digest();
        println!("AFFINITY_REPLAY values {n} digest {h:016x}");
        if let Ok(want) = std::env::var("AFFINITY_REPLAY_GOLDEN") {
            assert_eq!(format!("{h:016x}"), want);
        }
    }

    /// [PR46-FIX] Sets the PR 46 work ledger of (engine, rank).
    fn set_work(f: &mut Fleet, engine: usize, rank: usize, work: u128) {
        let key = (Stage::Prefill, f.endpoints[f.index(engine, rank)].clone());
        f.loads.entry(key).or_default().prefill_work = work;
    }

    #[test]
    fn intra_engine_fix_padmit_overflow_still_leaves_the_engine() {
        // Owner engine over the PADMIT cap on every rank: the bound session
        // overflows to the other engine with the switch on too; the switch
        // then only picks the rank inside that engine (admitted siblings).
        for on in [false, true] {
            let mut f = Fleet::new(2, 2);
            f.set(0, 0, 500, 1);
            f.set(0, 1, 400, 1);
            f.set(1, 0, 10, 1);
            f.set(1, 1, 20, 1);
            set_work(&mut f, 1, 0, 100);
            set_work(&mut f, 1, 1, 50);
            for mode in [AffinityMode::Prefer, AffinityMode::Balanced] {
                let mut cfg = config(mode);
                cfg.scope = Scope::EngineRank;
                cfg.load_factor = 8.0;
                cfg.max_pending_prefill_tokens = Some(300);
                cfg.intra_engine = on;
                f.bind("s", 0, 0, Some(1000));
                let pick = f.pick(Some("s"), cfg, Some(1100)).unwrap();
                let want = if on { (1, 1) } else { (1, 0) };
                assert_eq!(f.at(&pick), want, "on={on} mode={mode:?}");
                assert_eq!(f.bound("s"), Some(want));
                assert_eq!(pick.new_prefill_tokens, Some(1100));
                // A sibling over the cap is never chosen inside the new engine.
                let mut g = Fleet::new(2, 2);
                g.set(0, 0, 500, 1);
                g.set(0, 1, 400, 1);
                g.set(1, 0, 10, 1);
                g.set(1, 1, 300, 1);
                set_work(&mut g, 1, 0, 100);
                set_work(&mut g, 1, 1, 0);
                g.bind("s", 0, 0, Some(1000));
                assert_eq!(g.at(&g.pick(Some("s"), cfg, Some(1100)).unwrap()), (1, 0));
            }
        }
    }

    #[test]
    fn intra_engine_fix_balanced_move_still_leaves_the_engine() {
        // SGLBAL LF8: owner 2.0M pending vs an idle engine -> the balanced
        // cross-engine move happens with the switch on (PR 46 as posted
        // returned early and kept the session on its owner).
        for on in [false, true] {
            let mut f = Fleet::new(2, 2);
            f.set(0, 0, 2_000_000, 4);
            f.set(0, 1, 2_000_000, 4);
            f.set(1, 0, 0, 0);
            f.set(1, 1, 0, 0);
            set_work(&mut f, 0, 0, 10);
            set_work(&mut f, 0, 1, 1000);
            let mut cfg = config(AffinityMode::Balanced);
            cfg.scope = Scope::EngineRank;
            cfg.load_factor = 8.0;
            cfg.intra_engine = on;
            f.bind("s", 0, 0, Some(9000));
            let pick = f.pick(Some("s"), cfg, Some(10_000)).unwrap();
            assert_eq!(f.at(&pick).0, 1, "on={on}");
            assert_eq!(f.bound("s").unwrap().0, 1);
            assert_eq!(pick.new_prefill_tokens, Some(10_000));
            assert_eq!(pick.fallback_reason, Some("prefill_affinity_rebound"));
        }
    }

    #[test]
    fn intra_engine_fix_rank_balance_inside_the_kept_engine() {
        // The policy keeps the owner's engine (Prefer: session_primary;
        // Balanced: balanced_keep); the switch then moves the leg to the
        // lighter sibling at > 2:1 work, with the session estimate kept.
        for mode in [AffinityMode::Prefer, AffinityMode::Balanced] {
            for on in [false, true] {
                let mut f = Fleet::new(2, 2);
                f.set(0, 0, 5000, 2);
                f.set(0, 1, 1000, 1);
                f.set(1, 0, 4000, 1);
                f.set(1, 1, 4000, 1);
                set_work(&mut f, 0, 0, 300);
                set_work(&mut f, 0, 1, 100);
                set_work(&mut f, 1, 0, 50);
                set_work(&mut f, 1, 1, 50);
                let mut cfg = config(mode);
                cfg.scope = Scope::EngineRank;
                cfg.load_factor = 8.0;
                cfg.intra_engine = on;
                f.bind("s", 0, 0, Some(9000));
                let pick = f.pick(Some("s"), cfg, Some(10_000)).unwrap();
                let want = if on { (0, 1) } else { (0, 0) };
                assert_eq!(f.at(&pick), want, "on={on} mode={mode:?}");
                assert_eq!(f.bound("s"), Some(want));
                assert_eq!(pick.new_prefill_tokens, Some(1000));
                // Exactly 2:1 stays.
                set_work(&mut f, 0, 0, 200);
                f.bind("s", 0, 0, Some(9000));
                assert_eq!(f.at(&f.pick(Some("s"), cfg, Some(10_000)).unwrap()), (0, 0));
            }
        }
    }

    #[test]
    fn intra_engine_fix_switch_off_matches_unpatched_replay() {
        assert!(!config(AffinityMode::Balanced).intra_engine);
        let (n, h) = affinity_replay_digest();
        println!("AFFINITY_REPLAY values {n} digest {h:016x}");
        assert_eq!((n, format!("{h:016x}")), (GOLDEN_N, GOLDEN_H.to_owned()));
    }

    const GOLDEN_N: usize = 6165; // [PR46-FIX] affinity_seeded_replay_golden on the unpatched c8f629fa (fix/base_replay.log)
    const GOLDEN_H: &str = "4c6a3c28eddf6810";

    /// [ROUTER-V2] Cost model on: the ledger charge is the leg's cost in
    /// eq-tokens (owner: its growth on the local prefix; elsewhere the
    /// measured shares of the previous prompt), off it is the token count.
    #[test]
    fn cost_model_charges_eq_tokens_and_off_keeps_tokens() {
        let fleet = Fleet::new(2, 1);
        fleet.bind("s", 0, 0, Some(80_000));
        let mut on = config(AffinityMode::Prefer);
        on.cost = Some(crate::routers::http::pd_prefill_cost::CostModel::default());
        let off = config(AffinityMode::Prefer);
        let pick_off = fleet.pick(Some("s"), off, Some(82_000)).unwrap();
        assert_eq!(pick_off.new_prefill_tokens, Some(2_000));
        fleet.bind("t", 0, 0, Some(80_000));
        let pick_on = fleet.pick(Some("t"), on, Some(82_000)).unwrap();
        assert_eq!(fleet.at(&pick_on), (0, 0));
        // 1625 + 2000 + 8.75 * 2000 * 81000 / 1e6
        assert_eq!(pick_on.new_prefill_tokens, Some(5_043));
        // a new session is cold everywhere
        let cold = fleet.pick(Some("new"), on, Some(10_000)).unwrap();
        assert_eq!(cold.new_prefill_tokens, Some(1625 + 10_000 + 438));
    }

    /// [ROUTER-V2] Balanced: token counts never move a session whose owner
    /// holds many small legs (each a few hundred tokens) -- their pending
    /// tokens look small; the cost model sees the per-leg overhead and moves
    /// it, its alternative charged the Store / shared-prefix split.
    #[test]
    fn cost_model_sees_the_overhead_of_many_small_legs() {
        let mut fleet = Fleet::new(2, 1);
        let mut base = config(AffinityMode::Balanced);
        base.load_factor = 2.0;
        base.load_gap = Some(1024);
        // owner: 60 small legs of 300 tokens (18K tokens; ~128K eq-tokens)
        fleet.set(0, 0, 18_000, 60);
        // alternative: 2 big cold legs (30K tokens)
        fleet.set(1, 0, 30_000, 2);
        fleet.bind("s", 0, 0, Some(80_000));
        let off = fleet.pick(Some("s"), base, Some(80_500)).unwrap();
        assert_eq!(fleet.at(&off), (0, 0), "tokens: 18.5K owner vs 110.5K alternative keeps");
        // the same ledger in eq-tokens (what the cost model would have charged)
        let model = crate::routers::http::pd_prefill_cost::CostModel::default();
        let small = model.cost(crate::routers::http::pd_prefill_cost::Split {
            local: 80_000,
            store: 0,
            miss: 300,
        });
        let big = model.cost(crate::routers::http::pd_prefill_cost::Split::cold(15_000));
        fleet.set(0, 0, 60 * small, 60);
        fleet.set(1, 0, 2 * big, 2);
        let mut on = base;
        on.cost = Some(model);
        fleet.bind("t", 0, 0, Some(80_000));
        let pick = fleet.pick(Some("t"), on, Some(80_500)).unwrap();
        assert_eq!(fleet.at(&pick), (1, 0), "eq-tokens: the busy owner moves");
        assert_eq!(pick.fallback_reason, Some("prefill_affinity_rebound"));
        // charged the other-rank split: 0.67 / 0.21 of the 80K prefix cached
        let split = model.other_split(80_500, Some(80_000));
        assert_eq!(pick.new_prefill_tokens, Some(model.cost(split)));
    }

    /// [ROUTER-V2] With the exact KV index, a rank's charge uses what the
    /// index says it holds (local / Store), not the session estimate; off
    /// (no cost model) the index is not consulted.
    #[test]
    fn cost_model_uses_the_exact_index_split() {
        use crate::routers::http::pd_prefill_cost::{CostModel, Split};
        let mut fleet = Fleet::new(2, 1);
        let model = CostModel::default();
        let mut on = config(AffinityMode::Prefer);
        on.cost = Some(model);
        let url = |e: usize| fleet.workers[fleet.index(e, 0)].url().to_owned();
        let cache: std::collections::HashMap<String, (u64, u64)> =
            [(url(0), (60_000, 10_000)), (url(1), (0, 70_000))].into_iter().collect();
        fleet.cache = Some(Arc::new(cache));
        fleet.bind("s", 0, 0, Some(80_000));
        let pick = fleet.pick(Some("s"), on, Some(82_000)).unwrap();
        assert_eq!(fleet.at(&pick), (0, 0));
        let want = model.cost(Split { local: 60_000, store: 10_000, miss: 12_000 });
        assert_eq!(pick.new_prefill_tokens, Some(want), "the owner pays its real misses");
        // a new session lands with the split of the rank it went to
        let cold = fleet.pick(Some("n"), on, Some(82_000)).unwrap();
        let (e, _) = fleet.at(&cold);
        let want = if e == 0 {
            model.cost(Split { local: 60_000, store: 10_000, miss: 12_000 })
        } else {
            model.cost(Split { local: 0, store: 70_000, miss: 12_000 })
        };
        assert_eq!(cold.new_prefill_tokens, Some(want));
        // cost model off: the token charge of before, index ignored
        fleet.bind("t", 0, 0, Some(80_000));
        let off = fleet.pick(Some("t"), config(AffinityMode::Prefer), Some(82_000)).unwrap();
        assert_eq!(off.new_prefill_tokens, Some(2_000));
    }
}
