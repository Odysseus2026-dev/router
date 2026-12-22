//! [KVBAL] Simulation of the Decode choice after Prefill over many DEP
//! engines, through the real selection code (`select_decode_stage_long`:
//! the jwmc2.3 long-context placement, the prefix-aware Dynamo cost, the KV
//! balance and kv_aware's rotating ties) against a ledger kept like the P/D
//! ledger (prompt blocks of the committed legs per (engine, rank)).
//!
//! Model (deliberately placement-independent, so every arm sees the very
//! same request timeline): agent sessions replay trajectories of
//! (prompt tokens, generated tokens) turns; a D leg lasts `gen x step_secs`;
//! the next turn arrives `prefill_secs + Exp(tool_mean_secs)` after the leg
//! finished; a finished session is replaced by a new one. The session's
//! previous D rank holds its previous prompt + output in its prefix cache
//! (the prefix table's view; no eviction). KV actually held by a leg =
//! prompt + the generated tokens so far (linear in time); the router sees
//! the prompt only. Sampled every `sample_secs` after `warmup_secs`.
//!
//! `cargo test --release --lib --features cpu,ready -- --ignored
//! kvbal_sim_report --nocapture` prints the 22 x DP8 report; the small
//! version runs in every test pass and checks the direction.

use super::pd_decode_bucket::{LongMode, LongRequest, PdTuning, PdTuningParams};
use super::pd_decode_kvbal::{KvBalanceParams, KvBalanceRequest};
use super::pd_decode_prefix::DecodePrefixScores;
use super::pd_router::select_decode_stage_long;
use super::pd_types::{Loads, PdEndpoint, PdRequestContext, Stage};
use crate::core::{DPAwareWorker, Worker, WorkerType};
use crate::policies::KvAwarePolicy;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

const BLOCK: u64 = 64;
const LONG_CTX: u64 = 120_000;

#[derive(Debug, Clone)]
struct SimConfig {
    engines: usize,
    dp: usize,
    sessions: usize,
    sim_secs: f64,
    warmup_secs: f64,
    sample_secs: f64,
    step_secs: f64,
    prefill_secs: f64,
    tool_mean_secs: f64,
    capacity_tokens: u64,
    seed: u64,
}

#[derive(Debug, Clone)]
struct Arm {
    name: String,
    prefix: bool,
    /// `bucket` with this many long engines.
    bucket: Option<u64>,
    /// (alpha, beta).
    balance: Option<(f64, f64)>,
    rank_ref: super::pd_decode_kvbal::RankRef,
}

/// Trajectories of (prompt tokens, generated tokens) turns.
#[derive(Debug, Clone)]
pub(super) struct Trace {
    name: String,
    trajs: Vec<Vec<(u64, u64)>>,
}

impl Trace {
    fn stats(&self) -> (usize, f64, u64, f64) {
        let turns: Vec<&(u64, u64)> = self.trajs.iter().flatten().collect();
        let n = turns.len();
        let mean_p = turns.iter().map(|t| t.0 as f64).sum::<f64>() / n as f64;
        let max_p = turns.iter().map(|t| t.0).max().unwrap_or(0);
        let mean_g = turns.iter().map(|t| t.1 as f64).sum::<f64>() / n as f64;
        (n, mean_p, max_p, mean_g)
    }

    /// Share of the KV x time held by legs of at least `LONG_CTX` tokens.
    fn long_kv_share(&self) -> f64 {
        let (mut long, mut all) = (0.0, 0.0);
        for &(p, g) in self.trajs.iter().flatten() {
            let w = p as f64 * g.max(1) as f64;
            all += w;
            if p >= LONG_CTX {
                long += w;
            }
        }
        long / all
    }

    /// Synthetic agent trajectories: prompts grow linearly from 4-40k to
    /// 60-192k over 1-40 turns (mean ~72k, max 192k); outputs log-normal
    /// (median 300, capped 32k).
    fn synthetic(n: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let trajs = (0..n)
            .map(|_| {
                let turns = rng.random_range(1..=40usize);
                let start = rng.random_range(4_000..40_000u64);
                let end = rng.random_range(60_000..=192_000u64);
                (0..turns)
                    .map(|k| {
                        let p = if turns == 1 {
                            rng.random_range(start..=end)
                        } else {
                            start + (end - start) * k as u64 / (turns as u64 - 1)
                        };
                        let z: f64 = (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0;
                        let g = (300.0 * (1.8 * z).exp()).clamp(1.0, 32_000.0) as u64;
                        (p, g)
                    })
                    .collect()
            })
            .collect();
        Self {
            name: "synthetic 72k-mean/192k-max".into(),
            trajs,
        }
    }

    /// `traj \t turn \t prompt \t gen` rows (satbench export).
    fn from_tsv(path: &str) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        let mut trajs: Vec<Vec<(u64, u64)>> = Vec::new();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<u64> = line.split('\t').filter_map(|x| x.parse().ok()).collect();
            if f.len() != 4 {
                continue;
            }
            let t = f[0] as usize;
            if trajs.len() <= t {
                trajs.resize(t + 1, Vec::new());
            }
            trajs[t].push((f[2], f[3]));
        }
        trajs.retain(|t| !t.is_empty());
        Some(Self {
            name: format!("satbench workload16n ({path})"),
            trajs,
        })
    }
}

#[derive(Debug, Default, Clone)]
struct Report {
    legs: usize,
    inflight_per_rank: f64,
    /// Per-engine max/mean of the router-view committed KV: mean, p95.
    router_ratio: (f64, f64),
    /// Per-engine max/mean of the actual KV (prompt + generated so far).
    actual_ratio: (f64, f64),
    /// Busiest engine's mean rank KV over the pool's (actual).
    engine_spread: f64,
    /// 1 - sum mean / sum max (actual): rank time idle at the lockstep sync
    /// if attention time is linear in a rank's KV.
    lockstep_idle: f64,
    /// Highest rank KV / capacity (actual), mean over samples of the max.
    peak_rank_fill: f64,
    /// Engines holding a leg of at least `LONG_CTX` tokens (mean).
    engines_with_long: f64,
    /// Mean over engines of the longest context (k tokens).
    max_ctx_k: f64,
    prefix_hits: f64,
    /// Placements whose router-view KV + request exceeds the capacity.
    overflow: usize,
    /// ... while another rank had room.
    overflow_avoidable: usize,
    changed: usize,
    guard: usize,
}

struct Leg {
    endpoint: usize,
    engine: usize,
    blocks: u64,
    prompt: u64,
    gen: u64,
    start: f64,
    end: f64,
    _lease: super::pd_decode_bucket::DecodeLegLease,
}

struct Session {
    traj: usize,
    turn: usize,
    last: Option<(usize, u64)>,
}

#[derive(PartialEq, PartialOrd)]
struct Time(f64);
impl Eq for Time {}
impl Ord for Time {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

enum Event {
    Arrive(usize),
    Finish(usize),
}

fn context() -> PdRequestContext<'static> {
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

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn p95(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() as f64 * 0.95) as usize).min(v.len() - 1)]
}

fn run(cfg: &SimConfig, trace: &Trace, arm: &Arm) -> Report {
    let urls: Vec<String> = (0..cfg.engines).map(|e| format!("http://d{e}")).collect();
    let workers: Vec<Arc<dyn Worker>> = urls
        .iter()
        .flat_map(|url| {
            (0..cfg.dp).map(move |rank| {
                Arc::new(DPAwareWorker::new(
                    url.clone(),
                    rank,
                    cfg.dp,
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
        })
        .collect();
    let endpoints: Vec<PdEndpoint> = workers
        .iter()
        .map(|w| PdEndpoint::for_worker(w.as_ref()))
        .collect();
    let index: HashMap<PdEndpoint, usize> = endpoints
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, e)| (e, i))
        .collect();
    let policy = KvAwarePolicy::default();
    let params = PdTuningParams {
        prefix_aware: arm.prefix,
        long_mode: if arm.bucket.is_some() {
            LongMode::Bucket
        } else {
            LongMode::Off
        },
        long_ctx_tokens: LONG_CTX,
        long_engines: arm.bucket.or(Some(3)),
        kv_balance: KvBalanceParams {
            enabled: arm.balance.is_some(),
            alpha: arm.balance.map_or(1.0, |b| b.0),
            beta: arm.balance.map_or(1.0, |b| b.1),
            rank_ref: arm.rank_ref,
            ..Default::default()
        },
        ..Default::default()
    };
    let tuning = PdTuning::new(
        params.clone(),
        BLOCK as usize,
        Some(cfg.capacity_tokens / BLOCK),
        None,
    );
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut events: BinaryHeap<Reverse<(Time, u64, usize, bool)>> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut push = |events: &mut BinaryHeap<_>, t: f64, ev: Event| {
        seq += 1;
        let (id, finish) = match ev {
            Event::Arrive(s) => (s, false),
            Event::Finish(l) => (l, true),
        };
        events.push(Reverse((Time(t), seq, id, finish)));
    };
    let mut sessions: Vec<Session> = Vec::new();
    for s in 0..cfg.sessions {
        sessions.push(Session {
            traj: rng.random_range(0..trace.trajs.len()),
            // join mid-trajectory so the start is not all short prompts
            turn: 0,
            last: None,
        });
        let traj = &trace.trajs[sessions[s].traj];
        sessions[s].turn = rng.random_range(0..traj.len());
        let at = rng.random::<f64>() * 60.0;
        push(&mut events, at, Event::Arrive(s));
    }
    let mut loads = Loads::new();
    let mut legs: HashMap<usize, Leg> = HashMap::new();
    let mut next_leg = 0usize;
    let mut leg_session: HashMap<usize, usize> = HashMap::new();
    let mut report = Report::default();
    let (mut hits, mut continuations) = (0usize, 0usize);
    let mut next_sample = cfg.warmup_secs;
    let (mut router_r, mut actual_r, mut spread, mut idle, mut fill, mut with_long, mut max_ctx) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut inflight = vec![];
    let committed = |loads: &Loads, i: usize| {
        loads
            .get(&(Stage::Decode, endpoints[i].clone()))
            .map_or(0, |l| l.decode_blocks * BLOCK)
    };
    while let Some(Reverse((Time(t), _, id, finish))) = events.pop() {
        if t > cfg.sim_secs {
            break;
        }
        while next_sample <= t {
            // per-rank actual KV and per-engine longest context
            let ranks = endpoints.len();
            let mut actual = vec![0f64; ranks];
            let mut longest = vec![0f64; cfg.engines];
            for leg in legs.values() {
                let progress = ((next_sample - leg.start) / (leg.end - leg.start)).clamp(0.0, 1.0);
                let kv = leg.prompt as f64 + leg.gen as f64 * progress;
                actual[leg.endpoint] += kv;
                longest[leg.engine] = longest[leg.engine].max(kv);
            }
            let pool = mean(&actual);
            let (mut sum_mean, mut sum_max, mut busiest) = (0.0, 0.0, 0.0f64);
            for e in 0..cfg.engines {
                let a = &actual[e * cfg.dp..(e + 1) * cfg.dp];
                let r: Vec<f64> = (e * cfg.dp..(e + 1) * cfg.dp)
                    .map(|i| committed(&loads, i) as f64)
                    .collect();
                let (am, ax) = (mean(a), a.iter().copied().fold(0.0, f64::max));
                let (rm, rx) = (mean(&r), r.iter().copied().fold(0.0, f64::max));
                if am > 0.0 {
                    actual_r.push(ax / am);
                }
                if rm > 0.0 {
                    router_r.push(rx / rm);
                }
                sum_mean += am;
                sum_max += ax;
                busiest = busiest.max(am);
            }
            if pool > 0.0 {
                spread.push(busiest / pool);
            }
            if sum_max > 0.0 {
                idle.push(1.0 - sum_mean / sum_max);
            }
            fill.push(actual.iter().copied().fold(0.0, f64::max) / cfg.capacity_tokens as f64);
            with_long.push(longest.iter().filter(|&&l| l >= LONG_CTX as f64).count() as f64);
            max_ctx.push(mean(&longest) / 1000.0);
            inflight.push(legs.len() as f64 / ranks as f64);
            next_sample += cfg.sample_secs;
        }
        if finish {
            let leg = legs.remove(&id).expect("live leg");
            let key = (Stage::Decode, endpoints[leg.endpoint].clone());
            let load = loads.get_mut(&key).unwrap();
            load.active_decode_requests -= 1;
            load.decode_blocks -= leg.blocks;
            if load.active_decode_requests == 0 {
                loads.remove(&key);
            }
            let s = leg_session.remove(&id).unwrap();
            let session = &mut sessions[s];
            session.last = Some((leg.endpoint, leg.prompt + leg.gen));
            session.turn += 1;
            let tool = -cfg.tool_mean_secs * (1.0 - rng.random::<f64>()).ln();
            if session.turn >= trace.trajs[session.traj].len() {
                *session = Session {
                    traj: rng.random_range(0..trace.trajs.len()),
                    turn: 0,
                    last: None,
                };
                push(&mut events, t + tool, Event::Arrive(s));
            } else {
                push(&mut events, t + cfg.prefill_secs + tool, Event::Arrive(s));
            }
            continue;
        }
        // a turn arrives: choose its D
        let s = id;
        let (prompt, gen) = trace.trajs[sessions[s].traj][sessions[s].turn];
        let request_blocks = prompt.div_ceil(BLOCK);
        let prefix = arm.prefix.then(|| DecodePrefixScores {
            request_blocks,
            overlap_blocks: sessions[s]
                .last
                .map(|(rank, cached)| {
                    (
                        endpoints[rank].clone(),
                        (cached / BLOCK).min(prompt / BLOCK),
                    )
                })
                .into_iter()
                .collect(),
            overlap_score_credit: 1.0,
            active_request_weight: 0.0,
        });
        let long = arm.bucket.map(|_| LongRequest {
            tuning: tuning.clone(),
            view: tuning.engine_view(LONG_CTX),
            params: params.clone(),
            universe: urls.clone(),
            prompt_tokens: prompt,
            request_blocks,
        });
        let balance = KvBalanceRequest::new(
            &params.kv_balance,
            BLOCK,
            request_blocks,
            tuning.capacity_tokens(),
        );
        let decision = select_decode_stage_long(
            &loads,
            &workers,
            &policy,
            &context(),
            prefix.as_ref(),
            long.as_ref(),
            balance.as_ref(),
        )
        .expect("a decode");
        let chosen = index[&decision.endpoint];
        if t >= cfg.warmup_secs {
            report.legs += 1;
            let after = committed(&loads, chosen) + request_blocks * BLOCK;
            if after > cfg.capacity_tokens {
                report.overflow += 1;
                if (0..endpoints.len())
                    .any(|i| committed(&loads, i) + request_blocks * BLOCK <= cfg.capacity_tokens)
                {
                    report.overflow_avoidable += 1;
                }
            }
            if let Some((last, _)) = sessions[s].last {
                continuations += 1;
                hits += usize::from(last == chosen);
            }
            if balance.is_some() && arm.bucket.is_none() {
                // the base cost's choice class (as the balance's outcome)
                let base_min = workers
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        let l = loads
                            .get(&(Stage::Decode, endpoints[i].clone()))
                            .copied()
                            .unwrap_or_default();
                        match &prefix {
                            Some(p) => {
                                p.cost(&endpoints[i], l.decode_blocks, l.occupancy(Stage::Decode))
                            }
                            None => (l.occupancy(Stage::Decode) + 1) as f64,
                        }
                    })
                    .collect::<Vec<_>>();
                let min = base_min.iter().copied().fold(f64::INFINITY, f64::min);
                if (base_min[chosen] - min).abs() > 1e-9 {
                    if base_min.iter().enumerate().any(|(i, b)| {
                        (*b - min).abs() <= 1e-9
                            && committed(&loads, i) + request_blocks * BLOCK <= cfg.capacity_tokens
                    }) {
                        report.changed += 1;
                    } else {
                        report.guard += 1;
                    }
                }
            }
        }
        let load = loads
            .entry((Stage::Decode, decision.endpoint.clone()))
            .or_default();
        load.active_decode_requests += 1;
        load.decode_blocks += request_blocks;
        let dur = gen.max(1) as f64 * cfg.step_secs;
        let leg_id = next_leg;
        next_leg += 1;
        legs.insert(
            leg_id,
            Leg {
                endpoint: chosen,
                engine: chosen / cfg.dp,
                blocks: request_blocks,
                prompt,
                gen,
                start: t,
                end: t + dur,
                _lease: tuning.record_leg(&decision.endpoint.http_url, prompt),
            },
        );
        leg_session.insert(leg_id, s);
        push(&mut events, t + dur, Event::Finish(leg_id));
    }
    report.inflight_per_rank = mean(&inflight);
    report.router_ratio = (mean(&router_r), p95(&mut router_r.clone()));
    report.actual_ratio = (mean(&actual_r), p95(&mut actual_r.clone()));
    report.engine_spread = mean(&spread);
    report.lockstep_idle = mean(&idle);
    report.peak_rank_fill = mean(&fill);
    report.engines_with_long = mean(&with_long);
    report.max_ctx_k = mean(&max_ctx);
    report.prefix_hits = hits as f64 / continuations.max(1) as f64;
    report
}

fn arms(bucket_k: u64, balance: (f64, f64)) -> Vec<Arm> {
    let arm = |name: &str, prefix, bucket, balance| Arm {
        name: name.into(),
        prefix,
        bucket,
        balance,
        rank_ref: super::pd_decode_kvbal::RankRef::Max,
    };
    vec![
        arm("legs-only (prefix off)", false, None, None),
        arm("off (prefix-aware)", true, None, None),
        arm("bucket only", true, Some(bucket_k), None),
        arm("balance only", true, None, Some(balance)),
        arm("bucket + balance", true, Some(bucket_k), Some(balance)),
    ]
}

fn header(cfg: &SimConfig, trace: &Trace, bucket_k: u64) -> String {
    let (n, mean_p, max_p, mean_g) = trace.stats();
    format!(
        "trace {}: {} trajs, {n} turns, prompt mean {:.0} max {max_p}, gen mean {:.0}; long (>= {LONG_CTX}) KV share {:.2}\n\
         sim: {} D engines x DP{}, {} sessions, {:.0} s ({:.0} s warmup), step {} s, capacity {} tokens/rank, bucket k = {bucket_k}\n",
        trace.name,
        trace.trajs.len(),
        mean_p,
        mean_g,
        trace.long_kv_share(),
        cfg.engines,
        cfg.dp,
        cfg.sessions,
        cfg.sim_secs,
        cfg.warmup_secs,
        cfg.step_secs,
        cfg.capacity_tokens
    )
}

fn row(arm: &Arm, r: &Report) -> String {
    format!(
        "| {:<24} | {:>6} | {:>5.1} | {:.3} / {:.3} | {:.3} / {:.3} | {:.3} | {:.3} | {:.3} | {:>5.1} | {:>5.1} | {:.3} | {:>4} ({:>4}) | {:>5} | {:>4} |",
        arm.name,
        r.legs,
        r.inflight_per_rank,
        r.router_ratio.0,
        r.router_ratio.1,
        r.actual_ratio.0,
        r.actual_ratio.1,
        r.engine_spread,
        r.lockstep_idle,
        r.peak_rank_fill,
        r.engines_with_long,
        r.max_ctx_k,
        r.prefix_hits,
        r.overflow,
        r.overflow_avoidable,
        r.changed,
        r.guard,
    )
}

const TABLE_HEAD: &str = "| arm | legs | legs/rank | router max/mean (mean / p95) | actual max/mean (mean / p95) | busiest engine / pool | lockstep idle | peak rank fill | engines w/ long | mean longest ctx k | prefix hit | overflow (avoidable) | changed | guard |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|";

fn bucket_k(trace: &Trace, engines: usize) -> u64 {
    ((trace.long_kv_share() * engines as f64).round() as u64).clamp(1, engines as u64 / 2)
}

/// Small version: 6 DEP4 engines; checks the direction only.
#[test]
fn kvbal_sim_small_balance_lowers_rank_imbalance_and_bucket_isolates_long() {
    let cfg = SimConfig {
        engines: 6,
        dp: 4,
        sessions: 650,
        sim_secs: 900.0,
        warmup_secs: 300.0,
        sample_secs: 10.0,
        step_secs: 0.04,
        prefill_secs: 2.0,
        tool_mean_secs: 3.0,
        capacity_tokens: 3_000_000,
        seed: 11,
    };
    let trace = Trace::synthetic(400, 5);
    let k = bucket_k(&trace, cfg.engines);
    let results: Vec<(Arm, Report)> = arms(k, (0.5, 0.5))
        .into_iter()
        .map(|arm| {
            let r = run(&cfg, &trace, &arm);
            (arm, r)
        })
        .collect();
    let text: Vec<String> = results.iter().map(|(a, r)| row(a, r)).collect();
    eprintln!(
        "{}{TABLE_HEAD}\n{}",
        header(&cfg, &trace, k),
        text.join("\n")
    );
    let r = |name: &str| &results.iter().find(|(a, _)| a.name == name).unwrap().1;
    let off = r("off (prefix-aware)");
    let bal = r("balance only");
    let bucket = r("bucket only");
    let both = r("bucket + balance");
    // same timeline in every arm
    assert!(results.iter().all(|(_, x)| x.legs == off.legs));
    assert!(
        bal.router_ratio.0 < off.router_ratio.0,
        "{bal:?} vs {off:?}"
    );
    assert!(bal.actual_ratio.0 < off.actual_ratio.0);
    assert!(both.router_ratio.0 < bucket.router_ratio.0);
    // the guard: never an avoidable overflow while the balance is on
    assert_eq!(bal.overflow_avoidable, 0);
    assert_eq!(both.overflow_avoidable, 0);
    // bucket keeps long legs on fewer engines
    assert!(bucket.engines_with_long < off.engines_with_long);
}

/// The 22 x DP8 report (release build): off / bucket only / balance only /
/// both, synthetic and satbench traces, and a weight sweep.
#[test]
#[ignore]
fn kvbal_sim_report() {
    // 143n-like target (host-path 12-21 section 10): 22 D DEP8 engines, ~38
    // legs per rank, decode step ~0.1-0.13 s; capacity per rank assumed.
    let cfg = SimConfig {
        engines: 22,
        dp: 8,
        sessions: std::env::var("KVBAL_SIM_SESSIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6900),
        sim_secs: 3000.0,
        warmup_secs: 900.0,
        sample_secs: 10.0,
        step_secs: 0.115,
        prefill_secs: 3.0,
        tool_mean_secs: 3.0,
        capacity_tokens: std::env::var("KVBAL_SIM_CAPACITY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4_000_000),
        seed: 21,
    };
    let only_synthetic = std::env::var("KVBAL_SIM_SYNTHETIC_ONLY").is_ok_and(|v| v == "1");
    let sweep = !std::env::var("KVBAL_SIM_SWEEP").is_ok_and(|v| v == "0");
    let mut traces = vec![Trace::synthetic(4000, 5)];
    let tsv = std::env::var("KVBAL_SATBENCH_TSV").unwrap_or_else(|_| {
        "/mnt/pvc/jw/work/router-kvbal-20261221/data/satbench_turns.tsv".into()
    });
    if let Some(trace) = Trace::from_tsv(&tsv).filter(|_| !only_synthetic) {
        traces.push(trace);
    }
    let mut out = String::new();
    for trace in &traces {
        let k = bucket_k(trace, cfg.engines);
        out += &format!("\n{}{TABLE_HEAD}\n", header(&cfg, trace, k));
        let mut list = arms(k, (0.5, 0.5));
        list.push(Arm {
            name: "balance a1 (no bucket)".into(),
            prefix: true,
            bucket: None,
            balance: Some((1.0, 0.5)),
            rank_ref: super::pd_decode_kvbal::RankRef::Max,
        });
        list.push(Arm {
            name: "bucket + balance a1".into(),
            prefix: true,
            bucket: Some(k),
            balance: Some((1.0, 0.5)),
            rank_ref: super::pd_decode_kvbal::RankRef::Max,
        });
        for arm in list {
            out += &format!("{}\n", row(&arm, &run(&cfg, trace, &arm)));
            eprintln!("{}", out.lines().last().unwrap());
        }
    }
    if !sweep {
        println!("{out}");
        if let Ok(path) = std::env::var("KVBAL_SIM_OUT") {
            std::fs::write(path, &out).unwrap();
        }
        return;
    }
    // weight sweep, balance only: the first trace, or the last one with
    // KVBAL_SIM_SWEEP_TRACE=last
    let trace = if std::env::var("KVBAL_SIM_SWEEP_TRACE").is_ok_and(|v| v == "last") {
        traces.last().unwrap()
    } else {
        &traces[0]
    };
    out += &format!(
        "\nweight sweep (balance only, prefix-aware, {}):\n{TABLE_HEAD}\n",
        trace.name
    );
    use super::pd_decode_kvbal::RankRef;
    for (rank_ref, alpha, beta) in [
        (RankRef::Max, 0.25, 0.0),
        (RankRef::Max, 0.5, 0.0),
        (RankRef::Max, 1.0, 0.0),
        (RankRef::Max, 2.0, 0.0),
        (RankRef::Max, 4.0, 0.0),
        (RankRef::Max, 1.0, 1.0),
        (RankRef::Max, 0.5, 0.5),
        (RankRef::Max, 0.5, 1.0),
        (RankRef::Max, 1.0, 0.5),
        (RankRef::Mean, 0.25, 0.0),
        (RankRef::Mean, 0.5, 0.0),
        (RankRef::Mean, 1.0, 0.0),
        (RankRef::Mean, 1.0, 1.0),
    ] {
        let arm = Arm {
            name: format!("{rank_ref:?} a{alpha} b{beta}"),
            prefix: true,
            bucket: None,
            balance: Some((alpha, beta)),
            rank_ref,
        };
        out += &format!("{}\n", row(&arm, &run(&cfg, trace, &arm)));
        eprintln!("{}", out.lines().last().unwrap());
    }
    println!("{out}");
    if let Ok(path) = std::env::var("KVBAL_SIM_OUT") {
        std::fs::write(path, &out).unwrap();
    }
}
