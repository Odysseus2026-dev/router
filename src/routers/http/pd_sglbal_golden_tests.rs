//! [SGLBAL 2026-12-22] Switch-off golden: a seeded admission trace through the
//! real P/D selection and ledger (P sticky_least_loaded / consistent_hash, D
//! sticky_least_loaded / kv_aware, PADMIT off and on, bound and deferred D),
//! every decision and the ledger after every step, digested with SHA-256. The
//! digest was computed by this same code on jw/router-padmit-20261221 @2d7b3725
//! (work/router-sglbal-20261222/golden/); with the SGLBAL switch off the new
//! branch must reproduce it exactly.

use super::pd_prefill_admit::PrefillAdmission;
use super::pd_router::{select_pd_pair, select_pd_pair_binding};
use super::pd_types::{PdAttempt, PdLoadManager, PdRequestContext};
use crate::core::{DPAwareWorker, Worker, WorkerType};
use crate::policies::{
    ConsistentHashPolicy, KvAwarePolicy, LoadBalancingPolicy, RequestHeaders,
    StickyLeastLoadedPolicy,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

fn pool(prefix: &str, engines: usize, ranks: usize, kind: WorkerType) -> Vec<Arc<dyn Worker>> {
    (0..engines)
        .flat_map(|engine| {
            let kind = kind.clone();
            (0..ranks).map(move |rank| {
                Arc::new(DPAwareWorker::new(
                    format!("http://{prefix}{engine}"),
                    rank,
                    ranks,
                    kind.clone(),
                )) as Arc<dyn Worker>
            })
        })
        .collect()
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// The trace of one configuration.
fn trace(
    prefill_policy: &dyn LoadBalancingPolicy,
    decode_policy: &dyn LoadBalancingPolicy,
    cap: Option<u64>,
    seed: u64,
) -> String {
    let manager = PdLoadManager::default();
    let p = pool(
        "p",
        3,
        4,
        WorkerType::Prefill {
            bootstrap_port: None,
        },
    );
    let d = pool("d", 2, 4, WorkerType::Decode);
    let mut rng = Lcg(seed);
    let mut held: Vec<PdAttempt> = Vec::new();
    let mut out = String::new();
    for step in 0..600 {
        if held.is_empty() || rng.next(10) < 6 {
            let session = rng.next(30);
            let mut headers = RequestHeaders::new();
            if session < 27 {
                headers.insert("x-session-id".to_owned(), format!("s{session}"));
            }
            let tokens = (rng.next(20) != 0).then(|| 100 + rng.next(3000));
            let deferred = rng.next(4) == 0;
            let context = PdRequestContext {
                prefill_inputs: None,
                model_id: None,
                legacy_policy_input: Some("{}"),
                prefill_cache: None,
                decode_cache: None,
                headers: Some(&headers),
                affinity_key: None,
                cache_salt: None,
                route: "/v1/completions",
                prefill_admission: cap.zip(tokens).map(|(max_pending_tokens, leg_tokens)| {
                    PrefillAdmission {
                        max_pending_tokens,
                        leg_tokens,
                    }
                }),
                prefill_affinity: None,
            };
            let admitted = if deferred {
                manager.admit_deferred(|loads| {
                    select_pd_pair_binding(
                        loads,
                        &p,
                        &d,
                        prefill_policy,
                        decode_policy,
                        &context,
                        false,
                    )
                })
            } else {
                manager.admit(|loads| {
                    select_pd_pair(loads, &p, &d, prefill_policy, decode_policy, &context)
                })
            };
            match admitted {
                Some((selection, attempt)) => {
                    out.push_str(&format!(
                        "{step} admit s{session} {tokens:?} {deferred} P {} {:?} {:?} {:?} {:?} {:?} D {} {:?} {:?}\n",
                        selection.prefill.worker_index,
                        selection.prefill.endpoint,
                        selection.prefill.new_prefill_tokens,
                        selection.prefill.credited_prefix_tokens,
                        selection.prefill.fallback_reason,
                        selection.prefill.score,
                        selection.decode.worker_index,
                        selection.decode.endpoint,
                        selection.decode.fallback_reason,
                    ));
                    held.push(attempt);
                }
                None => out.push_str(&format!("{step} refused\n")),
            }
        } else {
            let attempt = held.swap_remove(rng.next(held.len() as u64) as usize);
            match rng.next(3) {
                0 => {
                    attempt.finish_prefill();
                    drop(attempt);
                }
                1 => attempt.release(),
                _ => drop(attempt),
            }
            out.push_str(&format!("{step} done\n"));
        }
        let mut ledger: Vec<String> = manager
            .snapshot()
            .iter()
            .map(|(key, sample)| format!("{key:?}={sample:?}"))
            .collect();
        ledger.sort();
        out.push_str(&ledger.join(";"));
        out.push('\n');
    }
    drop(held);
    assert!(manager.snapshot().is_empty());
    out
}

fn digest() -> String {
    let mut all = String::new();
    for cap in [None, Some(3000), Some(20000)] {
        for seed in [1, 2] {
            let sll = StickyLeastLoadedPolicy::with_expiration_secs(3600);
            let sll_d = StickyLeastLoadedPolicy::with_expiration_secs(3600);
            all.push_str(&trace(&sll, &sll_d, cap, seed));
            let sll = StickyLeastLoadedPolicy::with_expiration_secs(3600);
            let kv = KvAwarePolicy::default();
            all.push_str(&trace(&sll, &kv, cap, seed));
            let ch = ConsistentHashPolicy::new();
            let sll_d = StickyLeastLoadedPolicy::with_expiration_secs(3600);
            all.push_str(&trace(&ch, &sll_d, cap, seed));
        }
    }
    if let Ok(path) = std::env::var("SGLBAL_GOLDEN_OUT") {
        std::fs::write(path, &all).unwrap();
    }
    format!("{:x} {}", Sha256::digest(all.as_bytes()), all.len())
}

#[test]
fn sglbal_off_trace_matches_the_2d7b3725_golden() {
    let got = digest();
    assert_eq!(digest(), got, "the trace is deterministic");
    println!("SGLBAL_GOLDEN {got}");
    assert_eq!(
        got,
        "8028054d14ebd9570e9dd4210ffdc53c5ced92e545649665f99b552cd4e60923 46006319"
    );
}
