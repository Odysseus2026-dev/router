//! [PADMIT 2026-12-21] Prefill admission of the P choice: a cap on the pending
//! prefill tokens the router accounts per P DP rank. A leg whose policy-chosen
//! (session-pinned) rank would exceed the cap goes to the admissible rank with
//! the least pending tokens instead; the session's pin is not rewritten.
//!
//! The minimal part of sglang's prefill admission (sgl-router main @233e30d):
//! - `admission.rs:563-577` `is_prefill_admitted`: a rank is admitted when its
//!   pending prefill tokens plus this request's tokens stay `<= limit`
//!   (`max_pending_prefill_tokens`, `admission.rs:32-40`, `60-65`); a rank
//!   with no load sample stays admitted.
//! - `admission.rs:434-480` `resolve_prefill_admitted`: the admitted primary
//!   keeps the request; otherwise `range_fallback` (`admission.rs:694-740`)
//!   takes the least-pressured admitted rank of the range.
//! - `admission.rs:400-431` `resolve_prefill`: when no rank is admitted sglang
//!   falls back to power-of-two; here the policy's original choice is kept
//!   (the router never refuses or queues a leg).
//! - `buckets.rs:67-75` `prefill_domains_for_extend` / `buckets.rs:183-206`
//!   `prepare_prefill_cache_candidate`: the cap is per prefill bucket and is
//!   compared with extend (uncached) tokens; `admission.rs:591-604` uses the
//!   candidate's `uncached_tokens`.
//! - `session_aware.rs:4`: "Admission does not rewrite session assignments."
//!
//! What is counted here: sglang reads the engine-reported
//! `num_waiting_uncached_tokens`. This router has no P-side cache view for the
//! legacy P policies, so pending = the prompt length (`verl.prompt_len`, else
//! the router's own token ids on `grpc://` pools, else `token_ids`) of every P
//! leg admitted to the rank whose P response has not come back yet (queued +
//! running prefill, no cache credit). It is charged in the existing P/D ledger as the attempt's
//! `new_prefill_tokens` (`vllm_router_pd_active_prefill_tokens`), so it is
//! released by `finish_prefill` (P response read, or failed) and by the
//! attempt's drop (abort / error / client gone) -- the same paths as every
//! other P charge.

use tracing::debug;

use super::pd_types::{Loads, PdEndpoint, Stage, StageDecision};

/// `0` or unset = off (the P choice is byte-for-byte the policy's).
pub const PREFILL_MAX_PENDING_TOKENS_ENV: &str = "VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS";

/// P policies whose choice the admission may overflow. kv_aware / cache_aware
/// P already weigh token work or prefix overlap themselves.
const POLICIES: [&str; 2] = ["sticky_least_loaded", "consistent_hash"];

/// The admission inputs of one P leg; `None` in the request context = off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillAdmission {
    /// Cap on a rank's pending prefill tokens (this leg included).
    pub max_pending_tokens: u64,
    /// This leg's prompt tokens.
    pub leg_tokens: u64,
}

/// Parse the switch: unset / empty / `0` = off, else a positive token count.
pub fn cap_from_env(value: Option<&str>) -> Result<Option<u64>, String> {
    match value.map(str::trim).filter(|value| !value.is_empty()) {
        None => Ok(None),
        Some(value) => value
            .parse::<u64>()
            .map(|cap| (cap > 0).then_some(cap))
            .map_err(|_| {
                format!(
                    "{PREFILL_MAX_PENDING_TOKENS_ENV}='{value}': expected a token count (0 = off)"
                )
            }),
    }
}

/// The prompt length the router can see: verl's expanded `verl.prompt_len`
/// ([PD-VL]: image tokens included), else its own token ids (`grpc://`), else
/// the request's `token_ids`. `None` when none is present.
pub fn leg_tokens(request: &serde_json::Value, router_prompts: Option<&[Vec<u32>]>) -> Option<u64> {
    super::pd_types::verl_prompt_len(request)
        .or_else(|| router_prompts.map(|prompts| prompts.iter().map(|ids| ids.len() as u64).sum()))
        .or_else(|| {
            request
                .get("token_ids")
                .and_then(serde_json::Value::as_array)
                .map(|ids| ids.len() as u64)
        })
}

/// Apply the admission to the policy's P decision. `indices` are the eligible
/// P candidates (indices into `endpoints`, caller order). Unchanged when
/// `admission` is `None` or the policy is not one of [`POLICIES`].
pub(super) fn admit(
    loads: &Loads,
    endpoints: &[PdEndpoint],
    indices: &[usize],
    mut chosen: StageDecision,
    admission: Option<PrefillAdmission>,
    policy: &str,
) -> StageDecision {
    let Some(admission) = admission else {
        return chosen;
    };
    if !POLICIES.contains(&policy) || chosen.new_prefill_tokens.is_some() {
        return chosen;
    }
    // Charge the leg's tokens in the ledger (pending until P returns).
    chosen.new_prefill_tokens = Some(admission.leg_tokens);
    let sample = |index: usize| {
        loads
            .get(&(Stage::Prefill, endpoints[index].clone()))
            .copied()
            .unwrap_or_default()
    };
    let fits =
        |pending: u64| pending.saturating_add(admission.leg_tokens) <= admission.max_pending_tokens;
    let pending = sample(chosen.worker_index).active_prefill_tokens;
    if fits(pending) {
        return chosen;
    }
    // range_fallback: the admitted rank with the least pending tokens; ties
    // by fewer P legs, then caller (registration) order.
    let pick = indices
        .iter()
        .copied()
        .filter(|&index| index != chosen.worker_index)
        .map(|index| (index, sample(index)))
        .filter(|(_, load)| fits(load.active_prefill_tokens))
        .min_by_key(|(_, load)| (load.active_prefill_tokens, load.prefill_requests));
    let Some((index, load)) = pick else {
        crate::metrics::RouterMetrics::record_pd_prefill_admission("all_over_cap");
        debug!(
            version = 1,
            prefill = ?chosen.endpoint,
            pending,
            leg_tokens = admission.leg_tokens,
            cap = admission.max_pending_tokens,
            "P admission: every P rank over the cap; keeping the policy's choice"
        );
        return chosen;
    };
    crate::metrics::RouterMetrics::record_pd_prefill_admission("overflow");
    debug!(
        version = 1,
        pinned = ?chosen.endpoint,
        pinned_pending = pending,
        overflow = ?endpoints[index],
        overflow_pending = load.active_prefill_tokens,
        leg_tokens = admission.leg_tokens,
        cap = admission.max_pending_tokens,
        "P admission: pinned P rank over the cap; this leg overflows (session pin kept)"
    );
    chosen.worker_index = index;
    chosen.endpoint = endpoints[index].clone();
    chosen.fallback_reason = Some("prefill_admission_overflow");
    chosen
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use crate::core::{DPAwareWorker, Worker, WorkerType};
    use crate::policies::{
        ConsistentHashPolicy, LoadBalancingPolicy, RequestHeaders, StickyLeastLoadedPolicy,
    };
    use crate::routers::http::pd_router::select_pd_pair;
    use crate::routers::http::pd_types::{PdLoadManager, PdRequestContext};
    use std::sync::Arc;

    /// Pending prefill tokens per P endpoint (tests / diagnostics).
    fn pending_by_endpoint(loads: &Loads) -> std::collections::HashMap<PdEndpoint, u64> {
        loads
            .iter()
            .filter(|((stage, _), _)| *stage == Stage::Prefill)
            .map(|((_, endpoint), load)| (endpoint.clone(), load.active_prefill_tokens))
            .collect()
    }

    fn ranks(base: &str, n: usize, kind: WorkerType) -> Vec<Arc<dyn Worker>> {
        (0..n)
            .map(|rank| {
                Arc::new(DPAwareWorker::new(base.to_owned(), rank, n, kind.clone()))
                    as Arc<dyn Worker>
            })
            .collect()
    }

    fn headers(session: &str) -> RequestHeaders {
        let mut headers = RequestHeaders::new();
        headers.insert("x-session-id".to_owned(), session.to_owned());
        headers
    }

    fn context<'a>(
        headers: &'a RequestHeaders,
        admission: Option<PrefillAdmission>,
    ) -> PdRequestContext<'a> {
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
            prefill_admission: admission,
            prefill_affinity: None,
        }
    }

    fn cap(max_pending_tokens: u64, leg_tokens: u64) -> Option<PrefillAdmission> {
        Some(PrefillAdmission {
            max_pending_tokens,
            leg_tokens,
        })
    }

    struct Pools {
        manager: Arc<PdLoadManager>,
        p: Vec<Arc<dyn Worker>>,
        d: Vec<Arc<dyn Worker>>,
    }

    impl Pools {
        fn new(p_ranks: usize) -> Self {
            Self {
                manager: Arc::new(PdLoadManager::default()),
                p: ranks(
                    "http://p",
                    p_ranks,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                ),
                d: ranks("http://d", 1, WorkerType::Decode),
            }
        }

        fn admit(
            &self,
            policy: &dyn LoadBalancingPolicy,
            session: &str,
            admission: Option<PrefillAdmission>,
        ) -> (
            usize,
            Option<u64>,
            crate::routers::http::pd_types::PdAttempt,
        ) {
            let headers = headers(session);
            let ctx = context(&headers, admission);
            let (selection, attempt) = self
                .manager
                .admit(|loads| select_pd_pair(loads, &self.p, &self.d, policy, policy, &ctx))
                .unwrap();
            (
                selection.prefill.worker_index,
                selection.prefill.new_prefill_tokens,
                attempt,
            )
        }

        fn pending(&self, rank: usize) -> u64 {
            pending_by_endpoint(&self.manager.snapshot())
                .get(&PdEndpoint::for_worker(self.p[rank].as_ref()))
                .copied()
                .unwrap_or(0)
        }
    }

    fn sll() -> StickyLeastLoadedPolicy {
        StickyLeastLoadedPolicy::with_expiration_secs(3600)
    }

    #[test]
    fn env_switch_parses_zero_and_unset_as_off() {
        assert_eq!(cap_from_env(None).unwrap(), None);
        assert_eq!(cap_from_env(Some("")).unwrap(), None);
        assert_eq!(cap_from_env(Some("0")).unwrap(), None);
        assert_eq!(cap_from_env(Some(" 32768 ")).unwrap(), Some(32768));
        assert!(cap_from_env(Some("-1")).is_err());
        assert!(cap_from_env(Some("8k")).is_err());
    }

    #[test]
    fn leg_tokens_reads_router_prompts_then_token_ids() {
        let request = serde_json::json!({"token_ids": [1, 2, 3]});
        assert_eq!(leg_tokens(&request, None), Some(3));
        assert_eq!(
            leg_tokens(&request, Some(&[vec![1, 2], vec![3, 4, 5]])),
            Some(5)
        );
        assert_eq!(leg_tokens(&serde_json::json!({"prompt": "x"}), None), None);
    }

    /// [PD-VL] verl's expanded `verl.prompt_len` is the leg's tokens (the
    /// image tokens included), over `token_ids` and the router's own ids.
    #[test]
    fn vl_leg_tokens_use_the_expanded_prompt_len() {
        let request = serde_json::json!({"token_ids": [1, 2, 3], "verl": {"prompt_len": 1027}});
        assert_eq!(leg_tokens(&request, None), Some(1027));
        assert_eq!(leg_tokens(&request, Some(&[vec![1, 2]])), Some(1027));
        let zero = serde_json::json!({"token_ids": [1, 2, 3], "verl": {"prompt_len": 0}});
        assert_eq!(leg_tokens(&zero, None), Some(3));
    }

    /// Off: the P choice and the ledger are exactly the policy's (unknown-size
    /// legs, no token charge), even over what would be the cap.
    #[test]
    fn off_keeps_the_policy_choice_and_charges_no_tokens() {
        let pools = Pools::new(2);
        let policy = sll();
        let (first, tokens, a) = pools.admit(&policy, "s", None);
        assert_eq!(tokens, None);
        let (second, tokens, b) = pools.admit(&policy, "s", None);
        assert_eq!((second, tokens), (first, None));
        let load = pools.manager.snapshot()[&(
            Stage::Prefill,
            PdEndpoint::for_worker(pools.p[first].as_ref()),
        )];
        assert_eq!(
            (
                load.prefill_requests,
                load.unknown_prefill_requests,
                load.active_prefill_tokens
            ),
            (2, 2, 0)
        );
        drop((a, b));
        assert!(pools.manager.snapshot().is_empty());
    }

    /// Under the cap the pinned rank keeps the leg and the leg is charged.
    #[test]
    fn under_cap_keeps_the_pinned_rank() {
        let pools = Pools::new(2);
        let policy = sll();
        let (first, tokens, a) = pools.admit(&policy, "s", cap(1000, 400));
        assert_eq!(tokens, Some(400));
        let (second, _, b) = pools.admit(&policy, "s", cap(1000, 400));
        assert_eq!(second, first);
        assert_eq!(pools.pending(first), 800);
        drop((a, b));
        assert!(pools.manager.snapshot().is_empty());
    }

    /// Over the cap: this leg overflows to the admissible rank with the least
    /// pending tokens; the session pin is unchanged, so the next leg (after
    /// the backlog drained) goes back to the pinned rank.
    #[test]
    fn over_cap_overflows_to_least_pending_and_keeps_the_pin() {
        let pools = Pools::new(3);
        let policy = sll();
        // Session "s" pins some rank; fill it to 900 of 1000.
        let (pinned, _, a) = pools.admit(&policy, "s", cap(1000, 900));
        // Give one other rank a smaller backlog via another session.
        let (other, _, b) = pools.admit(&policy, "t", cap(1000, 300));
        assert_ne!(other, pinned);
        let third = (0..3)
            .find(|rank| *rank != pinned && *rank != other)
            .unwrap();
        // 900 + 200 > 1000 on the pin: goes to the empty third rank (0 < 300).
        let (overflow, tokens, c) = pools.admit(&policy, "s", cap(1000, 200));
        assert_eq!((overflow, tokens), (third, Some(200)));
        assert_eq!(pools.pending(third), 200);
        assert_eq!(pools.pending(pinned), 900);
        // Pin unchanged: the session still has one active assignment.
        assert_eq!(policy.active_session_count(), 2);
        drop(a);
        let (back, _, d) = pools.admit(&policy, "s", cap(1000, 200));
        assert_eq!(back, pinned);
        drop((b, c, d));
        assert!(pools.manager.snapshot().is_empty());
    }

    /// Every rank over the cap: keep the original (pinned) choice, never refuse.
    #[test]
    fn all_over_cap_keeps_the_original_choice() {
        let pools = Pools::new(2);
        let policy = sll();
        let (pinned, _, a) = pools.admit(&policy, "s", cap(1000, 800));
        let (other, _, b) = pools.admit(&policy, "t", cap(1000, 800));
        assert_ne!(pinned, other);
        let (kept, tokens, c) = pools.admit(&policy, "s", cap(1000, 500));
        assert_eq!((kept, tokens), (pinned, Some(500)));
        assert_eq!(pools.pending(pinned), 1300);
        // A leg larger than the cap on idle ranks also stays put.
        drop((a, b, c));
        let (big, _, e) = pools.admit(&policy, "s", cap(1000, 5000));
        assert_eq!(big, pinned);
        drop(e);
        assert!(pools.manager.snapshot().is_empty());
    }

    /// Pending tokens are released on P finish, on release (error), and on
    /// drop (abort), so the ledger never leaks.
    #[test]
    fn pending_is_released_on_finish_error_and_abort() {
        let pools = Pools::new(2);
        let policy = sll();
        let (rank, _, finished) = pools.admit(&policy, "s", cap(10_000, 100));
        let (_, _, errored) = pools.admit(&policy, "s", cap(10_000, 200));
        let (_, _, aborted) = pools.admit(&policy, "s", cap(10_000, 300));
        assert_eq!(pools.pending(rank), 600);
        finished.finish_prefill();
        assert_eq!(pools.pending(rank), 500);
        // finish_prefill twice (P done, then attempt drop) charges back once
        finished.finish_prefill();
        assert_eq!(pools.pending(rank), 500);
        errored.release();
        assert_eq!(pools.pending(rank), 300);
        drop(aborted);
        assert_eq!(pools.pending(rank), 0);
        drop((finished, errored));
        assert!(pools.manager.snapshot().is_empty());
    }

    /// consistent_hash P is covered the same way.
    #[test]
    fn consistent_hash_overflows_too() {
        let pools = Pools::new(2);
        let policy = ConsistentHashPolicy::new();
        let (pinned, _, a) = pools.admit(&policy, "s", cap(1000, 900));
        let (overflow, _, b) = pools.admit(&policy, "s", cap(1000, 200));
        assert_ne!(overflow, pinned);
        drop((a, b));
        let (back, _, c) = pools.admit(&policy, "s", cap(1000, 200));
        assert_eq!(back, pinned);
        drop(c);
        assert!(pools.manager.snapshot().is_empty());
    }
}
