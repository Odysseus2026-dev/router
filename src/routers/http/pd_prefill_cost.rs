//! [ROUTER-V2 2026-12-25] Prefill cost model of the P choice (Cloudflare TEPD
//! / DeepInfer style). Off unless `VLLM_ROUTER_PREFILL_COST_MODEL=1`; off,
//! nothing here runs and every P charge is the token count of before
//! (SGLBAL / PADMIT / PR46, seeded replay golden 4c6a3c28eddf6810).
//!
//! On, a P leg is charged its estimated prefill cost instead of its uncached
//! token count, in "equivalent computed tokens" (eq-tokens: the cost divided
//! by the marginal cost of one recomputed token), so the existing ledger,
//! admission cap (`VLLM_ROUTER_PREFILL_MAX_PENDING_TOKENS`, now an eq-token
//! cap), affinity gap and PR46 work all keep their units:
//!
//! ```text
//! cost(leg on rank) = leg_overhead                       per-leg step/batch overhead
//!                   + miss                               tokens recomputed
//!                   + attn * miss * (cached + miss/2)/1e6  attention's quadratic term
//!                   + store_token * store + store_fixed*[store>0]   Mooncake Store read
//! queue(rank)       = sum of the pending legs' costs (the ledger, DeepInfer's queue)
//! ```
//!
//! `cached` = local + store. The split of the prompt on a rank:
//! - the session's bound rank: local = the previous prompt (session table),
//!   miss = the growth (the estimate SGLBAL already uses);
//! - any other rank, a session with a previous prompt `base`: local =
//!   `other_local_frac * base`, store = `other_store_frac * base` (measured:
//!   legs that changed rank found 0.67 / 0.21 of the previous prompt locally /
//!   in the Store; shared group prefixes), miss = the rest;
//! - a new session: miss = the whole prompt.
//!
//! Defaults: least-squares fit of P-LEG-OBS logs (`p-legs-*.jsonl`) of the
//! realverl 150B 4P:2D testbed (rp8c2 / rp8c / kvA1 / kvB1, legs whose rank
//! had no other leg in flight: R^2 0.86-0.97), "under load" coefficients
//! (other ranks of the DEP engine busy): 40 us / computed token, leg overhead
//! 65 ms, attention 0.35 ms per (miss x context)/1e6, Store 8 us / token + 65
//! ms. Fit script and table: experiment-results/2026-12-25/v2-router/costfit.

/// `1` = on; unset / `0` = off.
pub const COST_MODEL_ENV: &str = "VLLM_ROUTER_PREFILL_COST_MODEL";
pub const LEG_OVERHEAD_ENV: &str = "VLLM_ROUTER_PREFILL_COST_LEG_OVERHEAD_TOKENS";
pub const ATTN_ENV: &str = "VLLM_ROUTER_PREFILL_COST_ATTN_PER_MTOK2";
pub const STORE_TOKEN_ENV: &str = "VLLM_ROUTER_PREFILL_COST_STORE_TOKEN";
pub const STORE_FIXED_ENV: &str = "VLLM_ROUTER_PREFILL_COST_STORE_FIXED_TOKENS";
pub const OTHER_LOCAL_FRAC_ENV: &str = "VLLM_ROUTER_PREFILL_COST_OTHER_LOCAL_FRAC";
pub const OTHER_STORE_FRAC_ENV: &str = "VLLM_ROUTER_PREFILL_COST_OTHER_STORE_FRAC";

/// The cost model's coefficients, in eq-tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostModel {
    pub leg_overhead: f64,
    /// Eq-tokens per (miss x cached-context) / 1e6.
    pub attn_per_mtok2: f64,
    pub store_token: f64,
    pub store_fixed: f64,
    pub other_local_frac: f64,
    pub other_store_frac: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        // 65 ms / 40 us = 1625; 0.35 ms / 40 us = 8.75; 8 us / 40 us = 0.2.
        Self {
            leg_overhead: 1625.0,
            attn_per_mtok2: 8.75,
            store_token: 0.2,
            store_fixed: 1625.0,
            other_local_frac: 0.67,
            other_store_frac: 0.21,
        }
    }
}

/// Where a leg's prompt tokens come from on one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Split {
    pub local: u64,
    pub store: u64,
    pub miss: u64,
}

impl Split {
    /// Everything recomputed.
    pub fn cold(prompt: u64) -> Self {
        Self {
            local: 0,
            store: 0,
            miss: prompt,
        }
    }
}

impl CostModel {
    /// `Ok(None)` = off. Every coefficient must be finite and >= 0; the
    /// fractions also sum to <= 1.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let read = |name: &str| {
            get(name)
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        };
        match read(COST_MODEL_ENV).as_deref() {
            None | Some("0") => return Ok(None),
            Some("1") => {}
            Some(other) => return Err(format!("{COST_MODEL_ENV}='{other}': expected 0 or 1")),
        }
        let mut model = Self::default();
        for (name, slot) in [
            (LEG_OVERHEAD_ENV, &mut model.leg_overhead),
            (ATTN_ENV, &mut model.attn_per_mtok2),
            (STORE_TOKEN_ENV, &mut model.store_token),
            (STORE_FIXED_ENV, &mut model.store_fixed),
            (OTHER_LOCAL_FRAC_ENV, &mut model.other_local_frac),
            (OTHER_STORE_FRAC_ENV, &mut model.other_store_frac),
        ] {
            if let Some(value) = read(name) {
                *slot = value
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .ok_or_else(|| format!("{name}='{value}': expected a number >= 0"))?;
            }
        }
        if model.other_local_frac + model.other_store_frac > 1.0 {
            return Err(format!(
                "{OTHER_LOCAL_FRAC_ENV} + {OTHER_STORE_FRAC_ENV} = {} > 1",
                model.other_local_frac + model.other_store_frac
            ));
        }
        Ok(Some(model))
    }

    /// The leg's cost in eq-tokens (rounded up, at least 1).
    pub fn cost(&self, split: Split) -> u64 {
        let miss = split.miss as f64;
        let cached = (split.local + split.store) as f64;
        let mut cost = self.leg_overhead + miss + self.attn_per_mtok2 * miss * (cached + miss / 2.0) / 1e6;
        if split.store > 0 {
            cost += self.store_token * split.store as f64 + self.store_fixed;
        }
        (cost.ceil() as u64).max(1)
    }

    /// The split on the session's own rank: `uncached` = the growth.
    pub fn owner_split(prompt: u64, uncached: u64) -> Split {
        let miss = uncached.min(prompt);
        Split {
            local: prompt - miss,
            store: 0,
            miss,
        }
    }

    /// The split on another rank for a session whose previous prompt was
    /// `base` tokens (`None` / 0 = a new session: cold).
    pub fn other_split(&self, prompt: u64, base: Option<u64>) -> Split {
        let Some(base) = base.map(|base| base.min(prompt)).filter(|base| *base > 0) else {
            return Split::cold(prompt);
        };
        let local = (self.other_local_frac * base as f64).floor() as u64;
        let store = ((self.other_store_frac * base as f64).floor() as u64).min(base - local);
        Split {
            local,
            store,
            miss: prompt - local - store,
        }
    }
}

/// One P charge: what goes into the ledger (`pending`, tokens or eq-tokens)
/// and the estimated recomputed tokens (`miss`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Charge {
    pub pending: u64,
    pub miss: u64,
}

impl Charge {
    /// Off: the token charge of before (pending = miss = uncached tokens).
    pub fn tokens(uncached: u64) -> Self {
        Self {
            pending: uncached,
            miss: uncached,
        }
    }

    pub fn of(model: Option<&CostModel>, split: Split) -> Self {
        match model {
            None => Self::tokens(split.miss),
            Some(model) => Self {
                pending: model.cost(split),
                miss: split.miss,
            },
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn switch_parses_off_on_and_refuses_garbage() {
        assert_eq!(CostModel::from_env(env(&[])).unwrap(), None);
        assert_eq!(CostModel::from_env(env(&[(COST_MODEL_ENV, "0")])).unwrap(), None);
        assert_eq!(
            CostModel::from_env(env(&[(COST_MODEL_ENV, "1")])).unwrap(),
            Some(CostModel::default())
        );
        assert!(CostModel::from_env(env(&[(COST_MODEL_ENV, "yes")])).is_err());
        assert!(CostModel::from_env(env(&[(COST_MODEL_ENV, "1"), (ATTN_ENV, "-1")])).is_err());
        assert!(CostModel::from_env(env(&[
            (COST_MODEL_ENV, "1"),
            (OTHER_LOCAL_FRAC_ENV, "0.9"),
            (OTHER_STORE_FRAC_ENV, "0.2")
        ]))
        .is_err());
        let m = CostModel::from_env(env(&[(COST_MODEL_ENV, "1"), (LEG_OVERHEAD_ENV, "0")]))
            .unwrap()
            .unwrap();
        assert_eq!(m.leg_overhead, 0.0);
    }

    #[test]
    fn cost_terms() {
        let m = CostModel::default();
        // a cold 10K prompt: overhead + miss + attention 8.75 * 10K * 5K / 1e6
        assert_eq!(m.cost(Split::cold(10_000)), 1625 + 10_000 + 438);
        // a 2K growth on an 80K local prefix: the attention term counts the context
        let owner = CostModel::owner_split(82_000, 2_000);
        assert_eq!(owner, Split { local: 80_000, store: 0, miss: 2_000 });
        assert_eq!(m.cost(owner), 1625 + 2_000 + 1_418);
        // the same leg from the Store: + 0.2 / token + the fixed read
        let store = Split { local: 0, store: 80_000, miss: 2_000 };
        assert_eq!(m.cost(store), 1625 + 2_000 + 1_418 + 16_000 + 1625);
        // small legs are dominated by the per-leg overhead (4x their tokens)
        assert!(m.cost(Split::cold(500)) > 4 * 500);
        assert_eq!(CostModel { leg_overhead: 0.0, ..m }.cost(Split::cold(0)), 1);
    }

    #[test]
    fn other_rank_split_uses_the_measured_fractions() {
        let m = CostModel::default();
        assert_eq!(m.other_split(1000, None), Split::cold(1000));
        assert_eq!(m.other_split(1000, Some(0)), Split::cold(1000));
        let s = m.other_split(1000, Some(800));
        assert_eq!(s, Split { local: 536, store: 168, miss: 296 });
        // a base longer than the prompt is capped by the prompt
        let s = m.other_split(100, Some(800));
        assert_eq!(s.local + s.store + s.miss, 100);
        // off = the token charge of before
        assert_eq!(Charge::of(None, Split::cold(7)), Charge::tokens(7));
        assert_eq!(Charge::of(Some(&m), owner_like()).miss, 2);
    }

    fn owner_like() -> Split {
        CostModel::owner_split(10, 2)
    }
}
