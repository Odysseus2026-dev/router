//! Startup settings for the optional second pass within one DP engine.
const ENV: &str = "VLLM_ROUTER_PD_INTRA_ENGINE_BALANCE";

pub(super) fn enabled(get: impl Fn(&str) -> Option<String>) -> Result<bool, String> {
    match get(ENV).as_deref().map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(value) => Err(format!("{ENV}={value:?}: expected 0 or 1")),
    }
}

pub(super) const GRAPH_ENV: &str = "VLLM_ROUTER_PD_DECODE_GRAPH_SIZES";

/// Request counts from the engine's resolved decode graph configuration.
pub(super) fn graph_sizes(raw: Option<String>) -> Result<std::sync::Arc<[usize]>, String> {
    let Some(raw) = raw else {
        return Ok(Default::default());
    };
    let mut sizes = Vec::new();
    for part in raw.split(',') {
        let size = part
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > sizes.last().copied().unwrap_or(0));
        sizes.push(size.ok_or_else(|| {
            format!("{GRAPH_ENV} requires strictly increasing positive request counts")
        })?);
    }
    Ok(sizes.into())
}

/// Ranks under the same ceiling share a capture. Above the last ceiling
/// every candidate that overflows gets the same fallback class.
pub(super) fn graph_tier(sizes: &[usize], max_requests: usize) -> usize {
    sizes.partition_point(|&n| n < max_requests)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intra_engine_switch_is_opt_in_and_rejects_invalid_values() {
        assert!(!enabled(|_| None).unwrap());
        assert!(!enabled(|_| Some("0".into())).unwrap());
        assert!(enabled(|_| Some("1".into())).unwrap());
        assert!(enabled(|_| Some("yes".into())).is_err());
    }

    #[test]
    fn intra_engine_graph_tiers_follow_the_configured_request_counts() {
        assert!(graph_sizes(None).unwrap().is_empty());
        for s in ["", "0", "-1", "2,2", "4,2", "52,,103", "52,invalid"] {
            assert!(graph_sizes(Some(s.into())).is_err());
        }
        let sizes = graph_sizes(Some("26, 52,103,154".into())).unwrap();
        assert_eq!(graph_tier(&sizes, 52), 1);
        assert_eq!(graph_tier(&sizes, 53), 2);
        assert_eq!(graph_tier(&sizes, 154), 3);
        assert_eq!(graph_tier(&sizes, 155), 4);
    }
}
