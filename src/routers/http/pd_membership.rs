//! Runtime P/D membership for the static-URL Mooncake router (jwmc2).
//!
//! Off unless `VLLM_ROUTER_PD_MEMBERSHIP=1`; when off nothing here runs and no
//! route, header or lock is added. When on:
//! - `GET /pd/membership` -> `{"revision", "prefill": [url], "decode": [url]}`.
//! - `POST /pd/membership {"expected_revision", "prefill": [..], "decode": [..]}`
//!   replaces both pools at once; a stale `expected_revision` gets 409. An
//!   entry is a URL or `{"url", "bootstrap_port"?, "refresh_bootstrap"?}`.
//! - Every P and D leg carries `x-pd-membership-revision`, the revision of the
//!   pool snapshot the request was admitted on.
//! - A 409 from an engine is retried once on the then-current pools.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;

use crate::core::{HealthConfig, Worker};

pub const PD_MEMBERSHIP_ENV: &str = "VLLM_ROUTER_PD_MEMBERSHIP";
/// `url=port,...`: Mooncake bootstrap ports of engines that are not a
/// `--prefill` at startup (decode engines and engines in neither pool). Their
/// bootstrap is queried once at startup, like every `--prefill`'s.
pub const PD_MEMBERSHIP_BOOTSTRAP_ENV: &str = "VLLM_ROUTER_PD_MEMBERSHIP_BOOTSTRAP";
/// Initial revision (default 0), so a restarted router can continue the
/// sequence the engines have seen.
pub const PD_MEMBERSHIP_REVISION_ENV: &str = "VLLM_ROUTER_PD_MEMBERSHIP_REVISION";
pub const PD_MEMBERSHIP_REVISION_HEADER: &str = "x-pd-membership-revision";
/// Bootstrap query attempts for an engine first seen by a POST (about 3 s).
pub(super) const POST_BOOTSTRAP_ATTEMPTS: u32 = 3;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct MembershipConfig {
    pub initial_revision: u64,
    pub bootstrap_ports: Vec<(String, u16)>,
}

/// Parse the three membership variables. `None` = off. A companion variable
/// without the switch is an error rather than silently ignored.
pub fn membership_config_from_env(
    enabled: Option<&str>,
    bootstrap: Option<&str>,
    revision: Option<&str>,
) -> Result<Option<MembershipConfig>, String> {
    let set = |value: Option<&str>| value.is_some_and(|v| !v.trim().is_empty());
    let on = match enabled.map(str::trim) {
        None | Some("") | Some("0") | Some("false") => false,
        Some("1") | Some("true") => true,
        Some(other) => {
            return Err(format!(
                "{PD_MEMBERSHIP_ENV}={other:?}: expected one of 0, 1, false, true"
            ))
        }
    };
    if !on {
        if set(bootstrap) || set(revision) {
            return Err(format!(
                "{PD_MEMBERSHIP_BOOTSTRAP_ENV} / {PD_MEMBERSHIP_REVISION_ENV} need {PD_MEMBERSHIP_ENV}=1"
            ));
        }
        return Ok(None);
    }
    let initial_revision = match revision.map(str::trim) {
        None | Some("") => 0,
        Some(value) => value
            .parse()
            .map_err(|_| format!("{PD_MEMBERSHIP_REVISION_ENV}={value:?}: expected an integer"))?,
    };
    let mut bootstrap_ports = Vec::new();
    for item in bootstrap.unwrap_or("").split(',').map(str::trim) {
        if item.is_empty() {
            continue;
        }
        let parsed = item.rsplit_once('=').and_then(|(url, port)| {
            Some((canonical_url(url).ok()?, port.trim().parse::<u16>().ok()?))
        });
        bootstrap_ports.push(parsed.ok_or_else(|| {
            format!(
                "{PD_MEMBERSHIP_BOOTSTRAP_ENV}: {item:?} is not http://host:port=bootstrap_port"
            )
        })?);
    }
    Ok(Some(MembershipConfig {
        initial_revision,
        bootstrap_ports,
    }))
}

/// `scheme://host:port`, the key of the Mooncake table and of the registry.
pub(super) fn canonical_url(raw: &str) -> Result<String, String> {
    let raw = raw.trim();
    let parsed = url::Url::parse(raw).map_err(|e| format!("invalid URL {raw:?}: {e}"))?;
    let (Some(host), Some(port)) = (parsed.host_str(), parsed.port()) else {
        return Err(format!("{raw:?}: expected scheme://host:port"));
    };
    let plain = matches!(parsed.scheme(), "http" | "https")
        && parsed.username().is_empty()
        && parsed.password().is_none()
        && matches!(parsed.path(), "" | "/")
        && parsed.query().is_none()
        && parsed.fragment().is_none();
    let canonical = format!("{}://{}:{}", parsed.scheme(), host, port);
    if !plain || raw.trim_end_matches('/') != canonical {
        return Err(format!("{raw:?}: expected exactly {canonical:?}"));
    }
    Ok(canonical)
}

/// Engine base URLs of a pool, in registration order.
pub(super) fn base_urls(workers: &[Arc<dyn Worker>]) -> Vec<String> {
    let mut seen = HashSet::new();
    workers
        .iter()
        .map(|worker| worker.base_url().to_string())
        .filter(|url| seen.insert(url.clone()))
        .collect()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MembershipRequest {
    pub expected_revision: u64,
    pub prefill: Vec<MemberSpec>,
    pub decode: Vec<MemberSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum MemberSpec {
    Url(String),
    Spec(MemberObject),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberObject {
    pub url: String,
    #[serde(default)]
    pub bootstrap_port: Option<u16>,
    /// Re-query the bootstrap even if cached (the engine was restarted).
    #[serde(default)]
    pub refresh_bootstrap: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Member {
    pub url: String,
    pub bootstrap_port: Option<u16>,
    pub refresh_bootstrap: bool,
}

impl MembershipRequest {
    /// Canonical, non-empty, disjoint pools; no network, no state.
    pub(super) fn validate(self) -> Result<(u64, Vec<Member>, Vec<Member>), MembershipError> {
        let mut seen = HashSet::new();
        let mut pool = |specs: Vec<MemberSpec>, role: &str| {
            if specs.is_empty() {
                return Err(format!("the {role} pool must not be empty"));
            }
            specs
                .into_iter()
                .map(|spec| {
                    let (url, bootstrap_port, refresh_bootstrap) = match spec {
                        MemberSpec::Url(url) => (url, None, false),
                        MemberSpec::Spec(o) => (o.url, o.bootstrap_port, o.refresh_bootstrap),
                    };
                    let url = canonical_url(&url)?;
                    if !seen.insert(url.clone()) {
                        return Err(format!("{url} is listed twice"));
                    }
                    if refresh_bootstrap && role == "decode" {
                        return Err(format!("{url}: refresh_bootstrap applies to prefill only"));
                    }
                    Ok(Member {
                        url,
                        bootstrap_port,
                        refresh_bootstrap,
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let prefill = pool(self.prefill, "prefill").map_err(MembershipError::bad_request)?;
        let decode = pool(self.decode, "decode").map_err(MembershipError::bad_request)?;
        Ok((self.expected_revision, prefill, decode))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct EngineFacts {
    pub bootstrap_port: Option<u16>,
    pub dp_size: Option<usize>,
}

#[derive(Debug)]
pub struct PdMembership {
    /// The pools' revision. Admission holds it for reading while it snapshots
    /// P and D; an update holds it for writing while it swaps workers. No
    /// await happens under either guard.
    pub(super) revision: parking_lot::RwLock<u64>,
    /// Serializes updates across their awaits (bootstrap and DP probes).
    pub(super) update: tokio::sync::Mutex<()>,
    /// Engines seen at startup or in a POST.
    pub(super) engines: parking_lot::Mutex<HashMap<String, EngineFacts>>,
    /// Health settings of the startup workers, for workers built on a join.
    pub(super) health_config: HealthConfig,
}

impl PdMembership {
    pub(super) fn new(
        initial_revision: u64,
        engines: HashMap<String, EngineFacts>,
        health_config: HealthConfig,
    ) -> Self {
        Self {
            revision: parking_lot::RwLock::new(initial_revision),
            update: tokio::sync::Mutex::new(()),
            engines: parking_lot::Mutex::new(engines),
            health_config,
        }
    }
}

#[derive(Debug)]
pub struct MembershipError {
    pub status: StatusCode,
    pub message: String,
    pub revision: Option<u64>,
}

impl MembershipError {
    pub(super) fn bad_request(message: String) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message,
            revision: None,
        }
    }

    pub(super) fn unavailable(message: String) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message,
            revision: None,
        }
    }

    pub(super) fn conflict(expected: u64, revision: u64) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            message: format!("expected_revision {expected} is stale"),
            revision: Some(revision),
        }
    }

    fn result_label(&self) -> &'static str {
        match self.status {
            StatusCode::CONFLICT => "conflict",
            StatusCode::BAD_REQUEST => "invalid",
            _ => "unavailable",
        }
    }
}

impl IntoResponse for MembershipError {
    fn into_response(self) -> Response {
        record_update(self.result_label());
        let mut body = json!({ "error": self.message });
        if let Some(revision) = self.revision {
            body["revision"] = json!(revision);
        }
        (self.status, Json(body)).into_response()
    }
}

pub(super) fn record_update(result: &'static str) {
    metrics::counter!("vllm_router_pd_membership_updates_total", "result" => result).increment(1);
}

pub(super) fn record_engine_conflict_retry() {
    metrics::counter!("vllm_router_pd_membership_engine_409_retries_total").increment(1);
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;

    #[test]
    fn env_is_strict_and_off_by_default() {
        assert_eq!(membership_config_from_env(None, None, None), Ok(None));
        assert_eq!(
            membership_config_from_env(Some("0"), Some(""), None),
            Ok(None)
        );
        assert!(membership_config_from_env(Some("yes"), None, None).is_err());
        assert!(membership_config_from_env(None, Some("http://h:1=2"), None).is_err());
        assert!(membership_config_from_env(None, None, Some("3")).is_err());
        let cfg = membership_config_from_env(
            Some("1"),
            Some("http://10.0.0.1:8000=8998, http://[::1]:8001=8999"),
            Some("7"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(cfg.initial_revision, 7);
        assert_eq!(
            cfg.bootstrap_ports,
            vec![
                ("http://10.0.0.1:8000".to_string(), 8998),
                ("http://[::1]:8001".to_string(), 8999)
            ]
        );
        for bad in ["http://h:1", "http://h=2", "http://h:1/x=2", "http://h:1=x"] {
            assert!(
                membership_config_from_env(Some("1"), Some(bad), None).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn request_validation() {
        let parse = |body: serde_json::Value| {
            serde_json::from_value::<MembershipRequest>(body)
                .map_err(|e| e.to_string())
                .and_then(|r| r.validate().map_err(|e| e.message))
        };
        let (rev, p, d) = parse(json!({"expected_revision": 3,
            "prefill": ["http://a:1/", {"url": "http://b:2", "bootstrap_port": 9}],
            "decode": ["http://c:3"]}))
        .unwrap();
        assert_eq!(rev, 3);
        assert_eq!(p[0].url, "http://a:1");
        assert_eq!(p[1].bootstrap_port, Some(9));
        assert_eq!(d[0].url, "http://c:3");
        for (body, needle) in [
            (
                json!({"expected_revision": 0, "prefill": [], "decode": ["http://c:3"]}),
                "empty",
            ),
            (
                json!({"expected_revision": 0, "prefill": ["http://a:1"], "decode": ["http://a:1"]}),
                "twice",
            ),
            (
                json!({"expected_revision": 0, "prefill": ["http://a:1@0"], "decode": ["http://c:3"]}),
                "expected",
            ),
            (
                json!({"expected_revision": 0, "prefill": ["http://a"], "decode": ["http://c:3"]}),
                "host:port",
            ),
            (
                json!({"expected_revision": 0, "prefill": ["http://a:1"],
                    "decode": [{"url": "http://c:3", "refresh_bootstrap": true}]}),
                "prefill only",
            ),
            (
                json!({"prefill": ["http://a:1"], "decode": ["http://c:3"]}),
                "expected_revision",
            ),
            (
                json!({"expected_revision": 0, "prefill": ["http://a:1"], "decode": ["http://c:3"], "x": 1}),
                "unknown",
            ),
        ] {
            let err = parse(body.clone()).unwrap_err();
            assert!(err.contains(needle), "{body}: {err}");
        }
    }
}
