//! [ROUTER-V2 2026-12-25] The request's prefix identity for KV hashing:
//! expanded token ids + image identities (`verl.mm_layout`, CONTRACT.md
//! 约定补充 4) and the cache salt.
//!
//! Text requests (no `verl.mm_layout`): the `token_ids` as before.
//! Image requests (P and D both get the unexpanded ids + pixels, 1a): the
//! engine hashes the EXPANDED prompt with `("mm", identifier, offset)` extra
//! keys (`engine_block_hash`), so verl sends, per image in prompt order, the
//! `multi_modal_uuids` entry it gave the engine and the engine's placeholder
//! range in the expanded prompt, and optionally the expanded ids:
//!
//! ```json
//! "verl": {"prompt_len": 9123,
//!          "mm_layout": {"v": 1, "items": [["<uuid>", 120, 1024], ...],
//!                        "ids": [ ...expanded token ids... ]}}
//! ```
//!
//! identifier = `"uuid:" + uuid` (vLLM `_MM_HASH_TAG_UUID`, used when the
//! request has no mm processor kwargs). Without `ids` only the blocks before
//! the first image are hashable (the unexpanded and expanded prompts agree
//! there). Anything inconsistent fails closed: no prefix identity at all
//! (no cache credit), counted in `vllm_router_pd_mm_layout_total{outcome}`.

use serde_json::Value;

use crate::engine_block_hash::MmItem;

pub const UUID_TAG: &str = "uuid:";

/// What the router hashes for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashView {
    /// Token ids in engine (expanded) positions; for an image request
    /// without `ids`, the text prefix before the first image only.
    pub tokens: Vec<u32>,
    pub mm: Vec<MmItem>,
}

impl HashView {
    pub fn is_multimodal(&self) -> bool {
        !self.mm.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutOutcome {
    Text,
    Full,
    TextPrefix,
    Invalid(&'static str),
}

impl LayoutOutcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Full => "full",
            Self::TextPrefix => "text_prefix",
            Self::Invalid(why) => why,
        }
    }
}

fn token_ids(request: &Value) -> Option<Vec<u32>> {
    request
        .get("token_ids")?
        .as_array()?
        .iter()
        .map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
        .collect()
}

/// The request's hash view and how it was obtained. `None` = no prefix
/// identity (no token ids, or an invalid layout).
pub fn hash_view(request: &Value) -> (Option<HashView>, LayoutOutcome) {
    let layout = request.get("verl").and_then(|v| v.get("mm_layout"));
    let Some(layout) = layout.filter(|l| !l.is_null()) else {
        return match token_ids(request) {
            Some(tokens) => (Some(HashView { tokens, mm: Vec::new() }), LayoutOutcome::Text),
            None => (None, LayoutOutcome::Invalid("no_token_ids")),
        };
    };
    match parse_layout(request, layout) {
        Ok((view, outcome)) => (Some(view), outcome),
        Err(why) => (None, LayoutOutcome::Invalid(why)),
    }
}

fn parse_layout(request: &Value, layout: &Value) -> Result<(HashView, LayoutOutcome), &'static str> {
    if layout.get("v").and_then(Value::as_u64) != Some(1) {
        return Err("bad_version");
    }
    let items = layout
        .get("items")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("no_items")?;
    let mut mm = Vec::with_capacity(items.len());
    let mut end = 0usize;
    for item in items {
        let parts = item.as_array().filter(|p| p.len() == 3).ok_or("bad_item")?;
        let uuid = parts[0].as_str().filter(|u| !u.is_empty()).ok_or("bad_item")?;
        let offset = parts[1].as_u64().ok_or("bad_item")? as usize;
        let length = parts[2].as_u64().filter(|l| *l > 0).ok_or("bad_item")? as usize;
        if offset < end {
            return Err("unsorted_or_overlapping");
        }
        end = offset + length;
        mm.push(MmItem {
            identifier: format!("{UUID_TAG}{uuid}"),
            offset,
            length,
        });
    }
    let prompt_len = super::pd_types::verl_prompt_len(request).map(|l| l as usize);
    match layout.get("ids").filter(|ids| !ids.is_null()) {
        Some(ids) => {
            let tokens: Vec<u32> = ids
                .as_array()
                .ok_or("bad_ids")?
                .iter()
                .map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
                .collect::<Option<_>>()
                .ok_or("bad_ids")?;
            if end > tokens.len() {
                return Err("item_past_prompt");
            }
            if prompt_len.is_some_and(|len| len != tokens.len()) {
                return Err("prompt_len_mismatch");
            }
            // the text before the first image is the same in both prompts
            if let Some(raw) = token_ids(request) {
                let first = mm[0].offset;
                if raw.len() < first || raw[..first] != tokens[..first] {
                    return Err("prefix_mismatch");
                }
            }
            Ok((HashView { tokens, mm }, LayoutOutcome::Full))
        }
        None => {
            let raw = token_ids(request).ok_or("no_token_ids")?;
            let first = mm[0].offset;
            if first > raw.len() {
                return Err("item_past_prompt");
            }
            if prompt_len.is_some_and(|len| end > len) {
                return Err("item_past_prompt");
            }
            Ok((
                HashView {
                    tokens: raw[..first].to_vec(),
                    mm: Vec::new(),
                },
                LayoutOutcome::TextPrefix,
            ))
        }
    }
}

/// The request's effective cache salt as the engine will see it, when the
/// router can know it: `verl.cache_salt`, else verl's namespace salt
/// `sampling_params.s6_cache_salt` (exact only while KV salt rotation is
/// off: a rotated salt only makes the exact index miss), else `cache_salt`.
pub fn cache_salt(request: &Value) -> Option<&str> {
    request
        .get("verl")
        .and_then(|v| v.get("cache_salt"))
        .or_else(|| request.get("sampling_params").and_then(|s| s.get("s6_cache_salt")))
        .or_else(|| request.get("cache_salt"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_requests_hash_their_token_ids() {
        let (view, outcome) = hash_view(&json!({"token_ids": [1, 2, 3]}));
        assert_eq!(outcome, LayoutOutcome::Text);
        assert_eq!(view.unwrap().tokens, vec![1, 2, 3]);
        assert_eq!(hash_view(&json!({})).1, LayoutOutcome::Invalid("no_token_ids"));
    }

    #[test]
    fn image_layout_with_expanded_ids() {
        let request = json!({
            "token_ids": [1, 2, 9, 3],
            "verl": {"prompt_len": 7, "mm_layout": {"v": 1, "items": [["abc", 2, 4]],
                     "ids": [1, 2, 9, 9, 9, 9, 3]}}
        });
        let (view, outcome) = hash_view(&request);
        assert_eq!(outcome, LayoutOutcome::Full);
        let view = view.unwrap();
        assert_eq!(view.tokens, vec![1, 2, 9, 9, 9, 9, 3]);
        assert_eq!(view.mm, vec![MmItem { identifier: "uuid:abc".into(), offset: 2, length: 4 }]);
    }

    #[test]
    fn image_layout_without_ids_hashes_the_text_prefix_only() {
        let request = json!({
            "token_ids": [1, 2, 9, 3],
            "verl": {"mm_layout": {"v": 1, "items": [["abc", 2, 4]]}}
        });
        let (view, outcome) = hash_view(&request);
        assert_eq!(outcome, LayoutOutcome::TextPrefix);
        assert_eq!(view.unwrap(), HashView { tokens: vec![1, 2], mm: vec![] });
    }

    #[test]
    fn inconsistent_layouts_fail_closed() {
        let bad = |layout: Value, prompt_len: Option<u64>| {
            let mut verl = json!({"mm_layout": layout});
            if let Some(len) = prompt_len {
                verl["prompt_len"] = json!(len);
            }
            hash_view(&json!({"token_ids": [1, 2, 9, 3], "verl": verl}))
        };
        for (layout, len, why) in [
            (json!({"v": 2, "items": [["a", 0, 1]]}), None, "bad_version"),
            (json!({"v": 1, "items": []}), None, "no_items"),
            (json!({"v": 1, "items": [["a", 0, 0]]}), None, "bad_item"),
            (json!({"v": 1, "items": [["", 0, 1]]}), None, "bad_item"),
            (json!({"v": 1, "items": [["a", 2, 3], ["b", 3, 1]]}), None, "unsorted_or_overlapping"),
            (json!({"v": 1, "items": [["a", 2, 9]], "ids": [1, 2, 9]}), None, "item_past_prompt"),
            (json!({"v": 1, "items": [["a", 2, 1]], "ids": [1, 2, 9]}), Some(4), "prompt_len_mismatch"),
            (json!({"v": 1, "items": [["a", 2, 1]], "ids": [1, 5, 9]}), None, "prefix_mismatch"),
            (json!({"v": 1, "items": [["a", 2, 1]], "ids": [1, 2, -1]}), None, "bad_ids"),
            (json!({"v": 1, "items": [["a", 9, 1]]}), None, "item_past_prompt"),
        ] {
            let (view, outcome) = bad(layout, len);
            assert!(view.is_none());
            assert_eq!(outcome, LayoutOutcome::Invalid(why));
        }
    }

    #[test]
    fn cache_salt_sources_in_order() {
        assert_eq!(cache_salt(&json!({"verl": {"cache_salt": "a"}, "cache_salt": "c"})), Some("a"));
        assert_eq!(cache_salt(&json!({"sampling_params": {"s6_cache_salt": "b"}})), Some("b"));
        assert_eq!(cache_salt(&json!({"cache_salt": "c"})), Some("c"));
        assert_eq!(cache_salt(&json!({"cache_salt": ""})), None);
    }

    /// End to end against the kv12 engine oracle: a verl request body
    /// (`token_ids` + `verl.mm_layout` + the namespace salt) hashes, through
    /// [`hash_view`] / [`cache_salt`] and the engine hasher, to the engine's
    /// own block hashes, and the exact index fed those hashes as engine
    /// events matches the whole prompt.
    #[test]
    fn request_body_hashes_equal_the_engine_oracle_and_match_the_index() {
        use crate::engine_block_hash::{EngineBlockHasher, EngineHashAlgo, HashInputs, DEFAULT_NONE_HASH_SEED};
        use crate::kv_index::exact::{key_of, ExactKvIndex};
        use crate::kv_index::RoutableTarget;
        let oracle: Value = serde_json::from_str(include_str!(
            "../../../tests/rust/fixtures/kv_engine_hash/engine_hash_oracle.json"
        ))
        .unwrap();
        let mut checked = 0;
        for case in oracle["cases"].as_array().unwrap() {
            if case["lora"].is_object() || case["lora"].is_array() || case["weight_version"].is_string()
                || case["lookahead"].as_u64() != Some(0)
            {
                continue; // not request-body fields
            }
            let tokens: Vec<u64> = case["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
            let items = case["mm"].as_array().unwrap();
            let mut verl = json!({"prompt_len": tokens.len()});
            // the unexpanded body agrees with the expanded prompt before the first image
            let first = items.first().map_or(tokens.len(), |i| i[1].as_u64().unwrap() as usize);
            if !items.is_empty() {
                verl["mm_layout"] = json!({"v": 1, "items": items, "ids": tokens});
            }
            let mut body = json!({"token_ids": tokens[..first].to_vec(), "verl": verl});
            if let Some(salt) = case["cache_salt"].as_str() {
                body["sampling_params"] = json!({"s6_cache_salt": salt});
            }
            if items.is_empty() {
                body["token_ids"] = json!(tokens);
            }
            let (view, _) = hash_view(&body);
            let view = view.unwrap();
            let hasher = EngineBlockHasher::new(
                EngineHashAlgo::parse(case["algo"].as_str().unwrap()).unwrap(),
                case["block_size"].as_u64().unwrap() as usize,
                0,
                case["seed"].as_str().unwrap_or(DEFAULT_NONE_HASH_SEED),
            );
            let hashes = hasher.block_hashes(&HashInputs {
                tokens: &view.tokens,
                mm: &view.mm,
                cache_salt: cache_salt(&body),
                weight_version: None,
                lora: None,
            });
            let hex: Vec<String> = hashes.iter().map(|h| h.iter().map(|b| format!("{b:02x}")).collect()).collect();
            let want: Vec<String> = case["block_hashes"].as_array().unwrap().iter().map(|h| h.as_str().unwrap().to_owned()).collect();
            assert_eq!(hex, want, "{}", case["name"]);
            // the engine's events carry these hashes: the index matches all blocks
            let index = ExactKvIndex::new(std::time::Duration::from_secs(60));
            let target = RoutableTarget { instance_id: std::sync::Arc::from("p"), dp_rank: 0 };
            let keys: Vec<u64> = hashes.iter().map(|h| key_of(h)).collect();
            index.store_device(&target, &keys);
            assert_eq!(index.match_prefix(&keys).device_blocks(&target) as usize, keys.len());
            checked += 1;
        }
        assert!(checked >= 20, "{checked}");
    }
}
