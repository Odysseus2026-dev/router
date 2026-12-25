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
//!
//! [ROUTER-V2 MERGE 12-25] With `ids` the text before the first image is NOT
//! compared with `token_ids` (CONTRACT.md 约定补充 4 H): the formal VL
//! tokenizer merges the image marker with its neighbours (`"Picture:<image>"`
//! -> `":<"`), the engine splits and re-encodes, so the expanded text before
//! the first image legitimately differs from the unexpanded `token_ids`; verl
//! asserts `ids` == the engine's expanded ids. Without `ids` nothing changes.
//!
//! [V2-WIRE] A frame request's ids live in the frame payload
//! ([`hash_view_of`]): `token_ids` = its token ids, `ids` = its `mm_ids`
//! segment when the header's layout has none.

use serde_json::Value;

use super::pd_frame::PdFrame;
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
    hash_view_of(request, None)
}

/// [`hash_view`] of a JSON body (`frame` None) or of a frame's header with
/// its payload ([V2-WIRE]): the same view for the same request either way.
pub fn hash_view_of(request: &Value, frame: Option<&PdFrame>) -> (Option<HashView>, LayoutOutcome) {
    let raw = || match frame {
        Some(frame) => frame.token_ids_u32(),
        None => token_ids(request),
    };
    let layout = request.get("verl").and_then(|v| v.get("mm_layout"));
    let Some(layout) = layout.filter(|l| !l.is_null()) else {
        return match raw() {
            Some(tokens) => (Some(HashView { tokens, mm: Vec::new() }), LayoutOutcome::Text),
            None => (None, LayoutOutcome::Invalid("no_token_ids")),
        };
    };
    match parse_layout(request, layout, frame, raw) {
        Ok((view, outcome)) => (Some(view), outcome),
        Err(why) => (None, LayoutOutcome::Invalid(why)),
    }
}

fn parse_layout(
    request: &Value,
    layout: &Value,
    frame: Option<&PdFrame>,
    raw: impl Fn() -> Option<Vec<u32>>,
) -> Result<(HashView, LayoutOutcome), &'static str> {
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
    // the expanded ids: the JSON layout's `ids`, else a frame's `mm_ids` segment
    let ids: Option<Result<Vec<u32>, &'static str>> = match layout.get("ids").filter(|ids| !ids.is_null()) {
        Some(ids) => Some(
            ids.as_array()
                .ok_or("bad_ids")?
                .iter()
                .map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
                .collect::<Option<_>>()
                .ok_or("bad_ids"),
        ),
        None => frame
            .filter(|frame| frame.has_mm_ids())
            .map(|frame| frame.mm_ids().ok_or("bad_ids")),
    };
    match ids {
        Some(tokens) => {
            let tokens = tokens?;
            if end > tokens.len() {
                return Err("item_past_prompt");
            }
            if prompt_len.is_some_and(|len| len != tokens.len()) {
                return Err("prompt_len_mismatch");
            }
            // [ROUTER-V2 MERGE] no comparison with `token_ids` before the
            // first image (CONTRACT H): a merged marker legitimately differs
            Ok((HashView { tokens, mm }, LayoutOutcome::Full))
        }
        None => {
            let raw = raw().ok_or("no_token_ids")?;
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
            (json!({"v": 1, "items": [["a", 2, 1]], "ids": [1, 2, -1]}), None, "bad_ids"),
            (json!({"v": 1, "items": [["a", 9, 1]]}), None, "item_past_prompt"),
        ] {
            let (view, outcome) = bad(layout, len);
            assert!(view.is_none());
            assert_eq!(outcome, LayoutOutcome::Invalid(why));
        }
    }

    /// [ROUTER-V2 MERGE] CONTRACT H: with `ids` the text before the first
    /// image is not compared with `token_ids` (was `prefix_mismatch`).
    #[test]
    fn ids_differing_from_token_ids_before_the_first_image_are_full() {
        let request = json!({"token_ids": [1, 2, 9, 3],
                             "verl": {"mm_layout": {"v": 1, "items": [["a", 2, 1]], "ids": [1, 5, 9]}}});
        let (view, outcome) = hash_view(&request);
        assert_eq!(outcome, LayoutOutcome::Full);
        assert_eq!(view.unwrap().tokens, vec![1, 5, 9]);
    }

    /// verl's body of `"Picture:<image>"` under the formal VL tokenizer
    /// (agens_vl_tokenizer_1106; e2e case real-bare): `":<"` (31121) merges
    /// the marker with the colon, the engine's split fallback re-encodes
    /// `":"` (25), so `token_ids[..2] != ids[..2]`. The router hashes `ids`
    /// to the kv12 engine's own block hashes (sha256, bs 4, the namespace
    /// salt). Without `ids` the request keeps the text-prefix rule.
    fn picture_colon_image() -> Value {
        json!({"request_id": "r-real-bare", "token_ids": [24593, 31121, 1805, 29, 74198, 432, 13],
               "sampling_params": {"max_tokens": 8, "s6_cache_salt": "opd:sess-1:7"}, "stream": false,
               "verl": {"session_id": "s", "prompt_len": 9,
                        "kwargs": {"pd_mm": {"v": 1, "raw": ["aGVsbG8="], "transparency": ["convert_rgb"],
                                             "sha1": ["c6f66dd60f55c0072044c5806cf127ee87420b92"], "prompt_len": 9,
                                             "mm_pos": [[2, 4]]}},
                        "mm_layout": {"v": 1,
                                      "items": [["c6f66dd60f55c0072044c5806cf127ee87420b92:convert_rgb", 2, 4]],
                                      "ids": [24593, 25, 154830, 0, 0, 154831, 74198, 432, 13]}}})
    }

    fn engine_hex(view: &HashView, request: &Value, algo: &str, block_size: usize) -> Vec<String> {
        use crate::engine_block_hash::{EngineBlockHasher, EngineHashAlgo, HashInputs, DEFAULT_NONE_HASH_SEED};
        let hasher =
            EngineBlockHasher::new(EngineHashAlgo::parse(algo).unwrap(), block_size, 0, DEFAULT_NONE_HASH_SEED);
        hasher
            .block_hashes(&HashInputs {
                tokens: &view.tokens,
                mm: &view.mm,
                cache_salt: cache_salt(request),
                weight_version: None,
                lora: None,
            })
            .iter()
            .map(|h| h.iter().map(|b| format!("{b:02x}")).collect())
            .collect()
    }

    #[test]
    fn merged_marker_with_ids_hashes_to_the_engine_blocks() {
        let request = picture_colon_image();
        let (view, outcome) = hash_view(&request);
        assert_eq!(outcome, LayoutOutcome::Full);
        let view = view.unwrap();
        assert_eq!(
            view.mm,
            vec![MmItem {
                identifier: "uuid:c6f66dd60f55c0072044c5806cf127ee87420b92:convert_rgb".into(),
                offset: 2,
                length: 4
            }]
        );
        assert_eq!(
            engine_hex(&view, &request, "sha256", 4),
            [
                "d85e0b9e3080ced512cd807f907c303017d04a7cadd064222d3a4c59b643ff5b",
                "acc6ff39482d7155f555524ac45ba41803f8748515a0dcc859bcf115e21a333e"
            ]
        );
        // without ids: unchanged (the text before the first image, from token_ids)
        let mut no_ids = request.clone();
        no_ids["verl"]["mm_layout"].as_object_mut().unwrap().remove("ids");
        assert_eq!(hash_view(&no_ids), (Some(HashView { tokens: vec![24593, 31121], mm: vec![] }), LayoutOutcome::TextPrefix));
    }

    /// verl's `encode_frame` of a JSON body (c881de857): the header without
    /// `token_ids` / `pd_mm.raw` / `mm_layout.ids`; the ids segment only with `mm_ids`.
    fn as_frame(body: &Value, mm_ids: bool) -> (Value, PdFrame) {
        use super::super::pd_frame::{parse, FRAME_KEY, FRAME_MAGIC};
        let int32 = |v: &Value| -> Vec<u8> {
            v.as_array().unwrap().iter().flat_map(|t| (t.as_i64().unwrap() as i32).to_le_bytes()).collect()
        };
        let mut header = body.clone();
        let tokens = header.as_object_mut().unwrap().remove("token_ids").unwrap();
        let mut payload = int32(&tokens);
        let mut frame = json!({"n_tokens": tokens.as_array().unwrap().len(), "mm_raw": []});
        if let Some(ids) = header.pointer_mut("/verl/mm_layout").and_then(Value::as_object_mut).and_then(|l| l.remove("ids")) {
            if mm_ids {
                payload.extend(int32(&ids));
                frame["mm_ids"] = json!(ids.as_array().unwrap().len());
            }
        }
        if let Some(raw) = header.pointer_mut("/verl/kwargs/pd_mm").and_then(Value::as_object_mut).and_then(|m| m.remove("raw")) {
            for blob in raw.as_array().unwrap() {
                let blob = blob.as_str().unwrap().as_bytes();
                frame["mm_raw"].as_array_mut().unwrap().push(json!(blob.len()));
                payload.extend_from_slice(blob);
            }
        }
        header[FRAME_KEY] = frame;
        let head = serde_json::to_vec(&header).unwrap();
        let mut bytes = FRAME_MAGIC.to_vec();
        bytes.extend_from_slice(&(head.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&head);
        bytes.extend_from_slice(&payload);
        parse(bytes::Bytes::from(bytes)).unwrap()
    }

    /// [V2-WIRE x ROUTER-V2] The same request on the JSON and frame paths has
    /// the same hash view, so the same engine block hashes and D prefix hashes:
    /// with ids (JSON `ids` / frame `mm_ids` segment), without ids (text
    /// prefix both ways: a frame router of before), and a text request.
    #[test]
    fn json_and_frame_paths_hash_alike() {
        // e2e case real-mixed-forms (formal VL tokenizer, three images, merged markers)
        let mixed = json!({"request_id": "r-real-mixed-forms", "token_ids": [64, 366, 1805, 51069, 366, 1805, 397, 66, 27, 1805, 29],
            "sampling_params": {"max_tokens": 8, "s6_cache_salt": "opd:sess-1:7"}, "stream": false,
            "verl": {"session_id": "s", "prompt_len": 21,
                     "kwargs": {"pd_mm": {"v": 1, "raw": ["QUJD", "REVGRw==", "SA=="], "prompt_len": 21}},
                     "mm_layout": {"v": 1, "items": [["5ccdcedd4e2e5160e7162e6975bd40e7c4d0441b:convert_rgb", 2, 3],
                                                     ["c6f66dd60f55c0072044c5806cf127ee87420b92:convert_rgb", 7, 4],
                                                     ["53d8d431a9031be5903dfc068e86f0b34e2467a6:convert_rgb", 13, 8]],
                                   "ids": [64, 220, 154830, 0, 154831, 65, 220, 154830, 0, 0, 154831, 198, 66,
                                           154830, 0, 0, 0, 0, 0, 0, 154831]}}});
        let mixed_want = [
            "c6af0b8f027538ef5d202f6384b52293f4fee56a01021e432de23f0f3616b78a",
            "f65a43695323a8e6de80dec0f06f5b4862a30a85ad3d16aec921d388d1dcb1be",
            "d0377f6a13c2083c56860556c5a45e7052292f4a3f6aa18eec472a877ed6a521",
            "5bfd1ec37d40932b73517e8ffdf5caa029b82639fa9e96909b8c633e09a0fbfd",
            "33ef57c74143dc44e8d9140bd230c8513ff1db9b790bb26dc3db19b99596bd21",
        ];
        let (json_view, outcome) = hash_view(&mixed);
        assert_eq!(outcome, LayoutOutcome::Full);
        let json_view = json_view.unwrap();
        assert_eq!(engine_hex(&json_view, &mixed, "sha256_cbor", 4), mixed_want);
        let (header, frame) = as_frame(&mixed, true);
        assert!(header.get("token_ids").is_none() && header["verl"]["mm_layout"].get("ids").is_none());
        let (frame_view, frame_outcome) = hash_view_of(&header, Some(&frame));
        assert_eq!(frame_outcome, LayoutOutcome::Full);
        let frame_view = frame_view.unwrap();
        assert_eq!(frame_view, json_view);
        assert_eq!(engine_hex(&frame_view, &header, "sha256_cbor", 4), mixed_want);
        for bs in [4, 8, 16, 64] {
            assert_eq!(
                super::super::pd_decode_prefix::block_hashes_mm(&frame_view.tokens, bs, &frame_view.mm),
                super::super::pd_decode_prefix::block_hashes_mm(&json_view.tokens, bs, &json_view.mm)
            );
        }
        // the merged "Picture:<image>" request both ways
        let bare = picture_colon_image();
        let (header, frame) = as_frame(&bare, true);
        assert_eq!(hash_view_of(&header, Some(&frame)), hash_view(&bare));
        assert_eq!(hash_view(&bare).1, LayoutOutcome::Full);
        // a frame without the segment (verl to a frame router of before): the text prefix, as JSON without ids
        let mut no_ids = mixed.clone();
        no_ids["verl"]["mm_layout"].as_object_mut().unwrap().remove("ids");
        let (header, frame) = as_frame(&mixed, false);
        assert!(!frame.has_mm_ids());
        let want = (Some(HashView { tokens: vec![64, 366], mm: vec![] }), LayoutOutcome::TextPrefix);
        assert_eq!(hash_view(&no_ids), want);
        assert_eq!(hash_view_of(&header, Some(&frame)), want);
        // a text request
        let text = json!({"request_id": "t", "token_ids": (0..200).collect::<Vec<u32>>(),
                          "sampling_params": {"s6_cache_salt": "x"}, "verl": {"prompt_len": 200}});
        let (header, frame) = as_frame(&text, true);
        assert_eq!(hash_view_of(&header, Some(&frame)), hash_view(&text));
        assert_eq!(hash_view(&text).1, LayoutOutcome::Text);
        // the frame's ids, not the header (no token_ids there): the header alone has no identity
        assert_eq!(hash_view(&header), (None, LayoutOutcome::Invalid("no_token_ids")));
        // a negative expanded id in the segment: bad_ids, as in JSON
        let mut neg = mixed.clone();
        neg["verl"]["mm_layout"]["ids"][3] = json!(-1);
        assert_eq!(hash_view(&neg), (None, LayoutOutcome::Invalid("bad_ids")));
        let (header, frame) = as_frame(&neg, true);
        assert_eq!(hash_view_of(&header, Some(&frame)), (None, LayoutOutcome::Invalid("bad_ids")));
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
