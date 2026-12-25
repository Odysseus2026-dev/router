//! [V2-WIRE 2026-12-25] verl's binary PD request frame (verl `pd_http.FRAME_MEDIA`) on
//! `/inference/v1/generate`: a small JSON header and the payload (token ids as int32 LE,
//! then the image blobs) that the router forwards to P and D unchanged. The JSON body of a
//! 180K-token prompt cost ~25 ms of router CPU (typed parse, a 72-byte `Value` per token held
//! while P runs, clone, two leg serializations, two policy-text serializations) and each MB
//! of base64 images ~7 ms; the frame header is a few hundred bytes.
//!
//! Layout (v1): `b"VPF1"` | u32 LE header length H | header: UTF-8 JSON object = the JSON
//! body without `token_ids` (its `pd_mm` without `raw`), `verl.prompt_len` set,
//! `verl_frame = {"n_tokens": N, "mm_raw": [blob lengths]}` | N int32 LE token ids | the
//! blobs. The total length is exactly 8 + H + 4 N + sum(mm_raw). The router edits the header
//! only (prefill sampling params, `kv_transfer_params`).
//!
//! [ROUTER-V2 2026-12-25] `verl_frame.mm_ids = M` (optional, CONTRACT.md 约定补充 4 G): an
//! image request's expanded ids (what the JSON body carries as `verl.mm_layout.ids`; the
//! header's `verl.mm_layout` then has no `ids`) follow the token ids as M int32 LE; total
//! 8 + H + 4 N + 4 M + sum(mm_raw). A frame without `mm_ids` is the v1 frame above. verl sends
//! the segment only to a router whose probe answer names [`FRAME_MM_IDS`].
use axum::http::HeaderMap;
use bytes::{BufMut, Bytes, BytesMut};
use serde_json::Value;

pub const FRAME_MEDIA: &str = "application/x-verl-pd-frame";
pub const FRAME_MAGIC: &[u8; 4] = b"VPF1";
pub const FRAME_KEY: &str = "verl_frame";
/// [ROUTER-V2] The expanded-ids segment's key in `verl_frame`; named in the 400 answer of a
/// malformed frame (verl's probe) to say this router reads it.
pub const FRAME_MM_IDS: &str = "mm_ids";

/// A frame body's payload: the token ids and the blobs after its header.
#[derive(Debug, Clone)]
pub struct PdFrame {
    payload: Bytes,
    n_tokens: usize,
    /// [ROUTER-V2] the expanded-ids segment's length (0: none)
    n_mm_ids: usize,
}

/// Whether the request's `Content-Type` is the frame media type.
pub fn is_frame(headers: Option<&HeaderMap>) -> bool {
    headers
        .and_then(|headers| headers.get(axum::http::header::CONTENT_TYPE))
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media| media.trim().eq_ignore_ascii_case(FRAME_MEDIA))
}

/// Split a frame body into its header (a JSON object) and payload. `Err` is the reason of a
/// 400: no frame, a header that is not an object with `verl.prompt_len` and `verl_frame`, a
/// header that carries `token_ids`, or a payload that is not exactly the size the header says
/// ([ROUTER-V2] an `mm_ids` segment needs a `verl.mm_layout` without `ids`, as verl's
/// `decode_frame` does).
pub fn parse(body: Bytes) -> Result<(Value, PdFrame), String> {
    if body.len() < 8 || &body[..4] != FRAME_MAGIC {
        return Err(format!("not a VPF1 frame ({} bytes)", body.len()));
    }
    let header_len = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
    let start = 8usize
        .checked_add(header_len)
        .filter(|&start| start <= body.len())
        .ok_or_else(|| format!("header of {header_len} bytes past the end ({} bytes)", body.len()))?;
    let header: Value = serde_json::from_slice(&body[8..start])
        .map_err(|error| format!("header is not JSON: {error}"))?;
    if !header.is_object() || header.get("token_ids").is_some() {
        return Err("header is not an object without token_ids".into());
    }
    if header.get("verl").and_then(|verl| verl.get("prompt_len")).and_then(Value::as_u64).is_none() {
        return Err("header without verl.prompt_len".into());
    }
    let frame = header.get(FRAME_KEY);
    let n_tokens = frame
        .and_then(|frame| frame.get("n_tokens"))
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("header without {FRAME_KEY}.n_tokens"))?;
    let blobs = match frame.and_then(|frame| frame.get("mm_raw")) {
        None => Some(0u64),
        Some(lens) => lens.as_array().and_then(|lens| {
            lens.iter()
                .try_fold(0u64, |sum, len| sum.checked_add(len.as_u64()?))
        }),
    }
    .ok_or_else(|| format!("bad {FRAME_KEY}.mm_raw"))?;
    let n_mm_ids = match frame.and_then(|frame| frame.get(FRAME_MM_IDS)) {
        None => 0,
        Some(m) => m.as_u64().ok_or_else(|| format!("bad {FRAME_KEY}.{FRAME_MM_IDS}"))?,
    };
    if n_mm_ids > 0 {
        let layout = header.get("verl").and_then(|verl| verl.get("mm_layout"));
        if !layout.is_some_and(|layout| layout.is_object() && layout.get("ids").is_none()) {
            return Err(format!("{n_mm_ids} mm ids but no verl.mm_layout (without ids)"));
        }
    }
    let want = n_tokens
        .checked_add(n_mm_ids)
        .and_then(|ids| ids.checked_mul(4))
        .and_then(|ids| ids.checked_add(blobs))
        .ok_or_else(|| format!("bad {FRAME_KEY} sizes"))?;
    let payload = body.slice(start..);
    if payload.len() as u64 != want {
        return Err(format!(
            "payload of {} bytes, the header says {want} ({n_tokens} tokens, {n_mm_ids} mm ids, {blobs} blob bytes)",
            payload.len()
        ));
    }
    Ok((
        header,
        PdFrame {
            payload,
            n_tokens: n_tokens as usize,
            n_mm_ids: n_mm_ids as usize,
        },
    ))
}

impl PdFrame {
    /// The prompt's token ids as the JSON path reads `token_ids` (`as_u64` each): `None`
    /// when one is negative.
    pub fn token_ids(&self) -> Option<Vec<u64>> {
        int32_ids(&self.payload[..4 * self.n_tokens])
    }

    /// [ROUTER-V2] [`Self::token_ids`] as the hash view reads `token_ids` (u32 each).
    pub fn token_ids_u32(&self) -> Option<Vec<u32>> {
        int32_ids(&self.payload[..4 * self.n_tokens])
    }

    /// [ROUTER-V2] Whether the frame carries the expanded-ids segment.
    pub fn has_mm_ids(&self) -> bool {
        self.n_mm_ids > 0
    }

    /// [ROUTER-V2] The expanded ids (`verl.mm_layout.ids` of the JSON body): `None` without
    /// the segment or when one is negative (the JSON path's `bad_ids`).
    pub fn mm_ids(&self) -> Option<Vec<u32>> {
        let start = 4 * self.n_tokens;
        self.has_mm_ids()
            .then(|| int32_ids(&self.payload[start..start + 4 * self.n_mm_ids]))
            .flatten()
    }

    /// [D-META x V2-WIRE] The D leg of a dmeta request takes no pixels: drop the image blobs
    /// from the payload and from `header`'s `verl_frame.mm_raw` (the frame form of the JSON
    /// path's dropped `pd_mm.raw`). Returns the blob bytes dropped.
    pub fn drop_blobs(&mut self, header: &mut Value) -> usize {
        let ids = 4 * (self.n_tokens + self.n_mm_ids);
        let dropped = self.payload.len() - ids;
        if let Some(frame) = header.get_mut(FRAME_KEY).and_then(Value::as_object_mut) {
            frame.insert("mm_raw".into(), Value::Array(Vec::new()));
        }
        self.payload.truncate(ids);
        dropped
    }

    /// One leg's body: `header` (the edited header) + the payload unchanged. The frame then
    /// points at the payload inside the returned body (no second copy while the leg runs).
    pub fn leg_body(&mut self, header: &Value) -> Result<Bytes, serde_json::Error> {
        let head = serde_json::to_vec(header)?;
        let mut body = BytesMut::with_capacity(8 + head.len() + self.payload.len());
        body.put_slice(FRAME_MAGIC);
        body.put_u32_le(head.len() as u32);
        body.put_slice(&head);
        body.put_slice(&self.payload);
        let body = body.freeze();
        self.payload = body.slice(8 + head.len()..);
        Ok(body)
    }
}

/// int32 LE ids as the JSON path reads them: `None` when one does not fit `T` (negative).
fn int32_ids<T: TryFrom<i32>>(bytes: &[u8]) -> Option<Vec<T>> {
    bytes
        .chunks_exact(4)
        .map(|id| T::try_from(i32::from_le_bytes(id.try_into().unwrap())).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn frame(header: &Value, payload: &[u8]) -> Bytes {
        let head = serde_json::to_vec(header).unwrap();
        let mut body = FRAME_MAGIC.to_vec();
        body.extend_from_slice(&(head.len() as u32).to_le_bytes());
        body.extend_from_slice(&head);
        body.extend_from_slice(payload);
        Bytes::from(body)
    }

    fn header(n: u64, mm_raw: Value) -> Value {
        json!({"request_id": "r", "sampling_params": {"max_tokens": 9}, "stream": false,
               "verl": {"session_id": "s", "prompt_len": n + 1000,
                        "kwargs": {"pd_mm": {"v": 1, "sha1": ["x"], "prompt_len": n + 1000}}},
               FRAME_KEY: {"n_tokens": n, "mm_raw": mm_raw}})
    }

    fn ids_payload(ids: &[i32]) -> Vec<u8> {
        ids.iter().flat_map(|id| id.to_le_bytes()).collect()
    }

    #[test]
    fn parse_and_reframe_keep_the_payload() {
        let ids: Vec<i32> = (0..1000).map(|t| t * 151 % 155_000).collect();
        let mut payload = ids_payload(&ids);
        payload.extend_from_slice(b"QUJD");
        payload.extend_from_slice(b"RA==");
        let body = frame(&header(1000, json!([4, 4])), &payload);
        let (mut h, mut f) = parse(body).unwrap();
        assert_eq!(h, header(1000, json!([4, 4])));
        assert_eq!(
            f.token_ids().unwrap(),
            ids.iter().map(|&t| t as u64).collect::<Vec<_>>()
        );
        h["sampling_params"]["max_tokens"] = json!(1);
        h["kv_transfer_params"] = json!({"do_remote_decode": true});
        let leg = f.leg_body(&h).unwrap();
        let (h2, f2) = parse(leg.clone()).unwrap();
        assert_eq!(h2, h);
        assert_eq!(&f2.payload[..], &payload[..]);
        // the frame now shares the leg's buffer: no second copy of the payload
        assert_eq!(f.payload.as_ptr(), leg[leg.len() - payload.len()..].as_ptr());
        assert_eq!(f.token_ids(), f2.token_ids());
    }

    #[test]
    fn negative_ids_are_no_prefix_tokens_as_in_json() {
        let body = frame(&header(3, json!([])), &ids_payload(&[5, -1, 7]));
        let (_, f) = parse(body).unwrap();
        assert_eq!(f.token_ids(), None);
        let json_view = json!({"token_ids": [5, -1, 7]});
        let from_json: Option<Vec<u64>> = json_view["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_u64)
            .collect();
        assert_eq!(from_json, None);
        let (_, empty) = parse(frame(&header(0, json!([])), b"")).unwrap();
        assert_eq!(empty.token_ids(), Some(vec![]));
    }

    #[test]
    fn malformed_frames_are_refused() {
        let ok = header(2, json!([]));
        let two = ids_payload(&[1, 2]);
        let mut with_ids = ok.clone();
        with_ids["token_ids"] = json!([1, 2]);
        let mut no_len = ok.clone();
        no_len["verl"].as_object_mut().unwrap().remove("prompt_len");
        let mut no_frame = ok.clone();
        no_frame.as_object_mut().unwrap().remove(FRAME_KEY);
        let cases: Vec<(Bytes, &str)> = vec![
            (Bytes::from_static(b""), "not a VPF1 frame"),
            (Bytes::from_static(b"VPF2\0\0\0\0{}"), "not a VPF1 frame"),
            (Bytes::from_static(b"VPF1\xff\0\0\0{}"), "past the end"),
            (Bytes::from_static(b"VPF1\x03\0\0\0{x}"), "not JSON"),
            (frame(&json!([1]), b""), "not an object"),
            (frame(&with_ids, &two), "without token_ids"),
            (frame(&no_len, &two), "verl.prompt_len"),
            (frame(&no_frame, &two), "n_tokens"),
            (frame(&header(2, json!([-1])), &two), "mm_raw"),
            (frame(&header(2, json!("4")), &two), "mm_raw"),
            (frame(&ok, &two[..4]), "the header says 8"),
            (frame(&ok, &[two.clone(), b"x".to_vec()].concat()), "the header says 8"),
            (frame(&header(u64::MAX / 2, json!([])), &two), "sizes"),
        ];
        for (body, want) in cases {
            let error = parse(body).unwrap_err();
            assert!(error.contains(want), "{error:?} lacks {want:?}");
        }
    }

    /// [ROUTER-V2] A frame with the expanded-ids segment (verl c881de857 `encode_frame(body,
    /// mm_ids=True)`): token ids, then M int32 expanded ids, then the blobs; re-framed legs keep
    /// it byte for byte; a frame without it reads exactly as before.
    #[test]
    fn mm_ids_segment_after_the_token_ids() {
        let raw = [24593, 31121, 1805, 29, 74198];
        let expanded = [24593, 25, 154830, 0, 0, 154831, 74198];
        let mut h = header(5, json!([4]));
        h["verl"]["prompt_len"] = json!(7);
        h["verl"]["mm_layout"] = json!({"v": 1, "items": [["u", 2, 4]]});
        h[FRAME_KEY]["mm_ids"] = json!(7);
        let mut payload = ids_payload(&raw);
        payload.extend_from_slice(&ids_payload(&expanded));
        payload.extend_from_slice(b"QUJD");
        let (mut hh, mut f) = parse(frame(&h, &payload)).unwrap();
        assert!(f.has_mm_ids());
        assert_eq!(f.token_ids_u32().unwrap(), raw.map(|t| t as u32).to_vec());
        assert_eq!(f.token_ids().unwrap(), raw.map(|t| t as u64).to_vec());
        assert_eq!(f.mm_ids().unwrap(), expanded.map(|t| t as u32).to_vec());
        hh["kv_transfer_params"] = json!({"do_remote_decode": true});
        let leg = f.leg_body(&hh).unwrap();
        let (h2, f2) = parse(leg.clone()).unwrap();
        assert_eq!(h2, hh);
        assert_eq!(&f2.payload[..], &payload[..]);
        assert_eq!(f2.mm_ids(), f.mm_ids());
        // a negative expanded id: no ids (the JSON path's bad_ids)
        let mut bad = ids_payload(&raw);
        bad.extend_from_slice(&ids_payload(&[1, -2, 3, 4, 5, 6, 7]));
        bad.extend_from_slice(b"QUJD");
        assert_eq!(parse(frame(&h, &bad)).unwrap().1.mm_ids(), None);
        // without the segment: as before (no mm ids, the v1 length rule)
        let (_, old) = parse(frame(&header(5, json!([4])), &[ids_payload(&raw), b"QUJD".to_vec()].concat())).unwrap();
        assert!(!old.has_mm_ids());
        assert_eq!(old.mm_ids(), None);
        assert_eq!(old.token_ids_u32().unwrap(), raw.map(|t| t as u32).to_vec());
        let mut zero = header(5, json!([4]));
        zero[FRAME_KEY]["mm_ids"] = json!(0);
        assert!(!parse(frame(&zero, &[ids_payload(&raw), b"QUJD".to_vec()].concat())).unwrap().1.has_mm_ids());
    }

    #[test]
    fn malformed_mm_ids_frames_are_refused() {
        let raw = ids_payload(&[1, 2]);
        let with = |layout: Option<Value>, m: Value| {
            let mut h = header(2, json!([]));
            if let Some(layout) = layout {
                h["verl"]["mm_layout"] = layout;
            }
            h[FRAME_KEY]["mm_ids"] = m;
            h
        };
        let seg = ids_payload(&[1, 9, 9, 2]);
        let both = [raw.clone(), seg.clone()].concat();
        let layout = json!({"v": 1, "items": [["u", 1, 2]]});
        let cases: Vec<(Bytes, &str)> = vec![
            (frame(&with(None, json!(4)), &both), "no verl.mm_layout"),
            (frame(&with(Some(json!({"v": 1, "items": [], "ids": [1]})), json!(4)), &both), "no verl.mm_layout"),
            (frame(&with(Some(layout.clone()), json!("4")), &both), "bad verl_frame.mm_ids"),
            (frame(&with(Some(layout.clone()), json!(-1)), &both), "bad verl_frame.mm_ids"),
            (frame(&with(Some(layout.clone()), json!(4)), &raw), "the header says 24"),
            (frame(&with(Some(layout.clone()), json!(4)), &[both.clone(), b"x".to_vec()].concat()), "the header says 24"),
            (frame(&with(Some(layout.clone()), json!(u64::MAX / 2)), &both), "sizes"),
        ];
        for (body, want) in cases {
            let error = parse(body).unwrap_err();
            assert!(error.contains(want), "{error:?} lacks {want:?}");
        }
        assert!(parse(frame(&with(Some(layout), json!(4)), &both)).is_ok());
    }

    /// [D-META x V2-WIRE] The D leg of a dmeta frame: no blobs, `mm_raw` empty, ids kept.
    #[test]
    fn drop_blobs_keeps_the_ids() {
        let mut h = header(2, json!([4, 4]));
        h["verl"]["mm_layout"] = json!({"v": 1, "items": [["u", 1, 2]]});
        h[FRAME_KEY]["mm_ids"] = json!(4);
        let ids = [ids_payload(&[1, 2]), ids_payload(&[1, 9, 9, 2])].concat();
        let (mut hh, mut f) = parse(frame(&h, &[ids.clone(), b"QUJDRA==".to_vec()].concat())).unwrap();
        assert_eq!(f.drop_blobs(&mut hh), 8);
        assert_eq!(hh[FRAME_KEY], json!({"n_tokens": 2, "mm_raw": [], "mm_ids": 4}));
        let leg = f.leg_body(&hh).unwrap();
        let (h2, f2) = parse(leg).unwrap();
        assert_eq!(h2, hh);
        assert_eq!(&f2.payload[..], &ids[..]);
        assert_eq!(f2.mm_ids().unwrap(), vec![1, 9, 9, 2]);
        assert_eq!(f.drop_blobs(&mut hh), 0);
    }

    #[test]
    fn media_type() {
        let mut headers = HeaderMap::new();
        assert!(!is_frame(Some(&headers)) && !is_frame(None));
        headers.insert("content-type", "application/json".parse().unwrap());
        assert!(!is_frame(Some(&headers)));
        headers.insert("content-type", "Application/X-Verl-PD-Frame; v=1".parse().unwrap());
        assert!(is_frame(Some(&headers)));
    }
}
