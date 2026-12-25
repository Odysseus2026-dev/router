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
use axum::http::HeaderMap;
use bytes::{BufMut, Bytes, BytesMut};
use serde_json::Value;

pub const FRAME_MEDIA: &str = "application/x-verl-pd-frame";
pub const FRAME_MAGIC: &[u8; 4] = b"VPF1";
pub const FRAME_KEY: &str = "verl_frame";

/// A frame body's payload: the token ids and the blobs after its header.
#[derive(Debug, Clone)]
pub struct PdFrame {
    payload: Bytes,
    n_tokens: usize,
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
/// header that carries `token_ids`, or a payload that is not exactly the size the header says.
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
    let want = n_tokens
        .checked_mul(4)
        .and_then(|tokens| tokens.checked_add(blobs))
        .ok_or_else(|| format!("bad {FRAME_KEY} sizes"))?;
    let payload = body.slice(start..);
    if payload.len() as u64 != want {
        return Err(format!(
            "payload of {} bytes, the header says {want} ({n_tokens} tokens, {blobs} blob bytes)",
            payload.len()
        ));
    }
    Ok((
        header,
        PdFrame {
            payload,
            n_tokens: n_tokens as usize,
        },
    ))
}

impl PdFrame {
    /// The prompt's token ids as the JSON path reads `token_ids` (`as_u64` each): `None`
    /// when one is negative.
    pub fn token_ids(&self) -> Option<Vec<u64>> {
        self.payload[..4 * self.n_tokens]
            .chunks_exact(4)
            .map(|id| u64::try_from(i32::from_le_bytes(id.try_into().unwrap())).ok())
            .collect()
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
