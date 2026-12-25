//! [ROUTER-V2 2026-12-25] Engine-exact vLLM prefix-cache block hashes,
//! multimodal included.
//!
//! A port of the kv12 engine's (`a004r3kv12`, vLLM `v1/core/kv_cache_utils.py`)
//! per-request block hasher, `get_request_block_hasher`:
//! - `hash_block_tokens`: `hash_fn((parent or NONE_HASH, tuple(block tokens),
//!   extra_keys))`;
//! - `generate_block_hash_extra_keys`: LoRA `("lora", name, path)`, then the
//!   multimodal `("mm", identifier, offset - block_start)` of every item
//!   overlapping the block (`_gen_mm_extra_hash_keys`), then on block 0 only
//!   `("cache_salt", salt)` and `("weight_version", version)`; `None` when
//!   empty;
//! - `generate_lookahead_block_hash_extra_keys` + the lookahead tuple
//!   `(extra_keys, *tokens[end:end+L])` (`num_hash_lookahead_tokens`, the
//!   drafter's lookahead);
//! - `init_none_hash`: `NONE_HASH = hash_fn(seed)`, the seed being
//!   `PYTHONHASHSEED` when set, else `"vllm-none-hash"`;
//! - `hash_fn` = `sha256` (`pickle.dumps(obj, HIGHEST_PROTOCOL)`, the
//!   engine's default `prefix_caching_hash_algo`) or `sha256_cbor`
//!   (`cbor2.dumps(obj, canonical=True)`).
//!
//! The pickle encoder reproduces CPython's C pickler (protocol 5) for exactly
//! the value shapes above: framing, MEMOIZE per bytes / str / tuple, and the
//! memo hits of the interned key literals (`"mm"`, `"lora"`, `"cache_salt"`,
//! `"weight_version"` are code constants, so their second use in one block is
//! a `BINGET`). Identifiers, salts and versions are distinct objects (the
//! engine core decodes each from IPC), so they are never memo hits.
//! Verified block for block against the engine's own functions:
//! `tests/rust/fixtures/kv_engine_hash/engine_hash_oracle.json`.

use sha2::{Digest, Sha256};

/// A full 32-byte engine block hash (`BlockHash`).
pub type EngineBlockHash = [u8; 32];

/// The engine's default `NONE_HASH` seed (`DEFAULT_NONE_HASH_SEED`).
pub const DEFAULT_NONE_HASH_SEED: &str = "vllm-none-hash";

/// `prefix_caching_hash_algo` values this router reproduces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineHashAlgo {
    /// `sha256`: SHA-256 of `pickle.dumps(obj, protocol=5)` (engine default).
    Sha256Pickle,
    /// `sha256_cbor`: SHA-256 of canonical CBOR.
    Sha256Cbor,
}

impl EngineHashAlgo {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim() {
            "" | "sha256" => Ok(Self::Sha256Pickle),
            "sha256_cbor" => Ok(Self::Sha256Cbor),
            other => Err(format!(
                "prefix caching hash algorithm '{other}' is not reproduced by the router (sha256 | sha256_cbor)"
            )),
        }
    }
}

/// One multimodal item of the request: the engine's
/// `MultiModalFeatureSpec.identifier` and `mm_position` (offset, length) in
/// the expanded prompt. Items are sorted by offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmItem {
    pub identifier: String,
    pub offset: usize,
    pub length: usize,
}

/// The request-side inputs of the engine's block hashes.
#[derive(Debug, Clone, Copy)]
pub struct HashInputs<'a> {
    /// The expanded prompt token ids (`mm_prompt_token_ids`).
    pub tokens: &'a [u32],
    pub mm: &'a [MmItem],
    pub cache_salt: Option<&'a str>,
    /// `Request.kv_weight_version` (bytes; empty = none).
    pub weight_version: Option<&'a [u8]>,
    /// `(lora_name, lora_path)`.
    pub lora: Option<(&'a str, &'a str)>,
}

impl<'a> HashInputs<'a> {
    pub fn text(tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            mm: &[],
            cache_salt: None,
            weight_version: None,
            lora: None,
        }
    }
}

/// `_gen_mm_extra_hash_keys`: the `(item index, offset - start)` of every
/// item overlapping `[start, end)` from `start_idx`, and the next index.
pub fn mm_keys_in_window(
    mm: &[MmItem],
    start: usize,
    end: usize,
    start_idx: usize,
) -> (Vec<(usize, i64)>, usize) {
    let mut keys = Vec::new();
    let Some(last) = mm.last() else {
        return (keys, start_idx);
    };
    if last.offset + last.length <= start {
        return (keys, start_idx);
    }
    let mut current = start_idx;
    while current < mm.len() {
        let item = &mm[current];
        if end > item.offset {
            if start >= item.offset + item.length {
                current += 1;
                continue;
            }
            keys.push((current, item.offset as i64 - start as i64));
            if end >= item.offset + item.length {
                current += 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    (keys, current)
}

/// `generate_lookahead_block_hash_extra_keys`'s multimodal part: the window
/// `[start, hash_end)`, then the index rewound to items still overlapping the
/// next block.
fn lookahead_mm_keys(
    mm: &[MmItem],
    start: usize,
    end: usize,
    hash_end: usize,
    start_idx: usize,
) -> (Vec<(usize, i64)>, usize) {
    let (keys, mut index) = mm_keys_in_window(mm, start, hash_end, start_idx);
    while index > 0 {
        let item = &mm[index - 1];
        if item.offset + item.length <= end {
            break;
        }
        index -= 1;
    }
    (keys, index)
}

/// A Python value of the hashed tuple.
#[derive(Debug, Clone)]
enum PyVal<'a> {
    None,
    Int(i128),
    Bytes(&'a [u8]),
    /// A str object of its own (memoized, never a memo hit).
    Str(&'a str),
    /// An interned code-constant str: one object per value.
    Lit(&'static str),
    Tuple(Vec<PyVal<'a>>),
}

/// The engine's block hasher for one configuration.
#[derive(Debug, Clone)]
pub struct EngineBlockHasher {
    algo: EngineHashAlgo,
    block_size: usize,
    lookahead: usize,
    none_hash: EngineBlockHash,
}

impl EngineBlockHasher {
    /// `seed` = the engines' `PYTHONHASHSEED` verbatim, or
    /// [`DEFAULT_NONE_HASH_SEED`] when unset.
    pub fn new(algo: EngineHashAlgo, block_size: usize, lookahead: usize, seed: &str) -> Self {
        assert!(block_size > 0, "block_size must be greater than zero");
        let none_hash = hash_value(algo, &PyVal::Str(seed));
        Self {
            algo,
            block_size,
            lookahead,
            none_hash,
        }
    }

    pub fn algo(&self) -> EngineHashAlgo {
        self.algo
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    pub fn none_hash(&self) -> EngineBlockHash {
        self.none_hash
    }

    /// The prompt's full-block hashes, as `request.block_hashes` after the
    /// engine hashed the whole prompt (a trailing partial block, or a block
    /// whose lookahead tokens do not exist yet, is not hashed).
    pub fn block_hashes(&self, input: &HashInputs<'_>) -> Vec<EngineBlockHash> {
        let tokens = input.tokens;
        let num_tokens = tokens.len().saturating_sub(self.lookahead);
        let mut out = Vec::with_capacity(num_tokens / self.block_size);
        let mut parent = self.none_hash;
        let mut mm_index = 0;
        let mut start = 0;
        while start + self.block_size <= num_tokens {
            let end = start + self.block_size;
            let (mm_keys, next) = if self.lookahead > 0 {
                lookahead_mm_keys(input.mm, start, end, end + self.lookahead, mm_index)
            } else {
                mm_keys_in_window(input.mm, start, end, mm_index)
            };
            mm_index = next;
            let mut extra = extra_keys(input, start, &mm_keys);
            if self.lookahead > 0 {
                let mut items = vec![extra.unwrap_or(PyVal::None)];
                items.extend(
                    tokens[end..end + self.lookahead]
                        .iter()
                        .map(|&t| PyVal::Int(i128::from(t))),
                );
                extra = Some(PyVal::Tuple(items));
            }
            let value = PyVal::Tuple(vec![
                PyVal::Bytes(&parent),
                PyVal::Tuple(
                    tokens[start..end]
                        .iter()
                        .map(|&t| PyVal::Int(i128::from(t)))
                        .collect(),
                ),
                extra.unwrap_or(PyVal::None),
            ]);
            let hash = hash_value(self.algo, &value);
            out.push(hash);
            parent = hash;
            start = end;
        }
        out
    }
}

/// `generate_block_hash_extra_keys` for the block starting at `start`.
fn extra_keys<'a>(
    input: &HashInputs<'a>,
    start: usize,
    mm_keys: &[(usize, i64)],
) -> Option<PyVal<'a>> {
    let mut keys = Vec::new();
    if let Some((name, path)) = input.lora {
        keys.push(PyVal::Tuple(vec![
            PyVal::Lit("lora"),
            PyVal::Str(name),
            PyVal::Str(path),
        ]));
    }
    for &(index, offset) in mm_keys {
        keys.push(PyVal::Tuple(vec![
            PyVal::Lit("mm"),
            PyVal::Str(&input.mm[index].identifier),
            PyVal::Int(i128::from(offset)),
        ]));
    }
    if start == 0 {
        if let Some(salt) = input.cache_salt.filter(|salt| !salt.is_empty()) {
            keys.push(PyVal::Tuple(vec![PyVal::Lit("cache_salt"), PyVal::Str(salt)]));
        }
        if let Some(version) = input.weight_version.filter(|v| !v.is_empty()) {
            keys.push(PyVal::Tuple(vec![
                PyVal::Lit("weight_version"),
                PyVal::Bytes(version),
            ]));
        }
    }
    (!keys.is_empty()).then_some(PyVal::Tuple(keys))
}

fn hash_value(algo: EngineHashAlgo, value: &PyVal<'_>) -> EngineBlockHash {
    let bytes = match algo {
        EngineHashAlgo::Sha256Pickle => Pickler::dumps(value),
        EngineHashAlgo::Sha256Cbor => {
            let mut out = Vec::with_capacity(256);
            cbor(&mut out, value);
            out
        }
    };
    Sha256::digest(&bytes).into()
}

// ---- canonical CBOR (cbor2.dumps(obj, canonical=True)) -------------------

fn cbor_head(out: &mut Vec<u8>, major: u8, value: u64) {
    let prefix = major << 5;
    match value {
        0..=23 => out.push(prefix | value as u8),
        24..=0xff => {
            out.push(prefix | 24);
            out.push(value as u8);
        }
        0x100..=0xffff => {
            out.push(prefix | 25);
            out.extend_from_slice(&(value as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(prefix | 26);
            out.extend_from_slice(&(value as u32).to_be_bytes());
        }
        _ => {
            out.push(prefix | 27);
            out.extend_from_slice(&value.to_be_bytes());
        }
    }
}

fn cbor(out: &mut Vec<u8>, value: &PyVal<'_>) {
    match value {
        PyVal::None => out.push(0xf6),
        PyVal::Int(v) if *v >= 0 => cbor_head(out, 0, u64::try_from(*v).expect("u64 int")),
        PyVal::Int(v) => cbor_head(out, 1, u64::try_from(-1 - *v).expect("u64 int")),
        PyVal::Bytes(b) => {
            cbor_head(out, 2, b.len() as u64);
            out.extend_from_slice(b);
        }
        PyVal::Str(s) | PyVal::Lit(s) => {
            cbor_head(out, 3, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        PyVal::Tuple(items) => {
            cbor_head(out, 4, items.len() as u64);
            for item in items {
                cbor(out, item);
            }
        }
    }
}

// ---- pickle protocol 5 (CPython _pickle.c) -------------------------------

const FRAME_HEADER: usize = 9;
const FRAME_SIZE_MIN: usize = 4;
const FRAME_SIZE_TARGET: usize = 64 * 1024;

struct Pickler {
    out: Vec<u8>,
    /// Start of the open frame's header, `None` = no open frame.
    frame_start: Option<usize>,
    memo_len: u32,
    literals: Vec<(&'static str, u32)>,
}

impl Pickler {
    fn dumps(value: &PyVal<'_>) -> Vec<u8> {
        let mut p = Pickler {
            out: Vec::with_capacity(512),
            frame_start: None,
            memo_len: 0,
            literals: Vec::new(),
        };
        // PROTO is written before framing starts (dump()).
        p.out.extend_from_slice(&[0x80, 5]);
        p.save(value);
        p.write(&[b'.']);
        p.commit_frame();
        p.out
    }

    /// `_Pickler_Write`: a write after a committed frame opens a new one.
    fn write(&mut self, bytes: &[u8]) {
        if self.frame_start.is_none() {
            self.frame_start = Some(self.out.len());
            self.out.extend_from_slice(&[0; FRAME_HEADER]);
        }
        self.out.extend_from_slice(bytes);
    }

    fn commit_frame(&mut self) {
        let Some(start) = self.frame_start.take() else {
            return;
        };
        let len = self.out.len() - start - FRAME_HEADER;
        if len >= FRAME_SIZE_MIN {
            self.out[start] = 0x95;
            self.out[start + 1..start + FRAME_HEADER].copy_from_slice(&(len as u64).to_le_bytes());
        } else {
            self.out.drain(start..start + FRAME_HEADER);
        }
    }

    /// `_Pickler_OpcodeBoundary`, run after every `save`.
    fn boundary(&mut self) {
        if let Some(start) = self.frame_start {
            if self.out.len() - start - FRAME_HEADER >= FRAME_SIZE_TARGET {
                self.commit_frame();
            }
        }
    }

    fn memo_put(&mut self) -> u32 {
        let index = self.memo_len;
        self.memo_len += 1;
        self.write(&[0x94]); // MEMOIZE
        index
    }

    fn memo_get(&mut self, index: u32) {
        if index < 256 {
            self.write(&[b'h', index as u8]); // BINGET
        } else {
            let mut op = vec![b'j']; // LONG_BINGET
            op.extend_from_slice(&index.to_le_bytes());
            self.write(&op);
        }
    }

    fn save(&mut self, value: &PyVal<'_>) {
        match value {
            PyVal::None => self.write(b"N"),
            PyVal::Int(v) => self.save_long(*v),
            PyVal::Bytes(b) => {
                if b.len() <= 0xff {
                    self.write(&[b'C', b.len() as u8]); // SHORT_BINBYTES
                } else {
                    let mut op = vec![b'B']; // BINBYTES
                    op.extend_from_slice(&(b.len() as u32).to_le_bytes());
                    self.write(&op);
                }
                self.write(b);
                self.memo_put();
            }
            PyVal::Lit(s) => {
                if let Some(&(_, index)) = self.literals.iter().find(|(lit, _)| lit == s) {
                    self.memo_get(index);
                } else {
                    self.save_str(s);
                    let index = self.memo_len - 1;
                    self.literals.push((s, index));
                }
            }
            PyVal::Str(s) => self.save_str(s),
            PyVal::Tuple(items) => {
                if items.is_empty() {
                    self.write(b")"); // EMPTY_TUPLE, not memoized
                } else if items.len() <= 3 {
                    for item in items {
                        self.save(item);
                    }
                    self.write(&[0x84 + items.len() as u8]); // TUPLE1..3
                    self.memo_put();
                } else {
                    self.write(b"("); // MARK
                    for item in items {
                        self.save(item);
                    }
                    self.write(b"t"); // TUPLE
                    self.memo_put();
                }
            }
        }
        self.boundary();
    }

    fn save_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        if bytes.len() <= 0xff {
            self.write(&[0x8c, bytes.len() as u8]); // SHORT_BINUNICODE
        } else {
            let mut op = vec![b'X']; // BINUNICODE
            op.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            self.write(&op);
        }
        self.write(bytes);
        self.memo_put();
    }

    /// `save_long`: BININT1 / BININT2 / BININT inside the 32-bit signed
    /// range, else LONG1 (minimal little-endian two's complement).
    fn save_long(&mut self, v: i128) {
        if (-0x8000_0000..=0x7fff_ffff).contains(&v) {
            let b = (v as i32).to_le_bytes();
            if b[2] != 0 || b[3] != 0 {
                self.write(&[b'J', b[0], b[1], b[2], b[3]]);
            } else if b[1] != 0 {
                self.write(&[b'M', b[0], b[1]]);
            } else {
                self.write(&[b'K', b[0]]);
            }
            return;
        }
        // _PyLong_NumBits / nbytes = (nbits >> 3) + 1, then the sign trim.
        let magnitude = v.unsigned_abs();
        let nbits = 128 - magnitude.leading_zeros() as usize;
        let mut nbytes = (nbits >> 3) + 1;
        let all = v.to_le_bytes();
        if v < 0 && nbytes > 1 && all[nbytes - 1] == 0xff && all[nbytes - 2] & 0x80 != 0 {
            nbytes -= 1;
        }
        let mut op = vec![0x8a, nbytes as u8]; // LONG1
        op.extend_from_slice(&all[..nbytes]);
        self.write(&op);
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        algo: String,
        seed: Option<String>,
        block_size: usize,
        lookahead: usize,
        tokens: Vec<u32>,
        mm: Vec<(String, usize, usize)>,
        cache_salt: Option<String>,
        weight_version: Option<String>,
        lora: Option<(String, String)>,
        none_hash: String,
        block_hashes: Vec<String>,
    }

    #[derive(serde::Deserialize)]
    struct Oracle {
        cases: Vec<Case>,
    }

    /// Block for block equal to the kv12 engine's own Python functions
    /// (`gen_engine_hash_oracle.py`, run against the engine overlay).
    #[test]
    fn engine_block_hashes_match_the_kv12_engine_oracle() {
        let oracle: Oracle = serde_json::from_str(include_str!(
            "../tests/rust/fixtures/kv_engine_hash/engine_hash_oracle.json"
        ))
        .unwrap();
        assert!(oracle.cases.len() >= 30);
        let mut blocks = 0;
        for case in &oracle.cases {
            let algo = EngineHashAlgo::parse(&case.algo).unwrap();
            let seed = case.seed.as_deref().unwrap_or(DEFAULT_NONE_HASH_SEED);
            let hasher = EngineBlockHasher::new(algo, case.block_size, case.lookahead, seed);
            assert_eq!(hex(&hasher.none_hash()), case.none_hash, "{} NONE_HASH", case.name);
            let mm: Vec<MmItem> = case
                .mm
                .iter()
                .map(|(uuid, offset, length)| MmItem {
                    identifier: format!("uuid:{uuid}"),
                    offset: *offset,
                    length: *length,
                })
                .collect();
            let version = case.weight_version.as_deref().map(unhex);
            let input = HashInputs {
                tokens: &case.tokens,
                mm: &mm,
                cache_salt: case.cache_salt.as_deref(),
                weight_version: version.as_deref(),
                lora: case.lora.as_ref().map(|(n, p)| (n.as_str(), p.as_str())),
            };
            let got: Vec<String> = hasher.block_hashes(&input).iter().map(|h| hex(h)).collect();
            assert_eq!(got, case.block_hashes, "{}", case.name);
            blocks += got.len();
        }
        assert!(blocks > 100, "{blocks} blocks compared");
    }

    #[test]
    fn mm_window_follows_the_engine_rules() {
        let mm = vec![
            MmItem { identifier: "a".into(), offset: 3, length: 20 },
            MmItem { identifier: "b".into(), offset: 23, length: 9 },
        ];
        assert_eq!(mm_keys_in_window(&mm, 0, 16, 0), (vec![(0, 3)], 0));
        assert_eq!(mm_keys_in_window(&mm, 16, 32, 0), (vec![(0, -13), (1, 7)], 2));
        assert_eq!(mm_keys_in_window(&mm, 32, 48, 2), (vec![], 2));
        assert_eq!(mm_keys_in_window(&[], 0, 16, 0), (vec![], 0));
    }

    #[test]
    fn algo_names_parse_and_refuse_the_unsupported() {
        assert_eq!(EngineHashAlgo::parse("sha256").unwrap(), EngineHashAlgo::Sha256Pickle);
        assert_eq!(EngineHashAlgo::parse("").unwrap(), EngineHashAlgo::Sha256Pickle);
        assert_eq!(EngineHashAlgo::parse("sha256_cbor").unwrap(), EngineHashAlgo::Sha256Cbor);
        assert!(EngineHashAlgo::parse("xxhash").is_err());
    }

    /// pickle.dumps("vllm-none-hash", 5) framing, independent of the oracle.
    #[test]
    fn pickle_frames_a_short_str() {
        let bytes = Pickler::dumps(&PyVal::Str("vllm-none-hash"));
        let mut want = vec![0x80, 5, 0x95];
        want.extend_from_slice(&18u64.to_le_bytes());
        want.extend_from_slice(&[0x8c, 14]);
        want.extend_from_slice(b"vllm-none-hash");
        want.extend_from_slice(&[0x94, b'.']);
        assert_eq!(bytes, want);
    }

    /// Request-side cost: engine hashes of an 86K-token prompt (1344 blocks
    /// of 64) with 4 images (`cargo test --release ... -- --ignored`).
    #[test]
    #[ignore]
    fn hash_86k_prompt_latency() {
        let tokens: Vec<u32> = (0..86_016u32).map(|t| t.wrapping_mul(2654435761) % 151_000).collect();
        let mm: Vec<MmItem> = (0..4)
            .map(|i| MmItem { identifier: format!("uuid:{i:040}"), offset: 1000 + i * 3000, length: 1024 })
            .collect();
        for algo in [EngineHashAlgo::Sha256Pickle, EngineHashAlgo::Sha256Cbor] {
            let hasher = EngineBlockHasher::new(algo, 64, 0, DEFAULT_NONE_HASH_SEED);
            let input = HashInputs { tokens: &tokens, mm: &mm, cache_salt: Some("opd:-:3"), weight_version: None, lora: None };
            let mut times = Vec::new();
            for _ in 0..50 {
                let t = std::time::Instant::now();
                std::hint::black_box(hasher.block_hashes(&input));
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("HASH_86K {algo:?} ms p50={:.3} p95={:.3}", times[25], times[47]);
        }
    }
}
