//! [ROUTER-V2 2026-12-25] Compact exact-hash KV residency index for the P/D
//! choice: engine block hash -> which P ranks hold it on device, and whether
//! the shared Mooncake Store holds it.
//!
//! Why next to the radix-tree [`super::KvBlockIndexer`]: that index keys the
//! tree by router-local token hashes, so (1) it cannot model the engine's
//! extra keys -- with validation on it refuses every batch carrying a cache
//! salt / multimodal key (every keep-mode request has a salt) and every
//! non-full-attention group; without it, it aliases salted / image blocks to
//! text -- and (2) it keeps two 64-char hex `Arc<str>` per block plus alias
//! sets (hundreds of bytes per block). This index keys by the engine's own
//! block hash (the router reproduces it exactly, `engine_block_hash`), so
//! salts, images, LoRA and lookahead are part of the key for free, and stores
//! 16 bytes per (block, device) entry.
//!
//! Layout (per shard, 512 shards by key):
//! - `device: u64 -> u64`: two packed owner slots `(target id + 1) << 16 |
//!   target generation`; a third owner moves the entry to `overflow`.
//! - `store: u64 -> u32`: the last time (seconds since the index epoch) the
//!   Store was reported to hold the block. Mooncake publishes no eviction
//!   event, so a Store entry is trusted for `store_ttl` only (and dropped on a
//!   misprediction report, [`ExactKvIndex::report_miss`]).
//! - Clearing a target bumps its generation (O(1)); stale slots are ignored
//!   and overwritten lazily.
//!
//! Eventually consistent by construction (events lag, Store evicts silently):
//! callers treat a match as a prediction and report what the engine actually
//! found ([`ExactKvIndex::report_miss`]).

use std::collections::HashMap as StdHashMap;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use hashbrown::HashMap;
use parking_lot::RwLock;

use super::types::RoutableTarget;
use super::wire::{ExternalBlockHash, KVEvent, KVEventBatch};

const SHARDS: usize = 512; // [bench] 64 shards: a 3M-entry shard resize stalled writers and readers ~87 ms (p99 at 1e8 keys)
const OVERFLOW: u32 = u32::MAX;

/// The 64-bit index key of an engine block hash (first 8 bytes, big endian;
/// an integer wire hash is its own key).
pub fn key_of(hash: &[u8]) -> u64 {
    let mut bytes = [0u8; 8];
    let n = hash.len().min(8);
    bytes[..n].copy_from_slice(&hash[..n]);
    u64::from_be_bytes(bytes)
}

pub fn key_of_wire(hash: &ExternalBlockHash) -> u64 {
    match hash {
        ExternalBlockHash::Bytes(bytes) => key_of(bytes),
        ExternalBlockHash::Int(value) => *value,
    }
}

#[derive(Default)]
struct Shard {
    device: HashMap<u64, u64>,
    overflow: HashMap<u64, Vec<u32>>,
    store: HashMap<u64, u32>,
}

#[derive(Default)]
struct Targets {
    ids: StdHashMap<RoutableTarget, u16>,
    list: Vec<(RoutableTarget, u16)>, // (target, generation)
}

/// One request's match: per P rank the leading blocks held on device, and the
/// leading blocks the Store holds (each counted from block 0).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    pub device: Vec<(RoutableTarget, u32)>,
    pub store_blocks: u32,
}

impl PrefixMatch {
    pub fn device_blocks(&self, target: &RoutableTarget) -> u32 {
        self.device
            .iter()
            .find(|(t, _)| t == target)
            .map_or(0, |(_, blocks)| *blocks)
    }
}

pub struct ExactKvIndex {
    shards: Box<[RwLock<Shard>]>,
    targets: RwLock<Targets>,
    epoch: Instant,
    store_ttl: Duration,
}

impl ExactKvIndex {
    pub fn new(store_ttl: Duration) -> Self {
        Self {
            shards: (0..SHARDS).map(|_| RwLock::new(Shard::default())).collect(),
            targets: RwLock::new(Targets::default()),
            epoch: Instant::now(),
            store_ttl,
        }
    }

    fn shard(&self, key: u64) -> &RwLock<Shard> {
        // keys are SHA-256 prefixes: the low bits are uniform
        &self.shards[(key as usize) % SHARDS]
    }

    fn now_secs(&self) -> u32 {
        self.epoch.elapsed().as_secs().min(u64::from(u32::MAX - 1)) as u32
    }

    /// The packed owner of `target` (registered on first use).
    fn owner(&self, target: &RoutableTarget) -> u32 {
        {
            let targets = self.targets.read();
            if let Some(&id) = targets.ids.get(target) {
                return pack(id, targets.list[id as usize].1);
            }
        }
        let mut targets = self.targets.write();
        if let Some(&id) = targets.ids.get(target) {
            return pack(id, targets.list[id as usize].1);
        }
        let id = u16::try_from(targets.list.len()).expect("fewer than 65535 P ranks");
        assert!(id < u16::MAX - 1, "fewer than 65534 P ranks");
        targets.ids.insert(target.clone(), id);
        targets.list.push((target.clone(), 0));
        pack(id, 0)
    }

    /// Live owners (current generation) decoded to target ids.
    fn live(&self, owners: impl Iterator<Item = u32>, out: &mut Vec<u16>) {
        let targets = self.targets.read();
        for owner in owners {
            if owner == 0 || owner == OVERFLOW {
                continue;
            }
            let (id, generation) = unpack(owner);
            if targets.list.get(id as usize).is_some_and(|(_, g)| *g == generation) {
                out.push(id);
            }
        }
    }

    pub fn store_device(&self, target: &RoutableTarget, keys: &[u64]) {
        let owner = self.owner(target);
        let (id, _) = unpack(owner);
        for &key in keys {
            let mut shard = self.shard(key).write();
            let shard = &mut *shard;
            let slots = shard.device.entry(key).or_insert(0);
            let (a, b) = (*slots as u32, (*slots >> 32) as u32);
            if b == OVERFLOW {
                let list = shard.overflow.entry(key).or_default();
                list.retain(|o| unpack(*o).0 != id);
                list.push(owner);
                continue;
            }
            // replace this target's stale/current slot, else an empty one
            let same = |o: u32| o != 0 && unpack(o).0 == id;
            let (a, b) = if same(a) || a == 0 {
                (owner, b)
            } else if same(b) || b == 0 {
                (a, owner)
            } else {
                // a third owner: drop dead slots first, else overflow
                let mut alive = Vec::new();
                self.live([a, b].into_iter(), &mut alive);
                match alive.len() {
                    0 => (owner, 0),
                    1 => (pack_live(&alive, a, b), owner),
                    _ => {
                        shard.overflow.insert(key, vec![a, b, owner]);
                        (0, OVERFLOW)
                    }
                }
            };
            *slots = u64::from(a) | (u64::from(b) << 32);
        }
    }

    pub fn remove_device(&self, target: &RoutableTarget, keys: &[u64]) {
        let Some(id) = self.targets.read().ids.get(target).copied() else {
            return;
        };
        for &key in keys {
            let mut shard = self.shard(key).write();
            let shard = &mut *shard;
            let Some(slots) = shard.device.get_mut(&key) else {
                continue;
            };
            let (mut a, mut b) = (*slots as u32, (*slots >> 32) as u32);
            if b == OVERFLOW {
                if let Some(list) = shard.overflow.get_mut(&key) {
                    list.retain(|o| unpack(*o).0 != id);
                    if list.is_empty() {
                        shard.overflow.remove(&key);
                        shard.device.remove(&key);
                    }
                }
                continue;
            }
            if a != 0 && unpack(a).0 == id {
                a = 0;
            }
            if b != 0 && unpack(b).0 == id {
                b = 0;
            }
            if a == 0 && b == 0 {
                shard.device.remove(&key);
            } else {
                *slots = u64::from(a) | (u64::from(b) << 32);
            }
        }
    }

    /// Everything `target` held is gone (AllBlocksCleared, engine restart).
    pub fn clear_target(&self, target: &RoutableTarget) {
        let mut targets = self.targets.write();
        if let Some(&id) = targets.ids.get(target) {
            let generation = &mut targets.list[id as usize].1;
            *generation = generation.wrapping_add(1);
        }
    }

    pub fn store_pool(&self, keys: &[u64]) {
        let now = self.now_secs();
        for &key in keys {
            self.shard(key).write().store.insert(key, now);
        }
    }

    pub fn remove_pool(&self, keys: &[u64]) {
        for &key in keys {
            self.shard(key).write().store.remove(&key);
        }
    }

    /// The leading blocks of `keys` each P rank holds, and the Store's
    /// leading blocks (TTL-valid). Stops at the first block nobody holds.
    pub fn match_prefix(&self, keys: &[u64]) -> PrefixMatch {
        let now = self.now_secs();
        let ttl = self.store_ttl.as_secs().min(u64::from(u32::MAX)) as u32;
        let mut alive: Option<Vec<u16>> = None; // targets holding blocks 0..i
        let mut done: Vec<(u16, u32)> = Vec::new();
        let mut store_blocks = 0u32;
        let mut store_open = true;
        let mut owners = Vec::new();
        for (i, &key) in keys.iter().enumerate() {
            owners.clear();
            {
                let shard = self.shard(key).read();
                if let Some(&slots) = shard.device.get(&key) {
                    let (a, b) = (slots as u32, (slots >> 32) as u32);
                    if b == OVERFLOW {
                        if let Some(list) = shard.overflow.get(&key) {
                            self.live(list.iter().copied(), &mut owners);
                        }
                    } else {
                        self.live([a, b].into_iter(), &mut owners);
                    }
                }
                if store_open {
                    match shard.store.get(&key) {
                        Some(&seen) if now.saturating_sub(seen) <= ttl => store_blocks += 1,
                        _ => store_open = false,
                    }
                }
            }
            let next: Vec<u16> = match &alive {
                None => owners.clone(),
                Some(prev) => prev.iter().copied().filter(|t| owners.contains(t)).collect(),
            };
            if let Some(prev) = &alive {
                for t in prev {
                    if !next.contains(t) {
                        done.push((*t, i as u32));
                    }
                }
            }
            alive = Some(next);
            if alive.as_ref().is_some_and(Vec::is_empty) && !store_open {
                break;
            }
        }
        if let Some(rest) = alive {
            let total = keys.len() as u32;
            for t in rest {
                done.push((t, total));
            }
        }
        let targets = self.targets.read();
        PrefixMatch {
            device: done
                .into_iter()
                .filter(|(_, blocks)| *blocks > 0)
                .map(|(id, blocks)| (targets.list[id as usize].0.clone(), blocks))
                .collect(),
            store_blocks,
        }
    }

    /// [ROUTER-V2 misprediction] The engine found only `actual_blocks` of a
    /// prefix the index predicted on `target` / in the Store: drop the claims
    /// past what was found, so the next choice does not repeat the mistake.
    pub fn report_miss(
        &self,
        target: Option<&RoutableTarget>,
        keys: &[u64],
        actual_blocks: usize,
        store: bool,
    ) {
        let past = &keys[actual_blocks.min(keys.len())..];
        if let Some(target) = target {
            self.remove_device(target, past);
        }
        if store {
            self.remove_pool(past);
        }
    }

    /// Apply one engine event batch from `source` (DP rank from the batch,
    /// else `dp_rank`). Device-medium events go to the rank's slots; CPU /
    /// storage medium or a REMOTE locality (the Mooncake Store connector's
    /// events) to the shared pool. Only `group` (None = every group).
    pub fn apply_batch(&self, source: &str, dp_rank: u32, batch: &KVEventBatch, group: Option<u32>) {
        let target = RoutableTarget {
            instance_id: Arc::from(source),
            dp_rank: batch.data_parallel_rank.unwrap_or(dp_rank),
        };
        let in_group = |g: Option<u32>| group.is_none_or(|want| g.unwrap_or(0) == want);
        let pooled = |medium: Option<&str>, locality: Option<&str>| {
            matches!(
                medium.map(str::to_ascii_uppercase).as_deref(),
                Some("CPU" | "STORAGE" | "DISK" | "HOST")
            ) || locality.is_some_and(|l| l.eq_ignore_ascii_case("remote"))
        };
        for event in &batch.events {
            match event {
                KVEvent::BlockStored(s) if in_group(s.group_idx) => {
                    let keys: Vec<u64> = s.block_hashes.iter().map(key_of_wire).collect();
                    if pooled(s.medium.as_deref(), s.locality.as_deref()) {
                        self.store_pool(&keys);
                    } else {
                        self.store_device(&target, &keys);
                    }
                }
                KVEvent::BlockRemoved(r) if in_group(r.group_idx) => {
                    let keys: Vec<u64> = r.block_hashes.iter().map(key_of_wire).collect();
                    if pooled(r.medium.as_deref(), r.locality.as_deref()) {
                        self.remove_pool(&keys);
                    } else {
                        self.remove_device(&target, &keys);
                    }
                }
                KVEvent::AllBlocksCleared(_) => self.clear_target(&target),
                _ => {}
            }
        }
    }

    /// Entries: (device keys, overflow keys, Store keys).
    pub fn len(&self) -> (usize, usize, usize) {
        self.shards.iter().fold((0, 0, 0), |(d, o, s), shard| {
            let shard = shard.read();
            (d + shard.device.len(), o + shard.overflow.len(), s + shard.store.len())
        })
    }

    pub fn is_empty(&self) -> bool {
        self.len() == (0, 0, 0)
    }

    /// Bytes the hash tables hold (capacity x (key + value + 1 control
    /// byte); overflow vectors counted by capacity).
    pub fn table_bytes(&self) -> usize {
        self.shards.iter().fold(0, |acc, shard| {
            let shard = shard.read();
            acc + shard.device.capacity() * (16 + 1)
                + shard.store.capacity() * (16 + 1)
                + shard.overflow.capacity() * (8 + 24 + 1)
                + shard.overflow.values().map(|v| v.capacity() * 4).sum::<usize>()
        })
    }
}

fn pack(id: u16, generation: u16) -> u32 {
    ((u32::from(id) + 1) << 16) | u32::from(generation)
}

fn unpack(owner: u32) -> (u16, u16) {
    (((owner >> 16) - 1) as u16, owner as u16)
}

/// The slot of the one live owner among `a`, `b`.
fn pack_live(alive: &[u16], a: u32, b: u32) -> u32 {
    if a != 0 && a != OVERFLOW && unpack(a).0 == alive[0] {
        a
    } else {
        b
    }
}

/// The router-wide index, when enabled (`VLLM_ROUTER_KV_EXACT_INDEX=1`); the
/// event subscriber feeds it, the P choice reads it.
static GLOBAL: OnceLock<Arc<ExactKvIndex>> = OnceLock::new();

pub const ENABLE_ENV: &str = "VLLM_ROUTER_KV_EXACT_INDEX";
pub const STORE_TTL_ENV: &str = "VLLM_ROUTER_KV_EXACT_STORE_TTL_SECS";
pub const GROUP_ENV: &str = "VLLM_ROUTER_KV_EXACT_GROUP";

/// Install the global index from the environment (idempotent); `None` = off.
pub fn install_from_env() -> Result<Option<Arc<ExactKvIndex>>, String> {
    match std::env::var(ENABLE_ENV).ok().as_deref().map(str::trim) {
        None | Some("") | Some("0") => return Ok(None),
        Some("1") => {}
        Some(other) => return Err(format!("{ENABLE_ENV}='{other}': expected 0 or 1")),
    }
    let ttl = match std::env::var(STORE_TTL_ENV).ok() {
        None => 600,
        Some(v) => v
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("{STORE_TTL_ENV}='{v}': expected seconds"))?,
    };
    Ok(Some(
        GLOBAL
            .get_or_init(|| Arc::new(ExactKvIndex::new(Duration::from_secs(ttl))))
            .clone(),
    ))
}

pub fn global() -> Option<&'static Arc<ExactKvIndex>> {
    GLOBAL.get()
}

/// The configured event group (`VLLM_ROUTER_KV_EXACT_GROUP`, default 0 = the
/// first KV cache group; `all` = every group).
pub fn group_from_env() -> Option<u32> {
    match std::env::var(GROUP_ENV).ok().as_deref().map(str::trim) {
        Some("all") => None,
        Some(v) => v.parse().ok().or(Some(0)),
        None => Some(0),
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
mod tests {
    use super::*;
    use crate::kv_index::wire::{BlockRemoved, BlockStored};

    fn t(name: &str, rank: u32) -> RoutableTarget {
        RoutableTarget {
            instance_id: Arc::from(name),
            dp_rank: rank,
        }
    }

    #[test]
    fn prefix_per_rank_and_store() {
        let index = ExactKvIndex::new(Duration::from_secs(600));
        let keys: Vec<u64> = (1..=10).collect();
        index.store_device(&t("p0", 0), &keys[..6]);
        index.store_device(&t("p0", 1), &keys[..3]);
        index.store_device(&t("p1", 0), &keys[1..8]); // no block 0: no prefix
        index.store_pool(&keys[..9]);
        let m = index.match_prefix(&keys);
        assert_eq!(m.device_blocks(&t("p0", 0)), 6);
        assert_eq!(m.device_blocks(&t("p0", 1)), 3);
        assert_eq!(m.device_blocks(&t("p1", 0)), 0);
        assert_eq!(m.store_blocks, 9);
        // a gap ends a rank's prefix
        index.remove_device(&t("p0", 0), &keys[2..3]);
        assert_eq!(index.match_prefix(&keys).device_blocks(&t("p0", 0)), 2);
    }

    #[test]
    fn three_and_more_owners_overflow_and_clear_is_generational() {
        let index = ExactKvIndex::new(Duration::from_secs(600));
        let keys = [7u64, 8, 9];
        for r in 0..5 {
            index.store_device(&t("p", r), &keys);
        }
        let m = index.match_prefix(&keys);
        for r in 0..5 {
            assert_eq!(m.device_blocks(&t("p", r)), 3, "rank {r}");
        }
        index.clear_target(&t("p", 2));
        let m = index.match_prefix(&keys);
        assert_eq!(m.device_blocks(&t("p", 2)), 0);
        assert_eq!(m.device_blocks(&t("p", 3)), 3);
        // the cleared rank stores again under its new generation
        index.store_device(&t("p", 2), &keys[..1]);
        assert_eq!(index.match_prefix(&keys).device_blocks(&t("p", 2)), 1);
        index.remove_device(&t("p", 0), &keys);
        assert_eq!(index.match_prefix(&keys).device_blocks(&t("p", 0)), 0);
        // two-slot entries reuse a dead slot instead of overflowing
        let other = [100u64];
        index.store_device(&t("q", 0), &other);
        index.store_device(&t("q", 1), &other);
        index.clear_target(&t("q", 0));
        index.store_device(&t("q", 2), &other);
        let m = index.match_prefix(&other);
        assert_eq!((m.device_blocks(&t("q", 1)), m.device_blocks(&t("q", 2))), (1, 1));
        assert_eq!(m.device_blocks(&t("q", 0)), 0);
    }

    #[test]
    fn store_entries_expire_and_misses_drop_claims() {
        let index = ExactKvIndex::new(Duration::from_secs(0));
        let keys = [1u64, 2, 3, 4];
        index.store_pool(&keys);
        assert_eq!(index.match_prefix(&keys).store_blocks, 4); // same second
        let index = ExactKvIndex::new(Duration::from_secs(600));
        index.store_pool(&keys);
        index.store_device(&t("p", 0), &keys);
        index.report_miss(Some(&t("p", 0)), &keys, 1, true);
        let m = index.match_prefix(&keys);
        assert_eq!((m.device_blocks(&t("p", 0)), m.store_blocks), (1, 1));
    }

    #[test]
    fn engine_event_batches_route_device_and_store_tiers() {
        let index = ExactKvIndex::new(Duration::from_secs(600));
        let h = |b: u8| ExternalBlockHash::Bytes(vec![b; 32]);
        let stored = |hashes: Vec<ExternalBlockHash>, medium: &str| {
            KVEvent::BlockStored(BlockStored {
                extra_keys: Some(vec![rmpv::Value::Array(vec![rmpv::Value::from("salt")])]),
                block_hashes: hashes,
                parent_block_hash: None,
                token_ids: vec![1, 2, 3, 4],
                block_size: 2,
                lora_id: None,
                medium: Some(medium.into()),
                lora_name: None,
                group_idx: Some(0),
                kv_cache_spec_kind: None,
                kv_cache_spec_sliding_window: None,
                locality: None,
                ownership: None,
                session_id: None,
            })
        };
        let batch = KVEventBatch {
            ts: 1.0,
            events: vec![stored(vec![h(1), h(2)], "GPU"), stored(vec![h(1)], "cpu")],
            data_parallel_rank: Some(3),
        };
        index.apply_batch("http://p0", 0, &batch, Some(0));
        let keys = [key_of(&[1; 32]), key_of(&[2; 32])];
        let m = index.match_prefix(&keys);
        assert_eq!(m.device_blocks(&t("http://p0", 3)), 2);
        assert_eq!(m.store_blocks, 1);
        let removed = KVEventBatch {
            ts: 2.0,
            events: vec![KVEvent::BlockRemoved(BlockRemoved {
                block_hashes: vec![h(2)],
                medium: Some("GPU".into()),
                group_idx: Some(0),
                locality: None,
                ownership: None,
            })],
            data_parallel_rank: Some(3),
        };
        index.apply_batch("http://p0", 0, &removed, Some(0));
        assert_eq!(index.match_prefix(&keys).device_blocks(&t("http://p0", 3)), 1);
        // another group is ignored
        let mut other = batch.clone();
        if let KVEvent::BlockStored(s) = &mut other.events[0] {
            s.group_idx = Some(1);
            s.block_hashes = vec![h(9)];
        }
        index.apply_batch("http://p0", 0, &other, Some(0));
        assert_eq!(index.match_prefix(&[key_of(&[9; 32])]).device.len(), 0);
    }

    /// Memory / latency at scale (release: `cargo test --release ... --
    /// --ignored exact_index_scale`). KEYS (default 2e7) device keys spread
    /// over 32 P ranks with 30% second owners, the same number of Store keys;
    /// queries = 86K-token prompts of 64-token blocks (1344 blocks).
    #[test]
    #[ignore]
    fn exact_index_scale() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let n: usize = std::env::var("KEYS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20_000_000);
        let rss = || {
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
                .map_or(0, |pages| pages * 4096)
        };
        let before = rss();
        let index = ExactKvIndex::new(Duration::from_secs(3600));
        let mut rng = StdRng::seed_from_u64(1);
        let ranks: Vec<RoutableTarget> = (0..32).map(|r| t(&format!("p{}", r / 4), r % 4)).collect();
        let chain = 1344usize;
        let t0 = Instant::now();
        let mut chains: Vec<Vec<u64>> = Vec::new();
        let mut inserted = 0usize;
        while inserted < n {
            let keys: Vec<u64> = (0..chain).map(|_| rng.random::<u64>()).collect();
            let owner = &ranks[rng.random_range(0..ranks.len())];
            index.store_device(owner, &keys);
            if rng.random_bool(0.3) {
                index.store_device(&ranks[rng.random_range(0..ranks.len())], &keys);
            }
            index.store_pool(&keys);
            inserted += chain;
            if chains.len() < 2000 {
                chains.push(keys);
            }
        }
        let insert_s = t0.elapsed().as_secs_f64();
        let after = rss();
        let (d, o, s) = index.len();
        // query latency: full hits, half hits (prefix of a chain + new tail), misses
        let mut lat = Vec::new();
        for i in 0..3000 {
            let base = &chains[i % chains.len()];
            let mut q = base.clone();
            match i % 3 {
                0 => {}
                1 => q[chain / 2..].iter_mut().for_each(|k| *k = rng.random()),
                _ => q.iter_mut().for_each(|k| *k = rng.random()),
            }
            let t = Instant::now();
            let m = index.match_prefix(&q);
            lat.push(t.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(m);
        }
        // concurrent queries while 8 threads insert
        let shared = Arc::new(index);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writers: Vec<_> = (0..4)
            .map(|w| {
                let idx = shared.clone();
                let stop = stop.clone();
                let ranks = ranks.clone();
                std::thread::spawn(move || {
                    let mut rng = StdRng::seed_from_u64(100 + w);
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let keys: Vec<u64> = (0..64).map(|_| rng.random::<u64>()).collect();
                        idx.store_device(&ranks[w as usize], &keys);
                        idx.store_pool(&keys);
                    }
                })
            })
            .collect();
        let mut lat_c = Vec::new();
        for i in 0..3000 {
            let q = &chains[i % chains.len()];
            let t = Instant::now();
            std::hint::black_box(shared.match_prefix(q));
            lat_c.push(t.elapsed().as_secs_f64() * 1e6);
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for w in writers {
            w.join().unwrap();
        }
        let pct = |v: &mut Vec<f64>, q: f64| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[((v.len() - 1) as f64 * q) as usize]
        };
        println!(
            "EXACT_INDEX_SCALE keys_target={n} device={d} overflow={o} store={s} insert_s={insert_s:.1} \
             rss_delta_mib={:.0} table_mib={:.0} bytes_per_device_key={:.1} \
             query_us p50={:.1} p95={:.1} p99={:.1} max={:.1} | under 4 writers p50={:.1} p95={:.1} p99={:.1}",
            (after.saturating_sub(before)) as f64 / 1048576.0,
            shared.table_bytes() as f64 / 1048576.0,
            (after.saturating_sub(before)) as f64 / d as f64,
            pct(&mut lat, 0.5),
            pct(&mut lat, 0.95),
            pct(&mut lat, 0.99),
            pct(&mut lat, 1.0),
            pct(&mut lat_c, 0.5),
            pct(&mut lat_c, 0.95),
            pct(&mut lat_c, 0.99),
        );
    }

    /// The radix-tree index ([`crate::kv_index::KvBlockIndexer`]) on the same
    /// shape, for comparison (`KEYS` default 2e6: it is far larger per key).
    #[test]
    #[ignore]
    fn tree_index_scale() {
        use crate::kv_index::{KvBlockIndexer, MatchQuery, ResidencyOwner, StorageTier};
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let n: usize = std::env::var("KEYS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2_000_000);
        let rss = || {
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
                .map_or(0, |pages| pages * 4096)
        };
        let hex = |v: u64| -> Arc<str> { Arc::from(format!("{v:064x}")) };
        let before = rss();
        let index = KvBlockIndexer::new();
        let mut rng = StdRng::seed_from_u64(1);
        let chain = 1344usize;
        let mut inserted = 0;
        let mut chains: Vec<Vec<Arc<str>>> = Vec::new();
        let t0 = Instant::now();
        while inserted < n {
            let blocks: Vec<(Arc<str>, Arc<str>)> =
                (0..chain).map(|_| (hex(rng.random()), hex(rng.random()))).collect();
            let owner = ResidencyOwner::Worker {
                source: Arc::from(format!("p{}", rng.random_range(0..8))),
                dp_rank: rng.random_range(0..4),
                incarnation: 0,
            };
            index.store(0, owner, StorageTier::Device, None, &blocks);
            if chains.len() < 500 {
                chains.push(blocks.iter().map(|(_, l)| l.clone()).collect());
            }
            inserted += chain;
        }
        let insert_s = t0.elapsed().as_secs_f64();
        let after = rss();
        let mut lat = Vec::new();
        for i in 0..1000 {
            let q = MatchQuery {
                group_idx: 0,
                local_hashes: chains[i % chains.len()].clone(),
                tiers_of_interest: vec![StorageTier::Device],
            };
            let t = Instant::now();
            std::hint::black_box(index.find_matches(&q));
            lat.push(t.elapsed().as_secs_f64() * 1e6);
        }
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "TREE_INDEX_SCALE keys={inserted} insert_s={insert_s:.1} rss_delta_mib={:.0} bytes_per_key={:.0} query_us p50={:.1} p95={:.1} p99={:.1}",
            after.saturating_sub(before) as f64 / 1048576.0,
            after.saturating_sub(before) as f64 / inserted as f64,
            lat[lat.len() / 2],
            lat[lat.len() * 95 / 100],
            lat[lat.len() * 99 / 100]
        );
    }
}
