"""[ROUTER-V2 12-25] Engine block-hash oracle for the router's mm-aware hasher.

Run with the kv12 engine on PYTHONPATH (eng, dg, pk of
work/opd-pd-0003-20261219/engine/m1217-group32-fe01ee57-a004r3kv12). Every
expected hash comes from the ENGINE's own functions:
  vllm.utils.hashing.get_hash_fn_by_name, kv_cache_utils.init_none_hash
  (PYTHONHASHSEED read by resolve_none_hash_seed),
  kv_cache_utils.get_request_block_hasher (the scheduler's per-request hasher:
  generate_block_hash_extra_keys / generate_lookahead_block_hash_extra_keys /
  hash_block_tokens) and kv_cache_utils.to_event_extra_keys (KV event form).
The request is a minimal stand-in exposing exactly the attributes those
functions read; identifiers are built at run time ("uuid:" + uuid), so two
equal identifiers are distinct objects as after the engine's IPC decode.
Usage: python gen_engine_hash_oracle.py OUT.json
"""
import importlib, json, os, random, sys, types

out_path = sys.argv[1]
import vllm
import vllm.utils.hashing as hashing
import vllm.v1.core.kv_cache_utils as kcu
from vllm.multimodal.inputs import PlaceholderRange

ENGINE = os.path.dirname(os.path.dirname(vllm.__file__))


class Feature:
    __slots__ = ("identifier", "mm_position", "modality")

    def __init__(self, identifier, offset, length):
        self.identifier = identifier
        self.mm_position = PlaceholderRange(offset=offset, length=length)
        self.modality = "image"


class Lora:
    def __init__(self, name, path):
        self.lora_name, self.lora_path = name, path


def make_request(tokens, mm, cache_salt, weight_version, lora):
    r = types.SimpleNamespace()
    r.block_hashes = []
    r._all_token_ids = list(tokens)
    r.all_token_ids = r._all_token_ids
    r.num_tokens = len(tokens)
    # "uuid:" + uuid at run time: a fresh str object per item (engine IPC decode)
    r.mm_features = [Feature("uuid:" + "".join(list(u)), o, n) for (u, o, n) in mm]
    r.lora_request = Lora(*lora) if lora else None
    r.cache_salt = cache_salt
    r.kv_weight_version = weight_version or b""
    r.prompt_embeds = None
    r._prompt_embeds_per_block_hashes = {}
    return r


def engine_hashes(algo, seed, block_size, lookahead, tokens, mm, cache_salt, weight_version, lora):
    if seed is None:
        os.environ.pop("PYTHONHASHSEED", None)
    else:
        os.environ["PYTHONHASHSEED"] = seed
    fn = hashing.get_hash_fn_by_name(algo)
    kcu.init_none_hash(fn)
    hasher = kcu.get_request_block_hasher(block_size, fn, lookahead)
    req = make_request(tokens, mm, cache_salt, weight_version, lora)
    hashes = hasher(req)
    # per-block extra keys as the scheduler's KV events publish them
    extras = []
    mm_idx = 0
    for b in range(len(hashes)):
        s, e = b * block_size, (b + 1) * block_size
        keys, mm_idx = kcu.generate_block_hash_extra_keys(req, s, e, mm_idx)
        extras.append(keys)
    ev = kcu.to_event_extra_keys(extras)
    def jsonable(v):
        if isinstance(v, bytes):
            return {"bytes": v.hex()}
        if isinstance(v, (list, tuple)):
            return [jsonable(x) for x in v]
        return v
    return ([h.hex() for h in hashes], bytes(kcu.NONE_HASH).hex(), None if ev is None else jsonable(ev))


rng = random.Random(20261225)
BOUNDARY = [0, 1, 23, 24, 255, 256, 65535, 65536, 151643, 2**31 - 1]
cases = []


def add(name, *, algo, seed, bs, la=0, tokens, mm=(), salt=None, wv=None, lora=None):
    h, none_hash, ev = engine_hashes(algo, seed, bs, la, tokens, list(mm), salt, wv, lora)
    cases.append({"name": name, "algo": algo, "seed": seed, "block_size": bs, "lookahead": la,
                  "tokens": list(tokens), "mm": [[u, o, n] for (u, o, n) in mm],
                  "cache_salt": salt, "weight_version": None if wv is None else wv.hex(),
                  "lora": list(lora) if lora else None,
                  "none_hash": none_hash, "block_hashes": h, "event_extra_keys": ev})


def toks(n, pad_at=(), pad=151655):
    t = [rng.choice(BOUNDARY) if rng.random() < 0.15 else rng.randrange(0, 152000) for _ in range(n)]
    for (o, l) in pad_at:
        for i in range(o, min(n, o + l)):
            t[i] = pad
    return t


import hashlib as _hl
WV = _hl.sha256(b"11960").digest()
for algo in ("sha256", "sha256_cbor"):
    for seed in (None, "0", "42"):
        add(f"{algo}-{seed}-text", algo=algo, seed=seed, bs=16, tokens=toks(70))
    bs = 16
    a = "a" * 40
    b = "b" * 40
    add(f"{algo}-one-image-spanning", algo=algo, seed=None, bs=bs,
        tokens=toks(100, [(5, 50)]), mm=[(a, 5, 50)])
    add(f"{algo}-image-at-0-ends-on-boundary", algo=algo, seed=None, bs=bs,
        tokens=toks(70, [(0, 32)]), mm=[(a, 0, 32)])
    add(f"{algo}-two-images-one-block", algo=algo, seed=None, bs=bs,
        tokens=toks(80, [(3, 20), (23, 9)]), mm=[(a, 3, 20), (b, 23, 9)])
    add(f"{algo}-same-image-twice-one-block", algo=algo, seed=None, bs=bs,
        tokens=toks(80, [(3, 20), (23, 9)]), mm=[(a, 3, 20), (a, 23, 9)])
    add(f"{algo}-four-images-one-block", algo=algo, seed=None, bs=64,
        tokens=toks(200, [(2, 10), (12, 10), (22, 10), (32, 10)]),
        mm=[("i1", 2, 10), ("i2", 12, 10), ("i3", 22, 10), ("i4", 32, 10)])
    add(f"{algo}-image-in-partial-tail", algo=algo, seed=None, bs=bs,
        tokens=toks(40, [(33, 5)]), mm=[(a, 33, 5)])
    add(f"{algo}-long-unicode-identifier", algo=algo, seed=None, bs=bs,
        tokens=toks(60, [(10, 30)]), mm=[("é" * 200 + "图" * 30, 10, 30)])
    add(f"{algo}-salt-wv", algo=algo, seed=None, bs=bs, tokens=toks(50, [(20, 12)]),
        mm=[(a, 20, 12)], salt="opd:-:3", wv=WV)
    add(f"{algo}-salt-only", algo=algo, seed=None, bs=bs, tokens=toks(40), salt="nosalt:11960")
    add(f"{algo}-lora", algo=algo, seed=None, bs=bs, tokens=toks(40, [(4, 8)]), mm=[(a, 4, 8)],
        lora=("adapter", "/p/adapter"))
    for la in (1, 3):
        add(f"{algo}-lookahead{la}", algo=algo, seed=None, bs=bs, la=la,
            tokens=toks(90, [(14, 20), (47, 3)]), mm=[(a, 14, 20), (b, 47, 3)], salt="s")
    add(f"{algo}-bs64-many", algo=algo, seed="0", bs=64,
        tokens=toks(64 * 9 + 5, [(70, 300), (400, 100)]), mm=[(a, 70, 300), (b, 400, 100)])
    add(f"{algo}-big-token", algo=algo, seed=None, bs=4, tokens=[2**31, 2**31 + 1, 2**32 - 1, 5, 1, 2**24, 3, 4])

json.dump({"engine": ENGINE, "vllm_file": vllm.__file__,
           "generator": "gen_engine_hash_oracle.py (ROUTER-V2 12-25)", "cases": cases},
          open(out_path, "w"), indent=1, ensure_ascii=False)
print("ORACLE_OK", len(cases), out_path)
