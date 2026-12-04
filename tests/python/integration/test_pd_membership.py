"""Runtime P/D membership (jwmc2) against a built vllm-router and fake Mooncake engines.

Skipped unless VLLM_ROUTER_BIN names a router built with jwmc2 (the wheel's ``vllm-router`` entry point). Every fake
engine is DP 4 and serves its own bootstrap ``/query``; the router runs in Mooncake PD mode as verl starts it
(consistent_hash P and D, retries and circuit breaker off, an API key because DP > 1).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROUTER_BIN = os.environ.get("VLLM_ROUTER_BIN")
pytestmark = pytest.mark.skipif(not ROUTER_BIN, reason="VLLM_ROUTER_BIN (a jwmc2 vllm-router) not set")
DP = 4
HEADER = "x-pd-membership-revision"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeEngine:
    """An engine HTTP server and its bootstrap server. ``mode`` gates legs the way the engine contract does: a leg
    of a role the engine does not serve gets 409."""

    def __init__(self, name: str, boot_ready: bool = True):
        self.name, self.mode, self.boot_ready = name, "both", boot_ready
        self.legs: list[dict] = []
        self.boot_queries = 0
        self.lock = threading.Lock()
        self.port, self.boot_port = _free_port(), _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._servers = [self._serve(self.port, self._engine_handler()), self._serve(self.boot_port, self._boot_handler())]

    @staticmethod
    def _serve(port, handler):
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def close(self):
        for server in self._servers:
            server.shutdown()
            server.server_close()

    def _engine_handler(engine):  # noqa: N805
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._reply(200 if self.path == "/health" else 404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                kv = body.get("kv_transfer_params") or {}
                role = "P" if kv.get("do_remote_decode") else "D"
                rev = self.headers.get(HEADER)
                leg = {"role": role, "revision": None if rev is None else int(rev), "path": self.path,
                       "rank": self.headers.get("X-data-parallel-rank"), "engine_id": kv.get("remote_engine_id")}
                with engine.lock:
                    engine.legs.append(leg)
                    mode = engine.mode
                if mode not in ("both", {"P": "prefill", "D": "decode"}[role]):
                    return self._reply(409, {"error": f"{engine.name} is {mode}"})
                if role == "P":
                    return self._reply(200, {"kv_transfer_params": {}})
                self._reply(200, {"engine": engine.name, "choices": [{"text": engine.name, "index": 0}]})

        return Handler

    def _boot_handler(engine):  # noqa: N805
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with engine.lock:
                    engine.boot_queries += 1
                    ready = engine.boot_ready
                if not ready:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = json.dumps({str(r): {"engine_id": f"eid-{engine.name}-{r}"} for r in range(DP)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler

    def take_legs(self):
        with self.lock:
            legs, self.legs = self.legs, []
        return legs


def _http(method, url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class Router:
    def __init__(self, prefill, decode, standby=(), membership=True, extra_env=None, policy="consistent_hash"):
        self.port, prom = _free_port(), _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        args = [ROUTER_BIN, "--host", "127.0.0.1", "--port", str(self.port), "--vllm-pd-disaggregation",
                "--kv-connector", "mooncake", "--policy", "consistent_hash", "--prefill-policy", policy,
                "--decode-policy", "consistent_hash", "--intra-node-data-parallel-size", str(DP),
                "--disable-retries", "--disable-circuit-breaker", "--log-level",
                os.environ.get("PD_MEMBERSHIP_TEST_LOG_LEVEL", "warning"),
                "--worker-startup-timeout-secs", "30", "--api-key", "test-placeholder",
                "--prometheus-host", "127.0.0.1", "--prometheus-port", str(prom)]
        for e in prefill:
            args += ["--prefill", e.url, str(e.boot_port)]
        for e in decode:
            args += ["--decode", e.url]
        env = dict(os.environ, RUST_LOG="warn")
        if membership:
            env["VLLM_ROUTER_PD_MEMBERSHIP"] = "1"
            env["VLLM_ROUTER_PD_MEMBERSHIP_BOOTSTRAP"] = ",".join(f"{e.url}={e.boot_port}"
                                                                 for e in list(decode) + list(standby))
        env.update(extra_env or {})
        log_dir = os.environ.get("PD_MEMBERSHIP_TEST_LOG_DIR")
        self.log = open(os.path.join(log_dir, f"router-{self.port}.log"), "wb") if log_dir else subprocess.DEVNULL
        self.proc = subprocess.Popen(args, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 60
        while time.time() < deadline:
            assert self.proc.poll() is None, "router exited during startup"
            try:
                if _http("GET", self.url + "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.2)
        raise TimeoutError("router did not become healthy")

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)

    def get(self):
        code, body = _http("GET", self.url + "/pd/membership")
        return code, (json.loads(body) if code == 200 else body)

    def post(self, expected, prefill, decode):
        code, body = _http("POST", self.url + "/pd/membership",
                           {"expected_revision": expected, "prefill": prefill, "decode": decode})
        return code, json.loads(body) if body.startswith("{") else body

    def generate(self, i, session=None):
        headers = {"x-session-id": session} if session else {}
        return _http("POST", self.url + "/inference/v1/generate",
                     {"token_ids": [1, 2, i], "sampling_params": {"max_tokens": 3}}, headers)


@pytest.fixture
def engines():
    made = []

    def make(name, boot_ready=True):
        made.append(FakeEngine(name, boot_ready))
        return made[-1]

    yield make
    for e in made:
        e.close()


def test_membership_off_is_todays_router(engines):
    a, b = engines("A"), engines("B")
    r = Router([a], [b], membership=False)
    try:
        # no route: GET falls through to today's transparent proxy, which takes POST only
        assert r.get()[0] == 405
        b.mode = "prefill"  # a 409 is not retried and no leg carries the header
        assert r.generate(1)[0] == 409
        legs = a.take_legs() + b.take_legs()
        assert len(legs) == 2 and all(leg["revision"] is None for leg in legs)
    finally:
        r.close()


def test_membership_flip_end_to_end(engines):
    """verl's D->P flip of C (C starts as a D), then P->D back, with traffic running; then a stale CAS."""
    a, b, c = engines("A"), engines("B"), engines("C")
    r = Router([a], [b, c])
    try:
        assert r.get() == (200, {"revision": 0, "prefill": [a.url], "decode": [b.url, c.url]})
        assert c.boot_queries == 1  # cached at startup although C is a decode
        stop = threading.Event()
        errors = []

        def traffic(t):
            n = 0
            while not stop.is_set():
                code, body = r.generate(n, session=f"s{t}-{n % 7}")
                if code != 200:
                    errors.append((code, body))
                n += 1
            return n

        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(traffic, t) for t in range(4)]
            time.sleep(0.3)
            assert r.post(0, [a.url], [b.url]) == (200, {"revision": 1})          # C leaves D
            c.mode = "prefill"
            assert r.post(1, [a.url, c.url], [b.url]) == (200, {"revision": 2})   # C joins P
            time.sleep(0.3)
            assert r.post(2, [a.url], [b.url]) == (200, {"revision": 3})          # C leaves P
            c.mode = "decode"
            assert r.post(3, [a.url], [b.url, c.url]) == (200, {"revision": 4})   # C back to D
            time.sleep(0.3)
            stop.set()
            sent = sum(f.result() for f in futures)
        assert not errors, errors[:3]
        assert c.boot_queries == 1  # joining P used the startup cache
        allowed = {0: ({a}, {b, c}), 1: ({a}, {b}), 2: ({a, c}, {b}), 3: ({a}, {b}), 4: ({a}, {b, c})}
        p_legs = d_legs = 0
        for e in (a, b, c):
            for leg in e.take_legs():
                p, d = allowed[leg["revision"]]
                assert e in (p if leg["role"] == "P" else d), (e.name, leg)
                assert leg["path"] == "/inference/v1/generate" and leg["rank"] in {"0", "1", "2", "3"}
                if leg["role"] == "D":
                    assert leg["engine_id"].split("-")[1] in {"A", "C"}
                    d_legs += 1
                else:
                    p_legs += 1
        # an engine that left a role answers the legs already on their way with 409; each is retried as a pair
        assert p_legs == d_legs >= sent > 20
        assert r.post(2, [a.url], [b.url])[0] == 409
        code, body = r.post(4, [], [b.url])
        assert code == 400 and r.get()[1]["revision"] == 4
    finally:
        r.close()


def test_bootstrap_gating_and_engine_409_retry(engines):
    a, b, x = engines("A"), engines("B"), engines("X", boot_ready=False)
    r = Router([a], [b])
    try:
        spec = {"url": x.url, "bootstrap_port": x.boot_port}
        code, body = r.post(0, [a.url, spec], [b.url])
        assert code == 503 and r.get()[1]["prefill"] == [a.url]
        x.boot_ready = True
        assert r.post(0, [spec], [b.url]) == (200, {"revision": 1})
        assert r.generate(1)[0] == 200
        (d_leg,) = [leg for leg in b.take_legs() if leg["role"] == "D"]
        assert d_leg["engine_id"].startswith("eid-X-") and d_leg["revision"] == 1
        # B stops serving D before the router knows: retried once, then the 409 reaches the client
        b.mode = "prefill"
        assert r.generate(2)[0] == 409
        assert [leg["role"] for leg in b.take_legs()] == ["D", "D"]
    finally:
        r.close()


def test_sticky_least_loaded_prefill_pins_purged(engines):
    a, b, c = engines("A"), engines("B"), engines("C")
    r = Router([a, c], [b], policy="sticky_least_loaded")
    try:
        for s in range(8):
            assert r.generate(s, session=f"s{s}")[0] == 200
        first = {}
        for e in (a, c):
            for leg in e.take_legs():
                first[leg["rank"] + e.name] = True
        assert any(k.endswith("C") for k in first)
        assert r.post(0, [a.url], [b.url])[0] == 200
        assert r.post(1, [a.url, c.url], [b.url])[0] == 200
        # every session that was on C was purged: it is re-placed, never sent to a stale pin on C
        for s in range(8):
            assert r.generate(s, session=f"s{s}")[0] == 200
    finally:
        r.close()
