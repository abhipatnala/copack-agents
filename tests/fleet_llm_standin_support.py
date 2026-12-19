"""Helpers for the tests of the LLM stand-in (benchmarks/fleet_llm_standin.py).

Three things: small fleet files that hold `llm_ms`, the stand-in as a child
process on a free loopback port, and the fleet harness with stand-in sandboxes
but with its real clock and its real HTTP client, so that every call it makes
goes to the stand-in over a socket.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import harness_fleet_stubs as stubs  # noqa: E402

DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
# The names of the harness that the stubs replace and that these tests need real.
REAL_NAMES = (
    "time", "stream_vllm_completion", "stream_completion_with_usage", "fetch_server_version",
    "fetch_server_name",
    "scrape_vllm_kv_metrics", "scrape_vllm_metrics",
)
# A test that is not about lateness gives the stand-in this limit, so that a busy
# test host cannot make its run "late". `late_limit_ms=None` keeps the stand-in's own limit.
ROOMY_LATE_LIMIT_MS = 60_000.0


def make_fleet(n_agents: int, calls: int = 3, seed: int = 1, *, prompt_tokens: int = 200, growth: int = 60,
               llm_ms: tuple[float, float] = (30.0, 150.0), arrival_span_ms: float = 400.0,
               output_tokens: tuple[int, int] = (3, 12), gap_ms: tuple[float, float] = (5.0, 25.0)) -> dict:
    """A small fleet in the form of a fleet file (copack-fleet/1), with `llm_ms` in every call.

    The same arguments give the same fleet. Every second call also has
    `llm_ttft_ms`. Tools take no real time: `sleep` tools of a few ms, and
    `analyze` and `patch_and_test` with the real duration of the stand-in sandbox.
    """
    rng = random.Random(f"llm-standin:{seed}:{n_agents}:{calls}")
    agents = []
    for i in range(n_agents):
        prev = 0
        agent_calls = []
        for k in range(calls):
            prompt = prompt_tokens + k * growth + rng.randrange(0, 20)
            total = round(rng.uniform(*llm_ms), 3)
            tool = None
            if k:
                op = ("sleep", "analyze", "patch_and_test")[(i + k) % 3]
                tool = {"name": op, "op": op, "ms": round(rng.uniform(2.0, 8.0), 3) if op == "sleep" else None,
                        "n_calls": 1}
            call = {
                "initiator": "user" if k == 0 else "agent",
                "gap_ms": 0.0 if k == 0 else round(rng.uniform(*gap_ms), 3),
                "tool": tool,
                "gap_after_tool_ms": 0.0 if k == 0 else round(rng.uniform(0.0, 4.0), 3),
                "prompt_tokens": prompt,
                "cached_tokens": prev,
                "output_tokens": rng.randint(*output_tokens),
                "llm_ms": total,
            }
            if k % 2:
                call["llm_ttft_ms"] = round(total * rng.uniform(0.1, 0.6), 3)
            agent_calls.append(call)
            prev = prompt
        agents.append({
            "agent_id": f"s{i:04d}", "numeric_id": i + 1, "tier": "trace", "session_ref": "",
            "prompt_content": "filler", "repo_idx": i % 4, "target_rss_mb": 100.0,
            "arrival_ms": round(rng.uniform(0.0, arrival_span_ms), 3),
            "calls": agent_calls, "end": {"tool": None, "gap_ms": 0.0},
        })
    return {
        "schema": "copack-fleet/1", "workload_id": f"standin-n{n_agents}-s{seed}", "seed": seed,
        "source": {"kind": "synthetic", "name": "made-up fleet for the stand-in's tests", "licence": "none"},
        "scaling": {"max_context_tokens": 131072, "chars_per_token": 4.0, "prompt_rule": "none",
                    "idle_compression": 1.0, "capped_calls": 0, "cached_clamped_calls": 0},
        "agents": agents,
    }


def write_fleet(path: Path, fleet: dict) -> Path:
    path.write_text(json.dumps(fleet), encoding="utf-8")
    return path


class Server:
    """The stand-in as a child process of the test, on a free loopback port."""

    def __init__(self, fleet_file: Path, log_file: Path | None = None, *, cwd: Path | None = None,
                 extra: tuple[str, ...] = (), env: dict[str, str] | None = None,
                 late_limit_ms: float | None = ROOMY_LATE_LIMIT_MS) -> None:
        self.log_file = log_file
        argv = [sys.executable, "-m", "benchmarks.fleet_llm_standin", "--fleet-file", str(fleet_file), "--port", "0", *extra]
        if late_limit_ms is not None:
            argv += ["--late-limit-ms", str(late_limit_ms)]
        if log_file is not None:
            argv += ["--log-file", str(log_file)]
        child_env = {k: v for k, v in os.environ.items() if not k.startswith("COPACK_")}
        child_env["PYTHONPATH"] = str(REPO_ROOT)
        child_env.update(env or {})
        self.proc = subprocess.Popen(
            argv, cwd=str(cwd or REPO_ROOT), env=child_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        line = self.proc.stdout.readline()
        if "ready" not in line:
            err = self.proc.stderr.read()
            self.proc.wait(timeout=10)
            raise RuntimeError(f"the stand-in did not start: {line!r} {err[-400:]}")
        self.ready_line = line.strip()
        self.port = int(dict(p.split("=", 1) for p in line.split() if "=" in p)["port"])
        self.url = f"http://127.0.0.1:{self.port}"
        self.rc: int | None = None

    def get(self, path: str, timeout: float = 10.0) -> tuple[int, dict[str, str], bytes]:
        with urllib.request.urlopen(self.url + path, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()

    def stats(self) -> dict[str, Any]:
        return json.loads(self.get("/standin/stats")[2])

    def stop(self) -> int:
        """SIGTERM to the test's own child, then its exit code."""
        if self.rc is None:
            self.proc.terminate()
            try:
                self.rc = self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()  # the test's own child did not stop on SIGTERM; leave no process behind
                self.proc.wait()
                raise
            finally:
                self.proc.stdout.close()
                self.proc.stderr.close()
        return self.rc

    def log_lines(self) -> list[dict[str, Any]]:
        assert self.log_file is not None
        return [json.loads(x) for x in self.log_file.read_text(encoding="utf-8").splitlines()]

    def __enter__(self) -> "Server":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def completion_payload(agent: str, max_tokens: int, *, prompt: str = "p", stream: bool = True, usage: bool = True,
                       model: str = "stub/model", **extra: Any) -> dict[str, Any]:
    """The request body that the harness's client sends (messy:950-963)."""
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                               "stream": stream, "kv_transfer_params": {"agent_id": agent}}
    if stream and usage:
        payload["stream_options"] = {"include_usage": True}
    payload.update(extra)
    return payload


def post(url: str, payload: Any, timeout: float = 30.0,
         headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes, float]:
    """POST /v1/completions. Returns status, headers, the whole body and the time it took (ms)."""
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{url}/v1/completions", data=data,
                                 headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, headers, body = resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        status, headers, body = exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()
    return status, headers, body, (time.monotonic() - t0) * 1000.0


def fresh_harness() -> Any:
    """A second, untouched copy of the harness module.

    Other tests replace names on `benchmarks.messy_real_world_stress` and do not
    put them back. These tests need the real clock and the real HTTP client, so
    they load the harness's source once more under another module name.
    """
    from benchmarks import messy_real_world_stress as head

    spec = importlib.util.spec_from_file_location("benchmarks.messy_for_llm_standin", head.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_harness(harness: Any, tmp: Path, url: str, argv: list[str], *, sandbox_cmd_s: float = 0.0,
                max_fleet: int | None = None, env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run the harness's main() against the stand-in at `url`.

    The sandbox side is the stand-in of harness_fleet_stubs (the "mock
    runtime" of the tests: no daemon, no cgroup). The clock and the LLM
    client are the harness's real ones. `sandbox_cmd_s` makes every sandbox
    command take that much real time, which stands for a slower sandbox mode.
    `max_fleet` lifts the harness's thread limit for this run only.
    Returns run_main's dict plus `llm`: (agent, call index) -> the client's times.
    """
    real = {name: getattr(harness, name) for name in REAL_NAMES}
    llm: dict[tuple[str, int], dict[str, Any]] = {}
    lock = threading.Lock()
    seen: dict[str, int] = {}

    def recording_stream(**kwargs: Any) -> Any:
        out = real["stream_completion_with_usage"](**kwargs)
        with lock:
            k = seen.get(kwargs["agent_id"], 0)
            seen[kwargs["agent_id"]] = k + 1
            llm[(kwargs["agent_id"], k)] = {"ttft_ms": out[0], "total_ms": out[1], "tokens": out[2], "usage": out[3]}
        return out

    class Gate(stubs._FakeGate):
        """The stub gate, plus the two calls that the real LLM client makes on it."""

        def enter_kv_read(self) -> None:
            with lock:
                gate["enter"] += 1

        def exit_kv_read(self) -> None:
            with lock:
                gate["exit"] += 1

    gate = {"enter": 0, "exit": 0}

    def setup(rec: Any) -> None:
        for name in REAL_NAMES:
            setattr(harness, name, real[name])
        harness.stream_completion_with_usage = recording_stream
        harness.NVMeIOGate = Gate
        if sandbox_cmd_s:
            fake_rpc = harness.unix_json_rpc

            def slow_rpc(sock_path: Any, payload: dict, timeout_s: float = 90.0) -> dict:
                time.sleep(sandbox_cmd_s)
                return fake_rpc(sock_path, payload, timeout_s)

            harness.unix_json_rpc = slow_rpc
        if max_fleet is not None:
            harness.MAX_FLEET_THREADS = max_fleet

    limit = harness.MAX_FLEET_THREADS
    try:
        result = stubs.run_main(harness, tmp, argv + ["--base-url", url], env, setup=setup)
    finally:
        harness.MAX_FLEET_THREADS = limit
        for name in REAL_NAMES:
            setattr(harness, name, real[name])
    result["llm"] = llm
    result["gate"] = gate
    return result
