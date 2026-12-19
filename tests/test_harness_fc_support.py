"""Helpers for the tests of the microVM sandbox runtimes. This file holds no test.

- make_repos: small git repositories that the sandbox tools can parse and test.
- fake_pytest: a stand-in for the pytest program, so the tests need no pytest.
- StubLLM: an HTTP server that answers the three calls the harness makes to vLLM.
- process_cgroup_root: lets the OS-process runtime run without cgroup access.
- CallLog: records what the harness calls on the coordinator, per agent.
"""

from __future__ import annotations

import contextlib
import functools
import http.server
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

import benchmarks.real_agent_stress as ras
from copack_agents.cgroup import CgroupV2Controller

REPO_NAMES = ("alpha", "beta")

# Metric columns of the real-agent row at df43d56, in order, after the common columns.
DF43D56_METRIC_COLUMNS = (
    "mode", "n_agents", "turns_per_agent", "completed_turns", "sandbox_ram_cap_mb",
    "nominal_sb_gb", "makespan_s", "avg_agent_done_s", "turns_per_min", "ttft_p50_ms",
    "ttft_p95_ms", "wake_p50_ms", "wake_p95_ms", "tool_p50_ms", "tool_p95_ms",
    "gen_toks_per_s", "gpu_util_avg_pct", "gpu_util_p95_pct", "gpu_mem_bw_avg_pct",
    "gpu_vram_peak_mb", "gpu_vram_total_mb", "gpu_power_avg_w", "gpu_temp_max_c",
    "host_cpu_avg_pct", "sb_ram_peak_mb", "sb_kernel_peak_mb", "peak_live_sandboxes",
    "kv_gc_files_deleted", "freezes", "restores", "avg_freeze_mb", "io_gate_yields",
    "oom_kills", "verified_agents", "errors", "first_error", "nvme_read_gb",
    "nvme_write_gb", "nvme_used_pct", "vllm_gpu_kv_hit_pct", "vllm_offload_kv_hit_pct",
    "vllm_total_kv_hit_pct",
)


# A UNIX socket path holds at most 107 bytes on Linux. The fleet tests add about
# 75 bytes below the temporary directory, so a longer base is replaced by /tmp.
TMP_BASE_MAX_LEN = 24


def _short_tmp_base() -> str | None:
    """None keeps Python's default base. A long default goes to /tmp when it is usable."""
    if len(tempfile.gettempdir()) <= TMP_BASE_MAX_LEN:
        return None
    return "/tmp" if os.access("/tmp", os.W_OK | os.X_OK) else None


@contextlib.contextmanager
def short_tmpdir() -> Iterator[Path]:
    """A temporary directory with a short path, because UNIX socket paths are short."""
    with tempfile.TemporaryDirectory(prefix="hfc", dir=_short_tmp_base()) as td:
        yield Path(td)


def make_repos(root: Path) -> list[Path]:
    repos = []
    for name in REPO_NAMES:
        repo = root / name
        (repo / "pkg").mkdir(parents=True)
        (repo / "tests").mkdir()
        for i in range(4):
            (repo / "pkg" / f"mod{i}.py").write_text(
                f'"""Module {i} of {name}."""\n\n\n'
                f"class Thing{i}:\n    def value(self):\n        return {i}\n\n\n"
                f"def helper_{name}_{i}(x):\n    return x + {i}\n",
                encoding="utf-8",
            )
        (repo / "tests" / "test_basic.py").write_text(
            "def test_basic():\n    assert 1 + 1 == 2\n", encoding="utf-8"
        )
        subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
        repos.append(repo)
    return repos


def fake_pytest(root: Path) -> str:
    """A program that takes pytest's arguments and reports a pass."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "fake_pytest"
    path.write_text("#!/bin/sh\necho '2 passed in 0.01s'\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


class _StubHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args: Any) -> None:
        del args

    def do_GET(self) -> None:  # noqa: N802
        stub: StubLLM = self.server.stub  # type: ignore[attr-defined]
        if self.path == "/version":
            body = json.dumps({"version": "0.0-stub"}).encode("utf-8")
        elif self.path == "/metrics":
            n = len(stub.requests)
            body = (
                f"vllm:prefix_cache_queries_total {n * 100}\n"
                f"vllm:prefix_cache_hits_total {n * 40}\n"
            ).encode("utf-8")
        else:
            body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        stub: StubLLM = self.server.stub  # type: ignore[attr-defined]
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        with stub.lock:
            stub.requests.append(
                {
                    "agent_id": (req.get("kv_transfer_params") or {}).get("agent_id"),
                    "max_tokens": req.get("max_tokens"),
                    "has_priority": "priority" in req,
                    "has_salt": "cache_salt" in req,
                    "prompt_chars": len(req.get("prompt", "")),
                }
            )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(3):
            self.wfile.write(f'data: {{"choices":[{{"text":"t{i}"}}]}}\n\n'.encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")


class _StubServer(http.server.ThreadingHTTPServer):
    # The default backlog of 5 resets connections when hundreds of agents call together.
    request_queue_size = 1024


class StubLLM:
    """Answers POST /v1/completions (a stream of 3 tokens), GET /metrics and GET /version."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self._srv = _StubServer(("127.0.0.1", 0), _StubHandler)
        self._srv.daemon_threads = True
        self._srv.stub = self  # type: ignore[attr-defined]
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "StubLLM":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()


@contextlib.contextmanager
def process_cgroup_root(root: Path) -> Iterator[None]:
    """Give the OS-process runtime a directory in place of the cgroup file system.

    The daemons start as they do on a benchmark host. Only the memory numbers
    are missing (they read as 0), so nothing is frozen.
    """
    root.mkdir(parents=True, exist_ok=True)
    real = ras.CgroupV2Controller
    ras.CgroupV2Controller = functools.partial(CgroupV2Controller, root=root)  # type: ignore[misc,assignment]
    try:
        yield
    finally:
        ras.CgroupV2Controller = real  # type: ignore[misc]


class CallLog:
    """Per agent, the calls that the harness makes on the coordinator and its sandboxes."""

    def __init__(self) -> None:
        self.calls: dict[str, list[tuple[Any, ...]]] = {}
        self._lock = threading.Lock()
        self._thread_agent: dict[int, str] = {}

    def add(self, agent_id: str, *entry: Any) -> None:
        with self._lock:
            self.calls.setdefault(agent_id, []).append(entry)

    def bind_thread(self, agent_id: str) -> None:
        with self._lock:
            self._thread_agent[threading.get_ident()] = agent_id

    def thread_agent(self) -> str:
        with self._lock:
            return self._thread_agent.get(threading.get_ident(), "?")


def recording_coordinator(
    log: CallLog, runtime: str | None = None, pytest_bin: str | None = None
) -> type:
    """A CoLocatedSandboxCoordinator that writes every call of the harness to `log`.

    With `runtime`, the class also forces that sandbox_runtime. That is how a
    harness that does not pass the keyword yet is run with the mock runtime.
    With `pytest_bin`, the sandboxes run that program in place of pytest.
    """

    class Recording(ras.CoLocatedSandboxCoordinator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if runtime is not None:
                kwargs["sandbox_runtime"] = runtime
            if pytest_bin is not None:
                kwargs["pytest_bin"] = pytest_bin
            super().__init__(*args, **kwargs)

        def register(self, agent_id: str, repo_src: Path, target_rss_mb: float = 140.0) -> Any:
            log.add(agent_id, "register", repo_src.name, target_rss_mb)
            return super().register(agent_id, repo_src, target_rss_mb)

        def acquire_hot(self, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            log.bind_thread(agent_id)
            log.add(agent_id, "acquire_hot", timeout_s)
            return super().acquire_hot(agent_id, timeout_s)

        def release(self, agent_id: str, next_phase: str) -> None:
            log.add(agent_id, "release", next_phase)
            super().release(agent_id, next_phase)

        def acquire_tool_burst_lease(self) -> None:
            log.add(log.thread_agent(), "lease+")
            super().acquire_tool_burst_lease()

        def release_tool_burst_lease(self) -> None:
            log.add(log.thread_agent(), "lease-")
            super().release_tool_burst_lease()

        def destroy_agent(self, agent_id: str) -> None:
            log.add(agent_id, "destroy_agent")
            super().destroy_agent(agent_id)

    return Recording


FLEET_TOOLS = ("ANALYZE", "PATCH_AND_TEST", "VERIFY")


def recording_rpc(log: CallLog) -> Any:
    """unix_json_rpc that writes each tool call of the harness, and whether it worked, to `log`.

    Make it before the module's function is replaced. Requests that a runtime
    sends to its own sandboxes (INIT, PING, the snapshot requests) are not the
    harness's calls and are not written.
    """
    real = ras.unix_json_rpc

    def rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
        res = real(sock_path, payload, timeout_s)
        if payload.get("op") in FLEET_TOOLS:
            detail = payload.get("turn_idx", payload.get("query", payload.get("expected_turns", "")))
            log.add(Path(sock_path).stem, "rpc", payload["op"], detail, bool(res.get("ok")))
        return res

    return rpc


@contextlib.contextmanager
def patched(module: Any, **names: Any) -> Iterator[None]:
    """Replace names of a module for the length of a with-block."""
    old = {k: getattr(module, k) for k in names}
    for k, v in names.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


@contextlib.contextmanager
def main_env(td: Path) -> Iterator[None]:
    """For a test that calls the harness's main().

    Fake host labels, the raw folder inside the test's folder, and the tree
    taken as clean for the check of the added lines: a developer's tree is
    often dirty, and that check has its own test.
    """
    import benchmarks.real_agent_provenance as prov

    def clean(repo_dir: Any) -> str:
        del repo_dir
        return ""

    with env(**fake_host_env(), COPACK_RAW_DIR=str(td / "raw")), patched(prov, git_diff=clean):
        if hasattr(ras, "git_diff"):
            with patched(ras, git_diff=clean):
                yield
        else:
            yield


def fake_host_env() -> dict[str, str]:
    """Environment for a dry run on a development host: fixed host labels, fixed hash seed.

    These tests build rows from the tree they run in. An export of the tree has
    no .git (a kit ships such a tree), and a row then takes its commit from
    COPACK_COMMIT. In a clone git gives the commit and nothing is set here: a
    COPACK_COMMIT that differs from HEAD stops a run. The two names are set
    for the test that asks for them and for no other test of the process.
    """
    values = {"COPACK_PROVENANCE_FAKE": "1", "PYTHONHASHSEED": "0"}
    if not (Path(__file__).resolve().parents[1] / ".git").exists():
        values.update(COPACK_COMMIT="ab" * 20, COPACK_PATCH_SHA="")
    return values


@contextlib.contextmanager
def env(**values: str) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
