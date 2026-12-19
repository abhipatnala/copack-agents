"""Stand-ins for the fleet harness tests: no GPU, no cgroup v2, no vLLM server.

The fleet harness (benchmarks/messy_real_world_stress.py) needs a sandbox
coordinator, a sandbox daemon and a vLLM server. None of them can run on a
development desktop, so the tests replace them with the recorders in this
file and run the real harness loop on top. Time is virtual: each thread has
its own clock, `sleep` moves it forward, and a fake tool "takes" the time the
test sets. So a test can check the order and the timing of the calls exactly.

Run as a program, it builds one fleet through the real loop and prints a
digest of every prompt. The seed test runs that twice in separate processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The two owned files as they were at the base commit, kept as fixtures so that
# the suite passes in a folder with no git history. BASE_SHA256 is the SHA-256
# of `git show <base>:<file>`; a test compares the fixtures with it.
BASE_COMMIT = "df43d56833c6888fa08ed88415686c9242996a54"
BASE_MESSY = Path(__file__).resolve().parent / "data" / "base_messy_real_world_stress.py"
BASE_SCRIPT = Path(__file__).resolve().parent / "data" / "base_run_messy_real_world_gpu.sh"
BASE_SHA256 = {
    "base_messy_real_world_stress.py": "a90df7dfb12dd9e0afcaea1f2b1c7ca9aa050a06779258c05a91be524f4a285c",
    "base_run_messy_real_world_gpu.sh": "0e42d0a42d1b542ba784ce612774a9bf5d80c2fe37787f61b7402de6a3251672",
}
# What the stand-in for git answers: a clean tree at a made-up commit.
CLEAN_GIT = {"commit": "0" * 40, "dirty": 0, "patch_sha": "", "diff": ""}


# --- virtual time -----------------------------------------------------------
class FakeClock:
    """A stand-in for the `time` module with one virtual clock per thread."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _now(self) -> float:
        return getattr(self._local, "t", 0.0)

    def sleep(self, seconds: float) -> None:
        self._local.t = self._now() + max(0.0, float(seconds))

    def monotonic(self) -> float:
        return self._now()

    def time(self) -> float:
        return 1_700_000_000.0 + self._now()


# --- recorder ---------------------------------------------------------------
class Recorder:
    """Collects every call the harness makes, in order, with its virtual time."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self.coordinator_kwargs: dict[str, Any] = {}
        self.created: list[str] = []
        self.op_ms: dict[str, float] = {}
        self.acquire_ms = 0.0
        self.fail_ops: set[str] = set()
        self.usage = True
        self.thread_agent: dict[int, str] = {}

    def add(self, agent: str, kind: str, **detail: Any) -> None:
        with self.lock:
            self.events.append({"agent": agent, "kind": kind, "t": self.clock.monotonic(), **detail})

    def of(self, agent: str) -> list[dict[str, Any]]:
        with self.lock:
            return [e for e in self.events if e["agent"] == agent]

    def kinds(self, agent: str) -> list[str]:
        return [e["kind"] for e in self.of(agent)]


RECORDER: Recorder | None = None


def _rec() -> Recorder:
    assert RECORDER is not None, "install() was not called"
    return RECORDER


# --- coordinator ------------------------------------------------------------
class _FakeSlot:
    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.sock_path = Path(f"stub-sock-{agent_id}")
        self._phase = "IDLE"

    @property
    def phase(self) -> str:
        return self._phase

    @phase.setter
    def phase(self, value: str) -> None:
        self._phase = value
        _rec().add(self.agent_id, "slot_phase", phase=value)


class _FakeCgroup:
    def snapshot(self) -> Any:
        return types.SimpleNamespace(kernel_mb=0.0, memory_peak_mb=0.0, oom_kill_events=0)


class FakeCoordinator:
    """Holds the names that contract 4a lists, and nothing else."""

    def __init__(self, **kwargs: Any) -> None:
        _rec().coordinator_kwargs = dict(kwargs)
        self._lock = threading.RLock()
        self._slots: dict[str, _FakeSlot] = {}
        self.cgroup = _FakeCgroup()
        self.peak_live = 0
        self.freezes = 0
        self.restores = 0
        self.freeze_mb_samples: list[float] = []

    def register(self, agent_id: str, repo_src: Path, target_rss_mb: float = 140.0) -> _FakeSlot:
        slot = _FakeSlot(agent_id)
        with self._lock:
            self._slots[agent_id] = slot
        _rec().add(agent_id, "register", repo=Path(repo_src).name, target_rss_mb=target_rss_mb)
        return slot

    def start(self) -> None:
        _rec().add("", "coord_start")

    def stop(self) -> None:
        _rec().add("", "coord_stop")

    def acquire_hot(self, agent_id: str, timeout_s: float | None = 240.0) -> tuple[_FakeSlot, float]:
        rec = _rec()
        rec.add(agent_id, "acquire_hot", timeout_s=timeout_s)
        rec.clock.sleep(rec.acquire_ms / 1000.0)
        rec.add(agent_id, "acquire_hot_done")
        return self._slots[agent_id], rec.acquire_ms

    def release(self, agent_id: str, next_phase: str) -> None:
        _rec().add(agent_id, "release", next_phase=next_phase)

    def acquire_tool_burst_lease(self) -> None:
        rec = _rec()
        rec.add(rec.thread_agent.get(threading.get_ident(), ""), "lease_acquire")

    def release_tool_burst_lease(self) -> None:
        rec = _rec()
        rec.add(rec.thread_agent.get(threading.get_ident(), ""), "lease_release")

    def destroy_agent(self, agent_id: str) -> None:
        _rec().add(agent_id, "destroy_agent")


def fake_unix_json_rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
    del timeout_s
    rec = _rec()
    agent = str(sock_path).replace("stub-sock-", "")
    op = str(payload.get("op"))
    rec.add(agent, f"rpc_{op}", payload=dict(payload))
    rec.clock.sleep(rec.op_ms.get(op, 0.0) / 1000.0)
    rec.add(agent, f"rpc_{op}_done")
    if op in rec.fail_ops:
        return {"ok": False, "error": f"stub failure of {op}"}
    if op == "ANALYZE":
        n = int(payload.get("max_chars", 8000))
        unit = f"# FILE: stub/{agent}/{payload.get('query', '')}\nvalue = compute(value)\n"
        return {"ok": True, "context_text": (unit * (n // len(unit) + 1))[:n]}
    if op == "PATCH_AND_TEST":
        return {"ok": True, "pytest_rc": 0, "git_status": " M stub.py", "pytest_out": "2 passed in 0.01s"}
    return {"ok": True}


def _fake_stream(**kwargs: Any) -> tuple[float, float, int]:
    rec = _rec()
    agent = str(kwargs.get("agent_id"))
    rec.add(
        agent,
        "llm_call",
        prompt=kwargs.get("prompt"),
        max_tokens=kwargs.get("max_tokens"),
        priority=kwargs.get("priority"),
        cache_salt=kwargs.get("cache_salt"),
        io_gate=kwargs.get("io_gate") is not None,
    )
    rec.clock.sleep(0.05)
    rec.add(agent, "llm_done")
    return 20.0, 50.0, int(kwargs.get("max_tokens") or 0)


def fake_stream_vllm_completion(*args: Any, **kwargs: Any) -> tuple[float, float, int]:
    names = ("base_url", "model", "prompt", "max_tokens", "priority", "cache_salt", "agent_id", "io_gate")
    kwargs.update(dict(zip(names, args)))
    return _fake_stream(**kwargs)


def fake_stream_with_usage(*args: Any, **kwargs: Any) -> tuple[float, float, int, dict[str, int]]:
    names = ("base_url", "model", "prompt", "max_tokens", "priority", "cache_salt", "agent_id", "io_gate")
    kwargs.update(dict(zip(names, args)))
    ttft, total, toks = _fake_stream(**kwargs)
    usage: dict[str, int] = {}
    if _rec().usage:
        usage = {"prompt_tokens": len(str(kwargs.get("prompt"))) // 4, "completion_tokens": toks}
    return ttft, total, toks, usage


class _FakeGpuSampler:
    def __init__(self, interval_s: float = 0.5) -> None:
        del interval_s

    def start(self) -> None:
        return None

    def recent_gpu_util_avg(self, window: int = 6) -> float:
        del window
        return 0.0

    def stop_and_summarize(self) -> dict[str, float]:
        return {"gpu_util_avg_pct": 0.0}


class _FakeGate:
    def __init__(self, path: str, create: bool = False, mode: int = 0o660) -> None:
        del create, mode
        _rec().created.append("io_gate")
        self.path = path

    def reset(self) -> None:
        return None

    def stats(self) -> dict[str, int]:
        return {"total_yields": 0}

    def close(self) -> None:
        return None


class _FakeShm:
    def __init__(self, path: str, create: bool = False, mode: int = 0o644) -> None:
        del path, create, mode
        _rec().created.append("phase_shm")

    def reset(self) -> None:
        return None

    def set_agent(self, **kwargs: Any) -> None:
        _rec().add(str(kwargs.get("agent_id")), "shm_set", phase=kwargs.get("phase"), eta_s=kwargs.get("eta_s"))

    def update_meta(self, **kwargs: Any) -> None:
        del kwargs

    def close(self) -> None:
        return None


class _FakeGc:
    def __init__(self, **kwargs: Any) -> None:
        del kwargs
        _rec().created.append("kv_gc")
        self.stats = types.SimpleNamespace(files_deleted=0)

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None


# Every name of the harness module that install() replaces.
STUBBED = (
    "time", "CacheSaltRegistry", "CoLocatedSandboxCoordinator", "unix_json_rpc", "stream_vllm_completion",
    "stream_completion_with_usage", "GpuTelemetrySampler", "NVMeIOGate", "PhaseMapSHM",
    "NVMeKVGarbageCollector", "PrioritySchedulerHelper", "scrape_vllm_kv_metrics", "scrape_vllm_metrics",
    "detect_block_device", "get_block_rw_bytes", "fetch_server_version", "fetch_server_name", "git_state",
)


def uninstall(messy: Any) -> None:
    """Put back every name that install() replaced. Does nothing when no stub is installed."""
    for name, value in messy.__dict__.pop("_hf_real", {}).items():
        setattr(messy, name, value)


def install(messy: Any) -> Recorder:
    """Replace the harness's outside world. Returns the recorder of this run."""
    global RECORDER
    # The stubs are for the tests of one test file. The first install of a file
    # keeps what the module held, and registers a clean-up that puts it back
    # when the tests of that file are over. So a test of the real harness in a
    # later file never runs on the virtual clock or the fake LLM of this one.
    if not hasattr(messy, "_hf_real"):
        messy._hf_real = {name: getattr(messy, name) for name in STUBBED if hasattr(messy, name)}
        unittest.addModuleCleanup(uninstall, messy)
    clock = FakeClock()
    RECORDER = Recorder(clock)
    # Wrap the real helper once, however often a test installs the stubs.
    real_helper = getattr(messy, "_hf_real_helper", messy.PrioritySchedulerHelper)
    messy._hf_real_helper = real_helper

    class RecordingHelper(real_helper):  # type: ignore[misc, valid-type]
        def set_agent_phase(self, agent_id: str, phase: str, *args: Any, **kwargs: Any) -> None:
            names = ("est_prefill_toks", "expected_tool_s", "eta_s", "flush")
            detail = dict(zip(names, args))
            detail.update(kwargs)
            _rec().add(agent_id, "phase", phase=phase, **detail)
            super().set_agent_phase(agent_id, phase, *args, **kwargs)

        def observe_tool_duration(self, agent_id: str, dur_s: float) -> None:
            _rec().add(agent_id, "observe_tool", dur_s=dur_s)
            super().observe_tool_duration(agent_id, dur_s)

    real_salts = getattr(messy, "_hf_real_salts", messy.CacheSaltRegistry)
    messy._hf_real_salts = real_salts

    class AgentStartSalts(real_salts):  # type: ignore[misc, valid-type]
        """Both agent loops derive the salt first. That marks the agent's start:
        the thread's virtual clock goes back to 0, so a reused pool thread
        times each agent from its own start."""

        def derive_scoped(self, verified_agent_id: str, *args: Any, **kwargs: Any) -> str:
            rec = _rec()
            rec.clock._local.t = 0.0
            rec.thread_agent[threading.get_ident()] = verified_agent_id
            return super().derive_scoped(verified_agent_id, *args, **kwargs)

    messy.time = clock
    messy.CacheSaltRegistry = AgentStartSalts
    messy.CoLocatedSandboxCoordinator = FakeCoordinator
    messy.unix_json_rpc = fake_unix_json_rpc
    messy.stream_vllm_completion = fake_stream_vllm_completion
    if hasattr(messy, "stream_completion_with_usage"):
        messy.stream_completion_with_usage = fake_stream_with_usage
    messy.GpuTelemetrySampler = _FakeGpuSampler
    messy.NVMeIOGate = _FakeGate
    messy.PhaseMapSHM = _FakeShm
    messy.NVMeKVGarbageCollector = _FakeGc
    messy.PrioritySchedulerHelper = RecordingHelper
    messy.scrape_vllm_kv_metrics = lambda base_url: {
        "prefix_queries": 0.0, "prefix_hits": 0.0, "ext_queries": 0.0,
        "ext_hits": 0.0, "kv_usage_perc": 0.0, "waiting_capacity": 0.0,
    }
    messy.scrape_vllm_metrics = lambda base_url: types.SimpleNamespace(kv_usage_perc=0.0)
    messy.detect_block_device = lambda mount: "stub"
    messy.get_block_rw_bytes = lambda dev: (0, 0)
    if hasattr(messy, "fetch_server_version"):
        messy.fetch_server_version = lambda base_url: "0.0.0-test"
    if hasattr(messy, "fetch_server_name"):
        messy.fetch_server_name = lambda base_url: "vllm"
    if hasattr(messy, "git_state"):
        # No test may depend on the state of the tree it runs in. The real
        # function has its own test, on a repo that the test makes.
        if not hasattr(messy, "_hf_real_git_state"):
            messy._hf_real_git_state = messy.git_state
        messy.git_state = lambda repo_dir=None: dict(CLEAN_GIT)
    return RECORDER


def dirty_git(diff: str) -> dict[str, Any]:
    """What git_state() gives for a tree with this uncommitted change."""
    return {"commit": "0" * 40, "dirty": 1,
            "patch_sha": hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16], "diff": diff}


# --- fixture repos ----------------------------------------------------------
def make_repos(root: Path, count: int = 4, files: int = 12) -> list[Path]:
    """Small, fixed Python repos. The same call always writes the same bytes."""
    repos: list[Path] = []
    for r in range(count):
        repo = root / f"repo{r}"
        (repo / "pkg").mkdir(parents=True, exist_ok=True)
        for f in range(files):
            body = "".join(
                f"def fn_{r}_{f}_{k}(value):\n    return value * {k + 1} + {r * 100 + f}\n\n"
                for k in range(20 + f)
            )
            (repo / "pkg" / f"mod_{f:02d}.py").write_text(body, encoding="utf-8")
        repos.append(repo)
    return repos


def prompts_by_agent(rec: Recorder) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for e in rec.events:
        if e["kind"] == "llm_call":
            out.setdefault(e["agent"], []).append(e["prompt"])
    return out


def run_generated_fleet(n: int, seed: int, tmp: Path, mode: str = "delta_lru_fcfs", **extra: Any) -> tuple[Recorder, dict[str, Any]]:
    """Run the generated (non-replay) fleet through the real loop on stubs."""
    from benchmarks import messy_real_world_stress as messy

    rec = install(messy)
    repos = make_repos(tmp / "repos")
    row = messy.run_messy_batch(
        total_n=n,
        mode=mode,
        base_url="http://stub.invalid",
        model="stub-model",
        sandbox_ram_mb=3072,
        repos=repos,
        work_dir=tmp / "work",
        phase_map_path=str(tmp / "phases.json"),
        phase_shm_path=str(tmp / "phases.shm"),
        io_gate_path=str(tmp / "gate.shm"),
        nvme_mount=str(tmp),
        use_priority=bool(extra.pop("use_priority", False)),
        seed=seed,
        **extra,
    )
    return rec, row


def load_messy_at(rev: str) -> Any:
    """The harness module as it was at the base commit, loaded beside today's package.

    The source is a fixture (a byte copy, see BASE_SHA256), so the tests need
    no git history.
    """
    from benchmarks import messy_real_world_stress as head

    if rev != BASE_COMMIT:
        raise ValueError("only the base commit has a fixture")
    src = BASE_MESSY.read_text(encoding="utf-8")
    mod = types.ModuleType("benchmarks.messy_at_base")
    mod.__package__ = "benchmarks"
    mod.__file__ = head.__file__
    sys.modules[mod.__name__] = mod
    exec(compile(src, "messy_at_base.py", "exec"), mod.__dict__)
    return mod


def run_batch_on(messy: Any, n: int, seed: int, tmp: Path, mode: str, **extra: Any) -> tuple[Recorder, dict[str, Any]]:
    """Like run_generated_fleet, for a given harness module."""
    rec = install(messy)
    repos = make_repos(tmp / "repos")
    row = messy.run_messy_batch(
        total_n=n,
        mode=mode,
        base_url="http://stub.invalid",
        model="stub-model",
        sandbox_ram_mb=3072,
        repos=repos,
        work_dir=tmp / "work",
        phase_map_path=str(tmp / "phases.json"),
        phase_shm_path=str(tmp / "phases.shm"),
        io_gate_path=str(tmp / "gate.shm"),
        nvme_mount=str(tmp),
        use_priority=bool(extra.pop("use_priority", False)),
        seed=seed,
        **extra,
    )
    return rec, row


def trace(rec: Recorder, tmp: Path) -> dict[str, Any]:
    """What a run did, without the values that change from run to run."""

    def norm(v: Any) -> Any:
        return str(v).replace(str(tmp), "<tmp>") if isinstance(v, (str, Path)) else v

    agents: dict[str, list[Any]] = {}
    for e in rec.events:
        if e["kind"] in ("lease_acquire", "lease_release", "shm_set"):
            continue
        item = [e["kind"]]
        for k in ("phase", "est_prefill_toks", "expected_tool_s", "eta_s", "payload",
                  "max_tokens", "io_gate", "next_phase", "timeout_s", "repo", "target_rss_mb"):
            if k in e:
                item.append((k, e[k]))
        if e["kind"] == "llm_call":
            # The text changed with the seed fix; its length did not.
            item.append(("prompt_chars", len(e["prompt"])))
            item.append(("has_priority", e["priority"] is not None))
            item.append(("has_salt", e["cache_salt"] is not None))
        agents.setdefault(e["agent"], []).append(item)
    return {
        "created": sorted(rec.created),
        "coordinator": {k: norm(v) for k, v in sorted(rec.coordinator_kwargs.items())},
        "agents": agents,
    }


def run_main(
    messy: Any, tmp: Path, argv: list[str], env: dict[str, str] | None = None, setup: Any = None,
    git_diff: str = "",
) -> dict[str, Any]:
    """Run the harness's main() on stubs. Returns its exit code, output and files.

    Raw files go to `tmp`/raw unless `env` sets COPACK_RAW_DIR. `git_diff` is
    the uncommitted change that the stand-in for git reports.
    """
    import contextlib
    import io
    import os

    rec = install(messy)
    if git_diff:
        messy.git_state = lambda repo_dir=None: dirty_git(git_diff)
    if setup is not None:
        setup(rec)
    repos = make_repos(tmp / "repos")
    out_csv = tmp / "out" / "messy.csv"
    base = [
        "--repos-dir", str(repos[0].parent), "--work-dir", str(tmp / "work"),
        "--phase-map", str(tmp / "phases.json"), "--phase-shm", str(tmp / "phases.shm"),
        "--nvme-mount", str(tmp), "--base-url", "http://stub.invalid", "--model", "stub/model",
    ]
    if "--out-csv" in argv:
        out_csv = Path(argv[argv.index("--out-csv") + 1])
    else:
        base += ["--out-csv", str(out_csv)]
    saved = dict(os.environ)
    os.environ["COPACK_PROVENANCE_FAKE"] = "1"
    for k in ("COPACK_EXPERIMENT_ID", "COPACK_LEAK_PATTERNS_FILE", "COPACK_ACCESS_LOG", "COPACK_ENFORCE_EAGER",
              "RUN_V24_ONLY", "COPACK_BLOCK"):
        os.environ.pop(k, None)
    os.environ["COPACK_RAW_DIR"] = str(tmp / "raw")
    for k, v in (env or {}).items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    stdout, stderr = io.StringIO(), io.StringIO()
    rc: Any = 0
    error: BaseException | None = None
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = messy.main(base + argv)
    except SystemExit as exc:
        rc = exc.code
    except Exception as exc:  # the caller asserts on it
        rc, error = 1, exc
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return {"rc": rc, "error": error, "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
            "out_csv": out_csv, "rec": rec}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fleet_digest(n: int, seed: int) -> dict[str, Any]:
    """Every profile and every prompt of one generated fleet, as one SHA-256."""
    from benchmarks import messy_real_world_stress as messy

    with tempfile.TemporaryDirectory(prefix="hf_seed_") as d:
        rec, _row = run_generated_fleet(n, seed, Path(d))
        profiles = [asdict(p) for p in messy.sample_messy_fleet(n, 4, seed)]
        prompts = prompts_by_agent(rec)
    blob = json.dumps({"profiles": profiles, "prompts": prompts}, sort_keys=True).encode("utf-8")
    return {
        "n": n,
        "seed": seed,
        "agents": len(prompts),
        "calls": sum(len(v) for v in prompts.values()),
        "digest": hashlib.sha256(blob).hexdigest(),
        "turn0": {a: hashlib.sha256(v[0].encode("utf-8")).hexdigest()[:16] for a, v in sorted(prompts.items())},
        "str_hash_probe": hash((seed, "mdev_000")),
    }


# --- the run script on stand-in commands -----------------------------------
SCRIPT_REL = "scripts/run_messy_real_world_gpu.sh"
STUB_NAMES = ("vllm", "sudo", "pkill", "curl", "sleep", "rm")
_STUB_BODY = """#!{python}
import json, os, sys
rec = {{"name": os.path.basename(sys.argv[0]), "argv": sys.argv[1:], "env": dict(os.environ)}}
fd = os.open(os.environ["HF_STUB_LOG"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
os.write(fd, (json.dumps(rec) + "\\n").encode("utf-8"))
os.close(fd)
# HF_STUB_REFUSE_CHECK=1: the harness's check before a server start fails.
if os.environ.get("HF_STUB_REFUSE_CHECK") == "1" and rec["name"] == "sudo" and "--dry-run" in rec["argv"]:
    sys.exit(1)
"""


_PYTHON_STUB_BODY = """#!{python}
import os, sys
sys.path.insert(0, {repo!r})
args = [a for a in sys.argv[1:] if a != "-u"]
if args[:2] != ["-m", "benchmarks.messy_real_world_stress"]:
    sys.exit("python3 stand-in: unexpected arguments")
from benchmarks import messy_real_world_stress as m
name = os.environ.get("HF_STUB_DIFF_FILE", "")
diff = open(name, encoding="utf-8").read() if name else ""
m.git_state = lambda repo_dir=None: {{
    "commit": "0" * 40, "dirty": 1 if diff else 0, "patch_sha": "0" * 16 if diff else "", "diff": diff}}
sys.exit(m.main(args[2:]))
"""


def script_text_at(rev: str | None = None) -> str:
    """The run script of the working tree, or the fixture of the base commit."""
    if rev is None:
        return (REPO_ROOT / SCRIPT_REL).read_text(encoding="utf-8")
    if rev != BASE_COMMIT:
        raise ValueError("only the base commit has a fixture")
    return BASE_SCRIPT.read_text(encoding="utf-8")


def run_script_on_stubs(
    text: str, tmp: Path, args: tuple[str, ...] = (), env: dict[str, str] | None = None
) -> dict[str, Any]:
    """Run the script with every outside command replaced by a recorder.

    The script's fixed host paths are moved into `tmp`. The stand-ins record
    their arguments and environment and do nothing else. Before the run, the
    function proves that each name resolves to its stand-in; if one does not,
    it raises and the script is not started.

    `python3` is a stand-in too, but not a recorder: it runs the real harness
    of this repo (the script's dry run asks the harness to check each run),
    with git replaced by a fixed clean state, or by the diff in the file that
    HF_STUB_DIFF_FILE names.
    """
    import os
    import subprocess

    nvme = tmp / "nvme"
    shm = tmp / "shm"
    work = tmp / "repo"
    stubs = tmp / "stubs"
    for d in (nvme / "venv" / "bin", shm, work / "scripts", stubs):
        d.mkdir(parents=True, exist_ok=True)
    (nvme / "venv" / "bin" / "activate").write_text("", encoding="utf-8")
    script = work / "scripts" / "run.sh"
    script.write_text(text.replace("/mnt/nvme", str(nvme)).replace("/dev/shm", str(shm)), encoding="utf-8")
    for name in STUB_NAMES:
        p = stubs / name
        p.write_text(_STUB_BODY.format(python=sys.executable), encoding="utf-8")
        p.chmod(0o755)
    py = stubs / "python3"
    py.write_text(_PYTHON_STUB_BODY.format(python=sys.executable, repo=str(REPO_ROOT)), encoding="utf-8")
    py.chmod(0o755)
    log = tmp / "stub-calls.jsonl"
    log.unlink(missing_ok=True)
    run_env = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(tmp),
        "HF_STUB_LOG": str(log),
        "LC_ALL": "C",
    }
    run_env.update(env or {})
    for name in (*STUB_NAMES, "python3"):
        got = subprocess.run(
            ["bash", "-c", f"command -v {name}"], env=run_env, capture_output=True, text=True, check=False
        ).stdout.strip()
        if got != str(stubs / name) or not os.access(got, os.X_OK):
            raise RuntimeError(f"{name} resolves to {got!r}, not to its stand-in; the script was not run")
    proc = subprocess.run(
        ["bash", str(script), *args], cwd=str(work), env=run_env, capture_output=True, text=True, check=False
    )
    calls = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    def clean(s: str) -> str:
        s = s.replace(str(nvme), "/mnt/nvme").replace(str(shm), "/dev/shm").replace(str(work), "<repo>")
        return s.replace(str(tmp), "<tmp>")

    for c in calls:
        c["argv"] = [clean(a) for a in c["argv"]]
        c["env"] = {k: clean(v) for k, v in c["env"].items()}
    harness = [c for c in calls if c["name"] == "sudo" and "benchmarks.messy_real_world_stress" in c["argv"]]
    return {
        "rc": proc.returncode,
        "stdout": clean(proc.stdout),
        "stderr": clean(proc.stderr),
        "calls": calls,
        "servers": [c for c in calls if c["name"] == "vllm"],
        # The harness's runs, and the checks (--dry-run) it makes before a server starts.
        "harness": [c for c in harness if "--dry-run" not in c["argv"]],
        "checks": [c for c in harness if "--dry-run" in c["argv"]],
        # Every file the script left in its working folder, as a relative path.
        "files": sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file() and p != script),
    }


def parse_dry(stdout: str) -> dict[str, dict[str, Any]]:
    """The `DRY <label> <kind>: ...` lines of the script's dry run, by label."""
    import shlex

    out: dict[str, dict[str, Any]] = {}
    for line in stdout.splitlines():
        if not line.startswith("DRY "):
            continue
        _, label, rest = line.split(" ", 2)
        kind, _, value = rest.partition(":")
        value = value.strip()
        entry = out.setdefault(label, {"server_env": {}})
        if kind == "server-argv":
            entry["server_argv"] = shlex.split(value)
        elif kind == "harness-argv":
            entry["harness_argv"] = shlex.split(value)
        elif kind == "server-env":
            k, _, v = value.partition("=")
            entry["server_env"][k] = v
        else:
            entry[kind] = value
    return out


def server_signature(argv: list[str], env: dict[str, str]) -> dict[str, Any]:
    """A server start as named parts, so that two starts can be compared part by part."""
    rest = list(argv)
    sig: dict[str, Any] = {}

    def take(flag: str) -> str | None:
        if flag not in rest:
            return None
        i = rest.index(flag)
        value = rest[i + 1]
        del rest[i:i + 2]
        return value

    sig["server.scheduling_policy"] = take("--scheduling-policy")
    kv = take("--kv-transfer-config")
    sig["server.has_connector"] = kv is not None
    extra = json.loads(kv)["kv_connector_extra_config"] if kv else {}
    sig["server.eviction_policy"] = extra.pop("eviction_policy", None)
    sig["server.module_path"] = extra.pop("cache_policy_module_path", None)
    sig["server.connector_rest"] = json.dumps(extra, sort_keys=True) if kv else None
    sig["server.enforce_eager"] = "--enforce-eager" in rest
    if "--enforce-eager" in rest:
        rest.remove("--enforce-eager")
    sig["server.argv_rest"] = rest
    for k, v in env.items():
        if k not in ("_", "SHLVL", "PWD", "OLDPWD", "HF_STUB_LOG"):
            sig[f"env.{k}"] = v
    return sig


def harness_signature(argv: list[str]) -> dict[str, Any]:
    """A harness command line as named parts."""
    module = "benchmarks.messy_real_world_stress"
    pre, args = argv[: argv.index(module)], argv[argv.index(module) + 1:]
    sig: dict[str, Any] = {"harness.prefix": [a for a in pre if not a.startswith("COPACK_ACCESS_LOG=")]}
    sig["harness.access_log"] = next((a for a in pre if a.startswith("COPACK_ACCESS_LOG=")), None)
    extras: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("--io-gate", "--no-io-gate", "--priority", "--dry-run"):
            key = "harness.gate" if "gate" in a else f"harness.{a[2:]}"
            sig[key] = a
            i += 1
        elif a == "--cell-extra":
            extras.append(args[i + 1])
            i += 2
        else:
            sig[f"harness.{a[2:]}"] = args[i + 1]
            i += 2
    sig["harness.cell_extra"] = sorted(extras)
    return sig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ns = ap.parse_args()
    print(json.dumps(fleet_digest(ns.n, ns.seed)))
