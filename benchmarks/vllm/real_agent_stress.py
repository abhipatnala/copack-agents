"""True Single-Box Co-Located Real-World Coding Agent Stress Test (v2.2 vs v2.4).

Runs REAL multi-turn coding agents (real cloned OSS repos: click, flask,
requests, httpx; live AST/symbol/search indexes; real patches; real `pytest`
and `git status` tool calls; SHA-256 state verification) CO-LOCATED ON THE
EXACT SAME GPU MACHINE as LIVE `vLLM 0.35.0` sharing ONE tight host RAM budget
and ONE NVMe SSD!

Scheduler modes inside the strict zero-swap cgroup v2 (`memory.max`):
  - `unscheduled`: All N real coding-agent sandboxes stay live inside the cgroup
                   alongside vLLM (LRU + FCFS). OOMs as soon as live RSS > cap.
  - `coloc_v22`:   Full-state NVMe freeze/thaw + soft admission timeout +
                   JSON phase map + per-agent cache_salt + auto_belady + aged pri.
  - `coloc_v24`:   Oracle-free, cap-free true concurrent density scheduler:
                     1. HARD RAM admission invariant (never overflows memory.max -> 0 OOM)
                     2. Incremental delta checkpoints (SAVE_DELTA/LOAD_DELTA, ~10x smaller writes)
                     3. Split-phase memory leases (per-agent observed VmRSS + transient pytest
                        burst lease + Linux cgroup v2 PSI dynamic cap)
                     4. Shared-memory NVMeIOGate yielding background sandbox freezes
                        immediately to live vLLM TTFT KV reloads
                     5. Lock-free PhaseMapSHM + authoritative SANDBOX DESTROY -> PHASE_CLOSED
                     6. Starvation-free Virtual Finish Time (VFT) priority + strict per-agent salt
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import errno
import heapq
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copack_agents.active_set import (
    AdmissionTimeoutError,
    SplitPhaseMemoryBudget,
)
from copack_agents.budget_shm import BudgetSHM
from copack_agents.cgroup import CgroupV2Controller
from copack_agents.config import ensure_private_dir
from copack_agents.io_gate import NVMeIOGate
from copack_agents.nvme_kv_gc import NVMeKVGarbageCollector
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.priority_proxy import CacheSaltRegistry, PrioritySchedulerHelper
from copack_agents.rebalancer import (
    ElasticMemoryOrchestrator,
    SandboxPressure,
    scrape_vllm_metrics,
)
from copack_agents.vllm_phase_policy import (
    PHASE_ACTING,
    PHASE_CLOSED,
    PHASE_IDLE,
    PHASE_THINKING,
)

from benchmarks.firecracker.agent_swap import AgentSwap
from benchmarks.firecracker.density_stress import detect_block_device, get_block_rw_bytes, percentile
from benchmarks.vllm.real_agent_provenance import (
    COMMON_COLUMNS,
    FLAG_VARS,
    append_row,
    check_diff,
    check_experiment_id,
    check_header,
    env_flag,
    git_diff,
    leak_patterns,
    provenance,
    raw_dir_for,
    sanitize_error,
    save_fc_config_copy,
    save_patch,
    save_refused_row,
    utc_now,
    vllm_server_version,
)
from benchmarks.vllm.vllm_bench import stream_vllm_completion

HARNESS_NAME = "real_agent"
EVICT_LABELS = ("lru", "arc", "auto_belady", "high_queue", "low_queue", "eta_s", "none")
# The metric columns of a row, in order. They are the columns of df43d56.
METRIC_COLUMNS = (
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
RATIO_COLUMNS = ("ttft_degradation_x", "tool_degradation_x")
# What ended the run of a cell. One closed list for every harness; these are
# the values that this ramp can produce.
END_CAUSE_COLUMN = "end_cause"
END_CAUSES = (
    "target_reached",
    "oom_kill",
    "admission_timeout",
    "rpc_timeout",
    "step_timeout",
    "ttft_limit",
    "harness_error",
)
EXIT_HARNESS_ERROR = 4  # a cell ended with end_cause=harness_error
EXIT_ROW_REFUSED = 3  # a row or a patch could not go into the results folder


class RunInterrupted(BaseException):
    """SIGTERM or SIGHUP reached the harness. Raised in the main thread so that `finally` runs."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"signal {signum}")
        self.signum = signum


def error_end_cause(exc: BaseException) -> str:
    """The end cause that an agent's error stands for."""
    if isinstance(exc, AdmissionTimeoutError):
        return "admission_timeout"
    if isinstance(exc, TimeoutError):  # socket.timeout is the same class
        return "rpc_timeout"
    return "harness_error"


def _read_proc_stat_cpu() -> tuple[int, int]:
    """Return (idle_jiffies, total_jiffies) from /proc/stat."""
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        parts = [int(x) for x in line.split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        return idle, sum(parts)
    except Exception:
        return 0, 0


class GpuTelemetrySampler:
    """Samples live NVIDIA GPU compute/VRAM/power/temp via nvidia-smi every 0.5s."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.gpu_utils: list[float] = []
        self.mem_utils: list[float] = []
        self.vram_used_mb: list[float] = []
        self.vram_total_mb: float = 0.0
        self.power_w: list[float] = []
        self.temps_c: list[float] = []
        self._cpu0: tuple[int, int] = (0, 0)
        self._cpu1: tuple[int, int] = (0, 0)
        self.latest_gpu_util: float = 0.0

    def start(self) -> None:
        self._stop.clear()
        self._cpu0 = _read_proc_stat_cpu()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=3.0)
                first = out.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 6:
                    def _sf(v: str) -> float | None:
                        try:
                            return float(v)
                        except ValueError:
                            return None

                    gu = _sf(parts[0])
                    if gu is not None:
                        self.latest_gpu_util = gu
                        self.gpu_utils.append(gu)
                    mu = _sf(parts[1])
                    if mu is not None:
                        self.mem_utils.append(mu)
                    vu = _sf(parts[2])
                    if vu is not None:
                        self.vram_used_mb.append(vu)
                    vt = _sf(parts[3])
                    if vt is not None:
                        self.vram_total_mb = vt
                    pw = _sf(parts[4])
                    if pw is not None:
                        self.power_w.append(pw)
                    tp = _sf(parts[5])
                    if tp is not None:
                        self.temps_c.append(tp)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def recent_gpu_util_avg(self, window: int = 6) -> float:
        if not self.gpu_utils:
            return 0.0
        tail = self.gpu_utils[-window:]
        return sum(tail) / len(tail)

    def stop_and_summarize(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._cpu1 = _read_proc_stat_cpu()
        d_idle = max(0, self._cpu1[0] - self._cpu0[0])
        d_tot = max(1, self._cpu1[1] - self._cpu0[1])
        cpu_util = round(100.0 * (1.0 - d_idle / d_tot), 1)
        return {
            "gpu_util_avg_pct": round(sum(self.gpu_utils) / len(self.gpu_utils), 1) if self.gpu_utils else 0.0,
            "gpu_util_p95_pct": round(percentile(self.gpu_utils, 95), 1) if self.gpu_utils else 0.0,
            "gpu_mem_bw_avg_pct": round(sum(self.mem_utils) / len(self.mem_utils), 1) if self.mem_utils else 0.0,
            "gpu_vram_peak_mb": round(max(self.vram_used_mb), 1) if self.vram_used_mb else 0.0,
            "gpu_vram_total_mb": round(self.vram_total_mb, 1),
            "gpu_power_avg_w": round(sum(self.power_w) / len(self.power_w), 1) if self.power_w else 0.0,
            "gpu_temp_max_c": round(max(self.temps_c), 1) if self.temps_c else 0.0,
            "host_cpu_avg_pct": cpu_util,
        }


def unix_json_rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(str(sock_path))
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            b = s.recv(65536)
            if not b:
                break
            nl = b.find(b"\n")
            if nl >= 0:
                chunks.append(b[:nl])
                break
            chunks.append(b)
        return json.loads(b"".join(chunks).decode("utf-8"))
    finally:
        s.close()


def wait_unix_ready(sock_path: Path, proc: subprocess.Popen[bytes], timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Sandbox daemon pid={proc.pid} exited early ({proc.returncode})")
        if sock_path.exists():
            try:
                res = unix_json_rpc(sock_path, {"op": "PING"}, timeout_s=3.0)
                if res.get("pong"):
                    return
            except OSError:
                pass
        time.sleep(0.01)
    raise TimeoutError(f"Sandbox daemon at {sock_path} timed out waiting for PING")


@dataclass
class CodingSandboxSlot:
    agent_id: str
    repo_name: str
    repo_src: Path
    workspace_dir: Path
    sock_path: Path
    snap_path: Path
    golden_base_path: Path
    state: str = "COLD"  # COLD | HOT | FROZEN
    busy: bool = False
    proc: subprocess.Popen[bytes] | None = None
    last_active_ts: float = 0.0
    target_rss_mb: float = 140.0
    observed_rss_bytes: int = 0
    phase: str = PHASE_IDLE
    has_run_turn: bool = False


SANDBOX_RUNTIMES = ("process", "firecracker", "mock")
VM_RUNTIMES = ("firecracker", "mock")
PARENT_CGROUP_ENV = "COPACK_PARENT_CGROUP"
# Result columns of the parent cgroup. The names are the same in every run, and
# the values are empty when COPACK_PARENT_CGROUP is unset.
PARENT_CGROUP_COLUMNS = (
    "parent_cg_ram_max_mb",
    "parent_cg_ram_cur_mb",
    "parent_cg_ram_peak_mb",
    "parent_cg_swap_peak_mb",
    "parent_cg_anon_mb",
    "parent_cg_file_mb",
    "parent_cg_shmem_mb",
    "parent_cg_kernel_mb",
    "parent_cg_mem_psi_some_ms",
    "parent_cg_mem_psi_full_ms",
    "parent_cg_cpu_psi_some_ms",
    "parent_cg_io_psi_some_ms",
    "parent_cg_oom_kills",
)
# Extra result columns of a VM runtime. The process runtime writes the same names, empty.
# The columns of the agent-aware swap class (aswap_*). The class owns the names.
# They are empty in every mode that does not use the class.
ASWAP_COLUMNS = tuple(AgentSwap(".").columns())
RUNTIME_COLUMNS = (
    "freeze_failures", "freeze_rollbacks",
    # The coordinator's counters for the cases that its admission reserve cannot
    # hold back. Read them next to sb_ram_peak_mb and oom_kills.
    "admission_escapes", "margin_overruns",
    # The sandbox mode of the VM runtime, and what its admission did.
    "sandbox_mode", "admission_gated", "admit_waits", "admission_reserve", "reserve_waits",
    *ASWAP_COLUMNS,
    # The tuned swap mode: the setting's name, the cell's own flag (1 when it wrote the
    # setting and read it back, 0 for a cell that wrote nothing), and memory.high of the
    # sandbox cgroup as the cell read it after its set-up. Empty in other modes.
    "tuned_setting", "tuned_applied", "tuned_memory_high",
    # The idle signals that a harness gave the coordinator, by kind, and what the
    # agent-aware swap modes paid for them outside a wake.
    "idle_llm_signals", "idle_pause_signals", "idle_end_signals", "idle_signal_errors", "turn_end_wait_ms",
)
# The longest wait of one wake for admission, in every mode. In coloc_v23 and coloc_v24 a
# wake that is not admitted by then fails with an admission timeout: it never goes in
# above the cap. The two older modes keep what they did at the limit.
WAKE_LIMIT_S = 240.0
BLOCK_ENV = "COPACK_BLOCK"
UNIX_SOCKET_PATH_MAX = 107  # bytes; Linux keeps one more for the final NUL


def check_socket_path_len(paths: list[Path]) -> None:
    """Raise ValueError if a UNIX socket path of the run is longer than the kernel allows.

    Without this check a long work folder shows late, as a sandbox that never
    answers or as `AF_UNIX path too long`.
    """
    longest = max(paths, key=lambda p: len(os.fsencode(str(p))))
    n = len(os.fsencode(str(longest)))
    if n > UNIX_SOCKET_PATH_MAX:
        raise ValueError(
            f"the work folder's path is too long for the sandbox sockets: the longest socket "
            f"path has {n} bytes, and a UNIX socket path holds at most {UNIX_SOCKET_PATH_MAX}. "
            f"Use a --work-dir that is {n - UNIX_SOCKET_PATH_MAX} or more bytes shorter."
        )


def wait_cgroup_empty(cgroup_dir: Path, timeout_s: float = 3.0) -> bool:
    """Wait until the kernel says that no process is left in the cgroup.

    `cgroup.kill` returns before the processes are gone, and a cgroup that
    still holds one cannot be removed. Returns False if it is still populated
    at the deadline, and True if the file cannot be read (nothing to wait for).
    """
    events = Path(cgroup_dir) / "cgroup.events"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            text = events.read_text(encoding="utf-8")
        except OSError:
            return True
        if "populated 0" in text:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
_CGROUP_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")


def parent_cgroup_name() -> str:
    """The parent cgroup that COPACK_PARENT_CGROUP names, or "" for none."""
    name = os.environ.get(PARENT_CGROUP_ENV, "").strip().strip("/")
    if not name:
        return ""
    if not _CGROUP_NAME_RE.match(name) or ".." in name.split("/"):
        raise ValueError(
            f"{PARENT_CGROUP_ENV} must be a cgroup path such as copack_lane0, got {name!r}"
        )
    return name


def prepare_parent_cgroup(name: str) -> CgroupV2Controller:
    """Make the parent cgroup ready for a memory-limited child, and return a reader for it.

    The parent is the operator's: this code creates it if it is missing, turns
    on the memory controller for its children, and reads its numbers. It sets
    no limit on the parent and never removes it.
    """
    parent = CgroupV2Controller(name=name, memory_max_bytes=0)
    level = parent.root
    for part in ["", *name.split("/")]:
        level = level / part if part else level
        ctl = level / "cgroup.subtree_control"
        try:
            level.mkdir(parents=True, exist_ok=True)
            if ctl.exists() and "memory" in ctl.read_text(encoding="utf-8").split():
                continue
            ctl.write_text("+memory\n", encoding="utf-8")
        except OSError as exc:
            hint = (
                " A parent cgroup must hold no process itself: put the LLM server in a child of it."
                if exc.errno == errno.EBUSY
                else ""
            )
            raise RuntimeError(
                f"{PARENT_CGROUP_ENV}: cannot turn on the memory controller for the children of "
                f"cgroup {'/'.join(level.relative_to(parent.root).parts) or '(root)'}: {exc.strerror}."
                + hint
            ) from None
        try:
            ctl.write_text("+pids\n", encoding="utf-8")
        except OSError:
            pass
    return parent


def _parent_psi_totals(cg: CgroupV2Controller) -> dict[str, int]:
    """Pressure totals of a cgroup in microseconds: mem_some, mem_full, cpu_some, io_some."""
    totals: dict[str, int] = {}
    if cg.mock:
        return totals
    for res in ("memory", "cpu", "io"):
        try:
            lines = (cg.path / f"{res}.pressure").read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            for tok in parts[1:]:
                if tok.startswith("total=") and tok[6:].isdigit():
                    totals[f"{res[:3]}_{parts[0]}"] = int(tok[6:])
    return totals


class CoLocatedSandboxCoordinator:
    """Manages real coding-agent sandboxes inside a strict zero-swap cgroup v2.

    `sandbox_runtime` says what a sandbox is:
      - "process":     one OS process per sandbox (the daemon of this package).
      - "firecracker": one microVM per sandbox, through FCCoordinator. Needs KVM.
      - "mock":        FCCoordinator(mock_runtime=True), for a host without KVM.
    The harness calls the same names with every runtime. For the last two the
    work is done by benchmarks/fc_sandbox_runtime.py.
    """

    def __init__(
        self,
        mode: str,  # "unscheduled" | "coloc_v22" | "coloc_v23"
        cgroup_name: str,
        sandbox_ram_mb: int,
        work_dir: Path,
        daemon_script: Path,
        python_bin: str,
        pytest_bin: str,
        io_gate_path: str = "",
        high_wm_frac: float = 0.65,
        admit_cap_frac: float = 0.82,
        use_smart_admit_order: bool | None = None,
        sandbox_runtime: str = "process",
    ) -> None:
        if sandbox_runtime not in SANDBOX_RUNTIMES:
            raise ValueError(
                f"sandbox_runtime must be one of {SANDBOX_RUNTIMES}, got {sandbox_runtime!r}"
            )
        if sandbox_runtime == "firecracker":
            # Fail before anything is created, and never fall back to another runtime.
            from benchmarks.firecracker.fc_sandbox_runtime import require_kvm

            require_kvm()
        if sandbox_runtime in VM_RUNTIMES and use_smart_admit_order is not None:
            # A row must not name an admit order that did not apply.
            raise ValueError(
                f"sandbox_runtime={sandbox_runtime!r} cannot apply an admit order: the VM manager "
                "admits in no set order. Leave use_smart_admit_order unset, and write "
                "admit_order=none in the row."
            )
        self.sandbox_runtime = sandbox_runtime
        self.sandbox_ram_mb = int(sandbox_ram_mb)
        self.mode = mode
        self.is_v23 = mode in ("coloc_v23", "coloc_v24", "delta_lru_fcfs")
        self.is_v24 = mode in ("coloc_v24", "delta_lru_fcfs")
        self.use_smart_admit_order = (
            mode in ("coloc_v23", "coloc_v24")
            if use_smart_admit_order is None
            else bool(use_smart_admit_order)
        )
        self.work_dir = ensure_private_dir(work_dir, 0o700)
        self.snaps_dir = ensure_private_dir(self.work_dir / "snaps", 0o700)
        self.socks_dir = ensure_private_dir(self.work_dir / "socks", 0o700)
        self.ws_dir = ensure_private_dir(self.work_dir / "workspaces", 0o700)
        self.daemon_script = daemon_script
        self.python_bin = python_bin
        self.pytest_bin = pytest_bin
        self.io_gate_path = io_gate_path
        self.high_wm_frac = 0.72 if self.is_v23 else high_wm_frac
        self.admit_cap_frac = admit_cap_frac

        memory_max_bytes = sandbox_ram_mb * 1024 * 1024

        # One parent cgroup for the co-located set (COPACK_PARENT_CGROUP). The
        # sandbox cgroup becomes its child, and the run script puts the LLM
        # server in another child, so one place counts the memory of both.
        # Unset means no parent: the sandbox cgroup sits under the root.
        self.parent_cgroup: CgroupV2Controller | None = None
        self._parent_psi0: dict[str, int] = {}
        parent_name = parent_cgroup_name()
        if parent_name:
            cgroup_name = f"{parent_name}/{cgroup_name}"
            if sandbox_runtime != "mock":
                self.parent_cgroup = prepare_parent_cgroup(parent_name)
                self._parent_psi0 = _parent_psi_totals(self.parent_cgroup)

        if sandbox_runtime == "process":
            self.cgroup = CgroupV2Controller(
                name=cgroup_name,
                memory_max_bytes=memory_max_bytes,
                swap_max_bytes=0,  # Strict zero-swap!
            )
            self.cgroup.setup()

        self.split_budget = SplitPhaseMemoryBudget(
            memory_max_bytes=memory_max_bytes,
            base_admit_frac=0.84,
            max_admit_frac=0.90,
            min_admit_frac=0.78,
            base_rss_ewma_bytes=145.0 * 1024 * 1024,
            tool_burst_bytes=80 * 1024 * 1024,
        )

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._slots: dict[str, CodingSandboxSlot] = {}
        self._inflight_bytes = 0
        self._tool_burst_reserved_bytes = 0
        self._waiting_admitters = 0
        self._admit_queue: list[tuple[int, float, int, str]] = []
        self._admit_seq = 0
        self._stop = threading.Event()
        self._reaper: threading.Thread | None = None
        self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

        self._freezes = 0
        self._restores = 0
        self._peak_live = 0
        self._freeze_mb_samples: list[float] = []
        self.wake_ms_samples: list[float] = []
        self.io_yields_from_daemon = 0
        self.prefetch_hits = 0

        # The microVM runtimes: FCCoordinator owns the cgroup and the VM life cycle.
        self._fc: Any = None
        if sandbox_runtime != "process":
            from benchmarks.firecracker.fc_sandbox_runtime import FCSandboxRuntime

            self._fc = FCSandboxRuntime(
                self, sandbox_runtime, cgroup_name, sandbox_ram_mb, io_gate_path
            )
            self.cgroup = self._fc.cgroup
            if parent_name and sandbox_runtime == "mock":
                # The mock has no cgroup files. Its parent holds the sandboxes
                # and nothing else, so the parent's numbers are the sandboxes'.
                self.parent_cgroup = self.cgroup

    # What the result row says about the sandbox side of the cell.

    @property
    def fc_version(self) -> str:
        """The Firecracker version number, or "" when no microVM runs."""
        return self._fc.fc_version if self._fc is not None else ""

    @property
    def fc_config_sha(self) -> str:
        """First 16 hex of the SHA-256 of the COPACK_FC_CONFIG overlay, or ""."""
        return self._fc.overlay_sha if self._fc is not None else ""

    @property
    def fc_config_text(self) -> str:
        return self._fc.overlay_text if self._fc is not None else ""

    def cell_extra(self) -> dict[str, Any]:
        """The sandbox factors of the cell, for the cell_extra column of a result row."""
        swap_mb = self._fc.cfg.swap_max_mb if self._fc is not None else 0
        extra: dict[str, Any] = {
            "sandbox_ram_mb": self.sandbox_ram_mb,
            "swap_gb": f"{swap_mb / 1024.0:g}",
            # 0 or 1, never the cgroup's name: a row holds no path.
            "parent_cgroup": int(self.parent_cgroup is not None),
        }
        if self._fc is not None:
            extra.update(self._fc.cell_extra())
        return extra

    def save_fc_config_copy(self, out_dir: str | Path) -> str:
        """Save the FC config overlay beside the results. Returns the file name, or ""."""
        return save_fc_config_copy(out_dir, self.fc_config_sha, self.fc_config_text)

    def parent_cgroup_columns(self) -> dict[str, Any]:
        """Result columns of the parent cgroup. All names start with parent_cg_.

        The names are PARENT_CGROUP_COLUMNS in every run, so that a caller
        knows the header before the run. The values are empty when
        COPACK_PARENT_CGROUP is unset. The pressure columns count from the
        moment this coordinator was made. The peak is the kernel's
        memory.peak, so it covers the life of the parent cgroup: the run
        script makes a new parent for each fleet size.

        As runtime_columns(), this also answers on the class with a stand-in
        for `self` whose every attribute is None: it reads `self.parent_cgroup`
        first and nothing else when that is None.
        """
        cg = self.parent_cgroup
        if cg is None:
            return dict.fromkeys(PARENT_CGROUP_COLUMNS, "")
        snap = cg.snapshot()
        psi1 = _parent_psi_totals(cg)
        mib = 1024.0 * 1024.0

        def psi_ms(key: str) -> float:
            return round(max(0, psi1.get(key, 0) - self._parent_psi0.get(key, 0)) / 1000.0, 1)

        ram_max = -1
        if not cg.mock:
            try:
                txt = (cg.path / "memory.max").read_text(encoding="utf-8").strip()
                ram_max = int(txt) if txt != "max" else -1
            except (OSError, ValueError):
                pass
        return {
            "parent_cg_ram_max_mb": round(ram_max / mib, 1) if ram_max >= 0 else -1,
            "parent_cg_ram_cur_mb": round(snap.memory_current_mb, 1),
            "parent_cg_ram_peak_mb": round(snap.memory_peak_mb, 1),
            "parent_cg_swap_peak_mb": round(snap.swap_peak_mb, 1),
            "parent_cg_anon_mb": round(snap.anon_bytes / mib, 1),
            "parent_cg_file_mb": round(snap.file_bytes / mib, 1),
            "parent_cg_shmem_mb": round(snap.shmem_mb, 1),
            "parent_cg_kernel_mb": round(snap.kernel_mb, 1),
            "parent_cg_mem_psi_some_ms": psi_ms("mem_some"),
            "parent_cg_mem_psi_full_ms": psi_ms("mem_full"),
            "parent_cg_cpu_psi_some_ms": psi_ms("cpu_some"),
            "parent_cg_io_psi_some_ms": psi_ms("io_some"),
            "parent_cg_oom_kills": snap.oom_kill_events,
        }

    def runtime_columns(self) -> dict[str, Any]:
        """Result columns of the sandbox runtime. The names are RUNTIME_COLUMNS in every run.

        With a VM runtime: the count of failed freezes and the count of freeze
        rollbacks. The process runtime has no such counters, so its values are
        empty.

        A harness builds its header before a coordinator exists. It then calls
        this on the class with a stand-in for `self` whose every attribute is
        None, and gets the same names with empty values. So this method reads
        `self._fc` first and nothing else when that is None.
        """
        if self._fc is None:
            return dict.fromkeys(RUNTIME_COLUMNS, "")
        return self._fc.runtime_columns()

    # Counters that the harness reads after a run. With a microVM runtime they
    # come from FCCoordinator's statistics.
    @property
    def freezes(self) -> int:
        return self._fc.freezes if self._fc is not None else self._freezes

    @freezes.setter
    def freezes(self, value: int) -> None:
        self._freezes = value

    @property
    def restores(self) -> int:
        return self._fc.restores if self._fc is not None else self._restores

    @restores.setter
    def restores(self, value: int) -> None:
        self._restores = value

    @property
    def peak_live(self) -> int:
        return self._fc.peak_live if self._fc is not None else self._peak_live

    @peak_live.setter
    def peak_live(self, value: int) -> None:
        self._peak_live = value

    @property
    def freeze_mb_samples(self) -> list[float]:
        return self._fc.freeze_mb_samples if self._fc is not None else self._freeze_mb_samples

    def start(self) -> None:
        if self._fc is not None:
            self._fc.start()
            return
        if self.mode in ("coloc_v22", "coloc_v23", "coloc_v24", "delta_lru_fcfs"):
            self._stop.clear()
            self._reaper = threading.Thread(target=self._reaper_loop, daemon=True)
            self._reaper.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._reaper is not None:
            self._reaper.join(timeout=5.0)
        self._prefetch_pool.shutdown(wait=False, cancel_futures=True)
        if self._fc is not None:
            self._fc.stop()
            return
        self.cgroup.kill_all()
        with self._lock:
            for slot in self._slots.values():
                if slot.proc is not None:
                    try:
                        slot.proc.kill()
                        slot.proc.wait(timeout=5.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    slot.proc = None
        if self.parent_cgroup is not None:
            # A child that stays keeps its parent, and the parent's peak, alive.
            wait_cgroup_empty(self.cgroup.path)
        try:
            self.cgroup.path.rmdir()
        except OSError:
            pass

    def register(
        self,
        agent_id: str,
        repo_src: Path,
        target_rss_mb: float = 140.0,
    ) -> CodingSandboxSlot:
        if self._fc is not None:
            return self._fc.register(agent_id, repo_src, target_rss_mb)
        check_socket_path_len([self.socks_dir / f"{agent_id}.sock"])
        ws = self.ws_dir / agent_id
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)
        shutil.copytree(repo_src, ws, symlinks=True)
        slot = CodingSandboxSlot(
            agent_id=agent_id,
            repo_name=repo_src.name,
            repo_src=repo_src,
            workspace_dir=ws,
            sock_path=self.socks_dir / f"{agent_id}.sock",
            snap_path=self.snaps_dir / f"{agent_id}.snap.bin",
            golden_base_path=self.snaps_dir / f"golden_{repo_src.name}.bin",
            target_rss_mb=target_rss_mb,
            last_active_ts=time.monotonic(),
        )
        with self._lock:
            self._slots[agent_id] = slot
        return slot

    def live_count(self) -> int:
        if self._fc is not None:
            return self._fc.live_count()
        with self._lock:
            return sum(1 for s in self._slots.values() if s.state == "HOT")

    def _effective_admit_cap(self) -> int:
        if self.is_v23:
            return self.split_budget.admit_cap_bytes()
        return int(self.cgroup.memory_max_bytes * self.admit_cap_frac)

    def acquire_tool_burst_lease(self) -> None:
        """v2.3 split-phase reservation: reserve transient pytest RAM ONLY while pytest runs!"""
        if self._fc is not None:
            self._fc.acquire_tool_burst_lease()
            return
        if not self.is_v23:
            return
        burst = self.split_budget.tool_burst_bytes
        with self._cond:
            self._waiting_admitters += 1
            try:
                while (
                    self.cgroup.read_effective_memory_bytes()
                    + self._inflight_bytes
                    + self._tool_burst_reserved_bytes
                    + burst
                    > self._effective_admit_cap()
                    and self.live_count() > 1
                ):
                    self._cond.notify_all()
                    self._cond.wait(timeout=0.025)
                self._tool_burst_reserved_bytes += burst
            finally:
                self._waiting_admitters -= 1

    def release_tool_burst_lease(self) -> None:
        if self._fc is not None:
            self._fc.release_tool_burst_lease()
            return
        if not self.is_v23:
            return
        burst = self.split_budget.tool_burst_bytes
        with self._cond:
            self._tool_burst_reserved_bytes = max(0, self._tool_burst_reserved_bytes - burst)
            self._cond.notify_all()

    def acquire_hot(
        self,
        agent_id: str,
        timeout_s: float | None = 240.0,
    ) -> tuple[CodingSandboxSlot, float]:
        if self._fc is not None:
            return self._fc.acquire_hot(agent_id, timeout_s)
        t0 = time.monotonic()
        # HARD ADMISSION (v2.3/v2.4): default work-conserving wait (timeout_s=None) NEVER overflows RAM!
        deadline = (t0 + timeout_s) if timeout_s is not None else None
        with self._cond:
            slot = self._slots[agent_id]
            while slot.busy:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise AdmissionTimeoutError(f"{agent_id} stayed BUSY")
                    self._cond.wait(timeout=min(0.02, rem))
                else:
                    self._cond.wait(timeout=0.02)
            slot.busy = True
            slot.phase = PHASE_ACTING
            slot.last_active_ts = time.monotonic()
            state = slot.state
            obs_rss = slot.observed_rss_bytes
            warm_flag = slot.has_run_turn

        if state == "HOT":
            return slot, (time.monotonic() - t0) * 1000.0

        # Memory admission control (100% oracle-free in v2.3/v2.4: uses real observed VmRSS or live EWMA!)
        if self.is_v23:
            reserve = self.split_budget.base_reserve_bytes(obs_rss)
        else:
            reserve = int((slot.target_rss_mb + 95.0) * 1024 * 1024)

        if self.mode in ("coloc_v22", "coloc_v23", "coloc_v24", "delta_lru_fcfs"):
            with self._cond:
                self._waiting_admitters += 1
                self._admit_seq += 1
                # Pure FIFO in delta_lru_fcfs control; observable warm-session continuity in v2.3/v2.4
                prio_num = (0 if warm_flag else 1) if self.use_smart_admit_order else 0
                my_ticket = (prio_num, t0, self._admit_seq, agent_id)
                if self.is_v23:
                    heapq.heappush(self._admit_queue, my_ticket)
                try:
                    while True:
                        cap_bytes = self._effective_admit_cap()
                        cur = self.cgroup.read_effective_memory_bytes()
                        mem_ok = (
                            cur + self._inflight_bytes + self._tool_burst_reserved_bytes + reserve
                            <= cap_bytes
                        ) or (self.live_count() == 0 and self._inflight_bytes == 0)
                        turn_ok = (not self.is_v23) or (
                            not self._admit_queue or self._admit_queue[0][3] == agent_id
                        )
                        if mem_ok and turn_ok:
                            if self.is_v23 and self._admit_queue:
                                heapq.heappop(self._admit_queue)
                            self._inflight_bytes += reserve
                            break

                        self._cond.notify_all()
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                if self.is_v23:
                                    # v2.3 HARD ADMISSION INVARIANT: NEVER break out into OOM spawn!
                                    self._admit_queue = [t for t in self._admit_queue if t[3] != agent_id]
                                    heapq.heapify(self._admit_queue)
                                    slot.busy = False
                                    self._cond.notify_all()
                                    raise AdmissionTimeoutError(
                                        f"Hard admission refused overflow for {agent_id}"
                                    )
                                # Legacy v2.2 behavior (preserved for exact A/B comparison!)
                                self._inflight_bytes += reserve
                                break
                            self._cond.wait(timeout=min(0.025, rem))
                        else:
                            self._cond.wait(timeout=0.025)
                finally:
                    self._waiting_admitters -= 1

        try:
            slot.sock_path.unlink(missing_ok=True)
            cmd = [self.python_bin, str(self.daemon_script), str(slot.sock_path), self.pytest_bin]
            if self.is_v23 and self.io_gate_path:
                cmd.append(self.io_gate_path)
            repo_root = str(Path(__file__).resolve().parents[2])
            if repo_root not in os.environ.get("PYTHONPATH", ""):
                os.environ["PYTHONPATH"] = f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")
            proc = self.cgroup.spawn_in_cgroup(cmd)
            slot.proc = proc
            wait_unix_ready(slot.sock_path, proc, timeout_s=45.0)
            if state == "FROZEN" and slot.snap_path.exists():
                if self.is_v23:
                    ld = unix_json_rpc(
                        slot.sock_path,
                        {
                            "op": "LOAD_DELTA",
                            "snap_path": str(slot.snap_path),
                            "golden_base_path": str(slot.golden_base_path),
                        },
                        timeout_s=60.0,
                    )
                else:
                    ld = unix_json_rpc(
                        slot.sock_path,
                        {"op": "LOAD_STATE", "snap_path": str(slot.snap_path)},
                        timeout_s=60.0,
                    )
                if not ld.get("ok"):
                    raise RuntimeError(f"Sandbox restore failed: {ld}")
                if self.is_v23 and ld.get("rss_mb"):
                    rss_b = int(float(ld["rss_mb"]) * 1024 * 1024)
                    self.split_budget.observe_daemon_rss(rss_b)
                    with self._lock:
                        slot.observed_rss_bytes = rss_b
            else:
                init_req: dict[str, Any] = {
                    "op": "INIT",
                    "agent_id": agent_id,
                    "repo_dir": str(slot.workspace_dir),
                    "target_rss_mb": slot.target_rss_mb,
                }
                if self.is_v23:
                    init_req["golden_base_path"] = str(slot.golden_base_path)
                init_res = unix_json_rpc(slot.sock_path, init_req, timeout_s=60.0)
                if not init_res.get("ok"):
                    raise RuntimeError(f"Sandbox INIT failed: {init_res}")
                if self.is_v23 and init_res.get("rss_mb"):
                    rss_b = int(float(init_res["rss_mb"]) * 1024 * 1024)
                    self.split_budget.observe_daemon_rss(rss_b)
                    with self._lock:
                        slot.observed_rss_bytes = rss_b

            wake_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                slot.state = "HOT"
                slot.has_run_turn = True
                if state == "FROZEN":
                    self.restores += 1
                    self.wake_ms_samples.append(wake_ms)
                    if len(self.wake_ms_samples) > 512:
                        del self.wake_ms_samples[: len(self.wake_ms_samples) - 512]
                live = self.live_count()
                if live > self.peak_live:
                    self.peak_live = live
            return slot, wake_ms
        except Exception:
            with self._cond:
                slot.busy = False
                self._cond.notify_all()
            raise
        finally:
            if self.mode in ("coloc_v22", "coloc_v23", "coloc_v24", "delta_lru_fcfs"):
                with self._cond:
                    self._inflight_bytes = max(0, self._inflight_bytes - reserve)
                    self._cond.notify_all()

    def destroy_agent(self, agent_id: str) -> None:
        """Authoritative sandbox teardown: kills daemon, removes delta snapshot & workspace,
        releasing 100% of RAM & SSD immediately (the ONLY authoritative CLOSED signal!)."""
        if self._fc is not None:
            self._fc.destroy_agent(agent_id)
            return
        with self._cond:
            slot = self._slots.get(agent_id)
            if slot is None:
                return
            while slot.busy:
                self._cond.wait(timeout=0.02)
            slot.busy = True
            proc = slot.proc
            slot.proc = None
            slot.state = "DESTROYED"
        try:
            if proc is not None:
                try:
                    unix_json_rpc(slot.sock_path, {"op": "QUIT"}, timeout_s=2.0)
                except Exception:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except OSError:
                        pass
            slot.sock_path.unlink(missing_ok=True)
            slot.snap_path.unlink(missing_ok=True)
            if slot.workspace_dir.exists():
                shutil.rmtree(slot.workspace_dir, ignore_errors=True)
        finally:
            with self._cond:
                slot.busy = False
                self._cond.notify_all()

    def release(self, agent_id: str, next_phase: str) -> None:
        if self._fc is not None:
            self._fc.release(agent_id, next_phase)
            return
        with self._cond:
            slot = self._slots[agent_id]
            slot.phase = next_phase
            slot.last_active_ts = time.monotonic()
            slot.busy = False
            self._cond.notify_all()

    # The two moments of an LLM call that a harness may tell the coordinator.
    # Only the agent-aware swap modes of a VM runtime act on them.

    def llm_submitted(self, agent_id: str) -> None:
        """The agent's LLM call was sent: its turn ended."""
        if self._fc is not None:
            self._fc.llm_submitted(agent_id)

    def llm_answered(self, agent_id: str) -> None:
        """The answer of the agent's LLM call arrived, and a command of the agent follows."""
        if self._fc is not None:
            self._fc.llm_answered(agent_id)

    def agent_idle(self, agent_id: str, kind: str) -> None:
        """A pause of the agent began: `pause` before a call, `end` after its last step."""
        if self._fc is not None:
            self._fc.agent_idle(agent_id, kind)

    def prepare_shrink_to(self, target_bytes: int, timeout_s: float = 5.0) -> bool:
        """Two-phase elastic shrink hook: freeze idle sandboxes before lowering memory.max.

        Checks upfront whether non-evictable BUSY sandboxes + reserved bursts already
        exceed `safe_ceiling` so we never freeze idle sandboxes for a shrink that will abort.
        """
        safe_ceiling = int(target_bytes * 0.88)
        with self._lock:
            busy_est = sum(
                (s.observed_rss_bytes or int(self.split_budget.base_rss_ewma_bytes))
                for s in self._slots.values()
                if s.busy and s.state == "HOT"
            )
            if busy_est + self._inflight_bytes + self._tool_burst_reserved_bytes > safe_ceiling:
                return False

        raw_cur = self.cgroup.read_memory_current()
        if raw_cur > safe_ceiling:
            self.cgroup.reclaim_clean_cache(raw_cur - safe_ceiling)

        deadline = time.monotonic() + max(0.05, timeout_s)
        while time.monotonic() < deadline:
            cur = self.cgroup.read_effective_memory_bytes()
            with self._lock:
                tot = cur + self._inflight_bytes + self._tool_burst_reserved_bytes
                if tot <= safe_ceiling:
                    return True
                victim = self._pick_victim_unlocked()
                if victim is None:
                    return False
                victim.busy = True
            try:
                self._freeze_slot(victim)
            finally:
                with self._cond:
                    victim.busy = False
                    self._cond.notify_all()
        cur = self.cgroup.read_effective_memory_bytes()
        with self._lock:
            tot = cur + self._inflight_bytes + self._tool_burst_reserved_bytes
        return tot <= safe_ceiling

    def apply_memory_cap(self, new_bytes: int) -> bool:
        """Update cgroup v2 memory.max & SplitPhaseMemoryBudget and wake blocked waiters."""
        with self._cond:
            ok = self.cgroup.set_memory_max(int(new_bytes))
            if ok:
                self.split_budget.memory_max_bytes = int(new_bytes)
            self._cond.notify_all()
            return ok

    def pressure_snapshot(self) -> dict[str, Any]:
        """Return live observable sandbox pressure (working-set anon, PSI, wake p50, live avg RSS)."""
        snap = self.cgroup.snapshot()
        with self._lock:
            wakes = sorted(self.wake_ms_samples[-128:])
            wake_p50 = wakes[len(wakes) // 2] if wakes else 0.0
            live = self.live_count()
            avg_sb = int(self.split_budget.base_rss_ewma_bytes)
            if avg_sb <= 0 and live > 0:
                avg_sb = max(16 * 1024 * 1024, snap.effective_working_bytes // live)
            return {
                "memory_current_bytes": snap.effective_working_bytes,
                "memory_raw_bytes": snap.memory_current_bytes,
                "memory_max_bytes": self.cgroup.memory_max_bytes,
                "inflight_bytes": self._inflight_bytes + self._tool_burst_reserved_bytes,
                "psi_some_avg10": snap.psi_some_avg10,
                "psi_full_avg10": snap.psi_full_avg10,
                "waiting_admitters": self._waiting_admitters,
                "live_count": live,
                "freezes_total": self.freezes,
                "wake_p50_ms": wake_p50,
                "avg_sandbox_bytes": avg_sb,
            }

    def _reaper_loop(self) -> None:
        last_psi_ts = 0.0
        while not self._stop.is_set():
            reclaimed = False
            now = time.monotonic()
            if self.is_v23 and now - last_psi_ts >= 0.5:
                last_psi_ts = now
                snap = self.cgroup.snapshot()
                self.split_budget.observe_psi(snap.psi_some_avg10)

            wm_bytes = int(self.cgroup.memory_max_bytes * self.high_wm_frac)
            cap_bytes = self._effective_admit_cap()
            headroom_pad = self.split_budget.base_reserve_bytes() if self.is_v23 else 240 * 1024 * 1024

            while not self._stop.is_set():
                cur = self.cgroup.read_effective_memory_bytes()
                with self._lock:
                    tot = cur + self._inflight_bytes + self._tool_burst_reserved_bytes
                    need = (
                        (tot > wm_bytes)
                        or (tot + headroom_pad > cap_bytes)
                        or (self._waiting_admitters > 0 and tot > int(wm_bytes * 0.55))
                    )
                    if not need:
                        break
                    victim = self._pick_victim_unlocked()
                    if victim is None:
                        break
                    victim.busy = True
                try:
                    self._freeze_slot(victim)
                    reclaimed = True
                finally:
                    with self._cond:
                        victim.busy = False
                        self._cond.notify_all()
            if not reclaimed:
                with self._cond:
                    self._cond.wait(timeout=0.025)

    def _pick_victim_unlocked(self) -> CodingSandboxSlot | None:
        # Never freeze BUSY/ACTING agents; strictly evict IDLE before THINKING (LRU within phase).
        cands: list[tuple[int, float, CodingSandboxSlot]] = []
        for s in self._slots.values():
            if s.busy or s.state != "HOT":
                continue
            p_rank = 0 if s.phase == PHASE_IDLE else 1
            cands.append((p_rank, s.last_active_ts, s))
        if not cands:
            return None
        cands.sort(key=lambda x: (x[0], x[1]))
        return cands[0][2]

    def _freeze_slot(self, slot: CodingSandboxSlot) -> None:
        if slot.proc is not None:
            try:
                if self.is_v23:
                    sv = unix_json_rpc(
                        slot.sock_path,
                        {
                            "op": "SAVE_DELTA",
                            "snap_path": str(slot.snap_path),
                            "golden_base_path": str(slot.golden_base_path),
                        },
                        timeout_s=60.0,
                    )
                else:
                    sv = unix_json_rpc(
                        slot.sock_path,
                        {"op": "SAVE_STATE", "snap_path": str(slot.snap_path)},
                        timeout_s=60.0,
                    )
                if sv.get("ok"):
                    with self._lock:
                        if "snap_mb" in sv:
                            self.freeze_mb_samples.append(float(sv["snap_mb"]))
                        self.io_yields_from_daemon += int(sv.get("io_yields", 0))
            except Exception:
                pass
            try:
                unix_json_rpc(slot.sock_path, {"op": "QUIT"}, timeout_s=3.0)
            except Exception:
                pass
            try:
                slot.proc.terminate()
                slot.proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    slot.proc.kill()
                    slot.proc.wait(timeout=2.0)
                except OSError:
                    pass
            slot.proc = None
        slot.sock_path.unlink(missing_ok=True)
        with self._lock:
            slot.state = "FROZEN"
            self.freezes += 1


def _build_repo_shared_prefix(repo_dir: Path) -> str:
    """Build deterministic read-only repo overview placed BEFORE private agent turns
    so repo-scoped prefix caching shares base repo KV blocks across agents on the same repo!"""
    py_files = sorted(
        [p for p in repo_dir.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts]
    )[:4]
    parts = [f"# SHARED_REPO_CONTEXT: {repo_dir.name}\n"]
    for p in py_files:
        try:
            rel = p.relative_to(repo_dir)
            parts.append(f"## {rel}\n" + p.read_text(encoding="utf-8", errors="ignore")[:1800])
        except OSError:
            continue
    return "\n".join(parts)[:7500]


def run_step_n(
    n_agents: int,
    turns_per_agent: int,
    mode: str,
    base_url: str,
    model: str,
    sandbox_ram_mb: int,
    repos: list[Path],
    work_dir: Path,
    phase_map_path: str,
    phase_shm_path: str,
    io_gate_path: str,
    nvme_mount: str,
    use_priority: bool,
    salt_scope: str,
    target_rss_mb: float,
    idle_between_turns_s: float,
    use_active_gate: bool = True,
    sandbox_runtime: str = "process",
    pytest_bin: str = "",
    run_info: dict[str, Any] | None = None,
    run_record: str = "",
    budget_shm_path: str = "",
    elastic_total_ram_mb: int = 0,
    elastic_kv_pinned_mb: int = 4096,
    elastic_min_sb_mb: int = 4096,
    elastic_slab_mb: int = 256,
    elastic_trace_csv: str = "",
) -> dict[str, Any]:
    """Run one fleet size and return its metric columns.

    `run_info`, when given, is filled with what the common result columns need
    and only this run knows: start_utc, the coordinator's cell_extra, the
    Firecracker version, the text and hash of the FC config overlay, and the
    end cause of each agent error.

    `run_record` names a file. Before the step makes anything, it appends the
    names of what it will make (cgroup, diff slot, work folder), so that the
    run script can remove exactly those after a killed run.

    Whatever fails, and wherever, the step's sandboxes, threads, sockets and
    work folder are gone when this returns or raises.
    """
    res = _StepResources(work_dir / f"run_{mode}_n{n_agents}")
    try:
        return _run_step_n(
            n_agents=n_agents,
            turns_per_agent=turns_per_agent,
            mode=mode,
            base_url=base_url,
            model=model,
            sandbox_ram_mb=sandbox_ram_mb,
            repos=repos,
            work_dir=work_dir,
            phase_map_path=phase_map_path,
            phase_shm_path=phase_shm_path,
            io_gate_path=io_gate_path,
            nvme_mount=nvme_mount,
            use_priority=use_priority,
            salt_scope=salt_scope,
            target_rss_mb=target_rss_mb,
            idle_between_turns_s=idle_between_turns_s,
            use_active_gate=use_active_gate,
            sandbox_runtime=sandbox_runtime,
            pytest_bin=pytest_bin,
            run_info=run_info,
            run_record=run_record,
            budget_shm_path=budget_shm_path,
            elastic_total_ram_mb=elastic_total_ram_mb,
            elastic_kv_pinned_mb=elastic_kv_pinned_mb,
            elastic_min_sb_mb=elastic_min_sb_mb,
            elastic_slab_mb=elastic_slab_mb,
            elastic_trace_csv=elastic_trace_csv,
            res=res,
        )
    finally:
        res.cleanup()


class _StepResources:
    """What one step holds, so that a failure at any point can give it all back."""

    def __init__(self, step_dir: Path) -> None:
        self.step_dir = step_dir
        self.io_gate: NVMeIOGate | None = None
        self.phase_shm: PhaseMapSHM | None = None
        self.kv_gc: NVMeKVGarbageCollector | None = None
        self.gpu_sampler: GpuTelemetrySampler | None = None
        self.coord: CoLocatedSandboxCoordinator | None = None
        self.elastic_orch: ElasticMemoryOrchestrator | None = None
        self.budget_shm: BudgetSHM | None = None
        self.tuner_stop = threading.Event()
        self.abort = threading.Event()
        self.pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.futs: list[concurrent.futures.Future[None]] = []
        self.cleaned = False

    def cleanup(self) -> None:
        if self.cleaned:
            return
        self.cleaned = True
        self.tuner_stop.set()
        self.abort.set()
        # The elastic orchestrator calls into the coordinator: stop it first.
        if self.elastic_orch is not None:
            self.elastic_orch.stop()
        if self.budget_shm is not None:
            self.budget_shm.close()
        if self.kv_gc is not None:
            self.kv_gc.stop()
        if self.gpu_sampler is not None:
            self.gpu_sampler.stop_and_summarize()
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        if self.coord is not None:
            self.coord.stop()
        if any(not f.done() for f in self.futs):
            # An interrupted fleet: the agents fail on their next call. Give
            # them a moment, so that none writes into the folder removed below.
            concurrent.futures.wait(self.futs, timeout=10.0)
        if self.io_gate is not None:
            self.io_gate.close()
        if self.phase_shm is not None:
            self.phase_shm.close()
        shutil.rmtree(self.step_dir, ignore_errors=True)


def record_run_names(run_record: str, names: dict[str, str]) -> None:
    """Append `kind value` lines to the run record, and force them to the disk."""
    if not run_record:
        return
    with open(run_record, "a", encoding="utf-8") as f:
        for kind, value in names.items():
            f.write(f"{kind} {value}\n")
        f.flush()
        os.fsync(f.fileno())


def _run_step_n(
    n_agents: int,
    turns_per_agent: int,
    mode: str,
    base_url: str,
    model: str,
    sandbox_ram_mb: int,
    repos: list[Path],
    work_dir: Path,
    phase_map_path: str,
    phase_shm_path: str,
    io_gate_path: str,
    nvme_mount: str,
    use_priority: bool,
    salt_scope: str,
    target_rss_mb: float,
    idle_between_turns_s: float,
    use_active_gate: bool,
    sandbox_runtime: str,
    pytest_bin: str,
    run_info: dict[str, Any] | None,
    run_record: str,
    res: _StepResources,
    budget_shm_path: str = "",
    elastic_total_ram_mb: int = 0,
    elastic_kv_pinned_mb: int = 4096,
    elastic_min_sb_mb: int = 4096,
    elastic_slab_mb: int = 256,
    elastic_trace_csv: str = "",
) -> dict[str, Any]:
    start_utc = utc_now()
    daemon_script = Path(__file__).resolve().parent / "real_coding_sandbox_daemon.py"
    python_bin = sys.executable
    pytest_bin = find_pytest(pytest_bin)

    is_v23 = mode in ("coloc_v23", "coloc_v24")

    # Shared memory NVMe I/O gate + lock-free phase SHM + NVMe KV disk GC
    io_gate: NVMeIOGate | None = None
    phase_shm: PhaseMapSHM | None = None
    kv_gc: NVMeKVGarbageCollector | None = None
    cg_name = f"real_agent_{mode}_n{n_agents}_{int(time.time())}"
    parent_name = parent_cgroup_name()
    recorded = {"cgroup": f"{parent_name}/{cg_name}" if parent_name else cg_name}
    if sandbox_runtime == "firecracker":
        from benchmarks.firecracker.fc_sandbox_runtime import diff_slot_path

        recorded["diff_slot"] = diff_slot_path(recorded["cgroup"])
    recorded["work_dir"] = str(res.step_dir.resolve())
    record_run_names(run_record, recorded)

    if is_v23:
        io_gate = res.io_gate = NVMeIOGate(io_gate_path, create=True, mode=0o660)
        io_gate.reset()
        phase_shm = res.phase_shm = PhaseMapSHM(phase_shm_path, create=True, mode=0o644)
        phase_shm.reset()
        kv_gc = res.kv_gc = NVMeKVGarbageCollector(
            kv_dir=Path(nvme_mount) / "coloc" / "kvcache",
            mount_path=nvme_mount,
            high_watermark_pct=70.0,
            target_watermark_pct=55.0,
            min_file_age_s=60.0,
            interval_s=15.0,
        )
        kv_gc.start()

    coord = res.coord = CoLocatedSandboxCoordinator(
        mode=mode,
        cgroup_name=cg_name,
        sandbox_ram_mb=sandbox_ram_mb,
        work_dir=res.step_dir,
        daemon_script=daemon_script,
        python_bin=python_bin,
        pytest_bin=pytest_bin,
        io_gate_path=io_gate_path if is_v23 else "",
        sandbox_runtime=sandbox_runtime,
    )
    error_causes: list[str] = []
    if run_info is not None:
        run_info.update(
            start_utc=start_utc,
            cell_extra=coord.cell_extra(),
            fc_version=coord.fc_version,
            fc_config=coord.fc_config_sha,
            fc_config_text=coord.fc_config_text,
            error_causes=error_causes,
        )
    pri_helper = PrioritySchedulerHelper(
        phase_map_path=None if is_v23 else Path(phase_map_path),
        phase_map_mode=0o644,
        phase_shm=phase_shm,
        priority_enabled=use_priority,
    )
    salt_reg = CacheSaltRegistry()

    repo_prefixes = {r.name: _build_repo_shared_prefix(r) for r in repos}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as reg_pool:
        reg_futs = [
            reg_pool.submit(
                coord.register, f"dev_{i:03d}", repos[i % len(repos)], target_rss_mb
            )
            for i in range(n_agents)
        ]
        for f in reg_futs:
            f.result()

    coord.start()
    budget_shm: BudgetSHM | None = None
    elastic_orch: ElasticMemoryOrchestrator | None = None
    if elastic_total_ram_mb > 0 and budget_shm_path:
        mb = 1024 * 1024
        budget_shm = res.budget_shm = BudgetSHM(budget_shm_path, create=True, mode=0o660)

        def _sb_pressure() -> SandboxPressure:
            p = coord.pressure_snapshot()
            return SandboxPressure(
                memory_current_bytes=int(p["memory_current_bytes"]),
                memory_max_bytes=int(p["memory_max_bytes"]),
                inflight_bytes=int(p["inflight_bytes"]),
                psi_some_avg10=float(p["psi_some_avg10"]),
                waiting_admitters=int(p["waiting_admitters"]),
                live_count=int(p["live_count"]),
                freezes_total=int(p["freezes_total"]),
            )

        elastic_orch = res.elastic_orch = ElasticMemoryOrchestrator(
            total_budget_bytes=elastic_total_ram_mb * mb,
            kv_pinned_bytes=elastic_kv_pinned_mb * mb,
            initial_sandbox_bytes=sandbox_ram_mb * mb,
            min_sandbox_bytes=elastic_min_sb_mb * mb,
            min_kv_elastic_bytes=0,
            slab_size_bytes=elastic_slab_mb * mb,
            step_slabs=1,
            min_interval_s=2.0,
            shrink_ack_timeout_s=2.0,
            budget_shm=budget_shm,
            cgroup=coord.cgroup,
            pre_shrink_hook=coord.prepare_shrink_to,
            post_resize_hook=coord.apply_memory_cap,
            sandbox_pressure_fn=_sb_pressure,
            vllm_base_url=base_url,
        )
        elastic_orch.start(poll_interval_s=0.5)

    block_dev = detect_block_device(nvme_mount)
    r0, w0 = get_block_rw_bytes(block_dev)
    kv0 = scrape_vllm_metrics(base_url)
    gpu_sampler = res.gpu_sampler = GpuTelemetrySampler(interval_s=0.5)
    gpu_sampler.start()
    t_run0 = time.monotonic()

    ttfts: list[float] = []
    wake_ms_list: list[float] = []
    tool_ms_list: list[float] = []
    session_wait_ms_list: list[float] = []
    agent_completion_s: list[float] = []
    total_gen_toks = 0
    total_turns_done = 0
    errors: list[str] = []
    verified_ok = 0
    lock = threading.Lock()

    # Closed-loop telemetry tuner + live peak kernel-RAM tracker
    tuner_stop = res.tuner_stop
    peak_kernel_mb = 0.0

    def _tuner_loop() -> None:
        nonlocal peak_kernel_mb
        while not tuner_stop.is_set():
            tuner_stop.wait(1.5)
            if tuner_stop.is_set():
                break
            snap_cg = coord.cgroup.snapshot()
            if snap_cg.kernel_mb > peak_kernel_mb:
                peak_kernel_mb = snap_cg.kernel_mb
            gu = gpu_sampler.recent_gpu_util_avg(window=6)
            if phase_shm is not None:
                phase_shm.update_meta(
                    queue_wait_ewma_s=pri_helper._queue_wait_ewma_s,
                    tool_dur_ewma_s=pri_helper._tool_dur_ewma_s,
                    priority_enabled=use_priority,
                    active_set_cap=n_agents,
                    gpu_util_pct=gu,
                )

    tuner_thread: threading.Thread | None = None
    if is_v23:
        tuner_thread = threading.Thread(target=_tuner_loop, daemon=True)
        tuner_thread.start()

    system_prefix = (
        "You are an autonomous staff software engineer debugging and refactoring real "
        "Python open-source repositories. Inspect the code excerpts, AST symbol counts, "
        "and pytest results below, then output a concise root-cause analysis and next edit.\n"
        + ("# Engineering guidelines: preserve public APIs, avoid regressions, keep diffs minimal.\n" * 40)
    )

    def _run_agent(i: int) -> None:
        nonlocal total_gen_toks, total_turns_done, verified_ok
        aid = f"dev_{i:03d}"
        repo_name = repos[i % len(repos)].name
        salt = salt_reg.derive_scoped(aid, repo_name=repo_name, scope=salt_scope)

        # Realistic staggered wave arrivals across concurrent developers
        time.sleep((i % 24) * 0.20 + (i // 24) * 1.0)
        t_agent_start = time.monotonic()

        # TRUE CONCURRENT DENSITY: ALL N agents run concurrently (no artificial cap!)
        if salt_scope == "repo":
            history = (
                system_prefix
                + "\n"
                + repo_prefixes[repo_name]
                + f"\n# AGENT_SESSION={aid} REPO={repo_name}\n"
            )
        else:
            history = system_prefix + f"\n# AGENT_SESSION={aid} REPO={repo_name}\n"

        for t in range(turns_per_agent):
            if res.abort.is_set():
                raise RuntimeError("the run was interrupted")
            # 1. ACTING: Wake sandbox. Every mode gives the wake limit. Hard admission
            # (coloc_v23, coloc_v24) refuses the wake at the limit and never overflows.
            pri_helper.set_agent_phase(aid, PHASE_ACTING, est_prefill_toks=2048)
            slot, wms = coord.acquire_hot(aid, timeout_s=WAKE_LIMIT_S)
            t_tool0 = time.monotonic()
            try:
                if t == 0:
                    an = unix_json_rpc(slot.sock_path, {"op": "ANALYZE", "query": "", "max_chars": 7500})
                    if not an.get("ok"):
                        raise RuntimeError(f"ANALYZE failed: {an}")
                    tool_text = an["context_text"]
                else:
                    # Split-phase tool-burst lease: reserve pytest RSS ONLY during pytest execution!
                    coord.acquire_tool_burst_lease()
                    try:
                        pt = unix_json_rpc(slot.sock_path, {"op": "PATCH_AND_TEST", "turn_idx": t})
                    finally:
                        coord.release_tool_burst_lease()
                    if not pt.get("ok"):
                        raise RuntimeError(f"PATCH_AND_TEST failed: {pt}")
                    tool_text = (
                        f"PYTEST_RC={pt['pytest_rc']}\n"
                        f"GIT_STATUS:\n{pt['git_status']}\n"
                        f"PYTEST_OUT:\n{pt['pytest_out']}\n"
                    )
                if t == turns_per_agent - 1:
                    vr = unix_json_rpc(
                        slot.sock_path,
                        {"op": "VERIFY", "agent_id": aid, "expected_turns": turns_per_agent - 1},
                    )
                    if not vr.get("ok"):
                        raise RuntimeError(f"VERIFY failed: {vr}")
                    with lock:
                        verified_ok += 1
            finally:
                coord.release(aid, PHASE_THINKING)
            tool_ms = (time.monotonic() - t_tool0) * 1000.0
            pri_helper.observe_tool_duration(aid, tool_ms / 1000.0)

            # 2. THINKING: Real live vLLM 0.35.0 completion over growing real-code + pytest context!
            history += f"\n# --- TURN {t} TOOL OUTPUT ---\n{tool_text}\n# Next engineering step:\n"
            if len(history) > 48000:
                prefix_keep = system_prefix + ("\n" + repo_prefixes[repo_name] if salt_scope == "repo" else "")
                history = prefix_keep + "\n" + history[-(48000 - len(prefix_keep) - 10):]

            est_new_toks = max(256, len(tool_text) // 4)
            pri_helper.set_agent_phase(aid, PHASE_THINKING, est_prefill_toks=est_new_toks)
            pri = pri_helper.compute_priority(aid, est_new_toks) if use_priority else None
            ttft_ms, _, gen_toks = stream_vllm_completion(
                base_url=base_url,
                model=model,
                prompt=history,
                max_tokens=48,
                priority=pri,
                cache_salt=salt,
                agent_id=aid,
                io_gate=io_gate,
            )
            pri_helper.observe_ttft(aid, ttft_ms / 1000.0)

            with lock:
                ttfts.append(ttft_ms)
                wake_ms_list.append(wms)
                tool_ms_list.append(tool_ms)
                total_gen_toks += gen_toks
                total_turns_done += 1

            # 3. IDLE: Realistic wait between agent turns
            if t < turns_per_agent - 1 and idle_between_turns_s > 0:
                pri_helper.set_agent_phase(aid, PHASE_IDLE)
                with coord._lock:
                    coord._slots[aid].phase = PHASE_IDLE
                time.sleep(idle_between_turns_s)

        # Authoritative lifecycle event: sandbox destroy -> PHASE_CLOSED!
        if is_v23:
            coord.destroy_agent(aid)
            pri_helper.set_agent_phase(aid, PHASE_CLOSED)
        else:
            pri_helper.set_agent_phase(aid, PHASE_IDLE)
        with lock:
            agent_completion_s.append(time.monotonic() - t_agent_start)

    try:
        # No `with`: its exit waits for every agent, also after SIGTERM. The
        # step's cleanup shuts the pool down without that wait.
        pool = res.pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(n_agents, 1024))
        futs = [pool.submit(_run_agent, i) for i in range(n_agents)]
        res.futs.extend(futs)
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                with lock:
                    errors.append(str(exc)[:160])
                    error_causes.append(error_end_cause(exc))

        elapsed_s = time.monotonic() - t_run0
        tuner_stop.set()
        if tuner_thread is not None:
            tuner_thread.join(timeout=2.0)
        if elastic_orch is not None:
            elastic_orch.stop()
            if elastic_trace_csv:
                elastic_orch.export_trace_csv(elastic_trace_csv)
        gpu_stats = gpu_sampler.stop_and_summarize()
        cg = coord.cgroup.snapshot()
        r1, w1 = get_block_rw_bytes(block_dev)
        kv1 = scrape_vllm_metrics(base_url)
        dq = max(1.0, kv1.prefix_queries - kv0.prefix_queries)
        dh = max(0.0, kv1.prefix_hits - kv0.prefix_hits)
        deq = max(1.0, kv1.ext_queries - kv0.ext_queries)
        deh = max(0.0, kv1.ext_hits - kv0.ext_hits)
        gate_stats = io_gate.stats() if io_gate is not None else {"total_yields": 0, "total_kv_reads": 0}
        if run_info is not None:
            # Counters of a VM runtime that are no result columns, for the step's summary line.
            run_info["counters"] = coord._fc.counters() if coord._fc is not None else {}

        return {
            "mode": mode,
            "n_agents": n_agents,
            "turns_per_agent": turns_per_agent,
            "completed_turns": total_turns_done,
            "sandbox_ram_cap_mb": sandbox_ram_mb,
            "nominal_sb_gb": round((n_agents * target_rss_mb) / 1024.0, 2),
            "makespan_s": round(elapsed_s, 2),
            "avg_agent_done_s": round(
                sum(agent_completion_s) / len(agent_completion_s), 2
            ) if agent_completion_s else 0.0,
            "turns_per_min": round(total_turns_done / max(0.01, elapsed_s / 60.0), 1),
            "ttft_p50_ms": round(percentile(ttfts, 50), 1),
            "ttft_p95_ms": round(percentile(ttfts, 95), 1),
            "wake_p50_ms": round(percentile(wake_ms_list, 50), 1),
            "wake_p95_ms": round(percentile(wake_ms_list, 95), 1),
            "tool_p50_ms": round(percentile(tool_ms_list, 50), 1),
            "tool_p95_ms": round(percentile(tool_ms_list, 95), 1),
            "gen_toks_per_s": round(total_gen_toks / max(0.1, elapsed_s), 1),
            **gpu_stats,
            "sb_ram_peak_mb": round(cg.memory_peak_mb, 1),
            "sb_kernel_peak_mb": round(max(peak_kernel_mb, cg.kernel_mb), 1),
            "peak_live_sandboxes": coord.peak_live,
            "kv_gc_files_deleted": kv_gc.stats.files_deleted if kv_gc else 0,
            "freezes": coord.freezes,
            "restores": coord.restores,
            "avg_freeze_mb": round(
                sum(coord.freeze_mb_samples) / len(coord.freeze_mb_samples), 2
            ) if coord.freeze_mb_samples else 0.0,
            "io_gate_yields": gate_stats.get("total_yields", 0),
            "oom_kills": cg.oom_kill_events,
            "verified_agents": verified_ok,
            "errors": len(errors),
            "first_error": sanitize_error(errors[0]) if errors else "",
            "nvme_read_gb": round(max(0, r1 - r0) / (1024**3), 2),
            "nvme_write_gb": round(max(0, w1 - w0) / (1024**3), 2),
            "nvme_used_pct": round(100.0 * shutil.disk_usage(nvme_mount).used / max(1, shutil.disk_usage(nvme_mount).total), 1),
            "vllm_gpu_kv_hit_pct": round(100.0 * dh / dq, 1),
            "vllm_offload_kv_hit_pct": round(100.0 * deh / deq, 1),
            "vllm_total_kv_hit_pct": round(100.0 * (dh + deh) / dq, 1),
            # The numbers of the cgroup that holds the sandboxes and, when the
            # run script put it there, the LLM server. Empty without COPACK_PARENT_CGROUP.
            **coord.parent_cgroup_columns(),
            # Counters of the VM runtime. Empty with the process runtime.
            **coord.runtime_columns(),
            **(
                {
                    "elastic_shifts_to_kv": elastic_orch.shifts_to_kv,
                    "elastic_shifts_to_sb": elastic_orch.shifts_to_sandbox,
                    "elastic_sb_cap_min_mb": elastic_orch.summary()["sb_cap_min_mb"],
                    "elastic_sb_cap_max_mb": elastic_orch.summary()["sb_cap_max_mb"],
                    "elastic_kv_target_max_mb": elastic_orch.summary()["kv_target_max_mb"],
                    "elastic_kv_used_peak_mb": elastic_orch.summary()["kv_used_peak_mb"],
                }
                if elastic_orch is not None
                else {}
            ),
        }
    finally:
        res.cleanup()


def result_row(
    metrics: dict[str, Any],
    *,
    seed: int,
    mode: str,
    use_priority: bool,
    sandbox_runtime: str,
    model: str,
    server: str,
    server_version: str,
    evict: str,
    offload: bool,
    salt_scope: str,
    target_rss_mb: float,
    idle_s: float,
    run_info: dict[str, Any],
    repo_dir: Path,
    block: int = 0,
) -> dict[str, Any]:
    """The 30 common columns of the cell, then the other columns in the order of row_columns().

    `metrics` holds the metric, parent cgroup, runtime, ratio and end cause
    columns. `block` is the block number of a blocked design, 1 or more. It
    goes into cell_extra as block=<n>, and 0 means that the run has none.
    """
    extra: dict[str, Any] = {
        "salt_scope": salt_scope,
        "turns": metrics["turns_per_agent"],
        "target_rss_mb": f"{target_rss_mb:g}",
        "idle_s": f"{idle_s:g}",
        **run_info.get("cell_extra", {}),
    }
    if block:
        extra["block"] = int(block)
    access_log = os.environ.get("COPACK_ACCESS_LOG", "")
    if access_log:
        extra["access_log"] = Path(access_log).name
    if not evict:
        evict = "lru" if mode == "unscheduled" else "auto_belady"
    cell = {
        "evict": evict if offload else "none",
        "sched": "vft" if use_priority else "fcfs",
        "io_gate": 1 if mode in ("coloc_v23", "coloc_v24") else 0,
        # The warm-first admission queue belongs to the process runtime.
        # FCCoordinator admits microVMs in no set order.
        "admit_order": "none"
        if sandbox_runtime != "process" or mode == "unscheduled"
        else "warm"
        if mode in ("coloc_v23", "coloc_v24")
        else "fifo",
        "sandbox_runtime": sandbox_runtime,
        "offload": 1 if offload else 0,
        "fleet_n": metrics["n_agents"],
        "workload_id": f"real_agent-n{metrics['n_agents']}-s{seed}",
        "cell_extra": extra,
    }
    common = provenance(
        HARNESS_NAME,
        seed,
        cell,
        server=server,
        server_version=server_version,
        fc_version=run_info.get("fc_version", ""),
        model=model,
        repo_dir=repo_dir,
        start_utc=run_info.get("start_utc", ""),
    )
    row = {**common, **metrics}
    elastic = any(k in metrics for k in ELASTIC_COLUMNS)
    columns = row_columns(elastic=elastic)
    if set(row) != set(columns):
        raise ValueError(
            "the row does not have the columns of row_columns(): "
            f"missing {sorted(set(columns) - set(row))}, extra {sorted(set(row) - set(columns))}"
        )
    return {name: row[name] for name in columns}


ELASTIC_COLUMNS = (
    "elastic_shifts_to_kv",
    "elastic_shifts_to_sb",
    "elastic_sb_cap_min_mb",
    "elastic_sb_cap_max_mb",
    "elastic_kv_target_max_mb",
    "elastic_kv_used_peak_mb",
)


def row_columns(elastic: bool = False) -> list[str]:
    """The header of this harness's results file. It is the same for every run and runtime
    (with `ELASTIC_COLUMNS` appended when elastic RAM orchestration is active)."""
    cols = [
        *COMMON_COLUMNS,
        *METRIC_COLUMNS,
        *RATIO_COLUMNS,
        *PARENT_CGROUP_COLUMNS,
        *RUNTIME_COLUMNS,
        END_CAUSE_COLUMN,
    ]
    if elastic:
        cols.extend(ELASTIC_COLUMNS)
    return cols


def cell_end_cause(row: dict[str, Any], n: int, max_ttft_p95_ms: float, max_step_s: float, error_causes: list[str]) -> tuple[str, str]:
    """What ended the cell: (end cause, message). One rule for the row and for the ramp.

    `target_reached` means that every turn of every agent was answered and
    verified, with no OOM kill. So a density is the largest fleet with that
    value. The ramp stops at the first cell with any other value.

    Any OOM kill gives `oom_kill`. Any failed agent gives the most frequent
    cause among the agents' errors, as a value of the closed list. The ramp
    at df43d56 went on below a tolerance (errors under a fifth of the fleet,
    OOM kills with errors under a tenth). Those tolerances are gone.
    """
    if row["oom_kills"] > 0:
        return "oom_kill", f"{row['oom_kills']} OOM kill(s) and {row['errors']} failed agent(s) of {n}"
    if row["errors"] > 0:
        known = [c for c in error_causes if c in END_CAUSES and c != "target_reached"]
        cause = collections.Counter(known).most_common(1)[0][0] if known else "harness_error"
        return cause, f"{row['errors']} of {n} agents failed"
    turns = n * int(row.get("turns_per_agent", 0))
    if row.get("completed_turns", turns) < turns or row.get("verified_agents", n) < n:
        return "harness_error", (
            f"{row.get('completed_turns')} of {turns} turns answered and "
            f"{row.get('verified_agents')} of {n} agents verified, with no error counted"
        )
    if row["ttft_p95_ms"] >= max_ttft_p95_ms:
        return "ttft_limit", f"Severe TTFT degradation (p95={row['ttft_p95_ms']} ms >= {max_ttft_p95_ms} ms)"
    if row["makespan_s"] >= max_step_s:
        return "step_timeout", f"Step wall-clock exceeded {max_step_s}s ({row['makespan_s']} s)"
    return "target_reached", ""


def n_sequence(n_list: str | None, start_n: int, max_n: int) -> list[int]:
    """The fleet sizes of the ramp.

    A given --n-list must hold fleet sizes and nothing else. An empty list or
    an empty item must not turn into the default ramp without a word.
    """
    if n_list is not None:
        items = [x.strip() for x in n_list.split(",")]
        if not all(re.fullmatch(r"[1-9][0-9]*", x) for x in items):
            raise ValueError(
                "--n-list must hold fleet sizes of 1 or more with a comma between them "
                f"(for example 8,32), got {n_list!r}"
            )
        return [int(x) for x in items]
    n_seq = []
    cur = start_n
    while cur <= max_n:
        n_seq.append(cur)
        if cur < 16:
            cur *= 2
        else:
            cur = (cur * 3) // 2 if (cur & (cur - 1)) == 0 else (cur * 4) // 3
    return n_seq


def preflight(args: argparse.Namespace, server_version: str = "") -> dict[str, Any]:
    """Every check that can stop a cell. It needs no LLM server and makes no sandbox.

    The run script calls it with --preflight before it starts the server, and
    main() runs it again first. In order: the on-off variables, the experiment
    id and the pattern file, the block number, the repositories, the fleet
    sizes, the raw folder, the runtime (overlay, socket path length, and for
    firecracker KVM, cgroup v2, a firecracker process that already runs and
    the VM files), the header of an existing results file, the commit, the
    host labels, and the added lines of an uncommitted change.
    """
    for name in FLAG_VARS:
        env_flag(name, False)
    experiment_id = check_experiment_id()
    leak_patterns()  # a pattern file that cannot be used stops here: the shared loader compiles each line
    block = block_number(args.block)
    before_install = bool(getattr(args, "no_install_checks", False))
    if before_install and not args.preflight:
        raise ValueError("--no-install-checks is for --preflight only: a run needs what the install brings")
    repos_root = Path(args.repos_dir)
    repos = (
        sorted(p for p in repos_root.iterdir() if p.is_dir() and not p.name.startswith("."))
        if repos_root.is_dir()
        else []
    )
    if not repos and not before_install:
        raise SystemExit(f"No cloned OSS repositories found in {repos_root}")
    n_seq = n_sequence(args.n_list, args.start_n, args.max_n)
    if not n_seq or min(n_seq) < 1:
        raise ValueError(f"the fleet sizes must be 1 or more, got {n_seq}")
    out_p = Path(args.out_csv or f"results/runs/{experiment_id}/real_agent_stress.csv")
    # Only the place is checked here. A check makes no folder: the results
    # folder and the raw folder are made when the first file goes into them.
    raw = raw_dir_for(out_p, experiment_id)
    # A folder that cannot be made would stop the first step, or lose a refused row.
    check_can_be_made(Path(args.work_dir), "the work folder (--work-dir)")
    check_can_be_made(raw, "the raw folder (COPACK_RAW_DIR)")
    check_can_be_made(out_p.parent, "the folder of the results file (--out-csv)")
    # The sandboxes of the process and the mock runtime run pytest on this host.
    # With firecracker it is in the guest image.
    if args.sandbox_runtime != "firecracker" and not before_install:
        prog = find_pytest(args.pytest_bin)
        if not (Path(prog).is_file() and os.access(prog, os.X_OK)) and not shutil.which(prog):
            raise ValueError(
                f"the pytest program of the sandboxes is missing ({Path(prog).name}). "
                "Install pytest beside this Python, or name the program with --pytest-bin"
            )
    if args.sandbox_runtime == "process" and parent_cgroup_name():
        # On a cgroup v1 host a parent cgroup is a plain folder that counts nothing.
        from benchmarks.firecracker.fc_host_guard import require_cgroup_v2

        require_cgroup_v2()

    for n in n_seq:
        step_dir = Path(args.work_dir) / f"run_{args.mode}_n{n}"
        agent_ids = [f"dev_{n - 1:03d}"]
        if args.sandbox_runtime in VM_RUNTIMES:
            from benchmarks.firecracker.fc_sandbox_runtime import preflight_vm_runtime

            preflight_vm_runtime(
                args.sandbox_runtime, args.mode, step_dir, args.sandbox_ram_mb, agent_ids
            )
        else:
            check_socket_path_len([step_dir / "socks" / f"{agent_ids[0]}.sock"])

    # A file with another header would refuse the row after the cell ran.
    check_header(out_p, row_columns(elastic=bool(args.elastic_total_ram_mb > 0 and args.budget_shm)))
    repo_root = Path(__file__).resolve().parents[2]
    # Build the common columns once now. A host label or a kernel string that
    # the leak check refuses then stops the run before it starts, not after.
    provenance(
        HARNESS_NAME,
        args.seed,
        {"sandbox_runtime": args.sandbox_runtime},
        server=args.server,
        server_version=server_version,
        model=args.model,
        repo_dir=repo_root,
    )
    check_diff(git_diff(repo_root))
    return {
        "repos": repos,
        "n_seq": n_seq,
        "out_p": out_p,
        "raw": raw,
        "repo_root": repo_root,
        "block": block,
    }


def find_pytest(pytest_bin: str) -> str:
    """The pytest program of the sandboxes: the one named, the one beside this Python, or the one on PATH."""
    if pytest_bin:
        return pytest_bin
    beside = Path(sys.executable).parent / "pytest"
    if beside.exists():
        return str(beside)
    return shutil.which("pytest") or "pytest"


def check_can_be_made(folder: Path, what: str) -> None:
    """Raise ValueError if `folder` cannot be made or written. Makes nothing.

    It looks at the nearest folder on the path that exists: that must be a
    folder, and this user must be able to write into it.
    """
    cur = Path(os.path.abspath(folder))
    while not os.path.lexists(cur) and cur.parent != cur:
        cur = cur.parent
    if not cur.is_dir():
        raise ValueError(f"{what} cannot be made: '{cur.name}' on its path is not a folder")
    if not os.access(cur, os.W_OK | os.X_OK):
        raise ValueError(f"{what} cannot be made or written: no write access to '{cur.name}' on its path")


def block_number(arg: int) -> int:
    """The block of the run: --block, or COPACK_BLOCK when the argument is not given. 0 is none.

    A block is the launch number of the machine within the experiment, 1 or
    more. It is never a cloud id.
    """
    if arg:
        value, source = arg, "--block"
    else:
        text = os.environ.get(BLOCK_ENV, "")
        if not text:
            return 0
        if not re.fullmatch(r"[0-9]+", text):
            raise ValueError(f"{BLOCK_ENV} must be a whole number of 1 or more, got {text!r}")
        value, source = int(text), BLOCK_ENV
    if value < 1:
        raise ValueError(f"{source} must be 1 or more, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="True single-box co-located real-world coding-agent stress test (v2.2 vs v2.3)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--mode", choices=("unscheduled", "coloc_v22", "coloc_v23", "coloc_v24"), required=True)
    ap.add_argument("--start-n", type=int, default=8)
    ap.add_argument("--max-n", type=int, default=2048)
    ap.add_argument("--n-list", default=None, help="Optional comma-separated explicit N sequence (e.g. 16,32,64,128,192)")
    ap.add_argument("--turns", type=int, default=4, help="Real coding turns per agent (default: 4)")
    ap.add_argument("--sandbox-ram-mb", type=int, default=3072)
    ap.add_argument("--target-rss-mb", type=float, default=140.0)
    ap.add_argument("--idle-s", type=float, default=1.5)
    ap.add_argument("--max-ttft-p95-ms", type=float, default=90000.0)
    ap.add_argument("--max-step-s", type=float, default=900.0, help="Per-step wall-clock safety limit")
    ap.add_argument("--salt-scope", choices=("agent", "repo"), default="agent")
    ap.add_argument("--repos-dir", default="/mnt/nvme/repos")
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc_real_stress")
    ap.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    ap.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    ap.add_argument("--io-gate", default="/dev/shm/coloc_io_gate.shm")
    ap.add_argument("--budget-shm", default="/dev/shm/copack_budget.shm")
    ap.add_argument("--elastic-total-ram-mb", type=int, default=0)
    ap.add_argument("--elastic-kv-pinned-mb", type=int, default=4096)
    ap.add_argument("--elastic-min-sb-mb", type=int, default=4096)
    ap.add_argument("--elastic-slab-mb", type=int, default=256)
    ap.add_argument("--elastic-trace-dir", default="")
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--no-active-gate", action="store_true", help="Disable active_set_cap gate for true N-way concurrent density")
    ap.add_argument(
        "--out-csv",
        default="",
        help="Result file. Default: results/runs/<COPACK_EXPERIMENT_ID>/real_agent_stress.csv",
    )
    ap.add_argument(
        "--sandbox-runtime",
        choices=SANDBOX_RUNTIMES,
        default="process",
        help="What a sandbox is: an OS process (default), a Firecracker microVM, or the mock VM runtime",
    )
    ap.add_argument("--seed", type=int, default=42, help="Run seed, written to the result row")
    ap.add_argument(
        "--evict",
        choices=EVICT_LABELS,
        default="",
        help="KV eviction policy of the server, for the result row. Default: lru for unscheduled, auto_belady otherwise",
    )
    ap.add_argument("--no-offload", action="store_true", help="The server runs without a KV connector (result row only)")
    ap.add_argument("--server", choices=("vllm", "none"), default="vllm", help="What answers --base-url (result row only)")
    ap.add_argument("--pytest-bin", default="", help="The pytest program of the sandboxes. Default: the one beside this Python")
    ap.add_argument("--block", type=int, default=0, help="Block number of a blocked design, 1 or more; written as block=<n> in cell_extra. Default: none")
    ap.add_argument("--preflight", action="store_true", help="Run every check that can stop a cell, then exit. Needs no LLM server")
    ap.add_argument(
        "--no-install-checks",
        action="store_true",
        help="With --preflight: leave out the checks for the repositories and the pytest program. "
        "For a script that installs them itself, and that must check everything else before it installs",
    )
    ap.add_argument("--run-record", default="", help="A file that gets the names of what each step makes (cgroup, diff slot, work folder), for the run script's clean-up")
    args = ap.parse_args(argv)

    if args.sandbox_runtime == "firecracker":
        # Stop here on a host without KVM, before a gate, a table or a thread exists.
        from benchmarks.firecracker.fc_sandbox_runtime import require_kvm

        require_kvm()

    if args.preflight:
        # No server yet: every check that needs none.
        checked = preflight(args)
        print(
            f"PREFLIGHT OK: runtime={args.sandbox_runtime} fleet sizes={checked['n_seq']} "
            f"rows={checked['out_p'].name}",
            flush=True,
        )
        return 0

    server_version = vllm_server_version(args.base_url) if args.server == "vllm" else ""
    checked = preflight(args, server_version)
    repos, n_seq, out_p, raw, repo_root = (
        checked["repos"], checked["n_seq"], checked["out_p"], checked["raw"], checked["repo_root"]
    )
    args.block = checked["block"]
    print(f"Using {len(repos)} real OSS repos: {[r.name for r in repos]} (turns={args.turns}, salt_scope={args.salt_scope})", flush=True)

    # SIGTERM (kill, timeout) and SIGHUP (a lost session) end the harness
    # through its cleanup, as Ctrl-C does. Only the main thread can set handlers.
    old_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():

        def _on_signal(signum: int, _frame: Any) -> None:
            raise RunInterrupted(signum)

        for sig in (signal.SIGTERM, signal.SIGHUP):
            old_handlers[sig] = signal.signal(sig, _on_signal)
    try:
        return _ramp(args, repos, n_seq, out_p, raw, repo_root, server_version)
    except RunInterrupted as exc:
        print(
            f"INTERRUPTED by signal {exc.signum}: the step's sandboxes and work folder are removed, "
            "and its row is not written.",
            flush=True,
        )
        return 128 + exc.signum
    finally:
        for sig, old in old_handlers.items():
            signal.signal(sig, old)


def _ramp(
    args: argparse.Namespace,
    repos: list[Path],
    n_seq: list[int],
    out_p: Path,
    raw: Path,
    repo_root: Path,
    server_version: str,
) -> int:
    """Run the fleet sizes in turn and write one row for each. Returns the exit code."""
    exit_code = 0
    baseline_ttft_p50: float | None = None
    baseline_tool_p50: float | None = None
    for n in n_seq:
        print(
            f"\n=== Real-Agent 4-Turn Stress: mode={args.mode} N={n} turns={args.turns} sb_cap={args.sandbox_ram_mb} MiB ===",
            flush=True,
        )
        run_info: dict[str, Any] = {}
        row = run_step_n(
            n_agents=n,
            turns_per_agent=args.turns,
            mode=args.mode,
            base_url=args.base_url,
            model=args.model,
            sandbox_ram_mb=args.sandbox_ram_mb,
            repos=repos,
            work_dir=Path(args.work_dir),
            phase_map_path=args.phase_map,
            phase_shm_path=args.phase_shm,
            io_gate_path=args.io_gate,
            nvme_mount=args.nvme_mount,
            use_priority=args.priority,
            salt_scope=args.salt_scope,
            target_rss_mb=args.target_rss_mb,
            idle_between_turns_s=args.idle_s,
            use_active_gate=not args.no_active_gate,
            sandbox_runtime=args.sandbox_runtime,
            pytest_bin=args.pytest_bin,
            run_info=run_info,
            run_record=args.run_record,
            budget_shm_path=args.budget_shm,
            elastic_total_ram_mb=args.elastic_total_ram_mb,
            elastic_kv_pinned_mb=args.elastic_kv_pinned_mb,
            elastic_min_sb_mb=args.elastic_min_sb_mb,
            elastic_slab_mb=args.elastic_slab_mb,
            elastic_trace_csv=(
                str(Path(args.elastic_trace_dir) / f"trace_{args.mode}_n{n}.csv")
                if args.elastic_trace_dir
                else ""
            ),
        )
        if baseline_ttft_p50 is None and row["ttft_p50_ms"] > 0:
            baseline_ttft_p50 = row["ttft_p50_ms"]
        if baseline_tool_p50 is None and row["tool_p50_ms"] > 0:
            baseline_tool_p50 = row["tool_p50_ms"]

        row["ttft_degradation_x"] = round(
            row["ttft_p50_ms"] / baseline_ttft_p50, 2
        ) if baseline_ttft_p50 else 1.0
        row["tool_degradation_x"] = round(
            row["tool_p50_ms"] / baseline_tool_p50, 2
        ) if baseline_tool_p50 else 1.0
        end_cause, stop_msg = cell_end_cause(
            row, n, args.max_ttft_p95_ms, args.max_step_s, run_info.get("error_causes", [])
        )
        row[END_CAUSE_COLUMN] = end_cause

        # The common columns first, then the metric columns with their old names.
        row = result_row(
            row,
            seed=args.seed,
            mode=args.mode,
            use_priority=args.priority,
            sandbox_runtime=args.sandbox_runtime,
            model=args.model,
            server=args.server,
            server_version=server_version,
            evict=args.evict,
            offload=not args.no_offload,
            salt_scope=args.salt_scope,
            target_rss_mb=args.target_rss_mb,
            idle_s=args.idle_s,
            run_info=run_info,
            repo_dir=repo_root,
            block=args.block,
        )
        print(json.dumps(row, indent=2), flush=True)
        # One line with what to read before the next, larger step.
        counters = run_info.get("counters", {})
        print(
            f"STEP N={n}: sb_ram_peak_mb={row['sb_ram_peak_mb']} cap_mb={row['sandbox_ram_cap_mb']} "
            f"oom_kills={row['oom_kills']} wake_failures={counters.get('wake_failures', '')} "
            f"wake_guard_holds={counters.get('wake_guard_holds', '')} errors={row['errors']} "
            f"end_cause={end_cause}",
            flush=True,
        )
        # No finished cell loses its row. A row that the results file refuses
        # (a leak pattern, another header) is kept as one file in the raw folder.
        try:
            append_row(out_p, row)
        except (ValueError, OSError) as exc:
            exit_code = EXIT_ROW_REFUSED
            try:
                kept = save_refused_row(raw, row, str(exc))
                print(f"ROW REFUSED at N={n}: {exc}. The row is kept in the raw folder as {kept.name}.", flush=True)
            except OSError as raw_exc:
                # The preflight checked the raw folder, so this is a fault that came later.
                # The row is in the console output above, which is the last copy.
                print(
                    f"ROW REFUSED at N={n}: {exc}. The raw folder cannot take it ({raw_exc.strerror}). "
                    "Its only copy is the JSON above this line.",
                    flush=True,
                )
        try:
            if row["dirty"]:
                save_patch(out_p.parent, repo_root)
            save_fc_config_copy(out_p.parent, run_info.get("fc_config", ""), run_info.get("fc_config_text", ""))
        except (ValueError, OSError) as exc:
            print(f"NOT SAVED beside the results at N={n}: {exc}", flush=True)
            exit_code = EXIT_ROW_REFUSED

        if end_cause == "harness_error":
            exit_code = EXIT_HARNESS_ERROR
        if end_cause != "target_reached":
            print(f"STOPPING {args.mode} ramp at N={n}: {stop_msg} [end_cause={end_cause}]", flush=True)
            break

    return exit_code


def cli() -> None:
    """The command line: run main() and end the process with its exit code."""
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if code >= 128:
        # Agent threads of an interrupted fleet may still wait on a reply. The
        # cleanup is done, so do not wait for them.
        os._exit(code)
    raise SystemExit(code)


if __name__ == "__main__":
    cli()
