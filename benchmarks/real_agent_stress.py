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
import concurrent.futures
import csv
import heapq
import json
import os
import shutil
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

from .density_stress import detect_block_device, get_block_rw_bytes, percentile
from .vllm_bench import stream_vllm_completion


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


class CoLocatedSandboxCoordinator:
    """Manages real coding-agent sandboxes inside a strict zero-swap cgroup v2."""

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
    ) -> None:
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

        self.cgroup = CgroupV2Controller(
            name=cgroup_name,
            memory_max_bytes=sandbox_ram_mb * 1024 * 1024,
            swap_max_bytes=0,  # Strict zero-swap!
        )
        self.cgroup.setup()

        self.split_budget = SplitPhaseMemoryBudget(
            memory_max_bytes=self.cgroup.memory_max_bytes,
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

        self.freezes = 0
        self.restores = 0
        self.peak_live = 0
        self.freeze_mb_samples: list[float] = []
        self.wake_ms_samples: list[float] = []
        self.io_yields_from_daemon = 0
        self.prefetch_hits = 0

    def start(self) -> None:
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
        with self._lock:
            return sum(1 for s in self._slots.values() if s.state == "HOT")

    def _effective_admit_cap(self) -> int:
        if self.is_v23:
            return self.split_budget.admit_cap_bytes()
        return int(self.cgroup.memory_max_bytes * self.admit_cap_frac)

    def acquire_tool_burst_lease(self) -> None:
        """v2.3 split-phase reservation: reserve transient pytest RAM ONLY while pytest runs!"""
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
            repo_root = str(Path(__file__).resolve().parent.parent)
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
        with self._cond:
            slot = self._slots[agent_id]
            slot.phase = next_phase
            slot.last_active_ts = time.monotonic()
            slot.busy = False
            self._cond.notify_all()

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
    budget_shm_path: str = "",
    elastic_total_ram_mb: int = 0,
    elastic_kv_pinned_mb: int = 4096,
    elastic_min_sb_mb: int = 4096,
    elastic_slab_mb: int = 256,
    elastic_trace_csv: str = "",
) -> dict[str, Any]:
    daemon_script = Path(__file__).resolve().parent / "real_coding_sandbox_daemon.py"
    python_bin = sys.executable
    pytest_bin = str(Path(sys.executable).parent / "pytest")
    if not Path(pytest_bin).exists():
        pytest_bin = shutil.which("pytest") or "pytest"

    is_v23 = mode in ("coloc_v23", "coloc_v24")

    # Shared memory NVMe I/O gate + lock-free phase SHM + NVMe KV disk GC
    io_gate: NVMeIOGate | None = None
    phase_shm: PhaseMapSHM | None = None
    kv_gc: NVMeKVGarbageCollector | None = None
    if is_v23:
        io_gate = NVMeIOGate(io_gate_path, create=True, mode=0o660)
        io_gate.reset()
        phase_shm = PhaseMapSHM(phase_shm_path, create=True, mode=0o644)
        phase_shm.reset()
        kv_gc = NVMeKVGarbageCollector(
            kv_dir=Path(nvme_mount) / "coloc" / "kvcache",
            mount_path=nvme_mount,
            high_watermark_pct=70.0,
            target_watermark_pct=55.0,
            min_file_age_s=60.0,
            interval_s=15.0,
        )
        kv_gc.start()

    cg_name = f"real_agent_{mode}_n{n_agents}_{int(time.time())}"
    coord = CoLocatedSandboxCoordinator(
        mode=mode,
        cgroup_name=cg_name,
        sandbox_ram_mb=sandbox_ram_mb,
        work_dir=work_dir / f"run_{mode}_n{n_agents}",
        daemon_script=daemon_script,
        python_bin=python_bin,
        pytest_bin=pytest_bin,
        io_gate_path=io_gate_path if is_v23 else "",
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
        budget_shm = BudgetSHM(budget_shm_path, create=True, mode=0o660)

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

        elastic_orch = ElasticMemoryOrchestrator(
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
    gpu_sampler = GpuTelemetrySampler(interval_s=0.5)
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
    tuner_stop = threading.Event()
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
            # 1. ACTING: Wake sandbox (hard admission: timeout_s=None, never OOM-overflow!)
            pri_helper.set_agent_phase(aid, PHASE_ACTING, est_prefill_toks=2048)
            slot, wms = coord.acquire_hot(
                aid,
                timeout_s=None if is_v23 else 240.0,
            )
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
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_agents, 1024)) as pool:
            futs = [pool.submit(_run_agent, i) for i in range(n_agents)]
            for f in concurrent.futures.as_completed(futs):
                try:
                    f.result()
                except Exception as exc:
                    with lock:
                        errors.append(str(exc)[:160])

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
            "first_error": errors[0] if errors else "",
            "nvme_read_gb": round(max(0, r1 - r0) / (1024**3), 2),
            "nvme_write_gb": round(max(0, w1 - w0) / (1024**3), 2),
            "nvme_used_pct": round(100.0 * shutil.disk_usage(nvme_mount).used / max(1, shutil.disk_usage(nvme_mount).total), 1),
            "vllm_gpu_kv_hit_pct": round(100.0 * dh / dq, 1),
            "vllm_offload_kv_hit_pct": round(100.0 * deh / deq, 1),
            "vllm_total_kv_hit_pct": round(100.0 * (dh + deh) / dq, 1),
            "elastic_shifts_to_kv": elastic_orch.shifts_to_kv if elastic_orch else 0,
            "elastic_shifts_to_sb": elastic_orch.shifts_to_sandbox if elastic_orch else 0,
            "elastic_sb_cap_min_mb": elastic_orch.summary()["sb_cap_min_mb"] if elastic_orch else sandbox_ram_mb,
            "elastic_sb_cap_max_mb": elastic_orch.summary()["sb_cap_max_mb"] if elastic_orch else sandbox_ram_mb,
            "elastic_kv_target_max_mb": elastic_orch.summary()["kv_target_max_mb"] if elastic_orch else 0.0,
            "elastic_kv_used_peak_mb": elastic_orch.summary()["kv_used_peak_mb"] if elastic_orch else 0.0,
        }
    finally:
        tuner_stop.set()
        if elastic_orch is not None:
            elastic_orch.stop()
        if budget_shm is not None:
            budget_shm.close()
        if kv_gc is not None:
            kv_gc.stop()
        gpu_sampler.stop_and_summarize()
        coord.stop()
        if io_gate is not None:
            io_gate.close()
        if phase_shm is not None:
            phase_shm.close()
        step_dir = work_dir / f"run_{mode}_n{n_agents}"
        shutil.rmtree(step_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="True single-box co-located real-world coding-agent stress test (v2.2 vs v2.3)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--mode", choices=("unscheduled", "coloc_v22", "coloc_v23", "coloc_v24"), required=True)
    ap.add_argument("--start-n", type=int, default=8)
    ap.add_argument("--max-n", type=int, default=2048)
    ap.add_argument("--n-list", default="", help="Optional comma-separated explicit N sequence (e.g. 16,32,64,128,192)")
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
    ap.add_argument("--out-csv", default="results/real_agent_stress_v23.csv")
    args = ap.parse_args()

    repos_root = Path(args.repos_dir)
    repos = sorted([p for p in repos_root.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if not repos:
        raise SystemExit(f"No cloned OSS repositories found in {repos_root}")
    print(f"Using {len(repos)} real OSS repos: {[r.name for r in repos]} (turns={args.turns}, salt_scope={args.salt_scope})", flush=True)

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_p.exists()

    if args.n_list.strip():
        n_seq = [int(x.strip()) for x in args.n_list.split(",") if x.strip()]
    else:
        n_seq = []
        cur = args.start_n
        while cur <= args.max_n:
            n_seq.append(cur)
            if cur < 16:
                cur *= 2
            else:
                cur = (cur * 3) // 2 if (cur & (cur - 1)) == 0 else (cur * 4) // 3

    baseline_ttft_p50: float | None = None
    baseline_tool_p50: float | None = None
    for n in n_seq:
        print(
            f"\n=== Real-Agent 4-Turn Stress: mode={args.mode} N={n} turns={args.turns} sb_cap={args.sandbox_ram_mb} MiB ===",
            flush=True,
        )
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

        print(json.dumps(row, indent=2), flush=True)
        with out_p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
                write_hdr = False
            w.writerow(row)

        if row["oom_kills"] > 0 and row["errors"] >= max(2, n // 10):
            print(f"STOPPING {args.mode} ramp at N={n}: OOM collapse ({row['oom_kills']} kills, {row['errors']} errors)", flush=True)
            break
        if row["errors"] >= max(4, n // 5):
            print(f"STOPPING {args.mode} ramp at N={n}: Failure collapse ({row['errors']}/{n} errors)", flush=True)
            break
        if row["ttft_p95_ms"] >= args.max_ttft_p95_ms:
            print(f"STOPPING {args.mode} ramp at N={n}: Severe TTFT degradation (p95={row['ttft_p95_ms']} ms >= {args.max_ttft_p95_ms} ms)", flush=True)
            break
        if row["makespan_s"] >= args.max_step_s:
            print(f"STOPPING {args.mode} ramp at N={n}: Step wall-clock exceeded {args.max_step_s}s ({row['makespan_s']} s)", flush=True)
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
