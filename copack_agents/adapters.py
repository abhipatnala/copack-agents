"""Platform- and engine-agnostic adapters for CoPack-Agents.

Provides two clean abstraction boundaries so CoPack's core (`BudgetSHM`, `PhaseMapSHM`,
`ElasticSlabPool`, `QueuePacingGate`, `ElasticMemoryOrchestrator`) is never locked to
a single inference engine or operating system:

1. `KVBackendAdapter`:
   - `VLLMAdapter`: vLLM 0.35.0+ (CUDA / ROCm / CPU) — injects `priority`, `cache_salt`,
     and `kv_transfer_params={"agent_id": agent_id}` so phase eviction & reaping work
     end-to-end through `copackd`.
   - `LlamaCppAdapter`: llama.cpp `llama-server` (Apple Silicon Metal / AMD Strix Halo /
     NVIDIA / CPU) — busy-aware slot affinity, race-free `action=erase`, `n_decoded` &
     `/metrics` scraping.
   - `SGLangAdapter`: SGLang RadixAttention server — proper higher-is-higher priority sign
     conversion by default (`low_priority_values_first=False`).
   - `GenericOpenAIAdapter`: MLX-LM, Ollama, or any OpenAI-compatible HTTP server.

2. `SandboxMemoryDriver`:
   - `LinuxCgroupV2Driver`: Strict Linux cgroup v2 `memory.max` + PSI + `swap.max=0` +
     non-reclaimable working-set accounting.
   - `PortablePosixDriver`: Native macOS / Apple Silicon & rootless POSIX driver using
     full process-tree RSS accounting (`proc_pid_rusage` / `/proc` across parent + all
     descendants), calibrated host memory pressure, and process-tree `SIGSTOP`/`SIGCONT`.
"""

from __future__ import annotations

import abc
import ctypes
import ctypes.util
import json
import logging
import os
import platform
import signal
import subprocess
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cgroup import CgroupSnapshot, CgroupV2Controller, read_proc_vmrss_bytes
from .rebalancer import SandboxPressure, VLLMMetricsSnapshot, scrape_vllm_metrics

log = logging.getLogger("copack_agents.adapters")

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_MAX_METRICS_BYTES = 4 * 1024 * 1024


def _urlopen_direct_if_local(req: str | urllib.request.Request, timeout: float) -> Any:
    """Bypass HTTP_PROXY env vars when contacting local loopback inference engines."""
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return _DIRECT_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


# ---------------------------------------------------------------------------
# Cross-platform process-tree RSS & host memory-pressure helpers (Linux + macOS)
# ---------------------------------------------------------------------------

_DARWIN_LIBSYSTEM: ctypes.CDLL | None = None
if platform.system() == "Darwin":
    try:
        _DARWIN_LIBSYSTEM = ctypes.CDLL(
            ctypes.util.find_library("System") or "/usr/lib/libSystem.B.dylib"
        )
    except Exception:
        _DARWIN_LIBSYSTEM = None


def read_pid_rss_bytes(pid: int) -> int:
    """Return physical resident bytes for a single `pid` on Linux (/proc) or macOS (proc_pid_rusage)."""
    if pid <= 0:
        return 0
    sys_name = platform.system()
    if sys_name == "Linux":
        return read_proc_vmrss_bytes(pid)
    if sys_name == "Darwin":
        if _DARWIN_LIBSYSTEM is not None:
            try:
                buf = (ctypes.c_uint64 * 64)()
                # RUSAGE_INFO_V2 = 2; ri_phys_footprint is uint64 at byte offset 72 (index 9)
                rc = _DARWIN_LIBSYSTEM.proc_pid_rusage(int(pid), 2, ctypes.byref(buf))
                if rc == 0 and buf[9] > 0:
                    return int(buf[9])
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(pid)],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            ).strip()
            if out.isdigit():
                return int(out) * 1024
        except Exception:
            return 0
    return 0


def _collect_process_children_map() -> dict[int, list[int]]:
    """Build parent_pid -> [child_pids] map in a single lightweight OS snapshot."""
    children: dict[int, list[int]] = {}
    sys_name = platform.system()
    if sys_name == "Linux":
        proc = Path("/proc")
        try:
            for entry in proc.iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                try:
                    stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                    rparen = stat_txt.rfind(")")
                    if rparen < 0:
                        continue
                    fields = stat_txt[rparen + 2 :].split()
                    if len(fields) >= 2:
                        ppid = int(fields[1])
                        children.setdefault(ppid, []).append(pid)
                except (OSError, ValueError):
                    continue
            return children
        except OSError:
            pass

    # Portable POSIX / macOS single `ps` snapshot
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid="],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        )
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                pid = int(parts[0])
                ppid = int(parts[1])
                children.setdefault(ppid, []).append(pid)
    except Exception:
        pass
    return children


def _darwin_child_pids(pid: int) -> list[int]:
    """Enumerate direct child PIDs on macOS in-process via libproc `proc_listchildpids`."""
    if _DARWIN_LIBSYSTEM is None or pid <= 0:
        return []
    try:
        cap = 128
        for _ in range(4):
            buf = (ctypes.c_int32 * cap)()
            rc = int(_DARWIN_LIBSYSTEM.proc_listchildpids(int(pid), buf, ctypes.sizeof(buf)))
            if rc <= 0:
                return []
            if rc < cap:
                return [int(buf[i]) for i in range(rc) if int(buf[i]) > 0]
            cap *= 4
        return [int(buf[i]) for i in range(min(rc, cap)) if int(buf[i]) > 0]
    except Exception:
        return []


def expand_pid_trees(root_pids: list[int]) -> set[int]:
    """Return the union of `root_pids` and all live descendant PIDs (handles Chromium/Playwright trees)."""
    if not root_pids:
        return set()
    sys_name = platform.system()
    if sys_name == "Darwin" and _DARWIN_LIBSYSTEM is not None:
        visited: set[int] = set()
        stack = [int(p) for p in root_pids if int(p) > 0]
        while stack:
            pid = stack.pop()
            if pid in visited:
                continue
            visited.add(pid)
            for child in _darwin_child_pids(pid):
                if child not in visited:
                    stack.append(child)
        return visited

    children_map = _collect_process_children_map()
    visited = set()
    stack = [int(p) for p in root_pids if int(p) > 0]
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        visited.add(pid)
        for child in children_map.get(pid, ()):
            if child not in visited:
                stack.append(child)
    return visited


def read_pid_tree_rss_bytes(root_pid: int) -> int:
    """Return summed physical footprint across `root_pid` and all its live descendant processes."""
    if root_pid <= 0:
        return 0
    return sum(read_pid_rss_bytes(p) for p in expand_pid_trees([root_pid]))


def read_host_memory_pressure_score() -> float:
    """Return normalized host memory pressure comparable to Linux PSI `some avg10`.

    - Linux: reads `/proc/pressure/memory` (`some avg10`) directly, or falls back to
      free-ratio heuristic from `/proc/meminfo`.
    - macOS: queries `kern.memorystatus_vm_pressure_level` (1=NORMAL->0.0, 2=WARN->0.6
      gentle advisory, 4=CRITICAL->5.0 urgent) so macOS WARN does not falsely wedge
      `proactive_psi_threshold=0.8` when reclaimable cache is abundant.
    """
    sys_name = platform.system()
    if sys_name == "Linux":
        psi = Path("/proc/pressure/memory")
        if psi.exists():
            try:
                for line in psi.read_text(encoding="utf-8").splitlines():
                    if line.startswith("some "):
                        for tok in line.split()[1:]:
                            if tok.startswith("avg10="):
                                return float(tok.split("=", 1)[1])
            except (OSError, ValueError):
                pass
        try:
            total = avail = 0
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
            if total > 0:
                used_frac = 1.0 - (avail / float(total))
                if used_frac >= 0.92:
                    return 5.0
                if used_frac >= 0.85:
                    return 1.5
        except (OSError, ValueError):
            pass
        return 0.0

    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            ).strip()
            lvl = int(out)
            if lvl >= 4:
                return 5.0
            if lvl >= 2:
                return 0.6
            return 0.0
        except Exception:
            return 0.0

    return 0.0


# ---------------------------------------------------------------------------
# 1. Inference Engine Adapters (`KVBackendAdapter`)
# ---------------------------------------------------------------------------


class KVBackendAdapter(abc.ABC):
    """Engine-agnostic interface between CoPack (`copackd` / orchestrator) and an LLM backend."""

    backend_name: str = "generic"

    def __init__(self, base_url: str, timeout_s: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    @abc.abstractmethod
    def scrape_metrics(self) -> VLLMMetricsSnapshot:
        """Return normalized queue & KV cache telemetry."""

    @abc.abstractmethod
    def prepare_request(
        self,
        agent_id: str,
        payload: dict[str, Any],
        priority: int | None = None,
        cache_salt: str | None = None,
        qos_class: str = "NORMAL",
    ) -> dict[str, Any]:
        """Inject engine-specific priority, prefix isolation, or slot affinity fields."""

    def on_agent_closed(self, agent_id: str) -> None:
        del agent_id

    def health(self) -> bool:
        try:
            with _urlopen_direct_if_local(f"{self.base_url}/health", timeout=self.timeout_s) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False


class VLLMAdapter(KVBackendAdapter):
    """Adapter for stock vLLM 0.35.0+ (CUDA, ROCm, or CPU builds)."""

    backend_name = "vllm"

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 2.0,
        inject_priority: bool = True,
        inject_cache_salt: bool = True,
        inject_kv_transfer_agent_id: bool = True,
    ) -> None:
        super().__init__(base_url, timeout_s=timeout_s)
        self.inject_priority = inject_priority
        self.inject_cache_salt = inject_cache_salt
        self.inject_kv_transfer_agent_id = inject_kv_transfer_agent_id

    def scrape_metrics(self) -> VLLMMetricsSnapshot:
        return scrape_vllm_metrics(self.base_url, timeout_s=self.timeout_s)

    def prepare_request(
        self,
        agent_id: str,
        payload: dict[str, Any],
        priority: int | None = None,
        cache_salt: str | None = None,
        qos_class: str = "NORMAL",
    ) -> dict[str, Any]:
        del qos_class
        out = dict(payload)
        if self.inject_priority and priority is not None:
            out["priority"] = int(priority)
        if self.inject_cache_salt and cache_salt:
            out["cache_salt"] = cache_salt
        # Wire agent_id through kv_transfer_params so VLLMPhaseAwareCachePolicy &
        # ElasticRAMSlabTierManager identify every chunk's owner for auto_belady & CLOSED reaping!
        if self.inject_kv_transfer_agent_id and agent_id:
            existing_kvp = out.get("kv_transfer_params")
            kvp = dict(existing_kvp) if isinstance(existing_kvp, dict) else {}
            kvp["agent_id"] = str(agent_id)
            out["kv_transfer_params"] = kvp
        return out


class LlamaCppAdapter(KVBackendAdapter):
    """Adapter for `llama.cpp` `llama-server` (Apple Silicon Metal, AMD Strix Halo, NVIDIA, CPU)."""

    backend_name = "llamacpp"

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 2.0,
        num_slots: int = 8,
        erase_on_close: bool = True,
    ) -> None:
        super().__init__(base_url, timeout_s=timeout_s)
        self.num_slots = max(1, int(num_slots))
        self.erase_on_close = erase_on_close
        self._lock = threading.Lock()
        self._agent_slot: dict[str, int] = {}
        self._slot_owners: dict[int, str] = {}
        self._busy_slots: set[int] = set()
        self._erasing_slots: set[int] = set()
        self._rr_cursor = 0

    def _assign_slot(self, agent_id: str) -> int:
        with self._lock:
            existing = self._agent_slot.get(agent_id)
            if existing is not None and existing not in self._erasing_slots:
                return existing
            # 1. Prefer an unowned, non-busy, non-erasing slot
            for sid in range(self.num_slots):
                if (
                    sid not in self._slot_owners
                    and sid not in self._busy_slots
                    and sid not in self._erasing_slots
                ):
                    self._agent_slot[agent_id] = sid
                    self._slot_owners[sid] = agent_id
                    return sid
            # 2. Round-robin among non-busy, non-erasing slots
            for _ in range(self.num_slots):
                sid = self._rr_cursor % self.num_slots
                self._rr_cursor += 1
                if sid in self._busy_slots or sid in self._erasing_slots:
                    continue
                prev_owner = self._slot_owners.get(sid)
                if prev_owner is not None:
                    self._agent_slot.pop(prev_owner, None)
                self._agent_slot[agent_id] = sid
                self._slot_owners[sid] = agent_id
                return sid
            # 3. Every slot is currently processing or erasing -> let llama-server auto-queue (-1)
            return -1

    def scrape_metrics(self) -> VLLMMetricsSnapshot:
        snap = VLLMMetricsSnapshot()
        try:
            with _urlopen_direct_if_local(f"{self.base_url}/slots", timeout=self.timeout_s) as resp:
                slots = json.loads(resp.read(_MAX_METRICS_BYTES).decode("utf-8", errors="ignore"))
        except Exception:
            return snap

        if isinstance(slots, list) and slots:
            busy_now: set[int] = set()
            running = 0
            used_ctx = 0
            total_ctx = 0
            for idx, s in enumerate(slots):
                if not isinstance(s, dict):
                    continue
                sid = int(s.get("id", idx))
                if s.get("is_processing") or s.get("state", 0) != 0:
                    running += 1
                    busy_now.add(sid)
                n_ctx = int(s.get("n_ctx", 0) or 0)
                total_ctx += n_ctx
                # Support both older `n_past` and newer `next_token: [{"n_decoded": ...}]` schemas
                n_past = int(s.get("n_past", 0) or s.get("n_decoded", 0) or 0)
                if n_past <= 0:
                    nt = s.get("next_token")
                    if isinstance(nt, list) and nt and isinstance(nt[0], dict):
                        n_past = int(nt[0].get("n_decoded", 0) or nt[0].get("n_past", 0) or 0)
                    elif isinstance(nt, dict):
                        n_past = int(nt.get("n_decoded", 0) or nt.get("n_past", 0) or 0)
                if n_past > 0 and n_ctx > 0:
                    used_ctx += min(n_ctx, n_past)
            with self._lock:
                self.num_slots = max(1, len(slots))
                self._busy_slots = busy_now
            snap.requests_running = float(running)
            if total_ctx > 0:
                snap.kv_usage_perc = min(1.0, used_ctx / float(total_ctx))

        # Best-effort Prometheus /metrics scrape for deferred waiting requests
        try:
            with _urlopen_direct_if_local(f"{self.base_url}/metrics", timeout=min(1.0, self.timeout_s)) as resp:
                text = resp.read(_MAX_METRICS_BYTES).decode("utf-8", errors="ignore")
            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) == 2 and parts[0].startswith("llamacpp:requests_deferred"):
                    try:
                        snap.requests_waiting += float(parts[1])
                    except ValueError:
                        pass
        except Exception:
            pass
        return snap

    def prepare_request(
        self,
        agent_id: str,
        payload: dict[str, Any],
        priority: int | None = None,
        cache_salt: str | None = None,
        qos_class: str = "NORMAL",
    ) -> dict[str, Any]:
        del priority, cache_salt, qos_class
        out = dict(payload)
        out.pop("priority", None)
        out.pop("cache_salt", None)
        out.pop("kv_transfer_params", None)
        out["cache_prompt"] = True
        out["id_slot"] = self._assign_slot(agent_id)
        return out

    def on_agent_closed(self, agent_id: str) -> None:
        sid_to_erase: int | None = None
        with self._lock:
            sid = self._agent_slot.pop(agent_id, None)
            if sid is not None and self._slot_owners.get(sid) == agent_id:
                if self.erase_on_close:
                    self._erasing_slots.add(sid)
                    sid_to_erase = sid
                else:
                    del self._slot_owners[sid]

        if sid_to_erase is not None:
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/slots/{sid_to_erase}?action=erase",
                    data=b"",
                    method="POST",
                )
                with _urlopen_direct_if_local(req, timeout=self.timeout_s):
                    pass
            except Exception:
                pass
            finally:
                with self._lock:
                    self._erasing_slots.discard(sid_to_erase)
                    if self._slot_owners.get(sid_to_erase) == agent_id:
                        del self._slot_owners[sid_to_erase]


class SGLangAdapter(KVBackendAdapter):
    """Adapter for SGLang RadixAttention HTTP server.

    Note: SGLang defaults to higher priority value = scheduled earlier
    (`low_priority_values_first=False`), the opposite of vLLM's lower-is-earlier
    convention. Set `low_priority_values_first=True` if launching SGLang with
    `--schedule-low-priority-values-first`.
    """

    backend_name = "sglang"

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 2.0,
        low_priority_values_first: bool = False,
    ) -> None:
        super().__init__(base_url, timeout_s=timeout_s)
        self.low_priority_values_first = bool(low_priority_values_first)

    def scrape_metrics(self) -> VLLMMetricsSnapshot:
        snap = VLLMMetricsSnapshot()
        try:
            with _urlopen_direct_if_local(f"{self.base_url}/metrics", timeout=self.timeout_s) as resp:
                text = resp.read(_MAX_METRICS_BYTES).decode("utf-8", errors="ignore")
        except Exception:
            return snap

        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            metric, val_s = parts[0], parts[1]
            try:
                val = float(val_s)
            except ValueError:
                continue
            if metric.startswith("sglang:num_running_reqs"):
                snap.requests_running += val
            elif metric.startswith("sglang:num_queue_reqs"):
                snap.requests_waiting += val
            elif metric.startswith("sglang:token_usage"):
                snap.kv_usage_perc = max(snap.kv_usage_perc, val)
        return snap

    def prepare_request(
        self,
        agent_id: str,
        payload: dict[str, Any],
        priority: int | None = None,
        cache_salt: str | None = None,
        qos_class: str = "NORMAL",
    ) -> dict[str, Any]:
        del agent_id, qos_class
        out = dict(payload)
        out.pop("kv_transfer_params", None)
        if priority is not None:
            p = int(priority)
            out["priority"] = p if self.low_priority_values_first else -p
        if cache_salt:
            out["cache_salt"] = cache_salt
        return out


class GenericOpenAIAdapter(KVBackendAdapter):
    """Fallback adapter for MLX-LM, Ollama, or any OpenAI-compatible HTTP server."""

    backend_name = "generic"

    def scrape_metrics(self) -> VLLMMetricsSnapshot:
        return VLLMMetricsSnapshot()

    def prepare_request(
        self,
        agent_id: str,
        payload: dict[str, Any],
        priority: int | None = None,
        cache_salt: str | None = None,
        qos_class: str = "NORMAL",
    ) -> dict[str, Any]:
        del agent_id, priority, cache_salt, qos_class
        out = dict(payload)
        out.pop("priority", None)
        out.pop("cache_salt", None)
        out.pop("kv_transfer_params", None)
        return out

    def health(self) -> bool:
        if super().health():
            return True
        try:
            with _urlopen_direct_if_local(f"{self.base_url}/v1/models", timeout=self.timeout_s) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False


def create_backend_adapter(
    backend_type: str,
    base_url: str,
    **kwargs: Any,
) -> KVBackendAdapter:
    kind = backend_type.strip().lower()
    if kind == "vllm":
        return VLLMAdapter(base_url, **kwargs)
    if kind in ("llamacpp", "llama.cpp", "llama_cpp", "llama-server"):
        return LlamaCppAdapter(base_url, **kwargs)
    if kind == "sglang":
        return SGLangAdapter(base_url, **kwargs)
    if kind in ("generic", "openai", "mlx", "ollama"):
        return GenericOpenAIAdapter(base_url, **kwargs)
    raise ValueError(
        f"Unsupported backend_type {backend_type!r}; expected vllm, llamacpp, sglang, or generic"
    )


# ---------------------------------------------------------------------------
# 2. Cross-Platform Sandbox Memory Drivers (`SandboxMemoryDriver`)
# ---------------------------------------------------------------------------


@dataclass
class SandboxMemorySnapshot:
    memory_current_bytes: int = 0
    memory_peak_bytes: int = 0
    memory_max_bytes: int = 0
    psi_some_avg10: float = 0.0
    psi_full_avg10: float = 0.0
    oom_kill_events: int = 0
    live_pids: int = 0


class SandboxMemoryDriver(abc.ABC):
    """OS-agnostic sandbox memory cap, RSS telemetry, and suspend/resume driver."""

    driver_name: str = "base"

    def __init__(self, name: str, memory_max_bytes: int) -> None:
        self.name = name
        self.memory_max_bytes = int(memory_max_bytes)

    @abc.abstractmethod
    def setup(self) -> None:
        """Initialize OS memory tracking / enforcement."""

    @abc.abstractmethod
    def add_pid(self, pid: int) -> None:
        """Attach a sandbox process PID to this memory group."""

    def remove_pid(self, pid: int) -> None:
        del pid

    @abc.abstractmethod
    def list_pids(self) -> list[int]:
        """List currently managed root PIDs."""

    @abc.abstractmethod
    def set_memory_max(self, limit_bytes: int) -> bool:
        """Update live memory ceiling (called by ElasticMemoryOrchestrator)."""

    @abc.abstractmethod
    def snapshot(self) -> SandboxMemorySnapshot:
        """Collect current working-set RSS, peak, pressure, and OOM counters."""

    def suspend_pid(self, pid: int) -> bool:
        ok = False
        for target in expand_pid_trees([pid]):
            try:
                os.kill(target, signal.SIGSTOP)
                ok = True
            except OSError:
                pass
        return ok

    def resume_pid(self, pid: int) -> bool:
        ok = False
        for target in expand_pid_trees([pid]):
            try:
                os.kill(target, signal.SIGCONT)
                ok = True
            except OSError:
                pass
        return ok

    def kill_all(self) -> None:
        for pid in expand_pid_trees(self.list_pids()):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def to_sandbox_pressure(
        self,
        inflight_bytes: int = 0,
        waiting_admitters: int = 0,
        freezes_total: int = 0,
        wake_p50_ms: float = 0.0,
    ) -> SandboxPressure:
        snap = self.snapshot()
        return SandboxPressure(
            memory_current_bytes=snap.memory_current_bytes,
            memory_max_bytes=snap.memory_max_bytes,
            inflight_bytes=inflight_bytes,
            psi_some_avg10=snap.psi_some_avg10,
            psi_full_avg10=snap.psi_full_avg10,
            waiting_admitters=waiting_admitters,
            live_count=snap.live_pids,
            freezes_total=freezes_total,
            wake_p50_ms=wake_p50_ms,
        )


class LinuxCgroupV2Driver(SandboxMemoryDriver):
    """Strict Linux cgroup v2 driver wrapping `CgroupV2Controller` (Tier A hard enforcement)."""

    driver_name = "linux_cgroup_v2"

    def __init__(
        self,
        name: str,
        memory_max_bytes: int,
        swap_max_bytes: int = 0,
        root: str | Path = "/sys/fs/cgroup",
        mock: bool = False,
    ) -> None:
        super().__init__(name, memory_max_bytes)
        self.controller = CgroupV2Controller(
            name=name,
            memory_max_bytes=memory_max_bytes,
            swap_max_bytes=swap_max_bytes,
            root=root,
            mock=mock,
        )

    def setup(self) -> None:
        self.controller.setup()

    def add_pid(self, pid: int) -> None:
        self.controller.add_pid(pid)

    def list_pids(self) -> list[int]:
        return self.controller.list_pids()

    def set_memory_max(self, limit_bytes: int) -> bool:
        ok = self.controller.set_memory_max(int(limit_bytes))
        if ok:
            self.memory_max_bytes = self.controller.memory_max_bytes
        return ok

    def snapshot(self) -> SandboxMemorySnapshot:
        cg: CgroupSnapshot = self.controller.snapshot()
        return SandboxMemorySnapshot(
            memory_current_bytes=cg.effective_working_bytes,
            memory_peak_bytes=cg.memory_peak_bytes,
            memory_max_bytes=self.memory_max_bytes,
            psi_some_avg10=cg.psi_some_avg10,
            psi_full_avg10=cg.psi_full_avg10,
            oom_kill_events=cg.oom_kill_events,
            live_pids=len(self.list_pids()),
        )

    def kill_all(self) -> None:
        self.controller.kill_all()


class PortablePosixDriver(SandboxMemoryDriver):
    """Cross-platform POSIX/macOS sandbox memory driver (Tier C advisory telemetry + tree SIGSTOP).

    Tracks live physical footprint across every managed root PID **and all of its child
    processes** (so multi-process browser/Playwright/Node/Python agent trees are accurately
    measured), reads calibrated host memory pressure, and suspends/resumes full process trees.
    """

    driver_name = "portable_posix"

    def __init__(self, name: str, memory_max_bytes: int) -> None:
        super().__init__(name, memory_max_bytes)
        self._lock = threading.Lock()
        self._pids: set[int] = set()
        self._peak_bytes = 0
        self._override_current_bytes: int | None = None
        self._override_pressure: float | None = None

    def setup(self) -> None:
        return None

    def add_pid(self, pid: int) -> None:
        if pid > 0:
            with self._lock:
                self._pids.add(int(pid))

    def remove_pid(self, pid: int) -> None:
        with self._lock:
            self._pids.discard(int(pid))

    def list_pids(self) -> list[int]:
        alive: list[int] = []
        dead: list[int] = []
        with self._lock:
            pids = list(self._pids)
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                dead.append(pid)
            except PermissionError:
                alive.append(pid)
        if dead:
            with self._lock:
                for pid in dead:
                    self._pids.discard(pid)
        return alive

    def set_memory_max(self, limit_bytes: int) -> bool:
        with self._lock:
            self.memory_max_bytes = max(0, int(limit_bytes))
        return True

    def set_synthetic_usage(self, current_bytes: int | None, pressure: float | None = None) -> None:
        """Optional hook for deterministic local tests."""
        with self._lock:
            self._override_current_bytes = current_bytes
            self._override_pressure = pressure
            if current_bytes is not None and current_bytes > self._peak_bytes:
                self._peak_bytes = current_bytes

    def snapshot(self) -> SandboxMemorySnapshot:
        alive_roots = self.list_pids()
        with self._lock:
            ov_cur = self._override_current_bytes
            ov_psi = self._override_pressure
            cap = self.memory_max_bytes

        if ov_cur is not None:
            cur_bytes = ov_cur
        else:
            all_pids = expand_pid_trees(alive_roots)
            cur_bytes = sum(read_pid_rss_bytes(pid) for pid in all_pids)

        with self._lock:
            if cur_bytes > self._peak_bytes:
                self._peak_bytes = cur_bytes
            peak = self._peak_bytes

        psi = ov_psi if ov_psi is not None else read_host_memory_pressure_score()
        if cap > 0 and cur_bytes > cap:
            psi = max(psi, 2.5)

        return SandboxMemorySnapshot(
            memory_current_bytes=cur_bytes,
            memory_peak_bytes=peak,
            memory_max_bytes=cap,
            psi_some_avg10=psi,
            psi_full_avg10=0.0,
            oom_kill_events=0,
            live_pids=len(alive_roots),
        )


def create_sandbox_driver(
    name: str,
    memory_max_bytes: int,
    driver: str = "auto",
    swap_max_bytes: int = 0,
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> SandboxMemoryDriver:
    kind = driver.strip().lower()
    if kind == "cgroup_v2":
        return LinuxCgroupV2Driver(
            name=name,
            memory_max_bytes=memory_max_bytes,
            swap_max_bytes=swap_max_bytes,
            root=cgroup_root,
        )
    if kind in ("posix", "portable", "macos"):
        return PortablePosixDriver(name=name, memory_max_bytes=memory_max_bytes)
    if kind == "auto":
        cg_root = Path(cgroup_root)
        if (
            platform.system() == "Linux"
            and (cg_root / "cgroup.controllers").exists()
            and os.access(str(cg_root), os.W_OK)
        ):
            return LinuxCgroupV2Driver(
                name=name,
                memory_max_bytes=memory_max_bytes,
                swap_max_bytes=swap_max_bytes,
                root=cg_root,
            )
        return PortablePosixDriver(name=name, memory_max_bytes=memory_max_bytes)
    raise ValueError(f"Unsupported sandbox driver {driver!r}; expected auto, cgroup_v2, or posix")
