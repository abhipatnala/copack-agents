"""Firecracker Elastic 3-State Lifecycle Coordinator.

Manages agent microVMs across steady states:
  COLD -> HOT -> TRIMMED -> FROZEN (plus ERROR on failed freeze)
with a BUSY lock guaranteeing an ACTING agent is never trimmed or frozen.

Key mechanisms:
  - Golden pre-booted snapshot (mem.golden + vmstate) with virtio-rng (/entropy)
    and private mount-namespace bind mounts for conflict-free vsock restore.
  - Pluggable paging backends:
      * "file": XFS reflink clone + post-turn POSIX_FADV_DONTNEED shadow-cache
                drop + pagemap_trim (MADV_PAGEOUT) clean-page trimming.
      * "uffd": Layered O_DIRECT userfaultfd pager (RO mem.golden + sparse RW
                mem.delta + 1-bit/page dirty.bm), exiting frozen VMs to 0 RAM.
  - Atomic in-flight admission reservation (_inflight_est_bytes) preventing
    zero-swap spawn races + continuous background reaper above high_wm_frac.
  - 1-slot tmpfs diff ring + sparse merge_diff + MS_SYNC bitmap + atomic vmstate.
  - Optional smart_mode optimizations:
      * PSI-aware adaptive watermark & EWMA live-RSS reservation sizing
      * Coalesced UFFD clustering + demand-first hot-set prefetching
      * In-cgroup buffered merge_diff (with fdatasync + POSIX_FADV_DONTNEED)
      * Break-even freeze guard + exponential anti-thrashing cooldown
      * Live coordinator + pager VmRSS telemetry
"""

from __future__ import annotations

import errno
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .active_set import AdmissionTimeoutError
from .cgroup import CgroupV2Controller, read_proc_vmrss_bytes
from .config import CoordinatorConfig, ensure_private_dir
from .io_gate import NVMeIOGate
from .phase_shm import PhaseMapSHM


class VMState(str, Enum):
    COLD = "COLD"
    HOT = "HOT"
    TRIMMED = "TRIMMED"
    FROZEN = "FROZEN"
    ERROR = "ERROR"


class AgentPhase(str, Enum):
    IDLE = "IDLE"
    THINKING = "THINKING"
    ACTING = "ACTING"
    CLOSED = "CLOSED"


class UnixHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection over a UNIX domain socket for Firecracker's REST API."""

    def __init__(self, uds_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._uds_path = uds_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._uds_path)
        self.sock = sock


def fc_api_request(
    api_sock: str | Path,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, str]:
    conn = UnixHTTPConnection(str(api_sock), timeout=timeout)
    try:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, raw
    finally:
        conn.close()


def wait_file(path: Path, proc: subprocess.Popen[bytes] | None, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Process {proc.pid} exited early ({proc.returncode}) waiting for {path}")
        time.sleep(0.005)
    raise TimeoutError(f"Timed out waiting for file {path}")


def vsock_rpc(vsock_uds: Path, port: int, cmd: str, timeout_s: float = 60.0) -> str:
    """Send one newline-delimited RPC command to Firecracker guest over AF_VSOCK UDS."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    try:
        sock.connect(str(vsock_uds))
        sock.sendall(f"CONNECT {port}\n".encode("ascii"))
        # Read CONNECT handshake line
        hdr = _recv_line(sock)
        if not hdr.startswith("OK"):
            raise RuntimeError(f"vsock CONNECT failed: {hdr!r}")
        sock.sendall(f"{cmd}\n".encode("utf-8"))
        return _recv_line(sock)
    finally:
        sock.close()


def _recv_line(sock: socket.socket) -> str:
    chunks: list[bytes] = []
    while True:
        b = sock.recv(4096)
        if not b:
            break
        nl = b.find(b"\n")
        if nl >= 0:
            chunks.append(b[:nl])
            break
        chunks.append(b)
    return b"".join(chunks).decode("utf-8", errors="replace").strip()


def wait_guest_ready(
    vsock_uds: Path,
    port: int,
    proc: subprocess.Popen[bytes] | None,
    timeout_s: float = 30.0,
) -> float:
    """Poll guest PING over vsock with fast early-exit detection. Returns ms elapsed."""
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"Firecracker pid {proc.pid} exited ({proc.returncode}) before guest ready"
            )
        if vsock_uds.exists():
            try:
                reply = vsock_rpc(vsock_uds, port, "PING", timeout_s=min(5.0, max(0.5, deadline - time.monotonic())))
                if reply == "PONG":
                    return (time.monotonic() - t0) * 1000.0
            except OSError as exc:
                last_err = exc
            except RuntimeError as exc:
                last_err = exc
        time.sleep(0.005)
    raise TimeoutError(f"Guest at {vsock_uds} failed PING within {timeout_s}s: {last_err}")


def drop_file_page_cache(path: Path) -> None:
    """Single non-blocking POSIX_FADV_DONTNEED syscall dropping shadow page cache."""
    if not hasattr(os, "posix_fadvise") or not path.exists():
        return
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


@dataclass
class AgentRecord:
    agent_id: str
    numeric_id: int
    tier_mb: int
    state: VMState = VMState.COLD
    phase: AgentPhase = AgentPhase.IDLE
    busy: bool = False
    has_snapshot: bool = False
    fc_proc: subprocess.Popen[bytes] | None = None
    uffd_proc: subprocess.Popen[bytes] | None = None
    fc_pid: int = 0
    uffd_pid: int = 0
    last_active_ts: float = 0.0
    last_state_change_ts: float = 0.0
    last_freeze_ts: float = 0.0
    recent_freeze_count: int = 0
    expected_idle_s: float = 10.0
    est_dirty_mb: float = 40.0
    last_turn_ms: float = 0.0
    # File paths for this agent
    snap_dir: Path = Path(".")
    sock_dir: Path = Path(".")
    vmstate_path: Path = Path(".")
    mem_full_path: Path = Path(".")     # File backend
    mem_delta_path: Path = Path(".")    # UFFD backend
    dirty_bm_path: Path = Path(".")     # UFFD backend
    hot_bm_path: Path = Path(".")       # v2.1 UFFD hot working-set bitmap
    uffd_sock_path: Path = Path(".")
    uffd_stats_path: Path = Path(".")
    api_sock_path: Path = Path(".")
    vsock_path: Path = Path(".")
    # Synchronization for pipelined merge completion
    merge_done: threading.Event = field(default_factory=lambda: _set_event())


def _set_event() -> threading.Event:
    ev = threading.Event()
    ev.set()
    return ev


@dataclass
class CoordinatorStats:
    forks: int = 0
    restores: int = 0
    trims: int = 0
    freezes: int = 0
    diffs_merged: int = 0
    diff_bytes_merged: int = 0
    shadow_drops: int = 0
    admit_waits: int = 0
    psi_backoffs: int = 0
    thrash_skips: int = 0
    breakeven_skips: int = 0
    errors: int = 0
    peak_live_vms: int = 0
    peak_coord_rss_mb: float = 0.0
    peak_uffd_total_rss_mb: float = 0.0
    uffd_coalesced_pages: int = 0
    uffd_prefetch_pages: int = 0
    uffd_zero_pages: int = 0
    uffd_io_gate_yields: int = 0
    merge_io_gate_yields: int = 0


class FCCoordinator:
    """Zero-swap Firecracker microVM density coordinator."""

    def __init__(
        self,
        cfg: CoordinatorConfig,
        io_gate: NVMeIOGate | None = None,
        phase_shm: PhaseMapSHM | None = None,
        mock_runtime: bool = False,
    ) -> None:
        self.cfg = cfg
        self.cfg.apply_smart_defaults()
        self.cfg.validate()
        self.mock_runtime = mock_runtime
        self.phase_shm = phase_shm

        self.paths = cfg.paths
        if not mock_runtime:
            self.paths.ensure_dirs()
        else:
            ensure_private_dir(self.paths.work_dir, 0o700)

        self.slot_dir = Path(self.paths.work_dir) / "slot"
        ensure_private_dir(self.slot_dir, 0o700)
        self.slot_vsock_path = self.slot_dir / "vsock.sock"

        self.cgroup = CgroupV2Controller(
            name=cfg.cgroup_name,
            memory_max_bytes=cfg.memory_max_mb * 1024 * 1024,
            swap_max_bytes=cfg.swap_max_mb * 1024 * 1024,
            mock=mock_runtime,
        )
        self.cgroup.setup()

        if io_gate is not None:
            self.io_gate = io_gate
            self._owns_gate = False
        elif cfg.enable_io_gate:
            self.io_gate = NVMeIOGate(self.paths.io_gate_path, create=True)
            self._owns_gate = True
        else:
            self.io_gate = None
            self._owns_gate = False

        self._lock = threading.RLock()
        self._admit_cond = threading.Condition(self._lock)
        self._diff_slot_lock = threading.Lock()
        self._agents: dict[str, AgentRecord] = {}
        self._tracked_pids: set[int] = set()
        self._golden_paths: dict[int, tuple[Path, Path]] = {}  # tier_mb -> (vmstate, mem.golden)

        # Atomic in-flight reservation & adaptive telemetry
        self._inflight_est_bytes: int = 0
        self._waiting_admitters: int = 0
        self._max_waiting_reserve: int = 0
        self._rss_ewma_bytes: float = cfg.inflight_reserve_mb * 1024.0 * 1024.0
        self._current_wm_frac: float = cfg.high_wm_frac
        self._mock_vm_rss_bytes: dict[str, int] = {}

        self.stats = CoordinatorStats()
        self._stop_event = threading.Event()
        self._reaper_thread: threading.Thread | None = None

        # Resolved helper binary paths
        bin_dir = Path(self.paths.bin_dir)
        self.uffd_bin = str(bin_dir / "uffd_daemon")
        self.merge_bin = str(bin_dir / "merge_diff")
        self.trim_bin = str(bin_dir / "pagemap_trim")

    # --- Lifecycle management ---

    def start(self) -> None:
        self._stop_event.clear()
        if self._reaper_thread is None or not self._reaper_thread.is_alive():
            self._reaper_thread = threading.Thread(
                target=self._reaper_loop, name="fc-reaper", daemon=True
            )
            self._reaper_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._admit_cond:
            self._admit_cond.notify_all()
        if self._reaper_thread is not None:
            self._reaper_thread.join(timeout=5.0)
            self._reaper_thread = None
        self.shutdown_tracked_vms()
        if self._owns_gate and self.io_gate is not None:
            self.io_gate.close()

    def shutdown_tracked_vms(self) -> None:
        """Kill ONLY tracked Firecracker / uffd_daemon PIDs by default (§3.5 hygiene)."""
        with self._lock:
            pids = list(self._tracked_pids)
            self._tracked_pids.clear()
            for rec in self._agents.values():
                self._terminate_rec_procs_unlocked(rec)
        for pid in pids:
            if pid > 0:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        # Clean diff slot file if left over
        try:
            p = Path(self.paths.diff_ring_path)
            if p.exists():
                p.unlink()
        except OSError:
            pass

    def _terminate_rec_procs_unlocked(self, rec: AgentRecord) -> None:
        for proc_attr, pid_attr in (("fc_proc", "fc_pid"), ("uffd_proc", "uffd_pid")):
            proc = getattr(rec, proc_attr)
            pid = getattr(rec, pid_attr)
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.4)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=1.0)
                except OSError:
                    pass
                setattr(rec, proc_attr, None)
            if pid > 0:
                self._tracked_pids.discard(pid)
                setattr(rec, pid_attr, 0)

    # --- Golden snapshot builder ---

    def register_golden_snapshot(
        self, tier_mb: int, vmstate_path: str | Path, mem_golden_path: str | Path
    ) -> None:
        self._golden_paths[tier_mb] = (Path(vmstate_path), Path(mem_golden_path))

    def build_golden_snapshot(
        self,
        tier_mb: int,
        guest_init_cmds: list[str] | None = None,
        force: bool = False,
    ) -> tuple[Path, Path]:
        """Boot one pre-warmed golden VM with virtio-rng + dirty tracking, snapshot & exit."""
        gdir = ensure_private_dir(Path(self.paths.golden_dir) / f"tier_{tier_mb}m", 0o700)
        vmstate = gdir / "vmstate"
        mem_golden = gdir / "mem.golden"

        if not force and vmstate.exists() and mem_golden.exists():
            self._golden_paths[tier_mb] = (vmstate, mem_golden)
            return vmstate, mem_golden

        if self.mock_runtime:
            vmstate.write_bytes(b"MOCK_VMSTATE")
            mem_golden.write_bytes(b"\x00" * 4096)
            self._golden_paths[tier_mb] = (vmstate, mem_golden)
            return vmstate, mem_golden

        sock_dir = ensure_private_dir(Path(self.paths.sockets_dir) / f"golden_{tier_mb}", 0o700)
        api_sock = sock_dir / "api.sock"
        vsock = sock_dir / "vsock.sock"
        for p in (api_sock, vsock):
            if p.exists():
                p.unlink()

        proc = self._spawn_firecracker(sock_dir, api_sock)
        try:
            wait_file(api_sock, proc, timeout_s=10.0)
            self._fc_ok(
                api_sock,
                "PUT",
                "/boot-source",
                {
                    "kernel_image_path": self.paths.kernel_path,
                    "boot_args": "console=ttyS0 reboot=k panic=1 pci=off quiet init=/sbin/init",
                },
            )
            self._fc_ok(
                api_sock,
                "PUT",
                "/drives/rootfs",
                {
                    "drive_id": "rootfs",
                    "path_on_host": self.paths.rootfs_path,
                    "is_root_device": True,
                    "is_read_only": True,
                },
            )
            self._fc_ok(
                api_sock,
                "PUT",
                "/machine-config",
                {
                    "vcpu_count": self.cfg.vcpu_count,
                    "mem_size_mib": tier_mb,
                    "track_dirty_pages": True,
                },
            )
            # virtio-rng so concurrent golden forks produce distinct getrandom() outputs
            self._fc_ok(api_sock, "PUT", "/entropy", {})
            self._fc_ok(
                api_sock,
                "PUT",
                "/vsock",
                {"guest_cid": 3, "uds_path": str(self.slot_vsock_path)},
            )
            self._fc_ok(api_sock, "PUT", "/actions", {"action_type": "InstanceStart"})

            wait_guest_ready(vsock, self.cfg.vsock_port, proc, timeout_s=30.0)
            for cmd in guest_init_cmds or []:
                reply = vsock_rpc(vsock, self.cfg.vsock_port, cmd, timeout_s=60.0)
                if reply.startswith("ERR") or reply.startswith("FAIL"):
                    raise RuntimeError(f"Golden init cmd {cmd!r} failed: {reply!r}")

            self._fc_ok(api_sock, "PATCH", "/vm", {"state": "Paused"})
            self._fc_ok(
                api_sock,
                "PUT",
                "/snapshot/create",
                {
                    "snapshot_type": "Full",
                    "snapshot_path": str(vmstate),
                    "mem_file_path": str(mem_golden),
                },
            )
        finally:
            self._kill_proc(proc)
            self._tracked_pids.discard(proc.pid)

        os.chmod(vmstate, 0o600)
        os.chmod(mem_golden, 0o600)
        drop_file_page_cache(mem_golden)
        self._golden_paths[tier_mb] = (vmstate, mem_golden)
        return vmstate, mem_golden

    # --- Agent registration & lifecycle operations ---

    def register_agent(self, agent_id: str, numeric_id: int, tier_mb: int | None = None) -> AgentRecord:
        tmb = tier_mb or self.cfg.guest_mem_mb
        snap_dir = ensure_private_dir(Path(self.paths.snapshots_dir) / agent_id, 0o700)
        sock_dir = ensure_private_dir(Path(self.paths.sockets_dir) / agent_id, 0o700)
        rec = AgentRecord(
            agent_id=agent_id,
            numeric_id=numeric_id,
            tier_mb=tmb,
            snap_dir=snap_dir,
            sock_dir=sock_dir,
            vmstate_path=snap_dir / "vmstate",
            mem_full_path=snap_dir / "mem.full",
            mem_delta_path=snap_dir / "mem.delta",
            dirty_bm_path=snap_dir / "dirty.bm",
            hot_bm_path=snap_dir / "hot.bm",
            uffd_sock_path=sock_dir / "uffd.sock",
            uffd_stats_path=snap_dir / "uffd_stats.json",
            api_sock_path=sock_dir / "api.sock",
            vsock_path=sock_dir / "vsock.sock",
            last_active_ts=time.monotonic(),
            last_state_change_ts=time.monotonic(),
        )
        with self._lock:
            self._agents[agent_id] = rec
        return rec

    def _emit_phase_shm(self, agent_id: str, phase: AgentPhase, expected_tool_s: float = 3.0) -> None:
        if self.phase_shm is not None:
            try:
                self.phase_shm.set_agent(
                    agent_id=agent_id,
                    phase=phase.value,
                    ts=time.monotonic(),
                    expected_tool_s=expected_tool_s,
                )
            except Exception:
                pass

    def set_phase(self, agent_id: str, phase: AgentPhase, expected_idle_s: float = 10.0) -> None:
        with self._lock:
            rec = self._agents.get(agent_id)
            if rec is None:
                return
            rec.phase = phase
            rec.expected_idle_s = max(0.2, expected_idle_s)
            if phase == AgentPhase.ACTING:
                rec.last_active_ts = time.monotonic()
        self._emit_phase_shm(agent_id, phase)

    def destroy_agent(self, agent_id: str) -> None:
        """Terminate an agent's sandbox and emit authoritative PHASE_CLOSED to phase_shm."""
        with self._admit_cond:
            rec = self._agents.get(agent_id)
            if rec is not None:
                self._terminate_rec_procs_unlocked(rec)
                rec.state = VMState.COLD
                rec.phase = AgentPhase.CLOSED
                rec.busy = False
                rec.last_state_change_ts = time.monotonic()
                if self.mock_runtime:
                    self._mock_vm_rss_bytes.pop(agent_id, None)
                    self._sync_mock_cgroup()
                self._admit_cond.notify_all()
        self._emit_phase_shm(agent_id, AgentPhase.CLOSED)

    def acquire_hot(self, agent_id: str, timeout_s: float = 60.0) -> tuple[AgentRecord, float]:
        """Ensure agent VM is running and marked BUSY. Returns (record, wake_ms)."""
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        with self._admit_cond:
            rec = self._agents[agent_id]
            # Wait for any in-progress trim/freeze by the background reaper to finish!
            while rec.busy:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Agent {agent_id} stayed BUSY past {timeout_s}s")
                self._admit_cond.wait(timeout=min(0.02, rem))
            if rec.state == VMState.ERROR:
                raise RuntimeError(f"Agent {agent_id} is in ERROR state after a failed freeze")
            rec.busy = True
            rec.phase = AgentPhase.ACTING
            rec.last_active_ts = time.monotonic()
            state = rec.state
            merge_ev = rec.merge_done
        self._emit_phase_shm(agent_id, AgentPhase.ACTING)

        if state in (VMState.HOT, VMState.TRIMMED):
            with self._lock:
                rec.state = VMState.HOT
            return rec, (time.monotonic() - t0) * 1000.0

        # Wait if a pipelined merge for THIS agent is still finalizing
        if not merge_ev.wait(timeout=timeout_s):
            with self._admit_cond:
                rec.busy = False
                self._admit_cond.notify_all()
            raise TimeoutError(f"Agent {agent_id} merge did not complete within {timeout_s}s")

        # Admission control with atomic in-flight reservation (zero-swap safe!)
        reserved = self._reserve_admission(timeout_s=timeout_s)
        try:
            if state == VMState.COLD:
                self._fork_from_golden(rec)
            else:
                self._restore_frozen(rec)
            wake_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                rec.state = VMState.HOT
                rec.last_state_change_ts = time.monotonic()
                live = self.live_vm_count()
                if live > self.stats.peak_live_vms:
                    self.stats.peak_live_vms = live
            self._update_rss_ewma(rec)
            return rec, wake_ms
        except Exception:
            with self._admit_cond:
                rec.busy = False
                self.stats.errors += 1
                self._admit_cond.notify_all()
            raise
        finally:
            self._release_admission(reserved)

    def release_after_turn(
        self,
        agent_id: str,
        next_phase: AgentPhase = AgentPhase.IDLE,
        expected_idle_s: float = 10.0,
        dirty_mb_hint: float | None = None,
    ) -> None:
        """Release BUSY lock after tool finishes; drop File shadow page cache immediately."""
        with self._lock:
            rec = self._agents[agent_id]
            rec.phase = next_phase
            rec.expected_idle_s = max(0.2, expected_idle_s)
            if dirty_mb_hint is not None:
                rec.est_dirty_mb = 0.6 * dirty_mb_hint + 0.4 * rec.est_dirty_mb
            rec.last_active_ts = time.monotonic()
            backend = self.cfg.backend
            drop_shadow = self.cfg.drop_shadow_cache
            mem_full = rec.mem_full_path
            rec.busy = False
            self._admit_cond.notify_all()
        self._emit_phase_shm(agent_id, next_phase)

        # File backend breakthrough: 1-syscall non-blocking shadow-cache drop (-46 to -55% RAM)
        if not self.mock_runtime and backend == "file" and drop_shadow and mem_full.exists():
            try:
                drop_file_page_cache(mem_full)
                with self._lock:
                    self.stats.shadow_drops += 1
            except OSError:
                pass

    def run_guest_cmd(self, agent_id: str, cmd: str, timeout_s: float = 60.0) -> str:
        with self._lock:
            rec = self._agents[agent_id]
        if self.mock_runtime:
            if cmd.startswith("TOUCH "):
                parts = cmd.split()
                mb = float(parts[1]) if len(parts) > 1 else 36.5
                self._mock_vm_rss_bytes[agent_id] = int((45.0 + mb) * 1024 * 1024)
                self._sync_mock_cgroup()
                return "OK 2 9344"
            if cmd.startswith("VERIFY"):
                return f"OK 9344 9344 {rec.numeric_id}"
            if cmd == "PING":
                return "PONG"
            if cmd == "RNG":
                return f"RNG {os.urandom(16).hex()}"
            return "OK"
        return vsock_rpc(rec.vsock_path, self.cfg.vsock_port, cmd, timeout_s=timeout_s)

    # --- Admission Control & Continuous Background Reaper ---

    def _effective_high_wm_frac(self) -> float:
        if not self.cfg.adaptive_watermark:
            return self.cfg.high_wm_frac
        # Burst-headroom guard: ALWAYS keep >= 10 concurrent burst restore slots
        # below admit_cap_frac so concurrent spawns never stall waiting on the reaper!
        # On a 5 GiB cap this holds ~0.72-0.74; on a 64-96 GiB box it scales to ~0.86-0.90.
        burst_reserve_bytes = 10.0 * max(self._rss_ewma_bytes, 64.0 * 1024 * 1024)
        burst_frac = burst_reserve_bytes / max(1.0, float(self.cgroup.memory_max_bytes))
        max_safe_wm = max(
            self.cfg.high_wm_frac,
            min(self.cfg.smart_max_wm_frac, self.cfg.admit_cap_frac - burst_frac),
        )
        snap = self.cgroup.snapshot()
        if snap.psi_some_avg10 >= self.cfg.psi_backoff_threshold_avg10:
            self._current_wm_frac = max(
                self.cfg.high_wm_frac, self._current_wm_frac - 0.04
            )
            with self._lock:
                self.stats.psi_backoffs += 1
        elif snap.psi_some_avg10 < 0.25:
            self._current_wm_frac = min(max_safe_wm, self._current_wm_frac + 0.01)
        if self._current_wm_frac > max_safe_wm:
            self._current_wm_frac = max_safe_wm
        return self._current_wm_frac

    def _compute_reserve_bytes(self) -> int:
        if self.cfg.smart_mode:
            # Scale reservation cap with configured guest_mem_mb so 1-4 GiB browser/container
            # sandboxes are not artificially clamped to 140 MiB.
            lo = 48 * 1024 * 1024
            hi = max(140 * 1024 * 1024, int(self.cfg.guest_mem_mb * 1024 * 1024 * 0.90))
            return int(max(lo, min(hi, self._rss_ewma_bytes * 1.15)))
        return int(self.cfg.inflight_reserve_mb * 1024 * 1024)

    def _reserve_admission(self, timeout_s: float | None) -> int:
        # When swap_max_mb > 0 and reaper is not running (plain Linux swap baseline),
        # never gate admission — let Linux swap overcommit directly inside cgroup v2.
        if self.cfg.swap_max_mb > 0 and (
            self._reaper_thread is None or not self._reaper_thread.is_alive()
        ):
            return 0
        reserve = self._compute_reserve_bytes()
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None

        with self._admit_cond:
            self._waiting_admitters += 1
            if reserve > self._max_waiting_reserve:
                self._max_waiting_reserve = reserve
            try:
                while True:
                    # Re-read memory_max_bytes dynamically so elastic RAM growth/shrink
                    # takes effect immediately on blocked admission waiters.
                    cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
                    cur = self.cgroup.read_effective_memory_bytes()
                    if (
                        cur + self._inflight_est_bytes + reserve <= cap_bytes
                        or (self.live_vm_count() == 0 and self._inflight_est_bytes == 0)
                    ):
                        self._inflight_est_bytes += reserve
                        return reserve

                    self.stats.admit_waits += 1
                    self._admit_cond.notify_all()
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            # v2.3 HARD ADMISSION INVARIANT: never bypass cap_bytes into an OOM spawn!
                            raise AdmissionTimeoutError(
                                f"Hard admission cap ({cap_bytes // (1024*1024)} MiB) stayed full for {timeout_s}s"
                            )
                        wait_s = min(0.05, rem)
                    else:
                        wait_s = 0.05
                    self._admit_cond.wait(timeout=wait_s)
            finally:
                self._waiting_admitters = max(0, self._waiting_admitters - 1)
                if self._waiting_admitters == 0:
                    self._max_waiting_reserve = 0

    def _release_admission(self, reserved: int) -> None:
        with self._admit_cond:
            self._inflight_est_bytes = max(0, self._inflight_est_bytes - reserved)
            self._admit_cond.notify_all()

    def _reaper_needs_reclaim(self, wm_bytes: int, cap_bytes: int) -> bool:
        cur = self.cgroup.read_effective_memory_bytes()
        with self._lock:
            inflight = self._inflight_est_bytes
            waiting = self._waiting_admitters
            max_wait_res = self._max_waiting_reserve
        if (cur + inflight) > wm_bytes:
            return True
        if waiting > 0 and (cur + inflight + max_wait_res) > cap_bytes:
            return True
        return False

    def _reaper_loop(self) -> None:
        while not self._stop_event.is_set():
            cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
            wm_frac = self._effective_high_wm_frac()
            wm_bytes = int(self.cgroup.memory_max_bytes * wm_frac)

            # Continuous draining while above high watermark OR while any admitter is blocked!
            reclaimed_any = False
            while not self._stop_event.is_set() and self._reaper_needs_reclaim(wm_bytes, cap_bytes):
                with self._lock:
                    urgent = self._waiting_admitters > 0
                if not self._reclaim_one_victim(emergency=urgent):
                    break
                reclaimed_any = True
                with self._admit_cond:
                    self._admit_cond.notify_all()
                cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
                wm_bytes = int(self.cgroup.memory_max_bytes * self._effective_high_wm_frac())

            self._sample_overhead_rss()
            if not reclaimed_any:
                with self._admit_cond:
                    self._admit_cond.wait(timeout=0.025)

    def prepare_shrink_to(self, target_bytes: int, timeout_s: float = 5.0) -> bool:
        """Two-phase elastic shrink hook: reclaim clean page cache, then freeze idle VMs."""
        safe_ceiling = int(target_bytes * min(self.cfg.admit_cap_frac, 0.88))
        # First drop clean inactive file cache without disturbing live sandboxes.
        cur_raw = self.cgroup.read_memory_current()
        if cur_raw > safe_ceiling:
            self.cgroup.reclaim_clean_cache(cur_raw - safe_ceiling)
        deadline = time.monotonic() + max(0.05, timeout_s)
        while time.monotonic() < deadline:
            cur = self.cgroup.read_effective_memory_bytes()
            with self._lock:
                inflight = self._inflight_est_bytes
            if (cur + inflight) <= safe_ceiling:
                return True
            if not self._reclaim_one_victim(emergency=True):
                break
        cur = self.cgroup.read_effective_memory_bytes()
        with self._lock:
            inflight = self._inflight_est_bytes
        return (cur + inflight) <= safe_ceiling

    def apply_memory_cap(self, new_bytes: int) -> bool:
        """Apply a new dynamic sandbox memory.max and immediately wake blocked admitters."""
        with self._admit_cond:
            ok = self.cgroup.set_memory_max(int(new_bytes))
            self._admit_cond.notify_all()
            return ok

    def pressure_snapshot(self) -> dict[str, Any]:
        """Export live observable sandbox memory pressure for ElasticMemoryOrchestrator."""
        snap = self.cgroup.snapshot()
        with self._lock:
            wakes = sorted(self.stats.wake_latencies_ms[-128:]) if hasattr(self.stats, "wake_latencies_ms") else []
            wake_p50 = wakes[len(wakes) // 2] if wakes else 0.0
            live = self.live_vm_count()
            avg_sb = int(self._rss_ewma_bytes) if self._rss_ewma_bytes > 0 else (
                snap.effective_working_bytes // live if live > 0 else 128 * 1024 * 1024
            )
            return {
                "memory_current_bytes": snap.effective_working_bytes,
                "memory_raw_bytes": snap.memory_current_bytes,
                "memory_max_bytes": self.cgroup.memory_max_bytes,
                "inflight_bytes": self._inflight_est_bytes,
                "psi_some_avg10": snap.psi_some_avg10,
                "psi_full_avg10": snap.psi_full_avg10,
                "waiting_admitters": self._waiting_admitters,
                "live_count": live,
                "freezes_total": self.stats.freezes,
                "wake_p50_ms": wake_p50,
                "avg_sandbox_bytes": avg_sb,
            }

    def _pick_victim_unlocked(self, emergency: bool) -> tuple[AgentRecord | None, str]:
        """Select cheapest non-busy victim. Returns (record, action='trim'|'freeze')."""
        now = time.monotonic()
        candidates: list[tuple[float, AgentRecord, str]] = []

        for rec in self._agents.values():
            if rec.busy or rec.state not in (VMState.HOT, VMState.TRIMMED):
                continue

            age = now - rec.last_active_ts
            # Honor cooldown + exponential backoff on repeated freezes within thrash window
            eff_cooldown = self.cfg.cooldown_s
            if self.cfg.smart_mode and rec.recent_freeze_count >= 2:
                if (now - rec.last_freeze_ts) < self.cfg.thrash_window_s:
                    eff_cooldown = min(4.0, self.cfg.cooldown_s * (2 ** min(3, rec.recent_freeze_count - 1)))
            if not emergency and age < eff_cooldown:
                continue

            # File backend prefers zero-write MADV_PAGEOUT trim before full freeze
            if self.cfg.backend == "file" and rec.state == VMState.HOT:
                action = "trim"
            else:
                action = "freeze"

            # Break-even skip on smart_mode when expected wait < save+restore (~0.25s)
            if (
                self.cfg.smart_mode
                and not emergency
                and action == "freeze"
                and rec.phase == AgentPhase.THINKING
                and rec.expected_idle_s < 0.35
            ):
                self.stats.breakeven_skips += 1
                continue

            # Lower score = better victim (IDLE first, lowest dirty / expected_idle ratio)
            phase_mult = 1.0 if rec.phase == AgentPhase.IDLE else 3.0
            trim_bonus = 0.25 if action == "trim" else 1.0
            score = (
                phase_mult
                * trim_bonus
                * (max(1.0, rec.est_dirty_mb) / max(0.5, rec.expected_idle_s + age))
            )
            candidates.append((score, rec, action))

        if not candidates:
            return None, ""
        candidates.sort(key=lambda x: x[0])
        _, best_rec, best_action = candidates[0]
        return best_rec, best_action

    def _reclaim_one_victim(self, emergency: bool) -> bool:
        with self._lock:
            rec, action = self._pick_victim_unlocked(emergency=emergency)
            if rec is None:
                return False
            # Lock victim BUSY during trim or freeze so no wake races with it
            rec.busy = True

        try:
            if action == "trim":
                self._trim_vm(rec)
                with self._lock:
                    rec.state = VMState.TRIMMED
                    rec.last_state_change_ts = time.monotonic()
                    self.stats.trims += 1
            else:
                self._freeze_vm(rec)
                now = time.monotonic()
                with self._lock:
                    if (now - rec.last_freeze_ts) < self.cfg.thrash_window_s:
                        rec.recent_freeze_count += 1
                    else:
                        rec.recent_freeze_count = 1
                    rec.last_freeze_ts = now
                    rec.state = VMState.FROZEN
                    rec.last_state_change_ts = now
                    self.stats.freezes += 1
            return True
        except Exception:
            with self._lock:
                self.stats.errors += 1
            return False
        finally:
            with self._lock:
                rec.busy = False
                self._admit_cond.notify_all()

    # --- Concrete Fork / Restore / Trim / Freeze operations ---

    def _fork_from_golden(self, rec: AgentRecord) -> None:
        if rec.tier_mb not in self._golden_paths:
            raise RuntimeError(f"No golden snapshot registered for tier {rec.tier_mb} MiB")
        g_vmstate, g_mem = self._golden_paths[rec.tier_mb]

        if self.mock_runtime:
            rec.has_snapshot = True
            self._mock_vm_rss_bytes[rec.agent_id] = 64 * 1024 * 1024
            self._sync_mock_cgroup()
            with self._lock:
                self.stats.forks += 1
            return

        # Copy tiny vmstate (~20 KiB) per agent
        shutil.copy2(g_vmstate, rec.vmstate_path)
        os.chmod(rec.vmstate_path, 0o600)

        if self.cfg.backend == "file":
            if self.cfg.share_golden_file:
                # No-freeze swap baseline: share single read-only mem.golden inode
                # via MAP_PRIVATE so Linux page cache shares clean base pages across VMs.
                rec.mem_full_path = g_mem
            else:
                # Zero-copy XFS reflink clone of mem.golden -> mem.full
                cp = subprocess.run(
                    ["cp", "--reflink=auto", str(g_mem), str(rec.mem_full_path)],
                    capture_output=True,
                    check=False,
                )
                if cp.returncode != 0:
                    raise RuntimeError(f"reflink copy failed: {cp.stderr.decode()}")
                os.chmod(rec.mem_full_path, 0o600)
        else:
            # Layered UFFD: sparse empty mem.delta + zero dirty.bm
            g_size = g_mem.stat().st_size
            with open(rec.mem_delta_path, "wb") as f:
                f.truncate(g_size)
            os.chmod(rec.mem_delta_path, 0o600)
            bm_bytes = ((g_size + 4095) // 4096 + 7) // 8
            with open(rec.dirty_bm_path, "wb") as f:
                f.truncate(bm_bytes)
            os.chmod(rec.dirty_bm_path, 0o600)

        rec.has_snapshot = True
        self._launch_and_load_snapshot(rec, g_mem)
        with self._lock:
            self.stats.forks += 1

    def _restore_frozen(self, rec: AgentRecord) -> None:
        if rec.tier_mb not in self._golden_paths:
            raise RuntimeError(f"No golden snapshot registered for tier {rec.tier_mb} MiB")
        _, g_mem = self._golden_paths[rec.tier_mb]

        if self.mock_runtime:
            self._mock_vm_rss_bytes[rec.agent_id] = int((45.0 + rec.est_dirty_mb) * 1024 * 1024)
            self._sync_mock_cgroup()
            with self._lock:
                self.stats.restores += 1
            return

        self._launch_and_load_snapshot(rec, g_mem)
        with self._lock:
            self.stats.restores += 1

    def _launch_and_load_snapshot(self, rec: AgentRecord, g_mem: Path) -> None:
        for p in (rec.api_sock_path, rec.vsock_path, rec.uffd_sock_path):
            if p.exists():
                p.unlink()

        uffd_proc: subprocess.Popen[bytes] | None = None
        if self.cfg.backend == "uffd":
            uffd_cmd = [
                self.uffd_bin,
                "--sock", str(rec.uffd_sock_path),
                "--golden", str(g_mem),
                "--delta", str(rec.mem_delta_path),
                "--bitmap", str(rec.dirty_bm_path),
                "--cluster-kb", str(self.cfg.uffd_cluster_kb),
                "--stats-out", str(rec.uffd_stats_path),
            ]
            if self.io_gate is not None:
                uffd_cmd += ["--io-gate", str(self.io_gate.path)]
            if self.cfg.uffd_prefetch_hot:
                uffd_cmd += ["--hot-bitmap", str(rec.hot_bm_path), "--prefetch-hot"]
            if self.cfg.uffd_zero_fastpath:
                uffd_cmd.append("--zero-fastpath")

            uffd_proc = self.cgroup.spawn_in_cgroup(uffd_cmd)
            with self._lock:
                rec.uffd_proc = uffd_proc
                rec.uffd_pid = uffd_proc.pid
                self._tracked_pids.add(uffd_proc.pid)
            wait_file(rec.uffd_sock_path, uffd_proc, timeout_s=10.0)

        fc_proc = self._spawn_firecracker(rec.sock_dir, rec.api_sock_path)
        with self._lock:
            rec.fc_proc = fc_proc
            rec.fc_pid = fc_proc.pid
            self._tracked_pids.add(fc_proc.pid)

        try:
            wait_file(rec.api_sock_path, fc_proc, timeout_s=10.0)
            mem_backend = (
                {"backend_type": "Uffd", "backend_path": str(rec.uffd_sock_path)}
                if self.cfg.backend == "uffd"
                else {"backend_type": "File", "backend_path": str(rec.mem_full_path)}
            )
            load_body: dict[str, Any] = {
                "snapshot_path": str(rec.vmstate_path),
                "mem_backend": mem_backend,
                "track_dirty_pages": True,
                "resume_vm": True,
            }
            status, raw = fc_api_request(rec.api_sock_path, "PUT", "/snapshot/load", load_body)
            if status >= 300 and "track_dirty_pages" in raw:
                # Fallback for older Firecracker API field name
                load_body.pop("track_dirty_pages", None)
                load_body["enable_diff_snapshots"] = True
                self._fc_ok(rec.api_sock_path, "PUT", "/snapshot/load", load_body)
            elif status >= 300:
                raise RuntimeError(f"Firecracker PUT /snapshot/load failed ({status}): {raw}")

            wait_guest_ready(rec.vsock_path, self.cfg.vsock_port, fc_proc, timeout_s=30.0)
        except Exception:
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
            raise

    def _trim_vm(self, rec: AgentRecord) -> None:
        if self.mock_runtime:
            cur = self._mock_vm_rss_bytes.get(rec.agent_id, 64 * 1024 * 1024)
            self._mock_vm_rss_bytes[rec.agent_id] = max(32 * 1024 * 1024, int(cur * 0.55))
            self._sync_mock_cgroup()
            return

        if rec.fc_pid <= 0:
            return
        self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Paused"})
        try:
            subprocess.run(
                [self.trim_bin, "--pid", str(rec.fc_pid), "--match", str(rec.mem_full_path)],
                capture_output=True,
                check=False,
                timeout=15.0,
            )
            if self.cfg.drop_shadow_cache:
                drop_file_page_cache(rec.mem_full_path)
        finally:
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Resumed"})

    def _freeze_vm(self, rec: AgentRecord) -> None:
        if self.cfg.share_golden_file:
            raise RuntimeError("Cannot freeze a VM when share_golden_file=True (read-only shared base)")
        if self.mock_runtime:
            self._mock_vm_rss_bytes.pop(rec.agent_id, None)
            self._sync_mock_cgroup()
            with self._lock:
                self.stats.diffs_merged += 1
                self.stats.diff_bytes_merged += int(rec.est_dirty_mb * 1024 * 1024)
            return

        vmstate_new = rec.snap_dir / "vmstate.new"
        diff_slot = Path(self.paths.diff_ring_path)

        with self._diff_slot_lock:
            if diff_slot.exists():
                diff_slot.unlink()
            if vmstate_new.exists():
                vmstate_new.unlink()

            # 1. Pause VM & dump sparse KVM dirty-page Diff into tmpfs slot (billed to cgroup!)
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Paused"})
            self._fc_ok(
                rec.api_sock_path,
                "PUT",
                "/snapshot/create",
                {
                    "snapshot_type": "Diff",
                    "snapshot_path": str(vmstate_new),
                    "mem_file_path": str(diff_slot),
                },
            )

            # 2. Immediately exit Firecracker & uffd_daemon so VM RAM drops to 0 MiB NOW!
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
                # Procs are now dead: mark ERROR until merge + atomic vmstate commit completes,
                # so a failed merge never leaves a dead VM falsely marked HOT.
                rec.state = VMState.ERROR
            self._collect_uffd_stats(rec)

            # 3. Merge sparse extents into mem.delta (UFFD) or mem.full (File)
            target = rec.mem_delta_path if self.cfg.backend == "uffd" else rec.mem_full_path
            merge_cmd = [
                self.merge_bin,
                "--diff", str(diff_slot),
                "--target", str(target),
            ]
            if self.cfg.backend == "uffd":
                merge_cmd += ["--bitmap", str(rec.dirty_bm_path)]
                if self.cfg.uffd_prefetch_hot:
                    merge_cmd += ["--hot-bitmap", str(rec.hot_bm_path)]
                if self.cfg.smart_mode and rec.tier_mb in self._golden_paths:
                    _, g_mem = self._golden_paths[rec.tier_mb]
                    merge_cmd += ["--golden", str(g_mem)]
            if self.io_gate is not None:
                merge_cmd += ["--io-gate", str(self.io_gate.path)]
            if self.cfg.merge_direct_io:
                merge_cmd.append("--direct")

            if self.cfg.merge_in_cgroup:
                merge_cmd = self.cgroup.run_in_cgroup_cmd(merge_cmd)

            try:
                res = subprocess.run(merge_cmd, capture_output=True, text=True, check=False, timeout=60.0)
                if res.returncode != 0:
                    raise RuntimeError(f"merge_diff failed ({res.returncode}): {res.stderr}")

                # 4. Atomically rename new vmstate only after msync + fdatasync succeeded
                os.chmod(vmstate_new, 0o600)
                os.replace(vmstate_new, rec.vmstate_path)
            finally:
                # 5. Always free tmpfs shmem slot and any uncommitted vmstate.new
                for tmp_p in (diff_slot, vmstate_new):
                    try:
                        if tmp_p.exists():
                            tmp_p.unlink()
                    except OSError:
                        pass

            try:
                info = json.loads(res.stdout.strip())
                mb = float(info.get("merged_mb", 0.0))
                with self._lock:
                    self.stats.diffs_merged += 1
                    self.stats.diff_bytes_merged += int(info.get("merged_bytes", 0))
                    self.stats.merge_io_gate_yields += int(info.get("io_gate_yields", 0))
                    if mb > 0.1:
                        rec.est_dirty_mb = 0.7 * mb + 0.3 * rec.est_dirty_mb
            except ValueError:
                with self._lock:
                    self.stats.diffs_merged += 1

    # --- Helpers & Telemetry ---

    def _spawn_firecracker(self, sock_dir: Path, api_sock: Path) -> subprocess.Popen[bytes]:
        """Launch Firecracker inside a private mount namespace & strict cgroup v2."""
        cmd = [
            "unshare",
            "-m",
            "--propagation",
            "private",
            "--",
            "sh",
            "-c",
            'mount --bind "$1" "$2" && exec "$3" --api-sock "$4"',
            "_",
            str(sock_dir),
            str(self.slot_dir),
            self.paths.firecracker_bin,
            str(api_sock),
        ]
        return self.cgroup.spawn_in_cgroup(cmd)

    def _fc_ok(
        self, api_sock: Path, method: str, path: str, body: dict[str, Any]
    ) -> str:
        status, raw = fc_api_request(api_sock, method, path, body)
        if status >= 300:
            raise RuntimeError(f"Firecracker {method} {path} failed ({status}): {raw}")
        return raw

    def _kill_proc(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
        except OSError:
            pass

    def _collect_uffd_stats(self, rec: AgentRecord) -> None:
        if not rec.uffd_stats_path.exists():
            return
        try:
            data = json.loads(rec.uffd_stats_path.read_text(encoding="utf-8"))
            with self._lock:
                self.stats.uffd_coalesced_pages += int(data.get("coalesced_extra_pages", 0))
                self.stats.uffd_prefetch_pages += int(data.get("prefetch_pages", 0))
                self.stats.uffd_zero_pages += int(data.get("zero_pages", 0))
                self.stats.uffd_io_gate_yields += int(data.get("io_gate_yields", 0))
            rec.uffd_stats_path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _update_rss_ewma(self, rec: AgentRecord) -> None:
        if self.mock_runtime:
            rss = self._mock_vm_rss_bytes.get(rec.agent_id, 64 * 1024 * 1024)
        elif rec.fc_pid > 0:
            rss = read_proc_vmrss_bytes(rec.fc_pid)
        else:
            return
        if rss > 0:
            self._rss_ewma_bytes = 0.25 * float(rss) + 0.75 * self._rss_ewma_bytes

    def _sample_overhead_rss(self) -> None:
        if self.mock_runtime:
            return
        coord_mb = read_proc_vmrss_bytes(os.getpid()) / (1024.0 * 1024.0)
        uffd_bytes = 0
        with self._lock:
            uffd_pids = [r.uffd_pid for r in self._agents.values() if r.uffd_pid > 0]
        for pid in uffd_pids:
            uffd_bytes += read_proc_vmrss_bytes(pid)
        uffd_mb = uffd_bytes / (1024.0 * 1024.0)
        with self._lock:
            if coord_mb > self.stats.peak_coord_rss_mb:
                self.stats.peak_coord_rss_mb = coord_mb
            if uffd_mb > self.stats.peak_uffd_total_rss_mb:
                self.stats.peak_uffd_total_rss_mb = uffd_mb

    def _sync_mock_cgroup(self) -> None:
        total = sum(self._mock_vm_rss_bytes.values())
        self.cgroup.set_mock_usage(total)

    def live_vm_count(self) -> int:
        with self._lock:
            return sum(
                1 for r in self._agents.values() if r.state in (VMState.HOT, VMState.TRIMMED)
            )

    def frozen_vm_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._agents.values() if r.state == VMState.FROZEN)

    def summary(self) -> dict[str, Any]:
        cg = self.cgroup.snapshot()
        with self._lock:
            return {
                "backend": self.cfg.backend,
                "smart_mode": self.cfg.smart_mode,
                "live_vms": self.live_vm_count(),
                "frozen_vms": self.frozen_vm_count(),
                "peak_live_vms": self.stats.peak_live_vms,
                "ram_cur_mb": round(cg.memory_current_mb, 2),
                "ram_peak_mb": round(cg.memory_peak_mb, 2),
                "swap_peak_mb": round(cg.swap_peak_mb, 2),
                "kernel_mb": round(cg.kernel_mb, 2),
                "shmem_mb": round(cg.shmem_mb, 2),
                "oom_kills": cg.oom_kill_events,
                "effective_wm_frac": round(self._current_wm_frac, 3),
                "forks": self.stats.forks,
                "restores": self.stats.restores,
                "trims": self.stats.trims,
                "freezes": self.stats.freezes,
                "diffs_merged": self.stats.diffs_merged,
                "diff_merged_mb": round(self.stats.diff_bytes_merged / (1024 * 1024), 2),
                "shadow_drops": self.stats.shadow_drops,
                "peak_coord_rss_mb": round(self.stats.peak_coord_rss_mb, 2),
                "peak_uffd_total_rss_mb": round(self.stats.peak_uffd_total_rss_mb, 2),
                "uffd_coalesced_pages": self.stats.uffd_coalesced_pages,
                "uffd_prefetch_pages": self.stats.uffd_prefetch_pages,
                "io_gate_yields": self.stats.uffd_io_gate_yields + self.stats.merge_io_gate_yields,
                "errors": self.stats.errors,
            }
