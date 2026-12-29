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
  - Admission reserve: an admitted VM counts at the size it is expected to
    reach, plus a burst margin while it is busy, until it is frozen again.
    The expected size is the largest of: the size recorded at its freezes,
    the size given or learned for a fresh VM, and the size that the VM had
    at the end of each tool since its wake. With the reserve on and admission gated, it
    keeps the memory of the VMs at or below the cap when four conditions hold:
      1. No VM grows past its expected size plus the burst margin.
      2. The margin (admission_burst_mb) covers the largest tool burst.
      3. The harness gives the true size of a fresh VM (fresh_vm_mb).
      4. The margins of all live VMs fit between the admission cap and the
         cap. At the defaults (16 MiB, admission cap at 88%) that is 2 live
         VMs at a cap of 384 MiB and 38 at 5 GiB.
    Outside these conditions the cap can be passed, and nothing here stops
    it. One more case is outside them: with no VM live and nothing reserved,
    a VM goes in even when it does not fit (the escape). Memory of the
    cgroup that is no VM's own is counted when it is there at an admission,
    and its later growth is in no sum.
    The check of a run rests on three things: the cgroup's peak against its
    limit, its count of OOM kills, and admission_escapes in summary().
    margin_overruns is not that check. It counts the tool starts of a live
    VM at which condition 4 was false at that moment: memory in use, all
    reservations and one margin for each other idle live VM were above the
    cap. It can be above 0 in a run whose peak stayed below the cap, and it
    sees none of the cases of conditions 1 to 3. Both counters are 0 when
    admission_gated in summary() is false or the reserve is off.
    A continuous background reaper works above high_wm_frac on the same sum.
  - 1-slot tmpfs diff ring + sparse merge_diff. Pages, bitmap and vmstate of a
    freeze commit together through one redo-journal rename; a restore finishes
    or drops an interrupted merge first and refuses a snapshot it cannot trust.
  - Optional smart_mode optimizations:
      * PSI-aware adaptive watermark & EWMA live-RSS reservation sizing
      * Coalesced UFFD clustering + demand-first hot-set prefetching
      * In-cgroup buffered merge_diff (with fdatasync + POSIX_FADV_DONTNEED)
      * Break-even freeze guard + exponential anti-thrashing cooldown
      * Live coordinator + pager VmRSS telemetry
"""

from __future__ import annotations

import collections
import errno
import http.client
import json
import logging
import math
import os
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .active_set import AdmissionTimeoutError
from .cgroup import CgroupV2Controller, read_proc_vmrss_bytes
from .config import CoordinatorConfig, ensure_private_dir
from .io_gate import NVMeIOGate
from .leak_check import sanitize_error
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
        try:
            sock.settimeout(self.timeout)
            sock.connect(self._uds_path)
        except OSError:
            sock.close()  # a refused connect is retried: do not leak one descriptor per try
            raise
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


def fc_api_first_request(
    api_sock: str | Path,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    proc: subprocess.Popen[bytes] | None,
    deadline: float,
) -> tuple[int, str]:
    """The first request to a new VM, retried until `deadline` (time.monotonic()).

    A unix socket file exists from bind(), but a connect is refused until the
    process calls listen(). A process that the kernel stalls (memory.high) can
    sit in that gap. So a refused connect or a missing file is not an error
    while the process is alive and the launch deadline has not passed.
    """
    while True:
        try:
            return fc_api_request(api_sock, method, path, body)
        except (ConnectionRefusedError, FileNotFoundError) as exc:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"Process {proc.pid} exited early ({proc.returncode}) before it served {api_sock}"
                ) from exc
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.005)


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


log = logging.getLogger(__name__)


class SnapshotIntegrityError(RuntimeError):
    """The on-disk snapshot of an agent cannot be served. The message names the agent."""


class FreezeRolledBackError(RuntimeError):
    """A freeze failed before its commit point. The agent keeps its last good snapshot."""


class FreezeOfDestroyedAgentError(RuntimeError):
    """destroy_agent ran while the freeze of the agent was under way. The agent's state was
    given up: the freeze reports no loss and leaves the record as the destroy left it."""


# --- Snapshot generation record (<target>.gen), shared with csrc/merge_diff.c ---
#
# A snapshot generation is {target pages, dirty bitmap, vmstate}. merge_diff
# commits a new generation with one rename of a redo journal (<target>.redo)
# and then rolls it forward. The generation record is written last. A restore
# trusts a snapshot only when no journal is pending and the bitmap and the
# vmstate match the checksums in the record.

def snapshot_redo_path(target: Path) -> Path:
    return Path(str(target) + ".redo")


def snapshot_gen_path(target: Path) -> Path:
    return Path(str(target) + ".gen")


def fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_gen_record(path: Path) -> dict[str, int] | None:
    """Return the generation record, or None when there is none. Raises ValueError when unreadable."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("format") != 1:
        raise ValueError(f"unknown generation record format in {path}")
    out: dict[str, int] = {}
    for key in ("gen", "total_pages", "target_size", "bm_bytes", "bm_crc", "vmstate_bytes", "vmstate_crc"):
        out[key] = int(data[key])
    for key in ("merged_pages", "journal_pages", "base_ino", "base_size", "base_mtime_ns",
                "fork_id", "wit_set", "wit_page", "wit_crc"):
        out[key] = int(data.get(key, 0))
    return out


def write_gen_record(path: Path, record: dict[str, int]) -> None:
    """Replace the generation record atomically (same text layout as merge_diff writes).

    Not fsynced: the coordinator only writes generation 0 (a fresh fork), which
    holds no state that a power loss could lose.
    """
    payload = {"format": 1, **record}
    tmp = Path(str(path) + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp), flags, 0o600)
    try:
        os.write(fd, (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _crc32_file(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    return len(data), zlib.crc32(data) & 0xFFFFFFFF


def _same_bytes(a: Path, b: Path, chunk: int = 4 * 1024 * 1024) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(chunk), fb.read(chunk)
            if x != y:
                return False
            if not x:
                return True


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
    # Crash-safe snapshot bookkeeping
    snapshot_gen: int = 0            # last committed generation seen by this coordinator
    needs_verify: bool = False       # next restore walks the delta for holes behind set bits
    discard_snapshot: bool = False   # destroy_agent(): the next cold fork starts fresh
    rollbacks: int = 0               # times this agent lost the state since its last committed freeze
    woke_from_rollback: bool = False  # set by acquire_hot: this wake restored an older generation
    state_lost_pending: bool = False  # a loss the next wake has not reported yet
    freeze_target_gen: int = 0       # generation a running freeze is about to commit (0 = none)
    forked_here: bool = False        # this coordinator laid out the generation-0 files itself
    # A VM that was loaded with resume_vm false: its process exists, it is
    # paused, and it waits for the one resume that its next wake sends.
    resume_pending: bool = False
    # Time stamps of this agent's last freeze of a real VM (CLOCK_MONOTONIC, ns; 0 = none).
    freeze_kill_ns: int = 0              # the kill of the VM was sent
    freeze_durable_ns: int = 0           # its commit was durable (0 = it did not commit)
    freeze_durable_exact: bool = False   # the stamp is merge_diff's own, taken after the commit's sync
    freeze_slot_bytes_at_kill: int = 0     # bytes that the diff slot held at the kill
    freeze_slot_bytes_at_durable: int = 0  # and when the commit was durable
    freeze_exit_ns: int = 0              # both processes of the VM were gone (0 = no stamp)
    freeze_helper_runs: int = 0          # runs of merge_diff in that freeze (2 = it was tried again)
    freeze_chosen_ns: int = 0            # the reaper chose this VM; taken by the next freeze (0 = none)
    freeze_under_way: bool = False       # the reaper's trim or freeze holds the busy mark: destroy_agent leaves it
    # Lost live periods across a restart (lost_period_marks). Set on the record of the
    # agent's first wake by this coordinator, cleared at its next wake.
    restart_loss: str | None = None      # "live_period", "all_state" or None
    restart_loss_gen: int | None = None  # the generation that the agent came back to (0 = golden)
    restart_mark_gen: int | None = None  # gen of the live.mark found at registration, not settled yet
    #                                      (-1: a mark that cannot be read, of unknown start)
    restart_set_aside: bool = False      # the first cold fork set a committed snapshot aside
    restart_pending: tuple[str, int] | None = None  # the loss found, for the wake to report
    restart_check: bool = False          # the first restore or fork after registration is still to come
    live_mark_seq: int = 0               # writes of live.mark by this coordinator, counted under its lock
    live_mark_over_none: bool = False    # the last write found no mark (nor anything else) at live.mark
    unreaped_kills: int = 0              # VM processes that a kill could not show as gone
    # Admission reserve (see FCCoordinator._reserve_admission)
    reserve_expect_bytes: int = 0    # size this VM is expected to reach; 0 = reached, frozen or not admitted
    reserve_margin_bytes: int = 0    # tool-burst margin, held while the VM is busy
    frozen_rss_bytes: int = 0        # what the VM held when it was last frozen (0 = not known)
    fresh_bytes: int = 0             # size of a fresh VM of this agent, as the caller gave it (0 = not given)
    destroy_count: int = 0           # times destroy_agent ran: a wake that overlaps one must not leave a VM
    wake_under_way: bool = False     # acquire_hot is inside its call for this agent: the busy mark is its own
    first_cycle: bool = True         # not frozen yet since its fork: its size teaches the fresh-VM size
    last_error: str = ""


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
    errors: int = 0                      # freeze_errors + wake_errors
    freeze_errors: int = 0               # a freeze or a trim by the reaper that failed
    wake_errors: int = 0                 # a fork or a restore that failed after it was admitted
    peak_live_vms: int = 0
    peak_coord_rss_mb: float = 0.0
    peak_uffd_total_rss_mb: float = 0.0
    uffd_coalesced_pages: int = 0
    uffd_prefetch_pages: int = 0
    uffd_zero_pages: int = 0
    uffd_io_gate_yields: int = 0
    merge_io_gate_yields: int = 0
    merge_skipped_clean_bytes: int = 0   # golden-equal pages the hash filter dropped
    merge_journal_bytes: int = 0         # page images that went through the redo journal
    merge_retries: int = 0
    freeze_rollbacks: int = 0            # agents put back on an older generation (state lost)
    rollback_wakes: int = 0              # wakes that restored such an older generation
    unresumed_loads: int = 0             # snapshot loads with resume_vm false (the VM stays paused)
    resumes_sent: int = 0                # resumes that a wake sent to such a VM
    reserve_waits: int = 0               # wakes that waited only because of the admission reserve
    admission_escapes: int = 0           # VMs let in above the rule, because the fleet was empty
    margin_overruns: int = 0             # tool starts at which the margins of the live VMs did not fit below the cap
    peak_reserved_bytes: int = 0         # largest sum of reservations that admission counted
    snapshots_recovered: int = 0         # committed journals rolled forward
    snapshots_adopted: int = 0           # committed snapshots found on disk at a cold fork
    snapshots_set_aside: int = 0
    restart_losses: int = 0              # first wakes after a restart that reported a lost period or state


class FCCoordinator:
    """Zero-swap Firecracker microVM density coordinator."""

    def __init__(
        self,
        cfg: CoordinatorConfig,
        io_gate: NVMeIOGate | None = None,
        phase_shm: PhaseMapSHM | None = None,
        mock_runtime: bool = False,
        *,
        existing_snapshot_policy: str = "set_aside",
        verify_delta_on_restore: bool = False,
        merge_retries: int = 1,
        merge_timeout_s: float = 60.0,
        gate_stale_ms: int = 120_000,
        admission_reserve: bool | None = None,
        admission_burst_mb: float | None = None,
        launch_timeout_s: float = 10.0,
        fresh_vm_mb: float | None = None,
        lost_period_marks: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.cfg.apply_smart_defaults()
        self.cfg.validate()
        self.mock_runtime = mock_runtime
        self.phase_shm = phase_shm
        # lost_period_marks: a synced live.mark for each live period (see
        # _write_live_mark). A keyword wins over the config's field.
        if lost_period_marks is None:
            lost_period_marks = bool(getattr(cfg, "lost_period_marks", False))
        if not isinstance(lost_period_marks, bool):
            raise ValueError(f"lost_period_marks must be true or false: {lost_period_marks!r}")
        self.lost_period_marks = lost_period_marks

        # Crash-safety settings (keyword defaults here, not in config.py).
        #   existing_snapshot_policy: what a cold fork does when the agent's
        #     snapshot directory already holds a committed snapshot, for
        #     example after a coordinator restart or in a second run over the
        #     same folder. "set_aside" (default) moves it into stale-<ns>/ and
        #     forks fresh from golden, as a cold fork always did. "adopt"
        #     restores it. "refuse" raises. No policy truncates it.
        #   verify_delta_on_restore: walk the delta for holes behind set bits
        #     on every restore. The walk always runs on the first restore after
        #     a recovery, an adoption or a rollback, and the pager always
        #     checks at fault time.
        #   merge_retries: extra merge attempts after a failure before the
        #     commit point, while the diff is still in the slot.
        #   gate_stale_ms: the C helpers ignore an I/O gate whose holder last
        #     entered longer ago than this (0 = never ignore).
        if existing_snapshot_policy not in ("adopt", "set_aside", "refuse"):
            raise ValueError(f"Unknown existing_snapshot_policy: {existing_snapshot_policy!r}")
        self.existing_snapshot_policy = existing_snapshot_policy
        self.cgroup_removed = False        # stop() removed this coordinator's cgroup folder
        self.cgroup_cleanup_error = ""     # why stop() could not remove it, if it could not
        self.verify_delta_on_restore = verify_delta_on_restore
        self.merge_retries = max(0, int(merge_retries))
        self.merge_timeout_s = float(merge_timeout_s)
        self.gate_stale_ms = max(0, int(gate_stale_ms))

        # Admission reserve.
        #   admission_reserve (default on): an admitted VM counts in the sum
        #     that admission compares with its cap at the size it is expected
        #     to reach, until it is frozen again. Off:
        #     a reserve that lasts only for the wake itself.
        #   admission_burst_mb: margin for a tool burst, counted for a VM while
        #     it is busy.
        # A keyword wins. Without one, a field of that name on the config is
        # used if the config has it, else the default.
        if admission_reserve is None:
            admission_reserve = bool(getattr(cfg, "admission_reserve", True))
        if admission_burst_mb is None:
            admission_burst_mb = float(getattr(cfg, "admission_burst_mb", 16.0))
        #   fresh_vm_mb: the size that a freshly forked VM reaches in its first
        #     turn, as the caller knows it (0 = not given). The coordinator
        #     cannot learn it before the first VM has finished a turn.
        #     register_agent takes the same value for one agent. Admission
        #     uses the larger of the given and the learned size.
        if fresh_vm_mb is None:
            fresh_vm_mb = float(getattr(cfg, "fresh_vm_mb", 0.0))
        for name, value in (("admission_burst_mb", admission_burst_mb), ("fresh_vm_mb", fresh_vm_mb)):
            # NaN and infinity pass a plain "< 0" test and then break every wake.
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite number of 0 or more: {value}")
        self.admission_reserve = bool(admission_reserve)
        self.admission_burst_mb = float(admission_burst_mb)
        self.fresh_vm_mb = float(fresh_vm_mb)
        # How long a new VM may take until its API socket exists and accepts
        # its first request. A refused connect is retried inside this bound.
        self.launch_timeout_s = float(launch_timeout_s)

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

        # Admission reserve state (guarded by self._lock)
        self._admit_tl = threading.local()      # the record a wake of this thread is admitting
        self._waking: set[str] = set()          # agents between admission and the end of their wake
        self._stop_count: int = 0               # times stop() ran: a wake that overlaps one must not leave a VM
        self._fresh_grown_bytes: float = 0.0    # learned size of a VM in its first cycle after a fork
        self._reserved_cache: tuple[float, int] = (0.0, 0)
        self._reserved_dirty: bool = True

        self.stats = CoordinatorStats()
        # One entry for each freeze that killed a real VM (see _freeze_timing_start).
        # The newest 65,536 are kept.
        self.freeze_timings: collections.deque[dict[str, Any]] = collections.deque(maxlen=65536)
        self._freeze_seq: int = 0               # entries started so far: the `seq` of the newest one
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
        if self.cgroup_removed:
            # stop() removed the cgroup folder: a restart needs it again.
            self.cgroup.setup()
            self.cgroup_removed = False
        if self._reaper_thread is None or not self._reaper_thread.is_alive():
            self._reaper_thread = threading.Thread(
                target=self._reaper_loop, name="fc-reaper", daemon=True
            )
            self._reaper_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._admit_cond:
            self._stop_count += 1
            self._admit_cond.notify_all()
        if self._reaper_thread is not None:
            self._reaper_thread.join(timeout=5.0)
            self._reaper_thread = None
        self.shutdown_tracked_vms()
        if self._owns_gate and self.io_gate is not None:
            self.io_gate.close()
        self._remove_own_cgroup()

    def _remove_own_cgroup(self, wait_s: float = 2.0) -> bool:
        """Remove this coordinator's cgroup folder once nothing is in it.

        The kernel refuses to remove a cgroup that still holds a process or a
        child group, so this can only remove an empty one. Killed processes
        take a moment to leave, so the removal is retried for `wait_s`. When
        it does not succeed, the reason is logged and kept in
        `cgroup_cleanup_error` (also in summary()); stop() does not raise.
        """
        if self.cgroup.mock:
            return False
        path = Path(self.cgroup.path)
        deadline = time.monotonic() + wait_s
        err: OSError | None = None
        while True:
            try:
                os.rmdir(path)
                self.cgroup_removed = True
                self.cgroup_cleanup_error = ""
                return True
            except FileNotFoundError:
                self.cgroup_cleanup_error = ""
                return False
            except OSError as exc:
                err = exc
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        left: list[str] = []
        try:
            left = (path / "cgroup.procs").read_text(encoding="utf-8").split()[:8]
        except OSError:
            pass
        self.cgroup_cleanup_error = f"could not remove cgroup {path}: {err}" + (
            f"; processes left: {' '.join(left)}" if left else ""
        )
        log.warning("%s", self.cgroup_cleanup_error)
        return False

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

    def _terminate_rec_procs_unlocked(self, rec: AgentRecord, *, keep_reservation: bool = False) -> None:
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
                            try:
                                proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                # SIGKILL is sent, so the process runs no more code of
                                # its own, but the kernel has not ended it yet (it is in
                                # an uninterruptible wait). It is not waited for again:
                                # the record lets it go, as for a process that ended, so
                                # that a freeze goes on to its ERROR state and its merge.
                                log.warning("agent %s: process %d had SIGKILL and was not gone after 1 s",
                                            rec.agent_id, pid)
                                rec.unreaped_kills += 1
                except OSError:
                    rec.unreaped_kills += 1
                setattr(rec, proc_attr, None)
            if pid > 0:
                self._tracked_pids.discard(pid)
                setattr(rec, pid_attr, 0)
        # No process is left that a resume could go to.
        rec.resume_pending = False
        if keep_reservation:
            return
        # The VM is gone: so is what admission counted for it.
        self._drop_reservation_unlocked(rec)

    def _discard_vm_unlocked(self, rec: AgentRecord) -> None:
        """End whatever VM this record has, stand-in included, and give its reservation back."""
        self._terminate_rec_procs_unlocked(rec)
        if self.mock_runtime and self._mock_vm_rss_bytes.pop(rec.agent_id, None) is not None:
            self._sync_mock_cgroup()

    def _raise_if_stopped(self, what: str) -> None:
        """stop() ends every wait: a stopped coordinator has no reaper to make room."""
        if self._stop_event.is_set():
            raise AdmissionTimeoutError(f"The coordinator was stopped while {what}")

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
            launch_deadline = time.monotonic() + self.launch_timeout_s
            wait_file(api_sock, proc, timeout_s=self.launch_timeout_s)
            # The socket file can exist before Firecracker listens on it.
            status, raw = fc_api_first_request(
                api_sock,
                "PUT",
                "/boot-source",
                {
                    "kernel_image_path": self.paths.kernel_path,
                    "boot_args": "console=ttyS0 reboot=k panic=1 pci=off quiet init=/sbin/init",
                },
                proc,
                launch_deadline,
            )
            if status >= 300:
                raise RuntimeError(f"Firecracker PUT /boot-source failed ({status}): {raw}")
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

    def register_agent(
        self, agent_id: str, numeric_id: int, tier_mb: int | None = None, *, fresh_vm_mb: float | None = None,
        timeout_s: float = 60.0,
    ) -> AgentRecord:
        """fresh_vm_mb: the size a fresh VM of this agent reaches in its first turn, if the caller knows it.

        An id that is registered already gets a new record in place of its old one. While the
        reaper's trim or freeze of the old record is under way, this call waits for its end,
        so that the new record's fork never lays out its files beside that freeze. The wait
        ends after timeout_s with AdmissionTimeoutError (a TimeoutError), as a wake's does,
        and at stop(); the old record then stays registered.
        """
        if fresh_vm_mb is not None and not (math.isfinite(fresh_vm_mb) and fresh_vm_mb >= 0):
            raise ValueError(f"fresh_vm_mb must be a finite number of 0 or more: {fresh_vm_mb}")
        if not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be a finite number: {timeout_s}")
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
            fresh_bytes=int((fresh_vm_mb or 0.0) * 1024 * 1024),
        )
        if not self.mock_runtime:
            # A freeze syncs the agent's own folder. Make the folder's name
            # durable once, here, so a power loss cannot drop the whole folder.
            try:
                fsync_dir(snap_dir.parent)
            except OSError:
                pass
        if self.lost_period_marks:
            # A mark of an earlier coordinator: that one ended in a live period of
            # this agent. The first wake decides whether the period was lost.
            rec.restart_mark_gen = self._read_live_mark(rec)
            rec.restart_check = True
        deadline = time.monotonic() + timeout_s
        with self._admit_cond:
            # The check and the replacement are under one hold of the lock: the reaper
            # cannot choose the old record between them.
            while (old := self._agents.get(agent_id)) is not None and old.freeze_under_way:
                self._raise_if_stopped(f"agent {agent_id} waited to be registered again")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise AdmissionTimeoutError(
                        f"Agent {agent_id} was not registered again: the trim or freeze of its "
                        f"earlier record did not end within {timeout_s}s"
                    )
                self._admit_cond.wait(timeout=min(0.02, rem))
            self._agents[agent_id] = rec
        return rec

    # --- Lost live periods across a restart (lost_period_marks) ---
    #
    # <agent folder>/live.mark holds one JSON line while the agent is in a live
    # period: {"schema": "copack-live-mark/1", "agent": <id>, "gen": <the committed
    # generation that the period started from; 0 for golden>}. It is written
    # durably before the VM runs, and removed after the durable commit of the
    # period's next freeze, at a destroy, or by a wake that wrote it and failed
    # (see _failed_wake_mark_unlocked). A coordinator that registers an agent
    # whose folder holds a mark knows that the coordinator before it ended in
    # that period. The mark of a live VM is never removed.

    LIVE_MARK = "live.mark"
    LIVE_MARK_SCHEMA = "copack-live-mark/1"
    UNREADABLE_MARK = -1  # restart_mark_gen of a mark that is there and cannot be read

    def _write_live_mark(self, rec: AgentRecord, gen: int) -> None:
        """Make the mark of a live period durable: a new file, fsync, rename, fsync of the folder.

        live_mark_seq counts the write before the rename, under the lock, so that a removal
        that checks the count under the lock (see _remove_live_mark) never takes this mark.
        """
        path = rec.snap_dir / self.LIVE_MARK
        tmp = rec.snap_dir / (self.LIVE_MARK + ".tmp")
        line = json.dumps({"schema": self.LIVE_MARK_SCHEMA, "agent": rec.agent_id, "gen": int(gen)}) + "\n"
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            data, off = line.encode("utf-8"), 0
            while off < len(data):
                off += os.pwrite(fd, data[off:], off)
            os.fsync(fd)
        finally:
            os.close(fd)
        with self._lock:
            rec.live_mark_seq += 1
            rec.live_mark_over_none = not os.path.lexists(path)
        os.replace(tmp, path)
        fsync_dir(rec.snap_dir)

    def _remove_live_mark(self, rec: AgentRecord, seq: int | None = None, *, sync: bool = True) -> bool:
        """The mark goes, and its removal is durable. True when a mark was unlinked.

        With seq: only while live_mark_seq is still seq, that is, while no later live period
        wrote its mark. The check and the unlink are under the lock; the folder's sync is not.
        With sync false the caller syncs the folder, after it gave up the lock.
        Only for the record that is registered for the id now: the mark is found by the id's
        folder, and after a new registration of the id it is the new record's.
        """
        path = rec.snap_dir / self.LIVE_MARK
        with self._lock:
            if self._agents.get(rec.agent_id) is not rec:
                return False
            if seq is not None and rec.live_mark_seq != seq:
                return False
            try:
                path.unlink()
            except FileNotFoundError:
                return False
        if sync:
            fsync_dir(rec.snap_dir)
        return True

    def _end_live_period(self, rec: AgentRecord, seq: int) -> None:
        """After the durable commit of a freeze, whose VM ended when live_mark_seq was seq.

        A mark that is left behind (the removal failed) is of an older generation than the
        commit, which a restart reads as no loss. A failure here never changes the freeze's
        outcome: it is logged.
        """
        try:
            self._remove_live_mark(rec, seq)
        except Exception as exc:
            log.warning("agent %s: the live mark was not removed after its commit (%s)",
                        rec.agent_id, sanitize_error(str(exc)))

    def _read_live_mark(self, rec: AgentRecord) -> int | None:
        """The gen of the agent's mark, None without one, UNREADABLE_MARK for a mark that is there
        and cannot be read: a live period was under way, of unknown start. Never raises.

        A link is not followed, and the open does not wait for the writer of a FIFO: a link,
        a FIFO, a folder or any other thing that is not a file counts as a mark that cannot
        be read.
        """
        path = rec.snap_dir / self.LIVE_MARK
        try:
            fd = os.open(str(path), os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("not a regular file")
                raw = b""
                while chunk := os.read(fd, 65536):
                    raw += chunk
            finally:
                os.close(fd)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            if data.get("schema") != self.LIVE_MARK_SCHEMA or data.get("agent") != rec.agent_id:
                raise ValueError("not this agent's mark")
            gen = data.get("gen")
            if isinstance(gen, bool) or not isinstance(gen, int) or gen < 0:
                raise ValueError("bad gen")
            return gen
        except FileNotFoundError:
            return None
        except Exception as exc:  # a folder, bytes that are not UTF-8, any damage
            log.warning("agent %s: its live mark cannot be read (%s); counted as a live period of unknown start",
                        rec.agent_id, sanitize_error(f"{type(exc).__name__}: {exc}"))
            return self.UNREADABLE_MARK

    def _settle_restart_mark(self, rec: AgentRecord, restored_gen: int) -> None:
        """At the first wake after registration: was the live period of the mark lost?

        restored_gen is the generation that this wake restores, after any
        journal recovery (0 for a fork from golden). A snapshot that the first
        cold fork set aside means, under every policy, that the agent lost all
        its state. Under "set_aside", a mark means the same. Under "adopt", a
        loss is a mark of that same generation (or a newer one, which the
        snapshot can only show after a damage), or a mark that cannot be read;
        a mark of an older generation is a crash after the commit and before
        the removal of the mark: nothing is lost.
        """
        if not rec.restart_check:
            return
        mark_gen, set_aside = rec.restart_mark_gen, rec.restart_set_aside
        rec.restart_mark_gen, rec.restart_set_aside, rec.restart_check = None, False, False
        loss: tuple[str, int] | None = None
        if set_aside or (mark_gen is not None and self.existing_snapshot_policy == "set_aside"):
            loss = ("all_state", 0)
        elif mark_gen is not None and (mark_gen == self.UNREADABLE_MARK or mark_gen >= restored_gen):
            loss = ("live_period", restored_gen)
        with self._lock:
            rec.restart_pending = loss

    def _report_restart_loss(self, rec: AgentRecord) -> None:
        """At the end of a wake that succeeded: put a pending loss on the record, once."""
        with self._lock:
            pending, rec.restart_pending = rec.restart_pending, None
            if pending is None:
                return
            # The first wake after a restart: the coordinator before this one
            # ended in a live period of this agent, and that period is lost.
            rec.restart_loss, rec.restart_loss_gen = pending
            self.stats.restart_losses += 1
        log.warning("agent %s: the restart lost %s; back on generation %d", rec.agent_id,
                    "its last live period" if pending[0] == "live_period" else "all its state", pending[1])

    def _failed_wake_mark_unlocked(self, rec: AgentRecord, before: tuple[int, int]) -> int | None:
        """A wake failed after its VM was ended. The live_mark_seq of the mark that it may
        remove, or None: the mark stays.

        before is (live_mark_seq, unreaped_kills) at the start of the wake. The mark goes
        only when this wake wrote it (the count moved), over no mark, with no loss pending
        for the agent, and with each process of the VM shown as gone. A mark that was there
        before the wake belongs to a period that may be lost; when in doubt the mark stays.
        Under self._lock.
        """
        seq_before, kills_before = before
        if rec.live_mark_seq == seq_before or not rec.live_mark_over_none:
            return None
        if rec.state_lost_pending or rec.restart_pending is not None:
            return None
        if rec.unreaped_kills != kills_before or rec.fc_proc is not None or rec.uffd_proc is not None:
            return None
        return rec.live_mark_seq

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
        sync_mark = False
        with self._admit_cond:
            rec = self._agents.get(agent_id)
            if rec is not None:
                self._terminate_rec_procs_unlocked(rec)
                rec.state = VMState.COLD
                # An explicit destroy gives up the snapshot: the next cold fork
                # of this id starts from golden and does not adopt it.
                rec.discard_snapshot = True
                rec.state_lost_pending = False
                rec.freeze_target_gen = 0
                rec.phase = AgentPhase.CLOSED
                # This call does not wait for a busy VM. A wake of this agent
                # that is under way sees the count and ends its own VM. The
                # busy mark is that wake's, and it clears the mark when it
                # ends: a second wake of the agent must not run next to it. The
                # same holds for the reaper's freeze of this agent: it sees the
                # count, commits nothing more, and clears the mark when it ends,
                # so no fork of the id lays out its files beside that freeze.
                rec.destroy_count += 1
                if not rec.wake_under_way and not rec.freeze_under_way:
                    rec.busy = False
                rec.last_state_change_ts = time.monotonic()
                if self.mock_runtime:
                    self._mock_vm_rss_bytes.pop(agent_id, None)
                    self._sync_mock_cgroup()
                if self.lost_period_marks and not self.mock_runtime:
                    # The agent's state is given up: no later coordinator may count it as
                    # lost. The unlink is under the lock, so that a wake of this id that
                    # starts after the destroy writes its own mark after this removal,
                    # never before it. The folder's sync is not: see below.
                    try:
                        sync_mark = self._remove_live_mark(rec, sync=False)
                    except OSError as exc:
                        log.warning("agent %s: the live mark was not removed at its destroy (%s)",
                                    agent_id, sanitize_error(str(exc)))
                self._admit_cond.notify_all()
        if sync_mark:
            # After the lock, so that the sync adds nothing to the freeze or the wake of
            # another agent. A host reset before it can bring the mark back.
            try:
                fsync_dir(rec.snap_dir)
            except OSError as exc:
                log.warning("agent %s: the removal of its live mark at its destroy was not synced (%s)",
                            agent_id, sanitize_error(str(exc)))
        self._emit_phase_shm(agent_id, AgentPhase.CLOSED)

    def acquire_hot(self, agent_id: str, timeout_s: float = 60.0) -> tuple[AgentRecord, float]:
        """Ensure agent VM is running and marked BUSY. Returns (record, wake_ms)."""
        if not math.isfinite(timeout_s):
            # NaN compares false with everything, so a wait on it never ends.
            raise ValueError(f"timeout_s must be a finite number: {timeout_s}")
        t0 = time.monotonic()
        # One budget for the whole wake. Each wait below gets what is left of
        # it, and each ends with AdmissionTimeoutError (a TimeoutError).
        deadline = t0 + timeout_s
        with self._admit_cond:
            rec = self._agents[agent_id]
            # Wait for any in-progress trim/freeze by the background reaper to finish!
            while rec.busy:
                self._raise_if_stopped(f"agent {agent_id} waited for its VM")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise AdmissionTimeoutError(f"Agent {agent_id} stayed BUSY past {timeout_s}s")
                self._admit_cond.wait(timeout=min(0.02, rem))
            rec.busy = True
            # From here until this call returns or raises, the busy mark is
            # this wake's own. destroy_agent leaves it alone meanwhile, so a
            # second wake of the agent waits for this one to end.
            rec.wake_under_way = True
            rec.woke_from_rollback = False
            if self.lost_period_marks:
                rec.restart_loss, rec.restart_loss_gen = None, None
            state = rec.state
            merge_ev = rec.merge_done
            # Counts of destroy_agent and stop() at the start: if one of them
            # runs while this wake is under way, its VM must not stay.
            ended_before = (rec.destroy_count, self._stop_count)
        try:
            return self._wake_marked_busy(agent_id, rec, state, merge_ev, ended_before, t0, deadline, timeout_s)
        finally:
            with self._lock:
                rec.wake_under_way = False

    def _wake_marked_busy(
        self, agent_id: str, rec: AgentRecord, state: VMState, merge_ev: threading.Event,
        ended_before: tuple[int, int], t0: float, deadline: float, timeout_s: float,
    ) -> tuple[AgentRecord, float]:
        """The rest of acquire_hot, once the agent is marked busy for this wake."""

        if state == VMState.ERROR:
            # ERROR is no longer terminal. The freeze path leaves either the
            # last good generation or a committed journal on disk, so try to
            # bring the snapshot back before giving up on the agent.
            try:
                if self.mock_runtime:
                    raise SnapshotIntegrityError(f"agent {agent_id}: no snapshot to recover")
                self._prepare_restore(rec)
            except BaseException as exc:
                with self._admit_cond:
                    rec.busy = False
                    rec.last_error = str(exc)
                    self._admit_cond.notify_all()
                if not isinstance(exc, Exception):
                    raise
                raise RuntimeError(
                    f"Agent {agent_id} is in ERROR state after a failed freeze: {exc}"
                ) from exc
            with self._lock:
                rec.state = VMState.FROZEN
                rec.needs_verify = True
                rec.last_state_change_ts = time.monotonic()
                target, rec.freeze_target_gen = rec.freeze_target_gen, 0
                lost = bool(target) and rec.snapshot_gen < target and not rec.state_lost_pending
            if lost:
                self._note_state_lost(
                    rec, f"agent {agent_id}: the freeze to generation {target} did not commit"
                )
            state = VMState.FROZEN

        with self._lock:
            rec.phase = AgentPhase.ACTING
            rec.last_active_ts = time.monotonic()
        self._emit_phase_shm(agent_id, AgentPhase.ACTING)

        if state in (VMState.HOT, VMState.TRIMMED):
            with self._lock:
                rec.state = VMState.HOT
                if self.admission_reserve and self._admission_gated():
                    # A live VM that starts a tool is not held back, but its
                    # burst margin counts for every wake that asks after it.
                    # A gate here could not end by itself: this VM is marked
                    # busy, so the reaper cannot freeze it, and when all live
                    # VMs start a tool together nothing is left to make room.
                    # So the case is a stated condition (the margins of all
                    # live VMs fit between the two caps), and it is counted.
                    rec.reserve_margin_bytes = self._burst_margin_bytes()
                    self._reserved_dirty = True
                    # What margin_overruns counts: tool starts of a live VM at
                    # which the cap itself would not hold if every live VM
                    # burst by its margin now. That is memory in use, plus all
                    # reservations (the margins of the busy VMs are in them),
                    # plus one margin for each other live VM that is idle,
                    # against the cap (not the admission cap).
                    idle_live = sum(
                        1 for r in self._agents.values()
                        if r is not rec and not r.busy and r.state in (VMState.HOT, VMState.TRIMMED)
                    )
                    counted = (self.cgroup.read_memory_current() + self._reserved_bytes_unlocked()
                               + idle_live * self._burst_margin_bytes())
                    if counted > self.cgroup.memory_max_bytes:
                        self.stats.margin_overruns += 1
                        log.log(
                            logging.WARNING if self.stats.margin_overruns == 1 else logging.DEBUG,
                            "agent %s starts a tool with %d MiB counted against a cap of %d MiB: "
                            "the burst margins of the live VMs do not fit below it",
                            agent_id, counted // (1024 * 1024), self.cgroup.memory_max_bytes // (1024 * 1024),
                        )
            return rec, (time.monotonic() - t0) * 1000.0

        # Wait if a pipelined merge for THIS agent is still finalizing
        if not merge_ev.wait(timeout=max(0.0, deadline - time.monotonic())):
            with self._admit_cond:
                rec.busy = False
                self._admit_cond.notify_all()
            raise AdmissionTimeoutError(f"Agent {agent_id} merge did not complete within {timeout_s}s")

        # Admission control. With the admission reserve on, what is reserved
        # here stays with the VM after the wake (see _reserve_admission). The
        # record goes to _reserve_admission through a thread-local, so that the
        # method keeps its signature for subclasses that wrap it.
        self._admit_tl.rec, self._admit_tl.cold = rec, state == VMState.COLD
        try:
            reserved = self._reserve_admission(timeout_s=max(0.0, deadline - time.monotonic()))
        except BaseException:
            # No room in time: the agent must not stay marked busy, or its
            # next wake would wait on a turn that never ran.
            with self._admit_cond:
                rec.busy = False
                self._admit_cond.notify_all()
            raise
        finally:
            self._admit_tl.rec = None
        # What a failed wake needs to tell whether it wrote the mark and ended its VM.
        marks_before = (rec.live_mark_seq, rec.unreaped_kills) if self.lost_period_marks else None
        try:
            if state == VMState.COLD:
                with self._lock:
                    rec.first_cycle, rec.frozen_rss_bytes = True, 0
                self._fork_from_golden(rec)
            else:
                self._restore_frozen(rec)
            wake_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                if rec.destroy_count != ended_before[0]:
                    # destroy_agent does not wait for a wake. It ran while this
                    # one was under way, so the VM that this wake started must
                    # not stay: nothing is reserved for it any more.
                    raise RuntimeError(f"Agent {agent_id} was destroyed during its wake")
                if self._stop_count != ended_before[1]:
                    # stop() ended every VM that it could see. This one came up after that.
                    raise RuntimeError(f"The coordinator was stopped during the wake of agent {agent_id}")
                rec.state = VMState.HOT
                rec.last_state_change_ts = time.monotonic()
                if rec.state_lost_pending:
                    # This wake brought back an older generation than the
                    # agent had in memory. Say so where the caller can read it.
                    rec.state_lost_pending = False
                    rec.woke_from_rollback = True
                    self.stats.rollback_wakes += 1
                    log.warning("agent %s woke on snapshot generation %d after losing newer state",
                                agent_id, rec.snapshot_gen)
                live = self.live_vm_count()
                if live > self.stats.peak_live_vms:
                    self.stats.peak_live_vms = live
            self._update_rss_ewma(rec)
            if self.lost_period_marks:
                # Last, after every step of the wake that can fail: a report that is set
                # is not lost, and one that is not set yet stays pending for the next wake.
                self._report_restart_loss(rec)
            return rec, wake_ms
        except BaseException as exc:
            # Every way out of a wake that did not succeed, KeyboardInterrupt
            # and SystemExit included: the agent is not busy, no VM of this
            # wake stays, and its reservation goes back.
            drop_mark = None
            with self._admit_cond:
                rec.busy = False
                if isinstance(exc, Exception):
                    self.stats.errors += 1
                    self.stats.wake_errors += 1
                self._discard_vm_unlocked(rec)
                if rec.state in (VMState.HOT, VMState.TRIMMED):
                    rec.state = state  # what it was before this wake
                if marks_before is not None and not self.mock_runtime:
                    drop_mark = self._failed_wake_mark_unlocked(rec, marks_before)
                self._admit_cond.notify_all()
            if drop_mark is not None:
                try:
                    self._remove_live_mark(rec, drop_mark)
                except Exception as mark_exc:
                    log.warning("agent %s: the mark of a failed wake was not removed (%s)",
                                agent_id, sanitize_error(str(mark_exc)))
            raise
        finally:
            with self._lock:
                self._waking.discard(agent_id)
                self._reserved_dirty = True  # the VM holds memory now: count what is left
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
            if self.admission_reserve:
                # The tool is over: its burst margin goes back. What the VM
                # holds now teaches the size of a fresh VM, if it is one.
                rec.reserve_margin_bytes = 0
                self._reserved_dirty = True
                if rec.state in (VMState.HOT, VMState.TRIMMED):
                    rss = self._vm_rss_bytes(rec)
                    if rec.reserve_expect_bytes > 0 and rss > rec.reserve_expect_bytes:
                        # The size at the end of a tool is the VM's size
                        # without the burst: the floor rises to it.
                        rec.reserve_expect_bytes = rss
                    if rec.first_cycle:
                        self._learn_fresh_size_unlocked(rss)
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
                self._reserved_dirty = True  # the stand-in VM changed size: count again
                return "OK 2 9344"
            if cmd.startswith("VERIFY"):
                return f"OK 9344 9344 {rec.numeric_id}"
            if cmd == "PING":
                return "PONG"
            if cmd == "RNG":
                return f"RNG {os.urandom(16).hex()}"
            return "OK"
        try:
            return vsock_rpc(rec.vsock_path, self.cfg.vsock_port, cmd, timeout_s=timeout_s)
        except Exception as exc:
            # A pager that stopped on an integrity or read error leaves the
            # guest blocked on a fault. Turn that into an error that names
            # the agent, and stop the VM instead of letting it hang.
            reason = self._pager_failure(rec)
            if reason is None:
                raise
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
                rec.state = VMState.ERROR
            # Neither a failed freeze nor a failed wake: it counts as lost state.
            self._note_state_lost(rec, f"agent {agent_id}: {reason}")
            raise SnapshotIntegrityError(f"agent {agent_id}: {reason}") from exc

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

    # --- Admission reserve ---
    #
    # Admission compares  memory in use + reservations + what the new VM needs
    # with the admission cap. Before the reserve existed, a reservation lasted
    # only for the wake itself. A VM that was just thawed is small, and it
    # grows back while its tool runs, so that growth was in no sum, and
    # admission let in more VMs than the cap holds.
    #
    # With admission_reserve on, every admitted VM carries its own reservation:
    #   expect: the size it is expected to reach. For a thaw, the size
    #           recorded at its last freeze, which is never less than the size
    #           it was still expected to reach then. A snapshot of unknown
    #           size counts at the guest size. For a first wake, the size of a
    #           fresh VM: the larger of what the caller gave (fresh_vm_mb) and
    #           what was learned, and at least the old in-flight reserve.
    #   margin: admission_burst_mb, for a tool burst, while the VM is busy.
    # It counts as  max(0, expect - what it holds now) + margin.  The expect
    # part is not dropped when the VM reaches that size: it stays as a floor,
    # and it rises to the VM's size at the end of each tool. So a VM that
    # gets smaller and grows back is in the sum all the time. The expect part
    # ends when the VM is frozen again; a wake that does not succeed,
    # destroy_agent and stop() end it too. A freeze records the largest of
    # the size now, this floor and the size recorded at an earlier freeze,
    # so the record of a VM does not fall. The margin ends when the tool
    # ends (release_after_turn).
    #
    # What this rule does not do (the conditions are in the module text):
    #   - A live VM that starts a tool is never held back. Its margin counts
    #     for later wakes. stats.margin_overruns counts the starts at which
    #     the cap would not hold if every live VM burst by its margin.
    #   - With no VM live and nothing reserved, a VM goes in even when it
    #     does not fit (the escape). It is logged and counted in
    #     stats.admission_escapes.
    #   - Growth past the recorded size plus the margin is in no sum.

    def _admission_gated(self) -> bool:
        # When swap_max_mb > 0 and reaper is not running (plain Linux swap baseline),
        # never gate admission — let Linux swap overcommit directly inside cgroup v2.
        return not (
            self.cfg.swap_max_mb > 0
            and (self._reaper_thread is None or not self._reaper_thread.is_alive())
        )

    def _burst_margin_bytes(self) -> int:
        return int(self.admission_burst_mb * 1024 * 1024)

    def _vm_rss_bytes(self, rec: AgentRecord) -> int:
        """What the VM holds now (0 when it has no process)."""
        if self.mock_runtime:
            return int(self._mock_vm_rss_bytes.get(rec.agent_id, 0))
        return read_proc_vmrss_bytes(rec.fc_pid) if rec.fc_pid > 0 else 0

    def _expected_bytes(self, rec: AgentRecord, cold: bool) -> int:
        """The size a VM is expected to reach after this wake."""
        if not cold and rec.frozen_rss_bytes > 0:
            return rec.frozen_rss_bytes
        if not cold or self._may_adopt_snapshot(rec):
            # A snapshot whose size nobody recorded, for example one that a
            # cold fork adopts from disk. Its size can be anything up to the
            # guest size, so that is what counts.
            return rec.tier_mb * 1024 * 1024
        # A first wake: the size of a fresh VM. The larger of what the caller
        # gave and what was learned, and never less than the reserve that a
        # wake had before.
        given = rec.fresh_bytes or int(self.fresh_vm_mb * 1024 * 1024)
        return int(max(given, self._fresh_grown_bytes, self._compute_reserve_bytes()))

    def _may_adopt_snapshot(self, rec: AgentRecord) -> bool:
        """Will a cold fork of this agent restore a snapshot that is already on disk?"""
        if self.mock_runtime or self.existing_snapshot_policy != "adopt" or rec.discard_snapshot:
            return False
        try:
            return snapshot_gen_path(self._snapshot_target(rec)).exists()
        except OSError:
            return False

    def _learn_fresh_size_unlocked(self, rss: int) -> None:
        # Rise at once, fall slowly: a reserve that is too small is the fault to avoid.
        if rss <= 0:
            return
        if rss >= self._fresh_grown_bytes:
            self._fresh_grown_bytes = float(rss)
        else:
            self._fresh_grown_bytes = 0.75 * self._fresh_grown_bytes + 0.25 * float(rss)

    def _note_size_at_freeze_unlocked(self, rec: AgentRecord) -> None:
        """Call before the VM's memory goes away: its size is what its next thaw is expected to reach."""
        rss = self._vm_rss_bytes(rec)
        if rss > 0:
            # Never less than the size it was expected to reach, and never
            # less than the size recorded at an earlier freeze of this VM: a
            # VM that is small at this freeze (a short turn, a trim, a tool
            # that gave memory back) can be as large as before at its next tool.
            rec.frozen_rss_bytes = max(rss, rec.reserve_expect_bytes, rec.frozen_rss_bytes)
            if rec.first_cycle:
                self._learn_fresh_size_unlocked(rss)
        rec.first_cycle = False

    def _drop_reservation_unlocked(self, rec: AgentRecord) -> None:
        if rec.reserve_expect_bytes or rec.reserve_margin_bytes:
            rec.reserve_expect_bytes = 0
            rec.reserve_margin_bytes = 0
            self._reserved_dirty = True
        self._waking.discard(rec.agent_id)

    def _reserved_bytes_unlocked(self) -> int:
        """Sum of all reservations that admission counts on top of the memory in use.

        Reads each VM that has not reached its expected size yet, so the
        result is kept for 50 ms unless a reservation changed.
        """
        if not self.admission_reserve:
            return self._inflight_est_bytes
        now = time.monotonic()
        if not self._reserved_dirty and (now - self._reserved_cache[0]) < 0.05:
            return self._reserved_cache[1] + self._inflight_est_bytes
        total = 0
        for rec in self._agents.values():
            if rec.reserve_expect_bytes > 0:
                # The expected size is not dropped when the VM reaches it. It
                # stays as a floor until the VM is frozen: a VM that gets
                # smaller and grows back counts at that floor all the time.
                # The floor does not rise here, where a read can see a tool
                # burst. It rises when a tool ends (release_after_turn).
                short = rec.reserve_expect_bytes - self._vm_rss_bytes(rec)
                if short > 0:
                    total += short
            total += rec.reserve_margin_bytes
        self._reserved_cache = (now, total)
        self._reserved_dirty = False
        if total + self._inflight_est_bytes > self.stats.peak_reserved_bytes:
            self.stats.peak_reserved_bytes = total + self._inflight_est_bytes
        return total + self._inflight_est_bytes

    def reserved_bytes(self) -> int:
        """What admission counts now on top of the memory in use."""
        with self._lock:
            self._reserved_dirty = True
            return self._reserved_bytes_unlocked()

    def _reserve_admission(self, timeout_s: float | None) -> int:
        if not self._admission_gated():
            return 0
        if self.admission_reserve:
            return self._reserve_admission_per_vm(timeout_s)
        reserve = self._compute_reserve_bytes()
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None

        with self._admit_cond:
            self._waiting_admitters += 1
            if reserve > self._max_waiting_reserve:
                self._max_waiting_reserve = reserve
            waited = False
            try:
                while True:
                    if waited:
                        self._raise_if_stopped("a wake waited for room")
                    # Re-read memory_max_bytes dynamically so elastic RAM growth/shrink
                    # takes effect immediately on blocked admission waiters.
                    cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
                    cur = self.cgroup.read_effective_memory_bytes()
                    fits = cur + self._inflight_est_bytes + reserve <= cap_bytes
                    if fits or (self.live_vm_count() == 0 and self._inflight_est_bytes == 0):
                        if not fits:
                            self._note_escape_unlocked(cur + reserve, cap_bytes)
                        self._inflight_est_bytes += reserve
                        return reserve

                    self._raise_if_stopped("a wake waited for room")
                    waited = True
                    self.stats.admit_waits += 1
                    self._admit_cond.notify_all()
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            # Past the deadline the wake fails. It is not let in above the admission cap.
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

    def _reserve_admission_per_vm(self, timeout_s: float | None) -> int:
        """Admission with the reserve on. Returns the bytes that _release_admission gives back.

        Called from acquire_hot, the reservation goes to the VM's record and
        outlives the wake, so 0 comes back. Called without a record (by a
        caller of its own), it is a plain in-flight reservation.
        """
        rec: AgentRecord | None = getattr(self._admit_tl, "rec", None)
        cold = bool(getattr(self._admit_tl, "cold", True))
        old_reserve = self._compute_reserve_bytes()
        cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None

        with self._admit_cond:
            if rec is not None:
                expect, margin = self._expected_bytes(rec, cold), self._burst_margin_bytes()
                need = expect + margin
            else:
                expect, margin, need = 0, 0, old_reserve
            self._waiting_admitters += 1
            if need > self._max_waiting_reserve:
                self._max_waiting_reserve = need
            waited_for_rule = False
            notified = False
            waited = False
            try:
                while True:
                    if waited:
                        # stop() makes room by ending every VM. A wake that was
                        # waiting must not go in after it.
                        self._raise_if_stopped("a wake waited for room")
                    # Elastic RAM: follow a resized memory.max and count only the
                    # non-reclaimable working set (clean inactive_file excluded).
                    cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
                    cur = self.cgroup.read_effective_memory_bytes()
                    reserved = self._reserved_bytes_unlocked()
                    fits = cur + reserved + need <= cap_bytes
                    if fits or (self.live_vm_count() == 0 and reserved == 0):
                        if not fits:
                            # The escape: with no VM live and nothing reserved,
                            # nothing can make more room, so the VM goes in
                            # above the rule. A wake would else wait for ever.
                            self._note_escape_unlocked(cur + need, cap_bytes)
                        if rec is None:
                            self._inflight_est_bytes += need
                            self._reserved_bytes_unlocked()  # for the peak counter
                            return need
                        rec.reserve_expect_bytes, rec.reserve_margin_bytes = expect, margin
                        self._waking.add(rec.agent_id)
                        self._reserved_dirty = True
                        self._reserved_bytes_unlocked()  # for the peak counter
                        return 0

                    self._raise_if_stopped("a wake waited for room")
                    waited = True
                    self.stats.admit_waits += 1
                    if not waited_for_rule:
                        # Would the wake have gone in with a reserve for wakes in flight only?
                        old_inflight = self._inflight_est_bytes + len(self._waking) * old_reserve
                        if cur + old_inflight + old_reserve <= cap_bytes:
                            waited_for_rule = True
                            self.stats.reserve_waits += 1
                    if not notified:
                        # Wake the reaper once. It looks again every 25 ms by itself, and a
                        # notify on every turn of this loop would only wake the other waiters.
                        notified = True
                        self._admit_cond.notify_all()
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise AdmissionTimeoutError(
                                f"Hard admission cap ({cap_bytes // (1024*1024)} MiB) stayed full for "
                                f"{timeout_s}s: {cur // (1024*1024)} MiB in use, "
                                f"{reserved // (1024*1024)} MiB reserved, {need // (1024*1024)} MiB needed"
                            )
                        wait_s = min(0.05, rem)
                    else:
                        wait_s = 0.05
                    self._admit_cond.wait(timeout=wait_s)
            finally:
                self._waiting_admitters = max(0, self._waiting_admitters - 1)
                if self._waiting_admitters == 0:
                    self._max_waiting_reserve = 0

    def _note_escape_unlocked(self, counted: int, cap_bytes: int) -> None:
        """A VM was let in above the admission rule. Never silent: a run must be able to show it."""
        self.stats.admission_escapes += 1
        log.warning(
            "admission let a VM in above its rule (escape %d): %d MiB counted against an admission cap of "
            "%d MiB, with no VM live and nothing reserved",
            self.stats.admission_escapes, counted // (1024 * 1024), cap_bytes // (1024 * 1024),
        )

    def _release_admission(self, reserved: int) -> None:
        with self._admit_cond:
            self._inflight_est_bytes = max(0, self._inflight_est_bytes - reserved)
            self._admit_cond.notify_all()

    def _reaper_needs_reclaim(self, wm_bytes: int, cap_bytes: int) -> bool:
        cur = self.cgroup.read_effective_memory_bytes()
        with self._lock:
            # With the admission reserve on this is the sum of all reservations,
            # so the reaper makes room for what admitted VMs will still grow.
            inflight = self._reserved_bytes_unlocked()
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
                inflight = self._reserved_bytes_unlocked()
            if (cur + inflight) <= safe_ceiling:
                return True
            if not self._reclaim_one_victim(emergency=True):
                break
        cur = self.cgroup.read_effective_memory_bytes()
        with self._lock:
            inflight = self._reserved_bytes_unlocked()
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
                "inflight_bytes": self._reserved_bytes_unlocked(),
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
        # The simple order (cfg.reaper_order "oldest_idle"): the VM with the longest
        # time since its last use, and none of smart_mode's two rules.
        smart = self.cfg.smart_mode and self.cfg.reaper_order != "oldest_idle"

        for rec in self._agents.values():
            if rec.busy or rec.state not in (VMState.HOT, VMState.TRIMMED):
                continue

            age = now - rec.last_active_ts
            # Honor cooldown + exponential backoff on repeated freezes within thrash window
            eff_cooldown = self.cfg.cooldown_s
            if smart and rec.recent_freeze_count >= 2:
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
                smart
                and not emergency
                and action == "freeze"
                and rec.phase == AgentPhase.THINKING
                and rec.expected_idle_s < 0.35
            ):
                self.stats.breakeven_skips += 1
                continue

            if self.cfg.reaper_order == "oldest_idle":
                # Lowest first, so the oldest last use. Equal times keep the agents' order.
                candidates.append((rec.last_active_ts, rec, action))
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
            # The reaper's choice: a freeze's wait for the slot starts here.
            rec.freeze_chosen_ns = time.monotonic_ns() if action == "freeze" else 0
            # The busy mark stays this trim's or freeze's until it ends, also
            # through a destroy_agent: a wake of the id that comes after the
            # destroy waits, and so does a new registration of the id. So no
            # fork of the id starts beside a freeze of its older VM, and no
            # wake takes the state that a trim sets for a VM that is gone.
            rec.freeze_under_way = True
            destroys = rec.destroy_count

        # The steps of the admission reserve are here, around the calls, and not
        # only inside _trim_vm and _freeze_vm: a subclass that replaces one of
        # them must not have to know about the reserve.
        reserve = self.admission_reserve and self._admission_gated()
        try:
            if action == "trim":
                if reserve:
                    with self._lock:
                        # A trimmed VM pages its memory back in when its next
                        # tool runs. Expect the size it has now, from before
                        # the trim, so that the room the trim makes is not
                        # given to another VM.
                        rec.reserve_expect_bytes = max(rec.reserve_expect_bytes, self._vm_rss_bytes(rec))
                        self._reserved_dirty = True
                try:
                    self._trim_vm(rec)
                finally:
                    with self._lock:
                        self._reserved_dirty = True  # the VM changed size: count again
                with self._lock:
                    if rec.destroy_count != destroys:
                        # Destroyed since the choice: there is no VM to call trimmed.
                        # The state stays as destroy_agent left it, and no trim counts.
                        return False
                    rec.state = VMState.TRIMMED
                    rec.last_state_change_ts = time.monotonic()
                    self.stats.trims += 1
            else:
                if self.admission_reserve:
                    with self._lock:
                        self._note_size_at_freeze_unlocked(rec)
                self._freeze_vm(rec)
                now = time.monotonic()
                with self._lock:
                    if rec.destroy_count != destroys:
                        # Destroyed since the choice: the agent is not frozen, it is gone.
                        raise FreezeOfDestroyedAgentError(f"agent {rec.agent_id} was destroyed during its freeze")
                    # The VM's memory is gone or parked: so is what admission counted for it.
                    self._drop_reservation_unlocked(rec)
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
                self.stats.freeze_errors += 1
            return False
        finally:
            with self._lock:
                rec.busy = False
                rec.freeze_under_way = False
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

        if self._prepare_cold_fork(rec, g_vmstate, g_mem):
            # A committed snapshot was already on disk (coordinator restart):
            # restore it instead of forking over it.
            rec.has_snapshot = True
            self._restore_frozen(rec)
            with self._lock:
                self.stats.snapshots_adopted += 1
            return

        rec.has_snapshot = True
        if self.lost_period_marks:
            # A live period from golden starts here.
            self._settle_restart_mark(rec, 0)
            self._write_live_mark(rec, 0)
        self._launch_and_load_snapshot(rec, g_mem)
        with self._lock:
            self.stats.forks += 1

    def _restore_frozen(self, rec: AgentRecord, *, resume_vm: bool = True) -> None:
        """Bring a frozen VM back from its snapshot.

        resume_vm=False loads the snapshot and leaves the VM paused (see
        `_launch_and_load_snapshot`). The agent stays FROZEN for the
        coordinator. Its next wake comes here again with the default, finds
        the loaded VM and sends the one resume. `stats.restores` counts that
        wake, not the load.
        """
        if rec.tier_mb not in self._golden_paths:
            raise RuntimeError(f"No golden snapshot registered for tier {rec.tier_mb} MiB")
        _, g_mem = self._golden_paths[rec.tier_mb]

        if self.mock_runtime:
            if not resume_vm:
                # The stand-in for a loaded, paused VM holds no memory.
                with self._lock:
                    rec.resume_pending = True
                    self.stats.unresumed_loads += 1
                return
            with self._lock:
                if rec.resume_pending:
                    rec.resume_pending = False
                    self.stats.resumes_sent += 1
            self._mock_vm_rss_bytes[rec.agent_id] = int((45.0 + rec.est_dirty_mb) * 1024 * 1024)
            self._sync_mock_cgroup()
            with self._lock:
                self.stats.restores += 1
            return

        if rec.resume_pending and resume_vm:
            if rec.fc_proc is not None and rec.fc_proc.poll() is None:
                self._resume_loaded_vm(rec)
                with self._lock:
                    self.stats.restores += 1
                return
            # The process that was loaded for this wake is gone. End what is
            # left of it and start again from the snapshot. The reservation
            # that this wake got at admission stays.
            with self._lock:
                self._terminate_rec_procs_unlocked(rec, keep_reservation=True)

        # Finish or drop any interrupted merge, then check that the bitmap and
        # the vmstate belong to the committed generation. Raises
        # SnapshotIntegrityError (naming the agent) instead of serving a mix.
        self._prepare_restore(rec)
        if self.lost_period_marks:
            # A live period starts from the generation that was just checked
            # (rec.snapshot_gen, after any journal recovery), before the VM runs.
            self._settle_restart_mark(rec, rec.snapshot_gen)
            self._write_live_mark(rec, rec.snapshot_gen)
        if resume_vm:
            self._launch_and_load_snapshot(rec, g_mem)
        else:
            # The keyword is passed only when it is false, so that a subclass
            # that replaces _launch_and_load_snapshot with its older signature
            # still works for every caller that leaves the keyword out.
            self._launch_and_load_snapshot(rec, g_mem, resume_vm=False)
        with self._lock:
            rec.needs_verify = False
            if resume_vm:
                self.stats.restores += 1

    # --- Crash-safe snapshot helpers ---

    def _snapshot_target(self, rec: AgentRecord) -> Path:
        return rec.mem_delta_path if self.cfg.backend == "uffd" else rec.mem_full_path

    def _snapshot_files(self, rec: AgentRecord) -> list[Path]:
        target = self._snapshot_target(rec)
        files = [rec.vmstate_path, target, snapshot_gen_path(target), snapshot_redo_path(target),
                 Path(str(snapshot_redo_path(target)) + ".tmp")]
        if self.cfg.backend == "uffd":
            files += [rec.dirty_bm_path, rec.hot_bm_path]
        return files

    def _recover_snapshot(self, rec: AgentRecord) -> dict[str, Any]:
        """Finish a committed merge (roll forward) or drop an uncommitted one.

        Returns merge_diff's report; "recovered" is "clean", "replayed" or
        "discarded_uncommitted". Raises SnapshotIntegrityError naming the agent.
        """
        target = self._snapshot_target(rec)
        redo = snapshot_redo_path(target)
        redo_tmp = Path(str(redo) + ".tmp")
        if not redo.exists() and not redo_tmp.exists():
            return {"recovered": "clean"}
        cmd = [self.merge_bin, "--recover", "--target", str(target), "--vmstate", str(rec.vmstate_path)]
        if self.cfg.backend == "uffd":
            cmd += ["--bitmap", str(rec.dirty_bm_path)]
        if self.cfg.merge_in_cgroup:
            cmd = self.cgroup.run_in_cgroup_cmd(cmd)
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=self.merge_timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SnapshotIntegrityError(
                f"agent {rec.agent_id}: snapshot recovery could not finish ({exc}); "
                f"journal {redo} is still pending"
            ) from exc
        if res.returncode != 0:
            raise SnapshotIntegrityError(
                f"agent {rec.agent_id}: snapshot recovery failed (exit {res.returncode}): "
                f"{res.stderr.strip()[-400:]}"
            )
        try:
            info = json.loads(res.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            info = {"recovered": "unknown"}
        if info.get("recovered") == "replayed":
            with self._lock:
                self.stats.snapshots_recovered += 1
            log.warning("agent %s: rolled an interrupted merge forward to generation %s",
                        rec.agent_id, info.get("gen"))
        return info

    def _verify_snapshot(self, rec: AgentRecord) -> dict[str, int]:
        """Check the bitmap and the vmstate against the generation record."""
        target = self._snapshot_target(rec)
        gen_path = snapshot_gen_path(target)
        who = f"agent {rec.agent_id}"
        if snapshot_redo_path(target).exists():
            raise SnapshotIntegrityError(f"{who}: a committed merge is still pending in {target}.redo")
        try:
            gen = read_gen_record(gen_path)
        except (OSError, ValueError, KeyError) as exc:
            raise SnapshotIntegrityError(f"{who}: generation record {gen_path} is unreadable ({exc})") from exc
        if gen is None:
            raise SnapshotIntegrityError(f"{who}: no generation record at {gen_path}; refusing to restore")
        try:
            if target.stat().st_size < gen["target_size"]:
                raise SnapshotIntegrityError(
                    f"{who}: {target} is shorter than generation {gen['gen']} needs "
                    f"({target.stat().st_size} < {gen['target_size']} bytes)"
                )
            if gen["bm_bytes"] > 0:
                size, crc = _crc32_file(rec.dirty_bm_path)
                if size != gen["bm_bytes"] or crc != gen["bm_crc"]:
                    raise SnapshotIntegrityError(
                        f"{who}: dirty bitmap does not belong to generation {gen['gen']} "
                        f"(checksum mismatch in {rec.dirty_bm_path})"
                    )
            if gen["vmstate_bytes"] > 0:
                size, crc = _crc32_file(rec.vmstate_path)
                if size != gen["vmstate_bytes"] or crc != gen["vmstate_crc"]:
                    raise SnapshotIntegrityError(
                        f"{who}: vmstate does not belong to generation {gen['gen']} "
                        f"(checksum mismatch in {rec.vmstate_path})"
                    )
            if gen["gen"] == 0 and self.cfg.backend == "file" and not rec.forked_here:
                # Generation 0 of the File backend is a plain copy of golden
                # that nobody synced, and File mode has no bitmap to check it
                # with. Only the coordinator that made the copy may trust it
                # unseen. Any other one compares it with golden first. (After
                # a restart a cold fork makes a new copy and never comes here.)
                g_mem = self._golden_paths[rec.tier_mb][1] if rec.tier_mb in self._golden_paths else None
                if g_mem is None or not _same_bytes(target, g_mem):
                    raise SnapshotIntegrityError(
                        f"{who}: {target} is at generation 0 but is not a whole copy of the golden "
                        f"image (a fork that was never synced?); refusing to restore it"
                    )
            if gen["wit_set"]:
                # The record names one page that its generation wrote. If the
                # target does not hold it, the target is not this snapshot's
                # file: for example the fresh copy of a later fork next to an
                # older fork's record.
                with open(target, "rb") as f:
                    f.seek(gen["wit_page"] * 4096)
                    page = f.read(4096)
                if len(page) != 4096 or (zlib.crc32(page) & 0xFFFFFFFF) != gen["wit_crc"]:
                    raise SnapshotIntegrityError(
                        f"{who}: page {gen['wit_page']} of {target} is not the page that generation "
                        f"{gen['gen']} wrote: the file does not belong to this record"
                    )
        except OSError as exc:
            raise SnapshotIntegrityError(f"{who}: snapshot file missing or unreadable ({exc})") from exc
        rec.snapshot_gen = gen["gen"]
        return gen

    def _record_gen(self, rec: AgentRecord) -> int:
        """Generation in the record on disk (0 when there is no record)."""
        gen_path = snapshot_gen_path(self._snapshot_target(rec))
        try:
            gen = read_gen_record(gen_path)
        except (OSError, ValueError, KeyError) as exc:
            raise SnapshotIntegrityError(
                f"agent {rec.agent_id}: generation record {gen_path} is unreadable ({exc})"
            ) from exc
        return 0 if gen is None else gen["gen"]

    def _prepare_restore(self, rec: AgentRecord) -> dict[str, int]:
        """Everything a restore must do before the pager may read the snapshot."""
        target = self._snapshot_target(rec)
        redo = snapshot_redo_path(target)
        if redo.exists() or Path(str(redo) + ".tmp").exists():
            self._recover_snapshot(rec)
            rec.needs_verify = True
        return self._verify_snapshot(rec)

    def _pager_integrity_args(self, rec: AgentRecord) -> list[str]:
        args = ["--gate-stale-ms", str(self.gate_stale_ms)]
        if rec.needs_verify or self.verify_delta_on_restore:
            args.append("--verify-holes")
        return args

    def _pager_failure(self, rec: AgentRecord) -> str | None:
        """Why the pager stopped, when it stopped with an error; else None."""
        proc = rec.uffd_proc
        if proc is None or proc.poll() is None or proc.returncode in (0, -signal.SIGTERM, -signal.SIGKILL):
            return None
        msg = ""
        try:
            msg = (rec.snap_dir / "uffd.stderr").read_text(encoding="utf-8", errors="replace").strip()[-400:]
        except OSError:
            pass
        return f"pager stopped with exit code {proc.returncode}: {msg or 'no message'}"

    def _set_aside_snapshot(self, rec: AgentRecord, why: str) -> Path | None:
        """Move an existing snapshot out of the way. Nothing is truncated or deleted."""
        present = [p for p in self._snapshot_files(rec) if p.exists()]
        if not present:
            return None
        stale = rec.snap_dir / f"stale-{time.time_ns()}"
        stale.mkdir(mode=0o700)
        for p in present:
            os.replace(p, stale / p.name)
        # Make the moves durable as one step, before any new file takes an old name.
        fsync_dir(stale)
        fsync_dir(rec.snap_dir)
        with self._lock:
            self.stats.snapshots_set_aside += 1
        log.warning("agent %s: %s; moved %d file(s) to %s", rec.agent_id, why, len(present), stale)
        return stale

    def _prepare_cold_fork(self, rec: AgentRecord, g_vmstate: Path, g_mem: Path) -> bool:
        """Lay out a fresh generation-0 snapshot, or report a committed one to adopt.

        Returns True when the directory already holds a committed snapshot of
        this golden and the policy is "adopt". A cold fork never truncates an
        existing delta: files of unknown value are moved aside first.
        """
        if self.cfg.backend == "file" and self.cfg.share_golden_file:
            # No-freeze swap baseline: share single read-only mem.golden inode
            # via MAP_PRIVATE so Linux page cache shares clean base pages across VMs.
            shutil.copy2(g_vmstate, rec.vmstate_path)
            os.chmod(rec.vmstate_path, 0o600)
            rec.mem_full_path = g_mem
            return False

        target = self._snapshot_target(rec)
        gen_path = snapshot_gen_path(target)
        g_stat = g_mem.stat()
        g_size = g_stat.st_size

        if rec.discard_snapshot:
            # destroy_agent() gave the old snapshot up: drop its commit markers.
            for p in (snapshot_redo_path(target), Path(str(snapshot_redo_path(target)) + ".tmp"), gen_path):
                p.unlink(missing_ok=True)
            rec.discard_snapshot = False
        else:
            gen: dict[str, int] | None
            unreadable = ""
            try:
                self._recover_snapshot(rec)
                gen = read_gen_record(gen_path)
            except SnapshotIntegrityError as exc:
                # A journal that cannot be replayed here, for example one of
                # another fork. With "set_aside" the files move away with it
                # and the fork starts fresh. The other policies refuse.
                if self.existing_snapshot_policy != "set_aside":
                    raise
                gen, unreadable = None, str(exc)
            except (OSError, ValueError, KeyError) as exc:
                gen, unreadable = None, str(exc)
            if gen is not None and gen["gen"] >= 1:
                same_base = gen["target_size"] == g_size and (
                    gen["base_size"] == 0
                    or (
                        gen["base_size"] == g_size
                        and gen["base_ino"] == g_stat.st_ino
                        and gen["base_mtime_ns"] == g_stat.st_mtime_ns
                    )
                )
                if same_base and self.existing_snapshot_policy == "adopt":
                    rec.needs_verify = True
                    return True
                if self.existing_snapshot_policy == "refuse":
                    raise SnapshotIntegrityError(
                        f"agent {rec.agent_id}: a committed snapshot (generation {gen['gen']}) "
                        f"already exists in {rec.snap_dir}; refusing to fork over it"
                    )
                aside = self._set_aside_snapshot(
                    rec,
                    "committed snapshot set aside by policy" if same_base
                    else "committed snapshot belongs to another golden image",
                )
                if self.lost_period_marks and aside is not None:
                    rec.restart_set_aside = True
            elif gen is None and (target.exists() or unreadable):
                # No readable record: this may be a snapshot from before the
                # generation record existed, or a damaged one. Keep it.
                if self.existing_snapshot_policy == "refuse":
                    raise SnapshotIntegrityError(
                        f"agent {rec.agent_id}: {rec.snap_dir} holds snapshot files without a readable "
                        f"generation record; refusing to fork over them"
                    )
                aside = self._set_aside_snapshot(rec, "snapshot files without a readable generation record")
                if self.lost_period_marks and aside is not None:
                    rec.restart_set_aside = True
            # else: generation 0 (a fork that was never frozen) holds no state.

        # Copy tiny vmstate (~20 KiB) per agent
        shutil.copy2(g_vmstate, rec.vmstate_path)
        os.chmod(rec.vmstate_path, 0o600)

        bm_bytes = 0
        bm_crc = 0
        if self.cfg.backend == "file":
            # Zero-copy XFS reflink clone of mem.golden -> mem.full
            tmp = Path(str(rec.mem_full_path) + ".fork")
            cp = subprocess.run(
                ["cp", "--reflink=auto", str(g_mem), str(tmp)],
                capture_output=True,
                check=False,
            )
            if cp.returncode != 0:
                raise RuntimeError(f"reflink copy failed: {cp.stderr.decode()}")
            os.chmod(tmp, 0o600)
            os.replace(tmp, rec.mem_full_path)
        else:
            # Layered UFFD: sparse empty mem.delta + zero dirty.bm. Each file is
            # created under a new name and renamed into place, never opened
            # with truncation over an existing one.
            bm_bytes = ((g_size + 4095) // 4096 + 7) // 8
            for path, size in ((rec.mem_delta_path, g_size), (rec.dirty_bm_path, bm_bytes)):
                tmp = Path(str(path) + ".fork")
                with open(tmp, "wb") as f:
                    f.truncate(size)
                os.chmod(tmp, 0o600)
                os.replace(tmp, path)
            bm_crc = zlib.crc32(bytes(bm_bytes)) & 0xFFFFFFFF

        vm_size, vm_crc = _crc32_file(rec.vmstate_path)
        write_gen_record(
            gen_path,
            {
                "gen": 0,
                "total_pages": (g_size + 4095) // 4096,
                "target_size": g_size,
                "bm_bytes": bm_bytes,
                "bm_crc": bm_crc,
                "vmstate_bytes": vm_size,
                "vmstate_crc": vm_crc,
                # A random id for this fork. merge_diff copies it into every
                # journal and every later record, and replays a journal only
                # next to a record with the same id. Generation numbers start
                # at 0 again for every fork, so they cannot tell forks apart.
                "fork_id": secrets.randbits(62) + 1,
            },
        )
        # One directory sync for all names of the fork. After it, a power loss
        # can no longer leave a part of this fork next to a part of an older
        # one, whatever order the file system keeps name changes in. The
        # content is not synced here: merge_diff does that before a commit.
        fsync_dir(rec.snap_dir)
        rec.snapshot_gen = 0
        rec.needs_verify = False
        rec.forked_here = True
        return False

    def _launch_and_load_snapshot(
        self, rec: AgentRecord, g_mem: Path, *, track_dirty_pages: bool = True, resume_vm: bool = True
    ) -> None:
        """Start the pager (uffd backend) and Firecracker, then load the snapshot.

        track_dirty_pages=False loads without KVM dirty-page tracking. A VM
        loaded that way cannot take a Diff snapshot, so it cannot be frozen by
        `_freeze_vm`; it is for baselines that only ever take Full snapshots.

        resume_vm=False loads the snapshot and sends no resume. Firecracker
        leaves such a VM in its Paused state: the process, the KVM VM and the
        memory slots exist, and no vCPU runs. The guest is not waited for,
        because it cannot answer. The record is marked `resume_pending`, and
        the next wake of the agent sends the one resume (`_resume_loaded_vm`).
        With the Uffd backend the pager runs from before the load until the VM
        ends: Firecracker connects to it during the load.
        """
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
            if self.cfg.uffd_prefetch_hot and resume_vm:
                # Not for a VM that stays paused: a prefetch would map guest
                # pages that no vCPU asked for.
                uffd_cmd += ["--hot-bitmap", str(rec.hot_bm_path), "--prefetch-hot"]
            if self.cfg.uffd_zero_fastpath:
                uffd_cmd.append("--zero-fastpath")
            uffd_cmd += self._pager_integrity_args(rec)

            # Keep the pager's last words: it explains a refusal on stderr.
            with open(rec.snap_dir / "uffd.stderr", "wb") as pager_err:
                uffd_proc = self.cgroup.spawn_in_cgroup(uffd_cmd, stderr=pager_err)
            with self._lock:
                rec.uffd_proc = uffd_proc
                rec.uffd_pid = uffd_proc.pid
                self._tracked_pids.add(uffd_proc.pid)
            try:
                wait_file(rec.uffd_sock_path, uffd_proc, timeout_s=10.0)
            except Exception as exc:
                reason = self._pager_failure(rec)
                with self._lock:
                    self._terminate_rec_procs_unlocked(rec)
                if reason is not None:
                    raise SnapshotIntegrityError(f"agent {rec.agent_id}: {reason}") from exc
                raise

        fc_proc = self._spawn_firecracker(rec.sock_dir, rec.api_sock_path)
        with self._lock:
            rec.fc_proc = fc_proc
            rec.fc_pid = fc_proc.pid
            self._tracked_pids.add(fc_proc.pid)

        try:
            launch_deadline = time.monotonic() + self.launch_timeout_s
            wait_file(rec.api_sock_path, fc_proc, timeout_s=self.launch_timeout_s)
            mem_backend = (
                {"backend_type": "Uffd", "backend_path": str(rec.uffd_sock_path)}
                if self.cfg.backend == "uffd"
                else {"backend_type": "File", "backend_path": str(rec.mem_full_path)}
            )
            load_body: dict[str, Any] = {
                "snapshot_path": str(rec.vmstate_path),
                "mem_backend": mem_backend,
                "track_dirty_pages": bool(track_dirty_pages),
                "resume_vm": bool(resume_vm),
            }
            # The socket file can exist before Firecracker listens on it: the
            # first request is retried while the connect is refused, up to
            # the launch deadline. Past it, say which agent's VM did not answer.
            try:
                status, raw = fc_api_first_request(
                    rec.api_sock_path, "PUT", "/snapshot/load", load_body, fc_proc, launch_deadline
                )
            except (ConnectionRefusedError, FileNotFoundError) as exc:
                raise RuntimeError(
                    f"agent {rec.agent_id}: the VM's API socket {rec.api_sock_path} refused every "
                    f"connect for {self.launch_timeout_s:.1f} s ({exc})"
                ) from exc
            except RuntimeError as exc:
                raise RuntimeError(f"agent {rec.agent_id}: {exc}") from exc
            if status >= 300 and "track_dirty_pages" in raw:
                # Fallback for older Firecracker API field name
                load_body.pop("track_dirty_pages", None)
                load_body["enable_diff_snapshots"] = bool(track_dirty_pages)
                self._fc_ok(rec.api_sock_path, "PUT", "/snapshot/load", load_body)
            elif status >= 300:
                raise RuntimeError(f"Firecracker PUT /snapshot/load failed ({status}): {raw}")

            if resume_vm:
                wait_guest_ready(rec.vsock_path, self.cfg.vsock_port, fc_proc, timeout_s=30.0)
            else:
                with self._lock:
                    rec.resume_pending = True
                    self.stats.unresumed_loads += 1
        except Exception as exc:
            reason = self._pager_failure(rec)
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
            if reason is not None:
                raise SnapshotIntegrityError(f"agent {rec.agent_id}: {reason}") from exc
            raise

    def _resume_loaded_vm(self, rec: AgentRecord) -> None:
        """Resume a VM that was loaded with resume_vm false, and wait for its guest.

        One load gets one resume: the mark is cleared before the request goes
        out, so nothing sends a second one, whatever comes of the first.
        """
        with self._lock:
            rec.resume_pending = False
            fc_proc = rec.fc_proc
        try:
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Resumed"})
            with self._lock:
                self.stats.resumes_sent += 1
            wait_guest_ready(rec.vsock_path, self.cfg.vsock_port, fc_proc, timeout_s=30.0)
        except Exception as exc:
            reason = self._pager_failure(rec)
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
            if reason is not None:
                raise SnapshotIntegrityError(f"agent {rec.agent_id}: {reason}") from exc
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
        budget = self.cfg.merge_gate_budget_ms
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 <= budget <= 2147483647:
            # A value set on the config after the start. Refused before the pause, so
            # the VM goes on as it is and nothing is lost; the helper would refuse it
            # after the kill, and the freeze would roll back.
            raise ValueError(f"agent {rec.agent_id}: no freeze: merge_gate_budget_ms must be a whole "
                             f"number of ms from 0 (off) to 2147483647: {budget!r}")
        if self.admission_reserve:
            # What the VM holds now is what its next thaw is expected to grow back to.
            with self._lock:
                self._note_size_at_freeze_unlocked(rec)
        if self.mock_runtime:
            self._mock_vm_rss_bytes.pop(rec.agent_id, None)
            self._sync_mock_cgroup()
            with self._lock:
                self._drop_reservation_unlocked(rec)
                self.stats.diffs_merged += 1
                self.stats.diff_bytes_merged += int(rec.est_dirty_mb * 1024 * 1024)
            return

        vmstate_new = rec.snap_dir / "vmstate.new"
        diff_slot = Path(self.paths.diff_ring_path)
        # The wait for the one slot runs from the reaper's choice of this VM. A
        # caller that is not the reaper made no choice: the wait starts here.
        with self._lock:
            chosen_ns, rec.freeze_chosen_ns = rec.freeze_chosen_ns or time.monotonic_ns(), 0
            # Before the pause. A destroy_agent after this point moves the count:
            # the freeze then commits nothing more and changes nothing on the
            # record. The mark that this freeze may remove is the one that is
            # there now, the mark of the period that it ends.
            destroys, live_seq = rec.destroy_count, rec.live_mark_seq

        with self._diff_slot_lock:
            slot_locked_ns = time.monotonic_ns()
            if diff_slot.is_symlink() or diff_slot.exists():
                diff_slot.unlink()
            if vmstate_new.exists():
                vmstate_new.unlink()

            # 1. Pause VM & dump sparse KVM dirty-page Diff into tmpfs slot (billed to cgroup!)
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Paused"})
            try:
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
                # The slot holds guest memory at a fixed path: owner-only, never a symlink.
                self._secure_diff_slot(diff_slot)
            except Exception as exc:
                # The VM is paused and nothing was committed. Do not leave a
                # paused VM that still counts as HOT: the next command to it
                # would wait for its whole timeout. A destroy ended the VM
                # itself, and left nothing to resume, to stop or to bring back.
                destroyed = self._destroyed_since(rec, destroys)
                if not destroyed:
                    self._unpause_or_stop(rec, exc)
                for tmp_p in (diff_slot, vmstate_new):
                    try:
                        if tmp_p.is_symlink() or tmp_p.exists():
                            tmp_p.unlink()
                    except OSError:
                        pass
                if destroyed:
                    raise FreezeOfDestroyedAgentError(
                        f"agent {rec.agent_id} was destroyed during the snapshot of its freeze; nothing was committed"
                    ) from exc
                raise

            # 2. Immediately exit Firecracker & uffd_daemon so VM RAM drops to 0 MiB NOW!
            try:
                gen_before = self._record_gen(rec)
            except Exception:  # an unreadable record must not leave the VM paused
                gen_before = rec.snapshot_gen
            # The order of this freeze is "kill first": the VM is ended here,
            # and its new state becomes durable only when the merge commits.
            # Between the two stamps the state is in the diff slot alone.
            timing = self._freeze_timing_start(rec, diff_slot, gen_before + 1)
            timing.update(chosen_mono_ns=chosen_ns, slot_locked_mono_ns=slot_locked_ns,
                          slot_wait_ms=max(0, slot_locked_ns - chosen_ns) / 1e6)
            rollbacks_before = rec.rollbacks
            with self._lock:
                # A destroy since the start ended the VM itself. The processes
                # on the record, if any, are then of a later fork of the id.
                if rec.destroy_count == destroys:
                    vm_procs = [p for p in (rec.fc_proc, rec.uffd_proc) if p is not None]
                    self._terminate_rec_procs_unlocked(rec)
                    self._freeze_timing_exit(rec, timing, vm_procs)
                    # Procs are now dead: mark ERROR until the merge commits or rolls
                    # back, so a failed merge never leaves a dead VM falsely marked HOT.
                    rec.state = VMState.ERROR
                    # From here on the VM's state exists only in the diff slot. Name
                    # the generation this freeze is writing, so that whatever goes
                    # wrong before the commit, the next wake can tell a loss.
                    rec.freeze_target_gen = gen_before + 1

            # 3. Merge into mem.delta (UFFD) or mem.full (File). merge_diff commits
            #    pages, bitmap and vmstate together with one journal rename, so a
            #    kill or a power loss leaves the old or the new generation, whole.
            try:
                # The diff of a destroyed agent is not merged: its files may by
                # now be those of a later fork of the id.
                self._raise_if_destroyed(rec, destroys, "before its merge; nothing was committed")
                self._collect_uffd_stats(rec)
                info = self._merge_and_commit(rec, diff_slot, vmstate_new)
                self._freeze_committed(rec, timing, info, diff_slot, live_seq)
                # The helper cannot be called back once it runs. Its commit is then of
                # the destroyed agent's own files, and the next fork of the id drops it.
                self._raise_if_destroyed(rec, destroys, "while its merge ran; the commit is given up with the agent")
            except FreezeOfDestroyedAgentError:
                raise
            except FreezeRolledBackError as exc:
                # The last good snapshot is intact and verified: the agent can
                # be restored from it. Only this freeze's changes are lost.
                with self._lock:
                    self._raise_if_destroyed(rec, destroys, "and its merge rolled back", exc)
                    rec.state = VMState.FROZEN
                    rec.needs_verify = True
                    rec.last_state_change_ts = time.monotonic()
                    self._note_state_lost(rec, str(exc))
                raise
            except Exception as exc:
                self._raise_if_destroyed(rec, destroys, "and the freeze failed", exc)
                # Any other error after the stop. The agent stays in ERROR, and
                # its next wake brings the snapshot back. Find out now whether
                # the freeze reached the disk, and count a loss if it did not.
                if self._settle_failed_freeze(rec, exc):
                    # The commit is on disk after all. Nobody took its stamp,
                    # so this one is late and marked as not exact.
                    self._freeze_committed(rec, timing, {}, diff_slot, live_seq)
                raise
            finally:
                # Every freeze that killed its VM leaves one entry, also when
                # it did not commit: that one has no durable stamp.
                with self._lock:
                    try:
                        self._freeze_timing_end(rec, timing, rollbacks_before)
                    except Exception as exc:
                        # A timing call never changes the freeze's outcome.
                        log.warning("agent %s: the end stamp of a freeze failed (%s)",
                                    rec.agent_id, sanitize_error(str(exc)))
                    if rec.destroy_count != destroys:
                        # Whatever this freeze found after the destroy is no loss to
                        # report: the record is as destroy_agent left it.
                        timing["destroyed"] = True
                        rec.state_lost_pending, rec.freeze_target_gen = False, 0
                    self._freeze_seq += 1
                    timing["seq"] = self._freeze_seq
                    self.freeze_timings.append(timing)
                # 4. Always free tmpfs shmem slot and the vmstate.new input
                for tmp_p in (diff_slot, vmstate_new):
                    try:
                        if tmp_p.exists():
                            tmp_p.unlink()
                    except OSError:
                        pass

            mb = float(info.get("merged_mb", 0.0))
            skipped_mb = float(info.get("skipped_clean_mb", 0.0))
            with self._lock:
                self.stats.diffs_merged += 1
                self.stats.diff_bytes_merged += int(info.get("merged_bytes", 0))
                self.stats.merge_io_gate_yields += int(info.get("io_gate_yields", 0))
                self.stats.merge_skipped_clean_bytes += int(info.get("skipped_clean_bytes", 0))
                self.stats.merge_journal_bytes += int(info.get("journal_bytes", 0))
                rec.snapshot_gen = int(info.get("gen", rec.snapshot_gen))
                if mb > 0.1:
                    rec.est_dirty_mb = 0.7 * mb + 0.3 * rec.est_dirty_mb
            log.debug(
                "agent %s: freeze generation %s merged %.3f MiB, skipped_clean_mb %.3f, journal %.3f MiB",
                rec.agent_id, info.get("gen"), mb, skipped_mb, float(info.get("journal_mb", 0.0)),
            )

    # --- Time stamps of a freeze: how long is the state at risk? ---
    #
    # Both stamps are on CLOCK_MONOTONIC, so the one that merge_diff takes can
    # be compared with the coordinator's. An entry of `freeze_timings` holds
    # what a harness copies into a row:
    #   agent_id, gen             the agent and the generation that the freeze wrote
    #   order                     "kill_first": the only order that exists today
    #   kill_mono_ns              the kill of the VM was sent
    #   durable_mono_ns           the commit was durable (0 = the freeze did not commit)
    #   durable_exact             true: merge_diff's stamp, taken right after the sync of
    #                             the commit. false: taken when the merge had returned,
    #                             which is later (a commit that only a recovery found)
    #   loss_window_ms            durable minus kill, in ms (None without a commit)
    #   slot_bytes_at_kill        allocated bytes of the diff slot at the kill
    #   slot_bytes_at_durable     and when the commit was durable
    #   committed                 the new generation is on disk
    # and, after these, what `freeze_entries` adds for a line of its own:
    #   seq                       the count of this coordinator's entries, from 1
    #   chosen_mono_ns            the reaper chose this VM (for a freeze that the reaper
    #                             did not choose: the start of the freeze)
    #   slot_locked_mono_ns       the freeze held the one diff slot; the VM is paused next
    #   slot_wait_ms              locked minus chosen, in ms: the wait for the slot
    #   exit_mono_ns              both processes of the VM were gone (0 = no stamp). The
    #                             VM process itself ended between the kill and this stamp
    #   exit_exact                true: both processes were seen gone at the stamp
    #   exit_window_ms            durable minus exit, in ms (None without a commit or a stamp)
    #   helper_runs               runs of merge_diff in this freeze (2 = it was tried again)
    #   helper_start_mono_ns      the start of the run that committed (0 = not known)
    #   scan_ms, prepare_sync_ms, commit_ms
    #                             that run's own split of the time from its start to the
    #                             durable stamp; the waits at the gate are in scan_ms
    #   apply_ms                  its time after the commit, which is not in the window
    #   io_gate_yields, extents, chunks, merged_mb, journal_mb
    #                             its waits at the gate (2.5 ms each), the runs of data in
    #                             the diff, its pieces of at most 2 MiB (the gate is asked
    #                             before each), and the MiB it wrote in all and through the
    #                             journal
    #   end_mono_ns               the freeze ended, committed or not
    #   freeze_wall_ms            end minus chosen, in ms: the freeze's whole time
    #   rolled_back               true: the agent is back on its last committed generation
    #                             and the loss is counted; false: the freeze committed;
    #                             None: not known at the end (the next wake decides)
    #   gate_budget_ms            the setting merge_gate_budget_ms at this freeze (0 = off)
    #   gate_budget_spent         the run that committed stopped waiting at the gate because
    #                             its budget was spent. False when the budget is off; None
    #                             when it is on and no run committed with an exact stamp
    # The split is None when no run of merge_diff gave an exact stamp.

    # What merge_diff reports of its own run, copied into the entry as it is.
    _HELPER_SPLIT = ("scan_ms", "prepare_sync_ms", "commit_ms", "apply_ms",
                     "io_gate_yields", "extents", "chunks", "merged_mb", "journal_mb")

    @staticmethod
    def _slot_bytes(diff_slot: Path) -> int:
        try:
            return os.stat(diff_slot).st_blocks * 512
        except OSError:
            return 0

    def _freeze_timing_start(self, rec: AgentRecord, diff_slot: Path, gen: int) -> dict[str, Any]:
        """Call just before the kill of the VM is sent."""
        slot = self._slot_bytes(diff_slot)
        now = time.monotonic_ns()
        with self._lock:
            rec.freeze_kill_ns, rec.freeze_slot_bytes_at_kill = now, slot
            rec.freeze_durable_ns, rec.freeze_slot_bytes_at_durable, rec.freeze_durable_exact = 0, 0, False
            rec.freeze_exit_ns, rec.freeze_helper_runs = 0, 0
        seq = 0  # given when the freeze stores the entry at its end, so that seq has no gap
        return {
            "agent_id": rec.agent_id, "gen": gen, "order": "kill_first",
            "kill_mono_ns": now, "durable_mono_ns": 0, "durable_exact": False, "loss_window_ms": None,
            "slot_bytes_at_kill": slot, "slot_bytes_at_durable": 0, "committed": False,
            # New keys come after the ones above, so that a reader of those sees them as before.
            "seq": seq, "chosen_mono_ns": 0, "slot_locked_mono_ns": 0, "slot_wait_ms": None,
            "exit_mono_ns": 0, "exit_exact": False, "exit_window_ms": None,
            "helper_runs": 0, "helper_start_mono_ns": 0, **dict.fromkeys(self._HELPER_SPLIT),
            "end_mono_ns": 0, "freeze_wall_ms": None, "rolled_back": None,
            # Off: 0 and false. On: false or true from the run that committed, None without one.
            "gate_budget_ms": self.cfg.merge_gate_budget_ms,
            "gate_budget_spent": False if self.cfg.merge_gate_budget_ms == 0 else None,
            # True: destroy_agent ran between the start and the end of this freeze.
            "destroyed": False,
        }

    def _freeze_timing_end(self, rec: AgentRecord, timing: dict[str, Any], rollbacks_before: int) -> None:
        """Call when the freeze has ended, committed or not. Under self._lock."""
        now = time.monotonic_ns()
        timing["helper_runs"] = rec.freeze_helper_runs
        timing["end_mono_ns"] = now
        if timing.get("chosen_mono_ns"):
            timing["freeze_wall_ms"] = (now - timing["chosen_mono_ns"]) / 1e6
        if timing["committed"]:
            timing["rolled_back"] = False
        elif rec.rollbacks > rollbacks_before:
            timing["rolled_back"] = True

    def _freeze_timing_exit(
        self, rec: AgentRecord, timing: dict[str, Any], vm_procs: list[subprocess.Popen[bytes]]
    ) -> None:
        """Call when the processes of the VM have been ended and waited for."""
        now = time.monotonic_ns()
        timing["exit_mono_ns"] = rec.freeze_exit_ns = now
        timing["exit_exact"] = bool(vm_procs) and all(p.poll() is not None for p in vm_procs)

    def _destroyed_since(self, rec: AgentRecord, destroys: int) -> bool:
        """destroy_agent ran for this agent since its destroy_count was `destroys`."""
        with self._lock:
            return rec.destroy_count != destroys

    def _raise_if_destroyed(
        self, rec: AgentRecord, destroys: int, where: str, cause: BaseException | None = None
    ) -> None:
        if self._destroyed_since(rec, destroys):
            raise FreezeOfDestroyedAgentError(
                f"agent {rec.agent_id} was destroyed during its freeze, {where}"
            ) from cause

    def _freeze_committed(
        self, rec: AgentRecord, timing: dict[str, Any], info: dict[str, Any], diff_slot: Path, live_seq: int
    ) -> None:
        """The helper's commit is on disk: stamp it, then end the live period (with the setting
        on). Neither step changes the freeze's outcome. A stamp that fails is logged, and the
        record still says committed."""
        try:
            self._freeze_timing_durable(rec, timing, info, diff_slot)
        except Exception as exc:
            timing["committed"] = True
            log.warning("agent %s: the freeze committed, and its durable stamp failed (%s)",
                        rec.agent_id, sanitize_error(str(exc)))
        if self.lost_period_marks:
            self._end_live_period(rec, live_seq)

    def _freeze_timing_durable(
        self, rec: AgentRecord, timing: dict[str, Any], info: dict[str, Any], diff_slot: Path
    ) -> None:
        """Call when the merge has returned with its commit on disk, before the slot is freed."""
        after = time.monotonic_ns()
        stamp = int(info.get("commit_mono_ns", 0) or 0)
        exact = bool(stamp) and bool(info.get("commit_synced", True)) and timing["kill_mono_ns"] <= stamp <= after
        durable = stamp if exact else after
        slot = int(info.get("slot_bytes_at_commit", 0) or 0) if exact else self._slot_bytes(diff_slot)
        timing.update(
            durable_mono_ns=durable, durable_exact=exact, slot_bytes_at_durable=slot, committed=True,
            loss_window_ms=(durable - timing["kill_mono_ns"]) / 1e6, gen=int(info.get("gen", timing["gen"])),
        )
        exit_ns = int(timing.get("exit_mono_ns", 0) or 0)
        if 0 < exit_ns <= durable:
            timing["exit_window_ms"] = (durable - exit_ns) / 1e6
        if exact:
            # The split is the split of the run whose stamp this is, and of no other.
            timing["helper_start_mono_ns"] = int(info.get("start_mono_ns", 0) or 0)
            timing.update({key: info.get(key) for key in self._HELPER_SPLIT})
            if timing.get("gate_budget_ms"):
                timing["gate_budget_spent"] = bool(info.get("gate_budget_spent", False))
        with self._lock:
            rec.freeze_durable_ns, rec.freeze_durable_exact = durable, exact
            rec.freeze_slot_bytes_at_durable = slot

    def freeze_entries(self, after_seq: int = 0) -> list[dict[str, Any]]:
        """One record for each freeze that ended a real VM, oldest first, as copies.

        A record holds numbers, text, true, false and None only, so
        `json.dumps(record)` is one line of a file. `seq` counts the entries of
        this coordinator from 1. Pass the `seq` of the last record that was
        written to get only the newer ones. The newest 65,536 are kept: a gap
        in `seq` at the start says that older ones are gone.
        """
        with self._lock:
            return [dict(e) for e in self.freeze_timings if after_seq <= 0 or int(e.get("seq", 0)) > after_seq]

    def loss_window_summary(self) -> dict[str, Any]:
        """The loss windows of all freezes so far, for one row of a run."""
        with self._lock:
            entries = list(self.freeze_timings)
        windows = sorted(e["loss_window_ms"] for e in entries if e["committed"])
        # From the exit of the VM, not from the kill that was sent to it.
        exits = sorted(e["exit_window_ms"] for e in entries if e["committed"] and e.get("exit_window_ms") is not None)

        def pct(vals: list[float], p: float) -> float | None:
            return vals[min(len(vals) - 1, int(p * len(vals)))] if vals else None

        return {
            "freeze_order": "kill_first",
            "freezes_timed": len(entries),
            "freezes_not_committed": sum(1 for e in entries if not e["committed"]),
            "loss_window_ms_p50": pct(windows, 0.50),
            "loss_window_ms_p95": pct(windows, 0.95),
            "loss_window_ms_max": windows[-1] if windows else None,
            "slot_mb_at_kill_max": max((e["slot_bytes_at_kill"] for e in entries), default=0) / (1024.0 * 1024.0),
            "slot_mb_at_durable_max": max((e["slot_bytes_at_durable"] for e in entries), default=0) / (1024.0 * 1024.0),
            "exit_window_ms_p50": pct(exits, 0.50),
            "exit_window_ms_p95": pct(exits, 0.95),
            "exit_window_ms_max": exits[-1] if exits else None,
        }

    def _note_state_lost(self, rec: AgentRecord, why: str) -> None:
        """The agent's in-memory state since its last committed freeze is gone.

        The agent stays restorable from that older generation. The loss must
        not be silent: it is counted here, and the next wake sets
        `rec.woke_from_rollback` (see acquire_hot) for the caller to read.
        """
        with self._lock:
            rec.rollbacks += 1
            rec.state_lost_pending = True
            rec.last_error = why
            self.stats.freeze_rollbacks += 1
        log.warning("agent %s lost the state since its last committed freeze: %s", rec.agent_id, why)

    def _settle_failed_freeze(self, rec: AgentRecord, cause: BaseException) -> bool:
        """A freeze failed after the VM was stopped, and not by a clean rollback.

        If the generation this freeze was writing is on disk, nothing is lost.
        If the snapshot is still on the older generation, the loss is counted
        now and the next wake reports it. If neither can be read now,
        `freeze_target_gen` stays set, and the next wake decides.

        Returns True when the generation of this freeze is on disk.
        """
        target = rec.freeze_target_gen
        try:
            self._recover_snapshot(rec)  # finish a committed merge, drop an uncommitted one
            gen_now = self._record_gen(rec)
        except Exception:
            return False
        with self._lock:
            rec.freeze_target_gen = 0
            rec.needs_verify = True
        if target and gen_now >= target:
            log.warning("agent %s: freeze failed after its commit (%s); generation %d is on disk",
                        rec.agent_id, cause, gen_now)
            return True
        self._note_state_lost(
            rec,
            f"agent {rec.agent_id}: freeze failed after the VM was stopped ({cause}); "
            f"the snapshot is still at generation {gen_now}",
        )
        return False

    def _unpause_or_stop(self, rec: AgentRecord, cause: BaseException) -> None:
        """A freeze failed while the VM was paused: resume it, or stop it for good."""
        try:
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Resumed"})
            log.warning("agent %s: freeze failed before the snapshot was taken (%s); VM resumed",
                        rec.agent_id, cause)
            return
        except Exception as resume_exc:
            # It cannot run again. Stop it and mark it, so that the next wake
            # restores the last committed generation and says that state was lost.
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
                rec.state = VMState.ERROR
                rec.last_state_change_ts = time.monotonic()
                if self.mock_runtime:
                    self._mock_vm_rss_bytes.pop(rec.agent_id, None)
            self._note_state_lost(
                rec,
                f"agent {rec.agent_id}: freeze failed ({cause}) and the paused VM could not be "
                f"resumed ({resume_exc}); VM stopped",
            )

    def _secure_diff_slot(self, diff_slot: Path) -> None:
        st = os.lstat(diff_slot)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Diff slot {diff_slot} is not a regular file")
        if st.st_mode & 0o077:
            os.chmod(diff_slot, 0o600)

    def _merge_cmd(self, rec: AgentRecord, diff_slot: Path, vmstate_new: Path) -> list[str]:
        merge_cmd = [
            self.merge_bin,
            "--diff", str(diff_slot),
            "--target", str(self._snapshot_target(rec)),
            "--vmstate-new", str(vmstate_new),
            "--vmstate", str(rec.vmstate_path),
            "--gate-stale-ms", str(self.gate_stale_ms),
        ]
        if self.cfg.merge_gate_budget_ms > 0:  # 0, the default: the command line as it always was
            merge_cmd += ["--gate-budget-ms", str(self.cfg.merge_gate_budget_ms)]
        g_mem = self._golden_paths[rec.tier_mb][1] if rec.tier_mb in self._golden_paths else None
        if g_mem is not None:
            merge_cmd += ["--base", str(g_mem)]
        if self.cfg.backend == "uffd":
            merge_cmd += ["--bitmap", str(rec.dirty_bm_path)]
            if self.cfg.uffd_prefetch_hot:
                merge_cmd += ["--hot-bitmap", str(rec.hot_bm_path)]
            if self.cfg.smart_mode and g_mem is not None:
                merge_cmd += ["--golden", str(g_mem)]
        if self.io_gate is not None:
            merge_cmd += ["--io-gate", str(self.io_gate.path)]
        if self.cfg.merge_direct_io:
            merge_cmd.append("--direct")
        if self.cfg.merge_in_cgroup:
            merge_cmd = self.cgroup.run_in_cgroup_cmd(merge_cmd)
        return merge_cmd

    def _merge_and_commit(self, rec: AgentRecord, diff_slot: Path, vmstate_new: Path) -> dict[str, Any]:
        """Run merge_diff and return its report once the new generation is on disk.

        After any failure the snapshot directory is brought back to one whole
        generation before this returns or raises:
          - the merge had committed: it is rolled forward and the freeze counts;
          - it had not: the merge is retried while the diff is still there, and
            if that fails too, FreezeRolledBackError says the agent is back on
            its last good generation;
          - neither can be established: SnapshotIntegrityError (state ERROR).
        """
        merge_cmd = self._merge_cmd(rec, diff_slot, vmstate_new)
        # Whether this merge committed is read from the generation record, not
        # from merge_diff's exit code: a merge can finish and still not exit 0
        # (a timeout or a kill after its last step). Settle any older journal
        # first, so the record names the generation this merge starts from.
        self._recover_snapshot(rec)
        gen_before = self._record_gen(rec)
        rec.freeze_target_gen = gen_before + 1  # cleared by whoever settles this freeze
        last_err = ""
        attempts = 1 + self.merge_retries
        for attempt in range(attempts):
            rec.freeze_helper_runs = attempt + 1  # for the freeze's timing entry
            try:
                res = subprocess.run(
                    merge_cmd, capture_output=True, text=True, check=False, timeout=self.merge_timeout_s
                )
                if res.returncode == 0:
                    rec.freeze_target_gen = 0
                    try:
                        return dict(json.loads(res.stdout.strip().splitlines()[-1]))
                    except (ValueError, IndexError):
                        return {}
                last_err = f"merge_diff failed ({res.returncode}): {res.stderr.strip()[-400:]}"
            except subprocess.TimeoutExpired:
                last_err = f"merge_diff timed out after {self.merge_timeout_s:.0f}s"
            except OSError as exc:
                last_err = f"merge_diff could not run: {exc}"

            outcome = self._recover_snapshot(rec)
            gen_now = self._record_gen(rec)
            if gen_now == gen_before + 1:
                # The commit was durable: this freeze did happen, whatever the
                # exit code said. Report it as done and do not merge again.
                gen = self._verify_snapshot(rec)
                rec.freeze_target_gen = 0
                how = "replayed" if outcome.get("recovered") == "replayed" else "completed"
                log.warning("agent %s: %s, but generation %d is committed (%s); the freeze counts",
                            rec.agent_id, last_err, gen_now, how)
                merged = gen.get("merged_pages", 0) * 4096
                return {
                    "gen": gen_now,
                    "recovered": how,
                    "merged_bytes": merged,
                    "merged_mb": merged / (1024.0 * 1024.0),
                    "journal_bytes": gen.get("journal_pages", 0) * 4096,
                }
            if gen_now != gen_before:
                raise SnapshotIntegrityError(
                    f"agent {rec.agent_id}: snapshot generation went from {gen_before} to {gen_now} "
                    f"during one merge ({last_err})"
                )
            if attempt + 1 < attempts and diff_slot.exists() and vmstate_new.exists():
                with self._lock:
                    self.stats.merge_retries += 1
                continue
            break

        gen = self._verify_snapshot(rec)
        rec.freeze_target_gen = 0  # settled: the caller records the loss
        raise FreezeRolledBackError(
            f"agent {rec.agent_id}: freeze failed and was rolled back to snapshot "
            f"generation {gen['gen']}: {last_err}"
        )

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
            # umask 077: every file Firecracker creates, the diff slot with guest
            # memory included, is owner-only from the moment it exists.
            'umask 077 && mount --bind "$1" "$2" && exec "$3" --api-sock "$4"',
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
                "freeze_errors": self.stats.freeze_errors,
                "wake_errors": self.stats.wake_errors,
                # Crash-safe freeze telemetry
                "merge_skipped_clean_mb": round(self.stats.merge_skipped_clean_bytes / (1024 * 1024), 2),
                "merge_journal_mb": round(self.stats.merge_journal_bytes / (1024 * 1024), 2),
                "merge_retries": self.stats.merge_retries,
                "freeze_rollbacks": self.stats.freeze_rollbacks,
                "rollback_wakes": self.stats.rollback_wakes,
                # Admission reserve: the setting of this run, and what it cost
                "admission_reserve": self.admission_reserve,
                "admission_burst_mb": self.admission_burst_mb,
                "fresh_vm_mb": self.fresh_vm_mb,
                # False: admission did not gate (the plain swap baseline), so
                # the two counters below are 0 whatever happened.
                "admission_gated": self._admission_gated(),
                "reserve_waits": self.stats.reserve_waits,
                "admission_escapes": self.stats.admission_escapes,
                "margin_overruns": self.stats.margin_overruns,
                "peak_reserved_mb": round(self.stats.peak_reserved_bytes / (1024 * 1024), 2),
                "reserved_mb": round(self._reserved_bytes_unlocked() / (1024 * 1024), 2),
                "agents_rolled_back": sum(1 for r in self._agents.values() if r.rollbacks > 0),
                "cgroup_removed": self.cgroup_removed,
                "cgroup_cleanup_error": self.cgroup_cleanup_error,
                "snapshots_recovered": self.stats.snapshots_recovered,
                "snapshots_adopted": self.stats.snapshots_adopted,
                "snapshots_set_aside": self.stats.snapshots_set_aside,
                # Only with lost_period_marks, so that a summary without them is as it was.
                **({"restart_losses": self.stats.restart_losses} if self.lost_period_marks else {}),
            }
