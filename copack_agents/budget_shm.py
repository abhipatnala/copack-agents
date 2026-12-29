"""Lock-free 256-byte shared-memory control block for elastic KV <-> sandbox RAM sharing.

Splits coordinator writes (128-byte cache-line region 0: bytes 0..127) from KV engine
writes (128-byte cache-line region 1: bytes 128..255) so two independent processes
(e.g., the sandbox coordinator and vLLM's ElasticRAMSlabTierManager) exchange budget
targets, two-phase shrink acknowledgements, and live slab telemetry with zero mutexes
and zero false sharing across 64-byte (x86_64 / NVIDIA Grace ARM64) and 128-byte
(Apple Silicon ARM64) cache lines.

Single-node unified-memory design (TP = 1):
  Exactly one KV engine process owns Line 1 at any time (`kv_pid` ownership guard).
  Multi-rank / multi-GPU tensor-parallel deployments (TP > 1) are explicitly rejected
  to guarantee strict zero-oversubscription memory conservation on single-node unified
  memory machines (DGX Spark, AMD Strix Halo, Apple Silicon Macs).

Layout (256 bytes, Version 2):
  Region 0 (0..127, Coordinator -> KV Engine):
    uint64 line0_seqlock      (0..7)   odd = write in progress, even = committed
    uint64 magic              (8..15)  = 0x434F504B42444732 ("COPKBDG2")
    uint32 version            (16..19) = 2
    uint32 flags              (20..23) bit0 = active, bit1 = drain_urgent
    uint64 req_seq            (24..31) monotonically incremented on target change
    uint64 target_kv_bytes    (32..39) elastic KV pool ceiling in bytes
    uint64 sandbox_cap_bytes  (40..47) current sandbox cgroup/driver memory cap
    uint64 total_budget_bytes (48..55) strict shared RAM budget invariant
    uint64 kv_pinned_bytes    (56..63) fixed Tier-1 pinned DMA staging bytes
    uint64 req_ts_ns          (64..71) monotonic ns timestamp of coordinator write
    uint64 coord_pid          (72..79) PID of coordinator owner process
    byte   reserved[48]       (80..127)

  Region 1 (128..255, KV Engine -> Coordinator):
    uint64 line1_seqlock      (128..135) odd = write in progress, even = committed
    uint64 ack_seq            (136..143) latest req_seq satisfied by KV engine
    uint64 acked_kv_bytes     (144..151) enforced elastic KV ceiling (allocated <= acked)
    uint64 used_kv_bytes      (152..159) live payload bytes stored across slabs
    uint64 active_slabs       (160..167) currently mmap'd slabs
    uint64 slab_size_bytes    (168..175) fixed OS slab granularity in bytes (64-bit)
    uint64 tier2_hits         (176..183)
    uint64 tier2_misses       (184..191)
    uint64 tier2_evictions    (192..199)
    uint64 last_drain_us      (200..207) duration of last slab drain + munmap() (64-bit)
    uint64 kv_pid             (208..215) PID of single-rank (TP=1) KV tier owner process
    byte   reserved[40]       (216..255)
"""

from __future__ import annotations

import mmap
import os
import stat
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

BUDGET_SHM_MAGIC = 0x434F504B42444732  # "COPKBDG2"
BUDGET_SHM_VERSION = 2
BUDGET_SHM_LINE_SIZE = 128
BUDGET_SHM_SIZE = 256

FLAG_ACTIVE = 1 << 0
FLAG_DRAIN_URGENT = 1 << 1

_U64_MAX = (1 << 64) - 1
_U32_MAX = (1 << 32) - 1

_LINE0_PAYLOAD_FMT = "<QIIQQQQQQQ48x"
_LINE0_FULL_FMT = "<Q" + _LINE0_PAYLOAD_FMT[1:]
_LINE1_PAYLOAD_FMT = "<QQQQQQQQQQ40x"
_LINE1_FULL_FMT = "<Q" + _LINE1_PAYLOAD_FMT[1:]

assert struct.calcsize(_LINE0_FULL_FMT) == BUDGET_SHM_LINE_SIZE
assert struct.calcsize(_LINE1_FULL_FMT) == BUDGET_SHM_LINE_SIZE
assert struct.calcsize(_LINE0_PAYLOAD_FMT) == BUDGET_SHM_LINE_SIZE - 8
assert struct.calcsize(_LINE1_PAYLOAD_FMT) == BUDGET_SHM_LINE_SIZE - 8

_LINE0_OFF = 0
_LINE1_OFF = BUDGET_SHM_LINE_SIZE

# Module-local uncontended OS mutex used purely as a portable full hardware
# acquire/release memory barrier on weakly-ordered ARM64 (Grace / Apple Silicon)
# and x86_64 when publishing/reading cross-process mmap seqlocks.
_FENCE_LOCK = threading.Lock()


def _memory_fence() -> None:
    with _FENCE_LOCK:
        pass


def _clamp_u64(val: int) -> int:
    iv = int(val)
    if iv < 0:
        return 0
    if iv > _U64_MAX:
        return _U64_MAX
    return iv


def _clamp_u32(val: int) -> int:
    iv = int(val)
    if iv < 0:
        return 0
    if iv > _U32_MAX:
        return _U32_MAX
    return iv


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@dataclass(frozen=True)
class BudgetRequest:
    magic_ok: bool
    version: int
    flags: int
    req_seq: int
    target_kv_bytes: int
    sandbox_cap_bytes: int
    total_budget_bytes: int
    kv_pinned_bytes: int
    req_ts_ns: int
    coord_pid: int = 0

    @property
    def active(self) -> bool:
        return bool(self.flags & FLAG_ACTIVE)

    @property
    def drain_urgent(self) -> bool:
        return bool(self.flags & FLAG_DRAIN_URGENT)


@dataclass(frozen=True)
class BudgetAck:
    ack_seq: int
    acked_kv_bytes: int
    used_kv_bytes: int
    active_slabs: int
    slab_size_bytes: int
    tier2_hits: int
    tier2_misses: int
    tier2_evictions: int
    last_drain_us: int
    kv_pid: int

    @property
    def allocated_kv_bytes(self) -> int:
        return self.active_slabs * self.slab_size_bytes


class BudgetSHM:
    """Two-cache-line seqlock shared-memory handshake channel for elastic RAM rebalancing."""

    def __init__(self, path: str | Path, create: bool = True, mode: int = 0o600) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._fd = -1
        self._mm: mmap.mmap | None = None
        self._seqlock_read_timeout_s = 0.05

        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        if create:
            flags |= os.O_CREAT
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self.path), flags, mode)
        else:
            self._fd = os.open(str(self.path), flags)

        try:
            st = os.fstat(self._fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"BudgetSHM path is not a regular file: {self.path}")
            if hasattr(os, "geteuid"):
                euid = os.geteuid()
                if st.st_uid not in (euid, 0):
                    raise PermissionError(
                        f"BudgetSHM file {self.path} owned by uid {st.st_uid}, expected {euid} or root"
                    )
            if create:
                try:
                    os.fchmod(self._fd, mode)
                except OSError:
                    pass
                if st.st_size < BUDGET_SHM_SIZE:
                    os.ftruncate(self._fd, BUDGET_SHM_SIZE)
            elif st.st_size < BUDGET_SHM_SIZE:
                raise ValueError(
                    f"BudgetSHM file {self.path} is too small ({st.st_size} < {BUDGET_SHM_SIZE} bytes); "
                    "recreate with coordinator v2"
                )

            self._mm = mmap.mmap(self._fd, BUDGET_SHM_SIZE, access=mmap.ACCESS_WRITE)
        except Exception:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1
            raise

        magic, ver = struct.unpack_from("<QI", self._mm, _LINE0_OFF + 8)
        if create and (magic != BUDGET_SHM_MAGIC or ver != BUDGET_SHM_VERSION):
            self.reset(force_reset_peer=True)

    def _write_line0_locked(
        self,
        *,
        flags: int,
        req_seq: int,
        target_kv_bytes: int,
        sandbox_cap_bytes: int,
        total_budget_bytes: int,
        kv_pinned_bytes: int,
        req_ts_ns: int,
        coord_pid: int,
    ) -> None:
        assert self._mm is not None
        payload = struct.pack(
            _LINE0_PAYLOAD_FMT,
            BUDGET_SHM_MAGIC,
            BUDGET_SHM_VERSION,
            _clamp_u32(flags),
            _clamp_u64(req_seq),
            _clamp_u64(target_kv_bytes),
            _clamp_u64(sandbox_cap_bytes),
            _clamp_u64(total_budget_bytes),
            _clamp_u64(kv_pinned_bytes),
            _clamp_u64(req_ts_ns),
            _clamp_u64(coord_pid),
        )
        cur_s = struct.unpack_from("<Q", self._mm, _LINE0_OFF)[0]
        odd_s = ((cur_s + 1) | 1) & _U64_MAX
        even_s = (odd_s + 1) & _U64_MAX
        struct.pack_into("<Q", self._mm, _LINE0_OFF, odd_s)
        _memory_fence()
        try:
            self._mm[_LINE0_OFF + 8 : _LINE0_OFF + BUDGET_SHM_LINE_SIZE] = payload
        finally:
            _memory_fence()
            struct.pack_into("<Q", self._mm, _LINE0_OFF, even_s)
            _memory_fence()

    def _write_line1_locked(
        self,
        *,
        ack_seq: int,
        acked_kv_bytes: int,
        used_kv_bytes: int,
        active_slabs: int,
        slab_size_bytes: int,
        tier2_hits: int,
        tier2_misses: int,
        tier2_evictions: int,
        last_drain_us: int,
        kv_pid: int,
    ) -> None:
        assert self._mm is not None
        payload = struct.pack(
            _LINE1_PAYLOAD_FMT,
            _clamp_u64(ack_seq),
            _clamp_u64(acked_kv_bytes),
            _clamp_u64(used_kv_bytes),
            _clamp_u64(active_slabs),
            _clamp_u64(slab_size_bytes),
            _clamp_u64(tier2_hits),
            _clamp_u64(tier2_misses),
            _clamp_u64(tier2_evictions),
            _clamp_u64(last_drain_us),
            _clamp_u64(kv_pid),
        )
        cur_s = struct.unpack_from("<Q", self._mm, _LINE1_OFF)[0]
        odd_s = ((cur_s + 1) | 1) & _U64_MAX
        even_s = (odd_s + 1) & _U64_MAX
        struct.pack_into("<Q", self._mm, _LINE1_OFF, odd_s)
        _memory_fence()
        try:
            self._mm[_LINE1_OFF + 8 : _LINE1_OFF + BUDGET_SHM_LINE_SIZE] = payload
        finally:
            _memory_fence()
            struct.pack_into("<Q", self._mm, _LINE1_OFF, even_s)
            _memory_fence()

    def reset(
        self,
        total_budget_bytes: int = 0,
        sandbox_cap_bytes: int = 0,
        kv_pinned_bytes: int = 0,
        initial_kv_elastic_bytes: int = 0,
        slab_size_bytes: int = 0,
        force_reset_peer: bool = False,
    ) -> None:
        """Initialize Line 0 cleanly on coordinator startup without clobbering a live KV peer."""
        assert self._mm is not None
        now_ns = time.monotonic_ns()
        with self._lock:
            old_magic, old_ver = struct.unpack_from("<QI", self._mm, _LINE0_OFF + 8)
            valid_existing = old_magic == BUDGET_SHM_MAGIC and old_ver == BUDGET_SHM_VERSION
            old_req_seq = 0
            old_ack_seq = 0
            live_kv_peer = False
            if valid_existing:
                try:
                    req_prev = self.read_request()
                    old_req_seq = req_prev.req_seq
                except RuntimeError:
                    old_req_seq = struct.unpack_from("<Q", self._mm, _LINE0_OFF + 24)[0]
                try:
                    ack_prev = self.read_ack()
                    old_ack_seq = ack_prev.ack_seq
                    live_kv_peer = ack_prev.kv_pid > 0 and _pid_alive(ack_prev.kv_pid)
                except RuntimeError:
                    old_ack_seq = 0
                    live_kv_peer = False

            next_seq = max(old_req_seq, old_ack_seq) + 1
            if not valid_existing:
                # Fresh or legacy file: zero entire region before initializing both lines.
                self._mm[0:BUDGET_SHM_SIZE] = b"\x00" * BUDGET_SHM_SIZE

            self._write_line0_locked(
                flags=FLAG_ACTIVE,
                req_seq=next_seq,
                target_kv_bytes=initial_kv_elastic_bytes,
                sandbox_cap_bytes=sandbox_cap_bytes,
                total_budget_bytes=total_budget_bytes,
                kv_pinned_bytes=kv_pinned_bytes,
                req_ts_ns=now_ns,
                coord_pid=os.getpid(),
            )

            # Never clobber Line 1 if a live KV tier peer is already attached (coordinator restart).
            if force_reset_peer or not valid_existing or not live_kv_peer:
                self._write_line1_locked(
                    ack_seq=next_seq - 1,
                    acked_kv_bytes=initial_kv_elastic_bytes,
                    used_kv_bytes=0,
                    active_slabs=0,
                    slab_size_bytes=slab_size_bytes,
                    tier2_hits=0,
                    tier2_misses=0,
                    tier2_evictions=0,
                    last_drain_us=0,
                    kv_pid=0,
                )

    # --- Coordinator API (writes Line 0, reads Line 1) ---

    def publish_request(
        self,
        target_kv_bytes: int,
        sandbox_cap_bytes: int | None = None,
        total_budget_bytes: int | None = None,
        kv_pinned_bytes: int | None = None,
        urgent: bool = False,
    ) -> int:
        """Publish a new elastic KV target ceiling and return the bumped req_seq."""
        assert self._mm is not None
        with self._lock:
            cur = self.read_request()
            new_seq = cur.req_seq + 1
            sb_cap = cur.sandbox_cap_bytes if sandbox_cap_bytes is None else max(0, int(sandbox_cap_bytes))
            tot_b = cur.total_budget_bytes if total_budget_bytes is None else max(0, int(total_budget_bytes))
            pin_b = cur.kv_pinned_bytes if kv_pinned_bytes is None else max(0, int(kv_pinned_bytes))
            flags = FLAG_ACTIVE | (FLAG_DRAIN_URGENT if urgent else 0)
            self._write_line0_locked(
                flags=flags,
                req_seq=new_seq,
                target_kv_bytes=target_kv_bytes,
                sandbox_cap_bytes=sb_cap,
                total_budget_bytes=tot_b,
                kv_pinned_bytes=pin_b,
                req_ts_ns=time.monotonic_ns(),
                coord_pid=os.getpid(),
            )
            return new_seq

    def update_sandbox_cap(self, sandbox_cap_bytes: int) -> None:
        """Record the confirmed sandbox memory cap tear-free without changing KV target or req_seq."""
        assert self._mm is not None
        with self._lock:
            cur = self.read_request()
            self._write_line0_locked(
                flags=cur.flags if cur.magic_ok else FLAG_ACTIVE,
                req_seq=cur.req_seq,
                target_kv_bytes=cur.target_kv_bytes,
                sandbox_cap_bytes=max(0, int(sandbox_cap_bytes)),
                total_budget_bytes=cur.total_budget_bytes,
                kv_pinned_bytes=cur.kv_pinned_bytes,
                req_ts_ns=time.monotonic_ns(),
                coord_pid=os.getpid(),
            )

    def wait_for_ack(
        self,
        expected_seq: int,
        timeout_s: float = 2.0,
        poll_s: float = 0.002,
    ) -> tuple[bool, BudgetAck]:
        """Wait until the KV engine acknowledges `expected_seq` (or timeout expires)."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            ack = self.read_ack()
            if ack.ack_seq >= expected_seq:
                return True, ack
            if time.monotonic() >= deadline:
                return False, ack
            time.sleep(poll_s)

    # --- KV Engine API (reads Line 0, writes Line 1) ---

    def claim_kv_owner(self, kv_pid: int | None = None) -> None:
        """Enforce single-rank (TP=1) KV ownership of Line 1; reject concurrent distinct live PIDs."""
        pid = os.getpid() if kv_pid is None else int(kv_pid)
        if pid <= 0:
            raise ValueError(f"kv_pid must be > 0, got {pid}")
        ack = self.read_ack()
        if ack.kv_pid not in (0, pid) and _pid_alive(ack.kv_pid):
            raise RuntimeError(
                f"BudgetSHM single-rank (TP=1) violation: Line 1 is already owned by live KV process "
                f"PID {ack.kv_pid} (caller PID {pid}). Multi-rank / multi-GPU tensor parallelism is "
                "unsupported on single-node unified-memory BudgetSHM."
            )

    def release_kv_owner(self, kv_pid: int | None = None) -> None:
        """Clear kv_pid on clean KV tier shutdown if owned by caller PID."""
        if self._mm is None:
            return
        pid = os.getpid() if kv_pid is None else int(kv_pid)
        with self._lock:
            try:
                ack = self.read_ack()
            except RuntimeError:
                return
            if ack.kv_pid == pid:
                self._write_line1_locked(
                    ack_seq=ack.ack_seq,
                    acked_kv_bytes=ack.acked_kv_bytes,
                    used_kv_bytes=ack.used_kv_bytes,
                    active_slabs=ack.active_slabs,
                    slab_size_bytes=ack.slab_size_bytes,
                    tier2_hits=ack.tier2_hits,
                    tier2_misses=ack.tier2_misses,
                    tier2_evictions=ack.tier2_evictions,
                    last_drain_us=ack.last_drain_us,
                    kv_pid=0,
                )

    def read_request(self) -> BudgetRequest:
        """Tear-free seqlock read of Line 0. Never returns an unverified torn snapshot."""
        assert self._mm is not None
        deadline = time.monotonic() + self._seqlock_read_timeout_s
        spins = 0
        while True:
            s1 = struct.unpack_from("<Q", self._mm, _LINE0_OFF)[0]
            _memory_fence()
            if (s1 & 1) == 0:
                (
                    s_mid,
                    magic,
                    ver,
                    flags,
                    req_seq,
                    target_kv,
                    sb_cap,
                    tot_b,
                    pin_b,
                    ts_ns,
                    coord_pid,
                ) = struct.unpack_from(_LINE0_FULL_FMT, self._mm, _LINE0_OFF)
                _memory_fence()
                s2 = struct.unpack_from("<Q", self._mm, _LINE0_OFF)[0]
                if s1 == s_mid == s2:
                    return BudgetRequest(
                        magic_ok=(magic == BUDGET_SHM_MAGIC and ver == BUDGET_SHM_VERSION),
                        version=ver,
                        flags=flags,
                        req_seq=req_seq,
                        target_kv_bytes=target_kv,
                        sandbox_cap_bytes=sb_cap,
                        total_budget_bytes=tot_b,
                        kv_pinned_bytes=pin_b,
                        req_ts_ns=ts_ns,
                        coord_pid=coord_pid,
                    )
            spins += 1
            if spins >= 16:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"BudgetSHM Line 0 seqlock did not stabilize within "
                        f"{self._seqlock_read_timeout_s:.3f}s (seq={s1}; writer crashed mid-write?)"
                    )
                time.sleep(0.0001)
                spins = 0

    def publish_ack(
        self,
        ack_seq: int,
        acked_kv_bytes: int,
        used_kv_bytes: int,
        active_slabs: int,
        slab_size_bytes: int,
        tier2_hits: int = 0,
        tier2_misses: int = 0,
        tier2_evictions: int = 0,
        last_drain_us: int = 0,
        kv_pid: int | None = None,
    ) -> None:
        """Publish KV engine acknowledgement and live slab telemetry tear-free (Line 1)."""
        assert self._mm is not None
        pid = os.getpid() if kv_pid is None else int(kv_pid)
        with self._lock:
            existing_pid = struct.unpack_from("<Q", self._mm, _LINE1_OFF + 80)[0]
            if existing_pid not in (0, pid) and _pid_alive(existing_pid):
                raise RuntimeError(
                    f"BudgetSHM single-rank (TP=1) violation: Line 1 owned by live PID {existing_pid}, "
                    f"refusing concurrent publish_ack from PID {pid}"
                )
            self._write_line1_locked(
                ack_seq=ack_seq,
                acked_kv_bytes=acked_kv_bytes,
                used_kv_bytes=used_kv_bytes,
                active_slabs=active_slabs,
                slab_size_bytes=slab_size_bytes,
                tier2_hits=tier2_hits,
                tier2_misses=tier2_misses,
                tier2_evictions=tier2_evictions,
                last_drain_us=last_drain_us,
                kv_pid=pid,
            )

    def read_ack(self) -> BudgetAck:
        """Tear-free seqlock read of Line 1. Never returns an unverified torn snapshot."""
        assert self._mm is not None
        deadline = time.monotonic() + self._seqlock_read_timeout_s
        spins = 0
        while True:
            s1 = struct.unpack_from("<Q", self._mm, _LINE1_OFF)[0]
            _memory_fence()
            if (s1 & 1) == 0:
                (
                    s_mid,
                    ack_seq,
                    acked_kv,
                    used_kv,
                    active_slabs,
                    slab_sz,
                    hits,
                    misses,
                    evictions,
                    drain_us,
                    kv_pid,
                ) = struct.unpack_from(_LINE1_FULL_FMT, self._mm, _LINE1_OFF)
                _memory_fence()
                s2 = struct.unpack_from("<Q", self._mm, _LINE1_OFF)[0]
                if s1 == s_mid == s2:
                    return BudgetAck(
                        ack_seq=ack_seq,
                        acked_kv_bytes=acked_kv,
                        used_kv_bytes=used_kv,
                        active_slabs=active_slabs,
                        slab_size_bytes=slab_sz,
                        tier2_hits=hits,
                        tier2_misses=misses,
                        tier2_evictions=evictions,
                        last_drain_us=drain_us,
                        kv_pid=kv_pid,
                    )
            spins += 1
            if spins >= 16:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"BudgetSHM Line 1 seqlock did not stabilize within "
                        f"{self._seqlock_read_timeout_s:.3f}s (seq={s1}; writer crashed mid-write?)"
                    )
                time.sleep(0.0001)
                spins = 0

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "BudgetSHM":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
