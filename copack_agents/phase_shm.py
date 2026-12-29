"""Lock-free shared-memory agent phase table.

Replaces /dev/shm JSON file polling (stat + open + json.loads) with a fixed-slot
mmap seqlock table so coordinator phase updates become visible to vLLM's
VLLMPhaseAwareCachePolicy with minimal IPC overhead and no file-rename races.

Layout (256 KiB):
  - Header (64 bytes, cache-line aligned):
      uint64 magic          (0..7)   = 0x434F4C4F43504833 ("COLOCPH3")
      uint64 global_seq     (8..15)  odd = header write in progress, even = committed
      uint32 version        (16..19) = 3
      uint32 max_slots      (20..23) <= 4095
      uint32 active_count   (24..27) high-water slot index
      uint32 priority_en    (28..31) 0 or 1
      double queue_wait_s   (32..39)
      double tool_dur_s     (40..47)
      uint32 active_set_cap (48..51)
      float  gpu_util_pct   (52..55)
      uint64 updated_ns     (56..63)
  - Slots (4095 * 64 bytes):
      uint32 slot_seq       (0..3)   odd = write in progress, even = stable
      uint8  phase_code     (4)      0=EMPTY, 1=IDLE, 2=UNKNOWN, 3=THINKING, 4=ACTING, 5=SHARED, 6=CLOSED
      uint8  flags          (5)      bit0 = has_eta, bit1 = eta_s is a deadline (from ts),
                                     bits2..3 = qos_code (0=NORMAL, 1=HIGH, 2=BATCH)
      uint16 reserved       (6..7)
      double ts             (8..15)  monotonic timestamp of last phase transition
      float  expected_tool  (16..19)
      float  eta_s          (20..23)
      uint32 est_prefill    (24..27) clamped to [0, 2_147_483_647]
      uint32 id_len         (28..31)
      char   agent_id[32]   (32..63) UTF-8 key (IDs > 32 bytes are SHA-256 hashed to "h:<30-hex>")
"""

from __future__ import annotations

import hashlib
import logging
import math
import mmap
import os
import stat
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("copack_agents.phase_shm")

PHASE_SHM_MAGIC = 0x434F4C4F43504833  # "COLOCPH3"
PHASE_SHM_VERSION = 3
PHASE_SHM_HEADER_SIZE = 64
PHASE_SHM_SLOT_SIZE = 64
PHASE_SHM_MAX_SLOTS = 4095
PHASE_SHM_TOTAL_SIZE = PHASE_SHM_HEADER_SIZE + PHASE_SHM_MAX_SLOTS * PHASE_SHM_SLOT_SIZE

_U32_MAX = (1 << 32) - 1
_I32_MAX = (1 << 31) - 1
_U64_MAX = (1 << 64) - 1

# Uncontended OS mutex providing a portable hardware acquire/release fence across
# ARM64 (Grace / Apple Silicon) and x86_64 for cross-process mmap seqlock ordering.
_FENCE_LOCK = threading.Lock()


def _memory_fence() -> None:
    with _FENCE_LOCK:
        pass


def _finite_nonneg_float(val: float, default: float = 0.0, hi: float = 1e9) -> float:
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        return default
    return min(hi, fv)


def _clamp_prefill_toks(val: int) -> int:
    iv = int(val)
    if iv < 0:
        return 0
    if iv > _I32_MAX:
        return _I32_MAX
    return iv


def normalize_agent_id(agent_id: str) -> str:
    """Return a <=32-byte UTF-8 key, hashing longer IDs deterministically to avoid prefix collisions."""
    raw = agent_id.encode("utf-8")
    if len(raw) <= 32:
        return agent_id
    return "h:" + hashlib.sha256(raw).hexdigest()[:30]


_HDR_FULL_FMT = "<QQIIIIddIfQ"
assert struct.calcsize(_HDR_FULL_FMT) == PHASE_SHM_HEADER_SIZE

_SLOT_PAYLOAD_FMT = "<BBHdffII32s"
_SLOT_FMT = "<I" + _SLOT_PAYLOAD_FMT[1:]
assert struct.calcsize(_SLOT_FMT) == PHASE_SHM_SLOT_SIZE
assert struct.calcsize(_SLOT_PAYLOAD_FMT) == PHASE_SHM_SLOT_SIZE - 4

CODE_TO_PHASE: dict[int, str] = {
    1: "IDLE",
    2: "UNKNOWN",
    3: "THINKING",
    4: "ACTING",
    5: "SHARED",
    6: "CLOSED",
}
PHASE_TO_CODE: dict[str, int] = {v: k for k, v in CODE_TO_PHASE.items()}

QOS_NORMAL = "NORMAL"
QOS_HIGH = "HIGH"
QOS_BATCH = "BATCH"

CODE_TO_QOS: dict[int, str] = {
    0: QOS_NORMAL,
    1: QOS_HIGH,
    2: QOS_BATCH,
}
QOS_TO_CODE: dict[str, int] = {v: k for k, v in CODE_TO_QOS.items()}


@dataclass
class ShmPhaseSnapshot:
    global_seq: int
    queue_wait_ewma_s: float
    tool_dur_ewma_s: float
    priority_enabled: bool
    active_set_cap: int
    gpu_util_pct: float
    agents: dict[str, dict[str, Any]]


class PhaseMapSHM:
    """Lock-free seqlock shared-memory phase map shared between coordinator & KV engine."""

    def __init__(
        self,
        path: str | Path,
        create: bool = True,
        mode: int = 0o600,
        max_slots: int = PHASE_SHM_MAX_SLOTS,
        stale_active_reclaim_s: float = 300.0,
    ) -> None:
        if not (1 <= max_slots <= PHASE_SHM_MAX_SLOTS):
            raise ValueError(f"max_slots must be in 1..{PHASE_SHM_MAX_SLOTS}, got {max_slots}")
        self.path = Path(path)
        self._max_slots = max_slots
        self._stale_active_reclaim_s = max(0.0, float(stale_active_reclaim_s))
        self._lock = threading.Lock()
        self._fd = -1
        self._mm: mmap.mmap | None = None
        self._agent_to_slot: dict[str, int] = {}
        self._slot_to_agent: dict[int, str] = {}
        self._slot_phase: dict[int, int] = {}
        self._slot_ts: dict[int, float] = {}
        self._slot_expected_tool: dict[int, float] = {}
        self._next_slot = 0
        self._last_read_seq = -1
        self.stale_slot_reclaims = 0

        flags = (os.O_RDWR if create else os.O_RDONLY) | getattr(os, "O_NOFOLLOW", 0)
        if create:
            flags |= os.O_CREAT
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self.path), flags, mode)
        else:
            self._fd = os.open(str(self.path), flags)

        try:
            st = os.fstat(self._fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"PhaseMapSHM path is not a regular file: {self.path}")
            if hasattr(os, "geteuid"):
                euid = os.geteuid()
                if st.st_uid not in (euid, 0):
                    raise PermissionError(
                        f"PhaseMapSHM file {self.path} owned by uid {st.st_uid}, expected {euid} or root"
                    )
            if create:
                try:
                    os.fchmod(self._fd, mode)
                except OSError:
                    pass
                if st.st_size < PHASE_SHM_TOTAL_SIZE:
                    os.ftruncate(self._fd, PHASE_SHM_TOTAL_SIZE)
            elif st.st_size < PHASE_SHM_TOTAL_SIZE:
                raise ValueError(
                    f"PhaseMapSHM file {self.path} is too small ({st.st_size} < {PHASE_SHM_TOTAL_SIZE} bytes)"
                )

            access = mmap.ACCESS_WRITE if create else mmap.ACCESS_READ
            self._mm = mmap.mmap(self._fd, PHASE_SHM_TOTAL_SIZE, access=access)
        except Exception:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1
            raise

        self._writable = create

        if create:
            magic, _, ver = struct.unpack_from("<QQI", self._mm, 0)
            if magic != PHASE_SHM_MAGIC or ver != PHASE_SHM_VERSION:
                self.reset()
            else:
                self._rebuild_index()

    def reset(self) -> None:
        assert self._mm is not None and self._writable
        with self._lock:
            self._mm[0:PHASE_SHM_TOTAL_SIZE] = b"\x00" * PHASE_SHM_TOTAL_SIZE
            struct.pack_into(
                _HDR_FULL_FMT,
                self._mm,
                0,
                PHASE_SHM_MAGIC,
                2,  # initial even seqlock
                PHASE_SHM_VERSION,
                self._max_slots,
                0,
                0,
                1.0,
                3.0,
                0,
                0.0,
                time.monotonic_ns(),
            )
            _memory_fence()
            self._agent_to_slot.clear()
            self._slot_to_agent.clear()
            self._slot_phase.clear()
            self._slot_ts.clear()
            self._slot_expected_tool.clear()
            self._next_slot = 0

    def _rebuild_index(self) -> None:
        assert self._mm is not None
        hdr_max = struct.unpack_from("<I", self._mm, 20)[0]
        if 1 <= hdr_max <= PHASE_SHM_MAX_SLOTS:
            self._max_slots = min(self._max_slots, hdr_max)
        active = struct.unpack_from("<I", self._mm, 24)[0]
        active = min(active, self._max_slots)
        self._agent_to_slot.clear()
        self._slot_to_agent.clear()
        self._slot_phase.clear()
        self._slot_ts.clear()
        self._slot_expected_tool.clear()
        for idx in range(active):
            off = PHASE_SHM_HEADER_SIZE + idx * PHASE_SHM_SLOT_SIZE
            _, pcode, _, _, ts, exp_tool, _, _, id_len, raw_id = struct.unpack_from(_SLOT_FMT, self._mm, off)
            if pcode != 0 and 0 < id_len <= 32:
                aid = raw_id[:id_len].decode("utf-8", errors="ignore")
                self._agent_to_slot[aid] = idx
                self._slot_to_agent[idx] = aid
                self._slot_phase[idx] = pcode
                self._slot_ts[idx] = ts
                self._slot_expected_tool[idx] = exp_tool
        self._next_slot = active

    def _alloc_slot_locked(self, norm_id: str, now_ts: float) -> int:
        assert self._mm is not None
        if self._next_slot < self._max_slots:
            slot = self._next_slot
            self._next_slot += 1
            struct.pack_into("<I", self._mm, 24, self._next_slot)
            return slot

        # Table full:
        # 1) Reclaim oldest CLOSED slot first.
        # 2) Reclaim oldest IDLE/UNKNOWN slot second.
        # 3) Reclaim oldest overdue/abandoned ACTING/THINKING slot that exceeded stale_active_reclaim_s.
        # Fresh live THINKING/ACTING slots are NEVER silently overwritten (raises OverflowError).
        for reclaim_codes in ((6,), (1, 2)):
            candidates = [
                (self._slot_ts.get(s, 0.0), s)
                for s, pcode in self._slot_phase.items()
                if pcode in reclaim_codes
            ]
            if candidates:
                candidates.sort()
                slot = candidates[0][1]
                old_id = self._slot_to_agent.pop(slot, None)
                if old_id is not None:
                    self._agent_to_slot.pop(old_id, None)
                return slot

        if self._stale_active_reclaim_s > 0.0:
            stale_candidates: list[tuple[float, int]] = []
            for s, pcode in self._slot_phase.items():
                if pcode in (3, 4):
                    s_ts = self._slot_ts.get(s, 0.0)
                    exp_t = max(0.0, self._slot_expected_tool.get(s, 3.0))
                    cutoff = max(self._stale_active_reclaim_s, 4.0 * exp_t)
                    if (now_ts - s_ts) >= cutoff:
                        stale_candidates.append((s_ts, s))
            if stale_candidates:
                stale_candidates.sort()
                slot = stale_candidates[0][1]
                old_id = self._slot_to_agent.pop(slot, None)
                if old_id is not None:
                    self._agent_to_slot.pop(old_id, None)
                self.stale_slot_reclaims += 1
                log.warning(
                    "PhaseMapSHM full: reclaimed overdue slot %d (prev_agent=%r, age=%.1fs)",
                    slot,
                    old_id,
                    now_ts - stale_candidates[0][0],
                )
                return slot

        raise OverflowError(
            f"PhaseMapSHM full: all {self._max_slots} slots occupied by live active agents "
            f"(cannot allocate slot for {norm_id!r})"
        )

    def _begin_hdr_write_locked(self) -> int:
        assert self._mm is not None
        gseq = struct.unpack_from("<Q", self._mm, 8)[0]
        odd_g = ((gseq + 1) | 1) & _U64_MAX
        struct.pack_into("<Q", self._mm, 8, odd_g)
        _memory_fence()
        return odd_g

    def _end_hdr_write_locked(self, odd_g: int) -> None:
        assert self._mm is not None
        _memory_fence()
        struct.pack_into("<Q", self._mm, 8, (odd_g + 1) & _U64_MAX)
        _memory_fence()

    def update_meta(
        self,
        queue_wait_ewma_s: float,
        tool_dur_ewma_s: float,
        priority_enabled: bool,
        active_set_cap: int = 0,
        gpu_util_pct: float = 0.0,
    ) -> None:
        assert self._mm is not None and self._writable
        qw = _finite_nonneg_float(queue_wait_ewma_s, default=1.0)
        td = _finite_nonneg_float(tool_dur_ewma_s, default=3.0)
        cap = max(0, min(_U32_MAX, int(active_set_cap)))
        gpu_u = _finite_nonneg_float(gpu_util_pct, default=0.0, hi=100.0)
        hdr_tail = struct.pack("<IddIfQ", 1 if priority_enabled else 0, qw, td, cap, gpu_u, time.monotonic_ns())
        with self._lock:
            odd_g = self._begin_hdr_write_locked()
            try:
                self._mm[28:64] = hdr_tail
            finally:
                self._end_hdr_write_locked(odd_g)

    def set_agent(
        self,
        agent_id: str,
        phase: str,
        ts: float,
        expected_tool_s: float = 3.0,
        est_prefill_toks: int = 1024,
        eta_s: float | None = None,
        queue_wait_ewma_s: float | None = None,
        tool_dur_ewma_s: float | None = None,
        priority_enabled: bool | None = None,
        qos_class: str = QOS_NORMAL,
        *,
        eta_is_deadline: bool = False,
    ) -> None:
        """Write one slot. `eta_is_deadline` sets flags bit 1: eta_s is the
        time from ts to the request's deadline. `qos_class` goes to bits 2..3."""
        assert self._mm is not None and self._writable
        norm_id = normalize_agent_id(agent_id)
        aid_b = norm_id.encode("utf-8")
        pcode = PHASE_TO_CODE.get(phase.upper(), 2)
        qcode = QOS_TO_CODE.get(str(qos_class).upper(), 0)
        flags = (1 if eta_s is not None else 0) | ((qcode & 0x3) << 2)
        if eta_s is not None and eta_is_deadline:
            flags |= 2
        ts_val = float(ts) if math.isfinite(float(ts)) else time.monotonic()
        exp_tool_val = _finite_nonneg_float(expected_tool_s, default=3.0)
        eta_val = _finite_nonneg_float(eta_s, default=0.0) if eta_s is not None else 0.0
        prefill_val = _clamp_prefill_toks(est_prefill_toks)

        # Pack the entire slot payload BEFORE touching the seqlock so no packing or
        # range error can ever wedge a slot in an odd (write-in-progress) state.
        slot_payload = struct.pack(
            _SLOT_PAYLOAD_FMT,
            pcode,
            flags,
            0,
            ts_val,
            exp_tool_val,
            eta_val,
            prefill_val,
            len(aid_b),
            aid_b.ljust(32, b"\x00"),
        )

        with self._lock:
            slot = self._agent_to_slot.get(norm_id)
            if slot is None:
                slot = self._alloc_slot_locked(norm_id, ts_val)
                self._agent_to_slot[norm_id] = slot
                self._slot_to_agent[slot] = norm_id
            self._slot_phase[slot] = pcode
            self._slot_ts[slot] = ts_val
            self._slot_expected_tool[slot] = exp_tool_val

            off = PHASE_SHM_HEADER_SIZE + slot * PHASE_SHM_SLOT_SIZE
            cur_sseq = struct.unpack_from("<I", self._mm, off)[0]
            odd_seq = ((cur_sseq + 1) | 1) & _U32_MAX
            even_seq = (odd_seq + 1) & _U32_MAX
            struct.pack_into("<I", self._mm, off, odd_seq)
            _memory_fence()
            try:
                self._mm[off + 4 : off + PHASE_SHM_SLOT_SIZE] = slot_payload
            finally:
                _memory_fence()
                struct.pack_into("<I", self._mm, off, even_seq)
                _memory_fence()

            odd_g = self._begin_hdr_write_locked()
            try:
                if priority_enabled is not None:
                    struct.pack_into("<I", self._mm, 28, 1 if priority_enabled else 0)
                if queue_wait_ewma_s is not None:
                    struct.pack_into("<d", self._mm, 32, _finite_nonneg_float(queue_wait_ewma_s, default=1.0))
                if tool_dur_ewma_s is not None:
                    struct.pack_into("<d", self._mm, 40, _finite_nonneg_float(tool_dur_ewma_s, default=3.0))
                struct.pack_into("<Q", self._mm, 56, time.monotonic_ns())
            finally:
                self._end_hdr_write_locked(odd_g)

    def current_seq(self) -> int:
        assert self._mm is not None
        return int(struct.unpack_from("<Q", self._mm, 8)[0])

    def _read_header_consistent(self) -> tuple[Any, ...] | None:
        assert self._mm is not None
        for attempt in range(256):
            g1 = struct.unpack_from("<Q", self._mm, 8)[0]
            _memory_fence()
            if (g1 & 1) == 0:
                hdr = struct.unpack_from(_HDR_FULL_FMT, self._mm, 0)
                _memory_fence()
                g2 = struct.unpack_from("<Q", self._mm, 8)[0]
                if g1 == hdr[1] == g2:
                    return hdr
            if (attempt & 15) == 15:
                time.sleep(0.0001)
        return None

    def read_if_changed(self, force: bool = False) -> ShmPhaseSnapshot | None:
        assert self._mm is not None
        hdr = self._read_header_consistent()
        if hdr is None:
            return None
        magic, gseq, ver, max_slots, active, pri_en, q_wait, t_dur, aset_cap, gpu_u, _ = hdr
        if magic != PHASE_SHM_MAGIC or ver != PHASE_SHM_VERSION:
            return None
        if not force and gseq == self._last_read_seq:
            return None

        n_slots = min(active, max_slots, PHASE_SHM_MAX_SLOTS)
        agents: dict[str, dict[str, Any]] = {}
        for idx in range(n_slots):
            off = PHASE_SHM_HEADER_SIZE + idx * PHASE_SHM_SLOT_SIZE
            parsed = False
            for attempt in range(256):
                s1 = struct.unpack_from("<I", self._mm, off)[0]
                _memory_fence()
                if (s1 & 1) == 0:
                    s_mid, pcode, flags, _, ts, exp_tool, eta_val, prefill, id_len, raw_id = (
                        struct.unpack_from(_SLOT_FMT, self._mm, off)
                    )
                    _memory_fence()
                    s2 = struct.unpack_from("<I", self._mm, off)[0]
                    if s1 == s_mid == s2:
                        if pcode != 0 and 0 < id_len <= 32:
                            aid = raw_id[:id_len].decode("utf-8", errors="ignore")
                            agents[aid] = {
                                "phase": CODE_TO_PHASE.get(pcode, "UNKNOWN"),
                                "ts": ts,
                                "expected_tool_s": exp_tool,
                                "est_prefill_toks": prefill,
                                "eta_s": eta_val if (flags & 1) else None,
                                "eta_is_deadline": bool(flags & 1) and bool(flags & 2),
                                "qos_class": CODE_TO_QOS.get((flags >> 2) & 0x3, QOS_NORMAL),
                            }
                        parsed = True
                        break
                if (attempt & 15) == 15:
                    time.sleep(0.0001)
            if not parsed:
                log.warning("PhaseMapSHM slot %d stayed busy/odd past retry limit; skipping", idx)

        self._last_read_seq = gseq
        return ShmPhaseSnapshot(
            global_seq=gseq,
            queue_wait_ewma_s=max(0.01, q_wait),
            tool_dur_ewma_s=max(0.05, t_dur),
            priority_enabled=bool(pri_en),
            active_set_cap=aset_cap,
            gpu_util_pct=gpu_u,
            agents=agents,
        )

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "PhaseMapSHM":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
