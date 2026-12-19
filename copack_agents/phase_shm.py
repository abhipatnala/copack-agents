"""Lock-free shared-memory agent phase table.

Replaces /dev/shm JSON file polling (stat + open + json.loads) with a fixed-slot
mmap seqlock table so coordinator phase updates become visible to vLLM's
VLLMPhaseAwareCachePolicy with minimal IPC overhead and no file-rename races.

Layout (256 KiB):
  - Header (64 bytes, cache-line aligned):
      uint64 magic          (0..7)   = 0x434F4C4F43504833 ("COLOCPH3")
      uint64 global_seq     (8..15)  monotonically incremented on every update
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
      uint8  flags          (5)      bit0 = has_eta, bit1 = eta_s is a deadline (from ts)
      uint16 reserved       (6..7)
      double ts             (8..15)  monotonic timestamp of last phase transition
      float  expected_tool  (16..19)
      float  eta_s          (20..23)
      int32  est_prefill    (24..27)
      uint32 id_len         (28..31)
      char   agent_id[32]   (32..63) UTF-8 key (IDs > 32 bytes are SHA-256 hashed to "h:<30-hex>")
"""

from __future__ import annotations

import hashlib
import mmap
import os
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PHASE_SHM_MAGIC = 0x434F4C4F43504833  # "COLOCPH3"
PHASE_SHM_VERSION = 3
PHASE_SHM_HEADER_SIZE = 64
PHASE_SHM_SLOT_SIZE = 64
PHASE_SHM_MAX_SLOTS = 4095
PHASE_SHM_TOTAL_SIZE = PHASE_SHM_HEADER_SIZE + PHASE_SHM_MAX_SLOTS * PHASE_SHM_SLOT_SIZE


def normalize_agent_id(agent_id: str) -> str:
    """Return a <=32-byte UTF-8 key, hashing longer IDs deterministically to avoid prefix collisions."""
    raw = agent_id.encode("utf-8")
    if len(raw) <= 32:
        return agent_id
    return "h:" + hashlib.sha256(raw).hexdigest()[:30]

_HDR_FULL_FMT = "<QQIIIIddIfQ"
assert struct.calcsize(_HDR_FULL_FMT) == PHASE_SHM_HEADER_SIZE

_SLOT_FMT = "<IBBHdffII32s"
assert struct.calcsize(_SLOT_FMT) == PHASE_SHM_SLOT_SIZE

CODE_TO_PHASE: dict[int, str] = {
    1: "IDLE",
    2: "UNKNOWN",
    3: "THINKING",
    4: "ACTING",
    5: "SHARED",
    6: "CLOSED",
}
PHASE_TO_CODE: dict[str, int] = {v: k for k, v in CODE_TO_PHASE.items()}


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
    """Lock-free seqlock shared-memory phase map shared between coordinator & vLLM."""

    def __init__(
        self,
        path: str | Path,
        create: bool = True,
        mode: int = 0o600,
        max_slots: int = PHASE_SHM_MAX_SLOTS,
    ) -> None:
        if not (1 <= max_slots <= PHASE_SHM_MAX_SLOTS):
            raise ValueError(f"max_slots must be in 1..{PHASE_SHM_MAX_SLOTS}, got {max_slots}")
        self.path = Path(path)
        self._max_slots = max_slots
        self._lock = threading.Lock()
        self._fd = -1
        self._mm: mmap.mmap | None = None
        self._agent_to_slot: dict[str, int] = {}
        self._slot_to_agent: dict[int, str] = {}
        self._slot_phase: dict[int, int] = {}
        self._slot_ts: dict[int, float] = {}
        self._next_slot = 0
        self._last_read_seq = -1

        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        if create:
            flags |= os.O_CREAT
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self.path), flags, mode)
            try:
                os.chmod(self.path, mode)
            except OSError:
                pass
        else:
            self._fd = os.open(str(self.path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))

        st = os.fstat(self._fd)
        if create and st.st_size < PHASE_SHM_TOTAL_SIZE:
            os.ftruncate(self._fd, PHASE_SHM_TOTAL_SIZE)
        access = mmap.ACCESS_WRITE if create else mmap.ACCESS_READ
        self._mm = mmap.mmap(self._fd, PHASE_SHM_TOTAL_SIZE, access=access)
        self._writable = create

        if create:
            magic = struct.unpack_from("<Q", self._mm, 0)[0]
            if magic != PHASE_SHM_MAGIC:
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
                2,  # initial even seq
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
            self._agent_to_slot.clear()
            self._slot_to_agent.clear()
            self._slot_phase.clear()
            self._slot_ts.clear()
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
        for idx in range(active):
            off = PHASE_SHM_HEADER_SIZE + idx * PHASE_SHM_SLOT_SIZE
            _, pcode, _, _, ts, _, _, _, id_len, raw_id = struct.unpack_from(_SLOT_FMT, self._mm, off)
            if pcode != 0 and 0 < id_len <= 32:
                aid = raw_id[:id_len].decode("utf-8", errors="ignore")
                self._agent_to_slot[aid] = idx
                self._slot_to_agent[idx] = aid
                self._slot_phase[idx] = pcode
                self._slot_ts[idx] = ts
        self._next_slot = active

    def _alloc_slot_locked(self, norm_id: str) -> int:
        assert self._mm is not None
        if self._next_slot < self._max_slots:
            slot = self._next_slot
            self._next_slot += 1
            struct.pack_into("<I", self._mm, 24, self._next_slot)
            return slot

        # Table full: reclaim oldest CLOSED slot first, then oldest IDLE/UNKNOWN slot.
        # Never silently overwrite a live THINKING/ACTING agent!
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

        raise OverflowError(
            f"PhaseMapSHM full: all {self._max_slots} slots occupied by active agents "
            f"(cannot allocate slot for {norm_id!r})"
        )

    def update_meta(
        self,
        queue_wait_ewma_s: float,
        tool_dur_ewma_s: float,
        priority_enabled: bool,
        active_set_cap: int = 0,
        gpu_util_pct: float = 0.0,
    ) -> None:
        assert self._mm is not None and self._writable
        with self._lock:
            seq = struct.unpack_from("<Q", self._mm, 8)[0] + 2
            struct.pack_into("<I", self._mm, 28, 1 if priority_enabled else 0)
            struct.pack_into("<ddIfQ", self._mm, 32, queue_wait_ewma_s, tool_dur_ewma_s, active_set_cap, gpu_util_pct, time.monotonic_ns())
            struct.pack_into("<Q", self._mm, 8, seq)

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
        *,
        eta_is_deadline: bool = False,
    ) -> None:
        """Write one slot. `eta_is_deadline` sets flags bit 1: eta_s is the
        time from ts to the request's deadline."""
        assert self._mm is not None and self._writable
        norm_id = normalize_agent_id(agent_id)
        aid_b = norm_id.encode("utf-8")
        pcode = PHASE_TO_CODE.get(phase.upper(), 2)
        flags = 1 if eta_s is not None else 0
        if eta_s is not None and eta_is_deadline:
            flags |= 2
        eta_val = float(eta_s) if eta_s is not None else 0.0

        with self._lock:
            slot = self._agent_to_slot.get(norm_id)
            if slot is None:
                slot = self._alloc_slot_locked(norm_id)
                self._agent_to_slot[norm_id] = slot
                self._slot_to_agent[slot] = norm_id
            self._slot_phase[slot] = pcode
            self._slot_ts[slot] = ts

            off = PHASE_SHM_HEADER_SIZE + slot * PHASE_SHM_SLOT_SIZE
            cur_sseq = struct.unpack_from("<I", self._mm, off)[0]
            # Begin seqlock write (odd)
            odd_seq = (cur_sseq + 1) | 1
            struct.pack_into("<I", self._mm, off, odd_seq)
            struct.pack_into(
                "<BBHdffII32s",
                self._mm,
                off + 4,
                pcode,
                flags,
                0,
                ts,
                float(expected_tool_s),
                eta_val,
                int(est_prefill_toks),
                len(aid_b),
                aid_b.ljust(32, b"\x00"),
            )
            # End seqlock write (even)
            struct.pack_into("<I", self._mm, off, odd_seq + 1)

            if priority_enabled is not None:
                struct.pack_into("<I", self._mm, 28, 1 if priority_enabled else 0)
            if queue_wait_ewma_s is not None:
                struct.pack_into("<d", self._mm, 32, float(queue_wait_ewma_s))
            if tool_dur_ewma_s is not None:
                struct.pack_into("<d", self._mm, 40, float(tool_dur_ewma_s))
            struct.pack_into("<Q", self._mm, 56, time.monotonic_ns())
            gseq = struct.unpack_from("<Q", self._mm, 8)[0] + 2
            struct.pack_into("<Q", self._mm, 8, gseq)

    def current_seq(self) -> int:
        assert self._mm is not None
        return int(struct.unpack_from("<Q", self._mm, 8)[0])

    def read_if_changed(self, force: bool = False) -> ShmPhaseSnapshot | None:
        assert self._mm is not None
        magic, gseq, ver, max_slots, active, pri_en, q_wait, t_dur, aset_cap, gpu_u, _ = (
            struct.unpack_from(_HDR_FULL_FMT, self._mm, 0)
        )
        if magic != PHASE_SHM_MAGIC or ver != PHASE_SHM_VERSION:
            return None
        if not force and gseq == self._last_read_seq:
            return None

        n_slots = min(active, max_slots, PHASE_SHM_MAX_SLOTS)
        agents: dict[str, dict[str, Any]] = {}
        for idx in range(n_slots):
            off = PHASE_SHM_HEADER_SIZE + idx * PHASE_SHM_SLOT_SIZE
            for _ in range(3):
                s1 = struct.unpack_from("<I", self._mm, off)[0]
                if s1 & 1:
                    continue
                _, pcode, flags, _, ts, exp_tool, eta_val, prefill, id_len, raw_id = (
                    struct.unpack_from(_SLOT_FMT, self._mm, off)
                )
                s2 = struct.unpack_from("<I", self._mm, off)[0]
                if s1 == s2:
                    if pcode != 0 and 0 < id_len <= 32:
                        aid = raw_id[:id_len].decode("utf-8", errors="ignore")
                        agents[aid] = {
                            "phase": CODE_TO_PHASE.get(pcode, "UNKNOWN"),
                            "ts": ts,
                            "expected_tool_s": exp_tool,
                            "est_prefill_toks": prefill,
                            "eta_s": eta_val if (flags & 1) else None,
                            "eta_is_deadline": bool(flags & 1) and bool(flags & 2),
                        }
                    break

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
