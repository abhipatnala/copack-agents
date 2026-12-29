"""Engine-agnostic elastic OS mmap/munmap slab pool with phase-aware draining.

Designed as the core shared-DRAM KV cache backing store for CoPack-Agents:
  - Allocates memory exclusively in discrete anonymous `mmap` slabs (default 128 MiB
    or 256 MiB) rather than Python heap allocations, so shrinking a slab calls
    `madvise(MADV_DONTNEED)` + `munmap()` and immediately returns physical 4 KiB
    pages back to the Linux / macOS kernel buddy allocator (`VmRSS` drops cleanly).
  - Sub-allocates fixed-size chunk slots inside each slab with zero-copy `memoryview`
    slices and per-slot read/write pinning (`slot_pins` + deferred slot recycling)
    so concurrent lock-free reads can NEVER observe evicted or overwritten bytes.
  - Integrates directly with `PhaseAwareCachePolicy` (`auto_belady` + `PhaseMapSHM`)
    using continuous QoS x ETA retention weights for both chunk-level eviction and
    whole-slab draining:
      1. Selects victim slabs dominated by CLOSED / IDLE / far-ETA / low-QoS chunks.
      2. Evacuates hot chunks (`SHARED`, `HIGH`, short-ETA active) to free slots in
         survivor slabs before unmapping the victim slab.
      3. Compacts sparse slabs lock-free outside the pool mutex using dual-slot pinning.
      4. Waits for per-slab `in_flight` I/O refcounts to hit 0 before `munmap()`.
  - Synchronizes runtime grow/shrink ceilings over lock-free `BudgetSHM` (single-rank
    `TP = 1` unified memory) with a background watcher thread for sub-10ms acks.
"""

from __future__ import annotations

import collections
import concurrent.futures
import ctypes
import ctypes.util
import hashlib
import json
import logging
import mmap
import os
import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Iterable

from .budget_shm import BudgetSHM
from .phase_shm import normalize_agent_id
from .vllm_phase_policy import (
    PHASE_CLOSED,
    PHASE_IDLE,
    PHASE_SHARED,
    PHASE_UNKNOWN,
    PhaseAwareCachePolicy,
)

log = logging.getLogger("copack_agents.elastic_slab_pool")

# Best-effort OS madvise(MADV_DONTNEED/MADV_FREE) before munmap to accelerate page return.
_LIBC: ctypes.CDLL | None = None
_MADV_DONTNEED: int | None = None
try:
    _libc_name = ctypes.util.find_library("c")
    if _libc_name:
        _LIBC = ctypes.CDLL(_libc_name, use_errno=True)
        _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.madvise.restype = ctypes.c_int
        # Linux MADV_DONTNEED=4; macOS MADV_FREE=5
        _MADV_DONTNEED = 4 if platform.system() == "Linux" else 5
except Exception:
    _LIBC = None
    _MADV_DONTNEED = None


def _madvise_dontneed(mm: mmap.mmap, size: int) -> None:
    """Advise kernel to drop physical backing pages of an anonymous mmap before unmap."""
    if _LIBC is None or _MADV_DONTNEED is None or size <= 0:
        return
    try:
        buf = (ctypes.c_char * 1).from_buffer(mm)
        addr = ctypes.addressof(buf)
        _LIBC.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), ctypes.c_int(_MADV_DONTNEED))
    except Exception:
        pass


def _fadvise_dontneed_fd(fd: int, sync_dirty: bool = False) -> None:
    """Evict file pages from the OS page cache via POSIX_FADV_DONTNEED (safe no-op on macOS)."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    if sync_dirty and hasattr(os, "fdatasync"):
        try:
            os.fdatasync(fd)
        except OSError:
            pass
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _canonical_key_hash(key: Hashable) -> str:
    """Produce a deterministic, collision-resistant SHA-256 hex digest for any KV chunk key."""
    if isinstance(key, bytes):
        raw = b"b:" + key
    elif isinstance(key, str):
        raw = b"s:" + key.encode("utf-8", errors="surrogatepass")
    elif isinstance(key, int):
        raw = f"i:{key}".encode("ascii")
    else:
        try:
            raw = b"j:" + json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError):
            raw = b"r:" + repr(key).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


def _chunk_retention_weight(bucket: int, neg_eta: float, phase: str) -> float:
    """Continuous, strictly QoS-monotonic retention weight for slab victim scoring.

    Guarantees strict ordering across all QoS classes and phases:
      CLOSED (0.0) < BATCH_IDLE (0.1) < BATCH_UNK (0.25) < NORMAL_IDLE (0.4)
      < NORMAL_UNK (1.0) < BATCH_ACT (1.0..1.9] < NORMAL_ACT (2.0..25.0]
      < HIGH_IDLE/UNK (35.0) < HIGH_ACT (60.0..100.0] < SHARED (200.0).
    """
    if phase == PHASE_CLOSED or bucket <= -10:
        return 0.0
    if phase == PHASE_SHARED or bucket >= 100:
        return 200.0

    eta_s = max(0.05, -float(neg_eta)) if neg_eta < 0.0 else 1.0
    if bucket >= 20:
        # QOS_HIGH active (bucket 22..25): strictly dominates NORMAL active
        return 60.0 + 40.0 / (1.0 + eta_s / 3.0)
    if bucket >= 10:
        # QOS_HIGH idle/unknown (bucket 10..11)
        return 35.0 if bucket == 10 else 38.0
    if bucket >= 2:
        # QOS_NORMAL active (bucket 2..5)
        return 2.0 + 23.0 / (1.0 + eta_s / 3.0)
    if bucket == 1:
        if phase == PHASE_UNKNOWN:
            return 1.0
        # QOS_BATCH active
        return 1.0 + 0.9 / (1.0 + eta_s / 3.0)
    if bucket == 0:
        return 0.4
    if bucket == -1:
        return 0.25
    return 0.1


@dataclass
class _ChunkLoc:
    slab_id: int
    slot_idx: int
    data_len: int


class _MemorySlab:
    """Single OS-allocated anonymous mmap slab divided into fixed-size chunk slots.

    Supports per-slot pinning (`slot_pins`) and deferred slot recycling (`deferred_free_slots`)
    so a slot being read lock-free can NEVER be reused or overwritten until all readers exit.
    """

    def __init__(self, slab_id: int, slab_bytes: int, slot_bytes: int) -> None:
        if slot_bytes <= 0 or slot_bytes > slab_bytes:
            raise ValueError(f"slot_bytes ({slot_bytes}) must be in 1..{slab_bytes}")
        self.slab_id = slab_id
        self.slab_bytes = slab_bytes
        self.slot_bytes = slot_bytes
        self.num_slots = slab_bytes // slot_bytes
        self.mm: mmap.mmap | None = mmap.mmap(-1, slab_bytes)
        self.free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))
        self.slot_to_key: dict[int, Hashable] = {}
        self.slot_pins: dict[int, int] = {}
        self.deferred_free_slots: set[int] = set()
        self.in_flight: int = 0
        self.draining: bool = False
        self.compacting: bool = False
        self.closed: bool = False
        self.created_ts: float = time.monotonic()

    @property
    def used_slots(self) -> int:
        return len(self.slot_to_key)

    def has_free_slot(self) -> bool:
        return (not self.draining) and (not self.compacting) and (not self.closed) and bool(self.free_slots)

    def is_slot_pinned(self, slot_idx: int) -> bool:
        return self.slot_pins.get(slot_idx, 0) > 0

    def pin_slot(self, slot_idx: int) -> None:
        self.slot_pins[slot_idx] = self.slot_pins.get(slot_idx, 0) + 1
        self.in_flight += 1

    def unpin_slot(self, slot_idx: int) -> bool:
        """Release a per-slot pin; recycle slot to free_slots if deletion was deferred."""
        cur = self.slot_pins.get(slot_idx, 0)
        if cur <= 1:
            self.slot_pins.pop(slot_idx, None)
            if slot_idx in self.deferred_free_slots:
                self.deferred_free_slots.discard(slot_idx)
                if not self.closed:
                    self.free_slots.append(slot_idx)
        else:
            self.slot_pins[slot_idx] = cur - 1
        self.in_flight = max(0, self.in_flight - 1)
        return self.in_flight == 0 or (slot_idx not in self.slot_pins)

    def alloc_slot(self, key: Hashable) -> int:
        slot_idx = self.free_slots.pop()
        self.slot_to_key[slot_idx] = key
        return slot_idx

    def free_slot(self, slot_idx: int) -> None:
        """Unbind slot from its key; defer returning to free_slots if a reader holds a pin."""
        if slot_idx in self.slot_to_key:
            del self.slot_to_key[slot_idx]
            if self.slot_pins.get(slot_idx, 0) > 0:
                self.deferred_free_slots.add(slot_idx)
            elif not self.closed:
                self.free_slots.append(slot_idx)

    def write_slot(self, slot_idx: int, data: bytes | bytearray | memoryview) -> int:
        assert self.mm is not None and not self.closed
        n = len(data)
        if n > self.slot_bytes:
            raise ValueError(f"Payload length {n} exceeds slab slot_bytes {self.slot_bytes}")
        off = slot_idx * self.slot_bytes
        with memoryview(self.mm) as base_mv:
            base_mv[off : off + n] = data
        return n

    def read_slot_into(self, slot_idx: int, data_len: int, dest: bytearray | memoryview) -> int:
        assert self.mm is not None and not self.closed
        if len(dest) < data_len:
            raise ValueError(f"Destination buffer ({len(dest)}) smaller than chunk ({data_len})")
        off = slot_idx * self.slot_bytes
        with memoryview(self.mm) as base_mv:
            dest[:data_len] = base_mv[off : off + data_len]
        return data_len

    def read_slot_bytes(self, slot_idx: int, data_len: int) -> bytes:
        assert self.mm is not None and not self.closed
        off = slot_idx * self.slot_bytes
        return bytes(self.mm[off : off + data_len])

    def copy_slot_to(self, src_slot: int, data_len: int, dst_slab: "_MemorySlab", dst_slot: int) -> None:
        assert self.mm is not None and dst_slab.mm is not None
        assert not self.closed and not dst_slab.closed
        src_off = src_slot * self.slot_bytes
        dst_off = dst_slot * dst_slab.slot_bytes
        with memoryview(self.mm) as src_mv, memoryview(dst_slab.mm) as dst_mv:
            dst_mv[dst_off : dst_off + data_len] = src_mv[src_off : src_off + data_len]

    def release(self) -> None:
        if self.closed:
            return
        self.closed = True
        mm = self.mm
        self.mm = None
        self.free_slots.clear()
        self.slot_to_key.clear()
        self.slot_pins.clear()
        self.deferred_free_slots.clear()
        if mm is not None:
            _madvise_dontneed(mm, self.slab_bytes)
            mm.close()


@dataclass
class _SpillEntry:
    path: Path
    data_len: int
    owners: frozenset[str]
    write_gen: int


@dataclass
class _PendingSpill:
    data: bytes
    owners: frozenset[str]
    write_gen: int


class ExclusiveDiskSpillStore:
    """Write-on-evict Tier-3 NVMe spill store (zero write amplification for DRAM-resident KV).

    Hardening invariants:
      - Bounded RAM queue (`max_pending_bytes`) prevents 2x Python heap OOM spikes during
        large urgent slab shrinks (excess spills shed cleanly under urgent backpressure or
        flush synchronously on non-urgent eviction).
      - Monotonic per-write generation (`write_gen`) embedded in spill filenames eliminates
        all delete-vs-respill unlink races.
      - Complete write/read length verification + `.tmp` error cleanup + startup orphan sweep.
      - Optional `POSIX_FADV_DONTNEED` (`fadvise_dontneed=True` by default) evicts spilled
        files from the Linux host page cache after writes and reads while remaining a
        portable no-op on macOS.
      - Owner IDs are normalized via `normalize_agent_id()` so >32B UUIDs reap cleanly and
        `PHASE_SHARED` ownership is preserved across spill -> promote cycles.
    """

    def __init__(
        self,
        spill_dir: str | Path,
        max_bytes: int | None = None,
        n_workers: int = 4,
        max_pending_bytes: int = 256 * 1024 * 1024,
        clean_on_start: bool = True,
        fadvise_dontneed: bool = True,
    ) -> None:
        self.root = Path(spill_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        self.max_bytes = int(max_bytes) if max_bytes and max_bytes > 0 else None
        self.max_pending_bytes = max(1, int(max_pending_bytes))
        self.fadvise_dontneed = bool(fadvise_dontneed)
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[Hashable, _SpillEntry] = collections.OrderedDict()
        self._pending: dict[Hashable, _PendingSpill] = {}
        self._pending_bytes = 0
        self._gen_counter = 0
        self._total_bytes = 0
        self._closed = False
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(n_workers)),
            thread_name_prefix="copack-spill-io",
        )
        self._in_flight: set[concurrent.futures.Future[None]] = set()

        # Telemetry
        self.spill_writes = 0
        self.spill_write_bytes = 0
        self.spill_hits = 0
        self.spill_read_bytes = 0
        self.spill_evictions = 0
        self.spill_deleted_closed = 0
        self.spill_dropped_backpressure = 0
        self.spill_corrupt_reads = 0

        if clean_on_start:
            self._sweep_orphans()

    def _sweep_orphans(self) -> None:
        """Remove orphaned .tmp and stale .kv files left by a prior crashed process."""
        try:
            for sub in self.root.iterdir():
                if not sub.is_dir() or len(sub.name) != 2:
                    continue
                try:
                    int(sub.name, 16)
                except ValueError:
                    continue
                for f in sub.iterdir():
                    if f.is_file() and (f.name.endswith(".tmp") or f.name.endswith(".kv")):
                        try:
                            f.unlink(missing_ok=True)
                        except OSError:
                            pass
        except OSError:
            pass

    def _path_for_key(self, key: Hashable, write_gen: int) -> Path:
        h = _canonical_key_hash(key)
        return self.root / h[:2] / f"{h}.{write_gen}.kv"

    def spill_async(
        self,
        key: Hashable,
        data: bytes,
        owners: Iterable[str] = (),
        sync: bool = False,
        drop_if_pending_full: bool = False,
    ) -> bool:
        """Persist an evicted live chunk to NVMe asynchronously (or sync when bounded/requested)."""
        if not data:
            return False
        data_len = len(data)
        owner_set = frozenset(normalize_agent_id(str(o)) for o in owners if o)
        run_sync = sync
        write_gen = 0
        old_path_to_unlink: Path | None = None

        with self._lock:
            if self._closed:
                return False
            existing = self._entries.get(key)
            if existing is not None and existing.data_len == data_len:
                # Already safely on disk; merge any new owners and refresh LRU.
                if owner_set and not owner_set.issubset(existing.owners):
                    existing.owners = existing.owners | owner_set
                self._entries.move_to_end(key)
                return True

            prev_pend = self._pending.get(key)
            delta_bytes = data_len - (len(prev_pend.data) if prev_pend is not None else 0)
            if (self._pending_bytes + delta_bytes) > self.max_pending_bytes:
                if drop_if_pending_full:
                    self.spill_dropped_backpressure += 1
                    return False
                run_sync = True

            self._gen_counter += 1
            write_gen = self._gen_counter
            if prev_pend is not None:
                self._pending_bytes = max(0, self._pending_bytes - len(prev_pend.data))
            if existing is not None:
                self._entries.pop(key, None)
                self._total_bytes = max(0, self._total_bytes - existing.data_len)
                old_path_to_unlink = existing.path

            self._pending[key] = _PendingSpill(data=data, owners=owner_set, write_gen=write_gen)
            self._pending_bytes += data_len

        if old_path_to_unlink is not None:
            try:
                old_path_to_unlink.unlink(missing_ok=True)
            except OSError:
                pass

        if run_sync:
            self._write_worker(key, data, owner_set, write_gen)
            return True

        with self._lock:
            if self._closed:
                pend = self._pending.pop(key, None)
                if pend is not None:
                    self._pending_bytes = max(0, self._pending_bytes - len(pend.data))
                return False
            fut = self._executor.submit(self._write_worker, key, data, owner_set, write_gen)
            self._in_flight.add(fut)
        fut.add_done_callback(self._on_write_done)
        return True

    def _on_write_done(self, fut: concurrent.futures.Future[None]) -> None:
        with self._lock:
            self._in_flight.discard(fut)

    def _write_worker(
        self,
        key: Hashable,
        data: bytes,
        owners: frozenset[str],
        write_gen: int,
    ) -> None:
        p = self._path_for_key(key, write_gen)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(
                str(tmp),
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            try:
                view = memoryview(data)
                written = 0
                total = len(view)
                while written < total:
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError(f"Short write to spill file {tmp}: {written}/{total}")
                    written += n
                if self.fadvise_dontneed:
                    _fadvise_dontneed_fd(fd, sync_dirty=True)
            finally:
                os.close(fd)
            os.replace(tmp, p)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            with self._lock:
                pend = self._pending.get(key)
                if pend is not None and pend.write_gen == write_gen:
                    self._pending.pop(key, None)
                    self._pending_bytes = max(0, self._pending_bytes - len(pend.data))
            return

        to_unlink: list[Path] = []
        with self._lock:
            pend = self._pending.get(key)
            # Only commit if our exact generation is still the active pending write!
            if self._closed or pend is None or pend.write_gen != write_gen:
                if pend is not None and pend.write_gen == write_gen:
                    self._pending.pop(key, None)
                    self._pending_bytes = max(0, self._pending_bytes - len(pend.data))
                to_unlink.append(p)
            else:
                self._pending.pop(key, None)
                self._pending_bytes = max(0, self._pending_bytes - len(pend.data))
                prev = self._entries.pop(key, None)
                if prev is not None:
                    self._total_bytes = max(0, self._total_bytes - prev.data_len)
                    if prev.path != p:
                        to_unlink.append(prev.path)
                self._entries[key] = _SpillEntry(
                    path=p,
                    data_len=len(data),
                    owners=pend.owners or owners,
                    write_gen=write_gen,
                )
                self._total_bytes += len(data)
                self.spill_writes += 1
                self.spill_write_bytes += len(data)
                if self.max_bytes is not None:
                    while self._total_bytes > self.max_bytes and len(self._entries) > 1:
                        _, old = self._entries.popitem(last=False)
                        self._total_bytes = max(0, self._total_bytes - old.data_len)
                        self.spill_evictions += 1
                        to_unlink.append(old.path)

        for up in to_unlink:
            try:
                up.unlink(missing_ok=True)
            except OSError:
                pass

    def contains(self, key: Hashable) -> bool:
        with self._lock:
            return (key in self._entries) or (key in self._pending)

    def tag_owner(self, key: Hashable, agent_id: str) -> None:
        if not agent_id:
            return
        norm = normalize_agent_id(agent_id)
        with self._lock:
            pend = self._pending.get(key)
            if pend is not None:
                pend.owners = pend.owners | {norm}
            ent = self._entries.get(key)
            if ent is not None:
                ent.owners = ent.owners | {norm}

    def read_into_with_owners(
        self, key: Hashable, dest: bytearray | memoryview
    ) -> tuple[int, frozenset[str]]:
        with self._lock:
            pend = self._pending.get(key)
            if pend is not None:
                raw = pend.data
                n = len(raw)
                if len(dest) < n:
                    raise ValueError(f"Destination buffer ({len(dest)}) smaller than chunk ({n})")
                dest[:n] = raw
                self.spill_hits += 1
                self.spill_read_bytes += n
                return n, pend.owners
            ent = self._entries.get(key)
            if ent is None:
                return 0, frozenset()
            self._entries.move_to_end(key)
            path = ent.path
            data_len = ent.data_len
            owners = ent.owners
            expected_gen = ent.write_gen

        if len(dest) < data_len:
            raise ValueError(f"Destination buffer ({len(dest)}) smaller than chunk ({data_len})")
        try:
            total = 0
            target_mv = memoryview(dest)[:data_len]
            with open(path, "rb") as f:
                while total < data_len:
                    n = f.readinto(target_mv[total:]) or 0
                    if n <= 0:
                        break
                    total += n
                if self.fadvise_dontneed:
                    _fadvise_dontneed_fd(f.fileno())
        except OSError:
            self._delete_if_gen(key, expected_gen)
            return 0, frozenset()

        if total != data_len:
            with self._lock:
                self.spill_corrupt_reads += 1
            self._delete_if_gen(key, expected_gen)
            return 0, frozenset()

        with self._lock:
            self.spill_hits += 1
            self.spill_read_bytes += total
        return total, owners

    def read_into(self, key: Hashable, dest: bytearray | memoryview) -> int:
        n, _ = self.read_into_with_owners(key, dest)
        return n

    def read_bytes_with_owners(self, key: Hashable) -> tuple[bytes | None, frozenset[str]]:
        with self._lock:
            pend = self._pending.get(key)
            if pend is not None:
                raw = pend.data
                self.spill_hits += 1
                self.spill_read_bytes += len(raw)
                return raw, pend.owners
            ent = self._entries.get(key)
            if ent is None:
                return None, frozenset()
            self._entries.move_to_end(key)
            path = ent.path
            data_len = ent.data_len
            owners = ent.owners
            expected_gen = ent.write_gen

        try:
            with open(path, "rb") as f:
                raw = f.read()
                if self.fadvise_dontneed:
                    _fadvise_dontneed_fd(f.fileno())
        except OSError:
            self._delete_if_gen(key, expected_gen)
            return None, frozenset()
        if len(raw) != data_len:
            with self._lock:
                self.spill_corrupt_reads += 1
            self._delete_if_gen(key, expected_gen)
            return None, frozenset()

        with self._lock:
            self.spill_hits += 1
            self.spill_read_bytes += len(raw)
        return raw, owners

    def read_bytes(self, key: Hashable) -> bytes | None:
        raw, _ = self.read_bytes_with_owners(key)
        return raw

    def _delete_if_gen(self, key: Hashable, expected_gen: int) -> None:
        path: Path | None = None
        with self._lock:
            ent = self._entries.get(key)
            if ent is not None and ent.write_gen == expected_gen:
                self._entries.pop(key, None)
                self._total_bytes = max(0, self._total_bytes - ent.data_len)
                path = ent.path
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def delete_key(self, key: Hashable) -> bool:
        path: Path | None = None
        removed = False
        with self._lock:
            pend = self._pending.pop(key, None)
            if pend is not None:
                self._pending_bytes = max(0, self._pending_bytes - len(pend.data))
                removed = True
            ent = self._entries.pop(key, None)
            if ent is not None:
                self._total_bytes = max(0, self._total_bytes - ent.data_len)
                path = ent.path
                removed = True
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return removed

    def delete_closed_agents(self, closed_agent_ids: set[str]) -> int:
        """Unlink spilled files whose normalized owners are ALL in `closed_agent_ids`."""
        if not closed_agent_ids:
            return 0
        norm_closed = {normalize_agent_id(str(a)) for a in closed_agent_ids}
        to_unlink: list[Path] = []
        deleted = 0
        with self._lock:
            for k in [
                key
                for key, pend in self._pending.items()
                if pend.owners and pend.owners.issubset(norm_closed)
            ]:
                pend = self._pending.pop(k)
                self._pending_bytes = max(0, self._pending_bytes - len(pend.data))
                deleted += 1
            for k in [
                key
                for key, ent in self._entries.items()
                if ent.owners and ent.owners.issubset(norm_closed)
            ]:
                ent = self._entries.pop(k)
                self._total_bytes = max(0, self._total_bytes - ent.data_len)
                to_unlink.append(ent.path)
                deleted += 1
            self.spill_deleted_closed += deleted

        for p in to_unlink:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return deleted

    def flush(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            pending = list(self._in_flight)
        if pending:
            concurrent.futures.wait(pending, timeout=timeout_s)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "spilled_chunks": len(self._entries) + len(self._pending),
                "spill_bytes_on_disk": self._total_bytes,
                "spill_pending_bytes": self._pending_bytes,
                "spill_writes": self.spill_writes,
                "spill_write_bytes": self.spill_write_bytes,
                "spill_hits": self.spill_hits,
                "spill_read_bytes": self.spill_read_bytes,
                "spill_evictions": self.spill_evictions,
                "spill_deleted_closed": self.spill_deleted_closed,
                "spill_dropped_backpressure": self.spill_dropped_backpressure,
                "spill_corrupt_reads": self.spill_corrupt_reads,
            }

    def close(self) -> None:
        self.flush(timeout_s=5.0)
        with self._lock:
            self._closed = True
            self._pending.clear()
            self._pending_bytes = 0
        self._executor.shutdown(wait=True)


class ElasticSlabPool:
    """Thread-safe, phase-aware elastic OS-mmap slab pool for KV cache chunks.

    Supports dynamic runtime `set_budget_bytes(new_bytes)`:
      - Growing raises the allowed slab ceiling lazily (no eager page faults).
      - Shrinking selects victim slabs using continuous QoS x ETA urgency, evacuates
        hot chunks (`bucket >= evacuate_min_bucket`, `HIGH`, or `SHARED`) into free
        slots on survivor slabs when available, drains per-slot & per-slab refcounts,
        and `munmap()`s slabs so physical RAM returns immediately to the OS.
    """

    @staticmethod
    def recommend_slab_size(
        slot_size_bytes: int,
        target_slab_bytes: int = 128 * 1024 * 1024,
        min_slots_per_slab: int = 2,
    ) -> int:
        """Compute a page-aligned slab size that packs whole slots with minimal waste.

        Prevents 37.5%+ internal fragmentation when running 32B/34B/70B or VLM models
        whose single 256-token KV chunks are 56-80 MiB.
        """
        if slot_size_bytes <= 0:
            return max(4096, int(target_slab_bytes))
        n_slots = max(int(min_slots_per_slab), round(target_slab_bytes / slot_size_bytes))
        raw = n_slots * slot_size_bytes
        page = 4096
        return ((raw + page - 1) // page) * page

    def __init__(
        self,
        slab_size_bytes: int = 128 * 1024 * 1024,
        slot_size_bytes: int | None = None,
        initial_budget_bytes: int = 0,
        max_budget_bytes: int | None = None,
        phase_shm_path: str | Path | None = None,
        phase_map_path: str | Path | None = None,
        policy_mode: str = "auto_belady_v2",
        budget_shm_path: str | Path | None = None,
        evacuate_hot_chunks: bool = True,
        evacuate_min_bucket: int = 4,  # bucket 4 (<4s ETA), 5 (<1.2s ETA), HIGH (20+), SHARED (100)
        watcher_poll_s: float = 0.005,
        proactive_reap_closed: bool = True,
        reap_interval_s: float = 0.25,
        compact_threshold_frac: float = 0.50,
        max_compact_slabs_per_pass: int = 4,
        spill_dir: str | Path | None = None,
        max_spill_bytes: int | None = None,
        max_spill_pending_bytes: int = 256 * 1024 * 1024,
        promote_on_spill_hit: bool = True,
        fadvise_dontneed: bool = True,
    ) -> None:
        if slab_size_bytes < 4096:
            raise ValueError(f"slab_size_bytes must be >= 4096, got {slab_size_bytes}")
        if slot_size_bytes is not None and not (1 <= slot_size_bytes <= slab_size_bytes):
            raise ValueError(
                f"slot_size_bytes ({slot_size_bytes}) must be in 1..{slab_size_bytes}"
            )

        self.slab_size_bytes = int(slab_size_bytes)
        self.slot_size_bytes: int | None = int(slot_size_bytes) if slot_size_bytes else None
        if self.slot_size_bytes is not None:
            slots_per_slab = self.slab_size_bytes // self.slot_size_bytes
            waste_frac = 1.0 - (slots_per_slab * self.slot_size_bytes) / float(self.slab_size_bytes)
            if waste_frac > 0.20:
                rec = self.recommend_slab_size(self.slot_size_bytes, self.slab_size_bytes)
                log.warning(
                    "ElasticSlabPool slab_size=%dB with slot_size=%dB yields %d slot(s)/slab "
                    "(%.1f%% internal waste); consider slab_size=%dB",
                    self.slab_size_bytes,
                    self.slot_size_bytes,
                    slots_per_slab,
                    waste_frac * 100.0,
                    rec,
                )

        self.max_budget_bytes = (
            int(max_budget_bytes) if max_budget_bytes is not None else max(int(initial_budget_bytes), self.slab_size_bytes)
        )
        self.evacuate_hot_chunks = evacuate_hot_chunks
        self.evacuate_min_bucket = evacuate_min_bucket
        self.watcher_poll_s = watcher_poll_s
        self.proactive_reap_closed = proactive_reap_closed
        self.reap_interval_s = max(0.02, float(reap_interval_s))
        self.compact_threshold_frac = max(0.0, min(0.95, float(compact_threshold_frac)))
        self.max_compact_slabs_per_pass = max(0, int(max_compact_slabs_per_pass))
        self.promote_on_spill_hit = promote_on_spill_hit
        self.fadvise_dontneed = bool(fadvise_dontneed)

        self.policy = PhaseAwareCachePolicy(
            phase_map_path=phase_map_path,
            phase_shm_path=phase_shm_path,
            mode=policy_mode,
        )
        self._spill_store: ExclusiveDiskSpillStore | None = (
            ExclusiveDiskSpillStore(
                spill_dir=spill_dir,
                max_bytes=max_spill_bytes,
                max_pending_bytes=max_spill_pending_bytes,
                fadvise_dontneed=self.fadvise_dontneed,
            )
            if spill_dir is not None
            else None
        )

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._slabs: dict[int, _MemorySlab] = {}
        self._index: dict[Hashable, _ChunkLoc] = {}
        self._inflight_puts: set[Hashable] = set()
        self._next_slab_id = 1

        # Enforced ceiling in whole slabs (allocated_slabs <= allowed_slabs always after shrink)
        self._budget_bytes = self._align_down_budget(initial_budget_bytes)
        self._allowed_slabs = self._budget_bytes // self.slab_size_bytes
        self._used_bytes = 0
        self._closed = False
        self._last_reap_ts = 0.0
        self._last_reap_phase_seq = -1

        # Telemetry
        self.hits = 0
        self.misses = 0
        self.stores = 0
        self.evictions = 0
        self.slab_allocations = 0
        self.slab_releases = 0
        self.hot_evacuations = 0
        self.last_drain_us = 0
        self.closed_reaped = 0
        self.compaction_moves = 0
        self.reaped_slabs_released = 0
        self.spill_hits = 0

        # Optional BudgetSHM peer channel + fast watcher/reaper thread.
        # In standalone serving mode (e.g., `copackd` + ElasticRAMSlabTierManager
        # without sandboxes/BudgetSHM), start the background thread whenever
        # `proactive_reap_closed` is enabled with a phase source so CLOSED agent
        # KV slabs are still reaped and munmap()'d automatically.
        self._budget_shm: BudgetSHM | None = None
        self._last_acked_seq = 0
        self._stop_watcher = threading.Event()
        self._watcher_thread: threading.Thread | None = None
        if budget_shm_path is not None:
            self.attach_budget_shm(budget_shm_path)
        elif self.proactive_reap_closed and (phase_shm_path is not None or phase_map_path is not None):
            self._start_watcher_thread()

    def _start_watcher_thread(self) -> None:
        if self._watcher_thread is None:
            self._stop_watcher.clear()
            self._watcher_thread = threading.Thread(
                target=self._budget_watcher_loop,
                name="copack-elastic-slab-watcher",
                daemon=True,
            )
            self._watcher_thread.start()

    def _align_down_budget(self, raw_bytes: int) -> int:
        clamped = max(0, min(int(raw_bytes), self.max_budget_bytes))
        return (clamped // self.slab_size_bytes) * self.slab_size_bytes

    def attach_budget_shm(self, path: str | Path, start_watcher: bool = True) -> None:
        """Attach to an existing (or new) BudgetSHM channel and optionally start watcher."""
        with self._lock:
            if self._budget_shm is not None:
                self._budget_shm.release_kv_owner()
                self._budget_shm.close()
            existed = Path(path).exists()
            shm = BudgetSHM(path, create=not existed)
            try:
                if not existed:
                    shm.reset(
                        total_budget_bytes=self.max_budget_bytes,
                        initial_kv_elastic_bytes=self._budget_bytes,
                        slab_size_bytes=self.slab_size_bytes,
                    )
                # Enforce single-rank (TP=1) ownership of Line 1
                shm.claim_kv_owner()
            except Exception:
                shm.close()
                raise
            self._budget_shm = shm
            req = self._budget_shm.read_request()
            if req.magic_ok and req.active:
                self.set_budget_bytes(req.target_kv_bytes)
                self._last_acked_seq = req.req_seq
            self._publish_shm_ack_locked()

        if start_watcher:
            self._start_watcher_thread()

    def _publish_shm_ack_locked(self) -> None:
        if self._budget_shm is None:
            return
        self._budget_shm.publish_ack(
            ack_seq=self._last_acked_seq,
            acked_kv_bytes=self._allowed_slabs * self.slab_size_bytes,
            used_kv_bytes=self._used_bytes,
            active_slabs=len(self._slabs),
            slab_size_bytes=self.slab_size_bytes,
            tier2_hits=self.hits,
            tier2_misses=self.misses,
            tier2_evictions=self.evictions,
            last_drain_us=self.last_drain_us,
        )

    def poll_budget_shm(self) -> bool:
        """Apply any pending target update from BudgetSHM and publish fresh ack/telemetry."""
        shm = self._budget_shm
        if shm is None:
            return False
        req = shm.read_request()
        if not req.magic_ok or not req.active:
            return False
        changed = False
        if req.req_seq != self._last_acked_seq:
            self.set_budget_bytes(req.target_kv_bytes, urgent=req.drain_urgent)
            with self._lock:
                self._last_acked_seq = req.req_seq
                self._publish_shm_ack_locked()
            changed = True
        else:
            with self._lock:
                self._publish_shm_ack_locked()
        return changed

    def _budget_watcher_loop(self) -> None:
        while not self._stop_watcher.is_set():
            try:
                self.poll_budget_shm()
                if self.proactive_reap_closed:
                    now = time.monotonic()
                    if (now - self._last_reap_ts) >= self.reap_interval_s:
                        self._last_reap_ts = now
                        shm_reader = getattr(self.policy, "_shm_reader", None)
                        if shm_reader is not None:
                            cur_seq = shm_reader.current_seq()
                            if cur_seq != self._last_reap_phase_seq:
                                self._last_reap_phase_seq = cur_seq
                                self.reap_closed_agents(compact=True)
                        else:
                            self.reap_closed_agents(compact=True)
            except Exception as exc:
                log.debug("BudgetSHM watcher iteration error: %s", exc)
            self._stop_watcher.wait(self.watcher_poll_s)

    # --- Properties & introspection ---

    @property
    def budget_bytes(self) -> int:
        with self._lock:
            return self._allowed_slabs * self.slab_size_bytes

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return len(self._slabs) * self.slab_size_bytes

    @property
    def active_slab_count(self) -> int:
        with self._lock:
            return len(self._slabs)

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            loc = self._index.get(key)  # type: ignore[arg-type]
            if loc is not None:
                slab = self._slabs.get(loc.slab_id)
                if slab is not None and not slab.draining and not slab.closed:
                    return True
        if self._spill_store is not None:
            return self._spill_store.contains(key)  # type: ignore[arg-type]
        return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {
                "slab_size_bytes": self.slab_size_bytes,
                "slot_size_bytes": self.slot_size_bytes or 0,
                "budget_bytes": self._allowed_slabs * self.slab_size_bytes,
                "allocated_bytes": len(self._slabs) * self.slab_size_bytes,
                "used_bytes": self._used_bytes,
                "active_slabs": len(self._slabs),
                "allowed_slabs": self._allowed_slabs,
                "num_chunks": len(self._index),
                "hits": self.hits,
                "misses": self.misses,
                "stores": self.stores,
                "evictions": self.evictions,
                "slab_allocations": self.slab_allocations,
                "slab_releases": self.slab_releases,
                "hot_evacuations": self.hot_evacuations,
                "last_drain_us": self.last_drain_us,
                "closed_reaped": self.closed_reaped,
                "compaction_moves": self.compaction_moves,
                "reaped_slabs_released": self.reaped_slabs_released,
                "spill_hits": self.spill_hits,
                "policy_stats": dict(self.policy.stats),
            }
        if self._spill_store is not None:
            out["spill_stats"] = self._spill_store.stats()
        return out

    # --- Core KV data path ---

    def contains(self, key: Hashable, agent_id: str | None = None) -> bool:
        with self._lock:
            loc = self._index.get(key)
            if loc is not None:
                slab = self._slabs.get(loc.slab_id)
                if slab is not None and not slab.draining and not slab.closed:
                    if agent_id:
                        self.policy.tag_chunk(key, agent_id)
                    return True
        if self._spill_store is not None and self._spill_store.contains(key):
            if agent_id:
                self._spill_store.tag_owner(key, agent_id)
                with self._lock:
                    self.policy.tag_chunk(key, agent_id)
            return True
        return False

    def put(
        self,
        key: Hashable,
        data: bytes | bytearray | memoryview,
        agent_id: str | None = None,
    ) -> bool:
        """Store a KV chunk into an elastic mmap slab. Returns False if pool budget is 0."""
        data_len = len(data)
        if data_len <= 0:
            raise ValueError("Cannot store empty KV chunk")

        # Phase 1: Deduplicate concurrent puts for the same key and pin destination slot.
        with self._cond:
            while key in self._inflight_puts and not self._closed:
                self._cond.wait(timeout=0.005)
            if self._closed or self._allowed_slabs <= 0:
                return False

            if self.slot_size_bytes is None:
                if data_len > self.slab_size_bytes:
                    raise ValueError(
                        f"Chunk size {data_len} exceeds slab_size_bytes {self.slab_size_bytes}"
                    )
                self.slot_size_bytes = data_len
            elif data_len > self.slot_size_bytes:
                raise ValueError(
                    f"Chunk size {data_len} exceeds configured slot_size_bytes {self.slot_size_bytes}"
                )

            existing = self._index.get(key)
            if existing is not None:
                eslab = self._slabs.get(existing.slab_id)
                if eslab is not None and not eslab.draining and not eslab.closed:
                    self.policy.touch(key, agent_id=agent_id)
                    return True
                self._remove_key_locked(key)

            target_slab, slot_idx = self._acquire_write_slot_locked(key)
            if target_slab is None or slot_idx < 0:
                return False
            target_slab.pin_slot(slot_idx)
            self._inflight_puts.add(key)

        # Phase 2: Perform raw memory copy outside pool lock (slot + slab pinned!)
        try:
            written = target_slab.write_slot(slot_idx, data)
        except Exception:
            with self._cond:
                self._inflight_puts.discard(key)
                target_slab.free_slot(slot_idx)
                target_slab.unpin_slot(slot_idx)
                self._cond.notify_all()
            raise

        # Phase 3: Commit index & policy visibility under lock
        with self._cond:
            self._inflight_puts.discard(key)
            if target_slab.draining or target_slab.closed or self._closed:
                target_slab.free_slot(slot_idx)
                target_slab.unpin_slot(slot_idx)
                self._cond.notify_all()
                return False

            # Belt-and-suspenders: if key somehow appeared concurrently, release previous slot cleanly
            prev_loc = self._index.get(key)
            if prev_loc is not None:
                prev_slab = self._slabs.get(prev_loc.slab_id)
                if prev_slab is not None and not prev_slab.closed:
                    prev_slab.free_slot(prev_loc.slot_idx)
                self._used_bytes = max(0, self._used_bytes - prev_loc.data_len)

            self._index[key] = _ChunkLoc(target_slab.slab_id, slot_idx, written)
            self._used_bytes += written
            self.policy.put(key, agent_id=agent_id)
            self.stores += 1
            target_slab.unpin_slot(slot_idx)
            self._cond.notify_all()

        if self._spill_store is not None:
            # Keep DRAM and spill store strictly exclusive (no duplicate copy on disk)
            self._spill_store.delete_key(key)
        return True

    def get_into(
        self,
        key: Hashable,
        dest: bytearray | memoryview,
        agent_id: str | None = None,
    ) -> int:
        """Zero-allocation read of `key` directly into `dest`. Returns bytes copied, or 0 on miss."""
        slab: _MemorySlab | None = None
        slot_idx = -1
        data_len = 0
        with self._lock:
            loc = self._index.get(key)
            if loc is not None:
                cand = self._slabs.get(loc.slab_id)
                if cand is not None and not cand.draining and not cand.closed:
                    slab = cand
                    slot_idx = loc.slot_idx
                    data_len = loc.data_len
                    slab.pin_slot(slot_idx)
                    self.policy.touch(key, agent_id=agent_id)
                    self.hits += 1

        if slab is not None:
            try:
                return slab.read_slot_into(slot_idx, data_len, dest)
            finally:
                with self._cond:
                    if slab.unpin_slot(slot_idx):
                        self._cond.notify_all()

        # Fallback: exclusive write-on-evict NVMe spill store
        if self._spill_store is not None:
            n, prev_owners = self._spill_store.read_into_with_owners(key, dest)
            if n > 0:
                with self._lock:
                    self.hits += 1
                    self.spill_hits += 1
                if self.promote_on_spill_hit and self._allowed_slabs > 0:
                    try:
                        promoted = self.put(key, bytes(memoryview(dest)[:n]), agent_id=agent_id)
                        if promoted and prev_owners:
                            with self._lock:
                                for ow in prev_owners:
                                    self.policy.tag_chunk(key, ow)
                    except Exception:
                        pass
                return n

        with self._lock:
            self.misses += 1
        return 0

    def get(self, key: Hashable, agent_id: str | None = None) -> bytes | None:
        """Read `key` as bytes (convenience wrapper; prefer `get_into` on hot paths)."""
        slab: _MemorySlab | None = None
        slot_idx = -1
        data_len = 0
        with self._lock:
            loc = self._index.get(key)
            if loc is not None:
                cand = self._slabs.get(loc.slab_id)
                if cand is not None and not cand.draining and not cand.closed:
                    slab = cand
                    slot_idx = loc.slot_idx
                    data_len = loc.data_len
                    slab.pin_slot(slot_idx)
                    self.policy.touch(key, agent_id=agent_id)
                    self.hits += 1

        if slab is not None:
            try:
                return slab.read_slot_bytes(slot_idx, data_len)
            finally:
                with self._cond:
                    if slab.unpin_slot(slot_idx):
                        self._cond.notify_all()

        if self._spill_store is not None:
            raw, prev_owners = self._spill_store.read_bytes_with_owners(key)
            if raw is not None:
                with self._lock:
                    self.hits += 1
                    self.spill_hits += 1
                if self.promote_on_spill_hit and self._allowed_slabs > 0:
                    try:
                        promoted = self.put(key, raw, agent_id=agent_id)
                        if promoted and prev_owners:
                            with self._lock:
                                for ow in prev_owners:
                                    self.policy.tag_chunk(key, ow)
                    except Exception:
                        pass
                return raw

        with self._lock:
            self.misses += 1
        return None

    def remove(self, key: Hashable) -> bool:
        removed_spill = self._spill_store.delete_key(key) if self._spill_store is not None else False
        with self._lock:
            return self._remove_key_locked(key) or removed_spill

    def _remove_key_locked(self, key: Hashable) -> bool:
        loc = self._index.pop(key, None)
        if loc is None:
            return False
        self._used_bytes = max(0, self._used_bytes - loc.data_len)
        slab = self._slabs.get(loc.slab_id)
        if slab is not None and not slab.closed:
            slab.free_slot(loc.slot_idx)
        self.policy.remove(key)
        return True

    def _acquire_write_slot_locked(self, key: Hashable) -> tuple[_MemorySlab | None, int]:
        # 1. Reuse any unpinned free slot on an existing active (non-draining, non-compacting) slab
        for slab in self._slabs.values():
            if slab.has_free_slot():
                return slab, slab.alloc_slot(key)

        # 2. Lazily mmap a new OS slab if below allowed ceiling
        active_non_draining = sum(1 for s in self._slabs.values() if not s.draining and not s.closed)
        if len(self._slabs) < self._allowed_slabs and active_non_draining < self._allowed_slabs:
            assert self.slot_size_bytes is not None
            sid = self._next_slab_id
            self._next_slab_id += 1
            slab = _MemorySlab(sid, self.slab_size_bytes, self.slot_size_bytes)
            self._slabs[sid] = slab
            self.slab_allocations += 1
            return slab, slab.alloc_slot(key)

        # 3. Pool full: evict one UNPINNED chunk via phase-aware auto_belady policy
        evictable_keys = [
            k
            for k in self.policy._lru.keys()
            if (loc := self._index.get(k)) is not None
            and (s := self._slabs.get(loc.slab_id)) is not None
            and not s.draining
            and not s.compacting
            and not s.closed
            and not s.is_slot_pinned(loc.slot_idx)
        ]
        if not evictable_keys:
            return None, -1

        victims = self.policy.select_victims_with_meta(count=1, candidates=evictable_keys)
        if not victims:
            return None, -1
        vkey, vphase, vowners = victims[0]
        vloc = self._index.pop(vkey, None)
        if vloc is None:
            return None, -1
        vslab = self._slabs.get(vloc.slab_id)
        if vslab is None or vslab.draining or vslab.compacting or vslab.closed:
            return None, -1
        if vslab.is_slot_pinned(vloc.slot_idx):
            # Defensive guard: never overwrite a pinned slot
            vslab.free_slot(vloc.slot_idx)
            self._used_bytes = max(0, self._used_bytes - vloc.data_len)
            self.evictions += 1
            return None, -1

        # Exclusive write-on-evict: only spill LIVE (non-CLOSED) victims to NVMe!
        if self._spill_store is not None and vphase != PHASE_CLOSED:
            vbytes = vslab.read_slot_bytes(vloc.slot_idx, vloc.data_len)
            self._spill_store.spill_async(vkey, vbytes, owners=vowners)

        self._used_bytes = max(0, self._used_bytes - vloc.data_len)
        self.evictions += 1
        vslab.free_slot(vloc.slot_idx)
        return vslab, vslab.alloc_slot(key)

    # --- Proactive CLOSED-agent reaping & lock-free online best-fit slab compaction ---

    def _compact_one_sparse_slab(self) -> tuple[int, _MemorySlab | None]:
        """Compact a single sparse slab performing all slot memcpy() calls OUTSIDE `self._cond`.

        Uses `src.compacting = True` (blocking only new writes on `src` while keeping
        concurrent reads hit-safe) + dual-slot pinning so global I/O and BudgetSHM
        shrink handshakes never stall during compaction.
        """
        src: _MemorySlab | None = None
        plan: list[tuple[Hashable, int, _MemorySlab, int, int]] = []

        with self._cond:
            if self._closed or len(self._slabs) < 2:
                return 0, None
            healthy = [
                s
                for s in self._slabs.values()
                if not s.draining and not s.compacting and not s.closed and s.used_slots > 0
            ]
            if len(healthy) < 2:
                return 0, None
            healthy.sort(key=lambda s: s.used_slots)
            cand = healthy[0]
            thresh = max(1, int(cand.num_slots * self.compact_threshold_frac))
            if cand.used_slots <= 0 or cand.used_slots > thresh:
                return 0, None

            dsts = [
                s
                for s in self._slabs.values()
                if s.slab_id != cand.slab_id and s.has_free_slot()
            ]
            if sum(len(d.free_slots) for d in dsts) < cand.used_slots:
                return 0, None

            dsts.sort(key=lambda s: s.used_slots, reverse=True)
            cand.compacting = True
            src = cand

            dst_idx = 0
            for src_slot, k in list(src.slot_to_key.items()):
                loc = self._index.get(k)
                if loc is None or loc.slab_id != src.slab_id or loc.slot_idx != src_slot:
                    src.free_slot(src_slot)
                    continue
                while dst_idx < len(dsts) and not dsts[dst_idx].has_free_slot():
                    dst_idx += 1
                if dst_idx >= len(dsts):
                    break
                dst = dsts[dst_idx]
                dst_slot = dst.alloc_slot(k)
                src.pin_slot(src_slot)
                dst.pin_slot(dst_slot)
                plan.append((k, src_slot, dst, dst_slot, loc.data_len))

        # Copy all payloads lock-free outside self._cond!
        copy_ok: list[bool] = []
        for _k, src_slot, dst, dst_slot, data_len in plan:
            try:
                assert src is not None
                src.copy_slot_to(src_slot, data_len, dst, dst_slot)
                copy_ok.append(True)
            except Exception:
                copy_ok.append(False)

        moved = 0
        released_slab: _MemorySlab | None = None
        with self._cond:
            assert src is not None
            for (k, src_slot, dst, dst_slot, data_len), ok in zip(plan, copy_ok):
                src.unpin_slot(src_slot)
                loc = self._index.get(k)
                still_on_src = (
                    loc is not None
                    and loc.slab_id == src.slab_id
                    and loc.slot_idx == src_slot
                )
                if ok and still_on_src and not dst.draining and not dst.closed and not self._closed:
                    self._index[k] = _ChunkLoc(dst.slab_id, dst_slot, data_len)
                    src.free_slot(src_slot)
                    moved += 1
                else:
                    dst.free_slot(dst_slot)
                dst.unpin_slot(dst_slot)

            if src.used_slots == 0 and not src.draining and not src.closed:
                src.draining = True
                while src.in_flight > 0:
                    self._cond.wait(timeout=0.005)
                self._slabs.pop(src.slab_id, None)
                released_slab = src
            src.compacting = False
            self._cond.notify_all()

        return moved, released_slab

    def reap_closed_agents(self, compact: bool = True) -> dict[str, int]:
        """Proactively purge PHASE_CLOSED chunks, compact sparse slabs lock-free, and munmap empty slabs."""
        reaped_chunks = 0
        compacted_chunks = 0
        slabs_to_release: list[_MemorySlab] = []
        closed_agent_ids: set[str] = set()

        with self._cond:
            if self._closed:
                return {
                    "reaped_chunks": 0,
                    "compacted_chunks": 0,
                    "slabs_released": 0,
                    "spill_deleted": 0,
                }
            self.policy.maybe_reload_phases(force=True)
            now = time.monotonic()

            closed_agent_ids = {
                aid
                for aid, ent in self.policy._agent_phases.items()
                if ent.phase == PHASE_CLOSED
            }

            # O(k_closed) candidate lookup when PhaseAwareCachePolicy provides agent index,
            # falling back cleanly if policy was mutated directly.
            candidate_keys: Iterable[Hashable]
            keys_fn = getattr(self.policy, "keys_for_agents", None)
            if callable(keys_fn) and closed_agent_ids:
                candidate_keys = list(keys_fn(closed_agent_ids))
            elif closed_agent_ids:
                candidate_keys = list(self._index.keys())
            else:
                candidate_keys = ()

            for k in candidate_keys:
                loc = self._index.get(k)
                if loc is None:
                    continue
                _, _, phase = self.policy._classify_key(k, now)
                if phase != PHASE_CLOSED:
                    continue
                slab = self._slabs.get(loc.slab_id)
                if slab is None or slab.draining or slab.closed:
                    continue
                # Safe even when another slot on the same slab is being read: free_slot defers
                # recycling if this specific slot_idx is pinned.
                self._remove_key_locked(k)
                reaped_chunks += 1

            # Immediately collect any completely empty idle slabs for OS munmap()
            for sid in [
                s.slab_id
                for s in self._slabs.values()
                if not s.draining
                and not s.compacting
                and not s.closed
                and s.used_slots == 0
                and s.in_flight == 0
                and not s.deferred_free_slots
            ]:
                s = self._slabs.pop(sid)
                s.draining = True
                slabs_to_release.append(s)

            self.closed_reaped += reaped_chunks

        # Lock-free best-fit sparse-slab compaction (one slab at a time, memcpy outside lock!)
        if compact and self.compact_threshold_frac > 0.0 and self.max_compact_slabs_per_pass > 0:
            for _ in range(self.max_compact_slabs_per_pass):
                moved, released = self._compact_one_sparse_slab()
                compacted_chunks += moved
                if released is not None:
                    slabs_to_release.append(released)
                else:
                    break

        if compacted_chunks > 0:
            with self._lock:
                self.compaction_moves += compacted_chunks

        # Unmap freed slabs outside lock so survivor reads never stall
        for slab in slabs_to_release:
            slab.release()

        spill_deleted = 0
        if self._spill_store is not None and closed_agent_ids:
            spill_deleted = self._spill_store.delete_closed_agents(closed_agent_ids)

        if slabs_to_release or reaped_chunks > 0:
            with self._lock:
                self.slab_releases += len(slabs_to_release)
                self.reaped_slabs_released += len(slabs_to_release)
                self._publish_shm_ack_locked()

        return {
            "reaped_chunks": reaped_chunks,
            "compacted_chunks": compacted_chunks,
            "slabs_released": len(slabs_to_release),
            "spill_deleted": spill_deleted,
        }

    # --- Elastic grow / shrink & phase-aware slab draining ---

    def set_budget_bytes(self, new_budget_bytes: int, urgent: bool = False) -> int:
        """Dynamically grow or shrink elastic slab ceiling. Returns new budget in bytes."""
        t0 = time.monotonic()
        aligned = self._align_down_budget(new_budget_bytes)
        target_slabs = aligned // self.slab_size_bytes

        slabs_to_release: list[_MemorySlab] = []
        with self._cond:
            self._budget_bytes = aligned
            self._allowed_slabs = target_slabs

            self.policy.maybe_reload_phases(force=True)
            now = time.monotonic()

            while len(self._slabs) > self._allowed_slabs:
                victim = self._select_victim_slab_locked(now)
                if victim is None:
                    # A slab may be mid-compaction; wait briefly for it to complete
                    if any(s.compacting for s in self._slabs.values()):
                        self._cond.wait(timeout=0.005)
                        continue
                    break
                victim.draining = True

                self._drain_victim_slab_chunks_locked(victim, now, urgent=urgent)

                while victim.in_flight > 0:
                    self._cond.wait(timeout=0.005)

                self._slabs.pop(victim.slab_id, None)
                slabs_to_release.append(victim)

        # Call madvise + munmap outside pool lock so concurrent reads on survivor slabs don't stall
        for slab in slabs_to_release:
            slab.release()

        if slabs_to_release:
            elapsed_us = int((time.monotonic() - t0) * 1_000_000)
            with self._lock:
                self.slab_releases += len(slabs_to_release)
                self.last_drain_us = elapsed_us

        return aligned

    def _slab_retention_cost_locked(self, slab: _MemorySlab, now: float) -> tuple[int, float, int]:
        """Compute compaction-aware net eviction cost for a slab (lower = drain & munmap FIRST)."""
        if slab.used_slots == 0:
            return (0, 0.0, slab.in_flight)

        other_free_slots = sum(
            len(s.free_slots)
            for s in self._slabs.values()
            if s.slab_id != slab.slab_id and not s.draining and not s.compacting and not s.closed
        )

        hot_weights: list[float] = []
        cold_weight = 0.0
        live_non_closed = 0
        for key in slab.slot_to_key.values():
            bucket, neg_eta, phase = self.policy._classify_key(key, now)
            if phase == PHASE_CLOSED:
                continue
            live_non_closed += 1
            w = _chunk_retention_weight(bucket, neg_eta, phase)

            is_evacuable = (
                self.evacuate_hot_chunks
                and phase != PHASE_IDLE
                and (bucket >= self.evacuate_min_bucket or phase == PHASE_SHARED)
            )
            if is_evacuable:
                hot_weights.append(w)
            else:
                cold_weight += w

        if live_non_closed == 0:
            return (0, 0.0, slab.in_flight)

        hot_weights.sort(reverse=True)
        n_evac = min(len(hot_weights), other_free_slots)
        lost_hot_weight = sum(hot_weights[n_evac:])
        net_cost = cold_weight + lost_hot_weight + (0.05 * n_evac)
        return (1, net_cost, slab.in_flight)

    def _select_victim_slab_locked(self, now: float) -> _MemorySlab | None:
        cands = [s for s in self._slabs.values() if not s.draining and not s.compacting and not s.closed]
        if not cands:
            return None
        cands.sort(key=lambda s: self._slab_retention_cost_locked(s, now))
        return cands[0]

    def _find_survivor_free_slot_locked(self, exclude_slab_id: int) -> _MemorySlab | None:
        for s in self._slabs.values():
            if s.slab_id != exclude_slab_id and s.has_free_slot():
                return s
        return None

    def _drain_victim_slab_chunks_locked(
        self,
        victim: _MemorySlab,
        now: float,
        urgent: bool = False,
    ) -> None:
        """Evacuate highest-value hot chunks to survivor slabs first, then drop remaining chunks."""
        classified: list[tuple[int, float, int, Hashable, str]] = []
        for slot_idx, key in list(victim.slot_to_key.items()):
            bucket, neg_eta, phase = self.policy._classify_key(key, now)
            classified.append((bucket, neg_eta, slot_idx, key, phase))
        # Highest bucket (SHARED=100, HIGH=22..25, NORMAL=5, 4, ...) gets survivor slots first
        classified.sort(key=lambda item: (item[0], item[1]), reverse=True)

        for bucket, _neg_eta, slot_idx, key, phase in classified:
            loc = self._index.get(key)
            # C2 fix: verify exact (slab_id, slot_idx) identity so we NEVER evict a newer live entry!
            if loc is None or loc.slab_id != victim.slab_id or loc.slot_idx != slot_idx:
                victim.free_slot(slot_idx)
                continue

            is_hot = (
                self.evacuate_hot_chunks
                and not urgent
                and phase not in (PHASE_CLOSED, PHASE_IDLE)
                and (bucket >= self.evacuate_min_bucket or phase == PHASE_SHARED)
            )
            if is_hot:
                survivor = self._find_survivor_free_slot_locked(victim.slab_id)
                if survivor is not None:
                    dst_slot = survivor.alloc_slot(key)
                    victim.copy_slot_to(slot_idx, loc.data_len, survivor, dst_slot)
                    self._index[key] = _ChunkLoc(survivor.slab_id, dst_slot, loc.data_len)
                    victim.free_slot(slot_idx)
                    self.hot_evacuations += 1
                    continue

            # Drop chunk: spill to exclusive NVMe store ONLY if live (non-CLOSED).
            # Under urgent shrink, shed excess spill if pending RAM cap is full (prevents 2x heap OOM!).
            if self._spill_store is not None and phase != PHASE_CLOSED:
                owners = set(self.policy._owners.get(key, ()))
                raw_bytes = victim.read_slot_bytes(slot_idx, loc.data_len)
                self._spill_store.spill_async(
                    key,
                    raw_bytes,
                    owners=owners,
                    drop_if_pending_full=urgent,
                )

            self._index.pop(key, None)
            self._used_bytes = max(0, self._used_bytes - loc.data_len)
            victim.free_slot(slot_idx)
            self.policy.remove(key)
            self.evictions += 1

    def close(self) -> None:
        self._stop_watcher.set()
        if self._watcher_thread is not None:
            self._watcher_thread.join(timeout=2.0)
            self._watcher_thread = None

        with self._cond:
            self._closed = True
            self._allowed_slabs = 0
            self._budget_bytes = 0
            self._cond.notify_all()
            slabs = list(self._slabs.values())
            for s in slabs:
                s.draining = True
            while any(s.in_flight > 0 for s in slabs):
                self._cond.wait(timeout=0.005)
            self._slabs.clear()
            self._index.clear()
            self._inflight_puts.clear()
            self._used_bytes = 0
            if self._budget_shm is not None:
                try:
                    self._publish_shm_ack_locked()
                except Exception:
                    pass

        for s in slabs:
            s.release()

        if self._spill_store is not None:
            self._spill_store.close()
            self._spill_store = None

        if self._budget_shm is not None:
            try:
                self._budget_shm.release_kv_owner()
            except Exception:
                pass
            self._budget_shm.close()
            self._budget_shm = None

    def __enter__(self) -> "ElasticSlabPool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
