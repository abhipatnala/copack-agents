"""64-byte shared-memory NVMe I/O priority gate shared with C helpers."""

from __future__ import annotations

import contextlib
import mmap
import os
import struct
import threading
import time
from pathlib import Path
from typing import Iterator

COLOC_IO_GATE_MAGIC = 0x434F4C4F43494F32  # "COLOCIO2"
COLOC_IO_GATE_SIZE = 64

# Matches csrc/io_gate_shm.h:
#   uint64 magic (0)
#   int32  active_kv_reads (8)
#   int32  version (12)
#   uint64 total_kv_reads (16)
#   uint64 total_yields (24)
#   uint64 last_kv_ns (32)
#   24B reserved (40..63)
_HEADER_FMT = "<QiiQQQ"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
assert _HEADER_SIZE == 40


class NVMeIOGate:
    """Advisory 64-byte shared-memory gate prioritizing urgent LLM KV reads.

    Note: The C helpers (`uffd_daemon`, `merge_diff`) inspect `active_kv_reads`
    via C11 atomics, while Python callers synchronize updates in-process with a
    `threading.Lock`. Call `reset()` on coordinator startup to clear any stale
    counter left behind by a crashed prior process.
    """

    def __init__(self, path: str | Path, create: bool = True, mode: int = 0o600) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._fd = -1
        self._mm: mmap.mmap | None = None

        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        if create:
            flags |= os.O_CREAT
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(self.path), flags, mode)
        if create:
            try:
                os.chmod(self.path, mode)
            except OSError:
                pass
        st = os.fstat(self._fd)
        if st.st_size < COLOC_IO_GATE_SIZE:
            os.ftruncate(self._fd, COLOC_IO_GATE_SIZE)
        self._mm = mmap.mmap(self._fd, COLOC_IO_GATE_SIZE, access=mmap.ACCESS_WRITE)

        magic = struct.unpack_from("<Q", self._mm, 0)[0]
        if magic != COLOC_IO_GATE_MAGIC:
            self.reset()

    def reset(self) -> None:
        assert self._mm is not None
        with self._lock:
            self._mm[0:COLOC_IO_GATE_SIZE] = b"\x00" * COLOC_IO_GATE_SIZE
            struct.pack_into(_HEADER_FMT, self._mm, 0, COLOC_IO_GATE_MAGIC, 0, 2, 0, 0, 0)

    def enter_kv_read(self) -> int:
        assert self._mm is not None
        with self._lock:
            active = struct.unpack_from("<i", self._mm, 8)[0] + 1
            total = struct.unpack_from("<Q", self._mm, 16)[0] + 1
            struct.pack_into("<i", self._mm, 8, active)
            struct.pack_into("<Q", self._mm, 16, total)
            struct.pack_into("<Q", self._mm, 32, time.monotonic_ns())
            return active

    def exit_kv_read(self) -> int:
        assert self._mm is not None
        with self._lock:
            active = max(0, struct.unpack_from("<i", self._mm, 8)[0] - 1)
            struct.pack_into("<i", self._mm, 8, active)
            return active

    @contextlib.contextmanager
    def kv_read(self) -> Iterator[None]:
        self.enter_kv_read()
        try:
            yield
        finally:
            self.exit_kv_read()

    def active_reads(self) -> int:
        assert self._mm is not None
        return int(struct.unpack_from("<i", self._mm, 8)[0])

    def yield_if_kv_busy(
        self,
        max_wait_ms: float = 25.0,
        poll_s: float = 0.001,
        stale_timeout_s: float = 120.0,
    ) -> bool:
        """Yield background sandbox NVMe I/O while urgent LLM KV reads are active.

        If `active_kv_reads > 0` but `last_kv_ns` is older than `stale_timeout_s`,
        treat the counter as stale (e.g., from a crashed holder) and avoid wedging.
        """
        assert self._mm is not None
        if self.active_reads() <= 0:
            return False
        if stale_timeout_s > 0:
            last_ns = struct.unpack_from("<Q", self._mm, 32)[0]
            if last_ns > 0 and (time.monotonic_ns() - last_ns) > int(stale_timeout_s * 1e9):
                return False
        deadline = time.monotonic() + (max_wait_ms / 1000.0)
        with self._lock:
            y = struct.unpack_from("<Q", self._mm, 24)[0] + 1
            struct.pack_into("<Q", self._mm, 24, y)
        while self.active_reads() > 0 and time.monotonic() < deadline:
            time.sleep(poll_s)
        return True

    def stats(self) -> dict[str, int]:
        assert self._mm is not None
        magic, active, version, total_reads, total_yields, last_ns = struct.unpack_from(
            _HEADER_FMT, self._mm, 0
        )
        return {
            "magic_ok": int(magic == COLOC_IO_GATE_MAGIC),
            "version": version,
            "active_kv_reads": active,
            "total_kv_reads": total_reads,
            "total_yields": total_yields,
            "last_kv_ns": last_ns,
        }

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "NVMeIOGate":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
