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

    Stale holders: `enter_kv_read()` stamps `last_kv_ns` (CLOCK_MONOTONIC). A
    counter above zero whose stamp is older than the stale timeout (120 s by
    default) is ignored by `yield_if_kv_busy()` here and, with the same rule,
    by the C helpers (`--gate-stale-ms`). A stamp of 0 means "unknown" and is
    never treated as stale.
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


# --- The read side: the gate's numbers for a result row. It never writes the gate. ---


class GateReader:
    """A read-only view of a gate file. It makes no file and resets nothing."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            if os.fstat(self._fd).st_size < COLOC_IO_GATE_SIZE:
                raise ValueError(f"{self.path} is smaller than a gate ({COLOC_IO_GATE_SIZE} bytes)")
            self._mm: mmap.mmap | None = mmap.mmap(self._fd, COLOC_IO_GATE_SIZE, access=mmap.ACCESS_READ)
        except Exception:
            os.close(self._fd)
            raise

    def stats(self) -> dict[str, int]:
        assert self._mm is not None
        magic, active, version, total_reads, total_yields, last_ns = struct.unpack_from(_HEADER_FMT, self._mm, 0)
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
            os.close(self._fd)


class GateShareSampler:
    """The share of time the gate is closed, from samples of the gate's header.

    What the share is, in a run of the harnesses: the share of time in which
    at least one LLM request waited for its first token. The LLM client is the
    gate's only writer there: it enters when it sends a request and exits at
    the first token. It is not the share of time in which sandbox I/O stood
    still: a merge waits a short, bounded time and then goes on.

    The gate is closed while `active_kv_reads` is above 0 and the counter is
    not stale (the rule of `yield_if_kv_busy`). The state seen at one sample
    counts for the time until the next sample, so an uneven sample period
    does not move the share. A closed time shorter than the period can be
    missed or counted as one period. The longest closed time is a number of
    the gate, not the pause of one merge.
    """

    def __init__(self, read_stats, clock_ns=time.monotonic_ns, stale_timeout_s: float = 120.0) -> None:
        self._read = read_stats
        self._clock = clock_ns
        self._stale_ns = int(stale_timeout_s * 1e9)
        self._last_ns: int | None = None
        self._closed = False
        self._run_ns = 0
        self.samples = 0
        self.observed_ns = 0
        self.closed_ns = 0
        self.longest_closed_ns = 0
        self.last_stats: dict[str, int] = {}

    def sample(self) -> bool:
        """Take one sample. Returns whether the gate is closed now."""
        now = self._clock()
        st = self._read()
        if self._last_ns is not None:
            dt = max(0, now - self._last_ns)
            self.observed_ns += dt
            if self._closed:
                self.closed_ns += dt
                self._run_ns += dt
                self.longest_closed_ns = max(self.longest_closed_ns, self._run_ns)
        stale = self._stale_ns > 0 and st["last_kv_ns"] > 0 and now - st["last_kv_ns"] > self._stale_ns
        self._closed = bool(st["magic_ok"]) and st["active_kv_reads"] > 0 and not stale
        if not self._closed:
            self._run_ns = 0
        self._last_ns = now
        self.samples += 1
        self.last_stats = st
        return self._closed

    def numbers(self) -> dict[str, object]:
        """The columns of a row. The share is "" when no time was observed: no number is not 0%."""
        share: object = ""
        if self.observed_ns > 0:
            share = round(100.0 * self.closed_ns / self.observed_ns, 3)
        return {
            "gate_closed_share_pct": share,
            "gate_samples": self.samples,
            "gate_observed_s": round(self.observed_ns / 1e9, 3),
            "gate_longest_closed_ms": round(self.longest_closed_ns / 1e6, 3),
            "gate_kv_reads": self.last_stats.get("total_kv_reads", ""),
            "gate_yields": self.last_stats.get("total_yields", ""),
        }


def sample_gate_file(path: str | Path, stop, period_s: float = 0.001, wait_s: float = 600.0) -> dict[str, object]:
    """Sample the gate file at `path` until `stop()` is true. Returns the numbers.

    The harness makes the gate file at the start of its step, so the reader
    waits up to `wait_s` for it. Without a gate file the numbers hold 0
    samples and an empty share.
    """
    reader: GateReader | None = None
    deadline = time.monotonic() + wait_s
    while reader is None and not stop() and time.monotonic() < deadline:
        try:
            reader = GateReader(path)
        except (OSError, ValueError):
            time.sleep(0.05)
    if reader is None:
        return GateShareSampler(dict).numbers()
    sampler = GateShareSampler(reader.stats)
    try:
        while True:
            sampler.sample()
            if stop():
                break
            time.sleep(period_s)
    finally:
        reader.close()
    return sampler.numbers()


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import signal

    ap = argparse.ArgumentParser(description="Sample a gate file read-only and write the share of time it is closed.")
    ap.add_argument("command", choices=("sample",))
    ap.add_argument("--path", required=True, help="the gate file; it is opened read-only and never made")
    ap.add_argument("--out", required=True, help="a JSON file for the numbers")
    ap.add_argument("--stop-file", required=True, help="the sampling ends when this file exists")
    ap.add_argument("--period-ms", type=float, default=1.0)
    ap.add_argument("--wait-s", type=float, default=600.0, help="how long to wait for the gate file")
    args = ap.parse_args(argv)
    ended = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: ended.set())
    numbers = sample_gate_file(
        args.path, lambda: ended.is_set() or os.path.exists(args.stop_file), args.period_ms / 1000.0, args.wait_s
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(numbers, f, sort_keys=True)
        f.write("\n")
    print(f"GATE: closed {numbers['gate_closed_share_pct']}% of {numbers['gate_observed_s']} s, "
          f"{numbers['gate_samples']} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
