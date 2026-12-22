"""A KV reader for the SSD contention cells: 14 MiB reads with O_DIRECT inside the NVMe gate.

One process reads blocks from a ring file on the drive under test and holds
the NVMe gate around its own reads, as the LLM client and the KV tier do in
a run with a GPU. A trace gives, for each request, its start time, its
first-token time and the number of blocks that it reads. The trace is
played again from its start until the reader is stopped.

The read loop, the ring file and the block size are those of the KV stand-in
(`benchmarks/kv_sim_server.py`). This file adds the trace, the gate modes and
the reader's own count of what it read.

Gate modes:

  around  For each request the gate is held from the request's start to its
          first-token time, or to the end of its reads if that is later: the
          time for which the LLM client holds the gate. The reads themselves
          run inside `kv_read()` of the KV stand-in, so the gate's own count
          of entries is two for a request. With no request under way the
          reader holds nothing.
  none    The reads run and the gate is never opened or written.
  always  The gate is held from the start to the stop. The holder enters
          again each second, so that it never counts as stale.

What the reader writes into `--out-dir`:

  kv_reader.reads.jsonl    one line for each request, with its stamps on
                           CLOCK_MONOTONIC, the clock of the freeze entries,
                           in ms (keys that end in `_mono_ms`)
  kv_reader.summary.json   the set rate, the rate that the reader reached,
                           how late its requests started, and `rate_reached`

The reader kept its set rate when its reads returned at least MIN_SHARE of
the bytes that were due, the 95th percentile of the start delays is at most
LATE_P95_MS, and the reads used O_DIRECT. The bytes are those that the reads
returned, not those that were asked for. A run with `--mock-io` reads
nothing from a drive and says so.

Both files pass the repository's leak rule before they are written
(`leak_check.check_tree`), and hold no path.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import json
import math
import mmap
import os
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from benchmarks.kv_sim_server import CalibratedNVMeKVServer
from benchmarks.mem_harness import percentile
from benchmarks.workloads import PROFILES, ModelComputeProfile
from copack_agents import leak_check
from copack_agents.config import PathsConfig
from copack_agents.io_gate import NVMeIOGate

TRACE_SCHEMA = "copack-e3-trace/1"
READS_SCHEMA = "copack-e3-kv-reads/1"
SUMMARY_SCHEMA = "copack-e3-kv-reader/1"
READS_FILE = "kv_reader.reads.jsonl"
SUMMARY_FILE = "kv_reader.summary.json"
GATE_MODES = ("around", "none", "always")
MIN_SHARE = 0.95      # of the bytes that were due
# Start delay of a request against the trace. A reader that falls behind its
# trace has delays that grow with each request; one second is far above the
# delay of a reader that keeps up, and below the 2.9 s between the bursts of
# the repository's trace.
LATE_P95_MS = 1000.0
MIB = 1024 * 1024


@dataclass(frozen=True)
class Request:
    t_s: float      # the start, in seconds from the trace's first request
    ttft_ms: float  # the first-token time: how long the client holds the gate
    blocks: int     # blocks that the request reads from the drive


def load_trace(path: str | Path) -> tuple[dict[str, Any], list[Request]]:
    """The header and the requests of a trace file.

    The first line is the header, `{"schema": "copack-e3-trace/1", "period_s": ...}`.
    Each other line is one request, `{"t_s": ..., "ttft_ms": ..., "read_blocks": ...}`,
    in the order of `t_s`. `period_s` is the time after which the trace starts again.
    """
    header: dict[str, Any] | None = None
    requests: list[Request] = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if header is None:
                if not isinstance(obj, dict) or obj.get("schema") != TRACE_SCHEMA:
                    raise ValueError(f"{path}: the first line is not a {TRACE_SCHEMA} header")
                header = obj
                continue
            req = Request(float(obj["t_s"]), float(obj["ttft_ms"]), int(obj["read_blocks"]))
            last = requests[-1].t_s if requests else 0.0
            if not (math.isfinite(req.t_s) and math.isfinite(req.ttft_ms)) or req.t_s < last \
                    or req.ttft_ms < 0 or req.blocks < 0:
                raise ValueError(f"{path}:{number}: a request needs t_s in rising order, ttft_ms >= 0 "
                                 f"and read_blocks >= 0")
            requests.append(req)
    if header is None or not requests:
        raise ValueError(f"{path}: no request")
    period = float(header.get("period_s", 0.0))
    if not math.isfinite(period) or period <= 0 or period < requests[-1].t_s:
        raise ValueError(f"{path}: period_s must be above 0 and not before the last request")
    return header, requests


def mono_ms(ns: int) -> float:
    """A CLOCK_MONOTONIC stamp as a file holds it: milliseconds with at most 6
    decimal places. In memory a stamp is in ns. A file never holds one in ns:
    while a host is up for 100 to 1,000 s such a stamp has exactly 12 digits,
    and the repository's leak rule refuses a number of 12 digits. A stamp of 0
    (no stamp) stays 0."""
    return round(ns / 1_000_000, 6) if ns else 0


def mib(nbytes: int) -> float:
    """A count of bytes as a file holds it: MiB with 3 decimal places. In memory
    a count is in bytes. A file never holds one in bytes: from 100,000,000,000
    bytes (93.1 GiB) on it has exactly 12 digits, which the leak rule refuses."""
    return round(nbytes / MIB, 3)


def mono_ns(ms: float) -> int:
    """The stamp in ns again, from a file's value in ms."""
    return round(ms * 1_000_000)


def gate_stats_for_file(stats: dict[str, int]) -> dict[str, Any]:
    """The gate's numbers for a file: the stamp of the last entry in ms."""
    out: dict[str, Any] = {k: v for k, v in stats.items() if k != "last_kv_ns"}
    out["last_kv_mono_ms"] = mono_ms(stats["last_kv_ns"])
    return out


def _clean(obj: Any, patterns: list[Any]) -> Any:
    if isinstance(obj, dict):
        return {key: _clean(val, patterns) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(val, patterns) for val in obj]
    if isinstance(obj, str) and leak_check.find_leak(obj, patterns):
        return leak_check.free_text(obj, patterns)
    if isinstance(obj, float):
        return round(obj, leak_check.MAX_DECIMALS)
    return obj


def checked(obj: dict[str, Any], patterns: list[Any], where: str) -> dict[str, Any]:
    """`obj` as a file of a run may hold it: it has passed the repository's leak
    rule (`leak_check.check_tree`).

    A text that the rule refuses is replaced as the rule replaces free text
    (a path becomes <path>, any other match one fixed token), and the object
    is checked again. A key or a number that the rule refuses raises, so
    nothing that the rule refuses is ever written.
    """
    try:
        leak_check.check_tree(obj, patterns, where)
        return obj
    except leak_check.LeakRuleError:
        clean = _clean(obj, patterns)
        leak_check.check_tree(clean, patterns, where)
        return clean


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def _spread(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"p50": None, "p95": None, "max": None}
    return {"p50": round(percentile(vals, 50), 3), "p95": round(percentile(vals, 95), 3),
            "max": round(max(vals), 3)}


class KVReader:
    """Plays a trace of KV reads against a ring file, with the gate in one of three modes."""

    def __init__(
        self,
        header: dict[str, Any],
        requests: list[Request],
        load_dir: str | Path,
        out_dir: str | Path,
        gate_mode: str = "around",
        gate_path: str | Path = PathsConfig.io_gate_path,
        profile: ModelComputeProfile = PROFILES["qwen25_7b_a100"],
        workers: int = 16,
        mock_io: bool = False,
        renew_s: float = 1.0,
    ) -> None:
        if gate_mode not in GATE_MODES:
            raise ValueError(f"gate mode {gate_mode!r} is not one of {GATE_MODES}")
        self.header = header
        self.requests = requests
        self.period_s = float(header["period_s"])
        self.load_dir = Path(load_dir)
        self.out_dir = Path(out_dir)
        self.gate_mode = gate_mode
        self.gate_path = Path(gate_path)
        self.profile = profile
        self.workers = max(1, int(workers))
        self.mock_io = mock_io
        self.renew_s = renew_s
        self.gate: NVMeIOGate | None = None
        self.server: CalibratedNVMeKVServer | None = None
        self._patterns = leak_check.load_leak_patterns()
        # The trace's header goes into the summary. A key or a number in it that the
        # leak rule refuses stops the reader here, before the run, and not at its end.
        checked(dict(header), self._patterns, "the trace's header")
        self.stop = threading.Event()
        self.stop_cause = ""
        self._lock = threading.Lock()
        self._reads_file: Any = None
        self.due_requests = self.due_bytes = 0
        self.done_requests = self.done_bytes = 0
        self.errors = 0
        self.first_error = ""
        self.gate_enters = self.gate_exits = 0
        self.late_ms: list[float] = []
        self.read_ms: list[float] = []
        self.hold_ms: list[float] = []
        self.holds: list[tuple[int, int]] = []  # (entry, exit) of each request's hold, clock ns
        self.ring_blocks = 0

    # --- set-up and tear-down ---

    def prepare(self) -> None:
        """Open the gate, make the ring file and write the blocks that will be read."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.gate_mode != "none":
            self.gate = NVMeIOGate(self.gate_path, create=True)
        self.server = CalibratedNVMeKVServer(
            self.profile, cpu_kv_gb=1.0, nvme_dir=self.load_dir, policy="lru", sched="fcfs",
            io_gate=self.gate if self.gate_mode == "around" else None,
            mock_io=self.mock_io, access_log="",
        )
        self.ring_blocks = max(r.blocks for r in self.requests)
        if self.ring_blocks > self.server._ring_slots:
            raise ValueError(f"a request reads {self.ring_blocks} blocks; the ring file has "
                             f"{self.server._ring_slots}")
        # A read of a block that was never written is a read of a hole, and a
        # hole does not reach the drive. So every block that a request can read
        # is written first, and the file is synced.
        self.server._do_odirect_io(self.ring_blocks, is_write=True)
        if self.server._io_fd >= 0:
            os.fsync(self.server._io_fd)
        self._reads_file = open(self.out_dir / READS_FILE, "a", encoding="utf-8")

    def close(self) -> None:
        if self._reads_file is not None:
            self._reads_file.close()
            self._reads_file = None
        if self.server is not None:
            self.server.close()  # also removes the ring file
            self.server = None
        if self.gate is not None:
            self.gate.close()
            self.gate = None

    def end(self, cause: str) -> None:
        """Ask the reader to stop. The first cause is kept.

        It takes no lock: a signal handler calls it in the main thread, which
        may hold the reader's lock at that moment.
        """
        if not self.stop_cause:
            self.stop_cause = cause
        self.stop.set()

    def _read_blocks(self, n_blocks: int) -> int:
        """The read loop of the KV stand-in, with the count of the bytes that
        the reads returned. (The stand-in's own loop returns the bytes that it
        asked for, so a short read would count as a whole block.)"""
        server = self.server
        assert server is not None
        if n_blocks <= 0:
            return 0
        if self.mock_io or server._io_fd < 0:
            return server._do_odirect_io(n_blocks, is_write=False)  # a short sleep; such a run never counts
        got = 0
        buf = mmap.mmap(-1, server.block_bytes)
        try:
            with server.io_gate.kv_read() if server.io_gate is not None else contextlib.nullcontext():
                for i in range(n_blocks):
                    got += os.preadv(server._io_fd, [buf], (i % server._ring_slots) * server.block_bytes)
        finally:
            buf.close()
        return got

    # --- one request ---

    def _one(self, seq: int, cycle: int, req: Request, due_ns: int) -> None:
        assert self.server is not None
        start_ns = time.monotonic_ns()
        enter_ns = read_end_ns = exit_ns = 0
        nbytes = 0
        error = ""
        entered = False
        if self.gate_mode == "around":
            assert self.gate is not None
            self.gate.enter_kv_read()
            entered = True
            enter_ns = time.monotonic_ns()
        try:
            nbytes = self._read_blocks(req.blocks)
            read_end_ns = time.monotonic_ns()
            if entered:
                # The client holds the gate until the first token. A stop ends the wait.
                rest_ns = start_ns + int(req.ttft_ms * 1e6) - read_end_ns
                if rest_ns > 0:
                    self.stop.wait(rest_ns / 1e9)
        except Exception as exc:  # noqa: BLE001 - the summary must say that a read failed
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if entered:
                assert self.gate is not None
                exit_ns = time.monotonic_ns()
                self.gate.exit_kv_read()
        end_ns = time.monotonic_ns()
        late = (start_ns - due_ns) / 1e6
        # The entry stamp is taken after the entry and the exit stamp before the
        # exit, so the request held the gate at every moment between the two.
        # Outside start..end the request held nothing.
        line = {
            "schema": READS_SCHEMA, "seq": seq, "cycle": cycle, "blocks": req.blocks, "read_mib": mib(nbytes),
            "due_mono_ms": mono_ms(due_ns), "start_mono_ms": mono_ms(start_ns),
            "gate_enter_mono_ms": mono_ms(enter_ns), "read_end_mono_ms": mono_ms(read_end_ns),
            "gate_exit_mono_ms": mono_ms(exit_ns), "end_mono_ms": mono_ms(end_ns),
            "late_ms": round(late, 3), "error": error,
        }
        with self._lock:
            if error:
                self.errors += 1
                self.first_error = self.first_error or error
            else:
                self.done_requests += 1
                self.done_bytes += nbytes
                self.late_ms.append(late)
                self.read_ms.append((read_end_ns - start_ns) / 1e6)
                if entered:
                    self.hold_ms.append((exit_ns - enter_ns) / 1e6)
            if entered:
                self.gate_enters += 1
                self.gate_exits += 1
                self.holds.append((enter_ns, exit_ns))
            if self._reads_file is not None:
                # The line passes the leak rule before it is written.
                self._reads_file.write(json.dumps(checked(line, self._patterns, READS_FILE)) + "\n")
                self._reads_file.flush()
        if error:
            self.end("read_error")

    # --- the gate held all the time ---

    def _keep_gate(self) -> None:
        """Enter again each second, so that the holder's stamp stays fresh.

        The count stays at 1. If another process has set the gate back to 0
        meanwhile, the entry of this second is the new hold.
        """
        assert self.gate is not None
        while not self.stop.wait(self.renew_s):
            if self.gate.enter_kv_read() > 1:
                self.gate.exit_kv_read()

    # --- the run ---

    def run(self, max_s: float, on_ready: Callable[[], None] | None = None) -> dict[str, Any]:
        """Play the trace until `end()` is called or `max_s` has passed. Returns the summary."""
        assert self.server is not None, "prepare() first"
        block = self.server.block_bytes
        keeper: threading.Thread | None = None
        if self.gate_mode == "always":
            assert self.gate is not None
            self.gate.enter_kv_read()
            self.gate_enters += 1
            keeper = threading.Thread(target=self._keep_gate, name="gate-keeper", daemon=True)
            keeper.start()
        if on_ready is not None:
            on_ready()
        start_utc = _utc_now()
        t0 = time.monotonic_ns()
        deadline = t0 + int(max_s * 1e9)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="kv-read")
        futures: list[concurrent.futures.Future[None]] = []
        seq = cycle = 0
        try:
            while not self.stop.is_set():
                for req in self.requests:
                    due = t0 + int((cycle * self.period_s + req.t_s) * 1e9)
                    wait_ns = min(due, deadline) - time.monotonic_ns()
                    if wait_ns > 0 and self.stop.wait(wait_ns / 1e9):
                        break
                    if self.stop.is_set():
                        break
                    if due >= deadline:
                        self.end("max_s")
                        break
                    with self._lock:
                        self.due_requests += 1
                        self.due_bytes += req.blocks * block
                    futures.append(pool.submit(self._one, seq, cycle, req, due))
                    seq += 1
                cycle += 1
        finally:
            self.stop.set()
            stop_ns = time.monotonic_ns()
            # Requests that have not started are dropped. Those under way end their read.
            pool.shutdown(wait=True, cancel_futures=True)
            if keeper is not None:
                keeper.join()
                assert self.gate is not None
                self.gate.exit_kv_read()
                self.gate_exits += 1
        return self._summary(t0, stop_ns, start_utc, block)

    def _summary(self, t0: int, stop_ns: int, start_utc: str, block: int) -> dict[str, Any]:
        assert self.server is not None
        elapsed = max(1e-9, (stop_ns - t0) / 1e9)
        late = _spread(self.late_ms)
        share = self.done_bytes / self.due_bytes if self.due_bytes else None
        if self.mock_io:
            reached, why = False, "mock I/O: nothing was read from a drive"
        elif not self.server._use_direct:
            reached, why = False, "the reads did not use O_DIRECT: they can come from the page cache, not from the drive"
        elif self.errors:
            reached, why = False, f"{self.errors} request(s) failed: {self.first_error}"
        elif not self.done_requests:
            reached, why = False, "no request ended"
        elif share is not None and share < MIN_SHARE:
            reached, why = False, f"read {share:.3f} of the bytes that were due, below {MIN_SHARE}"
        elif late["p95"] is not None and late["p95"] > LATE_P95_MS:
            reached, why = False, f"start delay p95 is {late['p95']} ms, above {LATE_P95_MS} ms"
        else:
            reached, why = True, (f"read {share:.3f} of the bytes that were due; "
                                  f"start delay p95 {late['p95']} ms")
        set_blocks = sum(r.blocks for r in self.requests)
        gate_stats = gate_stats_for_file(self.gate.stats()) if self.gate is not None else None
        # The share of the run in which this reader held the gate. It is above
        # the trace's own share when the reads last longer than the first-token times.
        closed_share: float | None = None
        if self.gate_mode == "always":
            closed_share = 1.0
        elif self.gate_mode == "around":
            closed_ns, end = 0, t0
            for enter, leave in sorted(self.holds):
                enter, leave = max(enter, end), min(leave, stop_ns)
                if leave > enter:
                    closed_ns += leave - enter
                    end = leave
            closed_share = round(closed_ns / max(1, stop_ns - t0), 4)
        # The summary passes the leak rule before main() writes it. It holds no path:
        # the gate's path and the folders are on the command line of the run.
        return checked({
            "schema": SUMMARY_SCHEMA,
            "gate_mode": self.gate_mode,
            "io": "mock" if self.mock_io else "file",
            "direct_io": bool(self.server._use_direct),
            "block_bytes": block,
            "ring_blocks_written": self.ring_blocks,
            "workers": self.workers,
            "trace": {k: v for k, v in self.header.items() if k != "schema"},
            "trace_requests": len(self.requests),
            "period_s": self.period_s,
            "set_req_per_s": round(len(self.requests) / self.period_s, 3),
            "set_read_mib_per_s": round(set_blocks * block / MIB / self.period_s, 3),
            "start_utc": start_utc,
            "start_mono_ms": mono_ms(t0),
            "stop_mono_ms": mono_ms(stop_ns),
            "elapsed_s": round(elapsed, 3),
            "stop_cause": self.stop_cause,
            "requests_due": self.due_requests,
            "requests_done": self.done_requests,
            "requests_failed": self.errors,
            "first_error": self.first_error,
            # In MiB, never in bytes: at the plan's rate a count of bytes has exactly
            # 12 digits from 349 s to 3,490 s, and the leak rule refuses such a number.
            "read_mib_due": mib(self.due_bytes),
            "read_mib_done": mib(self.done_bytes),
            "share_of_due": round(share, 4) if share is not None else None,
            "got_req_per_s": round(self.done_requests / elapsed, 3),
            "got_read_mib_per_s": round(self.done_bytes / MIB / elapsed, 3),
            "late_ms": late,
            "read_ms": _spread(self.read_ms),
            "hold_ms": _spread(self.hold_ms),
            "gate_enters": self.gate_enters,
            "gate_exits": self.gate_exits,
            "gate_closed_share": closed_share,
            "gate_at_end": gate_stats,
            "rate_reached": reached,
            "rate_why": why,
        }, self._patterns, SUMMARY_FILE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Play a trace of KV reads on a drive, inside the NVMe gate.")
    ap.add_argument("--trace", required=True, help="the trace file (scripts/e3/make_trace.py writes one)")
    ap.add_argument("--load-dir", required=True,
                    help="a folder on the file system under test; the ring file is made here and removed at the end")
    ap.add_argument("--out-dir", required=True, help="a folder for the summary and the line of each request")
    ap.add_argument("--gate", choices=GATE_MODES, default="around")
    ap.add_argument("--gate-path", default=PathsConfig.io_gate_path, help="the gate file of the coordinator")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="qwen25_7b_a100",
                    help="the model profile that sets the block size (14 MiB by default)")
    ap.add_argument("--workers", type=int, default=16, help="requests that can read at the same time")
    ap.add_argument("--max-s", type=float, default=3600.0,
                    help="the reader ends by itself after this many seconds")
    ap.add_argument("--ready-file", default="",
                    help="made when the ring file is written and the first request can start")
    ap.add_argument("--mock-io", action="store_true",
                    help="no file: each read is a short sleep (dry runs; such a run never counts)")
    args = ap.parse_args(argv)
    if not 0.0 < args.max_s <= 86400.0:  # also refuses nan
        ap.error("--max-s must be above 0 and at most 86400")
    header, requests = load_trace(args.trace)
    reader = KVReader(header, requests, args.load_dir, args.out_dir, gate_mode=args.gate,
                      gate_path=args.gate_path, profile=PROFILES[args.profile],
                      workers=args.workers, mock_io=args.mock_io)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda signum, _frame: reader.end(signal.Signals(signum).name))

    def ready() -> None:
        if args.ready_file:
            Path(args.ready_file).write_text(f"{os.getpid()}\n", encoding="utf-8")
        print("KV-READER READY", flush=True)

    try:
        reader.prepare()
        summary = reader.run(args.max_s, ready)
    finally:
        reader.close()
    with open(Path(args.out_dir) / SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, sort_keys=True, indent=1)
        f.write("\n")
    print(f"KV-READER: gate={summary['gate_mode']} {summary['requests_done']}/{summary['requests_due']} requests, "
          f"{summary['got_read_mib_per_s']} of {summary['set_read_mib_per_s']} MiB/s, "
          f"rate_reached={summary['rate_reached']} ({summary['rate_why']})", flush=True)
    return 1 if summary["requests_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
