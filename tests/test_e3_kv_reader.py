"""The KV reader of the SSD contention cells (benchmarks/e3_kv_reader.py).

The reader runs here against a small ring file in a scratch folder, with
4 KiB blocks in place of 14 MiB ones. A second view of the gate file, opened
read-only as a C helper would open it, samples the gate while the reader
runs. What only a real host can show (that the reads reach the drive, and
what they do to a freeze) is not tested here.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import e3_kv_reader as kr
from benchmarks import mem_harness as mh
from benchmarks.workloads import ModelComputeProfile
from copack_agents import leak_check
from copack_agents.io_gate import GateReader, NVMeIOGate

REPO = Path(__file__).resolve().parents[1]
# 256 tokens x 16 bytes: a block of 4 KiB, which O_DIRECT takes.
TINY = ModelComputeProfile(name="tiny", kv_bytes_per_tok=16, prefill_ms_per_tok=0.0,
                           decode_toks_per_sec=1.0, pcie_ms_per_mib=0.0)


def ns(line: dict[str, Any], name: str) -> int:
    """A stamp of a line of the reader's file, in ns again."""
    return kr.mono_ns(line[f"{name}_mono_ms"])


def trace(period_s: float, starts: list[float], ttft_ms: float = 0.0, blocks: int = 2) -> tuple[dict, list]:
    return ({"schema": kr.TRACE_SCHEMA, "period_s": period_s},
            [kr.Request(t, ttft_ms, blocks) for t in starts])


def write_trace(path: Path, period_s: float, starts: list[float], ttft_ms: float = 0.0, blocks: int = 1) -> None:
    lines = [{"schema": kr.TRACE_SCHEMA, "period_s": period_s}]
    lines += [{"t_s": t, "ttft_ms": ttft_ms, "read_blocks": blocks} for t in starts]
    path.write_text("".join(json.dumps(obj) + "\n" for obj in lines), encoding="utf-8")


class GateSamples:
    """Samples of a gate file through a read-only view, about every half millisecond."""

    def __init__(self, path: Path) -> None:
        self.path = path
        # (clock before the read, clock after it, active count, last entry ns)
        self.samples: list[tuple[int, int, int, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        view: GateReader | None = None
        while not self._stop.is_set():
            if view is None:
                try:
                    view = GateReader(self.path)
                except (OSError, ValueError):
                    time.sleep(0.0005)
                    continue
            before = time.monotonic_ns()
            st = view.stats()
            self.samples.append((before, time.monotonic_ns(), st["active_kv_reads"], st["last_kv_ns"]))
            time.sleep(0.0005)
        if view is not None:
            view.close()

    def __enter__(self) -> "GateSamples":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()


class ReaderCase(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.tmp = Path(self.td.name)
        self.gate_path = self.tmp / "gate.shm"

    def reader(self, header: dict, requests: list, mode: str, **kwargs: Any) -> kr.KVReader:
        reader = kr.KVReader(header, requests, self.tmp / "load", self.tmp / "out", gate_mode=mode,
                             gate_path=self.gate_path, profile=TINY, **kwargs)
        self.addCleanup(reader.close)
        reader.prepare()
        if reader.server._io_fd >= 0:
            # The tests do not rest on the scratch file system: the rule on O_DIRECT has its own test.
            reader.server._use_direct = True
        return reader

    def reads(self) -> list[dict[str, Any]]:
        text = (self.tmp / "out" / kr.READS_FILE).read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def gate_count(self) -> int:
        view = GateReader(self.gate_path)
        try:
            return view.stats()["active_kv_reads"]
        finally:
            view.close()


class AroundTest(ReaderCase):
    def test_the_gate_is_held_around_each_read_and_is_free_between_requests(self) -> None:
        header, requests = trace(0.6, [0.0, 0.15, 0.30], ttft_ms=40.0)
        reader = self.reader(header, requests, "around")
        seen_at_read: list[int] = []
        real_read = reader._read_blocks

        def probe(n_blocks: int) -> int:
            seen_at_read.append(self.gate_count())
            return real_read(n_blocks)

        with GateSamples(self.gate_path) as gate, mock.patch.object(reader, "_read_blocks", probe):
            summary = reader.run(max_s=1.5)
        lines = self.reads()
        self.assertGreaterEqual(len(lines), 3)
        # Each read started while the reader held the gate.
        self.assertEqual(len(seen_at_read), len(lines))
        self.assertTrue(all(count >= 1 for count in seen_at_read), seen_at_read)
        # A request holds the gate at every moment from its entry stamp to its exit
        # stamp, and holds nothing outside its start and its end.
        # The file holds the stamps in ms. They give back the ns of the clock that the samples use.
        holds = [(ns(line, "gate_enter"), ns(line, "gate_exit")) for line in lines]
        under_way = [(ns(line, "start"), ns(line, "end")) for line in lines]
        for line in lines:
            # The read is inside the hold, and the hold lasts to the first-token time.
            self.assertLessEqual(ns(line, "gate_enter"), ns(line, "read_end"))
            self.assertLessEqual(ns(line, "read_end"), ns(line, "gate_exit"))
            self.assertGreaterEqual(ns(line, "gate_exit") - ns(line, "start"), 40_000_000)
        inside = idle = 0
        for before, after, active, _last in gate.samples:
            if any(a <= before and after <= b for a, b in holds):
                inside += 1
                self.assertGreaterEqual(active, 1, "the gate was open inside a hold")
            if not any(before <= b and a <= after for a, b in under_way):
                idle += 1
                self.assertEqual(active, 0, "the gate was held with no request under way")
        # Both states were seen (holds of 40 ms in gaps of 150 ms). How often depends on the host.
        self.assertGreaterEqual(inside, 3)
        self.assertGreaterEqual(idle, 3)
        self.assertEqual(self.gate_count(), 0)
        self.assertEqual((summary["gate_enters"], summary["gate_exits"]), (len(lines), len(lines)))
        self.assertGreaterEqual(summary["hold_ms"]["p50"], 40.0)
        # Holds of 40 ms, one each 150 ms and none in the last part of a cycle: a part of the time, not all of it.
        self.assertGreater(summary["gate_closed_share"], 0.05)
        self.assertLess(summary["gate_closed_share"], 0.95)
        # The KV stand-in enters once more inside its own read: two entries for a request.
        self.assertEqual(summary["gate_at_end"]["total_kv_reads"], 2 * len(lines))
        self.assertEqual(summary["gate_at_end"]["active_kv_reads"], 0)

    def test_a_stop_ends_the_holds_and_leaves_the_gate_free(self) -> None:
        header, requests = trace(60.0, [0.0, 0.01], ttft_ms=30_000.0)
        reader = self.reader(header, requests, "around")
        out: list[dict[str, Any]] = []
        thread = threading.Thread(target=lambda: out.append(reader.run(max_s=60.0)))
        thread.start()
        # Four entries in all (each request, and the stand-in inside each read) and
        # two holders left: both reads have ended, both requests wait for their first token.
        view = GateReader(self.gate_path)
        self.addCleanup(view.close)
        state = (0, 0)
        while state != (4, 2):  # no deadline of this test: a busy host only takes longer
            self.assertTrue(thread.is_alive(), "the reader ended before both requests held the gate")
            time.sleep(0.005)
            st = view.stats()
            state = (st["total_kv_reads"], st["active_kv_reads"])
        t0 = time.monotonic()
        reader.end("test")
        thread.join(timeout=25.0)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - t0, 25.0)  # not the 30 s of the first-token time
        self.assertEqual(self.gate_count(), 0)
        self.assertEqual((out[0]["stop_cause"], out[0]["requests_done"]), ("test", 2))

    def test_a_read_that_fails_is_counted_and_the_gate_is_left_free(self) -> None:
        header, requests = trace(0.2, [0.0, 0.05])
        reader = self.reader(header, requests, "around")
        folder = os.path.join(os.sep, "made", "up", "folder")  # a path, put together here
        with mock.patch.object(reader, "_read_blocks", side_effect=OSError(5, f"made up, in {folder}")):
            summary = reader.run(max_s=2.0)
        self.assertGreaterEqual(summary["requests_failed"], 1)
        self.assertEqual((summary["stop_cause"], summary["rate_reached"]), ("read_error", False))
        self.assertIn("made up", summary["rate_why"])
        self.assertEqual(self.gate_count(), 0)
        # The error's text passed the leak rule before it was written: its path is not in a file.
        text = json.dumps(summary) + (self.tmp / "out" / kr.READS_FILE).read_text(encoding="utf-8")
        self.assertNotIn(folder, text)
        self.assertIn("<path>", self.reads()[0]["error"])

    def test_a_stop_does_not_wait_for_the_readers_lock(self) -> None:
        # A stop signal runs in the main thread, which may hold the lock at that moment.
        header, requests = trace(1.0, [0.0])
        reader = self.reader(header, requests, "around")
        with reader._lock:
            ender = threading.Thread(target=reader.end, args=("SIGTERM",), daemon=True)
            ender.start()
            ender.join(timeout=30.0)
            self.assertFalse(ender.is_alive(), "end() waits for the lock")
        self.assertEqual((reader.stop.is_set(), reader.stop_cause), (True, "SIGTERM"))


class OtherModesTest(ReaderCase):
    def test_without_the_gate_the_reads_run_and_no_gate_file_is_made(self) -> None:
        header, requests = trace(0.2, [0.0, 0.05, 0.1])
        reader = self.reader(header, requests, "none")
        summary = reader.run(max_s=0.7)
        self.assertFalse(self.gate_path.exists())
        self.assertGreaterEqual(summary["requests_done"], 3)
        self.assertEqual((summary["gate_enters"], summary["gate_at_end"]), (0, None))
        self.assertNotIn("gate_path", summary)  # no file of the reader holds a path
        self.assertIsNone(summary["gate_closed_share"])
        # No stamp is 0 in the file, in ms as in ns.
        self.assertTrue(all(line["gate_enter_mono_ms"] == 0 and line["gate_exit_mono_ms"] == 0
                            for line in self.reads()))

    def test_held_all_the_time_from_the_start_to_the_stop_with_a_fresh_stamp(self) -> None:
        header, requests = trace(0.2, [0.0, 0.05, 0.1])
        reader = self.reader(header, requests, "always", renew_s=0.05)
        ready: list[int] = []
        with GateSamples(self.gate_path) as gate:
            summary = reader.run(max_s=1.5, on_ready=lambda: ready.append(time.monotonic_ns()))
        # The ready call comes after the entry, and the stop stamp before the exit.
        stop_ns = kr.mono_ns(summary["stop_mono_ms"])
        during = [s for s in gate.samples if ready[0] <= s[0] and s[1] <= stop_ns]
        self.assertGreaterEqual(len(during), 3)
        self.assertTrue(all(active >= 1 for _before, _after, active, _last in during))
        # About 30 entries in 1.5 s: the stamp moves, so the holder never comes near the stale time.
        self.assertGreaterEqual(len({last for _before, _after, _active, last in gate.samples if last}), 2)
        self.assertEqual(summary["gate_closed_share"], 1.0)
        self.assertEqual(self.gate_count(), 0)
        self.assertGreaterEqual(summary["requests_done"], 3)

    def test_held_all_the_time_takes_the_gate_again_after_another_process_set_it_back(self) -> None:
        header, requests = trace(0.2, [0.0])
        reader = self.reader(header, requests, "always", renew_s=0.05)
        other = NVMeIOGate(self.gate_path, create=False)
        self.addCleanup(other.close)
        ready = threading.Event()
        runner = threading.Thread(target=lambda: reader.run(max_s=120.0, on_ready=ready.set))
        runner.start()
        try:
            ready.wait()
            self.assertEqual(other.active_reads(), 1)
            other.reset()
            # The holder's next entry is the new hold. The wait ends when it is there:
            # a holder that never enters again ends this wait with the reader's own limit.
            while other.active_reads() < 1 and runner.is_alive():
                time.sleep(0.005)
            self.assertEqual(other.active_reads(), 1)
            time.sleep(0.2)  # four more entries: the count does not grow
            self.assertEqual(other.active_reads(), 1)
        finally:
            reader.end("test")
            runner.join()
        self.assertEqual(self.gate_count(), 0)


class RateTest(ReaderCase):
    def test_the_reader_keeps_its_set_rate(self) -> None:
        # 20 requests in the first second of a period of 10 s. The run ends in the
        # idle part of the period, so every request that was due has the time to
        # end on any host, and the count does not rest on the clock of this test.
        header, requests = trace(10.0, [i / 20.0 for i in range(20)], blocks=4)
        reader = self.reader(header, requests, "around")
        # A busy host can start a request late. The rule on late starts has its own test.
        with mock.patch.object(kr, "LATE_P95_MS", 3_600_000.0):
            summary = reader.run(max_s=6.0)
        self.assertEqual(summary["set_req_per_s"], 2.0)
        self.assertEqual(summary["set_read_mib_per_s"], round(20 * 4 * 4096 / kr.MIB / 10.0, 3))
        self.assertTrue(summary["rate_reached"], summary["rate_why"])
        self.assertEqual((summary["requests_due"], summary["requests_done"]), (20, 20))
        self.assertEqual(reader.done_bytes, 20 * 4 * 4096)  # the bytes that the reads returned
        self.assertEqual((summary["read_mib_done"], summary["read_mib_due"]), (0.312, 0.312))  # 0.3125 MiB
        # 16 KiB for each request. (No sum of floats here: its last digit differs between Python versions.)
        self.assertEqual([line["read_mib"] for line in self.reads()], [0.016] * 20)
        self.assertEqual(summary["share_of_due"], 1.0)
        self.assertIn("read 1.000 of the bytes that were due", summary["rate_why"])
        self.assertEqual((summary["io"], summary["stop_cause"]), ("file", "max_s"))
        # Each request was due at its time of the trace. A line is written when its
        # request ends, so the lines are put in the order of their numbers first.
        lines = sorted(self.reads(), key=lambda line: line["seq"])
        self.assertEqual([line["seq"] for line in lines], list(range(20)))
        gaps = [ns(b, "due") - ns(a, "due") for a, b in zip(lines, lines[1:])]
        self.assertTrue(all(abs(gap - 50_000_000) < 1_000_000 for gap in gaps), gaps)

    def test_bytes_that_the_reads_did_not_return_are_not_counted(self) -> None:
        header, requests = trace(1.0, [0.0, 0.1, 0.2], blocks=4)
        reader = self.reader(header, requests, "around")
        os.truncate(self.tmp / "load" / "kv_odirect_ring.bin", 0)  # every read now returns 0 bytes
        summary = reader.run(max_s=0.8)
        self.assertEqual((summary["requests_done"], summary["read_mib_done"], reader.done_bytes), (3, 0.0, 0))
        self.assertEqual((reader.due_bytes, summary["read_mib_due"]), (3 * 4 * 4096, 0.047))
        self.assertFalse(summary["rate_reached"])
        self.assertIn("read 0.000 of the bytes that were due", summary["rate_why"])

    def test_reads_without_o_direct_do_not_reach_the_rate(self) -> None:
        header, requests = trace(1.0, [0.0, 0.1, 0.2])
        reader = self.reader(header, requests, "around")
        reader.server._use_direct = False  # as on a file system that refuses O_DIRECT
        summary = reader.run(max_s=0.8)
        self.assertEqual((summary["direct_io"], summary["rate_reached"]), (False, False))
        self.assertIn("did not use O_DIRECT", summary["rate_why"])

    def test_a_reader_that_falls_behind_says_so(self) -> None:
        header, requests = trace(1.0, [i / 20.0 for i in range(20)])
        reader = self.reader(header, requests, "around", workers=1)

        def slow(n_blocks: int) -> int:
            time.sleep(0.2)
            return n_blocks * 4096

        with mock.patch.object(reader, "_read_blocks", slow):
            summary = reader.run(max_s=1.5)
        self.assertFalse(summary["rate_reached"])
        self.assertLess(summary["requests_done"], summary["requests_due"])
        self.assertIn("below 0.95", summary["rate_why"])
        self.assertEqual(self.gate_count(), 0)

    def test_requests_that_start_late_do_not_count_as_the_set_rate(self) -> None:
        # Five requests at the same time and one worker: each read takes half a
        # second, so the fifth starts two seconds late. Every byte is read.
        header, requests = trace(3.0, [0.0] * 5)
        reader = self.reader(header, requests, "around", workers=1)

        def slow(n_blocks: int) -> int:
            time.sleep(0.5)
            return n_blocks * 4096

        with mock.patch.object(reader, "_read_blocks", slow):
            summary = reader.run(max_s=2.9)
        self.assertEqual((summary["requests_done"], summary["share_of_due"]), (5, 1.0))
        self.assertGreaterEqual(summary["late_ms"]["p95"], 2000.0)
        self.assertFalse(summary["rate_reached"])
        self.assertIn("start delay p95", summary["rate_why"])

    def test_a_run_with_no_file_never_counts(self) -> None:
        header, requests = trace(0.2, [0.0, 0.1])
        reader = self.reader(header, requests, "around", mock_io=True)
        summary = reader.run(max_s=0.5)
        self.assertEqual((summary["io"], summary["rate_reached"]), ("mock", False))
        self.assertIn("mock I/O", summary["rate_why"])


class StampTest(ReaderCase):
    """A clock stamp is in ms in every file. In ns it can have exactly 12 digits,
    and the repository's leak rule refuses a number of 12 digits."""

    # Two stamps of 12 digits in ns (written in groups: this file holds no number of 12 digits either).
    TWELVE = (123_456_789_012, 999_999_999_999)

    def test_a_stamp_of_12_digits_in_ns_is_ms_in_a_file_and_gives_the_same_ns_back(self) -> None:
        # 12 digits (a host that is up for 100 to 1,000 s), and a host that is up for 8 days.
        for stamp in (*self.TWELVE, 100_000_000_000, 726354000270189):
            ms = kr.mono_ms(stamp)
            self.assertEqual(kr.mono_ns(json.loads(json.dumps(ms))), stamp)
            self.assertEqual(round(ms, 6), ms)  # at most 6 decimal places
        self.assertEqual((kr.mono_ms(0), json.dumps(kr.mono_ms(0))), (0, "0"))  # no stamp stays 0
        self.assertEqual(json.dumps(kr.mono_ms(self.TWELVE[0])), "123456.789012")
        # The rule itself: the ms value passes, the ns value does not.
        mh.leak_check({"start_mono_ms": kr.mono_ms(self.TWELVE[0])}, where="row")
        with self.assertRaises(ValueError):
            mh.leak_check({"start": self.TWELVE[0]}, where="row")

    def test_the_reader_writes_such_stamps_in_ms_and_no_key_in_ns(self) -> None:
        header, requests = trace(1.0, [0.0], ttft_ms=1.0)
        reader = self.reader(header, requests, "around")
        reader._one(0, 0, requests[0], self.TWELVE[0])  # a request that was due at a 12-digit time
        summary = json.loads(json.dumps(reader._summary(self.TWELVE[0], self.TWELVE[1], "made up", 4096)))
        line = self.reads()[0]
        self.assertEqual(ns(line, "due"), self.TWELVE[0])
        self.assertEqual((kr.mono_ns(summary["start_mono_ms"]), kr.mono_ns(summary["stop_mono_ms"])), self.TWELVE)
        self.assertGreater(summary["gate_at_end"]["last_kv_mono_ms"], 0)
        keys = [*line, *summary, *summary["gate_at_end"]]
        self.assertEqual([k for k in keys if k.endswith("_ns")], [])
        self.assertEqual(sorted(k for k in line if k.endswith("_mono_ms")),
                         ["due_mono_ms", "end_mono_ms", "gate_enter_mono_ms", "gate_exit_mono_ms",
                          "read_end_mono_ms", "start_mono_ms"])
        # A line of the reader's file passes the leak rule as it is.
        mh.leak_check(line, where="row")

    def test_a_count_of_bytes_with_12_digits_is_mib_in_the_summary(self) -> None:
        header, requests = trace(1.0, [0.0])
        reader = self.reader(header, requests, "around")
        for count in (100_000_000_000, 150_323_855_360, 999_999_999_999):  # 12 digits in bytes
            reader.due_bytes = reader.done_bytes = count
            summary = json.loads(json.dumps(reader._summary(1_000_000, 2_000_000, "made up", 4096)))
            self.assertEqual(summary["read_mib_done"], round(count / kr.MIB, 3))
            self.assertEqual(summary["read_mib_due"], summary["read_mib_done"])
            self.assertFalse({"bytes_due", "bytes_done"} & set(summary))
        self.assertEqual(kr.mib(150_323_855_360), 143360.0)


class CheckedTest(unittest.TestCase):
    """`checked` is the last step before a file of a run is written."""

    def setUp(self) -> None:
        self.patterns = mh.leak_patterns()

    def test_a_number_or_a_key_that_the_rule_refuses_is_never_written(self) -> None:
        # No text to replace: a number of 12 digits, and a key that is a path. Both raise.
        with self.assertRaises(leak_check.LeakRuleError):
            kr.checked({"load": {"count": 123_456_789_012}}, self.patterns, "made-up.json")
        with self.assertRaises(leak_check.LeakRuleError):
            kr.checked({os.path.join(os.sep, "made", "up", "key"): 1}, self.patterns, "made-up.json")

    def test_a_trace_header_with_a_number_that_the_rule_refuses_stops_the_reader_before_its_run(self) -> None:
        # The header goes into the summary, so a refused number in it would cost the run its summary.
        header = {"schema": kr.TRACE_SCHEMA, "period_s": 1.0, "made_up_count": 123_456_789_012}
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(leak_check.LeakRuleError):
                kr.KVReader(header, [kr.Request(0.0, 0.0, 1)], Path(td) / "load", Path(td) / "out", profile=TINY)
            self.assertEqual(list(Path(td).iterdir()), [])  # nothing was made

    def test_a_text_that_the_rule_refuses_is_replaced_and_the_rest_is_kept(self) -> None:
        folder = os.path.join(os.sep, "made", "up", "folder")
        out = kr.checked({"error": f"no such file: {folder}", "n": 3, "deep": [{"x": 1.23456789}]},
                         self.patterns, "made-up.json")
        self.assertEqual((out["n"], out["deep"]), (3, [{"x": 1.234568}]))  # a float gets 6 decimal places
        self.assertNotIn(folder, out["error"])
        self.assertIn("<path>", out["error"])
        clean = {"a": 1, "b": "text"}
        self.assertIs(kr.checked(clean, self.patterns, "made-up.json"), clean)  # what passes is not copied


class RingFileTest(ReaderCase):
    def test_every_block_that_can_be_read_is_written_first_and_the_file_goes_at_the_end(self) -> None:
        header, requests = trace(1.0, [0.0, 0.5], blocks=5)
        reader = self.reader(header, requests, "none")
        ring = self.tmp / "load" / "kv_odirect_ring.bin"
        # A block that was never written is a hole, and a read of a hole reaches no drive.
        self.assertGreaterEqual(ring.stat().st_blocks * 512, 5 * 4096)
        with open(ring, "rb") as f:
            self.assertEqual(f.read(8), b"COLOCW02")
        reader.close()
        self.assertFalse(ring.exists())

    def test_a_request_larger_than_the_ring_is_refused(self) -> None:
        header, requests = trace(1.0, [0.0], blocks=257)
        with self.assertRaisesRegex(ValueError, "257 blocks"):
            self.reader(header, requests, "none")


class TraceFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.path = Path(self.td.name) / "trace.jsonl"

    def test_a_trace_is_read(self) -> None:
        write_trace(self.path, 2.0, [0.0, 0.5, 0.5], ttft_ms=120.0, blocks=3)
        header, requests = kr.load_trace(self.path)
        self.assertEqual(header["period_s"], 2.0)
        self.assertEqual(requests, [kr.Request(0.0, 120.0, 3), kr.Request(0.5, 120.0, 3), kr.Request(0.5, 120.0, 3)])

    def test_a_bad_trace_is_refused_with_its_reason(self) -> None:
        for text, reason in (
            ('{"t_s": 0, "ttft_ms": 1, "read_blocks": 1}\n', "header"),
            ('{"schema": "copack-e3-trace/1", "period_s": 1}\n', "no request"),
            ('{"schema": "copack-e3-trace/1", "period_s": 1}\n{"t_s": 0.5, "ttft_ms": 1, "read_blocks": 1}\n'
             '{"t_s": 0.2, "ttft_ms": 1, "read_blocks": 1}\n', "rising order"),
            ('{"schema": "copack-e3-trace/1", "period_s": 1}\n{"t_s": 0, "ttft_ms": -1, "read_blocks": 1}\n', "ttft_ms"),
            ('{"schema": "copack-e3-trace/1", "period_s": 1}\n{"t_s": 2, "ttft_ms": 1, "read_blocks": 1}\n', "period_s"),
        ):
            self.path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, reason):
                kr.load_trace(self.path)

    def test_the_trace_of_the_repository_is_one_that_the_reader_takes(self) -> None:
        header, requests = kr.load_trace(REPO / "scripts" / "e3" / "trace_one_host.jsonl")
        self.assertEqual((len(requests), header["requests"]), (744, 744))
        self.assertEqual(header["block_bytes"], 14 * kr.MIB)
        self.assertLessEqual(max(r.blocks for r in requests), 256)
        rate = sum(r.blocks for r in requests) * header["block_bytes"] / kr.MIB / header["period_s"]
        self.assertAlmostEqual(rate, header["set_read_mib_per_s"], delta=0.1)


def load_make_trace() -> Any:
    spec = importlib.util.spec_from_file_location("e3_make_trace", REPO / "scripts" / "e3" / "make_trace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MakeTraceTest(unittest.TestCase):
    ROWS = [
        {"t_start": 100.0, "ok": True, "ttft_ms": 500.0, "e2e_ms": 1000.0},
        {"t_start": 100.2, "ok": True, "ttft_ms": 500.0, "e2e_ms": 1000.0},
        {"t_start": 101.0, "ok": False, "ttft_ms": 0.0, "e2e_ms": 10.0},
        {"t_start": 103.0, "ok": True, "ttft_ms": 250.0, "e2e_ms": 1000.0},
        {"summary": True, "n": 4},
    ]

    def test_the_times_are_the_logs_and_the_size_is_set_from_a_rate(self) -> None:
        mt = load_make_trace()
        header, lines = mt.build(self.ROWS, 14 * kr.MIB, read_mib_per_s=42.0, source="made up")
        # The request that failed and the line of totals are left out.
        self.assertEqual([(line["t_s"], line["ttft_ms"]) for line in lines], [(0.0, 500.0), (0.2, 500.0), (3.0, 250.0)])
        self.assertEqual(header["period_s"], 4.0)  # the end of the last request
        # 42 MiB/s for 4 s is 168 MiB: 12 blocks, 4 for each of the 3 requests.
        self.assertEqual({line["read_blocks"] for line in lines}, {4})
        self.assertEqual(header["set_read_mib_per_s"], 42.0)
        # Closed from 0 to 0.7 s and from 3 to 3.25 s, of 4 s.
        self.assertEqual(header["gate_closed_share"], round(0.95 / 4.0, 4))
        self.assertEqual(mt.build(self.ROWS, 14 * kr.MIB, read_blocks=9)[0]["read_blocks"], 9)

    def test_the_file_that_it_writes_is_one_that_the_reader_takes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log, out = Path(td) / "log.jsonl", Path(td) / "trace.jsonl"
            log.write_text("".join(json.dumps(row) + "\n" for row in self.ROWS), encoding="utf-8")
            done = subprocess.run([sys.executable, "scripts/e3/make_trace.py", "--requests", str(log),
                                   "--read-blocks", "2", "--out", str(out)],
                                  cwd=REPO, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            header, requests = kr.load_trace(out)
            self.assertEqual((len(requests), requests[0].blocks, header["read_blocks"]), (3, 2, 2))


class CommandLineTest(unittest.TestCase):
    """The reader as its own process, as the cell runner starts it."""

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.tmp = Path(self.td.name)
        self.trace = self.tmp / "trace.jsonl"
        self.argv = [sys.executable, "-m", "benchmarks.e3_kv_reader", "--trace", str(self.trace),
                     "--load-dir", str(self.tmp / "load"), "--out-dir", str(self.tmp / "out"),
                     "--gate-path", str(self.tmp / "gate.shm"), "--ready-file", str(self.tmp / "ready")]

    def summary(self) -> dict[str, Any]:
        return json.loads((self.tmp / "out" / kr.SUMMARY_FILE).read_text(encoding="utf-8"))

    def test_a_dry_run_ends_by_itself_and_writes_its_summary(self) -> None:
        write_trace(self.trace, 0.5, [0.0, 0.1, 0.2])
        done = subprocess.run([*self.argv, "--mock-io", "--max-s", "1"], cwd=REPO, capture_output=True,
                              text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("KV-READER READY", done.stdout)
        summary = self.summary()
        self.assertEqual((summary["io"], summary["stop_cause"], summary["rate_reached"]), ("mock", "max_s", False))
        self.assertEqual(summary["block_bytes"], 14 * kr.MIB)
        self.assertTrue((self.tmp / "ready").exists())

    def test_a_stop_signal_ends_the_reader_with_its_summary_and_a_free_gate(self) -> None:
        write_trace(self.trace, 1.0, [0.0, 0.5], ttft_ms=50.0)  # two 14 MiB reads a second: light for any disk
        proc = subprocess.Popen([*self.argv, "--max-s", "600"], cwd=REPO, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        reads = self.tmp / "out" / kr.READS_FILE
        try:
            # The stop comes when three requests have ended, not after a set time.
            while not reads.exists() or len(reads.read_text(encoding="utf-8").splitlines()) < 3:
                self.assertIsNone(proc.poll(), "the reader ended before three requests had ended")
                time.sleep(0.02)
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=300)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertEqual(proc.returncode, 0, out)
        summary = self.summary()
        self.assertEqual(summary["stop_cause"], "SIGTERM")
        self.assertGreaterEqual(summary["requests_done"], 3)
        self.assertEqual(summary["read_mib_done"], summary["requests_done"] * 14.0)
        self.assertNotIn(str(self.tmp), json.dumps(summary))  # the summary holds no path
        self.assertEqual(summary["gate_at_end"]["active_kv_reads"], 0)
        self.assertFalse((self.tmp / "load" / "kv_odirect_ring.bin").exists())
        self.assertEqual(len((self.tmp / "out" / kr.READS_FILE).read_text(encoding="utf-8").splitlines()),
                         summary["requests_done"])

    def test_a_count_of_12_digits_in_bytes_is_written_in_mib_and_the_summary_is_there(self) -> None:
        # 40 requests of 256 blocks of 14 MiB are 150,323,855,360 bytes: a count of
        # exactly 12 digits, which the leak rule refuses as a number of bytes. At
        # the plan's rate the reader has such a count from 349 s to 3,490 s.
        lines = [{"schema": kr.TRACE_SCHEMA, "period_s": 30.0}]
        lines += [{"t_s": i / 100.0, "ttft_ms": 0.0, "read_blocks": 256} for i in range(40)]
        self.trace.write_text("".join(json.dumps(obj) + "\n" for obj in lines), encoding="utf-8")
        done = subprocess.run([*self.argv, "--gate", "none", "--mock-io", "--max-s", "3"], cwd=REPO,
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        summary = self.summary()
        self.assertEqual((summary["requests_due"], summary["read_mib_due"]), (40, 143360.0))
        self.assertEqual(len(str(int(summary["read_mib_due"] * kr.MIB))), 12)
        self.assertEqual(summary["read_mib_done"], summary["requests_done"] * 3584.0)
        self.assertGreater(summary["read_mib_done"], 0)
        self.assertNotIn("bytes_due", summary)
        self.assertNotIn("bytes_done", summary)
        mh.leak_check(summary, where="row")


if __name__ == "__main__":
    unittest.main()
