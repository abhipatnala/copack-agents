"""Freeze and wake cycles of one agent (benchmarks/freeze_cycles.py, experiment E-MEM-10).

Four things are shown here, each in the mock runtime:
  1. a run freezes and wakes one agent N times, and a row for each cycle holds
     the delta file's size, its pages, the pages equal to golden, the resident
     size after the wake and what the freeze wrote;
  2. the resident size of the woken VM stands beside that of a clone that was
     never frozen and did the same work;
  3. the counts are those that the delta file holds, and a woken mock VM
     reaches its old size;
  4. a run with no cycles is the density harness as it was.

RealPathTest uses the stand-in Firecracker of tests/test_mem_harness_second.py
and the real merge helper (make bin/merge_diff).
"""

from __future__ import annotations

import contextlib
import errno
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import density_stress
from benchmarks import freeze_cycles as fz
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from benchmarks.mem_modes import MOCK_PAGES, PAGE, MockGuest
from copack_agents.config import CoordinatorConfig, PathsConfig
from tests.test_mem_harness_common import FAKE_ENV, TEST_COMMIT, MockRun, env
from tests.test_mem_harness_second import FakeFirecracker

REPO = Path(__file__).resolve().parents[1]
TIER = 672
IDX = 16       # the number that the first cycle VM takes after a ramp of 16 VMs
NID = IDX + 1  # its agent id in the guest


def mock_coord(td: str, style: str = "copack", backend: str = "uffd",
               golden: bytes = b"\x00" * PAGE) -> mem_modes.HarnessCoordinator:
    """A coordinator on the mock runtime, as the density harness makes it."""
    w = Path(td) / "w"
    paths = PathsConfig(
        work_dir=str(w), snapshots_dir=str(w / "snapshots"), sockets_dir=str(w / "sockets"),
        logs_dir=str(w / "logs"), golden_dir=str(w / "golden"), kv_dir=str(w / "kv"),
        diff_ring_path=str(Path(td) / "diff.slot"), io_gate_path=str(Path(td) / "gate.shm"),
        phase_map_path=str(Path(td) / "phases.json"), bin_dir=str(REPO / "bin"),
    )
    cfg = CoordinatorConfig(backend=backend, cgroup_name="bench_cyc_t", memory_max_mb=1024,
                            guest_mem_mb=TIER, enable_io_gate=False, paths=paths)
    coord = mem_modes.HarnessCoordinator(cfg, mock_runtime=True, style=style)
    gdir = w / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "mem.golden").write_bytes(golden)
    (gdir / "vmstate.golden").write_bytes(b"MOCK_VMSTATE")
    coord.register_golden_snapshot(TIER, gdir / "vmstate.golden", gdir / "mem.golden")
    return coord


def cycles_on(coord: Any, workload: str = "calib_c", mode: str = "V2_uffd_noswap") -> fz.Cycles:
    return fz.Cycles(coord, workload, mh.RunsWriter("", "DRY"), "run-1", mode)


def first_turn(nid: int, idx: int) -> MockGuest:
    """A guest of the test's own that has done the first turn of the C workload."""
    g = MockGuest(nid)
    g.handle(f"SET_AGENT {nid}")
    g.handle(f"TOUCH 36.5 uniform {10000 + idx} 0")
    return g


def work(g: MockGuest, idx: int, cycle: int) -> MockGuest:
    g.handle(f"TOUCH 4.0 uniform {60000 + idx + 4096 * cycle} 0")
    return g


def replay(nid: int, idx: int, cycles_done: int) -> MockGuest:
    """The guest's pages after the first turn and the work of `cycles_done` cycles."""
    g = first_turn(nid, idx)
    for c in range(1, cycles_done + 1):
        work(g, idx, c)
    return g


class CycleRun(MockRun):
    """One mock run through the cycles' own command line."""

    def __init__(self, tmp: str, cycles: int, agents: int = 1, *extra: str, **kw: Any) -> None:
        super().__init__(tmp, *extra, **kw)
        self.cycle_argv = ["--cycles", str(cycles), "--cycle-agents", str(agents)]

    def run(self, **env_values: str | None) -> "CycleRun":
        buf = io.StringIO()
        base = {**FAKE_ENV, "COPACK_RAW_DIR": str(self.tmp / "raw"),
                "COPACK_COMMIT": TEST_COMMIT, "COPACK_PATCH_SHA": ""}
        with env(**{**base, **env_values}), contextlib.redirect_stdout(buf), \
                mock.patch.object(density_stress, "REPO_DIR", self.tmp / "no-git"):
            self.rc = fz.main(self.cycle_argv + self.argv)
        self.stdout = buf.getvalue()
        return self

    def cycle_rows(self) -> list[dict[str, Any]]:
        return self.jsonl(fz.ROWS_FILE)


# --- 1. A run freezes and wakes one agent N times ------------------------------------------


class CycleRowsTest(unittest.TestCase):
    def test_a_run_freezes_and_wakes_one_agent_n_times(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = CycleRun(td, 3, 2, max_vms=16, memory_max_mb=5120).run()
            self.assertEqual(run.rc, 0, run.stdout)
            rows = run.cycle_rows()
            density = run.jsonl("density.jsonl")
        self.assertEqual([(r["agent"], r["cycle"]) for r in rows],
                         [("w0000", 1), ("w0000", 2), ("w0000", 3),
                          ("w0001", 1), ("w0001", 2), ("w0001", 3)])
        self.assertEqual(len(density), 1)
        self.assertEqual(density[0]["end_cause"], "target_reached")
        for row in rows:
            self.assertEqual(row["schema"], fz.SCHEMA)
            self.assertEqual(row["run_id"], density[0]["run_id"])  # the side file joins the row
            self.assertEqual((row["mode"], row["workload"], row["cycles"]),
                             ("V2_uffd_noswap", "calib_c", 3))
            self.assertEqual(row["wake_kind"], "thaw")  # every cycle is a freeze and a wake
            self.assertEqual(row["written_exact"], 1)
            for key in ("delta_kb", "delta_pages", "written_kb", "rss_wake_kb", "rss_cmd_kb",
                        "rss_work_kb", "clone_rss_work_kb"):
                self.assertIsInstance(row[key], int, key)
                self.assertGreater(row[key], 0, key)
            self.assertIsInstance(row["delta_eq_golden"], int)
            self.assertEqual(row["clone"], "n" + row["agent"][1:])

    def test_the_delta_grows_over_the_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = mock_coord(td)
            try:
                rows = cycles_on(coord).run(5, 1, IDX)
            finally:
                coord.stop()
        pages = [r["delta_pages"] for r in rows]
        self.assertEqual(pages, sorted(set(pages)))  # more pages in each cycle
        sizes = [r["delta_kb"] for r in rows]
        self.assertEqual(sizes, sorted(sizes))
        # The first freeze writes the first turn; a later one only its cycle's pages.
        self.assertGreater(rows[0]["written_kb"], rows[1]["written_kb"])

    def test_each_freeze_and_wake_is_the_cycles_own(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = mock_coord(td)
            frozen: list[str] = []
            real_freeze = coord._freeze_vm
            coord._freeze_vm = lambda rec: (frozen.append(rec.agent_id), real_freeze(rec))[1]  # type: ignore[method-assign]
            try:
                cycles_on(coord).run(4, 1, IDX)
                stats = coord.stats
                self.assertEqual(frozen, ["w0000"] * 4)  # the clone is never frozen
                self.assertEqual((stats.forks, stats.restores, stats.freezes), (2, 4, 4))
                # Both VMs of the pair have gone when the pair ends.
                self.assertEqual([coord._agents[a].state.value for a in ("w0000", "n0000")],
                                 ["COLD", "COLD"])
                self.assertEqual(coord._guests, {})
            finally:
                coord.stop()

    def test_the_python_workload_and_the_other_two_modes(self) -> None:
        for mode, workload in (("V2_smart_uffd_noswap", "py314"), ("V2_keepalive_noswap", "py314"),
                               ("V2_keepalive_noswap", "calib_c")):
            with self.subTest(mode=mode, workload=workload), tempfile.TemporaryDirectory() as td:
                run = CycleRun(td, 2, 1, modes=(mode,), max_vms=16, memory_max_mb=5120,
                               workload=workload).run()
                self.assertEqual(run.rc, 0, run.stdout)
                rows = run.cycle_rows()
                self.assertEqual([(r["cycle"], r["wake_kind"], r["mode"]) for r in rows],
                                 [(1, "thaw", mode), (2, "thaw", mode)])
                for row in rows:
                    self.assertEqual(row["guest_ever_dirty"], row["delta_pages"])
                    self.assertEqual(row["clone_rss_work_kb"], row["rss_work_kb"])


# --- 2 and 3. The counts of the delta file, and the sizes of the two VMs ------------------


class DeltaCountsTest(unittest.TestCase):
    N = 4

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        # Five pages of the last delta are given the same content in the golden file.
        final = replay(NID, IDX, self.N - 1)
        self.same = {i: final.page_gen[i] for i in sorted(final.page_gen)[:5]}
        golden = bytearray(b"\x07" * (MOCK_PAGES * PAGE))
        for i, gen in self.same.items():
            golden[i * PAGE:(i + 1) * PAGE] = MockGuest.page_bytes(NID, i, gen)
        self.golden = bytes(golden)
        self.coord = mock_coord(self.td.name, golden=self.golden)
        self.addCleanup(self.coord.stop)
        self.rows = cycles_on(self.coord).run(self.N, 1, IDX)
        self.snap = Path(self.td.name) / "w" / "snapshots" / "w0000"

    def test_the_mock_guest_reports_the_counts_that_the_delta_file_holds(self) -> None:
        self.assertEqual(len(self.rows), self.N)
        for cycle, row in enumerate(self.rows, 1):
            held = replay(NID, IDX, cycle - 1)  # what the freeze of this cycle saved
            self.assertEqual(row["delta_pages"], len(held.page_gen))
            self.assertEqual(row["guest_ever_dirty"], len(held.page_gen))
            self.assertEqual(row["delta_eq_golden"],
                             sum(1 for i, gen in self.same.items() if held.page_gen.get(i) == gen))
        self.assertEqual(self.rows[-1]["delta_eq_golden"], 5)

    def test_the_counts_are_those_of_a_plain_read_of_the_files(self) -> None:
        final = replay(NID, IDX, self.N - 1)
        delta = (self.snap / "mem.delta").read_bytes()
        bitmap = (self.snap / "dirty.bm").read_bytes()
        in_bitmap = [p for p in range(MOCK_PAGES) if bitmap[p // 8] >> (p % 8) & 1]
        self.assertEqual(in_bitmap, sorted(final.page_gen))
        for i, gen in final.page_gen.items():  # the file holds each page's last content
            self.assertEqual(delta[i * PAGE:(i + 1) * PAGE], MockGuest.page_bytes(NID, i, gen))
        equal = sum(1 for p in in_bitmap
                    if delta[p * PAGE:(p + 1) * PAGE] == self.golden[p * PAGE:(p + 1) * PAGE])
        last = self.rows[-1]
        self.assertEqual((last["delta_pages"], last["delta_eq_golden"]), (len(in_bitmap), equal))
        self.assertEqual(last["delta_kb"], os.stat(self.snap / "mem.delta").st_blocks * 512 // 1024)

    def test_the_bytes_written_are_the_pages_that_the_freeze_saved(self) -> None:
        # Freeze 1 saves the first turn. Freeze c saves what cycle c - 1 wrote.
        self.assertEqual(self.rows[0]["written_kb"], 4 * len(first_turn(NID, IDX).page_gen))
        for cycle in range(2, self.N + 1):
            g = replay(NID, IDX, cycle - 2)
            g.ram_pages.clear()
            work(g, IDX, cycle - 1)
            self.assertEqual(self.rows[cycle - 1]["written_kb"], 4 * len(g.ram_pages))

    def test_a_woken_mock_vm_reaches_its_old_size(self) -> None:
        for cycle, row in enumerate(self.rows, 1):
            old = fz.MOCK_BASE_KB + 4 * len(replay(NID, IDX, cycle - 1).page_gen)
            self.assertEqual(row["rss_before_kb"], old)
            self.assertEqual(row["rss_wake_kb"], fz.MOCK_BASE_KB)  # nothing is in memory yet
            self.assertLess(row["rss_wake_kb"], old)
            self.assertEqual(row["rss_cmd_kb"], old)  # the check read every page back
            self.assertGreater(row["rss_work_kb"], old)

    def test_the_woken_vm_stands_beside_a_clone_that_was_never_frozen(self) -> None:
        for cycle, row in enumerate(self.rows, 1):
            same_work = fz.MOCK_BASE_KB + 4 * len(replay(NID, IDX, cycle).page_gen)
            self.assertEqual(row["clone"], "n0000")
            self.assertEqual(row["clone_rss_work_kb"], same_work)
            self.assertEqual(row["rss_work_kb"], same_work)
            self.assertEqual(row["clone_rss_cmd_kb"], row["rss_cmd_kb"])


class ReaderTest(unittest.TestCase):
    def files(self, td: str) -> tuple[Path, Path, Path]:
        """A delta of pages 1, 2, 3, 300 and 5000; pages 2 and 5000 equal golden."""
        d, b, g = (Path(td) / n for n in ("mem.delta", "dirty.bm", "mem.golden"))
        g.write_bytes(b"G" * (6000 * PAGE))
        bitmap = bytearray(6000 // 8)
        with d.open("wb") as f:
            for page in (1, 2, 3, 300, 5000):
                bitmap[page // 8] |= 1 << (page % 8)
                f.seek(page * PAGE)
                f.write((b"G" if page in (2, 5000) else b"D") * PAGE)
        b.write_bytes(bytes(bitmap))
        return d, b, g

    def test_pages_and_pages_equal_to_golden(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, b, g = self.files(td)
            self.assertEqual(fz.bitmap_pages(b), [1, 2, 3, 300, 5000])
            self.assertEqual(list(fz._runs([1, 2, 3, 300, 5000])), [(1, 3), (300, 1), (5000, 1)])
            got = fz.delta_counts(d, b, g)
            self.assertEqual((got["delta_pages"], got["delta_eq_golden"]), (5, 2))
            self.assertEqual(got["delta_kb"], os.stat(d).st_blocks * 512 // 1024)

    def test_a_long_run_is_read_in_parts(self) -> None:
        pages = list(range(10, 10 + 2 * fz.RUN_PAGES + 7))
        runs = list(fz._runs(pages))
        self.assertEqual(sum(n for _, n in runs), len(pages))
        self.assertLessEqual(max(n for _, n in runs), fz.RUN_PAGES)

    def test_a_page_past_the_end_of_the_golden_file_is_not_equal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, b, g = self.files(td)
            g.write_bytes(b"G" * (4 * PAGE))  # page 5000 has no golden page now
            self.assertEqual(fz.delta_counts(d, b, g)["delta_eq_golden"], 1)
            # A bit for a page that is past the end of both files: nothing equals nothing.
            bitmap = bytearray(b.read_bytes())
            bitmap[5990 // 8] |= 1 << (5990 % 8)
            b.write_bytes(bytes(bitmap))
            got = fz.delta_counts(d, b, g)
            self.assertEqual((got["delta_pages"], got["delta_eq_golden"]), (6, 1))

    def test_a_file_system_without_o_direct_is_read_through_the_page_cache(self) -> None:
        real_open, real_preadv = os.open, os.preadv
        with tempfile.TemporaryDirectory() as td:
            d, b, g = self.files(td)
            want = fz.delta_counts(d, b, g)

            def no_direct(path: Any, flags: int, *a: Any, **k: Any) -> int:
                if flags & os.O_DIRECT:
                    raise OSError(errno.EINVAL, "Invalid argument")
                return real_open(path, flags, *a, **k)

            with mock.patch.object(fz.os, "open", no_direct):
                self.assertEqual(fz.delta_counts(d, b, g), want)

            # A file system that takes the flag at the open and refuses the read.
            refused: list[int] = []

            def first_read_fails(fd: int, bufs: Any, off: int) -> int:
                if not refused:
                    refused.append(fd)
                    raise OSError(errno.EINVAL, "Invalid argument")
                return real_preadv(fd, bufs, off)

            with mock.patch.object(fz.os, "preadv", first_read_fails):
                reader = fz._Pages(d)
                was_direct = reader.direct
                try:
                    self.assertEqual(reader.read(1, 1), b"D" * PAGE)
                    self.assertFalse(reader.direct)
                finally:
                    reader.close()
            if not was_direct:
                self.skipTest("this file system refuses O_DIRECT at the open")


class RssTest(unittest.TestCase):
    STATUS = "Name:\tfirecracker\nVmRSS:\t   81234 kB\nRssAnon:\t   70000 kB\n" \
             "RssFile:\t   11000 kB\nRssShmem:\t     234 kB\nThreads:\t3\n"

    def test_the_resident_size_and_its_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "77").mkdir()
            (Path(td) / "77" / "status").write_text(self.STATUS, encoding="utf-8")
            self.assertEqual(fz.proc_rss_kb(77, td), {"rss_kb": 81234, "rss_anon_kb": 70000,
                                                      "rss_file_kb": 11000, "rss_shmem_kb": 234})

    def test_a_process_that_cannot_be_read_is_an_error_and_not_0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError, "no resident size for process 78"):
                fz.proc_rss_kb(78, td)
            (Path(td) / "79").mkdir()
            (Path(td) / "79" / "status").write_text("Name:\tkthreadd\nThreads:\t1\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "no VmRSS"):
                fz.proc_rss_kb(79, td)

    def test_this_process_has_a_resident_size(self) -> None:
        self.assertGreater(fz.proc_rss_kb(os.getpid())["rss_kb"], 0)


# --- The real freeze path, against the stand-in Firecracker --------------------------------


class RealPathTest(unittest.TestCase):
    def cycle_twice(self, smart: bool) -> list[dict[str, int]]:
        """Two freezes of one VM. The page that the second freeze finds dirty
        has the content of its golden page."""
        out: list[dict[str, int]] = []
        with tempfile.TemporaryDirectory() as td, FakeFirecracker(self, td, "copack", "uffd") as fc:
            fc.coord.cfg.smart_mode = smart
            fc.dirty_page = lambda n: (4 + n, (b"G" if n == 2 else bytes([ord("C") + n])) * PAGE)  # type: ignore[method-assign]
            cyc = cycles_on(fc.coord)
            for n in (1, 2):
                fc.coord.acquire_hot("a0000", timeout_s=10.0)
                self.assertEqual(fc.coord.last_wake()["kind"], "fork" if n == 1 else "thaw")
                # The VM's process is a sleeping process here; it has a resident size.
                self.assertGreater(cyc.rss_kb("a0000")["rss_kb"], 0)
                frz = cyc.freeze("a0000")
                fc.coord.release_after_turn("a0000")
                self.assertEqual(fc.rec.state.value, "FROZEN")
                self.assertEqual(fc.alive(), 0)
                held = fz.delta_counts(fc.rec.mem_delta_path, fc.rec.dirty_bm_path, fc.golden)
                out.append({**frz, **held})
            self.assertEqual((fc.coord.stats.freezes, fc.coord.stats.errors), (2, 0))
        return out

    def test_a_delta_page_that_equals_golden_is_counted(self) -> None:
        one, two = self.cycle_twice(smart=False)
        self.assertEqual((one["delta_pages"], one["delta_eq_golden"]), (1, 0))
        self.assertEqual((two["delta_pages"], two["delta_eq_golden"]), (2, 1))
        self.assertEqual([(r["written_kb"], r["written_exact"]) for r in (one, two)], [(4, 1), (4, 1)])

    def test_the_page_fingerprint_keeps_that_page_out_of_the_delta(self) -> None:
        one, two = self.cycle_twice(smart=True)
        self.assertEqual((one["delta_pages"], one["delta_eq_golden"]), (1, 0))
        self.assertEqual((two["delta_pages"], two["delta_eq_golden"]), (1, 0))
        self.assertEqual([r["written_kb"] for r in (one, two)], [4, 0])

    def test_a_freeze_of_another_vm_in_the_same_moment_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as td, FakeFirecracker(self, td, "copack", "uffd") as fc:
            fc.coord.acquire_hot("a0000", timeout_s=10.0)
            real_freeze = fc.coord._freeze_vm

            def with_another(rec: Any) -> None:
                real_freeze(rec)
                fc.coord.stats.diffs_merged += 1  # the reaper froze another VM meanwhile
                fc.coord.stats.diff_bytes_merged += 8192

            fc.coord._freeze_vm = with_another  # type: ignore[method-assign]
            frz = cycles_on(fc.coord).freeze("a0000")
            fc.coord.release_after_turn("a0000")
            self.assertEqual((frz["written_kb"], frz["written_exact"]), (12, 0))


class ReserveStepsTest(unittest.TestCase):
    """With the admission reserve the coordinator has two steps around a freeze in its reclaim
    step: it notes the VM's size before, and drops the VM's reservation after.
    A freeze of the cycles takes both when the coordinator has them."""

    def steps(self, reserve: bool) -> list[str]:
        log: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            coord = mock_coord(td)
            real_freeze = coord._freeze_vm
            coord._note_size_at_freeze_unlocked = lambda rec: log.append(f"note {rec.agent_id} {rec.state.value}")  # type: ignore[attr-defined]
            coord._drop_reservation_unlocked = lambda rec: log.append(f"drop {rec.agent_id} {rec.state.value}")  # type: ignore[attr-defined]
            coord._freeze_vm = lambda rec: (log.append("freeze"), real_freeze(rec))[1]  # type: ignore[method-assign]
            coord.admission_reserve = reserve  # type: ignore[attr-defined]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    cycles_on(coord).run(1, 1, IDX)
            finally:
                coord.stop()
        return log

    # The coordinator with the admission reserve takes the two steps in its own
    # freeze as well, and drops a reservation when a VM ends. So the list holds
    # more calls than the cycle's own, and the tests look at the order around
    # the freeze.

    def test_the_size_is_noted_before_the_freeze_and_the_reservation_dropped_after(self) -> None:
        log = self.steps(True)
        self.assertEqual(log[:2], ["note w0000 HOT", "freeze"])
        self.assertIn("drop w0000 HOT", log[2:])

    def test_with_the_reserve_off_only_the_drop_is_made(self) -> None:
        log = self.steps(False)
        self.assertEqual(log[0], "freeze")
        self.assertNotIn("note w0000 HOT", log)
        self.assertIn("drop w0000 HOT", log[1:])


# --- Errors, and the command line --------------------------------------------------------


class ErrorTest(unittest.TestCase):
    def test_a_check_that_fails_ends_the_pair_and_both_vms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = mock_coord(td)
            real_cmd = coord.run_guest_cmd

            def bad_after_wake(aid: str, cmd: str, timeout_s: float = 60.0) -> str:
                return "FAIL 3" if cmd.startswith("VERIFY") and aid == "w0000" else real_cmd(aid, cmd, timeout_s)

            coord.run_guest_cmd = bad_after_wake  # type: ignore[method-assign]
            cyc = cycles_on(coord)
            try:
                with self.assertRaisesRegex(RuntimeError, "VERIFY failed for w0000: FAIL 3"):
                    cyc.run(3, 1, IDX)
                self.assertEqual(cyc.rows, [])
                self.assertEqual([coord._agents[a].state.value for a in ("w0000", "n0000")],
                                 ["COLD", "COLD"])
            finally:
                coord.stop()

    def test_a_failed_cycle_fails_the_run_and_the_row_is_written(self) -> None:
        def bad(self: fz.Cycles, aid: str, idx: int) -> None:
            raise RuntimeError(f"VERIFY failed for {aid}: FAIL 3")

        with tempfile.TemporaryDirectory() as td, mock.patch.object(fz.Cycles, "_verify", bad):
            run = CycleRun(td, 2, 1, max_vms=16, memory_max_mb=5120).run()
            rows = run.jsonl("density.jsonl")
            self.assertEqual(run.rc, 1)
            self.assertEqual(run.cycle_rows(), [])
        self.assertEqual([r["end_cause"] for r in rows], ["sweep_failed"])
        self.assertIn("VERIFY failed for w0000", rows[0]["status"])

    def test_no_cycle_runs_after_a_ramp_that_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td, fz.planned(fz.Plan(3, 1)):
            coord = mock_coord(td)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    got = fz.after_ramp(coord, "calib_c", 16, mh.RunsWriter("", "DRY"), "r", "m", ok=False)
                self.assertEqual((got, coord.stats.forks), ([], 0))
                self.assertIn("not run", buf.getvalue())
                with self.assertRaisesRegex(ValueError, "no coordinator"):
                    fz.after_ramp(None, "calib_c", 16, mh.RunsWriter("", "DRY"), "r", "S0_noswap_golden")
            finally:
                coord.stop()

    def test_a_stop_signal_ends_the_cycles_between_two_cycles(self) -> None:
        import threading

        stop = threading.Event()
        with tempfile.TemporaryDirectory() as td:
            coord = mock_coord(td)
            cyc = fz.Cycles(coord, "calib_c", mh.RunsWriter("", "DRY"), "r", "m", stop=stop)
            real_work = cyc._work

            def work_then_stop(aid: str, idx: int, cycle: int) -> None:
                real_work(aid, idx, cycle)
                if aid == "n0000" and cycle == 2:
                    stop.set()

            cyc._work = work_then_stop  # type: ignore[method-assign]
            try:
                rows = cyc.run(5, 3, IDX)
                self.assertEqual([(r["agent"], r["cycle"]) for r in rows], [("w0000", 1), ("w0000", 2)])
                self.assertEqual(coord._guests, {})
            finally:
                coord.stop()


class CommandLineTest(unittest.TestCase):
    def test_a_mode_with_no_layered_delta_is_refused_before_anything_starts(self) -> None:
        for mode in ("S0_noswap_golden", "S1_swap_8g_golden", "V2_file_noswap",
                     "V2_fullsnap_noswap", "V2_teardown_noswap"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                run = CycleRun(td, 2, 1, modes=("V2_uffd_noswap", mode))
                with self.assertRaisesRegex(ValueError, "keeps no layered delta file"):
                    run.run()
                self.assertEqual(sorted(p.name for p in Path(td).iterdir()), [])
        for mode in ("V2_uffd_noswap", "V2_smart_uffd_noswap", "V2_keepalive_noswap"):
            self.assertEqual(fz.check_mode(mode), mode)

    def test_the_counts_have_a_range(self) -> None:
        for cycles, agents, text in ((0, 1, "--cycles must be 1 to 1000"),
                                     (1001, 1, "--cycles must be 1 to 1000"),
                                     (2, 0, "--cycle-agents must be 1 to 256"),
                                     (2, 257, "--cycle-agents must be 1 to 256")):
            with self.subTest(cycles=cycles, agents=agents), tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(ValueError, text):
                    CycleRun(td, cycles, agents).run()
                self.assertEqual(sorted(p.name for p in Path(td).iterdir()), [])

    def test_check_only_starts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = CycleRun(td, 2, 1, "--check-only").run()
            self.assertEqual(run.rc, 0)
            self.assertIn("check-only: every check passed", run.stdout)
            self.assertEqual(run.cycle_rows(), [])
            self.assertFalse((Path(td) / "work").exists())

    def test_as_a_module_the_cycles_run(self) -> None:
        """`python3 -m benchmarks.freeze_cycles`: the plan reaches the density
        harness, which imports this file under its package name."""
        with tempfile.TemporaryDirectory() as td:
            argv = [sys.executable, "-m", "benchmarks.freeze_cycles", "--cycles", "2",
                    "--runtime", "mock", "--modes", "V2_uffd_noswap", "--max-vms", "16",
                    "--work-dir", str(Path(td) / "work"), "--nvme-mount", td,
                    "--out-csv", str(Path(td) / "out" / "density.csv"), "--runs-dir", ""]
            res = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, timeout=120,
                                 env={**os.environ, **FAKE_ENV, "COPACK_RAW_DIR": str(Path(td) / "raw")})
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[cycles/V2_uffd_noswap] w0000: 2 cycle(s)", res.stdout)


# --- 4. A run with no cycles is the density harness as it was -----------------------------


class NoCyclesTest(unittest.TestCase):
    def test_a_plain_density_run_makes_no_cycle_vm_and_no_side_file(self) -> None:
        seen: list[str] = []
        real_register = mem_modes.HarnessCoordinator.register_agent

        def register(self: Any, agent_id: str, *a: Any, **k: Any) -> Any:
            seen.append(agent_id)
            return real_register(self, agent_id, *a, **k)

        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2, \
                mock.patch.object(mem_modes.HarnessCoordinator, "register_agent", register):
            with_cycles = CycleRun(t1, 2, 1, max_vms=16, memory_max_mb=5120).run()
            self.assertEqual(len(with_cycles.cycle_rows()), 2)
            self.assertEqual(seen[-2:], ["w0000", "n0000"])
            del seen[:]
            # The plan ends with the run that had it: the next run in this process is plain.
            self.assertEqual(fz.plan(), fz.Plan())
            plain = MockRun(t2, max_vms=16, memory_max_mb=5120).run()
            self.assertEqual(plain.rc, 0)
            self.assertEqual(plain.jsonl(fz.ROWS_FILE), [])
            self.assertEqual(seen, [f"a{i:04d}" for i in range(16)])
            self.assertNotIn("[cycles/", plain.stdout)
            # The density row of the run with cycles has the columns of the plain run's.
            a, b = with_cycles.jsonl("density.jsonl")[0], plain.jsonl("density.jsonl")[0]
            self.assertEqual(list(a), list(b))
            for key in ("mode", "n_ok", "status", "live_vms", "frozen_vms", "end_cause", "density",
                        "cell_extra", "workload_id", "fleet_n"):
                self.assertEqual(a[key], b[key], key)

    def test_the_density_harness_has_the_one_call_and_no_new_option(self) -> None:
        source = (REPO / "benchmarks" / "density_stress.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("freeze_cycles."), 2)  # the file's name in a comment, the call
        self.assertEqual(source.count("freeze_cycles.after_ramp("), 1)
        options = {a.dest for a in density_stress.build_arg_parser()._actions}
        self.assertFalse({"cycles", "cycle_agents"} & options)


if __name__ == "__main__":
    unittest.main()
