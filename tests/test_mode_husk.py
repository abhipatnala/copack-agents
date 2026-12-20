"""The husk mode (benchmarks/mode_husk.py) and its probe (benchmarks/husk_probe.py).

The husk control: a parked VM keeps its process, and no guest memory is mapped.
No KVM is needed. The coordinator's own freeze and load run against
tests/fake_firecracker.py, the real uffd_daemon and the real merge_diff, and the
mode's park hook is called from the harness's coordinator, at its own place.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import SCRATCH, image, require_binaries, short_link  # noqa: E402
from test_freeze_crash_safe import AGENT, new_snapshot  # noqa: E402
from test_resume_vm_keyword import N, Fixture, loads_in, resumes_in  # noqa: E402

from benchmarks import density_stress, husk_probe, mem_modes  # noqa: E402
from benchmarks import mem_harness as mh  # noqa: E402
from copack_agents.fc_coordinator import FCCoordinator, VMState  # noqa: E402
from tests import test_mem_harness_seam as seam  # noqa: E402
from tests.test_mem_harness_common import FAKE_ENV, TEST_COMMIT, MockRun, env  # noqa: E402

MODE = "husk_uffd"               # the mode's name on the command line and in the rows
GUEST_KIB = N * 4                # the fake VM's guest memory
GEN2 = [(2, [5, 6]), (3, [6, 7])]  # the snapshot after the freeze: the fake dirtied pages 6 and 7

husk: Any = None  # the module of the mode file, as the harness loads it
_patches: list[Any] = []


def setUpModule() -> None:
    """Load the mode files as a run does. The registry is put back after these
    tests, so that the tests of the registry itself find it as a new process does."""
    global husk
    _patches.extend([
        mock.patch.dict(mh.MODE_HOOKS),
        mock.patch.object(mh, "_mode_files_loaded", False),
        mock.patch.dict(mh._mode_file_errors),
    ])
    for p in _patches:
        p.start()
    base = mh.base_mode(MODE)  # the harness's own way to find a mode by its name
    assert base == "V2_uffd_noswap", base
    husk = sys.modules[mh.MODE_HOOKS[MODE].__module__]


def tearDownModule() -> None:
    for p in reversed(_patches):
        p.stop()
    _patches.clear()
    sys.modules.pop("benchmarks.mode_husk", None)
    SCRATCH.finish()


class LiveVm:
    """A live fake VM on the harness's coordinator, with the husk mode wired as a run wires it."""

    def __init__(self, d: Path, short: Path, fake: str = "") -> None:
        # The fixture of the keyword's tests, with the harness's coordinator class.
        with mock.patch("copack_agents.fc_coordinator.FCCoordinator", mem_modes.HarnessCoordinator):
            self.fx = Fixture(d, short, dirty="3:6,7")
        self.coord, self.rec, self.log, self.out = self.fx.coord, self.fx.rec, self.fx.log, self.fx.out
        assert isinstance(self.coord, mem_modes.HarnessCoordinator)
        if fake:  # another fake Firecracker, with the fixture's arguments
            rec = self.rec
            self.coord._spawn_firecracker = lambda sock_dir, api_sock: subprocess.Popen(
                [sys.executable, fake, str(api_sock), str(rec.vsock_path), str(self.log), str(N), str(self.out),
                 "--dirty", "3:6,7"])
        self.coord.cfg.guest_mem_mb = GUEST_KIB / 1024
        self.coord._restore_frozen(self.rec)  # the first wake: a plain load with a resume
        self.rec.state = VMState.HOT
        self.first_vm = self.rec.fc_proc
        self.out.unlink()  # what the first guest read; a guest that runs later writes it again
        # As density_stress.run_density_mode does for a mode on a scheduled base.
        self.mode = husk.HuskMode(d / "cg", "firecracker")
        self.hooks = mh.HookCalls(self.mode)
        self.mode.coordinator = self.coord
        self.coord.on_parked = lambda name, pid: self.hooks.call("parked", name, pid, d / "cg")

    def park(self) -> bool:
        """The reaper's freeze of this VM. The harness's coordinator calls the park hook at its end."""
        self.coord._pick_victim_unlocked = lambda emergency: (self.rec, "freeze")
        return self.coord._reclaim_one_victim(emergency=True)

    def wake(self) -> Any:
        """A re-wake as the harness does it: the coordinator's wake, then the hook before the VM's use."""
        got, _ = self.coord.acquire_hot(AGENT, timeout_s=20.0)
        self.hooks.call("before_rewake", AGENT, self.rec.fc_pid, self.mode.parent_cgroup)
        return got

    def close(self) -> None:
        self.fx.close()


def status_of(pid: int) -> dict[str, int]:
    """The test's own reading of /proc/<pid>/status: every field with a number."""
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if rest.split() and rest.split()[0].isdigit():
            out[key] = int(rest.split()[0])
    return out


class HuskOnTheFakeFirecracker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_a_parked_vm_keeps_a_process_and_no_fault_reaches_the_pager(self) -> None:
        with SCRATCH.case("husk_park") as d, short_link(d) as short:
            vm = LiveVm(d, short)
            coord, rec = vm.coord, vm.rec
            try:
                self.assertTrue(vm.park())
                self.assertEqual((vm.hooks.calls, vm.hooks.errors), (1, 0), vm.hooks.first_error)
                # The freeze ended the VM process, and the park hook started a new one.
                self.assertIsNotNone(vm.first_vm.poll())
                self.assertIsNot(rec.fc_proc, vm.first_vm)
                self.assertIsNone(rec.fc_proc.poll(), "the parked VM has a live process")
                self.assertIsNone(rec.uffd_proc.poll(), "and its pager")
                self.assertEqual((rec.state, rec.resume_pending), (VMState.FROZEN, True))
                self.assertEqual(coord.vm_counts(), {"live_vms": 0, "frozen_vms": 0, "parked_alive": 1})
                # It was loaded with no resume, and nothing was sent to it after that.
                self.assertEqual([b["resume_vm"] for b in loads_in(vm.log)], [True, False])
                self.assertEqual(resumes_in(vm.log), 0)
                self.assertFalse(vm.out.exists(), "the guest did not run: it read no page")
                self.assertFalse(rec.vsock_path.exists())
                # What /proc says of the parked process: all of the guest's memory is in a
                # mapping that userfaultfd serves, and none of it is mapped.
                reading = vm.mode.vms[AGENT]
                print(f"RESULT husk reading of the fake: {reading}", file=sys.stderr)
                self.assertEqual((reading["pid"], reading["guest_map_kib"], reading["guest_mapped_kib"]),
                                 (rec.fc_pid, GUEST_KIB, 0))
                self.assertEqual(husk.read_guest_map(rec.fc_pid), (GUEST_KIB, 0, 4), "and still none a moment later")
                # The park ends with no wake. The pager then says what it served: nothing.
                coord.destroy_agent(AGENT)
                pager = json.loads(rec.uffd_stats_path.read_text())
                served = {k: pager[k] for k in ("demand_faults", "prefetch_pages", "golden_pages", "delta_pages", "zero_pages")}
                print(f"RESULT pager of a husk that was never woken: {served}", file=sys.stderr)
                self.assertEqual(set(served.values()), {0}, "no fault reached the pager before a wake")
            finally:
                vm.close()

    def test_a_wake_sends_exactly_one_resume_and_the_vm_answers(self) -> None:
        with SCRATCH.case("husk_wake") as d, short_link(d) as short:
            vm = LiveVm(d, short)
            coord, rec = vm.coord, vm.rec
            try:
                self.assertTrue(vm.park())
                parked = rec.fc_proc
                got = vm.wake()
                self.assertEqual(resumes_in(vm.log), 1, "the wake sends exactly one resume")
                self.assertEqual([b["resume_vm"] for b in loads_in(vm.log)], [True, False], "and no load")
                self.assertIs(rec.fc_proc, parked, "the process that was parked is the one that runs")
                self.assertEqual((got.state, got.resume_pending), (VMState.HOT, False))
                self.assertEqual(coord.last_wake()["kind"], "thaw")  # its time is the row's thaw time
                # The VM answers, and its guest read the snapshot that the freeze wrote.
                self.assertEqual(coord.run_guest_cmd(AGENT, "PING", timeout_s=20.0), "PONG")
                self.assertEqual(vm.out.read_bytes(), image(N, 1, GEN2))
                cols = vm.mode.columns()
                self.assertEqual((cols["husk_parks"], cols["husk_reads"], cols["husk_unresumed_loads"],
                                  cols["husk_resumes_sent"], cols["husk_dead_wakes"]), (1, 1, 1, 1, 0))
                # The same reading of the running VM sees its guest memory: the fake guest
                # read every page. So a husk that mapped guest memory would not pass as one.
                size, mapped, _page = husk.read_guest_map(rec.fc_pid)
                self.assertEqual((size, mapped), (GUEST_KIB, GUEST_KIB))
                bad = dict(cols, husk_guest_mapped_kib_max=mapped)
                self.assertEqual(husk_probe.line(bad, 0),
                                 "HUSK_PROBE no: a parked VM maps more guest memory than the bound of 64 KiB; "
                                 "1 park(s), 1 read from /proc, guest memory mapped at most 256 KiB")
                coord.release_after_turn(AGENT)
                coord.acquire_hot(AGENT, timeout_s=20.0)  # a second wake, of the live VM
                self.assertEqual((len(loads_in(vm.log)), resumes_in(vm.log)), (2, 1), "a second wake sends nothing")
            finally:
                vm.close()

    def test_the_row_carries_what_proc_says_of_the_parked_vm(self) -> None:
        with SCRATCH.case("husk_row") as d, short_link(d) as short:
            vm = LiveVm(d, short)
            rec = vm.rec
            try:
                self.assertTrue(vm.park())
                cols = vm.hooks.columns()  # what the harness puts into the contract row
                self.assertEqual((cols["mode_hooks"], cols["hook_calls"], cols["hook_errors"],
                                  cols["husk_park_errors"]), (MODE, 1, 0, 0))
                self.assertEqual(cols["husk_vm_fields"],
                                 "name,pid,vm_rss_kib,vm_rss_anon_kib,vm_pte_kib,fdsize,guest_map_kib,"
                                 "guest_mapped_kib,pager_rss_kib,pager_pte_kib,guest_page_kib")
                self.assertEqual(len(cols["husk_vm_rows"]), 1)
                row = dict(zip(cols["husk_vm_fields"].split(","), cols["husk_vm_rows"][0]))
                print(f"RESULT husk row of the fake: {row}", file=sys.stderr)
                now, pager = status_of(rec.fc_pid), status_of(rec.uffd_pid)
                self.assertEqual((row["name"], row["pid"]), (AGENT, rec.fc_pid))
                # The paused process does nothing, so /proc says now what the hook read.
                self.assertEqual((row["vm_pte_kib"], row["fdsize"]), (now["VmPTE"], now["FDSize"]))
                self.assertGreater(row["vm_rss_kib"], 0)
                self.assertTrue(0 < row["vm_rss_anon_kib"] <= row["vm_rss_kib"])
                self.assertEqual((row["guest_map_kib"], row["guest_mapped_kib"], row["guest_page_kib"]),
                                 (GUEST_KIB, 0, 4))
                self.assertEqual((cols["husk_mapped_bound_kib"], cols["husk_guest_page_kib_max"]), (64, 4))
                self.assertGreater(row["pager_rss_kib"], 0)
                self.assertEqual(row["pager_pte_kib"], pager["VmPTE"])
                self.assertEqual((cols["husk_vms_read"], cols["husk_guest_mem_kib"], cols["husk_guest_map_kib_min"],
                                  cols["husk_guest_mapped_kib_max"]), (1, GUEST_KIB, GUEST_KIB, 0))
                self.assertEqual((cols["husk_vm_pte_kib_max"], cols["husk_fdsize_max"]), (now["VmPTE"], now["FDSize"]))
                mh.leak_check(cols)  # the row file takes it
                # The probe's answer from this reading.
                line = husk_probe.line(vm.mode.columns(), 0)
                print(f"RESULT {line}", file=sys.stderr)
                self.assertTrue(line.startswith(f"HUSK_PROBE yes: 1 park(s), 1 read from /proc, guest memory mapped "
                                                f"at most 0 KiB of {GUEST_KIB} KiB, the bound is 64 KiB;"), line)
            finally:
                vm.close()

    def test_a_load_that_touches_one_guest_page_is_inside_the_bound(self) -> None:
        with SCRATCH.case("husk_touch") as d, short_link(d) as short:
            # This fake reads one guest page in a load with no resume, as a host's KVM clock can.
            vm = LiveVm(d, short, fake=str(Path(__file__).resolve().parent / "fake_firecracker_touching.py"))
            try:
                self.assertTrue(vm.park())
                self.assertEqual((vm.hooks.calls, vm.hooks.errors), (1, 0), vm.hooks.first_error)
                cols = vm.mode.columns()
                row = dict(zip(cols["husk_vm_fields"].split(","), cols["husk_vm_rows"][0]))
                # The row keeps the number for the VM, and the largest of the cell.
                self.assertEqual((row["guest_map_kib"], row["guest_mapped_kib"]), (GUEST_KIB, 4))
                self.assertEqual((cols["husk_guest_mapped_kib_max"], cols["husk_mapped_bound_kib"]), (4, 64))
                line = husk_probe.line(cols, 0)
                print(f"RESULT one page touched: {line}", file=sys.stderr)
                self.assertTrue(line.startswith(f"HUSK_PROBE yes: 1 park(s), 1 read from /proc, guest memory mapped "
                                                f"at most 4 KiB of {GUEST_KIB} KiB, the bound is 64 KiB;"), line)
                # The verdict takes the bound from the row. With a bound of 0 the same reading is a no.
                self.assertEqual(husk_probe.line(dict(cols, husk_mapped_bound_kib=0), 0),
                                 "HUSK_PROBE no: a parked VM maps more guest memory than the bound of 0 KiB; "
                                 "1 park(s), 1 read from /proc, guest memory mapped at most 4 KiB")
            finally:
                vm.close()

    def test_a_wake_of_a_husk_that_died_is_counted(self) -> None:
        with SCRATCH.case("husk_died") as d, short_link(d) as short:
            vm = LiveVm(d, short)
            coord, rec = vm.coord, vm.rec
            try:
                self.assertTrue(vm.park())
                parked = rec.fc_proc
                parked.kill()  # this test's own process, through its Popen object
                parked.wait(timeout=5)
                got = vm.wake()
                # The wake found no process to resume. It loaded the snapshot again.
                self.assertEqual(([b["resume_vm"] for b in loads_in(vm.log)], resumes_in(vm.log)),
                                 ([True, False, True], 0))
                self.assertEqual(got.state, VMState.HOT)
                self.assertEqual(vm.out.read_bytes(), image(N, 1, GEN2))
                cols = vm.hooks.columns()
                self.assertEqual((cols["husk_dead_wakes"], cols["husk_parks"], cols["husk_unresumed_loads"],
                                  cols["husk_resumes_sent"], cols["hook_errors"]), (1, 1, 1, 0, 0))
                # A second park and a wake of the live husk do not add to the count.
                coord.release_after_turn(AGENT)
                self.assertTrue(vm.park())
                vm.wake()
                cols = vm.mode.columns()
                self.assertEqual((cols["husk_dead_wakes"], cols["husk_parks"], cols["husk_resumes_sent"]), (1, 2, 1))
            finally:
                vm.close()


class TheCoordinatorsSide(unittest.TestCase):
    """The mode makes one private call of the coordinator. These fail when that side changes."""

    def test_the_keyword_that_the_mode_calls(self) -> None:
        param = inspect.signature(FCCoordinator._restore_frozen).parameters["resume_vm"]
        self.assertEqual((param.kind, param.default), (inspect.Parameter.KEYWORD_ONLY, True))

    def test_a_load_with_no_resume_and_the_one_resume_of_the_wake(self) -> None:
        with SCRATCH.case("husk_keyword") as d:
            coord, rec, _golden, _vm0 = new_snapshot(d, N)  # the stand-in runtime
            rec.state, rec.has_snapshot = VMState.FROZEN, True
            husk.load_unresumed(coord, rec)
            self.assertEqual((rec.resume_pending, rec.state), (True, VMState.FROZEN))
            self.assertEqual((coord.stats.unresumed_loads, coord.stats.resumes_sent, coord.stats.restores), (1, 0, 0))
            coord.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((rec.resume_pending, rec.state), (False, VMState.HOT))
            self.assertEqual((coord.stats.unresumed_loads, coord.stats.resumes_sent, coord.stats.restores), (1, 1, 1))

    def test_a_park_with_no_coordinator_is_an_error(self) -> None:
        mode = husk.HuskMode(Path("cg"), "mock")
        with self.assertRaises(RuntimeError):
            mode.parked(mh.VmRef("a0000", 0, Path("cg")))
        cols = mode.columns()
        self.assertEqual((cols["husk_parks"], cols["husk_park_errors"]), (0, 1))
        # The harness counts it, and the probe does not say yes to such a cell.
        calls = mh.HookCalls(mode)
        calls.call("parked", "a0000", 0, Path("cg"))
        self.assertEqual((calls.calls, calls.errors), (1, 1))
        self.assertIn("park hook(s) failed", husk_probe.line(dict(good_columns(), husk_park_errors=2), 0))


class ProcReadings(unittest.TestCase):
    def test_the_fields_of_a_process(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc = Path(td) / "41"
            proc.mkdir()
            (proc / "status").write_text(
                "Name:\tfirecracker\nFDSize:\t64\nVmRSS:\t    3012 kB\nRssAnon:\t     900 kB\n"
                "RssFile:\t    2112 kB\nVmPTE:\t      52 kB\nThreads:\t3\n")
            (proc / "smaps").write_text(
                # the guest's memory in two mappings, and one page of the second in swap
                "7f0000000000-7f0020000000 rw-p 00000000 00:00 0\nSize:  524288 kB\nKernelPageSize:  4 kB\n"
                "Rss:  0 kB\nSwap:  0 kB\nVmFlags: rd wr mr mw me ac um\n"
                "7f0030000000-7f0039000000 rw-p 00000000 00:00 0\nSize:  147456 kB\nKernelPageSize:  4 kB\n"
                "Rss:  8 kB\nSwap:  4 kB\nVmFlags: rd wr mr mw me ac um\n"
                # the heap: not the guest's, whatever its page size
                "55d000000000-55d000100000 rw-p 00000000 00:00 0 [heap]\nSize:  1024 kB\nKernelPageSize:  64 kB\n"
                "Rss:  640 kB\nSwap:  0 kB\nVmFlags: rd wr mr mw me ac\n")
            self.assertEqual(husk.read_status(41, td), {"FDSize": 64, "VmRSS": 3012, "RssAnon": 900, "VmPTE": 52})
            self.assertEqual(husk.read_guest_map(41, td), (671744, 12, 4))
            self.assertEqual(husk.read_vm(41, 0, td), {
                "pid": 41, "vm_rss_kib": 3012, "vm_rss_anon_kib": 900, "vm_pte_kib": 52, "fdsize": 64,
                "guest_map_kib": 671744, "guest_mapped_kib": 12, "pager_rss_kib": 0, "pager_pte_kib": 0,
                "guest_page_kib": 4})
            # A guest on huge pages: the reading says the page size, and the probe then says no.
            (proc / "smaps").write_text(
                "7f0000000000-7f002a000000 rw-s 00000000 00:0f 9 /anon_hugepage\nSize:  688128 kB\n"
                "KernelPageSize:  2048 kB\nRss:  0 kB\nSwap:  0 kB\nVmFlags: rd wr sh mr mw me ms de ht um\n")
            self.assertEqual(husk.read_guest_map(41, td), (688128, 0, 2048))
            (proc / "smaps").write_text("55d000000000-55d000100000 rw-p 00000000 00:00 0 [heap]\nSize:  1024 kB\n"
                                        "KernelPageSize:  4 kB\nRss:  640 kB\nVmFlags: rd wr mr mw me ac\n")
            self.assertEqual(husk.read_guest_map(41, td), (0, 0, 0))  # no mapping that userfaultfd serves
            (proc / "status").write_text("Name:\tkthread\nFDSize:\t64\n")  # no memory fields
            with self.assertRaises(ValueError):
                husk.read_status(41, td)


def good_columns() -> dict[str, Any]:
    return {"husk_parks": 14, "husk_reads": 14, "husk_park_errors": 0, "husk_guest_mem_kib": 688128, "husk_guest_map_kib_min": 688128,
            "husk_guest_mapped_kib_max": 8, "husk_guest_page_kib_max": 4, "husk_mapped_bound_kib": 64,
            "husk_vm_rss_kib_max": 3012, "husk_vm_pte_kib_max": 96, "husk_fdsize_max": 64}


class TheProbe(unittest.TestCase):
    def test_the_answer_is_yes_only_when_the_mapped_guest_memory_is_inside_the_bound(self) -> None:
        # The last line prints the largest number that the probe read.
        self.assertEqual(
            husk_probe.line(good_columns(), 0),
            "HUSK_PROBE yes: 14 park(s), 14 read from /proc, guest memory mapped at most 8 KiB of 688128 KiB, "
            "the bound is 64 KiB; process resident at most 3012 KiB, page tables at most 96 KiB, FDSize at most 64")
        for mapped in (0, 64):  # nothing mapped, and the bound itself
            ok, text = husk_probe.verdict(dict(good_columns(), husk_guest_mapped_kib_max=mapped), 0)
            self.assertTrue(ok, text)
            self.assertIn(f"mapped at most {mapped} KiB", text)
        for why, change, rc in (
                ("more guest memory than the bound of 64 KiB; 14 park(s), 14 read from /proc, guest memory "
                 "mapped at most 68 KiB", {"husk_guest_mapped_kib_max": 68}, 0),
                ("more guest memory than the bound of 4 KiB", {"husk_mapped_bound_kib": 4}, 0),
                # Another page size: the bound is for 4 KiB pages.
                ("in pages of 2048 KiB, and the bound of 64 KiB is for pages of 4 KiB",
                 {"husk_guest_page_kib_max": 2048, "husk_guest_mapped_kib_max": 0}, 0),
                ("in pages of 64 KiB", {"husk_guest_page_kib_max": 64}, 0),
                ("hold 524288 KiB of a guest of 688128 KiB", {"husk_guest_map_kib_min": 524288}, 0),
                ("hold 0 KiB of a guest of 688128 KiB", {"husk_guest_map_kib_min": 0}, 0),
                ("not every parked VM process was read", {"husk_reads": 13}, 0),
                ("not every parked VM process was read", {"husk_reads": 0, "husk_guest_map_kib_min": "",
                                                          "husk_guest_mapped_kib_max": "",
                                                          "husk_guest_page_kib_max": ""}, 0),
                ("no VM was parked", {"husk_parks": 0, "husk_reads": 0}, 0),
                ("ended with exit code 1", {}, 1),
        ):
            with self.subTest(why=why):
                ok, text = husk_probe.verdict(dict(good_columns(), **change), rc)
                self.assertFalse(ok)
                self.assertIn(why, text)
        self.assertEqual(husk_probe.line(None, 0), "HUSK_PROBE no: the husk mode did not run")

    def run_probe(self, td: str, *extra: str) -> tuple[int, list[str]]:
        tmp = Path(td)
        argv = ["--runtime", "mock", "--work-dir", str(tmp / "work"), "--nvme-mount", td,
                "--out-csv", str(tmp / "out" / "density.csv"), "--runs-dir", str(tmp / "runs"), *extra]
        buf = io.StringIO()
        with env(**FAKE_ENV, COPACK_RAW_DIR=str(tmp / "raw"), COPACK_COMMIT=TEST_COMMIT, COPACK_PATCH_SHA=""), \
                contextlib.redirect_stdout(buf), mock.patch.object(density_stress, "REPO_DIR", tmp / "no-git"):
            rc = husk_probe.main(argv)
        return rc, buf.getvalue().splitlines()

    def test_the_command_ends_with_the_answer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # The stand-in runtime has no VM process, so the probe cannot say yes there.
            rc, lines = self.run_probe(td)
            self.assertEqual(rc, 1)
            self.assertRegex(lines[-1], r"^HUSK_PROBE no: not every parked VM process was read: "
                                        r"[1-9][0-9]* park\(s\), 0 read from /proc$", "\n".join(lines[-6:]))
            rows = [json.loads(x) for x in (Path(td) / "runs" / "DRY" / "density.jsonl").read_text().splitlines()]
            self.assertEqual([(r["mode"], r["fleet_n"], r["end_cause"], r["husk_mapped_bound_kib"]) for r in rows],
                             [(MODE, 32, "target_reached", 64)])
        with tempfile.TemporaryDirectory() as td:
            # A run that cannot start still ends with the answer, and it is no.
            rc, lines = self.run_probe(td, "--max-vms", "-5")
            self.assertEqual(rc, 1)
            self.assertEqual(lines[-1], "HUSK_PROBE no: the husk mode did not run")

    def test_help_prints_the_probes_switch_and_ends_with_code_0(self) -> None:
        for word in ("--help", "-h"):
            with tempfile.TemporaryDirectory() as td:
                rc, lines = self.run_probe(td, word)
                text = "\n".join(lines)
                self.assertEqual(rc, 0, text)
                self.assertIn("--husk-bound-kib N", text)
                self.assertIn("--memory-max-mb", text)  # the density harness's switches follow
                self.assertNotIn("HUSK_PROBE", text)
                self.assertEqual(list(Path(td).iterdir()), [])  # nothing ran

    def test_the_bound_is_an_option_of_the_probe_and_the_row_carries_it(self) -> None:
        cls = mh.MODE_HOOKS[MODE]
        self.assertEqual((husk.MAPPED_BOUND_KIB, cls.mapped_bound_kib), (64, 64))  # the fixed bound
        with tempfile.TemporaryDirectory() as td:
            rc, lines = self.run_probe(td, "--husk-bound-kib", "8")
            self.assertEqual(rc, 1, lines[-1])  # the stand-in runtime: no process was read
            row = json.loads((Path(td) / "runs" / "DRY" / "density.jsonl").read_text().splitlines()[0])
            self.assertEqual((row["mode"], row["husk_mapped_bound_kib"]), (MODE, 8))
            self.assertEqual(cls.mapped_bound_kib, 64, "a later cell of the process has the fixed bound again")
        with tempfile.TemporaryDirectory() as td:
            rc, lines = self.run_probe(td, "--husk-bound-kib", "-1")
            self.assertEqual((rc, lines[-1]), (1, "HUSK_PROBE no: the husk mode did not run"))
            self.assertIn("--husk-bound-kib cannot be negative", lines[-2])
            self.assertEqual(list(Path(td).iterdir()), [])  # refused before any file


class HuskInTheHarness(unittest.TestCase):
    def test_the_rows_say_the_mode_and_count_its_parks_and_wakes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 64 VMs in 512 MiB: the coordinator must park most of them.
            run = MockRun(td, "--verify-sweep", "full", modes=(MODE,), max_vms=64, memory_max_mb=512).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual({r["mode"] for r in run.csv_rows()}, {MODE})
            last = run.csv_rows()[-1]
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["mode"], row["mode_hooks"], row["mode_base"], row["park_style"]),
                             (MODE, MODE, "V2_uffd_noswap", "copack"))
            self.assertIn(f"mode={MODE};", row["cell_extra"])
            self.assertEqual((row["end_cause"], row["sweep_ok"]), ("target_reached", 64))
            # A row of the mode counts only when its hooks ran and none failed.
            self.assertEqual((row["hook_errors"], row["husk_park_errors"]), (0, 0), row["hook_first_error"])
            self.assertGreater(row["hook_calls"], row["husk_parks"])
            # One load with no resume for each freeze. The coordinator can park a VM
            # more after the last CSV row and before it is stopped.
            self.assertGreater(int(last["freezes"]), 32)
            self.assertGreaterEqual(row["husk_parks"], int(last["freezes"]))
            self.assertEqual(row["husk_unresumed_loads"], row["husk_parks"])
            # The check of every VM wakes the parked ones: one resume for each such wake.
            self.assertGreater(row["husk_resumes_sent"], 32)
            self.assertLessEqual(row["husk_resumes_sent"], row["husk_parks"])
            # The stand-in runtime has no process, so no reading from /proc.
            self.assertEqual((row["husk_reads"], row["husk_vms_read"], row["husk_vm_rows"]), (0, 0, []))
            # The row's rule has its bound in the row. No husk can die on the stand-in runtime.
            self.assertEqual((row["husk_mapped_bound_kib"], row["husk_dead_wakes"]), (64, 0))
            # The escapes of admission are in the row, and they are the coordinator's own count.
            summary = run.summary()[0]["coordinator_summary"]
            self.assertEqual(row["husk_admission_escapes"], summary["admission_escapes"])


class DefaultModesWithTheHuskModeLoaded(seam.DefaultModeRowsTest):
    """The seam's two tests of the default modes, with the husk mode in the registry:
    every row of a default mode is the row of the harness before it had modes."""

    def setUp(self) -> None:
        self.assertIn(MODE, mh.MODE_HOOKS)
        self.assertTrue(mh._mode_files_loaded)


if __name__ == "__main__":
    unittest.main()
