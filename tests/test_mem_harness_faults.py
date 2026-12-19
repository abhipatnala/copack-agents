"""Faults during a freeze and a wake (for E-MEM-5).

Each fault kind is fired at a chosen moment: in the mock runtime as a stop at
one step of the fake's freeze or of its check, and on the coordinator's real
freeze and wake path against the stand-in Firecracker of
tests/test_mem_harness_second.py, with the real merge helper. The row names
each fault with its moment, whether it fired and what the wake gave. A mixed
state is counted and never passes as a good wake.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import density_stress
from benchmarks import fault_plan as fp
from benchmarks import mem_harness as mh
from copack_agents import fc_coordinator
from tests.test_mem_harness_common import MockRun
from tests.test_mem_harness_second import PAGE, FakeFirecracker

REPO = Path(__file__).resolve().parents[1]
# True when the coordinator has the redo journal, the retry and the rollback.
# Two tests say what a coordinator with them and one without them does.
JOURNAL = hasattr(fc_coordinator, "FreezeRolledBackError")
FAULT_KEYS = ("kind", "moment", "moment_unit", "vm", "fired", "outcome")


def devices(numbers: dict[str, int]) -> Any:
    """A stand-in for the device numbers of file systems: a path has the number
    of the longest folder of `numbers` that holds it. No test reads or fills a
    real file system through it."""
    table = {os.path.realpath(folder): number for folder, number in numbers.items()}

    def device(path: object) -> int:
        real = os.path.realpath(str(path))
        holders = [f for f in table if real == f or real.startswith(f.rstrip("/") + "/")]
        return table[max(holders, key=len)]

    return mock.patch.object(fp, "_device", device, create=True)


# The scratch folder of a test, as a file system of its own (the root has another number).
OWN_FS = mock.patch.object(fp, "_device", lambda path: 1 if str(path) == "/" else 2, create=True)


def fault_run(tmp: str, plan: str, *extra: str, **kwargs: Any) -> tuple[MockRun, dict[str, Any]]:
    """One mock run with a fault plan; the run and its contract row."""
    kwargs.setdefault("memory_max_mb", 5120)
    run = MockRun(tmp, "--fault-plan", plan, *extra, **kwargs).run()
    rows = run.jsonl("density.jsonl")
    return run, (rows[-1] if rows else {})


class PlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(fp.plan_arg, "")

    def test_a_plan_is_read(self) -> None:
        self.assertEqual(fp.parse_plan(""), [])
        self.assertEqual(fp.parse_plan(" helper_kill:3 , pager_kill:0-40*2,"), [
            fp.Fault("helper_kill", 3, 3), fp.Fault("pager_kill", 0, 40), fp.Fault("pager_kill", 0, 40)])
        self.assertEqual(len(fp.parse_plan("disk_full:1024*20,coord_kill_freeze:0-17*20")), 40)
        self.assertEqual(fp.parse_plan("no_fault:0*2"), [fp.Fault("no_fault", 0, 0)] * 2)

    def test_a_bad_plan_is_refused_with_its_reason(self) -> None:
        for text, reason in (
            ("helper_kill", "write <kind>:<moment>"),
            ("helper_kill:", "write <kind>:<moment>"),
            ("helper_kill:-1", "write <kind>:<moment>"),
            ("helper_kill:3*0", "count must be 1 or more"),
            ("helper_kill:9-3", "ends before it starts"),
            ("reboot:3", "unknown fault kind 'reboot'"),
            ("helper_kill:1*150,pager_kill:1*51", "at most 200"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, reason):
                fp.parse_plan(text)

    def test_a_kind_that_is_not_built_is_refused_by_its_name(self) -> None:
        for kind in ("power_cut", "io_error", "coord_kill_gap", "gate_holder_crash"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f"'{kind}' is not built"):
                fp.parse_plan(f"helper_kill:1,{kind}:1")
        self.assertEqual(set(fp.KINDS) & set(fp.NOT_BUILT), set())

    def test_the_command_line_refuses_a_bad_plan_before_any_work(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--fault-plan", "power_cut:1", "--check-only")
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                run.run()
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("'power_cut' is not built", err.getvalue())
            self.assertFalse((Path(td) / "work").exists())

    def test_a_command_line_without_the_option_has_no_plan(self) -> None:
        parser = density_stress.build_arg_parser()
        parser.parse_args(["--fault-plan", "helper_kill:1"])
        self.assertEqual(fp.ARMED, [fp.Fault("helper_kill", 1, 1)])
        parser.parse_args([])
        self.assertEqual((fp.ARMED, fp.ARMED_TEXT), ([], ""))

    def test_the_plan_text_passes_the_leak_rule(self) -> None:
        mh.leak_check({"fault_plan": "helper_kill:0-40*20,disk_full:1048576*20"}, where="row")


class ClassifyTest(unittest.TestCase):
    OLD, NEW = "0" * 16, "1" * 16

    def test_only_a_whole_old_or_new_state_is_a_good_wake(self) -> None:
        ok = fp.read_check
        self.assertEqual(fp.classify("", "", ok(f"OK 9 9 3 {self.NEW}"), self.OLD, self.NEW), ("new", ""))
        self.assertEqual(fp.classify("", "", ok(f"OK 9 9 3 {self.OLD}"), self.OLD, self.NEW), ("old", ""))
        self.assertEqual(fp.classify("", "", ok("FAIL 17"), self.OLD, self.NEW)[0], "mixed")
        # Every page agrees with the guest's table, and the whole is neither state.
        other = fp.classify("", "", ok(f"OK 9 9 3 {'2' * 16}"), self.OLD, self.NEW)
        self.assertEqual(other[0], "mixed")
        self.assertIn("neither", other[1])
        self.assertEqual(fp.classify("RuntimeError: no", "", None, self.OLD, self.NEW),
                         ("refused", "RuntimeError: no"))
        self.assertEqual(fp.classify("", "TimeoutError: recv", None, self.OLD, self.NEW),
                         ("no_answer", "TimeoutError: recv"))

    def test_a_reply_without_a_sum_is_not_a_check(self) -> None:
        for reply in ("OK", "OK 9 9 3", "ERR unknown", "OK 9 9 3 xyz", ""):
            with self.subTest(reply=reply), self.assertRaisesRegex(RuntimeError, "no whole-page check"):
                fp.read_check(reply)


class MockPhaseTest(unittest.TestCase):
    """The four kinds against the mock runtime, through the harness's command line."""

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.addCleanup(fp.plan_arg, "")

    def test_each_kind_fires_at_its_moment_and_is_in_the_row(self) -> None:
        plan = "coord_kill_freeze:0,coord_kill_freeze:3,helper_kill:2,disk_full:1,pager_kill:0"
        run, row = fault_run(self.td.name, plan)
        faults = row["faults"]
        self.assertEqual([(f["kind"], f["moment"], f["moment_unit"], f["fired"]) for f in faults], [
            ("coord_kill_freeze", 0, "step", 1), ("coord_kill_freeze", 3, "step", 1),
            ("helper_kill", 2, "step", 1), ("disk_full", 1, "step", 1), ("pager_kill", 0, "step", 1)])
        self.assertEqual(len({f["vm"] for f in faults}), 5)  # one VM for each fault
        self.assertEqual([f["outcome"] for f in faults], ["old", "mixed", "no_answer", "no_answer", "new"])
        self.assertEqual({k: row[k] for k in (
            "fault_plan", "fault_page_check", "fault_n", "fault_fired", "fault_not_fired", "fault_old",
            "fault_new", "fault_refused", "fault_no_answer", "fault_mixed", "fault_wake_refusals",
            "fault_freeze_failures")}, {
            "fault_plan": plan, "fault_page_check": "whole_page", "fault_n": 5, "fault_fired": 5,
            "fault_not_fired": 0, "fault_old": 1, "fault_new": 1, "fault_refused": 0,
            "fault_no_answer": 2, "fault_mixed": 1, "fault_wake_refusals": 1,
            "fault_freeze_failures": 2})
        self.assertEqual(row["fault_kinds"]["coord_kill_freeze"],
                         {"n": 2, "fired": 2, "old": 1, "new": 0, "refused": 0, "no_answer": 0, "mixed": 1})
        # The mixed state is said, in the row and on the console.
        self.assertEqual(row["fault_verdict"], "mixed_state_seen")
        self.assertIn(f"FAULT PHASE: MIXED STATE on {faults[1]['vm']} after coord_kill_freeze", run.stdout)
        # One row for each fault, with what the step under the fault said.
        rows = run.jsonl("density-faults.jsonl")
        self.assertEqual([{k: r[k] for k in FAULT_KEYS} for r in rows], faults)
        self.assertEqual({r["schema"] for r in rows}, {"copack-density-faults/1"})
        self.assertEqual({r["run_id"] for r in rows}, {row["run_id"]})
        self.assertIn("killed before step 2 of the freeze", rows[2]["step_error"])
        self.assertIn("No space left on device", rows[3]["step_error"])
        self.assertIn("mock guest", rows[2]["detail"])  # the failure is said, with its text
        self.assertRegex(rows[1]["detail"], r"^the whole-page check failed: FAIL \d+$")
        self.assertEqual((rows[4]["wake_refusals"], rows[4]["outcome"]), (1, "new"))
        # The run's own end and its own columns are those of the run before the faults.
        self.assertEqual((row["end_cause"], row["n_ok"], row["density"], row["freeze_failures"]),
                         ("target_reached", 16, 16, 0))
        self.assertEqual(run.rc, 0)
        self.assertEqual(run.raw_files()[0].name[:8], "console-")
        self.assertEqual(len(run.raw_files()), 1)  # no row was refused

    def test_wakes_that_give_a_whole_state_make_the_verdict_good(self) -> None:
        _run, row = fault_run(self.td.name, "coord_kill_freeze:0*2,pager_kill:0-5*2")
        self.assertEqual([f["outcome"] for f in row["faults"]], ["old", "old", "new", "new"])
        self.assertEqual((row["fault_verdict"], row["fault_fired"], row["fault_mixed"]), ("no_mixed_state", 4, 0))

    def test_every_step_of_the_fakes_freeze_but_the_first_leaves_a_mixed_state(self) -> None:
        """The fake writes in place and has no journal, so the check must name
        every cut freeze but the one that wrote nothing."""
        plan = ",".join(f"coord_kill_freeze:{n}" for n in range(0, 8))
        _run, row = fault_run(self.td.name, plan)
        self.assertEqual([f["outcome"] for f in row["faults"]], ["old"] + ["mixed"] * 7)
        self.assertEqual((row["fault_fired"], row["fault_mixed"], row["fault_verdict"]), (8, 7, "mixed_state_seen"))

    def test_the_control_runs_the_same_steps_with_no_fault(self) -> None:
        run, row = fault_run(self.td.name, "no_fault:0*3,pager_kill:0")
        self.assertEqual([(f["kind"], f["moment_unit"], f["fired"], f["outcome"]) for f in row["faults"]],
                         [("no_fault", "none", 0, "new")] * 3 + [("pager_kill", "step", 1, "new")])
        # The control is not a fault: it has its own columns, and it is not "a fault that did not fire".
        self.assertEqual({k: row[k] for k in ("fault_n", "fault_fired", "fault_not_fired", "fault_new",
                                              "fault_controls", "fault_controls_new", "fault_verdict")},
                         {"fault_n": 1, "fault_fired": 1, "fault_not_fired": 0, "fault_new": 1,
                          "fault_controls": 3, "fault_controls_new": 3, "fault_verdict": "no_mixed_state"})
        self.assertEqual(row["fault_kinds"]["no_fault"]["new"], 3)
        self.assertIn("the steps with no fault; the wake gave: new", run.stdout)

    def test_a_control_that_does_not_give_the_new_state_makes_the_run_void(self) -> None:
        plan = [fp.Fault("no_fault", 0, 0), fp.Fault("helper_kill", 1, 1)]
        rows = [{"kind": "no_fault", "fired": 0, "outcome": "old", "wake_refusals": 0},
                {"kind": "helper_kill", "fired": 1, "outcome": "old", "wake_refusals": 0}]
        for row in rows:
            row.update(moment=0, moment_unit="step", vm="a0000")
        cols = fp.columns(plan, rows)
        self.assertEqual(cols["fault_verdict"], "void: 1 cycle(s) with no fault did not give the new state")
        rows[0]["outcome"] = "mixed"  # a mixed state with no fault at all is still a mixed state
        self.assertEqual(fp.columns(plan, rows)["fault_verdict"], "mixed_state_seen")

    def test_a_fault_that_does_not_fire_is_said_and_makes_the_run_void(self) -> None:
        run, row = fault_run(self.td.name, "helper_kill:999,coord_kill_freeze:0,pager_kill:99999")
        self.assertEqual([(f["fired"], f["outcome"]) for f in row["faults"]], [(0, "new"), (1, "old"), (0, "new")])
        self.assertEqual((row["fault_fired"], row["fault_not_fired"]), (1, 2))
        self.assertEqual((row["fault_new"], row["fault_old"]), (0, 1))  # an outcome counts for a fault that fired
        self.assertEqual(row["fault_verdict"], "void: 2 fault(s) did not fire")
        self.assertIn("did NOT fire", run.stdout)

    def test_a_moment_from_a_range_follows_the_seed(self) -> None:
        plan = "coord_kill_freeze:1-12*4"
        _r1, row1 = fault_run(self.td.name, plan, "--seed", "7")
        with tempfile.TemporaryDirectory() as td2, tempfile.TemporaryDirectory() as td3:
            _r2, row2 = fault_run(td2, plan, "--seed", "7")
            _r3, row3 = fault_run(td3, plan, "--seed", "8")
        picks = [(f["vm"], f["moment"]) for f in row1["faults"]]
        self.assertEqual(picks, [(f["vm"], f["moment"]) for f in row2["faults"]])
        self.assertNotEqual(picks, [(f["vm"], f["moment"]) for f in row3["faults"]])
        self.assertTrue(all(1 <= m <= 12 for _vm, m in picks))
        self.assertEqual(len({vm for vm, _m in picks}), 4)

    def test_a_phase_that_cannot_run_says_so_in_the_row(self) -> None:
        """Behind the checks of the command line (PlanChecksTest): a caller that
        reaches the phase with a run that cannot take the plan gets a void verdict."""
        fp.plan_arg("helper_kill:1*2")
        with contextlib.redirect_stdout(io.StringIO()):
            ended = fp.run_phase(None, "calib_c", 16, mh.RunContext(), "id", True)
            no_freeze = fp.run_phase(None, "calib_c", 16, mh.RunContext(), "id", False)
        self.assertEqual(ended["fault_verdict"], "void: the run ended before its target, so no fault was fired")
        self.assertEqual(no_freeze["fault_verdict"], "void: the mode has no CoPack freeze to fire a fault in")
        self.assertEqual((no_freeze["fault_n"], no_freeze["fault_fired"], no_freeze["faults"]), (2, 0, []))

    def test_a_run_without_a_plan_has_no_fault_column_and_no_fault_file(self) -> None:
        for extra in ((), ("--fault-plan", "")):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td:
                run = MockRun(td, *extra, memory_max_mb=5120).run()
                row = run.jsonl("density.jsonl")[-1]
                self.assertEqual([k for k in row if "fault" in k], [])
                self.assertEqual([k for k in run.summary()[-1] if "fault" in k], [])
                self.assertEqual(run.jsonl("density-faults.jsonl"), [])
                self.assertNotIn("Fault phase", run.stdout)

    def test_the_csv_has_no_fault_column_with_or_without_a_plan(self) -> None:
        run, _row = fault_run(self.td.name, "coord_kill_freeze:0")
        self.assertEqual(run.csv_header(), density_stress.FIELDNAMES + mh.DENSITY_NEW_COLUMNS)
        self.assertEqual([c for c in run.csv_header() if "fault" in c], [])


# --- What the checks of the command line refuse -------------------------------------------


class PlanChecksTest(unittest.TestCase):
    """A plan that the run cannot take, and a full disk on a file system that is
    not the run's own, end the harness when the command line is read: exit code
    2, one line, nothing made. Every case on the Firecracker runtime has
    --check-only, so no case can start a VM or make a ballast on any code."""

    FC = ("--runtime", "firecracker", "--check-only")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(fp.plan_arg, "")
        self.td = os.path.realpath(tmp.name)

    def refused(self, plan: str, *extra: str, **kwargs: Any) -> str:
        """Run the command line; it must end with exit code 2. Returns its one line."""
        run = MockRun(self.td, "--fault-plan", plan, *extra, **kwargs)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            run.run()
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual(os.listdir(self.td), [])  # nothing was made
        lines = err.getvalue().splitlines()
        self.assertEqual(len(lines), 1, lines)
        self.assertTrue(lines[0].startswith("density_stress: error: --fault-plan: "), lines[0])
        return lines[0]

    def passes(self, plan: str, *extra: str, **kwargs: Any) -> None:
        run = MockRun(self.td, "--fault-plan", plan, *extra, **kwargs).run()
        self.assertEqual(run.rc, 0)
        self.assertIn("check-only: every check passed", run.stdout)
        self.assertEqual(os.listdir(self.td), [])

    def own_fs(self) -> Any:
        """The work folder on a file system of its own; the results, the rows and
        the raw logs on three others."""
        return devices({"/": 1, f"{self.td}/work": 2, f"{self.td}/out": 3, f"{self.td}/runs": 4,
                        f"{self.td}/raw": 5})

    def test_the_coordinator_kill_is_refused_on_firecracker(self) -> None:
        for plan in ("coord_kill_freeze:3*20", "no_fault:0,helper_kill:5,coord_kill_freeze:3"):
            with self.subTest(plan=plan), self.own_fs():
                line = self.refused(plan, *self.FC, max_vms=128)
                self.assertIn("coord_kill_freeze is built for the mock runtime only", line)
        with self.own_fs():  # the mock runtime takes it, and Firecracker takes the other kinds
            self.passes("coord_kill_freeze:3*20", "--check-only", max_vms=128)
            self.passes("no_fault:0*20,helper_kill:0-30*20,pager_kill:0-200*20", *self.FC, max_vms=128)

    def test_a_mode_with_no_copack_freeze_is_refused(self) -> None:
        for modes in (("S0_noswap_golden",), ("V2_fullsnap_noswap",), ("V2_keepalive_noswap",),
                      ("V2_teardown_noswap",), ("V2_uffd_noswap", "S1_swap_8g_golden")):
            with self.subTest(modes=modes):
                line = self.refused("helper_kill:1", modes=modes)  # no --check-only: before any VM
                self.assertIn("has no CoPack freeze to fire a fault in", line)
                self.assertIn(f"mode {modes[-1]} ", line)
        self.passes("helper_kill:1", "--check-only", modes=("V2_uffd_noswap", "V2_file_noswap"))

    def test_the_python_guest_is_refused(self) -> None:
        self.assertIn("use --workload calib_c", self.refused("helper_kill:1", workload="py314"))

    def test_more_faults_than_vms_are_refused(self) -> None:
        line = self.refused("no_fault:0*4,helper_kill:1*5", max_vms=8)
        self.assertIn("9 faults need 9 VMs, one for each, and the run has 8", line)
        self.passes("no_fault:0*4,helper_kill:1*4", "--check-only", max_vms=8)

    def test_a_full_disk_is_refused_on_a_file_system_that_is_not_the_runs_own(self) -> None:
        work, plan = f"{self.td}/work", "disk_full:0-3072*20"
        cases = (
            ({"/": 1}, "it is the root file system"),
            ({"/": 1, self.td: 2}, "it also holds the results (--out-csv)"),
            ({"/": 1, work: 2, f"{self.td}/out": 2}, "it also holds the results (--out-csv)"),
            ({"/": 1, work: 2, f"{self.td}/runs": 2}, "it also holds the run's rows (--runs-dir)"),
            ({"/": 1, work: 2, f"{self.td}/out": 3, f"{self.td}/runs": 3, f"{self.td}/raw": 2},
             "it also holds the run's raw logs (COPACK_RAW_DIR)"),
        )
        for numbers, why in cases:
            with self.subTest(why=why, numbers=len(numbers)), devices(numbers), \
                    mock.patch.object(os, "posix_fallocate") as allocate:
                line = self.refused(plan, *self.FC, max_vms=128)
                self.assertIn(f"disk_full fills the file system of --work-dir for the time of a freeze, and {why}",
                              line)
                self.assertIn("put --work-dir on a file system of its own", line)
                allocate.assert_not_called()

    def test_a_full_disk_passes_on_a_file_system_of_its_own_and_in_the_mock(self) -> None:
        with self.own_fs():
            self.passes("disk_full:0-3072*20", *self.FC, max_vms=128)
        with devices({"/": 1}):  # the mock's full disk is a step of the fake: it makes no ballast
            self.passes("disk_full:1*20", "--check-only", max_vms=128)

    def test_the_device_number_is_that_of_the_nearest_folder_that_exists(self) -> None:
        missing = Path(self.td) / "not" / "there" / "snapshots"
        self.assertEqual(fp._device(missing), os.stat(self.td).st_dev)
        self.assertEqual(fp._device("/"), os.stat("/").st_dev)
        self.assertEqual(os.listdir(self.td), [])


# --- The faults on real processes, against the stand-in Firecracker ---------------------


class StubGuest:
    """Answers the phase's two guest commands for the stand-in Firecracker's VM.

    The stand-in writes one known page for each freeze. So the state of the
    VM's memory is known: after a wake it is the snapshot on disk, and after a
    TOUCH it is the snapshot that the next freeze must leave. The sum is a hash
    of the delta, the bitmap and the vmstate of that state. A guest whose pager
    is dead does not answer.
    """

    def __init__(self, fc: FakeFirecracker) -> None:
        self.fc = fc
        self.loads_at_touch = -1

    def _disk(self) -> tuple[bytes, bytes, bytes]:
        rec = self.fc.rec
        return rec.mem_delta_path.read_bytes(), rec.dirty_bm_path.read_bytes(), rec.vmstate_path.read_bytes()

    def _next(self) -> tuple[bytes, bytes, bytes]:
        delta, bitmap, _vmstate = (bytearray(part) for part in self._disk())
        n = self.fc.creates + 1
        idx, content = self.fc.dirty_page(n)
        delta[idx * PAGE:(idx + 1) * PAGE] = content
        bitmap[idx // 8] |= 1 << (idx % 8)
        return bytes(delta), bytes(bitmap), b"vmstate-%d" % n * 100

    def __call__(self, _aid: str, cmd: str, timeout_s: float = 60.0) -> str:
        pager = self.fc.rec.uffd_proc
        if pager is None or pager.poll() is not None:
            raise TimeoutError("vsock recv timed out: the VM's pager is gone")
        if cmd.startswith("TOUCH"):
            self.loads_at_touch = len(self.fc.loads)
            return "OK 2 1"
        ahead = self.loads_at_touch == len(self.fc.loads)  # no snapshot was loaded since the TOUCH
        parts = self._next() if ahead else self._disk()
        return f"OK 1 1 1 {hashlib.sha256(b'|'.join(parts)).hexdigest()[:16]}"


def slow_helper(folder: Path, body: str) -> str:
    """A stand-in for bin/merge_diff: a script that runs `body`, then the real helper."""
    path = folder / "merge_diff"
    path.write_text(f"#!/bin/sh\n{body}\nexec {REPO / 'bin' / 'merge_diff'} \"$@\"\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


class RealPathFaultTest(unittest.TestCase):
    """The phase on the coordinator's real freeze and wake path."""

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.fc = stack.enter_context(FakeFirecracker(self, self.td.name, "copack", "uffd"))
        self.fc.coord.run_guest_cmd = StubGuest(self.fc)  # type: ignore[method-assign]
        self.real_run = subprocess.run

    def one_fault(self, kind: str, moment: int) -> dict[str, Any]:
        phase = fp.FaultPhase(self.fc.coord, 1, 42, "firecracker")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rows = phase.run([fp.Fault(kind, moment, moment)])
        self.assertIs(subprocess.run, self.real_run)  # the helper kill put the real function back
        self.assertFalse(self.fc.rec.busy)
        return rows[0]

    def test_a_freeze_and_a_wake_with_no_fault_give_the_new_state(self) -> None:
        """The stub guest's sums are right: a helper that ends before its moment
        is not killed, the freeze is whole, and the wake gives the new state."""
        row = self.one_fault("helper_kill", 5000)
        self.assertEqual((row["fired"], row["outcome"], row["step_error"]), (0, "new", ""))
        self.assertEqual(row["moment_unit"], "ms")
        self.assertEqual(self.fc.creates, 2)
        self.assertEqual(self.fc.coord.freeze_failures, 0)

    def test_the_control_gives_the_new_state_on_the_real_path(self) -> None:
        row = self.one_fault("no_fault", 0)
        self.assertEqual((row["fired"], row["outcome"], row["step_error"], row["moment_unit"]),
                         (0, "new", "", "none"))
        self.assertEqual(self.fc.creates, 2)

    def test_the_helper_is_killed_at_its_moment_and_the_failure_is_said(self) -> None:
        # The helper's second merge, the one under the fault, takes 5 s unless it is
        # killed. A third (a coordinator that tries a failed merge again) is the real one.
        count = Path(self.td.name) / "helper-runs"
        self.fc.coord.merge_bin = slow_helper(Path(self.td.name), (
            f'n=$(cat "{count}" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "{count}"; '
            f'if [ $n -eq 2 ]; then exec sleep 5; fi'))
        t0 = time.monotonic()
        row = self.one_fault("helper_kill", 150)
        self.assertLess(time.monotonic() - t0, 4.0)
        self.assertEqual((row["fired"], row["moment"], row["moment_unit"]), (1, 150, "ms"))
        cols = fp.columns([fp.Fault("helper_kill", 150, 150)], [row])
        self.assertEqual((cols["fault_fired"], cols["fault_mixed"], cols["fault_verdict"]),
                         (1, 0, "no_mixed_state"))
        if JOURNAL:
            # A coordinator with the journal tries the merge again, and the wake is whole.
            self.assertIn(row["outcome"], ("old", "new"))
            return
        # This coordinator loses a VM whose merge failed, and says so at the wake.
        self.assertEqual(count.read_text().strip(), "2")
        self.assertIn("merge_diff failed (-9)", row["step_error"])
        self.assertEqual(row["note"], "1 merge run(s) of the helper")
        self.assertEqual(self.fc.coord.freeze_failures, 1)
        self.assertEqual(row["outcome"], "refused")
        self.assertIn("ERROR state after a failed freeze", row["detail"])
        self.assertEqual(cols["fault_refused"], 1)

    def test_the_pager_is_killed_at_its_moment_and_the_next_wake_gives_the_new_state(self) -> None:
        row = self.one_fault("pager_kill", 20)
        self.assertEqual((row["fired"], row["moment"], row["moment_unit"]), (1, 20, "ms"))
        self.assertRegex(row["note"], "^killed (in the wake|after the wake returned)$")
        self.assertIn("pager is gone", row["step_error"])  # the wake under the fault said so
        self.assertEqual((row["wake_refusals"], row["outcome"]), (1, "new"))
        killed = [p for p in self.fc.procs if p.returncode == -9]
        self.assertEqual(len(killed), 1)  # the one pager, through the coordinator's own process object

    def test_a_wake_with_no_pager_is_a_fault_that_did_not_fire(self) -> None:
        with tempfile.TemporaryDirectory() as td, FakeFirecracker(self, td, "copack", "file") as fc:
            arm = fp.PagerKill(fc.rec, 10)
            with arm:
                fc.coord.acquire_hot("a0000", timeout_s=10.0)
                arm.settle()
            self.assertEqual((arm.fired, arm.note), (False, "the wake started no pager"))

    def test_a_full_disk_is_in_place_for_the_freeze_only_and_the_failure_is_said(self) -> None:
        ballast = Path(self.fc.coord.paths.snapshots_dir) / fp.Ballast.NAME
        seen = Path(self.td.name) / "ballast-seen"
        # The stand-in for a disk with no room: the helper fails as the real one does
        # on ENOSPC while the ballast file is there. The ballast itself is a real
        # file of 64 KiB: this test does not fill the host's disk.
        self.fc.coord.merge_bin = slow_helper(Path(self.td.name), (
            f'if [ -e "{ballast}" ]; then ls -s "{ballast}" > "{seen}"; '
            f'echo "merge_diff: pwrite: No space left on device" >&2; exit 1; fi'))
        keep_kib = 100
        with mock.patch.object(fp, "_free_bytes", lambda _folder: (keep_kib + 64) * 1024), OWN_FS:
            row = self.one_fault("disk_full", keep_kib)
        self.assertEqual((row["fired"], row["moment"], row["moment_unit"]), (1, 100, "kib_free"))
        self.assertRegex(row["note"], "^ballast of 64 KiB")
        self.assertGreaterEqual(int(seen.read_text().split()[0]), 64)  # 64 KiB were really taken
        self.assertFalse(ballast.exists())  # and given back
        self.assertEqual(self.fc.creates, 2)  # the freeze before the fault had no ballast and was whole
        self.assertEqual(mh.classify_end(self.fc.coord.disk_full_error), "disk_full")
        if JOURNAL:
            # A coordinator with the journal rolls the VM back to its last whole snapshot.
            self.assertIn("rolled back", row["step_error"])
            self.assertEqual(row["outcome"], "old")
            return
        self.assertIn("No space left on device", row["step_error"])
        self.assertEqual(row["outcome"], "refused")

    def test_a_ballast_that_the_freeze_did_not_meet_is_a_fault_that_did_not_fire(self) -> None:
        with mock.patch.object(fp, "_free_bytes", lambda _folder: 164 * 1024), OWN_FS:
            row = self.one_fault("disk_full", 100)
        self.assertEqual((row["fired"], row["outcome"], row["step_error"]), (0, "new", ""))
        self.assertRegex(row["note"], "^ballast of 64 KiB")

    def test_no_ballast_when_less_is_free_than_the_plan_keeps(self) -> None:
        folder = Path(self.td.name)
        with OWN_FS, fp.Ballast(folder, 1 << 40) as arm:
            self.assertFalse((folder / fp.Ballast.NAME).exists())
        self.assertEqual((arm.fired, arm.note), (False, "no ballast: less is free than the plan keeps free"))

    def test_the_phase_makes_no_ballast_beside_the_runs_rows_or_on_the_root(self) -> None:
        """Stand-in device numbers: the snapshots share a file system with the
        run's rows, then with the root. No file is made and the fault did not fire."""
        ballast = Path(self.fc.coord.paths.snapshots_dir) / fp.Ballast.NAME
        rows = Path(self.td.name) / "rows"
        for numbers, keep_clear, note in (
            ({"/": 1, self.td.name: 2}, {"the run's rows": rows}, "no ballast: it also holds the run's rows"),
            ({"/": 1}, {"the run's rows": rows}, "no ballast: it is the root file system"),
        ):
            with self.subTest(note=note), devices(numbers), \
                    mock.patch.object(os, "posix_fallocate") as allocate:
                phase = fp.FaultPhase(self.fc.coord, 1, 42, "firecracker", keep_clear)
                arm = phase._arm("disk_full", 100, "a0000")
                with arm:
                    self.assertFalse(ballast.exists())
                self.assertEqual((arm.fired, arm.note), (False, note))
                allocate.assert_not_called()

    def test_the_coordinator_kill_is_not_built_for_firecracker_and_says_so(self) -> None:
        row = self.one_fault("coord_kill_freeze", 3)
        self.assertEqual((row["fired"], row["outcome"], row["moment"]), (0, "not_run", -1))
        self.assertIn("built for the mock runtime only", row["detail"])
        self.assertEqual(self.fc.creates, 0)  # the VM was not touched
        cols = fp.columns([fp.Fault("coord_kill_freeze", 3, 3)], [row])
        self.assertEqual(cols["fault_verdict"], "void: 1 fault(s) did not fire")


class HelperKillTest(unittest.TestCase):
    def test_only_the_first_helper_run_for_this_vm_is_killed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            helper = Path(td) / "merge_diff"
            helper.write_text("#!/bin/sh\nexec sleep 5\n", encoding="utf-8")  # one process, as the helper is
            helper.chmod(0o700)
            real = subprocess.run
            with fp.HelperKill(str(helper), "/snap/a0003", 100) as arm:
                # Not the helper, and the helper for another VM: the real function runs them.
                echo = subprocess.run(["echo", "/snap/a0003"], capture_output=True, text=True, check=True)
                with self.assertRaises(subprocess.TimeoutExpired):
                    subprocess.run([str(helper), "--diff", "slot", "--target", "/snap/a0004/mem.delta"],
                                   timeout=0.3, check=False)
                # This VM's helper when it only settles an older journal: not the merge.
                with self.assertRaises(subprocess.TimeoutExpired):
                    subprocess.run([str(helper), "--recover", "--target", "/snap/a0003/mem.delta"],
                                   timeout=0.3, check=False)
                self.assertEqual((arm.runs, arm.fired), (0, False))
                t0 = time.monotonic()
                res = subprocess.run([str(helper), "--diff", "slot", "--target", "/snap/a0003/mem.delta"],
                                     capture_output=True, text=True, check=False, timeout=30.0)
                took = time.monotonic() - t0
                # The same merge again (a retry), as the coordinator starts it in a cgroup.
                again = subprocess.run(["sh", "-c", 'exec true "$@"', "_", str(helper), "--diff", "slot",
                                        "--target", "/snap/a0003/mem.delta"], check=False)
            self.assertEqual(echo.stdout, "/snap/a0003\n")
            self.assertEqual((res.returncode, arm.fired), (-9, True))
            self.assertLess(took, 3.0)
            self.assertEqual((again.returncode, arm.runs), (0, 2))  # the second run is not killed
            self.assertIs(subprocess.run, real)
            self.assertEqual(os.listdir(td), ["merge_diff"])


if __name__ == "__main__":
    unittest.main()
