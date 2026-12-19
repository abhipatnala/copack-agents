"""Tests of the two agent-aware swap modes in the memory harness's mock run.

The mock runtime has no cgroup and no process. The modes then use a stand-in
tree of plain files, so each test runs the real class on that tree. `Rec` is
the class with a log of its calls.
"""

from __future__ import annotations

import errno
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import agent_swap, agent_swap_mode, density_stress, mem_modes
from benchmarks import mem_harness as mh
from benchmarks.agent_swap import AgentSwap
from tests.test_mem_harness_common import MockRun

MODES = {"swap_agent": "pressure", "swap_agent_turn_end": "turn_end"}
MIB = 1024 * 1024


class Rec(AgentSwap):
    """AgentSwap with a log of (call, VM name) in the order of the calls."""

    log: list[tuple[str, str]] = []
    made: list["Rec"] = []
    _log_lock = threading.Lock()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        Rec.made.append(self)

    def _logged(self, call: str, vm: str) -> None:
        with Rec._log_lock:
            Rec.log.append((call, vm))

    def make_cgroup(self, vm: str) -> Path:
        self._logged("make_cgroup", vm)
        return super().make_cgroup(vm)

    def turn_idle(self, vm: str, pid: int) -> dict[str, Any]:
        self._logged("turn_idle", vm)
        return super().turn_idle(vm, pid)

    def turn_ended(self, vm: str, pid: int) -> dict[str, Any]:
        self._logged("turn_ended", vm)
        return super().turn_ended(vm, pid)

    def before_wake(self, vm: str, pid: int) -> dict[str, Any]:
        self._logged("before_wake", vm)
        return super().before_wake(vm, pid)

    def parked(self, vm: str, pid: int) -> dict[str, Any]:
        self._logged("parked", vm)
        return super().parked(vm, pid)

    def remove_cgroup(self, vm: str) -> dict[str, Any]:
        self._logged("remove_cgroup", vm)
        return super().remove_cgroup(vm)


class ModeCase(unittest.TestCase):
    def setUp(self) -> None:
        Rec.log, Rec.made = [], []
        for patch in (
            mock.patch.object(agent_swap_mode, "AgentSwap", Rec),
            # What a test registers or loads is put back after it.
            mock.patch.dict(mh.MODE_HOOKS),
            mock.patch.object(mh, "_mode_files_loaded", False),
            mock.patch.dict(mh._mode_file_errors),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.td = tmp.name

    def run_mode(self, mode: str, *extra: str, max_vms: int = 8, **env: str) -> tuple[MockRun, dict[str, Any]]:
        td = tempfile.mkdtemp(dir=self.td)  # each run has its own folder, so its row is the only one
        run = MockRun(td, "--verify-sweep", "full", *extra, modes=(mode,), max_vms=max_vms,
                      memory_max_mb=5120).run(**env)
        rows = run.jsonl("density.jsonl")
        self.assertEqual(len(rows), 1, run.stdout[-2000:])
        return run, rows[0]

    def of(self, vm: str) -> list[str]:
        return [call for call, name in Rec.log if name == vm]

    def probe_file(self, *lines: str) -> str:
        path = Path(self.td) / "probe.txt"
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        return str(path)

    @staticmethod
    def host_line() -> str:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        return f"HOST kernel=7.0.0-test boot_id={boot} swap_areas=1 kernel.yama.ptrace_scope=0 vm.page-cluster=3 uid=0"


YES = f"DECIDE madvise_reads_back_private_file=no {agent_swap_mode.PROBE_YES}"


class HooksTest(ModeCase):
    def test_each_vm_gets_its_own_folder_before_it_exists_and_the_hooks_follow(self) -> None:
        for mode, rule in MODES.items():
            with self.subTest(mode=mode):
                Rec.log, Rec.made = [], []
                turn = "turn_idle" if rule == "pressure" else "turn_ended"
                run, row = self.run_mode(mode)
                self.assertEqual((run.rc, row["end_cause"], row["n_ok"]), (0, "target_reached", 8))
                self.assertEqual(len(Rec.made), 1)
                for idx in range(8):
                    calls = self.of(f"a{idx:04d}")
                    # The folder first; then the turn end and the park of the launch turn; the
                    # read-back before each re-wake; the folder removed last.
                    self.assertEqual(calls[:3], ["make_cgroup", turn, "parked"], calls)
                    self.assertEqual(calls[-1], "remove_cgroup")
                    middle = calls[3:-1]
                    self.assertGreaterEqual(len(middle), 3)  # the full sweep re-wakes every VM
                    self.assertEqual(middle, ["before_wake", turn, "parked"] * (len(middle) // 3))
                other = "turn_ended" if rule == "pressure" else "turn_idle"
                self.assertNotIn(other, [call for call, _ in Rec.log])

    def test_the_folder_is_made_under_the_runs_cgroup_before_the_spawn(self) -> None:
        # The real runtime, on a folder that stands for the run's cgroup: the harness
        # spawns Firecracker in the folder that vm_cgroup returns.
        parent = Path(self.td) / "run_cg"
        parent.mkdir()
        (parent / "cgroup.subtree_control").write_text("", encoding="utf-8")
        mh.load_mode_files()
        mode = mh.hooks_for_mode("swap_agent", parent, "firecracker")
        assert isinstance(mode, agent_swap_mode.SwapAgentMode)
        with mock.patch.dict("os.environ", {agent_swap_mode.PROBE_ENV: self.probe_file(self.host_line(), YES)}):
            mode.cell_setup()
        self.addCleanup(mode.cell_teardown)
        folder = mode.vm_cgroup("a0003")
        self.assertEqual((folder, folder.is_dir()), (parent / "vm_a0003", True))
        self.assertEqual(Rec.made[0].parent, parent)
        self.assertEqual(Rec.log, [("make_cgroup", "a0003")])
        # The hooks pass the Firecracker process id of the VM.
        with mock.patch.object(Rec, "turn_idle", return_value={}) as idle:
            mode.turn_ended(mh.VmRef("a0003", 4242, folder))
        idle.assert_called_once_with("a0003", 4242)

    def test_a_dead_vm_gets_no_read_back(self) -> None:
        def kill_one(_coord: object, base: mem_modes.MockBaselineRunner) -> None:
            base.kill(3)

        with mock.patch.object(density_stress, "_SWEEP_HOOK", kill_one):
            run, row = self.run_mode("swap_agent")
        self.assertEqual(run.csv_rows()[-1]["sweep_dead"], "1")
        self.assertEqual(self.of("a0003")[-2:], ["parked", "remove_cgroup"])  # no read-back in the sweep
        self.assertEqual(self.of("a0004")[-4:], ["before_wake", "turn_idle", "parked", "remove_cgroup"])

    def test_the_rewake_time_counts_the_read_back_and_both_times_are_in_the_row(self) -> None:
        real = AgentSwap.before_wake

        def slow(self: AgentSwap, vm: str, pid: int) -> dict[str, Any]:
            time.sleep(0.06)
            return real(self, vm, pid)

        with mock.patch.object(Rec, "before_wake", slow):
            run, row = self.run_mode("swap_agent_turn_end")
        self.assertGreaterEqual(row["hook_before_rewake_n"], 8)
        self.assertGreaterEqual(row["hook_before_rewake_p50_ms"], 60.0)
        self.assertGreaterEqual(float(run.csv_rows()[-1]["rewake_verify_p50_ms"]), 60.0)
        self.assertGreater(row["aswap_readback_ms"], 0.0)
        self.assertGreaterEqual(row["aswap_wait_ms"], row["aswap_readback_ms"])


class StandInKernel:
    """The kernel's side of swap for the mock tree. A reclaim write takes
    `write_s` seconds and then moves the VM's stand-in memory to swap. A scan shows what is in
    swap. A read moves it back. `bad` lists each write that moved memory of a
    VM after its read-back's scan and before its next turn end, and each VM
    that started a turn with memory in swap."""

    BASE = 0x10000

    def __init__(self, write_s: float = 0.03) -> None:
        self.write_s = write_s
        self.lock = threading.Lock()
        # The stand-in files change under the mode's own lock, as the mode's stand-in
        # VMs do, so that a sum check of the mode reads one state. The test sets it.
        self.files_lock = threading.Lock()
        self.swapped: dict[int, int] = {}
        self.folder: dict[int, Path] = {}
        self.scanned: set[int] = set()
        self.bad: list[str] = []
        self.rewakes = 0

    @staticmethod
    def _add(path: Path, delta: int) -> None:
        path.write_text(f"{int(path.read_text(encoding='utf-8')) + delta}\n", encoding="utf-8")

    def _move(self, pid: int, to_swap: int) -> None:
        folder = self.folder[pid]
        with self.files_lock:
            self._add(folder / "memory.current", -to_swap)
            self._add(folder / "memory.swap.current", to_swap)
            self._add(folder.parent / "memory.current", -to_swap)
        self.swapped[pid] = self.swapped.get(pid, 0) + to_swap

    def write(self, path: Path, text: str) -> None:
        folder = Path(path).parent
        pid = int((folder / "cgroup.procs").read_text(encoding="utf-8"))
        time.sleep(self.write_s)
        with self.lock:
            self.folder[pid] = folder
            got = min(int(text.split()[0]), int((folder / "memory.current").read_text(encoding="utf-8")))
            self._move(pid, got)
            if pid in self.scanned and got:
                self.bad.append(f"a write moved {got} bytes of {folder.name} after its read-back's scan")

    def scan(self, pid: int, proc_root: Any = "/proc", mask: int = agent_swap.PM_SWAP) -> list[tuple[int, int]]:
        with self.lock:
            self.scanned.add(pid)
            held = self.swapped.get(pid, 0)
        return [(self.BASE, self.BASE + held)] if held else []

    def read(self, pid: int, ranges: list[tuple[int, int]], threads: int = 1) -> tuple[int, int, int]:
        size = sum(hi - lo for lo, hi in ranges)
        with self.lock:
            self._move(pid, -size)
        return size, 0, 0

    def turn_over(self, pid: int) -> None:
        with self.lock:
            self.scanned.discard(pid)

    def turn_starts(self, vm: str, pid: int, rec: dict[str, Any]) -> None:
        with self.lock:
            self.rewakes += 1
            if self.swapped.get(pid, 0):
                self.bad.append(f"{vm} starts its turn with {self.swapped[pid]} bytes in swap; its record says "
                                f"{rec['status']}, void {rec['void']}")


class RaceTest(ModeCase):
    def test_no_reclaim_lands_on_a_vm_after_its_read_back_scanned(self) -> None:
        kernel = StandInKernel()
        real_setup = agent_swap_mode.SwapAgentMode.cell_setup

        def setup(self: agent_swap_mode.SwapAgentMode) -> None:
            # A limit whose 90% is just above what 48 idle VMs hold after their turn ends
            # (20% of 42 MiB each). So each read-back's pages make the rule select a few
            # idle VMs, and in the final sweep those are the VMs that are woken next.
            real_setup(self)
            assert self.swap is not None
            (self.swap.parent / "memory.max").write_text(f"{450 * MIB}\n", encoding="utf-8")
            kernel.files_lock = self._lock

        def turn_ended(self: AgentSwap, vm: str, pid: int) -> dict[str, Any]:
            kernel.turn_over(pid)
            return AgentSwap.turn_ended(self, vm, pid)

        def before_wake(self: AgentSwap, vm: str, pid: int) -> dict[str, Any]:
            rec = AgentSwap.before_wake(self, vm, pid)
            kernel.turn_starts(vm, pid, rec)
            return rec

        rows = []
        with mock.patch.object(agent_swap_mode.SwapAgentMode, "cell_setup", setup), \
                mock.patch.object(AgentSwap, "_write_reclaim", side_effect=kernel.write), \
                mock.patch.object(agent_swap, "flag_ranges", kernel.scan), \
                mock.patch.object(agent_swap, "read_ranges", kernel.read), \
                mock.patch.object(Rec, "turn_ended", turn_ended), mock.patch.object(Rec, "before_wake", before_wake):
            # The final sweep of each cell has 8 read-backs at once, so one cell is 48
            # re-wakes beside passes of the rule. Six cells repeat that.
            for _ in range(6):
                rows.append(self.run_mode("swap_agent_turn_end", max_vms=48)[1])
        self.assertGreaterEqual(kernel.rewakes, 6 * 48)
        self.assertEqual(kernel.bad, [])
        for row in rows:
            self.assertEqual((row["end_cause"], row["hook_errors"]), ("target_reached", 0))
            self.assertGreater(row["aswap_room_victims"], 0)  # the rule did run beside the read-backs
            self.assertGreater(row["aswap_readback_kib"], 0)
            self.assertEqual((row["aswap_void"], row["aswap_swap_after_kib"], row["aswap_row_void_why"],
                              row["aswap_first_error"]), (0, 0, "", ""))
            # The wait of the read-backs for reclaim that they did not start, alone.
            self.assertGreaterEqual(row["aswap_rule_wait_ms"], 0.0)
            self.assertLessEqual(row["aswap_rule_wait_ms"], row["aswap_readback_ms"])


class RowTest(ModeCase):
    def test_the_row_names_the_mode_and_the_rule_and_has_the_totals(self) -> None:
        for mode, rule in MODES.items():
            with self.subTest(mode=mode):
                run, row = self.run_mode(mode)
                self.assertEqual({r["mode"] for r in run.csv_rows()}, {mode})
                self.assertEqual((row["mode"], row["mode_hooks"], row["mode_base"], row["aswap_rule"]),
                                 (mode, mode, "S1_swap_96g_golden", rule))
                self.assertEqual((row["swap_max_mb"], row["park_style"]), (96 * 1024, "live"))
                self.assertIn(f"mode={mode};", row["cell_extra"])
                turns = row["aswap_parked"]
                self.assertGreaterEqual(turns, 16)
                writes, idle = (0, turns) if rule == "pressure" else (turns, 0)
                self.assertEqual((row["aswap_reclaim_writes"], row["aswap_turn_idle"]), (writes, idle))
                self.assertEqual((row["aswap_readbacks"], row["hook_errors"], row["aswap_void"]),
                                 (row["hook_before_rewake_n"], 0, 0))
                # A row counts only with no hook error and with hook calls.
                self.assertEqual((row["hook_errors"], row["aswap_hook_errors"]), (0, 0))
                self.assertGreater(row["hook_calls"], 0)
                self.assertEqual(row["aswap_hook_calls"], row["hook_calls"])
                self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"], row["aswap_first_error"]), (0, "", ""))
                self.assertEqual((row["aswap_probe"], row["aswap_room_order"], row["aswap_room_pct"],
                                  row["aswap_reclaim_pct"]), ("mock_no_gate", "largest", 90, 80))
                for key, value in row.items():
                    if key.startswith("aswap_") and key.endswith("_kib"):
                        self.assertIs(type(value), int, key)

    def test_the_pressure_rule_runs_in_the_cell(self) -> None:
        # The stand-in run's cgroup gets a limit below what its VMs hold: the watch
        # takes 80% from idle VMs while the cell runs.
        real_setup = agent_swap_mode.SwapAgentMode.cell_setup

        def setup(self: agent_swap_mode.SwapAgentMode) -> None:
            real_setup(self)
            assert self.swap is not None
            (self.swap.parent / "memory.max").write_text(f"{100 * MIB}\n", encoding="utf-8")

        with mock.patch.object(agent_swap_mode.SwapAgentMode, "cell_setup", setup):
            run, row = self.run_mode("swap_agent", max_vms=16)
        self.assertEqual(run.rc, 0)
        self.assertGreater(row["aswap_pressure_events"], 0)
        self.assertGreater(row["aswap_reclaim_writes"], 0)
        self.assertEqual(row["aswap_asked_kib"] % (agent_swap_mode.MOCK_VM_BYTES * 8 // 10 // 1024), 0)
        self.assertEqual(row["aswap_row_void"], 0)

    def test_a_default_mode_has_no_column_of_these_modes(self) -> None:
        mh.load_mode_files()  # the two mode files are loaded and registered
        self.assertLessEqual(set(MODES), set(mh.MODE_HOOKS))
        run, row = self.run_mode("S1_swap_8g_golden")
        self.assertEqual(run.rc, 0)
        self.assertEqual([k for k in row if k.startswith(("aswap_", "hook_", "mode_"))], [])
        self.assertEqual((Rec.made, Rec.log), ([], []))


class VoidTest(ModeCase):
    def test_a_hook_error_makes_the_row_void(self) -> None:
        real = AgentSwap.parked

        def parked(self: AgentSwap, vm: str, pid: int) -> dict[str, Any]:
            if vm == "a0005":
                raise RuntimeError("the park of a0005 failed")
            return real(self, vm, pid)

        with mock.patch.object(Rec, "parked", parked):
            _, row = self.run_mode("swap_agent")
        self.assertEqual(row["end_cause"], "target_reached")  # the cell still ends as if all was well
        self.assertGreater(row["hook_errors"], 0)
        self.assertEqual(row["aswap_hook_errors"], row["hook_errors"])
        self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"]), (1, "hook_error"))

    def test_a_cell_whose_hooks_all_fail_is_void(self) -> None:
        boom = RuntimeError("the class is broken")
        with mock.patch.object(Rec, "turn_ended", side_effect=boom), mock.patch.object(Rec, "parked", side_effect=boom), \
                mock.patch.object(Rec, "before_wake", side_effect=boom):
            _, row = self.run_mode("swap_agent_turn_end")
        self.assertEqual(row["end_cause"], "target_reached")
        self.assertGreater(row["hook_calls"], 0)
        self.assertEqual((row["hook_errors"], row["aswap_hook_errors"]), (row["hook_calls"], row["hook_calls"]))
        self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"]), (1, "hook_error"))

    def test_the_class_does_no_work_before_the_set_up(self) -> None:
        class Odd(agent_swap_mode.SwapAgentMode):
            rule = "sometimes"

        with mock.patch.object(agent_swap_mode, "probe_gate") as gate, \
                mock.patch.object(agent_swap_mode.tempfile, "mkdtemp") as mkdtemp:
            odd = Odd(Path(self.td) / "no_such_cgroup", "firecracker")  # no error, no file, no thread
            plain = agent_swap_mode.SwapAgentMode(Path(self.td) / "no_such_cgroup", "mock")
            self.assertEqual((gate.call_count, mkdtemp.call_count, Rec.made), (0, 0, []))
            self.assertIsNone(plain.swap)
            cols = plain.columns()  # the row of a cell whose set-up never ran
            self.assertEqual((cols["aswap_row_void"], cols["aswap_row_void_why"], cols["aswap_probe"]),
                             (1, "no_hook_call", "not_checked"))
            with self.assertRaises(ValueError):
                odd.cell_setup()
            self.assertEqual(gate.call_count, 0)

    def test_a_refused_reclaim_makes_the_row_void(self) -> None:
        with mock.patch.object(AgentSwap, "_write_reclaim", side_effect=OSError(errno.EACCES, "denied")):
            _, row = self.run_mode("swap_agent_turn_end")
        self.assertGreater(row["aswap_reclaim_refused"], 0)
        self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"]), (1, "reclaim_refused_or_skipped"))
        self.assertIn("memory.reclaim: EACCES", row["aswap_first_error"])

    def test_a_skipped_reclaim_of_a_live_vm_makes_the_row_void(self) -> None:
        real = AgentSwap.turn_idle

        def wrong_pid(self: AgentSwap, vm: str, pid: int) -> dict[str, Any]:
            return real(self, vm, pid if vm != "a0002" else agent_swap_mode.MOCK_FIRST_PID + 5)

        with mock.patch.object(AgentSwap, "turn_idle", wrong_pid):
            _, row = self.run_mode("swap_agent")
        self.assertGreater(row["aswap_reclaim_skipped"], 0)
        self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"]), (1, "reclaim_refused_or_skipped"))

    def test_no_read_back_after_a_swap_out_makes_the_row_void(self) -> None:
        def kernel(path: Path, text: str) -> None:  # the memory goes to swap, and no scan shows it
            folder, want = Path(path).parent, int(text.split()[0])
            (folder / "memory.swap.current").write_text(f"{want}\n", encoding="utf-8")

        with mock.patch.object(AgentSwap, "_write_reclaim", side_effect=kernel):
            _, row = self.run_mode("swap_agent_turn_end")
        self.assertGreater(row["aswap_swap_out_kib"], 0)
        self.assertEqual(row["aswap_readback_kib"], 0)
        self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"]), (1, "no_readback_after_swap_out"))
        self.assertGreater(row["aswap_void"], 0)  # the class flagged each such read-back as well

    def test_children_that_do_not_sum_to_the_parent_make_the_row_void(self) -> None:
        per_vm = agent_swap_mode.MOCK_VM_BYTES // 1024
        tol = agent_swap_mode.SwapAgentMode
        sums = iter([
            # inside the tolerance: 5% of the parent, 16 MiB, and 1 MiB for each VM folder
            {"parent_kib": 100 * per_vm, "children_kib": 100 * per_vm - (5 * per_vm + tol.SUM_TOL_KIB + 100 * 1024),
             "children": 100, "children_unread": 0},
            # one KiB past it
            {"parent_kib": 100 * per_vm, "children_kib": 100 * per_vm - (5 * per_vm + tol.SUM_TOL_KIB + 100 * 1024) - 1,
             "children": 100, "children_unread": 0},
        ])
        with mock.patch.object(AgentSwap, "memory_sum", side_effect=lambda: next(sums)), \
                mock.patch.object(tol, "SUM_EVERY", 12):
            _, row = self.run_mode("swap_agent")
        self.assertEqual((row["aswap_sum_checks"], row["aswap_sum_bad"]), (2, 1))
        self.assertEqual(row["aswap_sum_worst_kib"], 5 * per_vm + tol.SUM_TOL_KIB + 100 * 1024 + 1)
        self.assertEqual((row["aswap_row_void"], row["aswap_row_void_why"]), (1, "children_sum"))
        self.assertEqual((row["aswap_sum_tol_pct"], row["aswap_sum_tol_kib"], row["aswap_sum_tol_vm_kib"]),
                         (5, 16 * 1024, 1024))

    def test_a_child_whose_memory_cannot_be_read_makes_the_row_void(self) -> None:
        bad = {"parent_kib": 1000, "children_kib": 1000, "children": 4, "children_unread": 1}
        with mock.patch.object(AgentSwap, "memory_sum", return_value=bad):
            _, row = self.run_mode("swap_agent")
        self.assertEqual((row["aswap_sum_bad"], row["aswap_row_void_why"]), (row["aswap_sum_checks"], "children_sum"))

    def test_the_stand_in_tree_sums_to_its_parent(self) -> None:
        _, row = self.run_mode("swap_agent", max_vms=40)
        self.assertEqual((row["aswap_sum_checks"] >= 2, row["aswap_sum_bad"], row["aswap_sum_worst_kib"]), (True, 0, 0))


class TeardownTest(ModeCase):
    def test_every_folder_is_removed_through_the_class_after_the_last_vm(self) -> None:
        run, row = self.run_mode("swap_agent_turn_end")
        self.assertEqual([call for call, _ in Rec.log[-8:]], ["remove_cgroup"] * 8)
        self.assertEqual(sorted(name for call, name in Rec.log if call == "remove_cgroup"),
                         [f"a{idx:04d}" for idx in range(8)])
        self.assertEqual((row["aswap_removed"], row["aswap_remove_refused"], row["aswap_busy_left"], row["procs_left"]),
                         (8, 0, 0, 0))
        self.assertFalse(Rec.made[0].parent.exists())  # the stand-in tree is gone with the cell
        self.assertIsNone(Rec.made[0]._watch)

    def test_the_watch_ends_with_the_cell(self) -> None:
        with mock.patch.object(Rec, "watch_pressure", autospec=True, side_effect=AgentSwap.watch_pressure) as watch:
            self.run_mode("swap_agent")
        watch.assert_called_once()
        self.assertIsNone(Rec.made[0]._watch)
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith("aswap-")])

    def test_a_folder_that_holds_a_process_is_counted_and_stops_the_next_cell(self) -> None:
        parent = Path(self.td) / "run_cg"
        (parent / "vm_old").mkdir(parents=True)
        (parent / "cgroup.subtree_control").write_text("", encoding="utf-8")
        (parent / "vm_old" / "cgroup.procs").write_text("4242\n", encoding="utf-8")
        # The class's helper and the harness's own count see the same folder.
        self.assertEqual(agent_swap.busy_children(parent), ["vm_old"])
        self.assertEqual(mh.procs_in_tree(parent), 1)
        self.assertEqual(mh.stale_cgroups(Path(self.td), prefix="run_"), (["run_cg"], []))
        mh.load_mode_files()
        mode = mh.hooks_for_mode("swap_agent", parent, "firecracker")
        assert isinstance(mode, agent_swap_mode.SwapAgentMode)
        with mock.patch.dict("os.environ", {agent_swap_mode.PROBE_ENV: self.probe_file(self.host_line(), YES)}):
            with self.assertRaises(RuntimeError) as caught:
                mode.cell_setup()
        self.assertIn("1 child cgroup(s) of the run's cgroup hold a process", str(caught.exception))
        self.assertEqual(Rec.log, [])
        # A VM folder that the kernel does not let go is counted at the tear-down.
        (parent / "vm_old" / "cgroup.procs").write_text("", encoding="utf-8")
        with mock.patch.dict("os.environ", {agent_swap_mode.PROBE_ENV: self.probe_file(self.host_line(), YES)}):
            mode.cell_setup()
        folder = mode.vm_cgroup("a0000")
        (folder / "cgroup.procs").write_text("77\n", encoding="utf-8")
        mode.cell_teardown()
        cols = mode.columns()
        self.assertEqual((cols["aswap_remove_refused"], cols["aswap_busy_left"]), (1, 1))


class GateTest(ModeCase):
    def refused(self, *lines: str, missing: bool = False) -> dict[str, Any]:
        path = str(Path(self.td) / "none.txt") if missing else self.probe_file(*lines)
        run, row = self.run_mode("swap_agent", **{agent_swap_mode.PROBE_ENV: path})
        self.assertEqual((row["end_cause"], row["n_ok"], row["aswap_probe"]), ("harness_error", 0, "refused"))
        self.assertEqual((Rec.made, Rec.log), ([], []))  # no VM, no folder, no class
        self.assertEqual((row["hook_calls"], row["aswap_row_void"], row["aswap_row_void_why"]), (0, 1, "no_hook_call"))
        self.assertNotIn(self.td, str(row))
        return {"text": str(row) + run.stdout}

    def test_a_cell_does_not_start_without_the_probes_file(self) -> None:
        got = self.refused(missing=True)
        self.assertIn("the probe's output cannot be read", got["text"])

    def test_a_cell_does_not_start_on_the_output_of_another_boot(self) -> None:
        other = self.host_line().replace("boot_id=", "boot_id=0")
        got = self.refused(other, YES)
        self.assertIn("not from this boot of this host", got["text"])

    def test_a_cell_does_not_start_without_the_yes(self) -> None:
        got = self.refused(self.host_line(), YES.replace("=yes", "=no"))
        self.assertIn("has no line with process_vm_readv_reads_back_private_file=yes", got["text"])
        self.refused(self.host_line(), "DECIDE nothing: the page-out moved no page")
        self.refused(self.host_line(), "NO_SWAP /proc/swaps lists no swap area")

    def test_only_the_last_probe_run_in_the_file_counts(self) -> None:
        other = self.host_line().replace("boot_id=", "boot_id=0")
        no = YES.replace("=yes", "=no")
        # An old boot's yes, then this boot's no.
        got = self.refused(other, YES, self.host_line(), no)
        self.assertIn("has no line with process_vm_readv_reads_back_private_file=yes", got["text"])
        # This boot's yes, then a later run of another boot.
        got = self.refused(self.host_line(), YES, other, YES)
        self.assertIn("not from this boot of this host", got["text"])
        # A yes that stands before the first host line belongs to no run.
        self.refused(YES, self.host_line())
        # This boot's no, then this boot's yes: the last run counts.
        with mock.patch.dict("os.environ", {agent_swap_mode.PROBE_ENV: self.probe_file(self.host_line(), no,
                                                                                      self.host_line(), YES)}):
            self.assertEqual(agent_swap_mode.probe_gate("firecracker"), "ok")

    def test_a_cell_starts_on_the_yes_of_this_boot(self) -> None:
        path = self.probe_file(self.host_line(), "kind=file pages=4096", YES)
        run, row = self.run_mode("swap_agent_turn_end", **{agent_swap_mode.PROBE_ENV: path})
        self.assertEqual((run.rc, row["end_cause"], row["n_ok"], row["aswap_probe"]), (0, "target_reached", 8, "ok"))

    def test_the_real_runtime_always_asks_for_the_file(self) -> None:
        with mock.patch.dict("os.environ"), \
                mock.patch.object(agent_swap_mode, "PROBE_DEFAULT", Path(self.td) / "default.txt"):
            import os
            os.environ.pop(agent_swap_mode.PROBE_ENV, None)
            self.assertEqual(agent_swap_mode.probe_gate("mock"), "mock_no_gate")
            with self.assertRaises(RuntimeError) as caught:
                agent_swap_mode.probe_gate("firecracker")
            self.assertNotIn(self.td, str(caught.exception))
            (Path(self.td) / "default.txt").write_text(self.host_line() + "\n" + YES + "\n", encoding="utf-8")
            self.assertEqual(agent_swap_mode.probe_gate("firecracker"), "ok")


if __name__ == "__main__":
    unittest.main()
