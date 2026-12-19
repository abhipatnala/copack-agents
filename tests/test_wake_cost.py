"""What a wake costs, by dirty-set size and by restore path (benchmarks/wake_cost.py, E-MEM-7).

Every run is on the mock runtime.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import density_stress, mem_modes, wake_cost
from benchmarks import mem_harness as mh
from copack_agents.cgroup import CgroupV2Controller
from tests.test_mem_harness_common import FAKE_ENV, TEST_COMMIT, MockRun, env

HC = mem_modes.HarnessCoordinator
VM = wake_cost.AGENT
LISTS = ("freeze_ms", "ssd_kb", "ssd_exact", "wake_ms", "admit_wait_ms", "restore_ms", "first_cmd_ms", "rss_before_kb",
         "rss_wake_kb", "rss_cmd_kb", "vm_minflt", "vm_majflt", "vm_read_kb", "pager_read_kb", "pager_faults",
         "pager_delta_pages", "pager_golden_pages", "pager_zero_pages", "pager_prefetch_pages", "pager_bytes_kb")


class CostRun(MockRun):
    """One mock run through the wake cost's own command line."""

    def __init__(self, tmp: str, path: str, heap_mb: int, *extra: str, memory_max_mb: int = 1024) -> None:
        super().__init__(tmp, *extra, memory_max_mb=memory_max_mb)
        for word in ("--modes", "--max-vms"):  # the path names the mode, and the ramp has one VM
            i = self.argv.index(word)
            del self.argv[i:i + 2]
        self.argv = ["--path", path, "--heap-mb", str(heap_mb), *self.argv]

    def run(self, **env_values: str | None) -> "CostRun":
        buf = io.StringIO()
        base = {**FAKE_ENV, "COPACK_RAW_DIR": str(self.tmp / "raw"),
                "COPACK_COMMIT": TEST_COMMIT, "COPACK_PATCH_SHA": ""}
        with env(**{**base, **env_values}), contextlib.redirect_stdout(buf), \
                mock.patch.object(density_stress, "REPO_DIR", self.tmp / "no-git"):
            self.rc = wake_cost.main(self.argv)
        self.stdout = buf.getvalue()
        return self

    def row(self) -> dict[str, Any]:
        rows = self.jsonl("density.jsonl")
        assert len(rows) == 1, self.stdout[-2000:]
        return rows[0]


class CostTest(unittest.TestCase):
    def tearDown(self) -> None:
        self.assertIsNone(density_stress._SWEEP_HOOK)
        self.assertIsNone(wake_cost._current)
        self.assertEqual([m for m in mh.MODE_HOOKS if m.startswith("wakecost")], [])

    def test_a_set_freezes_and_wakes_one_vm_ten_times_with_a_row_value_for_each_wake(self) -> None:
        calls: list[tuple[str, str]] = []
        real_freeze, real_restore = HC._freeze_vm, HC._restore_frozen

        def freeze(self: Any, rec: Any) -> None:
            calls.append(("freeze", rec.agent_id))
            real_freeze(self, rec)

        def restore(self: Any, rec: Any) -> None:
            calls.append(("thaw", rec.agent_id))
            real_restore(self, rec)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "_freeze_vm", freeze), \
                mock.patch.object(HC, "_restore_frozen", restore):
            run = CostRun(td, "pager", 64).run()
            row = run.row()
        self.assertEqual(run.rc, 0, run.stdout[-2000:])
        self.assertEqual((row["mode"], row["mode_base"], row["end_cause"], row["n_ok"], row["hook_errors"]),
                         ("wakecost_pager_h64", "V2_uffd_noswap", "target_reached", 1, 0))
        self.assertEqual((row["cost_end"], row["cost_valid"], row["cost_wakes"], row["cost_wakes_ok"]),
                         ("ok", 1, 10, 10))
        self.assertEqual((row["cost_path"], row["cost_heap_mb"], row["cost_guest_mem_mb"]), ("pager", 64, 672))
        # Ten wakes of the one VM, each after a freeze, and the freeze that ends the last pager.
        own = [what for what, vm in calls if vm == VM]
        self.assertEqual(own, ["freeze", "thaw"] * 10 + ["freeze"])
        for key in LISTS:
            self.assertEqual(len(row[f"cost_{key}"]), 10, key)
        self.assertTrue(all(ms > 0 for ms in row["cost_freeze_ms"] + row["cost_wake_ms"]))
        self.assertTrue(all(kb > 0 for kb in row["cost_ssd_kb"] + row["cost_rss_cmd_kb"] + row["cost_rss_before_kb"]))
        for wake, wait, restore in zip(row["cost_wake_ms"], row["cost_admit_wait_ms"], row["cost_restore_ms"]):
            self.assertLessEqual(wait + restore, wake + 0.2)  # the split is inside the wake time
        self.assertEqual(row["cost_ssd_exact"], [1] * 10)  # no other freeze in the same moment
        self.assertGreater(row["cost_dirty_pages"], 0)
        self.assertEqual(row["cost_dirty_kb"], row["cost_dirty_pages"] * 4)
        self.assertEqual(row["cost_oom_kills"], 0)
        # The mock has no process: the counts that come from /proc and from the pager say "not seen".
        self.assertEqual(set(row["cost_vm_minflt"] + row["cost_pager_faults"] + row["cost_pager_bytes_kb"]), {-1})
        self.assertIn("10 of 10 wakes", run.stdout)

    def test_each_path_runs_on_its_mode(self) -> None:
        for path, base in (("pager", "V2_uffd_noswap"), ("clustered", "V2_smart_uffd_noswap"),
                           ("file", "V2_file_noswap")):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as td:
                run = CostRun(td, path, 64, "--wakes", "2").run()
                row = run.row()
                self.assertEqual((row["mode"], row["mode_base"], row["cost_path"], row["cost_end"]),
                                 (f"wakecost_{path}_h64", base, path, "ok"), run.stdout[-1500:])
                self.assertEqual(len(row["cost_wake_ms"]), 2)

    def test_the_heap_sizes_of_the_plan_and_the_larger_guest(self) -> None:
        pages = []
        for heap, guest in ((0, 672), (64, 672), (256, 672), (512, 672), (1024, 2048)):
            with self.subTest(heap=heap), tempfile.TemporaryDirectory() as td:
                run = CostRun(td, "pager", heap, "--wakes", "2", "--guest-mem-mb", str(guest),
                              memory_max_mb=5120).run()
                row = run.row()
                self.assertEqual((row["cost_end"], row["cost_valid"], row["end_cause"]), ("ok", 1, "target_reached"),
                                 run.stdout[-1500:])
                self.assertEqual((row["cost_heap_mb"], row["cost_guest_mem_mb"], row["guest_mem_mb"]),
                                 (heap, guest, guest))
                self.assertEqual(row["mode"], f"wakecost_pager_h{heap}")
                pages.append(row["cost_dirty_pages"])
        self.assertEqual(pages[0], 0)             # no heap page written
        self.assertEqual(pages, sorted(pages))    # a larger heap is a larger dirty set
        self.assertGreater(pages[4], pages[1])

    def test_a_heap_check_that_fails_after_a_wake_makes_the_set_void(self) -> None:
        for reply in ("FAIL 7", "OK 5 5 2"):  # a wrong page, and another dirty set than before the freeze
            seen = [0]
            real = HC.run_guest_cmd

            def cmd(self: Any, agent_id: str, text: str, timeout_s: float = 60.0, reply: str = reply,
                    seen: list[int] = seen) -> str:
                if agent_id == VM and text == "VERIFY_DIRTY":
                    seen[0] += 1
                    if seen[0] == 3:
                        return reply
                return real(self, agent_id, text, timeout_s)

            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(HC, "run_guest_cmd", cmd):
                run = CostRun(td, "pager", 64).run()
                row = run.row()
                self.assertEqual((row["cost_end"], row["cost_valid"], row["cost_wakes_ok"]),
                                 ("heap_check_failed", 0, 2))
                self.assertEqual(len(row["cost_wake_ms"]), 2)  # the wakes before it are in the row
                self.assertIn("VERIFY failed", row["cost_first_error"])
                self.assertEqual((row["end_cause"], run.rc), ("sweep_failed", 1))

    def test_a_wake_that_fails_makes_the_set_failed(self) -> None:
        seen = [0]
        real = HC._restore_frozen

        def restore(self: Any, rec: Any) -> None:
            if rec.agent_id == VM:
                seen[0] += 1
                if seen[0] == 2:
                    raise RuntimeError("the pager did not start")
            real(self, rec)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "_restore_frozen", restore):
            run = CostRun(td, "clustered", 64).run()
            row = run.row()
        self.assertEqual((row["cost_end"], row["cost_valid"], row["cost_wakes_ok"]), ("wake_failed", 0, 1))
        self.assertIn("the pager did not start", row["cost_first_error"])
        self.assertEqual((row["end_cause"], run.rc), ("harness_error", 1))

    def test_a_kill_in_the_set_names_the_end(self) -> None:
        killed: list[str] = []
        real_cmd, real_snap = HC.run_guest_cmd, CgroupV2Controller.snapshot

        def cmd(self: Any, agent_id: str, text: str, timeout_s: float = 60.0) -> str:
            if agent_id == VM and text == "VERIFY_DIRTY" and not killed:
                killed.append(agent_id)
                self._guests.pop(agent_id, None)
                raise mem_modes.VMDead(f"mock guest {agent_id} is not running")
            return real_cmd(self, agent_id, text, timeout_s)

        def snap(self: Any) -> Any:
            out = real_snap(self)
            out.oom_kill_events = len(killed)
            return out

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "run_guest_cmd", cmd), \
                mock.patch.object(CgroupV2Controller, "snapshot", snap):
            run = CostRun(td, "pager", 64).run()
            row = run.row()
        self.assertEqual((row["cost_end"], row["cost_valid"], row["cost_oom_kills"], row["cost_wakes_ok"]),
                         ("oom_kill", 0, 1, 0))
        self.assertEqual(row["end_cause"], "oom_kill")

    def test_the_pagers_counts_of_each_wake_are_in_the_row(self) -> None:
        # The mock has no pager. Here each freeze of the VM leaves the file that a pager
        # writes when it ends, and gives it to the coordinator as the real freeze does.
        n = [0]
        real = HC._mock_freeze

        def freeze(self: Any, rec: Any) -> None:
            if rec.agent_id == VM:
                n[0] += 1
                rec.uffd_stats_path.write_text(json.dumps({
                    "demand_faults": 100 + n[0], "golden_pages": 7, "delta_pages": 1000 + n[0], "zero_pages": 3,
                    "coalesced_extra_pages": 0, "prefetch_pages": 20, "io_gate_yields": 0,
                    "read_bytes": 4096 * (1000 + n[0])}), encoding="utf-8")
                self._collect_uffd_stats(rec)
                assert not rec.uffd_stats_path.exists()  # the coordinator took it, as before
            real(self, rec)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "_mock_freeze", freeze):
            run = CostRun(td, "pager", 64, "--wakes", "3").run()
            row = run.row()
            summary = run.summary()[-1]["coordinator_summary"]
        self.assertEqual(row["cost_end"], "ok", run.stdout[-1500:])
        # Freeze 1 ends the pager of the fork. Freezes 2 to 4 end the pagers of wakes 1 to 3.
        self.assertEqual(row["cost_pager_faults"], [102, 103, 104])
        self.assertEqual(row["cost_pager_delta_pages"], [1002, 1003, 1004])
        self.assertEqual(row["cost_pager_bytes_kb"], [4008, 4012, 4016])
        self.assertEqual(row["cost_pager_golden_pages"], [7, 7, 7])
        self.assertEqual(row["cost_pager_prefetch_pages"], [20, 20, 20])
        self.assertEqual(summary["uffd_prefetch_pages"], 80)  # the coordinator's own count is whole

    def test_without_its_call_after_the_ramp_the_row_says_that_no_wake_ran(self) -> None:
        cls = wake_cost.make_mode("pager", 64)
        mh.register_mode(cls)
        try:
            with tempfile.TemporaryDirectory() as td:
                row = MockRun(td, modes=(cls.name,), max_vms=1).run().jsonl("density.jsonl")[0]
        finally:
            del mh.MODE_HOOKS[cls.name]
        self.assertEqual((row["end_cause"], row["cost_end"], row["cost_valid"]), ("target_reached", "not_run", 0))


class UnitTest(unittest.TestCase):
    def test_the_dirty_set_is_the_heap_that_was_asked_within_one_percent(self) -> None:
        self.assertTrue(wake_cost.heap_as_asked(0, 0))
        self.assertTrue(wake_cost.heap_as_asked(64 * 256, 64))
        self.assertTrue(wake_cost.heap_as_asked(1024 * 256 - 2000, 1024))
        self.assertFalse(wake_cost.heap_as_asked(1, 0))
        self.assertFalse(wake_cost.heap_as_asked(40 * 256, 64))     # uniform touches that hit a page twice
        self.assertFalse(wake_cost.heap_as_asked(512 * 256, 1024))  # a heap that the guest cut to its size

    def test_faults_and_bytes_of_a_process_are_read_from_proc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "4242"
            folder.mkdir()
            (folder / "stat").write_text(
                "4242 (fire cracker) S 1 4242 4242 0 -1 4194560 1234 0 56 0 10 20 0 0 20 0 2 0 100 0 0\n")
            (folder / "io").write_text("rchar: 9\nwchar: 9\nread_bytes: 8192000\nwrite_bytes: 4096\n")
            self.assertEqual(wake_cost.proc_counters(4242, Path(td)),
                             {"minflt": 1234, "majflt": 56, "read_kb": 8000})
            self.assertEqual(wake_cost.proc_counters(4243, Path(td)), {"minflt": -1, "majflt": -1, "read_kb": -1})
            self.assertEqual(wake_cost.proc_counters(0, Path(td)), {"minflt": -1, "majflt": -1, "read_kb": -1})


class CommandLineTest(unittest.TestCase):
    def refused(self, td: str, path: str, heap: int, *argv: str) -> str:
        run = CostRun(td, path, heap, *argv, memory_max_mb=5120)
        with self.assertRaises(ValueError) as caught:
            run.run()
        for name in ("out", "work", "runs"):
            self.assertFalse((run.tmp / name).exists())  # before any file
        self.assertEqual([m for m in mh.MODE_HOOKS if m.startswith("wakecost")], [])
        return str(caught.exception)

    def test_a_heap_larger_than_the_guests_is_refused_before_any_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIn("from 0 to 512, the heap of a guest of 672 MiB, got 513", self.refused(td, "pager", 513))
            self.assertIn("from 0 to 512", self.refused(td, "file", 1024))  # 1,024 MiB needs the larger guest
            self.assertIn("from 0 to 1888, the heap of a guest of 2048 MiB, got 1889",
                          self.refused(td, "pager", 1889, "--guest-mem-mb", "2048"))
            self.assertIn("got -1", self.refused(td, "pager", -1))

    def test_other_sets_that_cannot_run_are_refused_before_any_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIn("--wakes must be from 1 to 1000", self.refused(td, "pager", 64, "--wakes", "0"))
            self.assertIn("--wakes must be from 1 to 1000", self.refused(td, "pager", 64, "--wakes", "1001"))
            self.assertIn("C guest", self.refused(td, "pager", 64, "--workload", "py314"))
            self.assertIn("--modes is not an option", self.refused(td, "pager", 64, "--modes", "V2_file_noswap"))
            self.assertIn("--max-vms is not an option", self.refused(td, "pager", 64, "--max-vms", "8"))
            self.assertIn("--wake-timeout-s", self.refused(td, "pager", 64, "--wake-timeout-s", "nan"))
            run = CostRun(td, "pager", 512, memory_max_mb=512)  # the VM does not fit below the cap
            with self.assertRaises(ValueError) as caught:
                run.run()
            self.assertIn("below the admission cap", str(caught.exception))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            wake_cost.main(["--path", "swap", "--heap-mb", "64", "--runtime", "mock"])

    def test_each_set_of_the_plan_passes_the_check_with_nothing_started(self) -> None:
        for path in wake_cost.PATHS:
            for heap, guest in ((0, 672), (64, 672), (256, 672), (512, 672), (1024, 2048)):
                with self.subTest(path=path, heap=heap), tempfile.TemporaryDirectory() as td:
                    run = CostRun(td, path, heap, "--guest-mem-mb", str(guest), "--check-only",
                                  "--fd-limit", "4096", memory_max_mb=5120).run()
                    self.assertEqual(run.rc, 0, run.stdout)
                    self.assertIn("every check passed for 1 mode(s) with 1 VMs", run.stdout)
                    self.assertFalse((run.tmp / "work").exists())


if __name__ == "__main__":
    unittest.main()
