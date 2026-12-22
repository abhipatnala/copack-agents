"""The tuned swap settings as modes of the density harness (E-MEM-2, E-MEM-2b).

Each mode is a file benchmarks/mode_tuned_<setting>.py. The runs here are mock
runs, and the kernel files are a stand-in tree (COPACK_TUNING_ROOT).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh
from tests import test_mem_harness_seam as seam
from tests.test_host_tuning import ALL_ON, CHANGES, MIB, REPO, Tree
from tests.test_mem_harness_common import FAKE_ENV, TEST_COMMIT, MockRun

MODES = {f"tuned_{setting}": setting for setting in ht.SETTINGS}

# A cell that lasts long enough to be stopped: the mode "all" with a slow turn end.
SLOW_CELL = """
import sys, time
from pathlib import Path
from benchmarks import density_stress, host_tuning as ht, mem_harness as mh

@mh.register_mode
class Slow(ht.TunedMode):
    name = "tuned_all_slow"
    setting = "all"
    def turn_ended(self, vm):
        time.sleep(0.3)

density_stress.REPO_DIR = Path(sys.argv[1])
sys.exit(density_stress.main(sys.argv[2:]))
"""


def tree_for_a_run(td: str) -> Tree:
    tree = Tree(td)
    tree.use_real_stat()  # the mode uses the real os.stat
    return tree


class ModesTest(unittest.TestCase):
    def setUp(self) -> None:
        mh.load_mode_files()

    def test_each_setting_is_a_mode_in_its_own_file(self) -> None:
        tuned = {name: cls for name, cls in mh.MODE_HOOKS.items() if name.startswith("tuned_")}
        self.assertEqual(sorted(tuned), sorted(MODES))
        self.assertEqual(len(MODES), 12)
        for name, cls in tuned.items():
            self.assertEqual((cls.setting, cls.base), (MODES[name], "S1_swap_96g_golden"))  # type: ignore[attr-defined]
            self.assertEqual(cls.__module__, f"benchmarks.mode_{name}")
            self.assertTrue((REPO / "benchmarks" / f"mode_{name}.py").is_file())
        self.assertEqual(mh._mode_file_errors, {})

    def test_all_settings_on_is_one_command(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = tree_for_a_run(td)
            before = tree.values()
            during: list[dict[str, str]] = []

            def look(_self: object, _vm: object) -> None:
                during.append(tree.values())

            with mock.patch.object(ht.TunedMode, "turn_ended", look):
                run = MockRun(td, modes=("tuned_all",), max_vms=16).run(COPACK_TUNING_ROOT=str(tree.root))
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            # During the cell every file holds its tuned value.
            self.assertGreaterEqual(len(during), 16)
            for seen in during:
                self.assertEqual(seen, {**before, **ALL_ON})
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["mode"], row["mode_base"], row["end_cause"], row["n_ok"], row["hook_errors"]),
                             ("tuned_all", "S1_swap_96g_golden", "target_reached", 16, 0))
            self.assertEqual({k: v for k, v in row.items() if k.startswith("tuned_")}, {
                "tuned_setting": "all", "tuned_applied": 1, "tuned_restored": 1,
                "tuned_zswap_enabled": "Y", "tuned_zswap_max": str(1024 * MIB),
                "tuned_memory_high": str(4864 * MIB), "tuned_page_cluster": "0",
                "tuned_swappiness": "100", "tuned_ksm_run": "1", "tuned_ksm_advisor": "scan-time",
                "tuned_lru_gen": "0", "tuned_ksm_merge": "1", "tuned_ksm_sharing_max": 0,
                "tuned_swap_disk": "standin_swap", "tuned_data_disk": "standin_data",
                "tuned_reclaim_writes": 0, "tuned_reclaim_errors": 0, "tuned_reclaim_asked_mb": 0.0,
            })
            # After the cell the host is as it was.
            self.assertEqual(tree.values(), before)
            self.assertFalse((tree.root / "journal.json").exists())

    def test_each_mode_applies_and_restores_its_own_setting(self) -> None:
        for name, setting in MODES.items():
            with self.subTest(mode=name), tempfile.TemporaryDirectory() as td:
                tree = tree_for_a_run(td)
                before = tree.values()
                during: list[dict[str, str]] = []
                with mock.patch.object(ht.TunedMode, "turn_ended", lambda _s, _v: during.append(tree.values())):
                    run = MockRun(td, modes=(name,), max_vms=8).run(COPACK_TUNING_ROOT=str(tree.root))
                self.assertEqual(run.rc, 0, run.stdout[-1500:])
                self.assertEqual(during[0], {**before, **CHANGES[setting]})
                row = run.jsonl("density.jsonl")[0]
                self.assertEqual((row["tuned_setting"], row["tuned_applied"], row["tuned_restored"],
                                  row["hook_errors"]), (setting, 1, 1, 0))
                self.assertEqual(tree.values(), before)

    def test_a_refused_setting_ends_the_cell_before_any_vm_with_one_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = tree_for_a_run(td)
            (tree.root / "sys" / "kernel" / "mm" / "lru_gen" / "enabled").unlink()
            before = tree.values()
            turns: list[object] = []
            with mock.patch.object(ht.TunedMode, "turn_ended", lambda _s, vm: turns.append(vm)):
                run = MockRun(td, modes=("tuned_all", "S0_noswap_golden"), max_vms=16).run(
                    COPACK_TUNING_ROOT=str(tree.root))
            self.assertEqual(run.rc, 1)
            rows = run.jsonl("density.jsonl")
            self.assertEqual([(r["mode"], r["end_cause"], r["n_ok"]) for r in rows],
                             [("tuned_all", "harness_error", 0), ("S0_noswap_golden", "target_reached", 16)])
            self.assertEqual(turns, [])  # no VM of the tuned cell had a turn
            said = [ln for ln in run.stdout.splitlines() if "refused" in ln]
            self.assertEqual(len(said), 1, run.stdout[-2000:])
            self.assertIn("tuned setting 'all' refused: lru_gen", said[0])
            self.assertIn("in the kernel from 6.1", said[0])
            self.assertEqual((rows[0]["tuned_applied"], rows[0]["tuned_restored"]), (0, 0))
            self.assertEqual(tree.values(), before)

    def test_a_mock_run_without_a_stand_in_tree_touches_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(ht, "_put", side_effect=AssertionError("a write")), \
                mock.patch.object(ht, "_text", side_effect=AssertionError("a read")), \
                mock.patch.object(ht, "process_merge", side_effect=AssertionError("the real prctl")):
            run = MockRun(td, modes=("tuned_all", "tuned_reclaim_psi"), max_vms=8).run(COPACK_TUNING_ROOT=None)
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            for row, setting in zip(run.jsonl("density.jsonl"), ("all", "reclaim_psi")):
                self.assertEqual((row["tuned_setting"], row["tuned_applied"], row["hook_errors"]), (setting, 0, 0))

    def test_a_real_run_gets_the_real_roots_and_never_a_stand_in(self) -> None:
        cell = ht.cell_for_mode("all", Path("/sys/fs/cgroup/run"), "firecracker", environ={},
                                argv=["density_stress", "--work-dir", "/mnt/data/coloc"])
        self.assertEqual((cell.sys_root, cell.proc_root, cell.cgroup_dir, cell.data_dir, cell.journal),
                         (Path("/sys"), Path("/proc"), Path("/sys/fs/cgroup/run"), Path("/mnt/data/coloc"),
                          Path(ht.REAL_JOURNAL)))
        self.assertTrue(cell.expect_high)
        self.assertFalse(cell.dry)
        cell = ht.cell_for_mode("all", Path("cg"), "firecracker", argv=["x", "--work-dir=/a"],
                                environ={"COPACK_TUNING_DATA_DIR": "/b", "COPACK_TUNING_JOURNAL": "/c/j"})
        self.assertEqual((cell.data_dir, cell.journal), (Path("/b"), Path("/c/j")))
        self.assertEqual(ht.cell_for_mode("all", Path("cg"), "firecracker", environ={}, argv=[]).data_dir,
                         Path(ht.DEFAULT_WORK_DIR))
        with self.assertRaises(ht.SettingRefused):
            ht.cell_for_mode("all", Path("cg"), "firecracker", environ={"COPACK_TUNING_ROOT": "/tmp/x"}, argv=[])

    def test_default_mode_rows_are_unchanged_with_the_modes_loaded(self) -> None:
        self.assertIn("tuned_all", mh.MODE_HOOKS)
        result = unittest.TestResult()
        unittest.defaultTestLoader.loadTestsFromTestCase(seam.DefaultModeRowsTest).run(result)
        self.assertEqual(result.testsRun, 3)  # the class has three tests on this tree
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)


class KillTest(unittest.TestCase):
    def test_sigterm_during_a_cell_restores_the_host_and_writes_the_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = tree_for_a_run(td)
            before = tree.values()
            run = MockRun(td, modes=("tuned_all_slow",), max_vms=64)
            env = {**os.environ, **FAKE_ENV, "COPACK_RAW_DIR": str(Path(td) / "raw"),
                   "COPACK_COMMIT": TEST_COMMIT, "COPACK_PATCH_SHA": "", "COPACK_TUNING_ROOT": str(tree.root)}
            proc = subprocess.Popen(
                [sys.executable, "-c", SLOW_CELL, str(Path(td) / "no-git"), *run.argv],
                cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            self.addCleanup(proc.stdout.close)  # type: ignore[union-attr]
            self.addCleanup(proc.kill)
            deadline = time.monotonic() + 60.0
            while tree.values() != {**before, **ALL_ON} and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(tree.values(), {**before, **ALL_ON})  # the cell is running, tuned
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=120)
            self.assertEqual(proc.returncode, 128 + signal.SIGTERM, out[-2000:])
            self.assertEqual(tree.values(), before)
            self.assertFalse((tree.root / "journal.json").exists())
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["status"], row["tuned_applied"], row["tuned_restored"], row["hook_errors"]),
                             ("DONE:stopped by SIGTERM", 1, 1, 0))
            self.assertLess(row["n_ok"], 64)


if __name__ == "__main__":
    unittest.main()
