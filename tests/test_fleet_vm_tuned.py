"""Live VMs under tuned swap: the one seam to the settings, in the mock runtime."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import env, patched, short_tmpdir

HAS_SETTINGS = importlib.util.find_spec("benchmarks.host_tuning") is not None
TUNED = {"sandbox_mode": "swap_tuned", "swap_max_mb": 4096, "tuned_setting": "all"}


class Cell:
    """Stands for the settings' cell: writes when it is set up and torn down."""

    def __init__(self, events: list, fail: str = "") -> None:
        self.events, self.fail = events, fail

    def set_up(self) -> None:
        self.events.append("set_up")
        if self.fail == "set_up":
            raise RuntimeError("tuned setting 'all' refused: no swap area is active")

    def tear_down(self) -> None:
        self.events.append("tear_down")
        if self.fail == "tear_down":
            raise RuntimeError("tuned setting 'all': a value cannot be put back")

    def columns(self) -> dict:
        return {"tuned_setting": "all", "tuned_applied": 1}


def seam(events: list, fail: str = ""):
    def make(setting, parent_cgroup, runtime, work_dir):
        events.append(("cell", setting, runtime))
        return Cell(events, fail)

    return make


class TestTunedSwap(unittest.TestCase):
    def test_the_settings_are_applied_before_the_first_vm_and_put_back_after_the_last(self) -> None:
        fleet = small_fleet(3, calls=2)
        events: list = []
        real_golden = fcr.FCSandboxRuntime._ensure_golden
        real_stop = fcr.FCCoordinator.stop

        def golden(self) -> None:
            events.append("first_vm") if "first_vm" not in events else None
            real_golden(self)

        def fc_stop(self) -> None:
            real_stop(self)
            events.append("vms_stopped")

        with short_tmpdir() as td:
            with patched(fcr, tuned_swap_cell=seam(events)), patched(
                fcr.FCSandboxRuntime, _ensure_golden=golden
            ), patched(fcr.FCCoordinator, stop=fc_stop):
                row, _, _ = run_fleet(td, "t", fleet, TUNED)
            plain, _, _ = run_fleet(td, "p", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096})
        self.assertEqual(events, [("cell", "all", "mock"), "set_up", "first_vm", "vms_stopped", "tear_down"])
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["sandbox_mode"], row["admission_gated"]), ("swap_tuned", 0))
        self.assertEqual((row["tuned_setting"], row["tuned_applied"]), ("all", 1))
        self.assertEqual((plain["tuned_setting"], plain["tuned_applied"]), ("", ""))
        self.assertEqual((row["freezes"], row["peak_live_sandboxes"]), (0, 3))

    def test_a_refused_setting_starts_no_vm_and_is_put_back(self) -> None:
        events: list = []
        with short_tmpdir() as td, patched(fcr, tuned_swap_cell=seam(events, fail="set_up")):
            with self.assertRaises(RuntimeError) as ctx:
                run_fleet(td, "r", small_fleet(1, calls=1), TUNED)
        self.assertIn("no swap area is active", str(ctx.exception))
        self.assertEqual(events, [("cell", "all", "mock"), "set_up", "tear_down"])

    def test_the_setting_is_an_option_of_the_run_with_no_default(self) -> None:
        fleet = small_fleet(1, calls=1)
        events: list = []
        with short_tmpdir() as td, patched(fcr, tuned_swap_cell=seam(events)):
            # Another setting than `all`: its name reaches the seam and the row.
            row, _, _ = run_fleet(td, "z", fleet, {**TUNED, "tuned_setting": "zswap_on"})
            self.assertEqual(events[0], ("cell", "zswap_on", "mock"))
            self.assertEqual((row["tuned_setting"], row["tuned_applied"]), ("zswap_on", 1))
            for i, (overlay, text) in enumerate((
                ({"sandbox_mode": "swap_tuned", "swap_max_mb": 4096}, "needs tuned_setting"),
                ({"sandbox_mode": "swap_plain", "swap_max_mb": 4096, "tuned_setting": "all"}, "swap_tuned only"),
                ({"tuned_setting": "all"}, "swap_tuned only"),
                ({**TUNED, "tuned_setting": 7}, "tuned_setting must be a name"),
            )):
                with self.assertRaises(ValueError, msg=str(overlay)) as ctx:
                    run_fleet(td, f"x{i}", fleet, overlay)
                self.assertIn(text, str(ctx.exception))
        self.assertEqual(len([e for e in events if e[0] == "cell"]), 1)

    def test_settings_that_are_not_put_back_fail_the_step(self) -> None:
        events: list = []
        with short_tmpdir() as td, patched(fcr, tuned_swap_cell=seam(events, fail="tear_down")):
            with self.assertRaises(RuntimeError) as ctx:
                run_fleet(td, "k", small_fleet(1, calls=1), TUNED)
        self.assertIn("cannot be put back", str(ctx.exception))
        self.assertEqual(events[-1], "tear_down")

    @unittest.skipUnless(HAS_SETTINGS, "benchmarks/host_tuning.py (the tuned settings) is not in this tree")
    def test_the_real_cell_applies_one_named_setting_and_puts_it_back(self) -> None:
        # The settings' own stand-in for /sys, /proc and one cgroup folder.
        from test_host_tuning import Tree

        def files(root: Path) -> dict[str, str]:
            out = {}
            for folder, _dirs, names in os.walk(root):
                for name in names:
                    path = Path(folder) / name
                    if path.is_file() and not path.is_symlink():
                        out[str(path.relative_to(root))] = path.read_text(encoding="utf-8")
            return out

        fleet = small_fleet(3, calls=2)
        seen: dict[str, dict[str, str]] = {}
        real_golden = fcr.FCSandboxRuntime._ensure_golden
        with short_tmpdir() as td:
            tree = Tree(str(td))
            tree.use_real_stat()
            before = files(tree.root)

            def golden(self) -> None:
                seen.setdefault("first_vm", files(tree.root))
                real_golden(self)

            with env(COPACK_TUNING_ROOT=str(tree.root)), patched(fcr.FCSandboxRuntime, _ensure_golden=golden):
                row, _, _ = run_fleet(td, "t", fleet, {**TUNED, "tuned_setting": "swappiness100"})
            after = files(tree.root)
            journal_left = sorted(p.name for p in tree.root.glob("journal*"))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["sandbox_mode"], row["tuned_setting"], row["tuned_applied"]),
                         ("swap_tuned", "swappiness100", 1))
        # The setting was on when the first VM started, and the tree is as before after the last.
        changed = sorted(k for k in before if seen["first_vm"].get(k) != before[k])
        self.assertTrue(changed, "the real cell changed no file of the stand-in tree")
        self.assertTrue(any("swappiness" in k for k in changed), changed)
        self.assertEqual(after, before)
        self.assertEqual(journal_left, [])

    @unittest.skipUnless(HAS_SETTINGS, "benchmarks/host_tuning.py (the tuned settings) is not in this tree")
    def test_a_setting_with_memory_high_finds_its_limit_before_the_cell(self) -> None:
        import benchmarks.host_tuning as ht
        from test_host_tuning import MIB, Tree

        fleet = small_fleet(2, calls=1)
        seen: dict[str, str] = {}
        real_golden = fcr.FCSandboxRuntime._ensure_golden
        with short_tmpdir() as td:
            tree = Tree(str(td))
            tree.use_real_stat()
            high = tree.root / "cgroup" / "memory.high"
            self.assertEqual(high.read_text(encoding="utf-8").strip(), "max")

            def real_host_cell(setting, parent_cgroup, runtime, work_dir):
                # The cell as a real host makes it: it does not write memory.high.
                # It expects the harness to have set it, and refuses the setting if not.
                return ht.TunedCell(
                    setting, journal=tree.journal, sys_root=tree.root / "sys", proc_root=tree.root / "proc",
                    cgroup_dir=tree.root / "cgroup", data_dir=tree.data, expect_high=True,
                )

            def golden(self) -> None:
                seen.setdefault("first_vm", high.read_text(encoding="utf-8").strip())
                real_golden(self)

            for setting in ("memhigh", "zswap_memhigh"):
                with self.subTest(setting=setting):
                    seen.clear()
                    with patched(fcr, tuned_swap_cell=real_host_cell), patched(
                        fcr.FCSandboxRuntime, _ensure_golden=golden
                    ):
                        row, _, _ = run_fleet(td, setting, fleet, {**TUNED, "tuned_setting": setting})
                    self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
                    self.assertEqual((row["tuned_setting"], row["tuned_applied"]), (setting, 1))
                    # 95% of the cgroup's cap of 5,120 MiB, in whole MiB, when the first VM starts.
                    self.assertEqual(seen["first_vm"], str(int(5120 * ht.HIGH_PCT / 100.0) * MIB))
                    # The row holds the value as the cell read it after its set-up.
                    self.assertEqual(row["tuned_memory_high"], seen["first_vm"])
                    # And what the file held before, after the last VM.
                    self.assertEqual(high.read_text(encoding="utf-8").strip(), "max")
                    self.assertFalse(tree.journal.exists())

    @unittest.skipUnless(HAS_SETTINGS, "benchmarks/host_tuning.py (the tuned settings) is not in this tree")
    def test_the_row_of_a_cell_that_wrote_nothing_says_not_applied(self) -> None:
        # The mock runtime with no stand-in tree: the settings' cell is dry. It
        # writes no file, and the row must not say that the setting was applied.
        fleet = small_fleet(1, calls=1)
        with short_tmpdir() as td, env(COPACK_TUNING_ROOT=""):
            row, _, _ = run_fleet(td, "d", fleet, TUNED)
            plain, _, _ = run_fleet(td, "p", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["tuned_setting"], row["tuned_applied"], row["tuned_memory_high"]), ("all", 0, ""))
        self.assertEqual((plain["tuned_applied"], plain["tuned_memory_high"]), ("", ""))

    @unittest.skipUnless(HAS_SETTINGS, "benchmarks/host_tuning.py (the tuned settings) is not in this tree")
    def test_the_end_line_says_which_values_still_read_as_set(self) -> None:
        import benchmarks.host_tuning as ht
        from test_host_tuning import MIB, Tree

        mark = "Tuned swap settings at the end of the step: "
        fleet = small_fleet(1, calls=1)
        real_golden = fcr.FCSandboxRuntime._ensure_golden
        with short_tmpdir() as td:
            tree = Tree(str(td))
            tree.use_real_stat()
            high = tree.root / "cgroup" / "memory.high"
            want_high = str(int(5120 * ht.HIGH_PCT / 100.0) * MIB)

            def real_host_cell(setting, parent_cgroup, runtime, work_dir):
                return ht.TunedCell(
                    setting, journal=tree.journal, sys_root=tree.root / "sys", proc_root=tree.root / "proc",
                    cgroup_dir=tree.root / "cgroup", data_dir=tree.data, expect_high=True,
                )

            # Second run: another writer takes the limit away when the first VM starts.
            for other_writer, still in ((False, 1), (True, 0)):
                with self.subTest(other_writer=other_writer):

                    def golden(self, other_writer=other_writer) -> None:
                        if other_writer:
                            high.write_text("max\n", encoding="utf-8")
                        real_golden(self)

                    out = io.StringIO()
                    with contextlib.redirect_stdout(out), patched(fcr, tuned_swap_cell=real_host_cell), patched(
                        fcr.FCSandboxRuntime, _ensure_golden=golden
                    ):
                        row, _, _ = run_fleet(td, f"w{still}", fleet, {**TUNED, "tuned_setting": "memhigh"})
                    lines = [x[len(mark):] for x in out.getvalue().splitlines() if x.startswith(mark)]
                    self.assertEqual(len(lines), 1, out.getvalue()[-2000:])
                    end = json.loads(lines[0])
                    # The cell and the row hold what was read at the set-up, in the two runs.
                    self.assertEqual((end["tuned_applied"], end["tuned_memory_high"]), (1, want_high))
                    self.assertEqual((row["tuned_applied"], row["tuned_memory_high"]), (1, want_high))
                    # Only the end line sees that the value was changed during the step.
                    self.assertEqual(end["tuned_still_set"], {"memory_high": still})
                    self.assertEqual(high.read_text(encoding="utf-8").strip(), "max")

    @unittest.skipIf(HAS_SETTINGS, "the settings are in this tree")
    def test_the_mode_is_refused_while_the_settings_are_not_in_the_tree(self) -> None:
        with short_tmpdir() as td, self.assertRaises(ValueError) as ctx:
            run_fleet(td, "x", small_fleet(1, calls=1), TUNED)
        self.assertIn("swap_tuned needs benchmarks/host_tuning.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
