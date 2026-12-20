"""--run-record of the fleet harness: what a clean-up after a killed fleet run needs."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import benchmarks.fc_host_guard as guard
import benchmarks.messy_real_world_stress as messy

import harness_fleet_stubs as stubs
from fleet_llm_standin_support import DELTA, fresh_harness
from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import env, make_repos, patched, short_tmpdir

PARENT = "copack_lane0"


def record_lines(path: Path) -> dict[str, str]:
    return dict(line.split(" ", 1) for line in path.read_text(encoding="utf-8").splitlines())


class TestRunRecord(unittest.TestCase):
    def test_the_record_names_the_cgroup_and_the_work_folder_and_the_guard_cleans_by_it(self) -> None:
        fleet = small_fleet(3, calls=1)
        with short_tmpdir() as td:
            record = td / "record.txt"
            with env(COPACK_PARENT_CGROUP=PARENT):
                row, _, _ = run_fleet(
                    td, "a", fleet, {"sandbox_mode": "swap_agent_turn_end", "swap_max_mb": 4096},
                    run_record=str(record),
                )
            self.assertEqual(row["errors"], 0, row["first_error"])
            lines = record_lines(record)
            self.assertEqual(sorted(lines), ["cgroup", "work_dir"])  # the mock runtime has no diff slot
            self.assertRegex(lines["cgroup"], rf"^{PARENT}/messy_delta_n3_[0-9]+$")
            work_root = td / "a" / "work"
            self.assertEqual(Path(lines["work_dir"]), (work_root / "messy_delta_n3").resolve())

            # What a killed run of an agent-aware mode leaves: the sandbox cgroup
            # with one child for each VM, and the step's work folder.
            cgroup_root = td / "cg"
            for child in ("vm_dev_0000", "vm_dev_0001", "aux"):
                (cgroup_root / lines["cgroup"] / child).mkdir(parents=True)
            (work_root / "messy_delta_n3" / "fc").mkdir(parents=True)
            (td / "shm").mkdir()
            problems = guard.cleanup_recorded(
                record, PARENT, cgroup_root=str(cgroup_root), shm_dir=str(td / "shm"), work_root=str(work_root)
            )
            self.assertEqual(problems, [])
            self.assertFalse((cgroup_root / lines["cgroup"]).exists())
            self.assertTrue((cgroup_root / PARENT).is_dir())
            self.assertFalse((work_root / "messy_delta_n3").exists())

    def test_a_run_with_no_parent_cgroup_is_cleaned_by_its_record(self) -> None:
        with short_tmpdir() as td:
            cgroup_root, work_root = td / "cg", td / "work"
            name = "messy_delta_n3_1797650000"
            (cgroup_root / name / "vm_dev_0000").mkdir(parents=True)
            (cgroup_root / "system.slice").mkdir()
            (work_root / "messy_delta_n3").mkdir(parents=True)
            (td / "shm").mkdir()
            record = td / "record.txt"
            record.write_text(
                f"cgroup {name}\ncgroup system.slice\nwork_dir {work_root / 'messy_delta_n3'}\n", encoding="utf-8"
            )
            # No parent: the sandbox cgroup is directly below the root, and only a
            # name of the harness's form is this run's.
            problems = guard.cleanup_recorded(
                record, "", cgroup_root=str(cgroup_root), shm_dir=str(td / "shm"), work_root=str(work_root)
            )
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("cgroup system.slice is not a child of the cgroup root with a harness name", problems[0])
            self.assertFalse((cgroup_root / name).exists())
            self.assertTrue((cgroup_root / "system.slice").is_dir())
            self.assertFalse((work_root / "messy_delta_n3").exists())
            # A record with no cgroup of this form is another run's: nothing is removed.
            record.write_text("cgroup system.slice\n", encoding="utf-8")
            with self.assertRaises(guard.HostNotReady):
                guard.cleanup_recorded(record, "", cgroup_root=str(cgroup_root), shm_dir=str(td / "shm"))
            self.assertTrue((cgroup_root / "system.slice").is_dir())

    def test_a_link_named_as_a_step_folder_stays_and_is_reported(self) -> None:
        with short_tmpdir() as td:
            cgroup_root, work_root, target = td / "cg", td / "work", td / "elsewhere"
            (cgroup_root / PARENT / "messy_delta_n3_1797650000").mkdir(parents=True)
            work_root.mkdir()
            target.mkdir()
            (target / "keep.txt").write_text("x", encoding="utf-8")
            (work_root / "messy_delta_n3").symlink_to(target)
            (td / "shm").mkdir()
            record = td / "record.txt"
            record.write_text(
                f"cgroup {PARENT}/messy_delta_n3_1797650000\nwork_dir {work_root / 'messy_delta_n3'}\n",
                encoding="utf-8",
            )
            problems = guard.cleanup_recorded(
                record, PARENT, cgroup_root=str(cgroup_root), shm_dir=str(td / "shm"), work_root=str(work_root)
            )
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("messy_delta_n3 is a link and not a step folder", problems[0])
            self.assertTrue((work_root / "messy_delta_n3").is_symlink())
            self.assertTrue((target / "keep.txt").exists())

    def test_a_firecracker_step_records_its_diff_slot_before_it_makes_anything(self) -> None:
        class Stop(RuntimeError):
            pass

        def no_coordinator(**kwargs):
            raise Stop("the test stops the step here")

        with short_tmpdir() as td:
            record = td / "record.txt"
            cell = messy.resolve_cell("delta", evict="none", sched="fcfs", io_gate=False, sandbox_runtime="firecracker")
            with env(COPACK_PARENT_CGROUP=PARENT), patched(messy, CoLocatedSandboxCoordinator=no_coordinator):
                with self.assertRaises(Stop):
                    messy.run_messy_batch(
                        total_n=1, mode="delta", base_url="http://127.0.0.1:9", model="m", sandbox_ram_mb=384,
                        repos=make_repos(td / "repos"), work_dir=td / "work", phase_map_path=str(td / "p.json"),
                        phase_shm_path=str(td / "p.shm"), io_gate_path=str(td / "g.shm"), nvme_mount=str(td),
                        use_priority=False, seed=7, cell=cell, fleet=small_fleet(1, calls=1),
                        run_record=str(record),
                    )
            lines = record_lines(record)
            self.assertEqual(sorted(lines), ["cgroup", "diff_slot", "work_dir"])
            self.assertTrue(guard._DIFF_SLOT_RE.match(Path(lines["diff_slot"]).name), lines["diff_slot"])

    def test_the_option_of_the_command_reaches_the_record_once_for_each_step(self) -> None:
        harness = fresh_harness()
        with short_tmpdir() as td:
            record = td / "record.txt"
            result = stubs.run_main(harness, td, DELTA + ["--n-list", "2,3", "--run-record", str(record)])
            self.assertEqual(result["rc"], 0, result["stderr"][-400:])
            text = record.read_text(encoding="utf-8")
            self.assertEqual(re.findall(r"(?m)^cgroup messy_delta_n([0-9]+)_[0-9]+$", text), ["2", "3"])
            self.assertEqual(len(re.findall(r"(?m)^work_dir /.*/messy_delta_n[23]$", text)), 2)
            # With no option no file is written.
            self.assertEqual(stubs.run_main(harness, td / "b", DELTA + ["--n-list", "2"])["rc"], 0)
            self.assertEqual(sorted(p.name for p in td.glob("*.txt")), ["record.txt"])


if __name__ == "__main__":
    unittest.main()
