"""One parent cgroup that holds the sandboxes (COPACK_PARENT_CGROUP), with its numbers in the row."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import benchmarks.real_agent_stress as ras
from copack_agents.vllm_phase_policy import PHASE_IDLE

from test_harness_fc_fleet import run_real_agent
from test_harness_fc_support import (
    DF43D56_METRIC_COLUMNS,
    env,
    fake_pytest,
    make_repos,
    process_cgroup_root,
    short_tmpdir,
)

DAEMON = Path(ras.__file__).resolve().parent / "real_coding_sandbox_daemon.py"
MIB = 1024 * 1024


def make_coord(td: Path, runtime: str):
    return ras.CoLocatedSandboxCoordinator(
        mode="coloc_v24",
        cgroup_name="sb_run1",
        sandbox_ram_mb=512,
        work_dir=td / "work",
        daemon_script=DAEMON,
        python_bin=sys.executable,
        pytest_bin=fake_pytest(td),
        sandbox_runtime=runtime,
    )


def write_parent_files(parent: Path, current_mib: int, psi_total_us: int) -> None:
    parent.mkdir(parents=True, exist_ok=True)
    (parent / "memory.max").write_text(f"{6144 * MIB}\n", encoding="utf-8")
    (parent / "memory.current").write_text(f"{current_mib * MIB}\n", encoding="utf-8")
    (parent / "memory.peak").write_text(f"{(current_mib + 100) * MIB}\n", encoding="utf-8")
    (parent / "memory.swap.peak").write_text("0\n", encoding="utf-8")
    (parent / "memory.stat").write_text(
        f"anon {300 * MIB}\nfile {40 * MIB}\nshmem {8 * MIB}\nkernel {20 * MIB}\n", encoding="utf-8"
    )
    (parent / "memory.events").write_text("oom 0\noom_kill 2\n", encoding="utf-8")
    for res, scale in (("memory", 1), ("cpu", 2), ("io", 3)):
        (parent / f"{res}.pressure").write_text(
            f"some avg10=0.50 avg60=0.10 avg300=0.00 total={psi_total_us * scale}\n"
            f"full avg10=0.00 avg60=0.00 avg300=0.00 total={psi_total_us * scale // 2}\n",
            encoding="utf-8",
        )


class TestParentCgroup(unittest.TestCase):
    def test_unset_means_no_parent_and_empty_columns(self) -> None:
        with short_tmpdir() as td, process_cgroup_root(td / "cg"):
            coord = make_coord(td, "process")
            try:
                self.assertIsNone(coord.parent_cgroup)
                # The same names as with a parent, so the header is known before the run.
                cols = coord.parent_cgroup_columns()
                self.assertEqual(tuple(cols), ras.PARENT_CGROUP_COLUMNS)
                self.assertEqual(set(cols.values()), {""})
                self.assertEqual(coord.cgroup.path, td / "cg" / "sb_run1")
            finally:
                coord.stop()
            mock = make_coord(td / "m", "mock")
            try:
                self.assertEqual(set(mock.parent_cgroup_columns().values()), {""})
            finally:
                mock.stop()

    def test_process_sandboxes_go_into_a_child_of_the_parent(self) -> None:
        with short_tmpdir() as td, process_cgroup_root(td / "cg"), env(COPACK_PARENT_CGROUP="copack_lane0"):
            parent = td / "cg" / "copack_lane0"
            write_parent_files(parent, current_mib=1000, psi_total_us=5_000_000)
            (parent / "llm").mkdir()  # where a run script puts the LLM server
            coord = make_coord(td, "process")
            try:
                self.assertEqual(coord.cgroup.path, parent / "sb_run1")
                self.assertEqual((parent / "sb_run1" / "memory.max").read_text().strip(), str(512 * MIB))
                self.assertEqual((parent / "sb_run1" / "memory.swap.max").read_text().strip(), "0")
                # The memory controller was turned on for the parent's children.
                self.assertTrue((parent / "cgroup.subtree_control").exists())
                # The parent's own limit is the operator's and was not touched.
                self.assertEqual((parent / "memory.max").read_text().strip(), str(6144 * MIB))

                write_parent_files(parent, current_mib=1500, psi_total_us=5_250_000)
                cols = coord.parent_cgroup_columns()
                self.assertTrue(all(k.startswith("parent_cg_") for k in cols), cols)
                self.assertEqual(cols["parent_cg_ram_max_mb"], 6144.0)
                self.assertEqual(cols["parent_cg_ram_cur_mb"], 1500.0)
                self.assertEqual(cols["parent_cg_ram_peak_mb"], 1600.0)
                self.assertEqual(cols["parent_cg_anon_mb"], 300.0)
                self.assertEqual(cols["parent_cg_kernel_mb"], 20.0)
                self.assertEqual(cols["parent_cg_oom_kills"], 2)
                # Pressure counts from the moment the coordinator was made.
                self.assertEqual(cols["parent_cg_mem_psi_some_ms"], 250.0)
                self.assertEqual(cols["parent_cg_mem_psi_full_ms"], 125.0)
                self.assertEqual(cols["parent_cg_cpu_psi_some_ms"], 500.0)
                self.assertEqual(cols["parent_cg_io_psi_some_ms"], 750.0)
            finally:
                coord.stop()
            self.assertTrue(parent.exists())  # the parent is never removed
            self.assertTrue((parent / "llm").exists())

    def test_bad_names_and_a_parent_that_cannot_be_made(self) -> None:
        with short_tmpdir() as td, process_cgroup_root(td / "cg"):
            for bad in ("../escape", "a b", "x/../y", "lane0;rm"):
                with env(COPACK_PARENT_CGROUP=bad):
                    with self.assertRaises(ValueError, msg=bad):
                        make_coord(td, "process")
            (td / "cg" / "taken").write_text("a file, not a cgroup", encoding="utf-8")
            with env(COPACK_PARENT_CGROUP="taken"):
                with self.assertRaises(RuntimeError) as ctx:
                    make_coord(td, "process")
            self.assertIn("COPACK_PARENT_CGROUP", str(ctx.exception))
            self.assertFalse((td / "cg" / "sb_run1").exists())

    def test_mock_parent_reports_the_sandbox_numbers(self) -> None:
        with short_tmpdir() as td, env(COPACK_PARENT_CGROUP="copack_lane1/inner"):
            repo = make_repos(td / "repos")[0]
            coord = make_coord(td, "mock")
            try:
                self.assertEqual(coord._fc.cfg.cgroup_name, "copack_lane1/inner/sb_run1")
                coord.register("a00", repo, 140.0)
                coord.start()
                coord.acquire_hot("a00", timeout_s=None)
                coord.release("a00", PHASE_IDLE)
                cols = coord.parent_cgroup_columns()
                self.assertTrue(cols and all(k.startswith("parent_cg_") for k in cols))
                self.assertEqual(cols["parent_cg_ram_cur_mb"], round(coord.cgroup.snapshot().memory_current_mb, 1))
                self.assertGreater(cols["parent_cg_ram_peak_mb"], 100.0)
                self.assertEqual(cols["parent_cg_ram_max_mb"], -1)
            finally:
                coord.stop()

    def test_row_gets_the_parent_columns_after_the_old_ones(self) -> None:
        with short_tmpdir() as td:
            with env(COPACK_PARENT_CGROUP="copack_lane0"):
                row, _, _ = run_real_agent(td, "mock", 2, 2)
            names = tuple(row)
            parent_cols = [n for n in names if n.startswith("parent_cg_")]
            self.assertEqual(len(parent_cols), 13)
            self.assertEqual(tuple(parent_cols), ras.PARENT_CGROUP_COLUMNS)
            self.assertEqual(names[:len(DF43D56_METRIC_COLUMNS)], DF43D56_METRIC_COLUMNS)
            self.assertEqual(names[len(DF43D56_METRIC_COLUMNS):][:13], tuple(parent_cols))
            self.assertGreater(row["parent_cg_ram_peak_mb"], 0)
            self.assertEqual(row["errors"], 0, row["first_error"])


if __name__ == "__main__":
    unittest.main()
