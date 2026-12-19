"""Seed, file-descriptor limit and provenance rows of the density harness (contracts 2 and 4d)."""

from __future__ import annotations

import resource
import tempfile
import unittest
from pathlib import Path

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from tests.test_mem_harness_common import D12, MockRun, env

# The 23 CSV columns of the reference commit, copied so a change shows as a failure.
OLD_COLUMNS = [
    "workload", "mode", "n_ok", "status", "live_vms",
    "ram_cur_mb", "ram_peak_mb", "swap_peak_mb",
    "kernel_mb", "pagetables_mb", "slab_mb", "shmem_mb", "oom_kills",
    "disk_delta_gb", "ssd_read_gb", "ssd_write_gb",
    "wake_p50_ms", "wake_p95_ms", "wake_max_ms", "elapsed_s",
    "coord_rss_mb", "uffd_rss_mb", "host_avail_drop_gb",
]
COMMON = [
    "schema", "run_id", "experiment_id", "harness", "commit", "dirty", "patch_sha",
    "harness_version", "server", "server_version", "fc_version", "model", "gpu_class",
    "host_class", "instance_type", "kernel", "seed", "hash_seed", "start_utc", "evict",
    "sched", "io_gate", "admit_order", "sandbox_runtime", "offload", "enforce_eager",
    "fleet_n", "workload_id", "workload_sha", "cell_extra",
]
CELL = {"sandbox_runtime": "mock", "fleet_n": 8, "workload_id": "calib_c-n8-s42",
        "cell_extra": {"mode": "V2_uffd_noswap", "swap_gb": 0}}


def prov(**kw: object) -> dict[str, object]:
    return mh.provenance("density", 42, dict(CELL), commit="0" * 40, diff="",
                         harness_version="0.0.1", **kw)  # type: ignore[arg-type]


class FdLimitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = resource.getrlimit(resource.RLIMIT_NOFILE)

    def tearDown(self) -> None:
        resource.setrlimit(resource.RLIMIT_NOFILE, self.saved)

    def test_limit_is_set_to_the_exact_value(self) -> None:
        self.assertGreaterEqual(self.saved[1], 4096, "this test needs a hard limit of 4096 or more")
        self.assertEqual(mh.set_fd_limit(4096), 4096)
        self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 4096)
        self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE)[1], self.saved[1])

    def test_too_small_a_limit_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            mh.set_fd_limit(8)

    def test_a_limit_the_host_refuses_is_an_error(self) -> None:
        hard = self.saved[1]
        if hard == resource.RLIM_INFINITY:
            self.skipTest("no hard limit on this host")
        import os
        if os.geteuid() == 0:
            self.skipTest("root can raise the hard limit")
        with self.assertRaises(RuntimeError):
            mh.set_fd_limit(hard + 1)


class ProvenanceTest(unittest.TestCase):
    def test_common_columns_in_contract_order(self) -> None:
        with env(COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID=None,
                 COPACK_LEAK_PATTERNS_FILE=None):
            row = prov()
        self.assertEqual(list(row), COMMON)
        self.assertEqual(list(mh.COMMON_COLUMNS), COMMON)
        self.assertEqual(row["schema"], "copack-results/1")
        self.assertRegex(str(row["run_id"]), r"^density-[0-9a-f]{16}$")
        self.assertEqual(row["experiment_id"], "DRY")
        self.assertEqual((row["kernel"], row["host_class"], row["instance_type"], row["gpu_class"]),
                         ("0.0.0-test", "test", "test.none", "none"))
        self.assertEqual(row["cell_extra"], "mode=V2_uffd_noswap;swap_gb=0")
        self.assertEqual(row["seed"], 42)

    def test_host_labels_come_from_the_environment(self) -> None:
        with env(COPACK_PROVENANCE_FAKE="0", COPACK_HOST_CLASS="bare-metal",
                 COPACK_INSTANCE_TYPE="c5d.metal", COPACK_LEAK_PATTERNS_FILE=None):
            try:
                row = prov()
            except ValueError as exc:  # this host's own kernel string may be refused
                self.assertIn("row.kernel", str(exc))
                return
        self.assertEqual(row["host_class"], "bare-metal")
        self.assertEqual(row["instance_type"], "c5d.metal")

    def test_a_path_in_a_host_label_is_refused(self) -> None:
        with env(COPACK_PROVENANCE_FAKE="0", COPACK_HOST_CLASS="/home/someone",
                 COPACK_LEAK_PATTERNS_FILE=None):
            with self.assertRaises(ValueError):
                prov()

    def test_extra_patterns_come_from_the_named_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pats = Path(td) / "patterns.txt"
            pats.write_text("# made-up marker for this test\nzorbyx[0-9]+\n\n", encoding="utf-8")
            with env(COPACK_PROVENANCE_FAKE="1", COPACK_LEAK_PATTERNS_FILE=None):
                clean = prov(model="lab-zorbyx7")
                self.assertEqual(clean["model"], "lab-zorbyx7")
            with env(COPACK_PROVENANCE_FAKE="1", COPACK_LEAK_PATTERNS_FILE=str(pats)):
                # The shared module names a pattern of the file by its number, never by its text.
                self.assertEqual(mh.leak_patterns()[-1].pattern, "run-time pattern 1")
                # the tracked list (the path rule is in it) and the one line of the file
                self.assertEqual(len(mh.leak_patterns()), len(mh.LEAK_PATTERNS) + 1)
                with self.assertRaises(ValueError) as caught:
                    prov(model="lab-zorbyx7")
                self.assertIn("column model", str(caught.exception))
                prov(model="lab-other")  # the comment line is not a pattern

    def test_bad_experiment_id_is_refused(self) -> None:
        with env(COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="mem one"):
            with self.assertRaises(ValueError):
                prov()
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "patterns.txt"
            empty.write_text("", encoding="utf-8")
            with env(COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="E07b",
                     COPACK_LEAK_PATTERNS_FILE=str(empty)):
                self.assertEqual(prov()["experiment_id"], "E07b")

    def test_cell_extra_refuses_separators(self) -> None:
        with self.assertRaises(ValueError):
            mh.cell_extra_text({"mode": "a;b"})
        with self.assertRaises(ValueError):
            mh.cell_extra_text({"Bad-Key": 1})

    def test_sanitize_error_drops_paths(self) -> None:
        text = mh.sanitize_error("load failed: /mnt/nvme/coloc/x/vmstate missing " + "y" * 300)
        self.assertNotIn("/mnt", text)
        self.assertLessEqual(len(text), 160)
        self.assertEqual(mh.sanitize_error("CAP_OK:100/100"), "CAP_OK:100/100")
        self.assertEqual(mh.sanitize_error("load (400): path=/mnt/x/y, retry"), "load (400): path=<path> retry")

    def test_leak_check_walks_nested_values(self) -> None:
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            mh.leak_check({"a": {"b": [1, 2.5, "fine"]}})
            with self.assertRaises(ValueError) as caught:
                mh.leak_check({"a": {"b": [1, "x /tmp/y"]}}, where="sample")
            self.assertIn("sample.a.b[1]", str(caught.exception))
            mh.leak_check({"kib": 12345678901})  # 11 digits; a 12-digit number is refused
            with self.assertRaises(ValueError):
                mh.leak_check({"bytes": int(D12)})


class RunsWriterTest(unittest.TestCase):
    def test_a_refused_row_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td, env(COPACK_LEAK_PATTERNS_FILE=None):
            w = mh.RunsWriter(td, "DRY")
            with self.assertRaises(ValueError):
                w.append("density.jsonl", {"status": "see /home/x"})
            self.assertFalse((Path(td) / "DRY").exists())
            w.append("density.jsonl", {"status": "ok"})
            w.append("density.jsonl", {"status": "ok"})
            lines = (Path(td) / "DRY" / "density.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ['{"status":"ok"}'] * 2)

    def test_disabled_writer_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = mh.RunsWriter("", "DRY")
            w.append("density.jsonl", {"status": "ok"})
            w.save_patch("abc", "diff")
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_patch_is_saved_beside_the_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            diff = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old = 0\n+new = 1\n"
            mh.RunsWriter(td, "E01").save_patch("0123456789abcdef", diff)
            self.assertEqual((Path(td) / "E01" / "patch-0123456789abcdef.diff").read_text(), diff)


class ReferenceCommitTest(unittest.TestCase):
    """Read the defaults straight from density_stress.py at the reference commit."""

    BASE = "df43d56833c6888fa08ed88415686c9242996a54"

    def setUp(self) -> None:
        import subprocess
        repo = Path(__file__).resolve().parents[1]
        if not (repo / ".git").exists():
            self.skipTest("needs the git clone: an export of the tree has no .git to read the reference commit from")
        # A clone can lack the commit: a shallow clone, or a history that starts after it.
        # The test then has nothing to read, which is no fault of the tree.
        there = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{self.BASE}^{{commit}}"],
                               capture_output=True, text=True, check=False)
        if there.returncode != 0:
            self.skipTest(f"needs the reference commit {self.BASE}: this clone's history does not hold it")

    def _old_source(self) -> str:
        import subprocess
        repo = Path(__file__).resolve().parents[1]
        res = subprocess.run(["git", "-C", str(repo), "show", f"{self.BASE}:benchmarks/density_stress.py"],
                             capture_output=True, text=True, check=False)
        if res.returncode != 0:
            self.fail(f"cannot read the reference commit: {res.stderr.strip()}")
        return res.stdout

    def test_default_modes_and_columns_match_the_reference_commit(self) -> None:
        import ast
        tree = ast.parse(self._old_source())
        old_modes = old_cols = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" \
                    and node.args and getattr(node.args[0], "value", "") == "--modes":
                old_modes = ast.literal_eval(next(k.value for k in node.keywords if k.arg == "default"))
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "fieldnames":
                old_cols = ast.literal_eval(node.value)
        self.assertEqual(density_stress.build_arg_parser().parse_args([]).modes, old_modes)
        self.assertEqual(density_stress.FIELDNAMES, old_cols)
        self.assertEqual(len(old_cols), 23)
        new_cols = density_stress.FIELDNAMES + mh.DENSITY_NEW_COLUMNS
        self.assertEqual(new_cols[:23], old_cols)
        self.assertEqual(len(set(new_cols)), len(new_cols), "a column name is used twice")


class MockDensityRowsTest(unittest.TestCase):
    def test_csv_keeps_the_old_columns_first(self) -> None:
        self.assertEqual(density_stress.FIELDNAMES, OLD_COLUMNS)
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--seed", "7").run()
            self.assertEqual(run.rc, 0)
            header = run.csv_header()
            self.assertEqual(header[:23], OLD_COLUMNS)
            self.assertEqual(header[23:23 + len(mh.DENSITY_NEW_COLUMNS)], mh.DENSITY_NEW_COLUMNS)
            rows = run.csv_rows()
            self.assertEqual([r["n_ok"] for r in rows], ["8", "16", "16"])
            self.assertEqual(rows[-1]["status"], "CAP_OK:16/16")
            self.assertEqual({r["seed"] for r in rows}, {"7"})
            self.assertEqual({r["fd_limit"] for r in rows}, {str(mh.current_fd_limit())})

    def test_one_contract_row_per_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("V2_uffd_noswap", "V2_smart_uffd_noswap")).run()
            rows = run.jsonl("density.jsonl")
            self.assertEqual(len(rows), 2)
            for row, mode in zip(rows, ("V2_uffd_noswap", "V2_smart_uffd_noswap")):
                self.assertEqual(list(row)[:30], COMMON)
                self.assertEqual(list(row)[30:53], OLD_COLUMNS)
                self.assertEqual(row["harness"], "density")
                self.assertEqual(row["sandbox_runtime"], "mock")
                self.assertEqual(row["fleet_n"], 16)
                self.assertEqual(row["status"], "CAP_OK:16/16")
                self.assertEqual(row["workload_id"], "calib_c-n16-s42")
                self.assertEqual(row["host_class"], "test")
                self.assertEqual(row["fc_version"], "0.0.0-test")
                self.assertIn(f"mode={mode}", row["cell_extra"])
                self.assertRegex(row["commit"], r"^[0-9a-f]{40}$")
            self.assertNotEqual(rows[0]["run_id"], rows[1]["run_id"])
            self.assertEqual(run.csv_rows()[-1]["run_id"], rows[1]["run_id"])

    def test_no_runs_dir_means_no_contract_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td)
            run.argv[run.argv.index("--runs-dir") + 1] = ""
            run.run()
            self.assertEqual(run.rc, 0)
            self.assertFalse(run.runs_dir.exists())
            self.assertEqual(run.csv_header()[:23], OLD_COLUMNS)

    def test_fd_limit_argument_reaches_the_rows(self) -> None:
        saved = resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            with tempfile.TemporaryDirectory() as td:
                run = MockRun(td, "--fd-limit", "4096").run()
                self.assertEqual({r["fd_limit"] for r in run.csv_rows()}, {"4096"})
                self.assertIn("fd_limit=4096", run.jsonl("density.jsonl")[0]["cell_extra"])
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, saved)

    def test_same_seed_gives_the_same_rewake_order(self) -> None:
        picks = []
        for seed in ("5", "5", "6"):
            with tempfile.TemporaryDirectory() as td:
                run = MockRun(td, "--seed", seed, max_vms=64).run()
                picks.append(run.summary()[0]["rewake_ids"])
        self.assertEqual(len(picks[0]), 4)
        self.assertEqual(picks[0], picks[1])
        self.assertNotEqual(picks[0], picks[2])

    def test_a_host_label_the_patterns_refuse_stops_the_run_before_any_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td)
            with self.assertRaises(ValueError):
                run.run(COPACK_PROVENANCE_FAKE="0", COPACK_HOST_CLASS="/home/someone")
            self.assertFalse((Path(td) / "work" / "golden_calib_c").exists())
            self.assertEqual(run.jsonl("density.jsonl"), [])


if __name__ == "__main__":
    unittest.main()
