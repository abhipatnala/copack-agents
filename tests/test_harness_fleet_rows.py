"""Results rows of the fleet harness: contract 2 and its amendment 1.

The row checks are the ones of the contract's example checker, copied here.
The deny list is the harness's tracked list plus, at run time, the lines of
the file that COPACK_LEAK_PATTERNS_FILE names. The tests prove that mechanism
with a made-up marker in a temporary file.
"""

from __future__ import annotations

import csv
import getpass
import json
import os
import platform
import re
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import CLEAN_GIT, FakeCoordinator, dirty_git, run_main

COMMON = [
    ("schema", str), ("run_id", str), ("experiment_id", str), ("harness", str),
    ("commit", str), ("dirty", int), ("patch_sha", str), ("harness_version", str),
    ("server", str), ("server_version", str), ("fc_version", str), ("model", str),
    ("gpu_class", str), ("host_class", str), ("instance_type", str), ("kernel", str),
    ("seed", int), ("hash_seed", str), ("start_utc", str),
    ("evict", str), ("sched", str), ("io_gate", int), ("admit_order", str),
    ("sandbox_runtime", str), ("offload", int), ("enforce_eager", int),
    ("fleet_n", int), ("workload_id", str), ("workload_sha", str), ("cell_extra", str),
]
ENUMS = {
    "harness": {"messy", "vllm_bench", "real_agent", "density", "fc_micro", "fc_e2e", "kv_sim"},
    "server": {"vllm", "kv_sim", "none"},
    "sched": {"fcfs", "srpf", "vft", "none"},
    "admit_order": {"fifo", "warm", "none"},
    "sandbox_runtime": {"process", "firecracker", "mock", "none"},
}
FLAGS = {"dirty", "io_gate", "offload", "enforce_eager"}
WORKLOAD_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]


def rule_errors(row: dict) -> list[str]:
    """The checks of the contract's example checker; an empty list means the row passes."""
    bad: list[str] = []
    for name, typ in COMMON:
        if name not in row:
            bad.append(f"missing {name}")
            continue
        v = row[name]
        if typ is int and (isinstance(v, bool) or not isinstance(v, int)):
            bad.append(f"{name} must be an integer")
        if typ is str and not isinstance(v, str):
            bad.append(f"{name} must be a string")
        if name in ENUMS and v not in ENUMS[name]:
            bad.append(f"{name}={v}")
        if name in FLAGS and v not in (0, 1):
            bad.append(f"{name} must be 0 or 1")
    if bad:
        return bad
    if row["schema"] != "copack-results/1" or not re.match(r"^[0-9a-f]{40}$", row["commit"]):
        bad.append("schema or commit")
    if not re.match(r"^" + re.escape(row["harness"]) + r"-[0-9a-f]{16}$", row["run_id"]):
        bad.append("run_id is <harness>-<16 hex>")
    for sha in ("patch_sha", "workload_sha"):
        if not re.match(r"^([0-9a-f]{16})?$", row[sha]):
            bad.append(f"{sha} is empty or 16 hex")
    if not WORKLOAD_RE.match(row["workload_id"]) or row["fleet_n"] < 0:
        bad.append("workload_id or fleet_n")
    if not re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", row["start_utc"]):
        bad.append("start_utc")
    if not re.match(r"^(DRY|OLD|E\d\d[a-z]?)$", row["experiment_id"]):
        bad.append("experiment_id")
    if not re.match(r"^[a-z0-9_]+$", row["evict"]) or row["hash_seed"] not in ("0", "random"):
        bad.append("evict or hash_seed")
    if (row["dirty"] == 1) != bool(row["patch_sha"]):
        bad.append("patch_sha is set exactly when dirty is 1")
    if row["offload"] == 0 and row["evict"] != "none":
        bad.append("evict must be none when offload is 0")
    if row["cell_extra"] and not re.match(r"^[a-z0-9_]+=[^;=,]+(;[a-z0-9_]+=[^;=,]+)*$", row["cell_extra"]):
        bad.append("cell_extra")
    keys = [kv.split("=")[0] for kv in row["cell_extra"].split(";") if kv]
    if keys != sorted(keys):
        bad.append("cell_extra keys must be sorted")
    for k, v in row.items():
        if isinstance(v, str):
            for pat in messy.leak_patterns():
                if pat.search(v):
                    bad.append(f"column {k} matches a leak pattern")
    return bad


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        rows = []
        for row in rd:
            typed = dict(row)
            for name, typ in COMMON:
                if typ is int:
                    typed[name] = int(row[name])
            rows.append(typed)
        return list(rd.fieldnames or []), rows


class TestRows(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_rows_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_ok(self, argv: list[str], env: dict[str, str] | None = None, setup=None) -> tuple[list[str], list[dict], dict]:
        r = run_main(messy, self.tmp, argv, env, setup)
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], 0, r["stderr"])
        header, rows = read_rows(r["out_csv"])
        return header, rows, r

    def test_rows_pass_the_contract_rules(self) -> None:
        header, rows, _ = self.run_ok(DELTA + ["--n-list", "3,5", "--cell-extra", "cpu_kv_gb=3.0"])
        self.assertEqual(header[:30], [n for n, _ in COMMON])
        self.assertEqual(len(rows), 2)
        for row, n in zip(rows, (3, 5)):
            self.assertEqual(rule_errors(row), [])
            self.assertEqual(row["fleet_n"], n)
            self.assertEqual(row["workload_id"], f"messy-n{n}-s42")
            self.assertEqual(
                (row["evict"], row["sched"], row["io_gate"], row["admit_order"], row["offload"]),
                ("auto_belady", "vft", 1, "warm", 1),
            )
            self.assertEqual(row["sandbox_runtime"], "process")
            self.assertEqual(row["server"], "vllm")
            self.assertEqual(row["server_version"], "0.0.0-test")
            self.assertEqual(row["enforce_eager"], 1)
            self.assertEqual(row["hash_seed"], os.environ.get("PYTHONHASHSEED", "random"))
            self.assertEqual(
                row["cell_extra"], "client_timeout_s=600;cpu_kv_gb=3.0;salt_scope=agent;sandbox_ram_mb=3072"
            )
            self.assertEqual(row["mode"], "delta")
            self.assertEqual(int(row["n_agents"]), n)
        self.assertEqual(len({r["run_id"] for r in rows}), 2, "each row has its own run_id")
        print(f"{len(rows)} rows of a stub run pass the contract's row rules; {len(header)} columns")

    def test_rows_of_the_old_modes_and_of_offload_off_pass_too(self) -> None:
        for argv in (
            ["--mode", "coloc_v24", "--priority"],
            ["--mode", "delta_lru_fcfs"],
            ["--mode", "delta", "--evict", "none", "--sched", "fcfs", "--no-io-gate", "--admit-order", "fifo"],
        ):
            with self.subTest(argv=argv):
                out = self.tmp / "res" / f"{argv[1]}-{len(argv)}.csv"
                self.run_ok(argv + ["--n-list", "2", "--out-csv", str(out)])
                _, rows, _ = self.run_ok(argv + ["--n-list", "2", "--out-csv", str(out)])
                self.assertEqual(len(rows), 2, "a second run appends to the same file")
                for row in rows:
                    self.assertEqual(rule_errors(row), [])
        self.assertEqual((rows[0]["evict"], rows[0]["offload"]), ("none", 0))

    def test_no_row_holds_a_host_value(self) -> None:
        _, rows, r = self.run_ok(DELTA + ["--n-list", "2"])
        host_values = [socket.gethostname(), getpass.getuser(), str(Path.home()), platform.release(), str(self.tmp)]
        text = r["out_csv"].read_text(encoding="utf-8")
        for value in host_values:
            self.assertNotIn(value, text)
        self.assertEqual(
            (rows[0]["kernel"], rows[0]["host_class"], rows[0]["instance_type"], rows[0]["gpu_class"]),
            ("0.0.0-test", "test", "test.none", "none"),
        )

    def test_host_labels_come_from_the_environment(self) -> None:
        empty = self.tmp / "no-extra-patterns.txt"
        empty.write_text("", encoding="utf-8")
        env = {"COPACK_PROVENANCE_FAKE": "0", "COPACK_HOST_CLASS": "aws-vm",
               "COPACK_INSTANCE_TYPE": "g6.4xlarge", "COPACK_GPU_CLASS": "L4-24GB",
               "COPACK_EXPERIMENT_ID": "E07a", "COPACK_ENFORCE_EAGER": "0",
               "COPACK_LEAK_PATTERNS_FILE": str(empty)}
        saved = dict(os.environ)
        os.environ.update(env)
        try:
            cell = messy.resolve_cell("coloc_v24")
            row = messy.provenance(7, cell, git=dict(CLEAN_GIT), fleet_n=4, workload_id="messy-n4-s7")
        finally:
            os.environ.clear()
            os.environ.update(saved)
        self.assertEqual(
            (row["host_class"], row["instance_type"], row["gpu_class"], row["experiment_id"], row["enforce_eager"]),
            ("aws-vm", "g6.4xlarge", "L4-24GB", "E07a", 0),
        )
        self.assertEqual(row["kernel"], platform.release())
        self.assertEqual(list(row), [n for n, _ in COMMON])

    def test_git_state_reads_commit_and_uncommitted_change(self) -> None:
        """The real git_state(), on a repo that this test makes (no history of this repo needed)."""
        real = getattr(messy, "_hf_real_git_state", messy.git_state)
        repo = self.tmp / "tiny"
        repo.mkdir()
        saved = dict(os.environ)
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            os.environ.pop(name, None)

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test.invalid",
                 "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                capture_output=True, text=True, check=True,
            ).stdout.strip()

        try:
            git("init", "-q")
            (repo / "a.txt").write_text("one\n", encoding="utf-8")
            git("add", "a.txt")
            git("commit", "-q", "-m", "first")
            clean = real(repo)
            self.assertEqual(clean["commit"], git("rev-parse", "HEAD"))
            self.assertEqual((clean["dirty"], clean["patch_sha"], clean["diff"]), (0, "", ""))
            (repo / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
            dirty = real(repo)
        finally:
            os.environ.clear()
            os.environ.update(saved)
        self.assertEqual(dirty["dirty"], 1)
        self.assertRegex(dirty["patch_sha"], r"^[0-9a-f]{16}$")
        self.assertIn("+two", dirty["diff"])

    def test_dirty_run_saves_its_patch_beside_the_results(self) -> None:
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n one\n+changed\n"
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], git_diff=diff)
        self.assertEqual(r["rc"], 0, r["error"])
        _, rows = read_rows(r["out_csv"])
        sha = dirty_git(diff)["patch_sha"]
        self.assertEqual((rows[0]["dirty"], rows[0]["patch_sha"]), (1, sha))
        self.assertEqual(rule_errors(rows[0]), [])
        self.assertEqual((r["out_csv"].parent / f"patch-{sha}.diff").read_text(encoding="utf-8"), diff)

    def test_wrong_header_stops_the_run_before_it_starts(self) -> None:
        out = self.tmp / "res" / "old.csv"
        out.parent.mkdir()
        out.write_text("mode,n_agents,seed\ncoloc_v24,48,42\n", encoding="utf-8")
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", "--out-csv", str(out)])
        self.assertIsInstance(r["error"], RuntimeError)
        self.assertIn("header is not this writer's", str(r["error"]))
        self.assertEqual(out.read_text(encoding="utf-8"), "mode,n_agents,seed\ncoloc_v24,48,42\n")
        self.assertEqual(r["rec"].events, [], "the fleet must not start")

    def test_default_results_path_is_under_runs_and_the_experiment_id(self) -> None:
        empty = self.tmp / "no-extra-patterns.txt"
        empty.write_text("", encoding="utf-8")
        r = run_main(messy, self.tmp, ["--mode", "coloc_v24", "--dry-run", "--n-list", "2", "--out-csv", ""],
                     {"COPACK_EXPERIMENT_ID": "E07a", "COPACK_LEAK_PATTERNS_FILE": str(empty)})
        self.assertEqual(r["rc"], 0, r["stderr"])
        d = json.loads(r["stdout"].strip().splitlines()[-1])
        self.assertEqual(d["out_csv"], "results/runs/E07a/messy_real_world_stress.csv")
        self.assertEqual(d["row"]["experiment_id"], "E07a")
        bad = run_main(messy, self.tmp, ["--mode", "coloc_v24", "--dry-run"], {"COPACK_EXPERIMENT_ID": "../x"})
        self.assertEqual(bad["rc"], 2)
        self.assertIn("COPACK_EXPERIMENT_ID must be", bad["stderr"])

    def test_access_log_goes_into_cell_extra_without_its_directory(self) -> None:
        _, rows, _ = self.run_ok(DELTA + ["--n-list", "2"], {"COPACK_ACCESS_LOG": "/var/log/run7/access_a.jsonl"})
        self.assertIn("access_log=access_a.jsonl", rows[0]["cell_extra"].split(";"))
        self.assertNotIn("run7", rows[0]["cell_extra"])
        self.assertEqual(rule_errors(rows[0]), [])

    def test_bad_cell_extra_is_refused(self) -> None:
        for bad in ("Key=1", "k=a;b", "k=a,b", "k", "k="):
            r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--cell-extra", bad])
            self.assertEqual(r["rc"], 2, bad)

    def test_parent_cgroup_columns_are_merged_when_the_coordinator_has_them(self) -> None:
        header, _, _ = self.run_ok(DELTA + ["--n-list", "2"])
        self.assertNotIn("parent_cgroup_peak_mb", header)
        FakeCoordinator.parent_cgroup_columns = lambda self: {"parent_cgroup_peak_mb": 5120.5}
        try:
            out = self.tmp / "res" / "parent.csv"
            header, rows, _ = self.run_ok(DELTA + ["--n-list", "2", "--out-csv", str(out)])
        finally:
            del FakeCoordinator.parent_cgroup_columns
        # Coordinator columns come after the metrics, then the replay columns close the row.
        self.assertEqual(
            header[-1 - len(messy.REPLAY_COLUMNS):], ["parent_cgroup_peak_mb", *messy.REPLAY_COLUMNS]
        )
        self.assertEqual(rows[0]["parent_cgroup_peak_mb"], "5120.5")

    def test_failed_tool_gives_a_sanitized_first_error(self) -> None:
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "3"], setup=lambda rec: rec.fail_ops.add("ANALYZE"))
        self.assertIsNone(r["error"])
        self.assertEqual(r["rc"], 1, "a run that ends with harness_error exits with a code that is not 0")
        _, rows = read_rows(r["out_csv"])
        self.assertEqual(int(rows[0]["errors"]), 3)
        self.assertIn("ANALYZE failed", rows[0]["first_error"])
        self.assertEqual(rows[0]["end_cause"], "harness_error")
        self.assertEqual(rule_errors(rows[0]), [])


class TestLeakRule(unittest.TestCase):
    """Amendment 1: extra deny patterns come from a local file that is never tracked."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_leak_")
        self.tmp = Path(self._tmp.name)
        self.patterns = self.tmp / "patterns.txt"
        self.patterns.write_text("# made-up marker for this test\n\nzzmark[0-9]+\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extra_pattern_stops_the_run_before_it_starts(self) -> None:
        argv = DELTA + ["--n-list", "2", "--cell-extra", "note=zzmark7"]
        r = run_main(messy, self.tmp, argv, {"COPACK_LEAK_PATTERNS_FILE": str(self.patterns)})
        self.assertIsInstance(r["error"], ValueError)
        self.assertIn("matches the leak pattern run-time pattern 1", str(r["error"]))
        self.assertNotIn("zzmark", str(r["error"]), "the message must not repeat the pattern")
        self.assertFalse(r["out_csv"].exists())
        self.assertEqual(r["rec"].events, [])
        ok = run_main(messy, self.tmp, argv)
        self.assertEqual(ok["rc"], 0, "without the file the made-up marker is not a leak")

    def test_comment_and_blank_lines_are_ignored(self) -> None:
        with mock.patch.dict(os.environ, {"COPACK_LEAK_PATTERNS_FILE": str(self.patterns)}):
            names = [p.pattern for p in messy.leak_patterns()]
        tracked = len(messy.leak_patterns())  # no file set: the shared list
        self.assertEqual(len(names), tracked + 1)
        self.assertEqual(names[-1], "run-time pattern 1")  # a name, not the text of the line

    def test_missing_patterns_file_fails_closed(self) -> None:
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"],
                     {"COPACK_LEAK_PATTERNS_FILE": str(self.tmp / "absent.txt")})
        self.assertIsInstance(r["error"], ValueError)
        self.assertFalse(r["out_csv"].exists())
        self.assertEqual(r["rec"].events, [])

    def test_tracked_patterns_refuse_host_paths_and_ids(self) -> None:
        # Instance ids and private host names are in the list too. The commit guard
        # refuses a file that holds an example of one, so none is written here.
        for value in ("/home/someone/x", "/mnt/nvme/a", "/tmp/x", "someone@example.org",
                      "123456789012", "node.internal"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    messy.check_row_leaks({"first_error": value})
        messy.check_row_leaks({"model": "Qwen/Qwen2.5-Coder-7B-Instruct", "n": 1234567890, "x": 1303.02, "y": None})
        # A number is checked as the text that the file holds.
        with self.assertRaises(ValueError):
            messy.check_row_leaks({"n": 123456789012})

    def test_row_write_refuses_a_leak_and_writes_nothing(self) -> None:
        out = self.tmp / "rows.csv"
        with self.assertRaises(ValueError):
            messy.append_csv_row(out, {"schema": "copack-results/1", "first_error": "see /home/someone/log"})
        self.assertFalse(out.exists())

    def test_sanitize_error_removes_paths_and_marker_text(self) -> None:
        with mock.patch.dict(os.environ, {"COPACK_LEAK_PATTERNS_FILE": str(self.patterns)}):
            text = messy.sanitize_error("RuntimeError: socket /mnt/nvme/socks/a.sock closed on zzmark42 " + "x" * 300)
            messy.check_row_leaks({"first_error": text})
        # The shared rule: a text that still matches a pattern after the path is gone is one token.
        self.assertEqual(text, messy.FREE_TEXT_REFUSED)
        # Without the marker the path becomes a token and the rest of the text stays.
        plain = messy.sanitize_error("RuntimeError: socket /mnt/nvme/socks/a.sock closed " + "x" * 300)
        self.assertIn("<path>", plain)
        self.assertNotIn("/mnt/", plain)
        self.assertLessEqual(len(plain), 160)


if __name__ == "__main__":
    unittest.main()
