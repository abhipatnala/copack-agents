"""Second fixes of the sweep harness: no address in a row, no raw output under
results/, a label is never replaced, and no measured row is lost."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness_sweep_contract import read_csv  # noqa: E402
from harness_sweep_stub import run_harness  # noqa: E402
from test_harness_sweep_amend2 import FullScriptCase  # noqa: E402
from test_harness_sweep_provenance import RowCase  # noqa: E402
from test_harness_sweep_review import SCRIPTS  # noqa: E402

from benchmarks import vllm_bench  # noqa: E402

OLD_FILE = "model,cpu_buf,ctx_tokens\nm,2.0G,4096\n"
ADDRESSES = ["10.1.2.3", "org/m-10.1.2.3", "buf-10.1.2.3.", "10.1.2.3.nip.io", "refused by 10.1.2.3.",
             "0.35.0+10.2.3.4.dev", "x10.1.2.3", "v.10.1.2.3", "999.10.1.2.3", "1.2.3.4.5", "127.0.0.2",
             "010.001.002.003", "10.1.2.3:8000", "a 127.0.0.1 and 172.16.0.9", "255.255.255.255",
             "256.1.1.1"]  # the shared rule takes the form as it is written, also a part above 255
NO_ADDRESS = ["127.0.0.1", "0.0.0.0", "at127.0.0.1and0.0.0.0", "127.0.0.1.", "0.35.0", "1.2.3",
              "1234.1.2.3", "10.1.2.3456", "0.35.0-1", "buf_ratio=1.25;cpu_kv_gb=3.0", ""]


def files_under(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() or p.is_symlink())


class Case(RowCase):
    def setUp(self) -> None:
        super().setUp()
        (self.tmp / "results" / "runs" / "DRY").mkdir(parents=True)
        orig = vllm_bench.platform.release
        vllm_bench.platform.release = lambda: "6.8.0-generic"
        self.addCleanup(setattr, vllm_bench.platform, "release", orig)

    def refused(self, rc: int, err: str, text: str, completions: int = 0) -> None:
        self.assertEqual(rc, 2, err)
        self.assertIn(text, err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(len(self.stub.completions()), completions)

    def take_the_file_away(self, out: Path) -> None:
        """During the run another writer takes the results file, so the measured row cannot go there."""
        self.stub.on_post = lambda _payload: out.write_text(OLD_FILE, encoding="utf-8")

    def rescued(self, raw: str = "raw") -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((self.tmp / raw / "runs" / "DRY").glob("unwritten-*.json"))]


class EndCauseTests(Case):
    """Every row says what ended its measurement, with a value of the closed list, as its last column."""

    CLOSED_LIST = ("target_reached", "oom_kill", "admission_timeout", "rpc_timeout", "step_timeout", "ttft_limit",
                   "sweep_failed", "disk_full", "harness_error")

    def rows_of(self, mode: str, extra: list[str], out: str) -> list[dict]:
        rc, err = self.run_mode(mode, extra, out=out)
        self.assertEqual(rc, 0, err)
        header, rows = read_csv(self.tmp / out)
        self.assertEqual(header[-1], "end_cause")
        self.assertTrue(rows)
        return rows

    def test_the_three_metric_lists_end_with_the_column(self) -> None:
        for metrics in (vllm_bench.T4_METRICS, vllm_bench.STAGE0B_METRICS, vllm_bench.SWEEP_METRICS):
            self.assertEqual(metrics[-1], "end_cause")
            self.assertEqual(metrics.count("end_cause"), 1)
        self.assertIn(vllm_bench.END_CAUSE_DONE, self.CLOSED_LIST)

    def test_a_row_of_each_mode_has_an_end_cause_of_the_closed_list(self) -> None:
        for mode, extra, out in (("stage0b", ["--ctx-list", "4096", "8192"], "s.csv"),
                                 ("t4", ["--policy-label", "lru_fcfs"], "t.csv")):
            with self.subTest(mode=mode):
                for row in self.rows_of(mode, extra, out):
                    self.assertEqual(row["end_cause"], "target_reached")
                    self.assertIn(row["end_cause"], self.CLOSED_LIST)

    def test_a_row_that_goes_to_the_rescue_file_keeps_its_end_cause(self) -> None:
        out = self.tmp / "out.csv"
        self.take_the_file_away(out)
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"])
        self.assertEqual(rc, 2, err)
        saved = self.rescued()
        self.assertEqual(len(saved), 1)
        self.assertIn('"end_cause": "target_reached"', json.dumps(saved[0]))


class AddressRuleTests(unittest.TestCase):
    """SW-M1: the validator refuses an address, and the mask catches one that more text follows."""

    def test_the_validator_refuses_an_address_in_any_value(self) -> None:
        for value in ADDRESSES:
            with self.assertRaises(vllm_bench.HarnessError, msg=value) as ctx:
                vllm_bench.check_no_leak({"note": value})
            self.assertIn("column note holds an IPv4 address", str(ctx.exception))
            self.assertNotIn(value, str(ctx.exception))
        for value in NO_ADDRESS:
            vllm_bench.check_no_leak({"note": value})
        with self.assertRaises(vllm_bench.HarnessError) as ctx:
            vllm_bench.check_no_leak({"cells": [{"note": "ok"}, {"note": "on 10.1.2.3."}]}, "plan value")
        self.assertIn("plan value cells.note holds an IPv4 address", str(ctx.exception))

    def test_the_mask_catches_an_address_that_a_dot_or_more_text_follows(self) -> None:
        for text, want in (("10.1.2.3.", "<ip>."), ("refused by 10.1.2.3.", "refused by <ip>."),
                           ("10.1.2.3.nip.io", "<ip>.nip.io"), ("0.35.0+10.2.3.4.dev", "0.35.0+<ip>.dev"),
                           ("1.2.3.4.5", "<ip>.5"), ("999.10.1.2.3", "<ip>.3"), ("v.10.1.2.3", "v.<ip>"),
                           ("10.1.2.3.10.4.5.6", "<ip>.<ip>"), ("127.0.0.1.", "127.0.0.1."),
                           ("0.0.0.0/0", "0.0.0.0/0"), ("256.1.1.1", "<ip>"), ("1.2.3", "1.2.3")):
            self.assertEqual(vllm_bench.sanitize_text(text), want, text)

    def test_an_added_line_of_a_dirty_tree_with_an_address_stops_the_run(self) -> None:
        with self.assertRaises(vllm_bench.HarnessError) as ctx:
            vllm_bench.check_diff_no_leak("+++ b/f.txt\n@@ -1 +1 @@\n+server is 10.1.2.3.\n")
        self.assertIn("line 3 of the dirty tree's diff holds an IPv4 address", str(ctx.exception))
        vllm_bench.check_diff_no_leak("+++ b/f.txt\n@@ -1 +1 @@\n-server was 10.1.2.3\n+server is 127.0.0.1\n")

    def test_a_version_of_four_numbers_is_spelled_with_a_hyphen(self) -> None:
        for text, want in (("0.35.0.1", "0.35.0-1"), ("2.5.1.0+cu124", "2.5.1-0+cu124"), ("0.35.0", "0.35.0"),
                           ("1.2.3.4.5", "1.2.3.4.5"), ("unknown", "unknown"),
                           # Four numbers that do not start the text are an address, and stay as they are.
                           ("0.35.0+10.2.3.4", "0.35.0+10.2.3.4"), ("built on 10.2.3.4", "built on 10.2.3.4")):
            self.assertEqual(vllm_bench.spell_version(text), want)
        vllm_bench.check_no_leak({"server_version": vllm_bench.spell_version("0.35.0.1")})
        with self.assertRaises(vllm_bench.HarnessError):
            vllm_bench.check_no_leak({"server_version": vllm_bench.spell_version("0.35.0+10.2.3.4")})


class AddressRefusalTests(Case):
    """SW-M1: an address in any column stops the run before the first request."""

    def test_an_address_in_the_model_name_or_a_label_is_refused_in_the_check_and_in_the_run(self) -> None:
        argv = ["--base-url", self.base_url, "--out-csv", str(self.tmp / "out.csv")]
        cases = ((["--model", "org/m-10.1.2.3"], "column model holds an IPv4 address"),
                 (["--model", "m", "--cpu-gb-label", "buf-10.1.2.3."], "column cpu_buf holds an IPv4 address"),
                 (["--model", "m", "--cpu-gb-label", "b10.1.2.3-192.168.1.7"], "column cpu_buf holds"),
                 (["--model", "m", "--policy-label", "lru@10.1.2.3"], "column policy matches"),
                 (["--model", "m", "--policy-label", "lru-10.1.2.3"], "column policy holds an IPv4 address"))
        for extra, text in cases:
            for mode in ("stage0b", "t4", "salt"):
                for check in ([], ["--check-only"]):
                    rc, err = run_harness([*argv, *extra, "--mode", mode, *check], cwd=str(self.tmp))
                    self.refused(rc, err, text)
        self.assertEqual(self.stub.requests, [])
        self.assertFalse((self.tmp / "out.csv").exists())

    def test_an_address_in_a_host_column_or_in_cell_extra_is_refused(self) -> None:
        for var, column in (("COPACK_HOST_CLASS", "host_class"), ("COPACK_INSTANCE_TYPE", "instance_type"),
                            ("COPACK_GPU_CLASS", "gpu_class"), ("PYTHONHASHSEED", "hash_seed")):
            for check in ([], ["--check-only"]):
                rc, err = self.run_mode("stage0b", check, env={"COPACK_PROVENANCE_FAKE": "0", var: "10.20.30.40"})
                self.refused(rc, err, f"column {column} holds an IPv4 address")
        rc, err = self.run_mode("t4", ["--check-only"], env={"COPACK_ACCESS_LOG": "log-10.1.2.3.jsonl"})
        self.refused(rc, err, "column cell_extra holds an IPv4 address")
        self.assertFalse((self.tmp / "out.csv").exists())

    def test_a_server_version_with_an_address_is_refused_and_four_numbers_are_spelled(self) -> None:
        for version in ("0.35.0+10.2.3.4.dev", "10.2.3.4.", "0.35.0 on 10.2.3.4:8000", "0.35.0+10.2.3.4"):
            self.stub.version = version
            for mode in ("stage0b", "t4"):
                rc, err = self.run_mode(mode)
                self.refused(rc, err, "column server_version holds an IPv4 address")
        self.assertFalse((self.tmp / "out.csv").exists())
        for n, (version, want) in enumerate((("0.35.0.1", "0.35.0-1"), ("2.5.1.0+cu124", "2.5.1-0+cu124"))):
            self.stub.version = version
            rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"], out=f"v{n}.csv")
            self.assertEqual(rc, 0, err)
            self.assertEqual(read_csv(self.tmp / f"v{n}.csv")[1][0]["server_version"], want)


class RawFolderLinkTests(Case):
    """SW-M2: the whole raw folder is resolved, links included, from the repository root and the working folder."""

    def link_shapes(self) -> list[tuple[str, str]]:
        tmp, results = self.tmp, self.tmp / "results"
        (tmp / "a").mkdir()
        os.symlink("../results/runs", tmp / "a" / "runs")                      # runs is a link
        (tmp / "b" / "runs").mkdir(parents=True)
        os.symlink("../../results/runs/DRY", tmp / "b" / "runs" / "DRY")       # the experiment folder is a link
        (tmp / "c").mkdir()
        os.symlink(results / "runs", tmp / "c" / "runs")                       # an absolute link
        os.symlink("results/runs", tmp / "hop")
        (tmp / "d").mkdir()
        os.symlink("../hop", tmp / "d" / "runs")                               # a chain of two links
        (tmp / "store").mkdir()
        os.symlink("../results", tmp / "store" / "runs")
        os.symlink("store", tmp / "e")                                         # a link to a folder whose runs is a link
        os.symlink(results / "runs" / "DRY", tmp / "results-link")
        (tmp / "f").mkdir()
        os.symlink("../results-link/..", tmp / "f" / "runs")                   # a link, then .. back into results/runs
        return [("a", "runs is a link"), ("b", "the experiment folder is a link"), ("c", "an absolute link"),
                ("d", "a chain of two links"), ("e", "a root link, then a link"), ("f", "a link and ..")]

    def test_a_link_at_any_level_into_results_is_refused(self) -> None:
        self.take_the_file_away(self.tmp / "out.csv")
        for raw, shape in self.link_shapes():
            before = files_under(self.tmp / "results")
            for check in (["--check-only"], []):
                rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", *check], env={"COPACK_RAW_DIR": raw})
                self.refused(rc, err, "COPACK_RAW_DIR must not be results/")
            self.assertEqual(files_under(self.tmp / "results"), before, shape)
        self.assertEqual(self.stub.requests, [])
        self.assertFalse((self.tmp / "out.csv").exists())

    def test_results_is_measured_from_the_repository_root_too(self) -> None:
        sub = self.tmp / "sub"
        sub.mkdir()
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "stage0b", "--ctx-list", "4096",
                "--out-csv", str(self.tmp / "out.csv")]
        self.take_the_file_away(self.tmp / "out.csv")
        with mock.patch.object(vllm_bench, "REPO_ROOT", self.tmp):
            for raw in ("../results/rawx", "../results", str(self.tmp / "results" / "y"), "../a-link"):
                if raw == "../a-link":
                    os.symlink("results", self.tmp / "a-link")
                for check in (["--check-only"], []):
                    rc, err = run_harness([*argv, *check], {"COPACK_RAW_DIR": raw}, cwd=str(sub))
                    self.refused(rc, err, "COPACK_RAW_DIR must not be results/")
            # A folder beside results/ whose name only starts with it is another folder.
            rc, err = run_harness(["--model", "stub-model", "--mode", "salt", "--check-only"],
                                  {"COPACK_RAW_DIR": "../resultsx/raw"}, cwd=str(sub))
            self.assertEqual(rc, 0, err)
        self.assertEqual(files_under(self.tmp / "results"), [])

    def test_the_results_folder_of_the_runs_own_file_counts_wherever_it_is(self) -> None:
        # Neither the repository's results/ nor the working folder's: the folder named
        # results that holds this run's results file.
        sub = self.tmp / "sub"
        sub.mkdir()
        out = self.tmp / "elsewhere" / "results" / "runs" / "DRY" / "out.csv"
        out.parent.mkdir(parents=True)
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "stage0b", "--ctx-list", "4096",
                "--out-csv", str(out)]
        self.take_the_file_away(out)
        os.symlink("elsewhere/results/runs", self.tmp / "side")
        for raw in ("../elsewhere/results/rawx", "../elsewhere/results", "../side/x"):
            for check in (["--check-only"], []):
                rc, err = run_harness([*argv, *check], {"COPACK_RAW_DIR": raw}, cwd=str(sub))
                self.refused(rc, err, "COPACK_RAW_DIR must not be results/")
        self.assertEqual(self.stub.requests, [])
        self.assertEqual(files_under(self.tmp / "elsewhere"), [])
        rc, err = run_harness(argv, {"COPACK_RAW_DIR": "../elsewhere/raw"}, cwd=str(sub))
        self.assertEqual(rc, 2, err)  # the file was taken away, so the row goes to the raw folder
        self.assertEqual([p.split("/")[:3] for p in files_under(self.tmp / "elsewhere") if p != "results/runs/DRY/out.csv"],
                         [["raw", "runs", "DRY"]])

    def test_the_folder_is_checked_once_more_before_the_rescue_file(self) -> None:
        # The link comes during the run, after every check before the start has passed.
        out = self.tmp / "out.csv"

        def link_and_take(_payload: dict) -> None:
            out.write_text(OLD_FILE, encoding="utf-8")
            if not (self.tmp / "raw").exists():
                (self.tmp / "raw").mkdir()
                os.symlink("../results/runs", self.tmp / "raw" / "runs")

        self.stub.on_post = link_and_take
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"])
        self.assertEqual(rc, 2, err)
        self.assertIn("different header", err)
        self.assertIn("printed above", err)
        printed = [json.loads(ln) for ln in err.splitlines() if ln.startswith('{"unwritten_rows"')]
        self.assertEqual([r["ctx_tokens"] for r in printed[0]["unwritten_rows"]], [4096])
        self.assertEqual(files_under(self.tmp / "results"), [])

        # The same for a link that comes between the folder check and the write.
        folder = self.tmp / "late" / "runs" / "DRY"
        folder.parent.mkdir(parents=True)
        os.symlink(self.tmp / "results" / "runs" / "DRY", folder)
        with mock.patch.object(vllm_bench, "raw_dir", return_value=folder), \
                mock.patch.object(vllm_bench, "REPO_ROOT", self.tmp):
            with self.assertRaises(vllm_bench.HarnessError) as ctx:
                vllm_bench.save_unwritten_rows(out, ["run_id"], [{"run_id": "vllm_bench-0123456789abcdef"}], "why")
        self.assertIn("leads into results/", str(ctx.exception))
        self.assertEqual(files_under(self.tmp / "results"), [])

    def test_the_name_of_the_rescue_file_is_never_a_path(self) -> None:
        row = {"run_id": "../../results/runs/DRY/evil", "host_class": "/srv/bench", "cold_ms": 1.5}
        with mock.patch.dict(os.environ, {"COPACK_RAW_DIR": str(self.tmp / "rawdir")}):
            with self.assertRaises(vllm_bench.HarnessError) as ctx:
                vllm_bench.write_rows(self.tmp / "rows.csv", list(row.keys()), [row])
        self.assertIn("The measured rows are saved as unwritten-vllm_bench-", str(ctx.exception))
        saved = files_under(self.tmp / "rawdir")
        self.assertEqual(len(saved), 1)
        self.assertRegex(saved[0], r"^runs/DRY/unwritten-vllm_bench-[0-9a-f]{16}\.json$")
        self.assertEqual(json.loads((self.tmp / "rawdir" / saved[0]).read_text())["rows"], [row])
        self.assertEqual(files_under(self.tmp / "results"), [])


class RawFolderScriptTests(FullScriptCase):
    """SW-M2 in the scripts: the folder of the server log follows the same rule."""

    def raw_dir_ok(self, script: Path, raw: str, cwd: Path) -> subprocess.CompletedProcess:
        text = script.read_text(encoding="utf-8")
        fn = text[text.index("raw_dir_ok() {"):text.index("raw_dir_ok || exit 2")]
        env = {"PATH": "/usr/bin:/bin", "RAW_DIR": raw, "REPO_ROOT": str(self.tmp)}
        return subprocess.run(["bash", "-c", fn + "\nraw_dir_ok && echo RAW-OK\n"], cwd=cwd, env=env,
                              capture_output=True, text=True)

    def test_the_scripts_own_check_of_the_raw_folder(self) -> None:
        tmp = self.tmp
        (tmp / "results" / "runs").mkdir(parents=True)
        (tmp / "sub").mkdir()
        os.symlink("results", tmp / "lnk")
        (tmp / "raw").mkdir()
        os.symlink("../results/runs", tmp / "raw" / "runs")
        os.symlink("lnk/runs", tmp / "hop")
        for script in SCRIPTS:
            for raw, cwd in (("results/runs/DRY", tmp), ("results", tmp), ("lnk/runs/DRY", tmp),
                             ("raw/runs/DRY", tmp), ("hop/DRY", tmp), ("../results/rawx/runs/DRY", tmp / "sub"),
                             ("./sub/../results/x/runs/DRY", tmp), (str(tmp / "results" / "y"), tmp / "sub")):
                res = self.raw_dir_ok(script, raw, cwd)
                self.assertEqual(res.returncode, 1, (script.name, raw, res.stdout))
                self.assertIn("COPACK_RAW_DIR must not be results/", res.stderr)
            for raw in ("logs/runs/DRY", "resultsx/runs/DRY", "Results/raw/runs/DRY", "sub/results2/runs/DRY"):
                res = self.raw_dir_ok(script, raw, tmp)
                self.assertEqual((res.returncode, res.stdout), (0, "RAW-OK\n"), (script.name, raw, res.stderr))
            text = script.read_text(encoding="utf-8")
            start = text[text.index("start_vllm() {"):text.index("# Every harness call goes through here")]
            # Checked at the top, before the folders are made, and before the server log is written.
            self.assertEqual(text.count("raw_dir_ok || exit 2"), 3)
            self.assertLess(start.index("raw_dir_ok || exit 2"), start.index("vllm serve"))

    def test_a_dry_run_refuses_a_raw_folder_that_links_into_results(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        (self.tmp / "rawroot").mkdir()
        os.symlink(repo / "results" / "runs", self.tmp / "rawroot" / "runs")
        (self.tmp / "rawroot2" / "runs").mkdir(parents=True)
        os.symlink(repo / "results" / "runs" / "DRY", self.tmp / "rawroot2" / "runs" / "DRY")
        for script, args in ((SCRIPTS[0], []), (SCRIPTS[1], ["sweep", self.kv])):
            for raw in ("rawroot", "rawroot2"):
                res = self.dry(script, args, {"COPACK_RAW_DIR": str(self.tmp / raw)})
                self.assertEqual(res.returncode, 2, (script.name, raw, res.stdout))
                self.assertIn("COPACK_RAW_DIR must not be results/", res.stderr)
                self.assertNotIn("DRY RUN COMPLETE", res.stdout)
                self.assertNotIn("CHECK OK", res.stdout)


class LabelTests(Case):
    """SW-M3: a label or the server's version is never replaced or masked."""

    def test_no_column_of_a_row_is_free_text(self) -> None:
        self.assertFalse(hasattr(vllm_bench, "FREE_TEXT_COLUMNS"))
        self.assertFalse(hasattr(vllm_bench, "free_text"))

    def test_a_label_that_matches_only_after_the_measurement_sends_the_row_to_the_rescue_file(self) -> None:
        pats = self.tmp / "patterns.txt"
        cases = (("stage0b", ["--ctx-list", "4096", "--cpu-gb-label", "my_label"], "cpu_buf", "my_label", "my_l"),
                 ("t4", ["--policy-label", "zzq_policy"], "policy", "zzq_policy", "zzq_"),
                 ("stage0b", ["--ctx-list", "4096"], "server_version", "0.0.0-stub", "0-stub"))
        for n, (mode, extra, column, value, pattern) in enumerate(cases):
            pats.write_text("", encoding="utf-8")
            self.stub.clear()
            # The pattern for the value comes into the pattern file during the run.
            self.stub.on_post = lambda _payload, p=pattern: pats.write_text(p + "\n", encoding="utf-8")
            raw = f"raw{n}"
            rc, err = self.run_mode(mode, extra, env={"COPACK_LEAK_PATTERNS_FILE": str(pats), "COPACK_RAW_DIR": raw},
                                    out=f"out{n}.csv")
            self.assertEqual(rc, 2, err)
            self.assertIn(f"column {column} matches the leak pattern run-time pattern 1", err)
            self.assertGreater(len(self.stub.completions()), 0)  # the measurement was made
            saved = self.rescued(raw)
            self.assertEqual([r[column] for s in saved for r in s["rows"]], [value])
            out = self.tmp / f"out{n}.csv"
            text = out.read_text(encoding="utf-8") if out.exists() else ""
            self.assertNotIn("<redacted>", text)
            self.assertNotIn(value, text)
            self.assertEqual(len(text.splitlines()), 0)

    def test_a_label_with_an_address_is_refused_and_not_masked(self) -> None:
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--cpu-gb-label", "b10.1.2.3-192.168.1.7"])
        self.refused(rc, err, "column cpu_buf holds an IPv4 address")
        self.assertNotIn("<ip>", err)
        self.assertFalse((self.tmp / "out.csv").exists())


class WriteErrorTests(Case):
    """SW-S1: any error while a measured row is written sends the row to the rescue file."""

    def test_a_version_that_the_file_cannot_encode_does_not_lose_the_row(self) -> None:
        self.stub.version = "0.35.0\udc80"  # a lone surrogate: the write raises UnicodeEncodeError
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"])
        self.assertEqual(rc, 2, err)
        self.assertIn("UnicodeEncodeError", err)
        self.assertEqual(len(self.stub.completions()), 13)
        saved = self.rescued()
        self.assertEqual([(r["ctx_tokens"], r["server_version"]) for r in saved[0]["rows"]], [(4096, "0.35.0\udc80")])
        self.assertEqual(files_under(self.tmp / "results"), [])

    def test_every_kind_of_error_at_the_write_saves_the_row(self) -> None:
        row = {"run_id": "vllm_bench-0123456789abcdef", "cold_ms": 12.5}
        for n, error in enumerate((csv.Error("field larger than field limit"), ValueError("bad value"),
                                   RuntimeError("boom"), KeyError("k"), UnicodeEncodeError("utf-8", "x", 0, 1, "no"),
                                   MemoryError(), OSError(28, "No space left on device"), TypeError("t"))):
            raw = self.tmp / f"rawdir{n}"
            with mock.patch.dict(os.environ, {"COPACK_RAW_DIR": str(raw)}), \
                    mock.patch.object(vllm_bench, "append_rows", side_effect=error):
                with self.assertRaises(vllm_bench.HarnessError) as ctx:
                    vllm_bench.write_rows(self.tmp / "rows.csv", list(row.keys()), [row])
            self.assertIn(type(error).__name__, str(ctx.exception))
            saved = json.loads((raw / "runs/DRY/unwritten-vllm_bench-0123456789abcdef.json").read_text())
            self.assertEqual(saved["rows"], [row])
            self.assertIn(type(error).__name__, saved["reason"])

    def test_any_error_of_the_rescue_file_prints_the_rows(self) -> None:
        row = {"run_id": "vllm_bench-0123456789abcdef", "cold_ms": 12.5}
        for error in (RuntimeError("boom"), ValueError("v"), OSError(30, "Read-only file system")):
            with mock.patch.object(vllm_bench, "append_rows", side_effect=csv.Error("c")), \
                    mock.patch.object(vllm_bench, "save_unwritten_rows", side_effect=error), \
                    mock.patch("sys.stderr") as err:
                with self.assertRaises(vllm_bench.HarnessError) as ctx:
                    vllm_bench.write_rows(self.tmp / "rows.csv", list(row.keys()), [row])
            self.assertIn("printed above", str(ctx.exception))
            printed = "".join(call.args[0] for call in err.write.call_args_list)
            self.assertEqual(json.loads(printed)["unwritten_rows"], [row])


class PassedOnOptionTests(FullScriptCase):
    """What the part 2 script refuses in its arguments."""

    def test_help_and_the_scripts_own_options_are_refused(self) -> None:
        own = ["--mode", "--model", "--plan-file", "--plan-cell", "--out-csv", "--seed", "--evict",
               "--cpu-kv-bytes", "--nvme-mount"]
        cases = [["sweep", self.kv, "--help"], ["rvr", self.kv, "-h"], ["sweep", self.kv, "-hx"],
                 ["sweep", self.kv, "--sweep-ratios", "1.0", "--help"], ["sweep", self.kv, "--check-only"],
                 ["sweep", self.kv, "--mode=salt"], ["rvr", self.kv, "--out-csv=x.csv"]]
        cases += [["sweep", self.kv, opt, "salt"] for opt in own]
        for args in cases:
            res = self.dry(SCRIPTS[1], args)
            self.assertEqual(res.returncode, 2, (args, res.stdout))
            self.assertIn("cannot be passed on", res.stderr)
            self.assertNotIn("CHECK OK", res.stdout)
            self.assertNotIn("DRY RUN COMPLETE", res.stdout)
            self.assertNotIn("usage:", res.stdout)

    def test_a_short_form_of_an_option_is_refused_by_the_harness(self) -> None:
        for args in (["sweep", self.kv, "--he"], ["sweep", self.kv, "--mod", "salt"],
                     ["sweep", self.kv, "--out", "x.csv"], ["rvr", self.kv, "--sweep-rat", "1.0"]):
            res = self.dry(SCRIPTS[1], args)
            self.assertEqual(res.returncode, 2, (args, res.stdout))
            self.assertIn("unrecognized arguments", res.stderr)
            self.assertNotIn("DRY RUN COMPLETE", res.stdout)
        with self.assertRaises(SystemExit):
            run_harness(["--model", "m", "--mode", "salt", "--check", "--base", "x"])

    def test_an_empty_step_is_unknown_and_the_suite_takes_no_options(self) -> None:
        for args, text in (([""], "unknown step"), (["", "kv_root=x"], "unknown step"),
                           (["all", "--sweep-ratios", "1.0"], "the suite takes no options"),
                           (["all", "--help"], "cannot be passed on")):
            res = self.dry(SCRIPTS[1], args)
            self.assertEqual(res.returncode, 2, (args, res.stdout))
            self.assertIn(text, res.stderr)
            self.assertNotIn("CHECK OK", res.stdout)

    def test_a_dry_run_prints_no_raw_stats_of_an_older_run(self) -> None:
        raw = self.tmp / "oldraw" / "runs" / "DRY"
        raw.mkdir(parents=True)
        for name in ("stats_7b_hiq.json", "stats_14b_auto.json"):
            (raw / name).write_text('{"marker": "OLD-STATS-OF-ANOTHER-RUN"}\n', encoding="utf-8")
        res = self.dry(SCRIPTS[1], [], {"COPACK_RAW_DIR": str(self.tmp / "oldraw")})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("DRY RUN COMPLETE", res.stdout)
        self.assertNotIn("OLD-STATS-OF-ANOTHER-RUN", res.stdout)


class CheckFindsTests(Case):
    """What the check finds before a run is spent."""

    def test_a_results_file_that_cannot_be_written_is_found_by_the_check(self) -> None:
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"])
        self.assertEqual(rc, 0, err)
        out = self.tmp / "out.csv"
        before = out.read_text(encoding="utf-8")
        out.chmod(0o444)
        self.addCleanup(out.chmod, 0o644)
        self.stub.clear()
        for mode_args in (["--check-only"], []):
            rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", *mode_args])
            self.refused(rc, err, "the results file cannot be written")
        self.assertEqual(self.stub.requests, [])
        self.assertEqual(out.read_text(encoding="utf-8"), before)
        self.assertFalse((self.tmp / "raw").exists())

    def test_a_folder_as_the_results_file_or_the_plan_file_gets_the_harness_message(self) -> None:
        (self.tmp / "adir").mkdir()
        for mode in ("stage0b", "t4", "sweep"):
            for check in (["--check-only"], []):
                rc, err = self.run_mode(mode, check, out="adir")
                self.refused(rc, err, "--out-csv names a folder")
        plan = self.tmp / "plan.json"
        plan.write_text("{}", encoding="utf-8")
        plan.chmod(0o444)
        self.addCleanup(plan.chmod, 0o644)
        for target, text in ((self.tmp / "adir", "--plan-file names a folder"), (plan, "the plan file cannot be written")):
            for check in (["--check-only"], []):
                rc, err = self.run_mode("sweep-plan", ["--plan-file", str(target), "--kv-bytes-per-token", "196608",
                                                       *check])
                self.refused(rc, err, text)
        self.assertEqual(self.stub.requests, [])

    def test_a_context_size_of_0_or_less_is_refused_in_every_mode(self) -> None:
        plan = ["--plan-file", str(self.tmp / "plan.json"), "--kv-bytes-per-token", "196608"]
        for mode, extra in (("stage0b", []), ("t4", []), ("salt", []), ("sweep", []), ("sweep-plan", plan)):
            for sizes in (["0"], ["-5"], ["4096", "0"]):
                for check in (["--check-only"], []):
                    rc, err = self.run_mode(mode, [*extra, "--ctx-list", *sizes, *check])
                    self.refused(rc, err, "each context size of --ctx-list must be above 0")
        self.assertEqual(self.stub.requests, [])
        self.assertFalse((self.tmp / "out.csv").exists())

    def test_the_mount_of_the_kv_files_must_name_a_folder(self) -> None:
        (self.tmp / "afile").write_text("x", encoding="utf-8")
        for mount in (str(self.tmp / "none"), str(self.tmp / "afile")):
            for mode in ("stage0b", "t4", "sweep"):
                for check in (["--check-only"], []):
                    rc, err = self.run_mode(mode, ["--nvme-mount", mount, *check])
                    self.refused(rc, err, "--nvme-mount must name a folder")
        self.assertEqual(self.stub.requests, [])
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--nvme-mount", str(self.tmp)])
        self.assertEqual(rc, 0, err)
        if Path(vllm_bench.DEFAULT_NVME_MOUNT).is_dir():
            return  # the rest needs a host without the default mount
        # A planned experiment needs the default mount to be there too. A DRY run takes the default as it is.
        self.stub.clear()
        pats = self.tmp / "no-extra-patterns.txt"
        pats.write_text("", encoding="utf-8")
        env = {"COPACK_EXPERIMENT_ID": "E07", "COPACK_LEAK_PATTERNS_FILE": str(pats)}
        rc, err = self.run_mode("stage0b", ["--evict", "lru", "--check-only"], env=env)
        self.refused(rc, err, "--nvme-mount must name a folder")
        self.assertEqual(self.stub.requests, [])
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"], out="default-mount.csv")
        self.assertEqual(rc, 0, err)


if __name__ == "__main__":
    unittest.main()
