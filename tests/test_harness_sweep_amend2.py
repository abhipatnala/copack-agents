"""The sweep harness: raw logs outside results/, checks before the
server starts, no lost row, a dry run that starts nothing, and no IPv4 address in free text."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harness_sweep_stub  # noqa: E402
from harness_sweep_contract import read_csv  # noqa: E402
from harness_sweep_stub import no_git_env, run_harness  # noqa: E402
from test_harness_sweep_provenance import RowCase  # noqa: E402
from test_harness_sweep_review import SCRIPTS, ScriptCase  # noqa: E402

from benchmarks import vllm_bench  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OLD_FILE = "model,cpu_buf,ctx_tokens\nm,2.0G,4096\n"
STAND_INS = ("vllm", "pkill", "curl", "rm", "mkdir", "tee", "sleep", "tail")


def files_under(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


class RawFolderTests(ScriptCase):
    """The server log and the console output are raw logs, not results."""

    def test_the_scripts_write_no_log_under_results(self) -> None:
        for script in SCRIPTS:
            text = script.read_text(encoding="utf-8")
            self.assertNotIn("results/vllm_server.log", text)
            self.assertNotIn('tee "$OUT_DIR', text)
            self.assertIn('RAW_DIR="$COPACK_RAW_DIR/runs/$COPACK_EXPERIMENT_ID"', text)
            self.assertIn('export COPACK_RAW_DIR="${COPACK_RAW_DIR:-raw}"', text)
            self.assertIn("COPACK_RAW_DIR", text.split("set -euo")[0])

    def test_the_server_log_goes_to_the_raw_folder(self) -> None:
        for script in SCRIPTS:
            res, argv = self.start_server(script, {})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIsNotNone(argv)
            self.assertEqual(files_under(self.last_work), ["argv.txt", "rawlogs/vllm_server.log"])
            self.assertIn("server-says-hello", (self.last_work / "rawlogs/vllm_server.log").read_text())

    def test_the_script_names_the_raw_folder_from_the_variable(self) -> None:
        for script in SCRIPTS:
            text = script.read_text(encoding="utf-8")
            top = text[text.index("set -euo pipefail"):text.index("VENV_ACTIVATE=/mnt/nvme/venv/bin/activate")]
            for env, want in (({}, "raw/runs/DRY"), ({"COPACK_RAW_DIR": "logs/x"}, "logs/x/runs/DRY")):
                res = subprocess.run(["bash", "-c", top + '\necho "RAW=$RAW_DIR child=$(bash -c \'echo $COPACK_RAW_DIR\')"'],
                                     cwd=self.tmp, env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(f"RAW={want} child={want[:-len('/runs/DRY')]}", res.stdout)


class RawFolderHarnessTests(RowCase):
    def test_a_raw_folder_under_results_is_refused(self) -> None:
        for raw in ("results", "results/raw", "./results/runs/x"):
            rc, err = self.run_mode("stage0b", env={"COPACK_RAW_DIR": raw})
            self.assertEqual(rc, 2, err)
            self.assertIn("COPACK_RAW_DIR must not be results/", err)
            self.assertEqual(self.stub.requests, [])


class CheckOnlyTests(RowCase):
    """What the harness checks without a server, before the script starts one."""

    def check(self, mode: str, extra: list[str] | None = None, env: dict[str, str] | None = None) -> tuple[int, str]:
        return self.run_mode(mode, ["--check-only", *(extra or [])], env)

    def test_a_check_sends_no_request_and_writes_nothing(self) -> None:
        plan_p = self.tmp / "plan.json"
        for mode, extra in (("stage0b", []), ("t4", ["--priority"]), ("salt", []),
                            ("sweep", []), ("sweep-plan", ["--plan-file", str(plan_p), "--kv-bytes-per-token", "196608"])):
            rc, err = self.check(mode, extra)
            self.assertEqual(rc, 0, err)
            self.assertEqual(harness_sweep_stub.last_stdout, f"CHECK OK {mode}\n")
            self.assertEqual(self.stub.requests, [])  # not even GET /version
            self.assertEqual(list(self.tmp.iterdir()), [])

    def test_a_check_finds_a_header_that_differs(self) -> None:
        (self.tmp / "out.csv").write_text(OLD_FILE, encoding="utf-8")
        for mode in ("stage0b", "t4", "sweep"):
            rc, err = self.check(mode)
            self.assertEqual(rc, 2, err)
            self.assertIn("different header", err)
        self.assertEqual(self.stub.requests, [])
        self.assertEqual((self.tmp / "out.csv").read_text(encoding="utf-8"), OLD_FILE)

    def test_a_check_finds_a_provenance_column_that_is_refused(self) -> None:
        orig = vllm_bench.platform.release
        vllm_bench.platform.release = lambda: "6.8.0-generic"
        self.addCleanup(setattr, vllm_bench.platform, "release", orig)
        for mode in ("stage0b", "t4", "sweep"):
            rc, err = self.check(mode, env={"COPACK_PROVENANCE_FAKE": "0", "COPACK_HOST_CLASS": "/srv/bench"})
            self.assertEqual(rc, 2, err)
            self.assertIn("column host_class matches", err)
            rc, err = self.check(mode, env={"COPACK_ACCESS_LOG": str(self.tmp / "a@b.jsonl")})
            self.assertEqual(rc, 2, err)
            self.assertIn("column cell_extra matches", err)
        self.assertEqual(self.stub.requests, [])

    def test_a_check_finds_a_folder_that_cannot_be_written(self) -> None:
        locked = self.tmp / "locked"
        locked.mkdir()
        locked.chmod(0o555)
        self.addCleanup(locked.chmod, 0o755)
        (self.tmp / "afile").write_text("x", encoding="utf-8")
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "stage0b", "--check-only"]
        for out, env, text in ((str(locked / "runs" / "out.csv"), {}, "the folder of the results file cannot be written"),
                               (str(self.tmp / "afile" / "out.csv"), {}, "the folder of the results file cannot be written"),
                               (str(self.tmp / "out.csv"), {"COPACK_RAW_DIR": str(locked / "raw")}, "the raw folder"),
                               (str(self.tmp / "out.csv"), {"COPACK_RAW_DIR": str(self.tmp / "afile")}, "the raw folder")):
            rc, err = run_harness([*argv, "--out-csv", out], env, cwd=str(self.tmp))
            self.assertEqual(rc, 2, (out, env, err))
            self.assertIn(text, err)
        rc, err = run_harness(["--model", "stub-model", "--mode", "sweep-plan", "--check-only", "--plan-file",
                               str(locked / "p" / "plan.json"), "--kv-bytes-per-token", "196608"], cwd=str(self.tmp))
        self.assertEqual(rc, 2, err)
        self.assertIn("the folder of the plan file cannot be written", err)
        self.assertEqual(self.stub.requests, [])

    def test_a_check_finds_bad_plan_inputs_and_bad_switches(self) -> None:
        plan = ["--plan-file", str(self.tmp / "plan.json")]
        for extra, env, text in (
                ([*plan, "--kv-bytes-per-token", "196608", "--ctx-list", "4096", "4096"], {}, "given twice"),
                ([*plan, "--kv-bytes-per-token", "196608", "--sweep-ratios", "1e9"], {}, "at most 16"),
                ([*plan, "--kv-bytes-per-token", "196608", "--sweep-storage", "a/b"], {}, "storage label"),
                (plan, {}, "--kv-bytes-per-token"),
                ([*plan, "--kv-bytes-per-token", "196608"], {"COPACK_ENFORCE_EAGER": "true"}, "must be 0 or 1"),
                ([*plan, "--kv-bytes-per-token", "196608"], {"COPACK_EXPERIMENT_ID": "E07"}, "COPACK_LEAK_PATTERNS_FILE")):
            rc, err = self.check("sweep-plan", extra, env)
            self.assertEqual(rc, 2, (extra, err))
            self.assertIn(text, err)
        self.assertEqual(self.stub.requests, [])
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_a_check_of_a_cell_reads_the_plan_when_it_is_given(self) -> None:
        plan_p = self.tmp / "plan.json"
        rc, err = self.run_mode("sweep-plan", ["--plan-file", str(plan_p), "--kv-bytes-per-token", "196608",
                                               "--ctx-list", "4096", "--sweep-ratios", "1.0"])
        self.assertEqual(rc, 0, err)
        bytes_ = json.loads(plan_p.read_text(encoding="utf-8"))["cells"][0]["cpu_bytes"]
        self.stub.clear()
        rc, err = self.check("sweep", ["--plan-file", str(plan_p), "--plan-cell", "0", "--cpu-kv-bytes", str(bytes_)])
        self.assertEqual(rc, 0, err)
        rc, err = self.check("sweep", ["--plan-file", str(plan_p), "--plan-cell", "0", "--cpu-kv-bytes", "1"])
        self.assertEqual(rc, 2, err)
        self.assertIn("but plan cell 0 is for", err)
        self.assertEqual(self.stub.requests, [])
        self.assertFalse((self.tmp / "out.csv").exists())


class NoLostRowTests(RowCase):
    """A row of a finished measurement is written, or saved under the raw folder."""

    def saved(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.tmp / "raw/runs/DRY").glob("*.json"))]

    def test_a_file_that_changes_during_the_run_saves_the_row_in_the_raw_folder(self) -> None:
        out = self.tmp / "out.csv"

        def swap_file(_payload: dict) -> None:
            out.write_text(OLD_FILE, encoding="utf-8")  # another writer takes the file while the probe runs

        self.stub.on_post = swap_file
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--cpu-gb-label", "3.0G"])
        self.assertEqual(rc, 2, err)
        self.assertIn("different header", err)
        self.assertIn("The measured rows are saved as unwritten-vllm_bench-", err)
        self.assertEqual(out.read_text(encoding="utf-8"), OLD_FILE)
        saved = self.saved()
        self.assertEqual(len(saved), 1)
        self.assertEqual((saved[0]["schema"], saved[0]["out_csv"]), ("copack-unwritten-rows/1", "out.csv"))
        self.assertEqual(saved[0]["fieldnames"], list(saved[0]["rows"][0].keys()))
        row = saved[0]["rows"][0]
        self.assertEqual((row["ctx_tokens"], row["cpu_buf"], row["seed"]), (4096, "3.0G", 42))
        self.assertIn("cold_ms", row)
        self.assertEqual(files_under(self.tmp), ["out.csv", f"raw/runs/DRY/unwritten-{row['run_id']}.json"])

    def test_a_write_error_saves_the_row_of_t4_and_of_a_sweep_group(self) -> None:
        with mock.patch.object(vllm_bench, "append_rows", side_effect=OSError(28, "No space left on device")):
            rc, err = self.run_mode("t4", ["--policy-label", "lru_fcfs"], env={"COPACK_RAW_DIR": "elsewhere"})
            self.assertEqual(rc, 2, err)
            self.assertIn("No space left on device", err)
            saved = [json.loads(p.read_text()) for p in (self.tmp / "elsewhere/runs/DRY").glob("*.json")]
            self.assertEqual(len(saved), 1)
            self.assertEqual((saved[0]["rows"][0]["policy"], saved[0]["rows"][0]["fleet_n"]), ("lru_fcfs", 16))
            self.assertIn("makespan_s", saved[0]["rows"][0])

            plan_p = self.tmp / "plan.json"
            rc, err = self.run_mode("sweep-plan", ["--plan-file", str(plan_p), "--kv-bytes-per-token", "196608",
                                                   "--ctx-list", "4096", "--sweep-ratios", "1.0", "--sweep-conc", "2",
                                                   "--sweep-repeats", "1", "--sweep-flush-count", "0"])
            self.assertEqual(rc, 0, err)
            bytes_ = json.loads(plan_p.read_text(encoding="utf-8"))["cells"][0]["cpu_bytes"]
            rc, err = self.run_mode("sweep", ["--plan-file", str(plan_p), "--plan-cell", "0",
                                              "--cpu-kv-bytes", str(bytes_)], out="sweep.csv")
            self.assertEqual(rc, 2, err)
            self.assertEqual([len(s["rows"]) for s in self.saved()], [2])  # the two rows of the group, in one file
        self.assertFalse((self.tmp / "out.csv").exists())
        self.assertFalse((self.tmp / "results").exists())

    def test_a_refused_column_is_named_and_the_row_is_saved(self) -> None:
        out = self.tmp / "rows.csv"
        row = {"run_id": "vllm_bench-0123456789abcdef", "host_class": "/srv/bench", "cold_ms": 12.5}
        with mock.patch.dict(os.environ, {"COPACK_RAW_DIR": str(self.tmp / "rawdir")}):
            with self.assertRaises(vllm_bench.HarnessError) as ctx:
                vllm_bench.write_rows(out, list(row.keys()), [row])
        self.assertIn("column host_class matches", str(ctx.exception))
        self.assertIn("unwritten-vllm_bench-0123456789abcdef.json", str(ctx.exception))
        self.assertFalse(out.exists())
        saved = json.loads((self.tmp / "rawdir/runs/DRY/unwritten-vllm_bench-0123456789abcdef.json").read_text())
        self.assertEqual(saved["rows"], [row])

    def test_rows_that_pass_are_written_as_they_are(self) -> None:
        # Labels are not free text: tests/test_harness_sweep_second.py holds the
        # cases of a label or a version that matches a rule.
        out = self.tmp / "rows.csv"
        fields = ["run_id", "policy", "cpu_buf", "server_version", "cold_ms"]
        rows = [dict(zip(fields, ["r1", "lru_fcfs", "2.0G", "0.35.0", 1.5])),
                dict(zip(fields, ["r2", "lru", "at127.0.0.1", "2.5.1-0+cu124", 2.5]))]
        with mock.patch.dict(os.environ, {"COPACK_RAW_DIR": str(self.tmp / "rawdir")}):
            vllm_bench.write_rows(out, fields, rows)
        with out.open(newline="", encoding="utf-8") as f:
            got = list(csv.DictReader(f))
        self.assertEqual([(r["policy"], r["cpu_buf"], r["server_version"]) for r in got],
                         [("lru_fcfs", "2.0G", "0.35.0"), ("lru", "at127.0.0.1", "2.5.1-0+cu124")])
        self.assertFalse((self.tmp / "rawdir").exists())  # no row needed the raw folder

    def test_rows_are_printed_if_the_raw_folder_fails_too(self) -> None:
        row = {"run_id": "vllm_bench-0123456789abcdef", "host_class": "/srv/bench", "cold_ms": 12.5}
        (self.tmp / "afile").write_text("x", encoding="utf-8")
        err = io.StringIO()
        with mock.patch.dict(os.environ, {"COPACK_RAW_DIR": str(self.tmp / "afile")}), redirect_stderr(err):
            with self.assertRaises(vllm_bench.HarnessError) as ctx:
                vllm_bench.write_rows(self.tmp / "rows.csv", list(row.keys()), [row])
        self.assertIn("column host_class matches", str(ctx.exception))
        self.assertIn("printed above", str(ctx.exception))
        self.assertEqual(json.loads(err.getvalue())["unwritten_rows"], [row])

    def test_a_probe_that_fails_does_not_lose_the_rows_of_the_probes_before_it(self) -> None:
        self.stub.max_model_len = 28672
        with self.assertRaises(urllib.error.HTTPError):  # the 40,000-token prompt is too long for the server
            self.run_mode("stage0b", ["--ctx-list", "4096", "8192", "40000"])
        _, rows = read_csv(self.tmp / "out.csv")
        self.assertEqual([int(r["ctx_tokens"]) for r in rows], [4096, 8192])


class FullScriptCase(unittest.TestCase):
    """Run the script files themselves, from the repository, as a dry run.

    Programs that a real run starts, stops or deletes with are stand-ins that
    come first on PATH and record each call. A dry run must call none of them
    and must leave every file of the repository as it is.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.tmp / "kv").mkdir()  # the mount of the KV files must be a folder
        self.kv = f"kv_root={self.tmp / 'kv'}"
        self.called = self.tmp / "called.txt"
        for name in STAND_INS:
            (self.bin / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.called}"\n', encoding="utf-8")
            (self.bin / name).chmod(0o755)
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith("COPACK_")},
                    "PATH": f"{self.bin}:{os.environ['PATH']}", "COPACK_PROVENANCE_FAKE": "1", "COPACK_DRY_RUN": "1",
                    **no_git_env()}
        # Stop here if a stand-in is not the program that the shell finds.
        for name in STAND_INS:
            found = subprocess.run(["bash", "-c", f"command -v {name}"], env=self.env, capture_output=True, text=True)
            self.assertEqual(found.stdout.strip(), str(self.bin / name))
            self.assertTrue(os.access(self.bin / name, os.X_OK))

    def repo_files(self) -> dict[str, float]:
        return {str(p): p.stat().st_mtime for p in REPO.rglob("*")
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts}

    def dry(self, script: Path, args: list[str] | None = None, env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess:
        before = self.repo_files()
        res = subprocess.run(["bash", str(script), *(args or [])], cwd=REPO, env={**self.env, **(env or {})},
                             capture_output=True, text=True, timeout=600)
        self.assertEqual(self.repo_files(), before, "the dry run changed a file of the repository")
        self.assertFalse(self.called.exists(), self.called.read_text() if self.called.exists() else "")
        return res


class DryRunTests(FullScriptCase):
    """Each script has a dry run that makes the checks and starts nothing."""

    def test_the_suite_dry_run_checks_its_15_harness_calls(self) -> None:
        res = self.dry(SCRIPTS[0])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((res.stdout.count("CHECK OK t4"), res.stdout.count("CHECK OK stage0b"),
                          res.stdout.count("CHECK OK salt")), (10, 3, 2))
        self.assertIn("DRY RUN COMPLETE", res.stdout)
        self.assertNotIn("Starting vLLM", res.stdout)

    def test_the_part2_dry_runs(self) -> None:
        for args, want in (([], ["CHECK OK t4"] * 3 + ["CHECK OK salt"] + ["CHECK OK stage0b"] * 2 + ["CHECK OK t4"] * 5),
                           (["sweep", self.kv, "--sweep-ratios", "0.5", "1.0", "--sweep-conc", "2", "4"],
                            ["CHECK OK sweep-plan", "CHECK OK sweep"]),
                           (["rvr", self.kv, "gpu_util=0.5"], ["CHECK OK sweep-plan", "CHECK OK sweep"])):
            res = self.dry(SCRIPTS[1], args)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual([ln for ln in res.stdout.splitlines() if ln.startswith("CHECK OK")], want)
            self.assertIn("DRY RUN COMPLETE", res.stdout)

    def test_a_dry_run_refuses_what_a_real_run_refuses_before_a_server_starts(self) -> None:
        cases = [
            (SCRIPTS[0], [], {"COPACK_PROVENANCE_FAKE": "0", "COPACK_HOST_CLASS": "/srv/bench"}, "column host_class matches"),
            (SCRIPTS[0], [], {"COPACK_EXPERIMENT_ID": "E07"}, "needs COPACK_LEAK_PATTERNS_FILE"),
            (SCRIPTS[0], [], {"COPACK_ENFORCE_EAGER": "true"}, "must be 0 or 1"),
            (SCRIPTS[0], [], {"COPACK_RAW_DIR": "results/raw"}, "COPACK_RAW_DIR must not be results/"),
            (SCRIPTS[0], [], {"COPACK_MODEL_ROOT": str(self.tmp)}, "holds no folder for model"),
            (SCRIPTS[1], ["rvr", self.kv], {"COPACK_PROVENANCE_FAKE": "0", "COPACK_GPU_CLASS": "~/gpu"},
             "column gpu_class matches"),
            # Two ratios with one buffer need the server's token count: accepted here.
            (SCRIPTS[1], ["sweep", self.kv, "--sweep-ratios", "1.0", "1.01"], {}, None),
        ]
        for script, args, env, text in cases:
            res = self.dry(script, args, env)
            if text is None:
                self.assertEqual(res.returncode, 0, res.stderr)
                continue
            self.assertEqual(res.returncode, 2, (args, env, res.stderr))
            self.assertIn(text, res.stderr)
            self.assertNotIn("DRY RUN COMPLETE", res.stdout)

    def test_option_values_that_are_missing_or_look_like_options_are_refused(self) -> None:
        cases = [
            (["sweep", "--sweep-ratios"], "expected at least one argument"),             # an empty list
            (["sweep", "--sweep-ratios", "--sweep-repeats", "5"], "expected at least one argument"),
            (["sweep", "--ctx-list", "--sweep-ratios", "1.0"], "expected at least one argument"),
            (["sweep", "--sweep-conc"], "expected at least one argument"),
            (["sweep", "--sweep-repeats"], "expected one argument"),                     # a missing value
            (["sweep", "--sweep-storage", "--ctx-list", "4096"], "expected one argument"),  # a value that starts with --
            (["sweep", "--kv-bytes-per-token", "--x"], "expected one argument"),
            (["sweep", "--sweep-ratios", "one"], "invalid float value"),
            (["sweep", "--no-such-option", "1"], "unrecognized arguments"),
            (["sweep", "kv_root="], "setting kv_root= needs a value"),
            (["sweep", "model="], "setting model= needs a value"),
            (["sweep", "gpu_util=--x"], "setting gpu_util= needs a value"),
            (["sweep", "model=--sweep-ratios"], "setting model= needs a value"),
            (["rvr", "--ctx-list"], "expected at least one argument"),
            (["sweep", "--ctx-list", "4096", "4096"], "given twice"),
        ]
        for args, text in cases:
            res = self.dry(SCRIPTS[1], args)
            self.assertEqual(res.returncode, 2, (args, res.stderr))
            self.assertIn(text, res.stderr)
            self.assertNotIn("DRY RUN COMPLETE", res.stdout)

    def test_the_suite_takes_no_arguments_and_the_switch_is_0_or_1(self) -> None:
        res = self.dry(SCRIPTS[0], ["--sweep-ratios"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("takes no arguments", res.stderr)
        for script in SCRIPTS:
            res = self.dry(script, [], {"COPACK_DRY_RUN": "yes"})
            self.assertEqual(res.returncode, 2)
            self.assertIn("COPACK_DRY_RUN must be 0 or 1", res.stderr)

    def test_the_exit_trap_is_set_after_the_checks_and_only_in_a_real_run(self) -> None:
        for script in SCRIPTS:
            lines = script.read_text(encoding="utf-8").splitlines()
            traps = [i for i, ln in enumerate(lines) if ln.strip().startswith("trap ")]
            self.assertEqual(len(traps), 1)
            checks = lines.index("PHASE=check")
            dry_exit = max(i for i, ln in enumerate(lines) if "DRY RUN COMPLETE" in ln)
            self.assertLess(checks, dry_exit)
            self.assertLess(dry_exit, traps[0])
            self.assertEqual(lines[traps[0] + 1], "PHASE=run")
            # Folders are made after the checks too.
            self.assertEqual([i for i, ln in enumerate(lines) if ln.startswith("mkdir ")], [traps[0] - 1])


class Ipv4Tests(RowCase):
    """In free text an IPv4 address other than 127.0.0.1 and 0.0.0.0 becomes <ip>."""

    def test_the_rule(self) -> None:
        for text, want in (("10.1.2.3", "<ip>"), ("host 192.168.1.7:8000 down", "host <ip>:8000 down"),
                           ("127.0.0.1", "127.0.0.1"), ("0.0.0.0:8000", "0.0.0.0:8000"),
                           ("a 10.0.0.1 and 127.0.0.1 and 172.16.0.9", "a <ip> and 127.0.0.1 and <ip>"),
                           ("255.255.255.255", "<ip>"), ("127.0.0.2", "<ip>"), ("(8.8.8.8)", "(<ip>)"),
                           ("version 0.35.0", "version 0.35.0"), ("1.2.3", "1.2.3"), ("999.1.1.1", "<ip>"),
                           ("10.1.2.3456", "10.1.2.3456"), ("", "")):
            self.assertEqual(vllm_bench.sanitize_text(text), want, text)

    def test_a_label_with_a_local_address_goes_into_the_row_as_it_is(self) -> None:
        rc, err = self.run_mode("t4", ["--policy-label", "lru-127.0.0.1-0.0.0.0"], out="t4.csv")
        self.assertEqual(rc, 0, err)
        self.assertEqual(read_csv(self.tmp / "t4.csv")[1][0]["policy"], "lru-127.0.0.1-0.0.0.0")

    def test_an_error_message_holds_no_address(self) -> None:
        with mock.patch.object(vllm_bench, "_run", side_effect=vllm_bench.HarnessError("no answer from 10.9.8.7:8000")):
            rc, err = self.run_mode("stage0b")
        self.assertEqual((rc, err), (2, "error: no answer from <ip>:8000\n"))


if __name__ == "__main__":
    unittest.main()
