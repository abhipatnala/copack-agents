"""Results rows of benchmarks/vllm_bench.py: common columns, leak check, eager switch."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness_sweep_contract import COMMON_NAMES, check_common, read_csv  # noqa: E402
from harness_sweep_stub import StubVLLM, run_harness  # noqa: E402

from benchmarks import vllm_bench  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = [REPO / "scripts" / "run_vllm_suite.sh", REPO / "scripts" / "run_vllm_part2.sh"]
STAGE0B_OLD = ["cpu_buf", "ctx_tokens", "cold_ms", "gpu_hit_ms", "reload_ms", "speedup_vs_cold", "nvme_read_mb"]
T4_OLD = ["policy", "priority", "makespan_s", "ttft_p50_ms", "ttft_p95_ms", "short_p95_ms",
          "heavy_p95_ms", "heavy_max_ms", "nvme_read_gb", "nvme_write_gb"]


class RowCase(unittest.TestCase):
    def setUp(self) -> None:
        self.stub = StubVLLM()
        self.base_url = self.stub.start()
        self.addCleanup(self.stub.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_mode(self, mode: str, extra: list[str] | None = None, env: dict[str, str] | None = None,
                 out: str | None = "out.csv") -> tuple[int, str]:
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", mode,
                "--phase-map", str(self.tmp / "phases.json")]
        if out is not None:
            argv += ["--out-csv", str(self.tmp / out)]
        return run_harness(argv + (extra or []), env, cwd=str(self.tmp))


class Stage0bRowTests(RowCase):
    def test_rows_carry_the_common_columns_first(self) -> None:
        rc, _ = self.run_mode("stage0b", ["--ctx-list", "4096", "8192", "--evict", "lru",
                                          "--cpu-kv-bytes", str(3 * 1024**3)])
        self.assertEqual(rc, 0)
        header, rows = read_csv(self.tmp / "out.csv")
        self.assertEqual(header, COMMON_NAMES + STAGE0B_OLD + ["end_cause"])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(check_common(row), [])
            self.assertEqual((row["harness"], row["server"], row["server_version"]),
                             ("vllm_bench", "vllm", "0.0.0-stub"))
            self.assertEqual((row["evict"], row["offload"], row["sched"]), ("lru", 1, "fcfs"))
            self.assertEqual((row["seed"], row["experiment_id"], row["enforce_eager"]), (42, "DRY", 1))
            self.assertEqual((row["kernel"], row["host_class"], row["instance_type"]),
                             ("0.0.0-test", "test", "test.none"))
            self.assertEqual(row["cell_extra"], "cpu_kv_gb=3.0")
            self.assertEqual(row["workload_id"], "stage0b-n1-s42")
        self.assertNotEqual(rows[0]["run_id"], rows[1]["run_id"])

    def test_default_arguments_give_a_dry_row_without_offload(self) -> None:
        rc, _ = self.run_mode("stage0b", ["--ctx-list", "4096"], out=None)
        self.assertEqual(rc, 0)
        _, rows = read_csv(self.tmp / "results" / "runs" / "DRY" / "vllm_stage0b.csv")
        self.assertEqual(check_common(rows[0]), [])
        self.assertEqual((rows[0]["evict"], rows[0]["offload"], rows[0]["cell_extra"]), ("none", 0, ""))

    def test_switches_from_the_environment(self) -> None:
        pats = self.tmp / "no-extra-patterns.txt"
        pats.write_text("", encoding="utf-8")  # a planned experiment must name the file; empty is valid
        env = {"COPACK_ENFORCE_EAGER": "0", "PYTHONHASHSEED": "0", "COPACK_EXPERIMENT_ID": "E07",
               "COPACK_LEAK_PATTERNS_FILE": str(pats),
               "COPACK_ACCESS_LOG": str(self.tmp / "blocks.jsonl"), "COPACK_PROVENANCE_FAKE": "0",
               "COPACK_HOST_CLASS": "aws-vm", "COPACK_INSTANCE_TYPE": "g6.4xlarge", "COPACK_GPU_CLASS": "L4-24GB"}
        # The real kernel string of the test host must not decide this test.
        orig = vllm_bench.platform.release
        vllm_bench.platform.release = lambda: "6.8.0-generic"
        self.addCleanup(setattr, vllm_bench.platform, "release", orig)
        # A planned experiment needs the mount of the KV files to be there.
        rc, _ = self.run_mode("stage0b", ["--ctx-list", "4096", "--evict", "arc", "--seed", "7",
                                          "--nvme-mount", str(self.tmp)], env, out=None)
        self.assertEqual(rc, 0)
        _, rows = read_csv(self.tmp / "results" / "runs" / "E07" / "vllm_stage0b.csv")
        row = rows[0]
        self.assertEqual(check_common(row), [])
        self.assertEqual((row["enforce_eager"], row["hash_seed"], row["experiment_id"], row["seed"]),
                         (0, "0", "E07", 7))
        self.assertEqual((row["host_class"], row["instance_type"], row["gpu_class"], row["kernel"]),
                         ("aws-vm", "g6.4xlarge", "L4-24GB", "6.8.0-generic"))
        self.assertEqual(row["cell_extra"], "access_log=blocks.jsonl")

    def test_server_without_version_call_is_unknown(self) -> None:
        self.stub.version = None
        rc, _ = self.run_mode("stage0b", ["--ctx-list", "4096"])
        self.assertEqual(rc, 0)
        self.assertEqual(read_csv(self.tmp / "out.csv")[1][0]["server_version"], "unknown")


class RefusalTests(RowCase):
    """Each refusal comes before the first completion request and writes nothing."""

    def assert_refused(self, rc: int, err: str, text: str) -> None:
        self.assertEqual(rc, 2)
        self.assertIn(text, err)
        self.assertEqual(self.stub.completions(), [])

    def test_planned_experiment_needs_evict(self) -> None:
        pats = self.tmp / "no-extra-patterns.txt"
        pats.write_text("", encoding="utf-8")
        rc, err = self.run_mode("stage0b", env={"COPACK_EXPERIMENT_ID": "E07",
                                                "COPACK_LEAK_PATTERNS_FILE": str(pats)})
        self.assert_refused(rc, err, "needs --evict")

    def test_bad_experiment_id(self) -> None:
        rc, err = self.run_mode("stage0b", env={"COPACK_EXPERIMENT_ID": "../x"})
        self.assert_refused(rc, err, "COPACK_EXPERIMENT_ID")

    def test_file_with_another_header_is_not_appended_to(self) -> None:
        old = "model,cpu_buf,ctx_tokens\nm,2.0G,4096\n"
        (self.tmp / "out.csv").write_text(old, encoding="utf-8")
        rc, err = self.run_mode("stage0b")
        self.assert_refused(rc, err, "different header")
        self.assertEqual((self.tmp / "out.csv").read_text(encoding="utf-8"), old)

    def test_tracked_pattern_refuses_a_path_in_a_common_column(self) -> None:
        rc, err = self.run_mode("stage0b", env={"COPACK_ACCESS_LOG": str(self.tmp / "a@b.jsonl")})
        self.assert_refused(rc, err, "column cell_extra matches the leak pattern @")
        self.assertFalse((self.tmp / "out.csv").exists())

    def test_extra_pattern_file_refuses_a_made_up_marker(self) -> None:
        pats = self.tmp / "patterns.txt"
        pats.write_text("# site markers\n\nzzqmarker[0-9]+\n", encoding="utf-8")
        env = {"COPACK_LEAK_PATTERNS_FILE": str(pats), "COPACK_PROVENANCE_FAKE": "0",
               "COPACK_INSTANCE_TYPE": "box-zzqmarker17"}
        orig = vllm_bench.platform.release
        vllm_bench.platform.release = lambda: "6.8.0-generic"
        self.addCleanup(setattr, vllm_bench.platform, "release", orig)
        rc, err = self.run_mode("stage0b", env=env)
        self.assert_refused(rc, err, "column instance_type matches the leak pattern run-time pattern")
        self.assertNotIn("zzqmarker", err)
        # The same run without the file is accepted: the marker is in no tracked pattern.
        del env["COPACK_LEAK_PATTERNS_FILE"]
        rc, _ = self.run_mode("stage0b", ["--ctx-list", "4096"], env=env)
        self.assertEqual(rc, 0)

    def test_named_pattern_file_that_is_missing_stops_the_run(self) -> None:
        rc, err = self.run_mode("stage0b", env={"COPACK_LEAK_PATTERNS_FILE": str(self.tmp / "none.txt")})
        self.assert_refused(rc, err, "cannot be read")

    def test_pattern_file_line_that_is_no_regular_expression_stops_the_run(self) -> None:
        pats = self.tmp / "patterns.txt"
        pats.write_text("ok\n(unclosed\n", encoding="utf-8")
        rc, err = self.run_mode("stage0b", env={"COPACK_LEAK_PATTERNS_FILE": str(pats)})
        self.assert_refused(rc, err, "is not a regular expression")


    def test_a_label_for_a_metric_column_is_checked_too(self) -> None:
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--cpu-gb-label", "/mnt/disk"])
        self.assert_refused(rc, err, "column cpu_buf matches")
        self.assertFalse((self.tmp / "out.csv").exists())


class AppendCheckTests(unittest.TestCase):
    def test_append_checks_every_column_and_writes_nothing_on_a_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rows.csv"
            rows = [{"a": "fine", "note": "ok"}, {"a": "fine", "note": "see /home/x"}]
            with self.assertRaises(vllm_bench.HarnessError):
                vllm_bench.append_rows(out, ["a", "note"], rows)
            self.assertFalse(out.exists())


class T4RowTests(RowCase):
    def test_t4_row(self) -> None:
        rc, _ = self.run_mode("t4", ["--evict", "auto_belady", "--priority", "--policy-label", "auto"])
        self.assertEqual(rc, 0)
        header, rows = read_csv(self.tmp / "out.csv")
        self.assertEqual(header, COMMON_NAMES + T4_OLD + ["end_cause"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(check_common(rows[0]), [])
        self.assertEqual((rows[0]["sched"], rows[0]["fleet_n"], rows[0]["workload_id"]),
                         ("vft", 16, "T4_real_prompts_n16-n16-s42"))
        self.assertEqual((rows[0]["policy"], rows[0]["priority"]), ("auto", "True"))

    def test_second_run_appends_to_the_same_file(self) -> None:
        for _ in range(2):
            rc, _ = self.run_mode("t4")
            self.assertEqual(rc, 0)
        _, rows = read_csv(self.tmp / "out.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["sched"], "fcfs")


class DirtyTreeTests(unittest.TestCase):
    def test_dirty_clone_saves_its_diff_beside_the_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "clone"
            repo.mkdir()

            def git(*args: str) -> None:
                subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t",
                                "-c", "core.hooksPath=", *args], check=True, capture_output=True)

            git("init", "-q")
            (repo / "f.txt").write_text("one\n", encoding="utf-8")
            git("add", "f.txt")
            git("commit", "-q", "-m", "one")
            cell = {"evict": "lru", "sched": "fcfs", "fleet_n": 1, "workload_id": "w-n1-s42"}
            env = {"COPACK_PROVENANCE_FAKE": "1"}
            with mock.patch.dict("os.environ", env):
                clean = vllm_bench.provenance_columns(42, cell, model="m", server_version="v", repo_dir=repo)
                (repo / "f.txt").write_text("two\n", encoding="utf-8")
                dirty = vllm_bench.provenance_columns(42, cell, model="m", server_version="v", repo_dir=repo)
                out = Path(tmp) / "runs" / "rows.csv"
                vllm_bench.append_rows(out, list(clean.keys()), [clean, dirty])
            self.assertEqual((clean["dirty"], clean["patch_sha"]), (0, ""))
            self.assertEqual(dirty["dirty"], 1)
            self.assertEqual(check_common(dirty), [])
            patch = out.parent / f"patch-{dirty['patch_sha']}.diff"
            self.assertIn("+two", patch.read_text(encoding="utf-8"))
            self.assertEqual(len(list(out.parent.glob("patch-*.diff"))), 1)

    def test_outside_a_git_clone_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(vllm_bench.HarnessError):
            vllm_bench.provenance_columns(42, {}, model="m", server_version="v", repo_dir=Path(tmp))


class EagerScriptTests(unittest.TestCase):
    """Run each script's own start_vllm with stand-ins for vllm, curl, pkill, sleep and rm."""

    def server_args(self, script: Path, eager: str | None) -> tuple[list[str], str]:
        text = script.read_text(encoding="utf-8")
        switch = text[text.index("export COPACK_ENFORCE_EAGER="):text.index("# New rows go under")]
        funcs = (text[text.index("raw_dir_ok() {"):text.index("raw_dir_ok || exit 2")]
                 + text[text.index("cleanup_vllm() {"):text.index("# Every harness call goes through here")])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "rawlogs").mkdir()
            prog = "\n".join([
                "set -euo pipefail",
                'vllm() { printf "%s\\n" "$@" > argv.txt; }',
                "curl() { return 0; }", "pkill() { return 0; }", "sleep() { return 0; }", "rm() { return 0; }",
                'for f in vllm curl pkill sleep rm; do [[ "$(type -t "$f")" == function ]] || exit 99; done',
                "KV_DIR=kv", "PHASE_MAP=phases.json", "RAW_DIR=rawlogs",
                switch, funcs,
                "start_vllm some/model 1024 lru high_queue fcfs 0.5 stats.json '--dtype half'",
                "wait",
                'echo "wait=$HEALTH_WAIT_S"',
            ])
            env = {"PATH": "/usr/bin:/bin"}
            if eager is not None:
                env["COPACK_ENFORCE_EAGER"] = eager
            res = subprocess.run(["bash", "-c", prog], cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            return (Path(tmp) / "argv.txt").read_text(encoding="utf-8").split("\n"), res.stdout

    def test_default_and_1_pass_the_flag_and_0_leaves_it_out(self) -> None:
        for script in SCRIPTS:
            for eager, want_flag, want_wait in ((None, True, "wait=240"), ("1", True, "wait=240"),
                                                ("0", False, "wait=600")):
                argv, out = self.server_args(script, eager)
                self.assertEqual("--enforce-eager" in argv, want_flag, (script.name, eager))
                self.assertIn(want_wait, out)
                # The arguments around the flag are those of the older script.
                self.assertEqual(argv[:2], ["serve", "some/model"])
                self.assertEqual(argv[argv.index("--dtype"):argv.index("--dtype") + 2], ["--dtype", "half"])
                self.assertNotIn("", argv[:-1])

    def test_scripts_pass_policy_and_buffer_and_write_under_runs(self) -> None:
        for script in SCRIPTS:
            text = script.read_text(encoding="utf-8")
            self.assertIn('--evict "$CUR_EVICT" --cpu-kv-bytes "$CUR_CPU_BYTES"', text)
            self.assertIn('OUT_DIR="results/runs/$COPACK_EXPERIMENT_ID"', text)
            self.assertNotIn("--out-csv results/", text)
            self.assertNotIn("    --enforce-eager", text)


if __name__ == "__main__":
    unittest.main()
