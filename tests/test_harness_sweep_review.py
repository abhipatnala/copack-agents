"""The sweep harness: the leak rule, what the plan step and a cell refuse, and the two run scripts."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harness_sweep_stub  # noqa: E402
from harness_sweep_contract import read_csv  # noqa: E402
from harness_sweep_stub import run_harness  # noqa: E402
from test_harness_sweep_plan import BLOCK, BPT, SweepCase  # noqa: E402
from test_harness_sweep_provenance import RowCase  # noqa: E402

from benchmarks import vllm_bench  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = [REPO / "scripts" / "run_vllm_suite.sh", REPO / "scripts" / "run_vllm_part2.sh"]

# Six label paths, and the same kind of path inside other text.
LABEL_PATHS = ["/opt/dlami/nvme/run1", "/root/run1", "/var/lib/kv", "~/runs/a", "../up/one", "/workspace/u/run"]
TEXT_WITH_PATH = ["./here/run", "run in /opt/x", "dir=/opt/x", "at:/opt/x", 'say "/opt/x"', "say '~/x'",
                  "say `../x`", "tab\t/srv/x", "line\n/srv/x", "/"]
NO_PATH = ["2.0G", "2.0G_cliff", "Qwen/Qwen2.5-Coder-7B-Instruct", "a/b/c", "lru+fcfs", "0.75", "x~/y", "a../b"]


class RefusalCase(RowCase):
    def assert_refused(self, rc: int, err: str, text: str) -> None:
        self.assertEqual(rc, 2, err)
        self.assertIn(text, err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self.stub.completions(), [])

    def empty_patterns(self) -> str:
        pats = self.tmp / "no-extra-patterns.txt"
        pats.write_text("", encoding="utf-8")
        return str(pats)


class PathRuleTests(unittest.TestCase):
    """The leak rule itself."""

    def test_values_that_hold_a_path_are_refused(self) -> None:
        for value in ["/home/u/run1", *LABEL_PATHS, *TEXT_WITH_PATH]:
            with self.assertRaises(vllm_bench.HarnessError, msg=value):
                vllm_bench.check_no_leak({"note": value})

    def test_labels_and_hub_model_ids_pass(self) -> None:
        for value in NO_PATH:
            vllm_bench.check_no_leak({"note": value})

    def test_nested_values_of_a_plan_are_checked(self) -> None:
        plan = {"model": "m", "prompts": {"4096": {"prompt_chars": 1}}, "cells": [{"note": "ok"}, {"note": "/opt/x"}]}
        with self.assertRaises(vllm_bench.HarnessError) as ctx:
            vllm_bench.check_no_leak(plan, "plan value")
        self.assertIn("plan value cells.note matches the path rule", str(ctx.exception))
        plan["cells"][1]["note"] = "fine"
        vllm_bench.check_no_leak(plan, "plan value")


class PathRefusalTests(RefusalCase):
    """A path in a label, the model name, a host column or the server's version writes nothing."""

    def test_a_path_in_the_buffer_label_is_refused_before_any_request(self) -> None:
        for label in ["/home/u/run1", *LABEL_PATHS, "dir=/opt/x"]:
            rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--cpu-gb-label", label])
            self.assert_refused(rc, err, "column cpu_buf matches")
            self.assertFalse((self.tmp / "out.csv").exists(), label)

    def test_a_path_in_the_policy_label_is_refused(self) -> None:
        for mode in ("t4", "stage0b"):
            rc, err = self.run_mode(mode, ["--policy-label", "/opt/dlami/nvme/run1"])
            self.assert_refused(rc, err, "column policy matches")
            self.assertFalse((self.tmp / "out.csv").exists())

    def test_a_local_model_folder_is_refused_in_every_mode(self) -> None:
        plan_p = self.tmp / "plan.json"
        for mode, extra in (("stage0b", []), ("t4", []), ("salt", []),
                            ("sweep-plan", ["--plan-file", str(plan_p), "--kv-bytes-per-token", "196608"]),
                            ("sweep", ["--plan-file", str(plan_p), "--plan-cell", "0"])):
            argv = ["--model", "/data/models/qwen14", "--base-url", self.base_url, "--mode", mode,
                    "--out-csv", str(self.tmp / "out.csv"), *extra]
            rc, err = run_harness(argv, cwd=str(self.tmp))
            self.assert_refused(rc, err, "column model matches the path rule")
        self.assertFalse(plan_p.exists())
        self.assertFalse((self.tmp / "out.csv").exists())

    def test_a_hub_model_id_passes(self) -> None:
        argv = ["--model", "Qwen/Qwen2.5-Coder-7B-Instruct", "--base-url", self.base_url, "--mode", "stage0b",
                "--ctx-list", "4096", "--cpu-gb-label", "2.0G_cliff", "--out-csv", str(self.tmp / "out.csv")]
        rc, err = run_harness(argv, cwd=str(self.tmp))
        self.assertEqual(rc, 0, err)
        row = read_csv(self.tmp / "out.csv")[1][0]
        self.assertEqual((row["model"], row["cpu_buf"]), ("Qwen/Qwen2.5-Coder-7B-Instruct", "2.0G_cliff"))

    def test_a_server_version_that_is_a_path_is_refused(self) -> None:
        self.stub.version = "/srv/vllm/build"
        for mode in ("stage0b", "t4"):
            rc, err = self.run_mode(mode)
            self.assert_refused(rc, err, "column server_version matches the path rule")
            self.assertFalse((self.tmp / "out.csv").exists())

    def test_a_path_in_a_host_column_is_refused(self) -> None:
        orig = vllm_bench.platform.release
        vllm_bench.platform.release = lambda: "6.8.0-generic"
        self.addCleanup(setattr, vllm_bench.platform, "release", orig)
        for var, column in (("COPACK_HOST_CLASS", "host_class"), ("COPACK_INSTANCE_TYPE", "instance_type"),
                            ("COPACK_GPU_CLASS", "gpu_class"), ("PYTHONHASHSEED", "hash_seed")):
            rc, err = self.run_mode("stage0b", env={"COPACK_PROVENANCE_FAKE": "0", var: "/srv/bench"})
            self.assert_refused(rc, err, f"column {column} matches the path rule")

    def test_the_plan_file_is_checked_before_it_is_written(self) -> None:
        plan_p = self.tmp / "plan.json"
        bad = {"schema": vllm_bench.SWEEP_PLAN_SCHEMA, "model": "stub-model", "storage": "nvme",
               "cells": [{"cell": 0, "cpu_bytes": 1, "note": "/var/lib/kv"}]}
        with mock.patch.object(vllm_bench, "build_sweep_plan", return_value=bad):
            rc, err = self.run_mode("sweep-plan", ["--plan-file", str(plan_p)])
        self.assert_refused(rc, err, "plan value cells.note matches the path rule")
        self.assertFalse(plan_p.exists())


class DirtyDiffTests(unittest.TestCase):
    """The diff of a dirty tree is saved beside the rows, so its added lines are checked."""

    def clone(self, tmp: str, first: str) -> Path:
        repo = Path(tmp) / "clone"
        repo.mkdir()
        for args in (["init", "-q"], ["add", "f.txt"], ["commit", "-q", "-m", "one"]):
            if args[0] == "add":
                (repo / "f.txt").write_text(first, encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t",
                            "-c", "core.hooksPath=", *args], check=True, capture_output=True)
        return repo

    def columns(self, repo: Path, env: dict[str, str] | None = None) -> dict:
        cell = {"evict": "lru", "sched": "fcfs", "fleet_n": 1, "workload_id": "w-n1-s42"}
        with mock.patch.dict("os.environ", {"COPACK_PROVENANCE_FAKE": "1", **(env or {})}):
            return vllm_bench.provenance_columns(42, cell, model="m", server_version="v", repo_dir=repo)

    def test_an_added_line_with_a_path_or_a_host_name_stops_the_row(self) -> None:
        for added in ("KV_DIR=/opt/dlami/nvme/kv\n", "# note for a@b\n", "mount ~/kv\n"):
            with tempfile.TemporaryDirectory() as tmp:
                repo = self.clone(tmp, "one\n")
                (repo / "f.txt").write_text("one\n" + added, encoding="utf-8")
                with self.assertRaises(vllm_bench.HarnessError) as ctx:
                    self.columns(repo)
                self.assertIn("of the dirty tree's diff matches", str(ctx.exception))
                self.assertNotIn(added.strip(), str(ctx.exception))

    def test_an_added_line_that_matches_the_pattern_file_stops_the_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.clone(tmp, "one\n")
            pats = Path(tmp) / "patterns.txt"
            pats.write_text("zzqmarker[0-9]+\n", encoding="utf-8")
            (repo / "f.txt").write_text("one\nbox-zzqmarker17\n", encoding="utf-8")
            row = self.columns(repo)  # without the file the marker is in no pattern
            self.assertEqual(row["dirty"], 1)
            with self.assertRaises(vllm_bench.HarnessError) as ctx:
                self.columns(repo, {"COPACK_LEAK_PATTERNS_FILE": str(pats)})
            self.assertIn("run-time pattern 1", str(ctx.exception))

    def test_a_staged_line_with_a_path_stops_the_row_too(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.clone(tmp, "one\n")
            (repo / "f.txt").write_text("one\nKV_DIR=/opt/dlami/nvme/kv\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True, capture_output=True)
            with self.assertRaises(vllm_bench.HarnessError):
                self.columns(repo)

    def test_a_removed_line_with_a_path_does_not_stop_the_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.clone(tmp, "KV_DIR=/opt/old/kv\nkeep\n")
            (repo / "f.txt").write_text("KV_DIR=kv\nkeep\n", encoding="utf-8")
            row = self.columns(repo)
            self.assertEqual(row["dirty"], 1)
            self.assertEqual(len(row["patch_sha"]), 16)


class PatternFileSettingTests(RefusalCase):
    """When the file of extra patterns is needed, and when it is read."""

    def test_a_planned_experiment_stops_without_the_pattern_file(self) -> None:
        plan_p = self.tmp / "plan.json"
        for mode, extra in (("stage0b", ["--evict", "lru"]), ("t4", ["--evict", "lru"]), ("salt", []),
                            ("sweep-plan", ["--plan-file", str(plan_p)])):
            rc, err = self.run_mode(mode, extra, env={"COPACK_EXPERIMENT_ID": "E07"})
            self.assert_refused(rc, err, "needs COPACK_LEAK_PATTERNS_FILE")
        self.assertFalse(plan_p.exists())
        # The sweep step, and a variable that is set to nothing.
        rc, err = self.run_mode("sweep", ["--plan-file", str(plan_p), "--plan-cell", "0", "--evict", "lru"],
                                env={"COPACK_EXPERIMENT_ID": "E07", "COPACK_LEAK_PATTERNS_FILE": ""})
        self.assert_refused(rc, err, "needs COPACK_LEAK_PATTERNS_FILE")

    def test_an_empty_pattern_file_is_a_valid_answer(self) -> None:
        env = {"COPACK_EXPERIMENT_ID": "E07", "COPACK_LEAK_PATTERNS_FILE": self.empty_patterns()}
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--evict", "lru",
                                            "--nvme-mount", str(self.tmp)], env=env)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("warning", err)

    def test_a_dry_run_prints_one_warning_line_and_an_old_run_none(self) -> None:
        # The shared module warns once in a process. An earlier test of this process may have used it up.
        from copack_agents import leak_check
        with mock.patch.object(leak_check, "_warned_no_patterns_file", False):
            self.check_the_warning()

    def check_the_warning(self) -> None:
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(len([ln for ln in err.splitlines() if "COPACK_LEAK_PATTERNS_FILE" in ln]), 1)
        self.assertTrue(err.startswith("warning: COPACK_LEAK_PATTERNS_FILE is not set"))
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"],
                                env={"COPACK_LEAK_PATTERNS_FILE": self.empty_patterns()})
        self.assertEqual((rc, err), (0, ""))
        rc, err = self.run_mode("stage0b", ["--ctx-list", "4096", "--evict", "lru"],
                                env={"COPACK_EXPERIMENT_ID": "OLD"}, out="old.csv")
        self.assertEqual((rc, err), (0, ""))

    def test_a_pattern_file_that_is_not_utf8_is_a_clean_error(self) -> None:
        pats = self.tmp / "patterns.bin"
        pats.write_bytes(b"\xff\xfe\n")
        rc, err = self.run_mode("stage0b", env={"COPACK_LEAK_PATTERNS_FILE": str(pats)})
        self.assert_refused(rc, err, "cannot be read")

    def test_a_missing_pattern_file_stops_the_plan_and_the_salt_check(self) -> None:
        plan_p = self.tmp / "plan.json"
        env = {"COPACK_LEAK_PATTERNS_FILE": str(self.tmp / "none.txt")}
        for mode, extra in (("sweep-plan", ["--plan-file", str(plan_p), "--kv-bytes-per-token", "196608"]),
                            ("salt", [])):
            rc, err = self.run_mode(mode, extra, env=env)
            self.assert_refused(rc, err, "cannot be read")
        self.assertFalse(plan_p.exists())


class EagerValueTests(RefusalCase):
    """COPACK_ENFORCE_EAGER is 0 or 1, and empty is the default 1."""

    def test_a_value_other_than_0_or_1_is_refused(self) -> None:
        for value in ("2", "true", "yes", "01", " 1"):
            rc, err = self.run_mode("stage0b", env={"COPACK_ENFORCE_EAGER": value})
            self.assert_refused(rc, err, "COPACK_ENFORCE_EAGER must be 0 or 1")
            self.assertFalse((self.tmp / "out.csv").exists())

    def test_empty_is_the_default_1(self) -> None:
        for n, (value, want) in enumerate((("", 1), ("1", 1), ("0", 0))):
            rc, err = self.run_mode("stage0b", ["--ctx-list", "4096"], env={"COPACK_ENFORCE_EAGER": value},
                                    out=f"eager-{n}.csv")
            self.assertEqual(rc, 0, err)
            self.assertEqual(read_csv(self.tmp / f"eager-{n}.csv")[1][0]["enforce_eager"], want)


class SmallRefusalTests(RefusalCase):
    """Two small refusals: a value with a trailing new line, and a new file directly in results/."""

    def test_an_id_or_token_with_a_trailing_newline_is_refused(self) -> None:
        rc, err = self.run_mode("stage0b", ["--evict", "lru"], env={"COPACK_EXPERIMENT_ID": "E07\n"}, out=None)
        self.assert_refused(rc, err, "COPACK_EXPERIMENT_ID must be")
        self.assertEqual(list(self.tmp.glob("results/runs/*")), [])
        rc, err = self.run_mode("stage0b", ["--evict", "lru\n"])
        self.assert_refused(rc, err, "evict must be a token")
        rc, err = self.run_mode("sweep-plan", ["--plan-file", str(self.tmp / "plan.json"),
                                               "--kv-bytes-per-token", "196608", "--sweep-storage", "nvme\n"])
        self.assert_refused(rc, err, "storage label a lower-case token")

    def test_a_new_file_directly_in_results_is_refused(self) -> None:
        for out in ("results/new_direct.csv", "results/../results/new_direct.csv"):
            argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "stage0b", "--out-csv", out]
            rc, err = run_harness(argv, cwd=str(self.tmp))
            self.assert_refused(rc, err, "directly in results/")
        self.assertFalse((self.tmp / "results").exists())
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "stage0b", "--ctx-list", "4096",
                "--out-csv", "results/runs/DRY/mine.csv"]
        rc, err = run_harness(argv, cwd=str(self.tmp))
        self.assertEqual(rc, 0, err)
        self.assertTrue((self.tmp / "results" / "runs" / "DRY" / "mine.csv").exists())


class SweepInputCase(SweepCase):
    def plan_refused(self, extra: list[str], text: str, env: dict[str, str] | None = None,
                     no_request: bool = True) -> None:
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "sweep-plan",
                "--plan-file", str(self.plan_p), "--kv-bytes-per-token", str(BPT), *extra]
        rc, err = run_harness(argv, env, cwd=str(self.tmp))
        self.assertEqual(rc, 2, err)
        self.assertIn(text, err)
        self.assertFalse(self.plan_p.exists())
        if no_request:
            self.assertEqual(self.stub.completions(), [])

    def sweep(self, cell: int, extra: list[str] | None = None, env: dict[str, str] | None = None,
              with_bytes: bool = True) -> tuple[int, str]:
        plan = json.loads(self.plan_p.read_text(encoding="utf-8"))
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "sweep",
                "--plan-file", str(self.plan_p), "--plan-cell", str(cell), "--out-csv", str(self.out_p)]
        if with_bytes:
            argv += ["--cpu-kv-bytes", str(plan["cells"][cell]["cpu_bytes"])]
        return run_harness(argv + (extra or []), env, cwd=str(self.tmp))

    def planned(self) -> dict[str, str]:
        pats = self.tmp / "no-extra-patterns.txt"
        pats.write_text("", encoding="utf-8")
        return {"COPACK_EXPERIMENT_ID": "E07", "COPACK_LEAK_PATTERNS_FILE": str(pats)}


class SweepPlanInputTests(SweepInputCase):
    """What the plan step refuses."""

    def test_a_context_size_or_concurrency_given_twice_is_refused(self) -> None:
        self.plan_refused(["--ctx-list", "4096", "--sweep-conc", "2", "2"], "given twice")
        self.plan_refused(["--ctx-list", "8192", "8192", "--sweep-ratio-base", "largest"], "given twice")
        self.plan_refused(["--ctx-list", "8192", "4096", "8192"], "given twice")

    def test_groups_of_one_cell_send_different_prompts(self) -> None:
        self.make_plan(["--ctx-list", "4096", "8192", "--sweep-ratios", "2.0", "--sweep-ratio-base", "largest",
                        "--sweep-conc", "1", "2", "--sweep-repeats", "1", "--sweep-flush-count", "0"])
        self.stub.clear()
        rc, err = self.sweep(0)
        self.assertEqual(rc, 0, err)
        cold = [p["prompt"] for p in self.stub.completions() if p.get("stream_options")]
        self.assertEqual(len(cold), 6)       # (1 + 2) prompts for each of 2 context sizes
        self.assertEqual(len(set(cold)), 6)  # and no prompt is sent as a cold prefill twice

    def test_a_plan_file_that_holds_a_value_twice_is_refused(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0", "--sweep-conc", "2"])
        for key, cells in (("conc", None), (None, [4096, 4096])):
            bad = json.loads(json.dumps(plan))
            if key:
                bad[key] = [2, 2]
            else:
                bad["cells"][0]["ctx_list"] = cells
            self.plan_p.write_text(json.dumps(bad), encoding="utf-8")
            self.stub.clear()
            rc, err = self.sweep(0)
            self.assertEqual(rc, 2, err)
            self.assertIn("twice", err)
            self.assertEqual(self.stub.completions(), [])
            self.assertFalse(self.out_p.exists())

    def test_a_planned_experiment_needs_3_repeats(self) -> None:
        env = self.planned()
        for repeats in ("1", "2"):
            self.plan_refused(["--ctx-list", "4096", "--sweep-repeats", repeats], "needs 3 or more repeats", env)
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0", "--sweep-repeats", "1"])  # DRY
        self.assertEqual(plan["repeats"], 1)
        self.stub.clear()
        # A DRY plan with 1 repeat, run as E07.
        rc, err = self.sweep(0, ["--evict", "lru", "--nvme-mount", str(self.tmp)], env)
        self.assertEqual(rc, 2, err)
        self.assertIn("needs 3 or more repeats", err)
        self.assertEqual(self.stub.completions(), [])
        self.plan_p.unlink()
        argv = ["--model", "stub-model", "--base-url", self.base_url, "--mode", "sweep-plan", "--plan-file",
                str(self.plan_p), "--kv-bytes-per-token", str(BPT), "--ctx-list", "4096", "--sweep-repeats", "3"]
        rc, err = run_harness(argv, env, cwd=str(self.tmp))
        self.assertEqual(rc, 0, err)

    def test_two_ratios_with_the_same_buffer_are_refused(self) -> None:
        for ratios in (["0.04", "0.09"], ["1.0", "1.01"], ["1.5", "1.0", "1.51"]):
            self.plan_refused(["--ctx-list", "4096", "--sweep-ratios", *ratios], "both give a buffer of",
                              no_request=False)
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0", "1.0", "1.1"])
        self.assertEqual(len(plan["cells"]), 3)  # the same ratio twice is one label, and stays allowed

    def test_a_ratio_above_the_cap_is_refused_before_any_request(self) -> None:
        for ratio in ("1e9", "16.5"):
            self.plan_refused(["--ctx-list", "4096", "--sweep-ratios", "1.0", ratio], "at most 16")
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "16"])
        self.assertLessEqual(abs(plan["cells"][0]["cpu_bytes"] - 16 * plan["cells"][0]["base_tokens"] * BPT), BLOCK)


class SweepProbeInputTests(SweepInputCase):
    """What a sweep cell refuses."""

    def setUp(self) -> None:
        super().setUp()
        self.plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0", "--sweep-conc", "1", "2"])
        self.stub.clear()

    def test_a_probe_that_counts_other_tokens_than_the_plan_stops_the_cell(self) -> None:
        self.stub.chars_per_token = 6.4  # the server now counts half the tokens of the plan
        rc, err = self.sweep(0)
        self.assertEqual(rc, 2, err)
        self.assertIn("but the plan measured", err)
        self.assertEqual(len(self.stub.completions()), 1)  # the first cold prefill, and no more
        self.assertFalse(self.out_p.exists())

    def test_the_limit_is_half_a_block(self) -> None:
        plan_tokens = self.plan["prompts"]["4096"]["prompt_tokens"]
        chars = plan_tokens * 3.2
        self.stub.chars_per_token = chars / (plan_tokens - 120)  # 120 tokens fewer: inside half a block
        rc, err = self.sweep(0)
        self.assertEqual(rc, 0, err)
        _, rows = read_csv(self.out_p)
        self.assertTrue(all(abs(int(r["prompt_tokens"]) - plan_tokens) <= 128 for r in rows))
        self.assertTrue(any(int(r["prompt_tokens"]) != plan_tokens for r in rows))
        self.stub.chars_per_token = chars / (plan_tokens + 140)  # 140 tokens more: outside
        rc, err = self.sweep(0)
        self.assertEqual(rc, 2, err)
        self.assertIn("but the plan measured", err)

    def test_a_sweep_without_the_servers_buffer_is_refused(self) -> None:
        rc, err = self.sweep(0, with_bytes=False)
        self.assertEqual(rc, 2, err)
        self.assertIn("needs --cpu-kv-bytes", err)
        self.assertEqual(self.stub.completions(), [])
        self.assertFalse(self.out_p.exists())


class ScriptCase(unittest.TestCase):
    """Run parts of the two run scripts with stand-ins for vllm, curl, pkill, sleep and rm."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_top(self, script: Path, env: dict[str, str], args: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
        """The script's own lines up to the first use of the benchmark host, then a child process."""
        text = script.read_text(encoding="utf-8")
        prog = (text[text.index("set -euo pipefail"):text.index("VENV_ACTIVATE=/mnt/nvme/venv/bin/activate")]
                + "\necho REACHED\nbash -c 'echo \"child=[${COPACK_LEAK_PATTERNS_FILE:-}]\"'\n")
        return subprocess.run(["bash", "-c", prog, script.name, *args], cwd=self.tmp,
                              env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True)

    def start_server(self, script: Path, env: dict[str, str]) -> tuple[subprocess.CompletedProcess, list[str] | None]:
        """The script's own start_vllm for the model some/model; returns the server's arguments."""
        text = script.read_text(encoding="utf-8")
        switch = text[text.index("export COPACK_ENFORCE_EAGER="):text.index("# New rows go under")]
        funcs = (text[text.index("raw_dir_ok() {"):text.index("raw_dir_ok || exit 2")]
                 + text[text.index("cleanup_vllm() {"):text.index("# Every harness call goes through here")])
        work = Path(tempfile.mkdtemp(dir=self.tmp))
        (work / "rawlogs").mkdir()
        self.last_work = work
        prog = "\n".join([
            "set -euo pipefail",
            'vllm() { printf "%s\\n" "$@" > argv.txt; echo server-says-hello; }',
            "curl() { return 0; }", "pkill() { return 0; }", "sleep() { return 0; }", "rm() { return 0; }",
            'for f in vllm curl pkill sleep rm; do [[ "$(type -t "$f")" == function ]] || exit 99; done',
            "KV_DIR=kv", "PHASE_MAP=phases.json", "RAW_DIR=rawlogs",
            switch, funcs,
            "start_vllm some/model 1024 lru high_queue fcfs 0.5 stats.json '--dtype half'",
            "wait",
            'echo "wait=$HEALTH_WAIT_S"',
        ])
        res = subprocess.run(["bash", "-c", prog], cwd=work, env={"PATH": "/usr/bin:/bin", **env},
                             capture_output=True, text=True)
        argv_p = work / "argv.txt"
        return res, argv_p.read_text(encoding="utf-8").split("\n") if argv_p.exists() else None


class ScriptLocalWeightsTests(ScriptCase):
    """Weights in a local folder go to the server, and the model id stays the name."""

    def test_the_server_loads_the_local_folder_and_answers_to_the_model_id(self) -> None:
        root = self.tmp / "weights"
        (root / "some" / "model").mkdir(parents=True)
        for script in SCRIPTS:
            res, argv = self.start_server(script, {"COPACK_MODEL_ROOT": str(root)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(argv[:2], ["serve", str(root / "some" / "model")])
            at = argv.index("--served-model-name")
            self.assertEqual(argv[at + 1], "some/model")
            self.assertIn("--enforce-eager", argv)
            self.assertNotIn(str(root), res.stdout)  # the start line names the model id only
            self.assertIn("model=some/model", res.stdout)

    def test_without_the_variable_the_server_gets_the_model_id_as_before(self) -> None:
        for script in SCRIPTS:
            res, argv = self.start_server(script, {})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(argv[:2], ["serve", "some/model"])
            self.assertNotIn("--served-model-name", argv)

    def test_a_root_without_a_folder_for_the_model_stops_before_the_server_start(self) -> None:
        (self.tmp / "weights").mkdir()
        for script in SCRIPTS:
            res, argv = self.start_server(script, {"COPACK_MODEL_ROOT": str(self.tmp / "weights")})
            self.assertEqual(res.returncode, 2)
            self.assertIn("holds no folder for model some/model", res.stderr)
            self.assertIsNone(argv)

    def test_part2_refuses_a_folder_as_the_model_setting(self) -> None:
        for value in ("/data/models/qwen14", "~/models/q", "./q", "../q"):
            res = self.run_top(SCRIPTS[1], {}, ("sweep", f"model={value}"))
            self.assertEqual(res.returncode, 2, value)
            self.assertIn("model= takes a model id or a label", res.stderr)
            self.assertNotIn("REACHED", res.stdout)
        res = self.run_top(SCRIPTS[1], {}, ("sweep", "model=Org/Name", "kv_root=/kv/disk"))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("REACHED", res.stdout)


class ScriptSwitchTests(ScriptCase):
    """The same refusals in the two run scripts."""

    def test_an_eager_value_other_than_0_or_1_stops_the_script(self) -> None:
        for script in SCRIPTS:
            for value in ("2", "true", "yes"):
                res, argv = self.start_server(script, {"COPACK_ENFORCE_EAGER": value})
                self.assertEqual(res.returncode, 2, (script.name, value))
                self.assertIn("COPACK_ENFORCE_EAGER must be 0 or 1", res.stderr)
                self.assertIsNone(argv)
            res, argv = self.start_server(script, {"COPACK_ENFORCE_EAGER": ""})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--enforce-eager", argv)
            self.assertIn("wait=240", res.stdout)

    def test_a_planned_experiment_needs_the_pattern_file_and_the_child_gets_it(self) -> None:
        pats = self.tmp / "patterns.txt"
        pats.write_text("", encoding="utf-8")
        for script in SCRIPTS:
            self.assertIn("COPACK_LEAK_PATTERNS_FILE", script.read_text(encoding="utf-8").split("set -euo")[0])
            res = self.run_top(script, {"COPACK_EXPERIMENT_ID": "E07"})
            self.assertEqual(res.returncode, 2, script.name)
            self.assertIn("needs COPACK_LEAK_PATTERNS_FILE", res.stderr)
            self.assertNotIn("REACHED", res.stdout)
            res = self.run_top(script, {"COPACK_EXPERIMENT_ID": "E07", "COPACK_LEAK_PATTERNS_FILE": str(pats)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"child=[{pats}]", res.stdout)
            res = self.run_top(script, {"COPACK_LEAK_PATTERNS_FILE": str(self.tmp / "none.txt")})
            self.assertEqual(res.returncode, 2)
            self.assertIn("cannot be read", res.stderr)
            for exp in ("DRY", "OLD"):
                res = self.run_top(script, {"COPACK_EXPERIMENT_ID": exp})
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("child=[]", res.stdout)

    def test_the_stats_files_do_not_go_directly_into_results(self) -> None:
        # The server writes the stats files and nothing checks them, so
        # they are raw logs and go under the raw folder.
        for script in SCRIPTS:
            text = script.read_text(encoding="utf-8")
            self.assertNotIn("results/stats_", text)
            self.assertNotIn('"$OUT_DIR/stats_', text)
            self.assertGreater(text.count('"$RAW_DIR/stats_'), 5)


class HelpTests(unittest.TestCase):
    """What the help text says."""

    def test_the_help_says_what_the_two_ratio_columns_mean_with_largest(self) -> None:
        with self.assertRaises(SystemExit):
            run_harness(["--help"])
        text = " ".join(harness_sweep_stub.last_stdout.split())
        self.assertIn("buf_ratio is the ratio of the largest prompt", text)
        self.assertIn("buf_ratio_actual is the ratio of the row's own prompt", text)


if __name__ == "__main__":
    unittest.main()
