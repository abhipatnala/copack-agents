"""What the fleet harness and its run script refuse, and what they never lose.

One class for each group of rules: a dry run that changes nothing, the rules
for a file under results/, slips of an operator, a bad fleet file, base files
as fixtures, free text, and inputs that must not break a run. The script runs
on stand-in commands; the harness runs on the stand-ins of harness_fleet_stubs.py.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import harness_fleet_stubs as stubs
from benchmarks import messy_real_world_stress as messy
from copack_agents.config import VLLMConfig
from harness_fleet_stubs import (
    BASE_COMMIT,
    FakeCoordinator,
    harness_signature,
    load_messy_at,
    parse_dry,
    read_csv_rows,
    run_main,
    run_script_on_stubs,
    script_text_at,
)

FLEET_PATH = Path(__file__).resolve().parent / "data" / "fleet-example.json"
FLEET = json.loads(FLEET_PATH.read_text(encoding="utf-8"))
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
# A change that adds one line with a path, as an edit on a benchmark host often does.
DIFF_HEAD = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,3 @@\n"
PATH_DIFF = DIFF_HEAD + ' import os\n+ROOT = "/opt/models/q"\n x = 1\n'
# Context and removed lines with paths, and a hunk mark: none of them is an added line.
CLEAN_DIFF = DIFF_HEAD + ' ROOT = "/opt/old"\n-OLD = "/opt/older"\n+value = 2\n'


def script(*args: str, files: dict[str, str] | None = None, **env: str) -> dict:
    """Run the script on stand-ins. `{tmp}` in an argument or a value is the temporary folder."""
    with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
        for name, text in (files or {}).items():
            (Path(d) / name).write_text(text, encoding="utf-8")
        return run_script_on_stubs(
            script_text_at(), Path(d),
            args=tuple(a.replace("{tmp}", d) for a in args),
            env={k: v.replace("{tmp}", d) for k, v in env.items()},
        )


def side_effects(r: dict) -> list:
    """What a script call started, stopped, deleted or wrote."""
    return [(c["name"], " ".join(c["argv"])[:60]) for c in r["calls"]] + r["files"]


class TestDryRunIsSafe(unittest.TestCase):
    """A dry run never starts, stops or deletes anything."""

    def test_lost_option_value_never_runs_for_real(self) -> None:
        cases = [
            ("--cells", "--dry-run"),
            ("--cells", "default", "--seeds", "--dry-run"),
            ("--cells", "default", "--n-list", "--dry-run"),
            ("--n-list", "--dry-run", "--cells", "default"),
            ("--cells", "default", "--fleet-file", "--dry-run"),
            ("--cells", "default", "--sandbox-runtime", "--dry-run"),
            ("--cells", "default", "--salt-scope", "--dry-run"),
            ("--cells", "default", "--trace-seed", "--dry-run"),
            ("--cells", "default", "--access-log-dir", "--dry-run"),
            ("--cells", "default", "--health-wait-s", "--dry-run"),
            ("--cells", "default", "--block", "--dry-run"),
            ("--dry-run", "--cells"),
            ("--cells", "default", "--block"),
            ("--cells", "default", "--seeds", "-1", "--dry-run"),
        ]
        for args in cases:
            with self.subTest(args=args):
                r = script(*args)
                self.assertEqual(r["rc"], 2, r["stderr"])
                self.assertEqual(side_effects(r), [])
                self.assertIn("needs a value", r["stderr"])
        print(f"{len(cases)} calls with a lost option value: each exits 2 and starts, stops and deletes nothing")

    def test_empty_list_is_refused(self) -> None:
        for args in (
            ("--cells", ""), ("--cells", ","), ("--cells", "default", "--n-list", ""),
            ("--cells", "default", "--seeds", ""), ("--cells", "default", "--n-list", ","),
            ("--cells", "default", "--seeds", "42,"), ("--cells", "default,,kv1"),
        ):
            for dry in ((), ("--dry-run",)):
                with self.subTest(args=args, dry=dry):
                    r = script(*args, *dry)
                    self.assertEqual(r["rc"], 2, r["stdout"])
                    self.assertEqual(side_effects(r), [])

    def test_misspelled_dry_run_never_runs_for_real(self) -> None:
        for args in (
            ("--cells", "default", "--dryrun"), ("--cells", "default", "--dry_run"),
            ("--cells", "default", "--dry-run=1"), ("--cells", "default", "-n"),
            ("--cells", "default", "--dry-run", "now"), ("--cells", "default --dry-run"),
            ("dry-run",), ("--Dry-Run",),
        ):
            with self.subTest(args=args):
                r = script(*args)
                self.assertEqual(r["rc"], 2)
                self.assertEqual(side_effects(r), [])

    def test_option_for_cells_without_cells_is_refused(self) -> None:
        for args in (("--seeds", "42,43"), ("--n-list", "48"), ("--fleet-file", str(FLEET_PATH)),
                     ("--sandbox-runtime", "mock"), ("--salt-scope", "none"), ("--trace-seed", "7")):
            with self.subTest(args=args):
                r = script(*args)
                self.assertEqual(r["rc"], 2)
                self.assertIn("only with --cells", r["stderr"])
                self.assertEqual(side_effects(r), [])

    def test_dry_run_makes_the_checks_of_a_real_run(self) -> None:
        cases = {
            "unknown eviction": (("--cells", "bogus.vft.gate.warm"), {}),
            "unknown runtime": (("--cells", "default", "--sandbox-runtime", "docker"), {}),
            "seed not a number": (("--cells", "default", "--seeds", "abc"), {}),
            "size 0": (("--cells", "default", "--n-list", "0"), {}),
            "size not a number": (("--cells", "default", "--n-list", "x"), {}),
            "fleet file absent": (("--cells", "default", "--fleet-file", "{tmp}/absent.json"), {}),
            "fleet file broken": (("--cells", "default", "--fleet-file", "{tmp}/bad.json"), {}),
            "trace seed": (("--cells", "default", "--trace-seed", "x7"), {}),
            "block": (("--cells", "default", "--block", "0"), {}),
            "health wait": (("--cells", "default", "--health-wait-s", "soon"), {}),
            "planned id without patterns": (("--cells", "default"), {"COPACK_EXPERIMENT_ID": "E01"}),
            "uncommitted path": (("--cells", "default"), {"HF_STUB_DIFF_FILE": "{tmp}/change.diff"}),
            "raw folder in results": (("--cells", "default"), {"COPACK_RAW_DIR": "results/raw"}),
            "seed too long": (("--cells", "default", "--seeds", "1" + "0" * 40), {}),
            "old stages, uncommitted path": ((), {"HF_STUB_DIFF_FILE": "{tmp}/change.diff"}),
        }
        files = {"bad.json": json.dumps({**FLEET, "agents": []}), "change.diff": PATH_DIFF}
        for name, (args, env) in cases.items():
            with self.subTest(case=name):
                r = script("--dry-run", *args, files=files, **env)
                self.assertEqual(r["rc"], 2, r["stdout"])
                self.assertEqual(r["calls"], [])
                self.assertNotIn("server-argv", r["stdout"], "no server line after a refused check")
        print(f"dry run: {len(cases)} bad inputs, each refused with exit 2 before any server line")

    def test_good_dry_run_checks_every_run_and_leaves_nothing(self) -> None:
        r = script("--dry-run", "--cells", "default,none.fcfs.gate.warm", "--n-list", "48,96", "--seeds", "42,43")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertEqual(side_effects(r), [])
        dry = parse_dry(r["stdout"])
        self.assertEqual(len(dry), 8)
        for entry in dry.values():
            self.assertEqual(entry["harness-check"], "ok")
            self.assertIn("server_argv", entry)
        old = script("--dry-run")
        self.assertEqual(old["rc"], 0, old["stderr"])
        self.assertEqual(side_effects(old), [])
        self.assertEqual([e["harness-check"] for e in parse_dry(old["stdout"]).values()], ["ok"] * 3)

    def test_real_run_sets_the_trap_only_after_every_check(self) -> None:
        # A real run (no --dry-run) with a bad cell, and one that the harness refuses.
        r = script("--cells", "default,bogus")
        self.assertEqual(r["rc"], 2)
        self.assertEqual(side_effects(r), [])
        r = script("--cells", "default,lru.fcfs.gate.warm", "--n-list", "48", HF_STUB_REFUSE_CHECK="1")
        self.assertEqual(r["rc"], 2)
        self.assertEqual([c["name"] for c in r["calls"]], ["sudo"], "only the first check ran")
        self.assertEqual(r["files"], [])
        r = script(HF_STUB_REFUSE_CHECK="1")
        self.assertEqual(r["rc"], 2)
        self.assertEqual([c["name"] for c in r["calls"]], ["sudo"])

    def test_real_run_checks_every_run_before_the_first_server(self) -> None:
        r = script("--cells", "default,lru.fcfs.gate.warm", "--n-list", "48,96")
        self.assertEqual(r["rc"], 0, r["stderr"])
        names = [c["name"] for c in r["calls"]]
        first_side_effect = min(names.index(n) for n in ("pkill", "vllm", "rm") if n in names)
        self.assertEqual(len(r["checks"]), 4)
        self.assertTrue(all("--dry-run" in c["argv"] for c in r["calls"][:first_side_effect]))
        self.assertEqual(first_side_effect, 4)
        old = script()
        self.assertEqual(old["rc"], 0, old["stderr"])
        self.assertEqual(len(old["checks"]), 3)
        self.assertEqual([c["name"] for c in old["calls"][:3]], ["sudo"] * 3)


class TestNothingUncheckedUnderResults(unittest.TestCase):
    """Under results/: the path rule, the uncommitted change, raw files, the header, the refused row."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_review_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()
        for name in ("parent_cgroup_columns", "runtime_columns"):
            if name in FakeCoordinator.__dict__:
                delattr(FakeCoordinator, name)

    def test_path_rule_refuses_a_path_label_and_passes_a_hub_id(self) -> None:
        for argv in (["--model", "/opt/models/q"], ["--model", "./models/q"], ["--model", "~/models/q"],
                     ["--model", "../models/q"], ["--cell-extra", "note=/opt/x"], ["--model", "a b:/x"],
                     ["--model", "'/x'"], ["--model", "x \"./y\""]):
            with self.subTest(argv=argv):
                r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", *argv])
                self.assertIsInstance(r["error"], ValueError)
                # The shared check names the path rule by its pattern.
                self.assertIn("matches the leak pattern " + messy.PATH_RULE, str(r["error"]))
                self.assertEqual(r["rec"].events, [])
                self.assertFalse(r["out_csv"].exists())
        for model in ("Qwen/Qwen2.5-Coder-7B-Instruct", "Org/Name", "a/b/c", "x~/y", "a../b"):
            with self.subTest(model=model):
                r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "2", "--model", model])
                self.assertEqual(r["rc"], 0, r["error"])

    def test_uncommitted_added_line_with_a_path_stops_the_run_before_it_starts(self) -> None:
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], git_diff=PATH_DIFF)
        self.assertIsInstance(r["error"], ValueError)
        self.assertIn("of the dirty tree's diff matches the leak pattern " + messy.PATH_RULE, str(r["error"]))
        self.assertNotIn("/opt", str(r["error"]), "the message must not repeat the line")
        self.assertEqual(r["rec"].events, [])
        self.assertEqual(list(self.tmp.rglob("*.diff")), [])
        self.assertFalse(r["out_csv"].exists())

    def test_uncommitted_change_is_checked_on_added_lines_only(self) -> None:
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], git_diff=CLEAN_DIFF)
        self.assertEqual(r["rc"], 0, r["error"])
        self.assertEqual(len(list(r["out_csv"].parent.glob("patch-*.diff"))), 1)
        messy.check_diff_leaks(CLEAN_DIFF)
        for added in ("+home = '/home/someone'", "+mail = 'a@b.example'", "+    q = n / 2", "+# see ./notes"):
            with self.assertRaises(ValueError):
                messy.check_diff_leaks(DIFF_HEAD + added + "\n")
        # A line of a file header is not an added line.
        messy.check_diff_leaks("diff --git a/x b/x\n--- a/x\n+++ /dev/null\n@@ -1 +0,0 @@\n-gone\n")

    def test_uncommitted_added_line_meets_the_operators_patterns_too(self) -> None:
        pats = self.tmp / "p.txt"
        pats.write_text("zzmark[0-9]+\n", encoding="utf-8")
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], {"COPACK_LEAK_PATTERNS_FILE": str(pats)},
                     git_diff=DIFF_HEAD + "+name = 'zzmark7'\n")
        self.assertIsInstance(r["error"], ValueError)
        self.assertIn("run-time pattern 1", str(r["error"]))
        self.assertEqual(r["rec"].events, [])

    def test_script_puts_logs_and_statistics_in_the_raw_folder(self) -> None:
        for args in ((), ("--cells", "default", "--n-list", "48")):
            with self.subTest(args=args):
                r = script(*args)
                self.assertEqual(r["rc"], 0, r["stderr"])
                self.assertEqual([f for f in r["files"] if f.startswith("results/")], [])
                logs = [f for f in r["files"] if f.startswith("raw/runs/DRY/")]
                self.assertEqual(len([f for f in logs if "/vllm_server_" in f]), len(r["servers"]))
                self.assertEqual(len([f for f in logs if "/harness_" in f]), len(r["harness"]))
                self.assertEqual(sorted(logs), r["files"])
                for c in r["servers"]:
                    self.assertTrue(c["env"]["COLOC_POLICY_STATS_OUT"].startswith("raw/runs/DRY/stats_messy_"))
                for c in r["harness"] + r["checks"]:
                    self.assertIn("COPACK_RAW_DIR=raw", c["argv"])
        r = script("--cells", "default", "--n-list", "48", COPACK_RAW_DIR="{tmp}/elsewhere", COPACK_EXPERIMENT_ID="OLD")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertEqual(r["files"], [])
        self.assertTrue(r["servers"][0]["env"]["COLOC_POLICY_STATS_OUT"].startswith("<tmp>/elsewhere/runs/OLD/"))

    def test_raw_folder_inside_the_results_folder_is_refused(self) -> None:
        out = self.tmp / "results" / "runs" / "DRY" / "m.csv"
        for raw in (str(out.parent), str(self.tmp / "results"), str(self.tmp / "results" / "raw"), "results/x"):
            with self.subTest(raw=raw):
                r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", "--out-csv", str(out)], {"COPACK_RAW_DIR": raw})
                self.assertEqual(r["rc"], 2)
                self.assertIn("COPACK_RAW_DIR must not be inside the results folder", r["stderr"])
                self.assertEqual(r["rec"].events, [])
        link = self.tmp / "link"
        link.symlink_to(self.tmp / "results", target_is_directory=True)
        (self.tmp / "results").mkdir(parents=True, exist_ok=True)
        r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--out-csv", str(out)], {"COPACK_RAW_DIR": str(link)})
        self.assertEqual(r["rc"], 2, "a link into the results folder is inside it")

    def test_coordinator_names_its_columns_before_the_run_and_fills_them_after(self) -> None:
        self.assertEqual(messy.coordinator_column_names(FakeCoordinator), ())
        plain = messy.result_columns(())

        def parent(self) -> dict:
            return {"zz_parent_peak_mb": 512.5 if isinstance(self, FakeCoordinator) else ""}

        def runtime(self) -> dict:
            live = isinstance(self, FakeCoordinator)
            return {"zz_failed_freezes": 3 if live else "", "zz_rollbacks": 1 if live else ""}

        FakeCoordinator.parent_cgroup_columns = parent
        FakeCoordinator.runtime_columns = runtime
        extra = ("zz_parent_peak_mb", "zz_failed_freezes", "zz_rollbacks")
        self.assertEqual(messy.coordinator_column_names(FakeCoordinator), extra)
        r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "2"])
        self.assertEqual(json.loads(r["stdout"].splitlines()[-1])["columns"], len(plain) + 3)
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"])
        self.assertEqual(r["rc"], 0, r["error"])
        with r["out_csv"].open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        n = len(messy.REPLAY_COLUMNS)
        self.assertEqual(tuple(header[-n - 3:-n]), extra, "after the metrics, before the replay columns")
        self.assertEqual(tuple(header[-n:]), messy.REPLAY_COLUMNS)
        row = read_csv_rows(r["out_csv"])[0]
        self.assertEqual([row[k] for k in extra], ["512.5", "3", "1"])
        source = Path(messy.__file__).read_text(encoding="utf-8")
        self.assertNotIn("parent_cg_", source, "the harness hard-codes no coordinator column")

    def test_static_method_columns_and_bad_columns(self) -> None:
        FakeCoordinator.runtime_columns = staticmethod(lambda: {"zz_rollbacks": ""})
        self.assertEqual(messy.coordinator_column_names(FakeCoordinator), ("zz_rollbacks",))
        for bad in ({"makespan_s": ""}, {"seed": ""}, {"Bad Name": ""}, {"mix_trace": ""}):
            FakeCoordinator.runtime_columns = staticmethod(lambda bad=bad: bad)
            r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "2"])
            self.assertEqual(r["rc"], 2, bad)
        FakeCoordinator.runtime_columns = lambda self: {"zz": self.missing.attribute}
        r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "2"])
        self.assertEqual(r["rc"], 2)
        self.assertIn("cannot name its columns before a run", r["stderr"])

    def test_header_with_other_columns_stops_the_run_before_it_starts(self) -> None:
        """A results file without coordinator columns, then a run that has them."""
        first = run_main(messy, self.tmp, DELTA + ["--n-list", "2"])
        self.assertEqual(first["rc"], 0, first["error"])
        FakeCoordinator.parent_cgroup_columns = lambda self: {"zz_parent_peak_mb": 1.0}
        for argv in (["--dry-run"], []):
            second = run_main(messy, self.tmp, DELTA + ["--n-list", "2", *argv])
            self.assertIsInstance(second["error"], RuntimeError)
            self.assertIn("header is not this writer's", str(second["error"]))
            self.assertEqual(second["rec"].events, [], "refused before the fleet, not after it")
        self.assertEqual(len(read_csv_rows(first["out_csv"])), 1)

    def test_row_that_the_file_cannot_take_is_kept_in_the_raw_folder(self) -> None:
        # The coordinator names one column before the run and returns one more after it.
        FakeCoordinator.runtime_columns = lambda self: (
            {"zz_rollbacks": 2, "zz_surprise": 9} if isinstance(self, FakeCoordinator) else {"zz_rollbacks": ""}
        )
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"])
        self.assertEqual(r["rc"], 1)
        self.assertIsNone(r["error"])
        self.assertFalse(r["out_csv"].exists())
        self.assertFalse((r["out_csv"].parent / "commands.csv").exists())
        kept = list((self.tmp / "raw" / "runs" / "DRY").glob("refused-row-messy-*.json"))
        self.assertEqual(len(kept), 1)
        saved = json.loads(kept[0].read_text(encoding="utf-8"))
        self.assertEqual((saved["row"]["zz_surprise"], saved["row"]["n_agents"], saved["row"]["completed_turns"] > 0),
                         (9, 2, True))
        self.assertEqual(len(saved["commands"]), len([e for e in r["rec"].events if e["kind"].endswith("_done")
                                                      and e["kind"].startswith("rpc_")]))
        self.assertIn("column zz_surprise is not in the results header", r["stderr"])
        self.assertIn(kept[0].name, r["stderr"])
        self.assertNotIn('"schema"', r["stdout"], "a refused row is not printed to stdout")

    def test_row_is_kept_when_the_results_file_cannot_be_written(self) -> None:
        real = messy.append_csv_row

        def full_disk(*args, **kwargs):
            raise OSError(28, "No space left on device")

        messy.append_csv_row = full_disk
        try:
            r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"])
        finally:
            messy.append_csv_row = real
        self.assertEqual(r["rc"], 1)
        kept = list((self.tmp / "raw" / "runs" / "DRY").glob("refused-row-*.json"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(json.loads(kept[0].read_text(encoding="utf-8"))["row"]["n_agents"], 2)
        self.assertIn("OSError", r["stderr"])

    def test_row_is_printed_only_after_the_check(self) -> None:
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"])
        self.assertEqual(r["rc"], 0)
        printed = json.loads(r["stdout"][r["stdout"].index("{\n"):])
        self.assertEqual(printed["run_id"], read_csv_rows(r["out_csv"])[0]["run_id"])
        self.assertEqual(tuple(printed), messy.result_columns(()))

    def test_free_text_that_still_matches_becomes_a_token_and_the_row_is_kept(self) -> None:
        pats = self.tmp / "p.txt"
        # The second pattern matches the mark that sanitizing leaves, so the text still matches.
        pats.write_text("zzmark[0-9]+\n<x>\n", encoding="utf-8")
        env = {"COPACK_LEAK_PATTERNS_FILE": str(pats)}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(messy.sanitize_error("daemon zzmark7 failed"), messy.FREE_TEXT_REFUSED)
            self.assertEqual(messy.sanitize_error("daemon failed"), "daemon failed")
            kept = messy.keep_free_text({"first_error": "zzmark7", "error": "ok text", "mode": "zzmark7"})
        self.assertEqual(messy.FREE_TEXT_REFUSED, "<redacted>")
        # Free text is replaced. A label (here: mode) is never replaced; its match refuses the row.
        self.assertEqual(kept, {"first_error": "<redacted>", "error": "ok text", "mode": "zzmark7"})

        def fail(rec) -> None:
            rec.fail_ops.add("ANALYZE")
            real = messy.unix_json_rpc
            messy.unix_json_rpc = lambda sock, payload, timeout_s=90.0: (
                {"ok": False, "error": "zzmark42 broke"} if payload.get("op") == "ANALYZE" else real(sock, payload)
            )

        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], env, setup=fail)
        self.assertIsNone(r["error"])
        row = read_csv_rows(r["out_csv"])[0]
        self.assertEqual((row["errors"], row["first_error"]), ("2", "<redacted>"))
        errors = {c["error"] for c in read_csv_rows(r["out_csv"].parent / "commands.csv")}
        self.assertEqual(errors, {"<redacted>"})
        self.assertEqual(list((self.tmp / "raw").rglob("*.json")), [], "the row was written, not set aside")
        self.assertEqual((row["end_cause"], r["rc"]), ("harness_error", 1))

    def test_label_that_matches_after_the_run_sends_the_row_to_the_raw_folder(self) -> None:
        """A label is never replaced: the row goes to the JSON file."""
        pats = self.tmp / "p.txt"
        pats.write_text("# nothing yet\n", encoding="utf-8")

        def late_pattern(rec) -> None:
            # The operator's file gains a pattern while the fleet runs; it matches the model label.
            messy.detect_block_device = lambda mount: pats.write_text("stub\n", encoding="utf-8") and "stub"

        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], {"COPACK_LEAK_PATTERNS_FILE": str(pats)},
                     setup=late_pattern)
        self.assertEqual(r["rc"], 1)
        self.assertFalse(r["out_csv"].exists())
        kept = list((self.tmp / "raw" / "runs" / "DRY").glob("refused-row-*.json"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(json.loads(kept[0].read_text(encoding="utf-8"))["row"]["model"], "stub/model")
        self.assertIn("column model matches the leak pattern run-time pattern 1", r["stderr"])


class TestOperatorSlips(unittest.TestCase):
    """Slips of an operator: the patterns file for a planned id, 0-or-1 switches, the block."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_review_")
        self.tmp = Path(self._tmp.name)
        self.empty = self.tmp / "empty.txt"
        self.empty.write_text("", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def dry(self, *argv: str, **env) -> dict:
        return run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "2", *argv], env)

    def test_planned_id_needs_the_patterns_file(self) -> None:
        r = self.dry(COPACK_EXPERIMENT_ID="E01")
        self.assertIsInstance(r["error"], ValueError)
        self.assertIn("needs COPACK_LEAK_PATTERNS_FILE", str(r["error"]))
        self.assertIsInstance(self.dry(COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE="")["error"], ValueError)
        ok = self.dry(COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE=str(self.empty))
        self.assertEqual(ok["rc"], 0, ok["error"])
        self.assertNotIn("warning", ok["stderr"])
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], {"COPACK_EXPERIMENT_ID": "E01"})
        self.assertIsInstance(r["error"], ValueError)
        self.assertEqual(r["rec"].events, [])

    def test_dry_id_without_the_file_prints_one_warning_line(self) -> None:
        r = self.dry()
        self.assertEqual(r["rc"], 0)
        self.assertEqual(r["stderr"].count("warning: COPACK_LEAK_PATTERNS_FILE is not set"), 1)
        self.assertEqual(len(r["stderr"].strip().splitlines()), 1)
        r = self.dry(COPACK_EXPERIMENT_ID="OLD")
        self.assertEqual(r["rc"], 0)
        self.assertEqual(r["stderr"].count("warning: COPACK_LEAK_PATTERNS_FILE is not set"), 1)
        r = self.dry(COPACK_EXPERIMENT_ID="OLD", COPACK_LEAK_PATTERNS_FILE=str(self.empty))
        self.assertEqual((r["rc"], r["stderr"]), (0, ""))

    def test_script_planned_id_needs_the_patterns_file(self) -> None:
        r = script("--dry-run", "--cells", "default", COPACK_EXPERIMENT_ID="E01")
        self.assertEqual(r["rc"], 2)
        self.assertIn("needs COPACK_LEAK_PATTERNS_FILE", r["stderr"])
        r = script("--cells", "default", COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE="")
        self.assertEqual((r["rc"], side_effects(r)), (2, []))
        r = script("--dry-run", "--cells", "default", "--n-list", "48", files={"empty.txt": ""},
                   COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE="{tmp}/empty.txt",
                   COPACK_PROVENANCE_FAKE="1")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertNotIn("warning", r["stderr"])
        r = script("--dry-run", "--cells", "default", "--n-list", "48")
        self.assertEqual(r["stderr"].count("warning: COPACK_LEAK_PATTERNS_FILE is not set"), 1)

    def test_switches_take_only_0_or_1_in_the_harness(self) -> None:
        for name in messy.FLAG_VARS:
            for bad in ("yes", "true", "2", "01", "1 ", "on", " "):
                with self.subTest(name=name, value=bad):
                    r = self.dry(**{name: bad})
                    self.assertEqual(r["rc"], 2)
                    self.assertIn(f"{name} must be 0 or 1", r["stderr"])
            for good in ("0", "1", ""):  # empty means the default, as unset does
                self.assertEqual(self.dry(**{name: good})["rc"], 0)
        row = json.loads(self.dry(COPACK_ENFORCE_EAGER="", COPACK_PROVENANCE_FAKE="1")["stdout"].splitlines()[-1])
        self.assertEqual(row["row"]["enforce_eager"], 1)
        with self.assertRaises(ValueError), mock.patch.dict(os.environ, {"COPACK_ENFORCE_EAGER": "yes"}):
            messy.provenance(1, messy.resolve_cell("coloc_v24"), git=dict(stubs.CLEAN_GIT), fleet_n=1,
                             workload_id="w")

    def test_switches_take_only_0_or_1_in_the_script(self) -> None:
        for name in ("COPACK_PROVENANCE_FAKE", "COPACK_ENFORCE_EAGER", "RUN_V24_ONLY"):
            for bad in ("yes", "true", "2", " "):
                with self.subTest(name=name, value=bad):
                    r = script(**{name: bad})
                    self.assertEqual(r["rc"], 2)
                    self.assertIn(f"{name} must be 0 or 1", r["stderr"])
                    self.assertEqual(side_effects(r), [])
            empty = script("--dry-run", **{name: ""})  # empty means the default
            self.assertEqual(empty["rc"], 0, empty["stderr"])
            self.assertEqual(len(parse_dry(empty["stdout"])), 3)
            self.assertIn("--enforce-eager", parse_dry(empty["stdout"])["coloc_v24"]["server_argv"])
        r = script("--dry-run", RUN_V24_ONLY="1")
        self.assertEqual(list(parse_dry(r["stdout"])), ["coloc_v24"])
        r = script("--dry-run", RUN_V24_ONLY="0")
        self.assertEqual(len(parse_dry(r["stdout"])), 3)

    def test_block_goes_into_cell_extra(self) -> None:
        r = script("--dry-run", "--cells", "default", "--n-list", "48", "--block", "3")
        self.assertEqual(r["rc"], 0, r["stderr"])
        sig = harness_signature(parse_dry(r["stdout"])["auto_belady.vft.gate.warm_n48_s42"]["harness_argv"])
        self.assertIn("block=3", sig["harness.cell_extra"])
        r = script("--dry-run", "--block", "2")
        for entry in parse_dry(r["stdout"]).values():
            self.assertIn("block=2", harness_signature(entry["harness_argv"])["harness.cell_extra"])
        for bad in ("0", "abc", "1.5", "us-east-1a", "01"):
            with self.subTest(block=bad):
                r = script("--dry-run", "--cells", "default", "--block", bad)
                self.assertEqual((r["rc"], r["calls"]), (2, []))
        row = self.dry("--cell-extra", "block=2")
        self.assertIn("block=2", json.loads(row["stdout"].splitlines()[-1])["row"]["cell_extra"].split(";"))

    def test_harness_checks_block_and_refuses_a_key_given_twice(self) -> None:
        for extra in (["block=abc"], ["block=0"], ["block=us-east-1a"], ["block=-1"], ["block=1.0"],
                      ["block=1", "block=2"], ["block=1", "block=1"], ["note=a", "note=b"],
                      ["salt_scope=repo"], ["sandbox_ram_mb=1"], ["client_timeout_s=1"]):
            with self.subTest(extra=extra):
                argv = [x for e in extra for x in ("--cell-extra", e)]
                r = self.dry(*argv)
                self.assertEqual(r["rc"], 2)
        self.assertEqual(self.dry("--trace-seed", "7", "--cell-extra", "trace_seed=8")["rc"], 2)
        self.assertEqual(self.dry("--cell-extra", "access_log=x", COPACK_ACCESS_LOG="logs/a.jsonl")["rc"], 2)


class TestBadFleetFile(unittest.TestCase):
    """A bad fleet file, or a bad seed, is refused before the fleet starts."""

    def broken(self, edit) -> dict:
        fleet = copy.deepcopy(FLEET)
        edit(fleet)
        return fleet

    def test_nan_and_infinity_are_refused(self) -> None:
        nan, inf = float("nan"), float("inf")
        cases = {
            "arrival_ms NaN": lambda f: f["agents"][0].__setitem__("arrival_ms", nan),
            "gap_ms Infinity": lambda f: f["agents"][0]["calls"][1].__setitem__("gap_ms", inf),
            "gap_after_tool_ms NaN": lambda f: f["agents"][0]["calls"][1].__setitem__("gap_after_tool_ms", nan),
            "tool ms NaN": lambda f: f["agents"][0]["calls"][1]["tool"].__setitem__("ms", nan),
            "tool ms -Infinity": lambda f: f["agents"][0]["calls"][1]["tool"].__setitem__("ms", -inf),
            "target_rss_mb NaN": lambda f: f["agents"][0].__setitem__("target_rss_mb", nan),
            "chars_per_token NaN": lambda f: f["scaling"].__setitem__("chars_per_token", nan),
            "chars_per_token Infinity": lambda f: f["scaling"].__setitem__("chars_per_token", inf),
            "end gap NaN": lambda f: f["agents"][0]["end"].__setitem__("gap_ms", nan),
            "end tool ms Infinity": lambda f: f["agents"][1]["end"]["tool"].__setitem__("ms", inf),
        }
        for name, edit in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    messy.validate_fleet(self.broken(edit))
        with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
            path = Path(d) / "nan.json"
            path.write_text(json.dumps(self.broken(cases["arrival_ms NaN"])), encoding="utf-8")
            self.assertIn("NaN", path.read_text(encoding="utf-8"))
            r = run_main(messy, Path(d), DELTA + ["--fleet-file", str(path)])
            self.assertEqual(r["rc"], 2)
            self.assertEqual(r["rec"].events, [])

    def test_seed_below_zero_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            messy.validate_fleet(self.broken(lambda f: f.__setitem__("seed", -42)))
        messy.validate_fleet(self.broken(lambda f: f.__setitem__("seed", 0)))
        with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
            for argv in (["--seed", "-42"], ["--trace-seed", "-1"], ["--seed", "1" + "0" * 40],
                         ["--trace-seed", "1" + "0" * 40], ["--seed", "x"]):
                with self.subTest(argv=argv):
                    r = run_main(messy, Path(d), DELTA + ["--dry-run", "--n-list", "48", *argv])
                    self.assertEqual(r["rc"], 2)
            ok = run_main(messy, Path(d), DELTA + ["--dry-run", "--n-list", "48", "--seed", "0"])
            self.assertEqual(ok["rc"], 0)

    def test_id_with_a_newline_at_its_end_is_refused(self) -> None:
        for edit in (
            lambda f: f["agents"][0].__setitem__("agent_id", "a000\n"),
            lambda f: f.__setitem__("workload_id", "example-n3-s42\n"),
        ):
            with self.assertRaises(ValueError):
                messy.validate_fleet(self.broken(edit))
        with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
            r = run_main(messy, Path(d), DELTA + ["--dry-run", "--n-list", "2"], {"COPACK_EXPERIMENT_ID": "E01\n"})
            self.assertEqual(r["rc"], 2)
            self.assertIn("COPACK_EXPERIMENT_ID must be", r["stderr"])

    def test_fleet_larger_than_the_replay_can_start_on_time_is_refused(self) -> None:
        def sized(n: int) -> dict:
            fleet = copy.deepcopy(FLEET)
            one = fleet["agents"][0]
            fleet["agents"] = [{**copy.deepcopy(one), "agent_id": f"a{i:04d}", "numeric_id": i + 1} for i in range(n)]
            return fleet

        # E1 raised the limit from 1,024 to 2,048, and its
        # packing level to 2,496.
        self.assertEqual(messy.MAX_FLEET_THREADS, 2496)
        messy.validate_fleet(sized(2496))
        for n in (2497, 2528, 4095):
            with self.assertRaises(ValueError) as ctx:
                messy.validate_fleet(sized(n))
            self.assertIn("starts at most 2496 on time", str(ctx.exception))

    def test_agent_text_is_built_before_the_arrival_clock_starts(self) -> None:
        real = messy._build_unique_repo_dossier

        def slow(rec) -> None:
            def build(*args, **kwargs):
                messy.time.sleep(5.0)  # the text build takes 5 s of the builder's clock
                return real(*args, **kwargs)
            messy._build_unique_repo_dossier = build

        try:
            with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
                r = run_main(messy, Path(d), DELTA + ["--fleet-file", str(FLEET_PATH)], setup=slow)
        finally:
            messy._build_unique_repo_dossier = real
        self.assertEqual(r["rc"], 0, r["error"])
        first = next(e for e in r["rec"].of("mdev_002") if e["kind"] == "phase")
        self.assertEqual((first["phase"], round(first["t"], 6)), ("ACTING", 3.4), "arrival_ms of the file is 3400")

    def test_empty_size_list_is_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
            for n_list in ("", ",", " "):
                r = run_main(messy, Path(d), DELTA + ["--dry-run", "--n-list", n_list])
                self.assertEqual(r["rc"], 2, repr(n_list))
                self.assertIn("holds no fleet size", r["stderr"])


class TestNoGitHistoryNeeded(unittest.TestCase):
    """The two base files are fixtures; no test reads the history."""

    def test_fixtures_are_the_base_files(self) -> None:
        for path in (stubs.BASE_MESSY, stubs.BASE_SCRIPT):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), stubs.BASE_SHA256[path.name])

    def test_base_files_load_without_git(self) -> None:
        real = subprocess.run

        def no_git(cmd, *args, **kwargs):
            if cmd and cmd[0] == "git":
                raise AssertionError("a test helper called git")
            return real(cmd, *args, **kwargs)

        subprocess.run = no_git
        try:
            text = script_text_at(BASE_COMMIT)
            base = load_messy_at(BASE_COMMIT)
            with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
                r = run_main(messy, Path(d), DELTA + ["--n-list", "2"])
        finally:
            subprocess.run = real
        self.assertIn("RUN_V24_ONLY", text)
        self.assertTrue(hasattr(base, "sample_messy_fleet"))
        self.assertEqual(r["rc"], 0, r["error"])


class TestFreeTextAndGuardText(unittest.TestCase):
    """An IPv4 address in free text, and the prompt sizes in the guard text."""

    def test_ipv4_address_becomes_a_token(self) -> None:
        self.assertEqual(messy.sanitize_error("connect to 10.1.2.3:8000 refused"), "connect to <ip>:8000 refused")
        self.assertEqual(messy.sanitize_error("peers 192.168.0.7 and 172.16.5.4"), "peers <ip> and <ip>")
        self.assertEqual(messy.sanitize_error("local 127.0.0.1:8000 and 0.0.0.0 stay"), "local 127.0.0.1:8000 and 0.0.0.0 stay")
        self.assertEqual(messy.sanitize_error("took 1.25 s for 3.0 GiB"), "took 1.25 s for 3.0 GiB")

    def test_host_names_stay_with_the_operators_patterns(self) -> None:
        text = "user on host devbox-17.corp.example.org refused"
        self.assertEqual(messy.sanitize_error(text), text)
        with tempfile.TemporaryDirectory(prefix="hf_review_") as d:
            pats = Path(d) / "p.txt"
            pats.write_text(r"[a-z0-9-]+\.corp\.example\.org" + "\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"COPACK_LEAK_PATTERNS_FILE": str(pats)}):
                # The shared rule puts one token in place of the whole text.
                self.assertEqual(messy.sanitize_error(text), messy.FREE_TEXT_REFUSED)

    def test_guard_text_names_the_prompt_sizes(self) -> None:
        bad = VLLMConfig(model="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ", cpu_bytes_to_use=2 * 1024**3)
        with self.assertRaises(ValueError) as ctx:
            bad.validate()
        text = str(ctx.exception)
        self.assertIn("16384- and 24576-token prompts", text)
        self.assertIn("0.79x-0.87x", text)
        self.assertIn("The 1.25x margin is a heuristic", text)
        self.assertIn("0.67x and 0.44x of one prompt's KV", text)
        # The two buffer ratios follow from the constants: 2.0 GiB over the KV of each prompt.
        per_token = 192 * 1024
        self.assertEqual([round(2 * 1024**3 / (n * per_token), 2) for n in (16384, 24576)], [0.67, 0.44])

    def test_address_and_account_forms_are_refused_in_any_value(self) -> None:
        for value in ("10.1.2.3", "host 192.168.0.7 down", "1234-5678-9012", "1234 5678 9012"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    messy.check_row_leaks({"model": value})
        messy.check_row_leaks({"a": "127.0.0.1", "b": "0.0.0.0", "c": "0.35.0", "d": "2026-12-18T23:10:00Z", "e": 3.0})


class TestBreakerFindings(unittest.TestCase):
    """Inputs that must not break a run: bad values are refused before it, and a
    fault during or after it does not lose the row. A row ends with one end
    cause of the closed list."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_review_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()
        for name in ("parent_cgroup_columns", "runtime_columns"):
            if name in FakeCoordinator.__dict__:
                delattr(FakeCoordinator, name)

    def test_cell_list_with_a_newline_or_a_space_never_runs(self) -> None:
        for cells in ("default\nlru.fcfs.gate", "default\nbogus", "default lru.fcfs.gate.warm", "default\tkv1",
                      "default;kv1", "default,\nkv1", "Default"):
            for dry in ((), ("--dry-run",)):
                with self.subTest(cells=cells, dry=dry):
                    r = script("--cells", cells, "--n-list", "2", *dry)
                    self.assertEqual(r["rc"], 2, r["stdout"])
                    self.assertEqual(side_effects(r), [])

    def test_values_that_can_never_work_are_refused(self) -> None:
        for args in (("--health-wait-s", "9999999999999999999"), ("--health-wait-s", "100000"),
                     ("--cells", "default", "--n-list", "999999999999999999999999999999"),
                     ("--cells", "default", "--n-list", "4096"), ("--cells", "default", "--n-list", "10000"),
                     ("--cells", "default", "--fleet-file", "a\nb"), ("--cells", "default", "--access-log-dir", "a\rb")):
            with self.subTest(args=args):
                r = script(*args)
                self.assertEqual(r["rc"], 2, r["stdout"])
                self.assertEqual(side_effects(r), [])
        r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "4096"])
        self.assertEqual(r["rc"], 2)
        self.assertEqual(run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "4095"])["rc"], 0)

    def test_added_line_with_a_line_separator_inside_is_still_checked(self) -> None:
        for sep in ("\x0c", "\r", "\x0b", "\x1c", "\u2028", "\x85"):
            with self.subTest(sep=repr(sep)):
                diff = DIFF_HEAD + "+# page break" + sep + "owner in /home/someone/notes\n"
                r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], git_diff=diff)
                self.assertIsInstance(r["error"], ValueError)
                self.assertEqual(r["rec"].events, [])
                self.assertEqual(list(self.tmp.rglob("patch-*.diff")), [])

    def test_name_of_a_changed_file_is_checked(self) -> None:
        diff = ("diff --git a/notes/someone@corp/key.txt b/notes/someone@corp/key.txt\nnew file mode 100644\n"
                "--- /dev/null\n+++ b/notes/someone@corp/key.txt\n@@ -0,0 +1 @@\n+ok\n")
        with self.assertRaises(ValueError) as ctx:
            messy.check_diff_leaks(diff)
        # Line 4 is the +++ line, which holds the name.
        self.assertIn("line 4 of the dirty tree's diff matches the leak pattern", str(ctx.exception))
        messy.check_diff_leaks(diff.replace("someone@corp", "someone"))

    def test_value_that_is_not_a_string_or_a_number_is_refused(self) -> None:
        for value in (["/home/someone/vm", "x"], Path("/home/someone/vm/rootfs.ext4"), b"/home/someone/vm",
                      {"a": 1}, ("a",)):
            with self.subTest(value=repr(value)):
                FakeCoordinator.runtime_columns = lambda self, value=value: (
                    {"zz_image": value} if isinstance(self, FakeCoordinator) else {"zz_image": ""}
                )
                out = self.tmp / type(value).__name__ / "m.csv"
                r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", "--out-csv", str(out)])
                self.assertEqual(r["rc"], 1)
                self.assertIsNone(r["error"])
                self.assertFalse(out.exists(), "no row with such a value under the results folder")
                self.assertIn(f"column zz_image is a {type(value).__name__}: a value is a string, a number or null",
                              r["stderr"])
                self.assertEqual(len(list((self.tmp / "raw").rglob("refused-row-*.json"))), 1)
                for kept in (self.tmp / "raw").rglob("refused-row-*.json"):
                    kept.rename(kept.with_suffix(".seen"))

    def test_raw_folder_that_holds_the_results_file_is_refused(self) -> None:
        out = self.tmp / "data" / "messy.csv"
        for raw in (self.tmp / "data", self.tmp / "data" / "sub"):
            r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", "--out-csv", str(out)], {"COPACK_RAW_DIR": str(raw)})
            self.assertEqual(r["rc"], 2)
            self.assertEqual(r["rec"].events, [])
        ok = run_main(messy, self.tmp, DELTA + ["--dry-run", "--out-csv", str(out)], {"COPACK_RAW_DIR": str(self.tmp / "raw")})
        self.assertEqual(ok["rc"], 0)

    def test_path_after_another_quote_and_a_long_number_are_refused_before_the_run(self) -> None:
        for argv in (["--model", "org/x`/etc/x`"], ["--model", "org/x\u201c/etc/x\u201d"],
                     ["--model", "org/x\u2018~/x\u2019"], ["--seed", "123456789012"]):
            with self.subTest(argv=argv):
                r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", *argv])
                self.assertIsInstance(r["error"], ValueError)
                self.assertEqual(r["rec"].events, [])
                self.assertFalse(r["out_csv"].exists())

    def test_pattern_file_broken_during_the_run_does_not_lose_the_row(self) -> None:
        pats = self.tmp / "p.txt"
        pats.write_text("zzmark[0-9]+\n", encoding="utf-8")

        def break_file(rec) -> None:
            messy.detect_block_device = lambda mount: pats.write_text("(unclosed\n", encoding="utf-8") and "stub"

        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"], {"COPACK_LEAK_PATTERNS_FILE": str(pats)},
                     setup=break_file)
        self.assertIsNone(r["error"])
        self.assertEqual(r["rc"], 1)
        kept = list((self.tmp / "raw" / "runs" / "DRY").glob("refused-row-*.json"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(json.loads(kept[0].read_text(encoding="utf-8"))["row"]["n_agents"], 2)
        self.assertIn("is not a regular expression", r["stderr"])

    def test_coordinator_fault_after_the_fleet_does_not_lose_the_row(self) -> None:
        def columns(self) -> dict:
            if isinstance(self, FakeCoordinator):
                raise KeyError("vm_stats")
            return {"zz_rollbacks": ""}

        FakeCoordinator.runtime_columns = columns
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2"])
        self.assertIsNone(r["error"])
        row = read_csv_rows(r["out_csv"])[0]
        self.assertEqual((row["zz_rollbacks"], row["errors"], row["end_cause"]), ("", "1", "harness_error"))
        self.assertEqual(row["first_error"], "runtime_columns() failed: KeyError")
        self.assertEqual(int(row["completed_turns"]) > 0, True)
        self.assertEqual(r["rc"], 1)

    def test_fleet_agent_id_that_the_leak_rule_refuses_stops_before_the_run(self) -> None:
        fleet = copy.deepcopy(FLEET)
        fleet["agents"][0]["agent_id"] = "123456789012"
        path = self.tmp / "fleet.json"
        path.write_text(json.dumps(fleet), encoding="utf-8")
        for argv in (["--dry-run"], []):
            r = run_main(messy, self.tmp, DELTA + ["--fleet-file", str(path), *argv])
            self.assertEqual(r["rc"], 2)
            self.assertIn("column agent_id matches the leak pattern", r["stderr"])
            self.assertEqual(r["rec"].events, [])

    def test_end_cause_is_one_of_the_closed_list(self) -> None:
        self.assertEqual(sorted(messy.END_CAUSES), sorted([
            "target_reached", "oom_kill", "admission_timeout", "rpc_timeout", "step_timeout", "ttft_limit",
            "sweep_failed", "disk_full", "harness_error"]))
        self.assertEqual(messy.result_columns(())[-len(messy.REPLAY_COLUMNS) - 1], "end_cause")

        class AdmissionTimeoutError(RuntimeError):
            pass

        import errno
        import urllib.error
        tagged = TimeoutError("timed out")
        tagged.copack_end_cause = "rpc_timeout"
        for exc, want in (
            (AdmissionTimeoutError("a stayed BUSY"), "admission_timeout"),
            (OSError(errno.ENOSPC, "No space left on device"), "disk_full"),
            (tagged, "rpc_timeout"),
            (TimeoutError("timed out"), "ttft_limit"),
            (urllib.error.URLError(TimeoutError("timed out")), "ttft_limit"),
            (RuntimeError("ANALYZE failed"), "harness_error"),
            (OSError(errno.ECONNREFUSED, "refused"), "harness_error"),
        ):
            self.assertEqual(messy.error_cause(exc), want, repr(exc))

    def test_end_cause_of_a_run(self) -> None:
        def run(setup=None, n: str = "3") -> tuple:
            out = self.tmp / f"r{len(list(self.tmp.iterdir()))}" / "m.csv"
            r = run_main(messy, self.tmp, DELTA + ["--n-list", n, "--out-csv", str(out)], setup=setup)
            self.assertIsNone(r["error"])
            rows = read_csv_rows(out)
            return [row["end_cause"] for row in rows], r["rc"]

        self.assertEqual(run(), (["target_reached"], 0))
        self.assertEqual(run(n="2,3"), (["target_reached", "target_reached"], 0))
        self.assertEqual(run(lambda rec: rec.fail_ops.add("PATCH_AND_TEST")), (["harness_error"], 1))
        # A run of two sizes goes on after a harness error, and still exits with 1.
        self.assertEqual(run(lambda rec: rec.fail_ops.add("ANALYZE"), n="2,3"), (["harness_error", "harness_error"], 1))

        def rpc_timeout(rec) -> None:
            real = messy.unix_json_rpc

            def rpc(sock, payload, timeout_s=90.0):
                if payload.get("op") == "PATCH_AND_TEST":
                    raise TimeoutError("timed out")
                return real(sock, payload)
            messy.unix_json_rpc = rpc

        self.assertEqual(run(rpc_timeout), (["rpc_timeout"], 0))

        def llm_timeout(rec) -> None:
            def stream(*args, **kwargs):
                raise TimeoutError("timed out")
            messy.stream_vllm_completion = stream

        self.assertEqual(run(llm_timeout), (["ttft_limit"], 0))

        def oom(rec) -> None:
            rec.fail_ops.add("ANALYZE")
            stubs._FakeCgroup.snapshot = lambda self: stubs.types.SimpleNamespace(
                kernel_mb=0.0, memory_peak_mb=0.0, oom_kill_events=2)

        real_snapshot = stubs._FakeCgroup.snapshot
        try:
            self.assertEqual(run(oom), (["oom_kill"], 0))
        finally:
            stubs._FakeCgroup.snapshot = real_snapshot

    def test_block_from_the_environment(self) -> None:
        def extra(*argv: str, **env: str) -> dict:
            r = run_main(messy, self.tmp, DELTA + ["--dry-run", "--n-list", "2", *argv], env)
            if r["rc"] != 0:
                return {"rc": r["rc"]}
            pairs = json.loads(r["stdout"].splitlines()[-1])["row"]["cell_extra"].split(";")
            return dict(p.split("=") for p in pairs)

        self.assertEqual(extra(COPACK_BLOCK="4")["block"], "4")
        self.assertEqual(extra("--cell-extra", "block=2", COPACK_BLOCK="4")["block"], "2")
        self.assertNotIn("block", extra())
        for bad in ("abc", "0", "-1", "1.5"):
            self.assertEqual(extra(COPACK_BLOCK=bad), {"rc": 2})
        r = script("--dry-run", "--cells", "default", "--n-list", "48", COPACK_BLOCK="5")
        sig = harness_signature(parse_dry(r["stdout"])["auto_belady.vft.gate.warm_n48_s42"]["harness_argv"])
        self.assertIn("block=5", sig["harness.cell_extra"])
        r = script("--dry-run", "--cells", "default", "--n-list", "48", "--block", "3", COPACK_BLOCK="5")
        sig = harness_signature(parse_dry(r["stdout"])["auto_belady.vft.gate.warm_n48_s42"]["harness_argv"])
        self.assertEqual([x for x in sig["harness.cell_extra"] if x.startswith("block=")], ["block=3"])
        self.assertEqual(script("--dry-run", COPACK_BLOCK="x")["rc"], 2)


if __name__ == "__main__":
    unittest.main()
