"""The workload hash of a generated fleet.

A generated (synthetic) fleet has no file to hash. Its `workload_sha` covers
what the generator gives the agents: every drawn profile, each agent's first
prompt, and the repos. The same arguments and seed give the same value in
every process; another fleet gives another value.

The rows of a fleet file do not change: the file's `workload_id`, and the
first 16 hex of the SHA-256 of the file.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import make_repos, read_csv_rows, run_main

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
FLEET_PATH = TESTS / "data" / "fleet-example.json"
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
SHA_RE = re.compile(r"[0-9a-f]{16}")

# One run of the harness's main() on stubs, in a new process and a new folder.
IN_NEW_PROCESS = """
import json, sys, tempfile
from pathlib import Path
from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import read_csv_rows, run_main
with tempfile.TemporaryDirectory(prefix="hf_sha_") as d:
    r = run_main(messy, Path(d), json.loads(sys.argv[1]))
    rows = read_csv_rows(r["out_csv"]) if r["rc"] == 0 else []
print(json.dumps({"rc": r["rc"], "rows": [[x["workload_id"], x["workload_sha"]] for x in rows],
                  "str_hash_probe": hash("probe")}))
"""


def in_new_process(argv: list[str]) -> dict:
    """Run `argv` in a Python process with string-hash randomization on."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{TESTS}"
    proc = subprocess.run(
        [sys.executable, "-c", IN_NEW_PROCESS, json.dumps(argv)],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"the run failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_sha_")
        self.tmp = Path(self._tmp.name)
        self.runs = 0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_rows(self, *argv: str, setup=None, rc: int = 0) -> list[dict]:
        """One run in a folder of its own, so two runs never share a path."""
        self.runs += 1
        r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + list(argv), setup=setup)
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], rc, r["stderr"][-400:])
        return read_csv_rows(r["out_csv"])

    def sha(self, *argv: str, setup=None) -> str:
        rows = self.run_rows(*argv, setup=setup)
        self.assertEqual(len(rows), 1)
        self.assertRegex(rows[0]["workload_sha"], SHA_RE)
        self.assertEqual(rows[0]["end_cause"], "target_reached")
        return rows[0]["workload_sha"]


class TestSyntheticWorkloadSha(Case):
    def test_two_processes_write_one_workload_sha(self) -> None:
        argv = DELTA + ["--n-list", "6", "--seed", "42"]
        a, b = in_new_process(argv), in_new_process(argv)
        self.assertNotEqual(a["str_hash_probe"], b["str_hash_probe"],
                            "the two processes must have different string hashes, or the test proves nothing")
        self.assertEqual((a["rc"], b["rc"]), (0, 0))
        self.assertEqual(a["rows"], b["rows"])
        workload_id, sha = a["rows"][0]
        self.assertEqual(workload_id, "messy-n6-s42")
        self.assertRegex(sha, SHA_RE)
        # A third process with another seed writes another value.
        other = in_new_process(DELTA + ["--n-list", "6", "--seed", "43"])
        self.assertNotEqual(other["rows"][0][1], sha)
        # The same value in this process, which has run other tests before.
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42"), sha)

    def test_what_the_agents_are_given_changes_the_sha(self) -> None:
        base = self.sha("--n-list", "6", "--seed", "42")
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42"), base, "a second run, in another folder")
        self.assertNotEqual(self.sha("--n-list", "6", "--seed", "43"), base, "another seed")
        self.assertNotEqual(self.sha("--n-list", "7", "--seed", "42"), base, "another fleet size")

        def one_more_file(rec) -> None:
            path = self.tmp / f"run{self.runs}" / "repos" / "repo0" / "pkg" / "added.py"
            path.parent.mkdir(parents=True)
            path.write_text("def added(value):\n    return value\n", encoding="utf-8")

        self.assertNotEqual(self.sha("--n-list", "6", "--seed", "42", setup=one_more_file), base, "a repo with one more file")

        def one_more_repo(rec) -> None:
            path = self.tmp / f"run{self.runs}" / "repos" / "repo9" / "pkg" / "only.py"
            path.parent.mkdir(parents=True)
            path.write_text("def only(value):\n    return value\n", encoding="utf-8")

        self.assertNotEqual(self.sha("--n-list", "6", "--seed", "42", setup=one_more_repo), base, "one more repo")

    def test_what_the_agents_are_not_given_keeps_the_sha(self) -> None:
        base = self.sha("--n-list", "6", "--seed", "42")
        # A pair of two cells has one workload_sha: no cell factor is in it.
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42", "--sched", "fcfs", "--evict", "lru"), base)
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42", "--salt-scope", "repo"), base)
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42", "--sandbox-ram-mb", "2048"), base)
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42", "--cell-extra", "block=2"), base)
        # An option left out against its default given.
        self.assertEqual(self.sha("--n-list", "6"), base)
        self.assertEqual(self.sha("--n-list", "6", "--seed", "42", "--sandbox-ram-mb", "3072", "--salt-scope", "agent"), base)

    def test_seed_with_a_trace_seed(self) -> None:
        # The trace seed draws the fleet and its text; the run seed then draws nothing.
        with_trace = self.run_rows("--n-list", "6", "--seed", "43", "--trace-seed", "7")[0]
        alone = self.run_rows("--n-list", "6", "--seed", "7")[0]
        self.assertEqual((with_trace["workload_id"], alone["workload_id"]), ("messy-n6-s7", "messy-n6-s7"))
        self.assertRegex(alone["workload_sha"], SHA_RE)
        self.assertEqual(with_trace["workload_sha"], alone["workload_sha"])
        self.assertEqual((with_trace["seed"], alone["seed"]), ("43", "7"))
        self.assertNotEqual(self.sha("--n-list", "6", "--seed", "43"), alone["workload_sha"])
        # A trace seed equal to the run seed is the run without the option.
        self.assertEqual(self.sha("--n-list", "6", "--seed", "43", "--trace-seed", "43"),
                         self.sha("--n-list", "6", "--seed", "43"))
        # Five run seeds on one trace seed: one fleet, one value.
        self.assertEqual({self.sha("--n-list", "6", "--seed", str(s), "--trace-seed", "7") for s in range(5)},
                         {alone["workload_sha"]})

    def test_fleet_of_one_agent_and_two_sizes_in_one_run(self) -> None:
        one = self.sha("--n-list", "1", "--seed", "0")
        self.assertEqual(self.sha("--n-list", "1", "--seed", "0"), one)
        rows = self.run_rows("--n-list", "1,2", "--seed", "0")
        self.assertEqual([r["workload_id"] for r in rows], ["messy-n1-s0", "messy-n2-s0"])
        self.assertEqual(rows[0]["workload_sha"], one)
        self.assertRegex(rows[1]["workload_sha"], SHA_RE)
        self.assertNotEqual(rows[1]["workload_sha"], one)

    def test_dry_run_shows_the_sha_of_the_real_run(self) -> None:
        real = self.sha("--n-list", "6", "--seed", "42")
        self.runs += 1
        r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + ["--dry-run", "--n-list", "6", "--seed", "42"])
        self.assertEqual(r["rc"], 0)
        self.assertEqual(json.loads(r["stdout"].splitlines()[-1])["row"]["workload_sha"], real)
        # A dry run on a host with no repos still passes; it has no content to hash.
        self.runs += 1
        r = run_main(messy, self.tmp / f"run{self.runs}",
                     DELTA + ["--dry-run", "--n-list", "6", "--repos-dir", str(self.tmp / "no-such-folder")])
        self.assertEqual(r["rc"], 0)
        self.assertEqual(json.loads(r["stdout"].splitlines()[-1])["row"]["workload_sha"], "")
        # A real run with no repos stops before it starts anything, as before.
        self.runs += 1
        r = run_main(messy, self.tmp / f"run{self.runs}",
                     DELTA + ["--n-list", "6", "--repos-dir", str(self.tmp / "no-such-folder")])
        self.assertIn("No cloned OSS repos", str(r["rc"]))
        self.assertEqual(r["rec"].events, [])

    def test_the_sha_covers_each_profile_and_each_first_prompt(self) -> None:
        repos = make_repos(self.tmp / "repos")
        profiles = messy.sample_messy_fleet(total_n=4, num_repos=len(repos), seed=42)
        base = messy.synthetic_workload_sha(profiles, repos, 42)
        self.assertRegex(base, SHA_RE)
        self.assertEqual(messy.synthetic_workload_sha(profiles, repos, 42), base)
        # Every field of a profile is in it, the tool steps (turns) included.
        for field in dataclasses.fields(profiles[0]):
            value = getattr(profiles[0], field.name)
            if field.name == "repo_idx":
                changed = (value + 1) % len(repos)
            elif field.name == "tier":
                changed = "sleeper" if value != "sleeper" else "simple"
            elif isinstance(value, str):
                changed = value + "x"
            else:
                changed = value + 1
            other = [dataclasses.replace(profiles[0], **{field.name: changed})] + profiles[1:]
            self.assertNotEqual(messy.synthetic_workload_sha(other, repos, 42), base, field.name)
        # The seed draws the text of the first prompt, also with equal profiles.
        self.assertNotEqual(messy.synthetic_workload_sha(profiles, repos, 43), base)
        # A change in a repo file past the 6000 characters that a dossier takes of it:
        # no first prompt changes, but a sandbox tool reads the whole file.
        path = repos[0] / "pkg" / "mod_00.py"
        path.write_text("value = 1\n" * 700, encoding="utf-8")
        long_file = messy.synthetic_workload_sha(profiles, repos, 42)
        self.assertNotEqual(long_file, base)
        path.write_text("value = 1\n" * 700 + "# tail\n", encoding="utf-8")
        self.assertNotEqual(messy.synthetic_workload_sha(profiles, repos, 42), long_file)
        # The same repos in another folder give the same value: no path is in it.
        elsewhere = make_repos(self.tmp / "elsewhere" / "deep")
        profiles2 = messy.sample_messy_fleet(total_n=4, num_repos=len(elsewhere), seed=42)
        fresh = make_repos(self.tmp / "fresh")
        self.assertEqual(messy.synthetic_workload_sha(profiles2, elsewhere, 42),
                         messy.synthetic_workload_sha(profiles2, fresh, 42))


class TestTraceFleetRowsDoNotChange(Case):
    def test_fleet_file_keeps_its_id_and_its_file_hash(self) -> None:
        file_sha = hashlib.sha256(FLEET_PATH.read_bytes()).hexdigest()[:16]
        fleet_id = json.loads(FLEET_PATH.read_text(encoding="utf-8"))["workload_id"]
        for argv in (["--seed", "42"], ["--seed", "43"], ["--seed", "43", "--trace-seed", "7"]):
            row = self.run_rows("--fleet-file", str(FLEET_PATH), *argv)[0]
            self.assertEqual((row["workload_id"], row["workload_sha"]), (fleet_id, file_sha), argv)
        # A changed repo does not reach the hash of a fleet file.

        def one_more_file(rec) -> None:
            path = self.tmp / f"run{self.runs}" / "repos" / "repo0" / "pkg" / "added.py"
            path.parent.mkdir(parents=True)
            path.write_text("def added(value):\n    return value\n", encoding="utf-8")

        row = self.run_rows("--fleet-file", str(FLEET_PATH), setup=one_more_file)[0]
        self.assertEqual((row["workload_id"], row["workload_sha"]), (fleet_id, file_sha))

    def test_scale_form_of_the_id_is_copied_as_it_is(self) -> None:
        fleet = copy.deepcopy(json.loads(FLEET_PATH.read_text(encoding="utf-8")))
        fleet["workload_id"] = "ghcp-n3-s42-0601T1400f60-scale"
        path = self.tmp / "scale.json"
        path.write_text(json.dumps(fleet), encoding="utf-8")
        row = self.run_rows("--fleet-file", str(path))[0]
        self.assertEqual(row["workload_id"], "ghcp-n3-s42-0601T1400f60-scale")
        self.assertEqual(row["workload_sha"], hashlib.sha256(path.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    unittest.main()
