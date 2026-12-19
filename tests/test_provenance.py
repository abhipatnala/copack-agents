"""copack_agents/provenance.py: the 30 common columns of a results row."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from copack_agents import leak_check, provenance as pv

REPO = Path(__file__).resolve().parent.parent
OTHER_COMMIT = "ab" * 20
PATCH_SHA = "0123456789abcdef"
CELL = {"evict": "lru", "sched": "fcfs", "offload": 1, "fleet_n": 16, "workload_id": "T4_real_prompts_n16-s42",
        "cell_extra": {"mock_io": 1, "cpu_kv_gb": 3.0}}


def clean_env(**values: str):
    """The environment with no COPACK_ variable but the ones given, and the fake host switch on."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("COPACK_") and k != "PYTHONHASHSEED"}
    base.update({"COPACK_PROVENANCE_FAKE": "1", "COPACK_LEAK_PATTERNS_FILE": ""})
    base.update(values)
    return mock.patch.dict(os.environ, base, clear=True)


class TreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        # git must not find a clone above the temporary folder and take its commit.
        ceiling = mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": str(self.tmp)})
        ceiling.start()
        self.addCleanup(ceiling.stop)

    def git(self, repo: Path, *args: str) -> str:
        cmd = ["git", "-C", str(repo), "-c", "user.name=tester",
               "-c", "user.email=tester@users.noreply.github.com", *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

    def make_clone(self, name: str = "clone") -> Path:
        repo = self.tmp / name
        repo.mkdir()
        self.git(repo, "init", "-q")
        (repo / "run.sh").write_text("OUT=results\n", encoding="utf-8")
        self.git(repo, "add", "run.sh")
        self.git(repo, "commit", "-q", "-m", "first")
        return repo

    def make_tree_without_git(self) -> Path:
        tree = self.tmp / "kit"
        tree.mkdir()
        (tree / "run.sh").write_text("OUT=results\n", encoding="utf-8")
        return tree


class CommonColumnsTest(TreeCase):
    def test_thirty_columns_in_contract_order_with_valid_values(self) -> None:
        repo = self.make_clone()
        with clean_env(PYTHONHASHSEED="0"):
            row = pv.provenance("kv_sim", 42, CELL, server="kv_sim", server_version="0.0.1",
                                model="qwen25_7b_a100", repo_dir=repo)
        self.assertEqual(tuple(row), pv.COMMON_COLUMNS)
        self.assertEqual(len(pv.COMMON_COLUMNS), 30)
        self.assertEqual(row["schema"], "copack-results/1")
        self.assertRegex(row["run_id"], r"^kv_sim-[0-9a-f]{16}$")
        self.assertEqual(row["experiment_id"], "DRY")
        self.assertEqual(row["commit"], self.git(repo, "rev-parse", "HEAD").strip())
        self.assertEqual((row["dirty"], row["patch_sha"]), (0, ""))
        self.assertEqual((row["kernel"], row["host_class"], row["instance_type"], row["gpu_class"]),
                         ("0.0.0-test", "test", "test.none", "none"))
        self.assertEqual((row["seed"], row["hash_seed"]), (42, "0"))
        self.assertRegex(row["start_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(row["cell_extra"], "cpu_kv_gb=3.0;mock_io=1")
        self.assertEqual((row["io_gate"], row["offload"], row["enforce_eager"], row["fleet_n"]), (0, 1, 0, 16))
        leak_check.check_row(row)

    def test_host_labels_come_from_the_environment_and_are_checked(self) -> None:
        repo = self.make_clone()
        labels = {"COPACK_PROVENANCE_FAKE": "0", "COPACK_HOST_CLASS": "metal", "COPACK_INSTANCE_TYPE": "g6.2xlarge",
                  "COPACK_GPU_CLASS": "L4-24GB"}
        with clean_env(**labels), mock.patch("platform.release", return_value="6.8.0-generic"):
            row = pv.provenance("messy", 1, {}, repo_dir=repo)
            self.assertEqual((row["host_class"], row["instance_type"], row["gpu_class"], row["kernel"]),
                             ("metal", "g6.2xlarge", "L4-24GB", "6.8.0-generic"))
            self.assertEqual(row["hash_seed"], "random")
        with clean_env(**{**labels, "COPACK_HOST_CLASS": "/mnt/nvme/host"}), \
                mock.patch("platform.release", return_value="6.8.0-generic"), \
                self.assertRaises(leak_check.LeakRuleError):
            pv.provenance("messy", 1, {}, repo_dir=repo)
        with clean_env(COPACK_PROVENANCE_FAKE="yes"), self.assertRaises(ValueError):
            pv.provenance("messy", 1, {}, repo_dir=repo)

    def test_cell_values_are_checked(self) -> None:
        repo = self.make_clone()
        bad_cells = (
            {"sched": "edf"}, {"admit_order": "lifo"}, {"sandbox_runtime": "docker"}, {"evict": "LRU"},
            {"evict": "lru", "offload": 0}, {"cell_extra": {"Bad": 1}}, {"cell_extra": {"a": "x;y"}},
            {"cell_extra": {"a": ""}},
        )
        with clean_env():
            for cell in bad_cells:
                with self.subTest(cell=cell), self.assertRaises(pv.ProvenanceError):
                    pv.provenance("messy", 1, cell, repo_dir=repo)
            with self.assertRaises(pv.ProvenanceError):
                pv.provenance("other", 1, {}, repo_dir=repo)
            with self.assertRaises(pv.ProvenanceError):
                pv.provenance("messy", 1, {}, server="sglang", repo_dir=repo)

    def test_eager_switch(self) -> None:
        repo = self.make_clone()
        cases = (("vllm", {}, 1), ("vllm", {"COPACK_ENFORCE_EAGER": "1"}, 1), ("vllm", {"COPACK_ENFORCE_EAGER": "0"}, 0),
                 ("vllm", {"COPACK_ENFORCE_EAGER": ""}, 1), ("none", {"COPACK_ENFORCE_EAGER": "1"}, 0))
        for server, values, want in cases:
            with self.subTest(server=server, values=values), clean_env(**values):
                self.assertEqual(pv.provenance("messy", 1, {}, server=server, repo_dir=repo)["enforce_eager"], want)
        with clean_env(COPACK_ENFORCE_EAGER="true"), self.assertRaises(ValueError):
            pv.provenance("messy", 1, {}, server="vllm", repo_dir=repo)


class ExperimentIdTest(TreeCase):
    def test_form_and_default(self) -> None:
        with clean_env():
            self.assertEqual(pv.experiment_id(), "DRY")
        for exp in ("OLD", "E01", "E11a"):
            with clean_env(COPACK_EXPERIMENT_ID=exp):
                self.assertEqual(pv.experiment_id(), exp)
        for bad in ("E1", "e01", "E001", "E01\n", "E-KV-1a", "dry", "E01ab"):
            with self.subTest(bad=bad), clean_env(COPACK_EXPERIMENT_ID=bad), self.assertRaises(pv.ProvenanceError):
                pv.experiment_id()

    def test_a_planned_id_needs_the_pattern_file(self) -> None:
        repo = self.make_clone()
        with clean_env(COPACK_EXPERIMENT_ID="E01"), self.assertRaises(leak_check.LeakRuleError):
            pv.provenance("messy", 1, {}, repo_dir=repo)
        empty = self.tmp / "patterns.txt"
        empty.write_text("", encoding="utf-8")
        with clean_env(COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE=str(empty)):
            self.assertEqual(pv.provenance("messy", 1, {}, repo_dir=repo)["experiment_id"], "E01")


class SourceStateTest(TreeCase):
    def test_a_dirty_clone_has_a_patch_hash_and_its_diff_is_checked(self) -> None:
        repo = self.make_clone()
        (repo / "run.sh").write_text("OUT=results\nN=48\n", encoding="utf-8")
        with clean_env():
            state = pv.source_state(repo)
            row = pv.provenance("messy", 1, {}, repo_dir=repo)
        self.assertEqual(state.route, "git")
        self.assertIn("+N=48", state.diff)
        self.assertEqual(state.patch_sha, hashlib.sha256(state.diff.encode("utf-8")).hexdigest()[:16])
        self.assertEqual((row["dirty"], row["patch_sha"]), (1, state.patch_sha))
        (repo / "run.sh").write_text("OUT=/mnt/nvme/out\n", encoding="utf-8")
        with clean_env(), self.assertRaises(leak_check.LeakRuleError) as ctx:
            pv.provenance("messy", 1, {}, repo_dir=repo)
        self.assertIn("dirty tree's diff", str(ctx.exception))

    def test_a_tree_without_git_takes_commit_and_patch_hash_from_the_environment(self) -> None:
        tree = self.make_tree_without_git()
        with clean_env(COPACK_COMMIT=OTHER_COMMIT):
            state = pv.source_state(tree)
            row = pv.provenance("density", 7, {}, repo_dir=tree)
        self.assertEqual((state.commit, state.patch_sha, state.diff, state.route), (OTHER_COMMIT, "", "", "env"))
        self.assertEqual((row["commit"], row["dirty"], row["patch_sha"]), (OTHER_COMMIT, 0, ""))
        with clean_env(COPACK_COMMIT=OTHER_COMMIT, COPACK_PATCH_SHA=PATCH_SHA):
            row = pv.provenance("density", 7, {}, repo_dir=tree)
        self.assertEqual((row["commit"], row["dirty"], row["patch_sha"]), (OTHER_COMMIT, 1, PATCH_SHA))
        with clean_env(COPACK_COMMIT=OTHER_COMMIT, COPACK_PATCH_SHA=""):
            self.assertEqual(pv.provenance("density", 7, {}, repo_dir=tree)["dirty"], 0)

    def test_both_routes_failing_stops_and_the_message_holds_no_path(self) -> None:
        tree = self.make_tree_without_git()
        for values in ({}, {"COPACK_PATCH_SHA": PATCH_SHA}):
            with self.subTest(values=values), clean_env(**values), self.assertRaises(pv.ProvenanceError) as ctx:
                pv.source_state(tree)
            self.assertIn("COPACK_COMMIT", str(ctx.exception))
            self.assertNotIn(str(tree), str(ctx.exception))

    def test_both_routes_present_must_agree(self) -> None:
        repo = self.make_clone()
        head = self.git(repo, "rev-parse", "HEAD").strip()
        with clean_env(COPACK_COMMIT=head, COPACK_PATCH_SHA=""):
            self.assertEqual(pv.source_state(repo).route, "git")
        with clean_env(COPACK_COMMIT=OTHER_COMMIT), self.assertRaises(pv.ProvenanceError) as ctx:
            pv.source_state(repo)
        self.assertIn("differ", str(ctx.exception))
        with clean_env(COPACK_COMMIT=head, COPACK_PATCH_SHA=PATCH_SHA), self.assertRaises(pv.ProvenanceError):
            pv.source_state(repo)  # the clone is clean, the variable says dirty
        (repo / "run.sh").write_text("OUT=results\nN=48\n", encoding="utf-8")
        with clean_env(COPACK_PATCH_SHA=""), self.assertRaises(pv.ProvenanceError):
            pv.source_state(repo)  # the clone is dirty, the variable says clean
        with clean_env():
            sha = pv.source_state(repo).patch_sha
        with clean_env(COPACK_COMMIT=head, COPACK_PATCH_SHA=sha):
            self.assertEqual(pv.source_state(repo).patch_sha, sha)

    def test_badly_formed_variables_are_refused(self) -> None:
        tree = self.make_tree_without_git()
        for values in ({"COPACK_COMMIT": "abc123"}, {"COPACK_COMMIT": OTHER_COMMIT.upper()},
                       {"COPACK_COMMIT": OTHER_COMMIT, "COPACK_PATCH_SHA": "xyz"}):
            with self.subTest(values=values), clean_env(**values), self.assertRaises(pv.ProvenanceError):
                pv.source_state(tree)


class OperatorGitSettingsTest(TreeCase):
    """The diff of a dirty clone must not depend on the git settings of the operator.

    Each clone here has its own git config, so no setting of this host is touched.
    """

    def script(self, name: str, text: str) -> Path:
        p = self.tmp / name
        p.write_text(text, encoding="utf-8")
        p.chmod(0o755)
        return p

    def test_a_coloured_diff_is_still_checked(self) -> None:
        for key in ("color.diff", "color.ui"):
            with self.subTest(key=key):
                repo = self.make_clone(key.replace(".", "-"))
                self.git(repo, "config", key, "always")
                (repo / "run.sh").write_text("OUT=/mnt/nvme/out\n", encoding="utf-8")
                plain = self.git(repo, "-c", f"{key}=false", *pv.GIT_DIFF_COMMAND, "HEAD")
                with clean_env():
                    state = pv.source_state(repo)
                    self.assertNotIn("\x1b", state.diff)
                    self.assertEqual(state.diff, plain)
                    self.assertEqual(state.patch_sha, hashlib.sha256(plain.encode("utf-8")).hexdigest()[:16])
                    with self.assertRaises(leak_check.LeakRuleError) as ctx:
                        pv.provenance("messy", 1, {}, repo_dir=repo)
                self.assertIn("dirty tree's diff", str(ctx.exception))

    def test_an_external_diff_program_cannot_hide_a_change(self) -> None:
        repo = self.make_clone()
        self.git(repo, "config", "diff.external", str(self.script("silent-diff.sh", "#!/bin/sh\nexit 0\n")))
        (repo / "run.sh").write_text("OUT=results\nN=48\n", encoding="utf-8")
        with clean_env():
            state = pv.source_state(repo)
        self.assertEqual(state.dirty, 1)
        self.assertIn("+N=48", state.diff)

    def test_a_text_conversion_cannot_hide_a_change(self) -> None:
        repo = self.make_clone()
        self.git(repo, "config", "diff.hide.textconv", str(self.script("same-text.sh", "#!/bin/sh\necho same\n")))
        info = repo / ".git" / "info"
        info.mkdir(exist_ok=True)
        (info / "attributes").write_text("*.sh diff=hide\n", encoding="utf-8")
        (repo / "run.sh").write_text("OUT=results\nN=48\n", encoding="utf-8")
        with clean_env():
            state = pv.source_state(repo)
        self.assertEqual(state.dirty, 1)
        self.assertIn("+N=48", state.diff)

    def test_a_tree_inside_another_clone_does_not_take_that_clone_s_commit(self) -> None:
        outer = self.make_clone()
        outer_head = self.git(outer, "rev-parse", "HEAD").strip()
        kit = outer / "kit"
        kit.mkdir()
        (kit / "run.sh").write_text("OUT=results\n", encoding="utf-8")
        with clean_env(), self.assertRaises(pv.ProvenanceError) as ctx:
            pv.source_state(kit)
        message = str(ctx.exception)
        self.assertIn("COPACK_COMMIT", message)
        self.assertIn("COPACK_PATCH_SHA", message)
        self.assertNotIn("\n", message)  # one line for the operator, with no path in it
        self.assertNotIn(str(self.tmp), message)
        self.assertNotIn(outer_head, message)
        with clean_env(COPACK_COMMIT=OTHER_COMMIT, COPACK_PATCH_SHA=PATCH_SHA):
            state = pv.source_state(kit)
        self.assertEqual((state.commit, state.patch_sha, state.route), (OTHER_COMMIT, PATCH_SHA, "env"))
        with clean_env():
            self.assertEqual((pv.source_state(outer).commit, pv.source_state(outer).route), (outer_head, "git"))


class CallerGitStateTest(TreeCase):
    """The commit, the dirty flag and the patch hash say what code ran, whatever the caller's git state is."""

    LONG = "".join(f"line {i}\n" for i in range(1, 41))

    def long_clone(self, name: str) -> Path:
        """A clone with one file of 40 lines, and a change at two places that are 17 lines apart."""
        repo = self.tmp / name
        repo.mkdir()
        self.git(repo, "init", "-q")
        (repo / "tool.py").write_text(self.LONG, encoding="utf-8")
        self.git(repo, "add", "tool.py")
        self.git(repo, "commit", "-q", "-m", "first")
        (repo / "tool.py").write_text(self.LONG.replace("line 3\n", "line three\n").replace("line 20\n", "line twenty\n"),
                                      encoding="utf-8")
        return repo

    def other_clone(self) -> Path:
        other = self.make_clone("other")
        (other / "run.sh").write_text("OUT=results\nOTHER=1\n", encoding="utf-8")
        self.git(other, "commit", "-q", "-a", "-m", "second")
        (other / "run.sh").write_text("OUT=results\nOTHER=2\n", encoding="utf-8")
        return other

    def test_git_variables_of_the_caller_do_not_change_the_answer(self) -> None:
        repo = self.long_clone("clone")
        other = self.other_clone()
        head = self.git(repo, "rev-parse", "HEAD").strip()
        with clean_env():
            want = pv.source_state(repo)
        self.assertEqual((want.commit, want.dirty, want.route), (head, 1, "git"))
        cases = {
            "GIT_DIR": {"GIT_DIR": str(other / ".git")},
            "GIT_WORK_TREE": {"GIT_WORK_TREE": str(other)},
            "GIT_DIR and GIT_WORK_TREE": {"GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(other)},
            "GIT_INDEX_FILE": {"GIT_INDEX_FILE": str(other / ".git" / "index")},
            "GIT_DIFF_OPTS": {"GIT_DIFF_OPTS": "--unified=0"},
            "GIT_CONFIG_COUNT": {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "diff.noprefix",
                                 "GIT_CONFIG_VALUE_0": "true"},
            "GIT_COMMON_DIR": {"GIT_COMMON_DIR": str(other / ".git")},
            "GIT_OBJECT_DIRECTORY": {"GIT_OBJECT_DIRECTORY": str(other / ".git" / "objects")},
            "GIT_NAMESPACE": {"GIT_NAMESPACE": "elsewhere"},
            "GIT_CONFIG_PARAMETERS": {"GIT_CONFIG_PARAMETERS": "'diff.noprefix=true'"},
            "GIT_EXTERNAL_DIFF": {"GIT_EXTERNAL_DIFF": "true"},
        }
        for name, values in cases.items():
            with self.subTest(variable=name), clean_env(**values):
                got = pv.source_state(repo)
                self.assertEqual((got.commit, got.dirty, got.patch_sha, got.route),
                                 (want.commit, want.dirty, want.patch_sha, want.route))

    def test_one_change_gives_one_patch_hash_under_any_git_setting(self) -> None:
        with clean_env():
            want = pv.source_state(self.long_clone("plain"))
        self.assertEqual(want.diff.count("\n@@ "), 2)
        settings = (("diff.context", "7"), ("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true"),
                    ("core.abbrev", "12"), ("diff.interHunkContext", "20"), ("diff.algorithm", "patience"),
                    ("diff.renames", "copies"), ("diff.indentHeuristic", "false"), ("core.quotePath", "false"),
                    ("diff.ignoreSubmodules", "all"), ("diff.submodule", "log"), ("diff.relative", "true"),
                    ("diff.wsErrorHighlight", "all"), ("diff.colorMoved", "zebra"), ("color.ui", "always"))
        for n, (key, value) in enumerate(settings):
            with self.subTest(setting=key):
                repo = self.long_clone(f"set{n}")
                self.git(repo, "config", key, value)
                with clean_env():
                    got = pv.source_state(repo)
                self.assertEqual(got.patch_sha, want.patch_sha)
                self.assertEqual(got.diff, want.diff)

    def test_a_rename_and_a_name_outside_ascii_give_one_patch_hash(self) -> None:
        hashes = set()
        for n, (key, value) in enumerate((("diff.renames", "true"), ("diff.renames", "false"),
                                          ("core.quotePath", "false"), ("core.quotePath", "true"))):
            repo = self.long_clone(f"name{n}")
            (repo / "caf\u00e9.sh").write_text("N=1\n", encoding="utf-8")
            self.git(repo, "add", "caf\u00e9.sh")
            self.git(repo, "commit", "-q", "-m", "second")
            (repo / "caf\u00e9.sh").write_text("N=2\n", encoding="utf-8")
            self.git(repo, "mv", "tool.py", "moved.py")
            self.git(repo, "config", key, value)
            with clean_env():
                hashes.add(pv.source_state(repo).patch_sha)
        self.assertEqual(len(hashes), 1)

    def test_a_tracked_file_that_git_was_told_not_to_look_at_stops_the_run(self) -> None:
        for mark in ("--assume-unchanged", "--skip-worktree"):
            with self.subTest(mark=mark):
                repo = self.make_clone(mark.strip("-"))
                self.git(repo, "update-index", mark, "run.sh")
                for text in ("OUT=results\n", "OUT=results\nN=48\n"):  # the mark alone stops, changed or not
                    (repo / "run.sh").write_text(text, encoding="utf-8")
                    with clean_env(), self.assertRaises(pv.ProvenanceError) as ctx:
                        pv.source_state(repo)
                    self.assertIn("assume-unchanged or skip-worktree", str(ctx.exception))
                    self.assertNotIn(str(self.tmp), str(ctx.exception))
                with clean_env(COPACK_COMMIT=OTHER_COMMIT), self.assertRaises(pv.ProvenanceError):
                    pv.provenance("messy", 1, {}, repo_dir=repo)  # the other route does not take over

    def test_a_code_file_that_git_does_not_track_makes_the_tree_dirty(self) -> None:
        repo = self.make_clone()
        (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
        self.git(repo, "add", ".gitignore")
        self.git(repo, "commit", "-q", "-m", "ignore")
        for folder in ("benchmarks", "copack_agents", "scripts", "csrc", "notes"):
            (repo / folder).mkdir()
        (repo / "benchmarks" / "__pycache__").mkdir()
        (repo / "benchmarks" / "__pycache__" / "x.pyc").write_bytes(b"\x00\x01")
        (repo / "notes" / "todo.txt").write_text("later\n", encoding="utf-8")
        (repo / "top.py").write_text("X = 0\n", encoding="utf-8")
        with clean_env():
            self.assertEqual(pv.source_state(repo).dirty, 0)  # ignored by a tracked rule, or not a code folder
        hashes = set()
        for folder in ("benchmarks", "copack_agents", "scripts", "csrc"):
            with self.subTest(folder=folder):
                new = repo / folder / "new_probe.py"
                new.write_text("X = 1\n", encoding="utf-8")
                with clean_env():
                    state = pv.source_state(repo)
                    row = pv.provenance("messy", 1, {}, repo_dir=repo)
                self.assertEqual((state.dirty, row["dirty"], row["patch_sha"]), (1, 1, state.patch_sha))
                self.assertIn(f"+++ b/{folder}/new_probe.py\n", state.diff)
                self.assertIn("\n+X = 1\n", state.diff)
                hashes.add(state.patch_sha)
                new.write_text("X = 2\n", encoding="utf-8")
                with clean_env():
                    hashes.add(pv.source_state(repo).patch_sha)
                new.unlink()
        self.assertEqual(len(hashes), 8)  # the name and the text are both in the patch hash

    def test_the_operators_own_ignore_rules_do_not_hide_a_code_file(self) -> None:
        repo = self.make_clone()
        (repo / "benchmarks").mkdir()
        (repo / "benchmarks" / "new_probe.py").write_text("X = 1\n", encoding="utf-8")
        (repo / ".git" / "info").mkdir(exist_ok=True)
        (repo / ".git" / "info" / "exclude").write_text("*.py\n", encoding="utf-8")
        mine = self.tmp / "my-ignore"
        mine.write_text("benchmarks/\n", encoding="utf-8")
        self.git(repo, "config", "core.excludesFile", str(mine))
        with clean_env():
            self.assertEqual(pv.source_state(repo).dirty, 1)
        (repo / "benchmarks" / "new_probe.py").unlink()
        (repo / "benchmarks" / ".gitignore").write_text("*\n", encoding="utf-8")  # not tracked, hides itself
        with clean_env():
            state = pv.source_state(repo)
        self.assertEqual(state.dirty, 1)
        self.assertIn("+++ b/benchmarks/.gitignore\n", state.diff)

    def test_an_untracked_code_file_stops_a_planned_run_and_its_text_is_checked(self) -> None:
        repo = self.make_clone()
        (repo / "scripts").mkdir()
        new = repo / "scripts" / "new_step.sh"
        new.write_text("N=48\n", encoding="utf-8")
        empty = self.tmp / "patterns.txt"
        empty.write_text("", encoding="utf-8")
        planned = {"COPACK_EXPERIMENT_ID": "E01", "COPACK_LEAK_PATTERNS_FILE": str(empty)}
        with clean_env(**planned), self.assertRaises(pv.ProvenanceError) as ctx:
            pv.provenance("messy", 1, {}, repo_dir=repo)
        self.assertIn("1 file(s)", str(ctx.exception))
        self.assertIn("not tracked", str(ctx.exception))
        self.assertNotIn(str(self.tmp), str(ctx.exception))
        # The stop names the git command that lists such files, and the command finds this one.
        hint = "git ls-files --others --exclude-per-directory=.gitignore -- copack_agents benchmarks scripts csrc"
        self.assertTrue(str(ctx.exception).endswith(hint), str(ctx.exception))
        self.assertNotIn("new_step.sh", str(ctx.exception))
        self.assertEqual(self.git(repo, *hint.split()[1:]).split(), ["scripts/new_step.sh"])
        for exp in ("DRY", "OLD"):
            with clean_env(COPACK_EXPERIMENT_ID=exp):
                self.assertEqual(pv.provenance("messy", 1, {}, repo_dir=repo)["dirty"], 1)
        new.write_text("OUT=/opt/site/out\n", encoding="utf-8")
        with clean_env(), self.assertRaises(leak_check.LeakRuleError):
            pv.provenance("messy", 1, {}, repo_dir=repo)
        new.unlink()
        odd = repo / "scripts" / "@".join(("run a", "b.sh"))  # a name that the leak rule refuses
        odd.write_text("N=48\n", encoding="utf-8")
        with clean_env(), self.assertRaises(leak_check.LeakRuleError):
            pv.provenance("messy", 1, {}, repo_dir=repo)  # the name of the new file is new text too
        odd.unlink()
        with clean_env(**planned):
            self.assertEqual(pv.provenance("messy", 1, {}, repo_dir=repo)["dirty"], 0)
        # Once git tracks the file, a planned run goes on: the file is in the diff against HEAD.
        new.write_text("N=48\n", encoding="utf-8")
        self.git(repo, "add", "scripts/new_step.sh")
        with clean_env(**planned):
            row = pv.provenance("messy", 1, {}, repo_dir=repo)
        self.assertEqual(row["dirty"], 1)

    def test_a_change_that_is_not_utf8_stops_with_one_plain_line(self) -> None:
        repo = self.make_clone()
        head = self.git(repo, "rev-parse", "HEAD").strip()
        (repo / "run.sh").write_bytes(b"OUT=results\nNAME=caf\xe9\n")
        for values in ({}, {"COPACK_COMMIT": head}):
            with self.subTest(values=bool(values)), clean_env(**values), self.assertRaises(pv.ProvenanceError) as ctx:
                pv.source_state(repo)
            self.assertIn("not UTF-8", str(ctx.exception))
            self.assertNotIn("\n", str(ctx.exception))
            self.assertIsNone(ctx.exception.__cause__)

    def test_a_subfolder_of_a_clone_is_not_called_another_clone(self) -> None:
        repo = self.make_clone()
        (repo / "sub").mkdir()
        with clean_env(), self.assertRaises(pv.ProvenanceError) as ctx:
            pv.source_state(repo / "sub")
        self.assertIn("the folder is not the top of its own clone", str(ctx.exception))
        self.assertNotIn("another clone", str(ctx.exception))


class RawDirTest(TreeCase):
    """The folder for raw logs is never results/ of the repo or a folder inside it."""

    def setUp(self) -> None:
        super().setUp()
        self.repo = Path(os.path.realpath(self.tmp)) / "repo"
        (self.repo / "results").mkdir(parents=True)

    def test_default_and_given_folders(self) -> None:
        outside = self.repo.parent / "raw-out"
        with clean_env():
            self.assertEqual(pv.raw_dir("E11a", self.repo), self.repo / "raw" / "runs" / "E11a")
            self.assertEqual(pv.raw_dir(repo_dir=self.repo), self.repo / "raw" / "runs" / "DRY")
        with clean_env(COPACK_RAW_DIR="logs/raw", COPACK_EXPERIMENT_ID="OLD"):
            self.assertEqual(pv.raw_dir(repo_dir=self.repo), self.repo / "logs" / "raw" / "runs" / "OLD")
        with clean_env(COPACK_RAW_DIR=str(outside)):
            self.assertEqual(pv.raw_dir("DRY", self.repo), outside / "runs" / "DRY")
        with clean_env(COPACK_RAW_DIR=""):
            self.assertEqual(pv.raw_dir("DRY", self.repo), self.repo / "raw" / "runs" / "DRY")
        with clean_env(), self.assertRaises(pv.ProvenanceError):
            pv.raw_dir("E-KV-1a", self.repo)
        self.assertEqual(sorted(p.name for p in self.repo.iterdir()), ["results"])  # nothing was made

    def test_results_and_folders_inside_it_are_refused(self) -> None:
        for bad in ("results", "results/", "./results", "results/raw", "raw/../results/x", str(self.repo / "results")):
            with self.subTest(bad=bad), clean_env(COPACK_RAW_DIR=bad), self.assertRaises(pv.ProvenanceError) as ctx:
                pv.raw_dir("DRY", self.repo)
            self.assertIn("COPACK_RAW_DIR must not be results/", str(ctx.exception))

    def test_a_link_into_results_is_refused(self) -> None:
        (self.repo / "link").symlink_to(self.repo / "results")
        (self.repo / "rawx").mkdir()
        (self.repo / "rawx" / "runs").symlink_to(self.repo / "results" / "deep")
        for bad in ("link", str(self.repo / "link"), "rawx"):
            with self.subTest(bad=bad), clean_env(COPACK_RAW_DIR=bad), self.assertRaises(pv.ProvenanceError):
                pv.raw_dir("DRY", self.repo)

    def test_the_check_does_not_depend_on_the_working_folder(self) -> None:
        elsewhere = self.repo.parent / "elsewhere"
        elsewhere.mkdir()
        before = os.getcwd()
        os.chdir(elsewhere)
        try:
            with clean_env():
                self.assertEqual(pv.raw_dir("DRY", self.repo), self.repo / "raw" / "runs" / "DRY")
            with clean_env(COPACK_RAW_DIR="results/x"), self.assertRaises(pv.ProvenanceError):
                pv.raw_dir("DRY", self.repo)
        finally:
            os.chdir(before)

    def test_a_raw_folder_in_any_results_folder_is_refused(self) -> None:
        elsewhere = self.repo.parent / "elsewhere"
        (elsewhere / "results").mkdir(parents=True)
        data = self.repo.parent / "data"
        (data / "raw").mkdir(parents=True)
        linked = self.repo.parent / "linked"
        linked.mkdir()
        (linked / "results").symlink_to(data)
        before = os.getcwd()
        try:
            for cwd in (elsewhere, self.repo):
                os.chdir(cwd)
                for bad in (elsewhere / "results" / "raw", elsewhere / "results", self.repo.parent / "x" / "results" / "y"):
                    with self.subTest(cwd=cwd.name, bad=str(bad.relative_to(self.repo.parent))), \
                            clean_env(COPACK_RAW_DIR=str(bad)), self.assertRaises(pv.ProvenanceError):
                        pv.raw_dir("DRY", self.repo)
            # results/ of the working folder is a link: a raw folder in its target is refused from there only.
            os.chdir(linked)
            with clean_env(COPACK_RAW_DIR=str(data / "raw")), self.assertRaises(pv.ProvenanceError):
                pv.raw_dir("DRY", self.repo)
            os.chdir(self.repo)
            with clean_env(COPACK_RAW_DIR=str(data / "raw")):
                self.assertEqual(pv.raw_dir("DRY", self.repo), data / "raw" / "runs" / "DRY")
        finally:
            os.chdir(before)

    def test_the_answer_is_the_resolved_path(self) -> None:
        outside = self.repo.parent / "raw-out"
        (self.repo / "to-out").symlink_to(outside)
        for value, want in (("to-out", outside), ("../raw-out", outside), ("raw/./a/../b", self.repo / "raw" / "b"),
                            ("//" + str(outside).lstrip("/"), outside), (".", self.repo)):
            with self.subTest(value=value), clean_env(COPACK_RAW_DIR=value):
                self.assertEqual(str(pv.raw_dir("DRY", self.repo)), str(want / "runs" / "DRY"))

    def test_a_row_is_not_built_when_the_raw_folder_is_refused(self) -> None:
        repo = self.make_clone()
        with clean_env(COPACK_RAW_DIR="results/raw"), self.assertRaises(pv.ProvenanceError) as ctx:
            pv.provenance("messy", 1, {}, repo_dir=repo)
        self.assertIn("COPACK_RAW_DIR", str(ctx.exception))
        with clean_env(COPACK_RAW_DIR="raw"):
            pv.provenance("messy", 1, {}, repo_dir=repo)


class BlockTest(TreeCase):
    def test_option_wins_over_the_variable_and_neither_means_no_key(self) -> None:
        repo = self.make_clone()
        with clean_env():
            self.assertIsNone(pv.block_number())
            self.assertEqual(pv.provenance("messy", 1, {"cell_extra": {"a": 1}}, repo_dir=repo)["cell_extra"], "a=1")
        with clean_env(COPACK_BLOCK="3"):
            self.assertEqual(pv.block_number(), 3)
            self.assertEqual(pv.block_number(5), 5)
            row = pv.provenance("messy", 1, {"cell_extra": {"swap_gb": 96, "a": 1}}, repo_dir=repo)
            self.assertEqual(row["cell_extra"], "a=1;block=3;swap_gb=96")
            row = pv.provenance("messy", 1, {}, repo_dir=repo, block=2)
            self.assertEqual(row["cell_extra"], "block=2")

    def test_a_block_is_an_integer_of_one_or_more(self) -> None:
        for bad in ("0", "-1", "1.5", "x", "01", " 2"):
            with self.subTest(bad=bad), clean_env(COPACK_BLOCK=bad), self.assertRaises(pv.ProvenanceError):
                pv.block_number()
        for bad in (0, -1, True, 1.0):
            with self.subTest(bad=bad), clean_env(), self.assertRaises(pv.ProvenanceError):
                pv.block_number(bad)  # type: ignore[arg-type]


class SeedAndHeaderTest(TreeCase):
    def test_agent_stream_is_the_same_in_every_process(self) -> None:
        code = ("from copack_agents.provenance import agent_rng; "
                "print(agent_rng(42, 'a0007').random(), agent_rng(42, 'a0007', 'tools').random())")
        outs = set()
        for hash_seed in ("0", "1", "random"):
            env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(REPO))
            outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                    check=True).stdout)
        self.assertEqual(len(outs), 1)
        first, second = outs.pop().split()
        self.assertNotEqual(first, second)
        self.assertNotEqual(pv.agent_rng(42, "a0007").random(), pv.agent_rng(43, "a0007").random())
        self.assertNotEqual(pv.agent_rng(42, "a0007").random(), pv.agent_rng(42, "a0008").random())

    def test_a_file_with_another_header_stops_the_run(self) -> None:
        out = self.tmp / "rows.csv"
        fields = [*pv.COMMON_COLUMNS, "makespan_s"]
        self.assertIs(pv.check_header(out, fields), False)
        out.write_text(",".join(fields) + "\n", encoding="utf-8")
        self.assertIs(pv.check_header(out, fields), True)
        with self.assertRaises(pv.ProvenanceError) as ctx:
            pv.check_header(out, [*fields, "ttft_p50_ms"])
        self.assertNotIn(str(self.tmp), str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
