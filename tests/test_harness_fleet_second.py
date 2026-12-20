"""Tests for the second fixes of the fleet harness.

The saved diff: a diff that the check cannot read is never saved and never
passes. The tests use the real git on a small repo that each test makes in a
temporary folder, with its own git config. They never read or change the
config of the repo they run in, and they need none of its history.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import run_main, run_script_on_stubs, script_text_at

DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
# The line that the uncommitted change adds: a path, as an edit on a benchmark host often holds.
ADDED = 'ROOT = "/opt/models/q"'


class TinyRepo:
    """A git repo with one commit and one uncommitted added line, in a temporary folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "tiny"
        self.repo.mkdir()
        # No global or system git config, and no git variable of the caller.
        self.env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("GIT_")
        }
        self.env.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "HOME": str(root)})
        self.git("init", "-q")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test.invalid")
        self.git("config", "commit.gpgsign", "false")
        (self.repo / "notes.txt").write_text("one\n", encoding="utf-8")
        self.git("add", "notes.txt")
        self.git("commit", "-q", "-m", "first")
        (self.repo / "notes.txt").write_text("one\n" + ADDED + "\n", encoding="utf-8")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), *args], capture_output=True, text=True, check=True, env=self.env
        ).stdout

    def state(self) -> dict:
        """The harness's real git_state() on this repo, under this repo's environment."""
        real = getattr(messy, "_hf_real_git_state", messy.git_state)
        saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(self.env)
        try:
            return real(self.repo)
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def program(self, name: str, body: str) -> Path:
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        path.chmod(0o755)
        return path


class TestSavedDiffIsPlainText(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_second_")
        self.tmp = Path(self._tmp.name)
        self.tiny = TinyRepo(self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def assert_plain_and_refused(self, state: dict) -> None:
        diff = state["diff"]
        self.assertEqual(state["dirty"], 1)
        self.assertNotIn("\x1b", diff, "no colour code in the diff")
        self.assertIn("\n@@ ", diff)
        self.assertIn("\n+" + ADDED + "\n", diff)
        with self.assertRaises(ValueError) as ctx:
            messy.check_diff_leaks(diff)
        self.assertIn("of the dirty tree's diff matches the leak pattern " + messy.PATH_RULE, str(ctx.exception))

    def test_git_defaults(self) -> None:
        self.assert_plain_and_refused(self.tiny.state())

    def test_colour_always_in_the_git_config(self) -> None:
        self.tiny.git("config", "color.diff", "always")
        self.tiny.git("config", "color.ui", "always")
        self.assertIn("\x1b", self.tiny.git("diff", "HEAD"), "the config colours a plain `git diff`")
        self.assert_plain_and_refused(self.tiny.state())

    def test_external_diff_program_in_the_git_config(self) -> None:
        program = self.tiny.program("extdiff.sh", "echo external diff ran for $1")
        self.tiny.git("config", "diff.external", str(program))
        self.assertIn("external diff ran", self.tiny.git("diff", "HEAD"))
        self.assert_plain_and_refused(self.tiny.state())

    def test_external_diff_program_in_the_environment(self) -> None:
        program = self.tiny.program("extdiff.sh", "echo external diff ran for $1")
        self.tiny.env["GIT_EXTERNAL_DIFF"] = str(program)
        self.assertIn("external diff ran", self.tiny.git("diff", "HEAD"))
        self.assert_plain_and_refused(self.tiny.state())

    def test_text_conversion_in_the_git_config(self) -> None:
        # A converter that prints the same text for every version hides the change from a plain `git diff`.
        program = self.tiny.program("conv.sh", "echo converted")
        self.tiny.git("config", "diff.hide.textconv", str(program))
        (self.tiny.repo / ".git" / "info" / "attributes").write_text("*.txt diff=hide\n", encoding="utf-8")
        self.assertEqual(self.tiny.git("diff", "HEAD"), "")
        self.assert_plain_and_refused(self.tiny.state())

    def test_run_with_coloured_git_stops_before_it_starts(self) -> None:
        self.tiny.git("config", "color.diff", "always")
        self.tiny.git("config", "color.ui", "always")

        def use_tiny(rec) -> None:
            messy.git_state = lambda repo_dir=None: self.tiny.state()

        out = self.tmp / "res" / "m.csv"
        r = run_main(messy, self.tmp, DELTA + ["--n-list", "2", "--out-csv", str(out)], setup=use_tiny)
        self.assertIsInstance(r["error"], ValueError)
        self.assertIn("of the dirty tree's diff matches the leak pattern", str(r["error"]))
        self.assertEqual(r["rec"].events, [], "nothing started")
        self.assertFalse(out.exists())
        self.assertEqual(list(self.tmp.rglob("patch-*.diff")), [], "the diff was not saved")


class TestDiffTheCheckCannotRead(unittest.TestCase):
    """A diff that is not empty and has no hunk header never passes and is never saved."""

    CASES = {
        "no hunk header": "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n+home = '/home/someone'\n",
        "colour codes": (
            "\x1b[1mdiff --git a/x.py b/x.py\x1b[m\n\x1b[1m--- a/x.py\x1b[m\n\x1b[1m+++ b/x.py\x1b[m\n"
            "\x1b[36m@@ -1 +1,2 @@\x1b[m\n one\n\x1b[32m+\x1b[m\x1b[32mhome = '/home/someone'\x1b[m\n"
        ),
        "another program's output": "external diff ran for notes.txt\n",
        "mode change only": "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n",
        "binary file only": "diff --git a/a.bin b/a.bin\nindex 1b1cb4d..3f2ff2d 100644\nBinary files a/a.bin and b/a.bin differ\n",
        "one line of text": "something changed",
    }

    def test_check_refuses_each(self) -> None:
        for name, diff in self.CASES.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as ctx:
                    messy.check_diff_leaks(diff)
                self.assertIn("is not empty and has no hunk header", str(ctx.exception))

    def test_empty_diff_and_a_readable_diff_pass(self) -> None:
        for diff in ("", "\n", "  \n"):
            messy.check_diff_leaks(diff)
        messy.check_diff_leaks("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1,2 @@\n one\n+two\n")

    def test_run_stops_before_it_starts_and_saves_nothing(self) -> None:
        for name, diff in self.CASES.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory(prefix="hf_second_") as d:
                for argv in (["--dry-run"], []):
                    r = run_main(messy, Path(d), DELTA + ["--n-list", "2", *argv], git_diff=diff)
                    self.assertIsInstance(r["error"], ValueError)
                    self.assertEqual(r["rec"].events, [])
                    self.assertFalse(r["out_csv"].exists())
                    self.assertEqual(list(Path(d).rglob("patch-*.diff")), [])


class TestUsageText(unittest.TestCase):
    """A real run owns its host, and the usage text says so."""

    SENTENCE = (
        "A real run stops every vLLM server on the host and empties the KV folder, so "
        "one experiment runs on a host at a time."
    )

    def test_help_says_that_a_real_run_owns_the_host(self) -> None:
        for flag in ("--help", "-h"):
            with tempfile.TemporaryDirectory(prefix="hf_second_") as d:
                r = run_script_on_stubs(script_text_at(), Path(d), args=(flag,))
            self.assertEqual((r["rc"], r["calls"], r["files"]), (0, [], []))
            self.assertIn(self.SENTENCE, " ".join(r["stdout"].split()))

    def test_the_sentence_is_true_of_the_script(self) -> None:
        # The stop is by name and the delete is the whole folder, as at the base commit.
        text = script_text_at()
        self.assertIn("pkill -9 -f 'vllm serve'", text)
        self.assertIn('rm -rf "${KV_DIR:?}"/*', text)


class TestRawFolderAtTheRoot(unittest.TestCase):
    """COPACK_RAW_DIR that resolves to the root folder is refused before anything starts."""

    def test_harness_refuses_the_root_folder(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_second_") as d:
            link = Path(d) / "to-root"
            link.symlink_to("/", target_is_directory=True)
            for raw in ("/", "//", "///", "/.", "/..", "/usr/..", "/usr/../", str(link)):
                for argv in (["--dry-run"], []):
                    with self.subTest(raw=raw, argv=argv):
                        r = run_main(messy, Path(d), DELTA + ["--n-list", "2", *argv], {"COPACK_RAW_DIR": raw})
                        self.assertEqual(r["rc"], 2)
                        self.assertIn("COPACK_RAW_DIR must not be the root folder", r["stderr"])
                        self.assertEqual(r["rec"].events, [])
                        self.assertFalse(r["out_csv"].exists())
            ok = run_main(messy, Path(d), DELTA + ["--dry-run", "--n-list", "2"], {"COPACK_RAW_DIR": str(Path(d) / "raw")})
            self.assertEqual(ok["rc"], 0)

    def test_script_refuses_the_root_folder_before_anything_starts(self) -> None:
        for args in (("--dry-run", "--cells", "default", "--n-list", "48"), ("--dry-run",)):
            for raw in ("/", "//", "/usr/.."):
                with self.subTest(args=args, raw=raw), tempfile.TemporaryDirectory(prefix="hf_second_") as d:
                    r = run_script_on_stubs(script_text_at(), Path(d), args=args, env={"COPACK_RAW_DIR": raw})
                    self.assertEqual(r["rc"], 2, r["stdout"])
                    self.assertIn("COPACK_RAW_DIR must not be the root folder", r["stderr"])
                    self.assertEqual((r["calls"], r["files"]), ([], []))
                    self.assertNotIn("server-argv", r["stdout"])
        # A real run: the plain spelling stops in the script, before the harness is asked.
        for raw in ("/", "//"):
            with self.subTest(real_run=raw), tempfile.TemporaryDirectory(prefix="hf_second_") as d:
                r = run_script_on_stubs(
                    script_text_at(), Path(d), args=("--cells", "default", "--n-list", "48"), env={"COPACK_RAW_DIR": raw}
                )
                self.assertEqual((r["rc"], r["calls"], r["files"]), (2, [], []))


if __name__ == "__main__":
    unittest.main()
