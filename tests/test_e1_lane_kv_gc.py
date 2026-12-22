"""The lane's switch COPACK_KV_GC (scripts/run_fc_colo_pathfinder.sh): what it refuses, and the word that it gives the harness.

The real script runs here only with values that it refuses. It then ends with exit code 2 at its switch checks,
which stand before the first command that makes anything, so no server, VM, cgroup or file is made. The word that
reaches the harness is read from the script's own lines of the switch, cut from its text and run in a small bash frame.
"""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
LINES = SCRIPT.read_text(encoding="utf-8").splitlines()


def lane(**env: str) -> subprocess.CompletedProcess:
    """One call of the real lane with a switch that it refuses."""
    base = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}
    return subprocess.run(["bash", str(SCRIPT), "mock", "8", "Org/Model"], env={**base, **env}, cwd=REPO,
                          capture_output=True, text=True, timeout=30)


def cut(first: str, last: str) -> tuple[int, str]:
    """The script's lines from the line `first` to the next line `last`: (the first line's index, the text)."""
    start = LINES.index(first)
    end = next(i for i in range(start, len(LINES)) if LINES[i] == last)
    return start, "\n".join(LINES[start:end + 1])


CHECK_AT, CHECK = cut('KV_GC="${COPACK_KV_GC:-}"', "fi")
_, CHECK_REAL = cut('if [[ -n "$KV_GC" && "$HARNESS_KIND" == "real" ]]; then', "fi")
WORD_AT, WORD = cut('  if [[ -n "$KV_GC" ]]; then', "  fi")


def frame(kind: str, value: str | None) -> subprocess.CompletedProcess:
    """The script's own lines of the switch around a made-up harness command, which is printed and not run."""
    script = "\n".join(["set -euo pipefail", f'HARNESS_KIND="{kind}"', CHECK, CHECK_REAL, "HARNESS=(harness)",
                        'if [[ "$HARNESS_KIND" == "replay" ]]; then', WORD, "fi", 'echo "WORDS: ${HARNESS[*]}"'])
    env = {"PATH": "/usr/bin:/bin", **({} if value is None else {"COPACK_KV_GC": value})}
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)


class TestTheLaneRefusesABadSwitch(unittest.TestCase):
    def test_a_value_that_is_not_on_or_off_ends_with_exit_2_in_both_harnesses(self) -> None:
        for kind in ("replay", "real"):
            for value in ("maybe", "ON", "1", "0", "true", " off"):
                with self.subTest(kind=kind, value=value):
                    res = lane(COPACK_HARNESS=kind, COPACK_KV_GC=value)
                    self.assertEqual(res.returncode, 2, res.stderr)
                    self.assertEqual(res.stderr.strip(), f"COPACK_KV_GC must be on or off, or unset, got '{value}'")
                    self.assertEqual(res.stdout, "")

    def test_on_or_off_with_the_real_agent_harness_ends_with_exit_2(self) -> None:
        for value in ("on", "off"):
            for more in ({"COPACK_HARNESS": "real"}, {}):  # real is also the lane's default harness
                with self.subTest(value=value, more=more):
                    res = lane(COPACK_KV_GC=value, **more)
                    self.assertEqual(res.returncode, 2, res.stderr)
                    self.assertEqual(res.stderr.strip(), "COPACK_KV_GC is for COPACK_HARNESS=replay: the real-agent "
                                                         "harness has no such option")
                    self.assertEqual(res.stdout, "")

    def test_the_checks_stand_before_the_first_command_that_makes_something(self) -> None:
        made = next(i for i, ln in enumerate(LINES) if ln.startswith('mkdir -p "$KV_DIR"'))
        dry = next(i for i, ln in enumerate(LINES) if ln.startswith("# --- dry run ---"))
        self.assertLess(CHECK_AT, dry)
        self.assertLess(dry, made)
        # No line before the checks runs a program: each is a comment, an assignment, a test, an echo or an exit.
        words = ("", "set", "if", "then", "else", "elif", "fi", "exit", "echo", "{", "}")
        for ln in LINES[:CHECK_AT]:
            word = ln.strip().split(" ")[0]
            self.assertTrue(word in words or word.startswith("#") or "=" in word or word.endswith(")"), ln)


class TestTheWordThatReachesTheHarness(unittest.TestCase):
    def test_unset_gives_no_word_and_on_or_off_gives_the_option_on_the_replay(self) -> None:
        for value, words in ((None, "harness"), ("", "harness"), ("off", "harness --kv-gc off"), ("on", "harness --kv-gc on")):
            with self.subTest(value=value):
                res = frame("replay", value)
                self.assertEqual((res.returncode, res.stdout.strip()), (0, f"WORDS: {words}"), res.stderr)

    def test_the_frame_refuses_what_the_script_refuses(self) -> None:
        self.assertEqual(frame("replay", "maybe").returncode, 2)
        self.assertEqual(frame("real", "off").returncode, 2)
        self.assertEqual(frame("real", None).stdout.strip(), "WORDS: harness")

    def test_the_word_is_added_inside_the_replay_branch_and_before_the_extra_words(self) -> None:
        before = [i for i, ln in enumerate(LINES[:WORD_AT]) if ln.startswith("if [[")]
        self.assertEqual(LINES[before[-1]], 'if [[ "$HARNESS_KIND" == "replay" ]]; then')
        extra = next(i for i, ln in enumerate(LINES) if ln.startswith("HARNESS+=(${EXTRA_WORDS"))
        # A --kv-gc among the words of COPACK_HARNESS_EXTRA comes later, and the harness takes the last one. The run
        # script refuses such a word for an E1 plan, and makes a cell void whose row says that the collector ran.
        self.assertLess(WORD_AT, extra)


if __name__ == "__main__":
    unittest.main()
