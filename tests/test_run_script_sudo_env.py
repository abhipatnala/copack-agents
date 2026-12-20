"""The GPU run script gives the harness its optional variables through `sudo env`.

sudo drops the environment, so a variable that the harness reads must be on
the harness's command line. The script runs on stand-in commands (no server,
no sudo, no GPU), as in tests/test_harness_fleet_script.py.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness_fleet_stubs import run_script_on_stubs, script_text_at

# The overlay of a cell with VM sandboxes, and the commit of a tree with no .git.
WANT = {"COPACK_FC_CONFIG": "cell.json", "COPACK_COMMIT": "a" * 40, "COPACK_PATCH_SHA": "b" * 16}


def harness_calls(**env: str) -> list[list[str]]:
    """What stands before `-u` in each harness call of one run of the script."""
    with tempfile.TemporaryDirectory(prefix="sudo_env_") as d:
        got = run_script_on_stubs(script_text_at(), Path(d), env=env)
    if got["rc"] != 0:
        raise AssertionError(got["stderr"])
    return [c["argv"][: c["argv"].index("-u")] for c in got["harness"]]


class TestOptionalVariablesCrossSudo(unittest.TestCase):
    def test_the_overlay_and_the_commit_reach_the_harness(self) -> None:
        calls = harness_calls(**WANT)
        self.assertEqual(len(calls), 3)
        for before_python in calls:
            self.assertEqual(before_python[0], "env")
            for name, value in WANT.items():
                self.assertIn(f"{name}={value}", before_python)

    def test_a_variable_that_is_not_set_is_not_given(self) -> None:
        calls = harness_calls()
        self.assertEqual(len(calls), 3)
        for before_python in calls:
            self.assertEqual([a for a in before_python if a.startswith(tuple(f"{n}=" for n in WANT))], [])


if __name__ == "__main__":
    unittest.main()
