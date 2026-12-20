"""The GPU run script, run on stand-in commands (no server, no sudo, no GPU).

`run_script_on_stubs` replaces vllm, sudo, pkill, curl, sleep and rm with
recorders and moves the script's fixed host paths into a temporary folder.
The reference is the script of the base commit, run the same way.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness_fleet_stubs import run_script_on_stubs, script_text_at

BASE = "df43d56833c6888fa08ed88415686c9242996a54"
# Variables the script may add to the environment of df43d56.
NEW_ENV = {
    "PYTHONHASHSEED", "COPACK_ENFORCE_EAGER", "COPACK_EXPERIMENT_ID", "COPACK_HOST_CLASS",
    "COPACK_INSTANCE_TYPE", "COPACK_GPU_CLASS", "COPACK_RAW_DIR",
    # The policy statistics file is a raw file now: it moved to the raw folder.
    "COLOC_POLICY_STATS_OUT",
}
SHELL_NOISE = {"_", "SHLVL", "PWD", "OLDPWD", "HF_STUB_LOG"}


def run(text: str, *args: str, **env: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="hf_script_") as d:
        return run_script_on_stubs(text, Path(d), args=args, env=env)


def harness_args(call: dict) -> list[str]:
    """The harness arguments after `-m benchmarks.messy_real_world_stress`."""
    argv = call["argv"]
    return argv[argv.index("benchmarks.messy_real_world_stress") + 1:]


class TestScriptSeedAndHashSeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = run(script_text_at(BASE))
        cls.head = run(script_text_at())

    def test_both_scripts_ran_three_stages(self) -> None:
        for r in (self.base, self.head):
            self.assertEqual(r["rc"], 0, r["stderr"])
            self.assertEqual(len(r["servers"]), 3)
            self.assertEqual(len(r["harness"]), 3)

    def test_base_script_has_no_hash_seed(self) -> None:
        for c in self.base["servers"]:
            self.assertNotIn("PYTHONHASHSEED", c["env"])
        for c in self.base["harness"]:
            self.assertFalse(any(a.startswith("PYTHONHASHSEED=") for a in c["argv"]))

    def test_server_gets_hash_seed_zero(self) -> None:
        for c in self.head["servers"]:
            self.assertEqual(c["env"].get("PYTHONHASHSEED"), "0")

    def test_hash_seed_crosses_sudo(self) -> None:
        for c in self.head["harness"]:
            self.assertEqual(c["argv"][0], "env", "sudo must run `env VAR=... python3`")
            before_python = c["argv"][: c["argv"].index("-u")]
            self.assertIn("PYTHONHASHSEED=0", before_python)
            self.assertTrue(any(a.startswith("PYTHONPATH=") for a in before_python))

    def test_seed_default_and_override(self) -> None:
        for c in self.head["harness"]:
            a = harness_args(c)
            self.assertEqual(a[a.index("--seed") + 1], "42")
        seven = run(script_text_at(), COPACK_SEED="7")
        self.assertEqual(seven["rc"], 0, seven["stderr"])
        for c in seven["harness"]:
            a = harness_args(c)
            self.assertEqual(a[a.index("--seed") + 1], "7")


class TestDefaultRunEqualsBase(unittest.TestCase):
    """With no arguments the script starts the servers of df43d56."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = run(script_text_at(BASE))
        cls.head = run(script_text_at())

    def test_server_command_lines_are_equal(self) -> None:
        self.assertEqual(
            [c["argv"] for c in self.head["servers"]], [c["argv"] for c in self.base["servers"]]
        )

    def test_server_environment_differs_only_in_the_new_variables(self) -> None:
        for b, h in zip(self.base["servers"], self.head["servers"]):
            keys = (set(b["env"]) | set(h["env"])) - SHELL_NOISE
            diff = {k for k in keys if b["env"].get(k) != h["env"].get(k)}
            self.assertLessEqual(diff, NEW_ENV, f"unexpected environment change: {sorted(diff - NEW_ENV)}")
            self.assertIn("PYTHONHASHSEED", diff)


if __name__ == "__main__":
    unittest.main()
