"""Stable seed (contract 4d): the same seed gives the same fleet in every process.

Each test starts two separate Python processes with string-hash randomization
on (PYTHONHASHSEED unset), runs the real harness loop on stubs in each, and
compares every agent profile and every prompt.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STUBS = Path(__file__).resolve().parent / "harness_fleet_stubs.py"


def build_in_new_process(n: int, seed: int, hash_seed: str | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, str(STUBS), "--n", str(n), "--seed", str(seed)],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"fleet build failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class TestStableSeed(unittest.TestCase):
    def _same_in_two_processes(self, n: int, seed: int) -> dict:
        a = build_in_new_process(n, seed)
        b = build_in_new_process(n, seed)
        self.assertEqual(a["agents"], n)
        self.assertNotEqual(
            a["str_hash_probe"], b["str_hash_probe"],
            "the two processes must have different string hashes, or the test proves nothing",
        )
        equal = sum(1 for k in a["turn0"] if a["turn0"][k] == b["turn0"][k])
        print(f"N={n} seed={seed}: {equal} of {n} first prompts equal, "
              f"digest A={a['digest'][:16]} B={b['digest'][:16]}, calls={a['calls']}")
        self.assertEqual(equal, n, f"only {equal} of {n} first prompts are equal across processes")
        self.assertEqual(a["digest"], b["digest"])
        return a

    def test_n48_identical_in_two_processes(self) -> None:
        self._same_in_two_processes(48, 42)

    def test_n96_identical_in_two_processes(self) -> None:
        self._same_in_two_processes(96, 42)

    def test_one_agent_and_seed_zero(self) -> None:
        self._same_in_two_processes(1, 0)

    def test_hash_seed_zero_gives_the_same_fleet_as_random(self) -> None:
        a = build_in_new_process(8, 42)
        b = build_in_new_process(8, 42, hash_seed="0")
        self.assertEqual(a["digest"], b["digest"])

    def test_another_seed_gives_another_fleet(self) -> None:
        a = build_in_new_process(8, 42)
        b = build_in_new_process(8, 43)
        self.assertNotEqual(a["digest"], b["digest"])


if __name__ == "__main__":
    unittest.main()
