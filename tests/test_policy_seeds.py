"""No test runs a held-out seed.

An earlier text of this work said that evaluation seeds
42 to 51 were not run before the evaluation. That was wrong: the test suite
ran v1 and the oracle on seeds 42 and 43 before the tuning commit. The
tests printed pass or fail only, and no constant was chosen from them, but
the statement was false. The tests now use seeds 7 and 8, and the helper
refuses a held-out seed.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from test_policy_lib import HELD_OUT_SEEDS, TEST_SEED, run_sim


class TestHeldOutSeeds(unittest.TestCase):
    def test_the_held_out_sets(self) -> None:
        self.assertEqual(sorted(HELD_OUT_SEEDS),
                         list(range(42, 52)) + list(range(200, 210)) + list(range(400, 410)))
        self.assertNotIn(TEST_SEED, HELD_OUT_SEEDS)

    def test_a_test_cannot_run_a_held_out_seed(self) -> None:
        for seed in (42, 43, 51, 200, 209, 400, 404, 409):
            with self.assertRaises(ValueError):
                run_sim("lru", "fcfs", seed)

    def test_no_test_file_names_a_held_out_seed_in_a_run(self) -> None:
        here = Path(__file__).resolve().parent
        pat = re.compile(r"(?:run_sim|_check|_run|run_cell|generate_trace|shaped_trace)\([^)]*?\b(\d+)\b")
        for path in sorted(here.glob("test_policy_*.py")):
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if "for seed in (42" in line:
                    continue
                for m in pat.finditer(line):
                    self.assertNotIn(int(m.group(1)), HELD_OUT_SEEDS, f"{path.name}:{i}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
