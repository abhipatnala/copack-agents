"""The staging-cliff guard text states the ratios of its results file."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from copack_agents.config import VLLMConfig

RESULTS = Path(__file__).resolve().parent.parent / "results" / "vllm_stage0b_14b.csv"


class TestCliffGuardText(unittest.TestCase):
    def test_message_range_equals_the_measured_ratios(self) -> None:
        with RESULTS.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["cpu_buf"] == "2.0G_cliff" and int(r["ctx_tokens"]) >= 16384]
        ratios = sorted(float(r["cold_ms"]) / float(r["reload_ms"]) for r in rows)
        self.assertEqual(len(ratios), 2)
        want = f"{ratios[0]:.2f}x-{ratios[1]:.2f}x"
        self.assertEqual(want, "0.79x-0.87x")
        bad = VLLMConfig(model="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ", cpu_bytes_to_use=2 * 1024**3)
        with self.assertRaises(ValueError) as ctx:
            bad.validate()
        self.assertIn(want, str(ctx.exception))
        self.assertIn("staging-buffer cliff", str(ctx.exception))

    def test_margin_is_unchanged(self) -> None:
        self.assertEqual(VLLMConfig().safety_margin, 1.25)


if __name__ == "__main__":
    unittest.main()
