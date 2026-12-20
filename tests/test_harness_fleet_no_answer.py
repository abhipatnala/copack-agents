"""The end cause of a run in which a turn got no answer.

A stream with no token: the LLM client returns 0 tokens and raises nothing.
Such a turn fails its agent, and the row never says `target_reached`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import read_csv_rows, run_main

FLEET_PATH = Path(__file__).resolve().parent / "data" / "fleet-example.json"
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]


class TestTurnWithNoAnswer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_answer_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_row(self, *argv: str, setup=None, rc: int = 0) -> dict:
        r = run_main(messy, self.tmp, DELTA + list(argv), setup=setup)
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], rc, r["stderr"][-400:])
        rows = read_csv_rows(r["out_csv"])
        self.assertEqual(len(rows), 1)
        return rows[0]

    def test_generated_fleet_never_says_target_reached(self) -> None:
        def no_token(rec) -> None:
            messy.stream_vllm_completion = lambda **kwargs: (50.0, 50.0, 0)

        row = self.run_row("--n-list", "3", setup=no_token, rc=1)
        self.assertEqual((row["end_cause"], row["errors"], row["completed_turns"]), ("harness_error", "3", "0"))
        self.assertIn("got no answer", row["first_error"])

    def test_one_agent_with_one_empty_turn_is_enough(self) -> None:
        def one_empty_turn(rec) -> None:
            real = messy.stream_vllm_completion
            seen: list[str] = []

            def stream(**kwargs):
                out = real(**kwargs)
                seen.append(kwargs["agent_id"])
                # The second call of agent mdev_001 gets no token.
                if kwargs["agent_id"] == "mdev_001" and seen.count("mdev_001") == 2:
                    return out[0], out[1], 0
                return out

            messy.stream_vllm_completion = stream

        row = self.run_row("--n-list", "3", setup=one_empty_turn, rc=1)
        self.assertEqual((row["end_cause"], row["errors"]), ("harness_error", "1"))
        self.assertEqual(int(row["verified_agents"]), 2)
        self.assertIn("turn 1 of agent mdev_001 got no answer", row["first_error"])

    def test_replayed_fleet_never_says_target_reached(self) -> None:
        def no_token(rec) -> None:
            messy.stream_completion_with_usage = lambda **kwargs: (50.0, 50.0, 0, {})

        row = self.run_row("--fleet-file", str(FLEET_PATH), setup=no_token, rc=1)
        self.assertEqual((row["end_cause"], row["completed_turns"]), ("harness_error", "0"))
        self.assertEqual(int(row["errors"]), int(row["n_agents"]))
        self.assertIn("got no answer", row["first_error"])

    def test_failed_verify_never_says_target_reached(self) -> None:
        # This was so before the check for an answer: a VERIFY that fails raises in its agent.
        for i, argv in enumerate((["--n-list", "3"], ["--fleet-file", str(FLEET_PATH)])):
            out = str(self.tmp / f"out{i}" / "messy.csv")
            row = self.run_row(*argv, "--out-csv", out, setup=lambda rec: rec.fail_ops.add("VERIFY"), rc=1)
            self.assertEqual((row["end_cause"], row["verified_agents"]), ("harness_error", "0"), argv)
            self.assertGreater(int(row["errors"]), 0)
            self.assertIn("VERIFY failed", row["first_error"])

    def test_a_run_with_answers_says_target_reached(self) -> None:
        row = self.run_row("--n-list", "3")
        self.assertEqual((row["end_cause"], row["errors"], row["verified_agents"]), ("target_reached", "0", "3"))


if __name__ == "__main__":
    unittest.main()
