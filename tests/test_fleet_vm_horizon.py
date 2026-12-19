"""The horizon of a replay: a call that is longer than its run is cut, in every mode.

The LLM is the stand-in, which answers each call after the file's `llm_ms`.
"""

from __future__ import annotations

import unittest

import benchmarks.fleet_run_verdict as verdict
import benchmarks.messy_real_world_stress as messy

from fleet_llm_standin_support import Server, write_fleet
from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import short_tmpdir

HORIZON_MS = 6000.0
LONG_MS = 60000.0


def fleet_with_a_horizon() -> dict:
    """Four agents of three calls. One call is longer than the run, and one pause is."""
    fleet = small_fleet(4, calls=3, llm_ms=30.0)
    fleet["scaling"]["horizon_ms"] = HORIZON_MS
    last = fleet["agents"][0]["calls"][2]
    last["llm_ms"] = LONG_MS
    last["llm_over_horizon"] = True
    fleet["agents"][1]["calls"][1]["gap_ms"] = LONG_MS  # calls 1 and 2 of this agent never start
    return fleet


class TestHorizon(unittest.TestCase):
    def run_mode(self, td, name: str, fleet: dict, overlay: dict) -> tuple[dict, list, dict, int, dict]:
        path = write_fleet(td / f"{name}.json", fleet)
        with Server(path, td / f"{name}.jsonl") as server:
            row, _, commands = run_fleet(td, name, fleet, overlay, base_url=server.url)
            stats = server.stats()
            rc = server.stop()
            end = verdict.last_line(td / f"{name}.jsonl")
        return row, commands, stats, rc, end

    def test_a_call_longer_than_the_run_is_cut_equally_in_every_mode(self) -> None:
        fleet = fleet_with_a_horizon()
        messy.validate_fleet(fleet)
        with short_tmpdir() as td:
            runs = [
                self.run_mode(td, "c", fleet, {"sandbox_mode": "copack"}),
                self.run_mode(td, "s", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096}),
            ]
        for row, commands, stats, rc, end in runs:
            # Cut at the horizon, counted, and no failed turn: no error and no end cause.
            self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
            self.assertEqual((row["horizon_ms"], row["open_turns"], row["unstarted_turns"]), (HORIZON_MS, 1, 2))
            self.assertEqual(row["completed_turns"], 12 - 3)
            # The run ended at the horizon, not at the long call's or the long pause's end.
            self.assertGreaterEqual(row["makespan_s"], HORIZON_MS / 1000.0 - 0.5)
            self.assertLess(row["makespan_s"], HORIZON_MS / 1000.0 + 5.0)
            # The agent of the long call ran its last tool, so its state was verified.
            self.assertEqual(row["verified_agents"], 3)
            # The cut call gave no latency sample: the stand-in served 9 calls in full.
            self.assertEqual(stats["calls_served"], 9)
            # The stand-in sees each cut call as a client that went away, and ends
            # with code 3, as it does for a late answer. The verdict tells them apart.
            self.assertEqual((rc, stats["client_gone"]), (3, row["open_turns"]))
            self.assertEqual(end["unclean"], ["client_gone"])
            self.assertEqual(verdict.standin_verdict(rc, end, row["open_turns"])[0], True)
            self.assertEqual(verdict.standin_verdict(rc, end, 0)[0], False)
            self.assertEqual(verdict.standin_verdict(rc, {**end, "unclean": ["client_gone", "late"]}, 1)[0], False)
            # An answer that left at the horizon is served there and open here: fewer gone than open.
            self.assertEqual(verdict.standin_verdict(rc, end, row["open_turns"] + 2)[0], True)
            self.assertEqual(verdict.standin_verdict(rc, {**end, "client_gone": 2}, 1)[0], False)
            self.assertEqual(verdict.standin_verdict(0, {**end, "unclean": [], "client_gone": 0}, 3)[0], True)
            self.assertEqual(verdict.standin_verdict(rc, {**end, "ev": "call"}, 1)[0], False)
        # Both modes saw the same sandbox commands.
        ops = [sorted((c["agent_id"], c["turn"], c["op"]) for c in commands) for _, commands, _, _, _ in runs]
        self.assertEqual(ops[0], ops[1])

    def test_a_file_with_no_horizon_has_empty_horizon_columns(self) -> None:
        with short_tmpdir() as td:
            row, _, _ = run_fleet(td, "n", small_fleet(2, calls=1))
        self.assertEqual([row.get(name, "") for name in messy.HORIZON_COLUMNS], ["", "", ""])
        self.assertEqual(messy.REPLAY_COLUMNS[-3:], messy.HORIZON_COLUMNS)

    def test_a_bad_horizon_is_refused(self) -> None:
        for bad in (0, -1.0, float("nan"), float("inf"), "600", True, None):
            fleet = small_fleet(1, calls=1)
            fleet["scaling"]["horizon_ms"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)) as ctx:
                messy.validate_fleet(fleet)
            self.assertIn("scaling.horizon_ms", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
