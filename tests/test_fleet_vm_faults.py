"""Three faults that the fleet runtime must not have, each with the run that shows it.

A swap mode holds no lease around a tool. An answer that was due and did not
come is a failed turn. No command starts after the horizon.
"""

from __future__ import annotations

import copy
import time
import unittest

import benchmarks.fc_sandbox_runtime as fcr

from fleet_llm_standin_support import Server, write_fleet
from fleet_vm_support import SMALL_CAP_MB, run_fleet, small_fleet
from test_harness_fc_support import patched, short_tmpdir

SWAP_MB = 98304


def most_at_once(commands: list[dict], op: str) -> int:
    """The largest number of commands `op` that ran at the same time."""
    marks = []
    for c in commands:
        if c["op"] == op:
            marks += [(c["start_s"], 1), (c["end_s"], -1)]
    live = best = 0
    for _t, step in sorted(marks):
        live += step
        best = max(best, live)
    return best


class TestNoLeaseInASwapMode(unittest.TestCase):
    def test_heavy_tools_run_together_under_a_tight_cap(self) -> None:
        # Eight agents, one PATCH_AND_TEST of 0.4 s each, all at once, under a cap
        # that the fleet does not fit in. Nothing gates a swap mode, so nothing
        # may hold its tools: a lease let one run at a time.
        n = 8
        fleet = small_fleet(n, calls=2, gap_ms=0.0, arrival_step_ms=0.0)
        with short_tmpdir() as td:
            for mode in ("swap_plain", "swap_agent"):
                with self.subTest(mode=mode):
                    row, _, commands = run_fleet(
                        td, mode, fleet, {"sandbox_mode": mode, "swap_max_mb": SWAP_MB},
                        cap_mb=SMALL_CAP_MB, tool_s=0.4,
                    )
                    self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
                    self.assertEqual(row["admission_gated"], 0)
                    self.assertGreaterEqual(most_at_once(commands, "PATCH_AND_TEST"), 6)
                    # No tool waited between its wake and its first command.
                    waits = [
                        c["start_s"] - c["arrival_s"] - c["wake_ms"] / 1000.0
                        for c in commands if c["op"] == "PATCH_AND_TEST"
                    ]
                    self.assertLess(max(waits), 0.4)
            # CoPack keeps the lease: it is part of its admission.
            row, _, commands = run_fleet(td, "copack", fleet, {"sandbox_mode": "copack"}, cap_mb=SMALL_CAP_MB, tool_s=0.4)
            self.assertEqual((row["errors"], row["admission_gated"]), (0, 1), row["first_error"])
            self.assertLess(most_at_once(commands, "PATCH_AND_TEST"), 6)


class TestAStalledLlmSide(unittest.TestCase):
    def test_an_answer_that_was_due_and_did_not_come_is_a_failed_turn(self) -> None:
        # The file says 30 ms for each call. The server holds every answer for 60 s.
        n, horizon_ms = 4, 3000.0
        fleet = small_fleet(n, calls=3, llm_ms=30.0)
        fleet["scaling"]["horizon_ms"] = horizon_ms
        held = copy.deepcopy(fleet)
        for agent in held["agents"]:
            for call in agent["calls"]:
                call["llm_ms"] = 60000.0
        with short_tmpdir() as td:
            path = write_fleet(td / "held.json", held)
            with Server(path, td / "held.jsonl") as server:
                row, _, _ = run_fleet(td, "d", fleet, {"sandbox_mode": "dram"}, cap_mb=4096, base_url=server.url)
        # Not a clean row: no call was open at the horizon by the file's own time.
        self.assertEqual((row["completed_turns"], row["open_turns"], row["errors"]), (0, 0, n))
        self.assertEqual(row["end_cause"], "ttft_limit")


class TestNoCommandAfterTheHorizon(unittest.TestCase):
    def test_a_wake_that_returns_past_the_horizon_is_released_and_the_agent_is_cut(self) -> None:
        horizon_s = 2.0
        fleet = small_fleet(3, calls=2, gap_ms=0.0, arrival_step_ms=0.0)
        fleet["scaling"]["horizon_ms"] = horizon_s * 1000.0
        late = fleet["agents"][1]["agent_id"]
        wakes: dict[str, int] = {}
        real_acquire = fcr.FCSandboxRuntime.acquire_hot

        def acquire(self, agent_id, timeout_s):
            wakes[agent_id] = wakes.get(agent_id, 0) + 1
            if agent_id == late and wakes[agent_id] == 2:
                time.sleep(horizon_s + 0.6)  # a wake that waits for admission past the horizon
            return real_acquire(self, agent_id, timeout_s)

        with short_tmpdir() as td, patched(fcr.FCSandboxRuntime, acquire_hot=acquire):
            row, log, commands = run_fleet(td, "c", fleet, {"sandbox_mode": "copack"}, cap_mb=4096)
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        # The agent's second call was not sent, and its second tool and its VERIFY did not run.
        self.assertEqual((row["completed_turns"], row["open_turns"], row["unstarted_turns"]), (5, 0, 1))
        self.assertEqual(row["verified_agents"], 2)
        self.assertEqual([c["op"] for c in commands if c["agent_id"] == late], ["ANALYZE"])
        self.assertEqual([c for c in commands if c["start_s"] >= horizon_s + 0.3], [])
        # The wake was released, and the agent was torn down as after its last call.
        calls = [entry[0] for entry in log.calls[late]]
        self.assertEqual(calls.count("acquire_hot"), calls.count("release"))
        self.assertEqual(calls[-1], "destroy_agent")


if __name__ == "__main__":
    unittest.main()
