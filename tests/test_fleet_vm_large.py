"""Fleets above 512 agents, and the send lateness of the harness's own threads."""

from __future__ import annotations

import contextlib
import resource
import time
import unittest
from typing import Iterator

import benchmarks.messy_real_world_stress as messy

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import patched, short_tmpdir

LATE = messy.SEND_LATE_COLUMNS


@contextlib.contextmanager
def open_files(need: int) -> Iterator[None]:
    """Give the block a soft open-files limit of at least `need`, and put the old
    limit back after it. A stock shell has a soft limit of 1024. The hard limit
    is not changed: when it is below `need`, the test is skipped."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= need:
        yield
        return
    if hard != resource.RLIM_INFINITY and hard < need:
        raise unittest.SkipTest(
            f"the test needs {need} open files, and the hard open-files limit is {hard} (ulimit -Hn)"
        )
    resource.setrlimit(resource.RLIMIT_NOFILE, (need, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


class TestLargeFleet(unittest.TestCase):
    def test_a_fleet_of_768_passes_the_check_and_runs_in_the_mock_runtime(self) -> None:
        n = 768
        fleet = small_fleet(n, calls=1, arrival_step_ms=2.0)
        messy.validate_fleet(fleet)
        # The mock runtime, the stub LLM and the agents' threads are all in this
        # process. In a run of 768 agents the largest descriptor number was 1,907.
        # The test asks for 4 open files for each agent and 256 more.
        with open_files(4 * n + 256), short_tmpdir() as td:
            row, log, commands = run_fleet(
                td, "big", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 262144}
            )
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["n_agents"], row["completed_turns"], row["verified_agents"]), (n, n, n))
        self.assertEqual((row["freezes"], row["admission_gated"]), (0, 0))
        self.assertEqual(len(log.calls), n)
        # One ANALYZE and one VERIFY per agent: every command has a row.
        self.assertEqual(
            sorted((c["agent_id"], c["op"]) for c in commands),
            sorted((a["agent_id"], op) for a in fleet["agents"] for op in ("ANALYZE", "VERIFY")),
        )
        late = [row[name] for name in LATE]
        self.assertTrue(all(isinstance(v, float) for v in late), late)
        self.assertTrue(0.0 <= late[0] <= late[1] <= late[2], late)
        self.assertGreater(late[2], 0.0)

    def test_a_fleet_above_the_limit_is_refused(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            messy.validate_fleet(small_fleet(messy.MAX_FLEET_THREADS + 1, calls=1))
        # E1 raised the limit from 1,024 to 2,048, then to 2,496.
        self.assertIn("starts at most 2496 on time", str(ctx.exception))

    def test_the_time_a_thread_needs_before_its_send_is_the_lateness(self) -> None:
        build = messy._filler_text

        def slow_build(*args, **kwargs):
            time.sleep(0.05)  # the thread is this late when it hands the call to the client
            return build(*args, **kwargs)

        fleet = small_fleet(4, calls=2, gap_ms=30.0)
        with short_tmpdir() as td:
            quick, _, _ = run_fleet(td, "q", fleet)
            with patched(messy, _filler_text=slow_build):
                slow, _, _ = run_fleet(td, "s", fleet)
        for row in (quick, slow):
            self.assertEqual(row["errors"], 0, row["first_error"])
        # The file's pauses (30 ms before every second call) are not lateness.
        self.assertLess(quick["send_late_p50_ms"], 30.0)
        self.assertGreaterEqual(slow["send_late_p50_ms"], 50.0)
        self.assertGreaterEqual(slow["send_late_max_ms"], slow["send_late_p99_ms"])


if __name__ == "__main__":
    unittest.main()
