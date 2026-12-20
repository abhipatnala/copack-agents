"""The sandbox modes of the fleet runtime, in the mock runtime.

Each mode replays one fleet file. The row names the mode and says whether a
wake can be held, and the harness makes the same calls in every mode.
"""

from __future__ import annotations

import unittest

import benchmarks.fc_sandbox_runtime as fcr

from fleet_vm_support import SMALL_CAP_MB, run_fleet, small_fleet
from test_harness_fc_support import short_tmpdir

N = 6
SWAP_MB = 4096


class TestSandboxModes(unittest.TestCase):
    def test_each_mode_names_itself_and_its_admission_in_the_row(self) -> None:
        fleet = small_fleet(N, calls=3)
        planned = sum(len(a["calls"]) for a in fleet["agents"])
        with short_tmpdir() as td:
            copack, log_c, cmds_c = run_fleet(td, "c", fleet, {"sandbox_mode": "copack"})
            unnamed, _, _ = run_fleet(td, "u", fleet)
            swap, log_s, cmds_s = run_fleet(
                td, "s", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB}
            )
            dram, log_d, cmds_d = run_fleet(td, "d", fleet, {"sandbox_mode": "dram"}, cap_mb=4096)

        for row in (copack, unnamed, swap, dram):
            self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
            self.assertEqual((row["completed_turns"], row["verified_agents"]), (planned, N))
        self.assertEqual(
            [(r["sandbox_mode"], r["admission_gated"]) for r in (copack, unnamed, swap, dram)],
            [("copack", 1), ("copack", 1), ("swap_plain", 0), ("dram", 1)],
        )
        # CoPack: the cap has room for two sandboxes, so idle VMs were frozen.
        self.assertGreater(copack["freezes"], 0)
        self.assertLess(copack["peak_live_sandboxes"], N)
        # Plain swap, under the same cap: every VM stayed live and no wake waited.
        self.assertEqual((swap["freezes"], swap["restores"], swap["admit_waits"]), (0, 0, 0))
        self.assertEqual(swap["peak_live_sandboxes"], N)
        self.assertGreater(swap["sb_ram_peak_mb"], SMALL_CAP_MB)
        # The reference: every VM live, and its cap never held a wake.
        self.assertEqual((dram["freezes"], dram["admit_waits"]), (0, 0))
        self.assertEqual(dram["peak_live_sandboxes"], N)
        # One fleet file and seed: the harness made the same calls in every mode.
        self.assertEqual(log_c.calls, log_s.calls)
        self.assertEqual(log_c.calls, log_d.calls)
        ops = [sorted((c["agent_id"], c["turn"], c["op"]) for c in cmds) for cmds in (cmds_c, cmds_s, cmds_d)]
        self.assertEqual(ops[0], ops[1])
        self.assertEqual(ops[0], ops[2])
        self.assertEqual(len(ops[0]), planned + N)  # one tool per call, and one VERIFY per agent

    def test_a_mode_that_contradicts_the_overlay_is_refused(self) -> None:
        resolve = fcr.resolve_sandbox_mode
        self.assertEqual(resolve({}, "coloc_v24", 0), ("copack", True, True))
        self.assertEqual(resolve({}, "unscheduled", 0), ("custom", False, True))
        self.assertEqual(resolve({"reaper": False}, "coloc_v24", 512), ("custom", False, True))
        self.assertEqual(resolve({"sandbox_mode": "swap_plain"}, "coloc_v24", 512), ("swap_plain", False, False))
        self.assertEqual(resolve({"sandbox_mode": "dram"}, "coloc_v24", 0), ("dram", False, False))
        for overlay, swap_mb, text in (
            ({"sandbox_mode": "swap_plain"}, 0, "needs swap_max_mb above 0"),
            ({"sandbox_mode": "dram"}, 512, "needs swap_max_mb of 0"),
            ({"sandbox_mode": "copack"}, 512, "needs swap_max_mb of 0"),
            ({"sandbox_mode": "dram", "reaper": True}, 0, "sandbox_mode sets reaper"),
            ({"sandbox_mode": "copack", "first_wake_guard": False}, 0, "sandbox_mode sets first_wake_guard"),
        ):
            with self.assertRaises(ValueError) as ctx:
                resolve(overlay, "coloc_v24", swap_mb)
            self.assertIn(text, str(ctx.exception))

    def test_an_unknown_mode_name_is_refused_before_a_vm_starts(self) -> None:
        with short_tmpdir() as td, self.assertRaises(ValueError) as ctx:
            run_fleet(td, "x", small_fleet(1), {"sandbox_mode": "husk"})
        self.assertIn("sandbox_mode must be one of", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
