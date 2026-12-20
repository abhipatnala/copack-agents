"""--preflight of the fleet harness: the checks of the VM runtime and of the sandbox mode."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr

import harness_fleet_stubs as stubs
from fleet_llm_standin_support import fresh_harness, write_fleet
from fleet_vm_support import small_fleet
from test_harness_fc_support import short_tmpdir

VM = ["--mode", "delta", "--evict", "none", "--sched", "fcfs", "--no-io-gate", "--sandbox-runtime", "mock"]
HAS_SETTINGS = importlib.util.find_spec("benchmarks.host_tuning") is not None


class TestPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.harness = fresh_harness()

    def preflight(self, td: Path, overlay: dict | None, argv: list[str] | None = None) -> dict:
        fleet = write_fleet(td / "fleet.json", small_fleet(3, calls=1))
        env = {"COPACK_FC_CONFIG": None}
        if overlay is not None:
            (td / "cell.json").write_text(json.dumps(overlay), encoding="utf-8")
            env["COPACK_FC_CONFIG"] = str(td / "cell.json")
        base = VM if argv is None else argv
        return stubs.run_main(self.harness, td, base + ["--fleet-file", str(fleet), "--preflight"], env)

    def test_a_good_cell_passes_and_nothing_is_made(self) -> None:
        with short_tmpdir() as td:
            for overlay, name in (
                (None, "copack"),
                ({"sandbox_mode": "dram"}, "dram"),
                ({"sandbox_mode": "swap_agent", "swap_max_mb": 4096}, "swap_agent"),
            ):
                r = self.preflight(td, overlay)
                self.assertEqual(r["rc"], 0, r["stderr"])
                self.assertNotIn("error:", r["stderr"], name)
                self.assertIn(
                    f"PREFLIGHT OK: runtime=mock sandbox_mode={name} fleet sizes=[3] rows=messy.csv", r["stdout"]
                )
            # No row, no work folder, no call on a coordinator.
            self.assertFalse(r["out_csv"].exists())
            self.assertFalse((td / "work").exists())
            self.assertEqual(r["rec"].events, [])

    def test_the_process_runtime_has_no_sandbox_mode(self) -> None:
        argv = ["--mode", "delta", "--evict", "none", "--sched", "fcfs", "--no-io-gate", "--admit-order", "fifo"]
        with short_tmpdir() as td:
            r = self.preflight(td, None, argv)
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertIn("PREFLIGHT OK: runtime=process sandbox_mode=none", r["stdout"])

    def test_a_cell_that_cannot_run_ends_with_code_2_and_one_line(self) -> None:
        cases = [
            ({"sandbox_mode": "swap_plain"}, "needs swap_max_mb above 0"),
            ({"sandbox_mode": "dram", "swap_max_mb": 512}, "needs swap_max_mb of 0"),
            ({"sandbox_mode": "husk"}, "sandbox_mode must be one of"),
            ({"sandbox_mode": "copack", "reaper": False}, "sandbox_mode sets reaper"),
            ({"sandbox_mode": "swap_tuned", "swap_max_mb": 512}, "needs tuned_setting"),
            ({"sandbox_mode": "swap_plain", "swap_max_mb": 512, "tuned_setting": "all"}, "swap_tuned only"),
            ({"sandbox_mode": "swap_tuned", "swap_max_mb": 512, "tuned_setting": "Bad Name"}, "tuned_setting must be"),
            ({"no_such_key": 1}, "unknown key"),
        ]
        if not HAS_SETTINGS:
            cases.append(
                ({"sandbox_mode": "swap_tuned", "swap_max_mb": 512, "tuned_setting": "all"},
                 "needs benchmarks/host_tuning.py")
            )
        with short_tmpdir() as td:
            for overlay, text in cases:
                r = self.preflight(td, overlay)
                self.assertEqual((r["rc"], r["stdout"]), (2, ""), overlay)
                self.assertIn(text, r["stderr"], overlay)
                self.assertFalse((td / "work").exists())

    def test_a_swap_mode_on_a_real_host_needs_a_swap_area(self) -> None:
        with short_tmpdir() as td:
            header = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
            (td / "swaps").write_text(header, encoding="utf-8")
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                fcr.require_swap_area(td)
            self.assertIn("needs an active swap area", str(ctx.exception))
            with self.assertRaises(fcr.SandboxRuntimeUnavailable):
                fcr.require_swap_area(td / "absent")
            (td / "swaps").write_text(header + "/dev/nvme1n1p1 partition 1024 0 -2\n", encoding="utf-8")
            fcr.require_swap_area(td)


if __name__ == "__main__":
    unittest.main()
