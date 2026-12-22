"""The mock runtime at 256 agents against the LLM stand-in, in every sandbox mode.

One fleet file and one seed. The reference runs first, and every other mode
runs under half of the reference's peak.
"""

from __future__ import annotations

import json
import unittest

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.fleet_budgets as budgets
import benchmarks.fleet_run_verdict as verdict

from fleet_llm_standin_support import Server, write_fleet
from fleet_vm_support import run_fleet, small_fleet
from test_fleet_vm_tuned import seam
from test_harness_fc_support import patched, short_tmpdir

N = 256
SWAP_MB = 262144
GATED = {"dram": 1, "copack": 1, "snap_full": 1, "swap_plain": 0, "swap_tuned": 0, "swap_agent": 0,
         "swap_agent_turn_end": 0}


def served_calls(log_path) -> dict:
    """(agent, call index) -> what the stand-in served, from its log."""
    out = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("ev") == "call":
            out[(rec["agent"], rec["call"])] = (rec["llm_ms"], rec["output_tokens"])
    return out


def one_run(td, name: str, fleet: dict, overlay: dict, cap_mb: int, **more) -> dict:
    """One replay against a stand-in of its own. Returns what the checks read."""
    path = write_fleet(td / f"{name}.json", fleet)
    with Server(path, td / f"{name}.jsonl") as server:
        row, log, commands = run_fleet(td, name, fleet, overlay, cap_mb=cap_mb, base_url=server.url, **more)
        rc = server.stop()
    return {"row": row, "calls": log.calls, "commands": commands, "rc": rc,
            "end": verdict.last_line(td / f"{name}.jsonl"), "served": served_calls(td / f"{name}.jsonl")}


class TestEveryModeAt256(unittest.TestCase):
    def test_a_row_for_every_command_in_every_mode_and_the_same_calls(self) -> None:
        # One call for each agent: a tool (ANALYZE), the harness's VERIFY, and the LLM call.
        fleet = small_fleet(N, calls=1, llm_ms=40.0, arrival_step_ms=4.0)
        commands_planned = sorted((a["agent_id"], 0, op) for a in fleet["agents"] for op in ("ANALYZE", "VERIFY"))
        runs: dict[str, dict] = {}
        with short_tmpdir() as td:
            runs["dram"] = one_run(td, "dram", fleet, {"sandbox_mode": "dram"}, SWAP_MB)
            reference = {k: str(v) for k, v in runs["dram"]["row"].items()}
            cap = budgets.budgets_from_reference(reference)["budgets_mb"]["50"]
            runs["copack"] = one_run(td, "copack", fleet, {"sandbox_mode": "copack"}, cap)
            runs["snap_full"] = one_run(td, "snap_full", fleet, {"sandbox_mode": "snap_full"}, cap)
            for mode in ("swap_plain", "swap_agent", "swap_agent_turn_end"):
                runs[mode] = one_run(td, mode, fleet, {"sandbox_mode": mode, "swap_max_mb": SWAP_MB}, cap)
            with patched(fcr, tuned_swap_cell=seam([])):
                runs["swap_tuned"] = one_run(
                    td, "swap_tuned", fleet,
                    {"sandbox_mode": "swap_tuned", "swap_max_mb": SWAP_MB, "tuned_setting": "all"}, cap
                )

        self.assertEqual(sorted(runs), sorted(fcr.SANDBOX_MODES))
        for mode, run in runs.items():
            row = run["row"]
            with self.subTest(mode=mode):
                self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
                self.assertEqual((row["completed_turns"], row["verified_agents"]), (N, N))
                # The row says its mode and whether admission gates it.
                self.assertEqual((row["sandbox_mode"], row["admission_gated"]), (mode, GATED[mode]))
                # Every command has a row, and each worked.
                self.assertEqual(
                    sorted((c["agent_id"], c["turn"], c["op"]) for c in run["commands"]), commands_planned
                )
                self.assertEqual({c["ok"] for c in run["commands"]}, {1})
                # The same calls as the reference: the harness's calls on the
                # coordinator, and what the stand-in served for each LLM call.
                self.assertEqual(run["calls"], runs["dram"]["calls"])
                self.assertEqual(run["served"], runs["dram"]["served"])
                self.assertEqual(len(run["served"]), N)
                self.assertEqual(
                    (run["rc"], verdict.standin_verdict(run["rc"], run["end"], 0)[0]), (0, True),
                    run["end"].get("unclean"),
                )
        # CoPack stayed under the reference's peak with half of it as its cap.
        self.assertLess(runs["copack"]["row"]["sb_ram_peak_mb"], runs["dram"]["row"]["sb_ram_peak_mb"])

    def test_no_row_says_target_reached_with_a_failed_agent(self) -> None:
        fleet = small_fleet(8, calls=2, llm_ms=20.0)
        bad = fleet["agents"][5]["agent_id"]
        with short_tmpdir() as td:
            for mode in fcr.SANDBOX_MODES:
                overlay = {"sandbox_mode": mode}
                if mode.startswith("swap_"):
                    overlay["swap_max_mb"] = 4096
                if mode == "swap_tuned":
                    overlay["tuned_setting"] = "all"
                with self.subTest(mode=mode), patched(fcr, tuned_swap_cell=seam([])):
                    run = one_run(td, mode, fleet, overlay, 4096, fail_agent=bad)
                    row = run["row"]
                    self.assertEqual((row["sandbox_mode"], row["errors"], row["verified_agents"]), (mode, 1, 7))
                    self.assertEqual(row["end_cause"], "harness_error")
                    self.assertIn("PATCH_AND_TEST failed", row["first_error"])
                    # The failed command has its row too.
                    failed = [c for c in run["commands"] if not c["ok"]]
                    self.assertEqual([(c["agent_id"], c["op"]) for c in failed], [(bad, "PATCH_AND_TEST")])


if __name__ == "__main__":
    unittest.main()
