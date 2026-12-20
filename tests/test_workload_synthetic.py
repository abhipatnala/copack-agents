"""Today's synthetic fleet written as a fleet file."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.messy_real_world_stress import sample_messy_fleet
from benchmarks.trace_replay import synthetic
from benchmarks.trace_replay.convert import fleet_bytes, workload_sha
from benchmarks.trace_replay.fleet_check import check_fleet
from benchmarks.trace_replay.synthetic import build_synthetic_fleet


class TestSyntheticFleet(unittest.TestCase):
    def test_every_field_follows_the_mapping(self) -> None:
        for n, seed in ((48, 42), (96, 42), (16, 7)):
            profiles = sample_messy_fleet(total_n=n, num_repos=4, seed=seed)
            fleet = build_synthetic_fleet(n, seed)
            self.assertEqual(fleet["workload_id"], f"messy-n{n}-s{seed}")
            self.assertEqual(fleet["seed"], seed)
            self.assertEqual(fleet["source"]["kind"], "synthetic")
            self.assertEqual(fleet["scaling"], {
                "max_context_tokens": 28672, "chars_per_token": 4.0, "prompt_rule": "none",
                "idle_compression": 1.0, "capped_calls": 0, "cached_clamped_calls": 0,
            })
            self.assertEqual(len(fleet["agents"]), n)
            for i, (p, a) in enumerate(zip(profiles, fleet["agents"])):
                self.assertEqual(
                    (a["agent_id"], a["numeric_id"], a["tier"], a["repo_idx"], a["target_rss_mb"]),
                    (p.agent_id, i + 1, p.tier, p.repo_idx, p.target_rss_mb),
                )
                self.assertEqual((a["session_ref"], a["prompt_content"]), ("", "repo"))
                self.assertAlmostEqual(a["arrival_ms"], p.arrival_delay_s * 1000.0, places=6)
                self.assertEqual(a["end"], {"tool": None, "gap_ms": 0.0})
                self.assertEqual(len(a["calls"]), p.turns)
                prev = 0
                for t, c in enumerate(a["calls"]):
                    prompt = min(p.max_prompt_chars, p.init_context_chars + (t + 1) * p.delta_chars_per_turn) // 4
                    self.assertEqual((c["prompt_tokens"], c["cached_tokens"], c["output_tokens"]),
                                     (prompt, prev, p.max_output_tokens))
                    prev = prompt
                    self.assertEqual(c["gap_after_tool_ms"], 0.0)
                    self.assertAlmostEqual(c["gap_ms"], 0.0 if t == 0 else p.idle_pause_s * 1000.0, places=6)
                    self.assertEqual(c["initiator"], "user" if (t == 0 or p.tier == "sleeper") else "agent")
                    op = "analyze" if t == 0 else ("patch_and_test+analyze" if p.extra_pytest_passes == 2 else "patch_and_test")
                    self.assertEqual(c["tool"], {"name": op.upper(), "op": op, "ms": None, "n_calls": 1})

    def test_passes_the_contract_rules_at_every_size(self) -> None:
        for n in (1, 4, 48, 96, 160, 512):
            for seed in (1, 42):
                agents, calls = check_fleet(json.loads(fleet_bytes(build_synthetic_fleet(n, seed))))
                self.assertEqual(agents, n)
                self.assertGreaterEqual(calls, 2 * n)

    def test_all_four_tiers_and_both_later_operations_are_present(self) -> None:
        fleet = build_synthetic_fleet(48, 42)
        self.assertEqual({a["tier"] for a in fleet["agents"]}, {"simple", "medium", "complex", "sleeper"})
        ops = {c["tool"]["op"] for a in fleet["agents"] for c in a["calls"]}
        self.assertEqual(ops, {"analyze", "patch_and_test", "patch_and_test+analyze"})
        for a in fleet["agents"]:
            later = {c["tool"]["op"] for c in a["calls"][1:]}
            self.assertEqual(later, {"patch_and_test+analyze"} if a["tier"] == "complex" else {"patch_and_test"})

    def test_same_size_and_seed_give_identical_bytes(self) -> None:
        self.assertEqual(fleet_bytes(build_synthetic_fleet(48, 42)), fleet_bytes(build_synthetic_fleet(48, 42)))
        self.assertNotEqual(fleet_bytes(build_synthetic_fleet(48, 42)), fleet_bytes(build_synthetic_fleet(48, 43)))
        # The fleets of the recorded runs (seed 42). A change of sample_messy_fleet
        # or of the mapping changes these values.
        self.assertEqual(workload_sha(fleet_bytes(build_synthetic_fleet(48, 42))), "232f4d167d61f40d")
        self.assertEqual(workload_sha(fleet_bytes(build_synthetic_fleet(96, 42))), "d096dd0f10f7d4cd")

    def test_cli_writes_the_same_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fleet.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(synthetic.main(["--n", "48", "--seed", "42", "--out", str(out)]), 0)
            self.assertEqual(out.read_bytes(), fleet_bytes(build_synthetic_fleet(48, 42)))
            summary = json.loads(buf.getvalue())
            self.assertEqual((summary["workload_id"], summary["agents"], summary["calls"]), ("messy-n48-s42", 48, 216))
            self.assertEqual(summary["workload_sha"], "232f4d167d61f40d")


if __name__ == "__main__":
    unittest.main()
