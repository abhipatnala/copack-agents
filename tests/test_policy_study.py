"""The simulator study of published rules: its levels, the gap to the
reference, tuning runs with their own rule constants, and fleet files.
Simulator-only."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.kv_sim_matrix as matrix
import benchmarks.kv_sim_server as srvmod
from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy

from test_policy_lib import TEST_SEED, no_git_env
from test_policy_matrix import _args

_NO_GIT = mock.patch.dict(os.environ, no_git_env())


def setUpModule() -> None:
    _NO_GIT.start()  # the commit of a row in a tree with no .git, for this module's tests only


def tearDownModule() -> None:
    _NO_GIT.stop()

BLOCK_BYTES = 256 * 56 * 1024  # the simulator's block on the 7B profile


def _fleet(path: Path) -> Path:
    """A made-up fleet of two agents in the form of a fleet file (copack-fleet/1)."""
    tool = {"name": "x", "op": "sleep", "ms": 2500.0, "n_calls": 1}
    doc = {
        "schema": "copack-fleet/1", "workload_id": "made-up-n2-s1", "seed": 1,
        "source": {"kind": "synthetic", "name": "test", "licence": "none"},
        "scaling": {"max_context_tokens": 28672},
        "agents": [
            {"agent_id": "a0", "numeric_id": 1, "arrival_ms": 1000.0,
             "calls": [
                 {"initiator": "user", "gap_ms": 500.0, "tool": None, "gap_after_tool_ms": 0.0,
                  "prompt_tokens": 1000, "cached_tokens": 0, "output_tokens": 50},
                 {"initiator": "agent", "gap_ms": 0.0, "tool": tool, "gap_after_tool_ms": 100.0,
                  "prompt_tokens": 1500, "cached_tokens": 1000, "output_tokens": 60},
             ],
             "end": {"tool": {**tool, "ms": 300.0}, "gap_ms": 700.0}},
            {"agent_id": "a1", "numeric_id": 2, "arrival_ms": 0.0,
             "calls": [
                 {"initiator": "user", "gap_ms": 0.0, "tool": {**tool, "ms": None}, "gap_after_tool_ms": 250.0,
                  "prompt_tokens": 4000, "cached_tokens": 0, "output_tokens": 10},
                 {"initiator": "user", "gap_ms": 9000.0, "tool": None, "gap_after_tool_ms": 0.0,
                  "prompt_tokens": 4100, "cached_tokens": 4000, "output_tokens": 10},
             ],
             "end": {"tool": None, "gap_ms": 0.0}},
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class TestStudyLevels(unittest.TestCase):
    def test_study_is_every_level_of_the_study(self) -> None:
        jobs = _args("--evict", "study", "--sched", "fcfs")
        self.assertEqual([j["evict"] for j in jobs],
                         ["lru", "arc", "closed_only", "phase_eta_v1", "ttl_hold", "idle_share", "phase_eta_v1_oracle"])
        self.assertEqual([j["oracle"] for j in jobs], [False] * 6 + [True])

    def test_the_new_levels_replay_as_they_ran_and_give_the_gap(self) -> None:
        for level in ("ttl_hold", "idle_share"):
            row = matrix.run_cell({"seed": TEST_SEED, "evict": level, "sched": "fcfs", "replay": True,
                                   "close_on_exit": True})
            self.assertEqual(row["stream"], f"kv_sim:{level}")
            self.assertEqual(row["own_stream_self_misses"], row["nvme_hit_blocks"], level)
            # The simulator retains no block, so the reference is MIN.
            self.assertEqual(row["own_stream_reference_misses"], row["own_stream_min_misses"])
            gap = row["own_stream_self_misses"] - row["own_stream_reference_misses"]
            self.assertGreaterEqual(gap, 0)
            self.assertEqual((row["gap_blocks"], row["gap_tokens"], row["gap_bytes"]),
                             (gap, gap * 256, gap * BLOCK_BYTES))

    def test_a_run_with_its_own_rule_constants(self) -> None:
        job = {"seed": TEST_SEED, "evict": "ttl_hold", "sched": "fcfs", "replay": True,
               "rules": {"hold_reload_s_per_block": 5.0, "hold_min_records": 3}, "rules_tag": "t"}
        row = matrix.run_cell(job)
        self.assertIn("rule_params=t", row["cell_extra"])
        self.assertEqual(row["own_stream_self_misses"], row["nvme_hit_blocks"])
        self.assertIs(srvmod.PhaseAwareCachePolicy, PhaseAwareCachePolicy)
        plain = matrix.run_cell({k: v for k, v in job.items() if not k.startswith("rules")})
        self.assertNotIn("rule_params", plain["cell_extra"])
        # A hold of many seconds a block changes what is evicted.
        self.assertNotEqual(row["nvme_hit_blocks"], plain["nvme_hit_blocks"])


class TestFleetFile(unittest.TestCase):
    def test_the_mapping_of_contract_1_4_by_hand(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace, workload_id = matrix.fleet_file_trace(_fleet(Path(td) / "f.json"))
        self.assertEqual(workload_id, "made-up-n2-s1")
        a0, a1 = trace["agents"]
        # a0 starts after its arrival and the gap before call 0 (no tool).
        self.assertEqual((a0["agent_id"], a0["numeric_id"], a0["stagger_s"]), ("a0", 1, 1.5))
        # Turn 0 is followed by call 1's tool (2.5 s) and gap (0.1 s).
        self.assertEqual(a0["turns"][0], {"turn_idx": 0, "prompt_tokens": 1000, "new_tokens": 1000,
                                          "output_tokens": 50, "tool_sleep_s": 2.5, "human_idle_s": 0.1,
                                          "turn_kind": "medium"})
        # Turn 1 is followed by `end`: tool 0.3 s, gap 0.7 s.
        self.assertEqual(a0["turns"][1], {"turn_idx": 1, "prompt_tokens": 1500, "new_tokens": 500,
                                          "output_tokens": 60, "tool_sleep_s": 0.3, "human_idle_s": 0.7,
                                          "turn_kind": "short"})
        # a1: a null `ms` counts as 0; the next call is a user turn.
        self.assertEqual(a1["stagger_s"], 0.25)
        self.assertEqual((a1["turns"][0]["tool_sleep_s"], a1["turns"][0]["human_idle_s"],
                          a1["turns"][0]["turn_kind"]), (0.0, 9.0, "human_wait"))
        self.assertEqual((a1["turns"][1]["new_tokens"], a1["turns"][1]["tool_sleep_s"],
                          a1["turns"][1]["human_idle_s"]), (100, 0.0, 0.0))

    def test_a_file_of_another_form_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "b.json"
            for doc in ({"schema": "other/1", "agents": [{}]}, {"schema": "copack-fleet/1", "agents": []},
                        {"schema": "copack-fleet/1", "agents": [{"agent_id": "a", "numeric_id": 1, "calls": []}]}):
                bad.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    matrix.fleet_file_trace(bad)

    def test_the_matrix_runs_a_fleet_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = str(_fleet(Path(td) / "f.json"))
            jobs = _args("--fleet-file", path, "--cpu-kv-gb", "0.25,3.0", "--evict", "study",
                         "--seeds", "7,8", "--settings", "A,B", "--replay")
            # One fixed workload: 2 tiers x 2 settings x 7 levels x 2 schedulers, one seed.
            self.assertEqual(len(jobs), 56)
            self.assertEqual({j["seed"] for j in jobs}, {7})
            job = next(j for j in jobs if j["evict"] == "idle_share" and j["tier"] == 0.25 and j["close_on_exit"])
            row = matrix.run_cell(job)
        self.assertEqual((row["workload_id"], row["fleet_n"], row["trace"]), ("made-up-n2-s1", 2, "fleet_file"))
        self.assertEqual(row["cell_label"], "fleet-f")
        self.assertEqual(row["own_stream_self_misses"], row["nvme_hit_blocks"])


if __name__ == "__main__":
    unittest.main()
