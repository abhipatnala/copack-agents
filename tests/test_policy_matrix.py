"""The simulator matrix: its cells are options, closed_only is a
level, and no test runs a held-out seed. Simulator-only."""

from __future__ import annotations

import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.kv_replay as kv_replay
import benchmarks.kv_sim_matrix as matrix
from benchmarks.workloads import TRACE_SHAPES, generate_trace, shaped_trace

from test_policy_access_log import _Req, load_plugin_with_fake_vllm
from test_policy_lib import HELD_OUT_SEEDS, TEST_SEED, no_git_env, run_sim

_NO_GIT = mock.patch.dict(os.environ, no_git_env())


def setUpModule() -> None:
    _NO_GIT.start()  # the commit of a row in a tree with no .git, for this module's tests only


def tearDownModule() -> None:
    _NO_GIT.stop()


def _args(*argv: str) -> argparse.Namespace:
    """Parse matrix options the way main() does, without running anything."""
    captured: dict[str, argparse.Namespace] = {}

    def fake_run(jobs, workers):
        captured["jobs"] = jobs
        return []

    with tempfile.TemporaryDirectory() as td, mock.patch.object(matrix, "run_jobs", fake_run), \
            mock.patch("builtins.print"):
        matrix.main(["--out", str(Path(td) / "o.jsonl"), *argv])
    return captured["jobs"]


class TestCellsAreOptions(unittest.TestCase):
    def test_matrix_default_seed_is_not_held_out(self) -> None:
        self.assertEqual({j["seed"] for j in _args()}, {TEST_SEED})
        self.assertNotIn(TEST_SEED, HELD_OUT_SEEDS)

    def test_matrix_column_is_named_for_its_stream(self) -> None:
        row = matrix.run_cell({"seed": TEST_SEED, "evict": "closed_only", "sched": "fcfs", "replay": True})
        self.assertEqual(row["stream"], "kv_sim:closed_only")
        self.assertEqual(row["stream_sizes"], "uniform")
        self.assertIn("own_stream_min_misses", row)
        self.assertLessEqual(row["own_stream_min_misses"], row["nvme_hit_blocks"])
        self.assertEqual(row["own_stream_self_misses"], row["nvme_hit_blocks"])
        self.assertNotIn("replay_min_misses", row)

    def test_study46_is_46_cells(self) -> None:
        jobs = _args("--cells", "study46", "--seeds", "7", "--evict", "lru", "--settings", "A,B")
        cells = {(j["label"], j["tier"], j["sched"]) for j in jobs}
        self.assertEqual(len(cells), 46)
        self.assertEqual(len(jobs), 92)  # two settings
        self.assertEqual({j["close_on_exit"] for j in jobs}, {False, True})
        labels = {j["label"] for j in jobs}
        self.assertEqual(labels, {"base", "longtool5", "longtool20", "burst0", "waves", "fleet48", "T1", "T2",
                                  "T5", "T3n64", "bimodal", "heavytail", "idleshort", "idlemix"})
        self.assertEqual(sorted({j["tier"] for j in jobs if j["label"] == "base"}), [0.5, 1.0, 1.5, 2.0, 3.0, 6.0])
        self.assertEqual(sorted({j["tier"] for j in jobs if j["label"] == "heavytail"}), [1.5, 3.0])

    def test_trace_tier_fleet_and_shape_options(self) -> None:
        jobs = _args("--trace", "T2", "--cpu-kv-gb", "1.0,2.0", "--fleet-n", "30", "--shape", "base,heavytail",
                     "--evict", "lru", "--sched", "fcfs")
        self.assertEqual(len(jobs), 4)
        self.assertEqual({(j["trace"], j["tier"], j["fleet_n"], j["shape"]) for j in jobs},
                         {("T2", 1.0, 30, "base"), ("T2", 2.0, 30, "base"),
                          ("T2", 1.0, 30, "heavytail"), ("T2", 2.0, 30, "heavytail")})
        with self.assertRaises(ValueError):
            _args("--shape", "nonsense")

    def test_row_carries_the_cell(self) -> None:
        row = matrix.run_cell({"seed": TEST_SEED, "evict": "lru", "sched": "vft", "trace": "T1", "tier": 1.0,
                               "shape": "longtool5", "close_on_exit": True, "label": "x"})
        self.assertEqual(row["trace"], "T1_adversarial_n24")
        self.assertEqual((row["fleet_n"], row["cpu_kv_gb"], row["shape"], row["setting"]), (24, 1.0, "longtool5", "B"))
        self.assertEqual(row["workload_id"], f"T1_adversarial_n24-n24-s{TEST_SEED}-longtool5")
        self.assertIn("cpu_kv_gb=1.0", row["cell_extra"])
        self.assertIn("shape=longtool5", row["cell_extra"])

    def test_default_cell_is_the_old_cell(self) -> None:
        a = matrix.run_cell({"seed": TEST_SEED, "evict": "lru", "sched": "fcfs"})
        b = run_sim("lru", "fcfs", TEST_SEED)
        for k in ("nvme_hit_blocks", "cpu_hit_blocks", "makespan_s", "ttft_p50_ms"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual((a["fleet_n"], a["cpu_kv_gb"], a["shape"], a["setting"]), (16, 3.0, "base", "A"))


class TestShapes(unittest.TestCase):
    def test_base_is_the_trace_itself(self) -> None:
        self.assertEqual(shaped_trace("T4_real_prompts_n16", 7), generate_trace("T4_real_prompts_n16", seed=7))

    def test_each_shape_changes_what_it_says(self) -> None:
        base = generate_trace("T4_real_prompts_n16", seed=7)
        tools = [t["tool_sleep_s"] for a in base["agents"] for t in a["turns"]]
        x5 = shaped_trace("T4_real_prompts_n16", 7, "longtool5")
        self.assertEqual([t["tool_sleep_s"] for a in x5["agents"] for t in a["turns"]],
                         [round(v * 5.0, 3) for v in tools])
        self.assertEqual({a["stagger_s"] for a in shaped_trace("T4_real_prompts_n16", 7, "burst0")["agents"]}, {0.0})
        self.assertEqual(sorted({a["stagger_s"] for a in shaped_trace("T4_real_prompts_n16", 7, "waves")["agents"]}),
                         [0.0, 12.0, 24.0, 36.0])
        bi = shaped_trace("T4_real_prompts_n16", 7, "bimodal")
        self.assertEqual({t["tool_sleep_s"] for a in bi["agents"] for t in a["turns"]}, {0.3, 30.0})
        short = shaped_trace("T4_real_prompts_n16", 7, "idleshort")
        self.assertTrue(all(0.5 <= t["human_idle_s"] <= 2.0 for a in short["agents"] for t in a["turns"]))
        for shape in TRACE_SHAPES:
            self.assertEqual(shaped_trace("T4_real_prompts_n16", 7, shape), shaped_trace("T4_real_prompts_n16", 7, shape))

    def test_fleet_size(self) -> None:
        tr = shaped_trace("T4_real_prompts_n16", 7, fleet_n=48)
        self.assertEqual(len(tr["agents"]), 48)
        self.assertEqual(len({a["agent_id"] for a in tr["agents"]}), 48)
        self.assertEqual([a["numeric_id"] for a in tr["agents"]], list(range(1, 49)))
        self.assertEqual(tr["agents"][47]["stagger_s"], 4.7)
        self.assertEqual(len(shaped_trace("T4_real_prompts_n16", 7, fleet_n=5)["agents"]), 5)
        with self.assertRaises(ValueError):
            shaped_trace("T4_real_prompts_n16", 7, fleet_n=0)


class TestClosedOnlyIsALevel(unittest.TestCase):
    def test_default_levels_hold_closed_only(self) -> None:
        self.assertIn("closed_only", matrix.DEFAULT_LEVELS)
        self.assertIn("closed_only", kv_replay.DEFAULT_POLICIES)
        self.assertIn("closed_only", {j["evict"] for j in _args()})

    def test_lru_row_has_the_closed_only_replay(self) -> None:
        row = matrix.run_cell({"seed": TEST_SEED, "evict": "lru", "sched": "fcfs", "replay": True,
                               "close_on_exit": True})
        for level in ("lru", "arc", "closed_only", "auto_belady", "phase_eta_v1"):
            self.assertIn(f"own_stream_{level}_misses", row)
            self.assertLessEqual(row["own_stream_min_misses"], row[f"own_stream_{level}_misses"])
        self.assertLess(row["own_stream_closed_only_misses"], row["own_stream_lru_misses"])

    def test_simulator_level(self) -> None:
        a = run_sim("closed_only", "fcfs", TEST_SEED, close_on_exit=True)
        b = run_sim("lru", "fcfs", TEST_SEED, close_on_exit=True)
        self.assertGreater(a["policy_stats"]["evicted_closed"], 0)
        self.assertLess(a["nvme_hit_blocks"], b["nvme_hit_blocks"])

    def test_vllm_hook_level(self) -> None:
        """Through the stand-in base class: LRU order, CLOSED agents' blocks first."""
        mod, Chunk = load_plugin_with_fake_vllm()
        with tempfile.TemporaryDirectory() as td:
            env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": "closed_only"}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("COPACK_ACCESS_LOG", None)
                pol = mod.VLLMPhaseAwareCachePolicy(8)
            self.assertEqual(pol._core.mode, "closed_only")
            for k, aid in enumerate(["idle", "think", "closed", "act"]):
                pol.insert(("k", k), Chunk(), _Req(aid, "r"))
            pol._core.set_phases_direct({"idle": "IDLE", "think": "THINKING", "closed": "CLOSED", "act": "ACTING"})
            got = [key for key, _ in pol.evict(4, set())]
            self.assertEqual(got, [("k", 2), ("k", 0), ("k", 1), ("k", 3)])
            self.assertEqual(pol._core.stats["evicted_closed"], 1)


if __name__ == "__main__":
    unittest.main()
