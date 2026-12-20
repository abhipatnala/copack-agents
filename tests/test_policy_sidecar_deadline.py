"""The vLLM hook keeps the deadline flag in the sidecar.

A GPU run records the sidecar once. Without the flag, a replay reads a
published deadline as a time to the next use. vLLM is not installed here,
so the plugin runs against the stand-in base class.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks.kv_replay import PhaseTier, load_log
from copack_agents.access_log import ACCESS_LOG_ENV, AUX_SUFFIX
from copack_agents.priority_proxy import PrioritySchedulerHelper
from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy

from test_policy_access_log import _Req, load_plugin_with_fake_vllm
from test_policy_lib import read_jsonl


class TestSidecarKeepsDeadlineFlag(unittest.TestCase):
    def test_phase_table_dict_has_the_flag(self) -> None:
        pol = PhaseAwareCachePolicy(mode="phase_eta_v1")
        pol.set_phases_direct(
            {"a": {"phase": "THINKING", "ts": 10.0, "eta_s": 4.0, "eta_is_deadline": True},
             "b": {"phase": "ACTING", "ts": 10.0, "eta_s": 2.0}}, now=10.0)
        table = pol.phase_table_dict()
        self.assertIs(table["a"]["eta_is_deadline"], True)
        self.assertIs(table["b"]["eta_is_deadline"], False)

    def test_deadline_goes_through_the_plugin_into_the_sidecar_and_back(self) -> None:
        mod, Chunk = load_plugin_with_fake_vllm()
        with tempfile.TemporaryDirectory() as td:
            pmap = Path(td) / "phases.json"
            log = Path(td) / "live.jsonl"
            helper = PrioritySchedulerHelper(phase_map_path=pmap)
            env = {ACCESS_LOG_ENV: str(log), "COPACK_PHASE_MAP_PATH": str(pmap),
                   "COPACK_POLICY_MODE": "phase_eta_v1", "COPACK_KV_CHUNK_BYTES": "4096"}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("COPACK_PHASE_SHM_PATH", None)
                os.environ.pop("COLOC_PHASE_SHM_PATH", None)
                pol = mod.VLLMPhaseAwareCachePolicy(2)
            # Two agents wait for the GPU; "late" arrives second with the earlier deadline.
            helper.set_agent_phase("early", "THINKING", est_prefill_toks=9000)
            helper.set_agent_phase("late", "THINKING", est_prefill_toks=100)
            p_early = helper.compute_priority("early", 9000, publish_deadline=True)
            p_late = helper.compute_priority("late", 100, publish_deadline=True)
            self.assertLess(p_late, p_early)
            helper.set_agent_phase("tool", "ACTING", est_prefill_toks=100, eta_s=2.5)
            pol.insert(("k", 1), Chunk(), _Req("early", "cmpl-1"))
            pol.insert(("k", 2), Chunk(), _Req("late", "cmpl-2"))
            self.assertEqual(len(pol.evict(1, set())), 1)
            pol._alog.close()

            phase_lines = [a for a in read_jsonl(str(log) + AUX_SUFFIX) if a["ev"] == "phase"]
            self.assertEqual(len(phase_lines), 1)
            agents = phase_lines[0]["agents"]
            self.assertIs(agents["early"]["eta_is_deadline"], True)
            self.assertIs(agents["late"]["eta_is_deadline"], True)
            self.assertIs(agents["tool"]["eta_is_deadline"], False)
            self.assertAlmostEqual(agents["tool"]["eta_s"], 2.5)

            # The replay rebuilds the same table: the deadline is a deadline again.
            (seg,) = load_log(log)
            tier = PhaseTier(seg.capacity, "phase_eta_v1", 0.0)
            for op in seg.ops:
                if op.kind == "phase":
                    tier.phase(op)
            got = tier.pol._agent_phases
            self.assertTrue(got["early"].eta_is_deadline)
            self.assertTrue(got["late"].eta_is_deadline)
            self.assertFalse(got["tool"].eta_is_deadline)


if __name__ == "__main__":
    unittest.main()
