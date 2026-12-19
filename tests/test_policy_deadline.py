"""Deadline publishing (contract 4b): compute_priority(..., publish_deadline=True)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.priority_proxy import PrioritySchedulerHelper
from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy

from test_policy_lib import run_sim


class TestDeadlinePublishing(unittest.TestCase):
    def _helper(self, **kw) -> PrioritySchedulerHelper:
        h = PrioritySchedulerHelper(**kw)
        h._epoch_ts = 500.0
        return h

    def test_default_writes_nothing_new(self) -> None:
        h = self._helper()
        h.set_agent_phase("a", "THINKING", est_prefill_toks=2000, flush=False)
        before = dict(h._phases["a"])
        p = h.compute_priority("a", 2000, now_ts=510.0)
        self.assertEqual(h._phases["a"], before)
        self.assertIsNone(h._phases["a"]["eta_s"])
        self.assertFalse(h._phases["a"]["eta_is_deadline"])
        self.assertEqual(p, 10000 + 4000)

    def test_publish_sets_eta_from_ts_and_keeps_the_rest(self) -> None:
        h = self._helper()
        h.set_agent_phase("a", "THINKING", est_prefill_toks=2000, expected_tool_s=1.5, flush=False)
        rec = dict(h._phases["a"])
        p_plain = h.compute_priority("a", 2000, now_ts=510.0)
        p = h.compute_priority("a", 2000, now_ts=510.0, publish_deadline=True)
        self.assertEqual(p, p_plain)  # the return value does not change
        new = h._phases["a"]
        for k in ("phase", "ts", "est_prefill_toks", "expected_tool_s"):
            self.assertEqual(new[k], rec[k], k)
        self.assertTrue(new["eta_is_deadline"])
        self.assertAlmostEqual(new["eta_s"], 500.0 + p / 1000.0 - rec["ts"])
        # A reader recovers the time left to the deadline.
        self.assertAlmostEqual(rec["ts"] + new["eta_s"], 500.0 + p / 1000.0)

    def test_no_phase_record_means_nothing_is_written(self) -> None:
        h = self._helper()
        h.compute_priority("ghost", 100, now_ts=501.0, publish_deadline=True)
        self.assertNotIn("ghost", h._phases)

    def test_deadline_can_be_negative(self) -> None:
        h = self._helper()
        h.set_agent_phase("a", "THINKING", est_prefill_toks=100, flush=False)
        ts = h._phases["a"]["ts"]
        # A large deferral credit puts the deadline before the record's ts.
        h._history["a"].consecutive_deferrals = 20
        p = h.compute_priority("a", 100, now_ts=ts, publish_deadline=True)
        self.assertLess(h._phases["a"]["eta_s"], 0.0)
        self.assertAlmostEqual(h._phases["a"]["eta_s"], 500.0 + p / 1000.0 - ts)

    def test_shared_memory_slot_carries_the_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shm = PhaseMapSHM(Path(td) / "phases.bin", create=True)
            h = self._helper(phase_shm=shm)
            h.set_agent_phase("a", "THINKING", est_prefill_toks=2000)
            h.set_agent_phase("b", "ACTING", est_prefill_toks=10, eta_s=4.0)
            p = h.compute_priority("a", 2000, publish_deadline=True)
            reader = PhaseMapSHM(Path(td) / "phases.bin", create=False)
            snap = reader.read_if_changed(force=True)
            a, b = snap.agents["a"], snap.agents["b"]
            self.assertTrue(a["eta_is_deadline"])
            self.assertEqual(a["phase"], "THINKING")
            self.assertEqual(a["est_prefill_toks"], 2000)
            self.assertAlmostEqual(a["ts"] + a["eta_s"], 500.0 + p / 1000.0, places=3)  # float32 slot
            self.assertFalse(b["eta_is_deadline"])
            self.assertAlmostEqual(b["eta_s"], 4.0)
            # bit 0 stays has_eta, bit 1 is the deadline flag
            raw = struct_flags(reader, 0)
            self.assertEqual(raw, 3)
            self.assertEqual(struct_flags(reader, 1), 1)
            reader.close()
            shm.close()

    def test_json_phase_map_has_the_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "phases.json"
            h = self._helper(phase_map_path=path)
            h.set_agent_phase("a", "THINKING", est_prefill_toks=2000)
            h.compute_priority("a", 2000, publish_deadline=True)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(raw["agents"]["a"]["eta_is_deadline"])
            pol = PhaseAwareCachePolicy(phase_map_path=path)
            self.assertTrue(pol.maybe_reload_phases(force=True))
            self.assertTrue(pol._agent_phases["a"].eta_is_deadline)

    def test_missing_key_means_false(self) -> None:
        pol = PhaseAwareCachePolicy()
        pol.set_phases_direct({"a": {"phase": "IDLE", "ts": 1.0, "eta_s": 3.0}})
        self.assertFalse(pol._agent_phases["a"].eta_is_deadline)

    def test_eta_s_mode_does_not_read_a_deadline_as_a_time_to_next_use(self) -> None:
        pol = PhaseAwareCachePolicy(mode="eta_s")
        pol.set_phases_direct({"a": {"phase": "ACTING", "ts": 1.0, "eta_s": 0.1, "eta_is_deadline": True}})
        pol.put("k", agent_id="a")
        self.assertEqual(pol._classify_key("k", 2.0)[0], 1)

    def test_simulator_publishing_changes_no_old_policy(self) -> None:
        for pol in ("lru", "auto_belady", "arc"):
            a = run_sim(pol, "priority", 7)
            b = run_sim(pol, "priority", 7, publish_deadline=True)
            self.assertEqual(a, b, pol)


def struct_flags(reader: PhaseMapSHM, slot: int) -> int:
    off = 64 + slot * 64 + 5
    return reader._mm[off]


if __name__ == "__main__":
    unittest.main()
