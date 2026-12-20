"""PL2 modes for E-KV-2: closed_only (cell 8) and phase_eta_v1_oracle (cell 9). Simulator-only."""

from __future__ import annotations

import unittest

from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy

from test_policy_lib import run_sim

T0 = 1000.0


def _ent(phase: str, ts: float = T0, **kw) -> dict:
    d = {"phase": phase, "ts": ts, "expected_tool_s": 3.0, "est_prefill_toks": 1024}
    d.update(kw)
    return d


class TestClosedOnly(unittest.TestCase):
    def test_lru_order_with_closed_first(self) -> None:
        pol = PhaseAwareCachePolicy(mode="closed_only")
        pol.set_phases_direct({"a": _ent("IDLE"), "b": _ent("THINKING"), "c": _ent("CLOSED")})
        for k, aid in (("x1", "b"), ("x2", "a"), ("x3", "c"), ("x4", None)):
            pol.put(k, agent_id=aid)
        pol.put("s", agent_id="a")
        pol.put("s", agent_id="b")  # two live owners: no pin in this mode
        self.assertEqual(pol.select_victims(count=5, now=T0), ["x3", "x1", "x2", "x4", "s"])
        self.assertEqual(pol.stats["evicted_closed"], 1)

    def test_block_with_a_closed_and_a_live_owner_is_not_closed(self) -> None:
        pol = PhaseAwareCachePolicy(mode="closed_only")
        pol.set_phases_direct({"a": _ent("CLOSED"), "b": _ent("IDLE")})
        pol.put("y", agent_id="b")
        pol.put("m", agent_id="a")
        pol.put("m", agent_id="b")
        self.assertEqual(pol.select_victims(count=2, now=T0), ["y", "m"])

    def test_equals_lru_when_nobody_is_closed(self) -> None:
        a = run_sim("closed_only", "priority", 7)
        b = run_sim("lru", "priority", 7)
        self.assertEqual(a["nvme_hit_blocks"], b["nvme_hit_blocks"])
        self.assertEqual(a["cpu_hit_blocks"], b["cpu_hit_blocks"])


class TestOracle(unittest.TestCase):
    def test_true_time_to_next_use_orders_eviction(self) -> None:
        pol = PhaseAwareCachePolicy(mode="phase_eta_v1_oracle")
        # Both ACTING with the same tool estimate; the oracle says a returns
        # in 1 s and b in 40 s.
        pol.set_phases_direct({"a": _ent("ACTING", eta_s=1.0), "b": _ent("ACTING", eta_s=40.0)},
                              priority_enabled=False)
        pol.put("xa", agent_id="a")
        pol.put("xb", agent_id="b")
        self.assertEqual(pol.select_victims(count=1, now=T0 + 0.5), ["xb"])
        v1 = PhaseAwareCachePolicy(mode="phase_eta_v1")
        v1.set_phases_direct({"a": _ent("ACTING", eta_s=1.0), "b": _ent("ACTING", eta_s=40.0)},
                             priority_enabled=False)
        v1.put("xa", agent_id="a")
        v1.put("xb", agent_id="b")
        self.assertEqual(v1.select_victims(count=1, now=T0 + 0.5), ["xa"])  # LRU tie-break

    def test_published_deadline_is_not_an_oracle_value(self) -> None:
        pol = PhaseAwareCachePolicy(mode="phase_eta_v1_oracle")
        pol.set_phases_direct({"a": _ent("ACTING", eta_s=99.0, eta_is_deadline=True),
                               "b": _ent("ACTING", eta_s=1.0)}, priority_enabled=False)
        pol.put("xa", agent_id="a")
        pol.put("xb", agent_id="b")
        self.assertEqual(pol.select_victims(count=1, now=T0 + 0.5), ["xa"])

    def test_simulator_run_with_oracle_driver(self) -> None:
        r = run_sim("phase_eta_v1_oracle", "fcfs", 7, oracle=True)
        self.assertGreater(r["policy_stats"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main()
