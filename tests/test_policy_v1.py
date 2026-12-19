"""phase_eta_v1: the estimator fixes of inference audit part 6 item 6. Simulator-only."""

from __future__ import annotations

import unittest

from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy, V1Params

T0 = 1000.0


def _ent(phase: str, ts: float, **kw) -> dict:
    d = {"phase": phase, "ts": ts, "expected_tool_s": kw.pop("tool", 3.0), "est_prefill_toks": 1024}
    d.update(kw)
    return d


def _policy(params: V1Params | None = None) -> PhaseAwareCachePolicy:
    return PhaseAwareCachePolicy(mode="phase_eta_v1", v1_params=params)


def _order(pol: PhaseAwareCachePolicy, blocks: dict[str, str], now: float) -> list[str]:
    """Insert one block per agent and return the full eviction order."""
    for b, aid in blocks.items():
        pol.put(b, agent_id=aid)
    return pol.select_victims(count=len(blocks), now=now)


class TestV1Fixes(unittest.TestCase):
    def test_a_idle_uses_observed_idle_time(self) -> None:
        """An agent whose idle phases have been short is kept over an ACTING
        agent with a long tool time (v0 always evicts IDLE first)."""
        pol = _policy(V1Params(idle_prior_s=20.0, overdue_mult=1.0))
        # a0: one observed idle phase of 1 s.
        pol.set_phases_direct({"a0": _ent("IDLE", T0)})
        pol.set_phases_direct({"a0": _ent("THINKING", T0 + 1.0)})
        pol.set_phases_direct({"a0": _ent("IDLE", T0 + 2.0), "a1": _ent("ACTING", T0 + 2.0, tool=10.0)},
                              priority_enabled=False)
        self.assertAlmostEqual(pol._idle_ewma_agent["a0"], 1.0)
        self.assertEqual(_order(pol, {"x0": "a0", "x1": "a1"}, now=T0 + 2.2), ["x1", "x0"])
        v0 = PhaseAwareCachePolicy(mode="auto_belady")
        v0.set_phases_direct({"a0": _ent("IDLE", T0 + 2.0), "a1": _ent("ACTING", T0 + 2.0, tool=10.0)})
        self.assertEqual(_order(v0, {"x0": "a0", "x1": "a1"}, now=T0 + 2.2), ["x0", "x1"])

    def test_overdue_agent_is_no_longer_kept(self) -> None:
        """An agent far past its tool time (one that never returns) gets a
        growing estimate; v0 floors it at 0.05 s and keeps it."""
        tbl = {"old": _ent("ACTING", T0, tool=1.0), "new": _ent("ACTING", T0 + 99.0, tool=5.0)}
        pol = _policy()
        pol.set_phases_direct(tbl, priority_enabled=False)
        self.assertEqual(_order(pol, {"x_old": "old", "x_new": "new"}, now=T0 + 100.0), ["x_old", "x_new"])
        v0 = PhaseAwareCachePolicy(mode="auto_belady")
        v0.set_phases_direct(tbl, priority_enabled=False)
        self.assertEqual(_order(v0, {"x_old": "old", "x_new": "new"}, now=T0 + 100.0), ["x_new", "x_old"])

    def test_b_thinking_order_follows_published_deadline(self) -> None:
        pol = _policy(V1Params(eta_quantum_s=0.01, service_prior_s=1.0))
        tbl = {
            # a0 arrived first but its deadline is later.
            "a0": _ent("THINKING", T0, eta_s=30.0, eta_is_deadline=True),
            "a1": _ent("THINKING", T0 + 1.0, eta_s=2.0, eta_is_deadline=True),
        }
        pol.set_phases_direct(tbl, priority_enabled=True)
        self.assertEqual(_order(pol, {"x0": "a0", "x1": "a1"}, now=T0 + 1.5), ["x0", "x1"])
        # Under FCFS the deadline is ignored: arrival order is the queue order.
        pol2 = _policy(V1Params(eta_quantum_s=0.01, service_prior_s=1.0))
        pol2.set_phases_direct(tbl, priority_enabled=False)
        self.assertEqual(_order(pol2, {"x0": "a0", "x1": "a1"}, now=T0 + 1.5), ["x1", "x0"])

    def test_c_service_interval_from_finishes_under_backlog(self) -> None:
        pol = _policy()
        pol.set_phases_direct({"a": _ent("THINKING", T0), "b": _ent("THINKING", T0), "c": _ent("THINKING", T0)})
        pol.set_phases_direct({"a": _ent("ACTING", T0 + 2.0), "b": _ent("THINKING", T0), "c": _ent("THINKING", T0)})
        pol.set_phases_direct({"a": _ent("ACTING", T0 + 2.0), "b": _ent("ACTING", T0 + 2.4), "c": _ent("THINKING", T0)})
        self.assertAlmostEqual(pol._svc_ewma, 0.4)
        # c finishes with nobody else waiting: no sample.
        pol.set_phases_direct({"a": _ent("ACTING", T0 + 2.0), "b": _ent("ACTING", T0 + 2.4), "c": _ent("ACTING", T0 + 9.0)})
        self.assertAlmostEqual(pol._svc_ewma, 0.4)

    def test_d_missing_slot_keeps_last_phase(self) -> None:
        pol = _policy()
        pol.set_phases_direct({"a0": _ent("ACTING", T0, tool=50.0), "a1": _ent("IDLE", T0)})
        pol.set_phases_direct({"a1": _ent("IDLE", T0)})  # a0's slot read failed
        self.assertEqual(pol._agent_phases["a0"].phase, "ACTING")
        v0 = PhaseAwareCachePolicy(mode="auto_belady")
        v0.set_phases_direct({"a0": _ent("ACTING", T0)})
        v0.set_phases_direct({"a1": _ent("IDLE", T0)})
        self.assertNotIn("a0", v0._agent_phases)

    def test_closed_shared_and_unknown_keep_their_classes(self) -> None:
        pol = _policy()
        pol.set_phases_direct({"a": _ent("CLOSED", T0), "b": _ent("IDLE", T0), "c": _ent("ACTING", T0)})
        pol.put("s", agent_id="b")
        pol.put("s", agent_id="c")  # two live owners: SHARED, last
        order = _order(pol, {"xa": "a", "xu": "zz", "xc": "c"}, now=T0 + 1.0)
        self.assertEqual(order[0], "xa")  # CLOSED first
        self.assertEqual(order[1], "xu")  # UNKNOWN owner
        self.assertEqual(pol.select_victims(count=1, now=T0 + 1.0), ["s"])

    def test_equal_estimates_fall_back_to_lru(self) -> None:
        pol = _policy()
        pol.set_phases_direct({"a": _ent("ACTING", T0), "b": _ent("ACTING", T0)})
        self.assertEqual(_order(pol, {"x1": "b", "x2": "a", "x3": "b"}, now=T0 + 1.0), ["x1", "x2", "x3"])

    def test_v0_scoring_is_unchanged(self) -> None:
        """The v1 bookkeeping runs in the v1 mode only."""
        v0 = PhaseAwareCachePolicy(mode="auto_belady")
        v0.set_phases_direct({"a": _ent("IDLE", T0)})
        v0.set_phases_direct({"a": _ent("THINKING", T0 + 1.0)})
        self.assertEqual(v0._idle_ewma_agent, {})
        self.assertEqual(v0._obs_last, {})


if __name__ == "__main__":
    unittest.main()
