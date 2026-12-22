"""E1, the fleet harness: the answer signal. Every set-up is told at the file's answer time whether a tool follows.

The rule is in _run_replay_agent of benchmarks/messy_real_world_stress.py.
Every test runs the mock VM runtime. The times of the mock mean
nothing; the signals, their order and their place against T are the result.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from typing import Any

import benchmarks.agent_swap as asw
import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.messy_real_world_stress as messy
import benchmarks.real_agent_stress as ras

from fleet_vm_support import run_fleet, small_fleet
from test_e1_harness import numbered
from test_harness_fc_support import patched, short_tmpdir

# The run script's numbers: 2 stock snapshot, 3 CoPack, 4 CoPack with the gate, 5 swap that follows the phase.
SETUPS = {
    "2 snap_full": ({"sandbox_mode": "snap_full"}, False),
    "3 copack": ({"sandbox_mode": "copack"}, False),
    "4 copack, gate on": ({"sandbox_mode": "copack"}, True),
    "5 swap_agent": ({"sandbox_mode": "swap_agent", "swap_max_mb": 4096}, False),
}
AID = "dev_0000"
NEAR_S = 0.25  # how close two moments of one thread must be to count as one moment, on a busy host


def one_session(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """One agent whose calls take the given keys; a call with `sched_ms` has a tool with that fixed time."""
    fleet = small_fleet(1, calls=len(calls))
    agent = fleet["agents"][0]
    agent["arrival_ms"] = 0.0
    for k, (c, keys) in enumerate(zip(agent["calls"], calls)):
        c.update(gap_ms=0.0, initiator="user" if k == 0 else "agent")
        c.update(keys)
        if "sched_ms" in keys:
            c.setdefault("idle_before_ms", 0.0)
        else:
            c["tool"] = None
    messy.validate_fleet(fleet)
    return fleet


def traced(td: Any, name: str, fleet: dict[str, Any], overlay: dict[str, Any] | None = None, gate: bool = False,
           answer_delay_s: dict[int, float] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    """Replay `fleet` and record what the runtime was told. Returns (row, command rows, the trace).

    The trace's `events` are (fleet time in s, what) for AID. `answer_delay_s`
    makes the answer of a call (by its index) come that much later: with no
    delay the stub answers at once, as a real server that is quicker than the file.
    """
    coord_cls = ras.CoLocatedSandboxCoordinator
    real = {k: getattr(coord_cls, k) for k in ("llm_submitted", "llm_answered", "agent_idle", "acquire_hot")}
    real_on_phase = fcr.FCSandboxRuntime._on_phase
    real_table = messy.PrioritySchedulerHelper.set_agent_phase
    real_start_wake = asw.AgentSwap.start_wake
    real_stream = messy.stream_completion_with_usage
    real_cell = messy.resolve_cell
    lock = threading.Lock()
    raw: list[tuple[float, str]] = []
    sent = {"n": 0}

    def add(agent_id: str, what: str) -> None:
        if agent_id == AID:
            with lock:
                raw.append((time.monotonic(), what))

    def vm_phase(inner: Any, agent_id: str) -> str:
        rec = inner._fc.fc._agents.get(agent_id) if inner._fc is not None else None
        return "" if rec is None else str(rec.phase.value)

    def wrap(k: str) -> Any:
        def f(inner: Any, agent_id: str, *a: Any, **kw: Any) -> Any:
            if k == "agent_idle":
                add(agent_id, f"agent_idle {a[0] if a else kw.get('kind')}")
            elif k == "acquire_hot":
                add(agent_id, f"wake (the VM manager held {vm_phase(inner, agent_id)})")
            elif k == "llm_answered":
                add(agent_id, f"llm_answered (the VM manager held {vm_phase(inner, agent_id)})")
            else:
                add(agent_id, k)
            return real[k](inner, agent_id, *a, **kw)
        return f

    def on_phase(inner: Any, agent_id: str, phase: str) -> None:
        add(agent_id, f"vm phase {phase}")
        real_on_phase(inner, agent_id, phase)

    def table(inner: Any, agent_id: str, phase: str, *a: Any, **kw: Any) -> Any:
        add(agent_id, f"table phase {phase}")
        return real_table(inner, agent_id, phase, *a, **kw)

    def start_wake(inner: Any, vm: str, *a: Any, **kw: Any) -> Any:
        add(vm, "read-back starts")
        return real_start_wake(inner, vm, *a, **kw)

    def stream(*args: Any, **kwargs: Any) -> Any:
        mine = kwargs.get("agent_id") == AID
        if mine:
            k, sent["n"] = sent["n"], sent["n"] + 1
            time.sleep((answer_delay_s or {}).get(k, 0.0))
        out = real_stream(*args, **kwargs)
        if mine:
            add(AID, "answer")
        return out

    def cell(*a: Any, **kw: Any) -> Any:
        return real_cell(*a, **{**kw, "io_gate": gate})

    with patched(coord_cls, **{k: wrap(k) for k in real}), patched(fcr.FCSandboxRuntime, _on_phase=on_phase), patched(
        messy.PrioritySchedulerHelper, set_agent_phase=table
    ), patched(asw.AgentSwap, start_wake=start_wake), patched(
        messy, stream_completion_with_usage=stream, resolve_cell=cell
    ):
        row, _, commands = run_fleet(td, name, fleet, overlay)
    # A plain replay has no t0_mono_ms: its times then count from the first event.
    t0 = row["t0_mono_ms"] / 1000.0 if "t0_mono_ms" in row else (raw[0][0] if raw else 0.0)
    return row, numbered(commands, e1="t0_mono_ms" in row), Trace([(round(t - t0, 3), what) for t, what in raw])


class Trace:
    def __init__(self, events: list[tuple[float, str]]) -> None:
        self.events = events

    def times(self, what: str) -> list[float]:
        return [t for t, w in self.events if w.startswith(what)]

    def between(self, t_from: float, t_to: float) -> list[str]:
        return [w for t, w in self.events if t_from < t < t_to]

    def text(self, t_from: float = 0.0) -> str:
        return "; ".join(f"{t:.3f} {w}" for t, w in self.events if t >= t_from)


# Call 0 has a tool at 0.15 s. Call 1's tool has the fixed time 2.15 s and gap_ms 300:
# the file's answer time of call 0 is 1.85 s on the fleet clock.
FIXED_S, GAP_S, T_FILE_S = 2.15, 0.3, 1.85


def after_idle_fleet(**call1: Any) -> dict[str, Any]:
    keys = {"sched_ms": FIXED_S * 1000.0, "gap_ms": GAP_S * 1000.0, "idle_before_ms": 31000.0}
    keys.update(call1)
    return one_session([{"sched_ms": 150.0}, keys])


class TestTheTwoOrders(unittest.TestCase):
    def check(self, name: str, order: str, row: dict[str, Any], rows: list[dict[str, Any]], tr: Trace) -> None:
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        answer = tr.times("answer")[0]
        told = tr.times("llm_answered")
        # T: the later of the real answer and the file's answer time.
        t = max(answer, T_FILE_S)
        self.assertEqual(len(told), 1, tr.text())
        self.assertTrue(t - 0.02 <= told[0] <= t + NEAR_S, (name, order, answer, told))
        # Nothing is sent between the answer and T, and no phase changes: THINKING.
        self.assertEqual(tr.between(answer + 0.001, told[0] - 0.001), [], tr.text())
        self.assertIn(f"llm_answered (the VM manager held {messy.PHASE_THINKING})", [w for _t, w in tr.events])
        # At T: ACTING in the VM manager and in the phase table, no IDLE and no pause signal.
        at_t = tr.between(told[0] - 0.001, told[0] + NEAR_S)
        self.assertIn(f"vm phase {messy.PHASE_ACTING}", at_t, tr.text())
        self.assertIn(f"table phase {messy.PHASE_ACTING}", at_t, tr.text())
        from_answer = [w for t_, w in tr.events if t_ >= answer]
        self.assertNotIn("agent_idle pause", from_answer)
        self.assertNotIn(f"vm phase {messy.PHASE_IDLE}", from_answer)
        # From T to the command the VM manager holds ACTING, and the command comes at its fixed time.
        wakes = tr.times("wake")
        self.assertEqual(len(wakes), 2, tr.text())
        self.assertIn(f"wake (the VM manager held {messy.PHASE_ACTING})", [w for t_, w in tr.events if t_ >= told[0]])
        self.assertTrue(FIXED_S - 0.02 <= wakes[1] <= FIXED_S + NEAR_S, wakes)
        step = next(r for r in rows if r["turn"] == 1 and r["step"] == 0)
        self.assertLess(step["submit_late_ms"], NEAR_S * 1000.0)
        # One pause signal in the run: the wait for the fixed time of call 0's tool.
        self.assertEqual((len(tr.times("agent_idle pause")), row["idle_pause_signals"]), (1, 1))
        if name.startswith("5"):
            # Set-up 5 starts its read-back at T, not at the answer.
            starts = tr.times("read-back starts")
            self.assertEqual(len(starts), 1, tr.text())
            self.assertTrue(told[0] - 0.001 <= starts[0] <= told[0] + NEAR_S, (starts, told))
            self.assertEqual(row["aswap_readbacks"], 1)
        print(f"RESULT set-up {name}, {order}: answer {answer:.3f}, T {t:.3f}, llm_answered {told[0]:.3f}, "
              f"command {wakes[1]:.3f} (fixed {FIXED_S}); from the answer: {tr.text(answer)}", file=sys.stderr)

    def test_late_the_stand_ins_order(self) -> None:
        # The answer of call 0 comes 1.72 s after its submit, as the file's llm_ms says: just after 1.85 s.
        for name, (overlay, gate) in SETUPS.items():
            with self.subTest(setup=name), short_tmpdir() as td:
                row, rows, tr = traced(td, "late", after_idle_fleet(), overlay, gate, answer_delay_s={0: 1.72})
                self.assertGreater(tr.times("answer")[0], T_FILE_S)
                self.check(name, "late", row, rows, tr)

    def test_early_a_real_answer_at_once(self) -> None:
        # The answer of call 0 comes at once, about 1.7 s before the file's answer time.
        for name, (overlay, gate) in SETUPS.items():
            with self.subTest(setup=name), short_tmpdir() as td:
                row, rows, tr = traced(td, "early", after_idle_fleet(), overlay, gate)
                self.assertLess(tr.times("answer")[0], T_FILE_S - 1.0)
                self.check(name, "early", row, rows, tr)


class TestThinkingBeforeT(unittest.TestCase):
    """The VM manager holds THINKING from the LLM submit to T, as the phase table does.

    The case: call 0 with a tool, call 1 with no tool and gap_ms 20, call 2
    with a tool fixed at 2.45 s and gap_ms 300, so T is 2.15 s on the fleet clock.
    Call 1's pause sets IDLE; its LLM request must set THINKING in both readers.
    """

    FLEET_KEYS = [{"sched_ms": 150.0}, {"gap_ms": 20.0},
                  {"sched_ms": 2450.0, "gap_ms": 300.0, "idle_before_ms": 31000.0}]

    def test_after_a_call_with_no_tool_in_both_orders(self) -> None:
        for name, (overlay, gate) in SETUPS.items():
            for order, delay in (("early", {}), ("late", {1: 2.0})):
                with self.subTest(setup=name, order=order), short_tmpdir() as td:
                    row, rows, tr = traced(td, "x8", one_session(self.FLEET_KEYS), overlay, gate,
                                           answer_delay_s=delay)
                    self.assertEqual((row["errors"], row["end_cause"], row["completed_turns"]),
                                     (0, "target_reached", 3), row["first_error"])
                    submits = tr.times("llm_submitted")
                    told = tr.times("llm_answered")
                    self.assertEqual((len(submits), len(told)), (3, 1), tr.text())
                    t = max(tr.times("answer")[1], 2.15)
                    self.assertTrue(t - 0.02 <= told[0] <= t + NEAR_S, (order, told, t))
                    # Call 1: its pause set IDLE, its submit sets THINKING in both readers.
                    pause_1 = [p for p in tr.times("agent_idle pause") if p < submits[1]][-1]
                    window = [w for t_, w in tr.events if pause_1 - 0.002 <= t_ < told[0]]
                    vm = [w for w in window if w.startswith("vm phase")]
                    table = [w for w in window if w.startswith("table phase")]
                    self.assertEqual(vm[-2:], [f"vm phase {messy.PHASE_IDLE}", f"vm phase {messy.PHASE_THINKING}"],
                                     tr.text())
                    self.assertEqual(table[-1], f"table phase {messy.PHASE_THINKING}", tr.text())
                    at_submit = [t_ for t_, w in tr.events if w == f"vm phase {messy.PHASE_THINKING}"
                                 and pause_1 < t_ <= submits[1] + 0.001]
                    self.assertEqual(len(at_submit), 1, tr.text())
                    self.assertIn(f"llm_answered (the VM manager held {messy.PHASE_THINKING})",
                                  [w for _t, w in tr.events])
                    print(f"RESULT set-up {name}, {order}: submit of call 1 {submits[1]:.3f}, T {t:.3f}; "
                          f"from the pause of call 1: {tr.text(pause_1)}", file=sys.stderr)

    def test_a_plain_replay_does_not_tell_the_vm_manager_at_the_submit(self) -> None:
        # No E1 input: the VM manager's phase is written as before, so nothing at the submit.
        fleet = small_fleet(1, calls=2)
        fleet["agents"][0]["calls"][1]["tool"] = None
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "plain", fleet, {"sandbox_mode": "copack"})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        submits = tr.times("llm_submitted")
        self.assertEqual(len(submits), 2)
        self.assertEqual([w for t_, w in tr.events if w.startswith("vm phase") and abs(t_ - submits[1]) < 0.001
                          and w.endswith(messy.PHASE_THINKING)], [], tr.text())


class TestTheWaitToT(unittest.TestCase):
    """The wait to T ends at the horizon and at the run's stop, as every wait does."""

    def test_the_horizon_during_the_wait_to_t(self) -> None:
        # The answer of call 0 comes at once (0.155 s); T is 1.85 s; the horizon is 1.0 s.
        fleet = after_idle_fleet()
        fleet["scaling"]["horizon_ms"] = 1000.0
        messy.validate_fleet(fleet)
        with short_tmpdir() as td:
            t0 = time.monotonic()
            row, rows, tr = traced(td, "horizon", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
            took_s = time.monotonic() - t0
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        answer = tr.times("answer")[0]
        self.assertLess(answer, 0.5)
        # Nothing is told after the answer: the agent is cut at the horizon, inside the wait to T.
        self.assertEqual(tr.times("llm_answered"), [], tr.text())
        self.assertEqual([t for t in tr.times("agent_idle pause") if t >= answer], [], tr.text())
        self.assertEqual((row["completed_turns"], row["unstarted_turns"], row["open_turns"]), (1, 1, 0))
        self.assertEqual([r["turn"] for r in rows], [0])
        print(f"RESULT the horizon of 1.0 s in the wait to T 1.85: answer {answer:.3f}, the run took {took_s:.2f} s; "
              f"{tr.text(answer)}", file=sys.stderr)

    def test_the_runs_stop_during_the_wait_to_t(self) -> None:
        # dev_0000 waits from its answer (0.155 s) to T (5.85 s). dev_0001's first wake, at 1.0 s,
        # is refused by the runtime: the run must end at once, with no signal for dev_0000.
        fleet = one_session([{"sched_ms": 150.0}, {"sched_ms": 6150.0, "gap_ms": 300.0, "idle_before_ms": 6000.0}])
        other = one_session([{"sched_ms": 1000.0}])["agents"][0]
        other.update(agent_id="dev_0001", numeric_id=2, repo_idx=1)
        fleet["agents"].append(other)
        messy.validate_fleet(fleet)
        told: list[str] = []
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot
        real_answered = ras.CoLocatedSandboxCoordinator.llm_answered

        def acquire(inner: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            if agent_id == "dev_0001":
                raise fcr.SandboxRuntimeUnavailable("the guest of dev_0001 answered INIT with pad_mode None")
            return real_acquire(inner, agent_id, timeout_s)

        def answered(inner: Any, agent_id: str) -> None:
            told.append(agent_id)
            real_answered(inner, agent_id)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, acquire_hot=acquire,
                                           llm_answered=answered):
            t0 = time.monotonic()
            with self.assertRaises(fcr.SandboxRuntimeUnavailable):
                run_fleet(td, "stop", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
            took_s = time.monotonic() - t0
        print(f"RESULT the run's stop at 1.0 s in dev_0000's wait to T 5.85: the run ended after {took_s:.2f} s, "
              f"llm_answered for {told}", file=sys.stderr)
        self.assertEqual(told, [])
        self.assertLess(took_s, 4.0)


class TestNoToolFollows(unittest.TestCase):
    """A user turn, and a pause of the idle bound: the answer held no tool call."""

    def told(self, **call1: Any) -> tuple[dict[str, Any], Trace, float, float]:
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "b", after_idle_fleet(**call1), {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        answer = tr.times("answer")[0]
        step = next(r for r in rows if r["turn"] == 1 and r["step"] == 0)
        self.assertLess(step["submit_late_ms"], NEAR_S * 1000.0)
        return row, tr, answer, max(answer, FIXED_S - float(call1.get("gap_ms", GAP_S * 1000.0)) / 1000.0)

    def idle_at_t(self, tr: Trace, answer: float, t: float) -> None:
        from_answer = [w for t_, w in tr.events if t_ >= answer]
        self.assertFalse([w for w in from_answer if w.startswith("llm_answered")], tr.text())
        pauses = [t_ for t_ in tr.times("agent_idle pause") if t_ >= answer]
        self.assertEqual(len(pauses), 1, tr.text())
        self.assertTrue(t - 0.02 <= pauses[0] <= t + NEAR_S, (t, pauses))
        at_t = tr.between(pauses[0] - NEAR_S, pauses[0] + 0.001)
        self.assertIn(f"vm phase {messy.PHASE_IDLE}", at_t, tr.text())
        self.assertIn(f"table phase {messy.PHASE_IDLE}", at_t, tr.text())
        self.assertEqual(tr.between(answer + 0.001, pauses[0] - NEAR_S), [], tr.text())
        # Set-up 5 reads back at the command, not before it.
        starts = tr.times("read-back starts")
        self.assertEqual(len(starts), 1, tr.text())
        self.assertGreaterEqual(starts[0], FIXED_S - 0.02)

    def test_a_user_turn(self) -> None:
        row, tr, answer, t = self.told(initiator="user")
        self.assertAlmostEqual(t, T_FILE_S)
        self.idle_at_t(tr, answer, t)
        print(f"RESULT a user turn: answer {answer:.3f}, T {t:.3f}; from the answer: {tr.text(answer)}", file=sys.stderr)

    def test_a_gap_of_the_idle_bound_and_one_ms_less(self) -> None:
        # The file's answer time, the fixed time less gap_ms, lies before t0 here, so T is the real
        # answer and the test does not wait 30 s. A built file has such a gap with a later fixed time.
        self.assertEqual(messy.E1_IDLE_GAP_MS, 30000.0)
        row, tr, answer, t = self.told(gap_ms=30000.0)
        self.assertAlmostEqual(t, answer)
        self.idle_at_t(tr, answer, t)
        print(f"RESULT gap_ms 30000: answer {answer:.3f}; from the answer: {tr.text(answer)}", file=sys.stderr)
        row, tr, answer, t = self.told(gap_ms=29999.0)
        told = tr.times("llm_answered")
        self.assertEqual(len(told), 1, tr.text())
        self.assertTrue(answer - 0.001 <= told[0] <= answer + NEAR_S, (answer, told))
        self.assertIn(f"vm phase {messy.PHASE_ACTING}", tr.between(told[0] - 0.001, told[0] + NEAR_S))
        self.assertEqual([t_ for t_ in tr.times("agent_idle pause") if t_ >= answer], [])
        print(f"RESULT gap_ms 29999: answer {answer:.3f}; from the answer: {tr.text(answer)}", file=sys.stderr)

    def test_the_rule_by_its_three_keys(self) -> None:
        tool = {"op": "analyze", "ms": None, "n_calls": 1}
        for call, want in (
            ({"tool": tool, "initiator": "agent", "gap_ms": 0.0}, True),
            ({"tool": tool, "initiator": "agent", "gap_ms": 29999.999}, True),
            ({"tool": tool, "initiator": "agent", "gap_ms": 30000.0}, False),
            ({"tool": tool, "initiator": "user", "gap_ms": 0.0}, False),
            ({"tool": None, "initiator": "agent", "gap_ms": 0.0}, False),
        ):
            self.assertIs(messy.tool_follows_answer(call), want, call)


class TestNearbyInputs(unittest.TestCase):
    def test_an_answer_after_the_fixed_time_the_signal_and_the_command_come_together(self) -> None:
        # Call 1's tool is fixed at 0.5 s with gap_ms 100, and the answer of call 0 comes at about 1 s.
        fleet = one_session([{"sched_ms": 150.0}, {"sched_ms": 500.0, "gap_ms": 100.0, "idle_before_ms": 0.0}])
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "c", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096},
                                   answer_delay_s={0: 0.85})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        answer, told, wakes = tr.times("answer")[0], tr.times("llm_answered"), tr.times("wake")
        self.assertGreater(answer, 0.5 + 0.3)
        self.assertEqual(len(told), 1, tr.text())
        self.assertTrue(answer - 0.001 <= told[0] <= answer + NEAR_S and told[0] <= wakes[1] <= told[0] + NEAR_S,
                        (answer, told, wakes))
        # A fixed time that has passed: no pause signal after the answer, only llm_answered.
        self.assertEqual([t for t in tr.times("agent_idle pause") if t >= answer], [], tr.text())
        step = next(r for r in rows if r["turn"] == 1 and r["step"] == 0)
        # The command is late, as before the rule: by about the answer's lateness.
        self.assertGreater(step["submit_late_ms"], 300.0)
        self.assertAlmostEqual(step["submit_late_ms"] / 1000.0, wakes[1] - 0.5, delta=NEAR_S)
        print(f"RESULT an answer after the fixed time 0.5: answer {answer:.3f}, llm_answered {told[0]:.3f}, "
              f"command {wakes[1]:.3f}, submit_late_ms {step['submit_late_ms']}", file=sys.stderr)

    def test_a_call_with_no_tool_between_two_calls_with_tools(self) -> None:
        # Call 0: a tool at 0.15 s. Call 1: no tool, gap_ms 100. Call 2: a tool at 1.5 s, gap_ms 200.
        fleet = one_session([{"sched_ms": 150.0}, {"gap_ms": 100.0},
                             {"sched_ms": 1500.0, "gap_ms": 200.0, "idle_before_ms": 1300.0}])
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "d", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"], row["completed_turns"]), (0, "target_reached", 3),
                         row["first_error"])
        answers, told, pauses = tr.times("answer"), tr.times("llm_answered"), tr.times("agent_idle pause")
        # After answer 0 no tool follows and the call has no fixed time: IDLE and the pause at the
        # answer, as before the rule. After answer 1 the tool of call 2 follows: told at 1.3 s.
        self.assertEqual(len(answers), 3)
        self.assertEqual(len(told), 1, tr.text())
        self.assertTrue(1.3 - 0.02 <= told[0] <= 1.3 + NEAR_S, told)
        self.assertEqual(len(pauses), 2, tr.text())  # the wait for call 0's tool, and call 1's gap_ms
        self.assertTrue(answers[0] - 0.001 <= pauses[1] <= answers[0] + NEAR_S, (answers, pauses))
        self.assertEqual(tr.between(answers[1] + 0.001, told[0] - 0.001), [], tr.text())
        step = next(r for r in rows if r["turn"] == 2 and r["step"] == 0)
        self.assertLess(step["submit_late_ms"], NEAR_S * 1000.0)
        print(f"RESULT no tool between two tools: answers {answers}, pauses {pauses}, llm_answered {told}; "
              f"all: {tr.text()}", file=sys.stderr)

    def test_a_tool_with_no_fixed_time_after_an_answer_keeps_the_signals_of_before(self) -> None:
        # An E1 replay (call 0 has a fixed time) whose call 1 has a tool and no sched_ms.
        fleet = one_session([{"sched_ms": 150.0}, {"sched_ms": 200.0, "gap_ms": 300.0}])
        del fleet["agents"][0]["calls"][1]["sched_ms"]
        del fleet["agents"][0]["calls"][1]["idle_before_ms"]
        messy.validate_fleet(fleet)
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "untimed", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        answer, told = tr.times("answer")[0], tr.times("llm_answered")
        pauses = [t for t in tr.times("agent_idle pause") if t >= answer]
        # At the real answer: llm_answered, then IDLE and the pause for gap_ms; the tool 0.3 s later.
        self.assertEqual((len(told), len(pauses)), (1, 1), tr.text())
        self.assertTrue(answer - 0.001 <= told[0] <= answer + NEAR_S and told[0] <= pauses[0] <= told[0] + NEAR_S)
        self.assertTrue(answer + 0.3 - 0.02 <= tr.times("wake")[1] <= answer + 0.3 + NEAR_S, tr.text())

    def test_a_first_call_whose_fixed_time_has_passed_sends_no_pause(self) -> None:
        # Call 0's tool is fixed at the agent's arrival, with gap_ms 0: when the
        # agent's thread gets there, the time has passed. One with the time ahead sends one pause.
        passed = one_session([{"sched_ms": 0.0, "gap_ms": 0.0}])
        ahead = one_session([{"sched_ms": 400.0, "gap_ms": 0.0}])
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "passed", passed, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
            row_ahead, _, tr_ahead = traced(td, "ahead", ahead, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((tr.times("agent_idle pause"), row["idle_pause_signals"]), ([], 0), tr.text())
        self.assertEqual((len(tr_ahead.times("agent_idle pause")), row_ahead["idle_pause_signals"]), (1, 1))

    def test_the_tool_of_end_keeps_the_signals_of_before(self) -> None:
        fleet = one_session([{"sched_ms": 150.0}])
        fleet["agents"][0]["end"] = {"tool": {"op": "analyze", "ms": None, "n_calls": 1}, "gap_ms": 0.0,
                                     "sched_ms": 900.0, "idle_before_ms": 700.0}
        messy.validate_fleet(fleet)
        with short_tmpdir() as td:
            row, rows, tr = traced(td, "end", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        answer, told = tr.times("answer")[0], tr.times("llm_answered")
        pauses = [t for t in tr.times("agent_idle pause") if t >= answer]
        # At the real answer: llm_answered, then the pause before the tool of `end`.
        self.assertEqual((len(told), len(pauses)), (1, 1), tr.text())
        self.assertTrue(answer - 0.001 <= told[0] <= answer + NEAR_S and told[0] <= pauses[0] <= told[0] + NEAR_S)
        self.assertTrue(0.9 - 0.02 <= tr.times("wake")[1] <= 0.9 + NEAR_S, tr.text())


if __name__ == "__main__":
    unittest.main()
