"""E1, the fleet harness with the VM runtime: the joints, the pause at the end, and the fleet's t0.

The names are in benchmarks/messy_real_world_stress.py.
Every test runs the mock VM runtime.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.messy_real_world_stress as messy
import benchmarks.real_agent_stress as ras
from benchmarks.agent_swap import AgentSwap

from fleet_vm_support import run_fleet, small_fleet
from test_e1_harness import E1, numbered, timed_fleet, with_method
from test_e1_harness_fixes import read_csv, run_main_mock
from test_fleet_vm_snap_fixes import fleet as one_vm_fleet
from test_fleet_vm_snap_fixes import hold_parks
from test_fleet_vm_snap_full import turn
from test_harness_fc_runtime import wait_for
from test_harness_fc_support import patched, short_tmpdir

TURN_END = {"sandbox_mode": "swap_agent_turn_end", "swap_max_mb": 4096}


def stubborn_swap(vm_name: str, release: threading.Event | None = None, error: str = "") -> type:
    """The real swap class, whose wait for the read-back of `vm_name` does not end, or raises `error`."""

    class Stubborn(AgentSwap):
        def finish_wake(self, vm: str, since: float | None = None) -> dict[str, Any]:
            if vm == vm_name:
                if error:
                    raise RuntimeError(error)
                assert release is not None
                release.wait(20.0)
            return super().finish_wake(vm, since)

    return Stubborn


def end_tool_case(scale: float = 1.0) -> dict[str, Any]:
    """A case of the tool of `end`, with every time divided by `scale`.

    Arrival 500. A call [0, 1], tool A [1, 2], a call [2, 3], nothing for 60 s,
    tool B [63, 64], and the session ends. So T_last is 3,500, the tool of
    `end` has sched_ms 63,500 and idle_before_ms 61,000, and end.gap_ms is
    60,000: all of it is the pause before the tool.
    """
    fleet = small_fleet(1, calls=2)
    agent = fleet["agents"][0]
    agent["arrival_ms"] = 500.0 / scale
    first, second = agent["calls"]
    first.update(gap_ms=0.0, tool=None, gap_after_tool_ms=0.0, llm_ms=1000.0 / scale)
    second.update(gap_ms=0.0, tool={"op": "sleep", "ms": 1000.0 / scale, "n_calls": 1}, gap_after_tool_ms=0.0,
                  llm_ms=1000.0 / scale, sched_ms=1500.0 / scale, idle_before_ms=1000.0)
    agent["end"] = {"tool": {"op": "analyze", "ms": 1000.0 / scale, "n_calls": 1}, "gap_ms": 60000.0 / scale,
                    "sched_ms": 63500.0 / scale, "idle_before_ms": 61000.0}
    messy.validate_fleet(fleet)
    return fleet


class TestEndPause(unittest.TestCase):
    def test_the_rule_on_the_end_tool_case(self) -> None:
        agent = end_tool_case()["agents"][0]
        self.assertEqual((agent["arrival_ms"], agent["end"]["sched_ms"], agent["end"]["idle_before_ms"]),
                         (500.0, 63500.0, 61000.0))
        # T_last 3,500, pre 60,000: nothing of end.gap_ms is left for after the tool.
        self.assertEqual(messy.end_pause_after_ms(agent), 0.0)
        # A pause after the tool too: end.gap_ms holds both, and only the second one is left.
        agent["end"]["gap_ms"] = 75000.0
        self.assertEqual(messy.end_pause_after_ms(agent), 15000.0)
        # Rounding in the file can put the difference a little below 0.
        agent["end"]["gap_ms"] = 60000.0 - 0.0005
        self.assertEqual(messy.end_pause_after_ms(agent), 0.0)
        # With no fixed time, or no tool, the whole end.gap_ms is the pause, as before.
        agent["end"] = {"tool": agent["end"]["tool"], "gap_ms": 60000.0}
        self.assertEqual(messy.end_pause_after_ms(agent), 60000.0)
        agent["end"] = {"tool": None, "gap_ms": 60000.0}
        self.assertEqual(messy.end_pause_after_ms(agent), 60000.0)
        # A tool with no ms and a call with no llm_ms add 0 to the file's clock.
        plain = timed_fleet(1, calls=2)["agents"][0]
        plain["end"] = {"tool": {"op": "analyze", "ms": None, "n_calls": 1}, "gap_ms": 500.0, "sched_ms": 2000.0}
        t_last = plain["arrival_ms"] + sum(c["gap_ms"] + c["gap_after_tool_ms"] + c["llm_ms"] for c in plain["calls"])
        self.assertEqual(messy.end_pause_after_ms(plain), max(0.0, 500.0 - (2000.0 - t_last)))

    def test_the_pause_before_the_tool_of_end_is_slept_once(self) -> None:
        # The case of end_tool_case() with every time divided by 20: the session is 3.2 s long
        # (64,000 ms / 20). Sleeping all of end.gap_ms after the tool makes it 6.2 s.
        with short_tmpdir() as td:
            row, _, commands = run_fleet(td, "once", end_tool_case(20.0))
            with patched(messy, end_pause_after_ms=lambda agent: float(agent["end"]["gap_ms"])):
                twice, _, _ = run_fleet(td, "twice", end_tool_case(20.0))
        self.assertEqual((row["errors"], row["end_cause"], row["verified_agents"]), (0, "target_reached", 1),
                         row["first_error"])
        end = [r for r in numbered(commands) if r["turn"] == 2 and r["step"] == 0]
        self.assertEqual([(r["op"], r["ok"], r["idle_before_ms"]) for r in end], [("ANALYZE", 1, 61000.0)])
        self.assertLess(end[0]["submit_late_ms"], 300.0)
        print(f"RESULT the session of the end-tool case at 1/20: {row['simple_avg_done_s']} s with the pause "
              f"counted once, {twice['simple_avg_done_s']} s with all of end.gap_ms slept after the tool; "
              f"end signals {row['idle_end_signals']} and {twice['idle_end_signals']}", file=sys.stderr)
        self.assertTrue(3.1 <= row["simple_avg_done_s"] <= 4.2, row["simple_avg_done_s"])
        self.assertGreaterEqual(twice["simple_avg_done_s"], 6.1)
        # No pause is left after the tool, so the sandbox is not told of one.
        self.assertEqual((row["idle_end_signals"], twice["idle_end_signals"]), (0, 1))


class TestFleetT0(unittest.TestCase):
    def test_the_row_has_the_t0_of_the_fleet_clock_after_the_settle(self) -> None:
        with short_tmpdir() as td:
            before_ms = time.monotonic_ns() / 1e6
            row, _, commands = run_fleet(td, "t0", timed_fleet(3, calls=2), e1=E1(settle_cap_s=20.0))
            after_ms = time.monotonic_ns() / 1e6
            plain, _, _ = run_fleet(td, "plain", small_fleet(1, calls=1))
            nosettle, _, _ = run_fleet(td, "nosettle", timed_fleet(1, calls=1))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        t0, start = row["t0_mono_ms"], row["run_start_mono_ms"]
        self.assertTrue(before_ms <= start <= t0 <= after_ms, (before_ms, start, t0, after_ms))
        self.assertEqual(t0, round(t0, 6))
        # After the warm-up and the settle: the settle time lies between the run's start and t0.
        self.assertGreaterEqual((t0 - start) / 1000.0, row["settle_s"] - 0.01)
        # It is the 0 of the fleet clock: a command's fixed time is t0 plus the file's sched_ms.
        for r in [r for r in numbered(commands) if r["step"] == 0]:
            sched_ms = 150.0 + 250.0 * r["turn"] + 4.0 * int(r["agent_id"][-1])
            self.assertAlmostEqual(r["sched_s"], (t0 - start) / 1000.0 + sched_ms / 1000.0, delta=0.002)
        # A replay with no settle step has it too, and a replay with no E1 input has no such column.
        self.assertGreaterEqual(nosettle["t0_mono_ms"], nosettle["run_start_mono_ms"])
        self.assertNotIn("t0_mono_ms", plain)

    def test_main_writes_it_as_the_last_column(self) -> None:
        with short_tmpdir() as td:
            out = run_main_mock(td, "t0main", timed_fleet(2, calls=1), ["--settle-cap-s", "20"])
            self.assertEqual(out["rc"], 0, out["stderr"])
            row = read_csv(out["dir"] / "messy.csv")[0]
        self.assertEqual(list(row)[-5:], ["t0_mono_ms", "verify_failed", "kv_gc_on", "session_errors_standin",
                                          "session_errors_real"])
        self.assertLessEqual(len(row["t0_mono_ms"].partition(".")[2]), 6)
        self.assertGreater(float(row["t0_mono_ms"]), float(row["run_start_mono_ms"]))


class TestReadBackJoint(unittest.TestCase):
    """The runtime's wake limit on the read-back, as the harness's row counts it."""

    def test_a_read_back_past_the_wake_limit_is_a_wake_timeout(self) -> None:
        release = threading.Event()
        try:
            with short_tmpdir() as td, patched(fcr, AgentSwap=stubborn_swap("dev_0001", release)):
                row, _, commands = run_fleet(td, "late", timed_fleet(2, calls=2), TURN_END, e1=E1(wake_limit_s=0.4))
        finally:
            release.set()
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(row["sandbox_mode"], "swap_agent_turn_end")
        self.assertEqual(row["lost_by_cause"], "wake_timeout=1 wake_failed=0 command_timeout=0 command_failed=0 verify_failed=0")
        self.assertEqual((row["lost_sessions"], row["wake_timeouts"], row["verified_agents"]), (1, 1, 1))
        wake = [r for r in numbered(commands) if r["op"] == "WAKE"]
        self.assertEqual([(r["agent_id"], r["turn"], r["ok"], r["lost_cause"]) for r in wake],
                         [("dev_0001", 1, 0, "wake_timeout")])
        self.assertEqual(wake[0]["error"], "wake_timeout: TimeoutError: wake of dev_0001: its read-back from swap "
                                           "did not end within the wake limit")
        # At the limit: the wake's row is as long as the limit, not as long as the read-back.
        took_s = wake[0]["end_s"] - wake[0]["start_s"]
        print(f"RESULT a read-back that does not end under --wake-limit-s 0.4: the WAKE row is {took_s:.2f} s "
              f"long, error {wake[0]['error']!r}", file=sys.stderr)
        self.assertTrue(0.4 - 0.05 <= took_s < 3.0, took_s)

    def test_an_error_of_the_read_back_reaches_the_caller_with_and_without_a_limit(self) -> None:
        # The input: one VM whose turn ended, and a finish_wake that raises.
        for limit in (None, 5.0):
            with self.subTest(limit=limit), short_tmpdir() as td:
                with patched(fcr, AgentSwap=stubborn_swap("a00", error="the read-back failed")):
                    coord, _ = one_vm_fleet(td, TURN_END, 1, cap_mb=4096)
                coord.start()
                try:
                    turn(coord, "a00")
                    coord.llm_submitted("a00")
                    with self.assertRaises(RuntimeError) as ctx:
                        coord.acquire_hot("a00", timeout_s=limit)
                    self.assertEqual(str(ctx.exception), "the read-back failed")
                    rt, slot = coord._fc, coord._slots["a00"]
                    self.assertEqual((slot.busy, rt._readbacks, rt._readback_waits), (False, set(), {}))
                finally:
                    coord.stop()

    def test_the_row_calls_such_a_wake_wake_failed_with_and_without_a_limit(self) -> None:
        got = {}
        for name, opts in (("limit", E1(wake_limit_s=5.0)), ("nolimit", None)):
            with self.subTest(case=name), short_tmpdir() as td, patched(
                fcr, AgentSwap=stubborn_swap("dev_0001", error="the read-back failed")
            ):
                # timed_fleet gives the fixed times, so both are E1 replays; "nolimit" has no wake limit.
                row, _, commands = run_fleet(td, name, timed_fleet(2, calls=2), TURN_END, **({"e1": opts} if opts else {}))
            self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
            wake = [r for r in numbered(commands) if r["op"] == "WAKE"]
            got[name] = (row["lost_by_cause"], [(r["agent_id"], r["lost_cause"], r["error"]) for r in wake])
        want = ("wake_timeout=0 wake_failed=1 command_timeout=0 command_failed=0 verify_failed=0",
                [("dev_0001", "wake_failed", "wake_failed: RuntimeError: the read-back failed")])
        self.assertEqual(got, {"limit": want, "nolimit": want})


class TestSettleJoint(unittest.TestCase):
    def test_the_settle_step_waits_for_a_park_whose_agent_is_destroyed_meanwhile(self) -> None:
        # Inside the harness's settle step: the reaper's park is held
        # after the VM's memory went, and the parked agent is destroyed meanwhile.
        # The destroy waits for the park. The settle step must not see 0 parks then.
        real_start = ras.CoLocatedSandboxCoordinator.start
        real_parks = fcr.FCSandboxRuntime.parks_in_flight
        for mode in fcr.PARK_MODES:
            made: dict[str, Any] = {}
            installed = threading.Event()
            seen: dict[str, Any] = {}
            polls: list[tuple[float, int]] = []

            def start(inner: Any) -> None:
                made.update(coord=inner, hold=hold_parks(inner._fc.fc))
                installed.set()
                real_start(inner)

            def parks(inner: Any) -> int:
                n = real_parks(inner)
                polls.append((time.monotonic(), n))
                return n

            def meddle() -> None:
                if not installed.wait(30.0):
                    return
                parked, go, victims = made["hold"]
                try:
                    if not parked.wait(30.0):
                        return
                    coord = made["coord"]
                    victim = victims[0]
                    destroyer = threading.Thread(target=coord.destroy_agent, args=(victim,), daemon=True)
                    destroyer.start()
                    slot = coord._slots[victim]
                    seen["waits"] = wait_for(lambda: slot.state == "DESTROYED" and slot.busy)
                    seen["t_wait"] = time.monotonic()
                    seen["direct"] = [real_parks(coord._fc) for _ in range(3)]
                    time.sleep(1.6)   # three polls of the settle step
                    seen["late"] = real_parks(coord._fc)
                    seen["t_go"], seen["t_go_ns"] = time.monotonic(), time.monotonic_ns()
                    go.set()
                    destroyer.join(20.0)
                    seen["destroy_ended"] = not destroyer.is_alive()
                finally:
                    go.set()

            helper = threading.Thread(target=meddle, daemon=True)
            with self.subTest(mode=mode), short_tmpdir() as td, patched(
                ras.CoLocatedSandboxCoordinator, start=start
            ), with_method(fcr.FCSandboxRuntime, "parks_in_flight", parks):
                helper.start()
                row, _, _ = run_fleet(td, mode, timed_fleet(3, calls=1), {"sandbox_mode": mode},
                                      e1=E1(settle_cap_s=60.0, wake_limit_s=20.0))
                helper.join(30.0)
                self.assertEqual((seen.get("waits"), seen.get("destroy_ended")), (True, True), seen)
                # While the destroy waited for the park, the runtime counted the park in each of the three
                # reads, and in the late one. A read may count one more: the park that the reaper would start
                # for the third VM, once that VM's wake has ended. The settle step reads only 0 or not 0.
                self.assertEqual(len(seen["direct"]), 3)
                self.assertTrue(all(n >= 1 for n in seen["direct"]), seen["direct"])
                self.assertGreaterEqual(seen["late"], 1)
                during = [n for t, n in polls if seen["t_wait"] <= t <= seen["t_go"]]
                after = [n for t, n in polls if t > seen["t_go"]]
                print(f"RESULT {mode}: polls of the settle step while the destroy waited for the park: {during}; "
                      f"after the park was let go: {after}; settle_s {row['settle_s']}, "
                      f"lost_by_cause {row['lost_by_cause']!r}, errors {row['errors']}", file=sys.stderr)
                self.assertTrue(all(n >= 1 for n in during), during)
                # t0 comes only after the park has ended: four polls of 0 after it.
                self.assertEqual(after[-messy.SETTLE_QUIET_POLLS:], [0] * messy.SETTLE_QUIET_POLLS)
                self.assertGreater(row["t0_mono_ms"], messy.mono_ms(seen["t_go_ns"]))
                self.assertEqual((row["sandbox_mode"], row["settle_capped"], row["settle_parks_left"]), (mode, 0, 0))
                self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])


class TestCausesAndCounts(unittest.TestCase):
    """More edges of the harness: the cause word of a failed VERIFY, and what a row counts."""

    def test_a_verify_that_answers_not_ok_has_its_own_cause_word(self) -> None:
        real_rpc = ras.unix_json_rpc

        def rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
            if payload.get("op") == "VERIFY" and Path(sock_path).stem == "dev_0001":
                return {"ok": False, "error": "a patch is missing"}
            return real_rpc(sock_path, payload, timeout_s)

        with short_tmpdir() as td, patched(ras, unix_json_rpc=rpc):
            row, _, commands = run_fleet(td, "verify", timed_fleet(2, calls=2))
            plain, _, _ = run_fleet(td, "plain", small_fleet(2, calls=2))
        # The run goes on: a counted loss, no error of the cell.
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(row["lost_by_cause"],
                         "wake_timeout=0 wake_failed=0 command_timeout=0 command_failed=0 verify_failed=1")
        self.assertEqual((row["verify_failed"], row["lost_sessions"], row["verified_agents"]), (1, 1, 1))
        failed = [r for r in numbered(commands) if not r["ok"]]
        self.assertEqual([(r["agent_id"], r["op"], r["lost_cause"]) for r in failed],
                         [("dev_0001", "VERIFY", "verify_failed")])
        self.assertTrue(failed[0]["error"].startswith("verify_failed: "), failed[0]["error"])
        # With no E1 input the same failure ends the agent with an error, as before.
        self.assertEqual((plain["errors"], plain["end_cause"]), (1, "harness_error"))
        self.assertNotIn("verify_failed", plain)

    def test_a_runtime_that_cannot_run_the_cell_ends_the_run_at_once_with_no_warm_up(self) -> None:
        # Two agents and no settle step. The first agent's wake is refused at 0.15 s.
        # The second agent is due at 8 s: its thread stops in its wait for that time.
        fleet = timed_fleet(2, calls=2)
        late = fleet["agents"][1]
        late["arrival_ms"] += 8000.0
        for c in late["calls"]:
            c["sched_ms"] += 8000.0
        messy.validate_fleet(fleet)
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot

        def acquire(inner: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            if agent_id == "dev_0000":
                raise fcr.SandboxRuntimeUnavailable("the guest of dev_0000 answered INIT with pad_mode None")
            return real_acquire(inner, agent_id, timeout_s)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, acquire_hot=acquire):
            t0 = time.monotonic()
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                run_fleet(td, "stop", fleet, e1=E1(wake_limit_s=5.0))
            took_s = time.monotonic() - t0
        print(f"RESULT a wake refused at 0.15 s, the other agent due at 8 s: the run ended after {took_s:.2f} s",
              file=sys.stderr)
        self.assertIn("pad_mode None", str(ctx.exception))
        self.assertLess(took_s, 5.0)

    def test_the_wait_for_the_first_calls_fixed_time_is_told_as_a_pause(self) -> None:
        # Call 0 waits 0.15 s for the fixed time of its tool. Call 1 has gap_ms 0 and waits
        # 0.8 s for its own: that wait follows an answer, so the answer signal covers it
        # (tests/test_e1_harness_answer.py), and it is no pause.
        fleet = timed_fleet(1, calls=2, step_ms=800.0)
        fleet["agents"][0]["calls"][1]["gap_ms"] = 0.0
        untimed = small_fleet(1, calls=2)
        untimed["agents"][0]["calls"][1]["gap_ms"] = 0.0
        signals: list[tuple[str, str, float]] = []
        real_idle = ras.CoLocatedSandboxCoordinator.agent_idle

        def idle(inner: Any, agent_id: str, kind: str) -> None:
            signals.append((agent_id, kind, time.monotonic()))
            real_idle(inner, agent_id, kind)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, agent_idle=idle):
            row, _, commands = run_fleet(td, "timed", fleet)
            n_timed = len(signals)
            plain, _, _ = run_fleet(td, "untimed", untimed)
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        # One pause signal: the wait before call 0's tool.
        self.assertEqual([(a, kind) for a, kind, _t in signals[:n_timed]], [("dev_0000", "pause")])
        self.assertEqual(row["idle_pause_signals"], 1)
        second = next(r for r in numbered(commands) if r["turn"] == 1 and r["step"] == 0)
        self.assertLess(second["submit_late_ms"], 300.0)
        # With no fixed time and no gap_ms, nothing is told, as before.
        self.assertEqual((len(signals) - n_timed, plain["idle_pause_signals"]), (0, 0))

    def test_a_park_value_that_json_refuses_leaves_all_files_or_none(self) -> None:
        bad = {"agent_id": "dev_0000", "gen": 1, "order": "kill_first", "kill_mono_ns": 5_000_000,
               "durable_mono_ns": 0, "durable_exact": False, "loss_window_ms": float("nan"),
               "slot_bytes_at_kill": 0, "slot_bytes_at_durable": 0, "committed": False}
        with self.assertRaises(ValueError):
            messy.json_lines([messy.park_line(bad, "run-x")])
        with short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, "park_records", lambda inner: [bad]):
            out = run_main_mock(td, "nan", timed_fleet(1, calls=1), [])
        # No file of results at all: the row is kept in the raw folder, as for any refused write.
        self.assertEqual((out["rc"], out["files"]), (1, []), out["stderr"][-400:])
        self.assertIn("the row of this finished run was not written", out["stderr"])
        self.assertIn("kept in", out["stderr"])

    def test_a_fault_of_the_runtimes_two_reads_after_the_fleet_does_not_lose_the_row(self) -> None:
        def boom(inner: Any) -> Any:
            raise RuntimeError("made to fail by the test")

        for name, column in (("park_records", "park_records"), ("cell_extra", "guest_pad")):
            with self.subTest(method=name), short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, name, boom):
                out = run_main_mock(td, name, timed_fleet(1, calls=1), [])
                self.assertIn("messy.csv", out["files"], out["stderr"][-400:])
                row = read_csv(out["dir"] / "messy.csv")[0]
            # The row is written and says so; the exit code says so too.
            self.assertEqual((row["errors"], row["end_cause"], row["first_error"]),
                             ("1", "harness_error", f"{name}() failed: RuntimeError"))
            self.assertEqual((row[column], row["completed_turns"], out["rc"]), ("", "1", 1))


if __name__ == "__main__":
    unittest.main()
