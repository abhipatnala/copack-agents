"""Live VMs under agent-aware swap: the swap class's calls at their places, in the mock runtime."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_agent_stress as ras
from benchmarks.agent_swap import AgentSwap

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import env, fake_pytest, make_repos, patched, short_tmpdir

N, CALLS = 3, 3
TURN_END_MODE = {"sandbox_mode": "swap_agent_turn_end", "swap_max_mb": 4096}


def recording_swap(
    calls: dict[str, list[str]], slow_s: float = 0.0, turn_s: float | None = None, wake_s: float | None = None
) -> type:
    """The real class, with every call of the runtime written to `calls` when it returns.

    The calls on one VM are under its name. The calls of the run are under "".
    A turn end takes `turn_s` seconds more and the end of a read-back `wake_s`
    seconds more; `slow_s` is the value of both when they are not given.
    """
    lock = threading.Lock()
    turn_s = slow_s if turn_s is None else turn_s
    wake_s = slow_s if wake_s is None else wake_s

    def note(vm: str, name: str) -> None:
        with lock:
            calls.setdefault(vm, []).append(name)

    class Recording(AgentSwap):
        def watch_pressure(self, interval_s=0.25):
            super().watch_pressure(interval_s)
            note("", "watch_pressure")

        def stop_watch(self):
            super().stop_watch()
            note("", "stop_watch")

        def turn_idle(self, vm, pid):
            out = super().turn_idle(vm, pid)
            time.sleep(turn_s)
            note(vm, "turn_idle")
            return out

        def make_cgroup(self, vm):
            out = super().make_cgroup(vm)
            note(vm, "make_cgroup")
            return out

        def turn_ended(self, vm, pid):
            out = super().turn_ended(vm, pid)
            time.sleep(turn_s)  # a reclaim that takes time
            note(vm, "turn_ended")
            return out

        def start_wake(self, vm, pid):
            super().start_wake(vm, pid)
            note(vm, "start_wake")

        def finish_wake(self, vm, since=None):
            out = super().finish_wake(vm, since)
            time.sleep(wake_s)  # a read-back that the command waits for
            note(vm, "finish_wake")
            return out

        def remove_cgroup(self, vm):
            out = super().remove_cgroup(vm)
            note(vm, "remove_cgroup")
            return out

    return Recording


class TestAgentAwareSwap(unittest.TestCase):
    def test_the_class_is_called_at_its_places_and_its_columns_are_in_the_row(self) -> None:
        fleet = small_fleet(N, calls=CALLS)
        calls: dict[str, list[str]] = {}
        with short_tmpdir() as td:
            with patched(fcr, AgentSwap=recording_swap(calls, slow_s=0.1)):
                row, log, commands = run_fleet(td, "a", fleet, TURN_END_MODE)
            plain, log_p, commands_p = run_fleet(
                td, "p", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096}
            )
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["completed_turns"], row["verified_agents"]), (N * CALLS, N))
        self.assertEqual((row["sandbox_mode"], row["admission_gated"]), ("swap_agent_turn_end", 0))
        # For each VM: its cgroup before its start; at each LLM call a reclaim
        # at the submit; a read-back before the next command, which waits for
        # it; no read-back after the agent's last answer, because no command
        # follows it; its cgroup removed at the end.
        one = [
            "make_cgroup", "turn_ended", *["start_wake", "finish_wake", "turn_ended"] * (CALLS - 1), "remove_cgroup"
        ]
        # This mode reclaims at the turn end only: the pressure watch never starts.
        self.assertEqual(calls, {**{a["agent_id"]: one for a in fleet["agents"]}, "": ["stop_watch"]})
        # The class's columns are in the row, with the class's own names.
        self.assertEqual(tuple(AgentSwap(".").columns()), ras.ASWAP_COLUMNS)
        self.assertNotIn("", [row[name] for name in ras.ASWAP_COLUMNS])
        self.assertEqual((row["aswap_admission"], row["aswap_removed"], row["aswap_reclaim_pct"]), (0, N, 80))
        self.assertEqual(row["aswap_readbacks"], N * (CALLS - 1))
        # The part of a read-back that a command waits for is in the wake time,
        # and the row has both numbers of the class.
        self.assertGreaterEqual(row["wake_p50_ms"], 100.0)
        self.assertIn("aswap_readback_ms", row)
        self.assertIn("aswap_wait_ms", row)
        # Plain swap makes no such call, and the harness's calls are the same.
        self.assertEqual({plain[name] for name in ras.ASWAP_COLUMNS}, {""})
        self.assertLess(plain["wake_p50_ms"], 100.0)
        self.assertEqual(log.calls, log_p.calls)
        key = lambda cmds: sorted((c["agent_id"], c["turn"], c["op"]) for c in cmds)  # noqa: E731
        self.assertEqual(key(commands), key(commands_p))

    def test_swap_agent_marks_a_vm_idle_and_leaves_the_reclaim_to_the_pressure_watch(self) -> None:
        fleet = small_fleet(2, calls=2)
        calls: dict[str, list[str]] = {}
        with short_tmpdir() as td, patched(fcr, AgentSwap=recording_swap(calls)):
            row, _, _ = run_fleet(td, "i", fleet, {"sandbox_mode": "swap_agent", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["sandbox_mode"], row["admission_gated"]), ("swap_agent", 0))
        # Against swap_agent_turn_end only the call at the turn end changes, and
        # the class's pressure watch runs from the start of the run to its end.
        one = ["make_cgroup", "turn_idle", "start_wake", "finish_wake", "turn_idle", "remove_cgroup"]
        self.assertEqual(
            calls, {**{a["agent_id"]: one for a in fleet["agents"]}, "": ["watch_pressure", "stop_watch"]}
        )
        # No reclaim was written at a turn end.
        self.assertEqual(row["aswap_reclaim_writes"], 0)
        self.assertIn("aswap_pressure_checks", row)

    def test_a_pause_of_the_file_is_an_idle_period_as_an_llm_call_is(self) -> None:
        # A pause before the second call, and a pause at each agent's end. The
        # second agent also has a tool at its end, before its end pause.
        fleet = small_fleet(2, calls=2, gap_ms=100.0)
        for agent in fleet["agents"]:
            agent["end"]["gap_ms"] = 100.0
        fleet["agents"][1]["end"]["tool"] = {"op": "analyze", "ms": None, "n_calls": 1}
        first, second = (a["agent_id"] for a in fleet["agents"])
        with short_tmpdir() as td:
            for mode, turn in (("swap_agent_turn_end", "turn_ended"), ("swap_agent", "turn_idle")):
                with self.subTest(mode=mode):
                    calls: dict[str, list[str]] = {}
                    with patched(fcr, AgentSwap=recording_swap(calls)):
                        row, _, _ = run_fleet(td, mode, fleet, {"sandbox_mode": mode, "swap_max_mb": 4096})
                    self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
                    # A tool follows the pause, so the answer starts the read-back.
                    # The pause is counted, and the class is not told of it.
                    self.assertEqual(
                        calls[first], ["make_cgroup", turn, "start_wake", "finish_wake", turn, "remove_cgroup"]
                    )
                    # After the end tool the VM is in use, so the end pause is a new idle period.
                    self.assertEqual(
                        calls[second],
                        ["make_cgroup", turn, "start_wake", "finish_wake", turn, "start_wake", "finish_wake",
                         turn, "remove_cgroup"],
                    )
                    self.assertEqual(
                        (row["idle_llm_signals"], row["idle_pause_signals"], row["idle_end_signals"]), (4, 2, 2)
                    )
                    self.assertEqual(row["idle_signal_errors"], 0)
            # CoPack is given the same idle signals.
            copack, _, _ = run_fleet(td, "copack", fleet, {"sandbox_mode": "copack"}, cap_mb=4096)
            self.assertEqual(
                (copack["idle_llm_signals"], copack["idle_pause_signals"], copack["idle_end_signals"]), (4, 2, 2)
            )

    def test_the_waits_of_an_agent_for_its_vm_are_in_a_column(self) -> None:
        with short_tmpdir() as td:
            # A reclaim of 0.3 s and an answer at once: the answer waits for the
            # reclaim. The wait is in turn_end_wait_ms and in the VM's next wake time.
            fleet = small_fleet(2, calls=2, gap_ms=0.0)
            with patched(fcr, AgentSwap=recording_swap({}, turn_s=0.3, wake_s=0.0)):
                row, _, commands = run_fleet(td, "r", fleet, TURN_END_MODE)
            self.assertEqual(row["errors"], 0, row["first_error"])
            # One wait for each agent: after its last answer nothing wakes the VM.
            self.assertGreaterEqual(row["turn_end_wait_ms"], 2 * 250.0)
            self.assertLess(row["turn_end_wait_ms"], 4 * 250.0)
            self.assertGreaterEqual(min(c["wake_ms"] for c in commands if c["turn"] == 1), 250.0)
            self.assertLess(row["send_late_max_ms"], 250.0)
            # A call with no tool: no command follows the answer before it. So
            # that answer starts no read-back, and the call is not sent late.
            for agent in fleet["agents"]:
                agent["calls"][1]["tool"] = None
            calls: dict[str, list[str]] = {}
            with patched(fcr, AgentSwap=recording_swap(calls, turn_s=0.0, wake_s=0.3)):
                row, _, _ = run_fleet(td, "w", fleet, TURN_END_MODE)
            self.assertEqual(row["errors"], 0, row["first_error"])
            self.assertLess(row["send_late_max_ms"], 150.0)
            for agent in fleet["agents"]:
                self.assertEqual(calls[agent["agent_id"]], ["make_cgroup", "turn_ended", "remove_cgroup"])

    def test_an_answer_starts_the_read_back_exactly_when_a_tool_follows(self) -> None:
        # Three calls for each agent. Call 1 has a tool after a pause of 0.8 s.
        # Call 2 has no tool and no pause. The first agent ends at its last
        # answer; the second has a tool at its end.
        pause_s, readback_s = 0.8, 0.5
        fleet = small_fleet(2, calls=3, gap_ms=0.0)
        for agent in fleet["agents"]:
            agent["calls"][1]["gap_ms"] = pause_s * 1000.0
            agent["calls"][2]["tool"] = None
        first, second = (a["agent_id"] for a in fleet["agents"])
        fleet["agents"][1]["end"]["tool"] = {"op": "analyze", "ms": None, "n_calls": 1}
        calls: dict[str, list[str]] = {}
        started: dict[str, float] = {}
        lock = threading.Lock()

        class Timed(AgentSwap):
            """A read-back takes `readback_s` from its start; a command waits for the rest of it."""

            def _note(self, vm: str, name: str) -> None:
                with lock:
                    calls.setdefault(vm, []).append(name)

            def turn_ended(self, vm, pid):
                self._note(vm, "turn_ended")
                return super().turn_ended(vm, pid)

            def start_wake(self, vm, pid):
                super().start_wake(vm, pid)
                started[vm] = time.monotonic()
                self._note(vm, "start_wake")

            def finish_wake(self, vm, since=None):
                out = super().finish_wake(vm, since)
                time.sleep(max(0.0, started[vm] + readback_s - time.monotonic()))
                self._note(vm, "finish_wake")
                return out

        with short_tmpdir() as td:
            with patched(fcr, AgentSwap=Timed):
                row, _, commands = run_fleet(td, "a", fleet, TURN_END_MODE)
            plain, _, _ = run_fleet(td, "p", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        # A tool follows answer 0 after a pause: the read-back starts at the
        # answer, and the pause is not told to the class as idle. No tool
        # follows answer 1: no read-back. The last answer: a read-back only
        # for the tool at the agent's end.
        one = ["turn_ended", "start_wake", "finish_wake", "turn_ended"]
        self.assertEqual(calls[first], one)
        self.assertEqual(calls[second], [*one, "start_wake", "finish_wake"])
        # The read-back had the pause as its head start: the command does not wait for it.
        self.assertLess(max(c["wake_ms"] for c in commands if c["turn"] == 1), readback_s * 1000.0 / 2)
        # The call with no tool is not sent late by a read-back that no command uses.
        self.assertLess(row["send_late_max_ms"], readback_s * 1000.0 / 2)
        # The pause is counted as before, in every mode.
        for other in (row, plain):
            self.assertEqual(
                (other["idle_llm_signals"], other["idle_pause_signals"], other["idle_end_signals"]), (6, 2, 0)
            )

    def test_the_pause_after_a_tool_is_an_idle_period(self) -> None:
        # A pause of 0.4 s after each tool, before the LLM call is sent. The VM
        # manager has the VM in the thinking phase from the tool's end, so an
        # agent-aware mode is told there too, and not 0.4 s later at the submit.
        pause_s = 0.4
        fleet = small_fleet(2, calls=2, gap_ms=0.0)
        for agent in fleet["agents"]:
            for call in agent["calls"]:
                call["gap_after_tool_ms"] = pause_s * 1000.0
        stamps: dict[str, list[float]] = {}

        class Timed(AgentSwap):
            def turn_ended(self, vm, pid):
                stamps.setdefault(vm, []).append(time.monotonic())
                return super().turn_ended(vm, pid)

        with short_tmpdir() as td:
            with patched(fcr, AgentSwap=Timed):
                row, _, commands = run_fleet(td, "a", fleet, TURN_END_MODE)
            copack, _, _ = run_fleet(td, "c", fleet, {"sandbox_mode": "copack"}, cap_mb=4096)
            plain, _, _ = run_fleet(td, "p", fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096})
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        for agent in fleet["agents"]:
            vm = agent["agent_id"]
            # One reclaim for each idle period: the pause after the tool and the LLM call are one.
            self.assertEqual(len(stamps[vm]), 2)
            for turn in (0, 1):
                tool_end = max(c["_t1"] for c in commands if c["agent_id"] == vm and c["turn"] == turn)
                self.assertLess(stamps[vm][turn] - tool_end, pause_s / 2, (vm, turn))
        # The rows of the other modes count what they counted before: the pause
        # after a tool has no column.
        for other in (row, copack, plain):
            self.assertEqual(
                (other["idle_llm_signals"], other["idle_pause_signals"], other["idle_end_signals"]), (4, 0, 0)
            )

    def test_a_teardown_never_waits_for_a_read_back(self) -> None:
        calls: dict[str, list[str]] = {}
        Recording = recording_swap(calls)

        class Slow(Recording):
            def finish_wake(self, vm, since=None):
                time.sleep(1.0)  # a read-back from swap that takes a second
                return super().finish_wake(vm, since)

        with short_tmpdir() as td:
            (td / "cell.json").write_text(json.dumps(TURN_END_MODE), encoding="utf-8")
            repo = make_repos(td / "repos")[0]
            with env(COPACK_FC_CONFIG=str(td / "cell.json")), patched(fcr, AgentSwap=Slow):
                coord = ras.CoLocatedSandboxCoordinator(
                    mode="coloc_v24", cgroup_name="sb_run1", sandbox_ram_mb=512, work_dir=td / "work",
                    daemon_script=Path(ras.__file__).resolve().parent / "real_coding_sandbox_daemon.py",
                    python_bin=sys.executable, pytest_bin=fake_pytest(td), sandbox_runtime="mock",
                )
                try:
                    coord.register("a00", repo, 140.0)
                    coord.start()
                    coord.acquire_hot("a00", timeout_s=30.0)
                    coord.release("a00", "THINKING")
                    coord.llm_submitted("a00")
                    coord.llm_answered("a00")  # a command was to follow: the read-back is in flight
                    t0 = time.monotonic()
                    coord.destroy_agent("a00")
                    took_s = time.monotonic() - t0
                finally:
                    coord.stop()
        self.assertEqual(calls["a00"], ["make_cgroup", "turn_ended", "start_wake", "remove_cgroup"])
        self.assertLess(took_s, 0.5)

    def test_a_turn_end_call_that_raises_is_counted(self) -> None:
        class Raising(AgentSwap):
            def turn_ended(self, vm, pid):
                raise RuntimeError("the reclaim file is gone")

        with short_tmpdir() as td, patched(fcr, AgentSwap=Raising):
            row, _, _ = run_fleet(td, "e", small_fleet(2, calls=1), TURN_END_MODE)
        self.assertEqual((row["errors"], row["idle_signal_errors"]), (0, 2))

    def test_the_end_of_a_step_says_how_many_child_cgroups_stayed(self) -> None:
        fleet = small_fleet(2, calls=2)
        bad = fleet["agents"][1]["agent_id"]

        class Refusing(AgentSwap):
            def remove_cgroup(self, vm):
                if vm == bad:  # the kernel still holds a process of this VM
                    return {"event": "removed", "vm": vm, "status": "refused", "error": "rmdir: EBUSY"}
                return super().remove_cgroup(vm)

        line = "Child cgroups of the sandbox cgroup that stayed: "
        with short_tmpdir() as td:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                run_fleet(td, "ok", fleet, TURN_END_MODE)
            self.assertIn(line + "0\n", out.getvalue())
            # An agent that failed keeps its VM to the end of the step, where its cgroup is removed.
            out = io.StringIO()
            with contextlib.redirect_stdout(out), patched(fcr, AgentSwap=Refusing):
                row, _, _ = run_fleet(td, "bad", fleet, TURN_END_MODE, fail_agent=bad)
            self.assertEqual(row["errors"], 1)
            self.assertIn(line + "1\n", out.getvalue())

    def test_a_vm_process_starts_in_the_cgroup_of_its_vm(self) -> None:
        with short_tmpdir() as td:
            (td / "cgroup.subtree_control").write_text("memory\n", encoding="utf-8")
            swap = AgentSwap(td)
            swap.make_cgroup("dev_0001")
            (td / "aux").mkdir()
            runtime = types.SimpleNamespace(swap=swap, _spawn_vm=threading.local())
            spawn = fcr.FCSandboxRuntime._spawn_in_vm_cgroup
            golden = spawn(runtime, ["true"])
            runtime._spawn_vm.name = "dev_0001"
            vm = spawn(runtime, ["true"], stdout=subprocess.DEVNULL)
            for proc in (golden, vm):
                self.assertEqual(proc.wait(timeout=10), 0)
            self.assertEqual((td / "aux" / "cgroup.procs").read_text().split(), [str(golden.pid)])
            self.assertEqual((td / "vm_dev_0001" / "cgroup.procs").read_text().split(), [str(vm.pid)])


if __name__ == "__main__":
    unittest.main()
