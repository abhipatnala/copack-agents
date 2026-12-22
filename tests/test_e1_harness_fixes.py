"""E1, the fleet harness: lost sessions, the warm-up, the park records and the runtime's lines.

The names are in benchmarks/messy_real_world_stress.py.
Every test runs the mock VM runtime.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import resource
import time
import types
import unittest
from pathlib import Path
from typing import Any

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.messy_real_world_stress as messy
import benchmarks.real_agent_stress as ras
from copack_agents.active_set import AdmissionTimeoutError

from fleet_vm_support import run_fleet, small_fleet
from test_e1_harness import E1, numbered, timed_fleet, with_method
from test_harness_fc_support import (
    CallLog, StubLLM, env, fake_pytest, main_env, make_repos, patched, recording_coordinator, short_tmpdir,
)

TOOLS = ("ANALYZE", "PATCH_AND_TEST", "VERIFY")


def timed(fleet: dict[str, Any], times_ms: list[float], idle_ms: float = 31000.0) -> dict[str, Any]:
    """Give call k of every agent the fixed time times_ms[k] on the fleet clock."""
    for a in fleet["agents"]:
        a["arrival_ms"] = 0.0
        for k, c in enumerate(a["calls"]):
            c["sched_ms"] = times_ms[k]
            c["idle_before_ms"] = 0.0 if k == 0 else idle_ms
    return fleet


def horizon_fleet() -> dict[str, Any]:
    """2 agents, 4 calls, the last one fixed after the horizon of 2.5 s."""
    fleet = timed(small_fleet(2, calls=4), [100.0, 400.0, 900.0, 4000.0])
    fleet["scaling"]["horizon_ms"] = 2500.0
    return fleet


def rows_of(commands: list[dict[str, Any]], agent: str) -> list[dict[str, Any]]:
    return [r for r in numbered(commands) if r["agent_id"] == agent]


def run_main_mock(td: Path, name: str, fleet: dict[str, Any], extra: list[str]) -> dict[str, Any]:
    """main() end to end: the mock VM runtime, two stub LLM servers, real files."""
    run = td / name
    make_repos(run / "repos")
    fleet_p = run / "fleet.json"
    fleet_p.write_text(json.dumps(fleet), encoding="utf-8")
    out = run / "results" / "messy.csv"
    names = {"CoLocatedSandboxCoordinator": recording_coordinator(CallLog(), None, fake_pytest(run))}
    stdout, stderr = io.StringIO(), io.StringIO()
    with StubLLM() as real, StubLLM() as standin, main_env(run), patched(messy, **names):
        argv = [
            "--mode", "delta", "--evict", "none", "--sched", "fcfs", "--no-io-gate", "--sandbox-runtime", "mock",
            "--sandbox-ram-mb", "4096", "--repos-dir", str(run / "repos"), "--work-dir", str(run / "work"),
            "--phase-map", str(run / "p.json"), "--phase-shm", str(run / "p.shm"), "--nvme-mount", str(run),
            "--model", "stub-model", "--out-csv", str(out), "--fleet-file", str(fleet_p),
            "--base-url", real.base_url,
        ] + [standin.base_url if x == "STANDIN" else x for x in extra]
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc: Any = messy.main(argv)
        except SystemExit as exc:
            rc = exc.code
    # A run in a tree with uncommitted changes keeps its diff beside the results: not a result file.
    files = sorted(p.name for p in out.parent.iterdir() if not p.name.startswith("patch-")) \
        if out.parent.exists() else []
    return {"rc": rc, "stderr": stderr.getvalue(), "dir": out.parent, "files": files}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestLostSessions(unittest.TestCase):
    def test_a_lost_session_has_no_row_for_a_step_at_or_after_the_horizon(self) -> None:
        with short_tmpdir() as td:
            healthy, _, healthy_cmds = run_fleet(td, "healthy", horizon_fleet())
            row, _, commands = run_fleet(td, "lost", horizon_fleet(), fail_agent="dev_0001")
        # The healthy session stops at the horizon: rows for the calls 0, 1 and 2.
        self.assertEqual(sorted({r["turn"] for r in rows_of(healthy_cmds, "dev_0001")}), [0, 1, 2])
        lost = rows_of(commands, "dev_0001")
        self.assertEqual(
            [(r["turn"], r["ok"], r["error"].split(":")[0]) for r in lost],
            [(0, 1, ""), (1, 0, "command_failed"), (2, 0, "session_lost")],
        )
        self.assertEqual((row["lost_sessions"], row["failed_commands"]), (1, 2))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(healthy["failed_commands"], 0)

    def test_the_turns_of_a_lost_session_are_in_lost_turns_and_the_sum_adds_up(self) -> None:
        with short_tmpdir() as td:
            healthy, _, _ = run_fleet(td, "healthy", horizon_fleet())
            row, _, _ = run_fleet(td, "lost", horizon_fleet(), fail_agent="dev_0001")

        def turn_sum(r: dict[str, Any]) -> int:
            return r["completed_turns"] + r["open_turns"] + r["unstarted_turns"] + r["lost_turns"]

        self.assertEqual((healthy["planned_turns"], turn_sum(healthy), healthy["lost_turns"]), (8, 8, 0))
        # dev_0001 was answered once (call 0) and lost in the tool of call 1: 3 of its 4 calls got no answer.
        self.assertEqual((row["planned_turns"], turn_sum(row), row["lost_turns"]), (8, 8, 3))
        self.assertEqual((row["completed_turns"], row["unstarted_turns"], row["lost_sessions"]), (4, 1, 1))

    def test_a_teardown_that_fails_after_a_loss_does_not_end_the_cell(self) -> None:
        real_destroy = ras.CoLocatedSandboxCoordinator.destroy_agent

        def destroy(self: Any, agent_id: str) -> None:
            real_destroy(self, agent_id)
            if agent_id == "dev_0001":
                raise RuntimeError("the guest still runs its command")

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, destroy_agent=destroy):
            row, _, commands = run_fleet(td, "teardown", timed_fleet(2, calls=3), fail_agent="dev_0001")
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(row["lost_sessions"], 1)
        failed = [r for r in rows_of(commands, "dev_0001") if r["turn"] == 1]
        self.assertEqual(len(failed), 1)
        self.assertTrue(failed[0]["error"].startswith("command_failed: "), failed[0]["error"])
        self.assertIn("; teardown: RuntimeError: the guest still runs its command", failed[0]["error"])

    def test_a_second_command_that_answers_not_ok_loses_the_session(self) -> None:
        fleet = timed_fleet(2, calls=2)
        for a in fleet["agents"]:
            a["calls"][1]["tool"]["op"] = "patch_and_test+analyze"
        real_rpc = ras.unix_json_rpc

        def rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
            second = payload.get("op") == "ANALYZE" and str(payload.get("query", "")).startswith("t")
            if second and Path(sock_path).stem == "dev_0001":
                return {"ok": False, "error": "the second command was made to fail"}
            return real_rpc(sock_path, payload, timeout_s)

        with short_tmpdir() as td, patched(ras, unix_json_rpc=rpc):
            row, _, commands = run_fleet(td, "second", fleet)
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["lost_sessions"], row["failed_commands"]), (1, 1))
        self.assertEqual(row["lost_by_cause"], "wake_timeout=0 wake_failed=0 command_timeout=0 command_failed=1 verify_failed=0")
        step = [r for r in rows_of(commands, "dev_0001") if r["turn"] == 1]
        self.assertEqual([(r["op"], r["ok"]) for r in step], [("PATCH_AND_TEST", 1), ("ANALYZE", 0)])
        self.assertTrue(step[1]["error"].startswith("command_failed: "), step[1]["error"])
        self.assertEqual({r["lost_cause"] for r in step}, {"command_failed"})

    def test_outside_e1_a_second_command_that_answers_not_ok_goes_on_as_before(self) -> None:
        fleet = small_fleet(1, calls=2)
        fleet["agents"][0]["calls"][1]["tool"]["op"] = "patch_and_test+analyze"
        real_rpc = ras.unix_json_rpc

        def rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
            if payload.get("op") == "ANALYZE" and str(payload.get("query", "")).startswith("t"):
                return {"ok": False, "error": "the second command was made to fail"}
            return real_rpc(sock_path, payload, timeout_s)

        with short_tmpdir() as td, patched(ras, unix_json_rpc=rpc):
            row, _, _ = run_fleet(td, "plain", fleet)
        self.assertEqual((row["errors"], row["end_cause"], row["verified_agents"]), (0, "target_reached", 1))
        self.assertNotIn("lost_sessions", row)


class TestLoader(unittest.TestCase):
    def test_a_fixed_time_before_the_agents_arrival_is_refused(self) -> None:
        fleet = timed_fleet(1, calls=2)
        fleet["agents"][0]["arrival_ms"] = 5000.0
        with self.assertRaises(ValueError) as ctx:
            messy.validate_fleet(fleet)
        self.assertIn("sched_ms is below the agent's arrival_ms", str(ctx.exception))
        fleet["agents"][0]["arrival_ms"] = fleet["agents"][0]["calls"][0]["sched_ms"]
        messy.validate_fleet(fleet)  # at the arrival is allowed

    def test_the_tool_key_no_class_is_taken_as_true_on_analyze_only(self) -> None:
        fleet = timed_fleet(2, calls=2)
        fleet["agents"][0]["calls"][0]["tool"]["no_class"] = True  # call 0 runs analyze
        messy.validate_fleet(fleet)
        for change in ({"no_class": False}, {"no_class": 1}, {"no_class": "true"}):
            broken = copy.deepcopy(fleet)
            broken["agents"][0]["calls"][0]["tool"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError) as ctx:
                messy.validate_fleet(broken)
            self.assertIn("no_class must be true, on the op analyze", str(ctx.exception))
        broken = copy.deepcopy(fleet)
        broken["agents"][0]["calls"][1]["tool"]["no_class"] = True  # call 1 runs patch_and_test
        with self.assertRaises(ValueError):
            messy.validate_fleet(broken)
        # A file with the key replays as one without it: the same commands.
        with short_tmpdir() as td:
            row, _, commands = run_fleet(td, "noclass", fleet)
            plain_fleet = timed_fleet(2, calls=2)
            _, _, plain = run_fleet(td, "plain", plain_fleet)
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])

        def shape(cmds: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
            return [(r["agent_id"], r["turn"], r["step"], r["op"], r["ok"]) for r in numbered(cmds)]

        self.assertEqual(shape(commands), shape(plain))


class TestEndTool(unittest.TestCase):
    def test_the_tool_of_end_runs_at_its_fixed_time_and_counts_as_after_idle(self) -> None:
        # The file's author gives the tool of `end` a sched_ms that holds the pause
        # before it. Here the pause is 1.5 s on the fleet clock, and the file says
        # that the sandbox had no command for 60 s before it (idle_before_ms).
        fleet = timed_fleet(2, calls=2)  # the calls at 150 and 400 ms (plus the arrival)
        for a in fleet["agents"]:
            a["end"] = {"tool": {"op": "analyze", "ms": None, "n_calls": 1}, "gap_ms": 0.0,
                        "sched_ms": 1900.0 + float(a["arrival_ms"]), "idle_before_ms": 60000.0}
        messy.validate_fleet(fleet)
        signals: list[tuple[str, str, float]] = []
        real_idle = ras.CoLocatedSandboxCoordinator.agent_idle

        def idle(self: Any, agent_id: str, kind: str) -> None:
            signals.append((agent_id, kind, time.monotonic()))
            real_idle(self, agent_id, kind)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, agent_idle=idle):
            row, _, commands = run_fleet(td, "end", fleet)
        self.assertEqual((row["errors"], row["end_cause"], row["verified_agents"]), (0, "target_reached", 2),
                         row["first_error"])
        rows = numbered(commands)
        ends = [r for r in rows if r["turn"] == 2 and r["step"] == 0]
        self.assertEqual(sorted(r["agent_id"] for r in ends), ["dev_0000", "dev_0001"])
        for r in ends:
            first = next(x for x in rows if x["agent_id"] == r["agent_id"] and x["turn"] == 0 and x["step"] == 0)
            # At its fixed time: 1.75 s after the fixed time of call 0, not right after the last answer.
            self.assertAlmostEqual(r["sched_s"] - first["sched_s"], 1.75, places=3)
            self.assertGreaterEqual(r["arrival_s"], r["sched_s"] - 0.002)
            self.assertLess(r["submit_late_ms"], 300.0)
            # Measured as a command after idle: the file's idle time is in the row, 30 s or more.
            self.assertEqual(r["idle_before_ms"], 60000.0)
            self.assertGreaterEqual(r["idle_before_ms"], 30000.0)
            self.assertEqual((r["op"], r["ok"], r["lost_cause"]), ("ANALYZE", 1, ""))
        # The pause before the tool of `end` was told as a pause: for each agent the
        # wait for the fixed time of call 0's tool and the one before `end`. Call 1's
        # tool follows its answer, so that answer is told (llm_answered), not a pause.
        self.assertEqual(sorted((a, kind) for a, kind, _t in signals if kind == "pause"),
                         [("dev_0000", "pause")] * 2 + [("dev_0001", "pause")] * 2)

    def test_a_lost_session_has_a_row_for_the_tool_of_end(self) -> None:
        fleet = timed_fleet(1, calls=2)
        fleet["agents"][0]["end"] = {"tool": {"op": "analyze", "ms": None, "n_calls": 1}, "gap_ms": 0.0,
                                     "sched_ms": 700.0, "idle_before_ms": 60000.0}
        with short_tmpdir() as td:
            row, _, commands = run_fleet(td, "endlost", fleet, fail_agent="dev_0000")
        self.assertEqual((row["errors"], row["lost_sessions"], row["failed_commands"]), (0, 1, 2))
        end_rows = [r for r in numbered(commands) if r["turn"] == 2]
        self.assertEqual([(r["op"], r["ok"], r["error"], r["idle_before_ms"]) for r in end_rows],
                         [("ANALYZE", 0, "session_lost", 60000.0)])
        self.assertEqual(end_rows[0]["start_s"], end_rows[0]["sched_s"])


class TestWarmUp(unittest.TestCase):
    def test_a_warm_up_wake_that_fails_has_one_wake_row(self) -> None:
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot

        def acquire(self: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            if agent_id == "dev_0001":
                time.sleep(float(timeout_s or 0.0))  # the wake waits for room until its limit
                raise AdmissionTimeoutError("no room below the admission cap in time")
            return real_acquire(self, agent_id, timeout_s)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, acquire_hot=acquire):
            row, _, commands = run_fleet(td, "warm", timed_fleet(2, calls=3), e1=E1(settle_cap_s=20.0, wake_limit_s=0.4))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["lost_sessions"], row["wake_timeouts"], row["lost_turns"]), (1, 1, 3))
        lost = rows_of(commands, "dev_0001")
        wake = [r for r in lost if r["op"] == "WAKE"]
        self.assertEqual([(r["turn"], r["step"], r["ok"], r["lost_cause"], r["sched_s"], r["idle_before_ms"])
                          for r in wake], [(-1, 0, 0, "wake_timeout", "", "")])
        self.assertTrue(wake[0]["error"].startswith("wake_timeout: AdmissionTimeoutError"))
        # Then one row for each tool step, which did not run. The count of failed WAKE rows is the cause's count.
        self.assertEqual([(r["turn"], r["error"]) for r in lost if r["op"] != "WAKE"],
                         [(0, "session_lost"), (1, "session_lost"), (2, "session_lost")])
        self.assertEqual(row["failed_commands"], 4)

    def test_the_warm_up_tells_the_runtime_that_each_agent_is_idle(self) -> None:
        signals: list[tuple[str, str]] = []
        real_idle = ras.CoLocatedSandboxCoordinator.agent_idle

        def idle(self: Any, agent_id: str, kind: str) -> None:
            signals.append((agent_id, kind))
            real_idle(self, agent_id, kind)

        fleet = timed_fleet(3, calls=1)  # one call: the file itself has no pause
        overlay = {"sandbox_mode": "swap_agent", "swap_max_mb": 4096}
        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, agent_idle=idle):
            plain, _, _ = run_fleet(td, "nowarm", timed_fleet(3, calls=1), overlay)
            before = len(signals)
            row, _, _ = run_fleet(td, "warm", fleet, overlay, e1=E1(settle_cap_s=20.0))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        # Without the warm-up: one pause signal for each agent, for the wait to the
        # fixed time of its one tool. The warm-up adds one more for each agent.
        self.assertEqual(before, 3)
        self.assertEqual(sorted(signals), sorted([("dev_0000", "pause"), ("dev_0001", "pause"), ("dev_0002", "pause")] * 3))
        self.assertEqual((plain["idle_pause_signals"], row["idle_pause_signals"]), (3, 6))
        self.assertEqual((row["sandbox_mode"], row["settle_capped"], row["settle_parks_left"]), ("swap_agent", 0, 0))

    def test_the_settle_step_ends_on_the_runtimes_own_parks_in_flight(self) -> None:
        # The real method of the runtime, in the mock: six sessions under a
        # cap with room for two, so the warm-up itself makes the reaper park VMs.
        asked: list[int] = []
        real_parks = fcr.FCSandboxRuntime.parks_in_flight

        def parks(self: Any) -> int:
            n = real_parks(self)
            asked.append(n)
            return n

        with short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, "parks_in_flight", parks):
            row, _, commands = run_fleet(td, "copack", timed_fleet(6, calls=2), e1=E1(settle_cap_s=60.0))
            asked_copack = list(asked)
            swap, _, _ = run_fleet(td, "swap", timed_fleet(3, calls=1),
                                   {"sandbox_mode": "swap_plain", "swap_max_mb": 4096}, e1=E1(settle_cap_s=60.0))
        self.assertEqual((row["errors"], row["end_cause"], row["verified_agents"]), (0, "target_reached", 6),
                         row["first_error"])
        self.assertEqual((row["sandbox_mode"], row["settle_capped"], row["settle_parks_left"]), ("copack", 0, 0))
        self.assertGreater(row["freezes"], 0)  # parks happened under this cap
        self.assertEqual(asked_copack[-messy.SETTLE_QUIET_POLLS:], [0] * messy.SETTLE_QUIET_POLLS)
        self.assertEqual(set(asked[len(asked_copack):]), {0})
        self.assertGreaterEqual(row["settle_s"], (messy.SETTLE_QUIET_POLLS - 1) * messy.SETTLE_POLL_S)
        # Every first step of the measured window met a VM that the warm-up had forked.
        firsts = [r for r in numbered(commands) if r["turn"] == 0 and r["step"] == 0]
        self.assertEqual(len(firsts), 6)
        self.assertTrue(all(r["wake_kind"] in ("hot", "thaw") for r in firsts), firsts)
        # A mode that never parks answers 0 at once.
        self.assertEqual((swap["settle_capped"], swap["settle_parks_left"], swap["end_cause"]),
                         (0, 0, "target_reached"))


class TestRealServerOnly(unittest.TestCase):
    def test_only_real_server_requests_reach_the_queue_wait_average(self) -> None:
        seen: list[str] = []
        real_observe = messy.PrioritySchedulerHelper.observe_ttft

        def observe(self: Any, agent_id: str, ttft_s: float) -> None:
            seen.append(agent_id)
            real_observe(self, agent_id, ttft_s)

        with StubLLM() as real, StubLLM() as standin, short_tmpdir() as td, patched(
            messy.PrioritySchedulerHelper, observe_ttft=observe
        ):
            row, _, _ = run_fleet(td, "two", small_fleet(3, calls=2), base_url=real.base_url,
                                  e1=E1(standin_url=standin.base_url, real_agents=1))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(seen, ["dev_0000", "dev_0000"])
        self.assertEqual(row["completed_turns"], 6)  # this column counts both servers


class TestRuntimeUnavailable(unittest.TestCase):
    """A runtime that cannot run the cell ends the run: no row, and never a counted loss."""

    def acquire(self) -> Any:
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot

        def acquire(inner: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            if agent_id == "dev_0001":
                raise fcr.SandboxRuntimeUnavailable("the guest of dev_0001 answered INIT with pad_mode None")
            return real_acquire(inner, agent_id, timeout_s)

        return acquire

    def test_in_a_step_and_in_the_warm_up(self) -> None:
        for name, opts in (("step", E1(wake_limit_s=5.0)), ("warm", E1(settle_cap_s=20.0))):
            with self.subTest(where=name), short_tmpdir() as td, patched(
                ras.CoLocatedSandboxCoordinator, acquire_hot=self.acquire()
            ):
                with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                    run_fleet(td, name, timed_fleet(2, calls=2), e1=opts)
                self.assertIn("pad_mode None", str(ctx.exception))

    def test_main_ends_with_one_line_and_writes_no_row(self) -> None:
        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, acquire_hot=self.acquire()):
            out = run_main_mock(td, "main", timed_fleet(2, calls=2), ["--settle-cap-s", "20"])
        self.assertIsInstance(out["rc"], str)
        self.assertIn("pad_mode None", out["rc"])
        self.assertIn("the run was ended and has no row", out["rc"])
        self.assertEqual(out["files"], [])


class TestGuestWithoutPadding(unittest.TestCase):
    """COPACK_E1_GUEST_PAD=unique and a guest that does not confirm the padding: the run ends, with no row.

    Three inputs: with the settle step, with the wake limit only, with no E1 input. The
    runtime's own check runs on the mock guest's answer, which has no
    pad_mode, as it runs for a real guest whose daemon is of before the field.
    """

    LINE = "COPACK_E1_GUEST_PAD=unique: the guest of dev_000"

    def old_guest(self) -> Any:
        real = fcr.FCSandboxRuntime._check_guest_pad

        def as_a_real_guest(inner: Any, agent_id: str, answer: dict[str, Any]) -> None:
            proxy = types.SimpleNamespace(mock=False, guest_pad=inner.guest_pad, owner=inner.owner,
                                          _guest_pad_error=inner._guest_pad_error)
            try:
                real(proxy, agent_id, answer)
            finally:
                inner._guest_pad_error = inner._guest_pad_error or proxy._guest_pad_error

        return as_a_real_guest

    def ends_with_the_runtimes_line(self, name: str, fleet: dict[str, Any], extra: list[str]) -> None:
        with short_tmpdir() as td, env(**{fcr.GUEST_PAD_ENV: "unique"}), patched(
            fcr.FCSandboxRuntime, _check_guest_pad=self.old_guest()
        ):
            # The loop of the harness: the runtime's error comes out, and no session was counted as lost.
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                run_fleet(td, name + "_loop", copy.deepcopy(fleet), **self.batch(extra))
            self.assertIn(self.LINE, str(ctx.exception))
            # main(): one line, no row, no file of commands.
            out = run_main_mock(td, name, fleet, extra)
        self.assertIsInstance(out["rc"], str, out["stderr"])
        self.assertTrue(out["rc"].startswith("error: " + self.LINE), out["rc"])
        self.assertIn("answered INIT with pad_mode None", out["rc"])
        self.assertTrue(out["rc"].endswith("so the run stops.; the run was ended and has no row"), out["rc"])
        self.assertEqual(len(out["rc"].splitlines()), 1)
        self.assertEqual(out["files"], [])

    @staticmethod
    def batch(extra: list[str]) -> dict[str, Any]:
        """The options of `extra` as run_fleet takes them."""
        opts = dict(zip(extra[::2], extra[1::2]))
        if not opts:
            return {}
        return {"e1": E1(settle_cap_s=float(opts["--settle-cap-s"]) if "--settle-cap-s" in opts else None,
                         wake_limit_s=float(opts["--wake-limit-s"]) if "--wake-limit-s" in opts else None)}

    def test_a_an_e1_replay_with_the_settle_step(self) -> None:
        self.ends_with_the_runtimes_line("pad_settle", timed_fleet(3, calls=2), ["--settle-cap-s", "5"])

    def test_b_an_e1_replay_with_the_wake_limit_only(self) -> None:
        self.ends_with_the_runtimes_line("pad_wake", timed_fleet(3, calls=2), ["--wake-limit-s", "20"])

    def test_c_a_replay_with_no_e1_input(self) -> None:
        self.ends_with_the_runtimes_line("pad_plain", small_fleet(3, calls=2), [])


class TestWakeCause(unittest.TestCase):
    def test_a_timeout_inside_the_wake_before_the_wake_limit_is_wake_failed(self) -> None:
        # The guest's INIT has its own limit of 60 s. Its TimeoutError comes out of
        # the wake long before --wake-limit-s: the wake did not reach the limit.
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot
        wakes: dict[str, int] = {}

        def acquire(inner: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            wakes[agent_id] = wakes.get(agent_id, 0) + 1
            if agent_id == "dev_0000" and wakes[agent_id] == 2:
                raise TimeoutError("the guest did not answer INIT in 60 s")
            if agent_id == "dev_0001" and wakes[agent_id] == 2:
                time.sleep(float(timeout_s or 0.0))  # this one waits until the wake limit
                raise TimeoutError("no room below the admission cap in time")
            return real_acquire(inner, agent_id, timeout_s)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, acquire_hot=acquire):
            row, _, commands = run_fleet(td, "cause", timed_fleet(2, calls=2), e1=E1(wake_limit_s=0.5))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(row["lost_by_cause"], "wake_timeout=1 wake_failed=1 command_timeout=0 command_failed=0 verify_failed=0")
        self.assertEqual((row["lost_sessions"], row["wake_timeouts"]), (2, 1))
        wake = {r["agent_id"]: r for r in numbered(commands) if r["op"] == "WAKE"}
        self.assertEqual((wake["dev_0000"]["lost_cause"], wake["dev_0000"]["error"]),
                         ("wake_failed", "wake_failed: TimeoutError: the guest did not answer INIT in 60 s"))
        self.assertEqual((wake["dev_0001"]["lost_cause"], wake["dev_0001"]["error"]),
                         ("wake_timeout", "wake_timeout: TimeoutError: no room below the admission cap in time"))
        # The rule itself: the class and the limit, both.
        self.assertEqual(messy._wake_cause(TimeoutError("x"), 59.0, 120.0), "wake_failed")
        self.assertEqual(messy._wake_cause(TimeoutError("x"), 120.0, 120.0), "wake_timeout")
        self.assertEqual(messy._wake_cause(AdmissionTimeoutError("x"), 20.0, 20.0), "wake_timeout")
        self.assertEqual(messy._wake_cause(RuntimeError("x"), 300.0, 120.0), "wake_failed")
        self.assertEqual(messy._wake_cause(TimeoutError("x"), 300.0, None), "wake_failed")


class TestRowFacts(unittest.TestCase):
    def test_the_row_has_the_guests_padding_as_the_runtime_records_it(self) -> None:
        with short_tmpdir() as td:
            shared, _, _ = run_fleet(td, "shared", timed_fleet(1, calls=1))
            with env(**{fcr.GUEST_PAD_ENV: "unique"}):
                asked, _, _ = run_fleet(td, "unique", timed_fleet(1, calls=1))
            plain, _, _ = run_fleet(td, "plain", small_fleet(1, calls=1))
        # The mock guest pads nothing, and the runtime's record says so (its cell_extra entry).
        self.assertEqual((shared["guest_pad"], asked["guest_pad"]), ("shared", "none"))
        self.assertEqual((asked["errors"], asked["end_cause"]), (0, "target_reached"), asked["first_error"])
        self.assertNotIn("guest_pad", plain)
        # A real microVM that took the padding: the runtime's entry is the value asked for.
        real_extra = fcr.FCSandboxRuntime.cell_extra

        def extra(inner: Any) -> dict[str, Any]:
            return {**real_extra(inner), "guest_pad": "unique"}

        with short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, "cell_extra", extra):
            out = run_main_mock(td, "row", timed_fleet(1, calls=1), [])
            self.assertEqual(out["rc"], 0, out["stderr"])
            self.assertEqual(read_csv(out["dir"] / "messy.csv")[0]["guest_pad"], "unique")

    def test_the_row_has_this_process_s_own_limits_of_open_files(self) -> None:
        old = resource.getrlimit(resource.RLIMIT_NOFILE)
        soft = old[0] - 7 if old[0] != resource.RLIM_INFINITY else 4096  # lowering the soft limit needs no right
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, old[1]))
        try:
            with short_tmpdir() as td:
                row, _, _ = run_fleet(td, "nofile", timed_fleet(1, calls=1))
                plain, _, _ = run_fleet(td, "plain", small_fleet(1, calls=1))
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, old)
        hard = -1 if old[1] == resource.RLIM_INFINITY else old[1]
        self.assertEqual((row["nofile_soft"], row["nofile_hard"]), (soft, hard))
        self.assertEqual(messy.nofile_limits(), (-1 if old[0] == resource.RLIM_INFINITY else old[0], hard))
        self.assertNotIn("nofile_soft", plain)
        self.assertNotIn("nofile_hard", plain)


class TestParkRecords(unittest.TestCase):
    # Two stamps in ns of exactly 12 digits: what CLOCK_MONOTONIC gives while a host is up 100 to 1,000 s.
    NS_A = int("123456" + "789012")
    NS_B = int("9" * 12)

    def records(self) -> list[dict[str, Any]]:
        copack = {
            "agent_id": "dev_0000", "gen": 3, "order": "kill_first", "kill_mono_ns": self.NS_A,
            "durable_mono_ns": self.NS_B, "durable_exact": True,
            "loss_window_ms": (self.NS_B - self.NS_A) / 1e6, "slot_bytes_at_kill": 41943040,
            "slot_bytes_at_durable": 0, "committed": True,
        }
        full = {
            "agent_id": "dev_0001", "gen": 0, "order": "kill_first", "kill_mono_ns": self.NS_A + 5,
            "durable_mono_ns": 0, "durable_exact": False, "loss_window_ms": None, "slot_bytes_at_kill": 0,
            "slot_bytes_at_durable": 0, "committed": False, "snapshot_type": "Full",
            "create_mono_ns": self.NS_A, "synced_mono_ns": self.NS_B, "snapshot_bytes": 704643072,
        }
        return [copack, full]

    def test_a_stamp_of_12_digits_in_ns_is_written_in_ms_and_passes_the_row_check(self) -> None:
        self.assertEqual((len(str(self.NS_A)), len(str(self.NS_B))), (12, 12))
        copack, full = self.records()
        # The record as it is in memory is refused: this is why the file holds ms.
        with self.assertRaises(ValueError):
            messy.check_row_leaks({k: v for k, v in copack.items() if not isinstance(v, bool)})
        lines = [messy.park_line(r, "run-x") for r in (copack, full)]
        for line in lines:
            messy.check_row_leaks(line)  # raises if a value breaks the leak rule
            self.assertFalse([k for k in line if k.endswith("_ns")], line)
            self.assertEqual((line["schema"], line["run_id"]), ("copack-parks/1", "run-x"))
        self.assertEqual(list(lines[0]), [
            "schema", "run_id", "agent_id", "gen", "order", "kill_mono_ms", "durable_mono_ms", "durable_exact",
            "loss_window_ms", "slot_bytes_at_kill", "slot_bytes_at_durable", "committed",
        ])
        self.assertEqual(list(lines[1])[12:], ["snapshot_type", "create_mono_ms", "synced_mono_ms", "snapshot_bytes"])
        # round(ms * 1000000) gives each ns back.
        self.assertEqual(round(lines[0]["kill_mono_ms"] * 1_000_000), self.NS_A)
        self.assertEqual(round(lines[0]["durable_mono_ms"] * 1_000_000), self.NS_B)
        self.assertEqual(round(lines[1]["kill_mono_ms"] * 1_000_000), self.NS_A + 5)
        self.assertEqual(round(lines[1]["create_mono_ms"] * 1_000_000), self.NS_A)
        self.assertEqual(round(lines[1]["synced_mono_ms"] * 1_000_000), self.NS_B)
        # 0 means "no stamp" and stays 0; a flag is 1 or 0; a missing value stays empty.
        self.assertEqual((lines[1]["durable_mono_ms"], lines[1]["committed"], lines[1]["durable_exact"]), (0, 0, 0))
        self.assertEqual((lines[0]["committed"], lines[0]["durable_exact"]), (1, 1))
        self.assertIsNone(lines[1]["loss_window_ms"])
        self.assertEqual(lines[0]["loss_window_ms"], round((self.NS_B - self.NS_A) / 1e6, 6))
        # As the file holds it: one JSON object on a line, with at most 6 decimal places.
        with short_tmpdir() as td:
            path = Path(td) / messy.PARKS_FILE
            messy.append_json_lines(path, lines)
            text = path.read_text(encoding="utf-8")
        self.assertEqual([json.loads(x) for x in text.splitlines()], lines)
        self.assertNotIn(str(self.NS_A), text)
        self.assertNotIn(str(self.NS_B), text)
        self.assertEqual((messy.mono_ms(0), messy.mono_ms(self.NS_B)), (0, 999999.999999))

    def test_main_writes_the_runtimes_park_records_beside_the_commands(self) -> None:
        records = self.records()
        with short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, "park_records", lambda self: records):
            before_ms = time.monotonic_ns() / 1e6
            out = run_main_mock(td, "parks", timed_fleet(2, calls=2), ["--request-log"])
            after_ms = time.monotonic_ns() / 1e6
            self.assertEqual(out["rc"], 0, out["stderr"])
            self.assertEqual(out["files"], ["commands.csv", "messy.csv", "parks.jsonl", "requests.csv"])
            row = read_csv(out["dir"] / "messy.csv")[0]
            lines = [json.loads(x) for x in (out["dir"] / "parks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines, [messy.park_line(r, row["run_id"]) for r in records])
        self.assertEqual(row["park_records"], "2")
        # The run's start is on the same clock, in ms with at most 6 decimal places.
        start = row["run_start_mono_ms"]
        self.assertLessEqual(len(start.partition(".")[2]), 6)
        self.assertTrue(before_ms <= float(start) <= after_ms, (before_ms, start, after_ms))
        self.assertEqual(row["lost_turns"], "0")
        self.assertEqual(list(row)[-11:], ["lost_turns", "run_start_mono_ms", "park_records", "guest_pad",
                                           "nofile_soft", "nofile_hard", "t0_mono_ms", "verify_failed", "kv_gc_on",
                                           "session_errors_standin", "session_errors_real"])

    def test_a_run_with_no_park_writes_no_file_and_counts_0(self) -> None:
        # The mock ends no real VM, so the runtime's own list is empty.
        with short_tmpdir() as td:
            out = run_main_mock(td, "noparks", timed_fleet(2, calls=2), [])
            self.assertEqual(out["rc"], 0, out["stderr"])
            self.assertEqual(out["files"], ["commands.csv", "messy.csv"])
            self.assertEqual(read_csv(out["dir"] / "messy.csv")[0]["park_records"], "0")
        with short_tmpdir() as td:
            parks: list[dict[str, Any]] = []
            row, _, _ = run_fleet(td, "direct", timed_fleet(1, calls=1), park_log=parks)
        self.assertEqual((row["park_records"], parks), (0, []))


if __name__ == "__main__":
    unittest.main()
