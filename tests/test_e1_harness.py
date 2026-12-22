"""E1, the fleet harness: the inputs of an E1 replay, in the mock runtime.

The names are fixed in benchmarks/messy_real_world_stress.py: the fleet keys
sched_ms and idle_before_ms, the options of E1Options, the columns of
copack-commands/2, the request file, the counted failures and the fleet's t0.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Iterator

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.messy_real_world_stress as messy
import benchmarks.real_agent_stress as ras
from copack_agents.active_set import AdmissionTimeoutError

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import StubLLM, patched, short_tmpdir

HAS_SETTINGS = importlib.util.find_spec("benchmarks.host_tuning") is not None
E1 = messy.E1Options  # every test names its inputs


@contextlib.contextmanager
def with_method(cls: type, name: str, fn: Any) -> Iterator[None]:
    """Give `cls` the method `name` for a with-block, also when it has none."""
    had = name in cls.__dict__
    old = cls.__dict__.get(name)
    setattr(cls, name, fn)
    try:
        yield
    finally:
        if had:
            setattr(cls, name, old)
        else:
            delattr(cls, name)


def numbered(commands: list[dict[str, Any]], e1: bool = True) -> list[dict[str, Any]]:
    return messy.number_command_steps(commands, "run-x", messy.command_columns(e1))


def timed_fleet(n: int, calls: int = 2, first_ms: float = 150.0, step_ms: float = 250.0) -> dict[str, Any]:
    """small_fleet with a fixed time and an idle time on every tool step."""
    fleet = small_fleet(n, calls=calls)
    for a in fleet["agents"]:
        for k, c in enumerate(a["calls"]):
            c["sched_ms"] = first_ms + step_ms * k + float(a["arrival_ms"])
            c["idle_before_ms"] = 0.0 if k == 0 else 31000.0
    return fleet


class TestFleetKeys(unittest.TestCase):
    def test_the_two_keys_are_read_and_checked(self) -> None:
        fleet = timed_fleet(2)
        messy.validate_fleet(fleet)
        self.assertTrue(messy.fleet_has_e1_keys(fleet))
        self.assertFalse(messy.fleet_has_e1_keys(small_fleet(2)))

        def broken(change) -> str:
            f = copy.deepcopy(fleet)
            change(f["agents"][0]["calls"])
            with self.assertRaises(ValueError) as ctx:
                messy.validate_fleet(f)
            return str(ctx.exception)

        def no_tool(calls) -> None:
            calls[1]["tool"] = None

        def negative(calls) -> None:
            calls[0]["sched_ms"] = -1.0

        def backwards(calls) -> None:
            calls[1]["sched_ms"] = calls[0]["sched_ms"] - 1.0

        def nan(calls) -> None:
            calls[1]["idle_before_ms"] = float("nan")

        self.assertIn("but no tool", broken(no_tool))
        self.assertIn("sched_ms must be", broken(negative))
        self.assertIn("below the sched_ms of an earlier call", broken(backwards))
        self.assertIn("idle_before_ms must be", broken(nan))

    def test_the_options_that_cannot_work_together_are_refused(self) -> None:
        fleet = small_fleet(2)
        cases = [
            (E1(wake_limit_s=5.0), None, "mock", "need --fleet-file"),
            (E1(standin_url="http://127.0.0.1:1"), fleet, "mock", "go together"),
            (E1(real_agents=1), fleet, "mock", "go together"),
            (E1(standin_url="http://127.0.0.1:1", real_agents=-1), fleet, "mock", "0 or more"),
            (E1(command_limit_s=0.0), fleet, "mock", "above 0"),
            (E1(settle_cap_s=float("inf")), fleet, "mock", "above 0"),
            (E1(settle_cap_s=10.0), fleet, "process", "firecracker or mock"),
        ]
        for opts, f, runtime, text in cases:
            with self.subTest(opts=opts, runtime=runtime):
                with self.assertRaises(ValueError) as ctx:
                    messy.check_e1_options(opts, f, runtime)
                self.assertIn(text, str(ctx.exception))
        messy.check_e1_options(E1(), None, "process")  # no input: nothing to check

    def test_the_parser_takes_the_options(self) -> None:
        args = messy.build_parser().parse_args([
            "--mode", "delta", "--standin-url", "http://127.0.0.1:8100", "--real-agents", "48",
            "--wake-limit-s", "120", "--command-limit-s", "90", "--request-log", "--settle-cap-s", "900",
        ])
        self.assertEqual(
            (args.standin_url, args.real_agents, args.wake_limit_s, args.command_limit_s, args.request_log,
             args.settle_cap_s),
            ("http://127.0.0.1:8100", 48, 120.0, 90.0, True, 900.0),
        )
        plain = messy.build_parser().parse_args(["--mode", "delta"])
        self.assertFalse(messy.E1Options(
            standin_url=plain.standin_url, real_agents=plain.real_agents, wake_limit_s=plain.wake_limit_s,
            command_limit_s=plain.command_limit_s, request_log=plain.request_log,
            settle_cap_s=plain.settle_cap_s,
        ).active)


class TestNoNewInput(unittest.TestCase):
    """The invariant: a replay with no new input writes what it wrote at 37ce9b9."""

    def test_the_columns_are_those_of_schema_1(self) -> None:
        self.assertEqual(messy.result_columns(()), messy.result_columns((), e1=False))
        self.assertFalse(set(messy.E1_ROW_COLUMNS) & set(messy.result_columns(())))
        self.assertEqual(messy.command_columns(False), messy.COMMAND_COLUMNS)
        self.assertEqual(len(messy.COMMAND_COLUMNS), 14)
        with short_tmpdir() as td:
            row, log, commands = run_fleet(td, "plain", small_fleet(2))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertFalse(set(messy.E1_ROW_COLUMNS) & set(row))
        rows = numbered(commands, e1=False)
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(tuple(r), messy.COMMAND_COLUMNS)
            self.assertEqual(r["schema"], messy.COMMANDS_SCHEMA)
        # The wake limit of the delta runtime is no limit, as before.
        self.assertTrue(all(e[1] is None for calls in log.calls.values() for e in calls if e[0] == "acquire_hot"))


class TestFixedTimes(unittest.TestCase):
    def test_a_tool_command_is_offered_at_its_fixed_time(self) -> None:
        fleet = timed_fleet(2)
        with short_tmpdir() as td:
            row, _, commands = run_fleet(td, "timed", fleet)
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        for name in messy.E1_ROW_COLUMNS:
            self.assertIn(name, row)
        self.assertEqual((row["lost_sessions"], row["failed_commands"]), (0, 0))
        rows = numbered(commands)
        self.assertTrue(all(r["schema"] == messy.COMMANDS_SCHEMA_E1 for r in rows))
        self.assertEqual(tuple(rows[0]), messy.COMMAND_COLUMNS + messy.E1_COMMAND_COLUMNS)
        self.assertEqual(len(rows[0]), 22)
        firsts = [r for r in rows if r["step"] == 0]
        self.assertEqual(len(firsts), 4)  # 2 agents x 2 calls
        sched = sorted(r["sched_s"] for r in firsts)
        # The fixed times are 250 ms apart in each agent (150, 154, 400 and 404 ms on the fleet clock).
        self.assertAlmostEqual(sched[2] - sched[0], 0.25, places=3)
        for r in firsts:
            # Offered at or after its fixed time; the lateness is the harness's own.
            self.assertGreaterEqual(r["arrival_s"], r["sched_s"] - 0.002)
            self.assertAlmostEqual(r["submit_late_ms"], (r["arrival_s"] - r["sched_s"]) * 1000.0, delta=0.2)
            self.assertLess(r["submit_late_ms"], 200.0)
            self.assertEqual(r["server"], "real")
            self.assertEqual(r["lost_cause"], "")
            self.assertIn(r["wake_kind"], ("fork", "hot", "thaw"))
            self.assertEqual(r["restored_kb"], "")  # the mock has no VM process
        self.assertEqual(sorted(r["idle_before_ms"] for r in firsts), [0.0, 0.0, 31000.0, 31000.0])
        # The first step of each agent forks its VM.
        self.assertEqual(sorted(r["wake_kind"] for r in firsts if r["turn"] == 0), ["fork", "fork"])
        # PATCH_AND_TEST took the lease; ANALYZE did not.
        for r in rows:
            self.assertGreaterEqual(r["lease_wait_ms"], 0.0)
            if r["op"] == "ANALYZE" and r["turn"] == 0:
                self.assertEqual(r["lease_wait_ms"], 0.0)

    def test_the_wake_limit_is_one_limit(self) -> None:
        with short_tmpdir() as td:
            row, log, _ = run_fleet(td, "limit", small_fleet(2), e1=E1(wake_limit_s=33.0))
        self.assertEqual(row["end_cause"], "target_reached", row["first_error"])
        limits = {e[1] for calls in log.calls.values() for e in calls if e[0] == "acquire_hot"}
        self.assertEqual(limits, {33.0})


class TestTwoServers(unittest.TestCase):
    def test_the_first_agents_use_the_real_server_and_only_they_take_the_gate(self) -> None:
        fleet = small_fleet(3, calls=2)
        seen: list[tuple[str, str, bool]] = []
        real_stream = messy.stream_completion_with_usage

        def stream(*args: Any, **kwargs: Any) -> Any:
            seen.append((kwargs["agent_id"], kwargs["base_url"], kwargs["io_gate"] is not None))
            return real_stream(*args, **kwargs)

        real_cell = messy.resolve_cell

        def gate_on(*args: Any, **kwargs: Any) -> Any:
            return real_cell(*args, **{**kwargs, "io_gate": True})

        requests: list[dict[str, Any]] = []
        with StubLLM() as real, StubLLM() as standin, short_tmpdir() as td, patched(
            messy, stream_completion_with_usage=stream, resolve_cell=gate_on
        ):
            row, _, commands = run_fleet(
                td, "two", fleet, base_url=real.base_url,
                e1=E1(standin_url=standin.base_url, real_agents=1, request_log=True), request_log=requests,
            )
            real_agents = {r["agent_id"] for r in real.requests}
            standin_agents = {r["agent_id"] for r in standin.requests}
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(real_agents, {"dev_0000"})
        self.assertEqual(standin_agents, {"dev_0001", "dev_0002"})
        for aid, url, gated in seen:
            self.assertEqual(url == real.base_url, aid == "dev_0000", (aid, url))
            # Only a request to the real server enters the gate.
            self.assertEqual(gated, aid == "dev_0000", (aid, gated))
        # The command rows say which server the session uses.
        servers = {(r["agent_id"], r["server"]) for r in numbered(commands)}
        self.assertEqual(servers, {("dev_0000", "real"), ("dev_0001", "standin"), ("dev_0002", "standin")})
        # One request row for each call, with its server and a first token.
        self.assertEqual(len(requests), 6)
        for r in requests:
            self.assertEqual(r["server"], "real" if r["agent_id"] == "dev_0000" else "standin")
            self.assertEqual((r["ok"], r["gen_tokens"], r["error"]), (1, 3, ""))
            self.assertIsInstance(r["ttft_ms"], float)
            self.assertGreaterEqual(r["end_s"], r["submit_s"])
            self.assertEqual(set(r) | {"schema", "run_id"}, set(messy.REQUEST_COLUMNS))

    def test_the_row_counts_the_sessions_whose_thread_ended_with_an_error_by_their_server(self) -> None:
        # The stand-in refuses one stand-in session, or the real server breaks the real session's stream,
        # or nothing fails. A session that the set-up lost is a counted loss and is not in either count.
        real_stream = messy.stream_completion_with_usage
        for fails, want in (("", (0, 0)), ("dev_0002", (1, 0)), ("dev_0000", (0, 1)), ("dev_0001 dev_0002", (2, 0))):
            def stream(*args: Any, **kwargs: Any) -> Any:
                if kwargs["agent_id"] in fails.split():
                    raise ConnectionResetError("made to fail by the test")
                return real_stream(*args, **kwargs)

            with self.subTest(fails=fails), StubLLM() as real, StubLLM() as standin, short_tmpdir() as td, patched(
                messy, stream_completion_with_usage=stream
            ):
                row, _, _ = run_fleet(td, "errors", small_fleet(3, calls=2), base_url=real.base_url,
                                      e1=E1(standin_url=standin.base_url, real_agents=1))
                self.assertEqual((row["session_errors_standin"], row["session_errors_real"]), want, row["first_error"])
                self.assertEqual(row["errors"], sum(want))
                self.assertEqual(row["lost_sessions"], 0)
        with short_tmpdir() as td:  # a lost session alone: counted as lost, and not as an error
            row, _, _ = run_fleet(td, "lost", small_fleet(2, calls=2), fail_agent="dev_0001", e1=E1(command_limit_s=30.0))
        self.assertEqual((row["lost_sessions"], row["session_errors_standin"], row["session_errors_real"]), (1, 0, 0))
        # A plain replay, no E1 input: the row has none of the E1 columns, as before.
        with short_tmpdir() as td:
            plain, _, _ = run_fleet(td, "plain", small_fleet(1, calls=1))
        self.assertNotIn("session_errors_standin", plain)

    def test_a_request_with_no_token_has_no_first_token(self) -> None:
        requests: list[dict[str, Any]] = []
        real_stream = messy.stream_completion_with_usage

        def empty(*args: Any, **kwargs: Any) -> Any:
            ttft, total, _toks, usage = real_stream(*args, **kwargs)
            return total, total, 0, usage  # what the client returns for a stream with no token

        with short_tmpdir() as td, patched(messy, stream_completion_with_usage=empty):
            row, _, _ = run_fleet(td, "empty", small_fleet(1, calls=1), e1=E1(request_log=True),
                                  request_log=requests)
        self.assertEqual(row["end_cause"], "harness_error")  # no answer fails its agent, as before
        self.assertEqual(len(requests), 1)
        self.assertEqual((requests[0]["ttft_ms"], requests[0]["ok"]), ("", 0))
        self.assertIn("got no answer", requests[0]["error"])


class TestCountedFailures(unittest.TestCase):
    def test_a_command_that_fails_loses_its_session_and_the_cell_goes_on(self) -> None:
        fleet = timed_fleet(2, calls=3)
        with short_tmpdir() as td:
            row, _, commands = run_fleet(td, "fail", fleet, fail_agent="dev_0001")
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual(row["lost_sessions"], 1)
        self.assertEqual(row["lost_by_cause"], "wake_timeout=0 wake_failed=0 command_timeout=0 command_failed=1 verify_failed=0")
        rows = [r for r in numbered(commands) if r["agent_id"] == "dev_0001"]
        failed = [r for r in rows if r["turn"] == 1]
        self.assertEqual([(r["op"], r["ok"]) for r in failed], [("PATCH_AND_TEST", 0)])
        self.assertTrue(failed[0]["error"].startswith("command_failed: "), failed[0]["error"])
        later = [r for r in rows if r["turn"] == 2]
        self.assertEqual([(r["op"], r["ok"], r["error"]) for r in later], [("PATCH_AND_TEST", 0, "session_lost")])
        self.assertEqual({r["lost_cause"] for r in failed + later}, {"command_failed"})
        self.assertEqual({r["lost_cause"] for r in rows if r["turn"] == 0}, {""})
        self.assertEqual(later[0]["start_s"], later[0]["sched_s"])  # the row that did not run sits at its time
        self.assertEqual(row["failed_commands"], 2)
        # The other agent finished and was verified.
        self.assertEqual(row["verified_agents"], 1)

    def test_a_wake_past_its_limit_is_counted(self) -> None:
        fleet = timed_fleet(2, calls=2)
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot
        wakes: dict[str, int] = {}

        def acquire(self: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            wakes[agent_id] = wakes.get(agent_id, 0) + 1
            if agent_id == "dev_0000" and wakes[agent_id] == 2:
                time.sleep(float(timeout_s or 0.0))  # the wake waits for room until its limit
                raise AdmissionTimeoutError("no room below the admission cap in time")
            return real_acquire(self, agent_id, timeout_s)

        with short_tmpdir() as td, patched(ras.CoLocatedSandboxCoordinator, acquire_hot=acquire):
            row, _, commands = run_fleet(td, "wake", fleet, e1=E1(wake_limit_s=0.4))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["lost_sessions"], row["wake_timeouts"], row["command_timeouts"]), (1, 1, 0))
        wake_rows = [r for r in numbered(commands) if r["op"] == "WAKE"]
        self.assertEqual(len(wake_rows), 1)
        self.assertEqual((wake_rows[0]["agent_id"], wake_rows[0]["ok"], wake_rows[0]["lost_cause"]),
                         ("dev_0000", 0, "wake_timeout"))
        self.assertTrue(wake_rows[0]["error"].startswith("wake_timeout: AdmissionTimeoutError"))

    @unittest.skipUnless(HAS_SETTINGS, "benchmarks/host_tuning.py (the tuned settings) is not in this tree")
    def test_under_a_soft_limit_a_command_past_its_limit_is_counted_and_the_cell_goes_on(self) -> None:
        # Tuned swap with memory.high (the stand-in tree of the
        # settings' own tests), and a guest command that passes --command-limit-s.
        import benchmarks.host_tuning as ht
        from test_host_tuning import MIB, Tree

        fleet = timed_fleet(3, calls=2)
        limits: list[float] = []
        real_rpc = ras.unix_json_rpc

        def slow_rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
            if payload.get("op") in ("ANALYZE", "PATCH_AND_TEST", "VERIFY"):
                limits.append(timeout_s)
            if Path(sock_path).stem == "dev_0002" and payload.get("op") == "PATCH_AND_TEST":
                time.sleep(timeout_s)  # as a socket with nothing to read until its limit
                raise TimeoutError("timed out")
            return real_rpc(sock_path, payload, timeout_s)

        seen: dict[str, str] = {}
        real_golden = fcr.FCSandboxRuntime._ensure_golden
        with short_tmpdir() as td:
            tree = Tree(str(td))
            tree.use_real_stat()
            high = tree.root / "cgroup" / "memory.high"

            def real_host_cell(setting, parent_cgroup, runtime, work_dir):
                return ht.TunedCell(
                    setting, journal=tree.journal, sys_root=tree.root / "sys", proc_root=tree.root / "proc",
                    cgroup_dir=tree.root / "cgroup", data_dir=tree.data, expect_high=True,
                )

            def golden(self) -> None:
                seen.setdefault("first_vm", high.read_text(encoding="utf-8").strip())
                real_golden(self)

            overlay = {"sandbox_mode": "swap_tuned", "swap_max_mb": 4096, "tuned_setting": "memhigh"}
            with patched(fcr, tuned_swap_cell=real_host_cell), patched(
                fcr.FCSandboxRuntime, _ensure_golden=golden
            ), patched(ras, unix_json_rpc=slow_rpc):
                row, _, commands = run_fleet(td, "soft", fleet, overlay, e1=E1(command_limit_s=1.0))
        # The soft limit was on when the first VM started.
        self.assertEqual(seen["first_vm"], str(int(5120 * ht.HIGH_PCT / 100.0) * MIB))
        self.assertEqual((row["tuned_setting"], row["tuned_applied"]), ("memhigh", 1))
        # The command past its limit is a counted result, and the cell ended as any cell.
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["command_timeouts"], row["lost_sessions"]), (1, 1))
        self.assertEqual(row["verified_agents"], 2)
        self.assertEqual(set(limits), {1.0})
        timed_out = [r for r in numbered(commands) if r["lost_cause"] == "command_timeout"]
        self.assertEqual([(r["agent_id"], r["op"], r["ok"]) for r in timed_out],
                         [("dev_0002", "PATCH_AND_TEST", 0)])
        self.assertTrue(timed_out[0]["error"].startswith("command_timeout: TimeoutError"), timed_out[0]["error"])
        self.assertGreaterEqual(timed_out[0]["cmd_ms"], 1000.0)

    def test_outside_e1_a_failed_command_still_ends_its_agent(self) -> None:
        with short_tmpdir() as td:
            row, _, _ = run_fleet(td, "old", small_fleet(2, calls=2), fail_agent="dev_0001")
        self.assertEqual(row["errors"], 1)
        self.assertNotIn("lost_sessions", row)


class TestSettle(unittest.TestCase):
    def test_the_fleet_clock_starts_when_no_park_is_in_flight(self) -> None:
        fleet = timed_fleet(2, calls=2)
        answers = iter([3, 2, 0, 1, 0, 0, 0, 0])
        asked: list[float] = []

        def parks(self: Any) -> int:
            asked.append(time.monotonic())
            return next(answers, 0)

        wakes: dict[str, int] = {}
        real_acquire = ras.CoLocatedSandboxCoordinator.acquire_hot

        def acquire(self: Any, agent_id: str, timeout_s: float | None = 240.0) -> Any:
            with lock:
                wakes[agent_id] = wakes.get(agent_id, 0) + 1
            return real_acquire(self, agent_id, timeout_s)

        lock = threading.Lock()

        with short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, "parks_in_flight", parks), patched(
            ras.CoLocatedSandboxCoordinator, acquire_hot=acquire
        ):
            row, _, commands = run_fleet(td, "settle", fleet, e1=E1(settle_cap_s=30.0))
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertEqual((row["settle_capped"], row["settle_parks_left"]), (0, 0))
        self.assertGreaterEqual(row["settle_s"], 3 * messy.SETTLE_POLL_S)
        self.assertEqual(len(asked), 8)  # 3, 2, 0, 1, then four answers of 0
        # Every agent was woken once in the warm-up and once for each of its two steps.
        self.assertEqual(wakes, {"dev_0000": 3, "dev_0001": 3})
        firsts = [r for r in numbered(commands) if r["step"] == 0 and r["turn"] == 0]
        self.assertEqual(len(firsts), 2)
        # The warm-up forked every VM, so no fork is in the measured window.
        self.assertTrue(all(r["wake_kind"] in ("hot", "thaw") for r in firsts), firsts)

    def test_the_cap_sets_t0_and_the_row_says_so(self) -> None:
        with short_tmpdir() as td, with_method(fcr.FCSandboxRuntime, "parks_in_flight", lambda self: 1):
            row, _, _ = run_fleet(td, "cap", timed_fleet(1, calls=1), e1=E1(settle_cap_s=0.6))
        self.assertEqual((row["settle_capped"], row["settle_parks_left"]), (1, 1))
        self.assertGreaterEqual(row["settle_s"], 0.6)

    def test_a_runtime_with_no_method_stops_the_run(self) -> None:
        if hasattr(fcr.FCSandboxRuntime, "parks_in_flight"):
            self.skipTest("this tree's runtime has parks_in_flight")
        with short_tmpdir() as td, self.assertRaises(RuntimeError) as ctx:
            run_fleet(td, "none", timed_fleet(1, calls=1), e1=E1(settle_cap_s=5.0))
        self.assertIn("parks_in_flight", str(ctx.exception))


class TestCounters(unittest.TestCase):
    def test_restored_kb_reads_faults_and_pager_bytes(self) -> None:
        with short_tmpdir() as td:
            proc = Path(td)
            # Field 12 of stat is majflt: after "(comm)" come state, then fields 4 to 11.
            for pid, stat, io in ((11, "11 (fire cracker) S " + " ".join(["0"] * 8) + " 25 0 0", None),
                                  (12, None, "rchar: 9\nread_bytes: 8192\nwrite_bytes: 0\n")):
                (proc / str(pid)).mkdir()
                if stat:
                    (proc / str(pid) / "stat").write_text(stat, encoding="utf-8")
                if io:
                    (proc / str(pid) / "io").write_text(io, encoding="utf-8")
            self.assertEqual(messy._proc_majflt(11, str(proc)), 25)
            self.assertEqual(messy._proc_read_bytes(12, str(proc)), 8192)
            self.assertIsNone(messy._proc_majflt(99, str(proc)))
            self.assertIsNone(messy._proc_read_bytes(11, str(proc)))

    def test_the_timeouts_are_told_apart(self) -> None:
        self.assertTrue(messy._is_timeout(AdmissionTimeoutError("x")))
        self.assertTrue(messy._is_timeout(TimeoutError("x")))
        self.assertFalse(messy._is_timeout(RuntimeError("x")))


if __name__ == "__main__":
    unittest.main()
