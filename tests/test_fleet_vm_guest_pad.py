"""COPACK_E1_GUEST_PAD: the padding that the fleet runtime asks of the guest at INIT.

Unset or `shared`, the INIT request is the one of before the variable. With
`unique` a real microVM's INIT names pad_mode, and a guest that does not
answer with it ends the run. The mock guest pads nothing: the run goes on,
says so, and records `none`.

The firecracker branch runs with the stand-in VM manager of
test_harness_fc_fake_vm, whose guest is the sandbox daemon's own code.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Any, Iterator

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_agent_stress as ras
from copack_agents.vllm_phase_policy import PHASE_IDLE

from test_harness_fc_fake_vm import DAEMON, FakeFC, fake_vm_host
from test_harness_fc_runtime import make_coord, rpc
from test_harness_fc_support import make_repos, patched, short_tmpdir

REQUEST_OF_BEFORE = (
    '{"op": "INIT", "agent_id": "a00", "repo_dir": "/opt/copack/repos/alpha", "target_rss_mb": 185.0}'
)
SLOT = types.SimpleNamespace(agent_id="a00", repo_name="alpha", target_rss_mb=185.0)


@contextlib.contextmanager
def pad_env(value: str | None) -> Iterator[None]:
    """COPACK_E1_GUEST_PAD set to `value`, or unset for None."""
    old = os.environ.get(fcr.GUEST_PAD_ENV)
    if value is None:
        os.environ.pop(fcr.GUEST_PAD_ENV, None)
    else:
        os.environ[fcr.GUEST_PAD_ENV] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(fcr.GUEST_PAD_ENV, None)
        else:
            os.environ[fcr.GUEST_PAD_ENV] = old


class RecordingFC(FakeFC):
    """The stand-in VM manager, which keeps each request that a guest gets."""

    # True: the guest is the daemon of this tree, which knows the field and
    # answers it. False: a guest image of before the field. Its daemon never
    # sees the field, and its answer has no pad_mode.
    knows_pad_mode = False
    requests: list[dict[str, Any]] = []

    def run_guest_cmd(self, agent_id: str, cmd: str, timeout_s: float = 60.0) -> str:
        req = json.loads(cmd)
        RecordingFC.requests.append(req)
        if req.get("op") != "INIT" or RecordingFC.knows_pad_mode:
            return super().run_guest_cmd(agent_id, cmd, timeout_s)
        old = {k: v for k, v in req.items() if k != "pad_mode"}
        answer = json.loads(super().run_guest_cmd(agent_id, json.dumps(old), timeout_s))
        answer.pop("pad_mode", None)
        return json.dumps(answer)


@contextlib.contextmanager
def real_vm_branch(td: Path, knows_pad_mode: bool) -> Iterator[Any]:
    """A coordinator of the firecracker branch with two registered agents, on the stand-in VM manager."""
    RecordingFC.knows_pad_mode, RecordingFC.requests = knows_pad_mode, []
    with fake_vm_host(td), patched(fcr, FCCoordinator=RecordingFC):
        repos = make_repos(td / "image_repos")
        coord = ras.CoLocatedSandboxCoordinator(
            mode="coloc_v24", cgroup_name="sb", sandbox_ram_mb=3072, work_dir=td / "work",
            daemon_script=DAEMON, python_bin=sys.executable, pytest_bin="x", sandbox_runtime="firecracker",
        )
        try:
            for aid in ("a00", "a01"):
                coord.register(aid, repos[0], 140.0)
            coord.start()
            yield coord
        finally:
            coord.stop()


def init_requests() -> list[dict[str, Any]]:
    return [r for r in RecordingFC.requests if r.get("op") == "INIT"]


class TestTheInitRequest(unittest.TestCase):
    def test_unset_and_shared_send_the_request_of_before_byte_for_byte(self) -> None:
        self.assertEqual(json.dumps(fcr._VsockGuest(None).init_request(SLOT)), REQUEST_OF_BEFORE)
        for value in (None, "", "shared"):
            with pad_env(value):
                mode = fcr.guest_pad_mode()
                self.assertEqual(mode, "shared", value)
                self.assertEqual(json.dumps(fcr._VsockGuest(None, mode).init_request(SLOT)), REQUEST_OF_BEFORE, value)

    def test_unique_adds_the_one_field(self) -> None:
        with pad_env("unique"):
            req = fcr._VsockGuest(None, fcr.guest_pad_mode()).init_request(SLOT)
        self.assertEqual(req, {**json.loads(REQUEST_OF_BEFORE), "pad_mode": "unique"})

    def test_another_value_stops_before_the_first_vm_with_one_line(self) -> None:
        for value in ("Unique", "both", "1"):
            with pad_env(value), short_tmpdir() as td:
                FakeFC.last = None
                with self.assertRaises(ValueError) as ctx:
                    with real_vm_branch(td, True):
                        self.fail("a coordinator was made")
                self.assertIsNone(FakeFC.last, "no VM manager was made")
                with self.assertRaises(ValueError):
                    make_coord(td)                                       # the mock runtime refuses it too
                with self.assertRaises(ValueError):
                    fcr.preflight_sandbox_mode("mock", "coloc_v24", td / "step", 512)
                line = str(ctx.exception)
                self.assertIn(fcr.GUEST_PAD_ENV, line)
                self.assertIn(repr(value), line)
                self.assertNotIn("\n", line)


class TestARealGuest(unittest.TestCase):
    def test_unique_reaches_the_guest_and_its_answer_is_checked(self) -> None:
        with pad_env("unique"), short_tmpdir() as td, real_vm_branch(td, True) as coord:
            for aid in ("a00", "a01"):
                slot, _ = coord.acquire_hot(aid, timeout_s=None)
                self.assertTrue(rpc(slot, op="ANALYZE", query="", max_chars=2000)["ok"])
                coord.release(aid, PHASE_IDLE)
            self.assertEqual([r.get("pad_mode") for r in init_requests()], ["unique", "unique"])
            # The run's record: the cell_extra column of its row.
            self.assertEqual(coord.cell_extra()["guest_pad"], "unique")

    def test_a_guest_that_ignores_the_field_ends_the_run_with_one_line(self) -> None:
        with pad_env("unique"), short_tmpdir() as td, real_vm_branch(td, False) as coord:
            fc = FakeFC.last
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                coord.acquire_hot("a00", timeout_s=None)
            line = str(ctx.exception)
            print(f"RESULT a guest without the padding: {line}", file=sys.stderr)
            self.assertIn(f"{fcr.GUEST_PAD_ENV}=unique", line)
            self.assertIn("pad_mode None", line)
            self.assertNotIn("\n", line)
            # The request named the field, and the VM is not held.
            self.assertEqual([r.get("pad_mode") for r in init_requests()], ["unique"])
            self.assertFalse(fc.recs["a00"].busy)
            self.assertFalse(coord._slots["a00"].busy or coord._slots["a00"].has_run_turn)
            # No further VM is started: the next agent gets the same line at once.
            wakes = [c for c in fc.calls if c[0] == "acquire_hot"]
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as again:
                coord.acquire_hot("a01", timeout_s=None)
            self.assertEqual(str(again.exception), line)
            self.assertEqual([c for c in fc.calls if c[0] == "acquire_hot"], wakes)
            self.assertEqual(len(init_requests()), 1)

    def test_a_guest_that_answers_another_mode_ends_the_run(self) -> None:
        with pad_env("unique"), short_tmpdir() as td, real_vm_branch(td, True) as coord:
            reply = RecordingFC.run_guest_cmd

            def shared_answer(self: Any, agent_id: str, cmd: str, timeout_s: float = 60.0) -> str:
                return json.dumps({**json.loads(reply(self, agent_id, cmd, timeout_s)), "pad_mode": "shared"})

            with patched(RecordingFC, run_guest_cmd=shared_answer):
                with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                    coord.acquire_hot("a00", timeout_s=None)
            self.assertIn("pad_mode 'shared'", str(ctx.exception))

    def test_unset_and_shared_run_as_before_with_a_guest_of_before(self) -> None:
        for value in (None, "shared"):
            with pad_env(value), short_tmpdir() as td, real_vm_branch(td, False) as coord:
                slot, _ = coord.acquire_hot("a00", timeout_s=None)
                self.assertTrue(rpc(slot, op="ANALYZE", query="", max_chars=2000)["ok"])
                coord.release("a00", PHASE_IDLE)
                (req,) = init_requests()
                self.assertEqual(sorted(req), ["agent_id", "op", "repo_dir", "target_rss_mb"], value)
                self.assertNotIn("guest_pad", coord.cell_extra(), value)


class TestTheMockGuest(unittest.TestCase):
    def test_unique_under_the_mock_goes_on_says_so_and_records_none(self) -> None:
        with pad_env("unique"), short_tmpdir() as td:
            coord = make_coord(td)
            said = io.StringIO()
            try:
                coord.register("a00", make_repos(td / "repos")[0], 140.0)
                with contextlib.redirect_stdout(said):
                    coord.start()
                slot, _ = coord.acquire_hot("a00", timeout_s=20.0)
                self.assertTrue(rpc(slot, op="ANALYZE", query="", max_chars=2000)["ok"])
                coord.release("a00", PHASE_IDLE)
                # The mock's INIT is as before: no field, and no padding at all.
                req = coord._fc._guest.init_request(coord._slots["a00"])
                self.assertEqual((sorted(req), req["target_rss_mb"]), (["agent_id", "op", "repo_dir", "target_rss_mb"], 0.0))
                self.assertEqual(coord.cell_extra()["guest_pad"], "none")
            finally:
                coord.stop()
            lines = [ln for ln in said.getvalue().splitlines() if fcr.GUEST_PAD_ENV in ln]
            print(f"RESULT unique under the mock: {lines}", file=sys.stderr)
            self.assertEqual(len(lines), 1)
            self.assertIn("the mock guest pads no state", lines[0])

    def test_unset_under_the_mock_says_nothing_and_records_nothing(self) -> None:
        for value in (None, "shared"):
            with pad_env(value), short_tmpdir() as td:
                coord = make_coord(td)
                said = io.StringIO()
                try:
                    with contextlib.redirect_stdout(said):
                        coord.start()
                    self.assertNotIn("guest_pad", coord.cell_extra())
                finally:
                    coord.stop()
                self.assertNotIn(fcr.GUEST_PAD_ENV, said.getvalue())


if __name__ == "__main__":
    unittest.main()
