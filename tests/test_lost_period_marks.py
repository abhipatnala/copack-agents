"""A synced mark for each live period (lost_period_marks), and what a new coordinator reports.

With the setting on, the coordinator writes <agent folder>/live.mark before a live period
starts (at a wake, after the restore and before the VM runs; at a first start from golden),
by a new file, fsync, rename and fsync of the folder. It removes the mark after the durable
commit of that period's next freeze. A coordinator that registers an agent whose folder holds
a mark reports, on the record of the agent's first wake, whether that period was lost:
restart_loss "live_period" (policy adopt) or "all_state" (policy set_aside), with
restart_loss_gen, the generation that the agent came back to, and the counter restart_losses.

A crash of the coordinator is modelled by leaving its object: its VM processes end (as a
host's death would end them) and a new coordinator starts over the same folders. A host
reset is modelled by the power-loss model of tests/crashsafe_support.py on the mark's own
writes. The live period runs on tests/fake_firecracker.py with the real helper and pager.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import SCRATCH, CrashFS, LimitedTest, build_shim, require_binaries, short_link  # noqa: E402
from test_freeze_crash_safe import AGENT, TIER_MB, fault_steps, new_snapshot, reopen  # noqa: E402
from test_freeze_time_stamps import freeze_by_reaper  # noqa: E402
from test_resume_vm_keyword import Fixture  # noqa: E402

from copack_agents.active_set import AdmissionTimeoutError  # noqa: E402
from copack_agents.fc_coordinator import VMState  # noqa: E402

def tearDownModule() -> None:
    SCRATCH.finish()


class Crash(BaseException):
    """The coordinator dies here: no handler of it runs after this."""


def mark_of(d: Path) -> dict[str, Any] | None:
    path = d / "snapshots" / AGENT / "live.mark"
    return json.loads(path.read_text()) if path.exists() else None


class LostPeriodMarks(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def live(self, d: Path, short: Path, marks: bool = True) -> Fixture:
        """A live VM, woken from generation 1 by a coordinator with the setting as given."""
        fx = Fixture(d, short, dirty="3:6,7")
        fx.coord.lost_period_marks = marks
        fx.coord._restore_frozen(fx.rec)
        fx.rec.state = VMState.HOT
        return fx

    def restart(self, d: Path, policy: str, merge_bin: str | None = None):
        """A new coordinator over the same folders, as after a crash, and its first wake."""
        c, r = reopen(d, existing_snapshot_policy=policy, lost_period_marks=True)
        c.mock_runtime = False
        c._launch_and_load_snapshot = lambda rr, g, **kw: None  # the VM itself is not needed
        if merge_bin:
            c.merge_bin = merge_bin
        return c, r

    def test_the_setting_off_is_as_before(self) -> None:
        with SCRATCH.case("marks_off") as d, short_link(d) as short:
            fx = self.live(d, short, marks=False)
            coord = fx.coord
            try:
                def never(*_a: Any, **_k: Any) -> None:
                    raise AssertionError("a mark call with the setting off")

                coord._write_live_mark = coord._remove_live_mark = coord._read_live_mark = never
                coord._report_restart_loss = coord._failed_wake_mark_unlocked = never
                self.assertTrue(freeze_by_reaper(fx)[0])
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertIsNone(mark_of(d))
                self.assertEqual((got.restart_loss, got.restart_loss_gen), (None, None))
                self.assertNotIn("restart_losses", coord.summary())
                self.assertFalse(any(p.name.startswith("live.mark") for p in fx.rec.snap_dir.iterdir()))
            finally:
                fx.close()
            # A coordinator with the setting off reads no mark, also when one is there.
            (d / "snapshots" / AGENT / "live.mark").write_text('{"schema": "copack-live-mark/1"}\n')
            c, r = reopen(d, existing_snapshot_policy="adopt")
            c.mock_runtime = False
            c._launch_and_load_snapshot = lambda rr, g, **kw: None
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            self.assertEqual((got.restart_loss, got.restart_mark_gen, got.restart_check), (None, None, False))
            self.assertNotIn("restart_losses", c.summary())

    def test_a_live_period_writes_its_mark_and_the_commit_removes_it(self) -> None:
        with SCRATCH.case("marks_cycle") as d, short_link(d) as short:
            fx = self.live(d, short)
            coord = fx.coord
            try:
                raw = (d / "snapshots" / AGENT / "live.mark").read_text()
                self.assertEqual(raw, '{"schema": "copack-live-mark/1", "agent": "%s", "gen": 1}\n' % AGENT)
                self.assertFalse((d / "snapshots" / AGENT / "live.mark.tmp").exists())
                self.assertTrue(freeze_by_reaper(fx)[0])
                self.assertIsNone(mark_of(d), "the durable commit of the next freeze removes it")
                coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(mark_of(d)["gen"], 2, "the next live period starts from generation 2")
                self.assertEqual(coord.summary()["restart_losses"], 0)
            finally:
                fx.close()

    def test_a_rollback_on_a_healthy_host_leaves_the_mark(self) -> None:
        with SCRATCH.case("marks_rollback") as d, short_link(d) as short:
            fx = self.live(d, short)
            coord = fx.coord
            try:
                bad = d / "failing_merge.sh"
                bad.write_text('#!/bin/sh\necho "disk on fire" >&2\nexit 1\n')
                bad.chmod(0o755)
                good, coord.merge_bin = coord.merge_bin, str(bad)
                self.assertFalse(freeze_by_reaper(fx)[0])
                coord.merge_bin = good
                self.assertEqual(mark_of(d)["gen"], 1, "the period was lost, and its mark stays")
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertTrue(got.woke_from_rollback)
                self.assertEqual(mark_of(d)["gen"], 1, "the next wake writes it again")
                self.assertIsNone(got.restart_loss, "no restart: the coordinator reports by its own flag")
            finally:
                fx.close()

    def crash_in_live_period(self, name: str, policy: str) -> tuple[Any, Any, Path]:
        with SCRATCH.case(name) as d, short_link(d) as short:
            fx = self.live(d, short)
            fx.close()                      # the coordinator and its VM are gone
            c, r = self.restart(d, policy)
            self.assertEqual(r.restart_mark_gen, 1, "the new coordinator read the mark")
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            print(f"RESULT crash in a live period, policy {policy}: restart_loss={got.restart_loss}, "
                  f"gen={got.restart_loss_gen}, restart_losses={c.stats.restart_losses}", file=sys.stderr)
            summary = c.summary()
            first = (got.restart_loss, got.restart_loss_gen)  # the record is the agent's own: read it now
            c.release_after_turn(AGENT)
            again, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            cleared = (again.restart_loss, again.restart_loss_gen)
            return (*first, summary["restart_losses"], cleared,
                    c.stats.restart_losses, mark_of(d), sorted(p.name for p in r.snap_dir.iterdir()))

    def test_a_crash_in_a_live_period_under_adopt(self) -> None:
        loss, gen, count, cleared, count_after, mark, _files = self.crash_in_live_period("marks_crash_adopt", "adopt")
        self.assertEqual((loss, gen, count), ("live_period", 1, 1))
        self.assertEqual((cleared, count_after), ((None, None), 1), "cleared at the next wake, counted once")
        self.assertEqual(mark["gen"], 1, "the period after the restart starts from generation 1")

    def test_a_crash_in_a_live_period_under_set_aside(self) -> None:
        loss, gen, count, cleared, _count_after, mark, files = self.crash_in_live_period(
            "marks_crash_aside", "set_aside")
        self.assertEqual((loss, gen, count), ("all_state", 0, 1))
        self.assertEqual(cleared, (None, None))
        self.assertEqual(mark["gen"], 0, "a fresh fork from golden")
        self.assertTrue(any(f.startswith("stale-") for f in files), "the snapshot was set aside")

    def test_a_crash_in_the_window_before_the_commit(self) -> None:
        with SCRATCH.case("marks_window") as d, short_link(d) as short:
            fx = self.live(d, short)

            def die(*_a: Any, **_k: Any) -> None:
                raise Crash("the coordinator dies after the VM's kill, before the merge")

            fx.coord._merge_and_commit = die
            with self.assertRaises(Crash):
                freeze_by_reaper(fx)
            self.assertIsNone(fx.rec.fc_proc, "the VM was ended")
            fx.close()
            c, _r = self.restart(d, "adopt")
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            print(f"RESULT crash in the window: restart_loss={got.restart_loss}, gen={got.restart_loss_gen}",
                  file=sys.stderr)
            self.assertEqual((got.restart_loss, got.restart_loss_gen, got.snapshot_gen), ("live_period", 1, 1))

    def test_a_crash_after_the_commit_and_before_the_unlink_is_no_loss(self) -> None:
        with SCRATCH.case("marks_after_commit") as d, short_link(d) as short:
            fx = self.live(d, short)

            def die(*_a: Any, **_k: Any) -> None:
                raise Crash("the coordinator dies after the commit, before the mark goes")

            fx.coord._remove_live_mark = die
            with self.assertRaises(Crash):
                freeze_by_reaper(fx)
            self.assertEqual(mark_of(d)["gen"], 1, "the mark of the committed period is still there")
            fx.close()
            c, r = self.restart(d, "adopt")
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            print(f"RESULT crash after the commit, before the unlink: restart_loss={got.restart_loss}, "
                  f"restored gen={got.snapshot_gen}, mark now {mark_of(d)}", file=sys.stderr)
            self.assertEqual((got.restart_loss, got.snapshot_gen, c.stats.restart_losses), (None, 2, 0))
            self.assertEqual(mark_of(d)["gen"], 2, "the old mark is gone: the new period's replaced it")

    def journal_case(self, name: str, after_commit: bool) -> tuple[Any, Any, int]:
        """The helper dies in its merge (before or after the commit), and the coordinator with it.
        Then a new coordinator whose recovery run dies too, and a third one."""
        with SCRATCH.case(name) as d, short_link(d) as short:
            fx = self.live(d, short)
            coord, rec = fx.coord, fx.rec
            real_merge = coord._merge_and_commit

            def merge_then_die(r: Any, diff: Path, vm_new: Path) -> None:
                cmd = coord._merge_cmd(r, diff, vm_new)
                probe = d / "probe"
                shutil.copytree(d / "snapshots", probe / "snapshots")
                shutil.copytree(d / "golden", probe / "golden")
                pc, pr = reopen(probe)
                steps = fault_steps(pc._merge_cmd(pr, diff, vm_new))
                commit = steps.index("rename journal (COMMIT)") + 1
                kill_at = commit + 2 if after_commit else commit
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                                     env={**os.environ, "COPACK_FAULT_KILL_AT": str(kill_at)})
                assert res.returncode == -9, res.stderr
                raise Crash("the coordinator dies with its helper")

            coord._merge_and_commit = merge_then_die
            with self.assertRaises(Crash):
                freeze_by_reaper(fx)
            coord._merge_and_commit = real_merge
            redo = Path(str(rec.mem_delta_path) + ".redo")
            self.assertEqual(redo.exists(), after_commit, "a committed journal waits for its recovery")
            fx.close()
            if after_commit:
                # Coordinator B: its recovery run of the committed journal dies before its
                # first step, and its wake fails. An uncommitted journal is only dropped,
                # with no step that can die.
                dying = d / "merge_diff_recover_dies"
                dying.write_text('#!/bin/sh\nCOPACK_FAULT_KILL_AT=1 exec "%s" "$@"\n' % coord.merge_bin)
                dying.chmod(0o755)
                b, _rb = self.restart(d, "adopt", merge_bin=str(dying))
                with self.assertRaises(Exception):
                    b.acquire_hot(AGENT, timeout_s=20.0)
                self.assertTrue(redo.exists(), "the journal is still waiting")
            # Coordinator C, with the real helper, after B too is gone.
            c, _rc = self.restart(d, "adopt")
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            print(f"RESULT helper and coordinator die {'after' if after_commit else 'before'} the commit"
                  f"{', then a recovery dies' if after_commit else ''}: restart_loss={got.restart_loss}, "
                  f"restored gen={got.snapshot_gen}", file=sys.stderr)
            return got.restart_loss, got.restart_loss_gen, got.snapshot_gen

    def test_a_crash_during_the_journals_recovery_after_the_commit(self) -> None:
        self.assertEqual(self.journal_case("marks_journal_committed", True), (None, None, 2))

    def test_a_crash_during_the_journals_recovery_before_the_commit(self) -> None:
        self.assertEqual(self.journal_case("marks_journal_uncommitted", False), ("live_period", 1, 1))

    def test_a_destroy_removes_the_mark(self) -> None:
        with SCRATCH.case("marks_destroy") as d, short_link(d) as short:
            fx = self.live(d, short)
            try:
                fx.coord.destroy_agent(AGENT)
                self.assertIsNone(mark_of(d))
            finally:
                fx.close()


# ---- More inputs ----------------------------------------------------------------------------

def mark(gen: int) -> dict[str, Any]:
    return {"schema": "copack-live-mark/1", "agent": AGENT, "gen": gen}


def mark_path(d: Path) -> Path:
    return d / "snapshots" / AGENT / "live.mark"


def live_vm(d: Path, short: Path, freezes: int = 0, marks: bool = True) -> Fixture:
    """A live VM with the setting on (or as given), woken from generation 1, then frozen and
    woken again `freezes` times: it runs from generation 1 + freezes."""
    fx = Fixture(d, short, dirty="3:6,7")
    fx.coord.lost_period_marks = marks
    fx.coord._restore_frozen(fx.rec)
    fx.rec.state = VMState.HOT
    for _ in range(freezes):
        assert freeze_by_reaper(fx)[0]
        fx.coord.acquire_hot(AGENT, timeout_s=20.0)
    return fx


def new_coordinator(d: Path, policy: str = "adopt", launch: Any = None, marks: bool = True):
    """A new coordinator over the same folders, as after a crash. No VM is started."""
    c, r = reopen(d, existing_snapshot_policy=policy, lost_period_marks=marks)
    c.mock_runtime = False
    c._launch_and_load_snapshot = launch or (lambda rr, g, **kw: None)
    return c, r


def first_wake(d: Path, policy: str = "adopt") -> tuple[Any, Any, int]:
    """(restart_loss, restart_loss_gen, the generation restored) at a new coordinator's first wake."""
    c, _r = new_coordinator(d, policy)
    got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
    return got.restart_loss, got.restart_loss_gen, got.snapshot_gen


def first_start(d: Path):
    """A coordinator over a folder with only a golden image: the agent's first start."""
    coord, rec, _golden, _vm0 = new_snapshot(d, 64, lost_period_marks=True)
    coord.mock_runtime = False
    coord._launch_and_load_snapshot = lambda rr, g, **kw: None
    return coord, rec


def refuse_launch(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("the launch is refused (test)")


class MarkInputs(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    DAMAGED = {
        "an empty file": b"",
        "half a line": b'{"schema": "copack-live-mark/1", "agent": "agent_cs7", "ge',
        "text that is not JSON": b"garbage\n",
        "the mark of another agent": b'{"schema": "copack-live-mark/1", "agent": "agent_other", "gen": 1}\n',
        "a gen that is text": b'{"schema": "copack-live-mark/1", "agent": "agent_cs7", "gen": "1"}\n',
        "a gen below 0": b'{"schema": "copack-live-mark/1", "agent": "agent_cs7", "gen": -1}\n',
        "a JSON list": b"[]\n",
        "zero bytes": b"\0" * 64,
        "bytes that are not UTF-8": b"\xff\xfe\xfd\n",
    }

    def test_a_damaged_mark_is_a_lost_period_of_unknown_start(self) -> None:
        """A crash in a live period, then damage to the mark from outside its write. The first
        case runs from generation 2, the others from 1: the loss holds for any generation."""
        for i, (label, raw) in enumerate(self.DAMAGED.items()):
            freezes = 1 if i == 0 else 0
            with SCRATCH.case("damaged_mark") as d, short_link(d) as short:
                fx = live_vm(d, short, freezes)
                fx.close()
                mark_path(d).write_bytes(raw)
                with self.assertLogs("copack_agents.fc_coordinator", "WARNING") as logs:
                    c, _r = new_coordinator(d)  # the registration reads the mark, and never raises
                got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
                res = (got.restart_loss, got.restart_loss_gen, got.snapshot_gen)
                print(f"RESULT damaged mark ({label}): {res}", file=sys.stderr)
                self.assertEqual(res, ("live_period", 1 + freezes, 1 + freezes), label)
                self.assertFalse([line for line in logs.output if str(d) in line], "a log line names no path")

    def test_a_folder_in_place_of_the_mark(self) -> None:
        with SCRATCH.case("mark_folder") as d, short_link(d) as short:
            fx = live_vm(d, short)
            fx.close()
            mark_path(d).unlink()
            mark_path(d).mkdir()
            c, r = new_coordinator(d)
            with self.assertRaises(OSError):
                c.acquire_hot(AGENT, timeout_s=20.0)  # the new mark cannot replace a folder: loud
            self.assertEqual((r.restart_pending, r.restart_loss), (("live_period", 1), None))

    def test_a_newer_an_equal_and_an_older_mark(self) -> None:
        out = {}
        for gen in (0, 1, 5):
            with SCRATCH.case("mark_gens") as d, short_link(d) as short:
                fx = live_vm(d, short)
                fx.close()
                mark_path(d).write_text(json.dumps(mark(gen)) + "\n")
                out[gen] = first_wake(d)
        self.assertEqual(out, {0: (None, None, 1), 1: ("live_period", 1, 1), 5: ("live_period", 1, 1)})

    def test_the_mark_is_on_disk_before_each_launch(self) -> None:
        seen: dict[str, Any] = {}
        with SCRATCH.case("mark_first") as d, short_link(d) as short:
            fx = Fixture(d, short, dirty="3:6,7")
            coord, rec = fx.coord, fx.rec
            coord.lost_period_marks = True
            real = coord._launch_and_load_snapshot
            way = ["a wake from a snapshot"]

            def launch(rr: Any, g: Any, **kw: Any) -> None:
                seen[way[0]] = (mark_of(d), (rec.snap_dir / "live.mark.tmp").exists())
                real(rr, g, **kw)

            coord._launch_and_load_snapshot = launch
            try:
                coord._restore_frozen(rec)
                rec.state = VMState.HOT
                self.assertTrue(freeze_by_reaper(fx)[0])
                self.assertIsNone(mark_of(d))
                rec.state = VMState.FROZEN
                way[0] = "a load that stays paused"
                coord._restore_frozen(rec, resume_vm=False)
                way[0] = "the resume of that load"  # sends a resume, no launch
                coord.acquire_hot(AGENT, timeout_s=20.0)
                resumed = mark_of(d)
            finally:
                fx.close()
        with SCRATCH.case("mark_first_golden") as d:
            c, _r = first_start(d)
            c._launch_and_load_snapshot = lambda rr, g, **kw: seen.update({"a first start from golden": (mark_of(d), False)})
            c.acquire_hot(AGENT, timeout_s=20.0)
        self.assertEqual(seen, {"a wake from a snapshot": (mark(1), False), "a load that stays paused": (mark(2), False),
                                "a first start from golden": (mark(0), False)})
        self.assertEqual(resumed, mark(2))

    def test_a_wake_during_a_destroy_keeps_its_mark(self) -> None:
        """A wake of the id that asks while destroy_agent removes the mark. The mark of the new
        live VM must stay."""
        with SCRATCH.case("destroy_wake") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, rec = fx.coord, fx.rec
            real_remove = coord._remove_live_mark
            at_removal, go = threading.Event(), threading.Event()

            def slow_remove(*a: Any, **k: Any) -> bool:
                at_removal.set()
                go.wait(1.5)  # time for a wake to run, if the lock lets it
                return real_remove(*a, **k)

            coord._remove_live_mark = slow_remove
            coord._launch_and_load_snapshot = lambda *a, **k: None
            destroy = threading.Thread(target=coord.destroy_agent, args=(AGENT,))
            try:
                destroy.start()
                self.assertTrue(at_removal.wait(10))
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)  # the agent starts again, from golden
                go.set()
                destroy.join(10)
                self.assertFalse(destroy.is_alive())
                self.assertEqual((got.state, rec.busy, mark_of(d)), (VMState.HOT, True, mark(0)))
            finally:
                go.set()
                coord._remove_live_mark = real_remove
                fx.close()

    def test_an_older_freeze_leaves_the_mark_of_a_newer_period(self) -> None:
        """A freeze that a caller starts itself holds no busy mark, so a destroy lets a wake of
        the id start while that freeze is still in its merge. The freeze ends after the wake
        wrote its mark: it must leave that mark, and say that its agent was destroyed."""
        with SCRATCH.case("freeze_then_wake") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord = fx.coord
            real_merge = coord._merge_and_commit
            woke = []

            def merge_then_a_new_period(r: Any, diff: Path, vm_new: Path) -> dict[str, Any]:
                info = real_merge(r, diff, vm_new)  # the commit is on disk
                coord.destroy_agent(AGENT)
                coord._launch_and_load_snapshot = lambda *a, **k: None
                woke.append(coord.acquire_hot(AGENT, timeout_s=20.0)[0].state)
                return info

            coord._merge_and_commit = merge_then_a_new_period
            try:
                with self.assertRaisesRegex(RuntimeError, "destroyed during its freeze"):
                    coord._freeze_vm(fx.rec)
                self.assertEqual((woke, mark_of(d), fx.rec.state), ([VMState.HOT], mark(0), VMState.HOT))
            finally:
                fx.close()

    def test_a_snapshot_set_aside_is_all_state_under_every_policy(self) -> None:
        out = {}
        for policy, in_period in (("adopt", False), ("adopt", True), ("set_aside", False)):
            with SCRATCH.case("set_aside_report") as d, short_link(d) as short:
                fx = live_vm(d, short)
                self.assertTrue(freeze_by_reaper(fx)[0])  # generation 2, no mark
                if in_period:
                    fx.coord.acquire_hot(AGENT, timeout_s=20.0)  # a live period from generation 2
                fx.close()
                if policy == "adopt":
                    # A generation record that cannot be read: adopt too sets the snapshot aside.
                    Path(str(fx.rec.mem_delta_path) + ".gen").write_text("not a record\n")
                c, _r = new_coordinator(d, policy)
                got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
                out[(policy, in_period)] = (got.restart_loss, got.restart_loss_gen, c.stats.snapshots_set_aside)
        print(f"RESULT a snapshot set aside (loss, gen, set aside): {out}", file=sys.stderr)
        self.assertEqual(set(out.values()), {("all_state", 0, 1)}, out)

    def test_a_crash_in_the_first_live_period_from_golden(self) -> None:
        out = {}
        for policy in ("adopt", "set_aside"):
            with SCRATCH.case("first_period") as d:
                c, _r = first_start(d)
                c.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(mark_of(d), mark(0))
                out[policy] = first_wake(d, policy)[:2]
        self.assertEqual(out, {"adopt": ("live_period", 0), "set_aside": ("all_state", 0)})

    def test_a_failed_wake_takes_back_a_mark_it_wrote_over_none(self) -> None:
        """Generation 2 is committed and no VM runs. A wake writes its mark and its launch fails:
        nothing ran, so the mark goes, and a later restart reports nothing."""
        with SCRATCH.case("failed_wake") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                self.assertTrue(freeze_by_reaper(fx)[0])
                real = coord._launch_and_load_snapshot
                coord._launch_and_load_snapshot = refuse_launch
                with self.assertRaises(RuntimeError):
                    coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual((mark_of(d), rec.state, rec.busy, rec.fc_proc), (None, VMState.FROZEN, False, None))
                coord._launch_and_load_snapshot = real
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual((got.woke_from_rollback, mark_of(d)), (False, mark(2)))
                self.assertTrue(freeze_by_reaper(fx)[0])  # generation 3, no mark
                coord._launch_and_load_snapshot = refuse_launch
                with self.assertRaises(RuntimeError):
                    coord.acquire_hot(AGENT, timeout_s=20.0)
            finally:
                fx.close()
            self.assertEqual(first_wake(d), (None, None, 3))

    def test_a_failed_wake_keeps_the_mark_when_in_doubt(self) -> None:
        with SCRATCH.case("failed_wake_keeps") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                self.assertTrue(freeze_by_reaper(fx)[0])

                def refuse_not_gone(rr: Any, *_a: Any, **_k: Any) -> None:
                    rr.unreaped_kills += 1  # as a kill that could not show its process gone
                    raise RuntimeError("the launch is refused, a process not shown gone (test)")

                coord._launch_and_load_snapshot = refuse_not_gone
                with self.assertRaises(RuntimeError):
                    coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(mark_of(d), mark(2), "a process not shown gone: the mark stays")
                coord._launch_and_load_snapshot = refuse_launch
                with self.assertRaises(RuntimeError):
                    coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(mark_of(d), mark(2), "a mark that was there before the wake stays")
                mark_path(d).unlink()
                rec.state_lost_pending = True
                with self.assertRaises(RuntimeError):
                    coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(mark_of(d), mark(2), "a loss is pending: the mark stays")
            finally:
                fx.close()

    def test_a_report_is_kept_through_a_failed_first_wake(self) -> None:
        with SCRATCH.case("report_kept") as d, short_link(d) as short:
            fx = live_vm(d, short)
            fx.close()
            launches = []

            def first_refused(*_a: Any, **_k: Any) -> None:
                launches.append(1)
                if len(launches) == 1:
                    raise RuntimeError("the first launch is refused (test)")

            c, r = new_coordinator(d, "adopt", first_refused)
            with self.assertRaises(RuntimeError):
                c.acquire_hot(AGENT, timeout_s=20.0)
            self.assertEqual((r.restart_loss, r.restart_pending, c.stats.restart_losses, mark_of(d)),
                             (None, ("live_period", 1), 0, mark(1)))
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            self.assertEqual((got.restart_loss, got.restart_loss_gen, c.stats.restart_losses,
                              c.summary()["restart_losses"]), ("live_period", 1, 1, 1))
            c.release_after_turn(AGENT)
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)  # a hot wake
            self.assertEqual((got.restart_loss, got.restart_loss_gen, c.stats.restart_losses), (None, None, 1))

    def test_a_report_outlives_a_failure_later_in_its_wake(self) -> None:
        with SCRATCH.case("report_late_failure") as d, short_link(d) as short:
            fx = live_vm(d, short)
            fx.close()
            c, r = new_coordinator(d)
            real = c._update_rss_ewma
            calls = []

            def fails_once(rec: Any) -> None:
                calls.append(1)
                if len(calls) == 1:
                    raise RuntimeError("a late step of the wake fails (test)")
                real(rec)

            c._update_rss_ewma = fails_once
            with self.assertRaises(RuntimeError):
                c.acquire_hot(AGENT, timeout_s=20.0)
            self.assertEqual((r.restart_pending, c.stats.restart_losses), (("live_period", 1), 0))
            got, _ = c.acquire_hot(AGENT, timeout_s=20.0)
            self.assertEqual((got.restart_loss, got.restart_loss_gen, c.stats.restart_losses), ("live_period", 1, 1))

    def test_a_stamp_that_fails_after_the_commit_changes_no_outcome(self) -> None:
        with SCRATCH.case("stamp_fails") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord = fx.coord

            def fails(*_a: Any, **_k: Any) -> None:
                raise RuntimeError("the durable stamp fails (test)")

            coord._freeze_timing_durable = fails
            try:
                ok = freeze_by_reaper(fx)[0]
                (entry,) = coord.freeze_entries()
                got = (ok, entry["committed"], coord.stats.freeze_rollbacks, fx.rec.state_lost_pending, mark_of(d))
            finally:
                fx.close()
            self.assertEqual(got, (True, True, 0, False, None))
            self.assertEqual(first_wake(d), (None, None, 2))

    def test_a_failed_freeze_found_committed_removes_the_mark(self) -> None:
        """The helper dies after its commit (its op 12, one past the folder sync of the commit),
        and so does the first recovery run. The freeze fails, and finds the commit as it settles."""
        with SCRATCH.case("found_committed") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord = fx.coord
            real = coord.merge_bin
            sh = d / "merge_and_first_recovery_die"
            sh.write_text(
                "#!/bin/sh\n"
                'for a in "$@"; do if [ "$a" = "--recover" ]; then\n'
                f'  if [ -e "{d}/merge-ran" ] && [ ! -e "{d}/recovery-died" ]; then : > "{d}/recovery-died"; '
                f'COPACK_FAULT_KILL_AT=1 exec "{real}" "$@"; fi\n'
                f'  exec "{real}" "$@"; fi; done\n'
                f': > "{d}/merge-ran"\nCOPACK_FAULT_KILL_AT=12 exec "{real}" "$@"\n', encoding="utf-8")
            sh.chmod(0o755)
            coord.merge_bin = str(sh)
            try:
                ok = freeze_by_reaper(fx)[0]
                (entry,) = coord.freeze_entries()
                got = (ok, entry["committed"], (d / "recovery-died").exists(), mark_of(d))
            finally:
                fx.close()
            self.assertEqual(got, (False, True, True, None))
            self.assertEqual(first_wake(d), (None, None, 2))

    def test_a_removal_that_fails_does_not_fail_the_freeze(self) -> None:
        for error in (PermissionError, RuntimeError):  # an OSError, and one that is not
            with SCRATCH.case("removal_fails") as d, short_link(d) as short:
                fx = live_vm(d, short)

                def refuse(*_a: Any, **_k: Any) -> None:
                    raise error("the unlink is refused (test)")

                fx.coord._remove_live_mark = refuse
                try:
                    ok = freeze_by_reaper(fx)[0]
                    left = mark_of(d)
                finally:
                    fx.close()
                self.assertEqual((ok, left), (True, mark(1)), error.__name__)
                self.assertEqual(first_wake(d), (None, None, 2))

    def test_an_end_stamp_that_fails_changes_no_outcome(self) -> None:
        with SCRATCH.case("end_stamp_fails") as d, short_link(d) as short:
            fx = live_vm(d, short)

            def fails(*_a: Any, **_k: Any) -> None:
                raise RuntimeError("the end stamp fails (test)")

            fx.coord._freeze_timing_end = fails
            try:
                ok = freeze_by_reaper(fx)[0]
                (entry,) = fx.coord.freeze_entries()
                got = (ok, entry["committed"], entry["seq"], fx.coord.stats.freeze_errors, mark_of(d))
            finally:
                fx.close()
            self.assertEqual(got, (True, True, 1, 0, None))
            self.assertEqual(first_wake(d), (None, None, 2))

    def test_two_freezes_of_one_agent_each_end_their_own_period(self) -> None:
        with SCRATCH.case("two_freezes") as d, short_link(d) as short:
            fx = live_vm(d, short, freezes=1)  # a freeze, then a wake from generation 2
            try:
                between = mark_of(d)
                self.assertTrue(freeze_by_reaper(fx)[0])
                got = [(e["seq"], e["gen"], e["committed"], e["destroyed"]) for e in fx.coord.freeze_entries()]
                self.assertEqual((between, mark_of(d)), (mark(2), None))
                self.assertEqual(got, [(1, 2, True, False), (2, 3, True, False)])
            finally:
                fx.close()

    def test_a_link_at_the_mark_is_a_mark_that_cannot_be_read(self) -> None:
        for label in ("a link to nothing", "a link to a mark of this agent"):
            with SCRATCH.case("mark_link") as d, short_link(d) as short:
                fx = live_vm(d, short)
                fx.close()
                other = d / "other.mark"
                if label.endswith("agent"):
                    other.write_text(json.dumps(mark(0)) + "\n")  # an older mark: no loss, if it is followed
                mark_path(d).unlink()
                mark_path(d).symlink_to(other)
                self.assertEqual(first_wake(d), ("live_period", 1, 1), label)
                self.assertEqual((mark_path(d).is_symlink(), mark_of(d)), (False, mark(1)), label)

    def test_a_fifo_at_the_mark_does_not_block_the_registration(self) -> None:
        with SCRATCH.case("mark_fifo") as d, short_link(d) as short:
            fx = live_vm(d, short)
            fx.close()
            mark_path(d).unlink()
            os.mkfifo(mark_path(d))
            self.assertEqual(first_wake(d), ("live_period", 1, 1))
            self.assertEqual(mark_of(d), mark(1))

    def test_a_destroy_syncs_the_folder_after_it_gave_up_the_lock(self) -> None:
        import copack_agents.fc_coordinator as fc
        with SCRATCH.case("destroy_sync") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord = fx.coord
            real_sync = fc.fsync_dir
            lock_was_free: list[bool] = []

            def another_thread_takes_the_lock() -> None:
                got = coord._lock.acquire(timeout=1.0)
                lock_was_free.append(got)
                if got:
                    coord._lock.release()

            def sync(path: Any) -> None:
                if Path(path) == fx.rec.snap_dir:
                    t = threading.Thread(target=another_thread_takes_the_lock)
                    t.start()
                    t.join(10)
                real_sync(path)

            fc.fsync_dir = sync
            try:
                coord.destroy_agent(AGENT)
            finally:
                fc.fsync_dir = real_sync
                fx.close()
            self.assertEqual((lock_was_free, mark_of(d)), ([True], None))

    def test_a_tmp_that_is_a_symlink_is_not_written_through(self) -> None:
        with SCRATCH.case("tmp_link") as d, short_link(d) as short:
            fx = live_vm(d, short)
            self.assertTrue(freeze_by_reaper(fx)[0])
            fx.close()
            victim = d / "victim"
            victim.write_text("keep")
            (fx.rec.snap_dir / "live.mark.tmp").symlink_to(victim)
            c, _r = new_coordinator(d)
            with self.assertRaises(OSError):
                c.acquire_hot(AGENT, timeout_s=20.0)
            self.assertEqual(victim.read_text(), "keep")

    def test_the_config_field_takes_only_true_or_false(self) -> None:
        from copack_agents.config import CoordinatorConfig
        for value in ("yes", 1, None):
            with self.assertRaises(ValueError, msg=repr(value)):
                CoordinatorConfig(lost_period_marks=value).validate()  # type: ignore[arg-type]


class DestroyDuringFreeze(LimitedTest):
    """destroy_agent does not wait for the reaper's freeze of the agent. Such a freeze commits
    nothing more, and no wake of the id starts before it ends. The setting is on and off: the
    order is older than the mark."""

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_a_destroy_and_a_wake_before_the_freezes_kill(self) -> None:
        """The freeze has paused the VM and has its snapshot. Then a destroy, and a wake of
        the same id from another thread. The freeze goes on to its kill step."""
        for marks in (True, False):
            with SCRATCH.case("destroy_wake_freeze") as d, short_link(d) as short:
                fx = live_vm(d, short, marks=marks)
                coord, rec = fx.coord, fx.rec
                real_gen = coord._record_gen
                at_launch, go_on = threading.Event(), threading.Event()
                seen: dict[str, Any] = {}

                def launch(*_a: Any, **_k: Any) -> None:
                    at_launch.set()
                    go_on.wait(20)  # between the wake's mark and its VM

                def wake() -> None:
                    try:
                        seen["wake"] = coord.acquire_hot(AGENT, timeout_s=30.0)[0].state
                    except Exception as exc:  # noqa: BLE001
                        seen["wake"] = exc

                waker = threading.Thread(target=wake)

                def gen_after_a_destroy_and_a_wake(r: Any) -> int:
                    if not waker.is_alive() and "wake" not in seen:  # the first call: after the snapshot
                        coord.destroy_agent(AGENT)
                        coord._launch_and_load_snapshot = launch
                        waker.start()
                        seen["the wake started beside the freeze"] = at_launch.wait(0.7)
                    return real_gen(r)

                coord._record_gen = gen_after_a_destroy_and_a_wake
                try:
                    ok = freeze_by_reaper(fx)[0]
                    (entry,) = coord.freeze_entries()
                    go_on.set()
                    waker.join(30)
                    got = (ok, entry["committed"], entry.get("destroyed"), seen["the wake started beside the freeze"],
                           seen["wake"], rec.busy, mark_of(d))
                finally:
                    go_on.set()
                    fx.close()
                c, _r = new_coordinator(d, marks=marks)
                again, _ = c.acquire_hot(AGENT, timeout_s=20.0)
                after = (again.snapshot_gen, c.stats.snapshots_adopted, again.restart_loss, again.restart_loss_gen)
                print(f"RESULT destroy and wake before the freeze's kill, setting {'on' if marks else 'off'}: "
                      f"(freeze ok, committed, destroyed, wake beside the freeze, wake, busy, mark) = {got}; "
                      f"a new coordinator (gen, adopted, loss, loss gen) = {after}", file=sys.stderr)
                self.assertEqual(got, (False, False, True, False, VMState.HOT, True, mark(0) if marks else None))
                # The fork's files hold nothing of the destroyed VM: generation 0, from golden.
                self.assertEqual(after, (0, 0, "live_period", 0) if marks else (0, 0, None, None))

    def test_a_destroy_with_no_wake_before_the_freezes_kill(self) -> None:
        with SCRATCH.case("destroy_freeze") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, rec = fx.coord, fx.rec
            real_gen = coord._record_gen
            calls = []

            def gen_after_a_destroy(r: Any) -> int:
                calls.append(1)
                if len(calls) == 1:
                    coord.destroy_agent(AGENT)
                return real_gen(r)

            coord._record_gen = gen_after_a_destroy
            try:
                ok = freeze_by_reaper(fx)[0]
                (entry,) = coord.freeze_entries()
                got = (ok, entry["committed"], entry.get("destroyed"), entry["exit_mono_ns"], rec.state, rec.busy,
                       rec.state_lost_pending, coord.stats.freeze_rollbacks, real_gen(rec), mark_of(d))
            finally:
                fx.close()
            self.assertEqual(got, (False, False, True, 0, VMState.COLD, False, False, 0, 1, None))

    def test_a_destroy_while_the_helper_runs(self) -> None:
        """The helper cannot be called back, so its commit lands. The agent is not frozen for
        that: it is gone, and its next wake starts from golden."""
        with SCRATCH.case("destroy_in_merge") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, rec = fx.coord, fx.rec
            real_merge = coord._merge_and_commit

            def merge_after_a_destroy(r: Any, diff: Path, vm_new: Path) -> dict[str, Any]:
                coord.destroy_agent(AGENT)
                return real_merge(r, diff, vm_new)

            coord._merge_and_commit = merge_after_a_destroy
            try:
                ok = freeze_by_reaper(fx)[0]
                (entry,) = coord.freeze_entries()
                got = (ok, entry["committed"], entry.get("destroyed"), rec.state, rec.busy, mark_of(d))
                coord._launch_and_load_snapshot = lambda *a, **k: None
                woke, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                next_wake = (woke.woke_from_rollback, mark_of(d), coord.stats.snapshots_adopted)
                coord.destroy_agent(AGENT)  # no freeze is under way now: the busy mark of the turn goes
                after_destroy = (rec.busy, rec.freeze_under_way)
            finally:
                fx.close()
            self.assertEqual(got, (False, True, True, VMState.COLD, False, None))
            self.assertEqual(next_wake, (False, mark(0), 0))
            self.assertEqual(after_destroy, (False, False))

    def test_a_destroy_and_a_merge_that_fails(self) -> None:
        """The agent was given up: a freeze of it that fails counts no loss and leaves the
        record as the destroy left it, whatever the failure and wherever the destroy lands."""
        import copack_agents.fc_coordinator as fc
        for label, error in (("a rollback", fc.FreezeRolledBackError), ("another error", RuntimeError),
                             ("a destroy while the failure is settled", None)):
            with SCRATCH.case("destroy_failed_merge") as d, short_link(d) as short:
                fx = live_vm(d, short)
                coord, rec = fx.coord, fx.rec
                real_settle = coord._settle_failed_freeze

                def merge_fails(*_a: Any, **_k: Any) -> None:
                    if error is not None:
                        coord.destroy_agent(AGENT)
                    raise (error or RuntimeError)("the merge fails (test)")

                def settle_after_a_destroy(r: Any, cause: BaseException) -> bool:
                    coord.destroy_agent(AGENT)
                    return real_settle(r, cause)

                coord._merge_and_commit = merge_fails
                if error is None:
                    coord._settle_failed_freeze = settle_after_a_destroy
                try:
                    ok = freeze_by_reaper(fx)[0]
                    (entry,) = coord.freeze_entries()
                    got = (ok, entry["committed"], entry.get("destroyed"), rec.state, rec.busy,
                           rec.state_lost_pending, rec.freeze_target_gen)
                    rollbacks = coord.stats.freeze_rollbacks
                finally:
                    fx.close()
                self.assertEqual(got, (False, False, True, VMState.COLD, False, False, 0), label)
                if error is not None:
                    self.assertEqual(rollbacks, 0, label)

    def test_a_destroy_beside_a_freeze_on_the_stand_in_runtime(self) -> None:
        """The reaper's own check, for a freeze that names no destroy itself: the stand-in
        runtime's, or one that a subclass put in its place."""
        with SCRATCH.case("destroy_stand_in") as d:
            coord, rec, _golden, _vm0 = new_snapshot(d, 64)
            self.assertTrue(coord.mock_runtime)
            coord.acquire_hot(AGENT, timeout_s=20.0)
            coord.release_after_turn(AGENT)
            real_freeze = coord._freeze_vm

            def freeze_after_a_destroy(r: Any) -> None:
                coord.destroy_agent(AGENT)
                real_freeze(r)

            coord._freeze_vm = freeze_after_a_destroy
            coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
            ok = coord._reclaim_one_victim(emergency=True)
            self.assertEqual((ok, rec.state, rec.busy, rec.freeze_under_way, coord.stats.freezes),
                             (False, VMState.COLD, False, False, 0))

    def test_a_destroy_during_the_snapshot_call(self) -> None:
        with SCRATCH.case("destroy_in_snapshot") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, rec = fx.coord, fx.rec
            real_ok = coord._fc_ok

            def ok_after_a_destroy(sock: Any, method: str, path: str, *a: Any, **k: Any) -> Any:
                if path.endswith("snapshot/create"):
                    coord.destroy_agent(AGENT)  # ends the paused VM: the call below fails
                return real_ok(sock, method, path, *a, **k)

            coord._fc_ok = ok_after_a_destroy
            try:
                ok = freeze_by_reaper(fx)[0]
                got = (ok, len(coord.freeze_entries()), rec.state, rec.busy, rec.state_lost_pending,
                       coord.stats.freeze_rollbacks)
                coord._launch_and_load_snapshot = lambda *a, **k: None
                woke, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                next_wake = (woke.woke_from_rollback, mark_of(d))
            finally:
                fx.close()
            self.assertEqual(got, (False, 0, VMState.COLD, False, False, 0))
            self.assertEqual(next_wake, (False, mark(0)))

    # ---- A new registration of the id: a new record, with its own busy mark and counts ----

    STEPS = ("before the pause", "during the snapshot call", "after the snapshot", "after the kill",
             "as the helper starts", "after the commit")

    def freeze_with_a_new_registration(self, fx: Fixture, step: str, registrations: int = 1) -> dict[str, Any]:
        """The reaper's freeze with destroy_agent at `step`. Right after the destroy, other
        threads register the id again. With one registration, its thread also wakes the id."""
        coord = fx.coord
        seen: dict[str, Any] = {"records": []}
        returned = threading.Event()
        threads: list[threading.Thread] = []

        def register_again() -> None:
            try:
                seen["records"].append(coord.register_agent(AGENT, 7, tier_mb=TIER_MB))
                returned.set()
                if registrations == 1:
                    woke, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                    seen["wake"] = (woke.state, woke.restart_loss)
            except Exception as exc:  # noqa: BLE001
                seen["error"] = exc

        def destroy_then_register() -> None:
            if threads:
                return
            coord.destroy_agent(AGENT)
            coord._launch_and_load_snapshot = lambda *a, **k: None
            for _ in range(registrations):
                threads.append(threading.Thread(target=register_again))
                threads[-1].start()
            seen["registered beside the freeze"] = returned.wait(0.4)

        fc_ok, record_gen, since = coord._fc_ok, coord._record_gen, coord._destroyed_since
        merge, committed = coord._merge_and_commit, coord._freeze_committed

        def fc_ok_at(sock: Any, method: str, path: str, *a: Any, **k: Any) -> Any:
            if (step, path.rsplit("/", 1)[-1]) in (("before the pause", "vm"), ("during the snapshot call", "create")):
                destroy_then_register()
            return fc_ok(sock, method, path, *a, **k)

        def record_gen_at(r: Any) -> int:
            if step == "after the snapshot":
                destroy_then_register()
            return record_gen(r)

        def since_at(r: Any, n: int) -> bool:
            if step == "after the kill":
                destroy_then_register()
            return since(r, n)

        def merge_at(*a: Any, **k: Any) -> Any:
            if step == "as the helper starts":
                destroy_then_register()
            return merge(*a, **k)

        def committed_at(*a: Any, **k: Any) -> None:
            committed(*a, **k)
            if step == "after the commit":
                destroy_then_register()

        coord._fc_ok, coord._record_gen, coord._destroyed_since = fc_ok_at, record_gen_at, since_at
        coord._merge_and_commit, coord._freeze_committed = merge_at, committed_at
        seen["freeze"] = freeze_by_reaper(fx)[0]
        for t in threads:
            t.join(30)
        return seen

    def test_a_new_registration_of_the_id_waits_for_the_freeze(self) -> None:
        """At each step of the freeze: a destroy, a new registration of the id and a wake of it.
        The registration waits for the freeze's end, so the fork of the new record starts
        after it: the freeze commits nothing into its files and leaves its mark."""
        for marks in (True, False):
            for step in self.STEPS:
                with SCRATCH.case("register_again") as d, short_link(d) as short:
                    fx = live_vm(d, short, marks=marks)
                    coord, old = fx.coord, fx.rec
                    try:
                        seen = self.freeze_with_a_new_registration(fx, step)
                        new = coord._agents[AGENT]
                        got = (seen["freeze"], seen.get("registered beside the freeze"), new is not old,
                               seen.get("wake", seen.get("error")), new.busy, mark_of(d), coord._record_gen(new))
                    finally:
                        fx.close()
                    c, _r = new_coordinator(d, marks=marks)
                    again, _ = c.acquire_hot(AGENT, timeout_s=20.0)
                    after = (again.snapshot_gen, again.restart_loss, again.restart_loss_gen)
                    print(f"RESULT a new registration, destroy {step}, setting {'on' if marks else 'off'}: (freeze ok, "
                          f"registered beside the freeze, a new record, wake, busy, mark, gen on disk) = {got}; "
                          f"a new coordinator (gen, loss, loss gen) = {after}", file=sys.stderr)
                    # The new record is a restart for the id: its fork set the destroyed agent's
                    # snapshot aside (the policy of this coordinator), and with the setting on says so.
                    wake = (VMState.HOT, "all_state" if marks else None)
                    self.assertEqual(got, (False, False, True, wake, True, mark(0) if marks else None, 0), step)
                    self.assertEqual(after, (0, "live_period", 0) if marks else (0, None, None), step)

    def test_two_new_registrations_wait_and_the_last_one_stays(self) -> None:
        with SCRATCH.case("register_twice") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, old = fx.coord, fx.rec
            try:
                seen = self.freeze_with_a_new_registration(fx, "as the helper starts", registrations=2)
                new = coord._agents[AGENT]
                woke, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                got = (seen["freeze"], seen["registered beside the freeze"], len(seen["records"]),
                       sum(1 for r in seen["records"] if r is new), new is not old, woke is new, woke.state,
                       mark_of(d), coord._record_gen(new))
            finally:
                fx.close()
            self.assertEqual(got, (False, False, 2, 1, True, True, VMState.HOT, mark(0), 0), seen.get("error"))

    def test_a_registration_ends_at_its_time_limit_and_at_a_stop(self) -> None:
        with SCRATCH.case("register_limit") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord, old = fx.coord, fx.rec
            real_merge = coord._merge_and_commit
            in_merge, go_on = threading.Event(), threading.Event()

            def merge_that_does_not_end(*a: Any, **k: Any) -> Any:
                in_merge.set()
                go_on.wait(60)
                return real_merge(*a, **k)

            coord._merge_and_commit = merge_that_does_not_end
            freezer = threading.Thread(target=freeze_by_reaper, args=(fx,))
            try:
                freezer.start()
                self.assertTrue(in_merge.wait(20))
                coord.destroy_agent(AGENT)
                t0 = time.monotonic()
                with self.assertRaisesRegex(AdmissionTimeoutError, "did not end within 0.3s"):
                    coord.register_agent(AGENT, 7, tier_mb=TIER_MB, timeout_s=0.3)
                waited = time.monotonic() - t0
                self.assertTrue(0.3 <= waited < 2.0, waited)
                self.assertIs(coord._agents[AGENT], old, "the old record stays registered")
                coord._stop_event.set()  # the first step of stop()
                t0 = time.monotonic()
                with self.assertRaisesRegex(AdmissionTimeoutError, "stopped"):
                    coord.register_agent(AGENT, 7, tier_mb=TIER_MB, timeout_s=20.0)
                self.assertLess(time.monotonic() - t0, 2.0)
                with self.assertRaises(ValueError):
                    coord.register_agent(AGENT, 7, tier_mb=TIER_MB, timeout_s=float("nan"))
                go_on.set()
                freezer.join(30)
                # No trim or freeze is under way: no wait, also after a stop and with no time left.
                new = coord.register_agent(AGENT, 7, tier_mb=TIER_MB, timeout_s=0.0)
                self.assertIsNot(new, old)
                self.assertIs(coord._agents[AGENT], new)
            finally:
                coord._stop_event.clear()
                go_on.set()
                freezer.join(30)
                fx.close()

    def test_a_callers_own_freeze_leaves_the_mark_of_a_new_registration(self) -> None:
        """A freeze that a caller starts itself holds no busy mark, so a new registration of the
        id is not held. The mark that is there at the freeze's end is the new record's: it stays."""
        with SCRATCH.case("own_freeze_register") as d, short_link(d) as short:
            fx = live_vm(d, short)
            coord = fx.coord
            real_merge = coord._merge_and_commit

            def merge_then_a_new_registration(r: Any, diff: Path, vm_new: Path) -> dict[str, Any]:
                info = real_merge(r, diff, vm_new)  # the commit is on disk
                coord.destroy_agent(AGENT)
                coord.register_agent(AGENT, 7, tier_mb=TIER_MB)
                coord._launch_and_load_snapshot = lambda *a, **k: None
                coord.acquire_hot(AGENT, timeout_s=20.0)
                return info

            coord._merge_and_commit = merge_then_a_new_registration
            try:
                with self.assertRaisesRegex(RuntimeError, "destroyed during its freeze"):
                    coord._freeze_vm(fx.rec)
                self.assertEqual((mark_of(d), coord._agents[AGENT].state), (mark(0), VMState.HOT))
            finally:
                fx.close()

    def test_a_destroy_beside_the_reapers_trim(self) -> None:
        """The trim keeps the busy mark through a destroy, and sets no state for a VM that is
        gone: the next wake starts a VM. A new registration of the id waits for the trim's end."""
        for register_again in (False, True):
            with SCRATCH.case("destroy_trim") as d, short_link(d) as short:
                fx = live_vm(d, short)
                coord, rec = fx.coord, fx.rec
                seen: dict[str, Any] = {}
                registered = threading.Event()

                def register() -> None:
                    seen["new"] = coord.register_agent(AGENT, 7, tier_mb=TIER_MB)
                    registered.set()

                registrar = threading.Thread(target=register)

                def trim_after_a_destroy(_r: Any) -> None:
                    coord.destroy_agent(AGENT)
                    seen["busy in the trim"] = rec.busy
                    if register_again:
                        registrar.start()
                        seen["registered beside the trim"] = registered.wait(0.4)

                coord._trim_vm = trim_after_a_destroy
                coord._pick_victim_unlocked = lambda emergency: (rec, "trim")
                launches: list[int] = []
                try:
                    ok = coord._reclaim_one_victim(emergency=True)
                    got = (ok, seen["busy in the trim"], rec.state, rec.busy, rec.freeze_under_way,
                           coord.stats.trims, coord.stats.freeze_errors, seen.get("registered beside the trim"))
                    if register_again:
                        registrar.join(30)
                    coord._launch_and_load_snapshot = lambda *a, **k: launches.append(1)
                    woke, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                    wake = (woke.state, len(launches), mark_of(d), woke is seen.get("new", rec))
                finally:
                    fx.close()
                self.assertEqual(got, (False, True, VMState.COLD, False, False, 0, 0, False if register_again else None))
                self.assertEqual(wake, (VMState.HOT, 1, mark(0), True))


class CleanUp(unittest.TestCase):
    def test_a_failing_test_leaves_no_process_that_it_started(self) -> None:
        started: list[subprocess.Popen[bytes]] = []

        class Leaves(LimitedTest):
            def test_it(inner) -> None:
                started.append(subprocess.Popen(["sleep", "60"]))
                inner.fail("on purpose")

        result = unittest.TestResult()
        Leaves("test_it").run(result)
        self.addCleanup(lambda: started and started[0].poll() is None and started[0].kill())
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(started[0].wait(timeout=5), -signal.SIGKILL)

    def test_the_child_of_a_child_is_ended_too(self) -> None:
        started: list[subprocess.Popen[bytes]] = []
        grandchild: list[int] = []

        class Leaves(LimitedTest):
            def test_it(inner) -> None:
                shell = subprocess.Popen(["sh", "-c", "sleep 61 & echo $!; wait"], stdout=subprocess.PIPE)
                started.append(shell)
                grandchild.append(int(shell.stdout.readline()))

        Leaves("test_it").run(unittest.TestResult())
        self.addCleanup(lambda: started[0].stdout.close())
        self.assertEqual(started[0].wait(timeout=5), -signal.SIGKILL)
        def runs() -> bool:  # a process that ended and that nobody waited for yet does not run
            try:
                return Path(f"/proc/{grandchild[0]}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False

        deadline = time.monotonic() + 5
        while runs() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(runs(), "the sleep under the shell still runs")

    def test_a_process_of_another_test_in_the_same_group_is_left_alone(self) -> None:
        """Two test processes in one process group, as `a & b & wait` or `make -j` runs them.
        The clean-up of the one must not end a process that the other started."""
        other = subprocess.Popen([sys.executable, "-c", OTHER_TEST, str(Path(__file__).resolve().parent)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        mine = None
        try:
            self.assertEqual(other.stdout.readline().strip(), "in the test")  # after its setUp
            mine = subprocess.Popen(["sleep", "60"])  # same group as `other`, and not its descendant
            self.assertEqual(os.getpgid(mine.pid), os.getpgid(other.pid))
            other.stdin.write("end\n")
            other.stdin.flush()
            self.assertEqual(other.wait(timeout=30), 0)  # its test passed, and its clean-up ran
            time.sleep(0.2)
            self.assertIsNone(mine.poll(), "the clean-up of another test ended this process")
        finally:
            for p in (other, mine):
                if p is not None and p.poll() is None:
                    p.kill()
                if p is not None:
                    p.wait()
            other.stdin.close()
            other.stdout.close()


OTHER_TEST = r'''
import sys, unittest
sys.path.insert(0, sys.argv[1])
from crashsafe_support import LimitedTest

class Other(LimitedTest):
    def test_it(self):
        print("in the test", flush=True)
        sys.stdin.readline()

result = unittest.TextTestRunner(stream=sys.stderr).run(unittest.defaultTestLoader.loadTestsFromTestCase(Other))
sys.exit(0 if result.wasSuccessful() else 1)
'''


DRIVER = r'''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from crashsafe_support import make_coordinator
coord = make_coordinator(Path(sys.argv[2]), lost_period_marks=True)
rec = coord.register_agent("agent_cs7", 7, tier_mb=672)
if sys.argv[3] == "write-without-folder-sync":
    import copack_agents.fc_coordinator as fc
    fc.fsync_dir = lambda path: None  # the control: a mark whose rename is not synced
    coord._write_live_mark(rec, int(sys.argv[4]))
elif sys.argv[3] == "write":
    coord._write_live_mark(rec, int(sys.argv[4]))
else:
    coord._remove_live_mark(rec)
'''


class HostReset(LimitedTest):
    """The mark's own writes under the power-loss model: after a host reset at any step,
    only what was synced is there. The mark is whole or absent, never partly there."""

    def trace(self, d: Path, shim: Path, root: Path, *args: str) -> list[str]:
        trace = d / f"trace-{args[0]}.txt"
        snap = root / "snapshots" / AGENT
        env = {**os.environ, "LD_PRELOAD": str(shim), "COPACK_SHIM_TRACE": str(trace),
               "COPACK_SHIM_PREFIX": str(snap)}
        r = subprocess.run([sys.executable, "-c", DRIVER, str(Path(__file__).resolve().parent), str(root), *args],
                           capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return trace.read_text().splitlines()

    def test_a_host_reset_keeps_a_whole_mark_or_none(self) -> None:
        with SCRATCH.case("marks_reset") as d:
            shim = build_shim(d)
            root = d / "root"
            (root / "snapshots" / AGENT).mkdir(parents=True)
            (root / "snapshots" / AGENT / "mem.delta").write_bytes(b"\0" * 4096)
            snap = root / "snapshots" / AGENT
            line = '{"schema": "copack-live-mark/1", "agent": "%s", "gen": 3}\n' % AGENT
            for phase, args, final in (("write", ("write", "3"), line), ("remove", ("remove",), None)):
                model = CrashFS(snap)  # what is on disk now counts as durable
                steps = self.trace(d, shim, root, *args)
                self.assertTrue(steps, "the shim traced the mark's calls")
                seen = set()
                for k, step in enumerate(steps, start=1):
                    model.apply(step)
                    after = model.after_power_loss()
                    got = after.get(str(snap / "live.mark"))
                    seen.add(got)
                    self.assertIn(got, (None, line.encode()), f"{phase}: a partial mark after step {k}")
                final_after = model.after_power_loss().get(str(snap / "live.mark"))
                print(f"RESULT host reset, {phase}: {len(steps)} traced steps, marks seen after a reset "
                      f"{sorted('whole' if s else 'none' for s in seen)}, at the end: "
                      f"{'whole' if final_after else 'none'}", file=sys.stderr)
                self.assertEqual(final_after, final.encode() if final else None,
                                 f"{phase}: the end state survives a reset")
            # The control: without the folder's sync the model loses the mark at a reset.
            # So the model sees what the sync does, and the test above is not empty.
            model = CrashFS(snap)
            for step in self.trace(d, shim, root, "write-without-folder-sync", "3"):
                model.apply(step)
            self.assertIsNone(model.after_power_loss().get(str(snap / "live.mark")))
            self.assertIsNotNone(model.after_kill().get(str(snap / "live.mark")), "but a kill keeps it")


if __name__ == "__main__":
    unittest.main()
