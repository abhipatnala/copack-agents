"""Freeze path: a failed freeze marks the loss, a journal counts only for its own fork,
the first request to a new VM is retried, and failed freezes and wakes are counted apart.

No KVM is needed. Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import (  # noqa: E402
    PAGE,
    SCRATCH,
    RestoreRefused,
    bits_set,
    classify,
    counts,
    image,
    lay_out_fork,
    make_empty,
    page,
    require_binaries,
    restore,
    short_link,
    write_sparse,
)
from test_freeze_crash_safe import AGENT, fault_steps, freeze, new_snapshot, reopen, vmstate_bytes  # noqa: E402

import copack_agents.fc_coordinator as fc  # noqa: E402
from copack_agents.active_set import AdmissionTimeoutError  # noqa: E402
from copack_agents.fc_coordinator import SnapshotIntegrityError, VMState  # noqa: E402


def tearDownModule() -> None:
    SCRATCH.finish()


def fail_once(obj, name: str, nth: int, exc: Exception):
    """Make the nth call of obj.name raise exc. Every other call goes through."""
    real = getattr(obj, name)
    seen = {"n": 0}

    def wrapper(*a, **k):
        seen["n"] += 1
        if seen["n"] == nth:
            raise exc
        return real(*a, **k)

    setattr(obj, name, wrapper)
    return seen


def fail_first_inside(obj, outer: str, inner: str, exc: Exception) -> None:
    """Make the first call of obj.inner that obj.outer makes raise exc."""
    real = getattr(obj, outer)

    def wrapper(*a, **k):
        setattr(obj, outer, real)
        fail_once(obj, inner, 1, exc)
        return real(*a, **k)

    setattr(obj, outer, wrapper)


def kill_after_commit_cmd(coord, rec, diff: Path, vm_new: Path) -> tuple[list[str], dict]:
    """A merge command and the environment that kills it after its commit is durable."""
    probe_steps = None
    cmd = coord._merge_cmd(rec, diff, vm_new)
    # The step list comes from a copy, so that the real folder is still before the merge.
    probe = rec.snap_dir.parent.parent / "probe"
    shutil.copytree(rec.snap_dir.parent.parent / "snapshots", probe / "snapshots")
    shutil.copytree(rec.snap_dir.parent.parent / "golden", probe / "golden")
    try:
        pc, pr = reopen(probe, coord.cfg.backend)
        probe_steps = fault_steps(pc._merge_cmd(pr, diff, vm_new))
    finally:
        shutil.rmtree(probe)
    commit = probe_steps.index("rename journal (COMMIT)") + 1
    return cmd, {**os.environ, "COPACK_FAULT_KILL_AT": str(commit + 2)}


class FailedFreezeMarksTheLoss(unittest.TestCase):
    """Whatever fails between the stop of the VM and the commit, the next wake is on the
    generation the freeze was writing, or it says that it woke from a rollback."""

    N = 64

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def _one(self, label: str, inject, merge: str = "real") -> str:
        n = self.N
        old_img = image(n, 1, [(2, [5, 6])])
        new_img = image(n, 1, [(2, [5, 6]), (3, [6, 7])])
        with SCRATCH.case("n1_" + label) as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])  # generation 1
            coord.mock_runtime = False

            def fake_fc_api(api_sock, method, path, body):
                if path == "/snapshot/create":
                    write_sparse(Path(body["mem_file_path"]), n, {i: page(3, i) for i in (6, 7)})
                    Path(body["snapshot_path"]).write_bytes(vmstate_bytes(3))
                return ""

            coord._fc_ok = fake_fc_api
            coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
            if merge == "fails":
                bad = d / "failing_merge.sh"
                bad.write_text('#!/bin/sh\necho "disk on fire" >&2\nexit 1\n')
                bad.chmod(0o755)
                coord.merge_bin = str(bad)
            elif merge == "killed_after_commit":
                wrapper = d / "merge_killed_after_commit.sh"
                diff = Path(coord.paths.diff_ring_path)
                write_sparse(diff, n, {i: page(3, i) for i in (6, 7)})
                (rec.snap_dir / "vmstate.new").write_bytes(vmstate_bytes(3))
                _, env = kill_after_commit_cmd(coord, rec, diff, rec.snap_dir / "vmstate.new")
                # Only the merge is killed. A recovery run goes through untouched.
                wrapper.write_text(
                    '#!/bin/sh\n'
                    f'for a in "$@"; do [ "$a" = "--recover" ] && exec "{coord.merge_bin}" "$@"; done\n'
                    f'COPACK_FAULT_KILL_AT={env["COPACK_FAULT_KILL_AT"]} exec "{coord.merge_bin}" "$@"\n')
                wrapper.chmod(0o755)
                coord.merge_bin = str(wrapper)
            inject(coord)
            rec.state = VMState.HOT
            self.assertFalse(coord._reclaim_one_victim(emergency=True), f"{label}: the freeze must fail")
            self.assertNotEqual(rec.state, VMState.HOT, f"{label}: the VM was stopped")

            coord._launch_and_load_snapshot = lambda r, g: None
            got, _ = coord.acquire_hot(AGENT, timeout_s=5.0)
            flagged = bool(getattr(got, "woke_from_rollback", False))
            mem = restore(coord, rec, golden, n, d / "thaw")
            on = "new" if mem == new_img else "old" if mem == old_img else f"MIXED {counts(classify(mem, n))}"
            summ = coord.summary()
            print(f"RESULT failed_freeze {label}: wake on {on} generation ({got.snapshot_gen}), "
                  f"woke_from_rollback={flagged} freeze_rollbacks={summ['freeze_rollbacks']} "
                  f"errors={summ['errors']}", file=sys.stderr)
            self.assertIn(on, ("old", "new"), label)
            self.assertEqual(got.snapshot_gen, 2 if on == "new" else 1, label)
            if on == "old":
                self.assertTrue(flagged, f"{label}: the agent is back on generation 1 and its wake did not say so")
                self.assertEqual((summ["freeze_rollbacks"], got.rollbacks), (1, 1), label)
            else:
                self.assertFalse(flagged, f"{label}: the freeze is on disk, nothing was lost")
                self.assertEqual(summ["freeze_rollbacks"], 0, label)
            coord.release_after_turn(AGENT)
            return on

    def test_an_error_at_each_step_between_the_stop_and_the_commit(self) -> None:
        boom = RuntimeError("injected")
        merge_runs = {"n": 0}

        def break_merge_run(coord) -> None:
            real = fc.subprocess.run

            def run(cmd, *a, **k):
                if str(cmd[0]).endswith("merge_diff") and "--recover" not in cmd:
                    merge_runs["n"] += 1
                    if merge_runs["n"] == 1:
                        raise RuntimeError("injected in the merge call")
                return real(cmd, *a, **k)

            fc.subprocess.run = run
            self.addCleanup(setattr, fc.subprocess, "run", real)

        cases = [
            # (label, what fails, the merge binary, where the wake must be)
            ("collect_stats", lambda c: fail_once(c, "_collect_uffd_stats", 1, boom), "real", "old"),
            ("merge_cmd_typeerror", lambda c: fail_once(c, "_merge_cmd", 1, TypeError("takes 3 positional arguments")),
             "real", "old"),
            ("recover_before_merge", lambda c: fail_once(c, "_recover_snapshot", 1, boom), "real", "old"),
            ("record_before_merge", lambda c: fail_first_inside(c, "_merge_and_commit", "_record_gen", boom),
             "real", "old"),
            ("merge_call", break_merge_run, "real", "old"),
            ("recover_after_failed_merge", lambda c: fail_once(c, "_recover_snapshot", 2, boom), "fails", "old"),
            ("record_after_failed_merge", lambda c: fail_once(c, "_record_gen", 3, boom), "fails", "old"),
            ("verify_after_failed_merge", lambda c: fail_once(c, "_verify_snapshot", 1, boom), "fails", "old"),
            ("merge_fails_twice", lambda c: None, "fails", "old"),
            # After the commit the generation is on disk: the wake is on it, with no flag.
            ("recover_after_commit", lambda c: fail_once(c, "_recover_snapshot", 2, boom), "killed_after_commit", "new"),
            ("verify_after_commit", lambda c: fail_once(c, "_verify_snapshot", 1, boom), "killed_after_commit", "new"),
        ]
        seen = {}
        for label, inject, merge, want in cases:
            with self.subTest(step=label):
                seen[label] = self._one(label, inject, merge)
                self.assertEqual(seen[label], want, label)
        self.assertEqual(len(seen), len(cases))


class JournalOnlyForItsOwnFork(unittest.TestCase):
    """A journal, or a target file, of another fork of the same agent is refused or set aside."""

    N = 64

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def _restart(self, d: Path, backend: str, policy: str):
        c, r = reopen(d, backend, existing_snapshot_policy=policy)
        c.mock_runtime = False
        c._launch_and_load_snapshot = lambda rr, g: None
        return c, r

    def _refused_or_fresh(self, d: Path, backend: str, golden: Path, what: str) -> None:
        """The three ways into this folder: a restore, a restart that adopts, a restart with the default."""
        n = self.N
        c, r = reopen(d, backend)
        with self.assertRaises(RestoreRefused, msg=f"{backend} {what}: restore") as cm:
            mem = restore(c, r, golden, n, d / "thaw")
            self.fail(f"{backend} {what}: a restore served {counts(classify(mem, n))}")
        self.assertIn(AGENT, str(cm.exception))
        c, r = self._restart(d, backend, "adopt")
        with self.assertRaises(SnapshotIntegrityError, msg=f"{backend} {what}: restart with adopt") as cm2:
            c.acquire_hot(AGENT, timeout_s=5.0)
        self.assertIn(AGENT, str(cm2.exception))
        self.assertEqual((c.stats.snapshots_adopted, c.stats.restores), (0, 0))

    def _fresh_with_default(self, d: Path, backend: str, golden: Path, what: str) -> None:
        n = self.N
        c, r = self._restart(d, backend, "set_aside")
        c.acquire_hot(AGENT, timeout_s=5.0)
        self.assertEqual((c.stats.forks, c.stats.snapshots_adopted, c.stats.snapshots_set_aside), (1, 0, 1),
                         f"{backend} {what}: the default policy must set the files aside and fork fresh")
        self.assertEqual(restore(c, r, golden, n, d / "thaw"), image(n, 1, []), f"{backend} {what}")
        self.assertEqual(r.vmstate_path.read_bytes(), vmstate_bytes(0))

    def _cases(self, backend: str) -> None:
        n = self.N
        with SCRATCH.case(f"fork_id_{backend}") as d:
            # Fork A: its first freeze is killed after the commit. Keep its journal (generation 1).
            coord, rec, golden, vm0 = new_snapshot(d, n, backend)
            lay_out_fork(coord, rec, vm0, golden)
            write_sparse(d / "diff_a", n, {i: page(2, i) for i in (2, 3, 40)})
            (d / "vm_a").write_bytes(vmstate_bytes(1))
            cmd, env = kill_after_commit_cmd(coord, rec, d / "diff_a", d / "vm_a")
            p = subprocess.run(cmd, capture_output=True, env=env)
            self.assertEqual(p.returncode, -signal.SIGKILL)
            target = coord._snapshot_target(rec)
            redo = Path(str(target) + ".redo")
            journal_a = redo.read_bytes()
            base = d / "states"

            def save(name: str) -> None:
                shutil.copytree(d / "snapshots", base / name / "snapshots", symlinks=True)

            def load(name: str) -> None:
                shutil.rmtree(d / "snapshots")
                shutil.copytree(base / name / "snapshots", d / "snapshots", symlinks=True)

            # Fork B: a second run with the default policy rolls A forward, sets it aside, forks fresh.
            c, r = self._restart(d, backend, "set_aside")
            c.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((c.stats.forks, c.stats.snapshots_set_aside), (1, 1))
            self.assertFalse(redo.exists())
            save("b_gen0")
            c.release_after_turn(AGENT)
            freeze(c, r, d, n, 4, [7, 8])                 # fork B, generation 1
            gen1_b = image(n, 1, [(4, [7, 8])])
            save("b_gen1")

            # Case a: the generation-1 journal of fork A next to the fresh fork B.
            load("b_gen0")
            redo.write_bytes(journal_a)
            c, r = self._restart(d, backend, "adopt")
            with self.assertRaises(SnapshotIntegrityError) as cm:
                c.acquire_hot(AGENT, timeout_s=5.0)
            self.assertIn(AGENT, str(cm.exception))
            self.assertIn("another fork", str(cm.exception))
            self._fresh_with_default(d, backend, golden, "case a")

            # Case b, and the out-of-order state "only the journal's rename survived": the
            # generation-1 journal of fork A next to generation 1 of fork B.
            load("b_gen1")
            redo.write_bytes(journal_a)
            self._refused_or_fresh(d, backend, golden, "case b")
            redo.unlink()                                  # the refusals changed nothing
            c, r = reopen(d, backend)
            self.assertEqual(restore(c, r, golden, n, d / "thaw"), gen1_b)
            redo.write_bytes(journal_a)
            self._fresh_with_default(d, backend, golden, "case b")

            # The other out-of-order state: record and vmstate of fork B's generation 1, but the
            # target is the fresh file of a later fork (of its name changes only that one survived).
            load("b_gen1")
            fresh = Path(str(target) + ".fresh")
            if backend == "file":
                shutil.copyfile(golden, fresh)
            else:
                make_empty(fresh, n * PAGE)
            os.replace(fresh, target)
            self._refused_or_fresh(d, backend, golden, "old record with a new target")
            load("b_gen1")
            if backend == "file":
                shutil.copyfile(golden, fresh)
            else:
                make_empty(fresh, n * PAGE)
            os.replace(fresh, target)
            self._fresh_with_default(d, backend, golden, "old record with a new target")

            # A journal of the snapshot's own fork is still replayed.
            load("b_gen1")
            c, r = reopen(d, backend)
            write_sparse(d / "diff_c", n, {i: page(5, i) for i in (8, 9)})
            (d / "vm_c").write_bytes(vmstate_bytes(2))
            cmd, env = kill_after_commit_cmd(c, r, d / "diff_c", d / "vm_c")
            self.assertEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, -signal.SIGKILL)
            c, r = reopen(d, backend)
            self.assertEqual(restore(c, r, golden, n, d / "thaw"), image(n, 1, [(4, [7, 8]), (5, [8, 9])]))
            self.assertEqual(r.snapshot_gen, 2)

    def test_uffd_backend(self) -> None:
        self._cases("uffd")

    def test_file_backend(self) -> None:
        self._cases("file")

    def test_cold_fork_syncs_its_directory(self) -> None:
        n = self.N
        with SCRATCH.case("fork_sync") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            synced: list[tuple[str, bool, bool]] = []
            real = fc.fsync_dir

            def watching(path):
                # (which folder, is the new record there, is a target at its place)
                synced.append((Path(path).name, Path(str(rec.mem_delta_path) + ".gen").exists(),
                               rec.mem_delta_path.exists()))
                real(path)

            fc.fsync_dir = watching
            try:
                lay_out_fork(coord, rec, vm0, golden)
                self.assertEqual(synced, [(AGENT, True, True)],
                                 "a cold fork must end with one sync of the agent's folder")
                freeze(coord, rec, d, n, 2, [5, 6])
                synced.clear()
                c2, r2 = reopen(d)  # the default policy sets the older snapshot aside
                self.assertFalse(c2._prepare_cold_fork(r2, vm0, golden))
            finally:
                fc.fsync_dir = real
            # First the moves into stale-<ns>/ become durable, with no record and no target at
            # the old names. Only then the new files appear, and the fork ends with its own sync.
            self.assertEqual(len(synced), 3, synced)
            self.assertTrue(synced[0][0].startswith("stale-"))
            self.assertEqual(synced[1:], [(AGENT, False, False), (AGENT, True, True)])
            self.assertEqual(bits_set(r2.dirty_bm_path, n), [])


class FirstRequestAndCounters(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_first_request_is_retried_and_a_dead_socket_names_the_agent(self) -> None:
        with SCRATCH.case("m2_retry") as d, short_link(d) as short:
            coord, rec, golden, vm0 = new_snapshot(d, 16, "file")
            lay_out_fork(coord, rec, vm0, golden)
            rec.sock_dir = short
            rec.api_sock_path, rec.vsock_path = short / "api.sock", short / "vsock.sock"
            # A VM process that binds its API socket and never listens: every connect is refused.
            coord._spawn_firecracker = lambda sock_dir, api_sock: subprocess.Popen(
                [sys.executable, "-c",
                 "import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); time.sleep(60)",
                 str(api_sock)])
            real_wait, real_request = fc.wait_guest_ready, fc.fc_api_request
            fc.wait_guest_ready = lambda *a, **k: None
            calls = {"n": 0}

            def refuses_three_times(api_sock, method, path, body=None, timeout=30.0):
                calls["n"] += 1
                if calls["n"] <= 3:
                    return real_request(api_sock, method, path, body, timeout)  # really refused
                return 204, ""

            try:
                # Its first three connects are refused: the VM still starts.
                fc.fc_api_request = refuses_three_times
                coord._launch_and_load_snapshot(rec, golden)
                self.assertEqual(calls["n"], 4)
                coord._terminate_rec_procs_unlocked(rec)

                # It never answers: the launch fails within the bound, and the error names the agent.
                fc.fc_api_request = real_request
                coord.launch_timeout_s = 0.5
                t0 = time.monotonic()
                with self.assertRaises(Exception) as cm:
                    coord._launch_and_load_snapshot(rec, golden)
                took = time.monotonic() - t0
                print(f"RESULT dead_socket: failed after {took:.2f} s with {type(cm.exception).__name__}: "
                      f"{str(cm.exception)[:60]}...", file=sys.stderr)
                self.assertIn(AGENT, str(cm.exception), "the error must name the agent")
                self.assertIn("refused every connect", str(cm.exception))
                self.assertLess(took, 3.0, "the launch must fail within its bound")
                self.assertIsNone(rec.fc_proc, "the VM process is stopped")
            finally:
                fc.wait_guest_ready, fc.fc_api_request = real_wait, real_request
                coord._terminate_rec_procs_unlocked(rec)

    def test_failed_freezes_and_failed_wakes_are_counted_apart(self) -> None:
        n = 64
        with SCRATCH.case("counters") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            coord.mock_runtime = False
            bad = d / "failing_merge.sh"
            bad.write_text('#!/bin/sh\nexit 1\n')
            bad.chmod(0o755)
            good_bin, coord.merge_bin = coord.merge_bin, str(bad)

            def fake_fc_api(api_sock, method, path, body):
                if path == "/snapshot/create":
                    write_sparse(Path(body["mem_file_path"]), n, {6: page(3, 6)})
                    Path(body["snapshot_path"]).write_bytes(vmstate_bytes(3))
                return ""

            coord._fc_ok = fake_fc_api
            coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
            rec.state = VMState.HOT
            self.assertFalse(coord._reclaim_one_victim(emergency=True))          # a failed freeze
            s = coord.summary()
            self.assertEqual((s["freeze_errors"], s["wake_errors"], s["errors"]), (1, 0, 1))

            real_restore = coord._restore_frozen

            def broken(r):
                raise RuntimeError("the VM did not come up")

            coord._restore_frozen = broken
            with self.assertRaises(RuntimeError):
                coord.acquire_hot(AGENT, timeout_s=5.0)                           # a failed wake
            coord._restore_frozen = real_restore
            s = coord.summary()
            self.assertEqual((s["freeze_errors"], s["wake_errors"], s["errors"]), (1, 1, 2))
            self.assertEqual((coord.stats.freeze_errors, coord.stats.wake_errors, coord.stats.errors), (1, 1, 2))

            coord._launch_and_load_snapshot = lambda r, g: None
            coord.merge_bin = good_bin
            coord.acquire_hot(AGENT, timeout_s=5.0)                               # a good wake
            coord.release_after_turn(AGENT)
            self.assertTrue(coord._reclaim_one_victim(emergency=True))            # a good freeze
            s = coord.summary()
            self.assertEqual((s["freeze_errors"], s["wake_errors"], s["errors"]), (1, 1, 2))

        # A wake that is not admitted in time is not a failed wake: no counter moves.
        with tempfile.TemporaryDirectory() as td:
            coord, rec, golden, vm0 = new_snapshot(Path(td), 16)
            coord.register_agent("other", 2, tier_mb=672)
            coord._agents["other"].state = VMState.HOT
            coord._agents["other"].busy = True
            coord.cgroup.set_mock_usage(450 * 1024 * 1024)                        # above the 512 MiB cap's limit
            with self.assertRaises(AdmissionTimeoutError):
                coord.acquire_hot(AGENT, timeout_s=0.1)
            s = coord.summary()
            self.assertEqual((s["freeze_errors"], s["wake_errors"], s["errors"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
