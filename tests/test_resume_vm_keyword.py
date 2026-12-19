"""The resume_vm keyword: a snapshot load that sends no resume, and the one resume of the next wake.

No KVM is needed. The coordinator's own load path runs: it starts the real uffd_daemon and,
in place of Firecracker, tests/fake_firecracker.py, which logs every API request.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import SCRATCH, image, lay_out_fork, require_binaries, short_link  # noqa: E402
from test_freeze_crash_safe import AGENT, freeze, new_snapshot  # noqa: E402

from copack_agents.fc_coordinator import VMState  # noqa: E402

FAKE = str(Path(__file__).resolve().parent / "fake_firecracker.py")
N = 64


def tearDownModule() -> None:
    SCRATCH.finish()


def requests_in(log: Path) -> list[tuple[str, str, dict]]:
    """(method, path, body) of every request that the fake Firecracker got."""
    out = []
    if log.exists():
        for line in log.read_text().splitlines():
            method, path, _, raw = line.split(" ", 3)
            out.append((method, path, json.loads(raw) if raw.strip() else {}))
    return out


def loads_in(log: Path) -> list[dict]:
    return [b for m, p, b in requests_in(log) if (m, p) == ("PUT", "/snapshot/load")]


def resumes_in(log: Path) -> int:
    return sum(1 for m, p, b in requests_in(log) if (m, p) == ("PATCH", "/vm") and b.get("state") == "Resumed")


class Fixture:
    """A frozen agent at generation 1 (pages 5 and 6 hold generation 2) and a fake Firecracker to load it."""

    def __init__(self, d: Path, short: Path, dirty: str = "", prefetch: bool = False) -> None:
        self.coord, self.rec, self.golden, vm0 = new_snapshot(d, N)
        self.coord.cfg.uffd_prefetch_hot = prefetch    # as smart_mode sets it: the merge keeps a hot bitmap
        lay_out_fork(self.coord, self.rec, vm0, self.golden)
        freeze(self.coord, self.rec, d, N, 2, [5, 6])
        self.coord.mock_runtime = False
        rec = self.rec
        rec.sock_dir = short
        rec.api_sock_path, rec.vsock_path, rec.uffd_sock_path = short / "api.sock", short / "vsock.sock", short / "uffd.sock"
        rec.state, rec.has_snapshot = VMState.FROZEN, True
        self.log, self.out = d / "api.log", d / "guest.out"
        extra = ["--dirty", dirty] if dirty else []
        self.coord._spawn_firecracker = lambda sock_dir, api_sock: subprocess.Popen(
            [sys.executable, FAKE, str(api_sock), str(rec.vsock_path), str(self.log), str(N), str(self.out), *extra])

    def close(self) -> None:
        with self.coord._lock:
            self.coord._terminate_rec_procs_unlocked(self.rec)


class ResumeVmKeyword(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_load_without_resume_then_one_resume_at_the_wake(self) -> None:
        with SCRATCH.case("resume_false") as d, short_link(d) as short:
            fx = Fixture(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                coord._restore_frozen(rec, resume_vm=False)
                loads = loads_in(fx.log)
                print(f"RESULT load without resume: {len(requests_in(fx.log))} request(s), resume_vm={loads[0]['resume_vm']}, "
                      f"resumes={resumes_in(fx.log)}, guest ran={fx.out.exists()}", file=sys.stderr)
                self.assertEqual(len(requests_in(fx.log)), 1, "one request: the load")
                self.assertIs(loads[0]["resume_vm"], False)
                self.assertEqual(resumes_in(fx.log), 0, "a load with resume_vm false sends no resume")
                # The VM process and the pager exist, and the guest did not run: it read no page.
                self.assertIsNone(rec.fc_proc.poll())
                self.assertIsNone(rec.uffd_proc.poll())
                self.assertFalse(fx.out.exists())
                self.assertFalse(rec.vsock_path.exists())
                self.assertEqual((rec.state, rec.resume_pending), (VMState.FROZEN, True))
                self.assertEqual((coord.stats.unresumed_loads, coord.stats.restores, coord.stats.resumes_sent), (1, 0, 0))

                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)          # the wake
                self.assertEqual(resumes_in(fx.log), 1, "the wake sends exactly one resume")
                self.assertEqual(len(loads_in(fx.log)), 1, "and no second load")
                self.assertEqual(fx.out.read_bytes(), image(N, 1, [(2, [5, 6])]), "the guest reads its snapshot")
                self.assertEqual((got.state, got.resume_pending), (VMState.HOT, False))
                self.assertEqual((coord.stats.restores, coord.stats.resumes_sent), (1, 1))

                coord.release_after_turn(AGENT)
                coord.acquire_hot(AGENT, timeout_s=20.0)                    # a second wake, of the live VM
                print(f"RESULT after two wakes: loads={len(loads_in(fx.log))} resumes={resumes_in(fx.log)}", file=sys.stderr)
                self.assertEqual((len(loads_in(fx.log)), resumes_in(fx.log)), (1, 1), "a second wake sends nothing")
            finally:
                fx.close()

    def test_load_with_the_keyword_true_is_the_load_without_it(self) -> None:
        bodies = []
        for how in ("true", "left out"):
            with SCRATCH.case("resume_true") as d, short_link(d) as short:
                fx = Fixture(d, short)
                coord, rec = fx.coord, fx.rec
                try:
                    if how == "true":
                        coord._restore_frozen(rec, resume_vm=True)
                    else:
                        coord._restore_frozen(rec)
                    self.assertEqual(len(requests_in(fx.log)), 1, how)
                    body = loads_in(fx.log)[0]
                    self.assertIs(body["resume_vm"], True, how)
                    self.assertEqual(resumes_in(fx.log), 0, f"{how}: Firecracker resumes by itself, no resume is sent")
                    self.assertEqual(fx.out.read_bytes(), image(N, 1, [(2, [5, 6])]), how)
                    self.assertFalse(rec.resume_pending, how)
                    self.assertEqual((coord.stats.restores, coord.stats.unresumed_loads, coord.stats.resumes_sent), (1, 0, 0), how)
                    bodies.append({k: v for k, v in body.items() if k not in ("snapshot_path", "mem_backend")})
                finally:
                    fx.close()
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(sorted(bodies[0]), ["resume_vm", "track_dirty_pages"], "no new field in the request")

    def test_destroy_of_a_loaded_vm_then_a_wake(self) -> None:
        with SCRATCH.case("resume_destroy") as d, short_link(d) as short:
            fx = Fixture(d, short, prefetch=True)
            coord, rec = fx.coord, fx.rec
            try:
                self.assertTrue(rec.hot_bm_path.exists(), "the freeze left a hot bitmap that a prefetch would use")
                coord._restore_frozen(rec, resume_vm=False)
                loaded = rec.fc_proc
                coord.destroy_agent(AGENT)
                self.assertIsNotNone(loaded.poll(), "destroy ends the loaded VM")
                self.assertEqual((rec.state, rec.resume_pending, rec.fc_proc), (VMState.COLD, False, None))
                # What the pager did for the VM that was loaded and never resumed: nothing.
                pager = json.loads(rec.uffd_stats_path.read_text())
                served = {k: pager[k] for k in ("demand_faults", "prefetch_pages", "golden_pages", "delta_pages", "zero_pages")}
                print(f"RESULT pager of a VM that was never resumed: {served}", file=sys.stderr)
                self.assertEqual(set(served.values()), {0}, "no guest page was mapped, by a fault or by a prefetch")
                coord.acquire_hot(AGENT, timeout_s=20.0)                    # a fresh fork: nothing is left to resume
                loads = loads_in(fx.log)
                print(f"RESULT destroy then wake: loads={[b['resume_vm'] for b in loads]} resumes={resumes_in(fx.log)} "
                      f"forks={coord.stats.forks}", file=sys.stderr)
                self.assertEqual([b["resume_vm"] for b in loads], [False, True])
                self.assertEqual(resumes_in(fx.log), 0, "no resume goes to a VM that was destroyed")
                self.assertEqual(fx.out.read_bytes(), image(N, 1, []), "the fork starts from golden")
                self.assertEqual((coord.stats.forks, coord.stats.resumes_sent), (1, 0))
            finally:
                fx.close()

    def test_loaded_vm_that_died_is_loaded_again(self) -> None:
        with SCRATCH.case("resume_died") as d, short_link(d) as short:
            fx = Fixture(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                coord._restore_frozen(rec, resume_vm=False)
                pager = rec.uffd_proc
                rec.fc_proc.kill()
                rec.fc_proc.wait(timeout=5)
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                loads = loads_in(fx.log)
                print(f"RESULT loaded VM died: loads={[b['resume_vm'] for b in loads]} resumes={resumes_in(fx.log)}",
                      file=sys.stderr)
                self.assertEqual([b["resume_vm"] for b in loads], [False, True], "the wake loads the snapshot again")
                self.assertEqual(resumes_in(fx.log), 0)
                self.assertIsNotNone(pager.poll(), "the pager of the dead VM is ended")
                self.assertEqual(fx.out.read_bytes(), image(N, 1, [(2, [5, 6])]))
                self.assertEqual(got.state, VMState.HOT)
                self.assertGreater(got.reserve_margin_bytes, 0, "the wake keeps the reservation it was admitted with")
            finally:
                fx.close()

    def test_stand_in_runtime_knows_the_keyword(self) -> None:
        with SCRATCH.case("resume_mock") as d:
            coord, rec, golden, vm0 = new_snapshot(d, N)       # mock_runtime: stand-in VMs
            rec.state, rec.has_snapshot = VMState.FROZEN, True
            coord._restore_frozen(rec, resume_vm=False)
            self.assertEqual((rec.resume_pending, coord._mock_vm_rss_bytes.get(AGENT)), (True, None))
            coord.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((rec.resume_pending, rec.state), (False, VMState.HOT))
            self.assertEqual((coord.stats.unresumed_loads, coord.stats.resumes_sent, coord.stats.restores), (1, 1, 1))
            self.assertGreater(coord._mock_vm_rss_bytes[AGENT], 0)


if __name__ == "__main__":
    unittest.main()
