"""Host-side integrity ledger and a full sweep of every VM (mock runtime)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from tests.test_mem_harness_common import MockRun

PAGE = mem_modes.PAGE


class LedgerUnitTest(unittest.TestCase):
    def test_calib_c_ledger_follows_the_generation(self) -> None:
        led = mh.IntegrityLedger("calib_c")
        led.record(3, 4, "OK 2 9344")
        self.assertEqual(led.check(3, "OK 9344 9344 4", "STATS pages=1 ever_dirty=9344 gen=2 agent=4"), "")
        # An older snapshot: the guest's own check passes, its generation is old.
        self.assertIn("generation 1", led.check(3, "OK 9344 9344 4", "STATS pages=1 ever_dirty=9344 gen=1 agent=4"))
        self.assertIn("agent id 5", led.check(3, "OK 9344 9344 5", "STATS gen=2"))
        self.assertIn("ever-dirty", led.check(3, "OK 9000 9000 4", "STATS gen=2"))
        self.assertIn("no generation", led.check(3, "OK 9344 9344 4", "ERR unknown"))
        self.assertIn("guest check failed", led.check(3, "FAIL 17", ""))
        self.assertEqual(led.check(9, "OK 1 1 10", ""), "no ledger entry")
        with self.assertRaises(mh.LedgerMismatch):
            led.record(3, 4, "ERR bad_touch")

    def test_py_ledger_counts_entries_and_compares_the_digest(self) -> None:
        led = mh.IntegrityLedger("py314")
        led.record(0, 1, "OK aid=1 entries=62 rss=125.0", "OK digest=aa entries=62 mut=0")
        led.record(0, 1, "OK mut=2 rss=125.0", "OK digest=bb entries=64 mut=2")
        self.assertEqual(led.entries[0].entries, 64)
        self.assertEqual(led.check(0, "OK verified=64 aid=1 rss=1", "OK digest=bb"), "")
        self.assertIn("verified 62", led.check(0, "OK verified=62 aid=1 rss=1", "OK digest=bb"))
        self.assertIn("digest aa", led.check(0, "OK verified=64 aid=1 rss=1", "OK digest=aa"))

    def test_py_ledger_without_digest_support(self) -> None:
        # A guest image built before DIGEST existed answers ERR; the ledger then checks counts only.
        led = mh.IntegrityLedger("py314")
        led.record(0, 1, "OK aid=1 entries=62 rss=125.0", "ERR unknown:DIGEST 1")
        self.assertEqual(led.entries[0].digest, "")
        self.assertEqual(led.check(0, "OK verified=62 aid=1 rss=1", "ERR unknown:DIGEST 1"), "")

    def test_classify(self) -> None:
        self.assertEqual(mh.classify_sweep_error(mh.LedgerMismatch("x")), "mismatch")
        self.assertEqual(mh.classify_sweep_error(RuntimeError("VERIFY failed on a0001: FAIL 3")), "mismatch")
        self.assertEqual(mh.classify_sweep_error(mem_modes.VMDead("gone")), "dead")
        self.assertEqual(mh.classify_sweep_error(RuntimeError("Agent a1 is in ERROR state after a failed freeze")), "dead")
        self.assertEqual(mh.classify_sweep_error(TimeoutError("stayed BUSY")), "error")


class MockGuestTest(unittest.TestCase):
    def test_pages_survive_a_freeze_and_a_corrupt_page_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td)
            delta, bm = snap / "mem.delta", snap / "dirty.bm"
            g = mem_modes.MockGuest(5, delta)
            g.handle("TOUCH 36.5 uniform 10004 0")
            g.save(snap, delta, bm)
            g2 = mem_modes.MockGuest.load(snap, delta)
            self.assertEqual(g2.handle("VERIFY_DIRTY").split()[0], "OK")
            idx = sorted(g2.page_gen)[3]
            with delta.open("r+b") as f:
                f.seek(idx * PAGE + 100)
                f.write(b"\xff")
            self.assertEqual(g2.handle("VERIFY_DIRTY"), f"FAIL {idx}")


def full_run(td: str, **kw: object) -> MockRun:
    return MockRun(td, "--verify-sweep", "full", **kw)  # type: ignore[arg-type]


def ledger_lines(run: MockRun) -> list[dict[str, object]]:
    return run.jsonl("density-ledger.jsonl")


class MockSweepTest(unittest.TestCase):
    def test_full_sweep_reports_every_vm(self) -> None:
        for workload in ("calib_c", "py314"):
            with self.subTest(workload=workload), tempfile.TemporaryDirectory() as td:
                run = full_run(td, max_vms=48, workload=workload).run()
                self.assertEqual(run.rc, 0)
                lines = ledger_lines(run)
                self.assertEqual(sorted(int(x["vm"]) for x in lines), list(range(48)))
                self.assertEqual({x["result"] for x in lines}, {"ok"})
                last = run.csv_rows()[-1]
                self.assertEqual(last["status"], "CAP_OK:48/48")
                self.assertEqual((last["sweep_total"], last["sweep_ok"]), ("48", "48"))
                row = run.jsonl("density.jsonl")[0]
                self.assertEqual(row["sweep_ok"], 48)
                # The cap makes the reaper freeze VMs, so the sweep thaws real deltas.
                self.assertGreater(row["frozen_vms"] + int(run.summary()[0]["coordinator_summary"]["restores"]), 0)

    def test_sample_mode_is_the_old_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, max_vms=48).run()
            # With fewer VMs than the sample of 100, the target is the VM count.
            self.assertEqual(run.csv_rows()[-1]["status"], "CAP_OK:48/48")
            self.assertEqual(ledger_lines(run), [])
            self.assertEqual(run.csv_rows()[-1]["sweep_total"], "0")

    def _corrupt_after_ramp(self, td: str, how: str, workload: str = "calib_c") -> MockRun:
        """Run to the cap, then damage one frozen VM just before the sweep."""
        run = full_run(td, max_vms=48, workload=workload)
        victim: dict[str, int] = {}

        def hook(coord: object, base: object) -> None:
            assert isinstance(coord, mem_modes.HarnessCoordinator)
            frozen = sorted(a for a, r in coord._agents.items() if r.state.value == "FROZEN")
            aid = frozen[0]
            rec = coord._agents[aid]
            victim["vm"] = int(aid[1:])
            if how == "page":
                meta = json.loads((rec.snap_dir / mem_modes.MOCK_META).read_text())
                idx = int(sorted(meta["page_gen"], key=int)[0])
                with rec.mem_delta_path.open("r+b") as f:
                    f.seek(idx * PAGE + 7)
                    f.write(b"\x00\x01")
            elif how == "die":
                rec.state = rec.state.ERROR

        victim_old: dict[str, Path] = {}
        real_freeze = mem_modes.HarnessCoordinator._freeze_vm

        def freeze_and_keep(self: mem_modes.HarnessCoordinator, rec: object) -> None:
            """Keep a copy of the first frozen snapshot of every VM."""
            real_freeze(self, rec)  # type: ignore[arg-type]
            aid = rec.agent_id  # type: ignore[attr-defined]
            if f"{aid}:meta" not in victim_old:
                keep = Path(td) / "keep" / aid
                keep.mkdir(parents=True)
                victim_old[f"{aid}:meta"] = Path(shutil.copy(rec.snap_dir / mem_modes.MOCK_META, keep))  # type: ignore[attr-defined]
                victim_old[f"{aid}:delta"] = Path(shutil.copy(rec.mem_delta_path, keep))  # type: ignore[attr-defined]

        def hook_rollback(coord: object, base: object) -> None:
            assert isinstance(coord, mem_modes.HarnessCoordinator)
            # A VM frozen more than once whose state changed since its first freeze.
            for aid, rec in sorted(coord._agents.items()):
                if rec.state.value != "FROZEN" or f"{aid}:meta" not in victim_old:
                    continue
                old = json.loads(victim_old[f"{aid}:meta"].read_text())
                new = json.loads((rec.snap_dir / mem_modes.MOCK_META).read_text())
                if old["gen"] != new["gen"]:
                    shutil.copy(victim_old[f"{aid}:meta"], rec.snap_dir / mem_modes.MOCK_META)
                    shutil.copy(victim_old[f"{aid}:delta"], rec.mem_delta_path)
                    victim["vm"] = int(aid[1:])
                    return
            raise AssertionError("no VM was frozen twice with a change between")

        freeze = freeze_and_keep if how == "rollback" else real_freeze
        with mock.patch.object(mem_modes.HarnessCoordinator, "_freeze_vm", freeze), \
                mock.patch.object(density_stress, "_SWEEP_HOOK", hook_rollback if how == "rollback" else hook):
            run.run()
        run.victim = victim["vm"]  # type: ignore[attr-defined]
        return run

    def test_a_corrupted_page_is_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = self._corrupt_after_ramp(td, "page")
            lines = {int(x["vm"]): x for x in ledger_lines(run)}
            self.assertEqual(len(lines), 48)
            bad = [vm for vm, x in lines.items() if x["result"] != "ok"]
            self.assertEqual(bad, [run.victim])  # type: ignore[attr-defined]
            self.assertEqual(lines[run.victim]["result"], "mismatch")  # type: ignore[attr-defined]
            last = run.csv_rows()[-1]
            self.assertTrue(last["status"].startswith("DONE:Sweep 47/48 ok, 1 mismatch"), last["status"])

    def test_a_consistent_rollback_is_caught_by_the_ledger_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = self._corrupt_after_ramp(td, "rollback")
            lines = {int(x["vm"]): x for x in ledger_lines(run)}
            vm = run.victim  # type: ignore[attr-defined]
            self.assertEqual([v for v, x in lines.items() if x["result"] != "ok"], [vm])
            self.assertEqual(lines[vm]["result"], "mismatch")
            # The guest's own VERIFY_DIRTY passed (the old state is self-consistent);
            # only the host's record shows that pages and generation went back.
            self.assertIn("ledger mismatch", str(lines[vm]["reason"]))

    def test_a_vm_that_dies_before_the_sweep_is_counted_and_the_sweep_goes_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = self._corrupt_after_ramp(td, "die")
            lines = {int(x["vm"]): x for x in ledger_lines(run)}
            self.assertEqual(len(lines), 48)
            self.assertEqual(lines[run.victim]["result"], "dead")  # type: ignore[attr-defined]
            self.assertEqual(run.csv_rows()[-1]["sweep_dead"], "1")
            self.assertEqual(run.csv_rows()[-1]["sweep_ok"], "47")

    def test_a_vm_that_dies_during_the_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = full_run(td, max_vms=16)
            real = mem_modes.HarnessCoordinator.run_guest_cmd
            calls = {"n": 0}

            def dying(self: mem_modes.HarnessCoordinator, aid: str, cmd: str, timeout_s: float = 60.0) -> str:
                if cmd == "VERIFY_DIRTY" and aid == "a0005":
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise mem_modes.VMDead("mock guest a0005 died")
                return real(self, aid, cmd, timeout_s)

            with mock.patch.object(mem_modes.HarnessCoordinator, "run_guest_cmd", dying), \
                    mock.patch.object(density_stress, "_SWEEP_HOOK", lambda c, b: None):
                # No re-wake happens during a 16-VM ramp, so the first VERIFY of a0005 is the sweep's.
                run.run()
            lines = {int(x["vm"]): x for x in ledger_lines(run)}
            self.assertEqual(len(lines), 16)
            self.assertEqual(lines[5]["result"], "dead")
            self.assertEqual(sum(1 for x in lines.values() if x["result"] == "ok"), 15)

    def test_baseline_mode_sweep_and_a_dead_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = full_run(td, max_vms=24, modes=("S2_swap_32g_golden",))

            def kill_one(coord: object, base: object) -> None:
                assert isinstance(base, mem_modes.MockBaselineRunner)
                base.kill(7)

            with mock.patch.object(density_stress, "_SWEEP_HOOK", kill_one):
                run.run()
            lines = {int(x["vm"]): x for x in ledger_lines(run)}
            self.assertEqual(len(lines), 24)
            self.assertEqual(lines[7]["result"], "dead")
            self.assertEqual(run.csv_rows()[-1]["swap_max_mb"], "32768")

    def test_one_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = full_run(td, max_vms=1).run()
            self.assertEqual(run.csv_rows()[-1]["status"], "CAP_OK:1/1")
            self.assertEqual(len(ledger_lines(run)), 1)


if __name__ == "__main__":
    unittest.main()
