"""A density run goes on after a freeze that rolled back, and writes its row.

A cell of the SSD contention plan can hold the gate for so long that a merge
runs out of time twice and the freeze rolls back. The run of that cell must
still reach its end and give a row. Here the density harness runs on the
stand-in runtime with a mode whose every third freeze ends as a rollback of
the coordinator ends: the VM is gone, the agent is on its last committed
generation, the loss is counted and the error goes up to the reaper.

The coordinator's own rollback, with the real merge helper, is tested in
tests/test_freeze_crash_safe.py. A rollback of a real VM in a density run is
not tested here.
"""

from __future__ import annotations

import tempfile
import unittest
from typing import Any

from tests.test_mem_harness_common import MockRun
from tests.test_mem_harness_seam import ModeFiles

MODE_FILE = '''
import threading
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from benchmarks.mode_copack_loss import CopackLoss
from copack_agents.fc_coordinator import FreezeRolledBackError, VMState


@mh.register_mode
class LossRollback(CopackLoss):
    """Every 3rd freeze of the stand-in rolls back."""
    name = "loss_rollback"
    base = "V2_uffd_noswap"
    n = 0
    count = threading.Lock()

    def cell_setup(self):
        super().cell_setup()
        coord = self.coordinator
        mock_freeze = coord._mock_freeze

        def freeze(rec):
            with self.count:  # the stand-in's freezes can run side by side
                type(self).n += 1
                roll = self.n % 3 == 0
            if not roll:
                return mock_freeze(rec)
            # The VM is gone, and what its guest wrote since the last commit with it.
            coord._guests.pop(rec.agent_id, None)
            if not (rec.snap_dir / mem_modes.MOCK_META).exists():
                # No freeze of this VM has committed: its last generation is the golden state.
                mem_modes.MockGuest(rec.numeric_id, rec.mem_delta_path).save(
                    rec.snap_dir, rec.mem_delta_path, rec.dirty_bm_path)
            coord._mock_vm_rss_bytes.pop(rec.agent_id, None)
            coord._sync_mock_cgroup()
            with coord._lock:
                coord._drop_reservation_unlocked(rec)
                rec.state = VMState.FROZEN
                rec.needs_verify = True
            coord._note_state_lost(rec, "made up: the merge ran out of time twice")
            raise FreezeRolledBackError("made up: the merge ran out of time twice")

        coord._mock_freeze = freeze
        self._wrapped.append("_mock_freeze")
'''


class RollbackRowTest(unittest.TestCase):
    def run_with_rollbacks(self, *extra: str) -> tuple[MockRun, dict[str, Any]]:
        with ModeFiles(mode_loss_rollback=MODE_FILE), tempfile.TemporaryDirectory() as td:
            run = MockRun(td, *extra, modes=("loss_rollback",), max_vms=64).run()  # 512 MiB: VMs are parked
            rows = run.jsonl("density.jsonl")
            self.assertEqual(len(rows), 1, run.stdout[-1500:])
            self.assertEqual(rows[0]["hook_errors"], 0, rows[0].get("hook_first_error"))
            run.last_summary = run.summary()[-1]  # type: ignore[attr-defined]
            run.last_csv = run.csv_rows()[-1]  # type: ignore[attr-defined]
            return run, rows[0]

    def test_the_run_reaches_its_target_and_its_row_counts_the_rollbacks(self) -> None:
        run, row = self.run_with_rollbacks()
        self.assertEqual(run.rc, 0, run.stdout[-1500:])
        rollbacks = row["freeze_rollbacks"]
        self.assertGreaterEqual(rollbacks, 5)
        # A rollback is a failed freeze of the row, and the run went on after each one.
        self.assertEqual(row["freeze_failures"], rollbacks)
        self.assertGreater(row["freezes"], rollbacks)
        self.assertEqual((row["end_cause"], row["n_ok"], row["density"]), ("target_reached", 64, 64))
        self.assertTrue(row["status"].startswith("CAP_OK:64/64"), row["status"])
        self.assertEqual(int(run.last_csv["freeze_rollbacks"]), rollbacks)  # type: ignore[attr-defined]
        # The last check woke every VM, so each agent that lost state woke on its older generation.
        summary = run.last_summary["coordinator_summary"]  # type: ignore[attr-defined]
        self.assertEqual(summary["freeze_rollbacks"], rollbacks)
        self.assertGreaterEqual(summary["rollback_wakes"], 1)
        self.assertGreaterEqual(summary["agents_rolled_back"], 1)
        self.assertLessEqual(summary["rollback_wakes"], rollbacks)

    def test_with_the_full_check_the_run_fails_on_the_older_state_and_still_writes_its_row(self) -> None:
        # The host-side ledger of --verify-sweep full knows what each guest wrote
        # last. A guest that woke on an older generation does not agree with it.
        # Which freezes roll back depends on the order in which the stand-in's
        # freezes ran, so the run ends in one of two ways: at a re-wake of such a
        # guest during the ramp, or at the last sweep after the ramp reached its
        # target. In both the run fails, and its row is written and names the
        # rollbacks. Only that is asserted here.
        run, row = self.run_with_rollbacks("--verify-sweep", "full")
        self.assertEqual(run.rc, 1, run.stdout[-1500:])
        self.assertGreaterEqual(row["freeze_rollbacks"], 1)
        self.assertEqual(row["end_cause"], "sweep_failed")
        self.assertTrue(row["status"].startswith("DONE:"), row["status"])
        self.assertIn("mismatch", row["status"])


if __name__ == "__main__":
    unittest.main()
