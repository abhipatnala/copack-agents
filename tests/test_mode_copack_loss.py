"""The mode loss_kill_first: the loss window of a freeze in the row of a density run.

Three kinds of test. The columns from made-up entries. A run of the harness on
the stand-in runtime, where no freeze leaves a stamp. And the coordinator's own
freeze against tests/fake_firecracker.py and the real merge_diff, with the
mode's two readings around it.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import PAGE, SCRATCH, require_binaries, short_link  # noqa: E402
from test_freeze_time_stamps import freeze_by_reaper, running_vm  # noqa: E402

from benchmarks import mem_harness as mh  # noqa: E402
from benchmarks import mode_copack_loss as loss  # noqa: E402
from tests.test_mem_harness_common import MockRun  # noqa: E402
from tests.test_mem_harness_seam import ModeFiles  # noqa: E402

WINDOW_KEYS = ("loss_window_ms_p50", "loss_window_ms_p95", "loss_window_ms_max", "loss_window_not_exact_ms_max")
SLOT_KEYS = ("slot_mb_at_kill_p50", "slot_mb_at_kill_max", "slot_mb_at_durable_p50", "slot_mb_at_durable_max")

# A mode file for a test: the mode on another base, and a hook that leaves the
# entry that a real freeze of the coordinator leaves, made by the coordinator.
MODE_FILE = '''
import threading
import time
from pathlib import Path
from benchmarks import mem_harness as mh
from benchmarks.mode_copack_loss import CopackLoss


@mh.register_mode
class LossFullsnap(CopackLoss):
    name = "loss_fullsnap"
    base = "V2_fullsnap_noswap"


@mh.register_mode
class LossLive(CopackLoss):
    name = "loss_live"
    base = "S0_noswap_golden"


@mh.register_mode
class LossStamped(CopackLoss):
    """Every freeze leaves an entry. The 2nd does not commit, and the 3rd has a late stamp."""
    name = "loss_stamped"
    base = "V2_uffd_noswap"
    n = 0
    count = threading.Lock()

    def parked(self, vm):
        coord = self.coordinator
        rec = coord._agents[vm.name]
        with self.count:  # the stand-in's freezes can run side by side
            type(self).n += 1
            n = self.n
        slot = Path(coord.paths.diff_ring_path)
        timing = coord._freeze_timing_start(rec, slot, 1)
        timing["slot_bytes_at_kill"] = 8192 * n
        time.sleep(0.002)
        if n == 3:
            coord._freeze_timing_durable(rec, timing, {}, slot)
        elif n != 2:
            coord._freeze_timing_durable(rec, timing, {"commit_mono_ns": time.monotonic_ns(), "commit_synced": 1,
                                                       "slot_bytes_at_commit": 4096 * n}, slot)
        with coord._lock:
            coord.freeze_timings.append(timing)
'''


# The import above put the mode into the registry. Take it out again, so that
# the other tests of this process see the registry that they would see alone.
mh.MODE_HOOKS.pop(loss.CopackLoss.name, None)


@contextlib.contextmanager
def real_mode_files() -> Iterator[None]:
    """The mode files of benchmarks/ itself, found by their names as in a run, and forgotten after."""
    with mock.patch.object(mh, "_mode_files_loaded", False), mock.patch.dict(mh.MODE_HOOKS), \
            mock.patch.dict(mh._mode_file_errors), mock.patch.dict(mh._mode_name_clashes):
        yield


def tearDownModule() -> None:
    SCRATCH.finish()


def entry(kill_s: float, window_ms: float | None, exact: bool = True, at_kill: int = 2 * PAGE) -> dict[str, Any]:
    kill = int(kill_s * 1e9)
    done = window_ms is not None
    return {
        "agent_id": "a0001", "gen": 2, "order": "kill_first", "kill_mono_ns": kill,
        "durable_mono_ns": kill + int(window_ms * 1e6) if done else 0, "durable_exact": bool(done and exact),
        "loss_window_ms": window_ms, "slot_bytes_at_kill": at_kill,
        "slot_bytes_at_durable": at_kill if done else 0, "committed": done,
    }


class WindowColumnsTest(unittest.TestCase):
    def test_no_freeze_in_the_run(self) -> None:
        row = loss.window_columns([], 0, False)
        self.assertEqual((row["freeze_order"], row["freezes_timed"], row["freezes_untimed"]), ("not_observed", 0, 0))
        for key in (*WINDOW_KEYS, *SLOT_KEYS, "freezes_per_s", "freezes_per_s_peak"):
            self.assertIsNone(row[key], key)  # no freeze: no number, and never 0

    def test_every_freeze_failed(self) -> None:
        row = loss.window_columns([entry(1.0, None), entry(1.5, None, at_kill=4 * PAGE), entry(2.0, None)], 5, False)
        self.assertEqual((row["freezes_timed"], row["freezes_untimed"], row["freezes_not_committed"]), (3, 2, 3))
        self.assertEqual((row["freezes_in_window"], row["freezes_stamp_not_exact"]), (0, 0))
        for key in (*WINDOW_KEYS, "slot_mb_at_durable_p50", "slot_mb_at_durable_max"):
            self.assertIsNone(row[key], key)  # nothing was committed: no window and no size at a commit
        # What the freezes held at the kill is known, and so is the order.
        self.assertEqual((row["freeze_order"], row["slot_mb_at_kill_p50"], row["slot_mb_at_kill_max"]),
                         ("kill_first", 0.008, 0.016))
        self.assertEqual((row["freezes_per_s"], row["freezes_per_s_peak"]), (2.0, 2))

    def test_one_stamp_that_is_not_exact_among_exact_ones(self) -> None:
        entries = [entry(1.0, 10.0), entry(2.0, 20.0), entry(3.0, 500.0, exact=False), entry(4.0, 30.0)]
        row = loss.window_columns(entries, 4, False)
        self.assertEqual((row["freezes_timed"], row["freezes_not_committed"], row["freezes_stamp_not_exact"],
                          row["freezes_in_window"]), (4, 0, 1, 3))
        # The late stamp is in none of the three, and it is reported apart.
        self.assertEqual((row["loss_window_ms_p50"], row["loss_window_ms_p95"], row["loss_window_ms_max"]),
                         (20.0, 30.0, 30.0))
        self.assertEqual(row["loss_window_not_exact_ms_max"], 500.0)
        self.assertEqual((row["freezes_per_s"], row["freezes_per_s_peak"]), (1.0, 1))

    def test_only_late_stamps_give_no_window(self) -> None:
        row = loss.window_columns([entry(1.0, 40.0, exact=False)], 1, False)
        self.assertEqual((row["freezes_in_window"], row["freezes_stamp_not_exact"]), (0, 1))
        self.assertEqual([row[k] for k in WINDOW_KEYS], [None, None, None, 40.0])
        self.assertIsNone(row["freezes_per_s"])  # one kill has no span
        self.assertEqual(row["freezes_per_s_peak"], 1)

    def test_two_orders_and_a_full_list_are_named(self) -> None:
        other = dict(entry(2.0, 5.0), order="durable_first")
        row = loss.window_columns([entry(1.0, 10.0), other], 2, True)
        self.assertEqual((row["freeze_order"], row["freeze_entries_full"]), ("mixed", 1))

    def test_the_busiest_second(self) -> None:
        kills = [0.0, 0.1, 0.2, 0.95, 1.05, 5.0]
        row = loss.window_columns([entry(10.0 + t, 1.0) for t in kills], 6, False)
        self.assertEqual((row["freezes_per_s"], row["freezes_per_s_peak"]), (1.0, 4))


class ChargeTest(unittest.TestCase):
    INFO = ("22 1 8:1 / / rw - ext4 /dev/root rw\n"
            "30 22 0:25 / /dev/shm rw,nosuid - tmpfs tmpfs rw\n"
            "31 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"
            "32 22 8:2 / /mnt/nvme rw - xfs /dev/md0 rw\n")

    def test_the_mount_of_a_path(self) -> None:
        self.assertEqual(loss.mount_of(Path("/dev/shm"), self.INFO), ("/dev/shm", "tmpfs"))
        self.assertEqual(loss.mount_of(Path("/mnt/nvme/coloc"), self.INFO), ("/mnt/nvme", "xfs"))
        self.assertEqual(loss.mount_of(Path("/dev/shmx"), self.INFO), ("/", "ext4"))
        self.assertEqual(loss.mount_of(Path("/sys/fs/cgroup/a/b"), self.INFO, "cgroup2"), ("/sys/fs/cgroup", "cgroup2"))
        self.assertEqual(loss.mount_of(Path("/mnt/nvme"), self.INFO, "cgroup2"), ("", "unknown"))
        self.assertEqual(loss.mount_of(Path("/x"), ""), ("", "unknown"))

    def test_the_cgroup_of_a_process(self) -> None:
        self.assertEqual(loss.cgroup_of("1:name=systemd:/x\n0::/copack/bench\n"), "/copack/bench")
        self.assertEqual(loss.cgroup_of("5:memory:/x\n"), "")

    def test_the_answer_needs_all_three_readings(self) -> None:
        verdict = loss.charge_verdict
        self.assertEqual(verdict("tmpfs", 4, 4, [1.0, 0.9, 1.1])[0], "sandbox_cgroup")
        self.assertEqual(verdict("tmpfs", 4, 3, [1.0])[0], "not_sandbox_cgroup")   # a VM outside
        # shmem did not rise with the slot: that is not shown, and it is not shown to be elsewhere
        self.assertEqual(verdict("tmpfs", 4, 4, [0.0, 0.1, 0.9]), ("not_observed", "shmem rose by 0.10 of the slot's size, below 0.5"))
        self.assertEqual(verdict("xfs", 4, 4, [1.0])[0], "not_observed")
        self.assertEqual(verdict("tmpfs", 0, 0, [1.0])[0], "not_observed")
        self.assertEqual(verdict("tmpfs", 4, 4, [])[0], "not_observed")
        self.assertEqual(verdict("unknown", 0, 0, [])[0], "not_observed")


class HarnessRowTest(unittest.TestCase):
    """Runs of the density harness on the stand-in runtime."""

    def row_of(self, td: str, mode: str, max_vms: int = 64) -> dict[str, Any]:
        run = MockRun(td, modes=(mode,), max_vms=max_vms).run()  # 512 MiB: VMs are parked
        self.assertEqual(run.rc, 0, run.stdout[-1500:])
        row = run.jsonl("density.jsonl")[0]
        self.assertEqual((row["mode"], row["hook_errors"]), (mode, 0), row.get("hook_first_error"))
        return row

    def assert_no_window(self, row: dict[str, Any]) -> None:
        self.assertEqual((row["freeze_order"], row["freezes_timed"]), ("not_observed", 0))
        for key in (*WINDOW_KEYS, *SLOT_KEYS, "freezes_per_s", "freezes_per_s_peak"):
            self.assertIn(key, row)
            self.assertIsNone(row[key], key)
        self.assertEqual(row["slot_charged"], "not_observed")

    def test_the_stand_in_runtime_leaves_no_window(self) -> None:
        with real_mode_files(), tempfile.TemporaryDirectory() as td:
            row = self.row_of(td, "loss_kill_first")
        self.assertEqual(row["mode_base"], "V2_uffd_noswap")
        self.assertGreater(row["freezes"], 0)  # the stand-in froze VMs, and none has a stamp
        self.assertEqual(row["freezes_untimed"], row["freezes"] + row["freeze_failures"])
        self.assert_no_window(row)
        self.assertEqual((row["slot_writers_read"], row["slot_shmem_reads"]), (0, 0))

    def test_a_style_with_its_own_freeze_leaves_no_window(self) -> None:
        with ModeFiles(mode_loss_cases=MODE_FILE), tempfile.TemporaryDirectory() as td:
            row = self.row_of(td, "loss_fullsnap")
        self.assertGreater(row["freezes"], 0)
        self.assertEqual(row["freezes_untimed"], row["freezes"] + row["freeze_failures"])
        self.assert_no_window(row)

    def test_a_live_baseline_has_no_freeze_at_all(self) -> None:
        with ModeFiles(mode_loss_cases=MODE_FILE), tempfile.TemporaryDirectory() as td:
            row = self.row_of(td, "loss_live", max_vms=8)
        self.assertEqual(row["freezes_untimed"], 0)
        self.assert_no_window(row)

    def test_the_coordinators_entries_reach_the_row(self) -> None:
        with ModeFiles(mode_loss_cases=MODE_FILE), tempfile.TemporaryDirectory() as td:
            row = self.row_of(td, "loss_stamped")
        n = row["freezes"]
        self.assertGreaterEqual(n, 4)
        self.assertEqual((row["freeze_order"], row["freezes_timed"], row["freezes_untimed"]), ("kill_first", n, 0))
        self.assertEqual((row["freezes_not_committed"], row["freezes_stamp_not_exact"], row["freezes_in_window"]),
                         (1, 1, n - 2))
        self.assertGreaterEqual(row["loss_window_ms_p50"], 2.0)  # the hook waits 2 ms before its commit stamp
        self.assertGreaterEqual(row["loss_window_ms_max"], row["loss_window_ms_p95"])
        self.assertGreaterEqual(row["loss_window_not_exact_ms_max"], 2.0)
        self.assertEqual(row["slot_mb_at_kill_max"], round(8192 * n / mh.MIB, 3))
        self.assertEqual(row["slot_mb_at_durable_max"], round(4096 * n / mh.MIB, 3))
        self.assertGreater(row["freezes_per_s"], 0)

    def test_the_cells_command_line_passes_the_parser(self) -> None:
        with real_mode_files(), tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--check-only", "--fd-limit", "65536", modes=("loss_kill_first",), max_vms=512,
                          memory_max_mb=5120).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertIn("every check passed", run.stdout)


class RealFreezeTest(unittest.TestCase):
    """The coordinator's own freeze of a fake VM, with the mode's readings around it."""

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def freeze_with_mode(self, name: str, vm_cgroup: str) -> tuple[dict[str, object], dict[str, Any], bool]:
        with SCRATCH.case(name) as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                # The harness's coordinator has these two members; the fixture's has not.
                coord.times, coord.freeze_failures = mh.StepTimes(), 0
                slot = Path(coord.paths.diff_ring_path)
                sandbox = (d / "cgroupfs" / "copack" / "bench").resolve()
                sandbox.mkdir(parents=True)
                # A /proc of the test: the slot's folder is a tmpfs, the cgroup tree is at
                # d/cgroupfs, and the VM process is in `vm_cgroup`.
                proc = d / "proc"
                (proc / "self").mkdir(parents=True)
                (proc / str(rec.fc_pid)).mkdir()
                (proc / "self" / "mountinfo").write_text(
                    "22 1 8:1 / / rw - ext4 /dev/root rw\n"
                    f"30 22 0:25 / {slot.parent.resolve()} rw - tmpfs tmpfs rw\n"
                    f"31 22 0:26 / {sandbox.parent.parent} rw - cgroup2 cgroup2 rw\n", encoding="utf-8")
                (proc / str(rec.fc_pid) / "cgroup").write_text(f"0::{vm_cgroup}\n", encoding="utf-8")
                mode = loss.CopackLoss(sandbox, "firecracker")
                mode.proc, mode.coordinator = proc, coord
                # A cgroup that is charged the slot: its shmem is the slot's size.
                mode._shmem = lambda: os.stat(slot).st_blocks * 512 if slot.exists() else 0  # type: ignore[method-assign]
                mode.cell_setup()
                self.assertEqual(sorted(k for k in vars(coord) if k in ("_freeze_vm", "_fc_ok")), ["_fc_ok", "_freeze_vm"])
                ok, _before, _after = freeze_by_reaper(fx)
                coord.times.add_freeze(1.0, 0)  # the harness counts the freeze that it saw
                row = mode.columns()
                mode.cell_teardown()
                self.assertEqual([k for k in vars(coord) if k in ("_freeze_vm", "_fc_ok")], [])
                return row, dict(coord.freeze_timings[0]), ok
            finally:
                fx.close()

    def test_a_real_freeze_gives_the_window_and_the_slots_charge(self) -> None:
        row, t, ok = self.freeze_with_mode("loss_real", "/copack/bench")
        print(f"RESULT row of one freeze: window {row['loss_window_ms_p50']} ms, slot {row['slot_mb_at_kill_max']} MiB "
              f"at the kill, charged: {row['slot_charged']} ({row['slot_charged_why']})", file=sys.stderr)
        self.assertTrue(ok, "the freeze went through the mode's two calls")
        self.assertTrue(t["durable_exact"])
        self.assertEqual((row["freeze_order"], row["freezes_timed"], row["freezes_untimed"], row["freezes_in_window"]),
                         ("kill_first", 1, 0, 1))
        self.assertEqual(row["loss_window_ms_p50"], round(t["loss_window_ms"], 3))
        self.assertGreater(row["loss_window_ms_p50"], 0)
        self.assertEqual(row["slot_mb_at_kill_max"], round(t["slot_bytes_at_kill"] / mh.MIB, 3))
        self.assertEqual(row["slot_mb_at_durable_max"], round(t["slot_bytes_at_durable"] / mh.MIB, 3))
        self.assertEqual((row["slot_fs"], row["slot_writers_read"], row["slot_writers_in_sandbox"]), ("tmpfs", 1, 1))
        self.assertEqual((row["slot_shmem_reads"], row["slot_shmem_rise_ratio_p50"]), (1, 1.0))
        self.assertEqual(row["slot_charged"], "sandbox_cgroup")

    def test_a_vm_outside_the_sandbox_cgroup_is_named(self) -> None:
        row, _t, ok = self.freeze_with_mode("loss_outside", "/system.slice/other")
        self.assertTrue(ok)
        self.assertEqual((row["slot_writers_read"], row["slot_writers_in_sandbox"]), (1, 0))
        self.assertEqual(row["slot_charged"], "not_sandbox_cgroup")


if __name__ == "__main__":
    unittest.main()
