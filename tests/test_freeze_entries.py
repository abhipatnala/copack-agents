"""One entry for each freeze: the exit stamp, the helper's own split, and the entry as a record.

The coordinator's own freeze runs against tests/fake_firecracker.py and the real merge_diff.
An entry has the stamp of the kill that was sent, a stamp taken when both processes of the VM
were gone, and merge_diff's stamp of the durable commit. Between the last two, merge_diff
reports its own split. `FCCoordinator.freeze_entries` gives the entries as records that a
harness writes as one JSON line each. The keys that an entry had before these come first
and are as they were.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import PAGE, SCRATCH, LimitedTest, image, require_binaries, short_link, write_gate  # noqa: E402
from test_freeze_crash_safe import AGENT, new_snapshot  # noqa: E402
from test_freeze_time_stamps import GEN1, GEN2, freeze_by_reaper, running_vm  # noqa: E402
from test_resume_vm_keyword import N, Fixture  # noqa: E402

from benchmarks import mem_harness as mh  # noqa: E402
from copack_agents.fc_coordinator import VMState  # noqa: E402
from benchmarks import mode_copack_loss as loss  # noqa: E402

# The import above put the mode into the registry. Take it out again, so that
# the other tests of this process see the registry that they would see alone.
mh.MODE_HOOKS.pop(loss.CopackLoss.name, None)

# What an entry, the coordinator's summary and the mode's row held before the exit stamp
# existed, in their order. A reader of these must find them where they were.
OLD_ENTRY_KEYS = ["agent_id", "gen", "order", "kill_mono_ns", "durable_mono_ns", "durable_exact", "loss_window_ms",
                  "slot_bytes_at_kill", "slot_bytes_at_durable", "committed"]
OLD_SUMMARY_KEYS = ["freeze_order", "freezes_timed", "freezes_not_committed", "loss_window_ms_p50",
                    "loss_window_ms_p95", "loss_window_ms_max", "slot_mb_at_kill_max", "slot_mb_at_durable_max"]
OLD_ROW_KEYS = ["freeze_order", "freezes_timed", "freezes_untimed", "freezes_not_committed", "freezes_stamp_not_exact",
                "freezes_in_window", "freeze_entries_full", "loss_window_ms_p50", "loss_window_ms_p95",
                "loss_window_ms_max", "loss_window_not_exact_ms_max", "slot_mb_at_kill_p50", "slot_mb_at_kill_max",
                "slot_mb_at_durable_p50", "slot_mb_at_durable_max", "freezes_per_s", "freezes_per_s_peak",
                "slot_fs", "slot_writers_read", "slot_writers_in_sandbox", "slot_shmem_reads",
                "slot_shmem_rise_mb_p50", "slot_shmem_rise_ratio_p50", "slot_charged", "slot_charged_why"]
EXIT_KEYS = ["exit_window_ms_p50", "exit_window_ms_p95", "exit_window_ms_max"]
SPLIT_KEYS = ("scan_ms", "prepare_sync_ms", "commit_ms", "apply_ms", "io_gate_yields", "extents", "chunks",
              "merged_mb", "journal_mb")
# merge_diff prints each part of its split in whole microseconds, rounded down.
SPLIT_SLACK_MS = 0.004


def tearDownModule() -> None:
    SCRATCH.finish()


def helper_that_dies(d: Path, real: str, kills: int) -> tuple[str, Path]:
    """A stand-in for bin/merge_diff: its first `kills` merge runs end by SIGKILL after their
    first write, the later ones are the real helper. A recovery run is always the real one."""
    count = d / "merge-runs"
    path = d / "merge_diff_dies"
    path.write_text(
        "#!/bin/sh\n"
        f'for a in "$@"; do [ "$a" = "--recover" ] && exec "{real}" "$@"; done\n'
        f'n=$(cat "{count}" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "{count}"\n'
        f'if [ $n -le {kills} ]; then COPACK_FAULT_KILL_AT=2 exec "{real}" "$@"; fi\n'
        f'exec "{real}" "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return str(path), count


class FreezeEntries(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_the_order_of_the_stamps(self) -> None:
        with SCRATCH.case("entries_order") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                vm, pager = rec.fc_proc, rec.uffd_proc
                ok, before, after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                entries = coord.freeze_entries()
                self.assertEqual(len(entries), 1)
                e = entries[0]
                print(f"RESULT entry of a freeze: kill to commit {e['loss_window_ms']:.3f} ms, exit to commit "
                      f"{e['exit_window_ms']:.3f} ms, exit_exact={e['exit_exact']}, helper runs={e['helper_runs']}",
                      file=sys.stderr)
                # The exit stamp is taken when the VM process and its pager are both gone.
                self.assertIsNotNone(vm.poll(), "the VM process is gone")
                self.assertIsNotNone(pager.poll(), "the pager is gone")
                self.assertTrue(e["exit_exact"])
                print("EXAMPLE " + json.dumps({"schema": loss.FREEZES_SCHEMA, "run_id": "<run id>", **e}), file=sys.stderr)
                self.assertTrue(before <= e["chosen_mono_ns"] <= e["slot_locked_mono_ns"] <= e["kill_mono_ns"]
                                <= e["exit_mono_ns"] <= e["helper_start_mono_ns"] <= e["durable_mono_ns"] <= after,
                                "chosen, slot held, kill sent, both processes gone, the helper's start, the commit")
                self.assertAlmostEqual(e["slot_wait_ms"], (e["slot_locked_mono_ns"] - e["chosen_mono_ns"]) / 1e6)
                self.assertAlmostEqual(e["exit_window_ms"], (e["durable_mono_ns"] - e["exit_mono_ns"]) / 1e6)
                self.assertGreater(e["exit_window_ms"], 0)
                self.assertLessEqual(e["exit_window_ms"], e["loss_window_ms"], "the window from the exit is the shorter one")
                self.assertEqual((e["seq"], e["helper_runs"], e["io_gate_yields"], e["rolled_back"]), (1, 1, 0, False))
                # The freeze's end comes after its commit, and its whole time runs from the choice.
                self.assertTrue(e["durable_mono_ns"] <= e["end_mono_ns"] <= after)
                self.assertAlmostEqual(e["freeze_wall_ms"], (e["end_mono_ns"] - e["chosen_mono_ns"]) / 1e6)
                self.assertEqual((e["extents"], e["chunks"]), (1, 1), "pages 6 and 7: one run of data, one piece")
                self.assertEqual(rec.freeze_exit_ns, e["exit_mono_ns"])
                # The keys that an entry had before are the first ones, in their order, with their values.
                self.assertEqual(list(e)[:len(OLD_ENTRY_KEYS)], OLD_ENTRY_KEYS)
                self.assertEqual((e["agent_id"], e["gen"], e["order"], e["committed"], e["durable_exact"]),
                                 (AGENT, 2, "kill_first", True, True))
                self.assertAlmostEqual(e["loss_window_ms"], (e["durable_mono_ns"] - e["kill_mono_ns"]) / 1e6)
                # A record is one JSON line, and it is a copy: a reader cannot change the coordinator's own.
                line = json.dumps(e)
                self.assertNotIn("\n", line)
                self.assertEqual(json.loads(line), e)
                e["gen"] = -1
                self.assertEqual(coord.freeze_entries()[0]["gen"], 2)
                self.assertEqual(coord.freeze_entries(after_seq=1), [])
                # The summary: what it had, where it was, and the window from the exit after it.
                row = coord.loss_window_summary()
                self.assertEqual(list(row), OLD_SUMMARY_KEYS + EXIT_KEYS)
                first = coord.freeze_entries()[0]
                self.assertEqual([row[k] for k in EXIT_KEYS], [first["exit_window_ms"]] * 3)
                self.assertEqual((row["loss_window_ms_p50"], row["freezes_timed"]), (first["loss_window_ms"], 1))

                # A second freeze of the same agent is the entry with the next number.
                coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(fx.out.read_bytes(), image(N, 1, GEN2), "the wake is on the generation of the freeze")
                coord.release_after_turn(AGENT)
                ok, _before, _after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                newer = coord.freeze_entries(after_seq=1)
                self.assertEqual([(x["seq"], x["gen"]) for x in newer], [(2, 3)])
                self.assertEqual([x["seq"] for x in coord.freeze_entries()], [1, 2])
                self.assertGreaterEqual(newer[0]["kill_mono_ns"], first["durable_mono_ns"])
            finally:
                fx.close()

    def test_an_entry_with_no_commit(self) -> None:
        with SCRATCH.case("entries_failed") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                bad = d / "failing_merge.sh"
                bad.write_text('#!/bin/sh\necho "disk on fire" >&2\nexit 1\n')
                bad.chmod(0o755)
                good, coord.merge_bin = coord.merge_bin, str(bad)
                ok, before, after = freeze_by_reaper(fx)
                coord.merge_bin = good
                self.assertFalse(ok)
                (e,) = coord.freeze_entries()
                print(f"RESULT entry with no commit: exit stamp set={e['exit_mono_ns'] > 0}, exit_exact={e['exit_exact']}, "
                      f"exit_window={e['exit_window_ms']}, helper runs={e['helper_runs']}, committed={e['committed']}",
                      file=sys.stderr)
                # The VM was ended, and that has its stamps. Nothing was committed, so no window has an end.
                self.assertTrue(before <= e["kill_mono_ns"] <= e["exit_mono_ns"] <= after)
                self.assertTrue(e["exit_exact"])
                self.assertEqual((e["committed"], e["durable_mono_ns"], e["loss_window_ms"], e["exit_window_ms"]),
                                 (False, 0, None, None))
                self.assertEqual((e["helper_runs"], e["helper_start_mono_ns"]), (2, 0), "the merge and its one more try")
                self.assertIs(e["rolled_back"], True)
                self.assertTrue(e["exit_mono_ns"] <= e["end_mono_ns"] <= after)
                self.assertAlmostEqual(e["freeze_wall_ms"], (e["end_mono_ns"] - e["chosen_mono_ns"]) / 1e6)
                for key in SPLIT_KEYS:
                    self.assertIsNone(e[key], key)  # no run of the helper reached a commit: no split
                self.assertEqual(json.loads(json.dumps(e)), e)
                row = coord.loss_window_summary()
                self.assertEqual((row["freezes_timed"], row["freezes_not_committed"]), (1, 1))
                self.assertEqual([row[k] for k in EXIT_KEYS], [None, None, None])
                self.assertEqual(loss.exit_window_columns([e]),
                                 {**dict.fromkeys(EXIT_KEYS), "freezes_in_exit_window": 0})
                # The state of that turn is lost, as before, and the wake says so.
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertTrue(got.woke_from_rollback)
                self.assertEqual(fx.out.read_bytes(), image(N, 1, GEN1))
            finally:
                fx.close()

    def test_the_split_adds_up_to_the_whole(self) -> None:
        with SCRATCH.case("entries_split") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord = fx.coord
            try:
                ok, _before, _after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                (e,) = coord.freeze_entries()
                parts = e["scan_ms"] + e["prepare_sync_ms"] + e["commit_ms"]
                helper = (e["durable_mono_ns"] - e["helper_start_mono_ns"]) / 1e6
                waited = (e["helper_start_mono_ns"] - e["exit_mono_ns"]) / 1e6
                print(f"RESULT split of a window of {e['exit_window_ms']:.3f} ms from the exit: {waited:.3f} ms before "
                      f"the helper, scan {e['scan_ms']} ms, prepare sync {e['prepare_sync_ms']} ms, commit "
                      f"{e['commit_ms']} ms (sum {parts:.3f} ms against {helper:.3f} ms), apply {e['apply_ms']} ms, "
                      f"{e['extents']} extent(s), merged {e['merged_mb']} MiB, journal {e['journal_mb']} MiB",
                      file=sys.stderr)
                # The three parts are the helper's time from its start to its commit stamp.
                self.assertAlmostEqual(parts, helper, delta=SPLIT_SLACK_MS)
                # With the time before the helper started, they are the whole window from the exit.
                self.assertGreaterEqual(waited, 0)
                self.assertAlmostEqual(waited + parts, e["exit_window_ms"], delta=SPLIT_SLACK_MS)
                for key in ("scan_ms", "prepare_sync_ms", "commit_ms", "apply_ms"):
                    self.assertGreaterEqual(e[key], 0, key)
                # The fake VM dirtied pages 6 and 7. Page 6 was in the old generation: it went through the journal.
                self.assertEqual((e["merged_mb"], e["journal_mb"]), (round(2 * PAGE / mh.MIB, 3), round(PAGE / mh.MIB, 3)))
                self.assertGreaterEqual(e["extents"], 1)
                self.assertEqual(e["io_gate_yields"], 0, "no gate: no wait")
            finally:
                fx.close()

    def test_a_helper_that_is_killed(self) -> None:
        for kills, committed in ((1, True), (2, False)):
            with self.subTest(kills=kills), SCRATCH.case(f"entries_kill{kills}") as d, short_link(d) as short:
                fx = running_vm(d, short)
                coord = fx.coord
                try:
                    coord.merge_bin, count = helper_that_dies(d, coord.merge_bin, kills)
                    ok, before, after = freeze_by_reaper(fx)
                    (e,) = coord.freeze_entries()
                    print(f"RESULT helper killed in {kills} run(s): freeze ok={ok}, committed={e['committed']}, "
                          f"helper runs={e['helper_runs']}, merge retries={coord.stats.merge_retries}, "
                          f"rollbacks={coord.stats.freeze_rollbacks}, window from the exit={e['exit_window_ms']}",
                          file=sys.stderr)
                    self.assertEqual(count.read_text().strip(), "2", "the merge ran, and ran once more")
                    self.assertEqual((ok, e["committed"], e["helper_runs"]), (committed, committed, 2))
                    self.assertIs(e["rolled_back"], not committed)
                    self.assertGreater(e["freeze_wall_ms"], 0)
                    self.assertEqual(coord.stats.merge_retries, 1)
                    self.assertTrue(e["exit_exact"])
                    self.assertTrue(before <= e["kill_mono_ns"] <= e["exit_mono_ns"] <= after)
                    if committed:
                        # The second run committed: the stamp and the split are that run's own,
                        # and the window holds the run that was killed before it.
                        self.assertTrue(e["durable_exact"])
                        self.assertEqual(coord.stats.freeze_rollbacks, 0)
                        self.assertTrue(e["exit_mono_ns"] <= e["helper_start_mono_ns"] <= e["durable_mono_ns"])
                        parts = e["scan_ms"] + e["prepare_sync_ms"] + e["commit_ms"]
                        self.assertAlmostEqual(parts, (e["durable_mono_ns"] - e["helper_start_mono_ns"]) / 1e6,
                                               delta=SPLIT_SLACK_MS)
                        self.assertGreater(e["exit_window_ms"], parts, "the first run's time is in the window too")
                        coord.merge_bin = str(Path(coord.paths.bin_dir) / "merge_diff")
                        coord.acquire_hot(AGENT, timeout_s=20.0)
                        self.assertEqual(fx.out.read_bytes(), image(N, 1, GEN2))
                    else:
                        self.assertEqual((e["durable_mono_ns"], e["exit_window_ms"], e["helper_start_mono_ns"]),
                                         (0, None, 0))
                        self.assertEqual(coord.stats.freeze_rollbacks, 1)
                        for key in SPLIT_KEYS:
                            self.assertIsNone(e[key], key)
                finally:
                    fx.close()

    def test_the_gates_yields_are_counted(self) -> None:
        for dirty, extents in (("3:6,7", 1), ("3:2,4,9", 3)):
            with self.subTest(dirty=dirty):
                self._gate_case(dirty, extents)

    def _gate_case(self, dirty: str, extents: int) -> None:
        with SCRATCH.case("entries_gate") as d, short_link(d) as short:
            fx = Fixture(d, short, dirty=dirty)
            fx.coord._restore_frozen(fx.rec)
            fx.rec.state = VMState.HOT
            coord = fx.coord
            try:
                gate = d / "gate.held"
                write_gate(gate, 1, time.monotonic_ns())  # a live holder: the stamp is fresh
                merge_cmd = coord._merge_cmd
                coord._merge_cmd = lambda *a: merge_cmd(*a) + ["--io-gate", str(gate)]
                ok, _before, _after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                (e,) = coord.freeze_entries()
                print(f"RESULT freeze under a held gate: {e['io_gate_yields']} yield(s) in {e['extents']} extent(s), "
                      f"scan {e['scan_ms']} ms, window from the exit {e['exit_window_ms']:.3f} ms", file=sys.stderr)
                # One round of 40 waits of 2.5 ms before each piece of the diff, and each wait is in the scan.
                # Pages that do not touch are runs of their own: each is a piece, and each waits.
                self.assertEqual((e["extents"], e["chunks"]), (extents, extents))
                self.assertEqual(e["io_gate_yields"], 40 * e["chunks"])
                self.assertEqual(coord.stats.merge_io_gate_yields, e["io_gate_yields"])
                self.assertGreaterEqual(e["scan_ms"], 2.5 * e["io_gate_yields"])
                self.assertGreaterEqual(e["exit_window_ms"], e["scan_ms"], "the waits at the gate are in the window")
                self.assertTrue(e["committed"] and e["durable_exact"])
            finally:
                fx.close()

    def test_the_wait_for_the_slot(self) -> None:
        with SCRATCH.case("entries_slot") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord = fx.coord
            try:
                hold_s = 0.2
                # Another freeze holds the one slot: this freeze waits from the reaper's choice.
                coord._diff_slot_lock.acquire()
                timer = threading.Timer(hold_s, coord._diff_slot_lock.release)
                timer.start()
                try:
                    ok, before, _after = freeze_by_reaper(fx)
                finally:
                    timer.join(timeout=10.0)
                self.assertTrue(ok)
                (e,) = coord.freeze_entries()
                print(f"RESULT freeze behind a held slot: waited {e['slot_wait_ms']:.3f} ms for it "
                      f"(held {hold_s * 1000:.0f} ms)", file=sys.stderr)
                self.assertGreaterEqual(e["slot_wait_ms"], hold_s * 1000 * 0.9)
                self.assertTrue(before <= e["chosen_mono_ns"] < e["slot_locked_mono_ns"] <= e["kill_mono_ns"])
                self.assertEqual(fx.rec.freeze_chosen_ns, 0, "the freeze took the reaper's stamp")
            finally:
                fx.close()

    def test_a_freeze_that_the_reaper_did_not_choose(self) -> None:
        with SCRATCH.case("entries_direct") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                rec.busy = True
                before = time.monotonic_ns()
                coord._freeze_vm(rec)
                rec.busy = False
                (e,) = coord.freeze_entries()
                # No choice was made: the wait starts with the freeze, and it is short.
                self.assertTrue(before <= e["chosen_mono_ns"] <= e["slot_locked_mono_ns"] <= e["kill_mono_ns"])
                self.assertLess(e["slot_wait_ms"], 100.0)
                self.assertTrue(e["committed"])
            finally:
                fx.close()

    def test_seq_is_given_when_the_record_is_stored(self) -> None:
        # An error between the kill stamp and the store leaves no
        # record. seq is given at the store, so the next record has no gap before it.
        with SCRATCH.case("entries_seq") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                real = coord._freeze_timing_exit

                def fail_once(*a: Any, **k: Any) -> None:
                    coord._freeze_timing_exit = real
                    raise RuntimeError("injected after the kill stamp")

                coord._freeze_timing_exit = fail_once
                ok, _before, _after = freeze_by_reaper(fx)
                self.assertFalse(ok)
                self.assertEqual(coord.freeze_entries(), [], "no record of that freeze")
                rec.state = VMState.FROZEN          # put the VM back up from its snapshot
                coord._restore_frozen(rec)
                rec.state = VMState.HOT
                ok, _before, _after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                self.assertEqual([e["seq"] for e in coord.freeze_entries()], [1])
            finally:
                fx.close()

    def test_the_stand_in_runtime_has_no_entry(self) -> None:
        with SCRATCH.case("entries_mock") as d:
            coord, rec, _golden, _vm0 = new_snapshot(d, N)       # mock_runtime: no VM is ended
            coord.acquire_hot(AGENT, timeout_s=5.0)
            coord.release_after_turn(AGENT)
            coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
            self.assertTrue(coord._reclaim_one_victim(emergency=True))
            self.assertEqual(coord.freeze_entries(), [])
            self.assertEqual((rec.freeze_exit_ns, rec.freeze_helper_runs), (0, 0))
            self.assertEqual([coord.loss_window_summary()[k] for k in EXIT_KEYS], [None, None, None])


def made_up(seq: int, exit_window_ms: float | None, durable_exact: bool = True, exit_exact: bool = True) -> dict[str, Any]:
    done = exit_window_ms is not None
    return {"seq": seq, "order": "kill_first", "committed": done, "durable_exact": bool(done and durable_exact),
            "exit_exact": exit_exact, "exit_window_ms": exit_window_ms}


class ModeEntries(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_the_exit_window_is_from_exact_stamps_only(self) -> None:
        self.assertEqual(loss.exit_window_columns([]), {**dict.fromkeys(EXIT_KEYS), "freezes_in_exit_window": 0})
        entries = [
            made_up(1, 10.0), made_up(2, 20.0), made_up(3, 30.0),
            made_up(4, 500.0, durable_exact=False),   # a commit that only a recovery found
            made_up(5, 700.0, exit_exact=False),      # a process that was not seen gone
            made_up(6, None),                         # a freeze that did not commit
            {"order": "kill_first", "committed": True, "durable_exact": True, "loss_window_ms": 5.0},  # no exit stamp
        ]
        self.assertEqual(loss.exit_window_columns(entries),
                         {"exit_window_ms_p50": 20.0, "exit_window_ms_p95": 30.0, "exit_window_ms_max": 30.0,
                          "freezes_in_exit_window": 3})

    def test_the_mode_gives_the_entries_and_keeps_its_columns(self) -> None:
        with SCRATCH.case("entries_mode") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord = fx.coord
            try:
                # The harness's coordinator has these two members; the fixture's has not.
                coord.times, coord.freeze_failures = mh.StepTimes(), 0
                mode = loss.CopackLoss(d, "firecracker")
                mode.coordinator = coord
                ok, _before, _after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                coord.times.add_freeze(1.0, 0)  # the harness counts the freeze that it saw
                row = mode.columns()
                entries = mode.freeze_entries()
                self.assertEqual(entries, coord.freeze_entries())
                self.assertEqual(len(entries), 1)
                e = entries[0]
                # Every column that the row had is where it was. The new ones come after them.
                self.assertEqual(list(row)[:len(OLD_ROW_KEYS)], OLD_ROW_KEYS)
                self.assertEqual(list(row)[len(OLD_ROW_KEYS):], EXIT_KEYS + ["freezes_in_exit_window"])
                self.assertEqual((row["freezes_timed"], row["freezes_in_window"], row["freezes_in_exit_window"]), (1, 1, 1))
                self.assertEqual(row["loss_window_ms_p50"], round(e["loss_window_ms"], 3))
                self.assertEqual([row[k] for k in EXIT_KEYS], [round(e["exit_window_ms"], 3)] * 3)
                self.assertLessEqual(row["exit_window_ms_p50"], row["loss_window_ms_p50"])
                # What a harness writes for the entry: one line, with the schema and the run's id.
                line = json.dumps({"schema": loss.FREEZES_SCHEMA, "run_id": "r1", **e})
                self.assertNotIn("\n", line)
                self.assertEqual(json.loads(line)["exit_mono_ns"], e["exit_mono_ns"])
                self.assertEqual(loss.FREEZES_FILE, "density-freezes.jsonl")
            finally:
                fx.close()

    def test_a_cell_with_no_coordinator_freeze_has_no_entry(self) -> None:
        mode = loss.CopackLoss(Path("."), "mock")
        self.assertEqual(mode.freeze_entries(), [])      # a live baseline: no coordinator
        mode.coordinator = object()                      # a coordinator from before the entries
        self.assertEqual(mode.freeze_entries(), [])


if __name__ == "__main__":
    unittest.main()
