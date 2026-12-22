"""The density harness writes one line for each freeze record (density-freezes.jsonl).

The records are real ones: the coordinator's own freeze runs against
tests/fake_firecracker.py and the real merge_diff, as in tests/test_freeze_entries.py.
A density run on the stand-in runtime then gets them from its coordinator, and the
harness writes them. The stand-in runtime itself has no record.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import SCRATCH, require_binaries, short_link  # noqa: E402
from test_freeze_crash_safe import AGENT  # noqa: E402
from test_freeze_time_stamps import freeze_by_reaper, running_vm  # noqa: E402

from benchmarks import density_stress  # noqa: E402
from benchmarks import mem_harness as mh  # noqa: E402
from benchmarks import mem_modes  # noqa: E402
from benchmarks import mode_copack_loss as loss  # noqa: E402
from tests.test_mem_harness_common import D12, MockRun  # noqa: E402

# The import above put the mode into the registry. Take it out again, so that
# the other tests of this process see the registry that they would see alone.
mh.MODE_HOOKS.pop(loss.CopackLoss.name, None)

RUN_FILES = ["density-samples.jsonl", "density.jsonl"]  # what a run folder held before


def tearDownModule() -> None:
    SCRATCH.finish()


def real_records() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Records of real freezes: two that committed (one agent, frozen twice), and
    one of another coordinator whose merge failed, so that the agent rolled back."""
    with SCRATCH.case("harness_freezes_committed") as d, short_link(d) as short:
        fx = running_vm(d, short)
        try:
            assert freeze_by_reaper(fx)[0]
            fx.coord.acquire_hot(AGENT, timeout_s=20.0)
            fx.coord.release_after_turn(AGENT)
            assert freeze_by_reaper(fx)[0]
            committed = fx.coord.freeze_entries()
        finally:
            fx.close()
    with SCRATCH.case("harness_freezes_rolled_back") as d, short_link(d) as short:
        fx = running_vm(d, short)
        try:
            bad = d / "failing_merge.sh"
            bad.write_text('#!/bin/sh\necho "no merge in this test" >&2\nexit 1\n', encoding="utf-8")
            bad.chmod(0o755)
            fx.coord.merge_bin = str(bad)
            assert not freeze_by_reaper(fx)[0]
            (rolled_back,) = fx.coord.freeze_entries()
        finally:
            fx.close()
    return committed, rolled_back


def coordinators_give(*per_coordinator: list[dict[str, Any]]):  # type: ignore[no-untyped-def]
    """The coordinators of a density run give these records: the first coordinator
    that is asked gives the first list, the next one the second list."""
    given: list[object] = []

    def freeze_entries(self: mem_modes.HarnessCoordinator, after_seq: int = 0) -> list[dict[str, Any]]:
        if not hasattr(self, "_records_of_this_test"):
            self._records_of_this_test = per_coordinator[len(given)]  # type: ignore[attr-defined]
            given.append(self)
        return [dict(e) for e in self._records_of_this_test if e["seq"] > after_seq]  # type: ignore[attr-defined]

    return mock.patch.object(mem_modes.HarnessCoordinator, "freeze_entries", freeze_entries)


def run_files(run: MockRun) -> list[str]:
    folder = run.runs_dir / "DRY"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def rescued(run: MockRun) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in run.raw_files() if p.name.startswith("rescued-")]


class NoRecordTest(unittest.TestCase):
    """A run with no record writes no such file, and its other files are as before."""

    def test_the_stand_in_runtime_and_a_live_baseline_write_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("V2_uffd_noswap", "S0_noswap_golden", "V2_fullsnap_noswap"),
                          max_vms=32, memory_max_mb=512).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            rows = run.jsonl("density.jsonl")
            self.assertEqual(len(rows), 3)
            self.assertGreater(rows[0]["freezes"], 0)  # the stand-in froze VMs, and has no record of it
            self.assertEqual(run_files(run), RUN_FILES)
            self.assertEqual(rescued(run), [])

    def test_a_coordinator_without_the_function_writes_nothing(self) -> None:
        gone = mock.patch.object(mem_modes.HarnessCoordinator, "freeze_entries",
                                 new_callable=mock.PropertyMock, side_effect=AttributeError("no such function"))
        with tempfile.TemporaryDirectory() as td, gone:
            run = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual((len(run.jsonl("density.jsonl")), run_files(run)), (1, RUN_FILES))
            self.assertEqual(rescued(run), [])


class FreezeLinesTest(unittest.TestCase):
    committed: list[dict[str, Any]]
    rolled_back: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")
        cls.committed, cls.rolled_back = real_records()

    def test_the_records_are_those_of_real_freezes(self) -> None:
        self.assertEqual([(e["seq"], e["gen"], e["committed"], e["rolled_back"]) for e in self.committed],
                         [(1, 2, True, False), (2, 3, True, False)])
        e = self.rolled_back
        self.assertEqual((e["seq"], e["committed"], e["rolled_back"], e["loss_window_ms"]), (1, False, True, None))

    def test_one_line_for_each_freeze_with_schema_and_run_id_first(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with coordinators_give(self.committed):
                run = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            (row,) = run.jsonl("density.jsonl")
            text = (run.runs_dir / "DRY" / loss.FREEZES_FILE).read_text(encoding="utf-8")
            self.assertEqual((text.count("\n"), text.endswith("\n")), (2, True))
            lines = run.jsonl(loss.FREEZES_FILE)
            for line, record in zip(lines, self.committed):
                on_disk = density_stress.stamps_in_ms(record)
                self.assertEqual(list(line), ["schema", "run_id", *on_disk])  # the record's keys in their order
                self.assertEqual((line["schema"], line["run_id"]), (loss.FREEZES_SCHEMA, row["run_id"]))
                self.assertEqual({k: line[k] for k in on_disk}, mh.round_decimals(on_disk))
            self.assertEqual(run_files(run), sorted([*RUN_FILES, loss.FREEZES_FILE]))
            self.assertEqual(rescued(run), [])
            # The run's own row and CSV have the names that they have without a record.
            with tempfile.TemporaryDirectory() as td2:
                plain = MockRun(td2, modes=("V2_uffd_noswap",)).run()
                self.assertEqual(list(row), list(plain.jsonl("density.jsonl")[0]))
                self.assertEqual(run.csv_header(), plain.csv_header())

    def test_a_second_mode_of_the_same_run_appends_and_repeats_no_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Each mode has its own coordinator, and so its own records that count from 1.
            with coordinators_give(self.committed[:1], self.committed):
                run = MockRun(td, modes=("V2_uffd_noswap", "S0_noswap_golden", "V2_smart_uffd_noswap")).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            ids = [r["run_id"] for r in run.jsonl("density.jsonl")]
            self.assertEqual(len(set(ids)), 3)
            lines = run.jsonl(loss.FREEZES_FILE)
            self.assertEqual([(ln["run_id"], ln["seq"]) for ln in lines],
                             [(ids[0], 1), (ids[2], 1), (ids[2], 2)])  # the baseline in between has none
            path = run.runs_dir / "DRY" / loss.FREEZES_FILE
            first = path.read_text(encoding="utf-8")
            self.assertEqual(len(set(first.splitlines())), 3)
            # A later run into the same folder appends too, and leaves the lines that are there.
            with coordinators_give(self.committed[1:]):
                again = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(again.rc, 0, again.stdout[-1500:])
            both = path.read_text(encoding="utf-8")
            self.assertTrue(both.startswith(first))
            self.assertEqual(len(both.splitlines()), 4)
            self.assertEqual(json.loads(both.splitlines()[-1])["run_id"], again.jsonl("density.jsonl")[-1]["run_id"])

    def test_a_run_with_a_rollback_writes_its_lines_and_its_row(self) -> None:
        records = [self.committed[0], {**self.rolled_back, "seq": 2}]
        with tempfile.TemporaryDirectory() as td:
            with coordinators_give(records):
                run = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual(len(run.jsonl("density.jsonl")), 1)
            good, lost = run.jsonl(loss.FREEZES_FILE)
            self.assertEqual((good["committed"], good["rolled_back"]), (True, False))
            self.assertEqual((lost["committed"], lost["rolled_back"], lost["durable_mono_ms"]), (False, True, 0))
            for key in ("loss_window_ms", "exit_window_ms", "scan_ms", "merged_mb"):
                self.assertIsNone(lost[key], key)  # written as null, not left out
            self.assertEqual(list(lost), list(good))

    def test_no_runs_folder_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with coordinators_give(self.committed):
                run = MockRun(td, "--runs-dir", "", modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertFalse(run.runs_dir.exists())
            self.assertFalse(list(Path(td).rglob(loss.FREEZES_FILE)))

    def test_a_line_that_the_row_check_refuses_goes_to_the_raw_folder(self) -> None:
        # A text that holds an address is refused by the row check. The line is kept in the
        # raw folder, the other lines and the run's row are written, and the run does not end with 0.
        refused = {**self.committed[0], "agent_id": "agent at " + ".".join(("10", "1", "2", "3"))}
        with tempfile.TemporaryDirectory() as td:
            with coordinators_give([refused, self.committed[1]]):
                run = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 1, run.stdout[-1500:])
            self.assertEqual([ln["seq"] for ln in run.jsonl(loss.FREEZES_FILE)], [2])
            self.assertEqual(len(run.jsonl("density.jsonl")), 1)
            (kept,) = rescued(run)
            self.assertEqual((kept["file"], kept["row"]["seq"], kept["row"]["schema"]),
                             (loss.FREEZES_FILE, 1, loss.FREEZES_SCHEMA))
            self.assertIn(f"ERROR: a row of {loss.FREEZES_FILE} was refused", run.stdout)
            self.assertIn("ERROR: 1 row(s) could not be written", run.stdout)

    def test_a_file_that_cannot_be_written_goes_to_the_raw_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "runs" / "DRY" / loss.FREEZES_FILE).mkdir(parents=True)  # a folder is in the way
            with coordinators_give(self.committed):
                run = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 1, run.stdout[-1500:])
            self.assertEqual(len(run.jsonl("density.jsonl")), 1)  # the run's row is there
            self.assertEqual([(k["file"], k["row"]["seq"]) for k in rescued(run)],
                             [(loss.FREEZES_FILE, 1), (loss.FREEZES_FILE, 2)])
            self.assertIn("ERROR: 2 row(s) could not be written", run.stdout)

    def test_stamps_on_disk_are_in_ms(self) -> None:
        # Two stamps of 12 digits in ns: a host that is up for about 123 s and about 1,000 s.
        # The digits are built from parts, so that no line of this file holds 12 digits.
        low, high = int(D12), int("9" * 12)
        twelve = {"kill_mono_ns": low, "durable_mono_ns": high, "helper_start_mono_ns": 0}
        record = {**self.committed[0], **twelve}
        with self.assertRaises(ValueError):
            mh.leak_check({"kill_mono_ns": low}, where="probe")  # in ns the row check refuses it
        with tempfile.TemporaryDirectory() as td:
            with coordinators_give([record, self.committed[1]]):
                run = MockRun(td, modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual(rescued(run), [])
            first, second = run.jsonl(loss.FREEZES_FILE)
            text = (run.runs_dir / "DRY" / loss.FREEZES_FILE).read_text(encoding="utf-8")
        for line in (first, second):
            self.assertFalse([k for k in line if k.endswith("_ns")], sorted(line))
            mh.leak_check(line, where=loss.FREEZES_FILE)  # each line passes the row check
        self.assertNotIn("_ns\"", text)
        self.assertEqual((first["kill_mono_ms"], first["durable_mono_ms"], first["helper_start_mono_ms"]),
                         (123456.789012, 999999.999999, 0))
        self.assertIs(type(first["helper_start_mono_ms"]), int)  # 0, no stamp, stays 0
        # Each stamp in ms gives its ns back, for these and for the real stamps of the second freeze.
        for line, rec in ((first, record), (second, self.committed[1])):
            for key, ns in rec.items():
                if key.endswith("_mono_ns"):
                    self.assertEqual(round(line[key[:-3] + "_ms"] * 1_000_000), ns, key)
        # The keys keep their place: the names differ only at their end.
        self.assertEqual([k.replace("_mono_ms", "_mono_ns") for k in first][2:], list(record))
        # The records in memory stay in ns.
        self.assertTrue(all(isinstance(e[k], int) for e in self.committed for k in e if k.endswith("_mono_ns")))

    def test_stamps_in_ms_alone(self) -> None:
        self.assertEqual(density_stress.stamps_in_ms({"a_mono_ns": 1_500_000, "b_mono_ns": 0, "c_mono_ns": None,
                                                      "loss_window_ms": 1.5, "gen": 2}),
                         {"a_mono_ms": 1.5, "b_mono_ms": 0, "c_mono_ms": None, "loss_window_ms": 1.5, "gen": 2})
        # A host that is up for 26 days: the stamp in ms still gives each ns back.
        ns = 26 * 86400 * 10**9 + 123_456_789
        self.assertEqual(round(density_stress.stamps_in_ms({"k_mono_ns": ns})["k_mono_ms"] * 1_000_000), ns)


class GateBudgetOptionTest(unittest.TestCase):
    def budgets(self, *extra: str, modes: tuple[str, ...] = ("V2_uffd_noswap",)) -> tuple[list[int], MockRun]:
        seen: list[int] = []
        real = mem_modes.HarnessCoordinator.__init__

        def init(self: mem_modes.HarnessCoordinator, cfg: Any, *args: Any, **kwargs: Any) -> None:
            seen.append(cfg.merge_gate_budget_ms)
            real(self, cfg, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(mem_modes.HarnessCoordinator, "__init__", init):
            run = MockRun(td, *extra, modes=modes).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            run.rows_kept = run.jsonl("density.jsonl")  # type: ignore[attr-defined]
        return seen, run

    def test_the_value_reaches_the_coordinator_and_the_cell_name(self) -> None:
        seen, run = self.budgets("--merge-gate-budget-ms", "250", modes=("V2_uffd_noswap", "S0_noswap_golden"))
        self.assertEqual(seen, [250])  # the run's one coordinator; a baseline builds none
        names = [r["cell_extra"].split(";") for r in run.rows_kept]  # type: ignore[attr-defined]
        self.assertIn("merge_gate_budget_ms=250", names[0])
        self.assertFalse([p for p in names[1] if p.startswith("merge_gate_budget_ms")])  # no merge in a baseline

    def test_0_and_no_option_are_as_before(self) -> None:
        for extra in ((), ("--merge-gate-budget-ms", "0")):
            seen, run = self.budgets(*extra)
            self.assertEqual(seen, [0])
            self.assertFalse([p for r in run.rows_kept for p in r["cell_extra"].split(";")  # type: ignore[attr-defined]
                              if p.startswith("merge_gate_budget_ms")])

    def test_a_budget_out_of_range_is_refused_before_any_file(self) -> None:
        for value in ("-1", "2147483648"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError) as caught:
                    MockRun(td, "--merge-gate-budget-ms", value).run()
                self.assertIn("--merge-gate-budget-ms must be 0 (off) to 2147483647", str(caught.exception))
                self.assertEqual(list(Path(td).iterdir()), [])
        for value in ("1.5", "many"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
                MockRun(td, "--merge-gate-budget-ms", value).run()


if __name__ == "__main__":
    unittest.main()
