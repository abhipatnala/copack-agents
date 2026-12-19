"""Tests for the columns of the agent-aware swap mode, and for a run whose read-back is void."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import failures, loaders, new_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_cells import rows_of  # noqa: E402
from test_analysis_macros import CONFIG  # noqa: E402

# What the mode's columns() gives for a run in which every read-back ran.
GOOD_SWAP = {"aswap_reclaim_writes": 96, "aswap_reclaim_refused": 0, "aswap_reclaim_short": 3,
             "aswap_reclaim_skipped": 0, "aswap_asked_kib": 4096000, "aswap_reclaimed_kib": 3900416,
             "aswap_readbacks": 48, "aswap_swap_seen_kib": 1843200, "aswap_readback_kib": 1843200,
             "aswap_unread_kib": 0, "aswap_void": 0, "aswap_parked": 96, "aswap_vm_gone": 0,
             "aswap_admission": 0, "aswap_swappiness": 100, "aswap_reclaim_pct": 80}
GAIN = "NumFleetAbVftNFourEightMakespanGain"


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def build(self, rows) -> new_numbers.NewResult:
        self.cfg["experiments"]["E03"]["replicates"] = synth.plan_of(rows)
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=300)

    def two_cells(self):
        """A baseline of another mode, and a cell of the swap mode. Both are in one file."""
        base = rows_of("lru", "fcfs", 100.0, range(42, 47))
        swap = rows_of("auto_belady", "vft", 90.0, range(42, 47))
        for r in base:
            r.update({k: "" for k in GOOD_SWAP})  # the columns are in the file, with no value for this mode
        for r in swap:
            r.update(GOOD_SWAP)
        return base, swap


class TestColumns(Base):
    def test_the_sixteen_columns_are_known_for_every_harness(self) -> None:
        self.assertEqual(list(GOOD_SWAP), list(schema.ASWAP_COLUMNS))
        self.assertEqual(len(schema.ASWAP_COLUMNS), 16)
        for harness in ("density", "messy", "real_agent"):
            row = synth.make_row(dict(GOOD_SWAP), harness=harness)
            self.assertEqual(schema.check_row(row), [])
            self.assertEqual(schema.unknown_columns(row), [])

    def test_a_value_is_a_whole_number_of_zero_or_more(self) -> None:
        for value, word in (("many", "must hold a whole number"), (-1, "must hold a whole number"),
                            (2.5, "must hold a whole number"), ("None", "must hold a whole number")):
            row = synth.make_row(dict(GOOD_SWAP, aswap_readback_kib=value))
            self.assertTrue(any("column aswap_readback_kib" in p and word in p for p in schema.check_row(row)), value)
        for value in (None, "", 0, "17"):  # a file that could not be read gives no value
            self.assertEqual(schema.check_row(synth.make_row(dict(GOOD_SWAP, aswap_unread_kib=value))), [], value)
        row = synth.make_row(dict(GOOD_SWAP, aswap_readback_mib=5))
        self.assertTrue(any("aswap_readback_mib is not a column of the agent-aware swap mode" in p
                            for p in schema.check_row(row)))


class TestVoidReadBack(Base):
    def test_rule(self) -> None:
        self.assertEqual(failures.aswap_failure(dict(GOOD_SWAP)), [])
        self.assertEqual(failures.aswap_failure({"makespan_s": 5.0}), [])
        self.assertEqual(failures.aswap_failure({k: "" for k in GOOD_SWAP}), [])  # a row of another mode
        self.assertIn("aswap_void=2", failures.aswap_failure(dict(GOOD_SWAP, aswap_void=2))[0])
        self.assertIn("no aswap_void value", failures.aswap_failure(dict(GOOD_SWAP, aswap_void=""))[0])
        for rule in ("fleet", "density", "none"):
            row = synth.make_row(dict(GOOD_SWAP, aswap_void=1, errors=0, oom_kills=0, verified_agents=48,
                                      completed_turns=4, planned_turns=4))
            self.assertTrue(any("aswap_void=1" in why for why in failures.run_failure(rule, row, {})), rule)

    def test_good_swap_cell_builds_and_enters_the_contrast(self) -> None:
        base, swap = self.two_cells()
        res = self.build(base + swap)
        got = {m.name: m.value for m in res.macros}
        self.assertIn(GAIN, got)
        self.assertEqual(got["NumFleetLeftOut"], "0")
        self.assertFalse([n for n in res.notes if "aswap" in n or "unknown column" in n])

    def test_void_run_stops_the_build_before_any_contrast(self) -> None:
        base, swap = self.two_cells()
        swap[2].update(aswap_void=3, aswap_readback_kib=0, aswap_unread_kib=1843200)
        with self.assertRaises(failures.FailedRunError) as cm:
            self.build(base + swap)
        self.assertIn(str(swap[2]["run_id"]), str(cm.exception))
        self.assertIn("aswap_void=3 (the read-back before a re-wake is void", str(cm.exception))

    def test_listed_void_run_is_named_in_the_report(self) -> None:
        base, swap = self.two_cells()
        swap[2].update(aswap_void=3, aswap_readback_kib=0, aswap_unread_kib=1843200)
        run_id = str(swap[2]["run_id"])
        # exclude: its replicate leaves both cells, and the report says why
        self.cfg["experiments"]["E03"]["runs"] = {run_id: {"reason": "the read-back was off", "action": "exclude"}}
        res = self.build(base + swap)
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetLeftOut"]), ("4", "1"))
        self.assertTrue(any(run_id in n and "is excluded: failed (aswap_void=3" in n and "the read-back was off" in n
                            for n in res.notes))
        # keep: the run stays, and the report still names it with the reason
        self.cfg["experiments"]["E03"]["runs"] = {run_id: {"reason": "kept to show the void case", "action": "keep"}}
        res = self.build(base + swap)
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetLeftOut"]), ("5", "0"))
        self.assertTrue(any(run_id in n and "is kept: failed (aswap_void=3" in n and "kept to show the void case" in n
                            for n in res.notes))

    def test_swap_row_with_no_void_count_cannot_be_judged(self) -> None:
        base, swap = self.two_cells()
        swap[0]["aswap_void"] = ""
        with self.assertRaises(failures.FailedRunError) as cm:
            self.build(base + swap)
        self.assertIn("no aswap_void value, so the build cannot tell whether the read-back ran", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
