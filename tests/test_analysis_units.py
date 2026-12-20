"""Tests for what a replicate is: the launch, the fleet file, a rerun that replaces a launch, the tail seeds."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import config, failures, loaders, new_numbers, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_cells import rows_of  # noqa: E402
from test_analysis_macros import CONFIG  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
BASE = "NumFleetLruFcfsNFourEightMakespanSec"
TREAT = "NumFleetAbVftNFourEightMakespanSec"
GAIN = "NumFleetAbVftNFourEightMakespanGain"
# The known answer of the made-up rows: the baseline's geometric mean, and 0.8 times it.
_GM = math.exp(sum(math.log(100.0 + 3 * i) for i in range(5)) / 5)
GM_TEXT = (f"{_GM:.2f}", f"{0.8 * _GM:.2f}")


def sha_of(seed: int) -> str:
    return f"{seed:04x}beef" * 2  # one fleet file for each selection seed


def cell(evict: str, sched: str, seeds=SEEDS, *, block=lambda s: f"m{s}", sha=sha_of, factor: float = 1.0):
    """One cell: one row for each seed, in the launch of that seed, on the fleet file of that seed.

    The baseline of seed s takes 100 + 3 (s - 42) seconds, and a cell takes ``factor`` times that.
    """
    rows = []
    for s in seeds:
        extra = "cpu_kv_gb=3.0" if block is None else f"block={block(s)};cpu_kv_gb=3.0"
        (row,) = rows_of(evict, sched, 100.0, [s], extra=extra, workload_sha=sha(s))
        row["makespan_s"] = round(factor * (100.0 + 3 * (s - 42)), 2)
        rows.append(row)
    return rows


def pair(seeds=SEEDS, **kw):
    """The baseline and a treatment that is 20% faster in every pair."""
    return cell("lru", "fcfs", seeds, **kw) + cell("auto_belady", "vft", seeds, factor=0.8, **kw)


class Base(unittest.TestCase):
    UNIT = "seed"

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))
        self.spec = self.cfg["experiments"]["E03"]
        self.spec["replicates"] = {"seeds": SEEDS, "unit": self.UNIT}

    def load_config(self) -> config.Config:
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        return new_numbers.load_config(self.config_path)

    def build(self, rows) -> new_numbers.NewResult:
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), self.load_config(), self.results,
                                     resamples=300)

    def values(self, rows) -> dict[str, str]:
        return {m.name: m.value for m in self.build(rows).macros}

    def stopped(self, rows, error=new_numbers.ReplicateError) -> str:
        with self.assertRaises(error) as cm:
            self.build(rows)
        return str(cm.exception)


class TestLaunch(Base):
    UNIT = "launch"

    def test_one_launch_for_each_seed_gives_the_known_answer(self) -> None:
        res = self.build(pair())
        got = {m.name: m.value for m in res.macros}
        # The geometric mean of 100, 103, 106, 109, 112 is 105.92; the treatment is 0.8 times it.
        self.assertEqual(GM_TEXT, ("105.92", "84.73"))
        self.assertEqual((got[BASE], got[TREAT], got[GAIN]), GM_TEXT + ("20.0",))
        self.assertNotIn(GAIN + "Lo", got)  # the same ratio in every pair
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetBlocks"], got["NumFleetLeftOut"]), ("5", "5", "0"))
        self.assertNotIn("NumFleetRuns", got)  # one run for each replicate
        self.assertEqual(next(r for r in res.stop_rule if r["metric"] == "makespan_s")["pairs"], "5")

    def test_a_launch_that_holds_two_seeds_is_refused(self) -> None:
        text = self.stopped(pair(block=lambda s: "m42" if s == 43 else f"m{s}"))
        self.assertIn("E03: one launch runs one seed, but the block m42 holds the replicates ['42', '43']", text)

    def test_rows_must_name_their_launch(self) -> None:
        self.assertIn("E03: the replicate is the launch, so every row names its block", self.stopped(pair(block=None)))

    def test_unit_launch_does_not_go_with_a_list_of_blocks(self) -> None:
        self.spec["replicates"]["blocks"] = ["m42", "m43"]
        with self.assertRaises(config.ConfigError) as cm:
            self.load_config()
        self.assertIn("It does not go with a unit of one launch per replicate", str(cm.exception))

    def test_a_pair_is_the_same_launch(self) -> None:
        # Seed 44 of the treatment ran in another launch than seed 44 of the baseline.
        rows = cell("lru", "fcfs") + cell("auto_belady", "vft", factor=0.8, block=lambda s: f"x{s}" if s == 44 else f"m{s}")
        self.assertIn("E03: replicate 44 has rows in the blocks ['m44', 'x44']", self.stopped(rows))


class TestRerun(Base):
    UNIT = "launch"

    def lost_launch(self, *, treatment_row: bool = True, fail: bool = True):
        """Seed 44: the first launch m44, and a second launch m44b that ran both cells again."""
        rows = pair([42, 43, 45, 46])
        first = pair([44])
        if fail:
            first[1]["errors"] = 3  # the treatment run of the first launch failed
        if not treatment_row:
            first = first[:1]  # the host was lost before the treatment cell
        again = pair([44], block=lambda s: "m44b")
        return rows, first, again

    def test_failed_run_and_its_rerun_stop_the_build_until_the_config_names_the_rerun(self) -> None:
        rows, first, again = self.lost_launch()
        with self.assertRaises(failures.FailedRunError) as cm:
            self.build(rows + first + again)
        self.assertIn(str(first[1]["run_id"]), str(cm.exception))
        # Listing the failed run alone is not enough: the replicate still has two launches.
        self.spec["runs"] = {str(first[1]["run_id"]): {"reason": "the server crashed", "action": "exclude"}}
        self.assertIn("E03: replicate 44 has rows in the blocks ['m44', 'm44b']. When a replicate was run again, "
                      "name the block that counts under reruns", self.stopped(rows + first + again))

    def test_the_rerun_replaces_the_whole_launch(self) -> None:
        rows, first, again = self.lost_launch()
        first[0]["makespan_s"] = 900.0  # the good baseline run of the lost launch; it must not count
        self.spec["reruns"] = {"44": {"block": "m44b", "reason": "the host of launch m44 was lost in the second cell"}}
        res = self.build(rows + first + again)
        got = {m.name: m for m in res.macros}
        # All five replicates are in, and the numbers are those of five good launches.
        self.assertEqual((got[BASE].value, got[TREAT].value, got[GAIN].value), GM_TEXT + ("20.0",))
        self.assertEqual((got["NumFleetSeeds"].value, got["NumFleetLeftOut"].value), ("5", "0"))
        for old in first:
            self.assertNotIn(str(old["run_id"]), got[BASE].src + got[TREAT].src + got[GAIN].src)
        for new in again:
            self.assertIn(str(new["run_id"]), got[BASE].src + got[TREAT].src)
        notes = [n for n in res.notes if "is replaced by the rerun" in n]
        self.assertEqual(len(notes), 2)
        self.assertTrue(any(str(first[1]["run_id"]) in n and "in block m44 is replaced by the rerun in block m44b "
                            "(end_cause=target_reached; errors=3)" in n and "the host of launch m44 was lost" in n
                            for n in notes))
        self.assertTrue(any(str(first[0]["run_id"]) in n and "a good run of a replaced launch" in n for n in notes))

    def test_launch_that_did_not_finish_is_replaced_too(self) -> None:
        rows, first, again = self.lost_launch(treatment_row=False, fail=False)
        self.spec["reruns"] = {"44": {"block": "m44b", "reason": "the host was lost before the second cell"}}
        got = self.values(rows + first + again)
        self.assertEqual((got[GAIN], got["NumFleetSeeds"], got["NumFleetLeftOut"]), ("20.0", "5", "0"))

    def test_config_cannot_choose_between_two_good_launches(self) -> None:
        rows, first, again = self.lost_launch(fail=False)
        self.spec["reruns"] = {"44": {"block": "m44b", "reason": "the second launch looks better"}}
        text = self.stopped(rows + first + again)
        self.assertIn("E03: replicate 44 has a good run in every cell in the block 'm44' and a rerun in the block "
                      "'m44b'", text)
        self.assertIn("The config cannot choose between two good launches", text)

    def test_rerun_must_name_a_block_of_the_replicate(self) -> None:
        rows, first, again = self.lost_launch()
        self.spec["reruns"] = {"44": {"block": "m45", "reason": "a wrong block"}}
        self.assertIn("the rerun of replicate 44 names the block 'm45', and the replicate has rows in the blocks "
                      "['m44', 'm44b']", self.stopped(rows + first + again))

    def test_rerun_entry_with_nothing_to_replace_is_named(self) -> None:
        self.spec["reruns"] = {"44": {"block": "m44", "reason": "written before the launch"}}
        res = self.build(pair())
        self.assertIn("E03: the config names a rerun of replicate 44, but its rows are in one block; nothing is "
                      "replaced", res.notes)

    def test_rerun_entries_are_checked_when_the_config_is_read(self) -> None:
        for entry in ({"47": {"block": "m47", "reason": "not a planned replicate"}}, {"44": {"block": "m44b"}},
                      {"44": {"block": "", "reason": "no block"}}, {"44": "m44b"}):
            self.spec["reruns"] = entry
            with self.assertRaises(config.ConfigError, msg=entry):
                self.load_config()


class TestFleetFile(Base):
    UNIT = "fleet_file"

    def setUp(self) -> None:
        super().setUp()
        self.cfg["contrasts"] = []  # the rule holds for every cell, also with no contrast

    def three_cells(self, **kw):
        return cell("lru", "fcfs", block=None) + cell("arc", "fcfs", block=None, factor=0.9) \
            + cell("auto_belady", "vft", block=None, factor=0.8, **kw)

    def test_one_file_for_each_seed_in_every_cell_builds(self) -> None:
        got = self.values(self.three_cells())
        self.assertEqual((got[BASE], got["NumFleetSeeds"]), (GM_TEXT[0], "5"))

    def test_replicate_with_two_files_is_refused(self) -> None:
        rows = self.three_cells(sha=lambda s: "ffff0000ffff0000" if s == 45 else sha_of(s))
        text = self.stopped(rows, new_numbers.ComparableError)
        self.assertIn("E03: the replicate is the fleet file, so every run of a replicate has the same workload_sha, "
                      "in every cell. replicate 45 has ['002dbeef002dbeef', 'ffff0000ffff0000']", text)

    def test_two_replicates_on_one_file_are_refused(self) -> None:
        one_file = lambda s: sha_of(42) if s == 43 else sha_of(s)  # noqa: E731
        rows = cell("lru", "fcfs", block=None, sha=one_file) + cell("arc", "fcfs", block=None, sha=one_file)
        text = self.stopped(rows, new_numbers.ComparableError)
        self.assertIn("E03: seed s runs on the fleet file with selection seed s, but the replicates ['42', '43'] ran "
                      "on one file (workload_sha 002abeef002abeef)", text)

    def test_run_with_no_hash_is_refused(self) -> None:
        rows = self.three_cells(sha=lambda s: "" if s == 46 else sha_of(s))
        self.assertIn("replicate 46 has ['', '002ebeef002ebeef']", self.stopped(rows, new_numbers.ComparableError))

    def test_launch_and_fleet_file_checks_both(self) -> None:
        self.spec["replicates"]["unit"] = "launch_and_fleet_file"
        rows = cell("lru", "fcfs") + cell("arc", "fcfs", factor=0.9)
        self.assertEqual(self.values(rows)["NumFleetBlocks"], "5")
        self.assertIn("the replicate is the launch", self.stopped(self.three_cells()))
        two_files = cell("lru", "fcfs") + cell("arc", "fcfs", sha=lambda s: "ffff0000ffff0000" if s == 45 else sha_of(s))
        self.assertIn("replicate 45 has", self.stopped(two_files, new_numbers.ComparableError))

    def test_unit_is_one_of_the_four(self) -> None:
        self.assertEqual(config.REPLICATE_UNITS, ("seed", "launch", "fleet_file", "launch_and_fleet_file"))
        self.spec["replicates"]["unit"] = "host"
        with self.assertRaises(config.ConfigError):
            self.load_config()


class TestTailSeeds(Base):
    TAIL = [47, 48, 49, 50, 51]

    def setUp(self) -> None:
        super().setUp()
        self.spec["replicates"]["tail"] = {"seeds": self.TAIL, "cells": [{"evict": "lru"}, {"evict": "auto_belady"}]}

    def rows(self):
        return pair(SEEDS + self.TAIL, block=None) + cell("arc", "fcfs", block=None, factor=0.9)

    def test_tail_cells_have_ten_replicates_and_the_other_cells_five(self) -> None:
        res = self.build(self.rows())
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumFleetLruFcfsNFourEightSeeds"], got["NumFleetAbVftNFourEightSeeds"],
                          got["NumFleetArcFcfsNFourEightSeeds"]), ("10", "10", "5"))
        self.assertNotIn("NumFleetSeeds", got)
        self.assertEqual(got[GAIN], "20.0")
        self.assertEqual(next(r for r in res.stop_rule if r["metric"] == "makespan_s")["pairs"], "10")

    def test_tail_seed_in_a_cell_that_the_tail_does_not_name_is_refused(self) -> None:
        rows = self.rows() + cell("arc", "fcfs", [47], block=None, factor=0.9)
        self.assertIn("E03 ArcFcfsNFourEight: 1 run(s) have a tail seed, and replicates.tail.cells does not name "
                      "this cell: [47]", self.stopped(rows))

    def test_tail_cell_needs_every_tail_seed(self) -> None:
        rows = [r for r in self.rows() if not (r["evict"] == "auto_belady" and r["seed"] == 50)]
        self.assertIn("E03: 1 planned run(s) have no row (AbVftNFourEight 50)", self.stopped(rows))

    def test_contrast_of_a_tail_cell_and_a_cell_without_the_tail_is_refused(self) -> None:
        self.cfg["contrasts"][0]["baseline"] = {"evict": "arc", "sched": "fcfs"}
        text = self.stopped(self.rows())
        self.assertIn("the two cells do not use the same replicates (10 against 5)", text)

    def test_tail_is_checked_when_the_config_is_read(self) -> None:
        for tail in ({"seeds": [46, 47], "cells": [{"evict": "lru"}]}, {"seeds": [47], "cells": []},
                     {"seeds": [47]}, {"seeds": ["47"], "cells": [{"evict": "lru"}]},
                     {"seeds": [47, 47], "cells": [{"evict": "lru"}]}):
            self.spec["replicates"]["tail"] = tail
            with self.assertRaises(config.ConfigError, msg=tail):
                self.load_config()


class TestPending(Base):
    def test_pending_entry_is_named_in_the_report(self) -> None:
        self.spec["pending"] = "the name of the re-wake column is not fixed"
        res = self.build(pair(block=None))
        self.assertIn("E03: the config entry is marked pending: the name of the re-wake column is not fixed", res.notes)
        self.spec["pending"] = " "
        with self.assertRaises(config.ConfigError):
            self.load_config()


if __name__ == "__main__":
    unittest.main()
