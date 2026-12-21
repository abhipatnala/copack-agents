"""Tests for the recompute of the earlier single runs of a mixed fleet, and for the paper's text of them."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from analysis import earlier, earlier_q4

REPO = Path(earlier_q4.__file__).resolve().parent.parent
RESULTS = REPO / "results"
TEXT = REPO / "paper" / "sections" / "earlier-q4.tex"
PICTURE = REPO / "paper" / "figures" / "earlier-fleet.tikz"
SCRIPT = REPO / "scripts" / "run_messy_real_world_gpu.sh"


def recompute(results: Path) -> earlier.Earlier:
    out = earlier.Earlier()
    earlier_q4.fleet(results, out)
    earlier_q4.evictions(results, out)
    return out


def copy_with(folder: Path, name: str, old: str, new: str) -> None:
    """Both old files in a folder, one of them with one piece of its text changed."""
    for file in (earlier_q4.FLEET_FILE, earlier_q4.STATS_FILE):
        text = (RESULTS / file).read_text(encoding="utf-8")
        if file == name:
            assert text.count(old) == 1, (file, old)
            text = text.replace(old, new)
        (folder / file).write_text(text, encoding="utf-8")


class TestTheOldFilesAndThePapersText(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out = recompute(RESULTS)
        cls.by_id = {n["id"]: n for n in cls.out.numbers}
        cls.text = TEXT.read_text(encoding="utf-8").split("\n")

    def test_the_src_lines_of_the_text_are_the_modules(self) -> None:
        self.assertEqual([line for line in self.text if line.startswith("% src:")], earlier_q4.src_lines(self.out))

    def test_the_rows_of_the_two_tables_stand_in_the_text_in_their_order(self) -> None:
        for block in ("A41", "A43"):
            at = [self.text.index(row) for row in self.out.rows[block] if row != "\\midrule"]
            self.assertEqual(at, sorted(at), block)
            self.assertEqual(at[-1] - at[0], len(self.out.rows[block]) - 1, block)  # no other row stands between them

    def test_the_picture_is_what_the_module_writes(self) -> None:
        self.assertEqual(PICTURE.read_bytes(), earlier_q4.graph(RESULTS).encode("utf-8"))
        picture = PICTURE.read_text(encoding="utf-8")
        # A bar ends at a value of the file as the file has it: the makespan of the two modes with 96 agents.
        self.assertIn("rectangle (1293.73,", picture)
        self.assertIn("rectangle (1312.34,", picture)
        self.assertEqual(picture.count("rectangle ("), 12 + 2)  # twelve values and the two marks of the legend
        self.assertNotIn("\\input", picture)  # the picture reads no other file

    def test_values_with_their_arithmetic(self) -> None:
        def printed(ident: str) -> str:
            return self.by_id[ident]["printed"]

        # A time to first token is the file's value in ms over 1,000.
        self.assertEqual(printed("A41.coloc_v24.48.ttft_p50_ms"), "14.6")
        self.assertEqual((self.by_id["A41.coloc_v24.48.ttft_p50_ms"]["where"], self.by_id["A41.coloc_v24.48.ttft_p50_ms"]["raw"]),
                         ("line 5 (coloc_v24, n_agents 48) ttft_p50_ms / 1000", "14606.6"))
        self.assertEqual((printed("A41.delta_lru_fcfs.96.makespan_s"), printed("A41.coloc_v24.96.makespan_s")), ("1,293.7", "1,312.3"))
        # The mode with no scheduling: no complex agent came to an end, so the cell has no value.
        self.assertEqual(printed("A41.unscheduled.48.complex_avg_done_s"), earlier.NOT_PRINTED)
        self.assertIn("Complex, done (s) & --- & 487.7 & 430.6 & 1,151.7 & 1,153.0 \\\\", self.out.rows["A41"])
        self.assertEqual((printed("A42.48.mix_complex"), printed("A42.96.mix_complex"), printed("A42.seed")), ("7", "13", "42"))
        self.assertEqual((printed("A42.ssd_in_use_max_pct"), printed("A42.kernel_peak_max_mib")), ("23.9", "13.4"))
        # The counts by phase add up to the file's total, and a share is a count over that total.
        self.assertEqual((printed("A43.thinking"), printed("A43.all"), printed("A43.thinking_pct")), ("53,879", "59,876", "90.0"))
        self.assertEqual(self.by_id["A43.thinking_pct"]["raw"], "100 x 53879 / 59876 = 89.9843")
        self.assertEqual(sum(1 for n in self.out.numbers if n["printed"] != earlier.NOT_PRINTED), 133)
        self.assertEqual(len(self.out.numbers), 147)
        self.assertEqual(len(self.by_id), 147)  # no id stands twice
        self.assertTrue(all(n["id"].split(".")[0] in ("A41", "A42", "A43") for n in self.out.numbers))

    def test_the_run_script_asks_for_the_third_fleet_size(self) -> None:
        self.assertIn('--n-list "48,96,160"', SCRIPT.read_text(encoding="utf-8"))
        self.assertIn(earlier_q4.SCRIPT_SRC, self.text)


class TestOnChangedFiles(unittest.TestCase):
    def test_a_changed_value_in_a_results_file_fails(self) -> None:
        text = [line for line in TEXT.read_text(encoding="utf-8").split("\n") if line.startswith("% src:")]
        for name, old, new in ((earlier_q4.FLEET_FILE, ",493.42,", ",500.42,"), (earlier_q4.FLEET_FILE, ",2573.6,", ",2600.4,"),
                               (earlier_q4.STATS_FILE, '"evicted_idle": 4300', '"evicted_idle": 4299, "evicted_shared_x": 1')):
            with tempfile.TemporaryDirectory() as tmp:
                copy_with(Path(tmp), name, old, new)
                self.assertNotEqual(earlier_q4.src_lines(recompute(Path(tmp))), text, old)
        with tempfile.TemporaryDirectory() as tmp:  # a value that only the picture draws as the file has it
            copy_with(Path(tmp), earlier_q4.FLEET_FILE, ",1312.34,", ",1312.31,")
            self.assertEqual(earlier_q4.src_lines(recompute(Path(tmp))), text)
            self.assertNotEqual(earlier_q4.graph(Path(tmp)).encode("utf-8"), PICTURE.read_bytes())

    def test_a_file_that_the_tables_do_not_expect_is_refused(self) -> None:
        cases = (
            (earlier_q4.FLEET_FILE, "coloc_v24,96,42,", "coloc_v24,160,42,", "line 6: coloc_v24 with 160 agents is not a run of the table"),
            (earlier_q4.FLEET_FILE, "delta_lru_fcfs,96,42,", "delta_lru_fcfs,48,42,", "lines 3 and 4 are both delta_lru_fcfs with 48 agents"),
            (earlier_q4.FLEET_FILE, "coloc_v24,48,42,24,15,", "coloc_v24,48,42,25,14,", "the rows with 48 agents do not all have one mix_simple"),
            (earlier_q4.FLEET_FILE, "unscheduled,48,42,", "unscheduled,48,7,", "the rows do not all have one seed"),
            (earlier_q4.STATS_FILE, '"evicted_idle": 4300', '"evicted_idle": 4301', "the counts by phase add up to 59877, and evictions is 59876"),
        )
        for name, old, new, why in cases:
            with tempfile.TemporaryDirectory() as tmp:
                copy_with(Path(tmp), name, old, new)
                with self.assertRaises(earlier.EarlierError) as e:
                    recompute(Path(tmp))
                self.assertIn(why, str(e.exception))
        with tempfile.TemporaryDirectory() as tmp:  # a row less, then a file less
            folder = Path(tmp)
            copy_with(folder, "", "", "")
            rows = (folder / earlier_q4.FLEET_FILE).read_text(encoding="utf-8").split("\n")
            (folder / earlier_q4.FLEET_FILE).write_text("\n".join(rows[:5]) + "\n", encoding="utf-8")
            with self.assertRaises(earlier.EarlierError) as e:
                earlier_q4.graph(folder)
            self.assertIn("has no row of coloc_v24 with 96 agents", str(e.exception))
            (folder / earlier_q4.STATS_FILE).write_text(json.dumps([{"mode": "auto_belady"}]), encoding="utf-8")
            with self.assertRaises(earlier.EarlierError) as e:
                earlier_q4.evictions(folder, earlier.Earlier())
            self.assertIn("is not one object of counts", str(e.exception))
            (folder / earlier_q4.STATS_FILE).unlink()
            with self.assertRaises(earlier.EarlierError) as e:
                earlier_q4.evictions(folder, earlier.Earlier())
            self.assertIn("results/stats_messy_v24.json is not there", str(e.exception))


if __name__ == "__main__":
    unittest.main()
