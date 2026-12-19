"""The numbers of the simulator study: the two measures on rows written by hand, and the committed result file."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import pilot_export, schema, simstudy

RESULTS = Path(simstudy.__file__).resolve().parent.parent / "results"


def row(label: str, sched: str, ends: str, evict: str, seed: int, misses: int, **more: object) -> dict[str, str]:
    base = {"study": "study46", "cell_label": label, "trace": "T4_real_prompts_n16", "shape": label, "fleet_n": 16, "cpu_kv_gb": "3.0",
            "sched": sched, "setting": ends, "evict": evict, "seed": seed, "nvme_hit_blocks": misses}
    return {k: str(v) for k, v in {**base, **more}.items()}


def small_study() -> list[dict[str, str]]:
    """Two workloads under two queue orders, three seeds. Ours has fewer misses in `base`, and more in `heavytail`."""
    rows = []
    for label, ours in (("base", (50, 60, 70)), ("heavytail", (110, 120, 130))):
        for sched in ("fcfs", "vft"):
            for ends in ("A", "B"):
                for seed, mine in zip((1, 2, 3), ours):
                    rows.append(row(label, sched, ends, "lru", seed, 100, own_stream_lru_misses=100, own_stream_min_misses=20,
                                    own_stream_phase_eta_v1_misses=mine, own_stream_closed_only_misses=90))
                    rows.append(row(label, sched, ends, "closed_only", seed, 100))
                    rows.append(row(label, sched, ends, "phase_eta_v1", seed, mine))
    return rows


class TestTheMeasuresOnRowsWrittenByHand(unittest.TestCase):
    def setUp(self) -> None:
        self.got = {n["macro"][len("NumSim"):]: n for n in simstudy.build(small_study())}

    def test_counts_of_settings_and_the_base_setting(self) -> None:
        printed = {k: n["printed"] for k, n in self.got.items()}
        self.assertEqual((printed["Settings"], printed["Pairs"], printed["Seeds"], printed["SeedFirst"], printed["SeedLast"]),
                         ("4", "2", "3", "1", "3"))
        self.assertEqual((printed["Runs"], printed["BaseAgents"], printed["BaseTierGib"]), ("72", "16", "3.0"))
        for token in ("EndsLru", "NoEndLru", "EndsClosedFirst"):
            # base: -50%, -40%, -30%, so the interval is below 0. heavytail: +10% to +30%, so it is above 0.
            self.assertEqual((printed[token + "Fewer"], printed[token + "NoDiff"], printed[token + "More"]), ("2", "0", "2"), token)
            self.assertEqual(printed[token + "MoreNames"], "heavy-tailed tool times at 3.0 GiB (both queue orders)")
            self.assertEqual(printed[token + "NoDiffNames"], "none")
            self.assertEqual((printed[token + "BaseArrivalPct"], printed[token + "BasePriorityPct"]), ("40.0", "40.0"))
            self.assertEqual((printed[token + "MorePctMin"], printed[token + "MorePctMax"]), ("20.0", "20.0"))
            self.assertLessEqual(float(printed[token + "BaseArrivalPctLow"]), 40.0)
            self.assertGreaterEqual(float(printed[token + "BaseArrivalPctHigh"]), 40.0)

    def test_the_share_of_the_miss_gap(self) -> None:
        # The gap is 100 - 20 = 80 blocks. Ours closes (50 + 40 + 30) / 3 / 80 = 50%, closed-first 10 / 80 = 12.5%.
        self.assertEqual(self.got["GapShareNoEndArrivalPct"]["printed"], "50.0")
        self.assertEqual(self.got["GapShareClosedFirstEndsPriorityPct"]["printed"], "12.5")
        self.assertEqual((self.got["GapSharePctMin"]["printed"], self.got["GapSharePctMax"]["printed"]), ("50", "50"))
        self.assertIn("own_stream_min_misses", self.got["GapShareEndsArrivalPct"]["formula"])
        self.assertEqual(self.got["GapShareEndsArrivalPct"]["row_count"], "3")

    def test_an_interval_that_holds_zero_is_no_difference(self) -> None:
        rows = small_study()
        for r in rows:  # ours in heavytail: one seed below the reference, one equal, one above
            if r["cell_label"] == "heavytail" and r["evict"] == "phase_eta_v1":
                r["nvme_hit_blocks"] = {"1": "90", "2": "100", "3": "110"}[r["seed"]]
        got = {n["macro"][len("NumSim"):]: n["printed"] for n in simstudy.build(rows)}
        self.assertEqual((got["EndsLruFewer"], got["EndsLruNoDiff"], got["EndsLruMore"]), ("2", "2", "0"))
        self.assertEqual(got["EndsLruNoDiffNames"], "heavy-tailed tool times at 3.0 GiB (both queue orders)")
        self.assertNotIn("EndsLruMorePctMin", got)
        self.assertEqual(simstudy.names([("heavytail", "3.0", "vft"), ("idlemix", "1.5", "fcfs")]),
                         "heavy-tailed tool times at 3.0 GiB (priority order); mixed human waits at 1.5 GiB (arrival order)")

    def test_the_interval_is_the_same_each_time(self) -> None:
        xs = [-0.5, -0.4, -0.3, 0.1, 0.2]
        lo, hi = simstudy.interval(xs)
        self.assertEqual((lo, hi), simstudy.interval(xs))
        self.assertTrue(min(xs) <= lo < sum(xs) / len(xs) < hi <= max(xs))

    def test_nothing_is_filled_in(self) -> None:
        rows = small_study()
        with self.assertRaisesRegex(simstudy.SimError, "lacks a seed of the level lru"):
            simstudy.build([r for r in rows if not (r["evict"] == "lru" and r["seed"] == "2" and r["cell_label"] == "base")])
        with self.assertRaisesRegex(simstudy.SimError, "two rows"):
            simstudy.build(rows + rows[:1])
        with self.assertRaisesRegex(simstudy.SimError, "no whole number in nvme_hit_blocks"):
            simstudy.build([{**r, "nvme_hit_blocks": ""} if r["evict"] == "phase_eta_v1" else r for r in rows])
        with self.assertRaisesRegex(simstudy.SimError, "no words"):
            simstudy.names([("unknown", "3.0", "fcfs")])
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(simstudy.main(["--results", tmp, "--out", tmp + "/out"]), 2)
            self.assertFalse((Path(tmp) / "out").exists())
        self.assertIn("STOPPED: the result file results/kv-sim-study46/rows.csv does not exist", err.getvalue())

    def test_the_export_copies_the_named_columns_in_a_fixed_order(self) -> None:
        raw = [{"cell_label": "base", "cpu_kv_gb": 3.0, "sched": sched, "setting": "A", "evict": "lru", "seed": seed, "fleet_n": 16,
                "nvme_hit_blocks": 7, "cell_extra": "clock=virtual;close_on_exit=0;publish_deadline=1", "host_class": "test",
                "trace": "T4_real_prompts_n16", "shape": "base", "commit": "ab" * 20, "dirty": 0}
               for sched, seed in (("vft", 2), ("fcfs", 2), ("fcfs", 1))]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "rows.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in raw), encoding="utf-8")
            self.assertEqual(simstudy.export_rows(source, tmp), 3)
            rows = simstudy.read_rows(tmp)
            self.assertEqual(tuple(rows[0]), simstudy.RESULT_COLUMNS)
            self.assertEqual([(r["sched"], r["seed"]) for r in rows], [("fcfs", "1"), ("fcfs", "2"), ("vft", "2")])
            self.assertEqual((rows[0]["study"], rows[0]["publish_deadline"], rows[0]["close_on_exit"]), ("study46", "1", "0"))
            self.assertNotIn("host_class", rows[0])
            # A value that may not leave the raw folder stops the export, and no file is written.
            raw[0]["trace"] = "/opt/place/raw/trace"
            source.write_text("".join(json.dumps(r) + "\n" for r in raw), encoding="utf-8")
            with tempfile.TemporaryDirectory() as other, self.assertRaisesRegex(simstudy.SimError, "may not leave the raw folder"):
                simstudy.export_rows(source, other)


class TestTheCommittedResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = simstudy.read_rows(RESULTS)
        cls.numbers = simstudy.build(cls.rows)
        cls.got = {n["macro"][len("NumSim"):]: n["printed"] for n in cls.numbers}

    def test_the_rows_of_the_study(self) -> None:
        self.assertEqual(len(self.rows), 5520)
        self.assertEqual(tuple(self.rows[0]), simstudy.RESULT_COLUMNS)
        self.assertEqual({r["study"] for r in self.rows}, {"study46"})
        self.assertEqual(sorted({r["evict"] for r in self.rows}),
                         ["arc", "auto_belady", "closed_only", "lru", "phase_eta_v1", "phase_eta_v1_oracle"])
        self.assertEqual({r["cell_label"] for r in self.rows}, set(simstudy.WORKLOADS))
        self.assertEqual(len({r["commit"] for r in self.rows}), 1)
        self.assertEqual({r["dirty"] for r in self.rows}, {"0"})
        # Session ends published is the column setting, and only the priority order publishes deadlines.
        self.assertEqual({(r["setting"], r["close_on_exit"]) for r in self.rows}, {("A", "0"), ("B", "1")})
        self.assertEqual({(r["sched"], r["publish_deadline"]) for r in self.rows}, {("fcfs", "0"), ("vft", "1")})
        # Without a published end, LRU with closed sessions first is LRU.
        by = {(r["cell_label"], r["cpu_kv_gb"], r["sched"], r["setting"], r["evict"], r["seed"]): r["nvme_hit_blocks"] for r in self.rows}
        self.assertTrue(all(v == by[(*k[:4], "lru", k[5])] for k, v in by.items() if k[3] == "A" and k[4] == "closed_only"))
        # LRU does not read a published end: each of its 460 runs has the same misses with it and without it.
        # So the two LRU rows of the paper's table have one reference, and only our order changes between them.
        lru = [(v, by[(*k[:3], "B", *k[4:])]) for k, v in by.items() if k[3] == "A" and k[4] == "lru"]
        self.assertEqual((len(lru), sum(a == b for a, b in lru)), (460, 460))
        ours = [(v, by[(*k[:3], "B", *k[4:])]) for k, v in by.items() if k[3] == "A" and k[4] == "phase_eta_v1"]
        self.assertEqual(sum(a == b for a, b in ours), 68)

    def test_no_value_is_a_leak(self) -> None:
        pilot_export._check("rows.csv", self.rows)
        for value in {v for r in self.rows for v in r.values()}:
            self.assertEqual(schema.leak_matches(value), [])

    def test_the_values_of_the_papers_table(self) -> None:
        want = {
            "Settings": "46", "Pairs": "23", "Seeds": "10", "SeedFirst": "200", "SeedLast": "209", "Runs": "5,520",
            "BaseAgents": "16", "BaseTierGib": "3.0",
            # Each row of the table: fewer, no difference, more, and the base setting under the two queue orders.
            "EndsLruFewer": "46", "EndsLruNoDiff": "0", "EndsLruMore": "0",
            "EndsLruBaseArrivalPct": "49.5", "EndsLruBasePriorityPct": "43.0",
            "NoEndLruFewer": "38", "NoEndLruNoDiff": "8", "NoEndLruMore": "0",
            "NoEndLruBaseArrivalPct": "42.5", "NoEndLruBasePriorityPct": "30.0",
            "EndsClosedFirstFewer": "34", "EndsClosedFirstNoDiff": "10", "EndsClosedFirstMore": "2",
            "EndsClosedFirstBaseArrivalPct": "43.2", "EndsClosedFirstBasePriorityPct": "33.6",
            # The two settings where our order has more misses, and how close the weaker one is to no difference.
            "EndsClosedFirstMoreNames": "heavy-tailed tool times at 3.0 GiB (both queue orders)",
            "EndsClosedFirstMorePctMin": "8.9", "EndsClosedFirstMorePctMax": "10.7", "EndsClosedFirstMoreIntervalLowPctMin": "0.1",
            "EndsLruMoreNames": "none", "NoEndLruMoreNames": "none",
            "NoEndLruNoDiffNames": "heavy-tailed tool times at 1.5 GiB (both queue orders); heavy-tailed tool times at 3.0 GiB "
                                   "(both queue orders); mixed human waits at 1.5 GiB (both queue orders); mixed human waits at "
                                   "3.0 GiB (both queue orders)",
            # The share of the miss gap in the base setting: four values of our order, and their range.
            "GapShareNoEndArrivalPct": "55.2", "GapShareNoEndPriorityPct": "43.1", "GapShareEndsArrivalPct": "67.8",
            "GapShareEndsPriorityPct": "66.5", "GapSharePctMin": "43", "GapSharePctMax": "68",
            "GapShareClosedFirstEndsArrivalPct": "15.5", "GapShareClosedFirstEndsPriorityPct": "22.4",
            "GapShareClosedFirstNoEndArrivalPct": "0.0",
        }
        self.assertEqual({k: self.got.get(k) for k in want}, want)
        for token in ("EndsLru", "NoEndLru", "EndsClosedFirst"):
            self.assertEqual(sum(int(self.got[token + g]) for g in ("Fewer", "NoDiff", "More")), 46, token)

    def test_the_two_files_of_the_command(self) -> None:
        text = simstudy.render_tex(self.numbers)
        self.assertEqual(len(text.splitlines()), 2 + len(self.numbers))
        self.assertTrue(all(n["macro"].startswith("NumSim") and n["macro"].isalpha() for n in self.numbers))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(simstudy.main(["--results", str(RESULTS), "--out", tmp]), 0)
            self.assertEqual((Path(tmp) / "numbers_sim.tex").read_text(encoding="utf-8"), text)
            lines = (Path(tmp) / "numbers_sim.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], ",".join(simstudy.NUMBERS_COLUMNS))
        self.assertIn(f"{len(self.numbers)} macros from results/kv-sim-study46", out.getvalue())

    def test_the_readme_names_the_command_and_every_column(self) -> None:
        text = (RESULTS / simstudy.STUDY_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("python3 -B -m benchmarks.kv_sim_matrix --out rows.jsonl --cells study46 --seeds 200-209 --settings A,B", text)
        self.assertIn("python3 -m analysis.simstudy --results results --out", text)
        for column in simstudy.RESULT_COLUMNS:
            self.assertIn(f"`{column}`", text)


if __name__ == "__main__":
    unittest.main()
