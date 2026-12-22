"""The rule of choice of E1's tuned-swap screen, on made-up rows."""

from __future__ import annotations

import math
import random
import time
import unittest

from analysis import tuned_screen as ts
from benchmarks import host_tuning as ht

# A slow untuned row: it is in every screen with rows, and it loses unless a test says otherwise.
SLOW = 100000.0


def row(name: object, p95: float, values: object, failed: float = 0.0) -> dict[str, object]:
    return {"name": name, "failed_share": failed, "p95_ms": p95, "kernel_values": values}


def untuned(p95: float = SLOW, failed: float = 0.0) -> dict[str, object]:
    return row("untuned", p95, 0, failed)


class RuleTest(unittest.TestCase):
    def test_the_lowest_p95_wins_when_no_one_is_within_ten_percent(self) -> None:
        got = ts.choose([row("untuned", 900.0, 0), row("zswap", 500.0, 1), row("all8", 700.0, 8)])
        self.assertEqual(got.winner, "zswap")
        self.assertTrue(got.any_held)
        self.assertIn("the lowest p95 (500 ms)", got.reason)
        self.assertEqual(list(got.losers), ["untuned", "all8"])  # in the order of the rows
        self.assertIn("more than 10% above the best (500 ms, zswap)", got.losers["untuned"])
        self.assertIn("more than 10% above the best", got.losers["all8"])

    def test_within_ten_percent_fewer_kernel_values_win(self) -> None:
        got = ts.choose([row("all8", 500.0, 8), row("swappiness100", 540.0, 1), row("ksm", 520.0, 2), untuned()])
        self.assertEqual(got.winner, "swappiness100")
        self.assertIn("within 10% of the best (500 ms, all8)", got.reason)
        self.assertIn("fewest kernel values in that band (1)", got.reason)
        self.assertIn("changes 8 kernel values and swappiness100 changes 1", got.losers["all8"])
        self.assertIn("changes 2 kernel values", got.losers["ksm"])

    def test_the_ten_percent_bound_is_included_and_just_above_is_out(self) -> None:
        on_bound = ts.choose([row("all8", 1000.0, 8), row("noreadahead", 1100.0, 1), untuned()])
        self.assertEqual(on_bound.winner, "noreadahead")
        just_out = ts.choose([row("all8", 1000.0, 8), row("noreadahead", 1100.001, 1), untuned()])
        self.assertEqual(just_out.winner, "all8")
        self.assertIn("more than 10% above", just_out.losers["noreadahead"])

    def test_the_band_is_measured_from_the_best_not_from_each_other(self) -> None:
        # 108 is within 10% of 100; 115 is within 10% of 108 but not of 100.
        got = ts.choose([row("all8", 100.0, 8), row("ksm", 108.0, 2), row("nomglru", 115.0, 1), untuned()])
        self.assertEqual(got.winner, "ksm")
        self.assertIn("more than 10% above the best (100 ms, all8)", got.losers["nomglru"])

    def test_untuned_swap_wins_within_the_band_and_wins_a_tie(self) -> None:
        got = ts.choose([row("zswap", 950.0, 1), row("untuned", 1000.0, 0)])
        self.assertEqual(got.winner, "untuned")  # fewer kernel values in the band
        self.assertIn("changes 1 kernel values and untuned changes 0", got.losers["zswap"])
        # A tie: same p95 and same count of kernel values (a setting that found
        # its value already set on the host changes none).
        tie = ts.choose([row("zswap", 800.0, 0), row("untuned", 800.0, 0)])
        self.assertEqual(tie.winner, "untuned")
        self.assertIn("untuned swap wins a tie", tie.reason)
        self.assertIn("a tie in the 10% band with untuned swap", tie.losers["zswap"])
        # Untuned swap wins a tie even with a slightly higher p95 in the band.
        slower = ts.choose([row("zswap", 800.0, 0), row("untuned", 850.0, 0)])
        self.assertEqual(slower.winner, "untuned")

    def test_a_tie_of_two_tuned_settings_goes_to_the_lower_p95_then_the_name(self) -> None:
        got = ts.choose([row("all8", 600.0, 8), row("nomglru", 640.0, 1), row("noreadahead", 620.0, 1), untuned()])
        self.assertEqual(got.winner, "noreadahead")
        self.assertIn("with a higher p95 (640 ms against 620 ms)", got.losers["nomglru"])
        full = ts.choose([row("swappiness100", 620.0, 1), row("noreadahead", 620.0, 1), untuned()])
        self.assertEqual(full.winner, "noreadahead")
        self.assertIn("a full tie with noreadahead", full.losers["swappiness100"])

    def test_one_percent_failed_or_more_cannot_win(self) -> None:
        got = ts.choose([row("all8", 100.0, 8, failed=0.01), row("zswap", 400.0, 1, failed=0.0099),
                         row("untuned", 900.0, 0)])
        self.assertEqual(got.winner, "zswap")
        self.assertIn("did not hold its sessions: 1.00%", got.losers["all8"])
        # The best is taken among those that held: untuned's 900 is not within 10% of 400.
        self.assertIn("more than 10% above the best (400 ms, zswap)", got.losers["untuned"])

    def test_swapdrive_cannot_win(self) -> None:
        got = ts.choose([row("swapdrive", 50.0, 0), row("all8", 500.0, 8), untuned()])
        self.assertEqual(got.winner, "all8")
        self.assertIn("cannot win: swap on its own drive", got.losers["swapdrive"])
        # Nor does it set the best for the band.
        self.assertNotIn("50 ms", got.reason)

    def test_an_empty_screen_gives_untuned_swap(self) -> None:
        got = ts.choose([])
        self.assertEqual((got.winner, got.any_held, got.losers), ("untuned", False, {}))
        self.assertEqual(got.lines(), ["tuned line: untuned: untuned swap, because the screen has no rows"])

    def test_no_candidate_held_its_sessions_gives_untuned_swap_and_says_why(self) -> None:
        rows = [row("untuned", 900.0, 0, failed=0.20), row("zswap", 400.0, 1, failed=0.05),
                row("all8", 300.0, 8, failed=1.0), row("swapdrive", 100.0, 0, failed=0.03)]
        got = ts.choose(rows)
        self.assertEqual(got.winner, "untuned")
        self.assertFalse(got.any_held)
        self.assertEqual(got.reason,
                         "untuned swap, because no candidate that may win held its sessions (none that may win "
                         "had under 1.00% of its commands failed or timed out); untuned swap itself had 20.00% "
                         "failed or timed out")
        self.assertEqual(list(got.losers), ["zswap", "all8", "swapdrive"])
        self.assertIn("did not hold its sessions: 5.00%", got.losers["zswap"])
        self.assertIn("did not hold its sessions: 100.00%", got.losers["all8"])
        self.assertIn("did not hold its sessions: 3.00%", got.losers["swapdrive"])
        self.assertEqual(got.lines()[0], f"tuned line: untuned: {got.reason}")
        self.assertEqual(len(got.lines()), 4)

    def test_when_only_swapdrive_held_the_line_says_none_that_may_win(self) -> None:
        # The case: swapdrive had 0% failed, so "none had under 1.00%" would be false.
        got = ts.choose([untuned(900.0, failed=0.2), row("zswap", 400.0, 1, failed=0.5),
                         row("swapdrive", 100.0, 0, failed=0.0)])
        self.assertEqual((got.winner, got.any_held), ("untuned", False))
        self.assertIn("(none that may win had under 1.00% of its commands failed or timed out)", got.reason)
        self.assertNotIn("(none had under", got.reason)
        self.assertIn("cannot win", got.losers["swapdrive"])

    def test_lines_name_the_winner_then_each_loser(self) -> None:
        got = ts.choose([row("untuned", 900.0, 0), row("zswap", 500.0, 1)])
        lines = got.lines()
        self.assertTrue(lines[0].startswith("tuned line: zswap: "))
        self.assertEqual(lines[1:], [f"lost: untuned: why: {got.losers['untuned']}"])

    def test_candidate_rows_and_mappings_give_the_same_choice(self) -> None:
        rows = [row("all8", 500.0, 8), row("ksm", 530.0, 2), untuned()]
        objs = [ts.Candidate("all8", 0.0, 500.0, 8), ts.Candidate("ksm", 0.0, 530.0, 2),
                ts.Candidate("untuned", 0.0, SLOW, 0)]
        self.assertEqual(ts.choose(rows), ts.choose(objs))


class NamesTest(unittest.TestCase):
    """Only the names of one fixed tuple, spelled exactly."""

    def test_the_names_are_untuned_the_eight_all8_and_swapdrive(self) -> None:
        self.assertEqual(ts.SCREEN, ("untuned", "zswap", "zswap_cap", "memhigh", "zswap_memhigh", "noreadahead",
                                     "swappiness100", "ksm", "nomglru", "all8", "swapdrive"))
        for name in ts.SCREEN[1:]:
            self.assertIn(name, ht.SETTINGS, name)  # the setting names of the host settings

    def test_the_smallest_input_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            ts.choose([row("tuned_swapdrive", 50.0, 0), row("all8", 500.0, 8)])
        self.assertIn("'tuned_swapdrive'", str(caught.exception))

    def test_every_other_spelling_is_refused(self) -> None:
        for bad in ("tuned_swapdrive", "Swapdrive", "swapdrive ", " swapdrive", "S1_swap_96g_golden",
                    "tuned_all8", "tuned_zswap", "Untuned", "untuned ", "all", "reclaim_psi", "", None, 7):
            for make in (lambda n: row(n, 50.0, 0), lambda n: ts.Candidate(n, 0.0, 50.0, 0)):  # type: ignore[arg-type]
                with self.subTest(name=bad), self.assertRaises(ValueError) as caught:
                    ts.choose([make(bad), untuned()])
                self.assertIn("is not one of", str(caught.exception))

    def test_rows_without_untuned_swap_are_refused(self) -> None:
        for rows in ([row("zswap", 400.0, 1)], [row("zswap", 400.0, 1, failed=0.5)],
                     [row("swapdrive", 50.0, 0), row("all8", 500.0, 8)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError) as caught:
                ts.choose(rows)
            self.assertIn("none of untuned", str(caught.exception))


class InputTest(unittest.TestCase):
    def test_bad_rows_are_refused(self) -> None:
        for bad, needle in (
            (row("zswap", 100.0, 1, failed=1.5), "between 0 and 1"),
            (row("zswap", 100.0, 1, failed=-0.1), "between 0 and 1"),
            (row("zswap", float("nan"), 1), "finite"),
            (row("zswap", float("inf"), 1), "finite"),
            (row("zswap", -1.0, 1), "finite"),
            (row("zswap", 100.0, -1), "below 0"),
            (row("untuned", 100.0, 2), "changes no kernel value"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as caught:
                ts.choose([bad, untuned()] if bad["name"] != "untuned" else [bad])
            self.assertIn(needle, str(caught.exception))

    def test_a_count_that_is_not_a_whole_number_is_refused(self) -> None:
        # The smallest input: with nan the winner followed the order of the rows.
        nan = float("nan")
        for rows in ([ts.Candidate("zswap", 0.0, 100.0, nan), ts.Candidate("untuned", 0.0, 100.0, 0)],  # type: ignore[arg-type]
                     [ts.Candidate("untuned", 0.0, 100.0, 0), ts.Candidate("zswap", 0.0, 100.0, nan)]):  # type: ignore[arg-type]
            with self.assertRaises(ValueError) as caught:
                ts.choose(rows)
            self.assertIn("is not a whole number", str(caught.exception))
        for bad in (nan, math.inf, -math.inf, 1.9, 2.0, True, False, "2", "", None):
            with self.subTest(count=bad):
                for given in (row("zswap", 100.0, bad), ts.Candidate("zswap", 0.0, 100.0, bad)):  # type: ignore[arg-type]
                    with self.assertRaises(ValueError) as caught:
                        ts.choose([given, untuned()])
                    self.assertIn("is not a whole number", str(caught.exception))
        # A whole number is taken as it is, also a large one.
        self.assertEqual(ts.choose([row("zswap", 100.0, 10**6), untuned(100.0)]).winner, "untuned")

    def test_a_candidate_with_two_rows_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ts.choose([row("zswap", 100.0, 1), row("zswap", 200.0, 1), untuned()])


def reference(rows: list[dict[str, object]]) -> str:
    """The five points of the rule, written again with an exact 10% bound on whole milliseconds."""
    valid = [r for r in rows if r["failed_share"] < 0.01 and r["name"] != "swapdrive"]
    if not valid:
        return "untuned"
    best = min(int(r["p95_ms"]) for r in valid)
    band = [r for r in valid if int(r["p95_ms"]) * 10 <= best * 11]
    return min(band, key=lambda r: (r["kernel_values"], r["name"] != "untuned", r["p95_ms"], r["name"]))["name"]


class RandomTest(unittest.TestCase):
    def test_random_screens_with_a_fixed_seed(self) -> None:
        rng = random.Random(20261221)
        # Whole milliseconds with pairs on the 10% bound (100/110, 1000/1100) and near it.
        p95s = (100, 105, 110, 111, 120, 200, 1000, 1099, 1100, 1101)
        shares = (0.0, 0.0, 0.0, 0.005, 0.0099, 0.01, 0.2)
        start, counts = time.monotonic(), {"screens": 0, "untuned_by_default": 0, "untuned": 0, "tuned": 0}
        for _ in range(3000):
            names = ["untuned"] + rng.sample(ts.SCREEN[1:], rng.randint(0, len(ts.SCREEN) - 1))
            rows = [row(n, float(rng.choice(p95s)), 0 if n == "untuned" else rng.randint(0, 9), rng.choice(shares))
                    for n in names]
            rng.shuffle(rows)
            got = ts.choose(rows)
            counts["screens"] += 1
            self.assertEqual(got.winner, reference(rows), rows)
            self.assertEqual(sorted(got.losers), sorted(n for n in names if n != got.winner))
            self.assertEqual(list(got.losers), [r["name"] for r in rows if r["name"] != got.winner])
            if got.any_held:
                won = next(r for r in rows if r["name"] == got.winner)
                self.assertTrue(won["failed_share"] < 0.01 and won["name"] != "swapdrive")
                counts["untuned" if got.winner == "untuned" else "tuned"] += 1
            else:
                self.assertEqual(got.winner, "untuned")
                self.assertTrue(got.reason.startswith("untuned swap, because "))
                counts["untuned_by_default"] += 1
            for _order in range(2):
                again = list(rows)
                rng.shuffle(again)
                other = ts.choose(again)
                self.assertEqual((other.winner, other.reason, other.any_held, dict(sorted(other.losers.items()))),
                                 (got.winner, got.reason, got.any_held, dict(sorted(got.losers.items()))))
        print(f"\nrandom screens: {counts}, {time.monotonic() - start:.2f} s")
        self.assertTrue(all(counts[k] > 100 for k in ("untuned_by_default", "untuned", "tuned")), counts)


if __name__ == "__main__":
    unittest.main()
