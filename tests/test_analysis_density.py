"""Tests for the density of a ramp, plain and at a re-wake latency bound."""

from __future__ import annotations

import random
import unittest

from analysis import density, loaders, synth

SIZES = [8, 16, 32, 64, 128, 256]


def step(n: int, p95: float | None, end_cause: str = "target_reached", verified: int | None = None,
         turns: int = 4, oom: int = 0) -> density.Step:
    return density.Step(n, end_cause, n if verified is None else verified, n * turns, n * 4, oom, p95)


def ramp(p95s, sizes=SIZES, **last) -> list[density.Step]:
    """A ramp of good steps. ``last`` changes the last step."""
    steps = [step(n, p) for n, p in zip(sizes, p95s)]
    if last:
        steps[-1] = step(steps[-1].n, steps[-1].rewake_p95_ms, **last)
    return steps


class TestRamp(unittest.TestCase):
    def test_known_answer(self) -> None:
        # The fleet of 256 ends in an OOM kill. The re-wake p95 passes 100 ms at 64 and stays under 1 s to 128.
        got = density.ramp_density(ramp([20.0, 60.0, 90.0, 400.0, 900.0, 2500.0], end_cause="oom_kill"))
        self.assertEqual((got.density, got.ended_at, got.ended_by), (128, 256, "end_cause=oom_kill"))
        self.assertEqual(got.at_bound, {1000.0: 128, 100.0: 32})
        self.assertEqual(got.notes, [])

    def test_ramp_that_reaches_every_target(self) -> None:
        got = density.ramp_density(ramp([20.0, 60.0, 90.0, 400.0, 900.0, 1000.0]))
        self.assertEqual((got.density, got.ended_at, got.ended_by), (256, None, ""))
        self.assertEqual(got.at_bound, {1000.0: 256, 100.0: 32})  # at the bound counts as under it

    def test_every_end_cause_but_the_target_ends_the_ramp(self) -> None:
        for cause in ("oom_kill", "admission_timeout", "step_timeout", "ttft_limit", "disk_full", "harness_error",
                      "sweep_failed", "rpc_timeout"):
            steps = ramp([20.0, 30.0, 40.0, 50.0], SIZES[:4])
            steps[2] = step(32, 40.0, end_cause=cause)
            got = density.ramp_density(steps)
            self.assertEqual((got.density, got.ended_at, got.ended_by), (16, 32, f"end_cause={cause}"), cause)
            self.assertEqual(got.at_bound, {1000.0: 16, 100.0: 16})
            self.assertEqual(got.notes, ["the ramp ended at N=32 (end_cause=" + cause + "); the larger fleet(s) [64] "
                                         "are good and do not count"])

    def test_a_step_that_reached_its_target_and_is_not_good_ends_the_ramp(self) -> None:
        cases = (({"verified": 63}, "verified_agents=63 of 64"), ({"turns": 3}, "completed_turns=192 of 256"),
                 ({"oom": 2}, "oom_kills=2"))
        for change, why in cases:
            steps = ramp([20.0, 30.0, 40.0, 50.0, 60.0])
            steps[3] = step(64, 50.0, **change)
            got = density.ramp_density(steps)
            self.assertEqual((got.density, got.ended_at, got.ended_by), (32, 64, why))
            self.assertTrue(got.notes and "[128] are good and do not count" in got.notes[0])

    def test_first_step_not_good_gives_density_zero(self) -> None:
        got = density.ramp_density([step(8, 20.0, end_cause="oom_kill"), step(16, 20.0)])
        self.assertEqual((got.density, got.at_bound), (0, {1000.0: 0, 100.0: 0}))

    def test_latency_must_stay_under_the_bound(self) -> None:
        # 150 ms at N=16, and under 100 ms again at 32 and 64: the density at 100 ms is 8.
        got = density.ramp_density(ramp([20.0, 150.0, 80.0, 90.0], SIZES[:4]))
        self.assertEqual((got.density, got.at_bound), (64, {1000.0: 64, 100.0: 8}))
        self.assertEqual(got.notes, ["the re-wake p95 passed 100 ms at N=16; the larger fleet(s) [32, 64] are under "
                                     "it again and do not count"])
        first = density.ramp_density(ramp([150.0, 80.0], SIZES[:2]))
        self.assertEqual(first.at_bound, {1000.0: 16, 100.0: 0})

    def test_bounds_are_an_argument_and_never_above_the_density(self) -> None:
        got = density.ramp_density(ramp([20.0, 60.0, 90.0, 400.0]), bounds_ms=(50.0, 5000.0))
        self.assertEqual(got.at_bound, {50.0: 8, 5000.0: 64})
        for trial in range(200):
            rng = random.Random(f"ramp:{trial}")
            steps = [step(n, rng.choice((10.0, 90.0, 500.0, 3000.0)),
                          end_cause=rng.choice(("target_reached",) * 5 + ("oom_kill",))) for n in SIZES]
            got = density.ramp_density(steps)
            self.assertLessEqual(got.at_bound[100.0], got.at_bound[1000.0], trial)
            self.assertLessEqual(got.at_bound[1000.0], got.density, trial)
            good = [s.n for s in steps if not s.why_not_good()]
            self.assertIn(got.density, [0] + good, trial)

    def test_good_step_with_no_latency_cannot_be_judged(self) -> None:
        with self.assertRaises(density.DensityError) as cm:
            density.ramp_density(ramp([20.0, None, 40.0], SIZES[:3]))
        self.assertIn("the step at N=16 has no re-wake p95", str(cm.exception))
        # A step after the end of the ramp is not read.
        got = density.ramp_density([step(8, 20.0), step(16, None, end_cause="oom_kill"), step(32, None)])
        self.assertEqual((got.density, got.at_bound[100.0]), (8, 8))

    def test_bad_ramps_are_refused(self) -> None:
        for steps in ([], [step(8, 1.0), step(8, 2.0)], [step(0, 1.0)]):
            with self.assertRaises(density.DensityError):
                density.ramp_density(steps)

    def test_order_of_the_rows_does_not_matter(self) -> None:
        steps = ramp([20.0, 60.0, 90.0, 400.0, 900.0, 2500.0], end_cause="oom_kill")
        want = density.ramp_density(steps)
        random.Random(5).shuffle(steps)
        got = density.ramp_density(steps)
        self.assertEqual((got.density, got.ended_at, got.at_bound), (want.density, want.ended_at, want.at_bound))


class TestCell(unittest.TestCase):
    def test_count_with_its_range_over_the_replicates(self) -> None:
        ramps = {
            42: ramp([20.0, 60.0, 90.0, 400.0, 900.0, 2500.0], end_cause="oom_kill"),  # 128, 128, 32
            43: ramp([20.0, 60.0, 90.0, 95.0, 900.0, 1000.0]),                          # 256, 256, 64
            44: ramp([20.0, 150.0, 90.0, 400.0, 900.0], SIZES[:5], end_cause="step_timeout"),  # 64, 64, 8
        }
        got = density.cell_density(ramps)
        self.assertEqual(got.replicates, 3)
        self.assertEqual(got.density[1:], (64, 256))
        self.assertAlmostEqual(got.density[0], (128 + 256 + 64) / 3, places=9)
        self.assertEqual(got.at_bound[1000.0][1:], (64, 256))
        self.assertEqual(got.at_bound[100.0][1:], (8, 64))
        self.assertAlmostEqual(got.at_bound[100.0][0], (32 + 64 + 8) / 3, places=9)
        self.assertEqual(got.by_replicate[44].ended_by, "end_cause=step_timeout")
        self.assertEqual(got.notes, ["replicate 44: the re-wake p95 passed 100 ms at N=16; the larger fleet(s) "
                                     "[32] are under it again and do not count"])

    def test_rows_of_a_cell_become_ramps_by_replicate(self) -> None:
        rows = []
        for seed, p95s, last in ((42, [20.0, 60.0, 90.0], "target_reached"), (43, [20.0, 500.0, 900.0], "oom_kill")):
            for n, p95 in zip((8, 16, 32), p95s):
                rows.append(synth.make_row(
                    {"wake_p95_ms": p95, "verified_agents": n, "completed_turns": 4 * n, "planned_turns": 4 * n,
                     "oom_kills": 0, "end_cause": last if n == 32 else "target_reached"}, seed=seed, fleet_n=n))
        ramps = density.ramps_of_rows(rows, lambda row: loaders.seed_of(loaders.run_key(row)))
        self.assertEqual(sorted(ramps), [(42, ""), (43, "")])
        got = density.cell_density(ramps)
        self.assertEqual((got.by_replicate[(42, "")].density, got.by_replicate[(43, "")].density), (32, 16))
        self.assertEqual(got.at_bound[100.0][1:], (8, 32))
        self.assertEqual(got.density, (24.0, 16, 32))

    def test_row_that_lacks_a_judged_column_is_an_error(self) -> None:
        row = synth.make_row({"wake_p95_ms": 5.0, "verified_agents": 8, "completed_turns": 32, "oom_kills": 0},
                             fleet_n=8)
        with self.assertRaises(density.DensityError) as cm:
            density.step_of_row(row)
        self.assertIn("no planned_turns value, so the step cannot be judged", str(cm.exception))
        row["planned_turns"] = 32
        del row["end_cause"]
        with self.assertRaises(density.DensityError) as cm:
            density.step_of_row(row)
        self.assertIn("no end_cause", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
