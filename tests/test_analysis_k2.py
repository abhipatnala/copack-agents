"""Known-answer tests for the rows of the second kit: control cells and cells of two kinds under one id.

A control cell is written once, under the id of the first experiment that it
serves in its launch. Every other experiment of the launch reads it from
there (``cells_from``). The rows are made here in the form of the density
harness, with the cells of the second kit's launches, and they go through
the tracked config.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from analysis import failures, kv_working_set, loaders, new_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_k1 import K1, SEEDS, density_row, f, samples_of  # noqa: E402

ASWAP = {"hook_calls": 40, "hook_errors": 0, "aswap_row_void": 0, "aswap_reclaim_interrupted": 0, "aswap_void": 0,
         "aswap_readback_kib": 1000, "aswap_readback_ms": 500.0, "aswap_rule_wait_ms": 120.0,
         # Columns of the mode that the first list of the class's columns does not hold, text among them.
         "aswap_rule": "pressure", "aswap_probe": "ok", "aswap_row_void_why": "", "aswap_sum_tol_pct": 2.5,
         "aswap_swap_out_kib": 4096, "aswap_turn_idle": 3}
HUSK = {"hook_calls": 40, "hook_errors": 0, "husk_parks": 12, "husk_reads": 12, "husk_guest_mapped_kib_max": 8,
        "husk_mapped_bound_kib": 64, "husk_guest_mem_kib": 688128, "husk_guest_map_kib_min": 688128,
        "husk_guest_page_kib_max": 4, "husk_dead_wakes": 0, "husk_admission_escapes": 0, "husk_vm_rss_kib_p50": 4000,
        "husk_vm_pte_kib_p50": 300, "husk_pager_rss_kib_p50": 2000, "husk_fdsize_p50": 256}


class TestControlCellsOfTheFirstLaunch(K1):
    """P1: the two controls under E02, read by E02b and E02c."""

    def fill(self, *, without=(), turn_end: bool = True) -> dict[str, list[dict[str, object]]]:
        rows: dict[str, list[dict[str, object]]] = {"E02": [], "E02b": [], "E02c": []}
        for s in SEEDS:
            rows["E02"] += [
                density_row("E02", s, mode="S_swap_golden", gb=96, n_ok=1874 + s - 44, wake_p50_ms=40.0 * f(s)),
                density_row("E02", s, mode="V2_uffd_noswap", fd=65536, n_ok=2048, wake_p50_ms=30.0 * f(s)),
                density_row("E02", s, mode="tuned_all", gb=96, n_ok=1900, wake_p50_ms=36.0 * f(s))]
            rows["E02b"].append(density_row("E02b", s, mode="tuned_reclaim_psi", gb=96, n_ok=1880,
                                            wake_p50_ms=20.0 * f(s)))
            rows["E02c"].append(density_row("E02c", s, mode="swap_agent", gb=96, n_ok=1890, **ASWAP))
            if turn_end:
                rows["E02c"].append(density_row("E02c", s, mode="swap_agent_turn_end", gb=96, n_ok=1895, **ASWAP))
        for exp in rows:
            rows[exp] = [r for r in rows[exp] if r["mode"] not in without]
            self.put(exp, rows[exp])
        return rows

    def test_no_control_is_left_not_fixed(self) -> None:
        for exp in ("E02", "E02b", "E02c", "E04b", "E08"):
            self.assertNotIn("not fixed", self.cfg["experiments"][exp]["pending"], exp)
        self.assertEqual(self.cfg["experiments"]["E02b"]["cells_from"],
                         [{"from": "E02", "cells": [{"x_mode": "S_swap_golden"}, {"x_mode": "V2_uffd_noswap"}]}])
        self.assertEqual(self.cfg["experiments"]["E02c"]["cells_from"], self.cfg["experiments"]["E02b"]["cells_from"])
        self.assertEqual([c["x_mode"] for c in self.cfg["experiments"]["E02c"]["cells"][:2]],
                         ["swap_agent", "swap_agent_turn_end"])

    def test_each_experiment_reads_the_controls_of_the_launch(self) -> None:
        self.fill()
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        self.assertEqual([got[f"NumDen{t}ModeSSwapGoldenVms"] for t in ("Tuned", "Psi", "AgentSwap")], ["1,874"] * 3)
        self.assertEqual([got[f"NumDen{t}ModeVTwoUffdNoswapVms"] for t in ("Tuned", "Psi", "AgentSwap")], ["2,048"] * 3)
        self.assertAlmostEqual(exact["NumDenPsiModeSSwapGoldenWakePFiveZeroMs"], 40.0, places=5)
        self.assertEqual(got["NumDenPsiModeTunedReclaimPsiVms"], "1,880")
        self.assertEqual((got["NumDenAgentSwapModeSwapAgentVms"], got["NumDenAgentSwapModeSwapAgentTurnEndVms"]),
                         ("1,890", "1,895"))
        self.assertEqual((got["NumDenPsiSeeds"], got["NumDenAgentSwapSeeds"], got["NumDenTunedSeeds"]), ("5",) * 3)
        self.assertIn("E02b: 2 cell(s) are read from the rows of E02: ModeSSwapGolden, ModeVTwoUffdNoswap", res.notes)
        # The control's number under E02b names the file under E02 as its source.
        src = next(n["source"] for n in res.numbers if n["macro"] == "NumDenPsiModeSSwapGoldenVms")
        self.assertTrue(src.startswith("results/runs/E02/density.jsonl:"), src)
        self.assertEqual([m for m in res.missing_cells if m.startswith(("E02:", "E02b", "E02c"))], [])

    def test_the_modes_own_columns_pass_the_validator(self) -> None:
        row = {loaders.harness_column_name(k): v
               for k, v in density_row("E02c", 42, mode="swap_agent", gb=96, **ASWAP).items()}
        self.assertEqual(schema.check_row(row), [])
        self.assertTrue(any("aswap_rule_wait_ms must not be negative" in p
                            for p in schema.check_row(dict(row, aswap_rule_wait_ms=-1.0))))
        # A row with no verdict of its own keeps the closed list: an unknown name there is a misspelled one.
        old = {k: v for k, v in row.items() if k != "aswap_row_void"}
        self.assertTrue(any("aswap_rule is not a column of the agent-aware swap mode" in p
                            for p in schema.check_row(old)))

    def test_a_metric_of_one_mode_is_not_asked_of_a_control(self) -> None:
        self.fill()
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        cell = "NumDenAgentSwapModeSwapAgent"
        self.assertAlmostEqual(exact[cell + "AswapReadbackMs"], 500.0, places=9)
        self.assertAlmostEqual(exact[cell + "AswapRuleWaitMs"], 120.0, places=9)
        # The read-backs' time without the wait behind the rule: the first less the second.
        self.assertAlmostEqual(exact[cell + "AswapReadbackMs"] - exact[cell + "AswapRuleWaitMs"], 380.0, places=9)
        self.assertNotIn("NumDenAgentSwapModeSSwapGoldenAswapRuleWaitMs", got)
        self.assertEqual(got["NumDenAgentSwapModeSSwapGoldenAswapRuleWaitSeeds"], "0")

    def test_the_rewake_time_stands_with_the_wait_and_without_it(self) -> None:
        """Read-backs of 500 ms hold a wait of 120 ms: 380 ms without it, and 3 ms in each of 40 re-wakes."""
        rows = [density_row("E02c", s, mode="swap_agent", gb=96, n_ok=1890, wake_p50_ms=50.0,
                            **{**ASWAP, "hook_before_rewake_n": 40}) for s in SEEDS]
        self.put("E02c", rows)
        res = self.run_build(keep_going=True)
        note = [n for n in res.notes if n.startswith("E02c ModeSwapAgent: re-wake time with the wait")]
        self.assertEqual(len(note), 1)
        self.assertIn("re-wake p50 50, read-backs 500 with the wait and 380 without it, mean wait 3 in each of 40 "
                      "re-wake(s)", note[0])

    def test_a_wait_of_zero_is_a_number_like_any_other(self) -> None:
        """The wait is never read as "the rule did not write": 0 and 0.002 ms give the same kind of line."""
        for wait in (0.0, 0.002):
            row = {"mode": "swap_agent", **ASWAP, "aswap_rule_wait_ms": wait}
            self.assertEqual(failures.mode_failure(row), [], wait)

    def test_a_row_void_for_the_sum_check_alone_names_the_check(self) -> None:
        row = {"mode": "swap_agent", **ASWAP, "aswap_row_void": 1, "aswap_row_void_why": "children_sum",
               "aswap_sum_bad": 1, "aswap_sum_checks": 9, "aswap_sum_worst_kib": 29900}
        why = failures.mode_failure(row)
        self.assertEqual(len(why), 1)
        self.assertTrue(why[0].startswith("aswap_row_void=1 (the mode's own rules make the row void for children_sum "
                                          "alone: the sum check failed aswap_sum_bad=1, aswap_sum_checks=9, "
                                          "aswap_sum_worst_kib=29900; "), why[0])
        # Two causes, or another cause: the row is void as before, with no word on the sum check.
        for causes in ("children_sum;hook_error", "hook_error", ""):
            why = failures.mode_failure(dict(row, aswap_row_void_why=causes))
            self.assertEqual(why, ["aswap_row_void=1 (the mode's own rules make the row void)"], causes)

    def test_a_control_that_did_not_run_is_missing_for_every_reader(self) -> None:
        self.fill(without=("V2_uffd_noswap",), turn_end=False)
        res = self.run_build()
        self.assertEqual([m for m in res.missing_cells if m.startswith(("E02:", "E02b", "E02c"))],
                         ["E02: mode=V2_uffd_noswap", "E02b: mode=V2_uffd_noswap", "E02c: mode=swap_agent_turn_end",
                          "E02c: mode=V2_uffd_noswap"])

    def test_a_control_run_that_the_config_excludes_leaves_every_reader(self) -> None:
        rows = self.fill()
        bad = next(r for r in rows["E02"] if r["mode"] == "S_swap_golden" and r["seed"] == 45)
        self.cfg["experiments"]["E02"]["runs"] = {
            str(bad["run_id"]): {"reason": "the swap file was on the wrong drive", "action": "exclude"}}
        got = self.printed(self.run_build())
        for token in ("Tuned", "Psi", "AgentSwap"):
            self.assertEqual((got[f"NumDen{token}Seeds"], got[f"NumDen{token}LeftOut"],
                              got[f"NumDen{token}ModeSSwapGoldenFailed"]), ("4", "1", "1"), token)

    def test_a_contrast_against_the_control_of_another_id(self) -> None:
        """The pressure loop against untuned swap: 20 ms against 40 ms of re-wake p50 is a gain of 50%."""
        self.cfg["contrasts"].append({"experiment": "E02b", "treatment": {"x_mode": "tuned_reclaim_psi"},
                                      "baseline": {"x_mode": "S_swap_golden"}, "metrics": {"wake_p50_ms": "gain"}})
        self.fill()
        res = self.run_build()
        gain = [c for c in res.contrasts if c.experiment == "E02b"]
        self.assertEqual(len(gain), 1)
        self.assertAlmostEqual(gain[0].value, 50.0, places=4)
        self.assertEqual(len(gain[0].pair_values), 5)


class TestScreeningRowsUnderTheSameId(K1):
    """S1: nine settings, once, seed 42, written under E02. The entry E02s builds them, and E02 does not."""

    MODES = ("tuned_zswap", "tuned_zswap_cap", "tuned_memhigh", "tuned_zswap_memhigh", "tuned_noreadahead",
             "tuned_swappiness100", "tuned_ksm", "tuned_nomglru", "tuned_swapdrive", "tuned_all8")

    def fill(self) -> None:
        five = [density_row("E02", s, mode=mode, gb=96, n_ok=1900) for s in SEEDS
                for mode in ("S_swap_golden", "V2_uffd_noswap", "tuned_all")]
        self.put("E02/p1", five)
        once = [density_row("E02", 42, block=9, mode=mode, gb=96, n_ok=1000 + 10 * i,
                            **({"tuned_ksm_sharing_max": 0} if mode == "tuned_ksm" else {}))
                for i, mode in enumerate(self.MODES)]
        self.put("E02/s1", once)

    def test_the_two_kinds_are_built_apart(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenTunedSeeds"], got["NumDenTunedBlocks"]), ("5", "5"))
        self.assertEqual((got["NumDenScreenSeeds"], got["NumDenScreenBlocks"]), ("1", "1"))
        self.assertEqual(got["NumDenScreenModeTunedZswapVms"], "1,000")
        self.assertEqual(got["NumDenScreenModeTunedSwapdriveVms"], "1,080")
        self.assertFalse([name for name in got if name.startswith("NumDenTunedModeTunedZswap")])
        self.assertEqual([m for m in res.missing_cells if m.startswith(("E02:", "E02s"))], [])
        self.assertIn("E02s ModeTunedKsm: KSM MERGED NOTHING in 1 of 1 run(s) (tuned_ksm_sharing_max is 0): the "
                      "cell's numbers are not a KSM result", res.notes)

    def test_the_screening_entry_has_no_row_of_its_own_id(self) -> None:
        self.fill()
        new = loaders.load_new(self.results)
        self.assertEqual(new.experiments(), ["E02"])
        routed = new_numbers._route_cells(new, new_numbers.load_config(self.config_path()))
        self.assertEqual({exp: len(cells) for exp, cells in routed.items()}, {"E02": 3, "E02b": 2, "E02c": 2, "E02s": 10})

    def test_without_the_screening_launch_its_cells_are_listed(self) -> None:
        self.put("E02", [density_row("E02", s, mode="tuned_all", gb=96) for s in SEEDS])
        res = self.run_build()
        self.assertEqual(len([m for m in res.missing_cells if m.startswith("E02s")]), 10)


class TestHuskLaunch(K1):
    """P3: the husk mode at two fleet sizes and the three controls of the launch, all under E08."""

    def fill(self, **odd: object) -> None:
        rows = []
        for s in SEEDS:
            more = odd if s == 44 else {}
            rows += [density_row("E08", s, mode="husk_uffd", fd=65536, vms=2048, n_ok=2048, **{**HUSK, **more}),
                     density_row("E08", s, mode="husk_uffd", fd=65536, vms=256, n_ok=256, **HUSK),
                     density_row("E08", s, mode="V2_uffd_noswap", fd=65536, vms=2048, n_ok=2048),
                     density_row("E08", s, mode="V2_keepalive_noswap", fd=65536, vms=2048, n_ok=600,
                                 end_cause="admission_timeout"),
                     density_row("E08", s, mode="S_swap_golden", gb=96, fd=65536, vms=2048, n_ok=1850)]
        self.put("E08", rows)

    def test_five_cells_and_the_husk_columns_of_the_husk_cells_only(self) -> None:
        self.fill()
        res = self.run_build()
        mine = [n for n in res.numbers if n["experiment"] == "E08"]
        self.assertEqual(len({n["cell"] for n in mine if n["metric"] == "n_ok"}), 5)
        rss = {n["cell"]: float(n["value"]) for n in mine if n["metric"] == "husk_vm_rss_kib_p50" and n["statistic"] == "mean"}
        self.assertEqual(sorted(rss.values()), [4000.0, 4000.0])
        self.assertTrue(all("HuskUffd" in cell for cell in rss))
        self.assertEqual([m for m in res.missing_cells if m.startswith("E08")], [])
        self.assertTrue([n for n in res.notes if n.startswith("E08 ") and "admission_escapes of its 5 run(s)" in n])

    def test_the_bound_is_read_from_the_row(self) -> None:
        self.fill(husk_guest_mapped_kib_max=40, husk_mapped_bound_kib=32)
        with self.assertRaisesRegex(failures.FailedRunError, "husk_guest_mapped_kib_max=40 .a parked VM kept more "
                                                             "than 32 KiB of its guest memory mapped"):
            self.run_build()

    def test_a_bound_above_the_ruled_one_is_not_the_controls(self) -> None:
        self.assertEqual(failures.mode_failure({"mode": "husk_uffd", **HUSK, "husk_mapped_bound_kib": 128}),
                         ["husk_mapped_bound_kib=128 (the bound of the control is 64 KiB)"])
        self.assertEqual(failures.mode_failure({"mode": "husk_uffd", **HUSK, "husk_guest_mapped_kib_max": 64}), [])
        row = {k: v for k, v in HUSK.items() if k != "husk_mapped_bound_kib"}  # a row of an earlier head
        self.assertEqual(failures.mode_failure({"mode": "husk_uffd", **row, "husk_guest_mapped_kib_max": 65})[0][:28],
                         "husk_guest_mapped_kib_max=65")


SHAPE = {"boot": "golden", "guest_mem_mb": 672, "guest_heap_mb": 512, "vcpus": 1, "page_size": "4k", "track_dirty": 1,
         "net_device": "none", "touch": "scattered", "hugepages_used": 0, "thp_kb": 0, "ram_peak_mb": 9000.0}
HEAP_KIB = 256 * 512 * 1024  # 256 VMs with a heap of 512 MiB, in KiB


class TestShapeCells(K1):
    """E06 holds rows of two kits: the limit cells of the first, and the shape cells of the second (E06s)."""

    def fill(self, thp_kb: int = HEAP_KIB) -> None:
        for s in SEEDS:
            first = [density_row("E06", s, fd=fd, vms=256, n_ok=256) for fd in (1024, 4096, 65536, 1048576)]
            self.put(f"E06/m1-{s - 41}", first, [x for r in first for x in samples_of(r, 3072.0 * f(s))])
            cold = {**SHAPE, "boot": "cold", "track_dirty": 0}
            second = [
                density_row("E06", s, block=s - 36, fd=4096, vms=256, n_ok=256, **SHAPE),
                density_row("E06", s, block=s - 36, fd=4096, vms=256, n_ok=256, more_extra="guest_mem_mb=128",
                            **{**SHAPE, "guest_mem_mb": 128, "guest_heap_mb": 64}),
                density_row("E06", s, block=s - 36, mode="S0_noswap_unique", vms=256, n_ok=256, **cold),
                density_row("E06", s, block=s - 36, mode="S0_noswap_unique", vms=256, n_ok=256, more_extra="page_size=2m",
                            **{**cold, "page_size": "2m", "hugepages_used": 86016, "ram_peak_mb": 700.0}),
                density_row("E06", s, block=s - 36, mode="S0_noswap_unique", vms=256, n_ok=256, live_vms=256,
                            more_extra="page_size=thp", **{**cold, "page_size": "thp", "thp_kb": thp_kb})]
            self.put(f"E06/p1-{s - 41}", second, [x for r in second for x in samples_of(r, 3584.0 * f(s))])

    def test_the_rows_of_the_two_kits_are_built_apart(self) -> None:
        self.fill()
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        # The first kit's limit cells: the names and the values that they had.
        self.assertAlmostEqual(exact["NumDenKernelMemFdLimitFourZeroNineSixKernelPerVm"], 3.0, places=9)
        self.assertEqual((got["NumDenKernelMemSeeds"], got["NumDenKernelMemBlocks"]), ("5", "5"))
        base = "NumDenShapeModeSZeroNoswapGoldenFdLimitFourZeroNineSixNTwoFiveSix"
        self.assertAlmostEqual(exact[base + "KernelPerVm"], 3.5, places=9)
        self.assertEqual((got["NumDenShapeSeeds"], got["NumDenShapeBlocks"]), ("5", "5"))
        self.assertEqual(len([m for m in res.missing_cells if m.startswith("E06s")]), 13)  # 18 planned, 5 ran
        self.assertIn("E06s: mode=S1_swap_96g_golden, no guest_mem_mb", res.missing_cells)  # a key that must be absent
        self.assertEqual([m for m in res.missing_cells if m.startswith("E06:")], [])
        self.assertFalse([n for n in res.notes if n.startswith("E06s") and "does not name it" in n])

    def test_a_cell_of_both_kits_is_printed_side_by_side_and_never_pooled(self) -> None:
        """The limit 4,096 ran in both kits: 3,072 KiB a VM in the first, 3,584 in the second. 3.000 and 3.500 MiB."""
        self.fill()
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        side = [n for n in res.notes if n.startswith("E06s ") and "THE SAME CELL RAN UNDER E06" in n
                and "kernel_per_vm_mb" in n]
        self.assertEqual(len(side), 1)
        self.assertIn("kernel_per_vm_mb: 3.000 there (5 run(s)) and 3.500 here (5 run(s)), side by side as a repeat",
                      side[0])
        # Each kit's value is its own: neither holds ten runs, and neither is the mean of the two.
        self.assertEqual((got["NumDenKernelMemSeeds"], got["NumDenShapeSeeds"]), ("5", "5"))
        first = exact["NumDenKernelMemFdLimitFourZeroNineSixKernelPerVm"]
        second = exact["NumDenShapeModeSZeroNoswapGoldenFdLimitFourZeroNineSixNTwoFiveSixKernelPerVm"]
        self.assertAlmostEqual(first, 3.0, delta=0.05)
        self.assertAlmostEqual(second, 3.5, delta=0.05)
        self.assertEqual([c for c in res.contrasts if c.experiment in ("E06", "E06s")], [])
        # A cell that only one kit ran has no such line.
        self.assertFalse([n for n in res.notes if "THE SAME CELL RAN" in n and "GuestMemMb" in n])

    def test_the_descriptor_table_size_of_a_sample_is_reported(self) -> None:
        """Four limit cells of one launch: the last milestone with a VM process says 256, and the note says so."""
        rows = [density_row("E06", s, fd=fd, vms=256, n_ok=256) for s in SEEDS for fd in (1024, 4096, 65536, 1048576)]
        samples = [x for r in rows for x in samples_of(r, 3072.0 * f(int(r["seed"])))]
        for x in samples:
            if x["status"] == "ok":  # a sample with no VM process has no such key
                x["vm_fdsize"] = 64 if x["live_vms"] < 64 else 256
        self.put("E06", rows, samples)
        res = self.run_build()
        notes = [n for n in res.notes if n.startswith("E06 ") and "vm_fdsize at the last milestone" in n]
        self.assertEqual(len(notes), 4)
        self.assertTrue(all("in 5 of 5 run(s): 256 to 256. It is the size of the descriptor table" in n for n in notes))

    def test_a_pool_cell_has_no_cgroup_total(self) -> None:
        self.fill()
        res = self.run_build()
        total = {n["cell"] for n in res.numbers if n["experiment"] == "E06s" and n["metric"] == "ram_peak_mb"
                 and n["statistic"] == "mean"}
        self.assertEqual(len(total), 4)  # five cells ran, and the cell with pool pages is not among these
        self.assertFalse([cell for cell in total if "PageSizeTwom" in cell or "PageSizeTwoM" in cell])
        slopes = {n["cell"] for n in res.numbers if n["experiment"] == "E06s" and n["metric"] == "kernel_per_vm_mb"
                  and n["statistic"] == "geometric mean"}
        self.assertEqual(len(slopes), 5)  # the kernel-memory keys are built for every cell
        self.assertTrue([n for n in res.notes if n.startswith("E06s: 5 row(s) of a cell with huge pages from the pool "
                                                              "have no value for ram_peak_mb")])

    def test_a_live_golden_row_is_read_with_tracking_off(self) -> None:
        self.fill()
        res = self.run_build()
        self.assertIn("E06s: 10 row(s) of a live baseline from the golden snapshot say track_dirty 1, and their VMs "
                      "have tracking off: the load request of such a VM sends no tracking key. The build reads the "
                      "column as 0", res.notes)

    def test_the_dirty_memory_of_a_turn_stands_beside_each_guest_size(self) -> None:
        self.fill()
        notes = [n for n in self.run_build().notes if "one turn dirties" in n]
        self.assertEqual(len(notes), 5)
        small = next(n for n in notes if "GuestMemMbOneTwoEight" in n)
        self.assertTrue(small.endswith("guest of 128 MiB with a heap of 64 MiB, scattered touches: one turn dirties "
                                       "27.6 MiB (measured on the guest program)"), small)
        self.assertTrue(any(n.endswith("guest of 672 MiB with a heap of 512 MiB, scattered touches: one turn dirties "
                                       "35.2 MiB (measured on the guest program)") for n in notes))
        self.assertAlmostEqual(new_numbers.scattered_dirty_mib(1888, "scattered")[0], 9262 * 4 / 1024, places=9)
        self.assertEqual(new_numbers.scattered_dirty_mib(64, "dense"), (36.5, "every draw is its own page"))

    def test_a_cell_with_transparent_huge_pages_counts_only_near_vms_times_heap(self) -> None:
        self.assertEqual(failures.THP_TOLERANCE, 0.10)
        row = {"page_size": "thp", "live_vms": 256, "guest_heap_mb": 512, "guest_mem_mb": 672}
        low, high = 0.9 * HEAP_KIB, 1.1 * 256 * 672 * 1024
        for thp_kb, good in ((HEAP_KIB, True), (int(low) + 1, True), (int(low) - 1, False), (int(high), True),
                             (int(high) + 2, False), (0, False), (10240, False)):
            with self.subTest(thp_kb=thp_kb):
                self.assertEqual(failures.thp_failure(dict(row, thp_kb=thp_kb)) == [], good)
        self.assertEqual(failures.thp_failure({"page_size": "4k", "thp_kb": 0}), [])
        self.assertRegex(failures.thp_failure({"page_size": "thp", "thp_kb": 5})[0], "needs thp_kb, live_vms")
        self.fill(thp_kb=10240)  # the host setting was not made: the cell is the cold control again
        with self.assertRaisesRegex(failures.FailedRunError, "E06s: 5 run.*thp_kb=10240 is not near the 256 live "
                                                             "VM.s. times the heap of 512 MiB"):
            self.run_build()


TIER = 3 * 2 ** 30  # the CPU KV tier of 3 GiB
CHUNK = 14680064  # the run script's chunk size: one block of 256 tokens of the 7B model


def fleet_row(seed: int, evict: str, sched: str, *, block: int, base: float, **more: object) -> dict[str, object]:
    """One row of the fleet harness for a replay of a trace fleet, with the columns of its current head."""
    m = {"makespan_s": round(base * f(seed), 6), "ttft_p50_ms": round(200.0 * f(seed), 6),
         "ttft_p95_ms": round(900.0 * f(seed), 6), "nvme_read_gb": round(base / 50 * f(seed), 6), "errors": 0,
         "oom_kills": 0, "verified_agents": 36, "verify_planned": 36, "completed_turns": 400, "planned_turns": 400,
         "evict_source": "server", "kv_capacity_blocks": 219, "kv_chunk_bytes": CHUNK}
    m.update(more)
    return synth.make_row(m, experiment_id="E11b", seed=seed, evict=evict, sched=sched, fleet_n=48,
                          workload_id=f"copilot-n48-s{seed}-v2", workload_sha=f"a3f1c0de9b7e2d{seed}",
                          cell_extra=f"block={block};cpu_kv_gb=3.0")


class TestGpuRows(K1):
    """E-KV-1b: GA holds arrival order and GB the deadline key, both under E11b, one launch each for a seed."""

    def fill(self, **odd: object) -> None:
        rows = []
        for s in SEEDS:
            for sched, block in (("fcfs", s - 41), ("vft", s - 36)):
                for evict, base in (("lru", 100.0), ("lru_logged", 100.0), ("phase_eta_v1", 80.0), ("ttl_hold", 90.0),
                                    ("idle_share", 95.0), ("arc", 99.0), ("closed_only", 85.0)):
                    more = odd if (s, sched, evict) == (44, "vft", "ttl_hold") else {}
                    rows.append(fleet_row(s, evict, sched, block=block, base=base, **more))
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)

    def test_one_scheduler_in_each_entry_and_no_contrast_across(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumFleetEvictSeeds"], got["NumFleetEvictDeadlineSeeds"]), ("5", "5"))
        self.assertEqual((got["NumFleetEvictBlocks"], got["NumFleetEvictDeadlineBlocks"]), ("5", "5"))
        by_exp: dict[str, list] = {}
        for c in res.contrasts:
            by_exp.setdefault(c.experiment, []).append(c)
        self.assertEqual({exp: len(cs) for exp, cs in by_exp.items()}, {"E11b": 6, "E11e": 6})
        for c in res.contrasts:  # each gain is inside one scheduler: 80 s against 100 s, 85 s against 100 s
            if c.metric == "makespan_s":
                self.assertIn(round(c.value, 3), (20.0, 15.0), c.name)
            self.assertEqual("Vft" in c.name, c.experiment == "E11e", c.name)
        # No 96-agent cell is planned today: one that did not run is no fault, and none is listed as missing.
        self.assertEqual([m for m in res.missing_cells if m.startswith(("E11b", "E11e"))], [])
        self.assertFalse([name for name in got if "NNineSix" in name])

    def test_seven_orders_with_lru_through_the_plugin(self) -> None:
        cells = self.cfg["experiments"]["E11b"]["cells"]
        self.assertEqual(len(cells), 7)
        self.assertEqual({c["fleet_n"] for c in cells}, {"48"})
        self.assertEqual(sorted({c["evict"] for c in cells}),
                         ["arc", "closed_only", "idle_share", "lru", "lru_logged", "phase_eta_v1", "ttl_hold"])
        self.assertEqual({c["sched"] for c in cells}, {"fcfs"})
        self.assertEqual({c["sched"] for c in self.cfg["experiments"]["E11e"]["cells"]}, {"vft"})

    def test_a_level_that_the_server_did_not_name_gets_a_line(self) -> None:
        self.fill(evict_source="launched")
        notes = [n for n in self.run_build().notes if "EVICTION LEVEL" in n]
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith("E11e ") and notes[0].endswith(
            "EVICTION LEVEL NOT READ FROM THE SERVER in 1 of 5 run(s) (evict_source=launched): the level rests on "
            "the command that started the server: the server's log did not name the level"), notes[0])

    def test_a_chunk_of_two_blocks_is_reported(self) -> None:
        self.fill(kv_capacity_blocks=109)
        notes = [n for n in self.run_build().notes if "CHUNK SIZE DIFFERS" in n]
        self.assertEqual(len(notes), 1)
        self.assertIn("109 chunks in the tier of 3 GiB are 29552527 bytes each, 2.013 times the named 1.46801e+07",
                      notes[0])
        self.fill()  # 219 chunks: the tier over the chunk size, rounded down
        self.assertFalse([n for n in self.run_build().notes if "CHUNK SIZE" in n])

    def test_a_seed_has_one_fleet_file_for_each_fleet_size(self) -> None:
        """One launch runs 48 and 96 agents on two fleet files of its seed. Each size is held to one file."""
        rows = []
        for s in SEEDS:
            for evict, base in (("lru", 100.0), ("phase_eta_v1", 80.0)):
                rows.append(fleet_row(s, evict, "fcfs", block=s - 41, base=base))
                big = fleet_row(s, evict, "fcfs", block=s - 41, base=2 * base, verified_agents=70, verify_planned=70)
                big.update(fleet_n=96, workload_id=f"copilot-n96-s{s}-v2", workload_sha=f"b4f1c0de9b7e2d{s}")
                rows.append(big)
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        got = self.printed(self.run_build())
        self.assertIn("NumFleetEvictPhaseEtaVOneFcfsNNineSixMakespanSec", got)
        self.assertIn("NumFleetEvictPhaseEtaVOneFcfsNFourEightMakespanSec", got)
        # Two files for one size of one seed are still refused.
        rows[1]["workload_sha"] = "c5f1c0de9b7e2d99"
        rows[3]["workload_sha"] = "d6f1c0de9b7e2d99"
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        with self.assertRaises(new_numbers.ComparableError) as e:
            self.run_build()
        self.assertIn("every run of a replicate has the same workload_sha", str(e.exception))

    def test_the_servers_facts_void_a_row_or_are_counted_as_not_confirmed(self) -> None:
        plugin = {"evict": "phase_eta_v1", "enforce_eager": 1, "cell_extra": "block=1;cpu_kv_gb=3.0;kv_cache_memory=4305704714",
                  "kv_memory_ok": 1, "cuda_graphs": "", "phase_table_published": 1, "access_log_bytes": 5000}
        self.assertEqual(failures.server_fact_failure(plugin), [])
        self.assertEqual(failures.server_fact_failure(dict(plugin, kv_memory_ok=0)),
                         ["kv_memory_ok=0 (the server did not take the KV memory size that was asked for)"])
        self.assertEqual(failures.server_fact_failure(dict(plugin, phase_table_published=0)),
                         ["phase_table_published=0 (the phase table was not published in a cell of the eviction plugin)"])
        for size in ("", 0):
            self.assertEqual(len(failures.server_fact_failure(dict(plugin, access_log_bytes=size))), 1, size)
        # An empty value keeps the row: the log had no such line. It is counted as not confirmed.
        for column in ("kv_memory_ok", "phase_table_published"):
            row = dict(plugin, **{column: ""})
            self.assertEqual(failures.server_fact_failure(row), [], column)
            self.assertTrue(failures.not_confirmed(row, column), column)
        # Graphs are asked of a cell with graphs only, and the plugin's facts of a plugin cell only.
        graphs = dict(plugin, enforce_eager=0)
        self.assertTrue(failures.not_confirmed(graphs, "cuda_graphs"))
        self.assertEqual(failures.server_fact_failure(dict(graphs, cuda_graphs=0)),
                         ["cuda_graphs=0 (the server captured no graphs in a cell with graphs)"])
        self.assertEqual(failures.server_fact_failure(dict(plugin, cuda_graphs=0)), [])
        stock = dict(plugin, evict="lru", phase_table_published=0, access_log_bytes="")
        self.assertEqual(failures.server_fact_failure(stock), [])
        # A row of a head without the columns is not judged by them.
        self.assertEqual(failures.server_fact_failure({"evict": "phase_eta_v1", "enforce_eager": 0, "cell_extra": ""}), [])

    def test_the_count_of_rows_that_the_log_did_not_confirm_is_a_macro(self) -> None:
        """Every cell asked for a KV memory size. In 3 runs of the deadline launches the log had no line for it."""
        rows = []
        for s in SEEDS:
            for sched, block in (("fcfs", s - 41), ("vft", s - 36)):
                for evict, base in (("lru", 100.0), ("phase_eta_v1", 80.0)):
                    no_line = sched == "vft" and evict == "lru" and s >= 44
                    row = fleet_row(s, evict, sched, block=block, base=base, kv_memory_ok="" if no_line else 1,
                                    cuda_graphs="", phase_table_published="" if (s, sched) == (42, "fcfs") else 1,
                                    access_log_bytes=4096 if evict != "lru" else "")
                    row["cell_extra"] += ";kv_cache_memory=4305704714"
                    rows.append(row)
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        got = self.printed(self.run_build())
        self.assertEqual((got["NumFleetEvictKvMemoryNotConfirmed"], got["NumFleetEvictDeadlineKvMemoryNotConfirmed"]),
                         ("0", "3"))
        self.assertEqual((got["NumFleetEvictPhaseTableNotConfirmed"], got["NumFleetEvictDeadlinePhaseTableNotConfirmed"]),
                         ("1", "0"))
        self.assertNotIn("NumFleetEvictCudaGraphsNotConfirmed", got)  # no cell with graphs in this experiment

    def test_a_cell_with_the_kv_option_and_one_without_it_are_two_cells(self) -> None:
        rows = [fleet_row(s, "lru", "fcfs", block=s - 41, base=100.0) for s in SEEDS]
        for r in rows[:2]:  # two seeds ran with the option, three without it
            r["cell_extra"] += ";kv_cache_memory=4305704714"
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        with self.assertRaises(new_numbers.ReplicateError) as e:  # never pooled: each kind of cell lacks seeds
            self.run_build()
        self.assertIn("planned run(s) have no row", str(e.exception))

    def test_the_three_numbers_beside_the_table_are_macros(self) -> None:
        """35 runs in each entry. One run of the deadline launches says that its level was not read from the server."""
        self.fill(evict_source="launched")
        got = self.printed(self.run_build())
        self.assertEqual((got["NumFleetEvictEvictSourceRows"], got["NumFleetEvictEvictSourceServer"],
                          got["NumFleetEvictKvCapacityBlocks"]), ("35", "35", "219"))
        self.assertEqual((got["NumFleetEvictDeadlineEvictSourceRows"], got["NumFleetEvictDeadlineEvictSourceServer"],
                          got["NumFleetEvictDeadlineKvCapacityBlocks"]), ("35", "34", "219"))
        self.assertEqual(got["NumFleetEvictCpuKvGb"], "3")  # the size of the server's CPU tier, the same in every run
        self.assertNotIn("NumFleetEvictGpuKvGb", got)  # no row names the server's KV memory

    def test_the_servers_kv_memory_is_a_macro_when_every_run_names_the_same(self) -> None:
        rows = [fleet_row(s, evict, "fcfs", block=s - 41, base=100.0, kv_memory_log_gib=4.01)
                for s in SEEDS for evict in ("lru", "phase_eta_v1")]
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        self.assertEqual(self.printed(self.run_build())["NumFleetEvictGpuKvGb"], "4.01")
        rows[3]["kv_memory_log_gib"] = 3.5  # one run on another size: no one value, so no macro
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        self.assertNotIn("NumFleetEvictGpuKvGb", self.printed(self.run_build()))

    def test_runs_with_two_chunk_counts_have_no_macro_for_the_count(self) -> None:
        self.fill(kv_capacity_blocks=438, kv_chunk_bytes=CHUNK // 2)
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual(got["NumFleetEvictKvCapacityBlocks"], "219")
        self.assertNotIn("NumFleetEvictDeadlineKvCapacityBlocks", got)
        self.assertIn("E11e: the runs do not all have one chunk count (kv_capacity_blocks: 219, 438), so the experiment "
                      "has no macro for it", res.notes)

    def test_a_ttl_hold_row_of_another_chunk_count_gets_a_mark(self) -> None:
        self.fill(kv_capacity_blocks=438, kv_chunk_bytes=CHUNK // 2)  # the true size: no other line for the run
        res = self.run_build()
        marks = [n for n in res.notes if "TTL_HOLD WITH A CHUNK COUNT THAT IS NOT 219" in n]
        self.assertEqual(len(marks), 1)
        self.assertTrue(marks[0].startswith("E11e TtlHoldVftNFourEight: TTL_HOLD WITH A CHUNK COUNT THAT IS NOT 219 in "
                                            "1 of 5 run(s)"), marks[0])
        self.assertIn("(438)", marks[0])

    def test_the_chunk_size_from_the_tier_and_the_count(self) -> None:
        true, ratio, differs = kv_working_set.chunk_bytes_of_tier(TIER, 219, CHUNK)
        self.assertEqual((round(true), differs), (round(TIER / 219), False))
        self.assertAlmostEqual(ratio, TIER / 219 / CHUNK, places=12)
        self.assertEqual(kv_working_set.chunk_bytes_of_tier(TIER, 109, CHUNK)[2], True)
        self.assertEqual(kv_working_set.chunk_bytes_of_tier(TIER, 220, CHUNK)[2], True)  # more chunks than fit
        start = {"ev": "start", "schema": kv_working_set.SCHEMA, "capacity_blocks": 2, "block_bytes": 2 ** 20}
        log = [start] + [{"ev": "hit", "tier": "cpu", "block": b, "bytes": 2 ** 20} for b in "ABAB"]
        plain = kv_working_set.summary(log)
        fixed = kv_working_set.summary(log, kv_tier_bytes=8 * 2 ** 20)  # two chunks in 8 MiB: 4 MiB each
        self.assertEqual((fixed["chunk_bytes"], fixed["chunk_ratio"], fixed["chunk_differs"]), (4 * 2 ** 20, 4.0, True))
        self.assertEqual(fixed["working_set_bytes"], 4 * plain["working_set_bytes"])
        self.assertNotIn("chunk_bytes", plain)

    def test_the_new_scheduler_keys_pass_the_validator(self) -> None:
        for sched in ("aging", "attained", "vtc"):
            self.assertEqual(schema.check_row(fleet_row(42, "phase_eta_v1", sched, block=1, base=80.0)), [], sched)


REFERENCE_HEADER = ["schema", "run_id", "experiment_id", "seed", "evict", "sched", "fleet_n", "workload_id", "workload_sha",
                    "block", "access_log", "status", "note", "stream", "capacity_blocks", "block_bytes", "refs", "live_hits",
                    "live_misses", "reference_hits", "reference_misses", "gap_blocks", "gap_tokens", "gap_bytes"]
# Misses under the order that ran, and under the offline reference on the same sequence.
REFERENCE_MISSES = {"lru_logged": (400, 200), "phase_eta_v1": (250, 150)}
REFERENCE_NOTES = {"stock_level": "vLLM's own class; it writes no access log",
                   "no_side_file": "the side file is not next to the log",
                   "log_not_found": "no file of this name is under the access-log folders",
                   "empty_log": "the access log has 0 bytes"}


def reference_line(row: dict[str, object], *, status: str = "", live: int | None = None, least: int | None = None,
                   refs: int = 1000, block_bytes: int = 4096) -> dict[str, object]:
    """The line of one call in kv_reference.csv, as benchmarks/kv_reference.py writes it (256 tokens in a block)."""
    line: dict[str, object] = {c: "" for c in REFERENCE_HEADER}
    line.update({k: row[k] for k in REFERENCE_HEADER[1:9]}, schema="copack-kv-reference/1")
    status = status or ("stock_level" if row["evict"] in ("lru", "arc") else "ok")
    line["status"] = status
    if status == "ok":
        a, b = REFERENCE_MISSES.get(str(row["evict"]), (300, 200))
        live, least = a if live is None else live, b if least is None else least
        line.update(stream=f"vllm:{row['evict']}", capacity_blocks=219, block_bytes=block_bytes, refs=refs,
                    live_hits=refs - live, live_misses=live, reference_hits=refs - least, reference_misses=least,
                    gap_blocks=live - least, gap_tokens=(live - least) * 256, gap_bytes=(live - least) * block_bytes)
    elif status == "no_operation":
        line.update(refs=0, note="no request asked for a block of the CPU tier")
    else:
        line["note"] = REFERENCE_NOTES[status]
    return line


def write_reference(results: Path, lines: list[dict[str, object]], exp: str = "E11b") -> None:
    path = results / "kv_reference" / exp / "kv_reference.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=REFERENCE_HEADER)
        w.writeheader()
        w.writerows(lines)


class TestMissGap(K1):
    """E-KV-4: the miss gap to the offline reference, from the reference file of the launch, joined on run_id.

    LRU through the plugin misses 400 blocks and the reference 200 on the
    same sequence: a gap of 200. The paper's order misses 250 against 150: a
    gap of 100, so it closed 50% of LRU's gap.
    """

    ORDERS = (("lru", 100.0), ("lru_logged", 100.0), ("phase_eta_v1", 80.0), ("ttl_hold", 90.0), ("idle_share", 95.0),
              ("arc", 99.0), ("closed_only", 85.0))
    LRU, OURS = "NumFleetEvictLruLoggedFcfsNFourEight", "NumFleetEvictPhaseEtaVOneFcfsNFourEight"
    OURS_CELL = {"evict": "phase_eta_v1", "sched": "fcfs", "fleet_n": "48"}

    def fill(self, odd: dict | None = None, orders=None) -> list[dict[str, object]]:
        """The rows of the arrival-order launches, and a line of the reference file for each. ``odd``: (seed, evict)
        to the line's own values, or to None for a call that has no line."""
        odd = odd or {}
        self.rows = [fleet_row(s, evict, "fcfs", block=s - 41, base=base) for s in SEEDS for evict, base in orders or self.ORDERS]
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", self.rows)
        lines = [reference_line(r, **odd.get((r["seed"], r["evict"]), {})) for r in self.rows
                 if odd.get((r["seed"], r["evict"]), {}) is not None]
        write_reference(self.results, lines)
        return lines

    def test_known_answer_of_the_gap_and_of_the_share_that_was_closed(self) -> None:
        # Gaps for each 1,000 requests, seeds 42 to 46. Ours: 50, 18, 100, 100, 100 (seed 44 has 200 blocks on
        # 2,000 requests). Logged LRU: 200, 20, 200, 200, 200. The pairs' shares are 75, 10, 50, 50 and 50.
        self.fill({(42, "phase_eta_v1"): {"live": 200}, (43, "phase_eta_v1"): {"live": 168},
                   (43, "lru_logged"): {"live": 220}, (44, "phase_eta_v1"): {"live": 350, "refs": 2000}})
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        want = {self.LRU + "MissGapBlocks": "164.0", self.LRU + "MissGapBlocksMin": "20.0",
                self.LRU + "MissGapBlocksMax": "200.0", self.LRU + "MissGapPerThousand": "164.00",
                self.OURS + "MissGapBlocks": "93.6", self.OURS + "MissGapBlocksMin": "18.0",  # (50 + 18 + 200 + 2 x 100) / 5
                self.OURS + "MissGapBlocksMax": "200.0", self.OURS + "MissGapPerThousand": "73.60",  # 368 / 5
                self.OURS + "MissGapPerThousandMin": "18.00", self.OURS + "MissGapPerThousandMax": "100.00",
                self.OURS + "MissGapTokens": "23,961.6", self.OURS + "MissGapBytes": "383,385.6",
                self.OURS + "KvLiveMisses": "243.6", self.OURS + "KvReferenceMisses": "150.0",
                self.OURS + "KvRequests": "1,200.0", self.OURS + "MissGapSeeds": "5", self.LRU + "MissGapSeeds": "5",
                # Pooled: 1 - 368 / 820. The mean of the five shares would be 47.0: seed 43 has a small gap to close.
                self.OURS + "MissGapClosedPct": "55.1", self.OURS + "MissGapClosedPctMin": "10.0",
                self.OURS + "MissGapClosedPctMax": "75.0", self.OURS + "MissGapClosedPctSeeds": "5"}
        self.assertEqual({k: got.get(k) for k in want}, want)
        self.assertAlmostEqual(self.exact(res)[self.OURS + "MissGapClosedPct"], 100.0 * (1.0 - 368.0 / 820.0), places=9)
        self.assertTrue([n for n in res.notes if n.startswith(
            "E11b EvictPhaseEtaVOneFcfsNFourEight: REQUEST COUNTS DIFFER by more than 2% in 1 of 5 pair(s)")
            and "(2000 requests against 1000)" in n])
        # The baseline has no share of its own gap, and a stock level has no line with a count.
        self.assertNotIn(self.LRU + "MissGapClosedPct", got)
        self.assertFalse([n for n in got if "MissGap" in n and not n.startswith((self.LRU, self.OURS))])
        # The numbers of the rows themselves do not change with the file.
        self.assertEqual(got["NumFleetEvictSeeds"], "5")

    def test_only_an_ok_line_gives_numbers_and_no_operation_is_a_real_zero_of_requests(self) -> None:
        self.fill({(43, "phase_eta_v1"): {"status": "no_side_file"}, (45, "phase_eta_v1"): None,
                   (44, "lru_logged"): {"status": "no_operation"}})
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        self.assertEqual((got[self.OURS + "MissGapSeeds"], got[self.LRU + "MissGapSeeds"]), ("3", "4"))
        self.assertEqual(got[self.LRU + "KvRequests"], "800.0")  # four calls with 1,000 requests and one with 0
        self.assertEqual(got[self.LRU + "MissGapBlocks"], "200.0")  # the call with no request has no gap
        # Seeds 42 and 46 have an ok line in both cells.
        self.assertEqual((got[self.OURS + "MissGapClosedPct"], got[self.OURS + "MissGapClosedPctSeeds"]), ("50.0", "2"))
        ours = [n for n in res.notes if n.startswith("E11b EvictPhaseEtaVOneFcfsNFourEight: NO MISS GAP for 2 of 5 run(s)")]
        self.assertEqual(len(ours), 1)
        self.assertIn("(no_side_file: the side file is not next to the log)", ours[0])
        self.assertIn("(no line in the file)", ours[0])
        self.assertTrue([n for n in res.notes if n.startswith("E11b EvictLruLoggedFcfsNFourEight: NO MISS GAP for 1 of 5")
                         and "(no_operation: 0 requests)" in n])

    def test_a_cell_with_no_ok_line_stops_or_is_listed_and_gets_notrun(self) -> None:
        lost = {(s, "phase_eta_v1"): {"status": "log_not_found"} for s in SEEDS}
        self.fill(lost)
        res = self.run_build(keep_going=True, stop_on_missing_cells=True)
        self.assertIn("E11b EvictPhaseEtaVOneFcfsNFourEight: the cell (evict=phase_eta_v1, sched=fcfs, fleet_n=48) has no "
                      "run with an ok line in the reference file", res.stopped["E11b"])
        self.assertIn("List the cell under kv_reference.absent with a reason", res.stopped["E11b"])
        # Without the command line's stop the cell has no miss-gap name, and the report says why.
        res = self.run_build()
        self.assertFalse([n for n in self.printed(res) if n.startswith(self.OURS + "MissGap")])
        self.assertTrue([n for n in res.notes if "has no run with an ok line in the reference file" in n])
        # Listed: the miss-gap names of the cell are NOTRUN, its counts are 0, and its other names stay numbers.
        self.cfg["experiments"]["E11b"]["kv_reference"]["absent"] = [
            {"cell": self.OURS_CELL, "reason": "the access logs of the launch were not copied"}]
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        for name in ("MissGapBlocks", "MissGapBlocksMin", "MissGapBlocksMax", "MissGapPerThousand", "MissGapPerThousandMax",
                     "MissGapTokens", "MissGapBytes", "KvRequests", "KvLiveMisses", "KvReferenceMisses",
                     "MissGapClosedPct", "MissGapClosedPctMin", "MissGapClosedPctMax"):
            self.assertEqual(got[self.OURS + name], "NOTRUN", name)
        self.assertEqual((got[self.OURS + "MissGapSeeds"], got[self.OURS + "MissGapClosedPctSeeds"]), ("0", "0"))
        self.assertEqual(got[self.LRU + "MissGapBlocks"], "200.0")
        self.assertNotEqual(got[self.OURS + "MakespanSec"], "NOTRUN")
        self.assertTrue([n for n in res.notes if "MISS GAP NOT RUN" in n and "the access logs of the launch were not copied" in n])
        # A listed cell that has an ok line stops the experiment.
        self.fill()
        with self.assertRaises(new_numbers.PlannedCellError) as e:
            self.run_build()
        self.assertIn("lists the cell's miss gap as absent, and 5 of its runs have an ok line", str(e.exception))

    def test_no_reference_file_and_a_baseline_with_no_number(self) -> None:
        self.fill()
        (self.results / "kv_reference" / "E11b" / "kv_reference.csv").unlink()
        res = self.run_build(keep_going=True, stop_on_missing_cells=True)
        self.assertIn("has no run with an ok line in the reference file", res.stopped["E11b"])
        self.assertTrue([n for n in res.notes if n.startswith("E11b: NO REFERENCE FILE: results/kv_reference/E11b/")])
        # The baseline is listed as absent: the other cell keeps its own gap, and the share has no number.
        self.fill({(s, "lru_logged"): {"status": "empty_log"} for s in SEEDS})
        self.cfg["experiments"]["E11b"]["kv_reference"]["absent"] = [
            {"cell": {"evict": "lru_logged", "sched": "fcfs", "fleet_n": "48"}, "reason": "the logs were empty"}]
        got = self.printed(self.run_build(stop_on_missing_cells=True))
        self.assertEqual((got[self.OURS + "MissGapBlocks"], got[self.OURS + "MissGapClosedPct"],
                          got[self.OURS + "MissGapClosedPctSeeds"]), ("100.0", "NOTRUN", "0"))
        self.assertEqual((got[self.LRU + "MissGapBlocks"], got[self.LRU + "MissGapSeeds"]), ("NOTRUN", "0"))

    def test_a_share_below_zero_stays_and_a_baseline_gap_of_zero_leaves_its_pair_out(self) -> None:
        # Ours misses 500 against 150 on every seed: a gap of 350, which is 75% above logged LRU's 200.
        odd = {(s, "phase_eta_v1"): {"live": 500} for s in SEEDS}
        self.fill({**odd, (45, "lru_logged"): {"live": 200}})  # seed 45: logged LRU is at the reference
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        self.assertEqual((got[self.OURS + "MissGapClosedPct"], got[self.OURS + "MissGapClosedPctSeeds"]), ("-75.0", "4"))
        self.assertTrue([n for n in res.notes if "the baseline's gap is 0 blocks in the pair of 1 run(s)" in n])
        # No pair is left: the share has no number, and the cell keeps its own gap.
        self.fill({**odd, **{(s, "lru_logged"): {"live": 200} for s in SEEDS}})
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        self.assertEqual((got[self.OURS + "MissGapClosedPct"], got[self.OURS + "MissGapClosedPctMin"],
                          got[self.OURS + "MissGapClosedPctSeeds"], got[self.OURS + "MissGapBlocks"]),
                         ("NOTRUN", "NOTRUN", "0", "350.0"))
        self.assertTrue([n for n in res.notes if n.startswith("E11b EvictPhaseEtaVOneFcfsNFourEight: NO SHARE OF THE GAP")])

    def test_a_cell_that_did_not_run_at_all_has_its_miss_gap_names_too(self) -> None:
        self.fill(orders=[o for o in self.ORDERS if o[0] != "phase_eta_v1"])
        self.cfg["experiments"]["E11b"]["not_run"] = [{"cell": self.OURS_CELL, "reason": "the line did not fit"}]
        got = self.printed(self.run_build(stop_on_missing_cells=True))
        self.assertEqual((got[self.OURS + "MissGapBlocks"], got[self.OURS + "MissGapClosedPct"], got[self.OURS + "MissGapSeeds"],
                          got[self.OURS + "Seeds"]), ("NOTRUN", "NOTRUN", "0", "0"))
        self.assertEqual(got[self.LRU + "MissGapBlocks"], "200.0")

    def test_a_file_that_is_not_the_commands_own_stops_the_experiment(self) -> None:
        for change, words in (({"schema": "copack-kv-reference/2"}, "and this build reads copack-kv-reference/1"),
                              ({"gap_blocks": 7}, "gap_blocks is not live_misses minus reference_misses"),
                              (None, "is in two lines")):
            lines = self.fill()
            ours = next(x for x in lines if x["evict"] == "phase_eta_v1")
            write_reference(self.results, lines + [ours] if change is None else [dict(x, **change) if x is ours else x for x in lines])
            with self.assertRaises(schema.RowError) as e:
                self.run_build()
            self.assertIn(words, str(e.exception))
            self.assertIn("kv_reference/E11b/kv_reference.csv:", str(e.exception))


class TestCellsThatDidNotRun(K1):
    """A planned cell that did not run keeps its names: the value NOTRUN, and a count of seeds of 0."""

    ORDERS = (("lru", 100.0), ("lru_logged", 100.0), ("phase_eta_v1", 80.0), ("idle_share", 95.0), ("arc", 99.0))
    GONE = ("ttl_hold", "closed_only")  # two orders that ran on no seed of the slower machine

    def gpu(self, orders=None) -> None:
        rows = [fleet_row(s, evict, "fcfs", block=s - 41, base=base) for s in SEEDS for evict, base in (orders or self.ORDERS)]
        synth.write_csv(self.results / "runs" / "E11b" / "messy.csv", rows)
        write_reference(self.results, [reference_line(r) for r in rows])  # the launch's offline reference

    def list_gone(self) -> None:
        self.cfg["experiments"]["E11b"]["not_run"] = [
            {"cell": {"evict": evict, "sched": "fcfs", "fleet_n": "48"}, "reason": "the line did not fit before the hard end"}
            for evict in self.GONE]

    def test_a_gpu_cell_that_is_not_listed_stops_its_experiment(self) -> None:
        self.gpu()
        with self.assertRaises(new_numbers.PlannedCellError) as e:
            self.run_build(stop_on_missing_cells=True)
        self.assertIn("E11b: 2 planned cell(s) have no row, and the config does not list them as not run: "
                      "evict=closed_only, sched=fcfs, fleet_n=48; evict=ttl_hold, sched=fcfs, fleet_n=48", str(e.exception))
        # The entry of the deadline launches has no row at all: it stays a line of the report and stops nothing.
        res = self.run_build(keep_going=True, stop_on_missing_cells=True)
        self.assertEqual(sorted(res.stopped), ["E11b"])
        self.assertEqual(len([m for m in res.missing_cells if m.startswith("E11e") and "the experiment has no row" in m]), 7)

    def test_a_listed_gpu_cell_has_every_name_with_the_value_notrun(self) -> None:
        self.gpu()
        self.list_gone()
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        for cell in ("NumFleetEvictTtlHoldFcfsNFourEight", "NumFleetEvictClosedOnlyFcfsNFourEight"):
            for name in ("MakespanSec", "MakespanSecLo", "MakespanSecHi", "TtftPFiveZeroMs", "TtftPNineFiveMsHi", "NvmeRead"):
                self.assertEqual(got[cell + name], "NOTRUN", cell + name)
            # The counts stay numbers.
            self.assertEqual((got[cell + "Seeds"], got[cell + "MakespanSeeds"], got[cell + "Failed"]), ("0", "0", "0"))
        # A contrast with a cell that did not run has no value either. The other contrast keeps its number.
        self.assertEqual(got["NumFleetEvictClosedOnlyFcfsNFourEightVsLruMakespanGain"], "NOTRUN")
        self.assertEqual(got["NumFleetEvictClosedOnlyFcfsNFourEightVsLruMakespanGainLo"], "NOTRUN")
        self.assertRegex(got["NumFleetEvictPhaseEtaVOneFcfsNFourEightVsLruMakespanGain"], r"^[0-9.]+$")
        # The cells that ran are as they are without the list.
        self.assertRegex(got["NumFleetEvictLruFcfsNFourEightMakespanSec"], r"^[0-9.]+$")
        self.assertEqual(got["NumFleetEvictSeeds"], "5")
        # The numbers file and the report.
        line = next(n for n in res.numbers if n["macro"] == "NumFleetEvictTtlHoldFcfsNFourEightMakespanSec")
        self.assertEqual((line["value"], line["printed"], line["replicates"], line["source"]),
                         ("NOTRUN", "NOTRUN", "0", "results/runs/E11b"))
        self.assertTrue([n for n in res.notes if n.startswith("E11b EvictTtlHoldFcfsNFourEight: NOT RUN (")
                         and "the line did not fit before the hard end" in n])
        from analysis import macros
        text = macros.render(res.macros)  # the file takes the value, and reads it back
        self.assertIn("\\newcommand{\\NumFleetEvictTtlHoldFcfsNFourEightMakespanSec}{NOTRUN}% src=results/runs/E11b "
                      "exp=E11b", text)
        self.assertEqual(len(macros.parse(text)), len(res.macros))

    def test_a_listed_cell_that_has_rows_stops_its_experiment(self) -> None:
        self.gpu(self.ORDERS + (("ttl_hold", 90.0),))
        self.list_gone()
        with self.assertRaises(new_numbers.PlannedCellError) as e:
            self.run_build()
        self.assertIn("E11b: the config lists 1 cell(s) as not run, and they have rows: evict=ttl_hold", str(e.exception))

    def test_a_density_cell_that_did_not_run(self) -> None:
        """P1: the second agent-aware swap cell is the last line, and the hard end cut it on every host."""
        fill = TestControlCellsOfTheFirstLaunch.fill
        fill(self, turn_end=False)
        with self.assertRaises(new_numbers.PlannedCellError) as e:
            self.run_build(stop_on_missing_cells=True)
        self.assertIn("E02c: 1 planned cell(s) have no row, and the config does not list them as not run: "
                      "mode=swap_agent_turn_end", str(e.exception))
        self.cfg["experiments"]["E02c"]["not_run"] = [
            {"cell": {"x_mode": "swap_agent_turn_end"}, "reason": "the hard end cut the last line of the launch"}]
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        cell = "NumDenAgentSwapModeSwapAgentTurnEnd"
        # A density has its smallest and largest value, and the mode's own metrics are names of this cell.
        for name in ("Vms", "VmsMin", "VmsMax", "WakePFiveZeroMs", "WakePFiveZeroMsLo", "AswapRuleWaitMs", "AswapReadbackKib"):
            self.assertEqual(got[cell + name], "NOTRUN", name)
        self.assertEqual((got[cell + "Seeds"], got[cell + "Failed"]), ("0", "0"))
        self.assertEqual(got["NumDenAgentSwapModeSwapAgentVms"], "1,890")  # the cell that ran keeps its numbers
        self.assertNotIn("NumDenAgentSwapModeSSwapGoldenAswapRuleWaitMs", got)  # not a metric of a control

    def test_a_whole_experiment_that_did_not_run(self) -> None:
        self.gpu()
        self.list_gone()
        self.cfg["experiments"]["E07b"]["not_run_experiment"] = "the test step of the burst failed on every host"
        res = self.run_build(stop_on_missing_cells=True)
        got = self.printed(res)
        burst = [name for name in got if name.startswith("NumDenWakeBurst")]
        self.assertEqual({got[name] for name in burst if not name.endswith(("Seeds", "Failed"))}, {"NOTRUN"})
        self.assertEqual({got[name] for name in burst if name.endswith(("Seeds", "Failed"))}, {"0"})
        self.assertEqual((got["NumDenWakeBurstSeeds"], got["NumDenWakeBurstModeWakeNineSixResBurstWakePNineFiveMs"]),
                         ("0", "NOTRUN"))
        self.assertEqual([m for m in res.missing_cells if m.startswith("E07b")], [])
        self.assertTrue([n for n in res.notes if n.startswith("E07b: THE EXPERIMENT DID NOT RUN.")])
        # An experiment that is listed as not run and has rows stops.
        self.cfg["experiments"]["E11b"].pop("not_run")
        self.cfg["experiments"]["E11b"]["not_run_experiment"] = "no machine of this kind started"
        with self.assertRaises(new_numbers.PlannedCellError) as e:
            self.run_build()
        self.assertIn("E11b: the config lists the experiment as not run, and it has rows", str(e.exception))

    def test_the_config_takes_planned_cells_only(self) -> None:
        self.cfg["experiments"]["E11b"]["not_run"] = [
            {"cell": {"evict": "ttl_hold", "sched": "fcfs", "fleet_n": "96"}, "reason": "no such planned cell"}]
        with self.assertRaises(new_numbers.ConfigError) as e:
            new_numbers.load_config(self.config_path())
        self.assertIn("not_run is a list of items with cell (one of the entry's planned cells", str(e.exception))


class TestFitAndIdleTen(K1):
    """E-WL-3: the same server cells on two families of fleet files. The file's id names the part."""

    FIT, TEN = "ghcp-n48-s{s}-0601T1400w300f60h780m16-fit", "ghcp-n48-s{s}-0601T1400w120f10h600m9"

    def row(self, s: int, evict: str, sched: str, family: str, base: float, **more: object) -> dict[str, object]:
        row = fleet_row(s, evict, sched, block=s - 41, base=base, nvme_read_gb=0.0 if family == self.FIT else 1.5, **more)
        row.update(experiment_id="E43", workload_id=family.format(s=s),
                   workload_sha=("f1" if family == self.FIT else "a0") + f"f1c0de9b7e2d{s}")
        return row

    def fill(self) -> list[dict[str, object]]:
        rows = []
        for s in SEEDS:
            rows += [self.row(s, e, sc, self.FIT, base) for e, sc, base in (
                ("lru", "fcfs", 100.0), ("lru", "vft", 90.0), ("phase_eta_v1", "fcfs", 95.0), ("phase_eta_v1", "vft", 85.0))]
            rows += [self.row(s, e, "vft", self.TEN, base) for e, base in (("lru", 200.0), ("phase_eta_v1", 150.0))]
        synth.write_csv(self.results / "runs" / "E43" / "messy.csv", rows)
        return rows

    def test_six_cells_named_by_the_part_of_their_fleet_file(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E43")], [])
        labels = sorted({c.label for c in res.cells if c.experiment == "E43"})
        self.assertEqual(labels, ["NoCapLruFcfsNFourEightPartFit", "NoCapLruVftNFourEightPartFit",
                                  "NoCapLruVftNFourEightPartIdleTen", "NoCapPhaseEtaVOneFcfsNFourEightPartFit",
                                  "NoCapPhaseEtaVOneVftNFourEightPartFit", "NoCapPhaseEtaVOneVftNFourEightPartIdleTen"])
        # The same server cell on the two families is two cells, each with its own five seeds.
        self.assertEqual((got["NumFleetNoCapSeeds"], got["NumFleetNoCapLruVftNFourEightPartIdleTenNvmeRead"],
                          got["NumFleetNoCapLruVftNFourEightPartFitNvmeRead"]), ("5", "1.50", "0.00"))
        # The fit files keep 16 calls and the idle factor 10 files keep 9: no one value, so no macro for the entry.
        self.assertNotIn("NumFleetNoCapCallsKept", got)

    def test_a_row_on_a_file_of_no_part_stops_the_experiment(self) -> None:
        rows = self.fill()
        rows[0]["workload_id"] = "ghcp-n48-s42-0601T1400w600f4h600m9"  # the capped family: no part of E-WL-3
        synth.write_csv(self.results / "runs" / "E43" / "messy.csv", rows)
        with self.assertRaises(schema.RowError) as e:
            self.run_build()
        self.assertIn("the workload id ghcp-n48-s42-0601T1400w600f4h600m9 is of no part of the experiment", str(e.exception))

    def test_the_long_files_of_both_families_are_the_same_parts(self) -> None:
        patterns = self.cfg["experiments"]["E43"]["workload_parts"]
        import re
        for wid, part in (("ghcp-n48-s42-0601T1400w300f60h780-fit", "fit"), ("ghcp-n48-s42-0601T1400w300f60h780m16-fit", "fit"),
                          ("ghcp-n48-s42-0601T1400w120f10h600", "idle_ten"), ("ghcp-n48-s42-0601T1400w120f10h600m9", "idle_ten")):
            self.assertEqual([n for n, p in patterns.items() if re.search(p, wid)], [part], wid)


class TestOneHourWindow(K1):
    """E-WL-1: one cell and one run on seed 42, the long file of the one-hour window."""

    def test_one_run_gives_its_numbers_with_no_interval(self) -> None:
        row = fleet_row(42, "phase_eta_v1", "vft", block=1, base=4000.0, usage_prompt_tokens=9000000,
                        usage_completion_tokens=437455)
        row.update(experiment_id="E41", workload_id="ghcp-n48-s42-0601T1400w3600f1h3600")
        synth.write_csv(self.results / "runs" / "E41" / "messy.csv", [row])
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E41")], [])
        self.assertEqual((got["NumFleetReplayCheckSeeds"], got["NumFleetReplayCheckUsageCompletionTokens"]),
                         ("1", "437,455"))
        self.assertNotIn("NumFleetReplayCheckMakespanSecLo", got)
        # No cached share: no row column holds the cached prompt tokens of a run.
        self.assertFalse([name for name in got if "Cached" in name])


class TestFactorialAndSingleFactors(K1):
    """E-KV-2: GD (the factorial) and GE (single factors) write the same two control cells under E12."""

    AGENTS = 96  # the plan's size. The entries name no size, so a launch at 48 agents builds in the same way.

    def e12(self, seed: int, block: int, base: float, **cell: object) -> dict[str, object]:
        m = {"makespan_s": round(base * f(seed), 6), "ttft_p50_ms": round(200.0 * f(seed), 6),
             "ttft_p95_ms": round(900.0 * f(seed), 6), "nvme_read_gb": round(base / 50 * f(seed), 6), "errors": 0,
             "oom_kills": 0, "verified_agents": 70, "verify_planned": 70, "completed_turns": 800, "planned_turns": 800,
             # The gate made reloads yield where it is on and the tier is in use.
             "io_gate_yields": cell.pop("yields", 12 if cell.get("io_gate", 1) and cell.get("offload", 1) else 0)}
        extra = f"block={block};cpu_kv_gb=3.0;salt_scope={cell.pop('salt', 'agent')}"
        return synth.make_row(m, experiment_id="E12", seed=seed, sched="vft", fleet_n=self.AGENTS,
                              workload_id=f"copilot-n{self.AGENTS}-s{seed}-v2", workload_sha=f"b4f1c0de9b7e2d{seed}",
                              cell_extra=extra, **cell)

    def fill(self, lost=()) -> None:
        rows = []
        for s in SEEDS:
            gd, ge = s - 41, s - 36
            for evict, base in (("lru", 100.0), ("phase_eta_v1", 80.0)):
                rows += [self.e12(s, gd, base, evict=evict), self.e12(s, gd, base + 5, evict=evict, admit_order="fifo"),
                         self.e12(s, gd, base + 9, evict=evict, io_gate=0),
                         self.e12(s, gd, base + 12, evict=evict, io_gate=0, admit_order="fifo"),
                         # GE: the same control cell again, 10% slower on that host, and two single factors.
                         self.e12(s, ge, base * 1.1, evict=evict),
                         self.e12(s, ge, base * 1.1 * 0.9, evict=evict, enforce_eager=0),
                         self.e12(s, ge, base * 1.1 * 1.2, evict=evict, salt="none")]
            rows.append(self.e12(s, ge, 150.0, evict="none", offload=0))
        rows = [r for r in rows if not any(all(r.get(k) == v for k, v in want.items()) for want in lost)]
        synth.write_csv(self.results / "runs" / "E12" / "messy.csv", rows)

    def test_each_kind_of_launch_is_built_by_its_own_entry(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        gd = {n for n in got if n.startswith("NumFleetFactorial") and n.endswith("MakespanSec")}
        ge = {n for n in got if n.startswith("NumFleetSingle") and n.endswith("MakespanSec")}
        self.assertEqual((len(gd), len(ge)), (8, 7))
        self.assertIn("E12s: 7 cell(s) are read from the rows of E12", " ".join(res.notes))

    def test_a_single_factor_pairs_with_the_control_of_its_own_launch(self) -> None:
        """Graphs captured against the control: 0.9 of GE's control, a gain of 10%. Against GD's it would be 1%."""
        self.cfg["contrasts"].append({"experiment": "E12s",
                                      "treatment": {"evict": "lru", "enforce_eager": "0"},
                                      "baseline": {"evict": "lru", "enforce_eager": "1", "x_salt_scope": "agent"},
                                      "metrics": {"makespan_s": "gain"}})
        self.fill()
        res = self.run_build()
        gain = [c for c in res.contrasts if c.experiment == "E12s"]
        self.assertEqual(len(gain), 1)
        self.assertAlmostEqual(gain[0].value, 10.0, places=4)
        self.assertEqual(len(gain[0].pair_values), 5)

    def test_a_gate_cell_whose_gate_made_no_yield_is_void(self) -> None:
        spec = self.cfg["experiments"]["E12"]
        self.assertEqual(spec["above_zero"][0]["column"], "io_gate_yields")
        row = self.e12(44, 3, 100.0, evict="lru", yields=0)
        self.results.mkdir(parents=True, exist_ok=True)
        synth.write_csv(self.results / "runs" / "E12" / "messy.csv",
                        [self.e12(s, s - 41, 100.0, evict="lru") for s in SEEDS if s != 44] + [row])
        with self.assertRaises(failures.FailedRunError) as e:
            self.run_build()
        self.assertIn(f"run {row['run_id']}", str(e.exception))
        self.assertIn("io_gate_yields=0 (the run is void: the gate made no reload yield", str(e.exception))
        # A cell with the gate off shows 0 yields by design, and counts.
        synth.write_csv(self.results / "runs" / "E12" / "messy.csv",
                        [self.e12(s, s - 41, 100.0, evict="lru", io_gate=0) for s in SEEDS])
        self.assertEqual(self.printed(self.run_build())["NumFleetFactorialSeeds"], "5")

    def test_a_launch_that_lost_its_marks_stops_the_factorial(self) -> None:
        self.fill(lost=({"seed": 45, "evict": "none"}, {"seed": 45, "cell_extra": "block=9;cpu_kv_gb=3.0;salt_scope=none"}))
        with self.assertRaises(new_numbers.ReplicateError) as e:
            self.run_build()
        self.assertIn("E12: replicate 45 has rows in the blocks ['4', '9']", str(e.exception))


def cycle_lines(row: dict[str, object], cycles: int = 10, pairs: int = 32, skip=()) -> list[dict[str, object]]:
    """The lines of one run in density-cycles.jsonl: one for each cycle of each pair. ``skip``: (pair, cycle) with no line."""
    return [{"schema": "copack-density-cycles/1", "run_id": row["run_id"], "mode": row["mode"], "size_unit": "KiB",
             "agent": f"w{p:04d}", "clone": f"c{p:04d}", "cycle": c, "cycles": cycles, "wake_ms": 30.0,
             "rss_wake_kb": 9000, "rss_cmd_kb": 20000 + 10 * c, "clone_rss_cmd_kb": 21000,
             "rss_work_kb": 40000 + 100 * c, "clone_rss_work_kb": 40500}
            for p in range(pairs) for c in range(1, cycles + 1) if (p, c) not in skip]


class TestCycles(K1):
    """E-MEM-10: 10 cycles of 32 pairs in each run. A failed freeze or wake writes no line for its cycle."""

    MODES = ("V2_uffd_noswap", "V2_smart_uffd_noswap", "V2_keepalive_noswap")

    def fill(self, skip=()) -> list[dict[str, object]]:
        rows = [density_row("E10", s, mode=mode, fd=65536, vms=30, n_ok=30) for s in SEEDS for mode in self.MODES]
        lines = [x for r in rows for x in cycle_lines(r, skip=skip if (r["seed"], r["mode"]) == (45, self.MODES[0]) else ())]
        self.put("E10", rows)
        synth.write_jsonl(self.results / "runs" / "E10" / "density-cycles.jsonl", lines)
        return rows

    def test_a_whole_run_gives_the_sizes_that_both_vms_have(self) -> None:
        self.fill()
        res = self.run_build()
        exact = self.exact(res)
        cell = "NumDenCyclesModeVTwoUffdNoswap"
        self.assertAlmostEqual(exact[cell + "CycledRssCmdKb"], 20055.0, places=9)  # 20,000 + 10 x the mean cycle, 5.5
        self.assertAlmostEqual(exact[cell + "CloneRssCmdKb"], 21000.0, places=9)
        self.assertAlmostEqual(exact[cell + "CycledRssWorkKb"], 40550.0, places=9)
        self.assertAlmostEqual(exact[cell + "CloneRssWorkKb"], 40500.0, places=9)
        self.assertFalse([n["macro"] for n in res.numbers if "Wake" in n["macro"] and n["experiment"] == "E10"])
        self.assertIn("E10: each run is held against 320 lines of density-cycles.jsonl (10 cycles of 32 pairs). The "
                      "cycled VM and its clone are compared in the sizes that both have; the size after the wake "
                      "(rss_wake_kb) has no twin for the clone and is in no number", res.notes)

    def test_a_run_with_one_line_less_is_a_failed_run_and_is_named(self) -> None:
        rows = self.fill(skip={(7, 3)})  # the freeze of cycle 3 of pair 7 failed: 319 lines
        bad = next(r for r in rows if (r["seed"], r["mode"]) == (45, self.MODES[0]))
        with self.assertRaisesRegex(failures.FailedRunError, f"E10: 1 run.*run {bad['run_id']} .*density-cycles.jsonl "
                                                             "holds 319 line.s. of the run, and 10 cycles of 32 pairs "
                                                             "are 320"):
            self.run_build()

    def test_no_side_file_fails_every_run(self) -> None:
        self.put("E10", [density_row("E10", s, mode=mode, fd=65536, vms=30) for s in SEEDS for mode in self.MODES])
        with self.assertRaisesRegex(failures.FailedRunError, "E10: 15 run.*holds 0 line"):
            self.run_build()

    def test_the_side_file_is_not_read_as_results_rows(self) -> None:
        self.fill()
        new = loaders.load_new(self.results)
        self.assertEqual(sum(len(c.runs) for c in new.of("E10")), 15)
        self.assertFalse([n for n in new.notes if "density-cycles.jsonl" in n])

    def test_a_row_with_cycles_is_never_pooled_with_a_row_without(self) -> None:
        self.cfg["experiments"]["E04"]["cells_from"] = [{"from": "E10", "cells": [{"x_mode": "V2_uffd_noswap"}]}]
        with self.assertRaisesRegex(new_numbers.ConfigError, "E04: cells_from reads E10, and one of the two has runs "
                                                             "with cycles"):
            new_numbers.load_config(self.config_path())

    def test_the_size_after_the_wake_cannot_be_named(self) -> None:
        self.cfg["experiments"]["E10"]["metrics"]["cycled_rss_wake_kb"] = {"scale": "linear"}
        self.cfg["experiments"]["E10"]["cycle_rows"]["metrics"]["cycled_rss_wake_kb"] = "rss_wake_kb"
        with self.assertRaisesRegex(new_numbers.ConfigError, "cycle_rows names rss_wake_kb without the same size of "
                                                             "the other VM of the pair"):
            new_numbers.load_config(self.config_path())


class TestFaults(K1):
    """E-MEM-5: four runs in a launch that differ in the fault plan alone. The fault columns judge a run."""

    PLANS = {"no_fault": "no_fault:0*20", "helper_kill": "helper_kill:0-30*20", "pager_kill": "pager_kill:0-200*20",
             "disk_full": "disk_full:0-3072*20"}

    def fill(self, **odd: object) -> list[dict[str, object]]:
        rows = []
        for s in SEEDS:
            for kind, plan in self.PLANS.items():
                faults = 0 if kind == "no_fault" else 20
                cols = {"fault_plan": plan, "fault_n": faults, "fault_fired": faults, "fault_not_fired": 0,
                        "fault_old": 0, "fault_new": faults, "fault_refused": 0, "fault_no_answer": 0, "fault_mixed": 0,
                        "fault_verdict": "no_mixed_state"}
                if kind == "helper_kill":
                    cols.update(fault_old=12 + s - 44, fault_new=8 - (s - 44))
                if (s, kind) == (45, "pager_kill"):
                    cols.update(odd)
                rows.append(density_row("E05", s, mode="V2_uffd_noswap", fd=65536, vms=128, n_ok=128, **cols))
        self.put("E05", rows)
        return rows

    def test_the_fault_kind_names_the_cell(self) -> None:
        self.fill()
        new = loaders.load_new(self.results)
        self.assertEqual(sorted(dict(c.key)["x_fault"] for c in new.of("E05")),
                         ["disk_full", "helper_kill", "no_fault", "pager_kill"])
        self.assertEqual(self.cfg["experiments"]["E05"]["failure"], "faults")

    def test_the_counts_stand_beside_the_verdict(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        cell = "NumDenFaultsFaultHelperKill"
        # The column fault_old cannot give its name to a macro: a name that ends in Old is an OLD number.
        self.assertEqual([got[cell + x] for x in ("FaultOldState", "FaultOldStateMin", "FaultOldStateMax")],
                         ["12", "10", "14"])
        self.assertEqual([got[cell + x] for x in ("FaultNewState", "FaultRefused", "FaultNoAnswer", "FaultMixed")],
                         ["8", "0", "0", "0"])
        self.assertFalse([name for name in got if name.endswith("Old")])
        self.assertIn("E05 FaultHelperKill: fault_verdict of its 5 run(s): no_mixed_state in 5", res.notes)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E05:")], [])

    def test_no_mixed_state_beside_wakes_with_no_answer_gets_a_note(self) -> None:
        rows = self.fill(fault_new=14, fault_no_answer=4, fault_refused=2)
        bad = next(r for r in rows if r["seed"] == 45 and "pager_kill" in r["fault_plan"])
        notes = [n for n in self.run_build().notes if "WAKES WITH NO STATE" in n]
        self.assertEqual(len(notes), 1)
        self.assertIn(f"{bad['run_id']}: no_answer 4, refused 2", notes[0])
        self.assertIn("It does not say that no VM has mixed files", notes[0])

    def test_the_end_cause_is_never_read(self) -> None:
        """A mixed state that was seen is a result: the run ends target_reached, and it stays in the table."""
        self.fill(fault_new=19, fault_mixed=1, fault_verdict="mixed_state_seen")
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenFaultsFaultPagerKillFaultMixedMax"], got["NumDenFaultsSeeds"]), ("1", "5"))
        self.assertIn("E05 FaultPagerKill: fault_verdict of its 5 run(s): mixed_state_seen in 1, no_mixed_state in 4",
                      res.notes)
        # The other way round: an end that every other rule refuses does not fail a run whose faults can be read.
        self.assertEqual(failures.run_failure("faults", {"end_cause": "harness_error",
                                                         "fault_verdict": "no_mixed_state"}, {}), [])

    def test_a_void_verdict_is_a_failed_run(self) -> None:
        self.fill(fault_fired=17, fault_not_fired=3, fault_verdict="void: 3 fault(s) did not fire")
        with self.assertRaisesRegex(failures.FailedRunError, "E05: 1 run.*fault_verdict is 'void: 3 fault.s. did not "
                                                             "fire': the faults of the run cannot be read"):
            self.run_build()
        self.assertEqual(failures.fault_failure({"end_cause": "target_reached"}),
                         ["no fault_verdict, so the build cannot tell what the faults of the run gave"])


COMMAND_HEADER = ["schema", "run_id", "agent_id", "turn", "step", "op", "arrival_s", "start_s", "end_s", "wake_ms",
                  "cmd_ms", "since_arrival_ms", "ok", "error"]


def command_lines(row: dict[str, object], slow: float = 1.0, wake_ms: float = 0.0, tools: int = 4,
                  **more: object) -> list[dict[str, object]]:
    """The commands of one run: ``tools`` tools of two commands each, one tool every 10 s from 1 s on.

    A reference run (``slow`` 1) takes 100 and 200 ms from the arrival to the
    end of the two commands. A cell takes ``slow`` times that, with
    ``wake_ms`` of it in the wake. The first command starts 5 ms after the
    wake: the lease wait.
    """
    out = []
    for a in range(tools):
        arrival = 1.0 + 10.0 * a
        for step, base in enumerate((100.0, 200.0)):
            line = {"schema": "copack-commands/1", "run_id": row["run_id"], "agent_id": f"a{a}", "turn": 1, "step": step,
                    "op": "ANALYZE", "arrival_s": arrival, "start_s": round(arrival + (wake_ms + 5.0) / 1000.0 + 0.05 * step, 4),
                    "end_s": round(arrival + base * slow / 1000.0, 4), "wake_ms": wake_ms, "cmd_ms": 20.0,
                    "since_arrival_ms": base * slow, "ok": 1, "error": ""}
            line.update(more)
            out.append(line)
    return out


def write_commands(folder: Path, lines: list[dict[str, object]]) -> None:
    header = COMMAND_HEADER + sorted({k for line in lines for k in line} - set(COMMAND_HEADER))
    with (folder / "commands.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(lines)


# What a row of an agent-aware mode of the fleet runtime must show to count.
FLEET_ASWAP = {"aswap_row_void": 0, "aswap_turn_idle": 700, "aswap_reclaim_writes": 0, "aswap_swap_out_kib": 4096,
               "aswap_readback_kib": 1000, "aswap_reclaim_refused": 0, "aswap_void": 0, "aswap_pressure_errors": 0,
               "aswap_remove_refused": 0, "idle_signal_errors": 0}


class TestFleetRuntimeRows(K1):
    """Rows of the fleet runtime: the turns of a replay with a horizon, and the agent-aware modes."""

    SPEC = {"planned_turns": 900}

    def row(self, **more: object) -> dict[str, object]:
        base = {"fleet_n": 256, "errors": 0, "oom_kills": 0, "verified_agents": 256, "verify_planned": 256,
                "completed_turns": 880, "open_turns": 15, "unstarted_turns": 5}
        return {**base, **more}

    def test_the_three_counts_add_to_the_calls_of_the_file(self) -> None:
        self.assertEqual(failures.fleet_failure(self.row(), self.SPEC), [])
        self.assertEqual(failures.fleet_failure(self.row(completed_turns=879), self.SPEC),
                         ["completed_turns + open_turns + unstarted_turns = 899, and the file has 900 call(s)"])
        # With an error the sum is not judged: the error is the reason.
        self.assertEqual(failures.fleet_failure(self.row(completed_turns=879, errors=1), self.SPEC), ["errors=1"])

    def test_a_makespan_above_the_horizon_is_not_a_fault(self) -> None:
        """A wake that waited at admission ends after the horizon: 1,500 s against a horizon of 1,200 s."""
        row = self.row(makespan_s=1500.0, horizon_ms=1200000)
        self.assertEqual(failures.fleet_failure(row, self.SPEC), [])
        self.assertEqual(failures.mode_failure(dict(row, mode="delta", sandbox_mode="copack")), [])

    def test_a_row_with_no_horizon_is_held_to_every_turn(self) -> None:
        row = {k: v for k, v in self.row().items() if k not in failures.HORIZON_TURN_COLUMNS}
        self.assertEqual(failures.fleet_failure(row, self.SPEC), ["completed_turns=880 of 900"])
        self.assertEqual(failures.fleet_failure(dict(row, open_turns="", unstarted_turns=""), self.SPEC),
                         ["completed_turns=880 of 900"])

    def test_an_agent_aware_row_counts_only_with_the_numbers_of_its_rule(self) -> None:
        good = {"mode": "delta", "sandbox_mode": "swap_agent", **FLEET_ASWAP}
        self.assertEqual(failures.mode_failure(good), [])
        self.assertEqual(failures.mode_failure(dict(good, aswap_turn_idle=0)),
                         ["aswap_turn_idle=0 (the mode did nothing at a turn end)"])
        self.assertEqual(failures.mode_failure(dict(good, aswap_void=2)),
                         ["aswap_void=2 (it must be 0 in a row of the fleet runtime)"])
        self.assertEqual(failures.mode_failure(dict(good, aswap_readback_kib=0, aswap_remove_refused=1)),
                         ["aswap_readback_kib=0 (no re-wake read anything back from swap)",
                          "aswap_remove_refused=1 (it must be 0 in a row of the fleet runtime)"])
        # The turn-end mode is held to its reclaim writes, and not to the idle marks.
        turn_end = dict(good, sandbox_mode="swap_agent_turn_end", aswap_turn_idle=0, aswap_reclaim_writes=40)
        self.assertEqual(failures.mode_failure(turn_end), [])
        self.assertEqual(failures.mode_failure(dict(turn_end, aswap_reclaim_writes=0)),
                         ["aswap_reclaim_writes=0 (the mode did nothing at a turn end)"])
        # An idle signal that failed, and a row of a head that has no such column.
        self.assertEqual(failures.mode_failure(dict(good, idle_signal_errors=1)),
                         ["idle_signal_errors=1 (an idle signal to the mode failed)"])
        old_head = {k: v for k, v in good.items() if k != "idle_signal_errors"}
        self.assertIn("no idle_signal_errors value in a row of the mode swap_agent", failures.mode_failure(old_head)[0])
        # A column that is not there cannot be judged. Another sandbox mode has no such rule.
        gone = {k: v for k, v in good.items() if k != "aswap_swap_out_kib"}
        self.assertEqual(len(failures.mode_failure(gone)), 1)
        self.assertIn("no aswap_swap_out_kib value in a row of the mode swap_agent", failures.mode_failure(gone)[0])
        self.assertEqual(failures.mode_failure({"mode": "delta", "sandbox_mode": "copack"}), [])


class TestOneHost(K1):
    """E-COLO-1: six cells on seeds 42 to 45. The script's rows file names the cell of each call of the harness."""

    SEEDS = (42, 43, 44, 45)
    # cell: sandbox mode, evict, scheduler, gate, makespan
    CELLS = {"J": ("dram", "phase_eta_v1", "vft", 1, 100.0), "A": ("swap_plain", "lru", "fcfs", 0, 180.0),
             "C": ("copack", "phase_eta_v1", "vft", 1, 120.0), "D": ("copack", "phase_eta_v1", "vft", 0, 150.0),
             "I": ("copack", "lru", "vft", 1, 140.0), "C_tight": ("copack", "phase_eta_v1", "vft", 1, 160.0)}
    SCRIPT_HEADER = ["experiment_id", "seed", "cell", "attempt", "held_fleet", "not_held_because", "not_run_because",
                     "exit_code", "evict", "sched", "c_before_a", "gate_closed_share_pct", "gate_samples",
                     "gate_observed_s", "cpu_tier_binds", "run_tag", "harness_rows"]
    C_FIRST = (43, 45)  # the plan: cell C runs before cell A on these seeds

    def call(self, seed: int, cell: str, attempt: int = 1, *, held: int = 1, why: str = "", exit_code: int = 0,
             base: float | None = None, script: dict | None = None, ran: dict | None = None, **row: object) -> None:
        """One call of the harness: its own file with one row, and its line of the script's rows file.

        ``ran``: the evict or sched of the harness's row, where it is not the cell's.
        """
        mode, evict, sched, gate, makespan = self.CELLS[cell]
        cap = {"J": 131072, "C_tight": 800 + seed}.get(cell, 2000 + seed)
        m = {"makespan_s": round((base or makespan) * f(seed), 6), "ttft_p50_ms": round(200.0 * f(seed), 6),
             "ttft_p95_ms": round(900.0 * f(seed), 6), "errors": 0, "oom_kills": 0, "verified_agents": 40,
             "verify_planned": 40, "completed_turns": 675, "planned_turns": 675, "sandbox_mode": mode,
             "admit_waits": 0, "sb_ram_peak_mb": 4000.0 + seed if cell == "J" else cap - 10.0,
             # J's tier holds the whole working set, so it reads nothing back from the drive.
             "nvme_read_gb": 0.0 if cell == "J" else round(2.0 * f(seed), 6),
             # The server's facts, as the harness's own row has them when the lane gives it the server's log.
             # A cell of the server's own LRU (A, I) writes no access log.
             "evict_source": "server", "kv_memory_asked_bytes": 4305330176, "kv_memory_log_gib": 4.01, "kv_memory_ok": 1,
             "cuda_graphs": "", "access_log_bytes": "" if evict == "lru" else 52000, "phase_table_published": 1,
             "tuned_setting": "", "tuned_applied": "", "tuned_memory_high": ""}
        m.update(row)
        line = synth.make_row(m, experiment_id="E21", seed=seed, io_gate=gate, fleet_n=48,
                              **{"evict": evict, "sched": sched, **(ran or {})},
                              workload_id=f"ghcp-n48-s{seed}-0601T1400w600f4h600-mark",
                              workload_sha=f"99eb037615cb8f{seed}", cell_extra=f"block={seed - 41};sandbox_ram_mb={cap}")
        tag = f"oh_run1_s{seed}_{cell}_a{attempt}"  # the tag of one call of the lane: in the file's name and in the script's row
        name = f"fleet_fc_lane_firecracker_{tag}.csv"
        synth.write_csv(self.results / "runs" / "E21" / name, [line])
        self.commands += command_lines(line, **({} if cell == "J" else {"slow": 1.5, "wake_ms": 30.0}))
        mine = {"experiment_id": "E21", "seed": seed, "cell": cell, "attempt": attempt, "held_fleet": held,
                "not_held_because": why, "exit_code": exit_code, "evict": evict,
                # The script's own word for the scheduler is the lane's, not the harness's.
                "sched": "fcfs" if sched == "fcfs" else "priority", "c_before_a": int(seed in self.C_FIRST),
                "gate_closed_share_pct": 30.0 if gate else "", "gate_samples": 400000 if gate else "",
                "gate_observed_s": 600 if gate else "", "cpu_tier_binds": 1, "run_tag": tag, "harness_rows": name}
        mine.update(script or {})
        self.script.append(mine)

    def fill(self, skip=()) -> None:
        self.script: list[dict[str, object]] = []
        self.commands: list[dict[str, object]] = []
        for s in self.SEEDS:
            for cell in self.CELLS:
                if (s, cell) not in skip:
                    self.call(s, cell)

    def build(self, keep_going: bool = False) -> new_numbers.NewResult:
        self.write_side_files()
        return self.run_build(keep_going=keep_going)

    def write_side_files(self) -> None:
        # A cell that did not run has a line with no file, as the script writes it.
        lines = self.script + [{"experiment_id": "E21", "seed": 42, "cell": "K2", "not_run_because": "not accepted yet"}]
        path = self.results / "runs" / "E21" / "one_host_rows_run1.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=self.SCRIPT_HEADER, restval="")
            w.writeheader()
            w.writerows(lines)
        write_commands(self.results / "runs" / "E21", self.commands)

    def test_six_cells_on_four_seeds_named_by_the_scripts_rows(self) -> None:
        self.fill()
        res = self.build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E21")], [])
        labels = sorted({c.label for c in res.cells if c.experiment == "E21"})
        self.assertEqual(labels, ["OneHostCellA", "OneHostCellC", "OneHostCellCTight", "OneHostCellD", "OneHostCellI",
                                  "OneHostCellJ"])
        # The metrics of a cell do not all have a value in every run (the reference has no slowdown), so the
        # count of a cell is printed for each metric.
        self.assertEqual((got["NumFleetOneHostSeeds"], got["NumFleetOneHostCellCMakespanSeeds"]), ("4", "4"))
        self.assertEqual((got["NumFleetOneHostCellCSlowdownPNineFive"], got["NumFleetOneHostCellJSlowdownPNineFiveSeeds"]),
                         ("1.50", "0"))
        # The gate's share is a number of the cells with a gate, and of no other.
        share = {c.label: c.value for c in res.cells if c.experiment == "E21" and c.metric == "gate_closed_share_pct"}
        self.assertEqual(share, {"OneHostCellC": 30.0, "OneHostCellCTight": 30.0, "OneHostCellI": 30.0,
                                 "OneHostCellJ": 30.0})
        self.assertTrue([n for n in res.notes if n.startswith("E21 C: run ") and "the sandbox budget binds: the peak "
                         "of 2032 MiB is at least 90% of the cap of 2042 MiB" in n])

    def test_the_attempt_that_held_counts_and_the_other_is_in_no_number(self) -> None:
        self.fill(skip={(43, "I")})
        self.call(43, "I", 1, held=0, why="errors=2", base=999.0, errors=2)
        self.call(43, "I", 2)
        res = self.build()
        self.assertEqual(self.printed(res)["NumFleetOneHostCellIMakespanSeeds"], "4")
        values = next(c.values for c in res.cells if c.label == "OneHostCellI" and c.metric == "makespan_s")
        self.assertLess(max(values), 200.0)  # the failed attempt's 999 s is not among them
        self.assertTrue([n for n in res.notes if n.startswith("E21 I: run ") and "(attempt 1) did not hold its fleet "
                         "(errors=2), and a later attempt of the seed and cell held" in n])

    def test_a_call_that_the_clock_cut_did_not_hold_and_the_exit_code_is_never_read(self) -> None:
        """The harness's row of a cut call looks whole. The script's verdict says that the cell did not hold."""
        self.fill(skip={(44, "D"), (45, "A")})
        self.call(44, "D", held=0, why="cut at the end of its slot of 792 s", exit_code=0)
        self.call(45, "A", exit_code=1)  # a code that is not 0 beside a verdict of held: the code is not a rule
        with self.assertRaises(failures.FailedRunError) as e:
            self.build()
        text = str(e.exception)
        self.assertIn("the cell did not hold its fleet, by the script's verdict (held_fleet='0': cut at the end of its "
                      "slot of 792 s)", text)
        self.assertEqual(text.count("results/runs/E21/"), 1)  # the row of cell A with exit code 1 is not named

    def test_a_row_whose_mode_or_order_is_not_the_cells_fails(self) -> None:
        self.fill(skip={(42, "C"), (43, "I"), (44, "D")})
        self.call(42, "C", sandbox_mode="swap_plain")
        self.call(43, "I", script={"evict": "phase_eta_v1"})  # the script asked for another order than the row has
        self.call(44, "D", script={"gate_closed_share_pct": 12.5})
        res = self.build(keep_going=True)
        why = res.stopped["E21"]
        self.assertIn("sandbox_mode=swap_plain, and cell C runs copack", why)
        self.assertIn("evict=lru, and the script asked for phase_eta_v1", why)
        self.assertIn("gate_closed_share_pct=12.5 in cell D, which has no gate", why)

    def test_cell_c_is_void_when_its_budget_did_not_bind(self) -> None:
        self.fill(skip={(42, "C"), (43, "C")})
        self.call(42, "C", sb_ram_peak_mb=1000.0)  # under 90% of the cap of 2,042 MiB, and no wake waited
        self.call(43, "C", sb_ram_peak_mb=1000.0, admit_waits=3)  # a wake waited: the budget binds
        res = self.build(keep_going=True)
        self.assertIn("the sandbox budget did not bind in cell C: the peak (1000 MiB) is under 90% of the cap "
                      "(2042 MiB), and admit_waits is 0", res.stopped["E21"])
        self.assertEqual(res.stopped["E21"].count("did not bind"), 1)
        self.assertTrue([n for n in res.notes if "the sandbox budget binds: 3 wake(s) waited at admission" in n])

    def test_the_gates_share_is_never_compared_with_a_cell_that_has_no_gate(self) -> None:
        self.cfg["contrasts"].append({"experiment": "E21", "treatment": {"x_cell": "C"}, "baseline": {"x_cell": "D"},
                                      "metrics": {"gate_closed_share_pct": "diff"}})
        with self.assertRaises(new_numbers.ConfigError) as e:
            new_numbers.load_config(self.config_path())
        self.assertIn("cell D has no gate, so its share of closed time is empty and is never compared", str(e.exception))

    def test_a_harness_file_that_no_row_of_the_script_names_stops_the_build(self) -> None:
        self.fill()
        self.script = [r for r in self.script if not (r["seed"] == 45 and r["cell"] == "J")]
        with self.assertRaises(schema.RowError) as e:
            self.build()
        self.assertIn("no row of a one-host rows file beside it names the file in harness_rows", str(e.exception))

    def test_a_row_whose_evict_or_sched_is_not_its_cells_is_a_failed_run(self) -> None:
        """The script holds the fleet file's hash and the sandbox mode against the cell, and not these two."""
        self.fill(skip={(42, "C"), (43, "J"), (44, "I")})
        self.call(42, "C", ran={"sched": "fcfs"})  # the script's verdict is "held" for each of the three
        self.call(43, "J", ran={"evict": "lru"}, script={"evict": "lru"})
        self.call(44, "I", ran={"evict": "phase_eta_v1"}, script={"evict": "phase_eta_v1"})
        res = self.build(keep_going=True)
        why = res.stopped["E21"]
        self.assertIn("sched=fcfs, and cell C runs vft", why)
        self.assertIn("evict=lru, and cell J runs phase_eta_v1", why)
        self.assertIn("evict=phase_eta_v1, and cell I runs lru", why)
        self.assertEqual(why.count("results/runs/E21/"), 3)  # the report names the three rows, and no other
        self.assertNotIn("the script asked for", why)
        # Every cell of the config names both values.
        cells = self.cfg["experiments"]["E21"]["one_host"]["cells"]
        self.assertEqual({name: (c["evict"], c["sched"]) for name, c in cells.items()},
                         {name: (c[1], c[2]) for name, c in self.CELLS.items()})
        del cells["D"]["sched"]
        with self.assertRaises(new_numbers.ConfigError):
            new_numbers.load_config(self.config_path())

    def test_the_reason_of_a_cut_is_printed_as_the_row_has_it(self) -> None:
        """The rows file has no column cut_for_time: a cut at the time limit and one at the hard end read the same."""
        self.assertNotIn("cut_for_time", self.SCRIPT_HEADER)
        cut = "it ran longer than its time limit of 4752 s"
        self.fill(skip={(44, "D"), (45, "I")})
        self.call(44, "D", held=0, why=cut)
        self.call(45, "I", held=0, why=cut + "; 12 failed agents or turns")
        res = self.build(keep_going=True)
        why = res.stopped["E21"]
        self.assertIn(f"by the script's verdict (held_fleet='0': {cut})", why)
        self.assertIn(f"by the script's verdict (held_fleet='0': {cut}; 12 failed agents or turns)", why)
        self.assertNotIn("hard end", why)

    def test_the_seeds_with_c_first_and_c_against_a_on_the_seeds_of_each_order(self) -> None:
        self.fill(skip={(s, cell) for s in self.SEEDS for cell in "AC"})
        for s in self.SEEDS:  # C takes half of A's time where it ran first, and 0.8 of it where A ran first
            self.call(s, "A", base=200.0)
            self.call(s, "C", base=100.0 if s in self.C_FIRST else 160.0)
        res = self.build()
        self.assertEqual(self.printed(res)["NumFleetOneHostSeedsCFirst"], "2")
        self.assertIn("E21: ORDER OF THE CELLS: cell C ran before cell A on 2 of 4 seed(s) with a run that counts "
                      "(seeds 43, 45), and A before C on the others (seeds 42, 44)", res.notes)
        # The geometric mean of 0.5, 0.5, 0.8 and 0.8 is the root of 0.4.
        self.assertIn("E21 C AGAINST A BY ORDER, makespan_s, C over A (geometric mean): all seeds 0.6325 (4 seed(s): 42, "
                      "43, 44, 45); C first 0.5 (2 seed(s): 43, 45); A first 0.8 (2 seed(s): 42, 44)", res.notes)
        # A linear metric gets the difference: both cells have no kill on every seed.
        self.assertIn("E21 C AGAINST A BY ORDER, oom_kills, C minus A (mean): all seeds 0 (4 seed(s): 42, 43, 44, 45); "
                      "C first 0 (2 seed(s): 43, 45); A first 0 (2 seed(s): 42, 44)", res.notes)

    def test_a_seed_with_no_order_or_with_two_orders_stops_the_entry(self) -> None:
        self.fill(skip={(44, "D")})
        self.call(44, "D", script={"c_before_a": ""})
        with self.assertRaises(schema.RowError) as e:
            self.build()
        self.assertIn("the script's row of cell D has c_before_a=empty, so the order of the seed's cells is not known",
                      str(e.exception))
        self.fill(skip={(43, "A")})
        self.call(43, "A", script={"c_before_a": 0})  # the other cells of seed 43 say that C ran first
        with self.assertRaises(schema.RowError) as e:
            self.build()
        self.assertIn("the runs of seed(s) 43 name two orders of the cells A and C (c_before_a 0 and 1)", str(e.exception))

    def test_a_flag_for_each_cell_says_whether_the_server_confirmed_it(self) -> None:
        """A cell's values print in every case. The flag is 1 only when the server's side confirmed every run."""
        flags = ["NumFleetOneHostCell" + cell + "LevelConfirmed" for cell in ("J", "A", "C", "D", "I", "CTight")]
        self.fill()
        self.assertEqual([self.printed(self.build()).get(n) for n in flags], ["1"] * 6)
        self.fill(skip={(43, "I"), (44, "D"), (45, "C"), (42, "A")})
        self.call(43, "I", evict_source="launched", kv_memory_log_gib="", kv_memory_ok="")  # no server log was read
        self.call(44, "D", kv_memory_ok=0)  # the server took another KV memory than the cell asked for
        self.call(45, "C", access_log_bytes="")  # a plugin cell with no access log
        self.call(42, "A", access_log_bytes="")  # the server's own LRU writes none: that is right
        res = self.build()
        got = self.printed(res)
        self.assertEqual([got.get(n) for n in flags], ["1", "1", "0", "0", "0", "1"])
        # The three cells keep their four seeds and their values.
        self.assertEqual([got[f"NumFleetOneHostCell{c}Seeds"] for c in "CDI"], ["4", "4", "4"])
        self.assertTrue([n for n in res.notes if n.startswith("E21 OneHostCellI: LEVEL NOT CONFIRMED in 1 of 4 run(s)")])
        self.assertTrue([n for n in res.notes if n.startswith("E21 CellI: EVICTION LEVEL NOT READ FROM THE SERVER in 1 of 4")])

    def test_a_cell_that_did_not_run_has_the_flag_with_zero(self) -> None:
        self.fill(skip={(s, "C_tight") for s in self.SEEDS})
        self.cfg["experiments"]["E21"]["not_run"] = [{"cell": {"x_cell": "C_tight"}, "reason": "the line did not fit"}]
        got = self.printed(self.build())
        self.assertEqual((got["NumFleetOneHostCellCTightLevelConfirmed"], got["NumFleetOneHostCellCTightMakespanSec"]), ("0", "NOTRUN"))

    def test_a_harness_file_with_no_row_stops_the_cell_or_makes_it_absent(self) -> None:
        name = "fleet_fc_lane_firecracker_oh_run1_s44_D_a1.csv"
        line = {"experiment_id": "E21", "seed": 44, "cell": "D", "attempt": 1, "held_fleet": 1, "evict": "phase_eta_v1",
                "sched": "priority", "c_before_a": 0, "run_tag": "oh_run1_s44_D_a1", "harness_rows": name}
        # The script says that the cell held, and the harness's file is not there: a file is lost.
        self.fill(skip={(44, "D")})
        self.script.append(line)
        with self.assertRaises(schema.RowError) as e:
            self.build()
        self.assertIn("E21: HARNESS FILE MISSING: cell D, seed 44, attempt 1: the script's row says that the cell held its "
                      f"fleet and names {name} in harness_rows", str(e.exception))
        # The script says "not held": the harness stopped before the fleet, so the cell did not run on that seed.
        why = "the server names the level lru and the cell asked for phase_eta_v1; the fleet was not started"
        self.fill(skip={(44, "D")})
        self.script.append(dict(line, held_fleet=0, not_held_because=why))
        with self.assertRaises(new_numbers.ReplicateError):  # the seed is not listed as absent yet
            self.build()
        self.cfg["experiments"]["E21"]["absent_cells"] = [{"replicate": "44", "cells": [{"x_cell": "D"}], "reason": why}]
        res = self.build()
        self.assertEqual(self.printed(res)["NumFleetOneHostCellDSeeds"], "3")
        self.assertTrue([n for n in res.notes if n.startswith("E21: NO ROW OF THE HARNESS: cell D, seed 44, attempt 1: the "
                                                              f"script's row says not held ({why})")])
        # The tag of the script's row is the tag in the name of the harness's file, or the two are not one call.
        self.fill(skip={(42, "C")})
        self.call(42, "C", script={"run_tag": "oh_run1_s42_I_a1"})
        with self.assertRaises(schema.RowError) as e:
            self.build()
        self.assertIn("the script's row of cell C has the run_tag oh_run1_s42_I_a1", str(e.exception))

    def test_every_cell_has_its_own_count_of_seeds(self) -> None:
        self.fill()
        got = self.printed(self.build())
        names = ["NumFleetOneHostCell" + cell + "Seeds" for cell in ("J", "A", "C", "D", "I", "CTight")]
        self.assertEqual([got.get(n) for n in names], ["4"] * 6)
        # An entry without cell_seeds keeps the names that it had: no Seeds for a cell whose metrics differ.
        del self.cfg["experiments"]["E21"]["cell_seeds"]
        got = self.printed(self.build())
        self.assertEqual([n for n in names if n in got], [])
        self.assertEqual(got["NumFleetOneHostSeeds"], "4")


class TestMap(K1):
    """E-MEM-9: six cells and the reference at each idle factor. The cap of a run is a share of the reference's peak."""

    PEAK = 20001.9  # MiB: the budgets are the whole MiB of 50% and 20%, so 10,000 and 4,000
    SLOW = {"slow": 1.5, "wake_ms": 30.0}
    CELLS = (("dram", 131072, 100.0), ("copack", 10000, 110.0), ("swap_agent", 10000, 130.0),
             ("swap_tuned", 10000, 140.0), ("copack", 4000, 150.0), ("swap_agent", 4000, 300.0),
             ("swap_tuned", 4000, 320.0))

    def fill(self) -> list[dict[str, object]]:
        rows = []
        for i, factor in enumerate((4, 20, 60)):
            # Seeds 42 to 46: one launch for each idle factor. Seeds 47 to 51 (the tail): one launch
            # holds the three idle factors, without the tuned cells.
            for s in list(SEEDS) + [47, 48, 49, 50, 51]:
                block = s - 41 + 5 * i if s in SEEDS else s - 31
                peak = self.PEAK + s  # another peak in each launch: 50% is 10,021 MiB for seed 42
                for mode, cap, base in self.CELLS:
                    if mode == "swap_tuned" and s not in SEEDS:
                        continue
                    if mode != "dram":
                        cap = int(peak * (50 if cap == 10000 else 20) / 100.0)
                    m = {"makespan_s": round(base * f(s), 6), "errors": 0, "oom_kills": 0, "verified_agents": 256,
                         "verify_planned": 256, "completed_turns": 900, "planned_turns": 900, "sandbox_mode": mode,
                         "sb_ram_peak_mb": peak if mode == "dram" else cap - 1.0, "admit_waits": 0,
                         # The fleet file has a horizon: 880 answered, 15 open and 5 not sent are its 900 calls.
                         "completed_turns": 880, "open_turns": 15, "unstarted_turns": 5, "horizon_ms": 1200000}
                    if mode == "swap_agent":
                        m.update(FLEET_ASWAP)
                    # The fleet runtime's tree with the answer-signal fix: every row has the tuned columns, and
                    # they are empty outside the tuned mode. memory.high is 95% of the cap in whole MiB, as bytes.
                    tuned = mode == "swap_tuned"
                    m.update(tuned_setting="all" if tuned else "", tuned_applied=1 if tuned else "",
                             tuned_memory_high=new_numbers.tuned_memory_high_bytes(cap) if tuned else "")
                    row = synth.make_row(m, experiment_id="E09", seed=s, evict="none", sched="fcfs", fleet_n=256,
                                         workload_id=f"ghcp-n256-s{s}-0601T1400w600f{factor}h1200-mark",
                                         workload_sha=f"7878cc4fe31c{factor:02d}{s}",
                                         cell_extra=f"block={block};sandbox_ram_mb={cap}")
                    rows.append(row)
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        # The commands of each run: a cell takes 1.5 times the reference's time, 30 ms of it in the wake.
        write_commands(self.results / "runs" / "E09", [
            x for r in rows for x in command_lines(r, **({} if r["sandbox_mode"] == "dram" else self.SLOW))])
        return rows

    def test_a_tuned_row_counts_only_with_the_setting_applied_and_the_right_memory_high(self) -> None:
        # 95% of 5,120 MiB is 4,864 MiB: 5,100,273,664 bytes. A cap of 10,021 MiB gives 9,519 whole MiB.
        self.assertEqual(new_numbers.tuned_memory_high_bytes(5120), 5100273664)
        self.assertEqual(new_numbers.tuned_memory_high_bytes(10021), 9519 * 2 ** 20)
        rows = self.fill()
        tuned = [r for r in rows if r["sandbox_mode"] == "swap_tuned" and "f4h" in str(r["workload_id"])
                 and float(r["sb_ram_peak_mb"]) > 5000]
        tuned[0]["tuned_applied"] = 0  # seed 42: the setting was not applied
        tuned[1]["tuned_memory_high"] = 5100273664  # seed 43: memory.high of another cap
        tuned[2]["tuned_memory_high"] = ""  # seed 44: no value
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        res = self.run_build(keep_going=True)
        why = res.stopped["E09"]
        self.assertIn("tuned_applied=0 in a row of the mode swap_tuned: the tuned setting was not applied", why)
        self.assertIn("tuned_memory_high=5100273664, and 95% of the cap of 10022 MiB in whole MiB is 9982443520 bytes", why)
        self.assertIn("tuned_memory_high=no value, and 95% of the cap of 10022 MiB", why)
        self.assertEqual(why.count("results/runs/E09/map.csv"), 3)  # the three rows are failed runs, and no other

    def test_rows_of_two_trees_of_the_fleet_runtime_stop_the_map(self) -> None:
        rows = self.fill()
        old = [{k: v for k, v in r.items() if k != "tuned_memory_high"} for r in rows if r["seed"] == 46]
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", [r for r in rows if r["seed"] != 46])
        synth.write_csv(self.results / "runs" / "E09" / "map_seed46.csv", old)  # a file of a tree before the fix
        with self.assertRaises(new_numbers.ComparableError) as e:
            self.run_build()
        self.assertIn("E09: ROWS OF TWO TREES: ", str(e.exception))
        self.assertIn("have the column tuned_memory_high (results/runs/E09/map.csv)", str(e.exception))
        self.assertIn("have not (results/runs/E09/map_seed46.csv)", str(e.exception))
        # One file with a row of another tree than its header's: the row has one cell more, and the file is refused.
        self.fill()
        path = self.results / "runs" / "E09" / "map.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[5] += ",5100273664"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.results / "runs" / "E09" / "map_seed46.csv").unlink()
        with self.assertRaises(schema.RowError) as e:
            self.run_build()
        self.assertIn("map.csv line 6: the row does not have the header's number of cells", str(e.exception))
        # An agent-aware row of the earlier tree alone is no run that counts either.
        row = {"run_id": "x", "tuned_applied": ""}
        self.assertEqual(len(new_numbers._tree_and_tuned_failure(row, "swap_agent", 4000.0)), 1)
        self.assertEqual(new_numbers._tree_and_tuned_failure(dict(row, tuned_memory_high=""), "swap_agent", 4000.0), [])
        self.assertEqual(new_numbers._tree_and_tuned_failure(dict(row, tuned_memory_high=""), "copack", 4000.0), [])

    def test_six_cells_and_the_reference_at_each_idle_factor(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E09")], [])
        cells = {name[:-len("MakespanSec")] for name in got if name.startswith("NumFleetMap") and name.endswith("MakespanSec")}
        self.assertEqual(len(cells), 21)
        # Two modes under one cap were two rows of one key for the loader. They are two cells here.
        self.assertIn("NumFleetMapCopackBudgetPctFiveZeroIdleFactorFourNTwoFiveSix", cells)
        self.assertIn("NumFleetMapSwapAgentBudgetPctFiveZeroIdleFactorFourNTwoFiveSix", cells)
        self.assertIn("NumFleetMapSwapTunedBudgetPctTwoZeroIdleFactorSixZeroNTwoFiveSix", cells)
        self.assertIn("NumFleetMapDramIdleFactorTwoZeroNTwoFiveSix", cells)  # the reference has no share
        # Ten seeds for CoPack, agent-aware swap and the reference; five for the tuned cells.
        self.assertEqual(got["NumFleetMapSwapAgentBudgetPctTwoZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "10")
        self.assertEqual(got["NumFleetMapSwapTunedBudgetPctTwoZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "5")

    def demand_of(self, rows, skip=(), active=None) -> Path:
        """The demand command's JSON output for the fleet files of the rows: 256 agents, and the mean active count."""
        mean = {"4": "51.20", "20": "12.80", "60": "4.00"}  # 4, 19 and 63 idle agents for each active one
        files = {}
        for r in rows:
            wid, sha = str(r["workload_id"]), str(r["workload_sha"])
            factor = next(k for k in mean if f"f{k}h" in wid)
            if (factor, r["seed"]) not in skip:
                files[(wid, sha)] = {"workload_id": wid, "sha16": sha, "agents": 256, "calls": 4000, "active_max": 90,
                                     "active_mean": (active or {}).get((factor, r["seed"]), mean[factor])}
        path = self.root / "demand.json"
        path.write_text(json.dumps(list(files.values())), encoding="utf-8")
        return path

    def build_with(self, demand: Path | None) -> new_numbers.NewResult:
        new = loaders.load_new(self.results, keep_twins=True)
        return new_numbers.build_new(new, new_numbers.load_config(self.config_path()), self.results, resamples=300,
                                     fleet_demand=loaders.read_fleet_demand(demand) if demand else None)

    def test_the_idle_agents_for_each_active_one_are_the_fleet_files(self) -> None:
        """Idle factor 4: nine files with 4.0 and the file of seed 44 with 64 active agents, so 3.0. The mean is 3.9."""
        rows = self.fill()
        res = self.build_with(self.demand_of(rows, active={("4", 44): "64.00"}))
        got, exact = self.printed(res), self.exact(res)
        self.assertAlmostEqual(exact["NumFleetMapIdleFactorFourFileIdlePerActive"], 3.9, places=9)
        self.assertEqual((got["NumFleetMapIdleFactorFourFileIdlePerActiveMin"],
                          got["NumFleetMapIdleFactorFourFileIdlePerActiveMax"]), ("3.00", "4.00"))
        self.assertEqual((got["NumFleetMapIdleFactorTwoZeroFileIdlePerActive"],
                          got["NumFleetMapIdleFactorSixZeroFileIdlePerActive"]), ("19.00", "63.00"))
        self.assertEqual((got["NumFleetMapFileIdlePerActiveMin"], got["NumFleetMapFileIdlePerActiveMax"]),
                         ("3.00", "63.00"))
        self.assertTrue([n for n in res.notes if n.startswith("E09: the idle agents for each active one are those of "
                                                              "the 30 fleet file(s)")])

    def test_without_the_input_or_without_a_rows_file_there_is_no_macro_and_one_line(self) -> None:
        rows = self.fill()
        res = self.build_with(None)
        self.assertFalse([name for name in self.printed(res) if "FileIdlePerActive" in name])
        self.assertEqual(len([n for n in res.notes if "NO FLEET DEMAND INPUT" in n]), 1)
        # The input has no entry for the file of seed 45 at idle factor 20, and no active count for another.
        res = self.build_with(self.demand_of(rows, skip={("20", 45)}, active={("60", 42): "-"}))
        self.assertFalse([name for name in self.printed(res) if "FileIdlePerActive" in name])
        line = [n for n in res.notes if n.startswith("E09: THE FLEET DEMAND INPUT LACKS 2 FILE(S)")]
        self.assertEqual(len(line), 1)
        self.assertIn("ghcp-n256-s45-0601T1400w600f20h1200-mark (7878cc4fe31c2045): not in the input", line[0])
        self.assertIn("ghcp-n256-s42-0601T1400w600f60h1200-mark (7878cc4fe31c6042): no active count", line[0])
        # A file with the id of a row and another hash is another file.
        other = self.demand_of(rows)
        items = json.loads(other.read_text(encoding="utf-8"))
        items[0]["sha16"] = "0000000000000000"
        other.write_text(json.dumps(items), encoding="utf-8")
        self.assertFalse([name for name in self.printed(self.build_with(other)) if "FileIdlePerActive" in name])

    def test_the_twin_of_a_fleet_file_keeps_its_idle_factor_and_its_names(self) -> None:
        """Twin M: every agent keeps its first 9 calls, and the id has m9 right after the horizon part."""
        rows = self.fill()
        long = self.printed(self.run_build())
        for r in rows:
            r["workload_id"] = str(r["workload_id"]).replace("h1200-mark", "h1200m9-mark")
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        twin = self.printed(self.run_build())
        # The one new name is the calls that each agent keeps: the m of the id, the same in every run.
        self.assertEqual(sorted(set(twin) - set(long)), ["NumFleetMapCallsKept"])
        self.assertEqual(twin["NumFleetMapCallsKept"], "9")
        self.assertEqual(sorted(set(long) - set(twin)), [])
        self.assertIn("NumFleetMapCopackBudgetPctFiveZeroIdleFactorSixZeroNTwoFiveSixMakespanSec", twin)

    def test_the_calls_kept_are_a_macro_only_when_every_run_has_the_same(self) -> None:
        rows = self.fill()
        for r in rows:  # idle factor 60 keeps 16 calls and the others 9: no one value for the entry
            m = "m16" if "f60h" in str(r["workload_id"]) else "m9"
            r["workload_id"] = str(r["workload_id"]).replace("h1200-mark", f"h1200{m}-mark")
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        self.assertNotIn("NumFleetMapCallsKept", self.printed(self.run_build()))
        # The m is read right after the horizon part, also with a family word after it.
        match = new_numbers._CALLS_KEPT_PART.search
        self.assertEqual(match("ghcp-n48-s42-0601T1400w300f60h780m16-fit").group(1), "16")
        self.assertEqual(match("ghcp-n48-s42-0601T1400w120f60h600m9").group(1), "9")
        self.assertIsNone(match("ghcp-n48-s42-0601T1400w300f60h780-fit"))
        self.assertIsNone(match("ghcp-n48-s42-0601T1400w600f4h1200-mark"))

    def test_rows_of_two_workload_ids_are_never_pooled(self) -> None:
        """One seed of one cell ran the twin and the others the long file: they are not one cell."""
        rows = self.fill()
        for r in rows:
            if r["seed"] == 44 and "f4h" in str(r["workload_id"]):
                r["workload_id"] = str(r["workload_id"]).replace("h1200-mark", "h1200m9-mark")
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        # The twin's rows are cells of their own, and each of the two kinds of cell lacks replicates.
        with self.assertRaises(new_numbers.ReplicateError) as e:
            self.run_build()
        self.assertIn("planned run(s) have no row", str(e.exception))

    def test_a_tail_seed_keeps_its_tight_pairs_when_its_half_pairs_did_not_run(self) -> None:
        """Seed 49 ran no cell at 50% of the peak. Listed for those cells, it stays in the cells at 20%."""
        rows = [r for r in self.fill() if not (r["seed"] == 49 and r["sandbox_mode"] != "dram"
                                               and float(r["sb_ram_peak_mb"]) > 5000)]
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        with self.assertRaises(new_numbers.ReplicateError) as e:  # not listed: the build stops and names the runs
            self.run_build()
        self.assertIn("planned run(s) have no row", str(e.exception))
        self.cfg["experiments"]["E09"]["absent_cells"] = [
            {"replicate": "49", "cells": [{"x_budget_pct": "50"}], "reason": "the launch ran the tight pairs first"}]
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual(got["NumFleetMapCopackBudgetPctFiveZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "9")
        self.assertEqual(got["NumFleetMapCopackBudgetPctTwoZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "10")
        self.assertEqual(got["NumFleetMapDramIdleFactorFourNTwoFiveSixMakespanSeeds"], "10")
        # The tuned cells never had the tail seeds, so nothing changes for them.
        self.assertEqual(got["NumFleetMapSwapTunedBudgetPctFiveZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "5")
        # One Seeds name for each cell, for the row of a table: the seeds whose run counts for the cell.
        self.assertEqual([got[f"NumFleetMap{cell}IdleFactorFourNTwoFiveSixSeeds"] for cell in (
            "CopackBudgetPctFiveZero", "CopackBudgetPctTwoZero", "Dram", "SwapTunedBudgetPctFiveZero")], ["9", "10", "10", "5"])
        self.assertTrue([n for n in res.notes if n.startswith("E09: replicate 49 is absent in the cells that "
                                                              "absent_cells names (6 planned run(s) have no row)")])

    def test_a_seed_that_one_cell_of_a_pair_ran_leaves_both_cells_of_the_named_ones(self) -> None:
        """CoPack at 50% ran for seed 49 and agent-aware swap did not: the pair is not whole, so both lose the seed."""
        rows = [r for r in self.fill() if not (r["seed"] == 49 and r["sandbox_mode"] == "swap_agent"
                                               and float(r["sb_ram_peak_mb"]) > 5000)]
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        self.cfg["experiments"]["E09"]["absent_cells"] = [
            {"replicate": "49", "cells": [{"x_budget_pct": "50"}], "reason": "the launch ran the tight pairs first"}]
        got = self.printed(self.run_build())
        self.assertEqual(got["NumFleetMapCopackBudgetPctFiveZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "9")
        self.assertEqual(got["NumFleetMapSwapAgentBudgetPctFiveZeroIdleFactorFourNTwoFiveSixMakespanSeeds"], "9")

    def test_a_cap_that_is_no_share_of_the_reference_stops_the_map_and_is_named(self) -> None:
        rows = self.fill()
        bad = next(r for r in rows if r["sandbox_mode"] == "copack" and r["seed"] == 44 and "f20h" in r["workload_id"])
        bad["cell_extra"] = "block=8;sandbox_ram_mb=9999"
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        with self.assertRaises(new_numbers.ComparableError) as e:
            self.run_build()
        self.assertIn(f"E09: run {bad['run_id']} (copack): its cap of 9999 MiB is none of 50% (10022 MiB), "
                      "20% (4009 MiB) of the peak of the reference", str(e.exception))

    def test_a_cell_without_the_reference_of_its_launch_is_named(self) -> None:
        rows = [r for r in self.fill() if not (r["sandbox_mode"] == "dram" and r["seed"] == 45 and "f4h" in r["workload_id"])]
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        with self.assertRaises(new_numbers.ComparableError) as e:
            self.run_build()
        self.assertIn("no reference row (sandbox_mode dram) of its launch and fleet file", str(e.exception))

    def test_two_rows_of_one_cell_seed_and_launch_stop_the_build_and_are_named(self) -> None:
        rows = self.fill()
        first = next(r for r in rows if r["sandbox_mode"] == "swap_agent" and r["seed"] == 43)
        again = dict(first, run_id="messy-" + "0f" * 8)
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows + [again])
        with self.assertRaises(loaders.DuplicateRowError) as e:
            self.run_build()
        self.assertIn(str(first["run_id"]), str(e.exception))
        self.assertIn(str(again["run_id"]), str(e.exception))


class TestSlowdownInTheBuild(TestMap):
    """The next-command slowdown of a map cell against the reference of its launch and fleet file.

    The reference's commands take 100 and 200 ms. A cell takes 1.5 times
    that, with a wake of 30 ms before each tool. So the slowdown is 1.5 at
    p50 and p95 and by the ratio of sums. The wake is 8 x 30 ms of the
    reference's 4 x 300 ms: a part of 0.2, and 1.3 is the rest. Without the
    wake the two commands are at 1.2 and 1.35 times the reference.
    """

    CELL = "MapCopackBudgetPctFiveZeroIdleFactorFourNTwoFiveSix"

    def stat(self, res: new_numbers.NewResult, metric: str, label: str | None = None):
        return [c for c in res.cells if c.experiment == "E09" and c.label == (label or self.CELL) and c.metric == metric]

    def rewrite(self, rows, lines) -> None:
        synth.write_csv(self.results / "runs" / "E09" / "map.csv", rows)
        write_commands(self.results / "runs" / "E09", lines)

    def lines_of(self, rows, **odd: object) -> list[dict[str, object]]:
        return [x for r in rows for x in command_lines(r, **({} if r["sandbox_mode"] == "dram" else {**self.SLOW, **odd}))]

    def test_known_answer_with_the_wake_apart(self) -> None:
        self.fill()
        res = self.run_build()
        for metric, want in (("slowdown_p50", 1.5), ("slowdown_p95", 1.5), ("slowdown_of_sums", 1.5),
                             ("slowdown_wake_part", 0.2), ("slowdown_rest_part", 1.3), ("slowdown_rest_p95", 1.35),
                             ("lease_wait_p50_ms", 5.0), ("lease_wait_p95_ms", 5.0)):
            got = self.stat(res, metric)
            self.assertEqual(len(got), 1, metric)
            self.assertAlmostEqual(got[0].value, want, places=9, msg=metric)
        # No file holds an admission wait of its own, so no run has that part.
        self.assertEqual(self.stat(res, "slowdown_admission_part"), [])
        # The reference has no slowdown, and its lease wait is reported like every cell's.
        ref = "MapDramIdleFactorFourNTwoFiveSix"
        self.assertEqual(self.stat(res, "slowdown_p95", ref), [])
        self.assertAlmostEqual(self.stat(res, "lease_wait_p50_ms", ref)[0].value, 5.0, places=9)
        got = self.printed(res)
        self.assertEqual(got["NumFleet" + self.CELL + "SlowdownPNineFive"], "1.50")
        self.assertEqual(got["NumFleet" + self.CELL + "SlowdownWakePart"], "0.200")
        self.assertTrue([n for n in res.notes if n.startswith("E09: the slowdown of a run is against the reference run")
                         and "the wake before the command, which holds the wait at admission and the restore together "
                             "in 150 run(s)" in n])  # 195 runs, less the 45 runs of the reference
        # No row has the runtime's two wait columns, so no run has a split of its wake part.
        agent = "MapSwapAgentBudgetPctFiveZeroIdleFactorFourNTwoFiveSix"
        self.assertEqual([self.stat(res, m, agent) for m in ("slowdown_wake_readback_part", "slowdown_wake_other_part")], [[], []])

    def test_the_wake_part_is_split_by_the_two_wait_columns_of_the_row(self) -> None:
        """The wake of a run's pairs is 8 x 30 = 240 ms, against the reference's 1,200 ms: a part of 0.2.

        The row of an agent-aware mode says that 60 ms of the run's wakes waited for a read-back and 36 ms for a
        turn-end reclaim: parts of 0.05 and 0.03, and 0.12 is what is left of the wake.
        """
        rows = self.fill()
        agent = "MapSwapAgentBudgetPctFiveZeroIdleFactorFourNTwoFiveSix"
        for r in rows:
            if r["sandbox_mode"] == "swap_agent":
                r.update(aswap_wait_ms=60.0, turn_end_wait_ms=36.0)
            elif r["sandbox_mode"] == "copack":
                r.update(turn_end_wait_ms=0.0)  # the mode has one of the two columns, and so no split
        over = next(r for r in rows if r["sandbox_mode"] == "swap_agent" and r["seed"] == 44
                    and "f4h" in str(r["workload_id"]) and float(r["sb_ram_peak_mb"]) > 5000)
        over["aswap_wait_ms"] = 500.0  # more than the wake time of the run's pairs
        self.rewrite(rows, self.lines_of(rows))
        res = self.run_build()
        for metric, want in (("slowdown_wake_part", 0.2), ("slowdown_wake_readback_part", 0.05),
                             ("slowdown_wake_turn_end_part", 0.03), ("slowdown_wake_other_part", 0.12)):
            got = self.stat(res, metric, agent)
            self.assertEqual(len(got), 1, metric)
            self.assertAlmostEqual(got[0].value, want, places=9, msg=metric)
            self.assertEqual(len(got[0].values), 10 if metric == "slowdown_wake_part" else 9, metric)
        self.assertEqual(self.printed(res)["NumFleet" + agent + "SlowdownWakeReadbackPart"], "0.050")
        self.assertEqual(self.stat(res, "slowdown_wake_readback_part"), [])  # the CoPack cell
        self.assertTrue([n for n in res.notes if n.startswith(f"E09 {agent[3:]}: WAKE PART NOT SPLIT in 1 of 10 run(s)")
                         and "(500 + 36 ms against 240 ms)" in n])
        self.assertTrue([n for n in res.notes if n.startswith("E09: the wake part of 59 run(s) is split by the two wait "
                                                              "columns of the row")])  # 6 cells of 10 runs, less one

    def test_an_admission_wait_of_its_own_is_used_where_the_file_has_the_column(self) -> None:
        rows = self.fill()
        self.rewrite(rows, self.lines_of(rows, admission_wait_ms=12.0))  # 8 x 12 ms of 1,200 ms: 0.08
        res = self.run_build()
        self.assertAlmostEqual(self.stat(res, "slowdown_admission_part")[0].value, 0.08, places=9)
        self.assertEqual(self.stat(res, "slowdown_wake_part"), [])
        self.assertAlmostEqual(self.stat(res, "slowdown_rest_part")[0].value, 1.42, places=9)

    def test_a_run_with_fewer_than_nine_in_ten_pairs_is_void_and_named(self) -> None:
        rows = self.fill()
        bad = next(r for r in rows if r["sandbox_mode"] == "copack" and r["seed"] == 44 and "f4h" in r["workload_id"])
        lines = [x for x in self.lines_of(rows) if not (x["run_id"] == bad["run_id"] and x["agent_id"] == "a3")]
        self.rewrite(rows, lines)  # 6 of the reference's 8 commands have a pair: 75%
        with self.assertRaises(failures.FailedRunError) as e:
            self.run_build()
        self.assertIn(f"run {bad['run_id']}", str(e.exception))
        self.assertIn("no slowdown: 6 of the reference's 8 commands have a pair, which is under 90%: the run is void",
                      str(e.exception))

    def test_commands_past_the_horizon_are_dropped_on_both_sides(self) -> None:
        """A horizon of 25 s: the tool that arrives at 31 s is past it. Three tools are left, and the answer stays."""
        rows = self.fill()
        for r in rows:
            r["horizon_ms"] = 25000
        self.rewrite(rows, self.lines_of(rows))
        res = self.run_build()
        self.assertAlmostEqual(self.stat(res, "slowdown_p95")[0].value, 1.5, places=9)
        self.assertAlmostEqual(self.stat(res, "slowdown_wake_part")[0].value, 0.2, places=9)
        note = [n for n in res.notes
                if n.startswith(f"E09 {self.CELL[len('Map'):]}: COMMANDS PAST THE HORIZON in 10 of 10 run(s)")]
        self.assertEqual(len(note), 1)
        self.assertIn("(2)", note[0])

    def test_nothing_depends_on_the_value_of_the_horizon(self) -> None:
        """A short twin of each fleet file: another horizon in the id and in the row, and the same commands."""
        rows = self.fill()
        long = self.run_build()
        for r in rows:
            r["workload_id"] = str(r["workload_id"]).replace("h1200", "h300")
            r["horizon_ms"] = 300000
        self.rewrite(rows, self.lines_of(rows))
        short = self.run_build()
        # The same names and the same printed values, but for the one macro that prints the horizon itself.
        self.assertEqual((self.printed(long)["NumFleetMapHorizonSec"], self.printed(short)["NumFleetMapHorizonSec"]),
                         ("1,200", "300"))
        self.assertEqual({k: v for k, v in self.printed(short).items() if k != "NumFleetMapHorizonSec"},
                         {k: v for k, v in self.printed(long).items() if k != "NumFleetMapHorizonSec"})
        self.assertEqual([(n["macro"], n["value"]) for n in short.numbers if not n["macro"].endswith("HorizonSec")],
                         [(n["macro"], n["value"]) for n in long.numbers if not n["macro"].endswith("HorizonSec")])
        self.assertEqual(short.missing_cells, long.missing_cells)
        # The id's horizon is never read: with 1200 in the id and 25 s in the row, the row's value cuts.
        for r in rows:
            r["workload_id"] = str(r["workload_id"]).replace("h300", "h1200")
            r["horizon_ms"] = 25000
        self.rewrite(rows, self.lines_of(rows))
        self.assertTrue([n for n in self.run_build().notes if "COMMANDS PAST THE HORIZON" in n])
        # A row with no horizon drops nothing.
        for r in rows:
            r["horizon_ms"] = ""
            r["open_turns"], r["unstarted_turns"], r["completed_turns"] = "", "", 900
        self.rewrite(rows, self.lines_of(rows))
        self.assertFalse([n for n in self.run_build().notes if "COMMANDS PAST THE HORIZON" in n])

    def test_a_cell_whose_send_lateness_is_large_against_the_reference_gets_the_caveat(self) -> None:
        """The reference's median command time is 100 ms. A p99 lateness of 20 ms is above 10% of it, and 5 ms is not."""
        rows = self.fill()
        for r in rows:
            r["send_late_p99_ms"] = 20.0 if (r["sandbox_mode"], r["seed"]) == ("swap_tuned", 43) else 5.0
        self.rewrite(rows, self.lines_of(rows))
        late = [n for n in self.run_build().notes if "SEND LATENESS ABOVE 10%" in n]
        self.assertEqual(len(late), 6)  # the two tuned cells at each of three idle factors
        self.assertTrue(all("in 1 of 5 run(s)" in n and "(20 ms against a median of 100 ms)" in n for n in late))


LOSS = {"hook_calls": 600, "hook_errors": 0, "mode_base": "V2_uffd_noswap", "freeze_order": "kill_first", "freezes": 400,
        "freeze_failures": 0, "freezes_timed": 400, "freezes_untimed": 0, "freezes_not_committed": 0,
        "freezes_stamp_not_exact": 4, "freezes_in_window": 396, "freeze_entries_full": 0, "loss_window_ms_p50": 12.0,
        "loss_window_ms_p95": 30.0, "loss_window_ms_max": 80.0, "loss_window_not_exact_ms_max": 900.0,
        "slot_mb_at_kill_p50": 36.5, "slot_mb_at_kill_max": 40.0, "slot_mb_at_durable_p50": 36.5,
        "slot_mb_at_durable_max": 40.0, "freezes_per_s": 2.5, "freezes_per_s_peak": 9, "slot_fs": "tmpfs",
        "slot_writers_read": 400, "slot_writers_in_sandbox": 400, "slot_shmem_reads": 398,
        "slot_shmem_rise_mb_p50": 36.0, "slot_shmem_rise_ratio_p50": 0.98, "slot_charged": "sandbox_cgroup",
        "slot_charged_why": "every writer was in the sandbox cgroup", "freeze_p50_ms": 150.0, "ram_peak_mb": 5000.0}


class TestLossWindow(K1):
    """E-MEM-5b: the loss window of a freeze, kill first, 512 VMs. The row is in density.jsonl."""

    def row(self, seed: int = 44, n_ok: int = 512, **odd: object) -> dict[str, object]:
        return density_row("E05b", seed, mode="loss_kill_first", fd=65536, vms=512, n_ok=n_ok, **{**LOSS, **odd})

    def why(self, **odd: object) -> list[str]:
        return failures.mode_failure({"mode": "loss_kill_first", **LOSS, **odd})

    def test_a_good_run_gives_the_window_and_the_slot(self) -> None:
        self.put("E05b", [self.row(s, loss_window_ms_p50=12.0 * f(s)) for s in SEEDS])
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E05b")], [])
        self.assertEqual((got["NumDenLossWindowSeeds"], got["NumDenLossWindowSlotMbAtKillPFiveZero"]), ("5", "36.5"))
        self.assertAlmostEqual(self.exact(res)["NumDenLossWindowLossWindowMsPNineFive"], 30.0, places=9)
        self.assertEqual(self.why(), [])

    def test_a_row_of_the_stand_in_runtime_does_not_count(self) -> None:
        """The stand-in leaves no stamp: 0 timed freezes, the order not observed, and no window or slot size."""
        why = self.why(freezes_timed=0, freezes_untimed=400, freeze_order="not_observed", freezes_in_window=0,
                       loss_window_ms_p50=None, slot_mb_at_kill_p50=None, slot_mb_at_durable_p50=None,
                       slot_charged="not_observed", slot_writers_read=0, slot_writers_in_sandbox=0, slot_shmem_reads=0,
                       slot_shmem_rise_ratio_p50=None)
        text = " | ".join(why)
        for part in ("freeze_order=not_observed", "slot_charged=not_observed", "freezes_timed=0 (no freeze left a stamp",
                     "freezes_untimed=400", "no loss_window_ms_p50 value", "no slot_mb_at_kill_p50 value"):
            self.assertIn(part, text)

    def test_each_column_that_voids_a_row_of_the_loss_mode(self) -> None:
        for odd, part in (
                ({"mode_base": "V2_smart_uffd_noswap"}, "mode_base=V2_smart_uffd_noswap (the mode must run on V2_uffd_noswap)"),
                ({"freezes_not_committed": 1}, "freezes_not_committed=1 (a timed freeze has no commit in a run with no fault)"),
                ({"freezes_in_window": 379}, "freezes_in_window=379 (under 95% of the 400 timed freezes)"),
                ({"slot_fs": "ext4"}, "slot_fs=ext4 (the slot's folder is not on tmpfs)"),
                ({"slot_writers_in_sandbox": 399}, "slot_writers_in_sandbox=399 (not every VM process that was read"),
                ({"slot_shmem_rise_ratio_p50": 0.4}, "slot_shmem_rise_ratio_p50=0.4 (the rise of the cgroup's shmem is not "
                                                     "from 0.5 to 1.5 times the slot's size)"),
                ({"slot_shmem_reads": 379}, "slot_shmem_reads=379 (under 95% of the 400 timed freezes)")):
            why = self.why(**odd)
            self.assertEqual(len(why), 1, odd)
            self.assertTrue(why[0].startswith(part), why[0])

    def test_a_slot_size_of_zero_is_not_known_and_is_no_empty_slot(self) -> None:
        why = self.why(slot_mb_at_kill_p50=0.0)
        self.assertEqual(why, ["slot_mb_at_kill_p50=0 (a slot size of 0 means that the size is not known, not that the "
                               "slot is empty)"])

    def test_the_stamps_may_be_two_above_the_freezes_and_no_more(self) -> None:
        """400 timed freezes against freezes + freeze_failures of 398 is a good run. 397 is not, and 401 is not."""
        self.assertEqual(self.why(freezes=398), [])
        self.assertEqual(self.why(freezes=396, freeze_failures=2), [])
        self.assertEqual(self.why(freezes=397), ["freezes_timed + freezes_untimed is +3 against freezes + freeze_failures "
                                                 "(a good run has from 0 to 2 more)"])
        self.assertEqual(self.why(freezes=401), ["freezes_timed + freezes_untimed is -1 against freezes + freeze_failures "
                                                 "(a good run has from 0 to 2 more)"])

    def test_a_run_with_another_end_is_not_a_run_of_the_experiment(self) -> None:
        rows = [self.row(s) for s in SEEDS if s != 45] + [self.row(45, n_ok=300, end_cause="oom_kill", swap_full=0)]
        self.put("E05b", rows)
        with self.assertRaises(failures.FailedRunError) as e:
            self.run_build()
        self.assertIn("end_cause=oom_kill", str(e.exception))


BURST = {"burst_valid": 1, "burst_end": "ok", "burst_dead_woken": 0, "burst_dead_other": 0, "burst_dead_pager": 0,
         "burst_oom_kills": 0, "burst_reserve_waits": 5, "burst_wakes_waited": 6, "burst_wake_p50_ms": 40.0,
         "burst_wake_p95_ms": 90.0, "burst_wait_p95_ms": 20.0, "burst_peak_mb": 4900.0, "burst_peak_before_mb": 4800.0,
         "burst_sampled_max_mb": 4950.0, "burst_cond1_growth_within_margin": 1, "burst_cond2_margin_covers_growth": 1,
         "burst_cond3_fresh_size_given": 1, "burst_cond4_margins_fit": 1, "memory_max_mb": 5120, "margin_overruns": 0,
         "admission_escapes": 0, "burst_at_once_ms": 50}
# A cell with the reserve off that the kernel ended: no valid burst, a dead VM, and no whole set of wake times.
KILLED = {"burst_valid": 0, "burst_end": "oom_kill", "burst_dead_woken": 2, "burst_oom_kills": 2, "burst_reserve_waits": 0,
          "burst_wakes_waited": 0, "burst_wake_p50_ms": None, "burst_wake_p95_ms": None, "burst_wait_p95_ms": None,
          "burst_peak_mb": 5120.0}


class TestWakeBurst(K1):
    """E-MEM-7b: wakes at once from a pool of frozen VMs, with the admission reserve on and off."""

    def row(self, seed: int, wakes: int, reserve: bool, **odd: object) -> dict[str, object]:
        end = {"end_cause": odd.pop("end_cause")} if "end_cause" in odd else {}
        return density_row("E07b", seed, mode=f"wake{wakes}_{'res' if reserve else 'nores'}", fd=65536, vms=256,
                           n_ok=256, **end, **{**BURST, **odd})

    def fill(self, on=None, off=None, counts=(1, 8, 32, 96), at: int = 32) -> None:
        """``on`` and ``off``: other values for the run of seed 44 with ``at`` wakes, reserve on and off."""
        rows = []
        for s in SEEDS:
            for n in counts:
                rows.append(self.row(s, n, True, **((on or {}) if (s, n) == (44, at) else {})))
                # With the reserve off, 32 and 96 wakes at once end with a kill. Fewer wakes fit under the cap.
                killed = {**KILLED, "end_cause": "oom_kill", "swap_full": 0} if n >= 32 else {"burst_reserve_waits": 0}
                rows.append(self.row(s, n, False, **{**killed, **((off or {}) if (s, n) == (44, at) else {})}))
        self.put("E07b", rows)

    def test_eight_cells_and_a_kill_with_the_reserve_off_is_a_result(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E07b")], [])
        self.assertEqual(got["NumDenWakeBurstModeWakeThreeTwoNoresFailed"], "0")
        self.assertEqual((got["NumDenWakeBurstModeWakeThreeTwoNoresBurstOomKills"],
                          got["NumDenWakeBurstModeWakeThreeTwoResBurstOomKills"]), ("2", "0"))
        # The killed cell has no wake time, and the cell with the reserve on has one.
        self.assertNotIn("NumDenWakeBurstModeWakeThreeTwoNoresBurstWakePFiveZeroMs", got)
        self.assertIn("NumDenWakeBurstModeWakeThreeTwoResBurstWakePFiveZeroMs", got)

    def test_the_bound_of_at_once_is_one_macro_when_every_run_has_the_same(self) -> None:
        self.fill()
        self.assertEqual(self.printed(self.run_build())["NumDenWakeBurstBurstAtOnceMs"], "50")
        self.fill(on={"burst_at_once_ms": 80})  # one run with another bound: the setting is not one value
        self.assertNotIn("NumDenWakeBurstBurstAtOnceMs", self.printed(self.run_build()))

    def test_a_kill_with_the_reserve_on_and_a_dead_vm_are_not_good_cells(self) -> None:
        self.assertEqual(failures.mode_failure({"mode": "wake32_res", **BURST, "end_cause": "oom_kill"}),
                         ["the cell with the reserve on ended with a kill, so it is not a good cell"])
        self.assertEqual(failures.mode_failure({"mode": "wake8_nores", **BURST, "end_cause": "target_reached",
                                                "burst_dead_pager": 1}),
                         ["burst_dead_pager=1 (a VM or a pager died in the burst)"])
        self.assertEqual(failures.mode_failure({"mode": "wake8_res", **BURST, "end_cause": "target_reached",
                                                "burst_valid": 0}), ["burst_valid=0 (the burst is not valid)"])
        self.assertEqual(failures.mode_failure({"mode": "wake96_nores", **BURST, **KILLED, "end_cause": "oom_kill"}), [])

    def test_the_peak_stands_beside_the_peak_before_and_the_sampled_one_is_never_a_peak(self) -> None:
        self.fill(on={"burst_peak_mb": 4800.0})  # one run whose burst did not raise the run's peak
        res = self.run_build()
        note = [n for n in res.notes if n.startswith("E07b ModeWakeThreeTwoRes: the run's peak before the burst")]
        self.assertEqual(len(note), 1)
        self.assertIn("4800 / 4900", note[0])
        self.assertIn("In 1 of 5 run(s) the two are equal: the burst did not raise the run's peak", note[0])
        self.assertFalse([n for n in res.notes if "4950" in n])
        self.assertFalse([m for m in self.printed(res) if "SampledMax" in m])

    def test_the_claim_is_made_for_a_pair_of_one_launch_only(self) -> None:
        """32 wakes: the cell with the reserve off ended with a kill in every launch, and the other is good."""
        self.fill()
        notes = [n for n in self.run_build().notes if n.startswith("E07b: ") and "wake(s) at once, the pair" in n]
        held = [n for n in notes if n.startswith("E07b: 32 wake(s) at once")]
        self.assertEqual(len(held), 1)
        self.assertIn("THE RESERVE HELD THE CAP in 5 pair(s)", held[0])
        self.assertIn("(margin_overruns 0, admission_escapes 0)", held[0])
        # 8 wakes: the cell with the reserve off did not bind, so the pair says nothing.
        idle = [n for n in notes if n.startswith("E07b: 8 wake(s) at once")]
        self.assertEqual(len(idle), 1)
        self.assertIn("THE RESERVE HAD NOTHING TO HOLD in 5 pair(s)", idle[0])

    def test_a_pair_whose_reserve_on_cell_lacks_a_condition_is_not_shown(self) -> None:
        self.fill(on={"burst_reserve_waits": 0, "burst_cond4_margins_fit": 0})
        notes = [n for n in self.run_build().notes if n.startswith("E07b: 32 wake(s) at once")]
        self.assertEqual(len(notes), 2)
        bad = next(n for n in notes if "not shown" in n)
        self.assertIn("not shown (no wake waited for the reserve; burst_cond4_margins_fit is not 1) in 1 pair(s)", bad)
        self.assertIn("THE RESERVE HELD THE CAP in 4 pair(s)", next(n for n in notes if "not shown" not in n))

    def test_a_reserve_off_cell_whose_peak_reached_the_cap_binds(self) -> None:
        self.fill(counts=(8,), at=8, off={"burst_peak_mb": 5120.0})
        notes = [n for n in self.run_build().notes if n.startswith("E07b: 8 wake(s) at once")]
        self.assertTrue([n for n in notes if "THE RESERVE HELD THE CAP in 1 pair(s)" in n])
        self.assertTrue([n for n in notes if "THE RESERVE HAD NOTHING TO HOLD in 4 pair(s)" in n])


COST = {"cost_valid": 1, "cost_wakes": 10, "cost_wakes_ok": 10, "cost_end": "ok", "cost_guest_mem_mb": 672,
        "cost_freeze_ms_p50": 150.0, "cost_wake_ms_p50": 30.0, "cost_restore_ms_p50": 12.0, "cost_first_cmd_ms_p50": 80.0,
        "cost_rss_cmd_kb_p50": 70000, "cost_ssd_kb_p50": 65536}


class TestWakeCost(K1):
    """E-MEM-7: one set of 10 wakes of one VM for each restore path and heap."""

    def row(self, seed: int, path: str, heap: int, **odd: object) -> dict[str, object]:
        pages = [] if path == "file" else [0 if heap == 0 else heap * 256] * 10
        return density_row("E07", seed, mode=f"wakecost_{path}_h{heap}", fd=65536, vms=1, n_ok=1,
                           **{**COST, "cost_path": path, "cost_heap_mb": heap, "cost_pager_delta_pages": pages, **odd})

    def fill(self, **odd: object) -> list[dict[str, object]]:
        rows = [self.row(s, path, heap, **(odd if (s, path, heap) == (45, "pager", 64) else {}))
                for s in SEEDS for path in ("pager", "clustered", "file") for heap in (0, 64, 256, 512, 1024)]
        self.put("E07", rows)
        return rows

    def test_fifteen_cells_and_the_merged_bytes_under_their_name(self) -> None:
        self.fill()
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual([m for m in res.missing_cells if m.startswith("E07:")], [])
        self.assertEqual(len({c.label for c in res.cells if c.experiment == "E07"}), 15)
        self.assertEqual(got["NumMicWakePathModeWakecostPagerHSixFourCostMergedKbPFiveZero"], "65,536")
        self.assertFalse([m for m in got if "CostSsd" in m])

    def test_a_set_counts_only_with_all_of_its_ten_wakes(self) -> None:
        good = {"mode": "wakecost_file_h64", **COST, "cost_path": "file", "cost_heap_mb": 64}
        self.assertEqual(failures.mode_failure(good), [])
        self.assertEqual(failures.mode_failure(dict(good, cost_wakes_ok=9)),
                         ["cost_wakes_ok=9 (not every one of the 10 wakes was done)"])
        self.assertEqual(failures.mode_failure(dict(good, cost_valid=0)), ["cost_valid=0 (the set is not valid)"])
        self.assertEqual(failures.mode_failure(dict(good, cost_wakes=2, cost_wakes_ok=2)),
                         ["cost_wakes=2 (a set has 10 wakes)", "cost_wakes_ok=2 (not every one of the 10 wakes was done)"])

    def test_a_wake_with_no_delta_page_is_not_a_wake_of_the_dirty_set(self) -> None:
        """Heap 64 MiB on the pager path: two wakes read 0 delta pages, and one count was not seen (-1)."""
        pages = [16384] * 7 + [0, 0, -1]
        self.fill(cost_pager_delta_pages=pages)
        with self.assertRaises(failures.FailedRunError) as e:
            self.run_build()
        self.assertIn("cost_pager_delta_pages is 0 in 2 of 10 wake(s) with a heap of 64 MiB: such a wake is not a wake "
                      "of the dirty set", str(e.exception))
        # -1 is "not seen" and is no 0. A heap of 0 has no dirty set, and the file path has no pager.
        base = {"mode": "wakecost_pager_h64", **COST, "cost_path": "pager", "cost_heap_mb": 64}
        self.assertEqual(failures.mode_failure(dict(base, cost_pager_delta_pages=[16384] * 9 + [-1])), [])
        self.assertEqual(failures.mode_failure(dict(base, cost_heap_mb=0, cost_pager_delta_pages=[0] * 10)), [])
        self.assertEqual(failures.mode_failure(dict(base, cost_path="file", cost_pager_delta_pages=[])), [])


class TestStopLaunch(K1):
    """P2: CoPack to 4,095 VMs, and the control of the launch to 2,048, both under E04b."""

    def test_two_cells_by_the_fleet_size(self) -> None:
        rows = [density_row("E04b", s, mode="V2_uffd_noswap", fd=65536, vms=vms, n_ok=n, end_cause=end)
                for s in SEEDS for vms, n, end in ((2048, 2048, "target_reached"), (4095, 3000 + 8 * (s - 44), "disk_full"))]
        self.put("E04b", rows)
        res = self.run_build()
        got = self.printed(res)
        stop = [name for name in got if name.startswith("NumDenCopackStop") and name.endswith("VmsMin")]
        self.assertEqual(sorted(got[name] for name in stop), ["2,048", "2,984"])
        self.assertEqual([m for m in res.missing_cells if m.startswith("E04b")], [])

    def test_a_run_that_the_kits_clock_cut_is_never_the_stop(self) -> None:
        """The time limit sends SIGTERM: the harness writes its row at 2,900 VMs and ends harness_error."""
        spec = self.cfg["experiments"]["E04b"]
        cut = density_row("E04b", 44, mode="V2_uffd_noswap", fd=65536, vms=4095, n_ok=2900, end_cause="harness_error",
                          failure_reason="stopped by SIGTERM")
        why = failures.run_failure("density", cut, spec)
        self.assertEqual(why[0], "end_cause=harness_error")
        self.assertTrue(why[1].startswith("stopped by SIGTERM: NOT STOPPED AT 2900. The kit's time limit or the hard "
                                          "end cut the run"), why)
        # In a build the run stops the experiment, with these words, until the config lists it.
        rows = [density_row("E04b", s, mode="V2_uffd_noswap", fd=65536, vms=4095, n_ok=3000, end_cause="disk_full")
                for s in SEEDS if s != 44] + [cut]
        rows += [density_row("E04b", s, mode="V2_uffd_noswap", fd=65536, vms=2048, n_ok=2048) for s in SEEDS]
        self.put("E04b", rows)
        with self.assertRaises(failures.FailedRunError) as e:
            self.run_build()
        self.assertIn("NOT STOPPED AT 2900", str(e.exception))
        # Another harness error has no such line.
        other = dict(cut, failure_reason="RuntimeError: the pager died")
        self.assertEqual(failures.run_failure("density", other, spec), ["end_cause=harness_error"])


if __name__ == "__main__":
    import unittest

    unittest.main()
