"""Tests for the numbers of the AWS pilots: the build on a table written by hand, and on the committed result files."""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import pilot_export, pilots, schema
from analysis.pilots import PilotError, macro, term

RESULTS = Path(pilots.__file__).resolve().parent.parent / "results"

# Three runs of one cell and one of another, written by hand.
#   cell a: 100, 104 and 96 VMs with 2,048, 2,048 and 1,024 MiB of kernel memory
#   cell b: 50 VMs and no number of kernel memory
RUNS = [{"cell": "a", "run": "1", "vms": "100", "kernel_mb": "2048", "other_mb": "52", "note": "ok"},
        {"cell": "a", "run": "2", "vms": "104", "kernel_mb": "2048", "other_mb": "0", "note": "ok"},
        {"cell": "a", "run": "3", "vms": "96", "kernel_mb": "1024", "other_mb": "8", "note": "cut"},
        {"cell": "b", "run": "1", "vms": "50", "kernel_mb": "", "other_mb": "1", "note": "ok"}]
TABLES = {"runs.csv": RUNS}


def value(m: pilots.PilotMacro) -> tuple[str, float]:
    line = pilots.build_pilots(TABLES, [m]).numbers[0]
    return line["printed"], float(line["value"])


class TestBuildOnAHandWrittenTable(unittest.TestCase):
    def test_each_way_to_take_one_value_of_the_rows(self) -> None:
        a = {"cell": "a"}
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "min", **a)))[0], "96")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "max", **a)))[0], "104")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "mean", **a)))[0], "100")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "sum", **a)))[0], "300")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "count", **a)))[0], "3")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", cell="a", run=2)))[0], "104")  # the only row
        # The first and the last row in the file's order: the last run of cell a with the note ok is run 2.
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "last", cell="a", note="ok")))[0], "104")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "first", cell="a", vms=("max", 99))))[0], "96")
        self.assertEqual(value(macro("A", term("runs.csv", "kernel_mb", "last", per="vms", cell="a"), 3))[0], "10.667")
        # Conditions: a lower bound, an upper bound, and a list of values.
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "count", vms=("min", 100))))[0], "2")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "count", vms=("max", 96))))[0], "2")
        self.assertEqual(value(macro("A", term("runs.csv", "vms", "sum", note=("in", ("cut",)))))[0], "96")

    def test_columns_added_a_column_over_another_and_a_formula_of_two_terms(self) -> None:
        a = {"cell": "a"}
        # Kernel memory for each VM, row by row: 20.48, 19.692..., 10.666...; their mean is 16.946...
        printed, x = value(macro("A", term("runs.csv", "kernel_mb", "mean", per="vms", **a), 2))
        self.assertEqual(printed, "16.95")
        self.assertAlmostEqual(x, (2048 / 100 + 2048 / 104 + 1024 / 96) / 3, places=7)  # the file has ten digits
        self.assertEqual(value(macro("A", term("runs.csv", ("kernel_mb", "other_mb"), "max", **a)))[0], "2,100")
        # The share of a limit of 4,096 MiB, and the step between two runs for each VM of the step.
        self.assertEqual(value(macro("A", term("runs.csv", "kernel_mb", cell="a", run=3), 1, expr="100 * x / 4096"))[0], "25.0")
        step = macro("A", term("runs.csv", "kernel_mb", cell="a", run=1), 1, expr="(x - y) * 1024 / (100 - 96)",
                     y=term("runs.csv", "kernel_mb", cell="a", run=3))
        line = pilots.build_pilots(TABLES, [step]).numbers[0]
        self.assertEqual((line["printed"], line["row_count"], line["column"]), ("262,144.0", "1", "kernel_mb"))
        self.assertIn("(x - y) * 1024 / (100 - 96), with x = value(kernel_mb) of runs.csv [cell=a; run=1]; "
                      "y = value(kernel_mb) of runs.csv [cell=a; run=3]", line["formula"])

    def test_nothing_is_filled_in(self) -> None:
        for bad, words in (
                (macro("A", term("runs.csv", "vms", cell="c")), "no row of runs.csv has cell=c"),
                (macro("A", term("runs.csv", "vms", cell="a")), "3 rows of runs.csv have cell=a, and the macro reads one"),
                (macro("A", term("runs.csv", "kernel_mb", "mean", cell="b")), "has no number in kernel_mb"),
                (macro("A", term("runs.csv", "vms", "mean", cell="a", seed=1)), "runs.csv: no column seed"),
                (macro("A", term("other.csv", "vms")), "the result file other.csv is not in results/aws-pilots"),
                (macro("A", term("runs.csv", "vms", "sum", cell="a"), expr="x / (y - y)", y=term("runs.csv", "vms", cell="b")),
                 "divides by 0"),
                (macro("A", term("runs.csv", "vms", "sum", cell="a"), expr="__import__('os')"), "is not + - * /"),
                (macro("A", term("runs.csv", "vms", "sum", cell="a"), expr="x ** 2"), "is not + - * /"),
                (macro("A2", term("runs.csv", "vms", "sum", cell="a")), "a macro name has letters only")):
            with self.assertRaises(PilotError) as e:
                pilots.build_pilots(TABLES, [bad])
            self.assertIn(words, str(e.exception))
        with self.assertRaises(PilotError):  # one name, two macros
            pilots.build_pilots(TABLES, [macro("A", term("runs.csv", "vms", "sum", cell="a"))] * 2)
        with self.assertRaises(PilotError):
            term("runs.csv", "vms", "median")

    def test_a_macro_that_prints_text(self) -> None:
        ends = (("ok", "the run ended well"), ("cut", "the run was cut"))
        build = lambda m: pilots.build_pilots(TABLES, [m]).numbers[0]  # noqa: E731
        # The one text of the rows, as it is: both rows of run 1 have the note ok.
        line = build(pilots.text_macro("A", "runs.csv", "note", "what", run=1))
        self.assertEqual((line["printed"], line["value"], line["row_count"], line["formula"]), ("ok", "ok", "2", "text(note)"))
        # Fixed words for the end of the text. The value column keeps the text of the file.
        line = build(pilots.text_macro("A", "runs.csv", "note", "what", ends, cell="a", run=3))
        self.assertEqual((line["printed"], line["value"]), ("the run was cut", "cut"))
        self.assertIn("\\newcommand{\\NumPilotA}{the run was cut}", pilots.render_tex(pilots.build_pilots(TABLES, [
            pilots.text_macro("A", "runs.csv", "note", "what", ends, cell="a", run=3)])))
        tables = {"runs.csv": RUNS + [{**RUNS[0], "cell": "c", "note": "50%_done"}, {**RUNS[0], "cell": "d", "note": ""}]}
        for bad, words in (
                (pilots.text_macro("A", "runs.csv", "note", cell="a"), "hold 2 texts in note"),
                (pilots.text_macro("A", "runs.csv", "note", cell="z"), "hold 0 texts in note"),
                (pilots.text_macro("A", "runs.csv", "note", cell="d"), "reads one that is not empty"),
                (pilots.text_macro("A", "runs.csv", "note", "", (("done", "x"),), cell="a", run=1), "has none of the ends"),
                (pilots.text_macro("A", "runs.csv", "note", cell="c"), "TeX reads as a command"),
                (pilots.text_macro("A", "other.csv", "note"), "the result file other.csv is not in results/aws-pilots")):
            with self.assertRaises(PilotError) as e:
                pilots.build_pilots(tables, [bad])
            self.assertIn(words, str(e.exception))

    def test_the_two_files_of_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "results" / "aws-pilots"
            folder.mkdir(parents=True)
            with (folder / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(RUNS[0]))
                w.writeheader()
                w.writerows(RUNS)
            result = pilots.build_pilots(pilots.read_tables(Path(tmp) / "results"),
                                         [macro("VmsMax", term("runs.csv", "vms", "max", cell="a"), what="the largest run"),
                                          macro("Kernel", term("runs.csv", "kernel_mb", "mean", cell="a"), 1)])
            pilots.write(result, Path(tmp) / "out")
            tex = (Path(tmp) / "out" / "numbers_pilots.tex").read_text(encoding="utf-8").splitlines()
            self.assertEqual(tex[2:], ["\\newcommand{\\NumPilotKernel}{1,706.7}% src=results/aws-pilots/runs.csv",
                                       "\\newcommand{\\NumPilotVmsMax}{104}% src=results/aws-pilots/runs.csv"])
            with (Path(tmp) / "out" / "numbers_pilots.csv").open(newline="", encoding="utf-8") as fh:
                lines = list(csv.DictReader(fh))
            self.assertEqual(lines[1], {"macro": "NumPilotVmsMax", "printed": "104", "value": "104", "file": "runs.csv",
                                        "rows": "cell=a", "row_count": "3", "column": "vms", "formula": "max(vms)",
                                        "what": "the largest run"})
            # No folder of the pilots: the command stops with code 2 and writes nothing.
            with redirect_stderr(io.StringIO()) as err:
                code = pilots.main(["--results", str(Path(tmp) / "none"), "--out", str(Path(tmp) / "out2")])
            self.assertEqual((code, (Path(tmp) / "out2").exists()), (2, False))
            self.assertIn("STOPPED: the folder results/aws-pilots does not exist", err.getvalue())


class TestTheCommittedResultFiles(unittest.TestCase):
    """The pilots' result files of the repository, and the values that the paper prints from them."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = pilots.read_tables(RESULTS)
        cls.got = pilots.build_pilots(cls.tables).printed()

    def test_the_files_and_what_every_row_names(self) -> None:
        self.assertEqual(sorted(self.tables), ["hole_punch_runs.csv", "hole_punch_snapshots.csv", "kvm_cells.csv", "kvm_copack_fit.csv",
                                               "kvm_hosts.csv", "kvm_model.csv", "kvm_rows.csv", "lambda_resumes.csv",
                                               "one_host_host.csv", "one_host_llm.csv", "one_host_vms.csv", "reload_sweep.csv"])
        pilot_of = {"hole": "hole_punch", "kvm": "kvm", "lambda": "lambda", "one": "one_host", "reload": "reload"}
        for file, rows in self.tables.items():
            self.assertTrue(rows, file)
            self.assertEqual({r["pilot"] for r in rows}, {pilot_of[file.split("_")[0]]}, file)
        # Each run names its host type, its kernel, its Firecracker version, the harness's commit and its date.
        for r in self.tables["kvm_cells.csv"]:
            self.assertEqual((r["host_type"], r["kernel"], r["firecracker_version"], r["runs"], len(r["commit"])),
                             ("c5d.metal", "7.0.0-1021-aws", "Firecracker v1.11.0", "1", 40), r["cell"])
            self.assertRegex(r["start_utc"], r"^2026-12-1[89]T")
        self.assertEqual({(r["host_type"], r["kernel"], r["runs"]) for r in self.tables["one_host_vms.csv"]},
                         {("g4dn.metal", "7.0.0-1021-aws", "1")})
        self.assertEqual({(r["host_type"], r["run_date_utc"], r["runs"]) for r in self.tables["reload_sweep.csv"]},
                         {("g6.8xlarge", "2026-12-19", "1")})
        self.assertEqual({r["runs"] for r in self.tables["lambda_resumes.csv"]}, {"10"})

    def test_no_value_is_a_leak(self) -> None:
        for file, rows in self.tables.items():
            pilot_export._check(file, rows)  # the leak rule of the rows, 12 digits in a row, a path
            for r in rows:
                for column, text in r.items():
                    self.assertEqual(schema.leak_matches(text), [], f"{file}: {column}")

    def test_the_values_that_the_paper_prints(self) -> None:
        want = {
            # The swap baseline: 12 runs with swap, 5 with swap full, 7 at the floor.
            "SwapRuns": "12", "SwapFullRuns": "5", "FloorRuns": "7", "SwapThreeTwoRuns": "3", "SwapEightRuns": "1",
            "FloorVmsMin": "1,568", "FloorVmsMax": "1,584", "FloorKernelSharePctMin": "98.7", "FloorKernelSharePctMax": "99.6",
            "SwapEightVmsMin": "304", "SwapThreeTwoVmsMin": "896", "SwapThreeTwoVmsMax": "904", "SwapFourEightSwapUsedGibMin": "47.7",
            "KernelPerVm": "3.22", "KernelPerVmRuns": "13", "RamSwapPerVm": "38.8", "ModelFloorVms": "1,566", "ModelFloorSwapGib": "59.6",
            # The table of fields, and the bytes for each slot from two sets of runs.
            "LimitFourKKernelPerVm": "2.732", "LimitSixtyFiveKKernelPerVm": "3.222", "LimitOneMKernelPerVm": "11.132",
            "LimitOneMVmallocPerVm": "8.098", "LimitSixtyFiveKPageTablesBothPerVm": "2.25", "SlotBytesNoSwapLow": "8.48",
            "SlotBytesNoSwapHigh": "8.50", "SlotBytesTableLow": "8.36", "SlotBytesTableHigh": "8.44",
            # The run without swap: the sampler saw 72, and the harness started 128.
            "NoSwapSamplerVms": "72", "NoSwapSamples": "2", "NoSwapLaunchedOk": "128", "NoSwapVmsByRamPerVm": "121",
            # CoPack: 77.49 GiB for 2,048 created VMs, of which 1,953 were frozen.
            "CopackCreated": "2,048", "CopackLiveMin": "94", "CopackLiveMax": "97", "CopackFrozenAtTarget": "1,953",
            "CopackDiskGibAtTwoK": "77.5", "CopackDiskMibPerVmAtTwoK": "38.7", "CopackDiskMibPerFrozenVm": "40.6",
            "CopackRamPeakMb": "4,578", "CopackKernelPerLiveVm": "3.4", "CopackOomKills": "0",
            "TunedRuns": "5", "TunedOomKills": "0", "TunedAtHardLimitRuns": "2", "TunedSoftLimitRuns": "3",
            # The one host, the reload sweep and Lambda.
            "OneHostVms": "256", "OneHostTtftPFiveZeroMsBeside": "567", "OneHostTtftPFiveZeroMsAloneAfter": "568",
            "OneHostRampSecBeside": "168.9", "OneHostRampSecAlone": "164.9", "OneHostStreams": "8", "OneHostLiveMin": "82",
            "OneHostLiveMax": "87", "OneHostCpuPctBeside": "4.5",
            "ReloadTierTwoCtxSixteenKRatio": "0.89", "ReloadTierSixCtxSixteenKRatio": "4.50", "ReloadTierSixCtxEightKReloadMs": "688",
            "ReloadTierTwoCtxTwentyFourKPrefillMs": "14,725", "ReloadTierTwoCtxEightKRuns": "1",
            "LambdaResumeSecShortGapMin": "0.62", "LambdaResumeSecShortGapMax": "0.63", "LambdaResumeSecLongGapMin": "0.86",
            "LambdaResumesPerCellMin": "10", "LambdaCells": "9",
        }
        self.assertEqual({k: self.got.get("NumPilot" + k) for k in want}, want)

    def test_a_run_too_short_for_the_sampler_gets_its_stop_from_the_harness_rows(self) -> None:
        # Every baseline run with fewer than 10 samples has the macros, and no other run is such a run.
        short = {r["cell"] for r in self.tables["kvm_cells.csv"]
                 if r["samples"] and float(r["samples"]) < pilots.MIN_SAMPLES and float(r["n_ok"]) > 16}
        self.assertEqual(short, {cell for cell, _, _ in pilots.SHORT_RUNS})
        self.assertEqual(self.got["NumPilotShortRuns"], "3")
        want = {  # samples, the sampler's reading, last row with no kill, first row with a kill, kills, live after, MiB, VMs
            "FourK": ("1", "72", "96", "128", "5", "124", "41.7", "123"),
            "SixtyFiveK": ("2", "72", "96", "128", "6", "124", "42.2", "121"),
            "OneM": ("1", "64", "96", "104", "4", "104", "50.1", "102")}
        names = ("Samples", "SamplerVms", "StartedNoKill", "StartedAtKill", "Kills", "LiveAfterKills", "RamPerVm", "VmsByRamPerVm")
        for token, values in want.items():
            self.assertEqual(tuple(self.got[f"NumPilotNoSwap{token}{n}"] for n in names), values, token)
        # The harness's rows give the same kernel memory for each VM as the one sample, and the same bytes for each slot.
        self.assertEqual((self.got["NumPilotNoSwapFourKKernelPerVm"], self.got["NumPilotNoSwapSixtyFiveKKernelPerVm"],
                          self.got["NumPilotNoSwapOneMKernelPerVm"]), ("2.730", "3.227", "11.193"))
        self.assertEqual((self.got["NumPilotSlotBytesRowsLow"], self.got["NumPilotSlotBytesRowsHigh"]), ("8.48", "8.50"))
        # A count of runs for each row of the swap table, each column of the table of fields, each cell of the reload table.
        runs = [n for n in self.got if n.endswith("Runs") and n.startswith(("NumPilotSwap", "NumPilotLimit", "NumPilotReload"))]
        self.assertEqual(len([n for n in runs if n.startswith("NumPilotReload")]), 6)
        self.assertEqual([self.got[f"NumPilotLimit{t}Runs"] for t in ("FourK", "SixtyFiveK", "OneM")], ["1", "1", "1"])
        self.assertEqual([self.got[f"NumPilotSwap{t}Runs"] for _, t in pilots.SWAP_SIZES], ["1", "1", "3", "1", "3", "3", "1"])

    def test_the_rows_of_the_hole_punch_probe(self) -> None:
        """What the probe's rows show on the L4 launch, for the paper's sentence on a hole punched into the tier."""
        snaps = {(r["run"], r["snapshot"]): r for r in self.tables["hole_punch_snapshots.csv"] if r["launch"] == "l4"}
        self.assertEqual(len(snaps), 9)
        # No snapshot counts a pinned or locked page of the tier.
        self.assertEqual({(r["VmPin_kB"], r["VmLck_kB"], r["tier_Locked_kB"]) for r in snaps.values()}, {("0", "0", "0")})
        before, after = snaps[("q1_punch", "after_warm")], snaps[("q1_punch", "after_punch")]

        def change(column: str) -> int:
            return int(after[column]) - int(before[column])

        # The hole took 512 MiB of blocks out of the tier's files, and the host's free memory did not rise.
        self.assertEqual((change("tier_files_allocated_bytes"), change("sys_Shmem_kB")), (-512 * 2 ** 20, -512 * 2 ** 10))
        self.assertEqual((change("sys_MemFree_kB"), change("sys_MemAvailable_kB")), (424, -504))
        # After the punch 5 of 16 prompts came back with the first pass's text; without it 16 of 16.
        last = {r["run"]: r for r in self.tables["hole_punch_runs.csv"] if r["launch"] == "l4" and r["phase"] == "fill_pass2"}
        self.assertEqual({k: (r["answered"], r["offload_tier_hit_tokens"], r["same_text_as_first_pass"], r["prompts"])
                          for k, r in last.items()},
                         {"q1_control": ("16", "176128", "16", "16"), "q1_punch": ("16", "176128", "5", "16")})

    def test_three_values_that_the_rows_hold_and_the_text_needs(self) -> None:
        """The probe's counts, the split of the runs with a soft limit, and the p95 of the load phases, each against its rows."""
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        # The hole-punch probe on the L4: 16 prompts less those with the first pass's text.
        last = {r["run"]: r for r in self.tables["hole_punch_runs.csv"] if r["launch"] == "l4" and r["phase"] == "fill_pass2"}
        other = {run: str(int(r["prompts"]) - int(r["same_text_as_first_pass"])) for run, r in last.items()}
        self.assertEqual(other, {"q1_punch": "11", "q1_control": "0"})
        self.assertEqual((got["HolePunchOtherText"], got["HolePunchPrompts"]), (other["q1_punch"], "16"))
        self.assertEqual((got["HolePunchControlOtherText"], got["HolePunchControlPrompts"]), (other["q1_control"], "16"))
        # The three runs with a soft limit: two within 1 MiB of it, one above. With the two at the hard limit, the five tuned runs.
        soft = {r["cell"]: float(r["memory_current_mb"]) - pilots.SOFT_LIMIT_MB
                for r in self.tables["kvm_cells.csv"] if r["cell"] in pilots.TUNED_CELLS and r["memory_high_mb"]}
        self.assertEqual({cell for cell, over in soft.items() if abs(over) <= 1}, {"tuned096_a", "tuned096_b"})
        self.assertEqual({cell for cell, over in soft.items() if over > 1}, {"th096_a"})
        self.assertEqual((got["TunedAtSoftLimitRuns"], got["TunedAboveSoftLimitRuns"]), ("2", "1"))
        self.assertEqual(sum(int(got[f"Tuned{n}Runs"]) for n in ("AtHardLimit", "AtSoftLimit", "AboveSoftLimit")), int(got["TunedRuns"]))
        # The time to first token at p95 in the three load phases, as the rows have it, in whole ms.
        phases = {r["phase"]: r["ttft_p95_ms"] for r in self.tables["one_host_llm.csv"]}
        self.assertEqual((phases["alone1"], phases["with_density"], phases["alone2"]), ("574.16", "573.9", "574.8"))
        self.assertEqual((got["OneHostTtftPNineFiveMsAloneBefore"], got["OneHostTtftPNineFiveMsBeside"],
                          got["OneHostTtftPNineFiveMsAloneAfter"]), ("574", "574", "575"))
        # No cell of the result file holds the slope of the group's RAM plus swap, so no macro prints it.
        self.assertEqual([c for c in self.tables["kvm_cells.csv"][0] if c.startswith("slope_") and "swap" in c],
                         ["slope_anon_plus_swap_mb"])

    def test_the_cost_model_from_its_inputs(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        model = {r["key"]: r["value"] for r in self.tables["kvm_model.csv"]}
        cells = {r["cell"]: r for r in self.tables["kvm_cells.csv"]}
        # The slope that the model was fed is the mean slope of the five runs that the model names.
        self.assertEqual(tuple(model["cells_used"].split()), pilots.MODEL_CELLS)
        self.assertEqual({cells[c]["fd_limit"] for c in pilots.MODEL_CELLS}, {"1048576"})
        slope = sum(float(cells[c]["slope_anon_plus_swap_mb"]) for c in pilots.MODEL_CELLS) / 5
        self.assertEqual((model["swappable_mb_per_vm"], f"{slope:.2f}"), ("38.93", "38.93"))
        self.assertEqual((got["ModelSwappablePerVm"], got["ModelSwappablePerVmFromRuns"], got["ModelSwappableRuns"]),
                         ("38.93", "38.93", "5"))
        # Its kernel memory for each VM is the group's kernel memory over 16 VMs in a setup check.
        checks = [r for r in self.tables["kvm_rows.csv"] if r["cell"] in pilots.CHECK_CELLS and r["n_ok"] == "16" and r["status"] == "ok"]
        self.assertEqual(sorted(r["kernel_mb"] for r in checks), ["52.3", "52.3", "52.4"])
        self.assertEqual((got["ModelKernelCheckRuns"], got["ModelKernelCheckVms"]), ("3", "16"))
        self.assertEqual((got["ModelKernelPerVmCheckMin"], got["ModelKernelPerVmCheckMax"], got["ModelKernelPerVm"]),
                         ("3.269", "3.275", "3.269"))
        # The floor is the limit over that input. The swap from the rounded inputs is 0.1 GiB below the model's own.
        self.assertEqual(f"{5120 / 3.269:.1f}", "1566.2")
        self.assertEqual((got["ModelFloorVmsFromInput"], got["ModelFloorVms"]), ("1,566", "1,566"))
        self.assertEqual(f"{5120 / 3.269 * 38.93 / 1024:.2f}", "59.54")
        self.assertEqual((got["ModelFloorSwapGibFromInput"], got["ModelFloorSwapGib"]), ("59.5", "59.6"))
        # The measured kernel memory for each live VM gives a higher floor: the table's run, and the mean of the 13 runs.
        self.assertEqual((cells["s096_a"]["kernel_per_vm_mb"], f"{5120 / 3.222:.1f}"), ("3.222", "1589.1"))
        self.assertEqual((got["ModelFloorVmsFromMeasured"], got["ModelFloorVmsFromMeasuredMean"]), ("1,589", "1,590"))
        self.assertEqual(got["ModelFloorSwapGibFromMeasured"], "60.4")
        self.assertTrue(int(got["ModelFloorVms"].replace(",", "")) <= int(got["FloorVmsMin"].replace(",", ""))
                        <= int(got["FloorVmsMax"].replace(",", "")) <= int(got["ModelFloorVmsFromMeasured"].replace(",", "")))

    def test_each_tuned_run_and_how_it_ended(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        cells = {r["cell"]: r for r in self.tables["kvm_cells.csv"]}
        self.assertEqual(tuple(cell for cell, _, _ in pilots.TUNED_RUNS), pilots.TUNED_CELLS)
        # What the options of each run turned on, as the token says.
        self.assertEqual({token: (cells[cell]["extra_args"], cells[cell]["zswap_enabled"]) for cell, token, _ in pilots.TUNED_RUNS}, {
            "ZswapCapSoftA": ("--memory-high-mb 4608 --zswap-max-mb 1024", "Y"),
            "ZswapCapSoftB": ("--memory-high-mb 4608 --zswap-max-mb 1024", "Y"),
            "ZswapCap": ("--zswap-max-mb 1024", "Y"), "ZswapOnly": ("", "Y"), "SoftOnly": ("--memory-high-mb 4608", "N")})
        want = {  # VMs at the end, started VMs, kernel share, how it ended
            "ZswapCapSoftA": ("592", "591", "57.2", "a connection of the harness was refused"),
            "ZswapCapSoftB": ("984", "983", "69.9", "a connection of the harness was refused"),
            "ZswapCap": ("1,448", "1,440", "91.7", "a call of the harness timed out"),
            "ZswapOnly": ("1,560", "1,552", "98.2", "a call of the harness timed out"),
            "SoftOnly": ("1,424", "1,416", "89.7", "a call of the harness timed out")}
        for cell, token, _ in pilots.TUNED_RUNS:
            self.assertEqual(tuple(got[f"Tuned{token}{n}"] for n in ("Vms", "Started", "KernelSharePct", "End")), want[token], token)
            self.assertEqual(got[f"Tuned{token}Vms"].replace(",", ""), cells[cell]["live_vms_at_stop"])
            self.assertTrue(cells[cell]["status"].endswith(("timed out", "Connection refused")), cell)
            self.assertEqual(got[f"Tuned{token}OomKills"], "0")
        self.assertEqual((got["TunedSoftOnlyMemoryMb"], got["TunedZswapCapSwapUsedGib"], got["TunedZswapCapSoftARunSec"]),
                         ("4,731.9", "54.8", "206"))

    def test_each_freeze_run_of_copack(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        names = ("Target", "Created", "OpenFiles", "LiveAtTarget", "FrozenAtTarget", "RamPeakMb", "DiskGibAtTarget", "DiskMibPerVm",
                 "DiskMibPerFrozenVm", "FrozenVmKernelMib", "LiveVmKernelMib", "FitRows", "OomKills", "SwapPeakMb")
        want = {
            "OneKSixtyFiveK": ("1,024", "1,024", "65,536", "96", "928", "4,575", "37.2", "37.2", "41.1", "0.0054", "3.43", "7", "0", "0"),
            "TwoKSixtyFiveK": ("2,048", "2,048", "65,536", "95", "1,953", "4,578", "77.5", "38.7", "40.6", "0.0051", "3.44", "15", "0",
                               "0"),
            "OneKOneM": ("1,024", "1,024", "1,048,576", "81", "943", "4,598", "37.8", "37.8", "41.1", "0.0053", "11.33", "7", "0", "0"),
            "TwoKOneM": ("2,048", "2,048", "1,048,576", "81", "1,967", "4,596", "76.4", "38.2", "39.8", "0.0051", "11.26", "15", "0", "0")}
        self.assertEqual({token: tuple(got[f"CopackRun{token}{n}"] for n in names) for _, token, _ in pilots.COPACK_RUNS}, want)
        # The four runs are the runs of the fit, and each row at the target has the status ok.
        self.assertEqual({cell for cell, _, _ in pilots.COPACK_RUNS}, {r["cell"] for r in self.tables["kvm_copack_fit.csv"]})
        for cell, token, target in pilots.COPACK_RUNS:
            (row,) = [r for r in self.tables["kvm_rows.csv"] if r["cell"] == cell and r["n_ok"] == str(target) and r["status"] == "ok"]
            self.assertEqual(got[f"CopackRun{token}LiveAtTarget"], row["live_vms"])
            self.assertEqual(f"{float(row['disk_delta_gb']) * 1024 / (target - int(row['live_vms'])):.1f}",
                             got[f"CopackRun{token}DiskMibPerFrozenVm"])
        # The run of 2,048 at 65,536 open files has the values of the macros that the text already prints.
        for new, old in (("Created", "CopackCreated"), ("LiveAtTarget", "CopackLiveAtTarget"), ("FrozenAtTarget", "CopackFrozenAtTarget"),
                         ("RamPeakMb", "CopackRamPeakMb"), ("DiskGibAtTarget", "CopackDiskGibAtTwoK"), ("LiveMin", "CopackLiveMin"),
                         ("DiskMibPerVm", "CopackDiskMibPerVmAtTwoK"), ("DiskMibPerFrozenVm", "CopackDiskMibPerFrozenVm"),
                         ("LiveMax", "CopackLiveMax"), ("OomKills", "CopackOomKills"), ("SwapPeakMb", "CopackSwapPeakMb")):
            self.assertEqual(got["CopackRunTwoKSixtyFiveK" + new], got[old], new)

    def test_what_a_reload_read_and_the_model(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        rows = self.tables["reload_sweep.csv"]
        self.assertEqual({r["model"] for r in rows}, {got["ReloadModel"]})
        self.assertEqual(got["ReloadModel"], "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ")
        read = {(tier, ctx): got[f"Reload{t}{c}ReadMib"] for tier, t, ctx, c in pilots.RELOAD_CELLS}
        self.assertEqual(read, {("2.0", 8192): "1,344", ("2.0", 16384): "4,032", ("2.0", 24576): "4,032",
                                ("6.0", 8192): "1,344", ("6.0", 16384): "2,592", ("6.0", 24576): "3,840"})
        self.assertEqual({(r["tier_gib"], int(r["ctx_tokens"])): f"{float(r['nvme_read_mb']):,.0f}" for r in rows}, read)
        # No column of the file holds the size of a prompt's KV.
        self.assertEqual([c for c in rows[0] if "kv" in c.lower() or "bytes" in c.lower()], [])

    def test_the_same_files_give_the_same_text(self) -> None:
        a = pilots.render_tex(pilots.build_pilots(self.tables))
        b = pilots.render_tex(pilots.build_pilots(pilots.read_tables(RESULTS)))
        self.assertEqual(a, b)
        self.assertEqual(len(a.splitlines()), 2 + len(self.got))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(pilots.main(["--results", str(RESULTS), "--out", tmp]), 0)
            self.assertEqual((Path(tmp) / "numbers_pilots.tex").read_text(encoding="utf-8"), a)
        self.assertIn(f"{len(self.got)} macros from results/aws-pilots", out.getvalue())


class TestTheFitOnTwoCounts(unittest.TestCase):
    def test_known_answer(self) -> None:
        """Kernel memory of 3 MiB for each live VM, 0.005 MiB for each frozen VM and 7 MiB that no VM has."""
        live = [96.0, 97.0, 95.0, 94.0, 96.0, 95.0]
        frozen = [32.0, 95.0, 161.0, 290.0, 416.0, 673.0]
        kernel = [3.0 * a + 0.005 * b + 7.0 for a, b in zip(live, frozen)]
        per_live, per_frozen, constant = pilot_export.fit_two(live, frozen, kernel)
        self.assertAlmostEqual(per_live, 3.0, places=9)
        self.assertAlmostEqual(per_frozen, 0.005, places=9)
        self.assertAlmostEqual(constant, 7.0, places=6)
        # The slope over the frozen count alone is another number, because the live count moves in these rows.
        n, mb, my = len(frozen), sum(frozen) / len(frozen), sum(kernel) / len(kernel)
        alone = sum((b - mb) * (y - my) for b, y in zip(frozen, kernel)) / sum((b - mb) ** 2 for b in frozen)
        self.assertEqual(n, 6)
        self.assertLess(alone, 0.004)
        # Fewer than four rows, and two counts that move together, give no fit.
        for bad in (([1.0, 2.0, 3.0], [1.0, 5.0, 2.0], [1.0, 2.0, 3.0]),
                    ([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 5.0]),
                    ([5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0])):
            with self.assertRaises(pilot_export.ExportError):
                pilot_export.fit_two(*bad)

    def test_the_four_runs_of_the_committed_file(self) -> None:
        with (RESULTS / "aws-pilots" / "kvm_copack_fit.csv").open(newline="", encoding="utf-8") as fh:
            fits = {r["cell"]: r for r in csv.DictReader(fh)}
        got = {cell: (r["rows_used"], f"{float(r['kernel_mb_per_live_vm']):.2f}", f"{float(r['kernel_mb_per_frozen_vm']):.5f}")
               for cell, r in fits.items()}
        self.assertEqual(got, {"copack1024_a": ("7", "3.43", "0.00538"), "copack2048_a": ("15", "3.44", "0.00509"),
                               "copack1024_r1": ("7", "11.33", "0.00529"), "copack2048_r1": ("15", "11.26", "0.00514")})
        printed = pilots.build_pilots(pilots.read_tables(RESULTS)).printed()
        self.assertEqual([printed["NumPilot" + n] for n in (
            "CopackFitRuns", "CopackFrozenVmKernelMibMin", "CopackFrozenVmKernelMibMax", "CopackFitLiveVmKernelMibMin",
            "CopackFitLiveVmKernelMibMax", "CopackFitLiveVmKernelMibOneMMin", "CopackFitLiveVmKernelMibOneMMax")],
            ["4", "0.0051", "0.0054", "3.43", "3.44", "11.26", "11.33"])
        # No macro prints the slope over the frozen count alone.
        self.assertNotIn("NumPilotCopackKernelPerFrozenVmMax", printed)
        cells = pilots.read_tables(RESULTS)["kvm_cells.csv"]
        self.assertIn("copack_slope_over_frozen_alone_mb", cells[0])
        self.assertNotIn("copack_kernel_mb_per_frozen_vm", cells[0])


class TestExport(unittest.TestCase):
    def test_a_value_that_may_not_leave_the_raw_folder_stops_the_export(self) -> None:
        digits = "9" * 12
        for bad in ("account " + digits, "/opt/place/raw/file.csv"):
            with self.assertRaises(pilot_export.ExportError) as e:
                pilot_export._check("kvm_cells.csv", [{"cell": "a", "status": "ok"}, {"cell": "b", "status": bad}])
            self.assertIn("kvm_cells.csv:3: column status holds a value that may not leave the raw folder", str(e.exception))
            self.assertNotIn(bad, str(e.exception))  # the message never repeats the value
        pilot_export._check("kvm_cells.csv", [{"cell": "a", "status": "at memory.max (5119.7 of 5120 MiB), 2.5/s"}])

    def test_the_reload_sweeps_rows_are_copied_with_the_tier_and_the_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bench" / "gpuq" / "raw" / "l4"
            raw.mkdir(parents=True)
            (raw / "versions.txt").write_text("commit abc\nkernel 7.0.0-test\nos Ubuntu\n", encoding="utf-8")
            (raw / "stage0b_rows.csv").write_text(
                "model,cpu_buf,ctx_tokens,cold_ms,gpu_hit_ms,reload_ms,speedup_vs_cold,nvme_read_mb,commit,vllm_version,"
                "torch_version,gpu,driver,instance_type,run_date_utc\n"
                "m,2.0G_cliff,8192,4000.0,100.0,500.0,8.0,1344.0,abc,0.35.0,2.14.0,L4,620,g6.8xlarge,2026-12-19\n", encoding="utf-8")
            out = Path(tmp) / "out"
            out.mkdir()
            pilot_export._reload(Path(tmp) / "bench", out)
            with (out / "reload_sweep.csv").open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["pilot"], rows[0]["tier_gib"], rows[0]["cold_ms"], rows[0]["reload_ms"], rows[0]["kernel"],
                              rows[0]["host_type"], rows[0]["runs"]), ("reload", "2.0", "4000.0", "500.0", "7.0.0-test",
                                                                      "g6.8xlarge", "1"))
            # A raw folder with no file of a pilot stops the command, and its exit code is 2.
            with redirect_stderr(io.StringIO()) as err:
                code = pilot_export.main(["--bench", str(Path(tmp) / "bench"), "--out", str(Path(tmp) / "out3")])
            self.assertEqual(code, 2)
            self.assertIn("pilot_export: ", err.getvalue())


if __name__ == "__main__":
    unittest.main()
