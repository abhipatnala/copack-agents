"""Tests for the numbers of the AWS pilots: the build on a table written by hand, and on the committed result files."""

from __future__ import annotations

import csv
import io
import json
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
                                               "kvm_hosts.csv", "kvm_model.csv", "kvm_prediction.csv", "kvm_rows.csv",
                                               "lambda_resumes.csv", "one_host_host.csv", "one_host_llm.csv", "one_host_vms.csv",
                                               "reload_sweep.csv"])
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

    def test_the_record_of_the_prediction(self) -> None:
        """The record's own arithmetic, and that it was written before the runs that it predicts."""
        record = {r["key"]: r for r in self.tables["kvm_prediction.csv"]}
        value = {k: r["value"] for k, r in record.items()}
        self.assertEqual({r["part"] for r in record.values()},
                         {"written", "input", "model", "predicted", "correction", "known_before", "kind", "earlier_estimate"})
        # Each row of the table has a kind. Only the rows whose outcome no earlier file held are blind.
        kinds = {k: r["value"] for k, r in record.items() if r["part"] == "kind"}
        self.assertEqual(set(kinds.values()), {"blind", "outcome known before", "in the sample"})
        self.assertEqual(sorted(k for k, v in kinds.items() if v == "outcome known before"),
                         ["kind_swap_0", "kind_swap_32", "kind_swap_8"])
        self.assertEqual((value["known_live_vms_swap_8"], value["known_live_vms_swap_32"]), ("315", "897"))
        self.assertEqual(len(record), len(self.tables["kvm_prediction.csv"]))  # each key once
        cells = {r["cell"]: r for r in self.tables["kvm_cells.csv"]}
        # The one setup check ended before the record's time. The two other checks and every run at 65,536 started after it.
        self.assertEqual((value["runs_before"], value["written_utc"]), (pilots.PRED_CHECK, "2026-12-18T23:45:00Z"))
        self.assertLess(cells[pilots.PRED_CHECK]["end_utc"], value["written_utc"])
        later = [r for r in cells.values() if r["fd_limit"] in ("65536", "4096") and r["cell"] != pilots.PRED_CHECK]
        self.assertEqual(len(later), 23)  # 14 baseline runs, 2 of CoPack, 5 tuned runs and the 2 later setup checks
        self.assertTrue(all(r["start_utc"] > value["written_utc"] for r in later))
        self.assertEqual(tuple(c for c in cells if c.startswith("smoke")), (pilots.PRED_CHECK, *pilots.LATER_CHECKS))
        # The five runs of the slope are the model's, and each of them had ended.
        self.assertEqual(tuple(value["swappable_cells"].split()), pilots.MODEL_CELLS)
        self.assertTrue(all(cells[c]["end_utc"] < value["written_utc"] for c in pilots.MODEL_CELLS))
        # The inputs, and each predicted value from them by the record's model.
        limit, kernel, swappable = float(value["memory_limit_mib"]), float(value["kernel_mib_per_vm"]), float(value["swappable_mib_per_vm"])
        self.assertEqual(f"{float(value['check_kernel_mib']) / float(value['check_vms']):.3f}", value["kernel_mib_per_vm"])
        for size in (0, 8, 32, 48):
            self.assertEqual(f"{(limit + size * 1024) / (swappable + kernel):.0f}", value[f"live_vms_swap_{size}"], size)
        self.assertEqual(f"{limit / kernel:.0f}", value["live_vms_floor"])
        self.assertEqual(f"{limit / kernel * swappable / 1024:.1f}", value["swap_gib_at_floor"])
        # With 48 GiB the full swap comes first, and from 64 GiB on the floor does.
        self.assertLess((limit + 48 * 1024) / (swappable + kernel), limit / kernel)
        self.assertGreater((limit + 64 * 1024) / (swappable + kernel), limit / kernel)
        self.assertEqual(f"{kernel - (65536 - 4096) * 8 / 2 ** 20:.2f}", value["kernel_mib_per_vm_at_4096"])
        # The correction note: 0.07 MiB too high, of which 0.04 is the input and 0.03 the cost of a slot.
        self.assertEqual(f"{float(value['kernel_mib_per_vm_at_4096']) - float(cells['noswap_nofile4k']['kernel_per_vm_mb']):.2f}",
                         value["kernel_mib_per_vm_at_4096_too_high_by"])
        self.assertEqual(f"{kernel - float(cells['noswap_a']['kernel_per_vm_mb']):.2f}", value["of_that_from_the_input"])
        self.assertEqual((cells["noswap_a"]["kernel_per_vm_mb"], value["of_that_from_the_slot_cost"]), ("3.229", "0.03"))
        # The model's file has the same values, but for the swap at the floor: 59.6 there, from inputs that are not rounded.
        model = {r["key"]: r["value"] for r in self.tables["kvm_model.csv"]}
        self.assertEqual((model["floor_live_vms_predicted_default_limit"], model["live_vms_predicted_8g"], model["live_vms_predicted_32g"],
                          model["kernel_mb_per_vm_default_limit_smoke_16vms"], model["swappable_mb_per_vm"]),
                         ("1566.0", "315.0", "898.0", value["kernel_mib_per_vm"], value["swappable_mib_per_vm"]))
        self.assertEqual((model["swap_gib_needed_to_reach_floor"], value["swap_gib_at_floor"]), ("59.6", "59.5"))
        # The README names the file and says that no command makes it.
        readme = (RESULTS / "aws-pilots" / "README.md").read_text(encoding="utf-8")
        self.assertIn("`kvm_prediction.csv`", readme)

    def test_the_prediction_beside_what_the_runs_measured(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        cells = {r["cell"]: r for r in self.tables["kvm_cells.csv"]}
        self.assertEqual((got["PredWritten"], got["PredCorrected"]), ("23:45 UTC on 18 December 2026", "03:18 UTC on 19 December 2026"))
        rows = ("FloorVms", "FloorSwapGib", "SwapFourEightVms", "SwapEightVms", "SwapThreeTwoVms", "KernelPerVmFourK", "InSampleFloorVms")
        self.assertEqual({n: got[f"Pred{n}Kind"] for n in rows},
                         {"FloorVms": "blind", "FloorSwapGib": "blind", "SwapFourEightVms": "blind", "SwapEightVms": "outcome known before",
                          "SwapThreeTwoVms": "outcome known before", "KernelPerVmFourK": "blind", "InSampleFloorVms": "in the sample"})
        self.assertEqual((got["PredSwapEightKnownVms"], got["PredSwapThreeTwoKnownVms"]), ("315", "897"))
        # One setup check gave the input, and two later ones agree with it.
        self.assertEqual((got["PredInputChecks"], got["PredLaterChecks"], got["PredInputCheckVms"]), ("1", "2", "16"))
        self.assertEqual((got["PredInputCheckKernelMib"], got["PredInputCheckKernelMibFromRow"], got["PredInputKernelPerVm"]),
                         ("52.3", "52.3", "3.269"))
        self.assertEqual((got["PredLaterCheckKernelPerVmMin"], got["PredLaterCheckKernelPerVmMax"]), ("3.269", "3.275"))
        self.assertEqual((got["PredInputSwappablePerVm"], got["PredInputLimitMib"]), ("38.93", "5,120"))
        want = {  # predicted, the measured range, runs, the differences, their percents
            "the floor": ("PredFloorVms", "1,566", ("FloorVmsMin", "FloorVmsMax", "FloorRuns"), ("1,568", "1,584", "7"),
                          ("2", "18", "0.1", "1.1")),
            "8 GiB": ("PredSwapEightVms", "315", ("SwapEightVmsMin", "SwapEightVmsMax", "SwapEightRuns"), ("304", "304", "1"),
                      ("-11", "-11", "-3.6", "-3.6")),
            "32 GiB": ("PredSwapThreeTwoVms", "898", ("SwapThreeTwoVmsMin", "SwapThreeTwoVmsMax", "SwapThreeTwoRuns"), ("896", "904", "3"),
                       ("-2", "6", "-0.2", "0.7")),
            "48 GiB": ("PredSwapFourEightVms", "1,286", ("SwapFourEightVmsMin", "SwapFourEightVmsMax", "SwapFourEightRuns"),
                       ("1,280", "1,280", "1"), ("-6", "-6", "-0.5", "-0.5")),
            "the swap at the floor": ("PredFloorSwapGib", "59.5", ("FloorSwapUsedGibMin", "FloorSwapUsedGibMax", "FloorRuns"),
                                      ("59.7", "60.0", "7"), ("0.2", "0.5", "0.3", "0.9")),
            "in the sample": ("PredInSampleFloorVms", "460", ("LimitOneMFloorVmsMin", "LimitOneMFloorVmsMax", "PredInSampleRuns"),
                              ("448", "456", "5"), ("-12", "-4", "-2.7", "-0.9")),
        }
        for row, (name, predicted, measured_names, measured, diffs) in want.items():
            self.assertEqual(got[name], predicted, row)
            self.assertEqual(tuple(got[n] for n in measured_names), measured, row)
            self.assertEqual(tuple(got[name + s] for s in ("DiffMin", "DiffMax", "DiffPctMin", "DiffPctMax")), diffs, row)
        # A difference is the measured value less the predicted value, and its percent is of the measured value.
        self.assertEqual((1568 - 1566, f"{100 * (1584 - 1566) / 1584:.1f}", f"{100 * (304 - 315) / 304:.1f}"), (2, "1.1", "-3.6"))
        # The rows of the in-sample floor are the five runs of the model's slope.
        self.assertEqual(sorted(cells[c]["live_vms_at_stop"] for c in pilots.MODEL_CELLS), ["448", "456", "456", "456", "456"])
        self.assertEqual(got["PredInSampleKernelPerVm"], "11.127")
        # The harness's last row, after the kills: at the predicted count in four of the five runs with a full swap, and one below in one.
        self.assertEqual(tuple(got[f"Swap{t}LiveAfterKills{s}"] for t in ("Eight", "ThreeTwo", "FourEight") for s in ("Min", "Max")),
                         ("315", "315", "897", "898", "1,286", "1,286"))
        # No swap: 121 predicted. The run is too short for the sampler, and the harness's rows bracket its stop.
        self.assertEqual((got["PredSwapZeroVms"], got["NoSwapSixtyFiveKStartedNoKill"], got["NoSwapSixtyFiveKStartedAtKill"],
                          got["NoSwapSixtyFiveKLiveAfterKills"]), ("121", "96", "128", "124"))
        # 4,096 open files: 2.80 predicted, 2.732 measured in one run.
        self.assertEqual((got["PredKernelPerVmFourK"], got["PredKernelPerVmFourKMeasured"], got["LimitFourKKernelPerVm"],
                          got["PredKernelPerVmFourKDiff"], got["PredKernelPerVmFourKDiffPct"], got["LimitFourKRuns"]),
                         ("2.80", "2.73", "2.732", "-0.07", "-2.5", "1"))
        # What the model leaves out at the floor: the limit less the kernel memory, over the seven runs.
        rest = sorted(5120 - float(r["kernel_mb"]) for r in cells.values()
                      if r["batch"].startswith("batch 2") and r["tuned"] == "0" and float(r["swap_gib"]) >= 64)
        self.assertEqual((len(rest), f"{rest[0]:.1f}", f"{rest[-1]:.1f}"), (7, "18.1", "67.9"))
        self.assertEqual((got["FloorRestMibMin"], got["FloorRestMibMax"], got["FloorRestPctMin"], got["FloorRestPctMax"]),
                         ("18.1", "67.9", "0.4", "1.3"))
        # No macro of the prediction prints a value for a limit of 2,048 open files.
        self.assertEqual([n for n in got if "TwoKOpen" in n or "LimitTwoK" in n or "Jailer" in n], [])

    def test_the_early_rows_of_each_run_at_the_floor(self) -> None:
        """Computed after the runs: the slope of kernel memory from 16 to 64 VMs, the floor it gives, and the run's stop."""
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        rows = self.tables["kvm_rows.csv"]

        def kernel(cell: str, n: int) -> float:
            (r,) = [r for r in rows if r["cell"] == cell and r["n_ok"] == str(n) and r["status"] == "ok"]
            return float(r["kernel_mb"])

        # The runs at the floor: the seven at 65,536 open files, and the five at 1,048,576 that the model's slope comes from.
        at_floor = {r["cell"]: r for r in self.tables["kvm_cells.csv"]
                    if r["swap_full_at_stop"] == "0" and r["status"].startswith("DONE:OOM") and r["swap_gib"] not in ("0", "")
                    and r["tuned"] == "0"}
        self.assertEqual(sorted(c for c, r in at_floor.items() if r["fd_limit"] == "65536"),
                         ["s064_a", "s064_b", "s064_c", "s096_a", "s096_b", "s096_c", "s128_a"])
        self.assertEqual(sorted(c for c, r in at_floor.items() if r["fd_limit"] == "1048576"), sorted(pilots.MODEL_CELLS))
        for limit, token, k, floor, share in (("65536", "SixtyFiveK", ("3.225", "3.227"), ("1,587", "1,588"), ("0.988", "0.998")),
                                              ("1048576", "OneM", ("11.190", "11.192"), ("457", "458"), ("0.979", "0.997"))):
            slope = {c: (kernel(c, 64) - kernel(c, 16)) / 48 for c, r in at_floor.items() if r["fd_limit"] == limit}
            slopes = sorted(slope.values())
            self.assertEqual((f"{slopes[0]:.3f}", f"{slopes[-1]:.3f}"), k, token)
            # A run's stop over its own floor: live VMs at the stop over (5,120 MiB over its slope).
            shares = sorted(float(at_floor[c]["live_vms_at_stop"]) / (5120 / s) for c, s in slope.items())
            self.assertEqual((f"{shares[0]:.3f}", f"{shares[-1]:.3f}"), share, token)
            self.assertEqual((got[f"Early{token}KernelPerVmMin"], got[f"Early{token}KernelPerVmMax"]), k, token)
            self.assertEqual((got[f"Early{token}FloorVmsMin"], got[f"Early{token}FloorVmsMax"]), floor, token)
            self.assertEqual((got[f"Early{token}StopShareMin"], got[f"Early{token}StopShareMax"]), share, token)
            self.assertEqual(got[f"Early{token}Runs"], str(len(slopes)))
        # Further on in the ramps the slope is a little lower.
        later = {"SixtyFiveK": (("64", "512", "3.222", "3.223"), ("512", "1,536", "3.221", "3.222")),
                 "OneM": (("64", "256", "11.121", "11.142"), ("256", "384", "11.097", "11.126"))}
        for token, stretches in later.items():
            for name, want in zip(("Mid", "Late"), stretches):
                self.assertEqual(tuple(got[f"Early{token}{name}{n}"] for n in ("FromVms", "ToVms", "KernelPerVmMin", "KernelPerVmMax")),
                                 want, token + name)
        self.assertEqual((got["EarlySixtyFiveKKernelStepMib"], f"{(kernel('s064_a', 1536) - kernel('s064_a', 512)) / 1024:.3f}"),
                         ("0.0021", "3.221"))
        # Every one of the 12 runs stopped below the floor from its own early rows: 0.2% to 2.1% below.
        self.assertEqual((got["EarlyRuns"], got["EarlyStopBelowFloorRuns"]), ("12", "12"))
        self.assertEqual((got["EarlyStopBelowFloorPctMin"], got["EarlyStopBelowFloorPctMax"]), ("0.2", "2.1"))
        # A run with a missing row stops the build: nothing is filled in.
        broken = {**self.tables, "kvm_rows.csv": [r for r in rows if not (r["cell"] == "s064_a" and r["n_ok"] == "64")]}
        with self.assertRaisesRegex(PilotError, "the run s064_a has 0 rows with 64 started VMs"):
            pilots.build_pilots(broken)

    def test_why_the_input_of_the_prediction_was_high(self) -> None:
        """The setup checks: a slope from 8 to 16 VMs against the ratio at 16, and the part that does not grow."""
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        rows = self.tables["kvm_rows.csv"]
        at = {(r["cell"], r["n_ok"]): float(r["kernel_mb"]) for r in rows if r["cell"] in pilots.CHECK_CELLS and r["status"] == "ok"}
        self.assertEqual({c: (at[(c, "8")], at[(c, "16")]) for c in pilots.CHECK_CELLS},
                         {"smoke": (26.5, 52.3), "smoke (m2)": (26.5, 52.3), "smoke (m3)": (26.5, 52.4)})
        # The slopes are 3.225 and 3.2375: one step of 0.1 / 8 MiB apart, so one value to that step and no spread.
        self.assertEqual((f"{(52.3 - 26.5) / 8:.4f}", f"{(52.4 - 26.5) / 8:.4f}"), ("3.2250", "3.2375"))
        self.assertEqual((got["CheckRuns"], got["CheckSlopeStepMib"], got["CheckSlopeStepsApart"], got["CheckFixedKernelStepMib"]),
                         ("3", "0.0125", "1", "0.15"))
        self.assertNotIn("CheckSlopeKernelPerVmMin", got)
        self.assertEqual((got["CheckRatioKernelPerVmMin"], got["CheckRatioKernelPerVmMax"]), ("3.269", "3.275"))
        self.assertEqual((got["CheckFixedKernelMibMin"], got["CheckFixedKernelMibMax"], got["CheckFixedKernelMibPredInput"]),
                         ("0.60", "0.70", "0.70"))
        self.assertEqual(f"{52.3 - 16 * (52.3 - 26.5) / 8:.2f}", "0.70")
        # The slope of the prediction's own check is the early slope of the runs at 65,536, and its floor is theirs.
        self.assertEqual((got["CheckSlopeKernelPerVmPredInput"], got["CheckSlopeFloorVmsPredInput"]), ("3.225", "1,588"))
        self.assertEqual(got["EarlySixtyFiveKKernelPerVmMin"], got["CheckSlopeKernelPerVmPredInput"])

    def test_the_two_values_for_the_jailers_limit_of_2048_open_files(self) -> None:
        """The model file's two rows repeat its formula for 4,096. The paper's macro starts from the measured column."""
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        model = {r["key"]: float(r["value"]) for r in self.tables["kvm_model.csv"] if r["key"] != "cells_used"
                 and r["key"] != "live_vms_measured_before_first_kill"}
        # The model file: 52.3 / 16 (3.269 rounded) less (65,536 - 2,048) slots of 8 bytes, and the limit over that.
        file_k = 52.3 / 16 - (65536 - 2048) * 8 / 2 ** 20
        self.assertEqual((f"{file_k:.3f}", f"{5120 / file_k:.0f}"), (f"{model['kernel_mb_per_vm_if_limit_2048']:.3f}", "1839"))
        self.assertEqual(f"{model['floor_live_vms_predicted_limit_2048']:.0f}", "1839")
        # The same formula at 4,096 is the record's 2.80, which the run at 4,096 measured as 2.73.
        self.assertEqual(f"{3.269 - (65536 - 4096) * 8 / 2 ** 20:.2f}", "2.80")
        # The paper's \pvjailer: the measured value at 4,096 less 2,048 slots of the table's bytes for each slot.
        macro_k = float(got["LimitFourKKernelPerVm"]) - (4096 - 2048) * float(got["SlotBytesTableLow"]) / 2 ** 20
        self.assertEqual((got["LimitFourKKernelPerVm"], got["SlotBytesTableLow"]), ("2.732", "8.36"))
        self.assertEqual((f"{macro_k:.3f}", f"{5120 / macro_k:.0f}"), ("2.716", "1885"))
        # The model file is 0.068 MiB higher: the same 0.07 by which its formula missed at 4,096.
        miss_at_4096 = float(got["PredKernelPerVmFourK"]) - float(got["LimitFourKKernelPerVm"])
        self.assertEqual((f"{file_k - macro_k:.3f}", f"{miss_at_4096:.3f}"), ("0.069", "0.068"))
        # At 2,048 slots the cost of a slot hardly matters: 8.00, 8.36 or 8.46 bytes move the value by less than 0.001 MiB.
        self.assertEqual([f"{2048 * b / 2 ** 20:.4f}" for b in (8.0, 8.36, 8.46)], ["0.0156", "0.0163", "0.0165"])

    def test_the_row_with_no_swap_and_what_was_known_before(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        value = {r["key"]: r["value"] for r in self.tables["kvm_prediction.csv"]}
        # The earlier runs' own results file has the stop with no swap: 128 started, 122 live after the kills.
        earlier = {e["mode"]: e for e in json.loads((RESULTS / "density_c_1024.summary.json").read_text(encoding="utf-8"))}
        stop = earlier["S0_noswap_golden"]
        self.assertEqual((stop["n_ok"], stop["live_vms"], stop["status"]), (128, 122, "DONE:OOM (6 kills) at N=129"))
        self.assertEqual((got["PredSwapZeroKnownStartedVms"], got["PredSwapZeroKnownLiveVms"], got["PredSwapZeroVmsKind"]),
                         ("128", "122", "outcome known before"))
        # The two other known counts of the record are the same file's stops with swap.
        self.assertEqual((str(earlier["S1_swap_8g_golden"]["live_vms"]), str(earlier["S2_swap_32g_golden"]["live_vms"])),
                         (value["known_live_vms_swap_8"], value["known_live_vms_swap_32"]))
        # The pilot's run has two samples of the one-second sampler, so the row's measured stop is the harness's bracket.
        self.assertEqual((got["PredSwapZeroVms"], got["NoSwapSixtyFiveKSamples"], got["NoSwapSixtyFiveKStartedNoKill"],
                          got["NoSwapSixtyFiveKStartedAtKill"], got["NoSwapSixtyFiveKLiveAfterKills"]), ("121", "2", "96", "128", "124"))
        self.assertTrue(int(got["NoSwapSixtyFiveKStartedNoKill"]) < int(got["PredSwapZeroVms"]) < int(got["NoSwapSixtyFiveKStartedAtKill"]))
        # The record's words keep "about" before the value for 4,096 open files, and the value stays.
        (line,) = [r for r in self.tables["kvm_prediction.csv"] if r["key"] == "kernel_mib_per_vm_at_4096"]
        self.assertTrue(line["what"].startswith("About 2.80 MiB"))
        self.assertEqual((line["value"], got["PredKernelPerVmFourK"]), ("2.80", "2.80"))

    def test_the_earlier_estimate_of_the_floor(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        record = {r["key"]: r for r in self.tables["kvm_prediction.csv"]}
        value = {k: r["value"] for k, r in record.items()}
        self.assertEqual(sorted(k for k, r in record.items() if r["part"] == "earlier_estimate"),
                         ["earlier_kernel_mib_per_vm", "earlier_live_vms_floor", "earlier_swap_gib_at_floor",
                          "earlier_swappable_mib_per_vm", "earlier_written", "earlier_written_utc"])
        # It was written before the first run of the pilot started, and before the prediction of the record.
        self.assertLess(value["earlier_written_utc"], min(r["start_utc"] for r in self.tables["kvm_cells.csv"]))
        self.assertLess(value["earlier_written_utc"], value["written_utc"])
        self.assertIn("our own working file", record["earlier_written"]["what"])
        self.assertEqual((got["PredEarlierWritten"], got["PredEarlierFloorVmsKind"]), ("22:19 UTC on 18 December 2026", "blind"))
        # Its two inputs are the earlier runs' own numbers: kernel memory for each live VM at the two stops with swap,
        # and what is left of RAM and swap for each live VM. The row of 96 VMs with no swap agrees.
        earlier = {e["mode"]: e for e in json.loads((RESULTS / "density_c_1024.summary.json").read_text(encoding="utf-8"))}
        with (RESULTS / "density_c_1024.csv").open(newline="", encoding="utf-8") as fh:
            (row96,) = [r for r in csv.DictReader(fh) if r["mode"] == "S0_noswap_golden" and r["n_ok"] == "96" and r["status"] == "ok"]
        points = [earlier["S1_swap_8g_golden"], earlier["S2_swap_32g_golden"], {k: float(v) for k, v in row96.items() if k.endswith("_mb")
                                                                              or k == "live_vms"}]
        kernel = [p["kernel_mb"] / p["live_vms"] for p in points]
        rest = [(p["ram_cur_mb"] + p["swap_peak_mb"]) / p["live_vms"] - k for p, k in zip(points, kernel)]
        self.assertEqual([f"{k:.2f}" for k in kernel], [value["earlier_kernel_mib_per_vm"]] * 3)
        self.assertEqual([f"{r:.2f}" for r in rest], ["39.06", "39.04", "38.95"])
        self.assertEqual(f"{sum(rest) / 3:.1f}", value["earlier_swappable_mib_per_vm"])
        self.assertEqual((got["PredEarlierKernelPerVm"], got["PredEarlierSwappablePerVm"]), ("3.20", "39.0"))
        # The floor is the limit over the kernel memory before its rounding: 1,598 at both stops. 3.20 itself gives 1,600.
        self.assertEqual([f"{5120 / k:.0f}" for k in kernel[:2]], [value["earlier_live_vms_floor"]] * 2)
        self.assertEqual(f"{5120 / 3.20:.0f}", "1600")
        self.assertEqual(f"{1598 * 39.0 / 1024:.1f}", value["earlier_swap_gib_at_floor"])
        self.assertEqual((got["PredEarlierFloorVms"], got["PredEarlierFloorSwapGib"]), ("1,598", "60.9"))
        # Against the seven runs at the floor: the estimate is above every stop, and above every swap in use.
        self.assertEqual(tuple(got["PredEarlierFloorVms" + s] for s in ("DiffMin", "DiffMax", "DiffPctMin", "DiffPctMax")),
                         ("-30", "-14", "-1.9", "-0.9"))
        self.assertEqual((1568 - 1598, 1584 - 1598, f"{100 * (1568 - 1598) / 1568:.1f}"), (-30, -14, "-1.9"))
        self.assertEqual(tuple(got["PredEarlierFloorSwapGib" + s] for s in ("DiffMin", "DiffMax", "DiffPctMin", "DiffPctMax")),
                         ("-1.2", "-0.9", "-2.0", "-1.5"))
        swap = sorted(float(r["swap_used_mb"]) / 1024 for r in self.tables["kvm_cells.csv"]
                      if r["batch"].startswith("batch 2") and r["tuned"] == "0" and float(r["swap_gib"]) >= 64)
        self.assertEqual((len(swap), f"{swap[0] - 60.9:.1f}", f"{swap[-1] - 60.9:.1f}"), (7, "-1.2", "-0.9"))
        # Both files of the pilots name the source of the estimate as the earlier runs.
        for file in ("kvm_prediction.csv", "README.md"):
            self.assertIn("an earlier estimate of the floor, from the earlier runs",
                          (RESULTS / "aws-pilots" / file).read_text(encoding="utf-8"), file)

    def test_the_end_check_of_each_freeze_run_is_a_sample(self) -> None:
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        cells = {r["cell"]: r for r in self.tables["kvm_cells.csv"]}
        for cell, token, target in pilots.COPACK_RUNS:
            self.assertEqual(cells[cell]["status"], "CAP_OK:100/100", cell)
            self.assertEqual(tuple(got[f"CopackRun{token}EndCheck{n}"] for n in ("Sandboxes", "Passed", "SharePct")),
                             ("100", "100", f"{100 * 100 / target:.1f}"), token)
        self.assertEqual((got["CopackRunTwoKSixtyFiveKEndCheckSharePct"], got["CopackRunOneKSixtyFiveKEndCheckSharePct"]), ("4.9", "9.8"))
        # A freeze run with another status stops the build: no count is filled in.
        failed = "DONE:Final VERIFY failed a0007: x"
        broken = {**self.tables, "kvm_cells.csv": [{**r, "status": failed} if r["cell"] == "copack2048_a" else r
                                                   for r in self.tables["kvm_cells.csv"]]}
        with self.assertRaisesRegex(PilotError, "the freeze run copack2048_a has no status of the form CAP_OK"):
            pilots.build_pilots(broken)

    def test_the_kernel_memory_that_gives_the_floor_at_1048576(self) -> None:
        """The rule's paragraph: 5,120 over the printed kernel memory must give the printed 460."""
        got = {k[len("NumPilot"):]: v for k, v in self.got.items()}
        self.assertEqual((got["PredInSampleKernelPerVm"], got["PredInSampleFloorVms"]), ("11.127", "460"))
        self.assertEqual(f"{5120 / float(got['PredInSampleKernelPerVm']):.0f}", got["PredInSampleFloorVms"])
        # The value with one decimal gives 461, so the paragraph prints the three decimals beside 460.
        self.assertEqual((got["LimitOneMKernelPerVmMean"], f"{5120 / 11.1:.0f}"), ("11.1", "461"))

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
