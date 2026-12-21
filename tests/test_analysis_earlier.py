"""Tests for the recompute of the earlier single runs from the repository's old result files."""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import earlier

RESULTS = Path(earlier.__file__).resolve().parent.parent / "results"

SECTIONS = Path(earlier.__file__).resolve().parent.parent / "paper" / "sections"
FIGURES = SECTIONS.parent / "figures"

# The `% src:` lines of the three tables of this module, as the paper's appendix of earlier runs holds them: the
# subsection's file, the results file, and the values that the text prints from it (a table's line first, then the
# line of the paragraph under it). The other lines of a subsection are in the test of its own module.
APPENDIX_SRC = (
    ("earlier-q1.tex", "density_c_1024.summary.json", "5120; 128; 122; 0.0; 391; 3.20; 6; 320; 315; 8.0; 8; 1009; 5; 904; 897; "
                                                      "32.0; 32; 2873; 7; 1024; 76; 256; 3.37; 0"),
    ("earlier-q1.tex", "density_py.summary.json", "312; 305; 8.0; 8; 527; 1.73; 7; 512; 84; 0.0; 155; 1.85; 0"),
    ("earlier-q1.tex", "density_c_1024.summary.json", "8.0; 32.0; 42.3; 42.2; 3.20; 1024; 105; 948; 40.6; 100"),
    ("earlier-q1.tex", "density_py.summary.json", "8.0; 43.2; 1.73; 512; 84; 428; 24.7; 64"),
    ("earlier-q2.tex", "vllm_stage0b_14b.csv", "2.0; 8192; 4.89; 2.18; 2.25; 1344; 16384; 10.58; 13.46; 0.79; 4032; 24576; 17.38; "
                                               "19.96; 0.87; 6.0; 5.18; 2.17; 2.39; 10.63; 4.09; 2.60; 2592; 17.15; 6.01; 2.85; 3840"),
    ("earlier-q2.tex", "vllm_stage0b_14b.csv", "2.0; 0.79; 0.87; 6.0; 2.60; 2.85; 4032"),
    ("earlier-q3.tex", "real_agent_stress.csv", "3072; 4; 0; 608; 8; 1190; 16; 15; 2214; 24; 3; 21; 2258; 32; 19; 2610; 48; 2471; "
                                                "64; 2495; 96; 2517; 128; 2572; 192; 25"),
    ("earlier-q3.tex", "real_agent_stress.csv", "16; 24; 3; 128; 19; 192; 4"),
)
RELOAD_HEADER = ["model", "cpu_buf", "ctx_tokens", "cold_ms", "gpu_hit_ms", "reload_ms", "speedup_vs_cold", "nvme_read_mb"]
RAMP_HEADER = ["mode", "n_agents", "turns_per_agent", "sandbox_ram_cap_mb", "sb_ram_peak_mb", "peak_live_sandboxes", "freezes",
               "restores", "oom_kills", "verified_agents", "errors"]


def put(folder: Path, name: str, header: list[str], rows: list[list[object]]) -> None:
    with (folder / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


class TestTheOldFilesOfTheRepository(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out = earlier.recompute(RESULTS)
        cls.by_id = {n["id"]: n for n in cls.out.numbers}

    def test_every_value_of_the_appendix_is_a_value_of_the_command(self) -> None:
        for section, file, values in APPENDIX_SRC:
            lacks = [v for v in values.split("; ") if v not in self.out.printed(file)]
            self.assertEqual(lacks, [], file)
            # The line stands in the subsection's file as it is typed here.
            self.assertIn(f"% src: results/{file} :: {values}", (SECTIONS / section).read_text(encoding="utf-8").splitlines())

    def test_values_with_their_arithmetic(self) -> None:
        def printed(ident: str) -> str:
            return self.by_id[ident]["printed"]

        # The freeze mode of C: 256.4 MiB of kernel memory with 76 live VMs is 3.37 MiB for each.
        self.assertEqual((printed("A1.C.V2_uffd_noswap.n_ok"), printed("A1.C.V2_uffd_noswap.live"),
                          printed("A1.C.V2_uffd_noswap.kernel_per_live")), ("1,024", "76", "3.37"))
        self.assertEqual(self.by_id["A1.C.V2_uffd_noswap.kernel_per_live"]["raw"], "256.4 / 76 = 3.3737")
        self.assertEqual((printed("A1.C.V2_uffd_noswap.sample_ok"), printed("A1.C.V2_uffd_noswap.sample_n")), ("100", "100"))
        # The swap device's size is the mode's own word, and the swap peak in GiB is the same number.
        self.assertEqual((printed("A1.C.S2_swap_32g_golden.swap_size_gib"), printed("A1.C.S2_swap_32g_golden.swap_gib")),
                         ("32", "32.0"))
        self.assertEqual(printed("A1.cap_mib"), "5,120")
        # The reload sweep: 4,887.3 ms over 2,176.9 ms is 2.25, the file's own ratio.
        self.assertEqual((printed("A2.2.0G.8192.cold_s"), printed("A2.2.0G.8192.reload_s"), printed("A2.2.0G.8192.ratio")),
                         ("4.89", "2.18", "2.25"))
        # The ramp: with 24 agents the unscheduled mode had 3 kills and 21 agents that passed the check.
        self.assertEqual((printed("A3.unscheduled.24.oom"), printed("A3.unscheduled.24.verified")), ("3", "21"))
        # The three tables of this module give 155 printed numbers, and the modules of the four subsections the others.
        own = [n for n in self.out.numbers if n["id"].split(".")[0] in ("A1", "A2", "A3")]
        self.assertEqual(sum(1 for n in own if n["printed"] != earlier.NOT_PRINTED), 155)
        self.assertEqual(sum(1 for n in self.out.numbers if n["printed"] != earlier.NOT_PRINTED), 702)
        self.assertEqual(len({n["id"] for n in self.out.numbers}), len(self.out.numbers))  # no id stands twice

    def test_the_files_of_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as said:
            self.assertEqual(earlier.main(["--results", str(RESULTS), "--out", tmp]), 0)
            tex = (Path(tmp) / "earlier_rows.tex").read_text(encoding="utf-8")
            with (Path(tmp) / "numbers_earlier.csv").open(newline="", encoding="utf-8") as fh:
                lines = list(csv.DictReader(fh))
            drawn = {p.name: p.read_text(encoding="utf-8") for p in Path(tmp).glob("*.tikz")}
        self.assertIn("702 printed numbers and 189 for context", said.getvalue())
        self.assertEqual(len(lines), 891)
        # The four pictures that the paper tracks are the command's own text.
        self.assertEqual(drawn, {p.name: p.read_text(encoding="utf-8") for p in FIGURES.glob("earlier-*.tikz")})
        self.assertEqual(len(drawn), 4)
        self.assertIn("C, freeze and exit & 1,024 & 76 & 0.0 & 256 & 3.37 & 0 \\\\", tex)
        self.assertIn("2.0 & 16,384 & 10.58 & 13.46 & 0.79 & 4,032 \\\\", tex)
        self.assertIn("24 & 21 & 3 & 24 & 0 & 16 & 2,258 \\\\", tex)
        self.assertEqual(tex, earlier.render_tex(earlier.recompute(RESULTS)))  # the same files, the same text
        self.assertEqual(len([line for line in tex.splitlines() if line.startswith("% src: results/")]), 40)
        # A row of each of the four subsections' modules, with the rows of this module's three tables above.
        for row in ("Py, clustered reads, B & 512 & 70 & 0.0 & 131 & 1.87 & 0 \\\\", "Agents done & 28 & 48 & 48 & 96 & 96 \\\\"):
            self.assertIn(row, tex)
        for block in ("A11", "A21.14B", "A22", "A32", "A34", "A41", "A43"):
            self.assertIn(f"%% ---- {block} rows ----", tex)


class TestOnFilesWrittenByHand(unittest.TestCase):
    def test_the_reload_table_and_a_ratio_that_is_not_the_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            put(folder, "vllm_stage0b_14b.csv", RELOAD_HEADER, [["m", "2.0G_cliff", 8192, 5000.0, 100.0, 2000.0, 2.5, 1344.0],
                                                             ["m", "6.0G_fixed", 16384, 9000.0, 100.0, 12000.0, 0.75, 4032.0]])
            out = earlier.Earlier()
            earlier.reload_sweep(folder, out)
            self.assertEqual(out.rows["A2"], ["2.0 & 8,192 & 5.00 & 2.00 & 2.50 & 1,344 \\\\",
                                              "6.0 & 16,384 & 9.00 & 12.00 & 0.75 & 4,032 \\\\"])
            self.assertEqual(out.printed("vllm_stage0b_14b.csv"), {"2.0", "8192", "5.00", "2.00", "2.50", "1344", "6.0", "16384",
                                                                   "9.00", "12.00", "0.75", "4032"})
            put(folder, "vllm_stage0b_14b.csv", RELOAD_HEADER, [["m", "2.0G_cliff", 8192, 5000.0, 100.0, 2000.0, 3.1, 1344.0]])
            with self.assertRaises(earlier.EarlierError) as e:
                earlier.reload_sweep(folder, earlier.Earlier())
            self.assertIn("line 2 (2.0G_cliff, ctx_tokens 8192): cold_ms over reload_ms is 2.50, and the file's own "
                          "speedup_vs_cold is 3.1", str(e.exception))

    def test_the_ramp_table_and_two_rows_for_one_cell(self) -> None:
        rows = [["unscheduled", 4, 2, 3072, 600.4, 4, 0, 0, 0, 4, 0], ["coloc_v22", 4, 2, 3072, 607.6, 4, 0, 0, 0, 4, 0],
                ["coloc_v22", 32, 2, 3072, 2610.2, 19, 40, 30, 0, 32, 0]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            put(folder, "real_agent_stress.csv", RAMP_HEADER, rows)
            out = earlier.Earlier()
            earlier.ramp(folder, out)
            # A count of agents that the unscheduled mode did not run has no value in its two columns.
            self.assertEqual(out.rows["A3"], ["4 & 4 & 0 & 4 & 0 & 4 & 608 \\\\", "32 & --- & --- & 32 & 0 & 19 & 2,610 \\\\"])
            put(folder, "real_agent_stress.csv", RAMP_HEADER, rows + [["coloc_v22", 32, 2, 3072, 2500.0, 18, 40, 30, 0, 32, 0]])
            with self.assertRaises(earlier.EarlierError) as e:
                earlier.ramp(folder, earlier.Earlier())
            self.assertIn("lines 4 and 5 are both coloc_v22 with 32 agents", str(e.exception))
            # No old file at all: the command stops with code 2 and writes nothing.
            with redirect_stderr(io.StringIO()) as err:
                code = earlier.main(["--results", str(folder / "none"), "--out", str(folder / "out")])
            self.assertEqual((code, (folder / "out").exists()), (2, False))
            self.assertIn("STOPPED: results/density_c_1024.summary.json is not there", err.getvalue())


if __name__ == "__main__":
    unittest.main()
