"""Tests for the earlier single runs of coding agents as OS processes: the module, the paper's text and its picture."""

from __future__ import annotations

import csv
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from analysis import earlier, earlier_q3

REPO = Path(earlier_q3.__file__).resolve().parent.parent
RESULTS = REPO / "results"
TEX = REPO / "paper" / "sections" / "earlier-q3.tex"
PICTURE = REPO / "paper" / "figures" / earlier_q3.PICTURE
SCRIPT = REPO / "scripts" / "run_v24_true_concurrent_gpu.sh"
RAMP, STACK_A, STACK_B = "real_agent_stress.csv", "real_agent_stress_4turn_v22.csv", "real_agent_stress_v24_true_concurrent.csv"

# The `% src:` lines of paper/sections/earlier-q3.tex, in the file's order. Line 1 is the line of the ramp's table
# as the appendix had it, and line 2 the line of its paragraph: both byte for byte, with the ids of analysis.earlier.
# "A32" and "A34" stand for the lines that the module itself gives for its two tables.
TEX_SRC = (
    f"% src: results/{RAMP} :: 3072; 4; 0; 608; 8; 1190; 16; 15; 2214; 24; 3; 21; 2258; 32; 19; 2610; 48; 2471; 64; 2495; 96; "
    "2517; 128; 2572; 192; 25",
    f"% src: results/{RAMP} :: 16; 24; 3; 128; 19; 192; 4",
    "A32",
    f"% src: results/{RAMP} :: 24",
    f"% src: results/{RAMP} :: 72.0; 4; 48; 98.2; 99.0; 192",
    "A34",
    f"% src: results/{STACK_A} :: 128; 316.1; 49.3; 70.4; 106.1; 1.38; 11.9",
    f"% src: results/{STACK_B} :: 128; 225.1; 69.2; 30.5; 11.9; 4.40; 117.1",
    "% src: code:scripts/run_v24_true_concurrent_gpu.sh :: 1024",
)
RAMP_HEADER = ["mode", "n_agents", "nominal_sb_gb", "gen_toks_per_s", "gpu_util_avg_pct", "gpu_power_avg_w", "oom_kills"]
FOUR_HEADER = ["mode", "n_agents", "turns_per_agent", "completed_turns", "sandbox_ram_cap_mb", "makespan_s", "ttft_p50_ms",
               "ttft_p95_ms", "wake_p50_ms", "wake_p95_ms", "gen_toks_per_s", "gpu_util_avg_pct", "sb_ram_peak_mb",
               "peak_live_sandboxes", "freezes", "restores", "avg_freeze_mb", "io_gate_yields", "oom_kills", "verified_agents",
               "errors", "nvme_read_gb", "nvme_write_gb"]


MINE = ("A32", "A34", "A35")  # the groups of ids of this part


def run(results: Path) -> earlier.Earlier:
    """The numbers of analysis.earlier with this part's, as one command gives them."""
    out = earlier.recompute(results)
    if "A32" not in out.rows:  # recompute() does not call this part's module yet
        earlier_q3.add(results, out)
    return out


def block_lines(out: earlier.Earlier, block: str) -> list[str]:
    return [f"% src: results/{file} :: " + "; ".join(values) for file, values in out.sources[block].items()]


def expected_src(out: earlier.Earlier) -> list[str]:
    lines: list[str] = []
    for item in TEX_SRC:
        lines += block_lines(out, item) if item in out.rows else [item]
    return lines


def put(folder: Path, name: str, header: list[str], rows: list[list[object]]) -> None:
    with (folder / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def four_row(mode: str, n: int, cap: int = 3072, makespan: float = 100.0) -> list[object]:
    return [mode, n, 4, 4 * n, cap, makespan, 1500.0, 12000.0, 900.0, 5000.0, 50.0, 98.0, 2500.0, 18, 40, 30, 100.0, 0, 0, n, 0,
            3.0, 7.0]


def copy_results(folder: Path) -> Path:
    """The old files at the top of results/ and its folder archive/, in a folder that a test may change."""
    target = folder / "results"
    target.mkdir()
    for path in RESULTS.iterdir():
        if path.is_file():
            shutil.copy(path, target / path.name)
    shutil.copytree(RESULTS / "archive", target / "archive")
    return target


class TestTheOldFilesOfTheRepository(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out = run(RESULTS)
        cls.mine = [n for n in cls.out.numbers if n["id"].split(".")[0] in MINE]
        cls.others = [n for n in cls.out.numbers if n["id"].split(".")[0] not in MINE]
        cls.by_id = {n["id"]: n for n in cls.mine}
        cls.tex = TEX.read_text(encoding="utf-8")

    def test_the_src_lines_of_the_text_are_the_modules(self) -> None:
        lines = [line for line in self.tex.splitlines() if line.startswith("% src:")]
        self.assertEqual(lines, expected_src(self.out))
        for line in lines:  # every value that names a results file is a value that the analysis prints from that file
            where, values = line[len("% src: "):].split(" :: ")
            if where.startswith("results/"):
                lacks = [v for v in values.split("; ") if v not in self.out.printed(where[len("results/"):])]
                self.assertEqual(lacks, [], line)

    def test_the_rows_of_the_two_tables_are_in_the_text(self) -> None:
        for block, count in (("A32", 10), ("A34", 14)):
            self.assertEqual(len(self.out.rows[block]), count)
            for row in self.out.rows[block]:
                self.assertIn(row + "\n", self.tex, block)
        # The ramp's own table stands in the text as analysis.earlier gives its rows.
        for row in self.out.rows["A3"]:
            self.assertIn(row + "\n", self.tex)

    def test_ids_and_values_with_their_fields(self) -> None:
        def printed(ident: str) -> str:
            return self.by_id[ident]["printed"]

        self.assertEqual(len(self.by_id), len(self.mine))  # no id twice
        self.assertEqual({n["id"].split(".")[0] for n in self.mine}, set(MINE))
        self.assertIn("A3.coloc_v22.192.oom", {n["id"] for n in self.others})  # the ramp's own table keeps its ids
        self.assertEqual((sum(1 for n in self.mine if n["printed"] != earlier.NOT_PRINTED), len(self.mine)), (142, 158))
        # The ramp: a value is the file's own field, and the nominal memory is 140 MiB for each agent in every row.
        self.assertEqual((printed("A32.coloc_v22.128.gpu_pct"), self.by_id["A32.coloc_v22.128.gpu_pct"]["where"]),
                         ("98.5", "line 14 (coloc_v22, n_agents 128) gpu_util_avg_pct"))
        self.assertEqual((printed("A32.unscheduled.24.tok_s"), printed("A32.coloc_v22.128.gpu_w"), printed("A32.128.nominal_gib")),
                         ("43.1", "71.3", "17.50"))
        self.assertEqual(self.by_id["A32.nominal_per_agent_mib"]["raw"],
                         "26.25 * 1024 / 192 = 140.0000; every row agrees within 0.005 GiB")
        self.assertEqual((printed("A32.coloc_v22.gpu_pct_min"), printed("A32.coloc_v22.gpu_pct_max")), ("98.2", "99.0"))
        self.assertEqual(self.by_id["A32.coloc_v22.gpu_pct_min"]["raw"], "98.2 at line 12 (n_agents 64), over 5 rows")
        self.assertNotIn("A32.unscheduled.32.tok_s", self.by_id)  # the mode with no scheduling has no run of 32 agents
        # Four turns: 4,399.6 ms to the first token is 4.40 s. Each stack's kernel memory is its own file's column.
        self.assertEqual((printed("A34.coloc_v24.128.ttft_p50_s"), self.by_id["A34.coloc_v24.128.ttft_p50_s"]["raw"]), ("4.40", "4399.6"))
        self.assertEqual((printed("A34.coloc_v22.128.makespan_s"), printed("A34.coloc_v24.128.makespan_s")), ("316.1", "225.1"))
        self.assertEqual(self.by_id["A34.coloc_v22.128.kernel_mib"]["where"], "line 5 (coloc_v22, n_agents 128) sb_kernel_mb")
        self.assertEqual(self.by_id["A34.coloc_v24.128.kernel_mib"]["where"], "line 3 (coloc_v24, n_agents 128) sb_kernel_peak_mb")
        self.assertNotIn("A34.coloc_v22.128.kv_hit_pct", self.by_id)  # only the later file has a hit rate
        self.assertEqual(printed("A34.coloc_v24.64.kv_hit_pct"), "68.4")
        # What the text says of the files, as the module records it.
        self.assertEqual(self.by_id["A34.coloc_v22.columns_alone"]["raw"], "sb_kernel_mb")
        self.assertEqual(self.by_id["A34.coloc_v24.columns_alone"]["raw"],
                         "kv_gc_files_deleted, nvme_used_pct, sb_kernel_peak_mb, vllm_gpu_kv_hit_pct, vllm_offload_kv_hit_pct, "
                         "vllm_total_kv_hit_pct")
        self.assertEqual(self.by_id["A35.coloc_v22.also_in_archive"]["raw"], "4 of 4 rows are equal, column for column")
        self.assertEqual(len([i for i in self.by_id if i.startswith("A35.stats_")]), 3)

    def test_no_number_is_a_difference_or_a_ratio_of_two_modes(self) -> None:
        # A printed number is one field of one row, or that field over 1000: no formula names two rows.
        for n in self.mine:
            if n["printed"] != earlier.NOT_PRINTED:
                self.assertRegex(n["where"], r"^(line \d+ \([a-z0-9_]+, n_agents \d+\) [a-z0-9_]+( / 1000)?|[a-z_]+, every row"
                                             r"|rows of coloc_v22 with n_agents >= 48: the (min|max) of gpu_util_avg_pct)$", n["id"])

    def test_the_sizes_that_the_text_gives_in_words(self) -> None:
        # Stack A has four sizes. The script of stack B asks for eight, up to 1,024 agents, and its file has the first two.
        asked = re.search(r'--n-list "([\d,]+)"', SCRIPT.read_text(encoding="utf-8")).group(1).split(",")
        self.assertEqual((len(asked), asked[-1]), (8, "1024"))
        sizes = {mode: [i.split(".")[2] for i in self.by_id if re.fullmatch(rf"A34\.{mode}\.\d+\.n", i)]
                 for mode in ("coloc_v22", "coloc_v24")}
        self.assertEqual(sizes, {"coloc_v22": ["16", "32", "64", "128"], "coloc_v24": asked[:2]})

    def test_the_picture_is_the_modules_text(self) -> None:
        text = PICTURE.read_text(encoding="utf-8")
        self.assertEqual(text, earlier_q3.ramp_picture(RESULTS))
        self.assertNotRegex(earlier_q3.PICTURE, r"\d")  # the source check would count a digit of the name as a number
        code = "\n".join(line for line in text.splitlines() if not line.startswith("%"))
        self.assertNotIn("\\input", code)  # the picture reads no other file
        # The text reads it on one line with \centering, so the source check does not take its coordinates for numbers.
        self.assertEqual([line.strip() for line in self.tex.splitlines() if "\\input" in line],
                         ["\\centering\\input{figures/" + earlier_q3.PICTURE + "}%"])  # the % takes the line's end away
        # Every mark is a printed value of the second ramp table, at the base-2 logarithm of its count of agents.
        marks = re.findall(r"\\node\[m(none|freeze)\] at \((\d\.\d{4}),(\d+\.\d)\) \{\};", text)
        self.assertEqual(len(marks), 2 * (4 + 10))
        fields = {"none": "unscheduled", "freeze": "coloc_v22"}
        values = {(n["id"].split(".")[1], n["id"].split(".")[2]): set() for n in self.mine if n["id"].count(".") == 3}
        for n in self.mine:
            if n["id"].startswith("A32.") and n["id"].split(".")[-1] in ("tok_s", "gpu_pct"):
                values[(n["id"].split(".")[1], n["id"].split(".")[2])].add(n["printed"])
        for style, x, y in marks:
            self.assertIn(y, values[(fields[style], str(round(2 ** float(x))))], (style, x, y))
        self.assertEqual(text.count("\\node[mkill] at (4.5850,"), 2)  # 24 agents with no scheduling, in both panels
        self.assertEqual(text.count("\\node[mkill] at (7.5850,"), 2)  # 192 agents with idle agents frozen

    def test_the_text_keeps_to_its_own_labels_and_cites_nothing(self) -> None:
        labels = re.findall(r"\\label\{([^{}]+)\}", self.tex)
        self.assertEqual(labels, ["app:earlier-q3", "tab:earlier-q3-ramp", "tab:earlier-q3-load", "fig:earlier-q3-ramp",
                                  "tab:earlier-q3-fourturn"])
        self.assertNotIn("\\cite", self.tex)
        self.assertEqual(self.tex.count("Earlier single runs:"), len(labels) - 1)  # every caption opens with it
        self.assertEqual(self.tex.count("Host, from our run notes: one L4 GPU. Code: before the first public commit."), len(labels) - 1)
        self.assertEqual(self.tex.count("Do not read from this table"), 3)

    def test_a_changed_value_of_a_results_file_fails(self) -> None:
        lines = [line for line in self.tex.splitlines() if line.startswith("% src:")]
        for file, old, new in ((STACK_B, ",225.11,", ",226.11,"), (RAMP, ",41.2,98.5,", ",41.3,98.5,")):
            with tempfile.TemporaryDirectory() as tmp:
                results = copy_results(Path(tmp))
                text = (results / file).read_text(encoding="utf-8")
                self.assertEqual(text.count(old), 1, file)
                (results / file).write_text(text.replace(old, new), encoding="utf-8")
                self.assertNotEqual(expected_src(run(results)), lines, file)
                if file == RAMP:
                    self.assertNotEqual(earlier_q3.ramp_picture(results), PICTURE.read_text(encoding="utf-8"))


class TestOnFilesWrittenByHand(unittest.TestCase):
    def test_the_second_ramp_table_and_a_file_that_it_refuses(self) -> None:
        rows = [["unscheduled", 4, 0.55, 17.5, 72.6, 60.6, 0], ["coloc_v22", 4, 0.55, 17.6, 72.0, 60.9, 0],
                ["coloc_v22", 48, 6.56, 43.6, 98.3, 71.0, 0], ["coloc_v22", 64, 8.75, 45.0, 98.2, 71.2, 2]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            put(folder, RAMP, RAMP_HEADER, rows)
            out = earlier.Earlier()
            earlier_q3.ramp_load(folder, out)
            # A count of agents that the mode with no scheduling did not run has no value in its three columns.
            self.assertEqual(out.rows["A32"], ["4 & 0.55 & 17.5 & 72.6 & 60.6 & 17.6 & 72.0 & 60.9 \\\\",
                                               "48 & 6.56 & --- & --- & --- & 43.6 & 98.3 & 71.0 \\\\",
                                               "64 & 8.75 & --- & --- & --- & 45.0 & 98.2 & 71.2 \\\\"])
            picture = earlier_q3.ramp_picture(folder)
            self.assertIn("\\node[mfreeze] at (6.0000,45.0) {};\n\\node[mkill] at (6.0000,45.0) {};\n", picture)
            self.assertEqual(picture.count("\\node[mkill] at (6.0000,"), 2)
            for bad, why in (([["coloc_v23", 8, 1.09, 27.0, 84.2, 65.5, 0]], "line 6: the mode coloc_v23 is not one of"),
                             ([["coloc_v22", 64, 8.75, 44.0, 98.0, 71.0, 0]], "lines 5 and 6 are both coloc_v22 with 64 agents"),
                             ([["unscheduled", 48, 6.60, 43.0, 98.0, 71.0, 0]], "the rows with 48 agents do not have one nominal_sb_gb"),
                             ([["coloc_v22", 96, 9.99, 44.7, 99.0, 71.4, 0]], "nominal_sb_gb is 0.55, which is not 4 agents times")):
                put(folder, RAMP, RAMP_HEADER, rows + bad)
                with self.assertRaises(earlier.EarlierError) as e:
                    earlier_q3.ramp_load(folder, earlier.Earlier())
                self.assertIn(why, str(e.exception))
            put(folder, RAMP, RAMP_HEADER, rows[:2])  # no run of the freeze mode with 48 agents or more
            with self.assertRaises(earlier.EarlierError) as e:
                earlier_q3.ramp_load(folder, earlier.Earlier())
            self.assertIn("has no row of coloc_v22 with 48 agents or more", str(e.exception))

    def test_the_table_for_four_turns_and_files_that_it_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            put(folder, STACK_A, FOUR_HEADER + ["sb_kernel_mb"], [four_row("coloc_v22", 32) + [8.3], four_row("coloc_v22", 16) + [5.8]])
            put(folder, STACK_B, FOUR_HEADER + ["sb_kernel_peak_mb", "vllm_total_kv_hit_pct"],
                [four_row("coloc_v24", 32, makespan=80.04) + [7.0, 68.4]])
            out = earlier.Earlier()
            earlier_q3.four_turn(folder, out)
            self.assertEqual(out.rows["A34"][:4], [" & \\multicolumn{2}{c}{Stack A} & \\multicolumn{1}{c}{Stack B} \\\\",
                                                   "Agents & 16 & 32 & 32 \\\\", "Turns done & 64 & 128 & 128 \\\\",
                                                   "Makespan (s) & 100.0 & 100.0 & 80.0 \\\\"])
            self.assertIn("TTFT p50 (s) & 1.50 & 1.50 & 1.50 \\\\", out.rows["A34"])
            self.assertIn("KV hit rate (\\%) & --- & --- & 68.4 \\\\", out.rows["A34"])
            self.assertIn("Kernel memory (MiB) & 5.8 & 8.3 & 7.0 \\\\", out.rows["A34"])
            for name, header, rows, why in (
                    (STACK_B, FOUR_HEADER + ["sb_kernel_peak_mb", "vllm_total_kv_hit_pct"],
                     [four_row("coloc_v22", 32) + [7.0, 68.4]], "line 2: the mode is coloc_v22, and the file is the one of coloc_v24"),
                    (STACK_B, FOUR_HEADER + ["sb_kernel_peak_mb", "vllm_total_kv_hit_pct"],
                     [four_row("coloc_v24", 32, cap=4096) + [7.0, 68.4]], "sandbox_ram_cap_mb is 4096, and the file of the other stack has 3072"),
                    (STACK_A, FOUR_HEADER + ["sb_kernel_mb"],
                     [four_row("coloc_v22", 16) + [5.8], four_row("coloc_v22", 16) + [5.9]], "lines 2 and 3 are both coloc_v22 with 16 agents"),
                    (STACK_A, FOUR_HEADER, [four_row("coloc_v22", 16)], "sb_kernel_mb")):
                put(folder, STACK_A, FOUR_HEADER + ["sb_kernel_mb"], [four_row("coloc_v22", 16) + [5.8]])
                put(folder, STACK_B, FOUR_HEADER + ["sb_kernel_peak_mb", "vllm_total_kv_hit_pct"], [four_row("coloc_v24", 32) + [7.0, 68.4]])
                put(folder, name, header, rows)
                with self.assertRaises((earlier.EarlierError, KeyError)) as e:
                    earlier_q3.four_turn(folder, earlier.Earlier())
                self.assertIn(why, str(e.exception))
            # A file of the part that is not there stops the part, with the file's name.
            (folder / STACK_B).unlink()
            with self.assertRaises(earlier.EarlierError) as e:
                earlier_q3.add(folder, earlier.Earlier())
            self.assertIn(f"results/{RAMP} is not there", str(e.exception))


if __name__ == "__main__":
    unittest.main()
