"""Tests for the first part of the earlier single runs: idle microVMs on nested KVM, from the old result files."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import earlier, earlier_q1

RESULTS = Path(earlier.__file__).resolve().parent.parent / "results"
PAPER = RESULTS.parent / "paper"
SECTION = PAPER / "sections" / "earlier-q1.tex"
GRAPH = PAPER / "figures" / "earlier-kernel.tikz"  # no digit in the name: the source check reads the \input line of the figure


def recompute(results: Path) -> earlier.Earlier:
    """The first table of analysis.earlier, then this part."""
    out = earlier.Earlier()
    earlier.density(results, out)
    earlier_q1.q1(results, out)
    return out


def of_the_analysis(out: earlier.Earlier) -> tuple[list[str], list[str]]:
    """What the analysis gives the text: its `% src:` lines in their order, and the rows of its three tables."""
    return earlier_q1.section_src(out), [row for block in earlier_q1.TABLES for row in out.rows[block]]


def of_the_section() -> tuple[list[str], list[str]]:
    """The `% src:` lines of the tracked text, and the lines of its tables between the first rule and the last."""
    src, rows, inside = [], [], False
    for line in SECTION.read_text(encoding="utf-8").splitlines():
        if line.startswith("% src:"):
            src.append(line)
        elif line == "\\bottomrule":
            inside = False
        elif inside:
            rows.append(line)
        elif line == "\\midrule":
            inside = True
    return src, rows


def copy_of_the_old_files(folder: Path) -> Path:
    for path in RESULTS.iterdir():
        if path.is_file():
            shutil.copy(path, folder / path.name)
    return folder


def change(folder: Path, name: str, old: str, new: str) -> None:
    text = (folder / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, (name, old, text.count(old))
    (folder / name).write_text(text.replace(old, new), encoding="utf-8")


class TestTheTextAndThePicture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out = recompute(RESULTS)
        cls.by_id = {n["id"]: n for n in cls.out.numbers}

    def test_the_src_lines_and_the_rows_of_the_text_byte_for_byte(self) -> None:
        src, rows = of_the_section()
        self.assertEqual((src, rows), of_the_analysis(self.out))
        self.assertEqual((len(src), len(rows)), (24, 13 + 15 + 3))
        # Every value of such a line is a printed number of numbers_earlier.csv, with the line's file.
        for line in src:
            file, values = line.removeprefix("% src: ").split(" :: ")
            printed = {n["printed"].replace(",", "") for n in self.out.numbers if n["file"] == file}
            self.assertEqual([v for v in values.split("; ") if v not in printed], [], line)

    def test_the_kept_lines_are_the_lines_of_the_first_table(self) -> None:
        # The lines that the appendix had for the six rows and their paragraph stand first in their blocks, unchanged.
        src, _ = of_the_section()
        self.assertEqual(tuple(src[0:2]), earlier_q1.KEPT_SRC["A1"])
        self.assertEqual(tuple(src[6:8]), earlier_q1.KEPT_SRC["A1.text"])
        # The six rows of analysis.earlier stand in the table as that module gives them.
        for row in self.out.rows["A1"]:
            self.assertIn(row, self.out.rows["A11"])
        # No id of this part is one of the first table's, and every id names one number.
        ids = [n["id"] for n in self.out.numbers]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual({i.split(".")[0] for i in ids}, {"A1", "A11", "A12", "A13", "A14", "A17"})

    def test_values_with_their_arithmetic(self) -> None:
        def printed(ident: str) -> str:
            return self.by_id[ident]["printed"]

        # Run B of the C guest with clustered reads is the one entry of its own file.
        self.assertEqual(self.by_id["A11.C.B.n_ok"]["file"], "results/density_c_1024_v22_smart.summary.json")
        self.assertEqual((printed("A11.C.B.n_ok"), printed("A11.C.B.live"), printed("A11.C.B.kernel_per_live")), ("1,024", "79", "3.37"))
        self.assertEqual(self.by_id["A11.C.B.kernel_per_live"]["raw"], "265.9 / 79 = 3.3658")
        # Run A is the entry of the same mode in the file of the other modes: it stopped at 32 VMs.
        run_a = f"A11.C.{earlier_q1.SMART}"
        self.assertEqual((printed(f"{run_a}.n_ok"), self.by_id[f"{run_a}.n_ok"]["file"]), ("32", "results/density_c_1024.summary.json"))
        self.assertIn("Connection refused", self.by_id[f"{run_a}.status"]["raw"])
        # A time is the file's milliseconds over 1,000: 8,191.4 ms is 8.1914 s.
        self.assertEqual((printed("A12.C.B.wake_p95_s"), self.by_id["A12.C.B.wake_p95_s"]["where"], self.by_id["A12.C.B.wake_p95_s"]["raw"]),
                         ("8.1914", "[V2_smart_uffd_noswap] wake_p95_ms / 1000", "8191.4"))
        self.assertEqual(printed("A12.C.B.elapsed_s"), "1,149.09")
        # A row says how its run ended, in the words of its status.
        self.assertIn("& 14.17 & \\texttt{TURN1 failed} \\\\", "\n".join(self.out.rows["A12"]))
        self.assertIn("& 5.84 & \\texttt{ALLOC failed} \\\\", "\n".join(self.out.rows["A12"]))
        self.assertEqual(self.out.rows["A12"].count("\\midrule"), 2)
        # Kernel memory for each live VM over all rows: 25.7 MiB with 8 live VMs is the largest of the C baseline rows.
        self.assertEqual((printed("A13.C.baseline.per_live_min"), printed("A13.C.baseline.per_live_max")), ("3.20", "3.21"))
        self.assertEqual((printed("A13.C.freeze.live_max"), printed("A13.Py.freeze.live_max")), ("100", "84"))
        # The cycles and the traces.
        self.assertEqual(self.out.rows["A17"][1], "Pager & 25 & 0.11224 & 0.13247 & 1.10919 & 516.87 \\\\")
        self.assertEqual((printed("A17.backends"), printed("A17.rng_backends")), ("3", "2"))
        self.assertEqual((printed("A14.t3.swap.sb_read_mib"), self.by_id["A14.t3.swap.sb_read_mib"]["raw"]), ("210,318", "210317.8"))
        mine = [n for n in self.out.numbers if not n["id"].startswith("A1.")]
        self.assertEqual(sum(1 for n in mine if n["printed"] != earlier.NOT_PRINTED), 149)

    def test_the_picture_is_the_text_of_the_analysis(self) -> None:
        tracked = GRAPH.read_text(encoding="utf-8")
        self.assertEqual(tracked, earlier_q1.kernel_graph(RESULTS))
        with redirect_stdout(io.StringIO()) as said:
            self.assertEqual(earlier_q1.main(["--results", str(RESULTS), "--graph"]), 0)
        self.assertEqual(said.getvalue(), tracked)
        # The picture reads no other file, and the text reads it on one line with \centering.
        self.assertNotIn("\\input", "\n".join(line for line in tracked.splitlines() if not line.startswith("%")))
        # The % sign after it takes the line's end away: with it, the picture's line would end in two spaces.
        self.assertIn("  \\centering\\input{figures/earlier-kernel.tikz}%\n", SECTION.read_text(encoding="utf-8"))
        # One mark for each row of the four run files: 54 + 15 + 49 + 13 rows.
        lists = [line for line in tracked.splitlines() if line.startswith("\\foreach \\n/\\k")]
        self.assertEqual((len(lists), sum(line.count("/") - 1 for line in lists)), (13, 54 + 15 + 49 + 13))
        self.assertIn(",897/2873.1}", tracked)

    def test_a_changed_value_in_a_results_file_fails(self) -> None:
        changes = (("fc_micro_v2.json", '"wake_p50_ms": 56.22', '"wake_p50_ms": 57.22'),
                   ("density_py_v22_smart.summary.json", '"wake_p95_ms": 227.4', '"wake_p95_ms": 228.4'),
                   ("density_py.summary.json", '"frozen_vms": 434', '"frozen_vms": 433'),
                   ("e2e_t3_100.csv", ",210317.8,", ",210417.8,"))
        for name, old, new in changes:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                folder = copy_of_the_old_files(Path(tmp))
                self.assertEqual(of_the_analysis(recompute(folder)), of_the_section())
                change(folder, name, old, new)
                self.assertNotEqual(of_the_analysis(recompute(folder)), of_the_section())
        # A changed value of a row of a run changes the picture.
        with tempfile.TemporaryDirectory() as tmp:
            folder = copy_of_the_old_files(Path(tmp))
            change(folder, "density_c_1024_v22_smart.csv", ",331.0,", ",341.0,")
            self.assertNotEqual(earlier_q1.kernel_graph(folder), GRAPH.read_text(encoding="utf-8"))
        # A summary whose value is no longer its run's last row stops the analysis.
        with tempfile.TemporaryDirectory() as tmp:
            folder = copy_of_the_old_files(Path(tmp))
            change(folder, "density_c_1024_v22_smart.summary.json", '"kernel_mb": 265.9,', '"kernel_mb": 275.9,')
            with self.assertRaises(earlier.EarlierError) as e:
                recompute(folder)
            self.assertIn("results/density_c_1024_v22_smart.csv: the last row of V2_smart_uffd_noswap is not the entry of "
                          "results/density_c_1024_v22_smart.summary.json", str(e.exception))
        # A changed value of one of the six rows of the first table: its kept line no longer holds.
        with tempfile.TemporaryDirectory() as tmp:
            folder = copy_of_the_old_files(Path(tmp))
            change(folder, "density_c_1024.summary.json", '"kernel_mb": 2873.1', '"kernel_mb": 2973.1')
            with self.assertRaises(earlier.EarlierError) as e:
                recompute(folder)
            self.assertIn("the kept line of A1 for results/density_c_1024.summary.json names values that density() does not give: "
                          "['2873']", str(e.exception))


class TestFilesThatTheAnalysisDoesNotExpect(unittest.TestCase):
    def refused(self, name: str, edit) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            folder = copy_of_the_old_files(Path(tmp))
            data = json.loads((folder / name).read_text(encoding="utf-8"))
            edit(data)
            (folder / name).write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(earlier.EarlierError) as e:
                recompute(folder)
            return str(e.exception)

    def test_density_files(self) -> None:
        def other_guest(data: list) -> None:
            data[0]["workload"] = "calib_c"

        def second_run(data: list) -> None:
            data.append(dict(data[0], mode="V2_uffd_noswap"))

        def unknown_end(data: list) -> None:
            data[0]["status"] = "stopped by hand"

        self.assertIn("mode V2_smart_uffd_noswap is of the guest calib_c, not py314",
                      self.refused("density_py_v22_smart.summary.json", other_guest))
        self.assertIn("holds more than the one run of V2_smart_uffd_noswap", self.refused("density_c_1024_v22_smart.summary.json", second_run))
        self.assertIn("the status of S0_noswap_unique is of no known form: stopped by hand",
                      self.refused("density_py.summary.json", unknown_end))
        # A run file with a mode that the tables do not name.
        with tempfile.TemporaryDirectory() as tmp:
            folder = copy_of_the_old_files(Path(tmp))
            change(folder, "density_py_v22_smart.csv", "py314,V2_smart_uffd_noswap,8,ok", "py314,V9_other,8,ok")
            with self.assertRaises(earlier.EarlierError) as e:
                earlier_q1.kernel_graph(folder)
            self.assertIn("results/density_py_v22_smart.csv: its modes are ['V9_other', 'V2_smart_uffd_noswap']", str(e.exception))

    def test_the_file_of_cycles(self) -> None:
        def fourth_backend(data: dict) -> None:
            data["integrity"].append(dict(data["integrity"][0], backend="memfd"))

        def no_pass(data: dict) -> None:
            data["integrity"][2]["passed"] = False

        def same_bytes(data: dict) -> None:
            data["rng"][1]["rng_unique"] = False

        self.assertIn("the backends are not the three of the table, each once", self.refused("fc_micro_v2.json", fourth_backend))
        self.assertIn("do not all have one count of cycles and a pass", self.refused("fc_micro_v2.json", no_pass))
        self.assertIn("the check of random bytes is not a pass on backends of the table", self.refused("fc_micro_v2.json", same_bytes))

    def test_this_part_needs_the_first_table_and_its_files(self) -> None:
        with self.assertRaises(earlier.EarlierError) as e:
            earlier_q1.density_more(RESULTS, earlier.Earlier())
        self.assertIn("the six rows of density() of analysis.earlier are not there", str(e.exception))
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(earlier_q1.main(["--results", tmp]), 2)
        self.assertIn("STOPPED: results/density_c_1024.summary.json is not there", err.getvalue())


if __name__ == "__main__":
    unittest.main()
