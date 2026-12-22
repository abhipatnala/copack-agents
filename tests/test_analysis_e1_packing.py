"""E1 packing cells (B2 and C), read apart from A, on producer-shaped fixtures.

Producer-shaped: each fixture's cell file has the keys that the run script writes for a cell (scripts/run_one_host.py,
the cell file of the plan e1-packing): setup, kind, level (n<count> for a fixed level), repeat (the seed), sessions
(the count), experiment_id (E61 for A and B2, E61p for C) and run_tag. C's counts are the revised ones (128, 256, 384,
512). The fixtures have no files map and no fleet file, so the rows are the offered set. They are made-up rows, not
a measurement of a host.
"""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import e1_returns as e1
from tests.test_analysis_e1_returns import CFG, TWELVE, check_object, cmd, cmds, made_up_run, req, result_row, save

PCFG = e1.packing_cfg(CFG)
# The columns of an E1 row that the report's swap-out line reads, and a call of the lane with no swap-out. With
# them a row has a count, so the line is the same "none" with C's rows beside A as without them.
SWAP_COLUMNS = ("e1_setup", "exit_code", "pswpout_delta")
NO_SWAP_OUT = {"exit_code": "0", "pswpout_delta": "0"}
NO_SWAP_LINE = ("Swap-out outside the swap set-ups (E1 rows of a set-up other than 1 and 5, and of every 16-VM check, with "
                "pswpout_delta above 0): none.")


def fixed_cell(setup: str, count: int, *, exp: str = "E61p", repeat: int = 42, kind: str = "main", sessions: object = None,
               n: int = 100, bad: int = 0, ms: float = 100.0, requests: int = 60, level: str | None = None, row: bool = True) -> e1.Cell:
    """A producer-shaped packing cell. ``level`` overrides n<count> (for a 3O cell on A's lines)."""
    level = level or f"n{count}"
    tag = f"oh_20261221T200000Z_s{repeat}_e1_01_{setup}_{kind}_{level}"
    meta = {"schema": e1.TAKEN["cell_schema"], "setup": setup, "kind": kind, "tag": "", "level": level, "repeat": repeat,
            "sessions": count if sessions is None else sessions, "burst": 8 if kind == "burst" else 0, "experiment_id": exp,
            "run_id": "r", "run_tag": tag, "void": 0}
    rows = cmds(n, ms, bad=bad, prefix=f"{setup}x") if n else []
    cfg = PCFG
    if level not in [lv["name"] for lv in cfg["levels"]]:  # a historical count: the fixture is made, the analysis does not read it
        cfg = json.loads(json.dumps(PCFG))
        cfg["levels"].append({"name": level, "token": "Old"})
        for s in cfg["setups"]:
            s["levels"].append(level)
    c = e1.make_cell(tag, {k: v for k, v in meta.items() if k != "experiment_id"}, cfg, commands=rows,
                     requests=[req(f"q{i}", 400 + i, 900.0) for i in range(requests)], row=result_row() if row else None)
    c.meta["experiment_id"] = exp
    return c


def run_main(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = e1.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def a_root(root: Path) -> None:
    """A's made-up run under E61, as the module's own tests have it, with one check file of a repeat's launch."""
    for c in made_up_run():
        if c.kind == "burst":  # the made-up run names the bursts of 8 and 32 alike: one folder each
            c.name = f"{c.name}-b{c.burst}"
        save(root / "E61" / "cells", c)
    (root / "E61" / "one_host_e1_vm_check_a.json").write_text(json.dumps(check_object()), encoding="utf-8")


def c_root(root: Path, drop: tuple[tuple[str, int], ...] = ()) -> list[e1.Cell]:
    """C's 16 cells under E61p, with a zero-failure cell, an all-failed cell, a cell with few commands and one with no
    command rows; its rows file and its own 16-VM check file."""
    cells = []
    for count in e1.C_COUNTS:
        for setup in e1.C_SETUPS:
            if (setup, count) in drop:
                continue
            more = {}
            if (setup, count) == ("3", 256):
                more = {"n": 80, "bad": 80}  # all failed
            elif (setup, count) == ("4", 384):
                more = {"n": 20}  # under the floor of 59
            elif (setup, count) == ("1", 512):
                more = {"n": 0, "requests": 0, "row": False}  # no measurement
            cells.append(fixed_cell(setup, count, **more))
    for c in cells:
        save(root / "E61p" / "cells", c)
    with (root / "E61p" / "one_host_e1_rows_20261221T200000Z.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["run_tag", "answers_from", "void", "cell_dir", *SWAP_COLUMNS], lineterminator="\n")
        w.writeheader()
        w.writerows({"run_tag": c.name, "answers_from": "real_and_standin", "void": "0", "cell_dir": f"cells/{c.name}",
                     "e1_setup": c.setup, **NO_SWAP_OUT} for c in cells)
    (root / "E61p" / "one_host_e1_vm_check_c.json").write_text(json.dumps(check_object(levels_from_this_value={
        **check_object()["levels_from_this_value"], "0.50 of the floor": 704})), encoding="utf-8")
    return cells


class TestThePackingCellsAreReadApart(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def build(self, name: str, *parts) -> tuple[int, str, str, Path]:
        root, out = self.d / name / "runs", self.d / name / "out"
        for part in parts:
            part(root)
        code, stdout, err = run_main("--runs", str(root), "--out", str(out))
        return code, stdout, err, out

    def test_a_shared_root_leaves_a_numbers_and_report_byte_equal(self) -> None:
        code, a_out, err, a = self.build("a", a_root)
        self.assertEqual((code, err), (0, ""))
        b2 = lambda r: [save(r / "E61" / "cells", fixed_cell(s, n, exp="E61", repeat=rep)) for s in e1.B2_SETUPS
                        for n in e1.B2_COUNTS for rep in (42, 43)]
        old = lambda r: save(r / "E61p" / "cells", fixed_cell("3", 1472))
        code, mixed_out, err, m = self.build("mixed", a_root, c_root, b2, old)
        self.assertEqual((code, err), (0, ""))
        for name in ("numbers_e1.tex", "numbers_e1.csv"):
            self.assertEqual((m / name).read_bytes(), (a / name).read_bytes(), name)
        a_report, m_report = (a / "e1_report.txt").read_text(), (m / "e1_report.txt").read_text()
        self.assertTrue(m_report.startswith(a_report))
        self.assertTrue(m_report[len(a_report):].startswith("\nThe packing cells, read apart: none of them enters A's points"))
        self.assertNotIn("packing", a_report)
        self.assertIn(f"{len(made_up_run())} cells read.", m_report.splitlines()[0])
        # C's check file under E61p is no check of A: A's check lines are the same.
        self.assertEqual(a_report.count("The 16-VM check of a launch of the repeats ("), 1)
        self.assertIn("C's 16-VM check (one_host_e1_vm_check_c.json): read. C's counts are fixed and are not set from it.", m_report)

    def test_c_one_run_per_cell_with_zero_failures_all_failed_few_and_no_measurement(self) -> None:
        code, out, err, d = self.build("c", c_root)
        self.assertEqual((code, err), (0, ""))
        report = (d / e1.PACKING_REPORT).read_text()
        self.assertIn("C (E61p, seed 42, set-ups 1, 3, 3O, 4 at 128, 256, 384, 512 sessions): one run per cell, descriptive. No "
                      "repeat is made up, and no interval, maximum or effect is read from one run.", report)
        lines = {ln.split(":")[0].strip(): ln for ln in report.splitlines() if ln.startswith("  oh_2026")}
        self.assertEqual(len(lines), 16)
        zero = lines["oh_20261221T200000Z_s42_e1_01_1_main_n128"]
        self.assertIn("set-up 1 (", zero)
        self.assertIn("level n128, main, repeat 42: offered 100, failed or timed out 0 = 0.00%, p95 first command after idle "
                      "100.0 ms; requests 60, no token 0, p95 time to first token 900.0 ms; lost sessions 0", zero)
        self.assertIn("offered 80, failed or timed out 80 = 100.00%, p95 first command after idle 60,000.0 ms",
                      lines["oh_20261221T200000Z_s42_e1_01_3_main_n256"])
        self.assertIn("offered 20, failed or timed out 0 = 0.00%, p95 first command after idle no value (20 offered, under 59)",
                      lines["oh_20261221T200000Z_s42_e1_01_4_main_n384"])
        none = lines["oh_20261221T200000Z_s42_e1_01_1_main_n512"]
        self.assertIn("offered 0, failed or timed out 0 = none, p95 first command after idle no measurement; requests 0, no "
                      "token 0, p95 time to first token no measurement; lost sessions not read (no result row)", none)
        self.assertIn("set-up 3O (set-up 3, the reaper parks the oldest idle VM (reaper order oldest_idle))",
                      lines["oh_20261221T200000Z_s42_e1_01_3O_main_n128"])
        self.assertNotIn("no cell folder", report)  # C's rows have their cells
        self.assertNotIn("C's cells with no cell file", report)
        # Nothing of C is a point, a macro or a number of A: with no cell of A, A's files are not made.
        self.assertEqual(sorted(p.name for p in d.iterdir()), [e1.PACKING_REPORT])
        self.assertEqual(report, out.split(f"\n{e1.PACKING_REPORT}: ")[0] + "\n")
        self.assertTrue(report.startswith("E1 packing cells only, descriptive: no cell of A was read, so numbers_e1.tex, "
                                          "numbers_e1.csv, e1_report.txt are not written and no number of A is made.\n"
                                          f"{NO_SWAP_LINE}\n"
                                          "The packing cells, read apart: none of them enters A's points"))
        self.assertEqual(out.splitlines()[-1], f"{e1.PACKING_REPORT}: the packing cells alone, from 16 cells; no cell of A, so "
                                               "A's files are not written")

    def test_an_incomplete_c_names_the_cells_that_are_not_there(self) -> None:
        code, _, err, d = self.build("c-cut", lambda r: c_root(r, drop=(("3O", 512), ("4", 512), ("1", 128))))
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(sorted(p.name for p in d.iterdir()), [e1.PACKING_REPORT])
        report = (d / e1.PACKING_REPORT).read_text()
        self.assertIn("  C's cells with no cell file under the folder of runs (not run, void or not copied): set-up 1 at n128, "
                      "set-up 3O at n512, set-up 4 at n512.", report)
        self.assertEqual(sum(1 for ln in report.splitlines() if ln.startswith("  oh_2026")), 13)

    def test_b2_cells_are_read_apart_and_put_no_effect_on_the_arms(self) -> None:
        def b2(r: Path) -> None:
            for rep in (42, 43, 44):
                save(r / "E61" / "cells", fixed_cell("3O", 672, exp="E61", repeat=rep, level="0.50", sessions=672))
                save(r / "E61" / "cells", fixed_cell("4", 2048, exp="E61", repeat=rep))
            save(r / "E61" / "cells", fixed_cell("3O", 672, exp="E61", repeat=42, level="0.50", kind="burst", sessions=672))

        code, _, err, d = self.build("b2", a_root, b2)
        self.assertEqual((code, err), (0, ""))
        report = (d / "e1_report.txt").read_text()
        self.assertIn("B2 (set-up 3O and the fixed levels n2048, n2496, under E61): 7 cells, each by itself. B2 runs no arms, so no "
                      "effect is put on a part that it does not run.", report)
        self.assertIn("level n2048, main, repeat 43: offered 100", report)
        self.assertIn("level 0.50, burst, repeat 42: offered 100", report)
        self.assertNotIn("C (E61p", report)
        _, _, _, a = self.build("b2-a", a_root)
        self.assertEqual((d / "numbers_e1.tex").read_bytes(), (a / "numbers_e1.tex").read_bytes())

    def test_historical_c_cells_are_named_and_not_mixed_with_the_revised_series(self) -> None:
        code, _, err, d = self.build("old", c_root, lambda r: [save(r / "E61p" / "old", fixed_cell(s, 2048)) for s in ("1", "3")])
        self.assertEqual((code, err), (0, ""))
        report = (d / e1.PACKING_REPORT).read_text()
        self.assertIn("C cells of the historical counts (1472, 1792, 2048, 2496), not read and not mixed with the "
                      "revised series: oh_20261221T200000Z_s42_e1_01_1_main_n2048, oh_20261221T200000Z_s42_e1_01_3_main_n2048.", report)
        self.assertEqual(sum(1 for ln in report.splitlines() if ln.startswith("  oh_2026")), 16)
        self.assertNotIn("n2048, main", report)

    def test_an_unsupported_packing_shape_stops(self) -> None:
        def meta(setup: str, level: str, exp: str = "E61p", repeat: int = 42, kind: str = "main", sessions: object = None) -> dict:
            return {"schema": e1.TAKEN["cell_schema"], "setup": setup, "kind": kind, "level": level, "repeat": repeat,
                    "sessions": int(level[1:]) if sessions is None else sessions, "burst": 8 if kind == "burst" else 0,
                    "experiment_id": exp, "run_tag": "x"}

        bad = (("C with set-up 2", meta("2", "n128"), "a cell of E61p that is none of C's cells"),
               ("C at a count of no series", meta("3", "n130"), "a cell of E61p that is none of C's cells"),
               ("C of another seed", meta("3", "n128", repeat=43), "a cell of E61p that is none of C's cells"),
               ("C whose sessions are not its count", meta("3", "n128", sessions=127), "a cell of E61p that is none"),
               ("C burst", meta("3", "n128", kind="burst"), "a cell of E61p that is none of C's cells"),
               ("C at a share level", meta("3", "0.50", sessions=672), "a cell of E61p that is none of C's cells"),
               ("B2 set-up 1 at n2048", meta("1", "n2048", exp="E61"), "is none of B2's cells"),
               ("B2 at n1792", meta("3", "n1792", exp="E61"), "is none of B2's cells"),
               ("3O at the all-real level", meta("3O", "real", exp="E61", sessions=48), "is none of B2's cells"),
               ("3O in L0's id", meta("3O", "0.50", exp="E61s", sessions=672), "is none of B2's cells"),
               ("a fixed level with no id", meta("3", "n128", exp=""), "is none of B2's cells"))
        for label, record, words in bad:
            root = self.d / label.replace(" ", "-") / "runs"
            save(root / "E61" / "cells", made_up_run()[3])
            (root / "E61p" / "cells" / "bad").mkdir(parents=True)
            (root / "E61p" / "cells" / "bad" / "cell.json").write_text(json.dumps(record), encoding="utf-8")
            code, out, err = run_main("--runs", str(root), "--out", str(root.parent / "out"))
            self.assertEqual((code, out), (2, ""), label)
            self.assertTrue(err.startswith("STOPPED: ") and words in err, (label, err))
            self.assertFalse((root.parent / "out").exists())

    def test_a_void_packing_cell_has_its_line_in_the_packing_part_only(self) -> None:
        def void(r: Path) -> None:
            folder = r / "E61p" / "cells" / "oh_20261221T200000Z_s42_e1_02_3O_main_n384"
            folder.mkdir(parents=True)
            (folder / "cell_void.json").write_text(json.dumps({
                "schema": e1.TAKEN["cell_schema"], "setup": "3O", "kind": "main", "level": "n384", "repeat": 42,
                "experiment_id": "E61p", "run_tag": folder.name, "void": 1, "void_because": "the harness ended with exit code 3"}),
                encoding="utf-8")

        code, _, err, d = self.build("void", a_root, lambda r: c_root(r, drop=(("3O", 384),)), void)
        self.assertEqual((code, err), (0, ""))
        report = (d / "e1_report.txt").read_text()
        a_part, packing = report.split("\nThe packing cells, read apart")
        self.assertNotIn("void cells, not read", a_part)
        self.assertIn("void packing cells, not read: oh_20261221T200000Z_s42_e1_02_3O_main_n384: the harness ended with exit code 3",
                      packing)
        self.assertIn("set-up 3O at n384", packing)


def void_c(root: Path, setup: str = "3O", count: int = 384, exp: str = "E61p", level: str | None = None) -> None:
    """A void cell's folder as the run script writes it: cell_void.json and no cell file."""
    folder = root / exp / "cells" / f"oh_20261221T200000Z_s42_e1_02_{setup}_main_{level or f'n{count}'}"
    folder.mkdir(parents=True)
    (folder / "cell_void.json").write_text(json.dumps({
        "schema": e1.TAKEN["cell_schema"], "setup": setup, "kind": "main", "level": level or f"n{count}", "repeat": 42,
        "experiment_id": exp, "run_tag": folder.name, "void": 1, "void_because": "the harness ended with exit code 3"}),
        encoding="utf-8")


def files(d: Path) -> dict[str, tuple[bytes, int]]:
    """Each file of an output folder: its bytes and the time of its last write."""
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(d.iterdir())}


class TestAPackingBuildNeverWritesAFiles(unittest.TestCase):
    """A build with packing cells and no cell of A writes its own report alone, and never opens A's three files: an
    output folder that holds A's build keeps A's bytes."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.out = self.d / "out"
        self.out.mkdir()
        (self.out / "sentinel.txt").write_text("a file that no build writes\n", encoding="utf-8")
        a = self.d / "a" / "runs"
        a_root(a)
        code, _, err = run_main("--runs", str(a), "--out", str(self.out))
        self.assertEqual((code, err), (0, ""))
        self.a_files = files(self.out)
        self.assertEqual(sorted(self.a_files), [*sorted(e1.A_FILES), "sentinel.txt"])

    def c_build(self, name: str, *parts) -> tuple[int, str, str]:
        root = self.d / name / "runs"
        for part in parts:
            part(root)
        return run_main("--runs", str(root), "--out", str(self.out))

    def assert_a_kept(self, *added: str) -> None:
        got = files(self.out)
        self.assertEqual(sorted(got), sorted([*self.a_files, *added]))
        for name, (data, written) in self.a_files.items():
            self.assertEqual(got[name], (data, written), name)  # the same bytes, and no write at all

    def test_a_then_c_into_one_folder_keeps_a_and_adds_the_packing_report(self) -> None:
        code, out, err = self.c_build("c", c_root)
        self.assertEqual((code, err), (0, ""))
        self.assert_a_kept(e1.PACKING_REPORT)
        report = (self.out / e1.PACKING_REPORT).read_text()
        self.assertEqual(sum(1 for ln in report.splitlines() if ln.startswith("  oh_2026")), 16)
        self.assertNotIn("macros from", out)
        # A second build of C replaces its own report only.
        code, _, err = self.c_build("c-again", lambda r: c_root(r, drop=(("1", 128),)))
        self.assertEqual((code, err), (0, ""))
        self.assert_a_kept(e1.PACKING_REPORT)
        self.assertIn("set-up 1 at n128", (self.out / e1.PACKING_REPORT).read_text())

    def test_void_only_and_historical_only_exports_write_the_packing_report_alone(self) -> None:
        for name, parts, words in (
                ("void", (lambda r: void_c(r), lambda r: void_c(r, "4", 512)),
                 "void packing cells, not read: oh_20261221T200000Z_s42_e1_02_4_main_n512: the harness ended with exit code 3"),
                ("old", (lambda r: [save(r / "E61p" / "old", fixed_cell(s, 2048)) for s in ("1", "3")],),
                 "C cells of the historical counts (1472, 1792, 2048, 2496), not read")):
            code, out, err = self.c_build(name, *parts)
            self.assertEqual((code, err), (0, ""), name)
            self.assert_a_kept(e1.PACKING_REPORT)
            report = (self.out / e1.PACKING_REPORT).read_text()
            self.assertIn(words, report)
            self.assertNotIn("  oh_2026", report)  # no cell is read as a run of C
            self.assertTrue(out.startswith(report))

    def test_an_empty_or_ambiguous_export_and_a_refused_name_write_nothing(self) -> None:
        def check_only(r: Path) -> None:
            (r / "E61p").mkdir(parents=True)
            (r / "E61p" / "one_host_e1_vm_check_c.json").write_text(json.dumps(check_object()), encoding="utf-8")

        def refused_name(r: Path) -> None:
            c = fixed_cell("3", 128)
            c.name = f"oh_{TWELVE}_s42_e1_01_3_main_n128"
            save(r / "E61p" / "cells", c)

        def a_check(r: Path) -> None:
            (r / "E61").mkdir(parents=True)
            (r / "E61" / "one_host_e1_vm_check_a.json").write_text(json.dumps(check_object()), encoding="utf-8")

        for name, parts, words in (
                ("empty", (lambda r: (r / "E61p").mkdir(parents=True),), "holds no cell.json"),
                ("check only", (check_only,), "holds no cell.json"),
                ("A's void cell beside C", (c_root, lambda r: void_c(r, "3", exp="E61", level="0.50")),
                 "holds no cell of A, and holds void cells or a 16-VM check of A, so no file is written"),
                ("A's check beside C", (c_root, a_check), "holds no cell of A, and holds void cells or a 16-VM check of A"),
                ("a refused name", (c_root, refused_name), "the leak rule refuses line ")):
            code, out, err = self.c_build(name.replace(" ", "-"), *parts)
            self.assertEqual((code, out), (2, ""), name)
            self.assertTrue(err.startswith("STOPPED: ") and words in err, (name, err))
            self.assertNotIn(TWELVE, err)
            self.assert_a_kept()

    def test_rows_that_are_not_read_have_their_line_in_the_packing_report(self) -> None:
        tag = "oh_20261221T190000Z_s42_e1_01_3_main_0.50"

        def a_rows(r: Path, name: str = "one_host_e1_rows_20261221T190000Z.csv") -> None:
            (r / "E61").mkdir(parents=True, exist_ok=True)
            with (r / "E61" / name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["run_tag", "answers_from", "void", "cell_dir", *SWAP_COLUMNS], lineterminator="\n")
                w.writeheader()
                w.writerow({"run_tag": tag, "answers_from": "real_and_standin", "void": "0", "cell_dir": f"cells/{tag}",
                            "e1_setup": "3", **NO_SWAP_OUT})

        def left_out(r: Path) -> None:
            (r / "E61" / "cells" / tag).mkdir(parents=True)
            (r / "E61" / "cells" / tag / e1.LEFT_OUT_FILE).write_text("{}", encoding="utf-8")

        code, clean, err = self.c_build("clean", c_root)
        self.assertEqual((code, err), (0, ""))
        for name, parts, line in (
                ("no cell", (c_root, a_rows), f"E1 rows with no cell folder under the folder of runs: {tag}. Their values are not read."),
                ("left out", (c_root, a_rows, left_out), f"E1 rows whose cell was left out by the launch kit: {tag}. Their values "
                                                         "are not read."),
                ("skipped", (c_root, lambda r: a_rows(r, "one_host_e1x_rows_20261221T190000Z.csv")),
                 "An E1 rows file not read, as its name is not one of the run script's (one_host_e1_rows_, one_host_e1_smoke_rows_, "
                 "one_host_e1_screen_rows_): one_host_e1x_rows_20261221T190000Z.csv. Where its cells' answers came from is not read.")):
            code, out, err = self.c_build(name.replace(" ", "-"), *parts)
            self.assertEqual((code, err), (0, ""), name)
            self.assert_a_kept(e1.PACKING_REPORT)
            report = (self.out / e1.PACKING_REPORT).read_text()
            # The clean report and this one line more, after the heading: in the file and on stdout.
            self.assertEqual(report.splitlines(), [clean.splitlines()[0], line, *clean.splitlines()[1:-1]], name)
            self.assertTrue(out.startswith(report), name)

    def test_a_part_of_a_beside_c_never_replaces_a_files_and_builds_in_a_fresh_folder(self) -> None:
        run = made_up_run()
        outside = lambda r: [save(r / "E61" / "cells", c) for c in run if c.kind in e1.OUTSIDE_REPEATS]
        one_repeat = lambda r: [save(r / "E61" / "cells", c) for c in run if c.kind == "main" and c.repeat == 42]
        for name, part, absent in (("set-up only", outside, 144), ("one repeat", one_repeat, 109)):
            code, out, err = self.c_build(name.replace(" ", "-"), c_root, part)
            self.assertEqual((code, out), (2, ""), name)
            self.assertEqual(err, f"STOPPED: the folder of runs holds packing cells beside a part of A ({absent} of A's 145 planned "
                                  "cells are not there), and the output folder holds numbers_e1.tex, numbers_e1.csv, e1_report.txt "
                                  "already: no file is written or changed. Give a fresh output folder\n", name)
            self.assert_a_kept()
            # The same input builds in a fresh folder: a part of A is read as before.
            fresh = self.d / f"{name.replace(' ', '-')}-fresh"
            code, out, err = run_main("--runs", str(self.d / name.replace(" ", "-") / "runs"), "--out", str(fresh))
            self.assertEqual((code, err), (0, ""), name)
            self.assertEqual(sorted(p.name for p in fresh.iterdir()), sorted(e1.A_FILES), name)
            self.assertIn("The packing cells, read apart", (fresh / "e1_report.txt").read_text())
        # One file of A in the folder is enough to stop; a part of A with no packing cell builds as before.
        only = self.d / "one-file"
        only.mkdir()
        (only / "numbers_e1.csv").write_text("kept\n", encoding="utf-8")
        code, _, err = run_main("--runs", str(self.d / "one-repeat" / "runs"), "--out", str(only))
        self.assertEqual((code, files(only)["numbers_e1.csv"][0]), (2, b"kept\n"))
        self.assertEqual(sorted(p.name for p in only.iterdir()), ["numbers_e1.csv"])
        one_repeat(self.d / "a-part" / "runs")
        code, _, err = run_main("--runs", str(self.d / "a-part" / "runs"), "--out", str(self.out))
        self.assertEqual((code, err), (0, ""))
        self.assertNotEqual(files(self.out)["numbers_e1.tex"][0], self.a_files["numbers_e1.tex"][0])

    def test_a_whole_a_beside_c_builds_into_the_folder_of_a(self) -> None:
        code, _, err = self.c_build("whole", a_root, c_root)
        self.assertEqual((code, err), (0, ""))
        got = files(self.out)
        self.assertEqual(sorted(got), sorted(self.a_files))
        for name in e1.A_FILES[:2]:
            self.assertEqual(got[name][0], self.a_files[name][0], name)
            self.assertGreater(got[name][1], self.a_files[name][1], name)  # written again, with the same bytes
        self.assertTrue(got["e1_report.txt"][0].startswith(self.a_files["e1_report.txt"][0]))
        self.assertEqual(e1.a_cells_absent(e1.analyse(made_up_run(), CFG)), (0, 145))

    def test_a_build_and_a_mixed_build_write_a_files_and_no_packing_report(self) -> None:
        for name, parts in (("a", (a_root,)), ("mixed", (a_root, c_root))):
            out = self.d / f"{name}-out"
            root = self.d / f"{name}-only" / "runs"
            for part in parts:
                part(root)
            code, _, err = run_main("--runs", str(root), "--out", str(out))
            self.assertEqual((code, err), (0, ""), name)
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(e1.A_FILES), name)
            for f in e1.A_FILES[:2]:
                self.assertEqual((out / f).read_bytes(), self.a_files[f][0], (name, f))


def make_full(folder: Path) -> bool:
    """Set the end cause disk_full in a saved cell's result row file. False: the cell has no result row."""
    path = folder / e1.TAKEN["row_file"]
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    row["end_cause"] = "disk_full"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    return True


def b2_root(root: Path) -> None:
    """Two of B2's cells under E61: set-up 4 at the fixed level 2,048 in two repeats."""
    for repeat in (42, 43):
        save(root / "E61" / "cells", fixed_cell("4", 2048, exp="E61", repeat=repeat))


class TestABuildWithAFullDriveCellOnDisk(unittest.TestCase):
    """The reader's build with a cell on disk whose result row has the end cause disk_full, with packing cells: a
    cell folder with its cell file, as a run script before the disk rule or a hand-made export leaves it. Each build
    is compared with the build of the same export in which that cell's folder holds no cell file."""

    # name: (the parts of the export, the experiment's folder, words of the folders made full ("": every cell), A's files)
    CASES = {
        "C alone, one cell": ((c_root,), "E61p", "_3_main_n256", False),
        "C alone, every cell with a row": ((c_root,), "E61p", "", False),
        "A and C, one cell of C": ((a_root, c_root), "E61p", "_3O_main_n384", True),
        "A and C, one cell of A": ((a_root, c_root), "E61", "main-s3-l0.50-r43", True),
        "A and B2, one cell of B2": ((a_root, b2_root), "E61", "_s43_e1_01_4_main_n2048", True),
    }

    def build(self, d: Path, case: str) -> tuple[list[str], dict, dict]:
        parts, exp, words, _ = self.CASES[case]
        full, less = d / "full" / "runs", d / "without" / "runs"
        for root in (full, less):
            for part in parts:
                part(root)
        made = [p.parent for p in sorted((full / exp).rglob("cell.json")) if words in p.parent.name and make_full(p.parent)]
        for folder in made:  # the same export with no cell file in that folder: the reader finds a cell by its cell file
            (less / folder.relative_to(full) / "cell.json").unlink()
        got = []
        for name, root in (("full", full), ("without", less)):
            code, out, err = run_main("--runs", str(root), "--out", str(d / name / "out"))
            self.assertEqual((code, err), (0, ""), (case, name))
            got.append({"stdout": out, **{p.name: p.read_text(encoding="utf-8") for p in sorted((d / name / "out").iterdir())}})
        return [m.name for m in made], got[0], got[1]

    def test_the_full_cell_is_named_void_and_the_build_is_the_one_without_it(self) -> None:
        for case, (_, exp, _, a_files) in self.CASES.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as d:
                made, full, less = self.build(Path(d), case)
                self.assertEqual(len(made), 15 if "every cell" in case else 1)
                want = sorted(e1.A_FILES) if a_files else [e1.PACKING_REPORT]
                self.assertEqual((sorted(set(full) - {"stdout"}), sorted(set(less) - {"stdout"})), (want, want))
                report = full["e1_report.txt" if a_files else e1.PACKING_REPORT].splitlines()
                packing = not (a_files and "cell of A" in case)
                for name in made:
                    head = f"{'void packing cells' if packing else 'void cells'}, not read: {name}: the result row has the end cause disk_full"
                    self.assertEqual(sum(1 for ln in report if ln.startswith(head)), 1, name)
                    self.assertIn(head, full["stdout"])
                    self.assertFalse([ln for ln in report if ln.startswith(f"  {name}: set-up")], name)  # not printed as a run
                if a_files:  # no number of A changes
                    for f in e1.A_FILES[:2]:
                        self.assertEqual(full[f], less[f], f)
                # The other lines are those of the build without the cell. That build names the rows whose folder
                # holds no cell, and the point of a full cell of A says which repeat is void.
                for f in ["e1_report.txt"] if a_files else want:
                    only_full = [ln for ln in full[f].splitlines() if ln not in set(less[f].splitlines())]
                    only_less = [ln for ln in less[f].splitlines() if ln not in set(full[f].splitlines())]
                    for ln in only_full:
                        self.assertTrue("disk_full" in ln or "void and not read: repeat 43" in ln, ln)
                    for ln in only_less:
                        self.assertTrue(ln.startswith("E1 rows with no cell folder") or ln.replace(
                            "(repeat 43 missing)", "(repeat 43 missing; void and not read: repeat 43 (main-s3-l0.50-r43))") in only_full, ln)
                if "cell of A" in case:
                    self.assertTrue(any("void and not read: repeat 43 (main-s3-l0.50-r43)" in ln for ln in report))


if __name__ == "__main__":
    unittest.main()
