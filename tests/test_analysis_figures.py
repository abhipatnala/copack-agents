"""Tests for the figures: no display, embedded fonts, IEEE widths, grey readability, values from data."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import figures, loaders, pdf, pdfcheck

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"


class TestFigures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.old = loaders.load_old(RESULTS)
        cls.paths = figures.build_old_figures(cls.old, cls.out, svg=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_five_figures_in_both_widths(self) -> None:
        names = sorted(p.name for p in self.paths)
        self.assertEqual(names, ["fig1_architecture.pdf"] + [f"fig{i}_{n}_{w}.pdf" for i, n in
                                 ((2, "density"), (3, "vllm"), (4, "scaling"), (5, "fleet"))
                                 for w in ("double", "single")])

    def test_every_font_is_embedded(self) -> None:
        for p in self.paths:
            found = pdfcheck.fonts(p)
            self.assertTrue(found, p.name)
            for f in found:
                self.assertTrue(f["embedded"], (p.name, f))
                self.assertEqual((f["subtype"], f["file"]), ("TrueType", "FontFile2"))
                self.assertGreater(f["bytes"], 100_000)

    def test_check_finds_a_font_that_is_not_embedded(self) -> None:
        # The checker must not pass a PDF whose font has no font file.
        data = self.paths[0].read_bytes()
        broken = re.sub(rb"/FontFile2 (\d+) 0 R", rb"/FontFileX \1 0 R", data)
        p = self.out / "broken.pdf"
        p.write_bytes(broken)
        self.assertFalse(pdfcheck.all_embedded(p))
        self.assertEqual(pdfcheck.main([str(p)]), 1)

    def test_page_widths_are_ieee_columns(self) -> None:
        for p in self.paths:
            box = re.search(rb"/MediaBox \[0 0 ([0-9.]+) ([0-9.]+)\]", p.read_bytes())
            width_in = float(box.group(1)) / 72.0
            want = figures.SINGLE_IN if p.stem.endswith("single") else figures.DOUBLE_IN
            self.assertAlmostEqual(width_in, want, places=3, msg=p.name)

    def test_same_input_gives_the_same_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            again = figures.build_old_figures(self.old, Path(d))
            for a, b in zip(self.paths, again):
                self.assertEqual(a.read_bytes(), b.read_bytes(), a.name)

    def test_no_date_or_host_value_in_a_pdf(self) -> None:
        for p in self.paths:
            head = p.read_bytes()
            self.assertNotIn(b"/CreationDate", head)
            self.assertNotIn(b"/Producer", head)
            self.assertNotIn(b"/home/", head)

    def test_fills_differ_in_grey(self) -> None:
        lum = sorted(pdf.luminance(c) for c in (figures.DARK, figures.MID, figures.WARM, figures.LIGHT, figures.PALE))
        gaps = [b - a for a, b in zip(lum, lum[1:])]
        self.assertGreaterEqual(min(gaps), 0.1, lum)
        series = sorted(pdf.luminance(c) for c in figures.SERIES)
        self.assertGreaterEqual(min(b - a for a, b in zip(series, series[1:])), 0.15)
        dashes = [d for d, _ in figures.LINE_STYLES]
        shapes = [s for _, s in figures.LINE_STYLES]
        self.assertEqual(len(set(dashes)), len(dashes))
        self.assertEqual(len(set(shapes)), len(shapes))

    def test_text_is_large_enough(self) -> None:
        for p in self.paths:
            sizes = [float(s) for s in re.findall(r'font-size="([0-9.]+)"', p.with_suffix(".svg").read_text())]
            self.assertGreaterEqual(min(sizes), 6.0, p.name)

    def test_labels_come_from_the_data(self) -> None:
        svg = (self.out / "fig3_vllm_double.svg").read_text(encoding="utf-8")
        for (buf, ctx), row in self.old.ds["s14"].rows.items():
            self.assertIn(f">{float(row['speedup_vs_cold']):.2f}<", svg, (buf, ctx))
        svg = (self.out / "fig5_fleet_double.svg").read_text(encoding="utf-8")
        mx = self.old.ds["mx"].rows
        a, b = float(mx[("coloc_v24", 48)]["makespan_s"]), float(mx[("delta_lru_fcfs", 48)]["makespan_s"])
        self.assertIn(f">{100 * (a / b - 1):+.1f}%<", svg)
        svg = (self.out / "fig2_density_double.svg").read_text(encoding="utf-8")
        self.assertIn(">OOM at N=905<", svg)
        self.assertIn(">OOM at N=321<", svg)


class TestNoDisplay(unittest.TestCase):
    def test_figures_build_in_a_process_without_a_display(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        code = ("import sys; from pathlib import Path; from analysis import figures, loaders; "
                "ps = figures.build_old_figures(loaders.load_old(Path(sys.argv[1])), Path(sys.argv[2])); "
                "print(len(ps))")
        with tempfile.TemporaryDirectory() as d:
            run = subprocess.run([sys.executable, "-B", "-c", code, str(RESULTS), d], cwd=REPO, env=env,
                                 capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout.strip(), "9")
            self.assertEqual(len(list(Path(d).glob("*.pdf"))), 9)


class TestCanvas(unittest.TestCase):
    def test_text_outside_the_pdf_set_is_refused(self) -> None:
        c = pdf.Canvas(1, 1)
        with self.assertRaises(ValueError):
            c.text(1, 1, "a \u2265 b")

    def test_missing_font_is_an_error(self) -> None:
        saved = dict(pdf.FONT_FILES)
        try:
            pdf.FONT_FILES["regular"] = "NoSuchFont-Regular.ttf"
            with self.assertRaises(pdf.FontError):
                pdf.find_font("regular")
        finally:
            pdf.FONT_FILES.update(saved)


if __name__ == "__main__":
    unittest.main()
