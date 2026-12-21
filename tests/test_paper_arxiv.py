"""paper/arxiv/: the standalone TeX source is what paper/make_arxiv.py writes from the tree.

No TeX and no container run here. The test builds the text of ``paper/arxiv/main.tex`` again
from ``paper/main.tex``, the files that it reads and the two numbers files of the analysis, and
compares it with the tracked file. It also compares the ``\\cite`` keys of that file with the
``\\bibitem`` keys of ``paper/arxiv/main.bbl``.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"


def load_script():
    spec = importlib.util.spec_from_file_location("make_arxiv", PAPER / "make_arxiv.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ArxivSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.script = load_script()
        cls.tracked = (PAPER / "arxiv" / "main.tex").read_text(encoding="utf-8")
        cls.bbl = (PAPER / "arxiv" / "main.bbl").read_text(encoding="utf-8")

    def test_the_tracked_source_is_what_the_script_writes(self) -> None:
        written = self.script.render()
        if written != self.tracked:
            a, b = written.split("\n"), self.tracked.split("\n")
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            self.fail(f"paper/arxiv/main.tex is not what paper/make_arxiv.py writes: the first line that differs "
                      f"is line {first + 1} ({len(a)} lines written, {len(b)} tracked). Run: python3 paper/make_arxiv.py")

    def test_cite_keys_and_bibitem_keys_are_one_set(self) -> None:
        cited, items = self.script.key_sets(self.tracked, self.bbl)
        self.assertGreater(len(cited), 0)
        self.assertEqual(sorted(cited - items), [], "cited in main.tex, no \\bibitem in main.bbl")
        self.assertEqual(sorted(items - cited), [], "a \\bibitem in main.bbl that main.tex does not cite")

    def test_the_source_is_one_file_with_fixed_switches_and_no_comment_text(self) -> None:
        lines = self.tracked.split("\n")
        self.assertEqual(lines[:3], ["\\pdfoutput=1", "\\def\\buildvariant{arxiv}", "\\def\\draftmode{off}"])
        self.assertEqual([n for n, line in enumerate(lines, 1) if self.script.INPUT.search(line)], [])
        # A line is its own code part, or code that ends with a bare % sign.
        self.assertEqual([n for n, line in enumerate(lines, 1) if self.script.strip_comment(line) != line], [])

    def test_a_comment_loses_its_text_and_keeps_its_sign(self) -> None:
        strip = self.script.strip_comment
        self.assertIsNone(strip("% a note"))
        self.assertIsNone(strip("   % a note"))
        self.assertEqual(strip("text % a note"), "text %")
        self.assertEqual(strip("\\def\\x{1}% src: a file"), "\\def\\x{1}%")
        self.assertEqual(strip("95\\% of the limit"), "95\\% of the limit")
        self.assertEqual(strip("a line break\\\\% a note"), "a line break\\\\%")
        self.assertEqual(strip("95\\% of it % a note"), "95\\% of it %")
        self.assertEqual(strip("no comment"), "no comment")

    def test_key_sets_split_a_list_of_keys(self) -> None:
        cited, items = self.script.key_sets("a~\\cite{k1, k2} and \\cite{k3}", "\\bibitem{k1}\n\\bibitem{k3}\n")
        self.assertEqual(cited, {"k1", "k2", "k3"})
        self.assertEqual(items, {"k1", "k3"})


if __name__ == "__main__":
    unittest.main()
