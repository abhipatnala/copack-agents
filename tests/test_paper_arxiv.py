"""paper/arxiv/: the standalone TeX source is what paper/make_arxiv.py writes from the tree.

No TeX and no container run here. The test builds the text of ``paper/arxiv/main.tex`` again
from ``paper/main.tex``, the files that it reads and the two numbers files of the analysis, and
compares it with the tracked file. It also compares the ``\\cite`` keys of that file with the
``\\bibitem`` keys of ``paper/arxiv/main.bbl``.

The tracked file holds only what the arXiv form prints. The tests fail when a note of a draft
macro, a branch of a switch macro that this form does not print, or the dead branch of a fixed
conditional is in it.
"""

from __future__ import annotations

import importlib.util
import re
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
        self.assertEqual(lines[:3], ["\\pdfoutput=1", "\\def\\buildvariant{arxiv}", "\\def\\kshowmode{off}"])
        self.assertEqual([n for n, line in enumerate(lines, 1) if self.script.INPUT.search(line)], [])
        # A line is its own code part, or code that ends with a bare % sign.
        self.assertEqual([n for n, line in enumerate(lines, 1) if self.script.strip_comment(line) != line], [])

    def test_the_tracked_source_holds_no_text_that_does_not_print(self) -> None:
        # The strip finds nothing more to take out of the tracked file. The strip knows the
        # macros by the names of main.tex, so the tracked file gets those names back first.
        tracked = self.script.rename(self.tracked, back=True)
        self.assertEqual(self.script.rename(tracked), self.tracked)
        again = self.script.strip(tracked, check=False)
        if again != tracked:
            a, b = again.split("\n"), tracked.split("\n")
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            self.fail(f"paper/arxiv/main.tex holds text that this form does not print: the strip changes line {first + 1}")
        # The arguments that print only with draft marks are empty.
        for name, nargs, at in (("pending", 2, 0), ("pendingblock", 2, 0), ("pendingnote", 2, 0),
                                ("pendingnote", 2, 1), ("draftnote", 1, 0), ("draftonly", 1, 0), ("ranset", 3, 2)):
            filled = [tracked[a[at][0]:a[at][1]] for a in self.script.calls(tracked, name, nargs)
                      if tracked[a[at][0]:a[at][1]].strip()]
            self.assertEqual(filled, [], f"\\{name}: argument {at + 1} holds text")
        for words in ("[Draft", "Draft status", "[Open,", "Anonymous Author"):
            self.assertNotIn(words, self.tracked)

    def test_the_tracked_source_has_no_name_of_a_draft_state(self) -> None:
        words = set(re.findall(r"\\([A-Za-z@]+)", self.tracked))
        colours = set(re.findall(r"\\(?:definecolor|colorlet|color|textcolor|pagecolor)\{([^{}]*)\}", self.tracked))
        self.assertGreater(len(words), 100)
        self.assertGreater(len(colours), 0)
        old = set(a for a, _ in self.script.RENAME)
        self.assertEqual(sorted(words & old), [], "a control word of main.tex that the script renames")
        for a, _ in self.script.RENAME_COLOURS:
            self.assertIsNone(self.script.colour_word(a).search(self.tracked), f"the colour name {a}")
        told = [w for w in sorted(words | colours) if re.search(r"pending|draft|todo|fixme|placeholder", w, re.I)]
        self.assertEqual(told, [], "a control word or a colour name that tells of a draft state")

    def test_rename_takes_whole_names_by_one_map(self) -> None:
        rename = self.script.rename
        # A name that is the start of another, a name after a line break, and printed words.
        self.assertEqual(
            rename("\\pending{}{a}\\pendingnote{}{}\\draftmode\\draftmodeoff \\\\pending draft \\pendingx\n"),
            "\\kplain{}{a}\\kvoid{}{}\\kshowmode\\kshowmodeoff \\\\pending draft \\pendingx\n")
        text = "AI agents drafted the text. A pending request waits. The colour pendingcolors is no name.\n"
        self.assertEqual(rename(text), text)
        # The three names that \newif makes.
        self.assertEqual(
            rename("\\newif\\ifdraftmarks\n\\draftmarkstrue\\draftmarksfalse\\ifdraftmarks\\else\\fi\n"),
            "\\newif\\ifkshow\n\\kshowtrue\\kshowfalse\\ifkshow\\else\\fi\n")
        for old, new in self.script.RENAME:
            if old.startswith("if"):
                self.assertTrue(new.startswith("if"))
                self.assertIn((old[2:] + "true", new[2:] + "true"), self.script.RENAME)
                self.assertIn((old[2:] + "false", new[2:] + "false"), self.script.RENAME)
        # The colour name where it is defined and where it is used; a robust command and a caption.
        self.assertEqual(
            rename("\\definecolor{pendingcolor}{RGB}{0,0,0}\n"
                   "\\DeclareRobustCommand{\\pending}[2]{{\\color{pendingcolor}#2\\draftonly{}}}\n"
                   "\\caption{A \\pending{}{b} c}\n"),
            "\\definecolor{ktextcolor}{RGB}{0,0,0}\n"
            "\\DeclareRobustCommand{\\kplain}[2]{{\\color{ktextcolor}#2\\kvoidarg{}}}\n"
            "\\caption{A \\kplain{}{b} c}\n")
        # The map is one to one, and the way back gives the text again.
        news = [b for _, b in self.script.RENAME]
        self.assertEqual(len(set(news)), len(news))
        self.assertEqual(set(news) & set(a for a, _ in self.script.RENAME), set())
        self.assertFalse([b for b in news + [b for _, b in self.script.RENAME_COLOURS]
                          if re.search(r"pend|draft|note|mark|todo|fixme|open|hold|slot|tag|legend", b, re.I)])
        text = "\\pending{}{a} \\draftonly{} \\color{pendingcolor}\n"
        self.assertEqual(rename(rename(text), back=True), text)

    def test_rename_stops_when_a_name_would_not_be_its_own(self) -> None:
        rename = self.script.rename
        with self.assertRaises(SystemExit):
            rename("\\pending{}{a} \\kplain\n")
        with self.assertRaises(SystemExit):
            rename("\\color{pendingcolor} ktextcolor\n")
        # A name that the text builds with \csname: an old one, a new one, or any one.
        with self.assertRaises(SystemExit):
            rename("\\csname pending#1\\endcsname\n")
        with self.assertRaises(SystemExit):
            rename("\\csname draft#1\\endcsname\n")
        with self.assertRaises(SystemExit):
            rename("\\csname kvoid#1\\endcsname\n")
        with self.assertRaises(SystemExit):
            rename("\\csname #1\\endcsname\n")
        self.assertEqual(rename("\\csname mark#1\\endcsname \\csname\\kname{a}{b}\\endcsname\n"),
                         "\\csname mark#1\\endcsname \\csname\\kname{a}{b}\\endcsname\n")

    def test_strip_takes_a_branch_that_does_not_print(self) -> None:
        strip = lambda text: self.script.strip(text, check=False)
        # A call over several lines, nested braces, and a % sign at a line's end inside the argument.
        self.assertEqual(
            strip("\\ranset{Map}{off}{E-1}\nA \\cond{Map}{%\n  gone \\textbf{bold {deep}} text%\n}{shown\n \\emph{b}} B\n"),
            "\\ranset{Map}{off}{}\nA \\cond{Map}{}{shown\n \\emph{b}} B\n")
        # A switch macro and a draft macro inside the branch of another switch macro that prints.
        self.assertEqual(
            strip("\\ranset{Map}{off}{E-1}\\ranset{Key}{on}{E-2}\n"
                  "\\cond{Map}{gone 1}{shown 1 \\cond{Key}{shown 2}{gone 2} \\pending{C-MEM-1; a note}{shown 3}}\n"),
            "\\ranset{Map}{off}{}\\ranset{Key}{on}{}\n\\cond{Map}{}{shown 1 \\cond{Key}{shown 2}{} \\pending{}{shown 3}}\n")
        # A switch that another switch implies.
        self.assertEqual(
            strip("\\ranset{Key}{on}{}\\ranset{Fleet}{off}{}\\ranimply{Key}{Fleet}\n\\notran{Fleet}{gone}\\cond{Fleet}{shown}{gone}\n"),
            "\\ranset{Key}{on}{}\\ranset{Fleet}{off}{}\\ranimply{Key}{Fleet}\n\\notran{Fleet}{}\\cond{Fleet}{shown}{}\n")
        # A call whose switch is an argument of a definition stays as it is.
        text = "\\ranset{Map}{off}{}\n\\newcommand{\\both}[1]{\\cond{#1}{a}{b}}\n\\both{Map}\n"
        self.assertEqual(strip(text), text)

    def test_strip_takes_the_dead_branch_of_a_fixed_conditional(self) -> None:
        strip = lambda text: self.script.strip(text, check=False)
        self.assertEqual(
            strip("\\newif\\ifearlierall\n\\newif\\ifarxiv\n"
                  "A\\ifearlierall gone \\ifx a b c\\else d\\fi\\else shown\\fi B\\ifarxiv shown\\else gone\\fi\n"),
            "\\newif\\ifearlierall\n\\newif\\ifarxiv\nA\\ifearlierall\\else shown\\fi B\\ifarxiv shown\\else\\fi\n")
        # A conditional that the strip has no state for keeps both branches.
        text = "\\newif\\ifkstrict\n\\ifkstrict a\\else b\\fi \\ifnum 1>0 c\\else d\\fi\n"
        self.assertEqual(strip(text), text)
        with self.assertRaises(SystemExit):
            strip("\\newif\\ifarxiv\n\\ifarxiv a\\else b\n")

    def test_strip_takes_what_only_stripped_text_used(self) -> None:
        strip = lambda text: self.script.strip(text, check=False)
        # \pcol prints its argument only where the entry has rows; \gone is called from no place.
        self.assertEqual(
            strip("\\ranset{NoAws}{on}{}\n\\kentryprobe{Limit}{a}{b}\n"
                  "\\newcommand{\\pcol}[1]{\\kpilot{Limit}{& #1}{}}\n\\newcommand{\\gone}{a sentence}\nx \\pcol{[n]} y\n"),
            "\\ranset{NoAws}{on}{}\n\\kentryprobe{Limit}{a}{b}\n"
            "\\newcommand{\\pcol}[1]{\\kpilot{Limit}{}{}}\n\\newcommand{\\gone}{}\nx \\pcol{} y\n")

    def test_strip_keeps_a_macro_that_is_called_by_a_built_name(self) -> None:
        strip = lambda text: self.script.strip(text, check=False)
        # \marka has no call of its own name: \series builds the name with \csname.
        text = ("\\newcommand{\\marka}[1]{a mark at #1}\n"
                "\\newcommand{\\series}[1]{\\csname mark#1\\endcsname{x}}\n\\series{a}\n")
        self.assertEqual(strip(text), text)
        # A name that is built from an argument alone can be any name: no body goes.
        text = "\\newcommand{\\gone}{a sentence}\n\\newcommand{\\call}[1]{\\csname #1\\endcsname}\n\\call{gone}\n"
        self.assertEqual(strip(text), text)

    def test_strip_takes_an_input_file_inside_a_branch_that_does_not_print(self) -> None:
        # The section's conditionals need the \newif lines of main.tex to be read as conditionals.
        main = (PAPER / "main.tex").read_text(encoding="utf-8") + (PAPER / "experiments.tex").read_text(encoding="utf-8")
        switches = sorted(set(re.findall(r"\\newif\\if[A-Za-z]+", main)))
        self.assertGreater(len(switches), 5)
        head = "".join(line + "\n" for line in switches)
        lines = self.script.flat(["\\ranset{Map}{off}{}", "\\cond{Map}{\\centering\\input{sections/8-conclusion}}{shown}"])
        self.assertGreater(len(lines), 2)
        self.assertEqual(self.script.strip(head + "\n".join(lines) + "\n", check=False),
                         head + "\\ranset{Map}{off}{}\n\\cond{Map}{}{shown}\n")

    def test_strip_stops_when_a_switch_line_is_not_the_known_one(self) -> None:
        with self.assertRaises(SystemExit):
            self.script.strip("\\def\\buildvariant{arxiv}\n\\def\\draftmode{off}\n")
        full = self.script.strip  # the tracked file has lost the dead branches of the switch lines
        with self.assertRaises(SystemExit):
            full(self.tracked)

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
