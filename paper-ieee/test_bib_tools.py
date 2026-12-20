#!/usr/bin/env python3
"""Tests for bibkeys.py and the citation check of check_sources.py.

    python3 -B test_bib_tools.py -v        (standard library only)

Each test is one of the cases that reach the same code as "a cited key must
have an entry, and every entry must be cited".
"""
import os
import tempfile
import unittest

from bibkeys import bib_entries, cite_keys, strip_comment, tex_lines
from check_sources import cite_check
from make_bib import split_x


def lines(text, name="t.tex"):
    return [(name, i, l) for i, l in enumerate(text.split("\n"), 1)]


BIB = (b"% a comment line with @notanentry text\n"
       b"@string{acm = {ACM}}\n\n"
       b"@comment{ignored2020,\n  title = {x},\n}\n\n"
       b"@inproceedings{abhyankar2024infercept,\n"
       b"  title = {{I}nfer{C}ept: a {KV} title with \\{ an escaped pair \\} and {nested {braces}}},\n"
       b"  url   = {https://example.org/@handle},\n"
       b"  note  = \"100% quoted {value}\",\n"
       b"}\n\n"
       b"@misc{luo2026agentix-nsdi,\n  title = {Agentix},\n}\n"
       b"@article(paren_key,\n  title = {In parentheses},\n)\n"
       b"@misc{last_entry, title = {No newline after the last brace}}")


class CiteKeys(unittest.TestCase):
    def test_key_cited_twice_is_listed_once(self):
        self.assertEqual(cite_keys(lines(r"A~\cite{a}. B~\cite{b,a}. C~\cite{a}.")), ["a", "b"])

    def test_key_in_a_comment_is_not_cited(self):
        text = "Text~\\cite{a}. % see also \\cite{b}\n% \\cite{c}\n%   wu2026tide belady1966study"
        self.assertEqual(cite_keys(lines(text)), ["a"])

    def test_percent_sign_is_not_a_comment(self):
        self.assertEqual(cite_keys(lines(r"reclaims 80\% of memory~\cite{a}")), ["a"])
        self.assertEqual(strip_comment(r"line break \\% then a comment \cite{b}"), "line break \\\\")

    def test_key_inside_a_table_cell(self):
        text = "\\begin{tabular}{ll}\nAmbar~\\cite{can2026ambar}\n  & \\raggedright x \\tabularnewline\n\\end{tabular}"
        self.assertEqual(cite_keys(lines(text)), ["can2026ambar"])

    def test_key_inside_another_macro_and_a_caption(self):
        text = r"\pending{RW1; E-1}{as in~\cite{a}} \caption{From~\cite{b}.}"
        self.assertEqual(cite_keys(lines(text)), ["a", "b"])

    def test_spaces_newline_and_optional_argument(self):
        text = "\\cite{a, b,\n  c} and \\cite[p.~3]{d} and \\nocite{e}"
        self.assertEqual(cite_keys(lines(text)), ["a", "b", "c", "d", "e"])

    def test_key_with_hyphen_underscore_colon(self):
        text = r"\cite{luo2026agentix-nsdi,megiddo2003arc_fast,rfc:1234}"
        self.assertEqual(cite_keys(lines(text)), ["luo2026agentix-nsdi", "megiddo2003arc_fast", "rfc:1234"])

    def test_cite_in_an_input_file(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "main.tex"), "w") as fh:
                fh.write("A~\\cite{a}\n% \\input{gone}\n\\input{part}\nB~\\cite{c}\n")
            with open(os.path.join(d, "part.tex"), "w") as fh:
                fh.write("P~\\cite{b}\n")
            got = tex_lines(os.path.join(d, "main.tex"))
            self.assertEqual(cite_keys(got), ["a", "b", "c"])
            self.assertIn(("part.tex", 1, "P~\\cite{b}"), got)


class BibEntries(unittest.TestCase):
    def test_entry_with_braces_in_its_title_is_cut_whole(self):
        e = bib_entries(BIB)
        entry = e["abhyankar2024infercept"]
        start = BIB.index(b"@inproceedings{abhyankar2024infercept")
        self.assertEqual(entry, BIB[start:start + len(entry)])
        self.assertTrue(entry.endswith(b"quoted {value}\",\n}"))
        self.assertEqual(entry.count(b"{"), entry.count(b"}"))

    def test_comment_string_and_inner_at_sign_are_not_entries(self):
        self.assertEqual(list(bib_entries(BIB)),
                         ["abhyankar2024infercept", "luo2026agentix-nsdi", "paren_key", "last_entry"])

    def test_parentheses_and_no_final_newline(self):
        e = bib_entries(BIB)
        self.assertTrue(e["paren_key"].endswith(b"\n)"))
        self.assertTrue(e["last_entry"].endswith(b"brace}}"))

    def test_crlf_line_ends_are_kept(self):
        data = b"@misc{a,\r\n  title = {T},\r\n}\r\n"
        self.assertEqual(bib_entries(data)["a"], b"@misc{a,\r\n  title = {T},\r\n}")

    def test_repeated_key_and_open_brace_are_errors(self):
        with self.assertRaises(ValueError):
            bib_entries(b"@misc{a, title={x}}\n@misc{A, title={y}}\n")
        with self.assertRaises(ValueError):
            bib_entries(b"@misc{a, title={x}\n")


class SplitX(unittest.TestCase):
    ENTRY = (b"@misc{a,\n"
             b"  title = {A {nested} title with x-ray = {no field}},\n"
             b"  x-read = {full},\n"
             b"  url   = {https://example.org/x-path},\n"
             b"  x-note = {two lines with {braces}\n"
             b"            and a second line},\n"
             b"  X-kept = {upper case is not an x- field},\n"
             b"  x-verified = {2026-12-18 OK https://example.org/},\n"
             b"}")

    def test_x_fields_leave_and_every_other_byte_stays(self):
        kept, cut = split_x(self.ENTRY)
        self.assertEqual(kept, b"@misc{a,\n"
                               b"  title = {A {nested} title with x-ray = {no field}},\n"
                               b"  url   = {https://example.org/x-path},\n"
                               b"  X-kept = {upper case is not an x- field},\n"
                               b"}")
        self.assertEqual(cut.count(b"x-"), 3)
        self.assertIn(b"and a second line},\n", cut)

    def test_entry_without_x_fields_is_unchanged(self):
        entry = b"@misc{a,\r\n  title = {x},\r\n}"
        self.assertEqual(split_x(entry), (entry, b""))

    def test_field_that_closes_the_entry_is_refused(self):
        with self.assertRaises(ValueError):
            split_x(b"@misc{a,\n  title = {x},\n  x-read = {full}}")
        with self.assertRaises(ValueError):
            split_x(b"@misc{a,\n  x-read = {full\n")


class CiteCheck(unittest.TestCase):
    def test_clean(self):
        bib = bib_entries(b"@misc{a, title={x}}\n@misc{b, title={y}}\n")
        cited, problems = cite_check(lines(r"\cite{a} \cite{b} \cite{a}"), bib)
        self.assertEqual((cited, problems), (["a", "b"], []))

    def test_cited_key_without_entry_fails(self):
        bib = bib_entries(b"@misc{a, title={x}}\n")
        _, problems = cite_check(lines(r"\cite{a,zzz}"), bib)
        self.assertEqual(problems, ["cited key zzz has no entry in references.bib"])

    def test_entry_never_cited_fails_also_when_only_a_comment_names_it(self):
        bib = bib_entries(b"@misc{a, title={x}}\n@misc{b, title={y}}\n")
        _, problems = cite_check(lines("\\cite{a}\n% \\cite{b}"), bib)
        self.assertEqual(problems, ["entry b of references.bib is never cited"])

    def test_case_differs(self):
        bib = bib_entries(b"@misc{Liu2026, title={x}}\n")
        _, problems = cite_check(lines(r"\cite{liu2026}"), bib)
        self.assertEqual(len(problems), 2)
        self.assertIn("differs only in case", problems[0])

    def test_nocite_star_is_reported(self):
        bib = bib_entries(b"@misc{a, title={x}}\n")
        _, problems = cite_check(lines(r"\cite{a}\nocite{*}"), bib)
        self.assertTrue(problems[0].startswith("\\nocite{*}"))


if __name__ == "__main__":
    unittest.main()
