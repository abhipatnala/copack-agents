#!/usr/bin/env python3
"""Check that every number in the paper has a named source or a pending mark.

The paper is main.tex and every file it reads with \\input (related-work.tex).

Rules that the text follows:

* A block is a run of lines with no blank line in it (a paragraph, a table,
  a figure, an equation, a list).
* A block that prints numbers ends with comment lines of the form
      % src: <where> :: <value>; <value>; ...
  <where> is one of
      results/<file>   a results file in this repo (a measured number)
      code:<path>      a file in this repo (a design constant, a setting,
                       a workload parameter or a line count; not a measurement).
                       A path under analysis/ is checked only in a tree that
                       holds that folder
      derived          arithmetic on numbers that have a source in the paper
      cited:<key>      a number that another work reports, quoted with a
                       citation; <key> is an entry of references.bib
      pilot:<file>     a setting or a label of the rows of a pilot run (a swap
                       size, a limit, a count that the run was given), in
                       results/aws-pilots/<file>. Never a measured value: the
                       text prints each of those as a macro of the pilots'
                       numbers file, \\pv{<name>}, and so holds no digit for
                       it. The file is checked in a tree that holds
                       results/aws-pilots/.
* A number with no source is wrapped in \\pending{<id>}{<text>}. <id> is a
  claim id, or "<claim ids>; <experiment ids>", or "<claim ids>; <experiment
  ids>; <basis>", where <basis> says what a working number rests on today
  (for example "table S1, one run"). C-<name> is a row of the claims table of
  the experiment plan. Claim ids: M<n> and I<n> are
  rows of the claims tables of the memory and inference audits; P<n> is item
  n of the must-not-claim list of the positioning memo; RW<n> are the open
  statements of the Related Work draft.
* A number that was cut from the text is recorded as
      % cut: <claim id or reason> :: <value>; ...
* A comment that starts with "% src:" but has no "::" is a free-form note
  (the Related Work draft uses these for its survey sources). It is ignored.

The script prints the counts and exits 1 if a number has neither a source nor
a pending mark, or if a named file or key does not exist.

It also compares the \\cite keys of the text with references.bib and exits 1
if a cited key has no entry or an entry is never cited. A key in a TeX comment
is not a citation. Not handled: \\nocite{*} (reported as a problem), keys that
a macro builds, \\include, and crossref fields between entries.

Not counted as numbers: text inside \\texttt (identifiers, file names, versions),
labels, references, citations, layout arguments, the draft notes, and the
names in EXEMPT below. A number is matched to a source by value within its
block, so two equal values in one block share one source line. The script
does not open the results files or the cited works: it checks that each
number names a source, not that the value is right.

Usage: python3 check_sources.py [--list]      (standard library only)
"""
import os
import re
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation

from bibkeys import bib_entries, cite_keys, strip_comment, tex_lines

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# Names and versions that hold digits but are not quantities.
EXEMPT = [
    r"Python[~ ]?3\.\d+\+?", r"Qwen2\.5", r"Linux~?7\.0", r"\bC11\b", r"cgroup~?v2", r"\bL4\b",
    r"Turn-0", r"Stage~?0b", r"\bQ[1-4]\b", r"\(\d\)~", r"\d+\\text\{B\}",
    r"\b14B\b", r"\b7B\b", r"\bFP16\b", r"RAID-0", r"SHA-256", r"HMAC-SHA256",
    r"\bp50\b", r"\bp95\b", r"Shrt95", r"Hvy95", r"t_0", r"\\mathbb\{1\}",
    r"\bT4\b", r"\bT5\b", r"\\S\b",
    r"\b[AHB]\d{3}\b",  # GPU model names: A100, H100, B200
    r"\bE2B\b",         # a product name
]
# Commands whose arguments are layout, labels, identifiers or draft notes.
STRIP_ALL = (r"\\(?:label|ref|cite|bibliographystyle|bibliography|includegraphics"
             r"|begin|end|texttt|pendingnote|draftnote)")
NUM = re.compile(r"\d+(?:\.\d+)?")
SRC = re.compile(r"%\s*(src|cut):\s*(.*?)\s*::\s*(.*)$")


def norm(tok):
    try:
        d = Decimal(tok).normalize()
    except InvalidOperation:
        return tok
    return format(d, "f")


def take_group(s, i):
    """s[i] is '{'. Return (content, index after the matching '}')."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def strip_command(s, name_re, nargs):
    """Remove \\name[opt]{arg}... (nargs brace groups; all groups if None)."""
    out, pos = [], 0
    for m in re.finditer(name_re, s):
        if m.start() < pos:
            continue
        out.append(s[pos:m.start()])
        i = m.end()
        while i < len(s) and s[i] == "[":
            i = s.index("]", i) + 1
        n = 0
        while i < len(s) and s[i] == "{" and (nargs is None or n < nargs):
            _, i = take_group(s, i)
            n += 1
        out.append(" ")
        pos = i
    out.append(s[pos:])
    return "".join(out)


def split_pending(s):
    """Return (text without \\pending marks, list of (id, body))."""
    marks, out, pos = [], [], 0
    for m in re.finditer(r"\\pending(?:block)?(?=\{)", s):
        if m.start() < pos:
            continue
        out.append(s[pos:m.start()])
        cid, i = take_group(s, m.end())
        body, i = take_group(s, i)
        marks.append((cid, body))
        pos = i
    out.append(s[pos:])
    return "".join(out), marks


def numbers(s):
    s = strip_command(s, STRIP_ALL, None)
    s = strip_command(s, r"\\(?:setlength|resizebox)", 2)
    s = strip_command(s, r"\\multicolumn", 2)
    s = re.sub(r"\[[tbhp!]+\]", " ", s)
    for pat in EXEMPT:
        s = re.sub(pat, " ", s)
    s = s.replace("{,}", "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return [norm(t) for t in NUM.findall(s)]


def id_order(cid):
    m = re.match(r"([A-Za-z]+)(\d+)", cid)
    return (m.group(1), int(m.group(2))) if m else (cid, 0)


def cite_check(lines, bib):
    """Compare the \\cite keys of the text with the entries of the .bib file.

    Returns (cited keys, problems). A problem is a cited key with no entry, or
    an entry that no \\cite names. Keys in TeX comments do not count as cited.
    Keys are compared exactly; a key that differs from an entry only in case
    is reported as missing, with the entry named.
    """
    cited = cite_keys(lines)
    lower = {k.lower(): k for k in bib}
    problems = []
    for k in cited:
        if k == "*":
            problems.append("\\nocite{*} cites every entry; name the keys instead")
        elif k not in bib:
            near = lower.get(k.lower())
            problems.append("cited key %s has no entry in references.bib%s"
                            % (k, " (entry %s differs only in case)" % near if near else ""))
    used = set(cited)
    for k in bib:
        if k not in used:
            problems.append("entry %s of references.bib is never cited" % k)
    return cited, problems


def body_lines(lines=None):
    """The lines between \\begin{document} and the bibliography, inputs expanded."""
    lines = lines or tex_lines(os.path.join(HERE, "main.tex"))
    start = next(i for i, l in enumerate(lines) if l[2].startswith(r"\begin{document}"))
    end = next(i for i, l in enumerate(lines) if l[2].startswith(r"\bibliographystyle"))
    return lines[start + 1:end]


def main():
    show = "--list" in sys.argv
    all_lines = tex_lines(os.path.join(HERE, "main.tex"))
    blocks, cur = [], []
    for item in body_lines(all_lines):
        if item[2].strip() == "":
            if cur:
                blocks.append(cur)
            cur = []
        else:
            cur.append(item)
    if cur:
        blocks.append(cur)

    bib = bib_entries(open(os.path.join(HERE, "references.bib"), "rb").read())
    counts, bad, missing = Counter(), [], set()
    pend_marks, pend_exps, pend_basis = Counter(), Counter(), Counter()
    pend_total, pend_nums, cut_nums = 0, 0, 0
    files = Counter()
    for block in blocks:
        text, src = [], []
        for name, no, line in block:
            st = line.strip()
            m = SRC.match(st)
            if m:
                vals = [norm(v.strip().lstrip("+-")) for v in m.group(3).split(";") if v.strip()]
                if m.group(1) == "cut":
                    cut_nums += len(vals)
                    continue
                where = m.group(2)
                if where.startswith("results/"):
                    cat, path = "results", where.split()[0]
                elif where.startswith("code:"):
                    cat, path = "code", where[5:].split()[0]
                elif where.startswith("derived"):
                    cat, path = "derived", None
                elif where.startswith("cited:"):
                    cat, path = "cited", None
                    key = where[6:].split()[0]
                    if key not in bib:
                        bad.append((name, no, "cited:%s is not an entry of references.bib" % key))
                        continue
                elif where.startswith("pilot:"):
                    cat, path = "pilot", None
                    pfile = os.path.join("results", "aws-pilots", where[6:].split()[0])
                    if (os.path.isdir(os.path.join(REPO, "results", "aws-pilots"))
                            and not os.path.exists(os.path.join(REPO, pfile))):
                        missing.add(pfile)
                else:
                    bad.append((name, no, "unknown source kind: " + where))
                    continue
                # The analysis is not on every branch that holds the paper. A
                # source under analysis/ is checked in a tree that holds it.
                if (path and path.startswith("analysis/")
                        and not os.path.isdir(os.path.join(REPO, "analysis"))):
                    path = None
                if path and not os.path.exists(os.path.join(REPO, path)):
                    missing.add(path)
                src.append((cat, path, set(vals)))
            elif st.startswith("%"):
                continue
            else:
                text.append((name, no, strip_comment(line)))
        body = " ".join(t for _, _, t in text)
        body, marks = split_pending(body)
        for cid, inner in marks:
            # "<claim ids>; <experiment ids>; <basis>": the last two are optional.
            parts = [p.strip() for p in cid.split(";")]
            for c in parts[0].split(","):
                if c.strip():
                    pend_marks[c.strip()] += 1
            for e in (parts[1].split(",") if len(parts) > 1 else []):
                if e.strip():
                    pend_exps[e.strip()] += 1
            if len(parts) > 2:
                pend_basis[parts[2]] += 1
            pend_total += 1
            pend_nums += len(numbers(inner))
        first = text[0][:2] if text else block[0][:2]
        for tok in numbers(body):
            for cat, path, vals in src:
                if tok in vals:
                    counts[cat] += 1
                    if path:
                        files[path] += 1
                    break
            else:
                bad.append(first + ("number %s has no source in the block that starts here" % tok,))

    backed = sum(counts.values())
    print("numbers with a source:           %d" % backed)
    print("  results file (measured):       %d" % counts["results"])
    print("  code (constant, setting):      %d" % counts["code"])
    print("  derived (arithmetic):          %d" % counts["derived"])
    print("  cited work (quoted, not ours): %d" % counts["cited"])
    print("  pilot rows (setting, label):   %d" % counts["pilot"])
    print("pending marks:                   %d" % pend_total)
    print("  numbers inside pending marks:  %d" % pend_nums)
    print("  claim ids: " + ", ".join(
        "%s x%d" % kv for kv in sorted(pend_marks.items(), key=lambda kv: id_order(kv[0]))))
    print("  experiment ids named: " + (", ".join(sorted(pend_exps)) or "none"))
    print("  working numbers rest on: " + (", ".join(
        "%s x%d" % kv for kv in sorted(pend_basis.items())) or "none"))
    print("numbers cut (from % cut: lines): " + str(cut_nums))
    print("numbers with no source and no pending mark: %d" % sum(
        1 for b in bad if b[2].startswith("number")))
    cited, cite_problems = cite_check(all_lines, bib)
    print("citation keys in the text:       %d" % len(cited))
    print("entries in references.bib:       %d" % len(bib))
    print("cited keys with no entry:        %d" % sum(
        1 for p in cite_problems if p.startswith("cited key")))
    print("entries that are never cited:    %d" % sum(
        1 for p in cite_problems if p.startswith("entry")))
    if show:
        for path, n in sorted(files.items()):
            print("  %4d  %s" % (n, path))
    for name, no, why in bad:
        print("%s:%d: %s" % (name, no, why))
    for path in sorted(missing):
        print("missing file: " + path)
    for p in cite_problems:
        print("references: " + p)
    return 1 if bad or missing or cite_problems else 0


if __name__ == "__main__":
    sys.exit(main())
