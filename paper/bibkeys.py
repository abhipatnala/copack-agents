#!/usr/bin/env python3
"""Shared helpers for make_bib.py and check_sources.py (standard library only).

tex_lines(path)    the lines of a .tex file with every \\input{...} expanded,
                   as (file name, line number, text)
strip_comment(s)   a TeX line without its comment (a \\% is not a comment)
cite_keys(lines)   the keys of every \\cite in the text, comments excluded,
                   in order of first use, each key once
bib_entries(data)  the entries of a .bib file as {key: bytes}, each entry cut
                   out byte for byte from its '@' to its closing brace
"""
import os
import re
from collections import OrderedDict

CITE = re.compile(r"\\(?:no)?cite[A-Za-z]*\*?\s*(?:\[[^\]]*\]\s*)*\{([^{}]*)\}")
INPUT = re.compile(r"^\s*\\input\{([^{}]+)\}\s*$")
ENTRY_START = re.compile(rb"^[ \t]*@([A-Za-z]+)[ \t]*([{(])", re.M)
NOT_ENTRIES = {b"comment", b"string", b"preamble"}


def strip_comment(line):
    """Cut a TeX comment. A % after an odd number of backslashes is a literal."""
    i = 0
    while True:
        i = line.find("%", i)
        if i < 0:
            return line
        back = 0
        while i - back - 1 >= 0 and line[i - back - 1] == "\\":
            back += 1
        if back % 2 == 0:
            return line[:i]
        i += 1


def tex_lines(path, _seen=None):
    seen = _seen or set()
    real = os.path.realpath(path)
    if real in seen:
        raise ValueError("\\input loop at " + path)
    seen.add(real)
    out = []
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as fh:
        for no, line in enumerate(fh.read().split("\n"), 1):
            m = INPUT.match(strip_comment(line))
            if m:
                sub = m.group(1)
                if not sub.endswith(".tex"):
                    sub += ".tex"
                out.extend(tex_lines(os.path.join(os.path.dirname(path), sub), seen))
            else:
                out.append((name, no, line))
    return out


def cite_keys(lines):
    text = "\n".join(strip_comment(l) for _, _, l in lines)
    keys = OrderedDict()
    for m in CITE.finditer(text):
        for key in m.group(1).split(","):
            key = key.strip()
            if key:
                keys.setdefault(key, None)
    return list(keys)


def bib_entries(data):
    """Return {key: entry bytes}. BibTeX balances braces by count alone, so
    this does the same: a brace in a title, escaped or not, is counted."""
    entries = OrderedDict()
    lower = set()
    pos = 0
    while True:
        m = ENTRY_START.search(data, pos)
        if not m:
            break
        start = data.index(b"@", m.start())
        opener = m.group(2)
        depth, i, end = 0, m.end() - 1, None
        while i < len(data):
            c = data[i:i + 1]
            if c == b"{":
                depth += 1
            elif c == b"}":
                depth -= 1
            if (opener == b"{" and depth == 0) or \
               (opener == b"(" and c == b")" and depth == 0 and i > m.end() - 1):
                end = i + 1
                break
            i += 1
        if end is None:
            raise ValueError("entry at byte %d has no closing brace" % start)
        if m.group(1).lower() not in NOT_ENTRIES:
            body = data[m.end():end]
            key = body.split(b",", 1)[0].strip().decode("utf-8")
            if not key or key.lower() in lower:
                raise ValueError("empty or repeated key %r at byte %d" % (key, start))
            lower.add(key.lower())
            entries[key] = data[start:end]
        pos = end
    return entries
