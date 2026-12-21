#!/usr/bin/env python3
"""Write the standalone TeX source of the tracked PDF into arxiv/.

    python3 make_arxiv.py            write arxiv/main.tex, and copy
                                     out/main-arxiv-final.bbl to arxiv/main.bbl
                                     if that build is there
    python3 make_arxiv.py --check    write nothing; exit 1 if arxiv/main.tex is
                                     not what this script writes, or if its
                                     \\cite keys and the \\bibitem keys of
                                     arxiv/main.bbl are not the same set

arxiv/main.tex is ONE file for a plain `pdflatex main.tex`. It is the arXiv
form of the paper without draft marks, the form that
`DRAFT=off ./build.sh arxiv` builds:

- its first line is \\pdfoutput=1, and the next two fix the form and the
  draft mode;
- every \\input is replaced by the file that it names;
- the pilots' and the simulator's numbers stand in the place where main.tex
  reads their files. They come from the same two analysis commands that
  build.sh runs on results/;
- the text of every comment is gone. A line that was only a comment is left
  out. A comment after code leaves its % sign, so that the end of the line
  gives no space, as before;
- text that this form does not print is gone, and the call that held it
  stays: the notes of the draft macros, the branch of a switch macro that
  is not taken, the dead branch of a conditional whose state is fixed here,
  the body of a macro that nothing calls any more, and an argument that its
  macro no longer uses. See "The strip" below. What stays without printing:
  the values of the two numbers files that no sentence reads, and the two
  error messages for a missing value;
- the macros and the colour whose names told of a state that this form
  does not have carry other names, by one fixed map. See "The names" below.
  So the third line of the file is \\def\\kshowmode{off}.

arxiv/main.bbl is the bibliography of that build, as BibTeX wrote it, so
that no BibTeX run is needed. This script does not run BibTeX: it copies
the file of the last `DRAFT=off ./build.sh arxiv`.

Standard library only. The output depends on the tree alone, not on the
time or on the host.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "arxiv")
OUT_TEX = os.path.join(OUT_DIR, "main.tex")
OUT_BBL = os.path.join(OUT_DIR, "main.bbl")
BUILT_BBL = os.path.join(HERE, "out", "main-arxiv-final.bbl")

HEAD = ["\\pdfoutput=1", "\\def\\buildvariant{arxiv}", "\\def\\draftmode{off}"]

# An \input whose argument is a plain file name. An argument that is a macro
# (the three numbers files of main.tex) is not matched.
INPUT = re.compile(r"\\input\{([^{}\\]+)\}")

# The places where main.tex reads a numbers file by a path that build.sh
# gives: the three lines of each, the analysis module that builds the file,
# its name, and the switch that says that the file was read.
NUMBERS = (
    ("\\ifx\\thepilotsfile\\empty\\else",
     "\\IfFileExists{\\thepilotsfile}{\\input{\\thepilotsfile}\\kpilotstrue}{",
     "analysis.pilots", "numbers_pilots.tex", "\\kpilotstrue"),
    ("\\ifx\\thesimfile\\empty\\else",
     "\\IfFileExists{\\thesimfile}{\\input{\\thesimfile}\\ksimtrue}{",
     "analysis.simstudy", "numbers_sim.tex", "\\ksimtrue"),
)


def die(msg):
    sys.exit("make_arxiv.py: " + msg)


def strip_comment(line):
    """The line without the text of its comment, or None for a line that is
    only a comment. A % after a backslash is a printed sign, not a comment."""
    i = 0
    while True:
        i = line.find("%", i)
        if i < 0:
            return line
        back = 0
        while i - back - 1 >= 0 and line[i - back - 1] == "\\":
            back += 1
        if back % 2 == 0:
            break
        i += 1
    code = line[:i]
    return None if not code.strip() else code + "%"


def read_lines(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().split("\n")
    except OSError as e:
        die("cannot read %s: %s" % (os.path.relpath(path, REPO), e.strerror))


def flat(lines, seen=()):
    """Lines with no comment text and with every \\input replaced."""
    out = []
    if lines and lines[-1] == "":
        lines = lines[:-1]
    for raw in lines:
        line = strip_comment(raw)
        if line is None:
            continue
        m = INPUT.search(line)
        if not m:
            out.append(line)
            continue
        name = m.group(1).strip()
        if not os.path.splitext(name)[1]:
            name += ".tex"
        path = os.path.normpath(os.path.join(HERE, name))
        if not path.startswith(HERE + os.sep):
            die("\\input{%s} names a file outside this folder" % m.group(1))
        if path in seen:
            die("\\input{%s} reads itself" % m.group(1))
        body = flat(read_lines(path), seen + (path,))
        if not body:
            die("\\input{%s} names an empty file" % m.group(1))
        # The words before the \input stay on the first line of the file. The
        # words after it get a line of their own: the file's last line may end
        # with a % sign.
        body[0] = line[:m.start()] + body[0]
        out.extend(body)
        rest = line[m.end():]
        if rest.strip():
            out.extend(flat([rest], seen))
    return out


def numbers():
    """The two numbers files, built as build.sh builds them."""
    texts = {}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:
        for _, _, module, name, _ in NUMBERS:
            run = subprocess.run(
                [sys.executable, "-B", "-m", module, "--results", "results", "--out", tmp],
                cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if run.returncode != 0:
                die("python -m %s failed:\n%s" % (module, run.stdout[-2000:]))
            texts[name] = read_lines(os.path.join(tmp, name))
    return texts


# ---------------------------------------------------------------------------
# The strip: the file keeps only what the arXiv form prints.
#
# Two kinds of text do not print in this form. The first is in a branch of a
# TeX conditional whose state is fixed here (\ifdraftmarks is false, \ifarxiv
# is true, and so on). The second is in an argument of a macro that prints
# one of its arguments and not the other (\cond, \kpilot, \knoaws, ...), or
# that prints an argument only with draft marks (\pending, \draftnote, ...).
# The strip takes that text out and keeps the call: `\cond{Map}{A}{B}` with
# the switch Map off becomes `\cond{Map}{}{B}`. TeX never expands the text
# that goes, so the pages do not change.
#
# Every state is worked out from the text, the way main.tex works it out with
# no numbers file. GUARD_LINES are the lines of main.tex that set a derived
# switch: if one of them is missing or a switch is set in another place, the
# script stops, because its picture of the switches would be wrong.

PRIMITIVE_IFS = frozenset((
    "if", "ifx", "ifnum", "ifdim", "ifcase", "ifcsname", "ifdefined", "ifodd",
    "ifcat", "ifmmode", "ifhmode", "ifvmode", "ifinner", "iftrue", "iffalse",
    "ifvoid", "ifhbox", "ifvbox", "ifeof", "iffontchar", "ifincsname",
    "ifpdfabsnum", "ifpdfabsdim", "ifpdfprimitive"))

TOKEN = re.compile(r"\\(?:[A-Za-z@]+|.)", re.S)

# The four pilot entries that \kallkonenotrun and \kform name.
ENTRIES = ("Swap", "Limit", "Park", "Reload")

GUARD_LINES = (
    "\\def\\buildvariant{arxiv}",
    "\\def\\draftmode{off}",
    "\\ifx\\thevariant\\variantarxiv \\arxivtrue \\fi",
    "\\ifx\\thevariant\\variantanon \\anontrue \\fi",
    "\\draftmarkstrue",
    "\\ifx\\thedraftmode\\draftmodeoff \\draftmarksfalse \\fi",
    "\\providecommand{\\numbersfile}{}",
    "\\providecommand{\\slotmode}{file}",
    "\\kpilotstrue",
    "\\ksimtrue",
    "\\ifarxiv \\roomytrue \\else \\ifran{Tight}{\\roomyfalse}{\\roomytrue}\\fi",
    "\\ifknumbers\\kallkonenotrun{}{\\kmixedtrue}\\fi",
    "\\kallkonenotrun{\\ifran{Any}{}{\\knoawstrue}}{}",
    "\\ifarxiv\\kmethodtrue\\fi \\ifknoaws\\kmethodtrue\\fi \\ifkmixed\\kmethodtrue\\fi",
    "\\ifnum\\numexpr0\\knoffsum{Swap,Limit,Park,Reload}\\relax>0 \\else\\kmethodfalse\\fi",
    "\\ifarxiv\\ksparetrue\\fi \\ifknoaws\\ksparetrue\\fi",
    "\\ifkspare\\ifkpilots\\ifcsname kentryoffSwap\\endcsname\\kswapplottrue\\fi\\fi\\fi",
    "\\ifarxiv\\kofflinetrue\\fi \\ifran{Gap}{\\kofflinetrue}{}",
    "\\ifkspare\\ifran{Kvorder}{}{\\ksimtabletrue}\\fi",
)

# The switches whose state the strip uses. Each may be set only in the guard
# lines (and \knumberstrue only in the one line that reads a numbers file).
GUARDED = ("arxiv", "anon", "draftmarks", "kpilots", "ksim", "roomy", "kmixed",
           "knoaws", "kmethod", "kspare", "kswapplot", "koffline", "ksimtable")

# \ifearlierall is false, or true when this line stands alone in the text.
EARLIER_ALL = "\\earlieralltrue"


def skip_space(text, pos):
    """The place after white space and after bare % signs at a line's end."""
    while True:
        while pos < len(text) and text[pos] in " \t\n":
            pos += 1
        if text.startswith("%\n", pos):
            pos += 2
            continue
        return pos


def group(text, pos):
    """text[pos] is an opening brace: the place after its closing brace."""
    depth = 0
    i = pos
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    die("a brace that opens in line %d does not close" % (text.count("\n", 0, pos) + 1))


def calls(text, name, nargs):
    """Every call of \\name with nargs braced arguments: a list of lists of
    (start, end), the place of each argument's text inside its braces."""
    found = []
    for m in re.finditer(r"\\" + name + r"(?![A-Za-z@])", text):
        pos = m.end()
        args = []
        for _ in range(nargs):
            pos = skip_space(text, pos)
            if pos >= len(text) or text[pos] != "{":
                break
            end = group(text, pos)
            args.append((pos + 1, end - 1))
            pos = end
        if len(args) == nargs:
            found.append(args)
    return found


def cut(text, ranges):
    """The text without the ranges. A range inside another one goes with it."""
    keep = []
    for start, end in sorted(set(ranges), key=lambda r: (r[0], -r[1])):
        if end <= start or (keep and start < keep[-1][1]):
            continue
        keep.append((start, end))
    for start, end in reversed(keep):
        text = text[:start] + text[end:]
    return text


def dead_branches(text, const):
    """The text of each branch that a conditional of `const` does not take.
    const maps a switch (without \\if) to True or False."""
    starters = PRIMITIVE_IFS | set(re.findall(r"\\newif\s*\\(if[A-Za-z@]+)", text))
    not_a_test = set()
    for m in re.finditer(r"\\newif\s*(\\if[A-Za-z@]+)", text):
        not_a_test.add(m.start(1))
    for m in re.finditer(r"\\let\s*(\\if[A-Za-z@]+)\s*=?\s*(\\if[A-Za-z@]+)", text):
        not_a_test.update((m.start(1), m.start(2)))
    stack = []
    dead = []
    for m in TOKEN.finditer(text):
        name = m.group(0)[1:]
        if name in starters and m.start() not in not_a_test:
            stack.append([name, m.end(), None])
        elif name == "else":
            if not stack:
                die("an \\else with no conditional in line %d" % (text.count("\n", 0, m.start()) + 1))
            if stack[-1][2] is None:
                stack[-1][2] = (m.start(), m.end())
        elif name == "fi":
            if not stack:
                die("a \\fi with no conditional in line %d" % (text.count("\n", 0, m.start()) + 1))
            name, after, alt = stack.pop()
            state = const.get(name[2:])
            if state is True and alt is not None:
                dead.append((alt[1], m.start()))
            elif state is False:
                dead.append((after, alt[0] if alt is not None else m.start()))
    if stack:
        die("the conditional \\%s does not end" % stack[-1][0])
    return [(a, b) for a, b in dead if text[a:b].strip()]


def switch_states(text):
    """(ran, off, nr): the state of each \\ranset switch after the \\ranimply
    lines, and the pilot entries without rows (\\kentryprobe with no numbers
    file: `off` always, `nr` when the switch NoAws is on)."""
    events = [(a[0][0], "set", a) for a in calls(text, "ranset", 3)]
    events += [(a[0][0], "imply", a) for a in calls(text, "ranimply", 2)]
    events += [(a[0][0], "entry", a) for a in calls(text, "kentryprobe", 3)]
    ran, off, nr = {}, set(), set()
    for _, kind, args in sorted(events):
        words = [text[a:b].strip() for a, b in args]
        if "#" in words[0] or "\\" in words[0]:
            continue
        if kind == "set":
            ran[words[0]] = words[1] == "on"
        elif kind == "imply":
            if ran.get(words[0]) and "#" not in words[1]:
                ran[words[1]] = True
        else:
            off.add(words[0])
            if ran.get("NoAws"):
                nr.add(words[0])
    return ran, off, nr


def hidden_arguments(text, const):
    """The text of each macro argument that this form does not print."""
    ran, off, nr = switch_states(text)
    noaws = const["knoaws"]
    hide = []

    def word(span):
        return text[span[0]:span[1]].strip()

    def plain(span):
        w = word(span)
        return w if w and "#" not in w and "\\" not in w else None

    def any_off(span):
        w = plain(span)
        return None if w is None else any(x.strip() in off for x in w.split(","))

    def take(name, nargs, pick):
        for args in calls(text, name, nargs):
            for i in pick(args) or ():
                if text[args[i][0]:args[i][1]].strip():
                    hide.append(args[i])

    def by_switch(at, on, not_on):
        def pick(args):
            name = plain(args[at])
            if name is None or name not in ran:
                return ()
            return on if ran[name] else not_on
        return pick

    def by_form(at, with_entry, without):
        def pick(args):
            state = any_off(args[at])
            if state is None:
                return ()
            return with_entry if state else without
        return pick

    # Draft marks are off: the notes and the ids never print.
    take("pending", 2, lambda a: (0,))
    take("pendingblock", 2, lambda a: (0,))
    take("pendingnote", 2, lambda a: (0, 1))
    take("draftnote", 1, lambda a: (0,))
    take("draftonly", 1, lambda a: (0,))
    take("ranset", 3, lambda a: (2,))
    # The switches of \ranset.
    take("ifran", 3, by_switch(0, (2,), (1,)))
    take("cond", 3, by_switch(0, (2,), (1,)))
    take("condneeds", 5, by_switch(0, (4,), (3,)))
    take("condslot", 2, by_switch(0, (), (1,)))
    take("condrowdef", 3, by_switch(1, (), (2,)))
    take("notran", 2, by_switch(0, (1,), ()))
    take("notrans", 2, by_switch(0, (1,), ()))
    take("limrow", 3, by_switch(0, (1, 2), ()))
    # No numbers file: no slot has a value, so no slot is marked "not run".
    for name in ("kifnotrun", "kifallnotrun", "kifanynotrun", "kifdef", "kifhas",
                 "kpartial", "krow", "kcell"):
        take(name, 4, lambda a: (2,))
    take("kqor", 3, lambda a: (2,))
    take("kqlacks", 3, lambda a: (2,))
    take("kmixed", 1, lambda a: () if const["kmixed"] else (0,))
    # The pilot entries.
    take("kpilot", 3, lambda a: () if plain(a[0]) is None else ((1,) if plain(a[0]) in nr else (2,)))
    take("kformof", 3, by_form(0, (1,), (2,)))
    take("kformneeds", 5, by_form(0, (3,), (4,)))
    take("kformneedstwo", 7, by_form(0, (5,), (6,)))
    take("kformsome", 6, by_form(0, (3, 4), (4, 5)))
    form = any(x in off for x in ENTRIES)
    take("kform", 2, lambda a: (0,) if form else (1,))
    take("kentrynotrun", 2, lambda a: () if plain(a[0]) is None or plain(a[0]) in nr else (1,))
    take("limentry", 3, lambda a: () if plain(a[0]) is None or plain(a[0]) in nr else (1, 2))
    take("limpilot", 3, lambda a: () if plain(a[0]) is None or plain(a[0]) in off else (1, 2))
    allnr = all(x in nr for x in ENTRIES)
    take("kallkonenotrun", 2, lambda a: (1,) if allnr else (0,))
    take("knoaws", 2, lambda a: (1,) if noaws else (0,))
    return hide


DEFINITION = re.compile(r"\\(?:newcommand|DeclareRobustCommand)\{\\([A-Za-z@]+)\}(?:\[\d\])?")
BUILT = re.compile(r"\\(?:csname\s*|@nameuse\{)([A-Za-z@]*)")


def built_names(text):
    """The first letters of each macro name that the text builds with \\csname
    (`\\csname mark#1\\endcsname` gives "mark"): a macro with such a name can
    be called with no call of its own name in the text. None when a name is
    built in a way that cannot be told from the text. \\kname builds the name
    of a slot's value, which starts with Num."""
    found = set()
    for m in BUILT.finditer(text):
        if m.group(1):
            found.add(m.group(1))
        elif text.startswith("\\kname{", m.end()):
            found.add("Num")
        else:
            return None
    return found


def unused_bodies(text):
    """The body of each macro that the text defines and no longer calls: its
    calls stood in text that the strip took out. A value of a numbers file
    (\\Num...) is read through \\csname and stays."""
    spans = []
    built = built_names(text)
    if built is None:
        return spans
    for m in DEFINITION.finditer(text):
        name = m.group(1)
        if name.startswith("Num") or m.end() >= len(text) or text[m.end()] != "{":
            continue
        if any(name.startswith(first) for first in built):
            continue
        if len(re.findall(r"\\" + name + r"(?![A-Za-z@])", text)) != 1:
            continue
        end = group(text, m.end())
        if text[m.end() + 1:end - 1].strip():
            spans.append((m.end() + 1, end - 1))
    return spans


ARGS = re.compile(r"\\(?:newcommand|DeclareRobustCommand)\{\\([A-Za-z@]+)\}\[(\d)\]")


def unused_arguments(text):
    """The text of each argument that the macro's body, as it now stands, does
    not use: `\\pcol{x}` when the body of \\pcol has lost its #1."""
    spans = []
    for m in ARGS.finditer(text):
        name, count = m.group(1), int(m.group(2))
        if m.end() >= len(text) or text[m.end()] != "{":
            continue
        body = text[m.end():group(text, m.end())]
        unused = [i for i in range(count) if "#%d" % (i + 1) not in body]
        if not unused:
            continue
        for args in calls(text, name, count):
            for i in unused:
                if text[args[i][0]:args[i][1]].strip():
                    spans.append(args[i])
    return spans


def guard(text):
    """Stop if main.tex sets a switch in a way that this script does not know."""
    lines = set(text.split("\n"))
    for line in GUARD_LINES:
        if line not in lines:
            die("main.tex has no line `%s`: the strip does not know how this switch is set" % line)
    known = "\n".join(GUARD_LINES)
    for name in GUARDED:
        for setter in ("\\%strue" % name, "\\%sfalse" % name):
            pattern = re.escape(setter) + r"(?![A-Za-z@])"
            if len(re.findall(pattern, text)) != len(re.findall(pattern, known)):
                die("main.tex sets %s in a place that the strip does not know" % setter)
    if len(re.findall(r"\\earlierall(?:true|false)(?![A-Za-z@])", text)) != (1 if EARLIER_ALL in lines else 0):
        die("main.tex sets \\ifearlierall in a place that the strip does not know")
    if len(re.findall(r"\\knumberstrue(?![A-Za-z@])", text)) != 1 or len(re.findall(r"\\numbersfile(?![A-Za-z@])", text)) != 2:
        die("main.tex reads a numbers file in a way that the strip does not know")
    stems = [text[a[1][0]:a[1][1]].split("\\")[0].strip() for a in calls(text, "kalias", 2)]
    stems = sorted(set(s for s in stems if s))
    if any(not s.startswith("Num") for s in stems):
        die("a slot's alias does not start with Num: the strip does not know which macros \\kname can call")
    for name in re.findall(r"\\newcommand\{\\(Num[A-Za-z]+)\}", text):
        if any(name.startswith(s) for s in stems):
            die("the file defines \\%s, a value of a slot: the strip is written for the form with no numbers file" % name)


def brace_depth(text):
    """Opening braces less closing braces, without \\{ and \\}."""
    return len(re.findall(r"(?<!\\)(?:\\\\)*\{", text)) - len(re.findall(r"(?<!\\)(?:\\\\)*\}", text))


def strip(text, check=True):
    """The text with nothing that this form does not print. With check=False
    the guard of main.tex's switch lines is left out: that is for a text that
    is stripped already, where those lines have lost their dead branches."""
    if check:
        guard(text)
    before = brace_depth(text)
    const = {"draftmarks": False, "arxiv": True, "anon": False, "knumbers": False,
             "kpilots": True, "ksim": True, "roomy": True,
             "earlierall": EARLIER_ALL in text.split("\n"),
             "kmixed": False, "kspare": True, "koffline": True}
    text = cut(text, dead_branches(text, const))
    ran, off, nr = switch_states(text)
    const.update(
        knoaws=all(x in nr for x in ENTRIES) and not ran.get("Any", False),
        kmethod=any(x in off for x in ENTRIES),
        kswapplot="Swap" in off,
        ksimtable=not ran.get("Kvorder", False))
    text = cut(text, dead_branches(text, const))
    text = cut(text, hidden_arguments(text, const))
    while True:
        spans = unused_bodies(text) or unused_arguments(text)
        if not spans:
            break
        text = cut(text, spans)
    if brace_depth(text) != before:
        die("the strip changed the balance of the braces by %d" % (brace_depth(text) - before))
    return text


# ---------------------------------------------------------------------------
# The names: in the written file no control word and no colour name tells of
# a state that the arXiv form does not have. After the strip these macros
# print their text alone, or nothing, and the switch behind them is fixed, so
# each gets a name for what it does here. The map is one to one, and a whole
# control word is renamed, never a part of one. \newif makes \kshowtrue and
# \kshowfalse from \ifkshow, as it made the old two from the old name.

RENAME = (
    ("pending", "kplain"),
    ("pendingblock", "kplainblock"),
    ("pendingnote", "kvoid"),
    ("pendinglegend", "kvoidpar"),
    ("draftnote", "kvoidline"),
    ("draftonly", "kvoidarg"),
    ("slottag", "kvoidname"),
    ("draftmode", "kshowmode"),
    ("thedraftmode", "thekshowmode"),
    ("draftmodeoff", "kshowmodeoff"),
    ("ifdraftmarks", "ifkshow"),
    ("draftmarkstrue", "kshowtrue"),
    ("draftmarksfalse", "kshowfalse"),
    ("kunset", "kbracket"),
    ("floatplaceholder", "kboxfloat"),
    ("wideplaceholder", "kboxwide"),
    ("colplaceholder", "kboxcol"),
)
RENAME_COLOURS = (("pendingcolor", "ktextcolor"),)


def colour_word(name):
    return re.compile(r"(?<![A-Za-z@\\])" + name + r"(?![A-Za-z@])")


def rename(text, back=False):
    """The text with each name of RENAME and RENAME_COLOURS replaced by its
    new name; with back=True the other way. Forward, the script stops when a
    new name is in the text already, or when the text builds a macro name
    with \\csname that could be an old or a new one."""
    words = dict((b, a) if back else (a, b) for a, b in RENAME)
    colours = [(b, a) if back else (a, b) for a, b in RENAME_COLOURS]
    if not back:
        have = set(m.group(0)[1:] for m in TOKEN.finditer(text))
        for old, new in words.items():
            if new in have:
                die("the text has \\%s already: the new name of \\%s would not be its own" % (new, old))
        for old, new in colours:
            if colour_word(new).search(text):
                die("the text has the word %s already: the new name of the colour %s would not be its own" % (new, old))
        built = built_names(text)
        if built is None:
            die("the text builds a macro name from an argument alone: the rename cannot tell whether it is a renamed one")
        for name in list(words) + list(words.values()):
            if any(name.startswith(first) for first in built):
                die("the text builds a name like \\%s with \\csname: a rename would break that call" % name)
    text = TOKEN.sub(lambda m: "\\" + words.get(m.group(0)[1:], m.group(0)[1:]), text)
    for old, new in colours:
        text = colour_word(old).sub(new, text)
    return text


def render():
    """The text of arxiv/main.tex."""
    lines = read_lines(os.path.join(HERE, "main.tex"))
    texts = numbers()
    for first, second, _, name, switch in NUMBERS:
        at = [i for i, line in enumerate(lines) if line == first]
        if len(at) != 1 or not lines[at[0] + 1].strip().startswith(second) or lines[at[0] + 2] != "\\fi":
            die("main.tex does not read %s in the three lines that this script knows" % name)
        body = [line for line in texts[name] if line != ""]
        lines[at[0]:at[0] + 3] = body + [switch]
    out = HEAD + flat(lines)
    left = [line for line in out if INPUT.search(line)]
    if left:
        die("an \\input is left: " + left[0][:80])
    return rename(strip("\n".join(out) + "\n"))


def keys(pattern, text):
    found = set()
    for group in re.findall(pattern, text):
        found.update(k.strip() for k in group.split(",") if k.strip())
    return found


def key_sets(tex, bbl):
    """The \\cite keys of the TeX text and the \\bibitem keys of the .bbl text."""
    return keys(r"\\cite\{([^{}]*)\}", tex), keys(r"\\bibitem\{([^{}]*)\}", bbl)


def main(argv):
    if argv not in ([], ["--check"]):
        die("usage: make_arxiv.py [--check]")
    text = render()
    if argv == ["--check"]:
        try:
            with open(OUT_TEX, encoding="utf-8") as fh:
                have = fh.read()
            with open(OUT_BBL, encoding="utf-8") as fh:
                bbl = fh.read()
        except OSError as e:
            die("cannot read %s" % e.filename)
        cited, items = key_sets(have, bbl)
        print("arxiv/main.tex: %s" % ("as this script writes it" if have == text else "DIFFERS from what this script writes"))
        print("cite keys: %d; bibitem keys: %d; only cited: %d; only in main.bbl: %d"
              % (len(cited), len(items), len(cited - items), len(items - cited)))
        return 0 if have == text and cited == items else 1
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote arxiv/main.tex: %d lines" % text.count("\n"))
    if os.path.exists(BUILT_BBL):
        with open(BUILT_BBL, "rb") as fh:
            data = fh.read()
        with open(OUT_BBL, "wb") as fh:
            fh.write(data)
        print("wrote arxiv/main.bbl: a copy of out/main-arxiv-final.bbl")
    else:
        print("arxiv/main.bbl is not written: out/main-arxiv-final.bbl is not there (run DRAFT=off ./build.sh arxiv first)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
