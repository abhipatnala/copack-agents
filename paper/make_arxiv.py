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
  gives no space, as before.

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
    return "\n".join(out) + "\n"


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
