#!/usr/bin/env python3
"""Write references.bib: the entries that main.tex cites, and no others, each
copied byte for byte from the merged bibliography.

    python3 make_bib.py <merged.bib>            write references.bib
    python3 make_bib.py --verify <merged.bib>   compare references.bib with the
                                                merged file, entry by entry

The merged bibliography (one entry per work, each checked at its source) is
kept outside this folder. This script never changes an entry: it cuts each one
out from its '@' to its closing brace. --verify prints one line per cited key
with the SHA-256 of the entry in both files and exits 1 if a cited key has no
entry, if an entry differs by one byte, or if references.bib holds an entry
that main.tex does not cite. Standard library only.
"""
import hashlib
import os
import sys

from bibkeys import bib_entries, cite_keys, tex_lines

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "references.bib")
HEADER = (
    b"% references.bib: the entries that main.tex cites, and no others.\n"
    b"% Written by make_bib.py. Each entry is a byte-for-byte copy of the entry in\n"
    b"% the merged, source-checked bibliography. Do not edit an entry here: change\n"
    b"% the merged file and run make_bib.py again. x-* fields are ignored by BibTeX.\n"
)


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def main(argv):
    verify = "--verify" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        print(__doc__)
        return 2
    merged = bib_entries(open(paths[0], "rb").read())
    cited = cite_keys(tex_lines(os.path.join(HERE, "main.tex")))
    missing = [k for k in cited if k not in merged]

    if not verify:
        if missing:
            print("no entry in the merged file for: " + ", ".join(missing))
            return 1
        wanted = set(cited)
        body = b"\n\n".join(e for k, e in merged.items() if k in wanted)
        with open(OUT, "wb") as fh:
            fh.write(HEADER + b"\n" + body + b"\n")
        print("wrote references.bib: %d entries of the %d in the merged file" % (len(cited), len(merged)))
        return 0

    local = bib_entries(open(OUT, "rb").read())
    bad = 0
    for k in cited:
        a, b = merged.get(k), local.get(k)
        if a is None or b is None:
            state = "MISSING in " + ("the merged file" if a is None else "references.bib")
        elif a == b:
            state = "identical"
        else:
            state = "DIFFERENT"
        bad += state != "identical"
        print("%-52s merged %s  local %s  %5s bytes  %s" % (
            k, sha(a) if a else "-" * 16, sha(b) if b else "-" * 16, len(a) if a else "-", state))
    extra = [k for k in local if k not in set(cited)]
    for k in extra:
        print("%-52s in references.bib but not cited" % k)
    print("cited keys: %d; identical to the merged file: %d; not identical or missing: %d; "
          "entries in references.bib that are not cited: %d"
          % (len(cited), len(cited) - bad, bad, len(extra)))
    return 1 if bad or extra else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
