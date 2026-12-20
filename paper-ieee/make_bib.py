#!/usr/bin/env python3
"""Write references.bib: the entries that main.tex cites, and no others, each
copied from the merged bibliography without its x- fields.

    python3 make_bib.py <merged.bib>            write references.bib
    python3 make_bib.py --verify <merged.bib>   compare references.bib with the
                                                merged file, entry by entry
    python3 make_bib.py --x-fields <merged.bib> print the x- fields of the cited
                                                entries (for a side file)

The merged bibliography (one entry per work, each checked at its source) is
kept outside this folder. Its x- fields (x-read, x-verified, x-note and the
like) are notes of that check. BibTeX ignores them, and they do not belong in
the published file, so this script leaves them out. It changes nothing else
of an entry: every other byte is copied. --verify prints one line per cited
key with the SHA-256 of the entry in both files and exits 1 if a cited key has
no entry, if an entry differs by one byte from the merged entry without its
x- fields, or if references.bib holds an entry that main.tex does not cite.
Standard library only.
"""
import hashlib
import os
import re
import sys

from bibkeys import bib_entries, cite_keys, tex_lines

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "references.bib")
HEADER = (
    b"% references.bib: the entries that main.tex cites, and no others.\n"
    b"% Written by make_bib.py. Each entry is a copy of the entry in the merged,\n"
    b"% source-checked bibliography, without its x- fields. Do not edit an entry\n"
    b"% here: change the merged file and run make_bib.py again.\n"
)
X_FIELD = re.compile(rb"^[ \t]*x-[A-Za-z0-9_-]*[ \t]*=")


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def split_x(entry):
    """Return (entry without its x- fields, the x- fields), both as bytes.

    An x- field starts on a line of its own and ends with the line on which
    its braces close. shortcut: a field that closes the entry on its own last
    line (as in 'x-a = {b}}') is refused; write the entry's closing brace on a
    line of its own in the merged file.
    """
    kept, cut, depth, inside = [], [], 0, False
    for line in entry.splitlines(keepends=True):
        if not inside and X_FIELD.match(line):
            inside, depth = True, 0
        if not inside:
            kept.append(line)
            continue
        cut.append(line)
        depth += line.count(b"{") - line.count(b"}")
        if depth < 0:
            raise ValueError("an x- field shares its line with the end of the entry: %r" % line)
        inside = depth > 0
    if inside:
        raise ValueError("an x- field does not close: %r" % cut[-1])
    return b"".join(kept), b"".join(cut)


def main(argv):
    verify = "--verify" in argv
    x_fields = "--x-fields" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        print(__doc__)
        return 2
    merged = bib_entries(open(paths[0], "rb").read())
    cited = cite_keys(tex_lines(os.path.join(HERE, "main.tex")))
    missing = [k for k in cited if k not in merged]

    if x_fields:
        for k in cited:
            if k in merged:
                sys.stdout.write("%s\n%s\n" % (k, split_x(merged[k])[1].decode("utf-8")))
        return 1 if missing else 0

    if not verify:
        if missing:
            print("no entry in the merged file for: " + ", ".join(missing))
            return 1
        wanted = set(cited)
        body = b"\n\n".join(split_x(e)[0] for k, e in merged.items() if k in wanted)
        with open(OUT, "wb") as fh:
            fh.write(HEADER + b"\n" + body + b"\n")
        print("wrote references.bib: %d entries of the %d in the merged file" % (len(cited), len(merged)))
        return 0

    local = bib_entries(open(OUT, "rb").read())
    bad = 0
    for k in cited:
        a, b = merged.get(k), local.get(k)
        if a is not None:
            a = split_x(a)[0]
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
    print("cited keys: %d; identical to the merged file without its x- fields: %d; "
          "not identical or missing: %d; entries in references.bib that are not cited: %d"
          % (len(cited), len(cited) - bad, bad, len(extra)))
    return 1 if bad or extra else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
