# IEEE version of the paper

This folder holds the paper in the IEEEtran conference class. It started as a
port of `paper/main.tex` (acmart) with the same text. The text has changed
since then: see "What changed against paper/main.tex" below.

## Build

You need Docker and `python3` (standard library only). Nothing else: the
recipe for the TeX image is `Dockerfile` in this folder.

```
./build.sh            # the 11-page text with the author block: main.pdf
./build.sh anon       # the same text for double-blind review: main-anon.pdf
./build.sh arxiv      # the longer version with the appendices: main-arxiv.pdf
./build.sh all        # all three
```

There is one source and three builds. `main.tex` holds the preamble, the
title macro `\papertitle`, the author block and one `\input` line for each
file under `sections/`. `build.sh` passes the variant to LaTeX as
`\buildvariant`:

| Variant | Output | Differs from the default in |
|---|---|---|
| `icdcs` (default) | `main.pdf` | nothing |
| `anon` | `main-anon.pdf` | no author block; `\repolink` prints no repository |
| `arxiv` | `main-arxiv.pdf` | adds `sections/appendix-*.tex` and the text inside `\arxivonly{...}` |

Sections: `0-abstract`, `1-introduction`, `2-floor` (the kernel-memory
floor), `3-design`, `4-implementation`, `5-evaluation`, `6-threats`,
`7-related-work`, `8-conclusion`, `9-ai-disclosure`, and for the arXiv version
`appendix-a` (formulas) and `appendix-b` (the related-work comparison table).
A section that waits for a run carries a `\draftnote` that names the
experiment. The evaluation of the earlier draft, with its tables and figures 2
to 5, is not in these builds; it is in the history of this folder.

The script:

1. builds the image `copack-paper-tex` from `./Dockerfile` if it does not
   exist yet (a few minutes, once; it downloads packages from CTAN);
2. runs pdflatex, bibtex, pdflatex and pdflatex in the image and writes
   the PDF here;
3. stops on the first LaTeX error, and fails if a reference or a citation is
   undefined or if BibTeX prints a warning or an error;
4. runs `check_sources.py` and prints its counts. It fails if a number has no
   source and no pending mark, if a `\cite` key has no entry in
   `references.bib`, or if an entry is never cited.

The full output of every pass is in `build.log`.

## Bibliography

`references.bib` holds the entries that the paper cites, and no others. Do not
edit it by hand. It is written by a script from the merged bibliography, a
file with one entry per work in which each entry was checked at its source.
The merged file is kept outside this folder.

```
python3 make_bib.py <merged.bib>            # write references.bib again
python3 make_bib.py --verify <merged.bib>   # compare, entry by entry
MERGED_BIB=<merged.bib> ./build.sh          # build, then the same comparison
```

`make_bib.py` reads the `\cite` keys of `main.tex` and of every file it
reads with `\input`, and cuts each entry out of the merged file byte for
byte. `--verify` prints the SHA-256 of each entry in both files and fails on
any difference. To cite a new work: add the `\cite`, then run `make_bib.py`.
To drop one: remove the `\cite`, then run it again.

`python3 -B test_bib_tools.py -v` runs the tests of the key and entry parsing.

### The image

| Part | Value |
|---|---|
| Base | `texlive/texlive` (public image of the Island of TeX project), scheme small, TeX Live 2026 |
| Pin | by digest, in the `TEXLIVE_IMAGE` argument of `Dockerfile` |
| Added with `tlmgr` | `ieeetran cite booktabs microtype xcolor psnfss times helvetic courier collection-fontsrecommended` |
| Class and style files | `IEEEtran.cls` and `IEEEtran.bst` come from the image; this folder carries no copies |

Limits of the pin, stated plainly:

- The base image is fixed by its digest. The packages that `tlmgr` adds come
  from the current CTAN mirror, so two image builds on different days can
  differ in package versions inside TeX Live 2026.
- When TeX Live 2027 is released, `tlmgr` in this base will refuse the new
  repository. Then either set the build argument `TLMGR_REPO` to the frozen
  2026 repository (the `tlnet-final` folder of a TeX Live historic archive),
  or move `TEXLIVE_IMAGE` to a newer digest.
- To use an image you already have, run `PAPER_TEX_IMAGE=<name> ./build.sh`.
  Any TeX Live image with the packages above works.

### What is tracked

`main.tex`, `sections/*.tex`, `references.bib`, `figures/*.pdf`,
`Dockerfile`, `build.sh`, `check_sources.py`, `make_bib.py`, `bibkeys.py`,
`test_bib_tools.py`, `BUILD.md` and `.gitignore`. Build outputs (`main*.pdf`,
`*.aux`, `*.bbl`, `*.blg`, `*.log`, `*.out`) are in `.gitignore` and are never
committed.

## Draft status marks and the source check

The draft says which of its numbers are open:

- `\pending{<claim id>}{<text>}` prints `<text>` in colour, followed by the
  claim id. It marks a number that no results file backs today, or a claim
  that is wrong as written. Ids are rows of the claims tables of the two
  audits of the draft: `M<n>` memory side, `I<n>` inference side. `P<n>` is
  item n of the must-not-claim list of the positioning memo, used where no
  audit row fits. A mark in the body names the experiment that settles it,
  as `<claim id>; <experiment ids>`. `RW<n>` are
  the open statements of the Related Work draft; they are written
  `RW<n>; <experiment ids>`, with the ids of the experiment plan.
- `\draftnote{<text>}` prints a one-line note about a whole section. No
  section uses it now. Related Work was checked against the cited papers; a
  `% check: S<n>` comment beside each statement names its row in that check.
- `\pendingnote{<claim id>}{<note>}` prints a one-line note that names the
  experiment that settles the claim.
- Every other number has a source. Each block of `main.tex` (a paragraph, a
  table, a figure, an equation) ends with comment lines
  `% src: <where> :: <values>`. `<where>` is `results/<file>` for a measured
  number, `code:<path>` for a design constant, a setting or a line count,
  `derived` for arithmetic on sourced numbers, or `cited:<key>` for a number
  that a cited work reports.
- `related-work.tex` also keeps the comments of its draft, `% src: <survey
  file>:<line>` with no `::`. They name working notes that are not in this
  repository, and the check ignores them.
- A number that was cut is recorded as `% cut: <reason> :: <values>`.

`python3 check_sources.py` counts the numbers of each kind and exits 1 if a
number has neither a source nor a pending mark, or if a named file does not
exist. Its limits: it matches a number to a source by value inside one block;
it skips text in `\texttt` (identifiers, file names, versions) and the notes;
it does not open the results files, so it shows that each number names a
source, not that the value is right.

When a rerun backs a marked claim, replace the `\pending` with the new text
and add its `% src:` line. When none is left, remove the macros and the legend
under the abstract.

## What changed against paper/main.tex

Layout (the port):

| Part | paper/ (acmart) | paper-ieee/ (IEEEtran) |
|---|---|---|
| Class | `acmart`, `sigconf,nonacm,10pt` | `IEEEtran`, `conference` |
| Title block | `\author`, `\affiliation`, `\email` before `\begin{document}`, `\maketitle` after the abstract | `\IEEEauthorblockN` and `\IEEEauthorblockA` with the same name, affiliation and e-mail; `\maketitle` before the abstract |
| Citations | natbib (loaded by acmart), `ACM-Reference-Format.bst` | `cite` package, `IEEEtran.bst`, numbered references |
| Table I | single column | scaled to the column width with `\resizebox` |
| Table III | `table*` | scaled to the text width with `\resizebox` |
| Two `f` clamp functions after Eq. 2 | one display line | two lines in `gather*`, so they fit one column |

Text (after the port; `git log -- paper-ieee/main.tex` has one commit for each):

| Change | What |
|---|---|
| Numbers | Six values corrected against the results files; numbers with no results file cut or marked `\pending`; a `% src:` comment for every other number |
| Claims | Claims that the code or the results do not support as written are marked `\pending`, each with a note that names the experiment |
| Names | The priority rule is a deadline rule with a capped size term (the figures still say "VFT"); `auto_belady` is a phase-conditioned next-use heuristic; `cache_salt` is per-agent cache salting, a mitigation |
| Limitations | A paragraph on the shared engine process and what the salt does not cover |
| AI use | A "Use of AI Disclosure" section, as a draft for the authors to complete |
| Bibliography | New keys; `references.bib` is the cited subset of the merged, source-checked bibliography (all 17 upstream entries changed) |
| Related Work | Replaced by `sections/7-related-work.tex`, written from literature surveys, then corrected against the cited papers. Its comparison table is `sections/appendix-b.tex` |
| Structure | One file per section, three builds, a new section order; the earlier evaluation and its floats removed until the new runs land |

Not changed: the title, the thesis of the abstract, the framing of the
introduction, and the figure files, which are byte copies of `paper/figures/`.

The paper carries no copyright notice, no conference name and nothing that
claims publication.

## Known issues

- Upstream has no keyword list, so there is no `IEEEkeywords` block.
- The abstract has two paragraphs and carries draft notes. IEEE abstracts are
  one paragraph.
- The figures still use the name "VFT" for the priority rule.
- Related Work writes "CoPack"; the other sections write "CoPack-Agents".
- The draft is longer than an 11-page venue limit that counts references
  (see the page count that `build.sh` prints). The draft marks and notes add
  length.
- Table III is about 72 pt wider than the text at its natural size. The scaled
  table has very small type.
- One overfull line of 4.7 pt in Section III-B (the paragraph that starts
  "Inside vLLM 0.35.0").
- Many underfull lines in the narrow column, caused by long `\texttt` names
  that cannot break.
- Two hyperref warnings: `\texttt` in section titles is not allowed in PDF
  bookmarks. The bookmarks drop the formatting.
- `\mathbb{1}` in Eq. 3 uses the AMS blackboard font, which has no digit 1.
  This is the same as upstream.
- The figure PDFs embed Helvetica Neue and Arial subsets from the tool that
  drew them.
- `paper/main.tex` itself does not build in this image, which has no
  `acmart.cls`.
