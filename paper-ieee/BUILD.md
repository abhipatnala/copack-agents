# IEEE version of the paper

This folder holds the paper in the IEEEtran conference class. It is a port of
`paper/main.tex` (acmart). The text, sections, tables, figures and references
are the same as in `paper/`. Only the layout changed.

## Build

You need Docker and a TeX Live image named `paper-tex` (TeX Live 2026, built
from `texlive/texlive:latest-small` with `ieeetran`, `booktabs`, `microtype`,
`xcolor`, `caption` and the Times fonts installed through `tlmgr`).

```
./build.sh
```

The script runs pdflatex, bibtex, pdflatex and pdflatex in the container and
writes `main.pdf` here. It stops on the first LaTeX error and then prints the
warnings of the last pass. The image already has `IEEEtran.cls` and
`IEEEtran.bst`, so this folder does not carry copies of them.

## What changed against paper/main.tex

| Part | paper/ (acmart) | paper-ieee/ (IEEEtran) |
|---|---|---|
| Class | `acmart`, `sigconf,nonacm,10pt` | `IEEEtran`, `conference` |
| Title block | `\author`, `\affiliation`, `\email` before `\begin{document}`, `\maketitle` after the abstract | `\IEEEauthorblockN` and `\IEEEauthorblockA` with the same name, affiliation and e-mail; `\maketitle` before the abstract |
| Citations | natbib (loaded by acmart), `ACM-Reference-Format.bst` | `cite` package, `IEEEtran.bst`, numbered references |
| Table I | single column | scaled to the column width with `\resizebox` |
| Table III | `table*` | scaled to the text width with `\resizebox` |
| Two `f` clamp functions after Eq. 2 | one display line | two lines in `gather*`, so they fit one column |

The files `references.bib` and `figures/*.pdf` are byte copies of the files in
`paper/`. No sentence of the text changed.

The port adds no copyright notice, no conference name and nothing that claims
publication.

## Known issues, left for the rewrite

- Upstream has no keyword list, so the port has no `IEEEkeywords` block.
- The abstract has two paragraphs. IEEE abstracts are one paragraph, and the
  gap between the two paragraphs stretches on page 1.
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
- `paper/main.tex` itself does not build in the `paper-tex` image, which has
  no `acmart.cls`. With acmart added it builds with one class error (no
  country in the affiliation) and falls back to Computer Modern because the
  acmart fonts are absent.
