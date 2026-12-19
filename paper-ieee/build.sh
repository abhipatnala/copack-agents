#!/usr/bin/env bash
# Build the paper (IEEEtran conference class) from this folder alone.
#
#   ./build.sh [icdcs|anon|arxiv|all]     (from any directory; needs Docker and python3)
#
# One source, three builds:
#   icdcs  main.pdf        the 11-page text with the author block (the default)
#   anon   main-anon.pdf   the 11-page text with no author block and no repository link
#   arxiv  main-arxiv.pdf  the 11-page text plus the appendices
#
# For each build the script
# 1. builds the TeX image from ./Dockerfile if it is not there yet;
# 2. runs pdflatex, bibtex, pdflatex, pdflatex in the image;
# 3. fails if LaTeX stops, if a reference or a citation is undefined, or on a
#    BibTeX warning or error.
# Then it runs check_sources.py once: every number needs a source comment or a
# \pending mark, every \cite key needs an entry in references.bib, and every
# entry must be cited.
# The full output of every pass goes to build.log. No build output is tracked
# by git (see .gitignore).
#
# PAPER_TEX_IMAGE=<name> uses another image that holds TeX Live with IEEEtran.
# MERGED_BIB=<file> also compares references.bib with the merged bibliography.
set -euo pipefail
cd "$(dirname "$0")"
IMAGE="${PAPER_TEX_IMAGE:-copack-paper-tex}"
LOG=build.log
: > "$LOG"

case "${1:-icdcs}" in
  icdcs|anon|arxiv) VARIANTS="${1:-icdcs}" ;;
  all)              VARIANTS="icdcs anon arxiv" ;;
  *) echo "usage: ./build.sh [icdcs|anon|arxiv|all]"; exit 2 ;;
esac

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "building the TeX image $IMAGE from ./Dockerfile (a few minutes, once)"
  docker build -t "$IMAGE" - < Dockerfile >> "$LOG" 2>&1 \
    || { echo "image build failed; end of $LOG:"; tail -30 "$LOG"; exit 1; }
fi

# Fixed dates in the PDF: the time of the last commit that touched this folder.
SOURCE_DATE_EPOCH="$(git log -1 --format=%ct -- . 2>/dev/null || true)"
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}"

for V in $VARIANTS; do
  JOB=main
  [ "$V" = icdcs ] || JOB="main-$V"
  echo "=== build $V -> $JOB.pdf"
  docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/w -w /w \
    -e SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" -e FORCE_SOURCE_DATE=1 \
    -e V="$V" -e JOB="$JOB" "$IMAGE" bash -c '
    set -e
    run() { pdflatex -interaction=nonstopmode -halt-on-error -jobname="$JOB" "\def\buildvariant{$V}\input{main.tex}"; }
    echo "### variant $V; tex: $(pdflatex --version | head -1)"
    echo "### pass 1: pdflatex"; run
    echo "### bibtex";           bibtex "$JOB"
    echo "### pass 2: pdflatex"; run
    echo "### pass 3: pdflatex"; run
  ' >> "$LOG" 2>&1 || { echo "build $V failed; end of $LOG:"; tail -40 "$LOG"; exit 1; }

  echo "warnings in the last pass:"
  grep -E "Warning|undefined|Overfull" "$JOB.log" | grep -v "Font shape" || echo "  none"
  if grep -E -q "Reference .* undefined|Citation .* undefined|There were undefined" "$JOB.log"; then
    echo "FAILED: undefined reference or citation (see $JOB.log)"
    exit 1
  fi
  echo "undefined references or citations: none"
  if grep -E -q "^Warning--|error message" "$JOB.blg"; then
    echo "FAILED: BibTeX warning or error ($JOB.blg):"
    grep -E -A2 "^Warning--|error message" "$JOB.blg"
    exit 1
  fi
  echo "BibTeX warnings or errors: none"
  grep -E "^Output written" "$JOB.log"
done

echo "source and citation check (check_sources.py):"
python3 -B check_sources.py | tee -a "$LOG"

# With MERGED_BIB=<merged .bib file>, also compare every entry of
# references.bib with that file, byte for byte.
if [ -n "${MERGED_BIB:-}" ]; then
  echo "entries against the merged bibliography (make_bib.py --verify):"
  python3 -B make_bib.py --verify "$MERGED_BIB" | tee -a "$LOG" | tail -1
fi
echo "built in $(pwd); full log in $(pwd)/$LOG"
