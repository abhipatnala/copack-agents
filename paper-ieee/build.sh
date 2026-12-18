#!/usr/bin/env bash
# Build main.pdf (IEEEtran conference class) from this folder alone.
#
#   ./build.sh            (from any directory; needs Docker and python3)
#
# 1. Builds the TeX image from ./Dockerfile if it is not there yet.
# 2. Runs pdflatex, bibtex, pdflatex, pdflatex in the image.
# 3. Fails if LaTeX stops, or if a reference or a citation is undefined.
# 4. Runs check_sources.py: every number needs a source comment or a
#    \pending mark.
# The full output of every pass goes to build.log. No build output is tracked
# by git (see .gitignore).
#
# PAPER_TEX_IMAGE=<name> uses another image that holds TeX Live with IEEEtran.
set -euo pipefail
cd "$(dirname "$0")"
IMAGE="${PAPER_TEX_IMAGE:-copack-paper-tex}"
LOG=build.log
: > "$LOG"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "building the TeX image $IMAGE from ./Dockerfile (a few minutes, once)"
  docker build -t "$IMAGE" - < Dockerfile >> "$LOG" 2>&1 \
    || { echo "image build failed; end of $LOG:"; tail -30 "$LOG"; exit 1; }
fi

# Fixed dates in the PDF: the time of the last commit that touched this folder.
SOURCE_DATE_EPOCH="$(git log -1 --format=%ct -- . 2>/dev/null || true)"
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}"

docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/w -w /w \
  -e SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" -e FORCE_SOURCE_DATE=1 "$IMAGE" bash -c '
  set -e
  echo "### tex: $(pdflatex --version | head -1)"
  echo "### pass 1: pdflatex"; pdflatex -interaction=nonstopmode -halt-on-error main.tex
  echo "### bibtex";           bibtex main
  echo "### pass 2: pdflatex"; pdflatex -interaction=nonstopmode -halt-on-error main.tex
  echo "### pass 3: pdflatex"; pdflatex -interaction=nonstopmode -halt-on-error main.tex
' >> "$LOG" 2>&1 || { echo "build failed; end of $LOG:"; tail -40 "$LOG"; exit 1; }

echo "warnings in the last pass:"
grep -E "Warning|undefined|Overfull" main.log | grep -v "Font shape" || echo "  none"
if grep -E -q "Reference .* undefined|Citation .* undefined|There were undefined" main.log; then
  echo "FAILED: undefined reference or citation (see main.log)"
  exit 1
fi
echo "undefined references or citations: none"
grep -E "^Output written" main.log

echo "source check (check_sources.py):"
python3 -B check_sources.py | tee -a "$LOG"
echo "built $(pwd)/main.pdf; full log in $(pwd)/$LOG"
