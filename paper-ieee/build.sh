#!/usr/bin/env bash
# Build main.pdf (IEEEtran conference class) in the paper-tex Docker image:
# pdflatex, bibtex, pdflatex, pdflatex. The image already holds IEEEtran.cls
# and IEEEtran.bst. Usage: ./build.sh   (from any directory)
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/w -w /w paper-tex bash -c '
  set -e
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  bibtex main >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
' || { echo "build failed; end of main.log:"; tail -40 main.log; exit 1; }
echo "warnings in the last pass:"
grep -E "Warning|undefined|Overfull" main.log | grep -v "Font shape" || echo "  none"
grep -E "^Output written" main.log
echo "built $(pwd)/main.pdf"
