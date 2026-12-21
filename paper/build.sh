#!/usr/bin/env bash
# Build the paper (IEEEtran conference class) from this folder alone.
#
#   ./build.sh [icdcs|anon|arxiv|all]     (from any directory; needs Docker and python3)
#
# One source, three builds. Every output goes into the folder out/, which git
# ignores:
#   icdcs  out/main.pdf        the 11-page text with the author block (the default)
#   anon   out/main-anon.pdf   the 11-page text with no author block and no repository link
#   arxiv  out/main-arxiv.pdf  the 11-page text plus the appendices
# DRAFT=off ./build.sh <variant> writes out/<name>-final.pdf without the draft
# marks (see main.tex, "Draft mode").
#
# The main.pdf beside this script is tracked by git. It is a copy of
# out/main-arxiv-final.pdf. No run of this script writes it: the copy is a
# step of its own (BUILD.md, "The tracked PDF").
#
# For each build the script
# 1. builds the TeX image from ./Dockerfile if it is not there yet;
# 2. runs pdflatex, bibtex, pdflatex, pdflatex in the image;
# 3. fails if LaTeX stops, if a reference or a citation is undefined, or on a
#    BibTeX warning or error.
# Then it runs check_sources.py once: every number needs a source comment or a
# \pending mark, every \cite key needs an entry in references.bib, and every
# entry must be cited.
# The full output of every pass goes to build.log. Git tracks no file that
# this script writes (see .gitignore).
#
# PAPER_TEX_IMAGE=<name> uses another image that holds TeX Live with IEEEtran.
# MERGED_BIB=<file> also compares references.bib with the merged bibliography.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
IMAGE="${PAPER_TEX_IMAGE:-copack-paper-tex}"
LOG=build.log
: > "$LOG"
# Every PDF and every intermediate file of LaTeX goes here.
OUT=out
mkdir -p "$OUT"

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

# DRAFT=off builds without the draft marks: no mark id, no note and no legend.
# The output then gets the suffix -final, so that both forms can stand side
# by side in out/.
DM="${DRAFT:-on}"
case "$DM" in
  on|off) ;;
  *) echo "DRAFT must be on or off"; exit 2 ;;
esac

# SLOTS=all turns on every group of experiments of experiments.tex: the
# version with every table printed, for the page count. The output then gets
# the suffix -allslots. The default takes each group's state from that file.
SL="${SLOTS:-file}"
case "$SL" in
  file|all) ;;
  *) echo "SLOTS must be file or all"; exit 2 ;;
esac

# NUMBERS=<numbers.tex of the analysis> builds with the numbers of the runs:
# every slot of k1-slots.tex then prints the analysis's macro, and a slot with
# no macro stops the build. The file is read from where it lies and is not
# copied into this folder. Without NUMBERS the paper prints the pilot's
# working numbers.
NUMT=""
NUMMOUNT=()
if [ -n "${NUMBERS:-}" ]; then
  [ -f "$NUMBERS" ] || { echo "NUMBERS: no such file: $NUMBERS"; exit 2; }
  NUMDIR="$(cd "$(dirname "$NUMBERS")" && pwd)"
  NUMT="/numbers/$(basename "$NUMBERS")"
  NUMMOUNT=(-v "$NUMDIR":/numbers:ro)
fi

# PILOTS=<numbers_pilots.tex, or the folder that holds it> gives the numbers
# of the pilot runs. Every pilot value of the paper is a macro of that file.
# Without PILOTS, a tree that holds results/aws-pilots/ and the analysis
# builds the file itself, into the ignored folder pilots-out/. A tree with
# neither builds with no file: each pilot value then prints as [p], and the
# build says how many.
PILT=""
PILMOUNT=()
PIL="${PILOTS:-}"
if [ -z "$PIL" ] && [ -d ../results/aws-pilots ] && [ -f ../analysis/pilots.py ]; then
  echo "pilots' numbers: python -m analysis.pilots on results/aws-pilots/"
  (cd .. && python3 -B -m analysis.pilots --results results --out "$HERE/pilots-out") >> "$HERE/$LOG" 2>&1 \
    || { echo "the pilots' numbers did not build; end of $LOG:"; tail -20 "$LOG"; exit 1; }
  PIL=pilots-out
fi
if [ -n "$PIL" ]; then
  [ -d "$PIL" ] && PIL="$PIL/numbers_pilots.tex"
  [ -f "$PIL" ] || { echo "PILOTS: no such file: $PIL"; exit 2; }
  PILDIR="$(cd "$(dirname "$PIL")" && pwd)"
  PILT="/pilots/$(basename "$PIL")"
  PILMOUNT=(-v "$PILDIR":/pilots:ro)
fi

# SIM=<numbers_sim.tex, or the folder that holds it> gives the numbers of the
# simulator study, by the same rules as PILOTS. Without SIM, a tree that
# holds results/kv-sim-study46/ and the analysis builds the file itself, into
# the ignored folder sim-out/. With neither, each value of the simulator
# prints as [s], and the build says how many.
SIMT=""
SIMMOUNT=()
SIMF="${SIM:-}"
if [ -z "$SIMF" ] && [ -d ../results/kv-sim-study46 ] && [ -f ../analysis/simstudy.py ]; then
  echo "simulator's numbers: python -m analysis.simstudy on results/kv-sim-study46/"
  (cd .. && python3 -B -m analysis.simstudy --results results --out "$HERE/sim-out") >> "$HERE/$LOG" 2>&1 \
    || { echo "the simulator's numbers did not build; end of $LOG:"; tail -20 "$LOG"; exit 1; }
  SIMF=sim-out
fi
if [ -n "$SIMF" ]; then
  [ -d "$SIMF" ] && SIMF="$SIMF/numbers_sim.tex"
  [ -f "$SIMF" ] || { echo "SIM: no such file: $SIMF"; exit 2; }
  SIMDIR="$(cd "$(dirname "$SIMF")" && pwd)"
  SIMT="/sim/$(basename "$SIMF")"
  SIMMOUNT=(-v "$SIMDIR":/sim:ro)
fi

for V in $VARIANTS; do
  JOB=main
  [ "$V" = icdcs ] || JOB="main-$V"
  [ "$DM" = on ] || JOB="$JOB-final"
  [ "$SL" = file ] || JOB="$JOB-allslots"
  echo "=== build $V -> $OUT/$JOB.pdf"
  docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/w -w /w \
    -e SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" -e FORCE_SOURCE_DATE=1 \
    ${NUMMOUNT[@]+"${NUMMOUNT[@]}"} ${PILMOUNT[@]+"${PILMOUNT[@]}"} ${SIMMOUNT[@]+"${SIMMOUNT[@]}"} \
    -e V="$V" -e JOB="$JOB" -e OUT="$OUT" -e DM="$DM" -e SL="$SL" -e NUMT="$NUMT" -e PILT="$PILT" -e SIMT="$SIMT" "$IMAGE" bash -c '
    set -e
    run() { pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$OUT" -jobname="$JOB" "\def\buildvariant{$V}\def\draftmode{$DM}\def\slotmode{$SL}\def\numbersfile{$NUMT}\def\pilotsfile{$PILT}\def\simfile{$SIMT}\input{main.tex}"; }
    echo "### variant $V; tex: $(pdflatex --version | head -1)"
    echo "### pass 1: pdflatex"; run
    echo "### bibtex";           bibtex "$OUT/$JOB"
    echo "### pass 2: pdflatex"; run
    echo "### pass 3: pdflatex"; run
  ' >> "$LOG" 2>&1 || { echo "build $V failed; end of $LOG:"; tail -40 "$LOG"; exit 1; }

  echo "warnings in the last pass:"
  grep -E "Warning|undefined|Overfull" "$OUT/$JOB.log" | grep -v "Font shape" || echo "  none"
  if grep -E -q "Reference .* undefined|Citation .* undefined|There were undefined" "$OUT/$JOB.log"; then
    echo "FAILED: undefined reference or citation (see $OUT/$JOB.log)"
    exit 1
  fi
  echo "undefined references or citations: none"
  if grep -E -q "^Warning--|error message" "$OUT/$JOB.blg"; then
    echo "FAILED: BibTeX warning or error ($OUT/$JOB.blg):"
    grep -E -A2 "^Warning--|error message" "$OUT/$JOB.blg"
    exit 1
  fi
  echo "BibTeX warnings or errors: none"
  PILMISS="$(grep -c "^PILOT VALUE MISSING" "$OUT/$JOB.log" || true)"
  if [ "$PILMISS" != 0 ]; then
    echo "PILOT VALUES MISSING: $PILMISS print as [p] in $OUT/$JOB.pdf, because the build has no pilots' numbers file (PILOTS=<file or folder>)"
  elif [ -n "$PILT" ]; then
    echo "pilot values: all from $PIL"
  else
    echo "pilot values: none printed"
  fi
  SIMMISS="$(grep -c "^SIM VALUE MISSING" "$OUT/$JOB.log" || true)"
  if [ "$SIMMISS" != 0 ]; then
    echo "SIM VALUES MISSING: $SIMMISS print as [s] in $OUT/$JOB.pdf, because the build has no simulator's numbers file (SIM=<file or folder>)"
  elif [ -n "$SIMT" ]; then
    echo "simulator values: all from $SIMF"
  fi
  grep -E "^Output written" "$OUT/$JOB.log"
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
