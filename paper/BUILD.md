# The paper and its build

This folder holds the paper in the IEEEtran conference class. It started as a
port of the technical report of `v0.0.1` (acmart), which is now
`paper-v0.0.1/main.tex`, with the same text. The text has changed since then:
see "What changed against paper-v0.0.1/main.tex" below.

This folder was `paper-ieee/` before, and the report was in `paper/`. So
`git log -- paper-ieee` shows the history of this folder before the move.

## The tracked PDF

`main.pdf` in this folder is tracked by git. It is the arXiv form of the
paper without draft marks: the output of `DRAFT=off ./build.sh arxiv`, with
no numbers file. Git tracks one other file that this build writes: the
bibliography `arxiv/main.bbl`, a copy of `out/main-arxiv-final.bbl` (see
"The arXiv source").

No run of `build.sh` writes `main.pdf`. The script writes every PDF and
every intermediate file into the folder `out/`, which git ignores. To
refresh the tracked PDF after a change to the text, build that form and
copy it:

```
DRAFT=off ./build.sh arxiv
cp out/main-arxiv-final.pdf main.pdf
```

Copy no other file to `main.pdf`. A file whose name ends in `-final.pdf`
exists only from a build with `DRAFT=off`, so it is never a draft.

A build of the same sources gives the same text as the tracked PDF. It does
not give the same bytes: the build takes the dates inside the PDF from the
last commit that touched this folder, and the tracked PDF was built before
the commit that holds it.

The conference form is not tracked. Build it with
`DRAFT=off ./build.sh icdcs`, which writes `out/main-final.pdf`.

## The arXiv source

`main.tex` of this folder does not build alone: a plain `pdflatex main.tex`
gives the draft of the conference form with `[p]` and `[s]` in place of the
pilots' and the simulator's values, because `build.sh` gives the form and
the numbers files on the command line. The folder `arxiv/` holds a TeX
source that compiles alone to the pages of the tracked PDF. It holds the
text that this form prints, the values of the two numbers files and two
error messages for a missing value ("What it leaves" below). Git tracks
both of its files:

| File | What it is |
|---|---|
| `arxiv/main.tex` | ONE file for a plain `pdflatex main.tex`: the arXiv form without draft marks. Its first line is `\pdfoutput=1`, its second line fixes the form, and its third line is `\def\kshowmode{off}` (see "The names" below). Every `\input` is replaced by the file that it names. The pilots' and the simulator's numbers stand in it as the analysis builds them from `results/`. The text of every comment is gone; a comment after code leaves its `%` sign, so that the end of the line gives no space. |
| `arxiv/main.bbl` | The bibliography of `DRAFT=off ./build.sh arxiv`, as BibTeX wrote it, so that no BibTeX run is needed. Its first line is the comment that the IEEEtran style writes. |

These two files are the ones to upload. The paper itself still prints one
open bracket, `[AI system, vendor and version]` in its section on the use
of AI, which the authors fill in first. To write the two files again after
a change to the text, build the arXiv form and run the script:

```
DRAFT=off ./build.sh arxiv
python3 make_arxiv.py
```

`make_arxiv.py` (standard library only) writes `arxiv/main.tex` from the
sources of this folder and from the two analysis commands that `build.sh`
runs, and it copies `out/main-arxiv-final.bbl` to `arxiv/main.bbl`. It does
not run TeX or BibTeX. `python3 make_arxiv.py --check` writes nothing and
fails if `arxiv/main.tex` is not what the script writes, or if the `\cite`
keys of that file and the `\bibitem` keys of `arxiv/main.bbl` are not the
same set. `tests/test_paper_arxiv.py` makes the same two checks in the unit
suite, with no TeX.

What was tried: in a folder that held only these two files, three plain
runs of `pdflatex main.tex` in the TeX image of this folder, with no
network, ended with exit code 0 and with no undefined reference or
citation. The PDF had 23 pages, and its extracted text was equal to the
text of the tracked `main.pdf`, line for line. The pages of that PDF draw
the same as the pages of a source that was written without the strip and
built the same way (compared by their decoded content streams). What was
not tried: arXiv's own TeX system.

**What the script takes out.** Text that the arXiv form with draft marks
off does not print: the first argument of `\pending` and `\pendingblock`,
the arguments of `\pendingnote`, `\draftnote` and `\draftonly`, the notes
of `\ranset`, and the legend `\pendinglegend`; the branch that is not taken
of each switch macro (`\cond`, `\condneeds`, `\condslot`, `\condrowdef`,
`\ifran`, `\kpilot`, `\kformof` and its forms, `\knoaws`, `\kmixed`, and
the "not run" branch of the slot macros); the dead branch of each
conditional whose state is fixed in this form (`\ifdraftmarks`, `\ifanon`,
`\ifarxiv`, `\ifknumbers` and the switches set from them); the body of a
macro that nothing calls after that; and an argument that its macro no
longer uses. The call stays and its argument is empty, so TeX expands the
same tokens as before.

**What it leaves.** A macro whose branch prints in this form (`\arxivonly`,
`\roomy`, `\sparetext`, `\notran`, `\limrow`). A conditional that changes
while TeX runs or that tests a value (`\ifkstrict`, `\ifx`, `\ifnum`,
`\ifcsname`). A macro whose name the text builds with `\csname`. The values
of the two numbers files, also those that no sentence reads. The two error
messages for a missing value.

**The names.** After the strip the script gives other names to the macros
and to the colour whose names told of a working state: `\pending` is
`\kplain`, `\pendingnote` is `\kvoid`, `\draftonly` is `\kvoidarg`,
`\ifdraftmarks` is `\ifkshow`, the colour `pendingcolor` is `ktextcolor`,
and so on by one fixed map of 17 control words and one colour name
(`RENAME` in `make_arxiv.py`). In this form these macros print their text
alone, or nothing. So the third line of `arxiv/main.tex` is
`\def\kshowmode{off}`. The script stops when a new name is in the text
already or when the text builds such a name with `\csname`.

The script works out each switch from the text. It stops when a line that
sets one of these switches is not the line that it knows, or when the text
reads a numbers file: then change `GUARD_LINES` and the rules in
`make_arxiv.py` together with the switch. The script also has a rule for
`\ifearlierall`, the switch of an earlier form of the appendix of earlier
runs; no source sets it now. `tests/test_paper_arxiv.py` fails when the
tracked file holds a draft note, a branch that does not print or a dead
branch.

**Two rules of the sources keep the two builds equal page for page.** TeX
makes a space of the end of the last line of a file that it reads, and one
more of the end of the line that reads the file. The standalone source has
one line end there, so one space. Two spaces are not one: TeX takes only
the last one away at the end of a paragraph.

- A line that reads a picture ends with a `%` sign:
  `\centering\input{figures/<name>.tikz}%`. Without the sign the picture
  stands half a space left of the centre, and under a picture as wide as
  the column the second space gives an empty line.
- Each line of `main.tex` that reads a section file ends with a `%` sign:
  `\input{sections/<name>}%`. Without the sign the last paragraph of a
  section ends in two spaces, and its last line is set tighter when it is
  nearly full. `check_sources.py` and `make_bib.py` cut the comment before
  they look for the `\input`, so they still follow the line.

With both rules in place, every page of the tracked `main.pdf` and of the
PDF built from the two files of `arxiv/` alone is equal as an image.

## Build

You need Docker and `python3` (standard library only). Nothing else: the
recipe for the TeX image is `Dockerfile` in this folder.

```
./build.sh            # the 11-page text with the author block: out/main.pdf
./build.sh anon       # the same text for double-blind review: out/main-anon.pdf
./build.sh arxiv      # the longer version with the appendices: out/main-arxiv.pdf
./build.sh all        # all three
```

**What the tree as committed builds.** No planned AWS run has happened, so
the switch `NoAws` of `experiments.tex` is on. The plain commands
`DRAFT=off ./build.sh icdcs` and `DRAFT=off ./build.sh arxiv`, with no
numbers file, build the paper that stands on its pilots alone. They print no
placeholder of a planned run. The pilots' and the simulator's values come
from the tree's own result folders, or from `PILOTS` and `SIM` in a tree
that does not hold them (see their sections). With neither, the build prints
`[p]` and `[s]` in their place and says so. The same commands without
`DRAFT=off` build that form with its draft marks.

**How the forms with runs are built.** Give the numbers file of the runs:
`NUMBERS=<path>/numbers.tex DRAFT=off ./build.sh icdcs`. The file then says
which experiments and cells ran, and `NoAws` counts for nothing. Turn a
group of the second kit on in `experiments.tex` when its rows are back, or
give `SLOTS=all` for every group. To see the slots of the planned runs as
placeholders with no numbers file, set `NoAws` to `off`. The sections below
have the details.

There is one source and three builds. `main.tex` holds the preamble, the
title macro `\papertitle`, the author block and one `\input` line for each
file under `sections/`. `build.sh` passes the variant to LaTeX as
`\buildvariant`:

| Variant | Output | Differs from the default in |
|---|---|---|
| `icdcs` (default) | `out/main.pdf` | nothing |
| `anon` | `out/main-anon.pdf` | no author block; `\repolink` prints no repository |
| `arxiv` | `out/main-arxiv.pdf` | adds `sections/appendix-*.tex` and the text inside `\arxivonly{...}` |

`DRAFT=off ./build.sh <variant>` builds the same variant without the draft
marks and writes `out/<name>-final.pdf`. A mark then prints its text alone, in
black, and the notes, the legend and the draft header of the AI-use section
print nothing. A placeholder such as `[x]` stays, because no run has given
its number. Use this form to check what a submitted PDF would show.

The design section is written from the code at fixed commits. A `% at:`
comment after each paragraph of `sections/3-design.tex` names the commit,
the file and the lines. The commit ids in source comments (`7a2bba2`,
`d1e44bc`, `425a802`) name development commits of the code. The work
between two published commits is published as one commit, so these ids are
not in the history of this repository.

Sections: `0-abstract`, `1-introduction`, `2-floor` (the kernel-memory
floor), `3-design`, `4-implementation`, `5-evaluation`, `6-threats`,
`7-related-work`, `8-conclusion`, `9-ai-disclosure`, and for the arXiv version
`appendix-a` (formulas), `appendix-b` (the related-work comparison table),
`appendix-c` (the limits of Section VI in detail) and the appendix of
earlier runs. That appendix is the record of the runs of the earlier
report (`paper-v0.0.1/` of the repository), which this paper supersedes.
The runs were made before the experiments of this paper, on other hosts
and with earlier code. They are not a second evaluation, no claim of the
paper rests on them, and Section V-A points to them. `main.tex` reads the
appendix as six files, each with its own `\input` line, because
`check_sources.py` resolves an `\input` against the folder of the file
that holds it:

| File | What it holds |
|---|---|
| `appendix-earlier` | The opening: why the runs are printed, what a row is, a map of the four groups of runs, and how each relates to this paper |
| `earlier-q1` | Idle microVMs on nested KVM: three tables and `figures/earlier-kernel.tikz` |
| `earlier-q2` | A live vLLM server on one GPU: the sweep of eviction orders, the eviction counters, the reload probes and `figures/earlier-reload.tikz` |
| `earlier-q3` | Coding agents as OS processes beside the server: the ramp, its load, four turns on two stacks, and `figures/earlier-ramp.tikz` |
| `earlier-q4` | A mixed fleet of such agents: the fleet table, the evictions by phase and `figures/earlier-fleet.tikz` |
| `appendix-earlier-end` | "Not Printed": what the earlier report or its results files give and the appendix leaves out |

Every number of these files has a `% src:` line that names its results
file. From the repository's root,
`python3 -m analysis.earlier --results results --out <folder>` computes
each one again and writes the text of the four pictures. Tests of the unit
suite (`tests/test_analysis_earlier*.py`) compare the `% src:` lines, the
rows of the tables and the pictures with what that command gives. The
appendix has no switch: the arXiv form always prints all of it, and the
conference form prints none of it.
Every experiment of the plan has a table. Until the rows of its run are
back, the table prints the pilot's values, each as a macro of the pilots'
numbers file (see "The numbers of the pilots" below), or a placeholder such
as `[n]` where no pilot has a value. Each caption names the host type, the
runs or seeds and the vLLM version. The evaluation of the
earlier draft with its tables and figures 2 to 5 is not in these builds; it
is in the history of this folder.

### Which experiments are back: `experiments.tex`

The experiments of the first kit are certain, and their four tables always
print. Each experiment of the second kit is one group that `experiments.tex`
switches with one line, `\ranset{<Group>}{on|off}{<experiment id>}`. Turn a
group on when its rows are back and its code was read. Its table, row or
sentences then print and read the macros of the numbers file. A group that
is off prints its limit sentence instead.

| Group | Experiment | Form in the paper |
|---|---|---|
| `Tuned` | E-MEM-2 | one row of the swap-settings table, and sentences with the nine screening runs |
| `Reclaim` | E-MEM-2b | one row of the swap-settings table, one sentence |
| `AgentSwap` | E-MEM-2c | two rows of the swap-settings table, sentences with the read-back time and the wait inside it |
| `Shapes` | E-MEM-6 beyond the limit cells | sentences, seven cells |
| `Exit` | E-MEM-8 | sentences, four cells |
| `Cycles` | E-MEM-10 | sentences |
| `Stop` | E-MEM-4b | one sentence |
| `Faults` | E-MEM-5 | a table (the control and three kinds, four counts and the mixed states) and a paragraph |
| `Loss` | E-MEM-5b | sentences: the time from the kill to the durable commit |
| `Wakecost` | E-MEM-7 | sentences: the wake time for three heap sizes on three restore paths |
| `Burst` | E-MEM-7b | sentences: 1 to 96 wakes at once, with the admission reserve on and off |
| `Map` | E-MEM-9 | a table (three ways to park by six cells) and a paragraph |
| `Onehost` | E-COLO-1 | a table (six cells) and a paragraph |
| `Kvorder` | E-KV-1b | a table (seven orders by two schedulers) and a paragraph |
| `Gap` | E-KV-4 | one sentence |
| `Key` | E-KV-1d | sentences, six keys |
| `Kvparts` | E-KV-2 | sentences: the factorial and two single factors |
| `Fit` | E-WL-3 | sentences |
| `Replay` | E-WL-1 | one sentence |

An experiment that is not built has no group: its limit sentence prints in
every build (the list is at the top of `experiments.tex`).

| In the text | A group that is on | A group that is off |
|---|---|---|
| `\condslot{Group}{table}` | prints the table | prints nothing (a draft build shows it, tagged as conditional) |
| `\cond{Group}{with}{without}` | prints the claim with the experiment | prints the narrower claim (a draft build adds the other form in brackets) |
| `\notran{Group}{sentence}` | prints nothing | prints the sentence; the limits paragraph of Section VI is built from these |
| `\condrowdef{\rows}{Group}{rows}` | defines rows for a table of another group | defines them as empty (a draft build keeps them) |

A narrower claim never names a conditional table, so no reference is
undefined in any state. Twelve switches are not experiments. One of them,
`NoAws`, is for the case that no planned AWS run happened and no numbers
file says so. It is on today, with every group off, so the build of the text
alone is the paper that stands on its pilots (see the section on the first
kit's numbers). Three of them
follow from the groups, so nobody sets them: `SwapModes` is on when any of
`Tuned`, `Reclaim` or `AgentSwap` is on, and prints the swap-settings
table, which then holds the untuned control and the rows of the groups that
are on. `Aswap` is on when `AgentSwap` or `Map` is on, and prints the
paragraph that names the swap baseline that follows the agent's phase and
says how it differs from its source. `Fleet` is on when any experiment on
the replay is on. Two more states follow in the same way and have no line
in `experiments.tex`: `GpuFleet` (a group with fleet cells on a GPU is on)
and `CutFleet` (the GPU cells or the one host, whose fleet files are cut to
each agent's first calls). Turn `MapTuned` on with `Map` if the map ran its
cells of swap with all nine screening settings on: the map's table then has
their row, and off the text says that they did not run. Turn `AswapSignals`
on with `Map` only when the swap baseline of the fleet runtime gets the
same four phase signals as CoPack and starts no read-back at an agent's
last answer: the paragraph on the baseline then says so. `CFirst` follows
from the numbers file: it is on if the count of seeds that ran cell C before
cell A (`SeedsCFirst` of the one host) is above 0, and the text then gives
the count. With a count of 0 the text says that every seed ran the cells in
one order. Its line in `experiments.tex` counts only while no numbers file
holds the macro.
`HoldOne`, `HoldEight`, `HoldThirtyTwo` and `HoldNinetySix` belong to the
wakes at once (group `Burst`), one for each count of wakes. Turn one on only
if, at that count, the cell with the admission reserve off ended with a
kill or reached the limit in the same launch, and the cell with the reserve
on had no kill in its burst. The text then says that the reserve held the
limit at that count. With the switch off it says that the reserve had
nothing to hold. `Tight` is described below.

Six settings of the second kit's runs are in no macro of the numbers
file: the host type and the GPU of the fleet cells (`\fleethosttype`,
`\fleetgpu`), the host type of the one host (`\onehosttype`), and the count
of first calls that each agent keeps in a cut fleet file, one for each
family of files (`\fleetfirstcalls`, `\fitfirstcalls`, `\idletenfirstcalls`).
`experiments.tex` defines each once as `\kunset{label}`. Set each from the
launch report when the rows are down. The bound within which the wake calls
of a burst must start (`\burstatoncems`) is a slot: it reads the macro
`BurstAtOnceMs` of the experiment, and nobody sets it.
While a setting is `\kunset` it prints its label in brackets, and a build
with a numbers file stops if a group that is on prints it: "A text setting
of experiments.tex is still its placeholder". The numbers of the same kind
are slots: the seeds of each row of a table (the row's own `<cell>Seeds`;
the caption of such a table gives no count), the horizon of a fleet file, the server's KV memory on the
GPU and the size of the CPU tier. The agent count of the GPU cells is one
setting of `k2-slots.tex` (`\kgpuagents`, with its spelling in a macro
name, `\kgpuagentsname`): the text prints it, and every alias of a GPU cell
ends with it, so no slot reads a cell of another count.

`SLOTS=all ./build.sh <variant>` turns every group on and writes
`out/<name>-allslots.pdf`. With `DRAFT=off` it is the version with every table
printed, which is the one that must fit the page limit:

```
DRAFT=off ./build.sh icdcs             # today's text: the groups as experiments.tex sets them
DRAFT=off SLOTS=all ./build.sh icdcs   # every group on, for the page count
```

### The numbers of the pilots: `PILOTS`

Every value of a pilot run that the paper prints is a macro of the pilots'
numbers file, `numbers_pilots.tex`. The analysis builds that file from the
pilots' result tables:

```
python -m analysis.pilots --results results --out <folder>
```

It reads `results/aws-pilots/` and writes `numbers_pilots.tex` and
`numbers_pilots.csv` (each macro with its file, rows, column and formula)
into the folder. No value of a pilot run is typed into the paper. The text
names a macro without its prefix: `\pv{KernelPerVm}` prints
`\NumPilotKernelPerVm`. `\pvw` prints a count as a word, `\pvruns` a count
of runs ("three runs"), `\pvrange{Stem}` the smallest and the largest run
from `<Stem>Min` and `<Stem>Max` (`\pvto` in a sentence: "a to b", or one value
if the two are equal), and `\pvnext` a count plus one. The rows
of the pilot's tables are `\pswaprow`, `\plimitrow` and `\preloadrow` in
`main.tex`.

How the build finds the file:

| Tree | What `build.sh` does |
|---|---|
| The tree holds `results/aws-pilots/` and `analysis/pilots.py` | it runs the command above on the tree's own `results/aws-pilots/`, into the ignored folder `pilots-out/`, and reads the file from there |
| A tree with `paper/` alone, which holds neither | `PILOTS=<numbers_pilots.tex, or the folder that holds it> ./build.sh` reads the file from where it lies, as `NUMBERS` does for the kits |
| Neither, and no `PILOTS` | the build goes on. Each pilot value prints as `[p]`, and the build says "PILOT VALUES MISSING: n print as [p] in ..." for each PDF |

With a pilots' file, a name that the file does not hold stops the build:
"The pilots' numbers file has no macro NumPilot...". `PILOTS` wins over the
tree's own folder. Every build needs the file: with the numbers of both
kits in, the abstract and Section V still print the Lambda pilot.

A setting or a label of a pilot's rows (a swap size, a limit on open files,
a prompt length) is typed, and its block names the table:
`% src: pilot:kvm_cells.csv :: 8; 32; 48`. `check_sources.py` counts these
apart from measured values, and in a tree that holds `results/aws-pilots/`
it checks that the named table is there.

The table of the pilots' settings (`tab:method`, Section II) and the table
of the freeze runs (`tab:freeze`, one run in each column, from the macros
`\NumPilotCopackRun<Run><Field>`) print while a pilot's text prints, in the
builds that have room for them (`\ifkmethod`): the arXiv version, the form
in which no run happened, and a mixed form. With no numbers file and `NoAws`
off, and with a first set that did not run beside groups of the second set
that are on, they do not print, and the text gives the main values.

One value is derived from the pilots' macros at build time and is no run's
value: `\pvjailer`, the kernel memory for each live VM at the jailer's
default limit of 2,048 open files. The sentence that prints it gives its
formula. The plot (`figures/swap-plot.tikz`, behind `\ifkswapplot`) draws
the two lines of the cost model from the model's own inputs, the macros
`ModelSwappablePerVm` and `ModelKernelPerVm`, as the text does.

A range in the text that cites the table of the freeze runs is the range of
that table's row: `\pvfreezeto{<Field>}` prints the smallest and the largest
value of a field over the four runs, from the same macros as the row.

Four macros follow from the form, so nobody sets them. `\freezesec` names
the section on the freeze by its number, or in words in the form in which no
run happened, where that section is folded away. `\ifkoffline` prints the
definition and the limit of the offline reference only where a result uses
it: in the arXiv version and with the group `Gap` on. `\roomy` text does not
print in a conference form with the group `Tight` on. In the form in which no run happened,
`\knoaws` folds away four paragraphs of the appendix on limits ("Workload",
"KV policy and scheduler", "Crash behaviour" and "Second reads"), which
speak of runs that have no result file in the tree.

### The numbers of the simulator: `SIM`

The values of the simulator's table (Section V-C) and of the sentences on
it are macros of a second file, `numbers_sim.tex`:

```
python3 -m analysis.simstudy --results results --out <folder>
```

It reads `results/kv-sim-study46/rows.csv`. The text names a macro without
its prefix: `\sv{Settings}` prints `\NumSimSettings`, and `\simrow` in
`main.tex` is a row of the table. The build finds the file as it finds the
pilots' file: `SIM=<numbers_sim.tex, or its folder> ./build.sh`, or, in a
tree that holds `results/kv-sim-study46/` and `analysis/simstudy.py`, by
running the command itself into the ignored folder `sim-out/`. With no file
each value prints as `[s]`, and the build says "SIM VALUES MISSING: n print
as [s] in ...". With a file, a missing name stops the build. The level of
the bootstrap interval in the table's caption is a setting of the analysis
and has no macro: its source line names `analysis/simstudy.py`.

### The numbers of the first kit: `k1-slots.tex` and `NUMBERS`

The analysis writes one macro for each number of a run into `numbers.tex`.
`k1-slots.tex` is the one file that ties the paper to those names: each line
gives a slot of the paper and the stem of the analysis's macro names for
that cell, `\kalias{Copack}{NumDenCopackToModeVTwoUffdNoswap}`. The text
names the slot and the metric: `\kv{Copack}{Vms}` prints the macro
`\NumDenCopackToModeVTwoUffdNoswapVms`, `\kmm{Copack}{Vms}` prints the mean
with the smallest and the largest value, and `\kci{Copack}{Kernel}` prints
the mean with its interval. If the kit ran a cell under another name (for
example another limit on open files), change its line in `k1-slots.tex`.
`\kvopt` and `\kciopt` do the same in a table cell, and print a dash when the
analysis made no macro for that cell (a mode with no re-wake, a field with a
poor fit). `\kifdef{Slot}{Suffix}{yes}{no}` prints a row or a sentence only
if the macro exists.

```
NUMBERS=<path>/numbers.tex ./build.sh icdcs
```

With `NUMBERS`, each table of the first kit and each sentence with one of its
numbers prints the form that reads the macros. A slot whose macro the file
does not hold stops the build with "Slot ... has no macro in the numbers
file". The file is read from where it lies and is not copied into this
folder. Without `NUMBERS` the paper prints the pilot's values, from the
pilots' numbers file, and the committed text holds no value of a run.

The first kit has four experiments, and each chooses its form alone: `Swap`
(E-MEM-1), `Limit` (the limit cells of E-MEM-6), `Park` (E-MEM-3, 3c, 3d and
E-MEM-4) and `Reload` (E-KV-3). `\kformof{Park}{with}{pilot}` prints the
first form if that experiment ran. A planned cell of the first kit that did
not run has the value `NOTRUN`, by the rules of the section on `NOTRUN`
below:

| Case | What prints |
|---|---|
| One cell of an experiment did not run | its table row is left out and named under the table (`\kswaprow`, `\kparkrow`, `\kreloadrow`); a column of the fields table says "(not run)" |
| A sentence that reads that cell | `\kformneeds{Entry}{Slot,...}{Suffix}{with}{pilot}` prints the pilot's sentence; `\kformsome{...}{with}{partly}{pilot}` prints a shorter form or nothing. No sentence prints "(not run)". |
| Every cell of an experiment did not run (`\kentryprobe`, at the end of `k1-slots.tex`) | the pilot's table and text for that experiment, with no placeholder (`\kpilot`), and a row in the table of Section VI that names what is not measured (`\limentry`) |
| All four did not run | the pilot's text everywhere, and the four rows in the table of Section VI |
| No numbers file, and the switch `NoAws` of `experiments.tex` on | as if a numbers file gave every cell of the four experiments the value `NOTRUN`: the build of the committed text is then the paper for the case that no planned run happened |
| All four did not run, and no group of the second kit is on (`\knoaws{form}{else}`) | the paper stands on its pilots alone: Section V-A, the statistics paragraph of Section VI and the introduction speak of pilots and of no seeds; the freeze pilot is reported once, in Section II, and Section V-B does not print; the simulator's results are a table. No form speaks of a plan: a thing that did not run is a row of "not measured" in Section VI |
| The arXiv version, and the form above (`\ifkspare`) | prints what the 11-page text with every group on has no line for: the simulator's results as a table (if the eviction order did not run on a GPU); the plot of the pilot's swap table with the two lines of the cost model (`figures/swap-plot.tikz`, drawn from the pilots' macros, so only with a pilots' file); the limits rows on the time of a freeze and on the developer-preview state of snapshots; one sentence each on Medes, on Ambar's latency bound, on Mooring's finding on restores, on Fly Machines and E2B, and on why swap leaves page tables |
| The arXiv version only (`\sparetext{...}`) | the Related Work sentences on FaaSnap, on the stock restore and on the balloon device, and the second sentence on Medes |
| The experiment `Park` did not run, by the numbers file, and a group of the second kit is on | Section V-B keeps its heading for that group's paragraphs, and one sentence points to Section II in place of the question, the setup, the table and the results (`\kpilot{Park}{...}{...}` around them) |
| A pilot's claim prints while another cell or experiment of the first kit has numbers (`\kmixed{words}` inside the pilot form) | the claim names the pilot's setting, a limit of 65,536 open files, because the kit runs at a lower limit |
| A seed that is left out of an experiment | the caption's count, from the experiment's `Blocks` and `LeftOut` |

### The numbers of the second kit: `k2-slots.tex`

`k2-slots.tex` does for the second kit what `k1-slots.tex` does for the
first. Its first part holds the names that the analysis has written in a
build. Its second part holds names of its own for experiments that the
analysis has not built (the one host, the keys, the cost of a wake, the
wakes at once, the loss window, the workload checks and the miss gap, and
the slowdown of the map): set each line to the analysis's name
before its group is turned on. The suffix of a metric of the second kit is a
macro of that file (`\ksufKvReadGb` and so on), so a renamed metric also
changes there only.

The text reads a slot with `\kq{Slot}{Suffix}`, `\kqmm` (mean with the
smallest and the largest value) or `\kqci` (mean with its interval):

| Build | A slot whose macro exists | A slot with no macro |
|---|---|---|
| no `NUMBERS` | (no macro exists) | prints `[n]` |
| `NUMBERS`, the slot's group on | prints the macro | stops the build: "Slot ... has no macro in the numbers file, and its group is on" |
| `NUMBERS`, the group off, draft build | prints the macro | prints `[n]` in the draft colour |

So no group can be on without its numbers once a numbers file is given.
`\kqopt{Slot}{Suffix}{sentence}` is for a sentence on a value that the
analysis reports but may not write as a macro: with a numbers file the
sentence prints only if the macro exists. `\kqlacks{Slot}{Suffix}{sentence}`
is its other side: a limit sentence that prints if the file lacks the macro.
Two sentences have both. The first gives the gap of logged LRU and of our
order to the offline reference, each on its own request sequence (group
`Gap`, the metric `MissGapPerThousand` of the two cells). The share between
the two gaps is not in the text: the page has room for the two gaps only.
The second gives the cached share of the replay and of its trace (group
`Replay`), which the analysis does not write today. `\kqci` prints the mean alone if the file has no interval
for it. `\fitcol{tabular}` makes a table
of the second kit smaller only if its numbers make it wider than the column.

### A planned cell that did not run: the value `NOTRUN`

A line of a plan can be passed over, so a planned cell can have no row. For
such a cell the numbers file defines every name of the cell with the value
`NOTRUN`. That value stops no build and never prints as a number. A name
that is neither a number nor `NOTRUN` is still missing, and stops the build
as before.

| Where the slot stands | What prints |
|---|---|
| A table cell (`\kq`, `\kqmm`, `\kqci`) | "(not run)" |
| A table row of which no cell ran (`\krow`, inside the row macros `\swaprow`, `\faultrow`, `\maprow`, `\onehostrow`, `\kvorderrow`) | no row; a line under the table names the rows that are left out: "Not run on any seed: ..." |
| The last column of a table row (`\kseeds`) | the row's own count of seeds: 0 for a cell that did not run, else the cell's own macro `<cell>Seeds` and no other. A cell with no such macro prints a dash, and never the count of the whole experiment. |
| The sentences of a group that give its cells' values (`\kpartial{Slot,...}{Suffix}{form}{sentences}`) | if one of the cells did not run, the form: one short sentence for each cell that ran (`\kcell`), then "Not run:" with the names of the others |
| A sentence on two cells or on one (`\kifanynotrun`, `\kifnotrun`) | a form for the case, for example "The two cells with CUDA graphs on did not both run.", or nothing |
| Any sentence | never "(not run)" in the place of a value: a new sentence that reads a cell needs one of the forms above |
| The abstract, the introduction, the conclusion (`\condneeds`) | the narrower claim, if one of the cells that the wider claim reads did not run |
| Every cell of a group (`\kprobe`, one line for each group at the end of `k2-slots.tex`) | the group is off, whatever `experiments.tex` and `SLOTS=all` say, and prints its limit sentence |

A list of slots in these macros has no space after a comma.

Some detail prints in the arXiv version only (`\arxivonly{...}` or
`\ifarxiv`): steps of the commit and of the wake, the formula of the reuse
estimate, and seven sentences of Related Work with their eleven references.

Other detail prints while there is room (`\roomy{...}` or `\ifroomy`): the
listing of the eviction order (without it the text gives the order in
words), the earlier form of the admission reserve, ten short sentences of
Sections III to VI, three sentences of Related Work, and nine details of
the second kit (the nine screening runs, the read-back of the turn-end cell
of the swap baseline, the delta that keeps the process beside the
kept-process control, the first command after a wake, the peaks of the
wakes at once, the size of a woken VM after the work of a turn, the two
single factors of the factorial, the makespan of the keys, the idle factor
10). The same holds for one sentence on failed runs of Section V-A and,
while `Kvorder` is on, for the simulator's comparison with closed sessions
first. It always
prints in the arXiv version. In the 11-page text it prints until the switch
`Tight` of `experiments.tex` is on; `SLOTS=all` turns it on. Turn `Tight` on
when the text with the groups that came back no longer fits the page limit.
Since the limits of Section VI became a table and the keywords block came,
`Tight` also moves these out of the 11-page text: the short paragraph on the
tier size, one sentence on the busy flag and one on warm sessions (Section
III), one sentence each of Sections I, IV, V-A and VI, two of Section II,
one of the eviction paragraph of V-D, and three sentences of Related Work
(CacheWise, CacheScout and APP; the vLLM request for comments; the pointer
from the managed suspend to the pilot).

`Tight` is on today. The text that leads with the kernel-memory floor (its
prediction beside the stops, the rule for an operator, and the part on the
window of a freeze in Section III-B) did not fit the 11-page text with it
off. More passages print in the arXiv version only, with `\arxivonly`:
the details of the five tuned runs (Section II, "Method"), the sentences on
huge pages in "Which memory it is", in "What exit changes" the sentence on
the admission cap and the one on the wake column, in Section I the wakes
and the end check of the second contribution, its sentence on tuned swap
and on swap that follows the phase, the reload result with its heading
"Other results" and the sentence on
AWS Lambda MicroVMs. The same holds for these: in Section I the sentence on
counts of different kinds, the sentence on a control that only unmaps the
guest, and the one on RAM between the two budgets; in "What exit changes"
the wakes for each 16 starts and the growth in slab; the replay harness in
Section V-A; the one-host sentence of "What is not measured"; and in the
conclusion the disk for each created VM and "The parts have precedents".
Section II has the table of the prediction beside the
runs (`tab:predict`), from the macros `Pred*` of the pilots' numbers file;
its record is `results/aws-pilots/kvm_prediction.csv`. The table has every
value of the record's part `predicted`; the model's value at 1,048,576 open
files is in the paragraph on the rule, as computed from the same runs. The deadline key has one paragraph in Section III-D;
the key in full, its bound and its limits are in Appendix A.

The title is one line of `main.tex` (`\papertitle`). It is "Freeze and Exit:
Parking Idle Agent MicroVMs Beside a Local LLM Server". The title before it
was "Freeze and Exit: Sharing One Memory Budget Between Agent MicroVMs and a
Local LLM Server"; the paper keeps two fixed budgets, so that title did not
fit it.

The state of a sandbox between the end of its VM process and the commit of
its freeze prints as `COMMITTING` (Table "Terms", Fig. 1). The code calls it
`ERROR`, and Section III says so once.

`references.bib` has four entries more than before: Medes, FaaSnap, the
Firecracker snapshot document at tag v1.11.0 and the Firecracker balloon
document at a pinned commit. They are in the merged bibliography with the
note of what was read.

The script:

1. builds the image `copack-paper-tex` from `./Dockerfile` if it does not
   exist yet (a few minutes, once; it downloads packages from CTAN);
2. runs pdflatex, bibtex, pdflatex and pdflatex in the image and writes
   the PDF into `out/`;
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
reads with `\input`, and cuts each entry out of the merged file. It leaves
out the fields whose name starts with `x-` (`x-read`, `x-verified`, `x-note`
and the like): they are notes of the source check, BibTeX ignores them, and
the `.bbl` file is the same with and without them. Every other byte of an
entry is copied. `--verify` prints the SHA-256 of each entry in both files
and fails on any difference from the merged entry without its `x-` fields.
`--x-fields` prints the fields that were left out. To cite a new work: add the `\cite`, then run `make_bib.py`.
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

`main.tex`, `sections/*.tex`, `references.bib`, `figures/architecture.tikz`
(the source of Fig. 1, a TikZ picture that `sections/3-design.tex` reads),
the four pictures of the appendix of earlier runs (`figures/earlier-*.tikz`,
which `analysis/earlier.py` writes from `results/`),
`Dockerfile`, `build.sh`, `check_sources.py`, `make_bib.py`, `bibkeys.py`,
`test_bib_tools.py`, `make_arxiv.py`, `BUILD.md` and `.gitignore`, one
build output, `main.pdf` (see "The tracked PDF"), and the two files of
`arxiv/` (see "The arXiv source"). What `build.sh` writes (the folders `out/`, `pilots-out/`
and `sim-out/`, and `build.log`) is in `.gitignore` and is never committed.

## Draft status marks and the source check

The draft says which of its numbers are open:

- `\pending{<claim id>}{<text>}` prints `<text>` in colour, followed by the
  claim id. It marks a number that no results file backs today, or a claim
  that is wrong as written. Ids are rows of the claims tables of the two
  audits of the draft: `M<n>` memory side, `I<n>` inference side. `P<n>` is
  item n of the must-not-claim list of the positioning memo, used where no
  audit row fits. `C-<name>` is a row of the claims table of the experiment
  plan. A third field, after a second semicolon, says what a working number
  rests on today, for example `table R1, seven runs`. A placeholder such as
  `[x]` stands for a number that no run has given yet.
  A mark in the body names the experiment that settles it,
  as `<claim id>; <experiment ids>`. `RW<n>` are
  the open statements of the Related Work draft; they are written
  `RW<n>; <experiment ids>`, with the ids of the experiment plan.
- `\draftnote{<text>}` prints a one-line note about a whole section or a
  float that waits for its data. Related Work was checked against the cited
  papers and then cut by whole sentences; a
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
exist. A source `code:analysis/...` is not looked up in a tree that has no
`analysis/` folder. Its limits: it matches a number to a source by value inside one block;
it skips text in `\texttt` (identifiers, file names, versions) and the notes;
it does not open the results files, so it shows that each number names a
source, not that the value is right.

When a rerun backs a marked claim, replace the `\pending` with the new text
and add its `% src:` line. When none is left, remove the macros and the legend
under the abstract.

## What changed against paper-v0.0.1/main.tex

Layout (the port):

| Part | paper-v0.0.1/ (acmart) | paper/ (IEEEtran) |
|---|---|---|
| Class | `acmart`, `sigconf,nonacm,10pt` | `IEEEtran`, `conference` |
| Title block | `\author` and `\affiliation` before `\begin{document}`, `\maketitle` after the abstract | `\IEEEauthorblockN` and `\IEEEauthorblockA` with the authors' names and the affiliation; `\maketitle` before the abstract. At the port both title blocks also had an e-mail line. Neither file has one now. |
| Citations | natbib (loaded by acmart), `ACM-Reference-Format.bst` | `cite` package, `IEEEtran.bst`, numbered references |
| Table I | single column | scaled to the column width with `\resizebox` |
| Table III | `table*` | scaled to the text width with `\resizebox` |
| Two `f` clamp functions after Eq. 2 | one display line | two lines in `gather*`, so they fit one column |

Text (after the port; `git log -- paper-ieee/main.tex`, with the folder's
earlier name, has one commit for each):

| Change | What |
|---|---|
| Numbers | Six values corrected against the results files; numbers with no results file cut or marked `\pending`; a `% src:` comment for every other number |
| Claims | Claims that the code or the results do not support as written are marked `\pending`, each with a note that names the experiment |
| Names | The priority rule is a deadline rule with a capped size term (Fig. 1 now says "deadline priority"); `auto_belady` is a phase-conditioned next-use heuristic; `cache_salt` is per-agent cache salting, a mitigation |
| Limitations | A paragraph on the shared engine process and what the salt does not cover |
| AI use | A "Use of AI Disclosure" section, as a draft for the authors to complete |
| Bibliography | New keys; `references.bib` is the cited subset of the merged, source-checked bibliography (all 17 upstream entries changed) |
| Related Work | Replaced by `sections/7-related-work.tex`, written from literature surveys, then corrected against the cited papers. Its comparison table is `sections/appendix-b.tex` |
| Structure | One file per section, three builds, a new section order; the earlier evaluation and its floats removed until the new runs land |
| Centre | The abstract and Section I lead with the question of where the swap baseline stops and with the prediction of the floor beside the stops; Section II has the prediction and a rule for an operator; Section III-B has a part on the window of a freeze, written from the code; the deadline key is in Appendix A, with one paragraph in Section III-D |

Fig. 1 is redrawn for one column from `figures/architecture.tikz`, with
roles in place of class names. The earlier `figures/fig1_architecture.pdf` is
in the history of this folder under its earlier name.

The paper carries no copyright notice, no conference name and nothing that
claims publication.

## Known issues

- Page counts, with the pilots' numbers file and `DRAFT=off`: every
  conference form had 11 pages with its references, which is the limit,
  before the text was re-centred on the floor. Then the form in which no
  run happened filled its eleventh page but for two lines of references,
  and a first set that did not run with every group of the second set on
  had three lines free. With `SLOTS=all` and rehearsal numbers of both kits
  the last page had 13 to 29 lines free. Only the form in which no run
  happened was built again after the re-centring. The
  draft build (`DRAFT=on`, no numbers file) was 15 pages before the text
  was re-centred on the floor, and was not counted again. The conference form
  in which no run happened is 11 pages with `Tight` on (see "Which
  experiments are back"). The arXiv version is 23 pages in the form in
  which no run happened; it was 22 before the re-centring. Before the appendix of
  earlier runs had its four subsections it was 15 pages in that form and 17
  with every group on; the form with every group on was not built again.
  The page count moves with a few points of float height, so build the
  forms again after a change to a table or a figure.
- One form is not held to the page limit: `DRAFT=off SLOTS=all` with no
  numbers file and `NoAws` set to `off`. It prints the pilot's text with a
  placeholder for each planned value beside every group's text with
  placeholders, so it is a count of slots and not a paper. Take the page
  count for every group on from a build with a numbers file.
- In a tree that holds the pilots' result tables (`results/aws-pilots/`) and
  `analysis/pilots.py`, `build.sh` builds the pilots' numbers file itself. A
  tree without them needs `PILOTS`, or the build prints `[p]` for each pilot
  value and says so.
- Sections I, II, III, V, VI and VII are over their word targets. Two floats
  of the outline are not in the text yet (Fig. F2 and Table T2 are draft
  notes), and the figures of Section V are frames of the planned height.
- The "Use of AI Disclosure" section is a draft of the authors' statement. It
  prints in the draft colour until the authors confirm each sentence and name
  the AI system.
- Related Work spells out "CoPack"; the new sections use the macro `\sys`,
  which prints the same name.
- The anonymous build removes the author block and the repository link. The
  system name and the file names in the text stay, and the public repository
  carries that name. The authors must decide whether that is enough for a
  double-blind review.
- In a tree that holds the simulator's result table
  (`results/kv-sim-study46/`) and `analysis/simstudy.py`, `build.sh` builds
  the simulator's numbers file itself. A tree without them needs `SIM`, or
  the build prints `[s]` for each value of the simulator and says so. The
  share of the miss gap that the order
  closes prints in the arXiv version only.
- The abstract's longest form (a mixed first kit with every group on) is
  15 characters under its limit of 1,920, counted on the text of the PDF.
- Appendix A (arXiv build) holds the formulas in the wording of the earlier
  draft. One overfull line of 4.7 pt is in it (the paragraph that starts
  "Inside vLLM 0.35.0"). The indicator in its last equation is a bold 1
  (`\mathbf{1}`): the image has no font with a double-struck digit.
- The figure PDF embeds Helvetica Neue and Arial subsets from the tool that
  drew it.
- `paper-v0.0.1/main.tex` itself does not build in this image, which has no
  `acmart.cls`.
