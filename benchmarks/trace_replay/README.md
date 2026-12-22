# Trace replay: fleet files from public agent traces

This folder makes fleet files (schema `copack-fleet/1`) for the fleet
benchmark. A fleet file lists every agent and, for each agent, every LLM
call in order, with the tool and the idle time in front of it.

Two sources:

- **Trace.** Sessions of the public GitHub Copilot Coding Agent Traces 2026
  (CC BY 4.0, see [ATTRIBUTION.md](ATTRIBUTION.md)). One session becomes one
  agent.
- **Synthetic.** Today's four-tier fleet (`sample_messy_fleet`), written in
  the same form.

## Steps

All commands run from the repository root. `DATA` is a folder outside the
repository.

```bash
# 1. Fetch two days of the trace (2026-06-01 and 2026-06-02, 1.2 GB), with
#    size and SHA-256 checks. Later steps read every day in the folder.
bash scripts/fetch_copilot_traces.sh "$DATA"

# 2. Optional: a slim copy without the prompt segment lists. Later steps
#    give the same output from it and run about seven times faster.
python3 -m benchmarks.trace_replay.slim "$DATA" "$DATA-slim"

# 3. A fleet file: 48 sessions that start in a 120 s window, idle time
#    between user turns divided by 60, cut 600 s after the run starts.
python3 -m benchmarks.trace_replay.convert --data "$DATA-slim" \
    --window-start 2026-06-01T14:00:00Z --window-s 120 --n 48 --seed 42 \
    --idle-compression 60 --horizon-s 600 --out ghcp-n48.json

# 4. The synthetic fleet in the same form.
python3 -m benchmarks.trace_replay.synthetic --n 48 --seed 42 --out messy-n48.json

# 5. Checks and statistics.
python3 -m benchmarks.trace_replay.fleet_check ghcp-n48.json messy-n48.json
python3 -m benchmarks.trace_replay.totals --fleet FLEET.json --data "$DATA-slim"
python3 -m benchmarks.trace_replay.stats --data "$DATA-slim" --date 2026-06-01 --fleet ghcp-n48.json > stats.md
```

`totals` works on fleet files made without `--horizon-s`. `stats` gives the
distributions of the day that `--date` names. Without `--date` it reads
every day in the folder, and the numbers are for those days together. A
fleet session that is filed under another day is found in both cases.

Each command ends a bad input with one line and exit code 2. A fleet file
is strict JSON: NaN and infinity are refused.

## What comes from the trace, and what does not

| In the fleet file | Source |
|---|---|
| Number and order of LLM calls | Trace. A call with no prompt token count is left out, and such calls drop out with their time. |
| `prompt_tokens` | Trace, then cut to the model's context limit (28,672 tokens minus the output). The cap changes about three calls in four, and the file keeps under 40% of the trace's prompt token sum. |
| `cached_tokens` | Derived, so that prompt minus cached keeps the trace's value where it fits. Call 0 always has `cached_tokens` = 0, so a cache that sessions share is not replayed. The file keeps under half of the trace's uncached token sum. |
| `output_tokens` | Trace, at least 1 and at most 4,096. It is the request's upper limit. |
| Tool duration (`ms`), tool names, number of tool calls | Trace, unchanged. Batches with no LLM call between them are one tool. |
| Idle time inside a turn | Trace, unchanged. |
| Idle time between user turns | Trace, divided by `idle_compression`. |
| `arrival_ms` | Trace: the session's start time minus the window's start time. |
| Tool `op` (what the sandbox runs) | Chosen here from the tool's name and duration. It is not in the trace. Tools that write files (`replace_string_in_file`, `apply_patch`, `create_file`) match no rule and only sleep. |
| `target_rss_mb`, prompt text | Not in the trace. A fixed size, and filler text made by the harness. |
| `llm_ms` of a call | Trace: the call's `duration_ms`, unchanged. A run against a real model server does not use it: the server sets the time. A stand-in server can answer after it. |

What the rules change, for each of the two days. Each column is the output
of `python3 -m benchmarks.trace_replay.stats --data DATA --date DAY`
(sections B and F):

| Quantity | 2026-06-01 | 2026-06-02 |
|---|---:|---:|
| Usable sessions | 50,524 | 53,987 |
| Replayed calls | 1,700,169 | 1,777,758 |
| Calls that the cap changes | 77.98% | 77.22% |
| Prompt token sum that the file keeps | 37.51% | 38.34% |
| Uncached token sum that the file keeps | 46.81% | 48.18% |
| Completion token sum that the file keeps | 91.01% | 90.55% |
| First calls with a cache in the trace | 37.01% | 38.49% |
| Calls that are not replayed, in the usable sessions | 39,769 | 41,050 |
| Usable sessions with a call that is not replayed | 22.89% | 23.18% |

So a replay claims the tool waits and the idle times of real sessions,
with each agent's context capped at the model's limit. It does not claim
the trace's context sizes.

The exact rules are at the top of [convert.py](convert.py). The reading of
the trace's `timestamp` field is explained at the top of
[trace_io.py](trace_io.py).

## Which sessions the files hold

The publisher describes the dataset as "uniformly-sampled agentic coding
sessions from GitHub Copilot non-enterprise users, covering June 1–7,
2026". Three limits follow for a fleet file:

- **Two days are read.** An archive files nearly every session under the day of its last event:
  50,404 of 50,524 usable sessions of 2026-06-01, and 53,880 of 53,987 of 2026-06-02.
  The others have their last event on an earlier day (114 and 99) or on a later day (6 and 8).
  A session that starts on 2026-06-01 and ends after midnight is in the
  archive of 2026-06-02 (381 usable sessions). So the fetch script takes both days, and the
  converter selects from both. With one day, a window loses its longest
  sessions. A session that ends on 2026-06-03 or later is still lost.
- **One weekday.** The example windows start on 2026-06-01, a Monday. The
  statistics are for the sessions filed under that day. They say nothing
  about a weekend or about the spread from day to day.
- **A session id that comes twice stops the run**, because the output
  would depend on the order of the input.

## The fleet files of the experiments

[fleets.manifest](fleets.manifest) lists every fleet file that an
experiment needs, one line for each file. One command builds them all:

```bash
python3 -m benchmarks.trace_replay.fleets --manifest benchmarks/trace_replay/fleets.manifest \
    --data "$DATA-slim" --out-dir "$OUT" --verify benchmarks/trace_replay/fleets.built
```

- **One file for each selection seed.** In a replay the harness's seed
  changes only the prompt text. So a replicate of an experiment is a fleet
  file drawn with its own selection seed: seed s of an experiment runs on
  the manifest line with selection seed s.
- **What the command writes.** `OUT/<workload_id>.json` for each line,
  `OUT/fleets.built` (each line with its id, SHA-256, calls, capped calls,
  pool size and active count) and `OUT/fleets.pools` (what two draws
  share). `OUT` must be outside the repository. [fleets.built](fleets.built)
  is the tracked copy of the table. `--verify` compares a build with it,
  so the same line gives the same bytes on every run.
- **Checks before any data is read.** Every line is checked first: its
  numbers, its id (two lines must not give one id), and its pool. The pool
  check reads an index of the data (`sessions.index.tsv` in the data
  folder), which the first run makes with one pass over the data.
- **All draws of a line group come from one window of one day.** A pool
  holds about twice the fleet size, so two draws share about half of their
  sessions (`fleets.pools`). A paper that uses five seeds of one line group
  must say "five draws from one window of one day".

- **Five draws are worth about 1.5 to 2 separate fleets.** The notes at
  the top of the manifest say it for each group, and `fleets.pools` has
  the number in its column `worth_fleets`.

### A call that is longer than its run

A manifest line that ends with the word `mark` (`convert
--mark-over-horizon`) is for a run against a stand-in server, which
answers each call after its `llm_ms`. Some calls of the trace are longer
than the whole run: the longest is 14.7 hours.

- The file keeps the trace's time in `llm_ms`.
- Each call whose `llm_ms` is above the horizon has `llm_over_horizon` =
  true. `scaling.horizon_ms` holds the horizon, and the id ends with
  `-mark`.
- The checker refuses a file where a mark is missing or wrong, and
  `fleet_check` prints the count. `fleets.built` has it in the column
  `marked_calls`. Its next column, `due_after_horizon`, counts the calls
  whose answer is due after the horizon on the file's own clock.
- A run cuts a marked call at the horizon, in every mode alike. It counts
  the call as open at the horizon, not as a failed turn.
- A line without the word gives a file with no mark and no
  `scaling.horizon_ms`. A real model server does not use `llm_ms`.

### Short twins, and what a file asks of a server

A replay sends each call with `max_tokens` = the file's `output_tokens`
and waits for the answer. So a run against a real server lasts as long as
the server needs for the file's output tokens:

```bash
python3 -m benchmarks.trace_replay.demand "$OUT"/ghcp-n48-s42-*.json
```

It prints calls, output tokens, uncached prompt tokens, the trace's LLM
seconds, calls for each agent (fewest and median), agents with fewer than
three calls, and the active count.

**Twin M** is the short twin for the cells. A manifest line with the word
`calls=<m>` (`convert --first-calls m`) is the twin of the same line
without the word:

- Every agent keeps its first m calls, and all of them if it has fewer.
- The sessions, arrivals, idle factor, horizon and selection seed are
  those of the long file. An agent with m calls or fewer is equal to the
  long file's agent. An agent with more ends right after its m-th call.
- The id has `m<m>` after the horizon.
- The rule for m, fixed before any run: the largest m at which every
  seed's file of a family (seeds 42 to 46) asks for at most 150,000
  output tokens. It gives 9 for the 48-agent capped files, 16 for the
  48-agent fit files and 9 for the 48-agent files of idle factor 10.

A cut at a shorter horizon is not used for an experiment. A horizon that
gives a short run is inside the arrival window, so it leaves half of the
agents with fewer than three calls, and an agent that is cut early looks
like a closed session to an eviction order. The word `draw=<horizon_s>`
(`convert --draw-horizon-s`) makes such a file with the sessions of the
line that has that horizon. An agent keeps its first call, also when that
call starts after the horizon. The manifest has two such files of seed 42,
for tests of the pipeline only.

More options of `convert`:

- `--fit` takes only sessions whose calls all fit the context and output
  limits, in the whole session. Such a fleet has 0 capped calls. About 27%
  of the usable sessions fit 28,672 tokens, and about 63% fit 131,072.
- `--max-context-tokens 131072` for a model with a longer window.

Each call of a trace fleet file has `llm_ms`, the time that the trace
recorded for the call, from its submit to the end of its answer. It is not
scaled by the idle factor. A stand-in for the model server can answer after
that time. The trace has no time to the first token, so `llm_ttft_ms` is
never written. A file without these keys is valid.

### Returning agents: fixed command times, long sessions, packed starts, bursts

Four more options of `convert` make a file for a replay that measures the
first tool command after an idle time (rules 12 to 14 at the top of
[convert.py](convert.py)). The manifest words are in brackets.

- `--sched` (`sched`). Each tool command gets `sched_ms`, its fixed time on
  the fleet clock (the clock of `arrival_ms`), from the file's own times:
  the agent's steps one after the other, a pause its `gap_ms`, a tool its
  `ms`, a call its `llm_ms`. It also gets `idle_before_ms`, the time since
  the end of the agent's tool before it, or since its arrival. A command is
  "after idle" when `idle_before_ms` is 30,000 or more. Such a command
  always runs a real operation: the operation of its class, also when the
  trace's tool took under 2,000 ms, and `analyze` with `"no_class": true`
  in the tool object when its names have no class (most are file edits).
  Every other tool is as without the option. No time and no token count
  changes.
- `--min-session-s L` (`least=<L>`). Only sessions that last L seconds or
  more in the trace.
- `--pack-starts-s P` (`pack=<P>`). The starts of the whole window lie in
  the first P seconds, in the trace's order. Nothing inside a session is
  scaled.
- `--burst B` (`burst=<B>`). B sessions return within 100 ms of each of
  three instants, at 1/4, 1/2 and 3/4 of the time from P to the horizon.
  The file holds the sessions of the file without the option, and the
  first 48 agents are equal in both. The moved sessions get another
  arrival, and more than that differs: `agent_id`, `numeric_id` and
  `repo_idx` are an agent's place in the file's order, so most agents
  after the first 48 have other ones, and the horizon cuts a moved agent
  at another call. So a burst file is not paired with its base file agent
  by agent. The build stops if an instant holds more than B sessions, the
  first 48 included.

Two times of the trace are on the clock of a `--sched` file that the file
without the option leaves out. The time of an LLM call that is not
replayed (no prompt token count) is a pause in front of the next step, so
`gap_ms`, `gap_after_tool_ms` or `end.gap_ms` is longer by it. And the
`sched_ms` of the tool of `end` holds the pause in front of that tool.
`end.gap_ms` is as without the option: the pauses before and after that
tool together. The pause before it is its `sched_ms` minus the end of the
last call on the file's clock.

Limits of these files, for the method of a paper (counts over the 24 E1
files of the manifest, from a check of every `sched_ms` against the
trace's own times):

- **Merged batches (rule 3).** When a call has several tool batches in
  front of it, the file's one tool starts after the idle time between
  them, later than the first batch did. 117 of the 298,315 tool commands
  are more than 30 s later than in the trace for this reason, and for 101
  of the 22,744 measured commands the file and the trace's times do not
  agree on whether the command is measured.
- **Overlapping events.** The clock runs one step after the other. Where
  the trace's events overlap, a later command is later in the file than in
  the trace: 100 commands by more than 30 s, 5 of them measured ones. No
  command is more than 30 s earlier than in the trace.
- **The 48-session files thin out.** They draw sessions of 1,200 s or more
  and run to 1,800 s, so fewer sessions are still active in the last
  600 s. Of the 261 measured commands of the three files, 177 lie in 300
  to 1,200 s (a mean of 29.5 for each 150 s) and 84 in 1,200 to 1,800 s
  (21.0 for each 150 s).
- **Capped prompts.** The files keep the context limit of 28,672 tokens,
  as every capped file does: 911 of the 1,356 calls of the 48-session file
  of seed 42 are capped. So "the token counts are the trace's"
  holds against the file without `--sched`, not against the trace.

`fleet_check` refuses a file that breaks the rules of the two keys: either
key on a call with no tool, a value that is negative or not finite, a
`sched_ms` below that of an earlier call of the agent, or a `sched_ms`
below the agent's `arrival_ms`. The harness reads
the keys as optional. The id of such a file has `r<5 hex>` after the
horizon.

The build prints, for each such file, the offered commands after idle from
P to the horizon (the measured ones) and how many of them run a real
operation, and the share of the window's sessions that last L seconds or
more. It writes the same counts to `OUT/fleets.returns`, and
[fleets.returns](fleets.returns) is the tracked copy. `fleets.built` keeps
19 columns on every line. The E1 lines of the manifest draw sessions of
1,200 s or more from the starts of 14:00 to 17:00 UTC of 2026-06-01:
2,572 of 7,673 sessions, 33.5%. Like every fleet file, the built files stay
outside the repository. Five short files of seed 42 are for a smoke
launch (`E1-T4`, `E1-LADDER`, `E1-RAMP`, `E1-C0`): each is its own draw
from the pool, not a cut of a longer file.

### The check file: a quiet time before the horizon

Two more options make a file for a check that reads the sandboxes' memory
after their tools, while every sandbox is live and runs no command (rule
15 at the top of [convert.py](convert.py)). Both need `--sched`.

- `--quiet-s Q` (`quiet=<Q>`). No tool command ends in the last Q seconds
  before the horizon. A session keeps its calls up to the call whose tool
  is its last one that ends by the horizon minus Q on the file's clock,
  where a tool that runs a guest operation counts as 2,000 ms or longer.
  Every later call and tool is cut, and so is a tool of `end`. A session
  with no tool in time is not a candidate. `end` has no tool, and
  `end.gap_ms` is the time from the last tool's end to the horizon. This
  pause is the rule's, not the trace's: a real model server answers the
  last call faster than the trace did, and a pause counted from the
  trace's answer would let the session end, and its sandbox go, before
  the horizon. No kept step changes its `op` or a time.
- `--min-guest-commands K` (`guest=<K>`). Only sessions with K or more
  tools that run a guest operation (not a sleep) in the file.

The manifest has one such file, `E1-VM16`, for the 16-VM check of E1: 16
sessions of seed 42 for 300 s with `quiet=60 guest=3`, drawn from the
1,025 sessions of 300 s or more that have 3 such tools before 240 s. Its
sessions run 3 to 10 guest operations each (68 together, a mean of 4.25)
in 7 to 36 tool commands (274 together, a mean of 17.1). A session of
the 672-session files runs a mean of 4.2 to 4.6 guest operations (a
median of 3) in a mean of 19.1 to 20.0 tool commands, in 1,200 s. The
last tool command of the file ends at 237.9 s on the file's clock.

### The token unit

The prompts of a fleet file are filler text. The replay sends
`scaling.chars_per_token` characters of it for one token of the file. The
model server counts its own tokens, and of the filler (`tok` and six hex
digits a word) it makes one token from about 1.56 characters (1.53 to
1.60 over 240 texts). With 4 characters a token, a prompt near the
context limit of 28,672 tokens would be about 2.56 times that limit for
the server, and the server refuses such a call.

So the lines whose runs send sessions to a real model server have the
manifest word `cpt=1.52` (rule 17 of [convert.py](convert.py)): the 43
lines of returning agents in `fleets.manifest` (the experiments whose
name starts with `E1`) and the lines of `fleets_c8.manifest`. With it the
server counts no more tokens than the file does, and the file's cap at
the context limit holds for the server too. The unit is in the id in
clear (`t1.52`), so a file of 4 characters a token and a file of 1.52
never share an id. No call, token count, time or session of a file
depends on the unit: a file of 1.52 differs from the file of 4 in
`workload_id` and `scaling.chars_per_token`, and in nothing else.
`--chars-per-token X` on the build command replaces the value on every
line with the word, so one command rebuilds those files with another
unit.

The other 99 lines of `fleets.manifest` keep 4 characters a token. Runs
were made on their files, and the rows of those runs name a file by its
id and checksum, so a build gives those same files. A new run of one of
these lines against a real model server needs the word first.

### The eight-server experiment (C8): draws apart, a short id

The lines of the eight-server experiment are in their own manifest,
`fleets_c8.manifest`, with their own tables `fleets_c8.built` and
`fleets_c8.returns`: their seeds (2000 to 2003) do not start at 42 as
every group of `fleets.manifest` does. The pool is the sessions that
start on 2026-06-02 from 14:00 to 17:00 UTC and last 1,200 s or more,
with the other rules of the files of returning agents above. Two words
of the manifest (rule 16 of [convert.py](convert.py)):

- `apart=<group>`. The lines of one group draw in manifest order, each
  from the pool without the sessions of the lines above it. So no two
  files of the group share a session. They need one pool.
- `short`. The id `ghcp-n<N>-s<seed>-<MMDD>T<HHMM>h<horizon_s>t<x>q<5 hex>-mark`,
  where the hex is a hash of the whole long id. It is for a line whose
  long id is above 48 characters: the lines of this experiment, and the
  lines of returning agents in `fleets.manifest`.

The manifest has ten lines. Five are for 48 sessions on each of the
eight model servers: `C8` with 384 sessions for the seeds 2001, 2002 and
2003, `C8-smoke` with 384 and `C8-probe` with 336 for seed 2000 (seven
busy servers). Five are for 24 sessions a server, with half the
sessions: 192, and 168 for the probe. A launch runs on the files of one
size, never on both. Group g of a file is sessions 48g to 48g + 47, or
24g to 24g + 23, in the file's order.

The three `C8` files of 192 are in the group of the first five files, so
all eight share no session. The window's pool cannot hold all ten files:
it has 2,574 sessions, the ten files need 2,808, and after eight files
126 are left. So the smoke's two files of 192 and 168 draw from the next
three hours of the same day, 17:00 to 20:00 UTC (a pool of 1,758), in a
group of their own. They serve the smoke's checks only: no launch of the
experiment runs on a session of the next window. Its sessions are a
little lighter: 55% to 58% of the calls are capped at the context limit,
against 65% to 67% in the smoke's files of the first window, with about
the same number of calls for each session (22.4 to 23.5 in the four
files).

`fleet_apart.py` checks that fleet files share no session with each other
and with every other draw that it is given (fleet files, folders of them,
`manifest.jsonl` draws, id lists):

```bash
python3 -m benchmarks.trace_replay.fleet_apart --files "$OUT"/ghcp-n*-s200*.json \
    --against "$E1_OUT" OTHER_FOLDERS... SIM_ID_LIST
```

It ends with `RESULT APART ...` and exit code 0, or `RESULT SHARED ...`
and exit code 1.

The active-count curve of a fleet file (how many agents are in an LLM call
or in a tool at one time), from the file alone:

```bash
python3 -m benchmarks.trace_replay.active "$OUT"/ghcp-n768-s42-*.json --levels 16,32,64,128
```

The id of a fleet file holds every option that changes its content:
`ghcp-n<N>-s<seed>-<MMDD>T<HHMM>w<window_s>f<factor>[h<horizon_s>]`, then
`t<x>` for a token unit that is not 4 characters a token (`t1.52`),
`c128k` for a context limit of 131,072, `-fit`, `-scale`, `-mark`, and
`-x<6 hex>` if a rarer option is not at its default. `-n<N>-s<seed>` is
always first. The id holds the window's start to the second: `<HHMM>` is
`<HHMMSS>` when the seconds are not 0, and the year stands in front when it
is not 2026. A start with a part of a second is refused, and so is a
number with more than 6 significant digits.

## Same input, same bytes

A fleet file holds no clock time of its making and no value of the host.
The same data, window, seed and options give the same bytes. The command
prints `workload_sha`, the first 16 hex digits of the file's SHA-256, which
is the value for the `workload_sha` column of a results row.

To make a fleet file from a list of session ids, with no sampling (the
agents equal those of a sampled file that holds the same sessions):

```bash
python3 -m benchmarks.trace_replay.convert --data "$DATA-slim" \
    --session-ids ID1,ID2,ID3 --window-start 2026-06-01T14:00:00Z \
    --idle-compression 60 --out fleet.json
```
