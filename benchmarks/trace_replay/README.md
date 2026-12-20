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

The active-count curve of a fleet file (how many agents are in an LLM call
or in a tool at one time), from the file alone:

```bash
python3 -m benchmarks.trace_replay.active "$OUT"/ghcp-n768-s42-*.json --levels 16,32,64,128
```

The id of a fleet file holds every option that changes its content:
`ghcp-n<N>-s<seed>-<MMDD>T<HHMM>w<window_s>f<factor>[h<horizon_s>]`, then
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
