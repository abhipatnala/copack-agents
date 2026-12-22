"""Build every fleet file that a manifest lists, one file for each selection seed.

    python3 -m benchmarks.trace_replay.fleets --manifest benchmarks/trace_replay/fleets.manifest \
        --data DATA --out-dir OUT [--verify benchmarks/trace_replay/fleets.built]

In a replay the harness's seed changes only the prompt text. So a replicate
of an experiment is a fleet file drawn with its own selection seed, and
seed s of an experiment runs on the file drawn with selection seed s.

The manifest is a text file. A line that starts with `#` is a comment.
Every other line names one fleet file, with nine fields, and then the
words `mark`, `draw=<horizon_s>` and `calls=<m>`, each or none:

    experiments n idle_factor window_start window_s horizon_s context fit seed [mark] [draw=<horizon_s>] [calls=<m>]

Four more words make a file of returning agents (rules 12 to 14 at the top
of `convert.py`), each or none:

- `sched`: each tool command has `sched_ms`, its fixed time on the file's
  own clock, and `idle_before_ms`. A tool command after an idle time of
  30 s or more runs the operation of its class, or `analyze` with the mark
  `no_class` if its names have no class.
- `least=<s>`: only sessions that last this many seconds or more in the trace.
- `pack=<s>`: the starts of the whole window lie in the first seconds, in
  the trace's order.
- `burst=<B>`: B sessions return within 100 ms of each of three instants.
  Needs `sched`, `pack=` and a horizon.

Two more words make a check file (rule 15 of `convert.py`), each or none:

- `quiet=<s>`: no tool command ends in the last seconds before the
  horizon, and every session idles to the horizon. Needs `sched` and a horizon.
- `guest=<k>`: only sessions with k or more tools that run a guest
  operation (not a sleep) in the file. Needs `sched`.

The id of such a file has `r<5 hex>` after the horizon. Its line of
`fleets.built` has the 19 columns of every line. The build prints the
file's offered commands after idle and writes them, with the share of
long sessions, into `OUT/fleets.returns` (RETURN_COLUMNS).

Three more words, each or none:

- `cpt=<x>`: the token unit, the file's `scaling.chars_per_token` (rule
  17 of `convert.py`): the replay sends x characters of filler text for
  one token of the file. At 4 the id is as without the word; another
  value is in the id as `t<x>`. `--chars-per-token X` replaces x on every
  line with the word, so one command rebuilds all of them with another
  value.
- `apart=<group>`: the lines of one group draw in manifest order, each
  from the pool without the sessions of the earlier lines, so no two
  files of the group share a session (rule 16 of `convert.py`). They need
  one pool. The earlier lines' sizes and seeds are in the id's hash.
- `short`: the short form of the id (rule 16), for a line whose id would
  be above 48 characters.

- `calls=<m>`: twin M of the line without the word. Every agent keeps its
  first m calls (all of them if it has fewer). The sessions, the arrivals
  and the horizon are those of that line. The id has `m<m>`.

- `draw=<horizon_s>`: a short twin of the line that has this horizon and
  the same other fields. The twin has that line's sessions and is cut at
  its own, shorter `horizon_s`. An agent keeps its first call, also when
  that call starts after the horizon. The id has `d<horizon_s>`.

- `mark`: for a run against a stand-in server, which waits each call's
  `llm_ms`. Each call whose `llm_ms` is above the horizon gets
  `llm_over_horizon` = true, the file holds `scaling.horizon_ms`, and the
  id ends with `-mark`. `fleets.built` gives the count of marked calls.
  A line without the word gives a file with none of the three.

- `experiments`: the names of the experiments that need the file, joined with `,`.
- `n`: the fleet size. `idle_factor`: idle time between user turns is divided by it.
- `window_start` (UTC) and `window_s`: sessions that start in this window are the pool.
- `horizon_s`: the run is cut this many seconds after its start, or `-` for no cut.
- `context`: the model's context limit in tokens. `fit`: `yes` takes only
  sessions that need no cut, so the file has 0 capped calls. `seed`: the selection seed.

What the command does, in this order:

1. It reads the manifest and checks every line with no data: the numbers,
   the id (two lines must not give one id), the output folder.
2. It reads the index of the data (`sessions.index.tsv` in the data
   folder: one row for each usable session, with its start time and its
   largest prompt). If the index is missing or the shards changed, one pass
   over the data makes it. A line that asks for more sessions than its
   window holds stops the run here, before any shard is read for a fleet.
3. One pass over the data reads the sessions of all windows. Then it
   builds each file as `convert.py` would with the line's options, so the
   same line gives the same bytes on every run.
4. It writes `OUT/<workload_id>.json` for each line, `OUT/fleets.built`
   (each line with its id, its SHA-256 and its counts) and
   `OUT/fleets.pools` (how many sessions each pool holds and how many
   sessions two draws with different seeds share), and, if a line is of
   returning agents, `OUT/fleets.returns` (each such line with its counts).

The built files come from the trace archives, so OUT must be outside the
repository. Only the manifest, `fleets.built` (ids and checksums, no
trace data) and `fleets.returns` (counts, no trace data) are tracked.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from .active import active_curve
from .convert import (
    ReplayParams, build_fleet, default_workload_id, fleet_bytes, place_bursts, return_counts, sample_candidates,
    window_candidates,
)
from .fleet_check import MAX_AGENTS, WORKLOAD_RE, marked_calls
from .trace_io import (
    CLI_ERRORS, TraceError, cli_error_text, iter_file, iter_sessions, parse_ts_ms, session_events, shard_paths,
    unique_sessions,
)

INDEX_NAME = "sessions.index.tsv"
INDEX_MAGIC = "# copack-trace-index/1"
NAME_RE = re.compile(r"[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+)*")
APART_RE = re.compile(r"[A-Za-z0-9_.-]+")
FIELDS = "experiments n idle_factor window_start window_s horizon_s context fit seed"
# The first 16 columns are as they were. Three columns follow: `mark` (yes or
# no), `marked_calls` (calls with `llm_over_horizon`: their llm_ms is above
# the horizon) and `due_after_horizon` (calls whose answer is due after the
# horizon on the file's own clock, marked or not; `-` with no horizon).
BUILT_HEADER = (f"# {FIELDS} workload_id sha256 calls capped_calls pool active_max active_mean "
                "mark marked_calls due_after_horizon")
MAX_OUTPUT_TOKENS = ReplayParams().max_output_tokens  # the manifest does not change it
# Nine words can follow the nine fields of a manifest line: `mark`,
# `draw=<horizon_s>`, `calls=<m>`, the four of a file of returning agents,
# and the two of a check file.
MAX_WORDS = 9
RETURN_WORDS_TEXT = ("a file of returning agents can also have `sched`, `least=<s>`, `pack=<s>` and `burst=<B>`, "
                     "and a check file `quiet=<s>` and `guest=<k>`; any line `cpt=<x>`, `apart=<group>` and `short`")
# A line of returning agents (one of the last four words) has its 19
# columns of fleets.built as every line, and one line of OUT/fleets.returns:
# its nine fields, its workload id, and these columns.
# `window_sessions`: the sessions that start in the window and give a call.
# `long_sessions`: those of them that last `least_s` or more. `after_idle`:
# the tool commands whose idle_before_ms is 30,000 or more, in the whole file.
# `measured`: those of them whose sched_ms is at or after `pack_s` and before
# the horizon. `*_real`: those that run a real operation, not a sleep.
# `measured_no_class`: those of `measured_real` whose tool has no class of
# its own and runs `analyze` (the mark `no_class` in the file).
# `at_instants`: the tool commands after idle in the 100 ms of each burst instant.
RETURN_COLUMNS = ("sched least_s pack_s burst window_sessions long_sessions sched_commands "
                  "after_idle after_idle_real measured measured_real measured_no_class at_instants")
RETURN_HEADER = f"# {FIELDS} workload_id {RETURN_COLUMNS}"
RETURNS_NAME = "fleets.returns"


class ManifestError(ValueError):
    """A manifest line that cannot be built. The message names the line."""


@dataclass(frozen=True)
class Line:
    number: int  # line number in the manifest
    text: str  # the line as written, fields joined with one space
    experiments: str
    n: int
    seed: int
    window_start_ms: float
    window_ms: float
    fit: bool
    context: int
    idle_factor: float
    horizon_ms: float | None
    mark: bool = False  # the word `mark` after the nine fields: calls over the horizon are marked
    # The word `draw=<horizon_s>`: a short twin. The sessions are drawn as the
    # line with that horizon draws them, and the file is cut at `horizon_ms`.
    draw_horizon_ms: float | None = None
    # The word `calls=<m>`: twin M of the line without the word. Every agent
    # keeps its first m calls. The pool, the draw and the horizon stay.
    first_calls: int | None = None
    # The words of a file of returning agents (rules 12 to 14 of convert.py).
    sched: bool = False  # `sched`: each tool command has its fixed time
    least_ms: float | None = None  # `least=<s>`: only sessions that last this long
    pack_ms: float | None = None  # `pack=<s>`: the window's starts lie in the first seconds
    burst: int | None = None  # `burst=<B>`: B sessions return at each of three instants
    # The words of a check file (rule 15 of convert.py).
    quiet_ms: float | None = None  # `quiet=<s>`: no tool command ends in the last seconds before the horizon
    guest: int | None = None  # `guest=<k>`: only sessions with k or more tools that run a guest operation
    # The words of rule 16 of convert.py, and `cpt=<x>`.
    cpt: float | None = None  # `cpt=<x>`: the file's chars_per_token; --chars-per-token replaces it
    short: bool = False  # `short`: the short form of the id
    apart: str | None = None  # `apart=<group>`: the group of draws that share no session
    apart_after: str | None = None  # the earlier lines of the group, `<group>:<n>/<seed>,...`

    def params(self, dates: tuple[str, ...]) -> ReplayParams:
        return ReplayParams(
            max_context_tokens=self.context, idle_compression=self.idle_factor,
            horizon_ms=self.horizon_ms, fit=self.fit, dates=dates, mark_over_horizon=self.mark,
            draw_horizon_ms=self.draw_horizon_ms, first_calls=self.first_calls,
            sched=self.sched, min_session_ms=self.least_ms, pack_ms=self.pack_ms, burst=self.burst,
            quiet_ms=self.quiet_ms, min_guest_commands=self.guest,
            chars_per_token=ReplayParams().chars_per_token if self.cpt is None else self.cpt,
            apart=self.apart_after, short_id=self.short,
        )

    def returns(self) -> bool:
        """A file of returning agents: its line of the built table has the columns of RETURN_COLUMNS."""
        return (self.sched or self.least_ms is not None or self.pack_ms is not None or self.burst is not None
                or self.quiet_ms is not None or self.guest is not None)

    def pool_key(self) -> tuple:
        """Lines with one key draw from one pool. The mark does not change the pool.

        A twin has the key of its long line: the pool's horizon is the draw horizon.
        """
        horizon = self.horizon_ms if self.draw_horizon_ms is None else self.draw_horizon_ms
        return (self.window_start_ms, self.window_ms, self.idle_factor, horizon, self.context, self.fit,
                self.least_ms, self.pack_ms, self.quiet_ms, self.guest)

    def group_key(self) -> tuple:
        """Lines with one key differ only in the selection seed (and the experiments' names)."""
        return (self.n, self.mark, self.horizon_ms, self.first_calls, self.sched, self.burst) + self.pool_key()


def _number(text: str, what: str, where: str, integer: bool = False) -> float:
    try:
        value = int(text) if integer else float(text)
    except ValueError:
        raise ManifestError(f"{where}: {what} {text!r} is not {'an integer' if integer else 'a number'}") from None
    if not math.isfinite(value):
        raise ManifestError(f"{where}: {what} must be a finite number")
    return value


def parse_manifest(text: str, dates: tuple[str, ...], chars_per_token: float | None = None) -> list[Line]:
    """Check every line with no data. Raises ManifestError with the line's number.

    `chars_per_token`, if given, replaces the value of every line with the word `cpt=`.
    """
    lines: list[Line] = []
    ids: dict[str, int] = {}
    groups: dict[str, list[Line]] = {}  # the lines of each `apart=` group, in manifest order
    if chars_per_token is not None and not (math.isfinite(chars_per_token) and chars_per_token > 0):
        raise ManifestError("--chars-per-token must be a finite number above 0")
    for number, raw in enumerate(text.splitlines(), 1):
        parts = raw.split()
        if not parts or parts[0].startswith("#"):
            continue
        where = f"manifest line {number}"
        words, parts = parts[9:], parts[:9]
        if len(parts) != 9 or len(set(words)) != len(words) or len(words) > MAX_WORDS:
            raise ManifestError(f"{where}: needs 9 fields ({FIELDS}) and then each of `mark`, `draw=<horizon_s>` "
                                f"and `calls=<m>` at most once, has {len(parts) + len(words)}; {RETURN_WORDS_TEXT}")
        mark, draw, first_calls = False, None, None
        sched, least, pack, burst = False, None, None, None
        quiet, guest = None, None
        cpt, short, apart = None, False, None
        for word in words:
            if word == "mark":
                mark = True
            elif word.startswith("draw=") and draw is None:
                draw = _number(word[len("draw="):], "draw horizon", where) * 1000.0
            elif word.startswith("calls=") and first_calls is None:
                first_calls = int(_number(word[len("calls="):], "calls", where, integer=True))
            elif word == "sched":
                sched = True
            elif word.startswith("least=") and least is None:
                least = _number(word[len("least="):], "least session length", where) * 1000.0
            elif word.startswith("pack=") and pack is None:
                pack = _number(word[len("pack="):], "packed starts", where) * 1000.0
            elif word.startswith("burst=") and burst is None:
                burst = int(_number(word[len("burst="):], "burst", where, integer=True))
            elif word.startswith("quiet=") and quiet is None:
                quiet = _number(word[len("quiet="):], "quiet time", where) * 1000.0
            elif word.startswith("guest=") and guest is None:
                guest = int(_number(word[len("guest="):], "guest commands", where, integer=True))
            elif word.startswith("cpt=") and cpt is None:
                cpt = _number(word[len("cpt="):], "chars per token", where) if chars_per_token is None else chars_per_token
                if not cpt > 0:
                    raise ManifestError(f"{where}: cpt must be above 0")
            elif word == "short":
                short = True
            elif word.startswith("apart=") and apart is None:
                apart = word[len("apart="):]
                if not APART_RE.fullmatch(apart):
                    raise ManifestError(f"{where}: apart must be a name of letters, digits, _ . -")
            else:
                raise ManifestError(f"{where}: after the 9 fields come only the words `mark`, `draw=<horizon_s>` "
                                    f"and `calls=<m>`, not {word!r}; {RETURN_WORDS_TEXT}")
        names, n, factor, start, window, horizon, context, fit, seed = parts
        if not NAME_RE.fullmatch(names):
            raise ManifestError(f"{where}: experiments must be names of letters, digits, _ . - joined with ','")
        if fit not in ("yes", "no"):
            raise ManifestError(f"{where}: fit must be yes or no")
        line = Line(
            number=number, text=" ".join(parts), experiments=names,
            n=int(_number(n, "n", where, integer=True)), seed=int(_number(seed, "seed", where, integer=True)),
            window_start_ms=_parse_start(start, where), window_ms=_number(window, "window_s", where) * 1000.0,
            fit=fit == "yes", context=int(_number(context, "context", where, integer=True)),
            idle_factor=_number(factor, "idle_factor", where),
            horizon_ms=None if horizon == "-" else _number(horizon, "horizon_s", where) * 1000.0,
            mark=mark, draw_horizon_ms=draw, first_calls=first_calls,
            sched=sched, least_ms=least, pack_ms=pack, burst=burst, quiet_ms=quiet, guest=guest,
            cpt=cpt, short=short, apart=apart,
        )
        if apart is not None:
            # Rule 16: the lines of one group draw in manifest order, each from the pool
            # without the sessions of the earlier ones. So they need one pool.
            earlier = groups.setdefault(apart, [])
            if earlier and earlier[0].pool_key() != line.pool_key():
                raise ManifestError(f"{where}: apart={apart} needs the pool of line {earlier[0].number}: "
                                    "the same window, idle factor, horizon, context, fit and selection words")
            after = ",".join(f"{e.n}/{e.seed}" for e in earlier)
            line = replace(line, apart_after=f"{apart}:{after}")
            earlier.append(line)
        if line.pack_ms is not None and line.pack_ms > line.window_ms:
            raise ManifestError(f"{where}: pack must not be above window_s")
        if not 1 <= line.n <= MAX_AGENTS:
            raise ManifestError(f"{where}: n must be 1 to {MAX_AGENTS}")
        if line.seed < 0:
            raise ManifestError(f"{where}: seed must be 0 or more")
        if line.window_ms <= 0:
            raise ManifestError(f"{where}: window_s must be above 0")
        try:
            line.params(dates).validate()  # idle factor 0, a horizon of 0, a context limit that is too small
            wid = default_workload_id(line.n, line.seed, line.window_start_ms, line.window_ms, line.params(dates))
        except ValueError as exc:
            raise ManifestError(f"{where}: {exc}") from None
        if not WORKLOAD_RE.fullmatch(wid):
            raise ManifestError(f"{where}: the id {wid!r} does not match the contract's pattern [A-Za-z0-9_.-]{{1,48}}")
        if wid in ids:
            raise ManifestError(f"{where}: gives the id {wid} of line {ids[wid]}; name both experiments on one line")
        ids[wid] = number
        lines.append(line)
    if not lines:
        raise ManifestError("the manifest names no fleet file")
    if chars_per_token is not None and not any(line.cpt is not None for line in lines):
        raise ManifestError("--chars-per-token: no line of the manifest has the word cpt=")
    return lines


def _parse_start(text: str, where: str) -> float:
    try:
        return parse_ts_ms(text)
    except TraceError as exc:
        raise ManifestError(f"{where}: window_start: {exc}") from None


# --- the index: one row for each usable session ---------------------------------

def _fingerprint(data_dir: Path) -> str:
    """Changes when a shard is added, removed or has another size."""
    parts = [f"{p.parent.name}/{p.name}:{p.stat().st_size}" for p in shard_paths(data_dir)]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def build_index(data_dir: Path) -> list[tuple[str, str, float, int, int, int]]:
    """One pass over the data: (date, session_id, start_ms, calls, max_need, max_completion)."""
    rows = []
    for path in shard_paths(data_dir):
        date = path.parent.name[len("date="):]
        for session in iter_file(path):
            try:
                events = session_events(session)
            except TraceError:
                continue
            calls = [e for e in events if e.kind == "llm" and e.usable]
            if not calls:
                continue
            rows.append((
                date, session["session_id"], events[0].start_ms, len(calls),
                max(e.prompt + max(e.completion, 1) for e in calls), max(e.completion for e in calls),
            ))
    return rows


def load_index(data_dir: Path, index_path: Path, log=print) -> list[tuple[str, str, float, int, int, int]]:
    """Read the index, or make it with one pass over the data if it is missing or stale."""
    if not shard_paths(data_dir):
        raise FileNotFoundError(f"no shards under the data folder '{data_dir.name}'; run scripts/fetch_copilot_traces.sh first")
    head = f"{INDEX_MAGIC} {_fingerprint(data_dir)}"
    if index_path.is_file():
        text = index_path.read_text(encoding="utf-8").splitlines()
        if text and text[0] == head:
            rows = []
            for line in text[1:]:
                date, sid, start, calls, need, completion = line.split("\t")
                rows.append((date, sid, float(start), int(calls), int(need), int(completion)))
            return rows
    log(f"index: reading {len(shard_paths(data_dir))} shards once (the index is missing or the shards changed)")
    rows = build_index(data_dir)
    body = "".join(f"{d}\t{sid}\t{start!r}\t{calls}\t{need}\t{completion}\n" for d, sid, start, calls, need, completion in rows)
    tmp = index_path.with_name(index_path.name + ".part")
    tmp.write_text(head + "\n" + body, encoding="utf-8")
    os.replace(tmp, index_path)
    return rows


def pool_ids(line: Line, index: list[tuple[str, str, float, int, int, int]]) -> set[str]:
    """The ids of the usable sessions in the line's window, by the index (with `fit`: those that need no cut)."""
    out = set()
    for _, sid, start, _, need, completion in index:
        if not 0.0 <= start - line.window_start_ms < line.window_ms:
            continue
        if line.fit and (need > line.context or completion > MAX_OUTPUT_TOKENS):
            continue
        out.add(sid)
    return out


def check_pools(lines: list[Line], index: list[tuple[str, str, float, int, int, int]]) -> dict[tuple, set[str]]:
    """Refuse a line that asks for more sessions than its window holds. No shard is read here."""
    pools: dict[tuple, set[str]] = {}
    for line in lines:
        key = (line.window_start_ms, line.window_ms, line.context, line.fit)
        if key not in pools:
            pools[key] = pool_ids(line, index)
        if line.n > len(pools[key]):
            kind = "sessions that fit" if line.fit else "usable sessions"
            raise ManifestError(
                f"manifest line {line.number}: asks for {line.n} sessions, and its window holds {len(pools[key])} {kind}"
            )
    # Rule 16: the lines of one `apart=` group share no session, so together they need that many.
    asked: dict[str, int] = {}
    for line in lines:
        if line.apart is None:
            continue
        asked[line.apart] = asked.get(line.apart, 0) + line.n
        held = len(pools[(line.window_start_ms, line.window_ms, line.context, line.fit)])
        if asked[line.apart] > held:
            raise ManifestError(f"manifest line {line.number}: the group apart={line.apart} asks for "
                                f"{asked[line.apart]} sessions up to this line, and its window holds {held}")
    return pools


# --- the build -------------------------------------------------------------------

def build_all(lines: list[Line], data_dir: Path, index: list, dates: tuple[str, ...]):
    """Yield (line, workload_id, bytes, fleet, pool size, counts) for each line, in manifest order.

    `counts` is `convert.return_counts` of the file: {} for a line that is not of returning agents.
    """
    pools = check_pools(lines, index)
    needed = set().union(*pools.values())
    # unique_sessions: an id that comes twice in the data stops the run.
    sessions = {s["session_id"]: s for s in unique_sessions(iter_sessions(data_dir)) if s["session_id"] in needed}
    candidates: dict[tuple, dict] = {}
    tallies: dict[tuple, dict[str, int]] = {}
    drawn = []
    taken: dict[str, set[str]] = {}  # rule 16: the sessions of the earlier lines of each `apart=` group
    for line in lines:  # every draw is made before the first file is built
        key = line.pool_key()
        if key not in candidates:
            pool = pools[(line.window_start_ms, line.window_ms, line.context, line.fit)]
            tallies[key] = {}
            candidates[key] = window_candidates(
                (sessions[sid] for sid in sorted(pool)), line.window_start_ms, line.window_ms, line.params(dates),
                tallies[key] if line.least_ms is not None else None)
        free = candidates[key]
        if line.apart is not None:
            used = taken.setdefault(line.apart, set())
            free = {sid: c for sid, c in free.items() if sid not in used}
        try:
            selected = sample_candidates(free, line.n, line.seed)
            if line.burst is not None:
                selected = place_bursts(selected, line.params(dates), line.seed)
            drawn.append(selected)
        except ValueError as exc:  # the horizon can leave fewer sessions than the index counts
            after = "" if line.apart is None else f" (without the earlier draws of the group apart={line.apart})"
            raise ManifestError(f"manifest line {line.number}: {exc}{after}") from None
        if line.apart is not None:
            used.update(str(session["session_id"]) for _, session in selected)
    for line, selected in zip(lines, drawn):
        params = line.params(dates)
        wid = default_workload_id(line.n, line.seed, line.window_start_ms, line.window_ms, params)
        fleet, _ = build_fleet(selected, params, line.seed, wid, line.window_start_ms, line.window_ms)
        counts = return_counts(fleet, params, tallies[line.pool_key()])
        yield line, wid, fleet_bytes(fleet), fleet, len(candidates[line.pool_key()]), counts


def due_after_horizon(fleet: dict, horizon_ms: float) -> int:
    """Calls whose answer is due after the horizon on the file's own clock.

    The clock: each agent's steps run one after the other from its
    `arrival_ms`, a tool lasts its `ms` and a call its `llm_ms`. A run has
    another clock, so this is what the file alone says. The count holds
    the marked calls.
    """
    count = 0
    for agent in fleet["agents"]:
        t = agent["arrival_ms"]
        for call in agent["calls"]:
            t += call["gap_ms"] + (call["tool"]["ms"] or 0.0 if call["tool"] else 0.0) + call["gap_after_tool_ms"]
            t += call["llm_ms"]
            count += t > horizon_ms
    return count


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000.0:g}"


def return_columns(line: Line, counts: dict) -> str:
    """The columns of RETURN_COLUMNS for a line of returning agents. `-` where the line has no such number."""
    numbers = [counts.get(key, "-") for key in ("window_sessions", "long_sessions", "sched_commands", "after_idle",
                                                "after_idle_real", "measured", "measured_real", "measured_no_class")]
    instants = ",".join(str(n) for n in counts["at_instants"]) if "at_instants" in counts else "-"
    return " ".join(str(x) for x in ["yes" if line.sched else "no", _seconds(line.least_ms), _seconds(line.pack_ms),
                                     "-" if line.burst is None else line.burst, *numbers, instants])


def return_text(line: Line, wid: str, counts: dict) -> str:
    """One line that the build prints for a file of returning agents: its offered commands and the long sessions."""
    parts = [f"{wid}: {line.n} sessions"]
    if "measured" in counts:
        window = f"from {_seconds(line.pack_ms or 0.0)} s" + ("" if line.horizon_ms is None else f" to {_seconds(line.horizon_ms)} s")
        parts.append(f"offered first commands after idle {window}: {counts['measured']} "
                     f"({counts['measured_real']} real operations, {counts['measured_no_class']} of them with a tool "
                     f"of no class); in the whole file: {counts['after_idle']} "
                     f"({counts['after_idle_real']} real operations)")
    if "at_instants" in counts:
        parts.append("commands after idle at the burst instants: " + ", ".join(str(n) for n in counts["at_instants"]))
    if counts.get("window_sessions"):
        share = 100.0 * counts["long_sessions"] / counts["window_sessions"]
        parts.append(f"sessions of {_seconds(line.least_ms)} s or more: {counts['long_sessions']} of "
                     f"{counts['window_sessions']} in the window ({share:.1f}%)")
    return "; ".join(parts)


def worth_fleets(seeds: int, mean_share: float) -> float:
    """How many separate fleets `seeds` draws are worth, if two draws share `mean_share` of their sessions.

    A simple model for a mean of per-session values: the means of two
    draws are correlated by the share of sessions that they have in
    common. Then k draws are worth k / (1 + (k - 1) x share) separate
    fleets. With no shared session that is k, and with one fleet drawn k
    times it is 1.
    """
    return seeds / (1.0 + (seeds - 1) * mean_share)


def overlap_report(built: list[tuple[Line, dict, int]]) -> list[str]:
    """For each group of lines that differ only in the seed: the pool, and what two draws share."""
    groups: dict[tuple, list[tuple[Line, set[str], int]]] = {}
    for line, fleet, pool in built:
        refs = {a["session_ref"] for a in fleet["agents"]}
        groups.setdefault(line.group_key(), []).append((line, refs, pool))
    out = ["# n idle_factor window_start window_s horizon_s context fit | seeds pool pool/n "
           "shared_min shared_mean shared_max shared_mean/n distinct_sessions worth_fleets"]
    for members in groups.values():
        line, _, pool = members[0]
        shared = [len(a & b) for (_, a, _), (_, b, _) in itertools.combinations(members, 2)]
        distinct = len(set().union(*(refs for _, refs, _ in members)))
        fields = line.text.split()[1:8]
        share = sum(shared) / len(shared) / line.n if shared else 0.0
        stats = "- - - -" if not shared else (
            f"{min(shared)} {sum(shared) / len(shared):.1f} {max(shared)} {share:.3f}")
        out.append(f"{' '.join(fields)} | {len(members)} {pool} {pool / line.n:.2f} {stats} {distinct} "
                   f"{worth_fleets(len(members), share):.2f}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the fleet files of a manifest (copack-fleet/1)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", required=True, help="folder with date=YYYY-MM-DD/shard-*.jsonl.gz")
    ap.add_argument("--out-dir", required=True, help="a folder outside the repository")
    ap.add_argument("--index", default=None, help=f"the index file (default: {INDEX_NAME} in the data folder)")
    ap.add_argument("--verify", default=None, help="a built table to compare with: exit code 1 if an id or checksum differs")
    ap.add_argument("--check-only", action="store_true", help="check the manifest and the pools, and build nothing")
    ap.add_argument("--chars-per-token", type=float, default=None,
                    help="replace the value of every line with the word cpt= (the token unit: characters of filler "
                         "text for one token of the file)")
    args = ap.parse_args(argv)
    try:
        return _run(ap, args)
    except CLI_ERRORS as exc:  # one line, exit code 2, no path of the host
        ap.error(cli_error_text(exc))


def _run(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    data_dir, out_dir = Path(args.data), Path(args.out_dir)
    repo_root = Path(__file__).resolve().parents[2]
    if repo_root in out_dir.resolve().parents or out_dir.resolve() == repo_root:
        ap.error("--out-dir is inside the repository; built fleet files stay outside it")
    if not out_dir.is_dir():
        ap.error(f"--out-dir: the folder '{out_dir.name}' does not exist")
    dates = tuple(sorted({p.parent.name[len("date="):] for p in shard_paths(data_dir)}))
    lines = parse_manifest(Path(args.manifest).read_text(encoding="utf-8"), dates, args.chars_per_token)
    want = None
    if args.verify:
        want = [ln for ln in Path(args.verify).read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    index = load_index(data_dir, Path(args.index) if args.index else data_dir / INDEX_NAME,
                       log=lambda msg: print(msg, file=sys.stderr))
    if args.check_only:
        check_pools(lines, index)
        print(f"manifest OK: {len(lines)} fleet files, dates {'+'.join(dates)}")
        return 0
    table, returns, built = [BUILT_HEADER], [RETURN_HEADER], []
    for line, wid, data, fleet, pool, counts in build_all(lines, data_dir, index, dates):
        (out_dir / f"{wid}.json").write_bytes(data)
        curve = active_curve(fleet)
        calls = sum(len(a["calls"]) for a in fleet["agents"])
        due = "-" if line.horizon_ms is None else due_after_horizon(fleet, line.horizon_ms)
        table.append(f"{line.text} {wid} {hashlib.sha256(data).hexdigest()} {calls} "
                     f"{fleet['scaling']['capped_calls']} {pool} {curve['max']} {curve['mean']:.2f} "
                     f"{'yes' if line.mark else 'no'} {marked_calls(fleet)} {due}")
        if line.returns():
            returns.append(f"{line.text} {wid} {return_columns(line, counts)}")
            print(return_text(line, wid, counts))
        built.append((line, fleet, pool))
    (out_dir / "fleets.built").write_text("\n".join(table) + "\n", encoding="utf-8")
    if len(returns) > 1:  # a manifest with no line of returning agents writes no such file
        (out_dir / RETURNS_NAME).write_text("\n".join(returns) + "\n", encoding="utf-8")
    pools_text = overlap_report(built)
    (out_dir / "fleets.pools").write_text("\n".join(pools_text) + "\n", encoding="utf-8")
    print(f"built {len(built)} fleet files; see fleets.built and fleets.pools in the output folder")
    if want is not None and want != table[1:]:
        differ = sum(1 for a, b in itertools.zip_longest(want, table[1:]) if a != b)
        print(f"fleets: {differ} line(s) differ from the table '{Path(args.verify).name}'", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
