"""Test C, the eviction order on eight real servers on one host: the measure, the tests and the report.

    python3 -m analysis.c8_order --runs <folder> --out <folder> [--config FILE] [--replaced-seed SEED]

It reads every ``cells/*/c8_cell.json`` of schema ``copack-c8-cell/1`` and plan ``c8`` under ``--runs``, with the
files that its ``files`` map names and ``policy_stats_s<i>.json``. It names every ``c8_cell_void.json``, and reads of
it only which call it is (its plan, kind, seed and cell). A folder that holds both files is void. It writes
``numbers_c8.tex``, ``numbers_c8.csv`` and ``c8_report.txt``, and prints the report. Every rule and limit comes
from the entry ``order`` of ``analysis/contrasts_c8.json``, a file of test C's own. The main build does not read that
file, and the main build's config, ``analysis/contrasts.json``, holds no entry of test C.

**Stops, each with exit code 2 and nothing written.** The test has two launches: a folder with more than two stops
the build, unless ``--replaced-seed`` names the launch that another one replaced. That launch's files are then not
read, and the report says which launch it left out. A cell that is in the folder twice stops the build. So do a
cell file with an absent key, a ``calls.csv`` or ``servers.csv`` with an absent column, and an answered call with no
``usage_prompt_tokens``: an answered call is one whose usage arrived, so no value stands in for the count.

**A server-cell** is one server of one cell. **A pair** is one session group (the server index g) of one launch
(the seed) under the two conditions of a contrast: the server-cell of the cell in which g ran the first condition,
and the one in which it ran the second. The square of the run script puts each condition on each server once in a
launch, so a pair is always one GPU.

**The tested reading, the common calls.** The common calls of a pair are the calls that both server-cells answered
(the same ``agent_id`` and ``call``), each with a count of cached tokens. An answered call with no ``cached_tokens``
is not a common call: an absent field is not a count of 0. Each server-cell prints how many such calls it has, and a
pair is void when either side has more than ``no_cached_tokens_pct`` of its answered calls without the field. For
each common call, could = its prefix characters times its tokens for each
prompt character (its ``usage_prompt_tokens`` divided by its prompt characters; the mean of the two sides when they
differ, and the report names each such call), cut to whole blocks of ``block_tokens``. Could is the sum: one number
for both sides. Got of a side is the sum of its ``cached_tokens`` over the common calls. Miss share = (could - got +
pad) divided by (could + pad).

**The second reading, all the calls that count** (answered, and open with a first token): could of a side is the sum
over its calls of the prefix characters times the pair's r, each cut to whole blocks; r is the pair's sum of
``usage_prompt_tokens`` divided by the sum of the prompt characters of both server-cells' answered calls. Got is the
growth of ``prefix_hits`` plus ``ext_hits`` of ``servers.csv``.

**Void pairs:** a side with got above could, a could of 0, a side that lost a session, or a side whose cell is void
(the cell file's ``void``, ``kv_gc_on`` other than 0, ``kv_gc_files_deleted`` above 0, the row's end cause
``disk_full``). A pair whose server-cell is missing (its cell is void by ``c8_cell_void.json``, or did not run) is void
too, so a void cell makes every pair void that has a server-cell in it. A launch whose cells are all void files has
its line, and each of its pairs is void. For the contrast that reads the file tier's reads, got above could voids no
pair, because that reading does not use got: the report prints how many of its server-cells have got above could.
In that reading each side's read MiB are divided by that side's own could, and the pair's ratio is the first value
divided by the second. The common calls give both sides one could, so the ratio is then that of the two read counters.

**A cell whose server ran another rule is void.** In a cell of the test each server's stats file must show the rule
that the cell file names for that server, and for ``ttl_hold`` the constant of the config. A server with no stats
file fails this too. The report names the cell and the server.

**Readings of the kernel that were not made.** A cell file holds the growth of the kernel's swap-out count and of its
count of OOM kills over the call. The report prints how many cells have no such reading, and each cell's line says
"not read". No cell is void by that.

**How far a rule ordered like LRU.** For each server-cell whose rule reads the phase table the report prints two
shares of its evictions, from the server's stats file: those made under a stale table, and those made under an
unknown phase that is not stale (a server with no table or one never stamped, and blocks whose agent the table does
not hold). In both the rule cannot see a phase and orders like LRU. A stats file with no such count prints "not
read", and a count of 0 evictions prints "0 in the file": the plugin writes the file at each 25th eviction call, so
its last counts lag.

**The layout comes from the cell files.** The sessions of each server and the size of the large CPU tier are read
from the cell file, never assumed. A cell of the test has one count of sessions for all its servers and one size of
the large tier; the cells of a launch agree in both, and so do the launches of one build. Else the build stops. A
tested contrast holds one prediction for each count of sessions that has one (``predictions``). The build scores the
prediction for the launches' own count, prints every other one as on record and not scored, and stops when the entry
has none for that count. A prediction names the large tier that it was made for (``large_tier_bytes``), and the build
stops when the launches ran another size.

**The test** is the exact Wilcoxon signed-rank test, two-sided, on the log ratios of the valid pairs. A log ratio of
0 is dropped. Equal sizes get mid-ranks, and the p is the exact count over all sign vectors of those ranks. Each
ratio is an exact fraction, and no log is taken: two equal ratios, and a ratio and its inverse, are equal sizes. A
contrast with fewer than ``least_pairs`` pairs left is "not tested", prints no p and keeps its Holm step. Holm
orders the tested contrasts by their exact p at ``alpha``. **The median** of a contrast is the middle on the log
scale: of an even count, the geometric mean of the two middle ratios. Its place against the band is found on exact
fractions, and the band's edges are inside the band.

**Descriptions beside a verdict.** The token unit of each launch: its sum of ``usage_prompt_tokens`` divided by the
sum of the fleet file's ``prompt_tokens``, over the answered calls, against ``token_unit_band``. Where the median of
a tested contrast lies against the simulator's interval and the span of its quartiles (``model_interval`` and
``model_quartiles`` of the contrast's prediction): the simulator counts blocks over each rule's own answered calls, so this is a
description in another measure and not a test.

What this module writes passes the leak rule: a division is written as "divided by", and a value in
``numbers_c8.csv`` has at most 6 decimal places.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

CONFIG_FILE, CONFIG_KEY = Path(__file__).with_name("contrasts_c8.json"), "order"
# C's own names, so that no reader of E1's cell.json takes a cell of C (and no reader of C an E1 cell).
CELL_FILE, VOID_FILE, CELLS_DIR = "c8_cell.json", "c8_cell_void.json", "cells"
CELL_SCHEMA = "copack-c8-cell/1"
CALLS_SCHEMA = "copack-c8-calls/1"
SERVERS_SCHEMA = "copack-c8-server-rows/1"
METRICS_SCHEMA = "copack-c8-metrics/1"
HOST_SCHEMA = "copack-c8-host/1"
PROBE_SCHEMA = "copack-c8-probe-rows/1"
STATS_FILE = "policy_stats_s{}.json"
STATES = ("answered", "open_token", "open_no_token", "failed")
NO_TABLE_RULE = "lru_logged"  # the one level that does not read the phase table
DISK_FULL = "disk_full"
READINGS = ("common_calls", "all_calls")
CORRECTED = ("think_as_acting", "none")
CORRECTED_RULE = "think_as_acting"  # the rule of the corrected order's server
TTL_HOLD = "ttl_hold"  # the one rule whose stats file also shows a constant
LARGE = "large"  # a condition's tier_bytes in the config when it runs the large tier: the size is the cell file's
# The counters of servers.csv, each read at the start and the end of the run (m_<name>_start, m_<name>_end), without
# the two file-tier names, which come from the config's tier_metrics.
BASE_METRICS = ("prefix_queries", "prefix_hits", "ext_queries", "ext_hits", "queue_time_sum", "queue_time_count",
                "preemptions")
SAMPLE_METRICS = ("requests_waiting", "requests_running", "kv_usage")  # the sampled columns of metrics.csv
# The columns of servers.csv that the analysis sums from calls.csv itself: a difference stops the build.
SUM_COLUMNS = ("sent_calls", "answered_calls", "answered_prefix_chars", "answered_prompt_chars", "usage_calls",
               "usage_prompt_tokens", "cached_calls", "cached_tokens", "open_token_calls", "open_token_prefix_chars",
               "open_token_prompt_chars", "open_no_token_calls", "open_no_token_prefix_chars",
               "open_no_token_prompt_chars", "failed_calls")  # the last but one: the share of the smoke's r line
CONDITION_KEYS = ("rule", "tier_bytes", "file_tier")
# The columns that the header of calls.csv and of servers.csv must hold, and the keys that every cell file must hold
# (a value may be null where the call ran no harness). The smoke's cell files hold three more.
CALLS_COLUMNS = ("schema", "agent_id", "call", "server", "state", "end_s", "ttft_ms", "prefix_chars", "prompt_chars",
                 "usage_prompt_tokens", "cached_tokens", "error")
SERVERS_COLUMNS = ("schema", "server", "condition", "rule", "tier_bytes", "file_tier", "sessions", "lost_sessions",
                   "unstarted_calls") + SUM_COLUMNS
CELL_KEYS = ("schema", "plan", "kind", "seed", "cell", "order", "corrected_order", "run_id", "void", "void_because",
             "servers", "files", "fleet_file", "horizon_s", "start_s", "ready_s", "stop_s", "empty_s", "pswpout_delta",
             "kv_gc_on", "kv_gc_files_deleted", "disk_free_low_pct")
SMOKE_CELL_KEYS = ("swap_total_mb", "cut_24", "smoke_calls")
SERVER_KEYS = ("server", "condition", "rule", "tier_bytes", "file_tier", "sessions")
HARNESS_KINDS = ("cell", "smoke_full")  # the kinds of call that must have the harness's files and its collector values
_CONFIG_KEYS = {"about", "plan", "smoke_plan", "conditions", "contrasts", "band",
                "alpha", "least_pairs", "block_tokens", "pad_tokens", "flag_answered_gap_pct", "tested_reading",
                "r_gap_pct", "stale_share_pct", "start_limit_s", "guest_rss_limit_mb", "mem_available_floor_mb",
                "disk_folders_limit_gib", "disk_scale_servers", "token_unit_band", "probe_ratio_min",
                "probe_busy_pct", "probe_hit_slack_tokens", "tier_metrics", "hold_reload_s_per_block",
                "no_cached_tokens_pct"}
_CONTRAST_KEYS = {"id", "token", "first", "second", "tested", "label", "corrected_order", "reading", "predictions"}
_PREDICTION_KEYS = {"large_tier_bytes", "verdict", "model_interval", "model_quartiles"}
REFUSED_PROMPT = "HTTP Error 400"  # in a call's error: the server refused the prompt
NUMBERS_COLUMNS = ("macro", "printed", "value", "cells", "pairs", "formula", "what")
SQUARE_LIMIT = ("A limit of the square: it is cyclic, so inside a launch each cell enters a contrast once on each "
                "side and the eight differences share cell effects that add to zero. Under no difference that makes "
                "the test cautious, not liberal.")


class C8Error(ValueError):
    """A stop on the run's files or the config: nothing is written."""


# --- the config -----------------------------------------------------------------------------------------------------

def load_config(path: Path | str | None = None) -> dict:
    """The entry ``order`` of the config file, checked."""
    path = Path(path) if path else CONFIG_FILE
    try:
        cfg = json.loads(path.read_text(encoding="utf-8")).get(CONFIG_KEY)
    except (OSError, ValueError) as e:
        raise C8Error(f"the config {path.name} cannot be read: {type(e).__name__}") from None
    check_config(cfg)
    return cfg


def check_config(cfg: object) -> None:
    if not isinstance(cfg, dict) or set(cfg) != _CONFIG_KEYS:
        raise C8Error(f"the entry {CONFIG_KEY} of the config takes exactly the keys {sorted(_CONFIG_KEYS)}")
    if cfg["tested_reading"] not in READINGS:
        raise C8Error(f"{CONFIG_KEY}.tested_reading is one of {READINGS}")
    for co in CORRECTED:
        got = sorted(c["condition"] for c in cfg["conditions"] if c.get("corrected_order", co) == co)
        if got != list(range(8)):
            raise C8Error(f"{CONFIG_KEY}.conditions: with corrected_order {co} the conditions are 0 to 7, each once")
    ids = [c["id"] for c in cfg["contrasts"]]
    tokens = [c["token"] for c in cfg["contrasts"]]
    if len(set(ids)) != len(ids) or len(set(tokens)) != len(tokens) or not all(t.isalpha() for t in tokens):
        raise C8Error(f"{CONFIG_KEY}.contrasts: each id and token is used once, and a token has letters only")
    sizes = [c["tier_bytes"] for c in cfg["conditions"]]
    if not all(t == LARGE or (isinstance(t, int) and not isinstance(t, bool) and t > 0) for t in sizes) \
            or LARGE not in sizes or all(t == LARGE for t in sizes):
        raise C8Error(f"{CONFIG_KEY}.conditions: tier_bytes is the small tier's bytes or the word {LARGE}, and both occur")
    for c in cfg["contrasts"]:
        if set(c) - _CONTRAST_KEYS or not {"id", "token", "first", "second", "tested", "label"} <= set(c):
            raise C8Error(f"{CONFIG_KEY}: contrast {c.get('id')} takes the keys {sorted(_CONTRAST_KEYS)}")
        if c.get("corrected_order", "think_as_acting") not in CORRECTED:
            raise C8Error(f"{CONFIG_KEY}: contrast {c['id']} has a corrected_order that is not known")
        if c["tested"] and c.get("reading"):
            raise C8Error(f"{CONFIG_KEY}: contrast {c['id']} is tested, so it is read in miss shares")
        preds = c.get("predictions")
        if bool(c["tested"]) != (isinstance(preds, dict) and bool(preds)):
            raise C8Error(f"{CONFIG_KEY}: contrast {c['id']}: a tested contrast has predictions, by the sessions of a "
                          "server, and a description has none")
        for count, pred in (preds or {}).items():
            where = f"{CONFIG_KEY}: contrast {c['id']}, the prediction for {count} sessions"
            if not str(count).isdigit() or not isinstance(pred, dict) or set(pred) - _PREDICTION_KEYS \
                    or "verdict" not in pred or pred["verdict"] not in (None, "effect_below"):
                raise C8Error(f"{where}: its key is a count of sessions, and it takes the keys {sorted(_PREDICTION_KEYS)} "
                              "with a verdict of effect_below or null")
            tier = pred.get("large_tier_bytes")
            if isinstance(tier, bool) or not isinstance(tier, int) or tier <= max(t for t in sizes if t != LARGE):
                raise C8Error(f"{where}: large_tier_bytes is the large tier that the prediction was made for, in whole "
                              "bytes above the small tier's")
            for key in ("model_interval", "model_quartiles"):
                span = pred.get(key)
                if span is not None and not (isinstance(span, list) and len(span) == 2 and span[0] <= span[1]):
                    raise C8Error(f"{where}: {key} is a low and a high value")
    if not 0 <= cfg["no_cached_tokens_pct"] < 100:
        raise C8Error(f"{CONFIG_KEY}.no_cached_tokens_pct is a share in %, from 0 to under 100")
    if set(cfg["tier_metrics"]) != {"tier_chunk_hits", "tier_read_mb"}:
        raise C8Error(f"{CONFIG_KEY}.tier_metrics names tier_chunk_hits and tier_read_mb")
    low, high = cfg["band"]
    if not 0 < low < 1 < high or cfg["block_tokens"] < 1 or cfg["least_pairs"] < 1:
        raise C8Error(f"{CONFIG_KEY}: the band holds 1, and block_tokens and least_pairs are at least 1")


def condition_table(cfg: dict, corrected: str) -> dict[int, dict]:
    """The eight conditions for one corrected order: condition number to rule, tier_bytes and file_tier. tier_bytes
    is the small tier's bytes, or the word ``large``."""
    return {c["condition"]: {k: c[k] for k in CONDITION_KEYS} for c in cfg["conditions"]
            if c.get("corrected_order", corrected) == corrected}


def contrasts_for(cfg: dict, corrected: str) -> list[dict]:
    return [c for c in cfg["contrasts"] if c.get("corrected_order", corrected) == corrected]


def metric_names(cfg: dict) -> tuple[str, ...]:
    return BASE_METRICS + tuple(cfg["tier_metrics"])


# --- reading the files ----------------------------------------------------------------------------------------------

def _int(value: object, where: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise C8Error(f"{where} is not a number") from None
    if f != int(f):
        raise C8Error(f"{where} is not a whole number")
    return int(f)


def _num(value: object, where: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise C8Error(f"{where} is not a number") from None
    if not math.isfinite(f):
        raise C8Error(f"{where} is not a finite number")
    return f


def _frac(value: object, where: str) -> Fraction | None:
    """A number of a file as an exact fraction of its text, or None for an empty value."""
    if value is None or value == "":
        return None
    try:
        return Fraction(str(value).strip())
    except (ValueError, ZeroDivisionError):
        raise C8Error(f"{where} is not a number") from None


def read_table(path: Path, schema: str, run_id: str | None, where: str, columns: tuple[str, ...] = ()) -> list[dict]:
    """The rows of one CSV file of the cell. Each row has the schema, and the cell's run id when it has the column.
    The header holds every name of ``columns``."""
    try:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            header = reader.fieldnames or []
    except OSError:
        raise
    except (csv.Error, UnicodeDecodeError):
        raise C8Error(f"{where}: {path.name} is not a CSV file") from None
    missing = [c for c in columns if c not in header]
    if missing:
        raise C8Error(f"{where}: {path.name} has no column {', '.join(missing)}")
    for n, r in enumerate(rows, start=2):
        if r.get("schema") != schema:
            raise C8Error(f"{where}: line {n} of {path.name} does not have the schema {schema}")
        if run_id is not None and "run_id" in r and r["run_id"] != run_id:
            raise C8Error(f"{where}: line {n} of {path.name} has another run id than the cell file")
    return rows


def read_json(path: Path, where: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise
    except ValueError:
        raise C8Error(f"{where}: {path.name} is not a JSON file") from None


@dataclass
class Server:
    """One server-cell."""
    index: int
    condition: int
    rule: str
    tier_bytes: int
    file_tier: int
    sessions: int
    row: dict  # its row of servers.csv
    calls: dict[tuple[str, int], dict] = field(default_factory=dict)  # (agent_id, call) -> its row of calls.csv
    sums: dict[str, int] = field(default_factory=dict)  # SUM_COLUMNS, summed from its rows of calls.csv
    stats: dict | None = None  # policy_stats_s<i>.json

    @property
    def no_cached(self) -> int:
        """Its answered calls with no count of cached tokens."""
        return self.sums["answered_calls"] - self.sums["cached_calls"]

    def lacks_cached(self, cfg: dict) -> bool:
        """More than no_cached_tokens_pct of its answered calls have no count of cached tokens."""
        return self.no_cached * 100 > cfg["no_cached_tokens_pct"] * self.sums["answered_calls"]

    def growth_exact(self, name: str) -> Fraction | None:
        """The growth of one counter of servers.csv over the cell, as an exact fraction of the two texts, or None
        when a read is empty."""
        start = _frac(self.row.get(f"m_{name}_start"), f"s{self.index}: m_{name}_start")
        end = _frac(self.row.get(f"m_{name}_end"), f"s{self.index}: m_{name}_end")
        return None if start is None or end is None else end - start

    def growth(self, name: str) -> float | None:
        exact = self.growth_exact(name)
        return None if exact is None else float(exact)

    def count(self, column: str) -> int:
        return self.sums[column]


@dataclass
class Cell:
    name: str  # the folder's name, the run tag
    folder: Path
    meta: dict
    servers: list[Server]
    void: str  # "" for a cell that is not void, else why
    host: list[dict] | None = None
    metrics: list[dict] | None = None
    probe: list[dict] | None = None
    fleet: dict | None = None
    row: dict | None = None  # the harness's result row of the cell's run
    sessions_each: int | None = None  # the sessions of each server, when all servers have one count
    large_bytes: int | None = None  # the size of the large tier, when a server of the cell runs it

    @property
    def label(self) -> str:
        c = self.meta.get("cell")
        return f"launch {self.meta['seed']}, cell {c}" if c is not None else f"launch {self.meta['seed']}, {self.meta['kind']}"


def _file(folder: Path, meta: dict, key: str, where: str, needed: bool) -> Path | None:
    files = meta.get("files")
    if not isinstance(files, dict):
        raise C8Error(f"{where}: the cell file has no files map")
    name = files.get(key)
    if name is None:
        if needed:
            raise C8Error(f"{where}: the cell file's files map names no {key} file")
        return None
    path = folder / str(name)
    if not path.is_file():
        raise C8Error(f"{where}: the {key} file that the cell file names is not in the folder")
    return path


def sum_calls(rows: list[dict], where: str) -> dict[str, int]:
    """The count and character columns of servers.csv, summed over one server's rows of calls.csv."""
    s = {c: 0 for c in SUM_COLUMNS}
    for r in rows:
        state = r.get("state")
        if state not in STATES:
            raise C8Error(f"{where}: a call has the state {state!r}, not one of {STATES}")
        prefix = _int(r.get("prefix_chars"), f"{where}: prefix_chars") or 0
        prompt = _int(r.get("prompt_chars"), f"{where}: prompt_chars") or 0
        s["sent_calls"] += 1
        if state == "answered":
            s["answered_calls"] += 1
            s["answered_prefix_chars"] += prefix
            s["answered_prompt_chars"] += prompt
            usage = _int(r.get("usage_prompt_tokens"), f"{where}: usage_prompt_tokens")
            if usage is not None:
                s["usage_calls"] += 1
                s["usage_prompt_tokens"] += usage
            cached = _int(r.get("cached_tokens"), f"{where}: cached_tokens")
            if cached is not None:
                s["cached_calls"] += 1
                s["cached_tokens"] += cached
        elif state == "open_token":
            s["open_token_calls"] += 1
            s["open_token_prefix_chars"] += prefix
            s["open_token_prompt_chars"] += prompt
        elif state == "open_no_token":
            s["open_no_token_calls"] += 1
            s["open_no_token_prefix_chars"] += prefix
            s["open_no_token_prompt_chars"] += prompt
        else:
            s["failed_calls"] += 1
    return s


def policy_fault(s: Server, cfg: dict) -> str:
    """Empty when the server's stats file shows the rule that the cell file names for it (and, for ttl_hold, the
    constant of the config), else what it shows. The plugin writes the file at the server's start, so a server with
    no file did not load the plugin's rule."""
    if not s.stats:
        return f"s{s.index} has no stats file, and the cell file names {s.rule}"
    if s.stats.get("mode") != s.rule:
        return f"s{s.index} ran {s.stats.get('mode')}, and the cell file names {s.rule}"
    if s.rule == TTL_HOLD and s.stats.get("hold_reload_s_per_block") != cfg["hold_reload_s_per_block"]:
        return (f"s{s.index} ran {s.rule} with the constant {s.stats.get('hold_reload_s_per_block')}, not "
                f"{cfg['hold_reload_s_per_block']}")
    return ""


def kernel_growth(meta: dict, key: str) -> int | float | None:
    """The growth of one of the kernel's counts over a call, from the cell file: a number, or None when the key is
    absent or holds no number. A reading that was not made is never a 0."""
    value = meta.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def cell_void_reason(meta: dict, row: dict | None) -> str:
    """Why the cell is void, or "": the run script's own mark, and the disk rule (the KV collector was on, a KV file
    was deleted, or the run ended with a full drive)."""
    if meta.get("void") not in (0, None):
        return f"void by the run script: {meta.get('void_because') or 'no reason given'}"
    if meta.get("kv_gc_on") not in (0, None):
        return "the KV collector was on"
    if (meta.get("kv_gc_files_deleted") or 0) > 0:
        return "a KV file was deleted"
    if row is not None and row.get("end_cause") == DISK_FULL:
        return "the run ended with a full drive"
    return ""


def read_cell(folder: Path, cfg: dict, *, extra: bool = False) -> Cell:
    """One cell's folder. ``extra``: the smoke's read. It also reads the files that only the smoke reads (the metric
    samples and the probe), and its stop messages hold no value of a server."""
    where = f"cell {folder.name}"
    meta = read_json(folder / CELL_FILE, where)
    if not isinstance(meta, dict):
        raise C8Error(f"{where}: the cell file is not an object")
    absent = [key for key in CELL_KEYS + (SMOKE_CELL_KEYS if extra else ()) if key not in meta]
    if absent:  # a key that is not there is never read as 0 or as "not void"
        raise C8Error(f"{where}: the cell file has no key {', '.join(absent)}")
    if meta["corrected_order"] not in CORRECTED:
        raise C8Error(f"{where}: corrected_order is {meta['corrected_order']!r}, not one of {CORRECTED}")
    if not isinstance(meta["servers"], list) or not all(
            isinstance(s, dict) and all(k in s for k in SERVER_KEYS) for s in meta["servers"]):
        raise C8Error(f"{where}: each server of the cell file has the keys {', '.join(SERVER_KEYS)}")
    if meta["kind"] in HARNESS_KINDS:
        for key in ("void", "kv_gc_on", "kv_gc_files_deleted"):
            if isinstance(meta[key], bool) or not isinstance(meta[key], int):
                raise C8Error(f"{where}: the cell file's {key} is not a whole number, so the cell cannot be read as "
                              "void or not void")
    run_id = str(meta["run_id"])
    row_path = _file(folder, meta, "row", where, False)
    row = None
    if row_path is not None:  # the harness's result row, which has no schema column
        with row_path.open(encoding="utf-8", newline="") as f:
            got = [r for r in csv.DictReader(f) if r.get("run_id", run_id) == run_id]
        row = got[0] if got else None
    void = cell_void_reason(meta, row)
    table = condition_table(cfg, meta["corrected_order"])
    # A cell of test C and the smoke's full cell run the harness. A probe or restart step may not.
    needed = meta["kind"] in HARNESS_KINDS
    sp, cp = _file(folder, meta, "servers", where, needed), _file(folder, meta, "calls", where, needed)
    servers_rows = read_table(sp, SERVERS_SCHEMA, run_id, where, SERVERS_COLUMNS) if sp else []
    calls_rows = read_table(cp, CALLS_SCHEMA, run_id, where, CALLS_COLUMNS) if cp else []
    by_server: dict[int, dict] = {}
    for r in servers_rows:
        i = _int(r.get("server"), f"{where}: server of servers.csv")
        if i is None or i in by_server:
            raise C8Error(f"{where}: servers.csv has a server twice or one with no index")
        by_server[i] = r
    servers: list[Server] = []
    large: set[int] = set()  # the sizes of the large tier that the cell file names
    for spec in meta["servers"]:
        i = int(spec["server"])
        sw = f"{where}, s{i}"
        cond = spec.get("condition")
        if meta["kind"] == "cell" or cond is not None:
            want = table.get(cond)  # type: ignore[arg-type]
            size = spec.get("tier_bytes")
            # The large tier's size is the cell file's own: it is checked below, over the cell.
            fits = want is not None and (isinstance(size, int) and size > 0 if want["tier_bytes"] == LARGE
                                         else size == want["tier_bytes"])
            if not fits or any(spec.get(k) != want[k] for k in ("rule", "file_tier")):
                raise C8Error(f"{sw}: condition {cond} with {[spec.get(k) for k in CONDITION_KEYS]} differs from the "
                              f"config's conditions for corrected_order {meta['corrected_order']}")
            if want["tier_bytes"] == LARGE:
                large.add(int(size))
        r = by_server.get(i)
        if r is None and sp is None:  # a step with no harness: the server has no row and no call
            servers.append(Server(i, -1 if cond is None else int(cond), str(spec.get("rule")), int(spec["tier_bytes"]),
                                  int(spec["file_tier"]), int(spec["sessions"]), {}, {}, sum_calls([], sw), None))
            continue
        if r is None:
            raise C8Error(f"{sw}: servers.csv has no row for the server")
        for k in ("condition", "tier_bytes", "file_tier", "sessions"):
            if _int(r.get(k), f"{sw}: {k}") != (None if spec.get(k) is None else int(spec[k])):
                raise C8Error(f"{sw}: servers.csv's {k} differs from the cell file")
        if r.get("rule") != spec.get("rule"):
            raise C8Error(f"{sw}: servers.csv's rule differs from the cell file")
        mine = [c for c in calls_rows if _int(c.get("server"), f"{sw}: server of calls.csv") == i]
        sums = sum_calls(mine, sw)
        for col in SUM_COLUMNS:  # the harness's sums against this module's own
            have = _int(r.get(col), f"{sw}: {col} of servers.csv")
            if have != sums[col]:
                # The smoke's report names the server and the column only: the two values are a server's counts.
                raise C8Error(f"{sw}: {col} of servers.csv differs from the sum of its rows of calls.csv" if extra else
                              f"{sw}: {col} of servers.csv is {have}, and its rows of calls.csv give {sums[col]}")
        calls = {}
        for c in mine:
            key = (c.get("agent_id", ""), _int(c.get("call"), f"{sw}: call") or 0)
            if key in calls:
                raise C8Error(f"{sw}: calls.csv has one call of a session twice")
            if c["state"] == "answered" and c["usage_prompt_tokens"] in ("", None):
                # An answered call is one whose usage arrived, so it always has this count. No value stands in for it.
                raise C8Error(f"{sw}: usage_prompt_tokens of calls.csv is empty in an answered call" if extra else
                              f"{sw}: the answered call {key[1]} of session {key[0]} has no usage_prompt_tokens")
            calls[key] = c
        stats_path = folder / STATS_FILE.format(i)
        stats = read_json(stats_path, sw) if stats_path.is_file() else None
        servers.append(Server(i, -1 if cond is None else int(cond), str(spec.get("rule")), int(spec["tier_bytes"]),
                              int(spec["file_tier"]), int(spec["sessions"]), r, calls, sums,
                              stats if isinstance(stats, dict) else None))
    if sorted(s.index for s in servers) != list(range(len(servers))) or \
            (sp is not None and set(by_server) != {s.index for s in servers}):
        raise C8Error(f"{where}: the servers of the cell file are not 0 to {len(servers) - 1}, as in servers.csv")
    if meta["kind"] == "cell" and sorted(s.condition for s in servers) != list(range(8)):
        raise C8Error(f"{where}: a cell of test C runs each condition once")
    small = max(t for t in (c["tier_bytes"] for c in table.values()) if t != LARGE)
    if len(large) > 1 or (large and min(large) <= small):
        raise C8Error(f"{where}: the servers of the large tier have one size, above the small tier's {small} bytes; the "
                      f"cell file names {sorted(large)}")
    counts = sorted({s.sessions for s in servers})
    if meta["kind"] == "cell":
        if len(counts) != 1 or counts[0] < 1:
            raise C8Error(f"{where}: every server of a cell of test C has the same count of sessions, 1 or more; the "
                          f"cell file names {counts}")
        # Each cell starts eight servers, each with another rule: a server that ran another one makes the cell void.
        faults = [f for f in (policy_fault(s, cfg) for s in servers) if f]
        if faults and not void:
            void = "a server did not run its rule: " + "; ".join(faults)
    cell = Cell(folder.name, folder, meta, servers, void)
    cell.row = row
    cell.sessions_each = counts[0] if len(counts) == 1 else None
    cell.large_bytes = min(large) if large else None
    host = _file(folder, meta, "host", where, False)
    cell.host = read_table(host, HOST_SCHEMA, None, where) if host else None
    fleet = folder / str(meta.get("fleet_file") or "fleet.json")
    doc = read_json(fleet, where) if fleet.is_file() else None
    cell.fleet = doc if isinstance(doc, dict) else None
    if extra:
        m = _file(folder, meta, "metrics", where, False)
        cell.metrics = read_table(m, METRICS_SCHEMA, run_id, where) if m else None
        p = _file(folder, meta, "probe", where, False)
        cell.probe = read_table(p, PROBE_SCHEMA, None, where) if p else None
    return cell


def token_counts(cell: Cell, servers: list[Server]) -> tuple[int, int] | None:
    """(server tokens, fleet-file tokens) over the servers' answered calls that have a usage: the sum of
    usage_prompt_tokens and the sum of the fleet file's prompt_tokens of the same calls. None with no fleet file, or
    when the file lacks one of those calls."""
    if not cell.fleet:
        return None
    file_tokens = {(a.get("agent_id"), k): c.get("prompt_tokens")
                   for a in cell.fleet.get("agents", []) for k, c in enumerate(a.get("calls", []))}
    used = fleet = 0
    for s in servers:
        for key, c in s.calls.items():
            if c["state"] != "answered":  # an answered call always has its usage: the read of the cell stops else
                continue
            if file_tokens.get(key) is None:
                return None
            used += int(c["usage_prompt_tokens"])
            fleet += int(file_tokens[key])
    return used, fleet


def token_unit(parts: list[tuple[int, int] | None]) -> float | None:
    """Server tokens for each fleet-file token over the parts, or None when a part or every file token is missing."""
    if not parts or None in parts:
        return None
    used, fleet = sum(p[0] for p in parts), sum(p[1] for p in parts)  # type: ignore[index]
    return used / fleet if fleet else None


def refused_prompts(rows: list[dict]) -> int:
    """The calls (rows of calls.csv or of the probe's file) that the server refused with HTTP 400."""
    return sum(1 for r in rows if REFUSED_PROMPT.lower() in str(r.get("error") or "").lower())


@dataclass
class VoidFile:
    """A void call: its folder's name, and from its void file only the keys that say which call it is."""
    name: str
    kind: object
    seed: object
    cell: object
    meta: dict = field(default_factory=dict)  # the void file as written; the smoke reads its list of calls from it


def find_cells(root: Path | str, plan: str) -> tuple[list[tuple[Path, dict]], list[VoidFile]]:
    """The folders of one plan under ``root``: those with a cell file, each with the file's content, and those with a
    void file. A folder that holds both is void. Of a void file only the keys that say which call it is are read:
    its plan, kind, seed and cell, and for the smoke its list of calls and its server's tier."""
    root = Path(root)
    if not root.is_dir():
        raise C8Error("the folder of runs is not there")
    folders, voids = [], []
    for d in sorted({p.parent for p in root.rglob("*") if p.name in (CELL_FILE, VOID_FILE)}):
        if d.parent.name != CELLS_DIR:
            continue
        is_void = (d / VOID_FILE).is_file()
        meta = read_json(d / (VOID_FILE if is_void else CELL_FILE), f"cell {d.name}")
        if is_void:
            if not isinstance(meta, dict) or "plan" not in meta or "seed" not in meta:
                raise C8Error(f"cell {d.name}: the void file has no key plan or no key seed, so its call is not known")
            if meta["plan"] == plan:
                voids.append(VoidFile(d.name, meta.get("kind"), meta["seed"], meta.get("cell"), meta))
        elif isinstance(meta, dict) and meta.get("schema") == CELL_SCHEMA and meta.get("plan") == plan:
            folders.append((d, meta))  # any other file is a cell of another experiment or plan
    return folders, voids


def launch_files(root: Path | str, plan: str, seed: object) -> tuple[int, int]:
    """How many cell files and void files of one launch the folder holds."""
    folders, voids = find_cells(root, plan)
    return (sum(1 for _, m in folders if str(m.get("seed")) == str(seed)),
            sum(1 for v in voids if str(v.seed) == str(seed)))


def read_runs(root: Path | str, cfg: dict, plan: str, *, extra: bool = False,
              replaced: object = None) -> tuple[list[Cell], list[VoidFile]]:
    """The cells of one plan, and its void files.

    ``replaced``: the seed of a launch that another launch replaced. Its cell files and void files are not read. For
    the test's plan the folder then holds at most two launches, and no cell of a launch twice: else the build stops.
    """
    folders, voids = find_cells(root, plan)
    if replaced is not None:
        if str(replaced) not in {str(m.get("seed")) for _, m in folders} | {str(v.seed) for v in voids}:
            raise C8Error(f"the folder holds no cell of launch {replaced}, which was named as the replaced launch")
        folders = [(d, m) for d, m in folders if str(m.get("seed")) != str(replaced)]
        voids = [v for v in voids if str(v.seed) != str(replaced)]
    if plan == cfg["plan"]:
        seeds = sorted({str(m.get("seed")) for _, m in folders} | {str(v.seed) for v in voids})
        if len(seeds) > 2:
            raise C8Error(f"the folder holds {len(seeds)} launches ({', '.join(seeds)}), and the test has two. A launch "
                          "that was replaced is named with --replaced-seed: its cells are then not read")
        first: dict[tuple[str, object], str] = {}
        for seed, cell, name in [(m.get("seed"), m.get("cell"), d.name) for d, m in folders if m.get("kind") == "cell"] + \
                [(v.seed, v.cell, v.name) for v in voids if v.cell is not None]:
            if (str(seed), cell) in first:
                raise C8Error(f"launch {seed}, cell {cell} is in the folder twice: {first[(str(seed), cell)]} and {name}. "
                              "A cell runs once, and no folder is taken in place of another")
            first[(str(seed), cell)] = name
    cells = [read_cell(d, cfg, extra=extra) for d, _ in folders]
    if plan == cfg["plan"] and len({c.meta["corrected_order"] for c in cells}) > 1:
        raise C8Error("the cells do not all have the same corrected_order")
    return cells, voids


def layout(cells: list[Cell]) -> tuple[int, int] | None:
    """(sessions of each server, bytes of the large tier) of the cells of the test, or None with no such cell. The
    cells of one launch must agree in both, and so must the launches: pairs of two layouts are never tested as one
    contrast, and a prediction holds for one count of sessions."""
    by_seed: dict[object, set[tuple[int | None, int | None]]] = {}
    for c in cells:
        if c.meta["kind"] == "cell":
            by_seed.setdefault(c.meta["seed"], set()).add((c.sessions_each, c.large_bytes))
    for seed, seen in sorted(by_seed.items(), key=lambda kv: str(kv[0])):
        if len(seen) > 1:
            raise C8Error(f"launch {seed}: its cells do not all have the same sessions for each server and the same size of "
                          f"the large tier; the cell files name {_layouts(seen)}")
    every = {next(iter(seen)) for seen in by_seed.values()}
    if len(every) > 1:
        raise C8Error("the launches do not all have the same sessions for each server and the same size of the large "
                      f"tier; the cell files name {_layouts(every)}. Build each layout from a folder of its own")
    return next(iter(every)) if every else None  # type: ignore[return-value]


def _layouts(seen: set) -> str:
    return " and ".join(f"{n} sessions with {_gib(b)}" for n, b in sorted(seen, key=str))


def _gib(size: int | None) -> str:
    return "no large tier" if size is None else f"{size / 2 ** 30:g} GiB"


# --- the measure ----------------------------------------------------------------------------------------------------

def blocks(tokens: Fraction | int, block: int) -> int:
    """Whole blocks of ``block`` tokens, in tokens: a part block is never a hit."""
    return int(Fraction(tokens) // block) * block


def pooled_r(a: Server, b: Server) -> Fraction | None:
    """The pair's tokens for each prompt character: both sides' usage_prompt_tokens divided by both sides' prompt
    characters of their answered calls."""
    chars = a.count("answered_prompt_chars") + b.count("answered_prompt_chars")
    return Fraction(a.count("usage_prompt_tokens") + b.count("usage_prompt_tokens"), chars) if chars else None


def usage_r(s: Server) -> Fraction | None:
    """One server-cell's r from the usage: its usage_prompt_tokens divided by its answered calls' prompt characters."""
    chars = s.count("answered_prompt_chars")
    return Fraction(s.count("usage_prompt_tokens"), chars) if chars else None


@dataclass
class Reading:
    """Could and got of the two sides of a pair, as whole numbers or exact fractions of the files' texts."""
    could_a: int | None = None
    could_b: int | None = None
    got_a: Fraction | int | None = None
    got_b: Fraction | int | None = None
    void: str = ""

    def share(self, side: str, pad: int) -> Fraction:
        could, got = (self.could_a, self.got_a) if side == "a" else (self.could_b, self.got_b)
        return Fraction(could - got + pad) / (could + pad)  # type: ignore[operator]

    def ratio(self, pad: int) -> Fraction:
        """The first side's miss share divided by the second's, exact: two pairs with equal ratios, or a ratio and
        its inverse, then have equal sizes in the test."""
        return self.share("a", pad) / self.share("b", pad)

    def above(self) -> int:
        """How many of the two sides have got above could."""
        return sum(1 for could, got in ((self.could_a, self.got_a), (self.could_b, self.got_b))
                   if could is not None and got is not None and got > could)


def _common_reading(a: Server, b: Server, cfg: dict, differ: list[tuple[str, int]]) -> Reading:
    block = cfg["block_tokens"]
    could, got_a, got_b = 0, 0, 0
    for key in sorted(set(a.calls) & set(b.calls)):
        ca, cb = a.calls[key], b.calls[key]
        if ca["state"] != "answered" or cb["state"] != "answered":
            continue
        if ca["cached_tokens"] in ("", None) or cb["cached_tokens"] in ("", None):
            continue  # no count on one side: not a common call, and never a count of 0
        prefix, prompt = int(ca["prefix_chars"] or 0), int(ca["prompt_chars"] or 0)
        if (prefix, prompt) != (int(cb["prefix_chars"] or 0), int(cb["prompt_chars"] or 0)):
            raise C8Error(f"s{a.index}: a common call has other prefix or prompt characters on the two sides")
        usage = [int(ca["usage_prompt_tokens"]), int(cb["usage_prompt_tokens"])]  # an answered call always has it
        if usage[0] != usage[1]:
            differ.append(key)
        if prompt:
            could += blocks(Fraction(prefix * sum(usage), prompt * 2), block)
        got_a += int(ca["cached_tokens"])
        got_b += int(cb["cached_tokens"])
    return Reading(could, could, got_a, got_b)


def _all_reading(a: Server, b: Server, r: Fraction | None, cfg: dict) -> Reading:
    block = cfg["block_tokens"]
    if r is None:
        return Reading(void="no answered call with prompt characters, so r is not known")
    coulds = [sum(blocks(int(c["prefix_chars"] or 0) * r, block) for c in s.calls.values()
                  if c["state"] in ("answered", "open_token")) for s in (a, b)]
    gots = []
    for s in (a, b):
        h, e = s.growth_exact("prefix_hits"), s.growth_exact("ext_hits")
        gots.append(None if h is None or e is None else h + e)
    out = Reading(coulds[0], coulds[1], gots[0], gots[1])
    if None in gots:
        out.void = "a hit counter was not read"
    return out


def _void_rules(rd: Reading, a: Server, b: Server, cell_a: Cell, cell_b: Cell, got_rule: bool = True) -> str:
    """Why the pair is void, or "". ``got_rule``: got above could voids the pair. It is off for a contrast whose
    measure does not use got."""
    if rd.void:
        return rd.void
    for side, s, c, could, got in (("first", a, cell_a, rd.could_a, rd.got_a), ("second", b, cell_b, rd.could_b, rd.got_b)):
        if c.void:
            return f"the {side} side's cell is void: {c.void}"
        if (_int(s.row.get("lost_sessions"), "lost_sessions") or 0) > 0:
            return f"the {side} side lost a session"
        if not could:
            return f"the {side} side's could is 0"
        if got_rule and got > could:  # type: ignore[operator]
            return f"the {side} side's got is above its could"
    return ""


@dataclass
class Pair:
    contrast: str
    seed: object
    group: int
    void: str = ""
    common: Reading | None = None
    every: Reading | None = None
    ratio: float | None = None  # of the tested reading (or of the file tier's reads for such a description)
    exact: Fraction | None = None  # the same ratio as an exact fraction: the test and the median read this one
    got_above: int = 0  # how many of its two server-cells have got above could in the tested reading
    second_ratio: float | None = None
    flag: bool = False
    differ: list[tuple[str, int]] = field(default_factory=list)
    reads: tuple[float | None, float | None] | None = None  # D-2: read MiB for each 1,000 tokens of could
    hits: tuple[float | None, float | None] | None = None  # D-2: chunk hits
    sides: tuple[tuple[Cell, Server], tuple[Cell, Server]] | None = None


def make_pair(cfg: dict, contrast: dict, seed: object, g: int, side_a: tuple[Cell, Server] | None,
              side_b: tuple[Cell, Server] | None) -> Pair:
    p = Pair(contrast["id"], seed, g)
    if side_a is None or side_b is None:
        cond = contrast["first"] if side_a is None else contrast["second"]
        p.void = f"the server-cell of condition {cond} is missing: its cell is void or did not run"
        return p
    (ca, a), (cb, b) = side_a, side_b
    p.sides = (side_a, side_b)
    for side, c in (("first", ca), ("second", cb)):
        if c.void:  # a void cell's files are not read for a measure
            p.void = f"the {side} side's cell is void: {c.void}"
            return p
    r = pooled_r(a, b)
    pad = cfg["pad_tokens"]
    reads = contrast.get("reading") == "file_tier_reads"  # its measure is the file tier's reads, not got
    if cfg["tested_reading"] == "common_calls":
        p.common = _common_reading(a, b, cfg, p.differ)
    p.every = _all_reading(a, b, r, cfg)
    tested = p.common if cfg["tested_reading"] == "common_calls" else p.every
    p.got_above = tested.above()  # type: ignore[union-attr]
    lacks = [side for side, s in (("first", a), ("second", b)) if s.lacks_cached(cfg)]
    if lacks and cfg["tested_reading"] == "common_calls":  # the other reading takes its hits from the counters
        p.void = (f"the {lacks[0]} side has no count of cached tokens in more than {cfg['no_cached_tokens_pct']}% of "
                  "its answered calls")
    else:
        p.void = _void_rules(tested, a, b, ca, cb, got_rule=not reads)  # type: ignore[arg-type]
    big = max(a.count("answered_calls"), b.count("answered_calls"))
    p.flag = bool(big) and abs(a.count("answered_calls") - b.count("answered_calls")) * 100 > cfg["flag_answered_gap_pct"] * big
    if p.common is not None and p.every is not None and not _void_rules(p.every, a, b, ca, cb):
        p.second_ratio = float(p.every.ratio(pad))
    if p.void:
        return p
    if reads:
        # Each side's reads are divided by that side's own could, and the ratio is the quotient of the two values.
        # The common calls give both sides one could, so the ratio is then that of the two read counters.
        coulds = (tested.could_a, tested.could_b)  # type: ignore[union-attr]
        grown = [s.growth_exact("tier_read_mb") for s in (a, b)]
        p.hits = (a.growth("tier_chunk_hits"), b.growth("tier_chunk_hits"))
        if None in grown or not grown[1]:
            p.void = "the file tier's read counter was not read, or the second side read nothing"
            return p
        each = [Fraction(g) / could for g, could in zip(grown, coulds)]  # type: ignore[arg-type,operator]
        p.reads = tuple(float(x * 1000) for x in each)  # type: ignore[assignment]
        p.exact = each[0] / each[1]
    else:
        p.exact = tested.ratio(pad)  # type: ignore[union-attr]
    p.ratio = float(p.exact)
    return p


def launches(cells: list[Cell], voids: list[VoidFile] | None = None
             ) -> dict[object, dict[tuple[int, int], tuple[Cell, Server]]]:
    """For each seed: (server, condition) to its server-cell. A launch whose cells are all void files is there too,
    with no server-cell, so that each of its pairs prints as void."""
    out: dict[object, dict[tuple[int, int], tuple[Cell, Server]]] = {}
    for c in cells:
        for s in c.servers:
            out.setdefault(c.meta["seed"], {})[(s.index, s.condition)] = (c, s)
    known = {str(seed) for seed in out}
    for v in voids or []:
        if str(v.seed) not in known:
            out[v.seed] = {}
            known.add(str(v.seed))
    return out


def all_pairs(cells: list[Cell], cfg: dict, corrected: str, voids: list[VoidFile] | None = None) -> dict[str, list[Pair]]:
    by_seed = launches(cells, voids)
    out = {}
    for con in contrasts_for(cfg, corrected):
        out[con["id"]] = [make_pair(cfg, con, seed, g, sides.get((g, con["first"])), sides.get((g, con["second"])))
                          for seed, sides in sorted(by_seed.items(), key=lambda kv: str(kv[0])) for g in range(8)]
    return out


# --- the test -------------------------------------------------------------------------------------------------------

def mid_ranks(values: list[float]) -> list[Fraction]:
    """The ranks of the values from 1, with equal values on the mean of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks: list[Fraction] = [Fraction(0)] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = Fraction(i + j + 2, 2)
        i = j + 1
    return ranks


@dataclass
class Signed:
    n: int  # pairs in the test: the log ratios that are not 0
    w_plus: Fraction | None
    p: Fraction | None


def signed_rank(diffs: list[float]) -> Signed:
    """The exact two-sided signed-rank test on differences. Zeros are dropped; equal sizes get mid-ranks; the p is
    the share of the 2^n sign vectors whose sum of positive ranks lies at least as far from its centre as the one
    seen."""
    d = [x for x in diffs if x != 0]
    return _signed([abs(x) for x in d], [x > 0 for x in d])


def signed_rank_ratios(ratios: list[Fraction]) -> Signed:
    """The same test on the logs of ratios, with no log taken: a ratio of 1 is a log of 0 and is dropped, the size of
    a log ratio orders as the larger of the ratio and its inverse, and the sign is that of ratio less 1. On exact
    fractions two equal ratios, and a ratio and its inverse, have equal sizes, which a float's log does not keep."""
    r = [x for x in ratios if x != 1]
    return _signed([max(x, 1 / x) for x in r], [x > 1 for x in r])


def _signed(sizes: list, positive: list[bool]) -> Signed:
    if not sizes:
        return Signed(0, None, None)
    d = positive
    doubled = [int(r * 2) for r in mid_ranks(sizes)]  # whole numbers, also with half ranks
    total = sum(doubled)
    seen = sum(r for r, x in zip(doubled, d) if x)
    counts = {0: 1}  # sum of the positive doubled ranks -> how many sign vectors give it
    for r in doubled:
        nxt = dict(counts)
        for s, k in counts.items():
            nxt[s + r] = nxt.get(s + r, 0) + k
        counts = nxt
    far = abs(2 * seen - total)
    hits = sum(k for s, k in counts.items() if abs(2 * s - total) >= far)
    return Signed(len(d), Fraction(seen, 2), Fraction(hits, 2 ** len(d)))


def holm(ps: dict[str, Fraction | None], alpha: float) -> dict[str, tuple[Fraction, bool]]:
    """Holm's steps over the tested contrasts: (the rate of its step, rejects). A contrast with no p (not tested)
    keeps a step, placed last, so the steps of the others do not change. Equal p go by the contrast's id."""
    a = Fraction(str(alpha))
    m = len(ps)
    order = sorted((k for k in ps if ps[k] is not None), key=lambda k: (ps[k], k)) + sorted(k for k in ps if ps[k] is None)
    out, going = {}, True
    for step, k in enumerate(order):
        rate = a / (m - step)
        ok = going and ps[k] is not None and ps[k] <= rate  # type: ignore[operator]
        going = going and ok
        out[k] = (rate, ok)
    return out


def median_interval(xs: list[float]) -> tuple[float, float] | None:
    """The order-statistic interval of the median, at least 95%: the k-th lowest and highest values for the largest k
    with P(Bin(n, 1/2) < k) at most 0.025. None when no such k exists."""
    n = len(xs)
    xs = sorted(xs)
    best = 0
    for k in range(1, n // 2 + 1):
        if Fraction(sum(math.comb(n, j) for j in range(k)), 2 ** n) <= Fraction(25, 1000):
            best = k
    return (xs[best - 1], xs[n - best]) if best else None


def median_square(ratios: list[Fraction]) -> Fraction | None:
    """The square of the median ratio, exact. The median is the middle on the log scale, as the test reads logs: of
    an odd count the middle ratio, of an even count the geometric mean of the two middle ratios, whose square is their
    product. A median lies inside a band when its square lies between the squares of the band's edges."""
    xs = sorted(ratios)
    if not xs:
        return None
    return xs[len(xs) // 2] ** 2 if len(xs) % 2 else xs[len(xs) // 2 - 1] * xs[len(xs) // 2]


def _edge(x: object) -> Fraction:
    return Fraction(str(x))


@dataclass
class Verdict:
    contrast: dict
    pairs: list[Pair]
    valid: list[Pair]
    test: Signed
    median: float | None
    interval: tuple[float, float] | None
    median2: Fraction | None = None  # the square of the median, exact: the band's test reads this one
    rate: Fraction | None = None
    rejects: bool = False
    verdict: str = ""
    prediction: str = ""  # the score of the prediction for the launches' own count of sessions
    pred: dict | None = None  # that prediction, of a tested contrast
    on_record: dict[str, dict] = field(default_factory=dict)  # the predictions for other counts: never scored


def verdicts(pairs: dict[str, list[Pair]], cfg: dict, corrected: str, sessions: int | None,
             large: int | None) -> list[Verdict]:
    """``sessions``: the sessions of each server in the launches, and ``large``: the bytes of their large tier. A
    tested contrast is scored against the prediction for that count; the entry must hold one, made for that tier."""
    low, high = cfg["band"]
    out = []
    for con in contrasts_for(cfg, corrected):
        if con["tested"] and str(sessions) not in con["predictions"]:
            raise C8Error(f"contrast {con['id']}: the launches ran {sessions} sessions for each server, and the entry "
                          f"{CONFIG_KEY} has a prediction only for {', '.join(sorted(con['predictions'], key=int))}. "
                          "No verdict is made without the prediction for the launches' own count")
        if con["tested"] and con["predictions"][str(sessions)]["large_tier_bytes"] != large:
            raise C8Error(f"contrast {con['id']}: the launches ran a large tier of {_gib(large)}, and the prediction for "
                          f"{sessions} sessions was made for {_gib(con['predictions'][str(sessions)]['large_tier_bytes'])}. "
                          "No verdict is made against a prediction for another tier")
        ps = pairs[con["id"]]
        valid = [p for p in ps if not p.void]
        exact = [p.exact for p in valid]  # type: ignore[misc]
        test = signed_rank_ratios(exact) if con["tested"] else Signed(0, None, None)  # type: ignore[arg-type]
        m2 = median_square(exact)  # type: ignore[arg-type]
        mid = sorted(exact)[len(exact) // 2] if len(exact) % 2 else None  # type: ignore[type-var]
        median = None if m2 is None else float(mid) if mid is not None else math.sqrt(m2)
        out.append(Verdict(con, ps, valid, test, median, median_interval([float(x) for x in exact]), m2))  # type: ignore[arg-type]
    lo2, hi2 = _edge(low) ** 2, _edge(high) ** 2
    tested = [v for v in out if v.contrast["tested"]]
    steps = holm({v.contrast["id"]: (v.test.p if v.test.n >= cfg["least_pairs"] else None) for v in tested}, cfg["alpha"])
    for v in tested:
        v.rate, v.rejects = steps[v.contrast["id"]]
        if v.test.n < cfg["least_pairs"]:
            v.verdict = "not tested"
        elif v.rejects and not lo2 <= v.median2 <= hi2:  # type: ignore[operator]
            v.verdict = "Effect"
        elif v.rejects:
            v.verdict = "Effect, too small to matter"
        else:
            v.verdict = "Inconclusive"
        v.pred = v.contrast["predictions"][str(sessions)]
        v.on_record = {n: p for n, p in v.contrast["predictions"].items() if n != str(sessions)}
        if v.pred["verdict"] == "effect_below":
            if v.verdict == "not tested":
                v.prediction = "not scored: the contrast is not tested"
            elif v.verdict == "Effect" and v.median2 < lo2:  # type: ignore[operator]
                v.prediction = "holds"
            elif v.verdict == "Effect":
                v.prediction = f"fails: Effect with a median above {high:g}"
            else:
                v.prediction = f"fails: {v.verdict}"
    return out


# --- the report and the numbers -------------------------------------------------------------------------------------

def _f(x: float | None, d: int = 3) -> str:
    return "none" if x is None else f"{float(x):,.{d}f}"


def _p(p: Fraction | None) -> str:
    return "none" if p is None else f"{float(p):.6f}"


def _safe_word(word: str) -> str:
    from copack_agents import leak_check

    try:
        leak_check.check_tree(word, leak_check.load_leak_patterns(), "text")
    except leak_check.LeakRuleError:
        return "(refused)"
    return word


def nearest_rank(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    return xs[max(math.ceil(Fraction(str(q)) * len(xs)), 1) - 1]


def mean_wait(servers: list[Server]) -> float | None:
    s = [x.growth("queue_time_sum") for x in servers]
    n = [x.growth("queue_time_count") for x in servers]
    if None in s or None in n or not sum(n):  # type: ignore[arg-type]
        return None
    return sum(s) / sum(n)  # type: ignore[arg-type]


STATS_KEYS = ("evictions", "evicted_stale_table", "evicted_unknown")  # of the stats file, for the two shares below
ZERO_EVICTIONS = "0 in the file"


@dataclass
class TableShares:
    """How far a rule that reads the phase table ordered like LRU, from the server's stats file.

    ``stale``: the share in % of its evictions made under a stale table. ``unknown``: the share made under an unknown
    phase that is not stale, (evicted_unknown less evicted_stale_table) divided by evictions: a server with no table
    or with a table that was never stamped, and blocks whose agent the table does not hold. In both cases the rule
    cannot see a phase and orders like LRU.

    ``not_read``: why there is no share, or "". A file with no such key is "not read": a key that is absent is never
    a count of 0. A count of 0 evictions is "0 in the file", not "no eviction": the plugin writes the file at each
    25th eviction call, so its last counts lag.
    """
    stale: float | None = None
    unknown: float | None = None
    not_read: str = ""

    @property
    def zero(self) -> bool:
        return self.not_read == ZERO_EVICTIONS


def table_shares(s: Server) -> TableShares:
    if not s.stats:
        return TableShares(not_read="no stats file")
    absent = [k for k in STATS_KEYS if not isinstance(s.stats.get(k), (int, float)) or isinstance(s.stats.get(k), bool)]
    if absent:
        return TableShares(not_read=f"not read: the stats file has no count {', '.join(absent)}")
    if not s.stats["evictions"]:
        return TableShares(not_read=ZERO_EVICTIONS)
    n = float(s.stats["evictions"])
    return TableShares(100.0 * s.stats["evicted_stale_table"] / n,
                       100.0 * (s.stats["evicted_unknown"] - s.stats["evicted_stale_table"]) / n)


def server_lines(cell: Cell, s: Server, cfg: dict) -> list[str]:
    ttft = [float(c["ttft_ms"]) for c in s.calls.values() if c["state"] == "answered" and c.get("ttft_ms") not in ("", None)]
    r = usage_r(s)
    no_token = None
    could = None
    if r is not None:
        could = sum(blocks(int(c["prefix_chars"] or 0) * r, cfg["block_tokens"]) for c in s.calls.values()
                    if c["state"] in ("answered", "open_token"))
        if could:
            no_token = 100.0 * float(s.count("open_no_token_prefix_chars") * r) / could
    lines = [f"  s{s.index} (condition {s.condition}, {s.rule}): answered {s.count('answered_calls')}, open with a first "
             f"token {s.count('open_token_calls')}, open with none {s.count('open_no_token_calls')}, failed "
             f"{s.count('failed_calls')}, offered requests (sent) {s.count('sent_calls')}, not sent "
             f"{_int(s.row.get('unstarted_calls'), 'unstarted_calls')}, lost sessions "
             f"{_int(s.row.get('lost_sessions'), 'lost_sessions')}; mean wait {_f(mean_wait([s]), 2)} s; p95 time to first "
             f"token {_f(nearest_rank(ttft, 0.95), 1)} ms; open calls with no first token, prefix times r as a share of "
             f"could: {_f(no_token, 2)}%",
             f"    answered calls with no count of cached tokens: {s.no_cached}"
             f"{' (more than ' + str(cfg['no_cached_tokens_pct']) + '% of its answered calls)' if s.lacks_cached(cfg) else ''}"
             f"; prompts that the server refused (HTTP 400): {refused_prompts(list(s.calls.values()))}; preemptions: "
             f"{_f(s.growth('preemptions'), 0)}"]
    if s.rule != NO_TABLE_RULE:
        sh = table_shares(s)
        if sh.not_read:
            why = sh.not_read + (" (the plugin writes its counts at each 25th eviction call, so the last counts lag)"
                                 if sh.zero else "")
            lines.append(f"    evictions under a stale table, and under an unknown phase that is not stale: {why}")
        else:
            lines.append(f"    evictions under a stale table: {_f(sh.stale, 2)}% (evicted_stale_table divided by evictions); "
                         f"under an unknown phase that is not stale: {_f(sh.unknown, 2)}% (evicted_unknown less "
                         "evicted_stale_table, divided by evictions). In both the rule orders like LRU")
    if s.stats:
        calls = s.stats.get("evict_calls") or 0
        total = s.stats.get("evict_ns_total") or 0
        lines.append(f"    the plugin's eviction calls: {calls}, {_f(total / 1e6, 1)} ms in all, mean "
                     f"{_f(total / calls / 1e3 if calls else None, 1)} us, longest {_f((s.stats.get('evict_ns_max') or 0) / 1e3, 1)} us")
    return lines


def cell_lines(cell: Cell, cfg: dict) -> list[str]:
    def column(name: str) -> list[float]:
        vals = [_num(r.get(name), name) for r in cell.host or []]
        return [v for v in vals if v is not None]

    low_mem, guest = min(column("mem_available_mb"), default=None), max(column("guest_rss_max_mb"), default=None)
    flag = low_mem is not None and low_mem < cfg["mem_available_floor_mb"]
    swap, kills = kernel_growth(cell.meta, "pswpout_delta"), kernel_growth(cell.meta, "oom_kill_delta")
    head = (f"{cell.label} (order {cell.meta.get('order')}): {'VOID, ' + cell.void if cell.void else 'read'}; lowest "
            f"MemAvailable {'not read' if low_mem is None else _f(low_mem, 0) + ' MiB'}{' FLAGGED: below ' + format(cfg['mem_available_floor_mb'], ',') + ' MiB' if flag else ''}; "
            f"largest guest RSS {'not read' if guest is None else _f(guest, 0) + ' MiB'}; swap-out "
            f"{'not read' if swap is None else str(swap) + ' pages'}; OOM kills {'not read' if kills is None else kills}; "
            f"mean wait over its servers {_f(mean_wait(cell.servers), 2)} s")
    return [head] + [x for s in cell.servers for x in server_lines(cell, s, cfg)]


def pair_line(p: Pair, cfg: dict) -> str:
    base = f"  launch {p.seed}, group {p.group}: "
    if p.void:
        return base + "void: " + p.void
    out = base + f"ratio {_f(p.ratio)}"
    if p.reads is not None:
        out += (f" (read MiB for each 1,000 tokens of could {_f(p.reads[0], 4)} and {_f(p.reads[1], 4)}; chunk hits "
                f"{_f(p.hits[0], 0)} and {_f(p.hits[1], 0)})")  # type: ignore[index]
    if cfg["tested_reading"] == "common_calls":
        out += f"; second reading, all calls that count: {_f(p.second_ratio)}"
    if p.flag:
        out += f"; FLAG: the answered calls differ by more than {cfg['flag_answered_gap_pct']}%"
    if p.differ:
        out += (f"; {len(p.differ)} common calls where the two servers' usage_prompt_tokens differ (could uses their "
                f"mean): " + ", ".join(f"{_safe_word(a)} call {k}" for a, k in p.differ))
    return out


def _against(x: float, span: list[float]) -> str:
    return "below" if x < span[0] else "above" if x > span[1] else "inside"


def prediction_text(pred: dict, cfg: dict) -> str:
    """One prediction in words, as the report prints it for a count of sessions that it does not score."""
    text = f"Effect, median below {cfg['band'][0]:g}" if pred["verdict"] == "effect_below" else "nothing predicted"
    if pred.get("model_interval"):
        text += f"; the simulator's interval {pred['model_interval'][0]:g} to {pred['model_interval'][1]:g}"
    return text


def model_line(median: float, pred: dict) -> str:
    """Where the median lies against the simulator's interval and against the span of its quartiles."""
    lo, hi = pred["model_interval"]
    text = f"The median lies {_against(median, pred['model_interval'])} the simulator's interval, {lo:g} to {hi:g}"
    if pred.get("model_quartiles"):
        qlo, qhi = pred["model_quartiles"]
        text += f", and {_against(median, pred['model_quartiles'])} the span of its quartiles, {qlo:g} to {qhi:g}"
    return text + (". A description in another measure: the simulator counts blocks over each rule's own answered "
                   "calls, and this test counts server tokens over the common calls.")


def token_unit_lines(res: "Result", cfg: dict) -> list[str]:
    """For each launch: its server tokens for each fleet-file token, over the cells that are not void."""
    low, high = cfg["token_unit_band"]
    out = []
    for seed in res.seeds:
        unit = token_unit([token_counts(c, c.servers) for c in res.cells if c.meta["seed"] == seed and not c.void])
        where = "not read" if unit is None else f"{unit:.4f}, {'inside' if low <= unit <= high else 'OUTSIDE'} the band"
        out.append(f"  launch {seed}: {where}")
    return out


def verdict_lines(v: Verdict, cfg: dict) -> list[str]:
    con = v.contrast
    low, high = cfg["band"]
    lines = [f"{con['id']}, {con['label']}: {'tested' if con['tested'] else 'a description, no p-value'}"]
    lines.append(f"  valid pairs {len(v.valid)} of {len(v.pairs)}; median ratio {_f(v.median)} (the middle on the log "
                 f"scale: of an even count, the geometric mean of the two middle ratios); order-statistic "
                 f"interval of the median (at least 95%, no error control): "
                 f"{'none' if v.interval is None else _f(v.interval[0]) + ' to ' + _f(v.interval[1])}")
    if con.get("reading") == "file_tier_reads":
        lines.append(f"  server-cells with got above could: {sum(p.got_above for p in v.pairs)}. That is no void rule "
                     "here: this reading does not use got")
    if con["tested"]:
        # A contrast that is not tested prints no p: with too few pairs a p would read as a result.
        shown = "none" if v.verdict == "not tested" else _p(v.test.p)
        lines.append(f"  pairs in the test (log ratio not 0) {v.test.n}; sum of positive ranks {_f(v.test.w_plus, 1)}; "
                     f"exact two-sided p {shown}; Holm step {_p(v.rate)}; verdict: {v.verdict}")
        if v.prediction:
            lines.append(f"  the prediction fixed before the run (Effect, median below {low:g}): {v.prediction}")
        if v.verdict == "Inconclusive" and v.pred and v.pred["verdict"]:
            lines.append(f"  With {cfg['least_pairs']} valid pairs or more, an inconclusive verdict counts against the model.")
        if v.median is not None and v.pred and v.pred.get("model_interval"):
            lines.append("  " + model_line(v.median, v.pred))
        for count in sorted(v.on_record, key=int):
            lines.append(f"  the prediction for {count} sessions for each server is on record, not scored: "
                         f"{prediction_text(v.on_record[count], cfg)}")
        lines.append("  " + SQUARE_LIMIT)
    if len(v.pairs) == 16 and len(v.valid) == 16 and all(_edge(low) <= p.exact <= _edge(high) for p in v.valid):  # type: ignore[operator]
        lines.append(f"  All 16 ratios inside [{low:g}, {high:g}], a description with no error control: it is about the "
                     "median of the pair ratios; the groups are random draws from C's pool, so it is about a new group "
                     "on this host; pairs of one launch share its machine, its cells and its queue.")
    for seed in sorted({p.seed for p in v.pairs}, key=str):
        lines.append(f"  launch {seed}, the eight ratios: " +
                     ", ".join("void" if p.void else _f(p.ratio) for p in v.pairs if p.seed == seed))
    lines += [pair_line(p, cfg) for p in v.pairs]
    return lines


@dataclass
class Result:
    cells: list[Cell]
    voids: list[VoidFile]
    corrected: str
    pairs: dict[str, list[Pair]]
    verdicts: list[Verdict]
    sessions: int | None = None  # of each server, the same in every cell and launch
    large_bytes: int | None = None  # the size of the large tier, the same in every cell and launch
    seeds: list = field(default_factory=list)  # every launch of the folder, also one whose cells are all void files
    left_out: str = ""  # the launch that was replaced and is not read, in words


def analyse(cells: list[Cell], voids: list[VoidFile], cfg: dict, left_out: str = "") -> Result:
    corrected = cells[0].meta["corrected_order"] if cells else "none"
    sessions, large = layout(cells) or (None, None)
    pairs = all_pairs(cells, cfg, corrected, voids)
    seeds = sorted(launches(cells, voids), key=str)
    return Result(cells, voids, corrected, pairs, verdicts(pairs, cfg, corrected, sessions, large), sessions, large,
                  seeds, left_out)


def launch_lines(res: Result) -> list[str]:
    """One line for each launch of the folder: its cells that were read and its void files."""
    out = []
    for seed in res.seeds:
        read = sum(1 for c in res.cells if c.meta["seed"] == seed)
        void = sum(1 for v in res.voids if str(v.seed) == str(seed))
        out.append(f"  launch {seed}: {read} cells read, {void} void files"
                   + ("" if read else ": every cell of this launch is void, so each of its pairs is void"))
    return out


def waits_by_condition(res: Result) -> list[str]:
    out = []
    for seed in res.seeds:
        parts = []
        for cond in range(8):
            ss = [s for c in res.cells if c.meta["seed"] == seed for s in c.servers if s.condition == cond]
            parts.append(f"condition {cond} {_f(mean_wait(ss), 2)} s")
        out.append(f"  launch {seed}: " + ", ".join(parts))
    return out


def report(res: Result, cfg: dict) -> str:
    lines = [f"Test C, the eviction order (plan {cfg['plan']}). Corrected order: {res.corrected}. Tested reading: "
             f"{cfg['tested_reading']}. Cells read: {len(res.cells)}; void cell files: {len(res.voids)}"
             + (" (" + ", ".join(_safe_word(v.name) for v in res.voids) + ")" if res.voids else "") + "."]
    lines.append("Launches:")
    lines += launch_lines(res)
    if res.left_out:
        lines.append(res.left_out)
    small = max(t for t in (c["tier_bytes"] for c in cfg["conditions"]) if t != LARGE)
    lines.append(f"Every launch: {res.sessions} sessions for each server; the large tier is {_gib(res.large_bytes)} and "
                 f"the small tier {_gib(small)}, from the cell files.")
    void_cells = [c for c in res.cells if c.void]
    lines.append(f"Cells that are void: {len(void_cells)}" + ("." if not void_cells else ":"))
    lines += [f"  {c.label}: {c.void}" for c in sorted(void_cells, key=lambda c: (str(c.meta['seed']), c.meta.get('cell') or 0))]
    no_swap = sum(1 for c in res.cells if kernel_growth(c.meta, "pswpout_delta") is None)
    no_kills = sum(1 for c in res.cells if kernel_growth(c.meta, "oom_kill_delta") is None)
    lines.append(f"Cells with no reading of the kernel's swap-out count: {no_swap} of {len(res.cells)}; with no reading "
                 f"of its count of OOM kills: {no_kills} of {len(res.cells)}. No cell is void by a reading that was not "
                 "made: the run script alone marks a cell void on these counts.")
    lines.append(f"Holm over {sum(1 for v in res.verdicts if v.contrast['tested'])} tested contrasts at {cfg['alpha']:g}; "
                 f"a contrast with fewer than {cfg['least_pairs']} pairs in the test is not tested.")
    low, high = cfg["token_unit_band"]
    lines.append(f"Server tokens for each fleet-file token (usage_prompt_tokens divided by the file's prompt_tokens, over "
                 f"the answered calls). The verdicts stand inside the band {low:g} to {high:g}:")
    lines += token_unit_lines(res, cfg) + [""]
    for v in res.verdicts:
        lines += verdict_lines(v, cfg) + [""]
    lines.append("Mean wait for each condition of a launch (the growth of the queue time's sum divided by that of its count):")
    lines += waits_by_condition(res) + [""]
    lines.append("Server-cells:")
    for c in sorted(res.cells, key=lambda c: (str(c.meta["seed"]), c.meta.get("cell") or 0)):
        lines += cell_lines(c, cfg)
    return "\n".join(lines) + "\n"


def numbers(res: Result) -> list[dict[str, str]]:
    out = []
    cells = str(len(res.cells))

    def add(token: str, what_key: str, printed: str, value: object, pairs: int, formula: str, what: str) -> None:
        out.append({"macro": f"NumOrd{token}{what_key}", "printed": printed, "value": "" if value is None else str(value),
                    "cells": cells, "pairs": str(pairs), "formula": formula, "what": what})

    for v in res.verdicts:
        t, n = v.contrast["token"], len(v.valid)
        add(t, "Pairs", str(n), n, n, "count of valid pairs", f"{v.contrast['id']}: valid pairs")
        add(t, "Median", _f(v.median, 2), None if v.median is None else round(v.median, 6), n,
            "median of the pair ratios on the log scale: of an even count, the geometric mean of the two middle ratios",
            f"{v.contrast['id']}: median ratio")
        if v.contrast["tested"]:
            add(t, "TestPairs", str(v.test.n), v.test.n, n, "valid pairs whose log ratio is not 0",
                f"{v.contrast['id']}: pairs in the test")
            p = None if v.verdict == "not tested" else v.test.p  # no p for a contrast that is not tested
            add(t, "P", _p(p), None if p is None else round(float(p), 6), n,
                "exact signed-rank count of sign vectors divided by 2 to the power of the pairs in the test",
                f"{v.contrast['id']}: exact two-sided p")
            add(t, "Verdict", v.verdict, None, n, "Effect when the contrast rejects at its Holm step and the median "
                "lies outside the band", f"{v.contrast['id']}: verdict")
    return out


def render_tex(made: list[dict[str, str]]) -> str:
    head = ("% Numbers of test C, the eviction order on eight servers. Made by `python3 -m analysis.c8_order`.\n"
            "% Do not edit: change the rows, and build again.\n")
    return head + "".join(f"\\newcommand{{\\{n['macro']}}}{{{n['printed']}}}% cells={n['cells']}\n"
                          for n in sorted(made, key=lambda n: n["macro"]))


OUT_FILES = ("numbers_c8.tex", "numbers_c8.csv", "c8_report.txt")


def check_texts(texts: dict[str, str]) -> None:
    """Every line through the leak rule. On a finding nothing is written."""
    from copack_agents import leak_check

    pats = leak_check.load_leak_patterns()
    for name, text in texts.items():
        for n, line in enumerate(text.splitlines(), start=1):
            try:
                leak_check.check_tree(line, pats, "line")
            except leak_check.LeakRuleError:
                raise C8Error(f"the leak rule refuses line {n} of {name}, so no file is written") from None


def write(res: Result, cfg: dict, out_dir: Path | str) -> dict[str, str]:
    made = numbers(res)
    table = io.StringIO()
    w = csv.DictWriter(table, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
    w.writeheader()
    w.writerows(sorted(made, key=lambda n: n["macro"]))
    texts = dict(zip(OUT_FILES, (render_tex(made), table.getvalue(), report(res, cfg))))
    check_texts(texts)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    return texts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="the folder that holds the cells of test C")
    ap.add_argument("--out", required=True, help="the folder for numbers_c8.tex, numbers_c8.csv and c8_report.txt")
    ap.add_argument("--config", help="the config file with the entry order (default: analysis/contrasts_c8.json)")
    ap.add_argument("--replaced-seed", type=int, metavar="SEED",
                    help="the seed of a launch that another launch replaced: its cells are not read. Without it, a "
                         "folder with more than two launches stops the build")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        cells, voids = read_runs(args.runs, cfg, cfg["plan"], replaced=args.replaced_seed)
        if not cells:
            raise C8Error(f"the folder of runs holds no cell file of plan {cfg['plan']}")
        left = ""
        if args.replaced_seed is not None:
            n_cells, n_voids = launch_files(args.runs, cfg["plan"], args.replaced_seed)
            left = (f"Left out: launch {args.replaced_seed}, named as the replaced launch. Its {n_cells} cell files and "
                    f"{n_voids} void files are not read, and none of its cells is in any pair.")
        texts = write(analyse(cells, voids, cfg, left), cfg, args.out)
        print(texts["c8_report.txt"], end="")
        return 0
    except C8Error as e:
        print("STOPPED: " + _safe_line(str(e)), file=sys.stderr)
        return 2
    except OSError as e:
        print("STOPPED: " + _safe_line(f"{Path(str(e.filename or 'a file')).name} cannot be read or written"), file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - whatever else goes wrong ends in one stop line, with no trace
        # Exit 3, not 2: a 2 says "change the run's files or the command", and this is a fault of the analysis.
        print(f"STOPPED: an error that the analysis does not handle ({type(e).__name__}); nothing was written",
              file=sys.stderr)
        return 3


def _safe_line(text: str) -> str:
    return " ".join(_safe_word(w) for w in text.split())


if __name__ == "__main__":
    raise SystemExit(main())
