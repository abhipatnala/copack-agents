"""E1, returning agents on one GPU host: the numbers, the decision rule for set-up 4, and the figure.

    python3 -m analysis.e1_returns --runs <folder of cells> --out <folder>
    python3 -m analysis.e1_returns --paper paper

The first form reads every cell under ``--runs`` and writes ``numbers_e1.tex`` (one
``\\newcommand`` for each macro, ``\\NumRet...``), ``numbers_e1.csv`` (for each macro its
printed and its unrounded value, its cells, its count of rows and its formula) and
``e1_report.txt``, which it also prints: every table, and the decision rule with the numbers
behind each step. The second form writes the two tracked files of the paper,
``figures/returns.tikz`` and ``e1-slots.tex``. Both hold names only: the figure reads every
value from the macros at build time, so with no numbers file it draws its axes and no point.

Every threshold, the set-ups, the levels and the repeats come from the entry ``returns`` of
``analysis/contrasts.json``. The main build (``python3 -m analysis``) does not read that entry.

**A cell** is one run of the replay: one set-up at one level of retained sessions, in one
repeat. Its folder holds ``cell.json`` and the files below.

**Names.** FIXED names are those of the harness (``commands.csv`` with the schema
``copack-commands/2``, ``requests.csv`` with ``copack-requests/1``) and the keys of one freeze
record (``freeze_entries()`` of the coordinator, schema ``copack-density-freezes/1``). The
keys of the cell file stand in one place here, in ``TAKEN``; the run script writes them as
they are. The cell file's key ``files`` names the cell's files by path from the cell's folder:
``row``, ``commands``, ``requests``, ``parks``, ``freezes`` and ``samplers``. Every file is read
through that map. A cell file with no such key is read by the default names. The samplers
file is the run script's: ``sample_mono_ms``, ``pswpout`` and ``server_read_kb``. A cell file
with the ``files`` map that names no fleet file, or one that cannot be read, stops the build
with the cell's name: the rows never stand in for the file's commands there.

**One cell's headline:** ``cell_headline(cell, cfg)`` gives the offered count, the failed share
and the p95 of a cell, from its rows and its fleet file. The screen uses it, and the run
script's screen calls it on the same rows; its name and arguments stay.

**What this module writes** passes the leak rule: a division is written as "divided by", and
an unrounded value in ``numbers_e1.csv`` has at most 6 decimal places.

**The headline measure** (panel A): ``(end_s - sched_s) * 1000`` of a step's first command
(``step`` 0), for commands whose ``idle_before_ms`` is at least ``after_idle_ms`` and whose
fixed time lies in the cell's measured window. Every offered command counts. A command that
failed (``ok`` 0, with any error word, also ``session_lost``) or that had no exit status
``command_timeout_ms`` after its fixed time counts as ``command_timeout_ms``. So does a command
that ended ok but more than ``command_timeout_ms`` after its fixed time: it is failed at the
limit, as a command with no end is. A step offered more than ``LATE_MS`` (1,000 ms) after its
fixed time (``submit_late_ms``) inherits its session's lateness: its wake is hot. It stays in
the headline, each cell prints how many there are, and it is left out of any split by wake
kind or by ``restored_kb`` (this module prints no such split). A row with ``ok``
0 is a failure and never a time: a ``session_lost`` row did not run and has ``end_s`` equal to
``sched_s``, and a failed wake's ``WAKE`` row is ``step`` 0 of its step. The lost sessions,
by cause, come from the counters of the cell's result row (``lost_sessions``,
``lost_by_cause``), never from the command rows: a wake that fails in the warm-up writes no
``WAKE`` row, and a lost session with no later tool step writes no command row. A tool that only
sleeps (``op`` SLEEP) is left out and counted. At a level whose sessions all use the real
server, the commands are those of the real sessions. At every other level they are those of
the stand-in sessions, and the first commands of the real sessions are a second group.

**The check on stand-in operations.** A tool of the trace that has no operation class runs
the read operation in the fleet files of E1, and the fleet file marks it with the key
``no_class`` of the tool object (the cell file names its fleet file). The mark is joined
to the command rows by the agent and the call (``agent_id`` and ``turn``; the tool of an
agent's end has the index after its last call). Each point has a second value over the
commands without such a tool, by the same print rule, and the share of offered commands with
one. A cell that names no fleet file has neither.

**The window's second half.** Measured commands bunch at the start of the window, so each
point also has a value over the commands whose fixed time lies in the second half of the
cell's window, by the same print rule.

**Stamps.** Files hold every CLOCK_MONOTONIC stamp in ms under a key that ends in
``_mono_ms`` (``parks.jsonl``, ``density-freezes.jsonl``, the samplers, the row's
``run_start_mono_ms``). This module turns them into ns when it reads them, and refuses a key
that ends in ``_mono_ns`` on disk.

**When a value prints.** ``print_rule``: the pooled quantile (p95) prints with at least
``pooled`` offered commands over the repeats and ``each_repeat`` in every planned repeat. The
real sessions have ``real_sessions_rule`` (p90). A point with more than ``hollow_above_pct`` of
failed or timed-out commands is hollow. A line ends with a cross at the first level with
``line_ends_at_pct`` or more, and no later point of the line is drawn. A p95 that has no rule
of its own (a bin of idle time, an operation, a burst, a group of requests) prints with at
least ``least_for_a_p95`` values.

**Time to first token** (panel B): requests to the real server whose submit lies in the
window. A request with no token, or with one later than ``ttft_timeout_ms``, counts as
``ttft_timeout_ms``.

**Overlap.** A write is a freeze of CoPack (from the start of its helper, or from the kill if
the record has no such stamp, to the durable stamp plus the apply step), a snapshot write of
the stock snapshot, or a sampler interval in which the kernel swapped pages out. KV-read time is
the sum of the sampler intervals in which the server's processes read bytes from the drive. A
request overlaps a write if a write was in flight in the first ``overlap_window_ms`` after its
submit. The window is fixed, because a long wait would overlap more by its length alone.

**The tuned screen** (``screen``): the cells of the kind ``screen`` (one run for each
candidate of set-up 1). For each, the share of failed and timed-out commands, the p95 of the
headline measure over its offered commands, and the count of kernel values that the cell file
gives; then the choice of ``analysis.tuned_screen.choose`` with its reasons, the function that
the run script calls. If a cell file holds the lines that the run script recorded, the report
says whether they are the same.

**The 16-VM check** (``read_checks``): every launch runs its own check and sets its own levels
from it, so the file of each launch under the folder of runs is read by itself. For each: the
kernel memory of one VM at the two readings, the floor (the limit of the sandboxes in a cell
over the second reading), the sessions of each level, and three limits of the reading. A void
check prints as void with its reason and gives no level. A launch with no file prints "not
read". Where the checks of the repeats' launches give different sessions for a level, the
report prints each count, and no count stands for the repeats.

**Decision rule, version 6** (``decide``), written before any launch. Version 6 is version 5
with one change, which decides only which cells the rule counts: a cell whose result row has
the end cause ``disk_full`` is void. It is not read, the report names it among the void cells,
and no point, burst, precondition or condition counts it. A full drive is a limit of the
host's array, not a result of a set-up. Nothing else of the rule changed:

- One cell decides: the level ``decision.level``. The burst cells are printed beside it and
  are not part of the rule. Every percentile is the nearest rank.
- A VERIFY that answered not ok (lost sandbox state) in a cell that a reading uses leaves that
  reading unread, and the report names the cell: the rule, for a cell of set-up 3, 3A or 4 at
  that level and for the precondition cell; "which part acts", for a cell of an arm at that
  level. A failure counts from either source, the row's ``verify_failed`` or a VERIFY row
  that answered not ok, and the report names a cell in which the two disagree. Set-up 4 as
  coded decides nothing; its line names its cell with a failed VERIFY.
- The precondition is read from one cell of set-up 3 at that level, outside the repeats: the
  cell C0 of the first launch (``decision.precondition_cells``). No other launch writes a
  precondition cell, and one with another tag stops the run, as two with one tag do. A cell
  with no window, no committed write record, no committed write span that meets its window on
  the run clock, no real request in its window, or no sampler row inside its window on the
  run clock leaves the rule unread and names the cause. A span meets the window only when the
  two share time above zero. Stamps on another clock are such a lack, never a check that
  fails. Then three checks, in this order: the server read KV from the drive for at least
  ``min_kv_read_s``; a write was in flight in at least ``min_overlap_pct`` of that time; and
  the p95 time to first token of the requests that overlapped a write is at least
  ``min_ttft_ratio`` times that of the others. The last check needs ``min_group_requests`` in
  each group, else the rule is not read and the report prints both counts. If a check fails,
  the outcome is "not testable on this host".
- Condition 1: in every repeat, the gain of set-up 4 in the p95 time to first token is larger
  than the A/A difference of that repeat. Set-up 3 runs twice at the level. The gain is the
  mean of its two cells less set-up 4, and the A/A difference is the distance of the two cells.
  A p95 is read only from ``least_for_a_p95`` requests or more in a cell, else the rule is not
  read and the report names the cell.
- Condition 2: the p95 time of the first command of set-up 4 is at most
  ``command_p95_margin_pct`` above set-up 3's, pooled over the repeats (both cells of set-up 3,
  each with offered commands in every repeat, or the rule is not read).
- Condition 3: the share of failed and timed-out commands of set-up 4 is at most
  ``failed_margin_points`` points above set-up 3's.
- Which part acts, read only when set-up 4 keeps the promise: the gate, if the gate-only arm
  gives at least ``arm_share`` of set-up 4's mean gain and the order-only arm does not. The
  eviction order in the opposite case. Otherwise "both, not separated".
- Set-up 4 and the gate-only arm run with a wait budget for a whole merge. One cell of set-up 4
  as coded runs at the level in each repeat. Both print, named. ``wait_budget()`` gives the rule
  that turned the budget on, from the precondition cell: for each merge, its chunks (the freeze
  record's ``chunks``; ``extents`` stands in as a lower bound) times ``chunk_wait_ms`` times the
  share of time in which a real request waited for its first token, and the p95 of that over
  ``min_merges`` merges or more against ``limit_s``.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import csv
import io
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from . import naming, stats

CONFIG_FILE, CONFIG_KEY = Path(__file__).with_name("contrasts.json"), "returns"
# FIXED: the harness's files.
COMMANDS_FILE, COMMANDS_SCHEMA = "commands.csv", "copack-commands/2"
REQUESTS_FILE, REQUESTS_SCHEMA = "requests.csv", "copack-requests/1"
COMMAND_COLUMNS = ("agent_id", "turn", "step", "op", "end_s", "cmd_ms", "ok", "sched_s", "idle_before_ms", "server",
                   "lost_cause")
REQUEST_COLUMNS = ("agent_id", "server", "submit_s", "ttft_ms")
SLEEP, REAL, STANDIN = "SLEEP", "real", "standin"
CAUSES = ("wake_timeout", "wake_failed", "command_timeout", "command_failed")  # of a lost session, in the harness's order
# FIXED: the counters of the result row of an E1 replay (the row also has lost_sessions and lost_by_cause).
ROW_COUNTERS = ("failed_commands", "wake_timeouts", "command_timeouts")
# FIXED: the schema of one freeze record. The stamps are CLOCK_MONOTONIC ns of the host.
FREEZES_SCHEMA = "copack-density-freezes/1"
# FIXED: a park record of the stock snapshot (FCSandboxRuntime.park_records, freeze_timings): its snapshot_type, the
# stamps of its write (CLOCK_MONOTONIC ns) and the bytes that it wrote.
FULL, SNAPSHOT_KEYS = "Full", ("create_mono_ns", "synced_mono_ns", "snapshot_bytes")
# FIXED: the harness's park records beside commands.csv, and the row column with the run's start on their clock.
# On disk every stamp is ms under a key that ends in _mono_ms; this module turns them into ns when it reads them.
PARKS_FILE, PARKS_SCHEMA, RUN_START = "parks.jsonl", "copack-parks/1", "run_start_mono_ms"
# FIXED: the row column with the fleet clock's zero on CLOCK_MONOTONIC in ms (the harness writes it).
FLEET_ZERO = "t0_mono_ms"
CELL_ZERO = "fleet_zero_s"  # FIXED: of the cell file, the run script's fleet zero on the run clock in s
# The harness's cause word and row column of a VERIFY that answered not ok (a loss of sandbox state).
VERIFY_FAILED = "verify_failed"
# A step offered more than this after its fixed time (submit_late_ms) runs on a VM that its session has just used: its
# wake is hot by the session's own lateness. It stays in the headline, is counted for each cell, and is left out of
# any split by wake kind or by restored_kb (this module prints no such split).
LATE_MS = 1000.0
# FIXED: the key of a tool object in an E1 fleet file whose tool has no class and runs the read operation in its place.
NO_CLASS = "no_class"
# FIXED: the run script's samplers file, one row every 100 ms: the stamp in ms on CLOCK_MONOTONIC, pswpout of
# /proc/vmstat and the KiB that the server's processes read from the drive, both running sums (it also has server_pids).
SAMPLE_TIME, SWAP_OUT, KV_READ = "sample_mono_ms", "pswpout", "server_read_kb"
# FIXED: of a freeze record, the pieces of at most 2 MiB of the helper run that committed. The helper asks the gate
# before each one. A record without it (a park record of the harness) has extents, a lower bound.
CHUNKS, EXTENTS = "chunks", "extents"
# FIXED: the key of the cell file that names the cell's files, by path from the cell's folder, and its six names.
# parks and freezes may be null or name a file that is not there: a run with no park writes no file.
FILES_KEY, FILE_KEYS, MAY_LACK = "files", ("row", "commands", "requests", "parks", "freezes", "samplers"), ("parks", "freezes")
# FIXED: the keys of the cell file, which the run script writes as they are here.
# The four file names are the defaults for a cell file with no files key.
TAKEN = {
    "cell_file": "cell.json",  # one object for each cell
    "cell_schema": "copack-e1-cell/1",
    "setup": "setup",  # the id of the set-up, as the entry's setups name it
    "kind": "kind",  # main, burst or precondition
    "tag": "tag",  # of a precondition cell: C0
    "level": "level",  # the level's name, as the entry's levels name it
    "sessions": "sessions",  # the offered sessions of the cell
    "repeat": "repeat",  # the selection seed of the repeat
    "burst": "burst",  # of a burst cell: the sessions that return at one instant
    "instants": "burst_instants_s",  # of a burst cell: the instants, in s since the run's start
    "window": ("window_start_s", "window_end_s"),  # the measured window, in s since the run's start
    "t0": "run_start_mono_ms",  # of the cell file, when the result row has no run_start_mono_ms (the row's wins)
    "row_file": "messy_real_world_stress.csv",  # the harness's result row, its default name; the run script may name another
    "fleet_file": "fleet_file",  # the path of the cell's fleet file, from the cell's folder
    "candidate": "tuned_setting",  # of a screen cell: the candidate's name as tuned_screen names it ("untuned" for none)
    "kernel_values": "kernel_values",  # of a screen cell: the kernel values that the setting changes
    "screen_lines": "screen_choice_lines",  # of a screen cell: the lines of Choice.lines() that the run script recorded

    "floor": "floor_sessions",  # the predicted floor, in sessions
    "no_room": "no_room_sessions",  # the level at which kernel memory leaves no room for one more live VM
    "gate": ("gate_closed_share_pct", "gate_longest_closed_ms", "gate_yields", "pager_yields"),
    "freezes_file": "density-freezes.jsonl",  # one freeze record a line
    "snapshots_file": "snapshots.jsonl",  # one park record a line for the stock snapshot, if the run writes them apart
    "samples_file": "samples.csv",  # the samplers
    # The run script's per-cell values (the columns of its row), copied into the cell file.
    "zswap": "zswap_ratio",
    "ksm": ("ksm_pages_sharing", "ksm_pages_shared"),
    "drive_written": "drive_written_mb",
}
KINDS = ("main", "burst", "precondition", "screen")
OUTSIDE_REPEATS = ("precondition", "screen")  # kinds of cell that run before the repeats
# FIXED: the experiment ids of E1's rows, by kind of cell and tag: E61 the repeats, E61s the smoke launch L0 (whose
# cell C0 is the precondition), E61t the screen (L1). A cell file that names an id is checked. No other launch exists.
EXPERIMENT_IDS = {("main", ""): ("E61",), ("burst", ""): ("E61",), ("precondition", "C0"): ("E61s",),
                  ("screen", ""): ("E61t",)}
NUMBERS_COLUMNS = ("macro", "printed", "value", "cells", "rows", "formula", "what")
ORDINALS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
MARK_CODE = {"none": 0, "few": 0, "past": 0, "solid": 1, "hollow": 2, "cross": 3}
NOT_TESTABLE, KEEPS, FAILS, UNDECIDED = ("not testable on this host", "set-up 4 keeps the promise",
                                         "set-up 4 does not keep the promise", "not decided")
_CONFIG_KEYS = {"about", "plan", "repeats", "after_idle_ms", "command_timeout_ms", "ttft_timeout_ms", "print_rule",
                "real_sessions_rule", "least_for_a_p95", "hollow_above_pct", "line_ends_at_pct", "levels", "setups", "bursts",
                "idle_bins_ms", "overlap_window_ms", "decision", "wait_budget", "percentile_rule"}
_BUDGET_KEYS = {"budget_ms", "chunk_wait_ms", "limit_s", "min_merges"}
_RULE_KEYS = {"quantile", "pooled", "each_repeat"}
_SETUP_KEYS = {"id", "token", "label", "levels", "bursts", "line", "arm", "legend"}
_DECISION_KEYS = {"version", "level", "precondition_cells", "min_kv_read_s", "min_overlap_pct", "min_ttft_ratio", "min_group_requests",
                  "command_p95_margin_pct", "failed_margin_points", "arm_share", "baseline", "baseline_again", "treatment",
                  "as_coded", "gate_arm", "order_arm"}


class E1Error(ValueError):
    """The entry or a cell does not give a number its value. Nothing is written."""


def _why(e: Exception) -> object:
    """The cause of a file that cannot be read, for a stop line: of the system's error its reason only, because its
    whole text ends with the file's path on the host."""
    return e.strerror if isinstance(e, OSError) and e.strerror else e


# --- the entry of the config ----------------------------------------------------------------------------------------

def load_config(path: Path | str | None = None) -> dict:
    """The entry ``returns`` of the config file, checked."""
    path = Path(path) if path else CONFIG_FILE
    try:
        cfg = json.loads(path.read_text(encoding="utf-8")).get(CONFIG_KEY)
    except (OSError, ValueError) as e:
        raise E1Error(f"the config {path.name} cannot be read: {_why(e)}") from None
    check_config(cfg)
    return cfg


def check_config(cfg: object) -> None:
    if not isinstance(cfg, dict) or set(cfg) != _CONFIG_KEYS:
        raise E1Error(f"the entry {CONFIG_KEY} of the config takes exactly the keys {sorted(_CONFIG_KEYS)}")
    for rule in ("print_rule", "real_sessions_rule"):
        if set(cfg[rule]) != _RULE_KEYS or not 0 < cfg[rule]["quantile"] < 1:
            raise E1Error(f"{CONFIG_KEY}.{rule} takes the keys {sorted(_RULE_KEYS)}, with a quantile between 0 and 1")
    if set(cfg["decision"]) != _DECISION_KEYS:
        raise E1Error(f"{CONFIG_KEY}.decision takes exactly the keys {sorted(_DECISION_KEYS)}")
    if set(cfg["wait_budget"]) != _BUDGET_KEYS:
        raise E1Error(f"{CONFIG_KEY}.wait_budget takes exactly the keys {sorted(_BUDGET_KEYS)}")
    if cfg["percentile_rule"] != PERCENTILE_RULE:
        raise E1Error(f"{CONFIG_KEY}.percentile_rule is {cfg['percentile_rule']!r}; this module computes the {PERCENTILE_RULE}")
    bins = cfg["idle_bins_ms"]
    if not cfg["repeats"] or not bins or bins != sorted(bins) or bins[0] != cfg["after_idle_ms"]:
        raise E1Error(f"{CONFIG_KEY}: there is a repeat, and idle_bins_ms rises from after_idle_ms")
    for s in cfg["setups"]:
        if not {"id", "token", "label", "levels"} <= set(s) or set(s) - _SETUP_KEYS:
            raise E1Error(f"{CONFIG_KEY}: a set-up takes the keys {sorted(_SETUP_KEYS)}")
        if (s.get("line") or s.get("arm")) and not s.get("legend"):
            raise E1Error(f"{CONFIG_KEY}: set-up {s['id']} is drawn and has no legend")
    tokens = [x["token"] for x in cfg["levels"] + cfg["setups"]]
    if len(set(tokens)) != len(tokens) or not all(t.isalpha() for t in tokens):
        raise E1Error(f"{CONFIG_KEY}: a token of a level or of a set-up has letters only and is used once")
    levels, ids = [lv["name"] for lv in cfg["levels"]], [s["id"] for s in cfg["setups"]]
    if len(set(levels)) != len(levels) or len(set(ids)) != len(ids) or len(cfg["repeats"]) > len(ORDINALS):
        raise E1Error(f"{CONFIG_KEY}: a level name and a set-up id are used once, and there are at most {len(ORDINALS)} repeats")
    for s in cfg["setups"]:
        if set(s["levels"]) - set(levels) or set(s.get("bursts", [])) - set(cfg["bursts"]["sizes"]):
            raise E1Error(f"{CONFIG_KEY}: set-up {s['id']} names a level or a burst that the entry does not have")
    d = cfg["decision"]
    roles = [d[k] for k in ("baseline", "baseline_again", "treatment", "as_coded", "gate_arm", "order_arm")]
    if d["level"] not in levels or cfg["bursts"]["level"] not in levels or set(roles) - set(ids) or len(set(roles)) != len(roles):
        raise E1Error(f"{CONFIG_KEY}.decision names a level or a set-up that the entry does not have, or one set-up twice")


def setup_of(cfg: dict, sid: str) -> dict:
    return next(s for s in cfg["setups"] if s["id"] == sid)


def level_of(cfg: dict, name: str) -> dict:
    return next(lv for lv in cfg["levels"] if lv["name"] == name)


# --- cells ----------------------------------------------------------------------------------------------------------

@dataclass
class Cell:
    name: str
    setup: str
    kind: str
    level: str
    repeat: int
    sessions: int
    tag: str = ""
    burst: int = 0
    window: tuple[float, float] | None = None
    t0_ns: int | None = None
    instants: tuple[float, ...] = ()
    meta: dict = field(default_factory=dict)
    commands: list[dict] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)
    freezes: list[dict] = field(default_factory=list)
    snapshots: list[dict] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    stand_ins: frozenset[tuple[str, int]] | None = None  # (agent, call) of the tools with a stand-in operation; None: no fleet file
    sessions_of_file: frozenset[str] | None = None  # the trace sessions (session_ref) of the fleet file
    row: dict | None = None  # the harness's result row of the cell
    fleet_tools: "dict[tuple[str, int], FleetTool] | None" = None  # the fleet file's tools with a fixed time
    horizon_ms: float | None = None  # the fleet file's horizon, on the fleet clock
    series: str = ""  # "" a cell of A; B2, C or C_OLD a packing cell, read apart (packing_series)


# --- the packing cells: B2 and C, read apart from A --------------------------------------------------------------

# FIXED: the run script's packing plans (scripts/run_one_host.py, the names that start with E1_PACKING_),
# with C's revised counts. A fixed level is named n<count> in the cell file.
# B2 (--plan e1 --packing b2, under E61): set-up 3O on A's lines and bursts, and set-ups 3, 4, 3O at n2048 and n2496.
# C (--plan e1-packing, under E61p): one run, seed 42, set-ups 1, 3, 3O, 4 at 128, 256, 384 and 512 sessions.
OLDEST_IDLE = {"id": "3O", "token": "CopackOldest", "label": "set-up 3, the reaper parks the oldest idle VM (reaper order "
               "oldest_idle)"}
B2_COUNTS, B2_SETUPS = (2048, 2496), ("3", "4", "3O")
B2_3O_LEVELS = ("0.12", "0.25", "0.50", "0.75", "1.10")  # 3O on A's lines; its bursts at 0.50; not at the all-real level
C_ID, C_SEED, C_SETUPS, C_COUNTS = "E61p", 42, ("1", "3", "3O", "4"), (128, 256, 384, 512)
C_OLD_COUNTS = (1472, 1792, 2048, 2496)  # C's counts before the revision: named and not read
C_OLD = "C, historical counts"


def _count(level: str) -> int | None:
    return int(level[1:]) if level.startswith("n") and level[1:].isdigit() else None


def packing_series(name: str, meta: dict) -> str:
    """The packing series of a cell file: "" for a cell of A, B2, C, or C_OLD. A cell of the packing names that is none
    of the producer's cells stops: an unknown shape is never read into a series."""
    setup, level, kind, exp = (str(meta.get(k, "")) for k in ("setup", "level", "kind", "experiment_id"))
    count = _count(level)
    if exp == C_ID:
        if kind == "main" and setup in C_SETUPS and count in C_OLD_COUNTS:
            return C_OLD
        if (kind != "main" or setup not in C_SETUPS or count not in C_COUNTS or str(meta.get("repeat")) != str(C_SEED)
                or str(meta.get("sessions")) != str(count)):
            raise E1Error(f"{name}: a cell of {C_ID} that is none of C's cells (set-ups {', '.join(C_SETUPS)}, main, at "
                          f"{', '.join(f'n{n}' for n in C_COUNTS)}, seed {C_SEED}, sessions equal to the count)")
        return "C"
    if setup != OLDEST_IDLE["id"] and count is None:
        return ""
    fixed = kind == "main" and setup in B2_SETUPS and count in B2_COUNTS and str(meta.get("sessions")) == str(count)
    on_lines = setup == OLDEST_IDLE["id"] and count is None and (
        (kind == "main" and level in B2_3O_LEVELS) or (kind == "burst" and level == "0.50" and str(meta.get("burst")) in ("8", "32")))
    if exp not in ("", "None", "E61") or not (fixed or on_lines):
        raise E1Error(f"{name}: a cell of set-up {setup} at the level {level} ({kind}, {exp or 'no experiment id'}) is none of "
                      f"B2's cells (set-up 3O on A's lines and bursts, set-ups {', '.join(B2_SETUPS)} at "
                      f"{', '.join(f'n{n}' for n in B2_COUNTS)}, under E61)")
    return "B2"


def packing_cfg(cfg: dict) -> dict:
    """The entry with the packing set-ups and fixed levels added, for the packing cells alone. A's entry is not changed."""
    out = copy.deepcopy(cfg)
    fixed = [f"n{n}" for n in (*C_COUNTS, *B2_COUNTS)]
    out["levels"] += [{"name": n, "token": "Fixed" + n[1:]} for n in fixed]
    for s in out["setups"]:
        if s["id"] in ("1", "3", "4"):
            s["levels"] = list(s["levels"]) + fixed
    out["setups"].append({**OLDEST_IDLE, "levels": [*B2_3O_LEVELS, *fixed], "bursts": [8, 32]})
    return out


def packing_lines(res: "Result") -> list[str]:
    """The packing part of the report: each cell by itself, with A's measures. Nothing of it enters A's points, rule,
    figure or numbers."""
    cells, cfg = res.packing, packing_cfg(res.cfg)
    if not (cells or res.packing_void or res.packing_checks):
        return []
    label = {s["id"]: s["label"] for s in cfg["setups"]}
    least = cfg["least_for_a_p95"]

    def one(c: Cell) -> str:
        h, (ttft, none) = cell_headline(c, cfg), ttft_values(c, cfg)
        lost = lost_sessions(c)
        share = "none" if h.failed_share is None else f"{_fmt(100 * h.failed_share, 2)}%"
        cmd = (f"{_fmt(h.p95_ms)} ms" if h.offered >= least else
               "no measurement" if not h.offered else f"no value ({h.offered} offered, under {least})")
        tok = p95_or_none(ttft, cfg)
        return (f"  {c.name}: set-up {c.setup} ({label.get(c.setup, 'no label')}), level {c.level}, {c.kind}, repeat {c.repeat}: "
                f"offered {h.offered}, failed or timed out {h.failed} = {share}, p95 first command after idle {cmd}; "
                f"requests {len(ttft)}, no token {none}, p95 time to first token "
                + (f"{_fmt(tok)} ms" if tok is not None else "no measurement" if not ttft else f"no value ({len(ttft)}, under {least})")
                + "; lost sessions " + ("not read (no result row)" if lost is None else str(sum(lost.values()))))

    out = ["", "The packing cells, read apart: none of them enters A's points, decision rule, figure or numbers."]
    b2 = [c for c in cells if c.series == "B2"]
    if b2:
        out.append(f"B2 (set-up 3O and the fixed levels {', '.join(f'n{n}' for n in B2_COUNTS)}, under E61): {len(b2)} cells, each "
                   "by itself. B2 runs no arms, so no effect is put on a part that it does not run.")
        out += [one(c) for c in sorted(b2, key=lambda c: (c.setup, c.level, c.kind, c.repeat, c.name))]
    c_cells = [c for c in cells if c.series == "C"]
    if c_cells:
        out.append(f"C ({C_ID}, seed {C_SEED}, set-ups {', '.join(C_SETUPS)} at {', '.join(str(n) for n in C_COUNTS)} sessions): one "
                   "run per cell, descriptive. No repeat is made up, and no interval, maximum or effect is read from one run.")
        out += [one(c) for c in sorted(c_cells, key=lambda c: (_count(c.level), C_SETUPS.index(c.setup), c.name))]
        have = {(c.setup, _count(c.level)) for c in c_cells}
        gone = [f"set-up {s} at n{n}" for n in C_COUNTS for s in C_SETUPS if (s, n) not in have]
        if gone:
            out.append("  C's cells with no cell file under the folder of runs (not run, void or not copied): " + ", ".join(gone) + ".")
    old = [c for c in cells if c.series == C_OLD]
    if old:
        out.append(f"C cells of the historical counts ({', '.join(str(n) for n in C_OLD_COUNTS)}), not read and not "
                   "mixed with the revised series: " + ", ".join(_leak_safe(c.name, "(a name that the leak rule refuses)") for c in old) + ".")
    for v in res.packing_void:
        out.append(f"void packing cells, not read: {v.tag}: {v.reason}")
    for ck in res.packing_checks:
        out.append(f"C's 16-VM check ({ck.name}): {'void' if ck.why else 'read'}. C's counts are fixed and are not set from it.")
    return out


def stand_in_tools(fleet: dict) -> frozenset[tuple[str, int]]:
    """The tools of a fleet file that carry the stand-in mark, by agent and call. The end's tool follows the last call."""
    mark, out = NO_CLASS, set()
    try:
        for a in fleet["agents"]:
            tools = [c.get("tool") for c in a["calls"]] + [a["end"].get("tool")]
            out |= {(a["agent_id"], k) for k, tool in enumerate(tools) if tool and tool.get(mark)}
    except (KeyError, TypeError, AttributeError):
        raise E1Error("the fleet file does not have agents with an agent_id, calls and an end") from None
    return frozenset(out)


@dataclass(frozen=True)
class FleetTool:
    sched_ms: float  # the fixed time on the fleet clock
    idle_ms: float
    op: str
    no_class: bool


def fleet_tools(fleet: dict) -> tuple[dict[tuple[str, int], FleetTool], float | None]:
    """Every tool of a fleet file with a fixed time, by agent and call, and the file's horizon in ms (None: none)."""
    out: dict[tuple[str, int], FleetTool] = {}  # an empty map is given as None: a file with no fixed time is no E1 file
    try:
        for a in fleet["agents"]:
            for k, c in enumerate(list(a["calls"]) + [a["end"]]):
                tool = c.get("tool")
                if tool and c.get("sched_ms") is not None:
                    out[(a["agent_id"], k)] = FleetTool(float(c["sched_ms"]), float(c.get("idle_before_ms") or 0.0),
                                                        str(tool.get("op", "")), bool(tool.get(NO_CLASS)))
        horizon = (fleet.get("scaling") or {}).get("horizon_ms")
    except (KeyError, TypeError, AttributeError, ValueError):
        raise E1Error("the fleet file does not have agents with calls, an end and numbers for sched_ms") from None
    return (out or None), None if horizon is None else float(horizon)


def file_sessions(fleet: dict) -> frozenset[str]:
    """The trace sessions of a fleet file, by the agents' session_ref (the agent's id where a file has none)."""
    return frozenset(str(a.get("session_ref") or a["agent_id"]) for a in fleet["agents"])


# The cells of a level and a repeat name one file: it is read once.
_FLEETS: dict[Path, tuple[frozenset[tuple[str, int]], frozenset[str]]] = {}


def make_cell(name: str, meta: dict, cfg: dict, **rows: list[dict]) -> Cell:
    """A cell from the object of its cell file and its rows. It stops on a set-up, a level or a repeat that the entry lacks."""
    t = TAKEN
    try:
        setup, kind, level = str(meta[t["setup"]]), str(meta[t["kind"]]), str(meta[t["level"]])
        repeat, sessions = int(meta[t["repeat"]]), int(meta[t["sessions"]])
    except (KeyError, TypeError, ValueError):
        raise E1Error(f"{name}/{t['cell_file']} needs {t['setup']}, {t['kind']}, {t['level']}, {t['repeat']} and "
                      f"{t['sessions']}") from None
    if setup not in [s["id"] for s in cfg["setups"]] or kind not in KINDS or level not in [lv["name"] for lv in cfg["levels"]]:
        raise E1Error(f"{name}: the set-up {setup}, the kind {kind} or the level {level} is not one of the entry {CONFIG_KEY}")
    exp = meta.get("experiment_id")
    if exp is not None and exp not in EXPERIMENT_IDS.get((kind, str(meta.get(t["tag"], ""))), ()):
        raise E1Error(f"{name}: experiment_id {exp} is not an id of a {kind} cell of E1 "
                      f"({', '.join(EXPERIMENT_IDS.get((kind, str(meta.get(t['tag'], ''))), ('none',)))})")
    if kind not in OUTSIDE_REPEATS and repeat not in cfg["repeats"]:
        raise E1Error(f"{name}: the repeat {repeat} is not one of the entry's repeats {cfg['repeats']}")
    lo, hi = (meta.get(k) for k in t["window"])
    window = (float(lo), float(hi)) if lo is not None and hi is not None else None
    t0 = meta.get(t["t0"])  # in ms on disk
    return Cell(name=name, setup=setup, kind=kind, level=level, repeat=repeat, sessions=sessions, tag=str(meta.get(t["tag"], "")),
                burst=int(meta.get(t["burst"], 0) or 0), window=window, t0_ns=ms_to_ns(t0) if t0 is not None else None,
                instants=tuple(float(x) for x in meta.get(t["instants"], ())), meta=dict(meta), **rows)


def _csv_rows(path: Path) -> list[dict]:
    """The rows of a CSV file. A byte that is not UTF-8, or a field that the csv module refuses, stops with the file's
    folder, its name and the cause. A file that cannot be opened is the command's own stop."""
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except (UnicodeDecodeError, csv.Error) as e:
        raise E1Error(f"{path.parent.name}/{path.name} cannot be read as CSV: {e}") from None


def _table(path: Path, schema: str, columns: tuple[str, ...]) -> list[dict]:
    if not path.is_file():
        return []
    rows = _csv_rows(path)
    where = f"{path.parent.name}/{path.name}"
    for n, r in enumerate(rows, start=2):
        if r.get("schema") != schema:
            raise E1Error(f"{where}, line {n}: the schema is {r.get('schema')!r}, and this analysis reads {schema}")
        lacks = [c for c in columns if r.get(c) is None]
        if lacks:
            raise E1Error(f"{where}, line {n}: no column {', '.join(lacks)}")
    return rows


def _lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except ValueError as e:
        raise E1Error(f"{path.parent.name}/{path.name}: a line is not one JSON object: {e}") from None


def ms_to_ns(ms: object) -> int:
    """A CLOCK_MONOTONIC stamp in ms, as files hold it, in ns. 0 stays 0: no stamp."""
    return int(round(float(ms) * 1_000_000))


def ns_stamps(record: dict, where: str) -> dict:
    """A record with every ``*_mono_ms`` stamp of the disk turned into ``*_mono_ns``, the form of the records in memory."""
    out = {}
    for k, v in record.items():
        if k.endswith("_mono_ms"):
            if v is not None and not isinstance(v, (int, float)):
                raise E1Error(f"{where}: {k} is not a number")
            out[k[: -len("_mono_ms")] + "_mono_ns"] = None if v is None else ms_to_ns(v)
        elif k.endswith("_mono_ns"):
            raise E1Error(f"{where}: the stamp {k} is in ns; files hold stamps in ms under keys that end in _mono_ms")
        else:
            out[k] = v
    return out


def cell_files(folder: Path, meta: dict) -> dict[str, Path | None]:
    """The files of a cell: by the map ``files`` of its cell file, or by the default names when it has no such key.

    A path of the map is relative to the cell's folder. None: the cell has no such file. A named file that is not
    there stops, except parks and freezes: a run in which no park ended a VM writes no file.
    """
    t = TAKEN
    if FILES_KEY not in meta:
        return {"row": folder / t["row_file"], "commands": folder / COMMANDS_FILE, "requests": folder / REQUESTS_FILE,
                "parks": folder / PARKS_FILE, "freezes": folder / t["freezes_file"], "samplers": folder / t["samples_file"],
                "snapshots": folder / t["snapshots_file"]}
    named = meta[FILES_KEY]
    if not isinstance(named, dict) or set(named) - set(FILE_KEYS):
        raise E1Error(f"{folder.name}/{t['cell_file']}: {FILES_KEY} is an object with the keys {', '.join(FILE_KEYS)}")
    out: dict[str, Path | None] = {"snapshots": None}
    for key in FILE_KEYS:
        path = named.get(key)
        if path is None:
            out[key] = None
            continue
        if not isinstance(path, str) or not path or Path(path).is_absolute():
            raise E1Error(f"{folder.name}/{t['cell_file']}: {FILES_KEY}.{key} is a path from the cell's folder, or null")
        out[key] = folder / path
        if not out[key].is_file():
            if key not in MAY_LACK:
                raise E1Error(f"{folder.name}/{t['cell_file']}: {FILES_KEY}.{key} names {path}, which is not there")
            out[key] = None
    return out


def read_cell(folder: Path, cfg: dict) -> Cell:
    t = TAKEN
    try:
        meta = json.loads((folder / t["cell_file"]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise E1Error(f"{folder.name}/{t['cell_file']} cannot be read: {_why(e)}") from None
    if not isinstance(meta, dict) or meta.get("schema") != t["cell_schema"]:
        raise E1Error(f"{folder.name}/{t['cell_file']}: the schema is not {t['cell_schema']}")
    series = packing_series(folder.name, meta)
    if series == C_OLD:  # named in the packing part; its rows are not read
        return Cell(name=folder.name, setup=str(meta.get("setup")), kind=str(meta.get("kind")), level=str(meta.get("level")),
                    repeat=0, sessions=0, meta=dict(meta), series=C_OLD)
    if series:  # a packing cell: read by the same rules, with the packing set-ups and levels, and kept apart from A
        cfg, exp = packing_cfg(cfg), meta.get("experiment_id")
        meta = {k: v for k, v in meta.items() if k != "experiment_id"}  # E61p is no id of A's map; the series holds it
    files = cell_files(folder, meta)
    # The park records: the harness's parks.jsonl, or the coordinator's freeze lines. Both hold every stamp in ms on
    # disk; in memory they are ns again. The records of every mode share one list: a stock snapshot has snapshot_type Full.
    parks = []
    for key, schema in (("parks", PARKS_SCHEMA), ("freezes", FREEZES_SCHEMA)):
        for f in _lines(files[key]) if files[key] else []:
            if f.get("schema") != schema:
                raise E1Error(f"{folder.name}/{files[key].name}: a line's schema is not {schema}")
            parks.append(ns_stamps(f, f"{folder.name}/{files[key].name}"))
    freezes = [f for f in parks if f.get("snapshot_type") != FULL]
    snapshots = [f for f in parks if f.get("snapshot_type") == FULL]
    if files["snapshots"]:
        snapshots += [ns_stamps(f, f"{folder.name}/{t['snapshots_file']}") for f in _lines(files["snapshots"])]
    for s in snapshots:
        if any(not isinstance(s.get(k), (int, float)) for k in SNAPSHOT_KEYS):
            raise E1Error(f"{folder.name}: a snapshot record lacks one of {', '.join(SNAPSHOT_KEYS)}")
    samples: list[dict] = []
    if files["samplers"] and files["samplers"].is_file():
        samples = _csv_rows(files["samplers"])
        if samples and not {SAMPLE_TIME, SWAP_OUT, KV_READ} <= set(samples[0]):
            raise E1Error(f"{folder.name}/{files['samplers'].name}: the samplers file has the columns {SAMPLE_TIME}, "
                          f"{SWAP_OUT} and {KV_READ}")
    stand_ins = sessions = tools = horizon = None
    if meta.get(t["fleet_file"]):
        path = (folder / str(meta[t["fleet_file"]])).resolve()
        if path not in _FLEETS:
            try:
                fleet = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise E1Error(f"{folder.name}: the fleet file {path.name} cannot be read: {_why(e)}") from None
            _FLEETS[path] = (stand_in_tools(fleet), file_sessions(fleet), *fleet_tools(fleet))
        stand_ins, sessions, tools, horizon = _FLEETS[path]
    elif FILES_KEY in meta:
        # A cell of the run script's form (it has the files map) offers the fleet file's commands. With no file, the
        # rows would stand in for them and change the offered set: the build stops.
        raise E1Error(f"{folder.name}: the cell file names no fleet file ({t['fleet_file']}); a cell with a {FILES_KEY} map "
                      "is read with its fleet file only")
    row = None
    if files["row"] and files["row"].is_file():
        rows = _csv_rows(files["row"])
        if len(rows) != 1:
            raise E1Error(f"{folder.name}/{files['row'].name}: a cell has one result row, the file has {len(rows)}")
        row = rows[0]
        if row.get(RUN_START) not in (None, ""):  # the run's start on the records' clock: the row's value wins
            meta = {**meta, t["t0"]: _num(row, RUN_START, f"{folder.name}/{files['row'].name}")}
    commands = _table(files["commands"], COMMANDS_SCHEMA, COMMAND_COLUMNS) if files["commands"] else []
    requests = _table(files["requests"], REQUESTS_SCHEMA, REQUEST_COLUMNS) if files["requests"] else []
    if series:
        c = make_cell(folder.name, meta, cfg, stand_ins=stand_ins, sessions_of_file=sessions, row=row, commands=commands,
                      requests=requests, freezes=freezes, snapshots=snapshots, samples=samples, fleet_tools=tools, horizon_ms=horizon)
        c.series, c.meta["experiment_id"] = series, exp
        return c
    return make_cell(folder.name, meta, cfg, stand_ins=stand_ins, sessions_of_file=sessions, row=row, commands=commands,
                     requests=requests, freezes=freezes, snapshots=snapshots, samples=samples, fleet_tools=tools, horizon_ms=horizon)


def read_runs(root: Path | str, cfg: dict) -> list[Cell]:
    """Every folder under ``root`` that holds a cell file, in the order of the names."""
    root = Path(root)
    if not root.is_dir():
        raise E1Error(f"the folder of cells {root.name} does not exist")
    found = sorted(root.rglob(TAKEN["cell_file"]))
    if not found:
        raise E1Error(f"the folder of cells {root.name} holds no {TAKEN['cell_file']}")
    return [read_cell(p.parent, cfg) for p in found]


# --- the first command after idle -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class First:
    """The first command of one step after idle. ``ms`` is the counted value."""
    agent: str
    op: str
    server: str
    ms: float
    bad: bool  # failed or timed out
    idle_ms: float
    run_ms: float | None  # the command's own run time, of a command that ended ok
    sched_s: float
    stand_in: bool = False  # the fleet file marks the tool: it has no class and runs the read operation
    missing: bool = False  # offered by the fleet file, and no row: never offered by the harness
    late: bool = False  # offered more than LATE_MS after its fixed time: its wake inherits the session's lateness


def _num(row: dict, column: str, where: str) -> float:
    try:
        x = float(row[column])
    except (KeyError, TypeError, ValueError):
        raise E1Error(f"{where}: no number in {column}") from None
    if not math.isfinite(x):
        raise E1Error(f"{where}: {column} is not a finite number")
    return x


def _first_rows(cell: Cell) -> dict[tuple[str, int], tuple[int, dict]]:
    """The first command of each step with a fixed time, by agent and call, with its line. A second one stops."""
    out: dict[tuple[str, int], tuple[int, dict]] = {}
    for n, r in enumerate(cell.commands, start=2):
        if r["step"] != "0" or r["sched_s"] == "":
            continue
        where = f"{cell.name}/{COMMANDS_FILE}, line {n}"
        key = (r["agent_id"], int(_num(r, "turn", where)))
        if key in out:
            raise E1Error(f"{where}: a second first command of one step (agent {key[0]}, turn {key[1]})")
        out[key] = (n, r)
    return out


def _servers(cell: Cell) -> dict[str, str]:
    """The server of each agent, from any command or request row that names one."""
    out: dict[str, str] = {}
    for r in list(cell.commands) + list(cell.requests):
        if r.get("server"):
            out.setdefault(r["agent_id"], r["server"])
    return out


def fleet_zero_s(cell: Cell, rows: dict[tuple[str, int], tuple[int, dict]]) -> float:
    """The fleet clock's zero on the run clock, in s: the row's t0_mono_ms less its run_start_mono_ms, or else what
    the joined rows give (sched_s less the fleet's sched_ms). The joined rows must agree to 1 ms, with each other and
    with the row's zero."""
    got = sorted(float(r["sched_s"]) - cell.fleet_tools[k].sched_ms / 1000.0 for k, (_, r) in rows.items() if k in cell.fleet_tools)
    if cell.row is not None and cell.row.get(FLEET_ZERO) not in (None, "") and cell.row.get(RUN_START) not in (None, ""):
        where = f"{cell.name}/{TAKEN['row_file']}"
        zero = (_num(cell.row, FLEET_ZERO, where) - _num(cell.row, RUN_START, where)) / 1000.0
        if got and max(abs(got[0] - zero), abs(got[-1] - zero)) > 0.001:
            raise E1Error(f"{where}: the row puts the fleet file's zero at {zero:.3f} s, and the command rows put it at "
                          f"{got[0]:.3f} s" + (f" to {got[-1]:.3f} s" if got[-1] != got[0] else ""))
        return zero
    if not got:
        raise E1Error(f"{cell.name}: the fleet file's fixed times cannot be put on the run clock: the row has no {FLEET_ZERO} "
                      "and no command row joins the fleet file")
    if got[-1] - got[0] > 0.001:
        raise E1Error(f"{cell.name}: the command rows put the fleet file's zero at {got[0]:.3f} s and at {got[-1]:.3f} s")
    return got[0]


def firsts(cell: Cell, cfg: dict) -> list[First]:
    """Every offered first command after idle of a cell, sleeps too.

    With a fleet file the offered set is the file's: every first command after idle whose fixed time lies from the
    window's start to ``command_timeout_ms`` before the horizon (the earlier of the window's end and the file's
    horizon). One with no row, or with a row that has no end, failed at the limit; ``missing`` marks one with no row.
    A tool that only sleeps is a sleep also when its wake failed. With no fleet file the rows are the set, with the
    same end. An ok row that ends before its fixed time stops.
    """
    limit, out = float(cfg["command_timeout_ms"]), []
    lo, hi = cell.window if cell.window else (-math.inf, math.inf)
    rows = _first_rows(cell)
    if cell.fleet_tools is not None:
        zero = fleet_zero_s(cell, rows)
        if cell.meta.get(CELL_ZERO) is not None:  # the run script's own zero, by the same rule: the two agree to 1 ms
            given = _num(cell.meta, CELL_ZERO, f"{cell.name}/{TAKEN['cell_file']}")
            if abs(given - zero) > 0.001:
                raise E1Error(f"{cell.name}: the cell file's {CELL_ZERO} is {given:.3f} s, and the rows put the fleet file's zero "
                              f"at {zero:.3f} s")
        if cell.horizon_ms is not None:
            hi = min(hi, zero + cell.horizon_ms / 1000.0)
        hi -= limit / 1000.0
        servers = _servers(cell)
        guess = REAL if level_of(cfg, cell.level).get("all_real") else STANDIN
        for key, tool in sorted(cell.fleet_tools.items(), key=lambda kv: (kv[1].sched_ms, kv[0])):
            sched = zero + tool.sched_ms / 1000.0
            if tool.idle_ms < cfg["after_idle_ms"] or not lo <= sched < hi:
                continue
            n, r = rows.get(key, (0, None))
            op = SLEEP if tool.op == "sleep" else (r["op"] if r is not None and r["op"] != "WAKE" else tool.op.upper())
            server = (r["server"] if r is not None and r["server"] else servers.get(key[0], guess))
            if r is None:
                out.append(First(key[0], op, server, limit, True, tool.idle_ms, None, sched, tool.no_class, missing=True))
                continue
            out.append(_judge(cell, r, n, sched, tool.idle_ms, op, server, tool.no_class, limit))
        return out
    if cell.window:
        hi -= limit / 1000.0
    for key, (n, r) in rows.items():
        where = f"{cell.name}/{COMMANDS_FILE}, line {n}"
        if r["idle_before_ms"] == "":
            continue
        idle, sched = _num(r, "idle_before_ms", where), _num(r, "sched_s", where)
        if idle < cfg["after_idle_ms"] or not lo <= sched < hi:
            continue
        marked = cell.stand_ins is not None and key in cell.stand_ins
        out.append(_judge(cell, r, n, sched, idle, r["op"], r["server"] or STANDIN, marked, limit))
    return out


def _judge(cell: Cell, r: dict, n: int, sched: float, idle: float, op: str, server: str, marked: bool, limit: float) -> First:
    """One offered command with its row: a row with ok 0, or with no end, is a failure at the limit, never a time."""
    where = f"{cell.name}/{COMMANDS_FILE}, line {n}"
    ok = r["ok"] == "1" and r["end_s"] != ""
    ms = round((_num(r, "end_s", where) - sched) * 1000.0, 1) if ok else limit
    if ok and ms < 0:
        raise E1Error(f"{where}: a command with ok 1 ends {-ms:g} ms before its fixed time")
    bad = not ok or ms > limit  # ended ok but later than the limit after its fixed time: failed at the limit too
    run = _num(r, "cmd_ms", where) if ok and r["cmd_ms"] != "" else None
    late = r.get("submit_late_ms") not in (None, "") and _num(r, "submit_late_ms", where) > LATE_MS
    return First(r["agent_id"], op, server, limit if bad else ms, bad, idle, run, sched, marked, late=late)


@dataclass(frozen=True)
class Headline:
    """The headline of one cell: its offered first commands after idle, how many failed or timed out, their share
    (0 to 1; None with no offered command), and the p95 of the counted values (nearest rank; None with none)."""
    offered: int
    failed: int
    failed_share: float | None
    p95_ms: float | None


def cell_headline(cell: Cell, cfg: dict) -> Headline:
    """The one function that gives a cell's offered count, failed share and p95, from its rows and its fleet file.

    Its name and arguments stay as they are: the run script's screen calls it on the same rows. The rule is the
    headline's: the offered set of ``firsts`` (the fleet file's, when the cell names one), sleeps left out, the
    sessions of the cell's headline group (the real ones at an all-real level, the stand-in ones at the others), a
    failed or timed-out command counted at ``command_timeout_ms``. No print rule: the caller applies its own floor.

    The percentile is the p95 at every level. At an all-real level the panel prints by ``real_sessions_rule`` (its
    own quantile); that rule stays the panel's and is not this function's, so the two values can differ there.
    """
    items = [f for f in firsts(cell, cfg) if f.op != SLEEP and f.server == _group(cell, cfg)]
    failed = sum(1 for f in items if f.bad)
    return Headline(len(items), failed, failed / len(items) if items else None,
                    quantile([f.ms for f in items], 0.95) if items else None)


def lost_sessions(cell: Cell) -> dict[str, int] | None:
    """The sessions that a cell lost, by cause, from the counters of its result row. None: the cell has no result row.

    The counters, not the command rows: a session lost in the warm-up has no WAKE row, and a lost session
    with no later tool step in the file has no command row at all.
    """
    if cell.row is None:
        return None
    where = f"{cell.name}/{TAKEN['row_file']}"
    text = str(cell.row.get("lost_by_cause") or "")
    try:
        got = dict((k, int(v)) for k, v in (part.split("=", 1) for part in text.split()))
    except ValueError:
        raise E1Error(f"{where}: lost_by_cause {text!r} is not a list of cause=count") from None
    if set(got) - {VERIFY_FAILED} != set(CAUSES):
        raise E1Error(f"{where}: lost_by_cause names {sorted(got)}, and the harness's causes are {list(CAUSES)}")
    total = int(_num(cell.row, "lost_sessions", where))
    if sum(got.values()) != total:
        raise E1Error(f"{where}: lost_by_cause adds up to {sum(got.values())}, and lost_sessions is {cell.row['lost_sessions']}")
    if total > cell.sessions:
        raise E1Error(f"{where}: lost_sessions is {total}, and the cell has {cell.sessions} sessions")
    out = {c: got[c] for c in CAUSES}
    if VERIFY_FAILED not in got:
        # A harness with no cause word of its own counts a failed VERIFY as command_failed: those sessions go apart.
        out["command_failed"] = max(0, out["command_failed"] - len(_verify_agents(cell)))
    return out


def _verify_agents(cell: Cell) -> set[str]:
    return {r["agent_id"] for r in cell.commands if r["op"] == "VERIFY" and r["ok"] != "1"}


def verify_failures(cell: Cell) -> int:
    """The VERIFY checks of a cell that answered not ok: the larger of the row's verify_failed and the VERIFY rows
    with ok 0, so that a failure counts from either source. A loss of sandbox state, printed apart: never a failed
    command of the headline and never a lost session."""
    counter, rows = verify_sources(cell)
    return rows if counter is None else max(counter, rows)


def verify_sources(cell: Cell) -> tuple[int | None, int]:
    """The two sources of a cell's failed VERIFY checks: the row's verify_failed (None: the row gives none), and the
    VERIFY rows with ok 0."""
    rows = sum(1 for r in cell.commands if r["op"] == "VERIFY" and r["ok"] != "1")
    if cell.row is not None and cell.row.get(VERIFY_FAILED) not in (None, ""):
        return int(_num(cell.row, VERIFY_FAILED, f"{cell.name}/{TAKEN['row_file']}")), rows
    return None, rows


def failed_rows(cell: Cell) -> int:
    """The command rows with ok 0, every op: to set beside the row's failed_commands."""
    return sum(1 for r in cell.commands if r["ok"] != "1")


def row_counters(cell: Cell) -> dict[str, int] | None:
    """The failure counters of a cell's result row: every failed command, wake and command timeouts."""
    if cell.row is None:
        return None
    where = f"{cell.name}/{TAKEN['row_file']}"
    return {c: int(_num(cell.row, c, where)) for c in ROW_COUNTERS}


# --- a point of a panel ---------------------------------------------------------------------------------------------

PERCENTILE_RULE = "nearest rank"  # the entry's percentile_rule says the same; the main build keeps its own rule


def quantile(values: list[float], q: float) -> float:
    """The nearest rank: the smallest value with at least the share q of the values at or below it.

    So a printed percentile is a value that a command or a request had. The share is taken as a decimal, so that
    0.95 of 300 is the rank 285 and not 286 by a binary rounding.
    """
    if not values:
        raise ValueError("a percentile of no values")
    xs = sorted(values)
    rank = math.ceil(Fraction(str(q)) * len(xs))
    return xs[max(rank, 1) - 1]


@dataclass
class Point:
    """One set-up at one level: the counted values of every offered command, by repeat."""
    rule: dict  # quantile, pooled, each_repeat
    planned: list[int]  # the repeats of the entry
    hollow_pct: float
    ends_pct: float
    by_repeat: dict[int, list[float]] = field(default_factory=dict)
    bad_by_repeat: dict[int, int] = field(default_factory=dict)
    past: bool = False  # the line ended at an earlier level

    def add(self, repeat: int, items: list[First]) -> None:
        self.by_repeat.setdefault(repeat, []).extend(f.ms for f in items)
        self.bad_by_repeat[repeat] = self.bad_by_repeat.get(repeat, 0) + sum(1 for f in items if f.bad)

    @property
    def offered(self) -> int:
        return sum(len(v) for v in self.by_repeat.values())

    @property
    def bad(self) -> int:
        return sum(self.bad_by_repeat.values())

    @property
    def least_in_a_repeat(self) -> int:
        return min(len(self.by_repeat.get(r, ())) for r in self.planned)

    @property
    def bad_share(self) -> Fraction:
        """Failed and timed-out commands over offered commands, in percent."""
        return Fraction(100 * self.bad, self.offered) if self.offered else Fraction(0)

    @property
    def prints(self) -> bool:
        return self.offered >= self.rule["pooled"] and self.least_in_a_repeat >= self.rule["each_repeat"]

    @property
    def why_not(self) -> str:
        if not self.offered:
            return "no rows"
        if self.prints:
            return ""
        lacks = [r for r in self.planned if not self.by_repeat.get(r)]
        return (f"repeat {', '.join(map(str, lacks))} missing" if lacks else
                f"too few: {self.offered} pooled (rule {self.rule['pooled']}), {self.least_in_a_repeat} in the smallest "
                f"repeat (rule {self.rule['each_repeat']})")

    @property
    def value(self) -> float | None:
        """The pooled quantile, if the rule lets it print."""
        return quantile([x for v in self.by_repeat.values() for x in v], self.rule["quantile"]) if self.prints else None

    def repeat_value(self, repeat: int) -> float | None:
        return quantile(self.by_repeat[repeat], self.rule["quantile"]) if self.prints else None

    @property
    def ends(self) -> bool:
        """The line ends here: the share of failed and timed-out commands reached the limit."""
        # Only a level that prints can end a line: one with too few commands is drawn as "few" and named.
        return self.prints and self.bad_share >= Fraction(str(self.ends_pct))

    @property
    def mark(self) -> str:
        if not self.offered:
            return "none"
        if self.past:
            return "past"
        if not self.prints:
            return "few"
        if self.ends:
            return "cross"
        return "hollow" if self.bad_share > Fraction(str(self.hollow_pct)) else "solid"


def end_lines(points: list[Point], also: list[Point] | None = None) -> None:
    """The points of one line in the order of the levels: no point after the first end is drawn, nor the point of
    ``also`` at the same level (the mark of the real sessions)."""
    ended = False
    for i, p in enumerate(points):
        p.past = ended
        if also is not None:
            also[i].past = ended
        ended = ended or p.ends


def ttft_values(cell: Cell, cfg: dict) -> tuple[list[float], int]:
    """The counted first-token times of the requests to the real server in the window, and how many had no token."""
    limit, values, none = float(cfg["ttft_timeout_ms"]), [], 0
    lo, hi = cell.window if cell.window else (-math.inf, math.inf)
    for n, r in enumerate(cell.requests, start=2):
        if r["server"] != REAL or not lo <= _num(r, "submit_s", f"{cell.name}/{REQUESTS_FILE}, line {n}") < hi:
            continue
        late = r["ttft_ms"] == "" or _num(r, "ttft_ms", f"{cell.name}/{REQUESTS_FILE}, line {n}") > limit
        none += late
        values.append(limit if late else float(r["ttft_ms"]))
    return values, none


def p95_or_none(values: list[float], cfg: dict) -> float | None:
    """The p95 of values that have no print rule of their own: with at least ``least_for_a_p95`` values."""
    return quantile(values, 0.95) if len(values) >= cfg["least_for_a_p95"] else None


# --- writes, KV reads and their overlap -----------------------------------------------------------------------------

def _merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(x for x in spans if x[1] > x[0]):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _common(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """The length that two merged lists of spans share."""
    total, j = 0, 0
    for s, e in a:
        while j < len(b) and b[j][1] <= s:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            total += min(e, b[k][1]) - max(s, b[k][0])
            k += 1
    return total


def _meets(spans: list[tuple[int, int]], s: int, e: int) -> bool:
    """A merged list of spans has a part in [s, e]."""
    i = bisect.bisect_right(spans, (e, math.inf)) - 1
    return i >= 0 and spans[i][1] >= s


def _sample_ns(cell: Cell, n: int, r: dict) -> int:
    """The stamp of a sampler row on the run clock, in ns."""
    return ms_to_ns(_num(r, SAMPLE_TIME, f"{cell.name}: the samplers file, line {n}"))


def _sample_spans(cell: Cell, column: str) -> list[tuple[int, int]]:
    """The sampler intervals in which a running sum grew. A row with no finite stamp or no finite sum stops."""
    rows = [(_sample_ns(cell, n, r), _num(r, column, f"{cell.name}: the samplers file, line {n}"))
            for n, r in enumerate(cell.samples, start=2) if r.get(column) not in (None, "")]
    rows.sort()
    return _merged([(rows[i - 1][0], rows[i][0]) for i in range(1, len(rows)) if rows[i][1] > rows[i - 1][1]])


def write_spans(cell: Cell) -> tuple[list[tuple[int, int]], int, int]:
    """The spans in which a freeze, a snapshot or a swap-out wrote the drive; the writes; the freezes with no commit."""
    spans, lost = committed_spans(cell)
    return _merged(spans + _sample_spans(cell, SWAP_OUT)), len(spans), lost


def committed_spans(cell: Cell) -> tuple[list[tuple[int, int]], int]:
    """The span of each committed write of a cell's records (a freeze or a snapshot), and the freezes with no commit."""
    spans, lost = [], 0
    for f in cell.freezes:
        if not f.get("durable_mono_ns"):
            lost += 1
            continue
        start = f.get("helper_start_mono_ns") or f.get("kill_mono_ns")
        if not start:
            raise E1Error(f"{cell.name}: a freeze record has a durable stamp and no helper_start_mono_ns or kill_mono_ns")
        spans.append((int(start), int(f["durable_mono_ns"] + 1e6 * (f.get("apply_ms") or 0.0))))
    begin, end, _ = SNAPSHOT_KEYS
    spans += [(int(s[begin]), int(s[end])) for s in cell.snapshots]
    return spans, lost


@dataclass
class Overlap:
    why: str = ""  # why the cell gives no overlap
    kv_read_ns: int = 0
    both_ns: int = 0
    hit: list[float] = field(default_factory=list)  # counted first-token times of the requests that overlapped a write
    clear: list[float] = field(default_factory=list)
    writes: int = 0
    uncommitted: int = 0

    @property
    def kv_read_s(self) -> float:
        return self.kv_read_ns / 1e9

    @property
    def share_pct(self) -> float | None:
        return 100.0 * self.both_ns / self.kv_read_ns if self.kv_read_ns else None

    @property
    def request_share_pct(self) -> float | None:
        n = len(self.hit) + len(self.clear)
        return 100.0 * len(self.hit) / n if n else None


def overlap(cell: Cell, cfg: dict) -> Overlap:
    """The overlap of writes with KV reads and with the first ``overlap_window_ms`` of each real request."""
    if cell.t0_ns is None:
        return Overlap(why=f"the cell file has no {TAKEN['t0']}")
    if not cell.samples:
        return Overlap(why="the cell has no samplers file")
    lo, hi = cell.window if cell.window else (-math.inf, math.inf)
    first, last = (cell.t0_ns + int(lo * 1e9), cell.t0_ns + int(hi * 1e9)) if cell.window else (-(1 << 62), 1 << 62)
    spans, writes, lost = write_spans(cell)
    reads = _merged([(max(s, first), min(e, last)) for s, e in _sample_spans(cell, KV_READ)])
    out = Overlap(kv_read_ns=sum(e - s for s, e in reads), both_ns=_common(reads, spans), writes=writes, uncommitted=lost)
    limit, ahead = float(cfg["ttft_timeout_ms"]), int(cfg["overlap_window_ms"] * 1e6)
    for n, r in enumerate(cell.requests, start=2):
        submit = _num(r, "submit_s", f"{cell.name}/{REQUESTS_FILE}, line {n}")
        if r["server"] != REAL or not lo <= submit < hi:
            continue
        ttft = None if r["ttft_ms"] == "" else _num(r, "ttft_ms", f"{cell.name}/{REQUESTS_FILE}, line {n}")
        late = ttft is None or ttft > limit
        at = cell.t0_ns + int(submit * 1e9)
        (out.hit if _meets(spans, at, at + ahead) else out.clear).append(limit if late else ttft)
    return out


def pooled(parts: list[Overlap]) -> Overlap:
    good = [p for p in parts if not p.why]
    if not good:
        return Overlap(why=parts[0].why if parts else "no rows")
    return Overlap(kv_read_ns=sum(p.kv_read_ns for p in good), both_ns=sum(p.both_ns for p in good),
                   hit=[x for p in good for x in p.hit], clear=[x for p in good for x in p.clear],
                   writes=sum(p.writes for p in good), uncommitted=sum(p.uncommitted for p in good))


def wait_share(cell: Cell, cfg: dict) -> float | None:
    """The share of the window in which at least one request to the real server waited for its first token."""
    limit, spans = float(cfg["ttft_timeout_ms"]), []
    for n, r in enumerate(cell.requests, start=2):
        if r["server"] != REAL or r["submit_s"] == "":
            continue
        where = f"{cell.name}/{REQUESTS_FILE}, line {n}"
        wait = limit if r["ttft_ms"] == "" else min(limit, _num(r, "ttft_ms", where))
        submit = _num(r, "submit_s", where)
        spans.append((int(submit * 1e6), int(submit * 1e6 + wait * 1e3)))
    if not spans:
        return None
    lo, hi = (int(x * 1e6) for x in cell.window) if cell.window else (min(s for s, _ in spans), max(e for _, e in spans))
    spans = _merged([(max(s, lo), min(e, hi)) for s, e in spans])
    return sum(e - s for s, e in spans) / (hi - lo) if hi > lo else None


@dataclass
class Budget:
    """The rule that turns the wait budget of a merge on, from the precondition cell."""
    cell: str
    merges: int
    by_extents: int  # merges whose record has no chunk count: their extents stand in, a lower bound
    share: float
    p95_s: float | None  # None: fewer merges than the floor
    on: bool
    left_out: int = 0  # merges whose record has neither a chunk count nor extents


def wait_budget(cell: Cell, cfg: dict) -> Budget | None:
    share = wait_share(cell, cfg)
    done = [f for f in cell.freezes if f.get("durable_mono_ns")]
    # A merge counts with its chunks, or with its extents as a lower bound. A record with neither is left out and counted.
    merges = [f for f in done if f.get(CHUNKS) is not None or f.get(EXTENTS) is not None]
    if share is None or not merges:
        return None
    w = cfg["wait_budget"]
    waits = [(f[CHUNKS] if f.get(CHUNKS) is not None else f[EXTENTS]) * w["chunk_wait_ms"] / 1000.0 * share for f in merges]
    p95 = quantile(waits, 0.95) if len(merges) >= w["min_merges"] else None  # no p95 from fewer merges than the floor
    return Budget(cell.name, len(merges), sum(1 for f in merges if f.get(CHUNKS) is None), share, p95,
                  p95 is not None and p95 > w["limit_s"], len(done) - len(merges))


def cell_extras(cell: Cell) -> dict[str, float]:
    """What a cell's rows hold beside the times: bytes of its freezes or snapshots, zswap, KSM, the gate, the freezes."""
    out: dict[str, float] = {}
    done = [f for f in cell.freezes if f.get("durable_mono_ns")]
    if cell.freezes:
        out["freezes"], out["freezes_not_committed"] = len(done), len(cell.freezes) - len(done)
        out["freezes_tried_again"] = sum(1 for f in cell.freezes if (f.get("helper_runs") or 0) > 1)
        out["freeze_bytes"] = sum((f.get("merged_mb") or 0.0) for f in done) * 1048576
        for name, column in (("slot_wait_ms", "slot_wait_ms"), ("kill_to_commit_ms", "loss_window_ms")):
            xs = [f[column] for f in cell.freezes if f.get(column) is not None]
            if xs:
                out[f"{name}_p50"], out[f"{name}_p95"] = quantile(xs, 0.5), quantile(xs, 0.95)
        out["merge_yields"] = sum((f.get("io_gate_yields") or 0) for f in cell.freezes)
    if cell.snapshots:
        out["snapshots"], out["snapshot_bytes"] = len(cell.snapshots), sum(s[SNAPSHOT_KEYS[2]] for s in cell.snapshots)
    # The run script's row of the cell (its values in the cell file): the zswap ratio, KSM and the drive's writes.
    zswap, (sharing, shared) = TAKEN["zswap"], TAKEN["ksm"]
    if cell.meta.get(zswap) not in (None, ""):
        out["zswap_ratio"] = float(cell.meta[zswap])
    if cell.meta.get(sharing) not in (None, "") and float(cell.meta.get(shared) or 0) > 0:
        out["ksm_sharing"] = float(cell.meta[sharing]) / float(cell.meta[shared])
    if cell.meta.get(TAKEN["drive_written"]) not in (None, ""):
        out["drive_written_mb"] = float(cell.meta[TAKEN["drive_written"]])
    for key in TAKEN["gate"]:
        if cell.meta.get(key) is not None:
            out[key] = float(cell.meta[key])
    return out


# --- the whole analysis ---------------------------------------------------------------------------------------------

@dataclass
class Burst:
    values: list[float] = field(default_factory=list)
    bad: int = 0
    all_commands: bool = False  # the cell file gave no instants, so every offered command of the cell counts


@dataclass
class Decision:
    outcome: str
    acts: str = ""
    lines: list[str] = field(default_factory=list)
    numbers: dict[str, float | str] = field(default_factory=dict)


@dataclass
class Result:
    cfg: dict
    cells: list[Cell]
    main: dict[tuple[str, str], dict[int, Cell]]
    points: dict[tuple[str, str], Point]
    real_points: dict[tuple[str, str], Point]
    ttft: dict[tuple[str, str], dict[int, list[float]]]
    no_token: dict[tuple[str, str], int]
    sleeps: dict[tuple[str, str], int]
    lost: dict[tuple[str, str], dict[str, int]]
    run_ms: dict[tuple[str, str], dict[str, list[float]]]
    idle: dict[tuple[str, str], list[list[float]]]
    bursts: dict[tuple[str, int], Burst]
    overlaps: dict[str, Overlap]
    extras: dict[str, dict[str, float]]
    budget: Budget | None
    decision: Decision
    # The check on stand-in operations: the point without them (None: a cell names no fleet file), and their count.
    plain: dict[tuple[str, str], Point | None] = field(default_factory=dict)
    stand_ins: dict[tuple[str, str], int] = field(default_factory=dict)
    screen: "Screen | None" = None
    no_row: dict[tuple[str, str], list[str]] = field(default_factory=dict)  # the cells of a point with no result row
    second: dict[tuple[str, str], Point | None] = field(default_factory=dict)  # the window's second half; None: no window
    never_offered: dict[tuple[str, str], int] = field(default_factory=dict)  # offered by the fleet file, with no row
    late: dict[tuple[str, str], int] = field(default_factory=dict)  # the point's commands offered over LATE_MS late
    late_by_cell: dict[str, int] = field(default_factory=dict)
    late_real: dict[tuple[str, str], int] = field(default_factory=dict)  # the same of the real sessions' point
    verify: dict[tuple[str, str], int] = field(default_factory=dict)  # VERIFY checks that answered not ok
    verify_cells: list[str] = field(default_factory=list)
    verify_differs: list[str] = field(default_factory=list)  # cells whose two sources of failed VERIFY checks disagree
    checks: "list[Check]" = field(default_factory=list)  # the 16-VM check's file of each launch; empty: none read
    answers: dict[str, str] = field(default_factory=dict)  # answers_from of the E1 rows, by run tag
    rows: "RowsRead" = field(default_factory=lambda: RowsRead())  # what the E1 rows files give beside the answers
    packing: list[Cell] = field(default_factory=list)  # the cells of B2 and C (and C's historical ones), read apart
    packing_void: list["VoidCell"] = field(default_factory=list)
    packing_checks: "list[Check]" = field(default_factory=list)  # C's 16-VM check files, under E61p
    mismatch: list[str] = field(default_factory=list)  # the row's failed_commands against the command rows
    unplanned: list[str] = field(default_factory=list)  # cells that the entry does not plan: not read

    def real_sessions(self) -> int | None:
        """The sessions that use the local server, the same in every main cell (agents with a row of the real server).
        None: no main cell names one, or the cells differ."""
        counts = {len({a for a, s in _servers(c).items() if s == REAL}) for c in self.cells if c.kind == "main"}
        counts.discard(0)
        return counts.pop() if len(counts) == 1 else None
    counters: dict[tuple[str, str], dict[str, int]] = field(default_factory=dict)  # the result rows' counters, summed

    def level_sessions(self, level: str) -> tuple[list[int], int] | None:
        """The trace sessions of a level's fleet files: the count in each repeat's file, and the separate ones in all.

        Every set-up of a level and repeat runs one file; a cell that names no fleet file is left out."""
        by_repeat: dict[int, frozenset[str]] = {}
        for c in self.cells:
            if c.kind == "main" and c.level == level and c.sessions_of_file is not None:
                if by_repeat.setdefault(c.repeat, c.sessions_of_file) != c.sessions_of_file:
                    raise E1Error(f"{c.name}: the cells of the level {level}, repeat {c.repeat}, name fleet files of other sessions")
        if not by_repeat:
            return None
        return [len(by_repeat[r]) for r in sorted(by_repeat)], len(frozenset().union(*by_repeat.values()))

    def session_counts(self, key: tuple[str, str]) -> dict[int, int]:
        """The offered sessions of each repeat of a point. Each launch sets its levels from its own 16-VM check, so
        the repeats' counts at one level can differ."""
        return {r: c.sessions for r, c in sorted(self.main.get(key, {}).items())}

    def sessions(self, key: tuple[str, str]) -> int | None:
        """The point's place on the x axis: the median of the repeats' counts by the nearest rank, so a count that
        was measured (the middle one of three, the lower one of two). None: the point has no cell."""
        counts = sorted(self.session_counts(key).values())
        return int(quantile([float(n) for n in counts], 0.5)) if counts else None


def _group(cell: Cell, cfg: dict) -> str:
    """The sessions whose commands are the headline of a cell's level."""
    return REAL if level_of(cfg, cell.level).get("all_real") else STANDIN


def _new_point(cfg: dict, rule: str) -> Point:
    return Point(cfg[rule], list(cfg["repeats"]), cfg["hollow_above_pct"], cfg["line_ends_at_pct"])


def _bin(cfg: dict, idle_ms: float) -> int:
    return bisect.bisect_right(cfg["idle_bins_ms"], idle_ms) - 1


def analyse(cells: list[Cell], cfg: dict, checks: "list[Check] | None" = None, answers: dict[str, str] | None = None,
            rows: "RowsRead | None" = None, packing_checks: "list[Check] | None" = None) -> Result:
    # A cell whose row ended on a full drive is void (the rule's version 6): it leaves before anything reads it.
    full, cells = disk_full_cells(cells), [c for c in cells if not is_disk_full(c)]
    # The packing cells are kept apart first: everything below is A's, as before.
    packing, cells = [c for c in cells if c.series], [c for c in cells if not c.series]
    main: dict[tuple[str, str], dict[int, Cell]] = {}
    burst_cells: dict[tuple[str, int], dict[int, Cell]] = {}
    unplanned: list[str] = []
    for c in cells:
        if c.kind in OUTSIDE_REPEATS:
            continue
        s = setup_of(cfg, c.setup)
        if (c.kind == "main" and c.level not in s["levels"]) or (c.kind == "burst" and (
                c.level != cfg["bursts"]["level"] or c.burst not in s.get("bursts", []))):
            unplanned.append(f"{c.name} (set-up {c.setup}, {c.kind}, level {c.level}" + (f", {c.burst} at once)" if c.kind == "burst" else ")"))
            continue
        where = main.setdefault((c.setup, c.level), {}) if c.kind == "main" else burst_cells.setdefault((c.setup, c.burst), {})
        if c.repeat in where:
            raise E1Error(f"{c.name} and {where[c.repeat].name} are both set-up {c.setup}, {c.kind}, repeat {c.repeat}")
        where[c.repeat] = c
    res = Result(cfg, cells, main, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, None, Decision(UNDECIDED))
    res.unplanned, res.checks = unplanned, list(checks or [])
    res.packing, res.packing_checks = packing, list(packing_checks or [])
    res.rows = rows or RowsRead(answers=dict(answers or {}))
    if full:  # beside the run script's void cells, in a list of this result alone
        res.rows = copy.copy(res.rows)
        res.rows.void = [*res.rows.void, *(v for v in full if not v.series)]
        res.rows.packing_void = [*res.rows.packing_void, *(v for v in full if v.series)]
        res.rows.disk_full = {v.tag for v in full}
    res.packing_void = list(res.rows.packing_void)
    res.answers = dict(answers or {}) if answers is not None else dict(res.rows.answers)
    for s in cfg["setups"]:
        for level in s["levels"]:
            key = (s["id"], level)
            point, real = _new_point(cfg, "print_rule"), _new_point(cfg, "real_sessions_rule")
            all_real = bool(level_of(cfg, level).get("all_real"))
            if all_real:
                point = _new_point(cfg, "real_sessions_rule")
            plain, marked = _new_point(cfg, "real_sessions_rule" if all_real else "print_rule"), True
            second, halved = _new_point(cfg, "real_sessions_rule" if all_real else "print_rule"), True
            res.ttft[key], res.no_token[key], res.sleeps[key], res.lost[key] = {}, 0, 0, {}
            res.run_ms[key], res.idle[key] = {}, [[] for _ in cfg["idle_bins_ms"]]
            for repeat, cell in sorted(main.get(key, {}).items()):
                items = firsts(cell, cfg)
                head = [f for f in items if f.op != SLEEP and f.server == _group(cell, cfg)]
                point.add(repeat, head)
                plain.add(repeat, [f for f in head if not f.stand_in])
                if cell.window:  # the window's second half: measured commands bunch at its start
                    second.add(repeat, [f for f in head if f.sched_s >= (cell.window[0] + cell.window[1]) / 2])
                halved = halved and cell.window is not None
                marked = marked and cell.stand_ins is not None
                res.stand_ins[key] = res.stand_ins.get(key, 0) + sum(1 for f in head if f.stand_in)
                if not all_real:
                    others = [f for f in items if f.op != SLEEP and f.server == REAL]
                    real.add(repeat, others)
                    res.late_real[key] = res.late_real.get(key, 0) + sum(1 for f in others if f.late)
                res.sleeps[key] += sum(1 for f in items if f.op == SLEEP)
                res.never_offered[key] = res.never_offered.get(key, 0) + sum(1 for f in head if f.missing)
                res.late_by_cell[cell.name] = sum(1 for f in head if f.late)  # over the point's own commands
                res.late[key] = res.late.get(key, 0) + res.late_by_cell[cell.name]
                vf = verify_failures(cell)
                res.verify[key] = res.verify.get(key, 0) + vf
                if vf:
                    res.verify_cells.append(cell.name)
                if cell.row is not None and cell.row.get("failed_commands") not in (None, ""):
                    got = int(_num(cell.row, "failed_commands", f"{cell.name}/{TAKEN['row_file']}"))
                    if got != failed_rows(cell):
                        res.mismatch.append(f"{cell.name}: the row's failed_commands is {got}, and {failed_rows(cell)} command rows "
                                            "have ok 0")
                res.ttft[key][repeat], none = ttft_values(cell, cfg)
                res.no_token[key] += none
                lost, counters = lost_sessions(cell), row_counters(cell)
                if lost is None:
                    res.no_row.setdefault(key, []).append(cell.name)
                else:
                    for cause, n in lost.items():
                        res.lost[key][cause] = res.lost[key].get(cause, 0) + n
                    for name, n in counters.items():
                        res.counters.setdefault(key, {})[name] = res.counters.get(key, {}).get(name, 0) + n
                for f in head:
                    res.idle[key][_bin(cfg, f.idle_ms)].append(f.ms)
                for f in items:
                    if f.run_ms is not None:
                        res.run_ms[key].setdefault(f.op, []).append(f.run_ms)
            res.points[key], res.real_points[key] = point, real
            res.plain[key] = plain if marked and main.get(key) else None
            res.second[key] = second if halved and main.get(key) else None
        if s.get("line"):
            keys = [(s["id"], lv["name"]) for lv in cfg["levels"] if lv["name"] in s["levels"]]
            end_lines([res.points[k] for k in keys], [res.real_points[k] for k in keys])
        for size in s.get("bursts", []):
            b = res.bursts.setdefault((s["id"], size), Burst())
            for _, cell in sorted(burst_cells.get((s["id"], size), {}).items()):
                items = [f for f in firsts(cell, cfg) if f.op != SLEEP]
                if cell.instants:
                    within = cfg["bursts"]["within_ms"] / 1000.0
                    items = [f for f in items if any(t <= f.sched_s <= t + within for t in cell.instants)]
                else:
                    b.all_commands = True
                b.values += [f.ms for f in items]
                b.bad += sum(1 for f in items if f.bad)
    for c in cells:
        res.overlaps[c.name], res.extras[c.name] = overlap(c, cfg), cell_extras(c)
        counter, rows = verify_sources(c)
        if counter is not None and counter != rows:
            res.verify_differs.append(f"{c.name} (the row's {VERIFY_FAILED} is {counter}, and {rows} VERIFY rows have ok 0)")
    pre = precondition_cell(cells, cfg)
    res.budget = wait_budget(pre, cfg) if pre else None
    res.decision = decide(res, pre)
    res.screen = screen([c for c in cells if c.kind == "screen"], cfg)
    return res


# --- the screen of the tuned setting --------------------------------------------------------------------------------

@dataclass
class Screen:
    rows: list[dict]  # one for each candidate: name, offered, bad, failed_share, p95_ms, kernel_values, cell
    choice: object | None = None  # tuned_screen.Choice
    why_not: str = ""  # why no choice was computed
    recorded: list[str] | None = None  # the lines that the run script recorded, if a cell file holds them


def screen(cells: list[Cell], cfg: dict) -> Screen | None:
    """The tuned screen (L1): each candidate's failed share, p95 and kernel values, and the rule of tuned_screen.choose."""
    if not cells:
        return None
    from . import tuned_screen  # the rule of choice lives there, and the run script calls the same function

    rows, recorded, t = [], None, TAKEN
    for c in sorted(cells, key=lambda c: c.name):
        name = c.meta.get(t["candidate"])
        if not name:
            raise E1Error(f"{c.name}: a screen cell names no {t['candidate']}")
        h = cell_headline(c, cfg)
        kv = c.meta.get(t["kernel_values"])
        rows.append({"name": str(name), "offered": h.offered, "bad": h.failed, "failed_share": h.failed_share,
                     "p95_ms": h.p95_ms, "kernel_values": kv, "cell": c.name})  # the count as the cell file has it
        if c.meta.get(t["screen_lines"]) is not None:
            got = [str(x) for x in c.meta[t["screen_lines"]]]
            if recorded is not None and got != recorded:
                raise E1Error(f"{c.name}: the screen cells record two different choices")
            recorded = got
    out = Screen(rows, recorded=recorded)
    few = [f"{r['name']} ({r['offered']})" for r in rows if r["offered"] < cfg["least_for_a_p95"]]
    if few:
        out.why_not = f"fewer than {cfg['least_for_a_p95']} offered commands for {', '.join(few)}"
        return out
    lacks = [r["name"] for r in rows if r["kernel_values"] is None]
    if lacks:
        out.why_not = f"no {t['kernel_values']} for {', '.join(lacks)}"
        return out
    try:
        out.choice = tuned_screen.choose([{k: r[k] for k in ("name", "failed_share", "p95_ms", "kernel_values")} for r in rows])
    except ValueError as e:
        raise E1Error(f"the screen's rows: {e}") from None
    return out


# --- the 16-VM check of each launch ---------------------------------------------------------------------------------

# FIXED: the run script's file of a launch's 16-VM check, under the folder of runs: one_host_<plan>_vm_check_<stamp>.json.
# Every launch runs its own check and sets its own levels from it, so each file is read by itself.
CHECK_GLOB = "one_host_e1*_vm_check_*.json"
# FIXED: the run script's plans, by the word of the file's name: the macro's token and the launch in words.
CHECK_PLANS = {"e1_smoke": ("Smoke", "the first launch"), "e1": ("Repeats", "a launch of the repeats"),
               "e1_screen": ("Screen", "the screen's launch")}
CHECK_TAG_END = "e1_vm_check"  # FIXED: the end of the check's run_tag; what stands before it starts the run tags of its launch
# FIXED: memory.max of the group of sandboxes in every cell, in MiB (the run script's limit, not the check's own).
# The floor is this limit over the kernel memory of one VM.
CELL_LIMIT_MB = 5120.0
CHECK_SETS_LEVELS = "after_tools"  # the file's kernel_reading when its second reading set the levels


# FIXED: the run script's word of which server answered a call's sessions, in each E1 row and in the check's file.
ANSWERS = ("standin", "real_and_standin", "real")
ANSWERS_KEY = "answers_from"
# FIXED: the run script's E1 rows files, one for each launch, by their exact names: one_host_<plan>_rows_<stamp>.csv
ROWS_GLOBS = tuple(f"one_host_{plan}_rows_*.csv" for plan in ("e1", "e1_smoke", "e1_screen"))
ROWS_FAMILY = "one_host_e1*_rows_*.csv"  # a file of this form that the exact names leave out is named in the report
CELL_DIR = "cell_dir"  # FIXED: of an E1 row, the cell's folder from the launch's folder; set only for a cell that got one


def _leak_safe(text: str, instead: str) -> str:
    """The text, or ``instead`` when the leak rule refuses it: a check file's name, reason or fleet name is the run
    script's free text, and a written file of this module holds only what the rule takes."""
    from copack_agents import leak_check  # the rule that every file of the paper's tree goes through

    try:
        leak_check.check_tree(text, leak_check.load_leak_patterns(), "text")
    except leak_check.LeakRuleError:
        return instead
    return text


def _answers(value: object, where: str) -> str:
    """A value of answers_from: one of ANSWERS, or "" when it is not written (a file of an older head). Any other stops."""
    if value in (None, ""):
        return ""
    if value not in ANSWERS:
        raise E1Error(f"{where}: {ANSWERS_KEY} is {value!r}, and the run script writes {', '.join(ANSWERS)}")
    return str(value)


@dataclass
class RowsRead:
    """What the run script's E1 rows files under the folder of runs give."""
    answers: dict[str, str] = field(default_factory=dict)  # answers_from by run tag
    celled: list[tuple[str, str]] = field(default_factory=list)  # (run tag, screen name) of each row that got a cell folder
    skipped: list[str] = field(default_factory=list)  # files of the form one_host_e1*_rows_*.csv that are not E1's names
    left_out: set[str] = field(default_factory=set)  # the names of the cell folders that the launch kit left out
    void: list["VoidCell"] = field(default_factory=list)  # the void cells: each has a cell_void.json and no cell.json
    packing_void: list["VoidCell"] = field(default_factory=list)  # the same of the packing series, apart from A's
    disk_full: set[str] = field(default_factory=set)  # the names of the cells that analyse() made void for a full drive
    # The rows of a set-up that does not swap by design, and of every 16-VM check, whose call of the lane ran:
    # (run tag, set-up, pswpout_delta) of each with a count above 0, how many have a count, and how many have none.
    swap_outs: list[tuple[str, str, int]] = field(default_factory=list)
    swap_counted: int = 0
    swap_no_count: int = 0


# FIXED: the file of a void cell's folder, which the run script writes in place of the cell file, and the file that
# the launch kit leaves in the folder of a cell that it left out. Of the second only the folder's name is read.
VOID_FILE, LEFT_OUT_FILE = "cell_void.json", "cell_left_out.json"


@dataclass(frozen=True)
class VoidCell:
    """A void cell: its run tag and reason (each through the leak rule), and its place in the plan."""
    tag: str
    reason: str
    setup: str
    kind: str
    level: str
    repeat: str
    candidate: str = ""  # of a screen cell: its tuned_setting, when the file names one
    series: str = ""  # "" a void cell of A; else of a packing series (C under E61p, B2 for 3O or a fixed level)


def read_void_cells(root: Path) -> list[VoidCell]:
    """The void cells under the folder of runs, from each cell_void.json: the run tag and void_because. No value of a
    void cell is read."""
    out = []
    for path in sorted(root.rglob(VOID_FILE)):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise E1Error(f"{path.parent.name}/{VOID_FILE} cannot be read: {_why(e)}") from None
        if not isinstance(meta, dict):
            raise E1Error(f"{path.parent.name}/{VOID_FILE} is not one object")
        out.append(VoidCell(_leak_safe(str(meta.get("run_tag") or path.parent.name), "(a run tag that the leak rule refuses)"),
                            _leak_safe(str(meta.get("void_because") or "no reason given"), "(a reason that the leak rule refuses)"),
                            *(str(meta.get(TAKEN[k], "")) for k in ("setup", "kind", "level", "repeat")),
                            _leak_safe(str(meta.get(TAKEN["candidate"]) or ""), "(a name that the leak rule refuses)"),
                            "C" if meta.get("experiment_id") == C_ID else
                            "B2" if str(meta.get("setup")) == OLDEST_IDLE["id"] or _count(str(meta.get("level", ""))) is not None
                            else ""))
    return out


DISK_FULL = "disk_full"  # FIXED: of the harness's result row, the end cause of a run that met a full drive
# FIXED: of an E1 row, the set-up, and the growth of the host's pswpout (pages swapped out) over the call of the lane.
# The kit's swap file is on in every cell. The sandboxes of set-ups 1 and 5 swap by design; in every other cell, and
# in the 16-VM check, a count above 0 says that something swapped out, and the report names the row. A print only.
ROW_SETUP, SWAP_OUT_DELTA, SWAP_SETUPS, CHECK_SETUP = "e1_setup", "pswpout_delta", ("1", "5"), "VM16"


def swap_out_line(rows: "RowsRead") -> str:
    """The report's one line on swap-outs outside the swap set-ups: each row with its count, or "none"."""
    named = "; ".join(f"{_leak_safe(tag, '(a run tag that the leak rule refuses)')} "
                      f"({'the 16-VM check' if setup == CHECK_SETUP else 'set-up ' + _leak_safe(setup or 'not named', 'not named')}) "
                      f"{SWAP_OUT_DELTA} {pages}" for tag, setup, pages in rows.swap_outs)
    return (f"Swap-out outside the swap set-ups (E1 rows of a set-up other than {' and '.join(SWAP_SETUPS)}, and of every "
            f"16-VM check, with {SWAP_OUT_DELTA} above 0): {named or 'none'}."
            + (f" Such rows with no {SWAP_OUT_DELTA}, of which nothing is known: {rows.swap_no_count}." if rows.swap_no_count else ""))


def is_disk_full(cell: Cell) -> bool:
    """The cell's result row says that the run ended on a full drive. Such a cell is void (the rule's version 6)."""
    return cell.row is not None and str(cell.row.get("end_cause") or "") == DISK_FULL


def disk_full_cells(cells: list[Cell]) -> list[VoidCell]:
    """The cells that a full drive made void, as void cells: named in the report, and no value of them is read."""
    return [VoidCell(_leak_safe(str(c.meta.get("run_tag") or c.name), "(a run tag that the leak rule refuses)"),
                     f"the result row has the end cause {DISK_FULL}: the drive array was full during the cell, which is "
                     "no result of the set-up", c.setup, c.kind, c.level, str(c.repeat), series=c.series)
            for c in cells if is_disk_full(c)]


def read_rows(root: Path | str) -> RowsRead:
    """The E1 rows files: answers_from by run tag, the rows that got a cell folder (cell_dir set, void 0: the run
    script sets cell_dir only for a cell that got a folder), and the files of the family that the exact names leave
    out. A row with no answers_from gives no answer."""
    out, root = RowsRead(), Path(root)
    read = sorted({p for pattern in ROWS_GLOBS for p in root.rglob(pattern)})
    out.skipped = sorted(_leak_safe(p.name, "(a file name that the leak rule refuses)")
                         for p in set(root.rglob(ROWS_FAMILY)) - set(read))
    # A cell's folder has the name of its run tag. Of a left-out cell's file only that it is there is read.
    out.left_out, voids = {p.parent.name for p in root.rglob(LEFT_OUT_FILE)}, read_void_cells(root)
    out.void, out.packing_void = [v for v in voids if not v.series], [v for v in voids if v.series]
    for path in read:
        for n, r in enumerate(_csv_rows(path), start=2):
            tag, value = str(r.get("run_tag") or ""), _answers(r.get(ANSWERS_KEY), f"{path.name}, line {n}")
            if tag and str(r.get(CELL_DIR) or "") and str(r.get("void") or "").strip() == "0":
                out.celled.append((tag, str(r.get("screen_name") or "")))
            setup = str(r.get(ROW_SETUP) or "")
            # A row with a run tag and an exit code is a call of the lane that ran. A file with no such column is read too.
            if tag and setup not in SWAP_SETUPS and str(r.get("exit_code", "0")).strip():
                try:
                    pages = int(float(r.get(SWAP_OUT_DELTA) or ""))
                except (TypeError, ValueError, OverflowError):
                    out.swap_no_count += 1
                else:
                    out.swap_counted += 1
                    if pages > 0:
                        out.swap_outs.append((tag, setup, pages))
            if not (tag and value):
                continue
            if out.answers.setdefault(tag, value) != value:
                raise E1Error(f"{path.name}, line {n}: the run tag {tag} has {ANSWERS_KEY} {out.answers[tag]} and {value}")
    return out


def read_answers(root: Path | str) -> dict[str, str]:
    """The answers_from of every E1 row under the folder of runs, by its run tag. A row with none is left out."""
    return read_rows(root).answers


def rows_without_cells(res: "Result", left_out: bool = False) -> list[tuple[str, str]]:
    """The E1 rows that got a cell folder whose cell is not under the folder of runs: (run tag, screen name), leak-safe.
    ``left_out``: those whose folder the launch kit left out (a cell_left_out.json is there); else all the others."""
    every = [*res.cells, *res.packing]
    tags = ({str(c.meta.get("run_tag") or "") for c in every} | {c.name for c in every}
            | {v.tag for v in res.packing_void} | res.rows.disk_full)
    return [(_leak_safe(t, "(a run tag that the leak rule refuses)"), _leak_safe(s, "(a name that the leak rule refuses)"))
            for t, s in dict.fromkeys(res.rows.celled) if t not in tags and (t in res.rows.left_out) == left_out]


def missing_text(missing: list[tuple[str, str]]) -> str:
    return ", ".join(t + (f" (screen candidate {s})" if s else "") for t, s in missing)


def rows_lines(res: "Result") -> list[str]:
    """The lines of the rows and cells that are not read: rows with no cell folder, rows of a left-out cell, A's void
    cells, and rows files of the family with another name. Every report has them: no row leaves without a word. The
    last line names the swap-outs outside the swap set-ups, or says none."""
    out, missing, left = [], rows_without_cells(res), rows_without_cells(res, left_out=True)
    if missing:
        out.append(f"E1 rows with no cell folder under the folder of runs: {missing_text(missing)}. Their values are not read.")
    if left:
        out.append(f"E1 rows whose cell was left out by the launch kit: {missing_text(left)}. Their values are not read.")
    for v in res.rows.void:
        out.append(f"void cells, not read: {v.tag}: {v.reason}")
    for name in res.rows.skipped:
        out.append(f"An E1 rows file not read, as its name is not one of the run script's ("
                   + ", ".join(g.split("*")[0] for g in ROWS_GLOBS) + f"): {name}. Where its cells' answers came from is not read.")
    out.append(swap_out_line(res.rows))
    return out


def a_cells_absent(res: "Result") -> tuple[int, int]:
    """How many of A's planned cells are not under the folder of runs, and how many the entry plans: every set-up's
    main cell at each of its levels and its bursts, in every repeat, and one precondition cell. A count of the input
    alone: what the cells measured, and what the rule says of them, has no part in it."""
    cfg = res.cfg
    have = {(c.setup, c.kind, c.burst if c.kind == "burst" else c.level, c.repeat) for c in res.cells}
    plan = [(s["id"], kind, at, r) for s in cfg["setups"] for r in cfg["repeats"]
            for kind, places in (("main", s["levels"]), ("burst", s.get("bursts", []))) for at in places]
    pre = any(c.kind == "precondition" for c in res.cells)
    return sum(1 for p in plan if p not in have) + (not pre), len(plan) + 1


def void_text(res: "Result", key: tuple[str, str]) -> str:
    """The void cells of a point, for its line: why a repeat is absent. "" when the point has none."""
    got = [v for v in res.rows.void if (v.setup, v.level, v.kind) == (key[0], key[1], "main")]
    return ("; void and not read: " + ", ".join(f"repeat {v.repeat} ({v.tag})" for v in got)) if got else ""


def answers_text(res: "Result", cells: list[Cell]) -> str:
    """Where the answers of some cells came from, by the E1 rows joined on each cell's run tag."""
    if not cells:
        return "no cell"
    got: dict[str, int] = {}
    for c in cells:
        value = res.answers.get(str(c.meta.get("run_tag") or ""), "")
        got[value] = got.get(value, 0) + 1
    return ", ".join(f"{v or f'not written (no E1 row with {ANSWERS_KEY})'} in {n} of {len(cells)} cells"
                     for v, n in sorted(got.items(), key=lambda kv: (kv[0] == "", kv[0])))


@dataclass
class Check:
    """The 16-VM check's file of one launch. ``why`` says why the check is void: no level and no floor come from a
    void check."""
    name: str
    plan: str = ""  # a key of CHECK_PLANS, from the file's name
    tag_stem: str = ""  # the start of the run tags of the launch's cells; empty: the file names no run tag of the form
    why: str = ""
    vms: int | None = None
    at_start: float | None = None  # the kernel memory of one VM in MiB at the first reading, at the fleet's t0
    after_tools: float | None = None  # the same at the second reading, after the sessions' guest commands
    upper: float | None = None  # the plan's upper bound for one VM, in MiB
    extra: float | None = None  # what the upper bound adds, in MiB
    fleet: str = ""
    last_end_s: float | None = None  # the last command's end, in s after t0
    after_s: float | None = None  # the second reading, in s after the last command's end
    horizon_s: float | None = None
    levels: dict[str, int] = field(default_factory=dict)  # sessions by the level's name
    answers: str = ""  # answers_from: which server answered the check's sessions; "": not written
    real_agents: int | None = None
    standin_exit_code: int | None = None
    reclaim: dict[str, int] = field(default_factory=dict)  # pgscan and pgsteal at each reading, when the file has them

    @property
    def floor(self) -> float | None:
        return CELL_LIMIT_MB / self.after_tools if not self.why and self.after_tools else None


def _reading(got: dict, key: str, where: str) -> tuple[float | None, float | None]:
    """A reading of the check's file: the kernel memory of one VM in MiB and its stamp in ms. (None, None): no reading."""
    r = got.get(key)
    if r is None:
        return None, None
    if not isinstance(r, dict):
        raise E1Error(f"{where}: {key} is not an object")
    return _num(r, "kernel_mib_per_vm", f"{where}, {key}"), (None if r.get("mono_ms") is None else _num(r, "mono_ms", f"{where}, {key}"))


def make_check(name: str, got: object, cfg: dict) -> Check:
    """The check from the object of its file. A void check keeps the readings that it has, and no level."""
    if not isinstance(got, dict) or not isinstance(got.get("failed_because"), list):
        raise E1Error(f"{name}: the 16-VM check's file is not an object with a list failed_because")
    plan = name[len("one_host_"):].split("_vm_check_")[0] if name.startswith("one_host_") else ""
    if plan not in CHECK_PLANS:
        raise E1Error(f"{name}: not a check file of a plan of E1 (one_host_<plan>_vm_check_<stamp>.json with the plan "
                      f"{', '.join(CHECK_PLANS)})")
    (first, _), (second, second_ms) = _reading(got, "reading_at_t0", name), _reading(got, "reading_after_tools", name)
    tag = str(got.get("run_tag") or "")
    out = Check(_leak_safe(name, "a file name that the leak rule refuses"), plan, tag[:-len(CHECK_TAG_END)] if tag.endswith(CHECK_TAG_END) else "",
                at_start=first, after_tools=second,
                fleet=_leak_safe(str(got.get("fleet_file") or ""), "(a name that the leak rule refuses)"))
    out.answers = _answers(got.get(ANSWERS_KEY), name)
    for key in ("real_agents", "standin_exit_code"):
        if got.get(key) not in (None, ""):
            setattr(out, key, int(_num(got, key, name)))
    for reading in ("reading_at_t0", "reading_after_tools"):
        for key in ("pgscan", "pgsteal"):
            if isinstance(got.get(reading), dict) and got[reading].get(key) is not None:
                out.reclaim[f"{key} {reading}"] = int(_num(got[reading], key, f"{name}, {reading}"))
    why = [_leak_safe(str(x), "(a reason that the leak rule refuses)") for x in got["failed_because"]]
    if not why and second is None:
        why = [f"no second reading after the sessions' guest commands: {got.get('second_reading_why_not') or 'no reason given'}"]
    if not why and first is None:
        why = ["no reading at the fleet's t0"]
    if not why and (got.get("kernel_reading") != CHECK_SETS_LEVELS or got.get("kernel_mib_per_vm") is None):
        why = [f"the file's kernel_reading is {got.get('kernel_reading')!r} and its kernel_mib_per_vm is "
               f"{got.get('kernel_mib_per_vm')!r}: no reading set the levels"]
    if not why and got.get("levels_from_this_value") == {}:
        # The run script's level rule refused the value (the lowest level at or below 48, or two levels equal): it
        # writes no level and no reason, and the launch ends. The file stays in the run's folder and is void.
        why = ["the run script set no levels from this value"]
    if why:
        out.why = "; ".join(why)
        return out
    kernel, out.upper = _num(got, "kernel_mib_per_vm", name), _num(got, "kernel_mib_per_vm_upper_bound", name)
    out.extra, out.vms = _num(got, "upper_bound_extra_mib", name), int(_num(got, "vms", name))
    if not kernel > 0 or abs(kernel - second) > 1e-6:
        raise E1Error(f"{name}: kernel_mib_per_vm is {kernel:g}, and the reading after the tools is {second:g} MiB for each VM")
    if abs(out.upper - kernel - out.extra) > 1e-5:
        raise E1Error(f"{name}: the upper bound {out.upper:g} is not kernel_mib_per_vm {kernel:g} plus {out.extra:g}")
    last_end, t0, horizon = (got.get(k) for k in ("last_command_end_mono_ms", FLEET_ZERO, "fleet_horizon_ms"))
    if last_end is not None and second_ms is not None:
        out.after_s = (second_ms - _num(got, "last_command_end_mono_ms", name)) / 1000.0
    if last_end is not None and t0 not in (None, ""):
        out.last_end_s = (_num(got, "last_command_end_mono_ms", name) - _num(got, FLEET_ZERO, name)) / 1000.0
    out.horizon_s = None if horizon is None else _num(got, "fleet_horizon_ms", name) / 1000.0
    levels = got.get("levels_from_this_value")
    if not isinstance(levels, dict):
        raise E1Error(f"{name}: levels_from_this_value is not an object")
    for label, n in levels.items():
        words = str(label).split()
        level = next((lv["name"] for lv in cfg["levels"] if (words[-3:] == ["of", "the", "floor"] and words[0] == lv["name"])
                      or (lv.get("all_real") and words[:1] == ["all"] and words[-4:] == ["on", "the", "real", "server"])), None)
        if level is None or level in out.levels:
            raise E1Error(f"{name}: levels_from_this_value names {label!r}, which is not one level of the entry {CONFIG_KEY}")
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise E1Error(f"{name}: levels_from_this_value gives {n!r} sessions for the level {level}")
        out.levels[level] = n
    lacks = [lv["name"] for lv in cfg["levels"] if lv["name"] not in out.levels]
    if lacks:
        raise E1Error(f"{name}: levels_from_this_value gives no sessions for the level {', '.join(lacks)}")
    return out


def read_checks(root: Path | str, cfg: dict, packing: bool = False) -> list[Check]:
    """The 16-VM check's file of every launch under the folder of runs, by plan and then by name. C's launch writes its
    file under the folder E61p with the name of a repeat's: it is read with ``packing`` only, and is no check of A."""
    out, names = [], []
    for path in sorted(p for p in Path(root).resolve().rglob(CHECK_GLOB) if (C_ID in p.parts) == packing):
        try:
            got = json.loads(path.read_text(encoding="utf-8"))
        except OSError as e:
            raise E1Error(f"{path.name}: the 16-VM check's file cannot be read: {_why(e)}") from None
        except ValueError:
            raise E1Error(f"{path.name}: the 16-VM check's file is not JSON") from None
        out.append(make_check(path.name, got, cfg))
        names.append(path.name)
    if len(set(names)) != len(names):
        raise E1Error(f"two files of a 16-VM check under the folder of runs have one name: {sorted(n for n in set(names) if names.count(n) > 1)}")
    return sorted(out, key=lambda c: (list(CHECK_PLANS).index(c.plan), c.name))


def check_lines(res: "Result") -> list[str]:
    """The report's lines of the 16-VM checks, launch by launch. Every launch sets its own levels from its own check,
    so no count stands for another launch."""
    out, cfg = ["Each launch set its levels from its own 16-VM check, so the repeats' counts of sessions at one level can "
                "differ. A point is pooled over its repeats by its level, and its place on the x axis is the median of the "
                "repeats' counts by the nearest rank."], res.cfg
    for plan, (_, words) in CHECK_PLANS.items():
        files = [c for c in res.checks if c.plan == plan]
        if not files:
            out.append(f"The 16-VM check of {words}: not read. No file one_host_{plan}_vm_check_*.json is under the folder of "
                       "runs. No level or floor is printed from it.")
        for ck in files:
            out += _one_check_lines(res, ck, words)
        good = [c for c in files if not c.why]
        for lv in cfg["levels"] if plan == "e1" else ():
            if len({c.levels[lv["name"]] for c in good}) > 1:
                out.append(f"The level {lv['name']}: the checks of the repeats' launches give different counts of sessions: "
                           + ", ".join(f"{c.levels[lv['name']]} ({c.name})" for c in good) + ". No one count stands for the repeats.")
    return out


def _one_check_lines(res: "Result", ck: Check, words: str) -> list[str]:
    """One launch's check: its two readings, what they give, and three limits of the reading."""
    cfg = res.cfg
    have = (f"the reading at t0 {_fmt(ck.at_start, 3)} MiB for each VM, the reading after the sessions' guest commands "
            f"{_fmt(ck.after_tools, 3)} MiB for each VM")
    if ck.why:
        return [f"The 16-VM check of {words} ({ck.name}): void. {ck.why}.",
                f"  for the record only: {have}. No level and no floor is printed from a void check."]
    out = [f"The 16-VM check of {words} ({ck.name}), kernel memory of the group of sandboxes with {ck.vms} VMs: {have}.",
           # In words: a slash after a space is the leak rule's form of a path.
           f"  the second reading set the levels of this launch. The floor: {CELL_LIMIT_MB:g} MiB divided by {_fmt(ck.after_tools, 3)} MiB = "
           f"{_fmt(ck.floor)} sessions.",
           "  sessions of each level: " + ", ".join(f"{lv['name']} {ck.levels[lv['name']]}" for lv in cfg["levels"]) + "."]
    cells = [c for c in res.cells if ck.tag_stem and str(c.meta.get("run_tag") or "").startswith(ck.tag_stem)]
    if cells:
        repeats = sorted({c.repeat for c in cells if c.kind not in OUTSIDE_REPEATS})
        out.append(f"  cells of this launch under the folder of runs: {len(cells)}"
                   + (f", of the repeats {', '.join(str(r) for r in repeats)}." if repeats else ", none of a repeat."))
    for lv in cfg["levels"]:
        ran = sorted({c.sessions for c in cells if c.level == lv["name"]} - {ck.levels[lv["name"]]})
        if ran:
            out.append(f"  cells of this launch at the level {lv['name']} offer {', '.join(str(n) for n in ran)} sessions, and its "
                       f"check gives {ck.levels[lv['name']]}.")
    ended = (f"{_fmt(-ck.last_end_s)} s before t0, which a real check does not do (a fault of the file)"
             if ck.last_end_s is not None and ck.last_end_s < 0 else f"{_fmt(ck.last_end_s)} s after t0")
    out.append(f"  limit 1, what the {ck.vms} VMs ran before the reading: the sessions of the fleet file {ck.fleet or 'not named'}, "
               f"whose last command ended {ended}, with the reading {_fmt(ck.after_s)} s after that end "
               f"and a horizon of {_fmt(ck.horizon_s)} s. It is not the mix of commands of a main cell.")
    out.append("  limit 2: the reading is a lower bound for a VM that ran tests for longer than the check's sessions did. "
               "If a main cell's VM holds more, the true floor is lower and each level is a larger share of it.")
    out.append(f"  limit 3, the plan's upper bound beside it: {_fmt(ck.upper, 3)} MiB for each VM ({_fmt(ck.extra, 3)} MiB more, the "
               f"page tables of the whole guest), a floor of {_fmt(CELL_LIMIT_MB / ck.upper)} sessions.")
    real = "a count that the file does not give" if ck.real_agents is None else str(ck.real_agents)
    out.append("  limit 4, where the check's LLM answers came from: " + {
        "standin": f"the stand-in, with {real} real sessions ({ANSWERS_KEY} standin). The real server's speed did not move "
                   "the check's commands.",
        "real": f"the real server, with {real} real sessions ({ANSWERS_KEY} real, a file of an older head). A slow real "
                "server can make the check's commands late.",
        "real_and_standin": f"the real server and the stand-in, with {real} real sessions ({ANSWERS_KEY} real_and_standin).",
        "": f"not written ({ANSWERS_KEY} is not in the file, a file of an older head)."}[ck.answers])
    if ck.standin_exit_code is not None:
        out.append(f"  note: the stand-in ended with exit code {ck.standin_exit_code}"
                   + (" (an answer left late); the run script does not void the check for it." if ck.standin_exit_code == 3 else "."))
    if ck.reclaim:
        out.append("  reclaim counts of the group of sandboxes, read by no rule: "
                   + ", ".join(f"{k.replace('reading_at_t0', 'at t0').replace('reading_after_tools', 'after the tools')} {v}"
                               for k, v in ck.reclaim.items()) + ".")
    return out


# --- the decision rule ----------------------------------------------------------------------------------------------

def precondition_cell(cells: list[Cell], cfg: dict) -> Cell | None:
    """The one cell that the precondition is read from: the cell with a tag of the entry (C0) that has rows.

    Two precondition cells with one tag stop: no order of folders may choose between them. A precondition cell with
    a tag that the entry does not name stops too: no launch writes one."""
    by_tag: dict[str, Cell] = {}
    for c in cells:
        if c.kind != "precondition":
            continue
        if c.tag not in cfg["decision"]["precondition_cells"]:
            raise E1Error(f"{c.name}: a precondition cell has the tag {c.tag!r}, and the precondition is read from "
                          f"{' or '.join(cfg['decision']['precondition_cells'])} only")
        if c.tag in by_tag:
            raise E1Error(f"{by_tag[c.tag].name} and {c.name} are both precondition cells with the tag {c.tag!r}")
        by_tag[c.tag] = c
    has_rows = {t: c for t, c in by_tag.items() if c.requests or c.samples or c.commands}
    return next((has_rows[t] for t in cfg["decision"]["precondition_cells"] if t in has_rows), None)


def _fmt(x: float | None, decimals: int = 1) -> str:
    return "none" if x is None else naming.fmt_value(x, decimals)


def _precondition_inputs(cell: Cell, cfg: dict) -> list[str]:
    """What a precondition cell lacks for its three checks. Each lack leaves the rule unread; none of them is a check
    that fails. Stamps on another clock are a lack: they must never end as a check that fails. A cell with no window
    is a lack too: the span that a write must meet is the cell's window, never the whole clock."""
    lacks = []
    if cell.window is None:
        lacks.append("the cell file gives no window")
    lo, hi = cell.window if cell.window else (-math.inf, math.inf)
    span = None  # the window on the run clock, in ns
    if cell.t0_ns is not None and cell.window:
        span = (cell.t0_ns + int(lo * 1e9), cell.t0_ns + int(hi * 1e9))
    if not any(f.get("durable_mono_ns") for f in cell.freezes) and not cell.snapshots:
        lacks.append("no committed write record (no freeze with a durable stamp and no snapshot)")
    elif span is not None and _common(_merged(committed_spans(cell)[0]), [span]) <= 0:
        # A span meets the window only when the two share time above zero: one that only touches an end does not.
        lacks.append("no committed write span meets its window on the run clock")
    real = [r for r in cell.requests if r["server"] == REAL and r["submit_s"] != "" and lo <= float(r["submit_s"]) < hi]
    if not real:
        lacks.append("no request to the real server in its window")
    if span is not None and cell.samples:
        inside = [r for n, r in enumerate(cell.samples, start=2) if span[0] <= _sample_ns(cell, n, r) <= span[1]]
        if not inside:
            lacks.append("no sampler row inside its window on the run clock")
    return lacks


def decide(res: Result, pre: Cell | None) -> Decision:
    """The decision rule for set-up 4, version 6 (the module's text gives it in full). Every step prints its numbers."""
    cfg, d = res.cfg, res.cfg["decision"]
    out = Decision(UNDECIDED)
    say, num = out.lines.append, out.numbers
    level, least = d["level"], cfg["least_for_a_p95"]
    say(f"Decision rule, version {d['version']}: the level {level} decides, and the burst cells are not part of the rule. "
        f"Every percentile is the {PERCENTILE_RULE}.")
    say("Set-up 4 and the gate-only arm run with a wait budget of "
        f"{cfg['wait_budget']['budget_ms']} ms for a whole merge. Set-up {d['as_coded']} is set-up 4 as coded.")
    roles = {k: d[k] for k in ("baseline", "baseline_again", "treatment")}
    # A loss of sandbox state in a cell that a reading uses leaves that reading unread: the rule for the cells of the
    # three set-ups and for the precondition cell, "which part acts" for the cells of an arm.
    def lost_in(setups: list[str]) -> list[str]:
        return sorted(c.name for c in res.cells if c.kind == "main" and c.level == level and c.setup in setups
                      and verify_failures(c))

    lost_state = lost_in(list(roles.values())) + ([pre.name] if pre is not None and verify_failures(pre) else [])
    if lost_state:
        say(f"A VERIFY answered not ok in {', '.join(lost_state)}: that cell lost sandbox state. The rule is not read.")
        return out
    # The precondition.
    if pre is None:
        say(f"Precondition: no cell {' or '.join(d['precondition_cells'])} has rows. The rule is not read.")
        return out
    if pre.setup != d["baseline"]:
        say(f"Precondition: the cell {pre.name} is set-up {pre.setup}. The precondition is read from set-up "
            f"{d['baseline']}, with the gate off. The rule is not read.")
        return out
    if pre.level != level:
        say(f"Precondition: the cell {pre.name} is at the level {pre.level}. The precondition is read at the level {level}. "
            "The rule is not read.")
        return out
    ov = res.overlaps[pre.name]
    lacks = ([ov.why] if ov.why else []) + _precondition_inputs(pre, cfg)
    if lacks:
        say(f"Precondition, from the cell {pre.name} ({pre.tag}): {'; '.join(lacks)}. The rule is not read.")
        return out
    num["PreKvReadSec"] = ov.kv_read_s
    say(f"Precondition, from the cell {pre.name} ({pre.tag}), never from the repeats:")
    floor_ok = ov.kv_read_s >= d["min_kv_read_s"]
    say(f"  floor: the server read KV from the drive for {_fmt(ov.kv_read_s)} s of the window; the rule asks for "
        f"{d['min_kv_read_s']} s or more: {'holds' if floor_ok else 'FAILS'}")
    share_ok = cost_ok = False
    if floor_ok:
        num["PreOverlapPct"] = ov.share_pct
        share_ok = ov.share_pct >= d["min_overlap_pct"]
        say(f"  overlap: a write was in flight in {_fmt(ov.both_ns / 1e9)} s of those {_fmt(ov.kv_read_s)} s = "
            f"{_fmt(ov.share_pct)}%; the rule asks for {d['min_overlap_pct']}% or more: {'holds' if share_ok else 'FAILS'}")
    if share_ok:
        num["PreRequests"], num["PreOverlapped"] = len(ov.hit) + len(ov.clear), len(ov.hit)
        group = d["min_group_requests"]
        if len(ov.hit) < group or len(ov.clear) < group:
            say(f"  cost with the gate off: {len(ov.hit)} requests overlapped a write and {len(ov.clear)} did not; the check "
                f"needs {group} or more in each group. The rule is not read.")
            return out
        hit, clear = quantile(ov.hit, 0.95), quantile(ov.clear, 0.95)
        if clear <= 0:
            say(f"  cost with the gate off: the p95 time to first token of the {len(ov.clear)} requests with no write is "
                f"{_fmt(clear)} ms, so no ratio exists. The rule is not read.")
            return out
        num["PreTtftRatio"] = ratio = hit / clear
        cost_ok = ratio >= d["min_ttft_ratio"]
        say(f"  cost with the gate off: p95 time to first token of the {len(ov.hit)} requests with a write in flight in "
            f"their first {cfg['overlap_window_ms']} ms is {_fmt(hit)} ms, of the {len(ov.clear)} others {_fmt(clear)} ms, "
            f"ratio {_fmt(ratio, 2)}; the rule asks for {d['min_ttft_ratio']} or more: {'holds' if cost_ok else 'FAILS'}")
    if not (floor_ok and share_ok and cost_ok):
        out.outcome = NOT_TESTABLE
        say(f"Outcome: {NOT_TESTABLE}. Freeze writes and KV reads did not meet often enough to cost anything that this rule "
            "can see. No claim follows for the gate or the phase table.")
        return out
    # The cells of the level: a p95 of first-token times only from `least` requests or more in a cell.
    p95: dict[str, dict[int, float]] = {}
    lacks = []
    for sid in list(roles.values()) + [d["gate_arm"], d["order_arm"], d["as_coded"]]:
        for repeat in cfg["repeats"]:
            values = res.ttft.get((sid, level), {}).get(repeat) or []
            cell = res.main.get((sid, level), {}).get(repeat)
            if len(values) >= least:
                p95.setdefault(sid, {})[repeat] = quantile(values, 0.95)
            elif sid in roles.values():
                lacks.append(f"set-up {sid}, repeat {repeat}" + (f" ({cell.name}: {len(values)} requests)" if cell else " (no cell)"))
    if lacks:
        say(f"The rule needs {least} or more real requests in each cell of set-ups {', '.join(roles.values())} at the level "
            f"{level}, in every repeat. Too few: {'; '.join(lacks)}. The rule is not read.")
        return out
    a, b, t = (p95[roles[k]] for k in ("baseline", "baseline_again", "treatment"))
    gains = {r: (a[r] + b[r]) / 2 - t[r] for r in cfg["repeats"]}
    say(f"Condition 1, p95 time to first token of the real sessions at the level {level}, by repeat:")
    one = True
    for i, r in enumerate(cfg["repeats"]):
        aa = abs(a[r] - b[r])
        num[f"GainMsRep{ORDINALS[i]}"], num[f"AaMsRep{ORDINALS[i]}"] = gains[r], aa
        one = one and gains[r] > aa
        say(f"  repeat {r}: set-up {roles['baseline']} {_fmt(a[r])} ms and again {_fmt(b[r])} ms (A/A difference {_fmt(aa)} ms), "
            f"set-up {roles['treatment']} {_fmt(t[r])} ms, gain {_fmt(gains[r])} ms: "
            f"{'larger' if gains[r] > aa else 'NOT larger'} than the A/A difference")
    say(f"  condition 1 {'holds' if one else 'FAILS'}: the gain is larger than the A/A difference in every repeat")
    # Conditions 2 and 3: the commands, pooled over the repeats, set-up 3 with both of its cells, each of them with
    # offered commands in every repeat.
    empty = [f"set-up {sid}, repeat {r}" for sid in (roles["baseline"], roles["baseline_again"]) for r in cfg["repeats"]
             if not res.points[(sid, level)].by_repeat.get(r)]
    if empty:
        say(f"Condition 2 pools both cells of set-up {roles['baseline']}, and each needs offered commands in every repeat. "
            f"None in: {'; '.join(empty)}. The rule is not read.")
        return out
    base, treat = _new_point(cfg, "print_rule"), res.points[(roles["treatment"], level)]
    for sid in (roles["baseline"], roles["baseline_again"]):
        other = res.points[(sid, level)]
        for r, values in other.by_repeat.items():
            base.by_repeat.setdefault(r, []).extend(values)
            base.bad_by_repeat[r] = base.bad_by_repeat.get(r, 0) + other.bad_by_repeat.get(r, 0)
    if not (base.prints and treat.prints):
        say(f"Condition 2 needs a p95 of the first command for both sides. Set-up {roles['baseline']} (both cells): "
            f"{base.why_not or 'prints'}. Set-up {roles['treatment']}: {treat.why_not or 'prints'}. The rule is not read.")
        return out
    num["CmdAbovePct"] = above = 100.0 * (treat.value / base.value - 1.0)
    two = 100 * treat.value <= (100 + d["command_p95_margin_pct"]) * base.value  # whole factors: the bound itself holds
    say(f"Condition 2, p95 time of the first command, pooled: set-up {roles['treatment']} {_fmt(treat.value)} ms over "
        f"{treat.offered} commands, set-up {roles['baseline']} {_fmt(base.value)} ms over {base.offered} commands (both cells), "
        f"{_fmt(above)}% above; the rule allows {d['command_p95_margin_pct']}%: {'holds' if two else 'FAILS'}")
    num["FailedPoints"] = points = float(treat.bad_share - base.bad_share)
    three = treat.bad_share <= base.bad_share + Fraction(str(d["failed_margin_points"]))
    say(f"Condition 3, failed and timed-out commands: set-up {roles['treatment']} {treat.bad} of {treat.offered} = "
        f"{_fmt(float(treat.bad_share), 2)}%, set-up {roles['baseline']} {base.bad} of {base.offered} = "
        f"{_fmt(float(base.bad_share), 2)}%, {_fmt(points, 2)} points above; the rule allows {d['failed_margin_points']} points: "
        f"{'holds' if three else 'FAILS'}")
    out.outcome = KEEPS if one and two and three else FAILS
    say(f"Outcome: {out.outcome}.")
    # Which part acts: read only when set-up 4 keeps the promise.
    gain = sum(gains.values()) / len(gains)
    num["GainMs"] = gain
    lost_arm = lost_in([d["gate_arm"], d["order_arm"]])
    if out.outcome != KEEPS:
        say(f"Which part acts: not read, because the outcome is not \"{KEEPS}\".")
    elif lost_arm:
        out.acts = "not read: an arm lost sandbox state"
        say(f"Which part acts: not read. A VERIFY answered not ok in {', '.join(lost_arm)}: that cell of an arm lost "
            "sandbox state, so the parts are not separated.")
    else:
        arms = {}
        for role in ("gate_arm", "order_arm"):
            got = p95.get(d[role], {})
            if sorted(got) == sorted(cfg["repeats"]):
                arms[role] = sum((a[r] + b[r]) / 2 - got[r] for r in cfg["repeats"]) / len(cfg["repeats"])
        # The outcome holds condition 1, so every repeat's gain is above its A/A difference and the mean gain is above 0.
        if len(arms) < 2:
            out.acts = "not read: an arm lacks a repeat"
            say(f"Which part acts: an arm lacks a repeat with {least} or more requests at the level, so the parts are not separated.")
        else:
            num["GateArmGainMs"], num["OrderArmGainMs"] = arms["gate_arm"], arms["order_arm"]
            gate, order = (arms[k] >= d["arm_share"] * gain for k in ("gate_arm", "order_arm"))
            out.acts = "the gate" if gate and not order else "the eviction order" if order and not gate else "both, not separated"
            say(f"Which part acts: mean gain of set-up {roles['treatment']} {_fmt(gain)} ms, of the gate-only arm "
                f"{_fmt(arms['gate_arm'])} ms, of the order-only arm {_fmt(arms['order_arm'])} ms; an arm acts with "
                f"{d['arm_share']} of the gain or more: {out.acts}.")
    coded = p95.get(d["as_coded"], {})
    if coded:
        say(f"Beside the rule, set-up 4 as coded (no wait budget), p95 time to first token by repeat: "
            + ", ".join(f"repeat {r} {_fmt(v)} ms" for r, v in sorted(coded.items())) + "."
            + (f" A VERIFY answered not ok in {', '.join(lost_in([d['as_coded']]))}: that cell lost sandbox state."
               if lost_in([d["as_coded"]]) else ""))
    return out


# --- the macros -----------------------------------------------------------------------------------------------------

def _ms(x: float) -> str:
    return naming.fmt_value(x, 0 if abs(x) >= 100 else 1)


def session_spans(res: Result) -> list[tuple[str, str, int, int]]:
    """The points whose repeats offer different counts of sessions: set-up, level, the lowest and the highest count."""
    out = []
    for s in res.cfg["setups"]:
        for level in s["levels"]:
            counts = set(res.session_counts((s["id"], level)).values())
            if len(counts) > 1:
                out.append((s["id"], level, min(counts), max(counts)))
    return out


def _span(low: int, high: int) -> str:
    return f"{low:,} sessions" if low == high else f"{low:,} to {high:,} sessions"


def spans_text(res: Result) -> str:
    """The levels at which a point's repeats differ, in words: the span that most set-ups of the level share (the set-ups
    of one launch share the level's count), and a set-up only where its span differs from that one. "" when none."""
    items = []
    for lv in res.cfg["levels"]:
        by_setup = {}
        for s in res.cfg["setups"]:
            counts = set(res.session_counts((s["id"], lv["name"])).values()) if lv["name"] in s["levels"] else set()
            if counts:
                by_setup[s["id"]] = (min(counts), max(counts))
        if all(low == high for low, high in by_setup.values()):
            continue  # no point of the level has repeats that differ
        spans = list(by_setup.values())
        common = max(dict.fromkeys(spans), key=spans.count)  # the most shared span; a tie goes to the first set-up's
        other = [f"set-up {sid} {_span(*span)}" for sid, span in by_setup.items() if span != common]
        items.append(f"the level {lv['name']}, {_span(*common)}" + (f" (but {' and '.join(other)})" if other else ""))
    return "; ".join(items)


def numbers(res: Result) -> list[dict[str, str]]:
    """Every macro of E1. A value that the rules do not let print has no macro."""
    cfg, out = res.cfg, []

    def add(name: str, value: float | str, printed: str, cells: str, rows: int, formula: str, what: str) -> None:
        # A division is written in words: a slash after a space is the leak rule's form of a path.
        formula, what = (s.replace(" / ", " divided by ") for s in (formula, what))
        # The unrounded value with at most 6 decimal places: the leak rule refuses a number with 7 or more.
        out.append({"macro": "NumRet" + name, "printed": printed, "value": value if isinstance(value, str) else format(round(value, 6), ".15g"),
                    "cells": cells, "rows": str(rows), "formula": formula, "what": what})

    q = {rule: f"p{round(100 * cfg[rule]['quantile'])}" for rule in ("print_rule", "real_sessions_rule")}
    for s in cfg["setups"]:
        for level in s["levels"]:
            key, stem = (s["id"], level), s["token"] + level_of(cfg, level)["token"]
            point, real, cells = res.points[key], res.real_points[key], res.main.get(key, {})
            names = "+".join(c.name for _, c in sorted(cells.items())) or "-"
            what = f"set-up {s['id']} ({s['label']}) at the level {level}"
            rule = "real_sessions_rule" if level_of(cfg, level).get("all_real") else "print_rule"
            add(stem + "Mark", MARK_CODE[point.mark], str(MARK_CODE[point.mark]), names, point.offered,
                "0 not drawn, 1 filled, 2 hollow (failed above the hollow limit), 3 cross (the line ends)",
                f"{what}: how panel A draws the point ({point.mark})")
            add(stem + "Offered", point.offered, naming.fmt_value(point.offered, 0), names, point.offered,
                "count of offered first commands after idle, sleeps left out", f"{what}: offered commands, pooled")
            if not cells:
                continue
            sessions, per = res.sessions(key), res.session_counts(key)
            add(stem + "Sessions", sessions, naming.fmt_value(sessions, 0), names, len(cells),
                "the median of the repeats' offered sessions by the nearest rank", f"{what}: offered sessions, the place on the x axis")
            add(stem + "SessionsLow", min(per.values()), naming.fmt_value(min(per.values()), 0), names, len(cells),
                "the lowest of the repeats' offered sessions", f"{what}: offered sessions, the lowest repeat")
            add(stem + "SessionsHigh", max(per.values()), naming.fmt_value(max(per.values()), 0), names, len(cells),
                "the highest of the repeats' offered sessions", f"{what}: offered sessions, the highest repeat")
            shared = "yes" if len(set(per.values())) == 1 else "no"
            add(stem + "SessionsShared", shared, shared, names, len(cells), "yes if every repeat offers one count of sessions",
                f"{what}: whether the repeats share one count of sessions")
            sources = {res.answers.get(str(c.meta.get("run_tag") or ""), "") for c in cells.values()}
            if len(sources) == 1 and "" not in sources:
                source = sources.pop()
                add(stem + "AnswersFrom", source, source, names, len(cells), f"{ANSWERS_KEY} of the cells' E1 rows, one value",
                    f"{what}: where the cells' LLM answers came from")
            for i, r in enumerate(cfg["repeats"]):
                if r in per:
                    add(f"{stem}SessionsRep{ORDINALS[i]}", per[r], naming.fmt_value(per[r], 0), cells[r].name, 1,
                        f"the offered sessions of repeat {r}", f"{what}: offered sessions of repeat {r} alone")
            add(stem + "Repeats", len(cells), str(len(cells)), names, len(cells), "count of cells", f"{what}: repeats with rows")
            add(stem + "SleepsLeftOut", res.sleeps[key], naming.fmt_value(res.sleeps[key], 0), names, res.sleeps[key],
                "count of first commands after idle with op SLEEP", f"{what}: sleeps, left out of the headline")
            if point.offered:
                add(stem + "FailedPct", float(point.bad_share), naming.fmt_value(float(point.bad_share), 2), names, point.offered,
                    "100 * failed or timed-out / offered", f"{what}: share of offered commands that failed or timed out, %")
            if res.never_offered.get(key):
                add(stem + "NeverOffered", res.never_offered[key], naming.fmt_value(res.never_offered[key], 0), names, point.offered,
                    "count of offered commands of the fleet file with no row (failed at the limit)", f"{what}: never offered")
            add(stem + "LateOffered", res.late.get(key, 0), naming.fmt_value(res.late.get(key, 0), 0), names, point.offered,
                f"count of the offered commands with submit_late_ms above {LATE_MS:g} (in the headline, out of any wake split)",
                f"{what}: offered commands of the headline that were offered more than {LATE_MS / 1000:g} s late")
            if res.verify.get(key):
                add(stem + "VerifyFailed", res.verify[key], naming.fmt_value(res.verify[key], 0), names, res.verify[key],
                    "the row's verify_failed, or the VERIFY rows with ok 0", f"{what}: VERIFY checks that answered not ok")
            if point.past:
                pass  # after a line's end: no value of the line, nor the mark of its real sessions
            elif point.value is not None:
                add(stem + "CmdMs", point.value, _ms(point.value), names, point.offered,
                    f"{q[rule]} over every offered command, pooled; a failed or timed-out command counts as "
                    f"{cfg['command_timeout_ms']} ms", f"{what}: time of the first command after idle, ms")
                for i, r in enumerate(cfg["repeats"]):
                    add(f"{stem}CmdMsRep{ORDINALS[i]}", point.repeat_value(r), _ms(point.repeat_value(r)), cells[r].name,
                        len(point.by_repeat[r]), f"{q[rule]} of repeat {r}", f"{what}: the same, repeat {r} alone")
            half = None if point.past else res.second[key]
            if half is not None:
                add(stem + "SecondHalfOffered", half.offered, naming.fmt_value(half.offered, 0), names, half.offered,
                    "count of offered commands with sched_s in the second half of the window", f"{what}: the same, second half")
                if half.value is not None:
                    add(stem + "CmdMsSecondHalf", half.value, _ms(half.value), names, half.offered,
                        f"{q[rule]} over the offered commands of the window's second half, pooled, by the same print rule",
                        f"{what}: time of the first command after idle in the window's second half, ms")
            plain = None if point.past else res.plain[key]
            if plain is not None and point.offered:
                share = 100.0 * res.stand_ins[key] / point.offered
                add(stem + "StandInPct", share, naming.fmt_value(share, 1), names, point.offered,
                    "100 * offered commands whose tool the fleet file marks as a stand-in operation / offered commands",
                    f"{what}: share of offered commands with a stand-in operation, %")
                if plain.value is not None:
                    add(stem + "CmdMsNoStandIn", plain.value, _ms(plain.value), names, plain.offered,
                        f"{q[rule]} over the offered commands without a stand-in operation, pooled, by the same print rule",
                        f"{what}: time of the first command after idle without the stand-in operations, ms")
            if real.offered and not point.past:
                add(stem + "RealMark", MARK_CODE[real.mark], str(MARK_CODE[real.mark]), names, real.offered, "as Mark",
                    f"{what}: how panel A draws the mark of the real sessions ({real.mark})")
                add(stem + "RealOffered", real.offered, naming.fmt_value(real.offered, 0), names, real.offered,
                    "count of offered first commands after idle of the sessions on the real server", f"{what}: the same count")
                add(stem + "RealLateOffered", res.late_real.get(key, 0), naming.fmt_value(res.late_real.get(key, 0), 0), names,
                    real.offered, f"count of those commands with submit_late_ms above {LATE_MS:g}",
                    f"{what}: offered commands of the sessions on the real server that were offered more than {LATE_MS / 1000:g} s late")
                if real.value is not None:
                    add(stem + "RealCmdMs", real.value, _ms(real.value), names, real.offered,
                        f"{q['real_sessions_rule']} over every offered command of the real sessions, pooled",
                        f"{what}: time of the first command after idle of the sessions on the real server, ms")
            ttft = [x for _, v in sorted(res.ttft[key].items()) for x in v]
            add(stem + "TtftRequests", len(ttft), naming.fmt_value(len(ttft), 0), names, len(ttft),
                "count of requests to the real server in the window", f"{what}: requests")
            if ttft:
                add(stem + "TtftNoToken", res.no_token[key], naming.fmt_value(res.no_token[key], 0), names, len(ttft),
                    f"count of requests with no token in {cfg['ttft_timeout_ms']} ms", f"{what}: requests with no token")
            every = all(res.ttft[key].get(r) for r in cfg["repeats"])  # panel B needs requests in every planned repeat
            if every and p95_or_none(ttft, cfg) is not None:
                add(stem + "TtftMs", p95_or_none(ttft, cfg), _ms(p95_or_none(ttft, cfg)), names, len(ttft),
                    f"p95 over the requests to the real server, pooled; no token counts as {cfg['ttft_timeout_ms']} ms",
                    f"{what}: time to first token, ms")
            offered_sessions = sum(c.sessions for c in cells.values())
            lost = sum(res.lost[key].values())
            if not res.no_row.get(key):  # the counters of every cell's result row; a cell with no row gives no share
                add(stem + "LostPct", 100.0 * lost / offered_sessions, naming.fmt_value(100.0 * lost / offered_sessions, 2), names,
                    offered_sessions, "100 * lost_sessions of the result rows / offered sessions, over the repeats",
                    f"{what}: sessions lost, %")
            for cause, n in ({} if res.no_row.get(key) else res.lost[key]).items():
                add(stem + "Lost" + naming.camel(cause) + "Pct", 100.0 * n / offered_sessions,
                    naming.fmt_value(100.0 * n / offered_sessions, 2), names, offered_sessions,
                    f"100 * sessions lost by {cause} / offered sessions", f"{what}: sessions lost by {cause}, %")
            for i, values in enumerate(res.idle[key]):
                token = "Idle" + naming.spell(str(cfg["idle_bins_ms"][i] // 1000))
                add(stem + token + "Commands", len(values), naming.fmt_value(len(values), 0), names, len(values),
                    f"count of offered commands with idle_before_ms from {cfg['idle_bins_ms'][i]}", f"{what}: commands of that bin")
                if p95_or_none(values, cfg) is not None:
                    add(stem + token + "Ms", p95_or_none(values, cfg), _ms(p95_or_none(values, cfg)), names, len(values),
                        "p95 over the offered commands of the bin, pooled", f"{what}: time of the first command, ms, that bin")
            for op, values in sorted(res.run_ms[key].items()):
                token = "Run" + naming.camel(op.lower())
                add(stem + token + "Commands", len(values), naming.fmt_value(len(values), 0), names, len(values),
                    f"count of first commands after idle with op {op} that ended ok", f"{what}: commands of that operation")
                add(stem + token + "PFiveZeroMs", quantile(values, 0.5), _ms(quantile(values, 0.5)), names, len(values),
                    "p50 of cmd_ms", f"{what}: the command's own run time, {op}, ms")
                if p95_or_none(values, cfg) is not None:
                    add(stem + token + "PNineFiveMs", p95_or_none(values, cfg), _ms(p95_or_none(values, cfg)), names, len(values),
                        "p95 of cmd_ms", f"{what}: the same, p95")
            ov = pooled([res.overlaps[c.name] for c in cells.values()])
            if not ov.why:
                add(stem + "KvReadSec", ov.kv_read_s, naming.fmt_value(ov.kv_read_s, 1), names, len(cells),
                    "sum of the sampler intervals in which the server's processes read from the drive", f"{what}: KV-read time, s")
                if ov.share_pct is not None:
                    add(stem + "OverlapPct", ov.share_pct, naming.fmt_value(ov.share_pct, 1), names, len(cells),
                        "100 * KV-read time with a write in flight / KV-read time", f"{what}: share of KV-read time with a write, %")
                if ov.request_share_pct is not None:
                    add(stem + "RequestOverlapPct", ov.request_share_pct, naming.fmt_value(ov.request_share_pct, 1), names,
                        len(ov.hit) + len(ov.clear), f"100 * requests with a write in flight in their first "
                        f"{cfg['overlap_window_ms']} ms / requests", f"{what}: share of requests that overlapped a write, %")
                for token, values, words in (("TtftOverlapMs", ov.hit, "that overlapped a write"), ("TtftClearMs", ov.clear, "that did not")):
                    if p95_or_none(values, cfg) is not None:
                        add(stem + token, p95_or_none(values, cfg), _ms(p95_or_none(values, cfg)), names, len(values),
                            "p95 time to first token of that group", f"{what}: time to first token of the requests {words}, ms")
            extras = [res.extras[c.name] for c in cells.values()]
            for name, token, scale, decimals, words in (("freeze_bytes", "FreezeGib", 2 ** 30, 2, "bytes of its freezes, GiB"),
                                                        ("snapshot_bytes", "SnapshotGib", 2 ** 30, 2, "bytes of its snapshots, GiB")):
                if any(name in e for e in extras):
                    total = sum(e.get(name, 0.0) for e in extras) / scale
                    add(stem + token, total, naming.fmt_value(total, decimals), names, len(cells), f"sum of {name} over the repeats",
                        f"{what}: {words}")
            for name, token, words in (("zswap_ratio", "ZswapRatio", "zswap: stored bytes over pool bytes, at the last sample"),
                                       ("ksm_sharing", "KsmSharing", "KSM: pages sharing over pages shared, at the last sample")):
                got = [e[name] for e in extras if name in e]
                if got:
                    add(stem + token, sum(got) / len(got), naming.fmt_value(sum(got) / len(got), 2), names, len(got),
                        f"mean of {name} over the repeats that hold it", f"{what}: {words}")
        for size in s.get("bursts", []):
            b, stem = res.bursts[(s["id"], size)], f"{s['token']}Burst{naming.spell(str(size))}"
            what = f"set-up {s['id']} ({s['label']}), {size} sessions return at one instant"
            add(stem + "Commands", len(b.values), naming.fmt_value(len(b.values), 0), "burst cells", len(b.values),
                "count of first commands of the bursts", f"{what}: commands")
            if b.values:
                add(stem + "WorstMs", max(b.values), _ms(max(b.values)), "burst cells", len(b.values), "max over the commands",
                    f"{what}: worst time of the first command, ms")
                add(stem + "FailedPct", 100.0 * b.bad / len(b.values), naming.fmt_value(100.0 * b.bad / len(b.values), 2),
                    "burst cells", len(b.values), "100 * failed or timed-out / commands", f"{what}: failed or timed out, %")
            if p95_or_none(b.values, cfg) is not None:
                add(stem + "PNineFiveMs", p95_or_none(b.values, cfg), _ms(p95_or_none(b.values, cfg)), "burst cells", len(b.values),
                    "p95 over the commands, pooled", f"{what}: p95 time of the first command, ms")
    real_n = res.real_sessions()
    if real_n is not None:
        add("HostRealSessions", real_n, naming.fmt_value(real_n, 0), "main cells", len(res.cells),
            "count of agents with a row of the real server, the same in every main cell", "sessions that use the local server")
    # The points whose repeats offer different counts of sessions, in words for the caption or the text that cites the
    # figure: at print size the span bar of panel A is too short to read.
    spans = session_spans(res)
    shared = "no" if spans else "yes"
    add("HostSessionsShared", shared, shared, "main cells", len(res.cells),
        "yes if the repeats of every point offer one count of sessions", "whether every point's repeats share one count")
    if spans:
        text = spans_text(res)
        add("HostSessionsSpans", text, text, "main cells", len(spans),
            "by level: the span of most set-ups, SessionsLow to SessionsHigh, and a set-up only where its span differs",
            "the levels whose repeats offer different counts")
    for token, key in (("FloorSessions", TAKEN["floor"]), ("NoRoomSessions", TAKEN["no_room"])):
        got = {c.meta[key] for c in res.cells if c.meta.get(key) is not None}
        if len(got) == 1:
            add("Host" + token, float(next(iter(got))), naming.fmt_value(float(next(iter(got))), 0), "every cell", len(res.cells),
                f"{key} of the cell files, one value", f"the host: {key}")
    # The 16-VM check of each launch, by plan and then by the file's name: values only from a check that is not void.
    # Every launch sets its own levels, so each file has its own macros and no macro pools two launches.
    for plan, (plan_token, words) in CHECK_PLANS.items():
        files = [c for c in res.checks if c.plan == plan]
        if len(files) > len(ORDINALS):
            raise E1Error(f"{len(files)} files of the 16-VM check of the plan {plan}: at most {len(ORDINALS)} have a name")
        add(f"HostCheck{plan_token}Files", len(files), str(len(files)), "the folder of runs", len(files),
            f"count of files one_host_{plan}_vm_check_*.json", f"the 16-VM check of {words}: files read")
        if not files:
            add(f"HostCheck{plan_token}State", "not read", "not read", "the folder of runs", 0,
                f"no file one_host_{plan}_vm_check_*.json under the folder of runs", f"the 16-VM check of {words}")
        for i, ck in enumerate(files):
            stem, about, src = f"HostCheck{plan_token}{ORDINALS[i]}", f"the 16-VM check of {words}, file {i + 1}", ck.name
            state = "void" if ck.why else "read"
            add(stem + "State", state, state, src, 0, "void if the file gives a reason in failed_because or lacks a reading, else read",
                about)
            if state != "read":
                continue
            for token, value, formula, what in (
                    ("KernelMibAtStart", ck.at_start, "reading_at_t0, kernel_mib_per_vm", "kernel memory of one VM at the fleet's t0, MiB"),
                    ("KernelMibAfterTools", ck.after_tools, "reading_after_tools, kernel_mib_per_vm",
                     "kernel memory of one VM after the sessions' guest commands, MiB: the reading that set the launch's levels"),
                    ("KernelMibUpperBound", ck.upper, "kernel_mib_per_vm_upper_bound",
                     "the plan's upper bound of the kernel memory of one VM, MiB"),
                    ("UpperBoundExtraMib", ck.extra, "upper_bound_extra_mib", "what the upper bound adds for one VM, MiB")):
                add(stem + token, value, naming.fmt_value(value, 3), src, ck.vms, formula, f"{about}: {what}")
            add(stem + "Vms", ck.vms, str(ck.vms), src, ck.vms, "vms", f"{about}: the VMs of the check")
            add(stem + "Reading", "after the guest commands", "after the guest commands", src, ck.vms,
                f"kernel_reading is {CHECK_SETS_LEVELS}", f"{about}: the reading that set the launch's levels")
            add(stem + "FloorSessions", ck.floor, naming.fmt_value(ck.floor, 0), src, ck.vms,
                f"{CELL_LIMIT_MB:g} MiB (the limit of the sandboxes in a cell) divided by the reading after the guest commands",
                f"{about}: the floor, in sessions")
            add(stem + "FloorSessionsAtUpperBound", CELL_LIMIT_MB / ck.upper, naming.fmt_value(CELL_LIMIT_MB / ck.upper, 0), src, ck.vms,
                f"{CELL_LIMIT_MB:g} MiB divided by the plan's upper bound", f"{about}: the floor at the plan's upper bound, in sessions")
            answers = ck.answers or "not written"
            add(stem + "AnswersFrom", answers, answers, src, ck.vms, f"{ANSWERS_KEY} of the file", f"{about}: where the LLM answers came from")
            for token, value, key in (("RealAgents", ck.real_agents, "real_agents"),
                                      ("StandinExitCode", ck.standin_exit_code, "standin_exit_code")):
                if value is not None:
                    add(stem + token, value, str(value), src, ck.vms, key, f"{about}: {key}")
            if ck.after_s is not None:
                add(stem + "AfterToolsSec", ck.after_s, naming.fmt_value(ck.after_s, 1), src, ck.vms,
                    "the stamp of the second reading less last_command_end_mono_ms, in s",
                    f"{about}: the second reading's time after the last command's end, s")
            for lv in cfg["levels"]:
                add(f"{stem}Level{lv['token']}Sessions", ck.levels[lv["name"]], naming.fmt_value(ck.levels[lv["name"]], 0), src, ck.vms,
                    "levels_from_this_value", f"{about}: sessions of the level {lv['name']}")
    for lv in cfg["levels"]:
        got = res.level_sessions(lv["name"])
        if got is not None:
            per, distinct = got
            what = f"the level {lv['name']}"
            add(f"Level{lv['token']}Runs", len(per), str(len(per)), "fleet files", len(per), "count of repeats with a fleet file",
                f"{what}: runs")
            add(f"Level{lv['token']}DistinctSessions", distinct, naming.fmt_value(distinct, 0), "fleet files", sum(per),
                "count of distinct session_ref over the runs' fleet files", f"{what}: separate trace sessions in all of its runs")
    sc = res.screen
    if sc is not None:
        for r in sc.rows:
            stem, what = "Screen" + naming.camel(r["name"]), f"the tuned screen, candidate {r['name']}"
            add(stem + "Offered", r["offered"], naming.fmt_value(r["offered"], 0), r["cell"], r["offered"],
                "count of offered first commands after idle", f"{what}: offered commands")
            if r["offered"]:
                add(stem + "FailedPct", 100 * r["failed_share"], naming.fmt_value(100 * r["failed_share"], 2), r["cell"], r["offered"],
                    "100 * failed or timed-out / offered", f"{what}: failed or timed out, %")
                add(stem + "CmdMs", r["p95_ms"], _ms(r["p95_ms"]), r["cell"], r["offered"], "p95 over the offered commands",
                    f"{what}: p95 time of the first command after idle, ms")
            if r["kernel_values"] is not None:
                add(stem + "KernelValues", r["kernel_values"], str(r["kernel_values"]), r["cell"], 1, f"{TAKEN['kernel_values']} of the cell file",
                    f"{what}: kernel values that the setting changes")
        if sc.choice is not None:
            add("ScreenWinner", sc.choice.winner, sc.choice.winner.replace("_", "\\_"), "screen cells", len(sc.rows),
                "tuned_screen.choose()", "the tuned line that the screen chose")
    d = res.decision
    add("RuleOutcome", d.outcome, d.outcome, "the decision rule", 0, "decide()", "the outcome of the decision rule for set-up 4")
    if d.acts:
        add("RuleActs", d.acts, d.acts, "the decision rule", 0, "decide()", "which part of set-up 4 acts")
    for name, value in sorted(d.numbers.items()):
        decimals = 2 if name in ("PreTtftRatio", "FailedPoints") else 0 if name in ("PreRequests", "PreOverlapped") else 1
        add("Rule" + name, value, naming.fmt_value(value, decimals), "the decision rule", 0, "decide()", f"the decision rule: {name}")
    if res.budget:
        bud = res.budget
        add("BudgetMerges", bud.merges, naming.fmt_value(bud.merges, 0), bud.cell, bud.merges, "count of merges with chunks or extents",
            "the merges that the wait-budget rule reads")
    if res.budget and res.budget.p95_s is not None:
        add("BudgetPNineFiveSec", bud.p95_s, naming.fmt_value(bud.p95_s, 1), bud.cell, bud.merges,
            "p95 over the merges of chunks * chunk_wait_ms / 1000 * share of time with a real request waiting for its first token",
            "the wait that the per-chunk rule can reach in one merge, s")
        add("BudgetWaitSharePct", 100 * bud.share, naming.fmt_value(100 * bud.share, 1), bud.cell, bud.merges,
            "100 * time with a real request waiting for its first token / window", "share of time with a waiting request, %")
        add("BudgetOn", "on" if bud.on else "off", "on" if bud.on else "off", bud.cell, bud.merges,
            f"on if the p95 is above {cfg['wait_budget']['limit_s']} s", "whether the rule turns the wait budget on")
    seen: set[str] = set()
    for n in out:
        if n["macro"] in seen or not n["macro"].isalpha():
            raise E1Error(f"{n['macro']}: a macro name has letters only and is used once")
        seen.add(n["macro"])
    return out


def render_tex(numbers_: list[dict[str, str]]) -> str:
    head = ("% Numbers of E1, returning agents on one GPU host. Made by `python3 -m analysis.e1_returns` from the cells of a run.\n"
            "% Do not edit: change the rows, and build again.\n")
    return head + "".join(f"\\newcommand{{\\{n['macro']}}}{{{n['printed']}}}% src={n['cells']}\n"
                          for n in sorted(numbers_, key=lambda n: n["macro"]))


# --- the report -----------------------------------------------------------------------------------------------------

def report(res: Result) -> str:
    cfg, out = res.cfg, []
    say = out.append
    say(f"E1, returning agents on one GPU host: {len(res.cells)} cells read.")
    say(f"A first command after idle: idle_before_ms of {cfg['after_idle_ms']} or more. A failed or timed-out command counts as "
        f"{cfg['command_timeout_ms']} ms. A request with no token counts as {cfg['ttft_timeout_ms']} ms.")
    rule, small = cfg["print_rule"], cfg["real_sessions_rule"]
    say(f"A p{round(100 * rule['quantile'])} prints with {rule['pooled']} offered commands pooled and {rule['each_repeat']} in each "
        f"repeat. The real sessions print a p{round(100 * small['quantile'])} with {small['pooled']} pooled and "
        f"{small['each_repeat']} in each repeat. Another p95 prints with {cfg['least_for_a_p95']} values.")
    say(f"Every percentile is the {PERCENTILE_RULE}: the smallest value with at least that share of the values at or below it. "
        "With a fleet file, the offered commands are the file's, from the window's start to "
        f"{cfg['command_timeout_ms'] // 1000} s before its horizon; one with no row failed. Only a level that prints can end a line.")
    if res.unplanned:
        say("Cells that the entry does not plan, not read: " + "; ".join(res.unplanned) + ".")
    for line in res.mismatch:
        say("Counters: " + line + ".")
    if res.verify_cells:
        say("A VERIFY answered not ok (a loss of sandbox state, printed apart): " + ", ".join(res.verify_cells) + ".")
    if res.verify_differs:
        say("The two sources of failed VERIFY checks disagree, and the larger count is taken, in: "
            + "; ".join(res.verify_differs) + ".")
    out.extend(rows_lines(res))
    say("")
    out.extend(check_lines(res))
    say("")
    say("The runs of each level. A repeat is a run on its own boot with its own draw of sessions. The draws come from one "
        "pool, so the runs of a level share sessions and are not separate fleets.")
    for lv in cfg["levels"]:
        got = res.level_sessions(lv["name"])
        if got is None:
            say(f"  level {lv['name']:<5}: no fleet file named")
            continue
        per, distinct = got
        say(f"  level {lv['name']:<5}: {len(per)} runs, sessions in each run's file {', '.join(map(str, per))}, separate sessions "
            f"in all of them {distinct}")
    say("")
    say("Panel A: time of the first command after idle (ms), every offered command, pooled over the repeats")
    for s in cfg["setups"]:
        for level in s["levels"]:
            key, p, real = (s["id"], level), res.points[(s["id"], level)], res.real_points[(s["id"], level)]
            head = f"  set-up {s['id']:<3} level {level:<5} sessions {_fmt(res.sessions(key), 0):>6}: "
            if not p.offered:
                say(head + "no rows" + void_text(res, key))
                continue
            per = ", ".join(f"{r}: {len(p.by_repeat.get(r, ()))}" for r in cfg["repeats"])
            text = (f"{_fmt(p.value)} ms (by repeat {', '.join(_fmt(p.repeat_value(r)) for r in cfg['repeats'])})"
                    if p.prints else f"no value ({p.why_not}{void_text(res, key)})")
            if p.past:
                text = "no value (after the line's end)"
            say(head + f"offered {p.offered} ({per}), failed or timed out {p.bad} = {_fmt(float(p.bad_share), 2)}%, "
                f"p{round(100 * p.rule['quantile'])} {text}, mark {p.mark}, sleeps left out {res.sleeps[key]}, never offered "
                f"{res.never_offered.get(key, 0)}, VERIFY failed {res.verify.get(key, 0)}, offered over {LATE_MS:g} ms late "
                f"{res.late.get(key, 0)} (by cell: "
                + ", ".join(f"{c.name} {res.late_by_cell.get(c.name, 0)}" for _, c in sorted(res.main.get(key, {}).items())) + ")"
                + (", too few to end the line" if p.mark == "few" and p.offered and p.bad_share >= Fraction(str(p.ends_pct)) else ""))
            per = res.session_counts(key)
            if len(set(per.values())) > 1:
                say("      the repeats offer different counts of sessions: " + ", ".join(f"repeat {r} {n}" for r, n in per.items())
                    + f"; the point's place is their median by the nearest rank, {res.sessions(key)}")
            say("      the answers came from: " + answers_text(res, list(res.main.get(key, {}).values())))
            half = res.second[key]
            if half is None:
                say("      the window's second half: not read, a cell file gives no window")
            else:
                say(f"      the window's second half: offered {half.offered}, p{round(100 * half.rule['quantile'])} "
                    + (f"{_fmt(half.value)} ms" if half.prints else f"no value ({half.why_not})"))
            plain = res.plain[key]
            if plain is None:
                say("      without the stand-in operations: not read, a cell names no fleet file")
            else:
                say(f"      without the stand-in operations ({res.stand_ins[key]} of {p.offered} offered = "
                    f"{_fmt(100.0 * res.stand_ins[key] / p.offered)}%): offered {plain.offered}, p{round(100 * plain.rule['quantile'])} "
                    + (f"{_fmt(plain.value)} ms" if plain.prints else f"no value ({plain.why_not})"))
            if real.offered:
                say(f"      the sessions on the real server: offered {real.offered}, failed or timed out {real.bad}, "
                    f"offered over {LATE_MS:g} ms late {res.late_real.get(key, 0)}, p{round(100 * real.rule['quantile'])} " + (f"{_fmt(real.value)} ms" if real.prints else f"no value ({real.why_not})"))
    say("")
    say("Panel B: p95 time to first token of the requests to the real server (ms). Panel C and the strip of lost sessions")
    for s in cfg["setups"]:
        for level in s["levels"]:
            key = (s["id"], level)
            cells = res.main.get(key, {})
            if not cells:
                continue
            ttft = [x for v in res.ttft[key].values() for x in v]
            sessions = sum(c.sessions for c in cells.values())
            if res.no_row.get(key):
                strip = f"lost sessions not read: no result row in {', '.join(res.no_row[key])}"
            else:
                lost = ", ".join(f"{cause} {n}" for cause, n in res.lost[key].items() if n) or "none"
                rc = res.counters.get(key, {})
                strip = (f"lost sessions {sum(res.lost[key].values())} of {sessions} ({lost}); result rows: "
                         + ", ".join(f"{name} {rc.get(name, 0)}" for name in ROW_COUNTERS))
            say(f"  set-up {s['id']:<3} level {level:<5}: requests {len(ttft)}, no token {res.no_token[key]}, p95 "
                f"{_fmt(p95_or_none(ttft, cfg))} ms; failed or timed out {_fmt(float(res.points[key].bad_share), 2)}% of the "
                f"offered first commands; {strip}")
    say("")
    say("The command's own run time by operation (ms), and the p95 of the first command by idle time before it")
    for s in cfg["setups"]:
        for level in s["levels"]:
            key = (s["id"], level)
            if not res.main.get(key):
                continue
            ops = "; ".join(f"{op} n {len(v)} p50 {_fmt(quantile(v, 0.5))} p95 {_fmt(p95_or_none(v, cfg))}"
                            for op, v in sorted(res.run_ms[key].items())) or "none"
            edges = cfg["idle_bins_ms"]
            bins = "; ".join(f"from {edges[i] // 1000} s n {len(v)} p95 {_fmt(p95_or_none(v, cfg))}" for i, v in enumerate(res.idle[key]))
            say(f"  set-up {s['id']:<3} level {level:<5}: {ops}")
            say(f"      by idle time: {bins}")
    say("")
    say(f"Bursts at the level {cfg['bursts']['level']}: sessions that return within {cfg['bursts']['within_ms']} ms of one instant")
    for (sid, size), b in sorted(res.bursts.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        note = " (no instants in the cell file: every offered command of the cell counts)" if b.all_commands else ""
        say(f"  {size:>2} at once, set-up {sid:<3}: " + (f"commands {len(b.values)}, p95 {_fmt(p95_or_none(b.values, cfg))} ms, worst "
            f"{_fmt(max(b.values))} ms, failed or timed out {b.bad}{note}" if b.values else "no rows"))
    say("")
    say(f"Overlap of writes with KV reads, each cell. A request overlaps a write that was in flight in its first "
        f"{cfg['overlap_window_ms']} ms.")
    for c in res.cells:
        ov, ex = res.overlaps[c.name], res.extras[c.name]
        more = "; ".join(f"{k} {_fmt(v, 2)}" for k, v in sorted(ex.items()))
        if ov.why:
            say(f"  {c.name}: no overlap, {ov.why}" + (f"; {more}" if more else ""))
            continue
        say(f"  {c.name}: KV-read time {_fmt(ov.kv_read_s)} s, with a write {_fmt(ov.share_pct)}%, requests "
            f"{len(ov.hit) + len(ov.clear)}, overlapped {_fmt(ov.request_share_pct)}%, p95 first token {_fmt(p95_or_none(ov.hit, cfg))} "
            f"ms with a write and {_fmt(p95_or_none(ov.clear, cfg))} ms without, writes {ov.writes}, freezes with no commit "
            f"{ov.uncommitted}" + (f"; {more}" if more else ""))
    say("")
    w = cfg["wait_budget"]
    if res.budget:
        bud = res.budget
        verdict = (f"p95 over the {bud.merges} merges of chunks x {w['chunk_wait_ms']} ms x that share = {_fmt(bud.p95_s)} s, "
                   f"against {w['limit_s']} s: the budget of {w['budget_ms']} ms is {'on' if bud.on else 'off'}."
                   if bud.p95_s is not None else
                   f"no p95: {bud.merges} merges, and the rule needs {w['min_merges']} or more.")
        say(f"The rule that turns the wait budget on, from the cell {bud.cell}: {bud.merges} merges, a real request waited for its "
            f"first token in {_fmt(100 * bud.share)}% of the time; " + verdict
            + (f" {bud.by_extents} merges have no chunk count: their extents stand in, a lower bound." if bud.by_extents else "")
            + (f" {bud.left_out} merges have neither and are left out." if bud.left_out else ""))
    else:
        say("The rule that turns the wait budget on: no precondition cell with merges and real requests.")
    say("")
    sc, absent = res.screen, [m for m in rows_without_cells(res) if m[1]]
    left_sc = [m for m in rows_without_cells(res, left_out=True) if m[1]]
    void_sc = [v for v in res.rows.void if v.kind == "screen"]
    void_line = ("  void screen candidates, not read: "
                 + "; ".join(f"{v.candidate or 'a candidate the file does not name'} ({v.tag}): {v.reason}" for v in void_sc) + ".")
    if sc is None:
        say("The tuned screen: no screen cell.")
        if void_sc:
            say(void_line)
        if absent:
            say(f"  screen candidates with an E1 row and no cell folder under the folder of runs: {missing_text(absent)}. "
                "Their values are not read.")
        if left_sc:
            say(f"  screen candidates left out by the launch kit: {missing_text(left_sc)}. Their values are not read.")
    else:
        say("The tuned screen, one cell for each candidate: failed or timed-out share, p95 of the first command, kernel values")
        for r in sc.rows:
            share = "none" if r["failed_share"] is None else f"{_fmt(100 * r['failed_share'], 2)}%"
            note = f" (under {cfg['least_for_a_p95']} commands)" if 0 < r["offered"] < cfg["least_for_a_p95"] else ""
            say(f"  {r['name']}: offered {r['offered']}, failed or timed out {r['bad']} = {share}, p95 {_fmt(r['p95_ms'])} ms{note}, "
                f"kernel values {'none' if r['kernel_values'] is None else r['kernel_values']} ({r['cell']})")
        if sc.choice is None:
            say(f"  no choice: {sc.why_not}")
        else:
            out.extend("  " + ln for ln in sc.choice.lines())
        if sc.recorded is not None:
            same = sc.choice is not None and sc.recorded == sc.choice.lines()
            say("  the run script's recorded lines: " + ("the same" if same else "DIFFERENT from the lines above:"))
            if not same:
                out.extend("    " + ln for ln in sc.recorded)
                if absent:
                    say("  of the recorded candidates, these have an E1 row and no cell folder here: "
                        + ", ".join(s for _, s in absent) + ".")
                if left_sc:
                    say("  of the recorded candidates, these were left out by the launch kit: "
                        + ", ".join(s for _, s in left_sc) + ".")
        if absent:
            say(f"  screen candidates with an E1 row and no cell folder under the folder of runs: {missing_text(absent)}. "
                "Their values are not read.")
        if left_sc:
            say(f"  screen candidates left out by the launch kit: {missing_text(left_sc)}. Their values are not read.")
        if void_sc:
            say(void_line)
    say("")
    out.extend(res.decision.lines)
    out.extend(packing_lines(res))  # after A's whole report: with no packing cell, A's report is as before
    return "\n".join(out) + "\n"


# --- the two files of the paper -------------------------------------------------------------------------------------

SUFFIXES = (("Sessions", "Sessions"), ("SessionsLow", "SessionsLow"), ("SessionsHigh", "SessionsHigh"), ("Mark", "Mark"), ("CmdMs", "CmdMs"), ("FailedPct", "FailedPct"), ("TtftMs", "TtftMs"),
            ("LostPct", "LostPct"), ("RealMark", "RealMark"), ("RealCmdMs", "RealCmdMs"))


def slots_text(cfg: dict) -> str:
    """The text of paper/e1-slots.tex: one alias for each cell that the entry plans. Names only."""
    lines = [
        "% e1-slots.tex: the alias file for E1 (returning agents on one GPU host), as",
        "% k1-slots.tex is for the first kit.",
        "%",
        "% Left: the name of a slot of the paper (a set-up at a level, or at a burst).",
        "% Right: the stem of the macro names that the analysis writes for it in",
        "% numbers_e1.tex (python3 -m analysis.e1_returns). The text and the figure",
        "% add the suffix of the value, one of the \\ksufRet... macros at the end of",
        "% this file or another suffix of that file. If a run names a cell in another",
        "% way, change its line here and nothing else.",
        "% Made by `python3 -m analysis.e1_returns --paper paper` from the entry",
        "% returns of analysis/contrasts.json. Do not edit: a test compares this file",
        "% with what the command writes.",
        "%",
        "% This file holds names only, and no value.",
        ""]
    for s in cfg["setups"]:
        lines.append(f"% Set-up {s['id']}: {s['label']}.")
        lines += [f"\\kalias{{Ret{s['token']}{level_of(cfg, lv)['token']}}}{{NumRet{s['token']}{level_of(cfg, lv)['token']}}}"
                  for lv in s["levels"]]
        lines += [f"\\kalias{{Ret{s['token']}Burst{naming.spell(str(n))}}}{{NumRet{s['token']}Burst{naming.spell(str(n))}}}"
                  for n in s.get("bursts", [])]
    lines += ["% The host, the decision rule for set-up 4, and the rule of the wait budget. HostSessionsSpans (only when",
              "% the repeats of a point differ) names those points with their lowest and highest counts, for the caption.",
              "\\kalias{RetHost}{NumRetHost}", "\\kalias{RetRule}{NumRetRule}", "\\kalias{RetBudget}{NumRetBudget}",
              "% The tuned screen: Screen<candidate> and ScreenWinner.", "\\kalias{RetScreen}{NumRetScreen}",
              "% The runs of a level: Level<level>Runs and Level<level>DistinctSessions.", "\\kalias{RetLevel}{NumRetLevel}", "",
              "% The suffixes that the figure reads."]
    lines += [f"\\newcommand{{\\ksufRet{name}}}{{{suffix}}}" for name, suffix in SUFFIXES]
    return "\n".join(lines) + "\n"


# The marks of the lines and of the two arms, and the dash of each line, in the order of the entry's set-ups.
SHAPES = ("a", "b", "c", "d", "e")
DASHES = ("solid", "densely dashed", "densely dotted", "dash dot", "loosely dashed")
ARM_SHAPES = ("f", "g")
X_TICKS = ((50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1,000"), (2000, "2,000"))


def figure_text(cfg: dict) -> str:
    """The text of paper/figures/returns.tikz. It holds no value of a run: every point is read from a macro."""
    lines_, arms = [s for s in cfg["setups"] if s.get("line")], [s for s in cfg["setups"] if s.get("arm")]
    if len(lines_) > len(SHAPES) or len(arms) > len(ARM_SHAPES):
        raise E1Error(f"the figure has marks for {len(SHAPES)} lines and {len(ARM_SHAPES)} arms")
    reps = [ORDINALS[i] for i in range(len(cfg["repeats"]))]
    ceiling, no_token = cfg["command_timeout_ms"], cfg["ttft_timeout_ms"]
    out = [
        "% E1, returning agents on one GPU host: four panels over one x axis.",
        "%   A  the time of the first command after idle (the pooled value of the",
        "%      analysis, with each repeat's own value as a short bar)",
        "%   B  the p95 time to first token of the requests to the real server",
        "%   C  the share of offered commands that failed or timed out",
        "%   D  the share of sessions that were lost",
        "% Every value comes from a macro of numbers_e1.tex at build time, through",
        "% the aliases of e1-slots.tex; this file holds no value of a run. With no",
        "% numbers file it draws the axes and no point.",
        "% Made by `python3 -m analysis.e1_returns --paper paper` from the entry",
        "% returns of analysis/contrasts.json. Do not edit: a test compares this file",
        "% with what the command writes.",
        "% A TikZ picture for one column. Read it with \\input inside the figure, on a",
        "% line that holds more than the \\input, so that check_sources.py does not",
        "% read the coordinates and tick labels below as numbers of the paper.",
        "% x is the count of offered sessions on a log scale. A filled mark is a",
        "% point, an open mark a point with more failed commands than the hollow",
        "% limit, a cross the end of a line. A grey mark is the value of the",
        "% sessions that use the local server.",
        "\\def\\retstripi#1,#2\\relax{#1\\ifx\\relax#2\\relax\\else\\retstripi#2\\relax\\fi}",
        "\\newcommand{\\retplain}[2]{\\expandafter\\expandafter\\expandafter\\retstripi\\csname\\kname{Ret#1}{#2}\\endcsname,\\relax}",
        "% The place of a slot on the x axis, and of one of its values in each panel, in cm.",
        "\\newcommand{\\retx}[1]{\\fpeval{3.6*(ln(\\retplain{#1}{\\ksufRetSessions})/ln(10)-1.6)}}",
        "\\newcommand{\\retxs}[2]{\\fpeval{3.6*(ln(\\retplain{#1}{#2})/ln(10)-1.6)}}",
        "\\newcommand{\\retya}[2]{\\fpeval{0.8*(ln(max(\\retplain{#1}{#2},10))/ln(10)-1)}}",
        "\\newcommand{\\retyb}[2]{\\fpeval{-2.9+0.6*(ln(max(\\retplain{#1}{#2},100))/ln(10)-2)}}",
        "\\newcommand{\\retyc}[2]{\\fpeval{-4.4+0.1*min(\\retplain{#1}{#2},10)}}",
        "\\newcommand{\\retyd}[2]{\\fpeval{-5.9+0.1*min(\\retplain{#1}{#2},10)}}",
        "% The marks: \\retshape<letter>{fill and colour}{place}.",
        "\\newcommand{\\retshapea}[2]{\\draw[#1,line width=0.5pt] #2 circle (1.5pt);}",
        "\\newcommand{\\retshapeb}[2]{\\draw[#1,line width=0.5pt] #2 ++(-1.4pt,-1.4pt) rectangle ++(2.8pt,2.8pt);}",
        "\\newcommand{\\retshapec}[2]{\\draw[#1,line width=0.5pt] #2 ++(0,2pt) -- ++(-1.8pt,-3.2pt) -- ++(3.6pt,0) -- cycle;}",
        "\\newcommand{\\retshaped}[2]{\\draw[#1,line width=0.5pt] #2 ++(0,2.1pt) -- ++(-2.1pt,-2.1pt) -- ++(2.1pt,-2.1pt) -- ++(2.1pt,2.1pt) -- cycle;}",
        "\\newcommand{\\retshapee}[2]{\\draw[#1,line width=0.5pt] #2 ++(0,-2pt) -- ++(-1.8pt,3.2pt) -- ++(3.6pt,0) -- cycle;}",
        "\\newcommand{\\retshapef}[2]{\\draw[line width=0.7pt] #2 ++(-2.2pt,0) -- ++(4.4pt,0) #2 ++(0,-2.2pt) -- ++(0,4.4pt);}",
        "\\newcommand{\\retshapeg}[2]{\\draw[fill=white,line width=0.5pt] #2 circle (2pt);\\fill #2 circle (0.6pt);}",
        "\\newcommand{\\retcross}[1]{\\draw[line width=0.7pt] #1 ++(-2pt,-2pt) -- ++(4pt,4pt) #1 ++(-2pt,2pt) -- ++(4pt,-4pt);}",
        "% \\retpoint{slot}{letter of the mark}{suffix of the mark}{suffix of the value}{fill of a point}:",
        "% the mark of panel A, by the code of the analysis: 1 filled, 2 open, 3 a cross.",
        "\\newcommand{\\retpoint}[5]{\\ifcsname\\kname{Ret#1}{#3}\\endcsname\\ifcsname\\kname{Ret#1}{#4}\\endcsname",
        "  \\ifcase\\csname\\kname{Ret#1}{#3}\\endcsname\\relax",
        "  \\or\\csname retshape#2\\endcsname{#5}{(\\retx{#1},\\retya{#1}{#4})}",
        "  \\or\\csname retshape#2\\endcsname{fill=white}{(\\retx{#1},\\retya{#1}{#4})}",
        "  \\or\\retcross{(\\retx{#1},\\retya{#1}{#4})}",
        "  \\fi\\fi\\fi}",
        "% \\retjoin{slot}{next slot}{dash}: the line of panel A from a point to the next, if both are drawn",
        "% and the line does not end at the first.",
        "\\newcommand{\\retjoin}[3]{\\ifcsname\\kname{Ret#1}{\\ksufRetCmdMs}\\endcsname\\ifcsname\\kname{Ret#2}{\\ksufRetCmdMs}\\endcsname",
        "  \\ifnum\\csname\\kname{Ret#1}{\\ksufRetMark}\\endcsname>0 \\ifnum\\csname\\kname{Ret#1}{\\ksufRetMark}\\endcsname<3",
        "  \\ifnum\\csname\\kname{Ret#2}{\\ksufRetMark}\\endcsname>0",
        "    \\draw[#3,black!70,line width=0.5pt] (\\retx{#1},\\retya{#1}{\\ksufRetCmdMs}) -- (\\retx{#2},\\retya{#2}{\\ksufRetCmdMs});",
        "  \\fi\\fi\\fi\\fi\\fi}",
        "% \\retbar{slot}{suffix}{suffix of its sessions}: one repeat's own value, a short bar at the repeat's own",
        "% count of sessions, at a point that is drawn.",
        "\\newcommand{\\retbar}[3]{\\ifcsname\\kname{Ret#1}{#2}\\endcsname\\ifcsname\\kname{Ret#1}{#3}\\endcsname",
        "  \\ifnum\\csname\\kname{Ret#1}{\\ksufRetMark}\\endcsname>0",
        "  \\draw[black!55,line width=0.4pt] (\\retxs{#1}{#3},\\retya{#1}{#2}) ++(-2.4pt,0) -- ++(4.8pt,0);\\fi\\fi\\fi}",
        "% \\retspan{slot}: the span of the repeats' counts of sessions, a horizontal bar through a point that is",
        "% drawn. With one count it has no length.",
        "\\newcommand{\\retspan}[1]{\\ifcsname\\kname{Ret#1}{\\ksufRetCmdMs}\\endcsname\\ifcsname\\kname{Ret#1}{\\ksufRetSessionsLow}\\endcsname",
        "  \\ifnum\\csname\\kname{Ret#1}{\\ksufRetMark}\\endcsname>0",
        "  \\draw[black!55,line width=0.4pt] (\\retxs{#1}{\\ksufRetSessionsLow},\\retya{#1}{\\ksufRetCmdMs}) --",
        "    (\\retxs{#1}{\\ksufRetSessionsHigh},\\retya{#1}{\\ksufRetCmdMs});\\fi\\fi\\fi}",
        "% \\retdot{slot}{letter of the mark}{suffix}{letter of the panel}: a filled mark of panels B to D.",
        "% \\retlink{slot}{next slot}{dash}{suffix}{letter of the panel}: the line between two of them.",
        "\\newcommand{\\retdot}[4]{\\ifcsname\\kname{Ret#1}{#3}\\endcsname",
        "  \\csname retshape#2\\endcsname{fill=black}{(\\retx{#1},\\csname rety#4\\endcsname{#1}{#3})}\\fi}",
        "\\newcommand{\\retlink}[5]{\\ifcsname\\kname{Ret#1}{#4}\\endcsname\\ifcsname\\kname{Ret#2}{#4}\\endcsname",
        "  \\draw[#3,black!70,line width=0.5pt] (\\retx{#1},\\csname rety#5\\endcsname{#1}{#4}) -- (\\retx{#2},\\csname rety#5\\endcsname{#2}{#4});\\fi\\fi}",
        "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\sffamily\\scriptsize]",
        "% the frames of the four panels",
        "\\draw[black!70] (0,3.3) -- (0,0) -- (6.2,0);",
        "\\draw[black!70] (0,-0.9) -- (0,-2.9) -- (6.2,-2.9);",
        "\\draw[black!70] (0,-3.4) -- (0,-4.4) -- (6.2,-4.4);",
        "\\draw[black!70] (0,-4.9) -- (0,-5.9) -- (6.2,-5.9);",
    ]
    for value, label in X_TICKS:
        x = f"{3.6 * (math.log10(value) - 1.6):.3f}"
        out.append(f"\\foreach \\y in {{0,-2.9,-4.4}} \\draw[black!70] ({x},\\y) -- ++(0,-2pt);")
        out.append(f"\\draw[black!70] ({x},-5.9) -- ++(0,-2pt) node[below,inner sep=2pt] {{{label}}};")
    out += [
        "% the label: the count of sessions on the local server comes from the cells, through a macro",
        "\\node at (3.1,-6.55) {Retained sandboxes\\ifcsname\\kname{RetHost}{RealSessions}\\endcsname; "
        "\\csname\\kname{RetHost}{RealSessions}\\endcsname\\ of them use the local server\\fi};",
        "% under the label: the points whose repeats ran different counts of sessions, in words (the span bar of",
        "% panel A is too short to read at print size). The caption can cite the same macro.",
        "\\ifcsname\\kname{RetHost}{SessionsSpans}\\endcsname",
        "  \\node[anchor=north,text width=7.2cm,align=center,font=\\scriptsize] at (3.1,-6.8) {The repeats ran different counts: "
        "\\csname\\kname{RetHost}{SessionsSpans}\\endcsname.};\\fi",
        "% panel A: 10 ms to 100,000 ms",
        "\\foreach \\y/\\l in {0/10,0.8/100,1.6/{1,000},2.4/{10,000}}",
        "  \\draw[black!70] (0,\\y) -- ++(-2pt,0) node[left,inner sep=2pt] {\\l};",
        f"\\draw[black!45,densely dotted] (0,{0.8 * (math.log10(ceiling) - 1):.3f}) -- (6.2,{0.8 * (math.log10(ceiling) - 1):.3f})"
        f" node[right,inner sep=1pt,black!70] {{{ceiling // 1000}\\,s}};",
        "\\node[rotate=90] at (-1.05,1.65) {First command (ms)};",
        "% panel B: 100 ms to the value of a request with no token",
        "\\foreach \\y/\\l in {-2.9/100,-2.3/{1,000},-1.7/{10,000}}",
        "  \\draw[black!70] (0,\\y) -- ++(-2pt,0) node[left,inner sep=2pt] {\\l};",
        f"\\draw[black!45,densely dotted] (0,{-2.9 + 0.6 * (math.log10(no_token) - 2):.3f}) -- (6.2,{-2.9 + 0.6 * (math.log10(no_token) - 2):.3f})"
        f" node[right,inner sep=1pt,black!70] {{{no_token // 1000}\\,s}};",
        "\\node[rotate=90] at (-1.05,-1.9) {First token (ms)};",
        "% panels C and D: 0 to 10 percent, and a value above 10 at the top",
        "% a tick with no label at the hollow limit, and a light line at the end of a line",
        "\\foreach \\b in {-4.4,-5.9} {",
        f"  \\foreach \\v/\\l in {{0/0,{cfg['line_ends_at_pct']}/{cfg['line_ends_at_pct']},10/10+}}",
        "    \\draw[black!70] (0,{\\b+0.1*\\v}) -- ++(-2pt,0) node[left,inner sep=2pt] {\\l};",
        f"  \\draw[black!70] (0,{{\\b+0.1*{cfg['hollow_above_pct']}}}) -- ++(-1.5pt,0);",
        f"  \\draw[black!30] (0,{{\\b+0.1*{cfg['line_ends_at_pct']}}}) -- (6.2,{{\\b+0.1*{cfg['line_ends_at_pct']}}});}}",
        "\\node[rotate=90] at (-1.05,-3.9) {Failed (\\%)};",
        "\\node[rotate=90] at (-1.05,-5.4) {Lost (\\%)};",
        "% the predicted floor, and the level at which kernel memory leaves no room for one more live VM",
        "\\ifcsname\\kname{RetHost}{FloorSessions}\\endcsname",
        "  \\draw[black!55,densely dashed] (\\fpeval{3.6*(ln(\\retplain{Host}{FloorSessions})/ln(10)-1.6)},-5.9) -- ++(0,9.2) node[above left,inner sep=1pt] {floor};\\fi",
        "\\ifcsname\\kname{RetHost}{NoRoomSessions}\\endcsname",
        "  \\draw[black!55,dotted,line width=0.7pt] (\\fpeval{3.6*(ln(\\retplain{Host}{NoRoomSessions})/ln(10)-1.6)},-5.9) -- ++(0,9.2)"
        " node[above right,inner sep=1pt] {no room};\\fi",
    ]
    for i, s in enumerate(lines_):
        slots = [s["token"] + level_of(cfg, lv["name"])["token"] for lv in cfg["levels"] if lv["name"] in s["levels"]]
        out.append(f"% set-up {s['id']}: {s['label']}")
        for a, b in zip(slots, slots[1:]):
            out.append(f"\\retjoin{{{a}}}{{{b}}}{{{DASHES[i]}}}")
            out += [f"\\retlink{{{a}}}{{{b}}}{{{DASHES[i]}}}{{\\ksufRet{suffix}}}{{{panel}}}"
                    for suffix, panel in (("TtftMs", "b"), ("FailedPct", "c"), ("LostPct", "d"))]
        for slot in slots:
            out.append(f"\\retspan{{{slot}}}")
            out += [f"\\retbar{{{slot}}}{{\\ksufRetCmdMs Rep{r}}}{{\\ksufRetSessions Rep{r}}}" for r in reps]
            out.append(f"\\retpoint{{{slot}}}{{{SHAPES[i]}}}{{\\ksufRetRealMark}}{{\\ksufRetRealCmdMs}}{{fill=black!35,draw=black!35}}")
            out.append(f"\\retpoint{{{slot}}}{{{SHAPES[i]}}}{{\\ksufRetMark}}{{\\ksufRetCmdMs}}{{fill=black}}")
            out += [f"\\retdot{{{slot}}}{{{SHAPES[i]}}}{{\\ksufRet{suffix}}}{{{panel}}}"
                    for suffix, panel in (("TtftMs", "b"), ("FailedPct", "c"), ("LostPct", "d"))]
    for i, s in enumerate(arms):
        out.append(f"% the arm {s['id']}: {s['label']}")
        out += [f"\\retpoint{{{s['token']}{level_of(cfg, lv)['token']}}}{{{ARM_SHAPES[i]}}}{{\\ksufRetMark}}{{\\ksufRetCmdMs}}{{fill=black}}"
                for lv in s["levels"]]
    out.append("% the legend")
    for i, s in enumerate(lines_ + arms):
        x, y = 0.15 + 3.5 * (i % 2), 4.75 - 0.3 * (i // 2)
        if i < len(lines_):
            out.append(f"\\draw[{DASHES[i]},black!70,line width=0.5pt] ({x:.2f},{y:.2f}) -- ++(16pt,0);")
            out.append(f"\\retshape{SHAPES[i]}{{fill=black}}{{({x:.2f},{y:.2f}) ++(8pt,0)}}")
        else:
            out.append(f"\\retshape{ARM_SHAPES[i - len(lines_)]}{{fill=black}}{{({x:.2f},{y:.2f}) ++(8pt,0)}}")
        out.append(f"\\node[anchor=west,inner sep=0pt] at ({x + 0.68:.2f},{y:.2f}) {{{s['legend']}}};")
    out += ["\\end{tikzpicture}", ""]
    return "\n".join(out)


def write_paper(folder: Path | str, cfg: dict) -> None:
    folder = Path(folder)
    (folder / "figures" / "returns.tikz").write_text(figure_text(cfg), encoding="utf-8")
    (folder / "e1-slots.tex").write_text(slots_text(cfg), encoding="utf-8")


A_FILES = ("numbers_e1.tex", "numbers_e1.csv", "e1_report.txt")  # A's files: written only from cells of A
PACKING_REPORT = "e1_packing_report.txt"  # the one file of a build with packing cells and no cell of A


def packing_report(res: Result) -> str:
    """The report of a build with no cell of A: the packing part alone, descriptive, under its own heading, after the
    lines of the rows that are not read."""
    return "\n".join([f"E1 packing cells only, descriptive: no cell of A was read, so {', '.join(A_FILES)} are not written "
                      "and no number of A is made.", *rows_lines(res), *packing_lines(res)[1:], ""])


def write(res: Result, out_dir: Path | str) -> list[dict[str, str]]:
    """Write the three files of A, or with no cell of A the packing report alone: A's files are then never opened, so
    an output folder that holds A's files keeps them. Each text goes through the leak rule first: on a finding nothing
    is written and the run stops, whatever names the folders of the cells have."""
    from copack_agents import leak_check  # the rule that every file of the paper's tree goes through

    out_dir = Path(out_dir)
    if res.cells:
        absent, planned = a_cells_absent(res)
        # Packing cells beside a part of A: the build of a packing export, which must not replace A's own build. The
        # output folder is looked at in this case alone.
        there = [name for name in A_FILES if absent and (res.packing or res.packing_void or res.packing_checks)
                 and (out_dir / name).exists()]
        if there:
            raise E1Error(f"the folder of runs holds packing cells beside a part of A ({absent} of A's {planned} planned cells "
                          f"are not there), and the output folder holds {', '.join(there)} already: no file is written or "
                          "changed. Give a fresh output folder")
        made = numbers(res)
        table = io.StringIO()
        w = csv.DictWriter(table, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(made, key=lambda n: n["macro"]))
        texts = dict(zip(A_FILES, (render_tex(made), table.getvalue(), report(res))))
    elif res.rows.void or res.checks:
        # A's void cells or A's 16-VM check with no cell of A: neither a build of A nor of the packing cells alone.
        raise E1Error("the folder of runs holds no cell of A, and holds void cells or a 16-VM check of A, so no file is "
                      "written. Give a folder with the cells of A, or one with the packing cells alone")
    else:  # main reads no folder that holds neither: it stops on no cell file, unless packing void cells are there
        made, texts = [], {PACKING_REPORT: packing_report(res)}
    pats = leak_check.load_leak_patterns()

    def refused(text: str) -> bool:
        try:
            leak_check.check_tree(text, pats, "line")
        except leak_check.LeakRuleError:
            return True
        return False

    for name, text in texts.items():
        for n, line in enumerate(text.splitlines(), start=1):
            if not refused(line):
                continue
            # No file is written, so the stop names what a person can find: the macro of the line (letters only), or
            # the report's line with each refused word taken out. Never the rule's own words, which hold its pattern.
            macro = line[len("\\newcommand{\\"):].split("}")[0] if line.startswith("\\newcommand{\\") else line.split(",")[0]
            if name in A_FILES[:2] and macro.isalpha():
                where = f"the line of the macro {macro} in {name}"
            else:
                shown = " ".join("(refused)" if refused(word) else word for word in line.split())
                where = f"line {n} of {name}" + ("" if refused(shown) else f", which reads: {shown}")
            raise E1Error(f"the leak rule refuses {where}, so no file is written. The refused words are most often the name of "
                          "a cell's folder: name the folder as the run script does, and build again")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    return made


TRACE_SWITCH = "E1_TRACE"  # the environment switch: 1 prints the trace of an error that the analysis does not handle
UNHANDLED_EXIT = 3  # the exit code of such an error; 2 is a stop on the run's files or the command, 130 an interrupt


def _file_name(e: OSError) -> str:
    """The file of a system's error for a stop line: its folder's name and its own, as the other stops name a cell's
    file. "a file" when the error names none, or names a descriptor."""
    name = os.fsdecode(e.filename) if isinstance(e.filename, bytes) else e.filename
    if not isinstance(name, (str, os.PathLike)) or not str(name):
        return "a file"
    path = Path(name)
    return f"{path.parent.name}/{path.name}" if path.parent.name else path.name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", help="the folder that holds the cells of E1")
    ap.add_argument("--out", help="the folder for numbers_e1.tex, numbers_e1.csv and e1_report.txt; with packing cells and "
                                  f"no cell of A, for {PACKING_REPORT} alone")
    ap.add_argument("--config", help="the config file with the entry returns (default: analysis/contrasts.json)")
    ap.add_argument("--paper", metavar="FOLDER", help="write figures/returns.tikz and e1-slots.tex into the paper's folder")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.paper:
            write_paper(args.paper, cfg)
            print("returns.tikz and e1-slots.tex written")
            return 0
        if not (args.runs and args.out):
            ap.error("--runs and --out are needed for a build")
        rows = read_rows(args.runs)
        # A packing folder whose cells are all void holds no cell file: its report names the void cells.
        voids_only = rows.packing_void and not any(Path(args.runs).rglob(TAKEN["cell_file"]))
        res = analyse([] if voids_only else read_runs(args.runs, cfg), cfg, read_checks(args.runs, cfg), rows.answers, rows,
                      read_checks(args.runs, cfg, packing=True))
        made = write(res, args.out)
        if not res.cells:
            print(packing_report(res), end="")
            print(f"{PACKING_REPORT}: the packing cells alone, from {len(res.packing)} cells; no cell of A, so A's files are "
                  "not written")
            return 0
        print(report(res), end="")
        print(f"numbers_e1.tex: {len(made)} macros from {len(res.cells)} cells")
        return 0
    except E1Error as e:
        # The stop line names files and folders of the run: it goes through the leak rule as a written file does.
        print("STOPPED: " + _leak_safe(str(e), "a stop whose words the leak rule refuses (they name a file or folder of the run); "
                                               "nothing was written"), file=sys.stderr)
        return 2
    except OSError as e:
        # Every other file that cannot be read or written: its name and the system's reason, never its path on the host.
        # An error with no file name prints "a file" in its place.
        print("STOPPED: " + _leak_safe(f"{_file_name(e)} cannot be read or written: {_why(e)}",
                                       "a file of the run cannot be read or written, and its name is one that the leak rule "
                                       "refuses"), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("STOPPED: interrupted; an output folder may hold some of its files", file=sys.stderr)
        return 130  # the shell's code for an interrupt
    except Exception as e:  # noqa: BLE001 - the last clause: whatever else goes wrong ends in one stop line, with no trace
        # Exit code 3, not 2: a 2 says "change the run's files or the command", and this is a fault of the analysis.
        print("STOPPED: " + _leak_safe(f"an error that the analysis does not handle ({type(e).__name__}). This is a fault of the "
                                       f"analysis, not of the run's files. Set {TRACE_SWITCH}=1 to print the trace",
                                       f"an error that the analysis does not handle. Set {TRACE_SWITCH}=1 to print the trace"),
              file=sys.stderr)
        if os.environ.get(TRACE_SWITCH) == "1":  # the trace holds paths of the host: only for a person who asks for it
            traceback.print_exc()
        return UNHANDLED_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
