"""E3, what a crash in the middle of a snapshot commit costs: the window under disk load, and what returns.

    python3 -m analysis.e3_recovery --runs <folder> --out <folder>
    python3 -m analysis.e3_recovery --paper paper

The first form reads every run folder of the load plan and every row file of the crash driver
under ``--runs`` and writes ``numbers_e3.tex`` (one ``\\newcommand`` for each macro,
``\\NumRec...``), ``numbers_e3.csv`` (for each macro its printed and its unrounded value, its
cells, its count of rows and its formula) and ``e3_report.txt``, which it also prints. The
second form writes the three tracked files of the paper, ``e3-slots.tex``,
``e3-window-table.tex`` and ``e3-outcomes-table.tex``. They hold names only: a table reads
every value from the macros at build time, and prints ``--`` where a macro is not there.

Every threshold, the cells and their tokens come from the entry ``recovery`` of
``analysis/contrasts.json``. The main build (``python3 -m analysis``) does not read that entry.
The rules below were written and tested on made-up rows before any run.

**Table 1, the window** (``analyse_window``). A run is one folder ``<cell>-run<N>`` with the
runner's ``cell.json`` and, below it, ``density-freezes.jsonl``, one line for each freeze. The
measure is ``exit_window_ms``: from the end of the VM's processes to the durable commit, over
the freezes that committed with exact stamps.

- A run counts only if the runner said so (``counts``: its load reached its set rate). A run
  of a cell with no load counts only if its command ended with 0 and was not cut.
- A run number above the cell's planned runs is refused, and so are run folders that do not
  all lie in one folder: a run of another launch is never pooled with this one's.
- When the runner ended a run's command, the freezes that had not ended before that stop are
  left out, as the cell report leaves them out.
- A run that counts and has no freeze is named, and it is not among the runs that count.
- A cell's freezes are those of its runs that count, pooled. With fewer than
  ``min_committed_pct`` of them committed the cell prints that share and no window.
- A quantile is the nearest rank: the value in place ``ceil(q * n)`` of the n values in
  their order, so every value that prints is the window of one freeze. A median prints with
  ``least_for_a_median`` values and a 95th percentile with ``least_for_a_p95``. The longest
  window prints beside them.
- The margin is the spread of the idle cell's run medians, the highest less the lowest, with
  at least ``min_idle_runs`` runs. A run is above the idle cell when its median is over the
  highest idle median by more than the margin. A cell prints its runs above as "k of n". A
  margin of 0 compares nothing.
- The table stops, and no cell gets a window, when a freeze of a cell with no load did not
  commit (in any of its runs, also one that does not count), or when a run of such a cell
  counts and has no freeze: the idle runs are then no baseline.
- A run's gate budget must be its cell's, in ``cell.json`` and in every freeze line. So runs
  with the helper as coded (budget 0) are never pooled with runs under a budget.

**Table 2, the outcomes of interrupted freezes** (``analyse_outcomes``). The rows are the
crash driver's: one for each trial and one for each agent of each trial. A cell is a kind of
interruption, a hook, a variant and a policy, and whether the new coordinator could report a
lost live period (below).

- A void trial counts nowhere. It is counted as void, by its reason. A void trial is printed
  by itself (VOID WITH A DEFECT) and fails its cell when its row says ``void_defect`` or
  ``defect`` true, names a failed check or holds outcomes, or when an agent row of it has a
  defect outcome or does not say void. Every trial row carries ``void_defect``.
- A trial that counts whose row has no boot id of the wake (``boot_id_wake`` empty) is
  taken when the wake's child died or was ended at its time limit. The report says that the
  boot of the wake is not known, and the trial's outcomes judge its cell. A reset or a
  reboot with no boot id of the wake whose ``wake_rc`` is 0 or null is refused: the child
  did not die, so the boot could not be read and no reset is proved. Every row of a reset
  or a reboot carries ``wake_rc``.
- A cell with trial rows and no trial that counts is named in the report, in a macro and
  under the paper's table.
- The plan of each folder is the driver's cell file beside its trial file (a trial file with
  no cell file is refused). A cell of the plan with fewer trial rows than planned trials (a
  plan that stopped part-way) is named with its counts in the report, in a macro and under
  the paper's table. The counts are per folder: one folder's rows do not fill another's gap.
- Agent rows of a trial that has no trial row are counted and named with their outcomes. A
  defect outcome among them fails the build's exit code.
- The target's outcomes are counts of trials. Each other role prints as "N in each of t".
- A defect outcome (mixed, too old, committed and then lost, no wake), a failed check, a
  control that did not give "new", and a process left after a trial are printed by
  themselves and mark the cell as failed. The cell's count of defects is the defect outcomes
  and the failed checks. A failed cell is named in the report, in a macro and under the
  paper's table, also when the table has no row for it.
- A row that an old driver wrote is refused: a fresh agent with a committed state under a
  policy other than default, a trial that counts whose ``rebooted`` does not fit its kind
  (with a boot id of the wake or with none), a trial row with ``standin_boot`` true and a
  planned id.
- The paper's table names what failed: a row that says fail has the cause in words in its
  last cell, its count of defects is not 0 when a defect, a failed check or a void trial with
  a defect failed it, and the paragraph under the table names each failed cell with what
  failed it and each cell that has a void trial with a defect.
- Two void reasons, or two load labels of one cell, that give one macro name are refused.
- ``effects_retry_failed`` and ``effects_torn_lines`` print for each cell. When either is
  above 0 the cell's doubles are a lower bound: they print as "at least n", the cell is named.
- Host resets (K4) and clean reboots (K5) are summed apart from the kills (K1 to K3). A clean
  reboot is a restart and no crash: it is in no count of crashes.
- Every trial row names the load that ran beside it (``load``; ``none`` is no load). The
  target's outcomes and the defects of a cell print by load, in the report and in macros. The
  cell's row of the table, the other roles, the losses, the sentences and the bounds are
  pooled over the loads: the plan asks for none of them by load.

**The setting that reports a lost live period.** Every trial row carries
``lost_period_marks``, true with the setting on. With it on, an agent row carries
``restart_loss`` (``live_period``, ``all_state`` or null). An old state with ``live_period`` counts as ``old_reported``, a fresh
one with ``all_state`` as ``fresh_reported``. A report where nothing was lost, of the wrong
kind, of an unknown kind or with the wrong generation is a false report: the trial's row must
count it as a failed check (``checks_failed.false_report``), which fails the cell, or the rows
are refused. Cells with the setting on are never pooled with cells with it off.

**The result sentences** are macros ``NumRecSent...``. The unit is the interruption (the
trial): "k of n" interruptions, with the agents behind them in a second macro
(``...Agents``, "a of b"). A sentence prints only when its n is at least
``sentences.least_count``. A bound on the rate of a defect prints for one kind of
interruption, only when every cell of the kind is ok, every control passed, and
``least_trials_for_a_bound`` trials of the kind have a target that was served.

**Refused, with nothing written.** A stamp in ns (a key that ends in ``_mono_ns``, a
``_mono_ms`` value of 1e11 or more) or below 0; a number of exactly 12 digits; a value that
must be true or false and is not; a count that is not a whole number; a window below 0; a
text that would go into an output and breaks the repository's leak rule. A refused build
removes the three output files of an earlier build.

Exit code: 0; 2 an input or the entry is refused; 3 a crash cell is failed, or agent rows
with no trial row hold a defect; 4 the window table is stopped (3 goes before 4).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from copack_agents import leak_check

from . import naming

CONFIG_FILE, CONFIG_KEY = Path(__file__).with_name("contrasts.json"), "recovery"
OUTPUT_FILES = ("numbers_e3.tex", "numbers_e3.csv", "e3_report.txt")
# FIXED: the runner's file of a run of the load plan (scripts/e3/run_cell.py), and the keys read from it.
RUN_CELL_FILE, RUN_CELL_SCHEMA = "cell.json", "copack-e3-cell/1"
RUN_FOLDER = re.compile(r"^(?P<cell>.+)-run(?P<run>[0-9]+)$")
RUN_KEYS = ("cell", "run", "counts", "command_rc", "timed_out", "merge_gate_budget_ms")
# FIXED: one line for each freeze (FCCoordinator.freeze_entries, written by the density harness with stamps in ms).
FREEZES_FILE, FREEZES_SCHEMA = "density-freezes.jsonl", "copack-density-freezes/1"
MEASURE = "exit_window_ms"
FREEZE_FLAGS = ("committed", "durable_exact", "exit_exact")
STOP_STAMPS = ("kill_mono_ms", "exit_mono_ms", "helper_start_mono_ms", "durable_mono_ms")
# The parts of a freeze that the plan asked for beside the window: suffix of the macro, key of the line, what it is.
PARTS = (("ScanMs", "scan_ms", "the helper's scan, with its waits at the gate, ms"),
         ("PrepareSyncMs", "prepare_sync_ms", "the helper's syncs before the commit, ms"),
         ("CommitMs", "commit_ms", "the commit itself, ms"),
         ("FreezeMs", "freeze_wall_ms", "the whole freeze, ms"),
         ("GateWaits", "io_gate_yields", "the helper's waits at the gate"),
         ("SlotMib", "slot_bytes_at_kill", "MiB that the diff slot held at the kill"))
MIB = 1048576  # the slot's bytes print as MiB with two decimals, in the macro and in the CSV's value
# The defect outcomes in words with no bracket and no comma, for the cause of a failed cell in the paper's table.
CAUSE_WORDS = {"committed_lost": "committed then lost", "too_old": "too old", "mixed": "mixed", "no_wake": "no wake"}
# FIXED: the crash driver's rows (benchmarks/e3_crash.py). A test compares these names with the driver's.
TRIALS_FILE, TRIAL_SCHEMA = "e3-crash-trials.jsonl", "copack-e3-crash-trial/1"
AGENTS_FILE, AGENT_SCHEMA = "e3-crash-agents.jsonl", "copack-e3-crash-agent/1"
# FIXED: the driver's cell table, written after every trial row, with a row for every cell of the plan
CELLS_FILE, CELL_SCHEMA, CELL_KEYS = "e3-crash-cells.jsonl", "copack-e3-crash-cell/1", ("cell", "trials_planned")
KINDS, EXTERNAL_KINDS = ("none", "K1", "K2", "K3", "K4", "K5"), ("K4", "K5")
HOOKS, VARIANTS, POLICIES = ("P1", "P2", "PC", "P3"), ("cont", "kill"), ("adopt", "default")
ROLES = ("target", "frozen", "recent", "live")
NO_WAKE, STANDIN_BOOT, FRESH_REPORTED = "no_wake", "standin_boot", "fresh_reported"
OUTCOMES = ("new", "new_flagged", "old_reported", "old_silent", "committed_lost", "fresh", FRESH_REPORTED, "too_old", "mixed",
            "refused", "wake_timeout", NO_WAKE)
DEFECTS = ("committed_lost", "too_old", "mixed", NO_WAKE)
NOT_SERVED = ("refused", "wake_timeout")  # no_wake is never folded into these
PRINTED = {"new": "new", "new_flagged": "new, but flagged", "old_reported": "old, reported", "old_silent": "old, silent",
           "committed_lost": "committed, then lost (defect)", "fresh": "fresh", FRESH_REPORTED: "fresh, reported",
           "too_old": "too old (defect)", "mixed": "mixed (defect)", "refused": "refused",
           "wake_timeout": "wake ran out of time", NO_WAKE: "no wake (defect)"}
EFFECT_KEYS = ("effects_ahead", "effects_doubles", "effects_doubles_after_rollback", "effects_doubles_after_no_answer",
               "effects_doubles_other", "effects_no_answer")
BOUND_KEYS = ("effects_retry_failed", "effects_torn_lines")  # above 0: the cell's doubles are a lower bound
TRIAL_FLAGS, TRIAL_COUNTS = ("void", "control", "control_ok", "rebooted"), ("n_frozen", "n_live", "leftover_after", *EFFECT_KEYS, *BOUND_KEYS)
TRIAL_KEYS = ("run_id", "exp", "trial_id", "kind", "hook", "variant", "policy", "void_why", "outcomes", "checks_failed",
              "lost_period_marks", "load", "boot_id_wake", "void_defect", *TRIAL_FLAGS, *TRIAL_COUNTS)
VOID_DEFECT = "void_defect"  # FIXED: in every trial row; true in the row of a void trial whose files show a defect
# FIXED: in every row of an external kind: how the wake's child ended (an exit code, time_limit, or null with no child)
WAKE_RC, WAKE_LIMIT = "wake_rc", "time_limit"
LOAD = re.compile(r"[a-z0-9_]{1,16}")  # FIXED: the label of the load beside a run of the driver; none is no load
AGENT_KEYS = ("run_id", "trial_id", "void", "agent", "role", "outcome", "flagged", "effect_top", "var_n", "mark_committed")
DRY_IDS = ("DRY", "OLD")  # experiment ids of rows that are not of a planned launch
# FIXED by the driver (benchmarks/e3_crash.py): the setting that lets a new coordinator report a lost live period.
MARKS_KEY, RESTART_LOSS, LOSS_GEN, FALSE_REPORT = "lost_period_marks", "restart_loss", "restart_loss_gen", "false_report"
LOSS_KINDS = ("live_period", "all_state")
WHOLE = ("new", "new_flagged", "old_reported", "old_silent")  # the new generation, or the last committed one
PERIOD_LOST, STATE_LOST = ("old_reported", "old_silent"), (FRESH_REPORTED, "fresh")
REPORTED = ("old_reported", FRESH_REPORTED)  # every other loss is silent
WENT_BACK = ("old_reported", "old_silent", "committed_lost", "fresh", FRESH_REPORTED, "too_old")
ALWAYS = ("new", "old_reported", "old_silent", "fresh", FRESH_REPORTED)  # outcomes of a bystander role that always have a macro
NUMBERS_COLUMNS = ("macro", "printed", "value", "cells", "rows", "formula", "what")
NS_AS_MS = 1e11  # a _mono_ms value from here on is over three years of uptime in ms, and 100 s in ns
NAME = re.compile(r"[A-Za-z0-9_]{1,40}")  # a void reason, an experiment id
TRIAL_ID = re.compile(r"[A-Za-z0-9_.-]{1,40}")
_CONFIG_KEYS = {"about", "window", "outcomes", "sentences"}
_WINDOW_KEYS = {"idle_cell", "min_idle_runs", "min_committed_pct", "least_for_a_median", "least_for_a_p95", "cells"}
_CELL_KEYS = {"id", "token", "label", "load", "budget_ms", "runs"}
_OUTCOME_KEYS = {"tokens", "rows"}
_TOKEN_KEYS = {"kinds", "hooks", "variants", "policies", "marks"}
_SENTENCE_KEYS = {"least_count", "least_count_why", "least_trials_for_a_bound", "bound_level_pct"}


class E3Error(ValueError):
    """The entry or an input does not give a number its value. Nothing is written."""


# --- the entry of the config ----------------------------------------------------------------------------------------

def load_config(path: Path | str | None = None) -> dict:
    """The entry ``recovery`` of the config file, checked."""
    path = Path(path) if path else CONFIG_FILE
    try:
        cfg = json.loads(path.read_text(encoding="utf-8")).get(CONFIG_KEY)
    except (OSError, ValueError) as e:
        raise E3Error(f"the config {path.name} cannot be read: {e}") from None
    check_config(cfg)
    return cfg


def _whole(value: object, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def check_config(cfg: object) -> None:
    if not isinstance(cfg, dict) or set(cfg) != _CONFIG_KEYS:
        raise E3Error(f"the entry {CONFIG_KEY} of the config takes exactly the keys {sorted(_CONFIG_KEYS)}")
    w, o, s = cfg["window"], cfg["outcomes"], cfg["sentences"]
    if set(w) != _WINDOW_KEYS or set(o) != _OUTCOME_KEYS or set(s) != _SENTENCE_KEYS or set(o["tokens"]) != _TOKEN_KEYS:
        raise E3Error(f"{CONFIG_KEY}: window takes {sorted(_WINDOW_KEYS)}, outcomes {sorted(_OUTCOME_KEYS)} with tokens "
                      f"{sorted(_TOKEN_KEYS)}, and sentences {sorted(_SENTENCE_KEYS)}")
    for c in w["cells"]:
        if set(c) != _CELL_KEYS or not _whole(c["runs"], 1) or not _whole(c["budget_ms"], 0):
            raise E3Error(f"{CONFIG_KEY}.window: a cell takes exactly the keys {sorted(_CELL_KEYS)}, with whole numbers")
    ids = [c["id"] for c in w["cells"]]
    t = o["tokens"]
    tokens = [c["token"] for c in w["cells"]]
    words = [*t["kinds"].values(), *t["hooks"].values(), *t["variants"].values(), *t["policies"].values(), t["marks"]]
    if len(set(ids)) != len(ids) or len(set(tokens)) != len(tokens) or len(set(words)) != len(words):
        raise E3Error(f"{CONFIG_KEY}: a cell id and a token are used once")
    if not all(isinstance(x, str) and x.isalpha() and x.isascii() for x in tokens + words):
        raise E3Error(f"{CONFIG_KEY}: a token has letters only")
    if (tuple(t["kinds"]), tuple(t["hooks"]), tuple(t["variants"]), tuple(t["policies"])) != (KINDS, HOOKS, VARIANTS, POLICIES):
        raise E3Error(f"{CONFIG_KEY}.outcomes.tokens names every kind, hook, variant and policy of the driver, in its order")
    idle = [c for c in w["cells"] if c["id"] == w["idle_cell"]]
    if not idle or idle[0]["load"] != "none":
        raise E3Error(f"{CONFIG_KEY}.window.idle_cell names a cell of the entry that has no load")
    if not (_whole(w["min_idle_runs"], 2) and _whole(w["least_for_a_median"], 1) and _whole(w["least_for_a_p95"], 1)
            and isinstance(w["min_committed_pct"], (int, float)) and 0 < w["min_committed_pct"] <= 100):
        raise E3Error(f"{CONFIG_KEY}.window: min_idle_runs is 2 or more, the least counts are 1 or more, and "
                      "min_committed_pct is above 0 and at most 100")
    if not (_whole(s["least_count"], 1) and _whole(s["least_trials_for_a_bound"], 1) and 0 < s["bound_level_pct"] < 100
            and s["least_count_why"]):
        raise E3Error(f"{CONFIG_KEY}.sentences: the least counts are 1 or more, the level is between 0 and 100, "
                      "and the reason is given")
    seen = set()
    for r in o["rows"]:
        if set(r) != {"cell", "marks", "label"} or not isinstance(r["marks"], bool):
            raise E3Error(f"{CONFIG_KEY}.outcomes: a row takes exactly the keys cell, marks and label")
        key = (*parse_cell(r["cell"]), r["marks"])
        if key in seen:
            raise E3Error(f"{CONFIG_KEY}.outcomes: the row {r['cell']} is there twice")
        seen.add(key)


def parse_cell(text: str) -> tuple[str, str, str, str]:
    """``K2.P2.cont.adopt`` gives its kind, hook, variant and policy, as the driver writes a cell."""
    words = text.split(".")
    kind, hook, variant, policy = words[0], "", "", ""
    for word in words[1:]:
        if word in HOOKS and not hook:
            hook = word
        elif word in VARIANTS and not variant:
            variant = word
        elif word in POLICIES and not policy:
            policy = word
        else:
            raise E3Error(f"the cell {text!r}: {word!r} is not a hook, a variant or a policy, or it is there twice")
    if kind not in KINDS or (kind == "none") != (not hook):
        raise E3Error(f"the cell {text!r}: the kind is one of {', '.join(KINDS)}, and only none has no hook")
    if (kind in ("none", "K1")) != (not policy):
        raise E3Error(f"the cell {text!r}: none and K1 take no policy (the same coordinator wakes), and every other kind needs one")
    return kind, hook, variant, policy


def cell_text(key: tuple) -> str:
    return ".".join(w for w in key[:4] if w)


def cell_name(key: tuple) -> str:
    return cell_text(key) + (" (setting on)" if key[4] else "")


def cell_token(cfg: dict, key: tuple) -> str:
    t = cfg["outcomes"]["tokens"]
    kind, hook, variant, policy, marks = key
    return (t["kinds"][kind] + t["hooks"].get(hook, "") + t["variants"].get(variant, "") + t["policies"].get(policy, "")
            + (t["marks"] if marks else ""))


def is_control(kind: str, hook: str, policy: str) -> bool:
    """A trial whose target must give the new generation (the driver's rule)."""
    return kind == "none" or (hook == "P3" and (kind == "K1" or policy == "adopt"))


# --- reading --------------------------------------------------------------------------------------------------------

def guard(obj: object, where: str) -> None:
    """Refuse a stamp in ns or below 0, and a number of exactly 12 digits, anywhere in a record."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).endswith("_mono_ns"):
                raise E3Error(f"{where}: the stamp {k} is in ns; files hold stamps in ms under keys that end in _mono_ms")
            if str(k).endswith("_mono_ms"):
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                    raise E3Error(f"{where}: {k} is not a number")
                if v is not None and math.isfinite(v) and (v < 0 or v >= NS_AS_MS):
                    raise E3Error(f"{where}: {k} is {v!r}; a stamp in ms is not below 0 and does not reach 1e11 (a stamp in ns does)")
            guard(v, f"{where}: {k}")
    elif isinstance(obj, list):
        for v in obj:
            guard(v, where)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if not math.isfinite(obj):
            raise E3Error(f"{where} is not a finite number")
        if 10 ** 11 <= abs(int(obj)) < 10 ** 12:
            raise E3Error(f"{where} is a number of exactly 12 digits ({int(obj)}); no time in ms and no count of E3 "
                          "has 12 digits, a stamp in ns has")


def clean_text(text: object, where: str) -> str:
    """A text that goes into an output as it is. It must pass the repository's leak rule."""
    if not isinstance(text, str):
        raise E3Error(f"{where} is {text!r}, not a text")
    try:
        leak_check.check_row({"text": text})
    except leak_check.LeakRuleError:
        raise E3Error(f"{where} breaks the leak rule (a path, an address, a number of 12 digits or a control character); "
                      "it would go into the report") from None
    return text


def _jsonl(path: Path, root: Path, cut_last_ok: bool = False) -> tuple[list[tuple[str, dict]], int]:
    """The JSON objects of a file with the place of each, and 1 if a cut last line was skipped."""
    rows: list[tuple[str, dict]] = []
    lines = [(n, ln) for n, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if ln.strip()]
    for i, (n, line) in enumerate(lines):
        where = f"{path.relative_to(root)}:{n}"
        try:
            row = json.loads(line)
        except ValueError:
            if cut_last_ok and i == len(lines) - 1:
                return rows, 1  # the writer's last line, cut by an interruption
            raise E3Error(f"{where}: not a JSON line") from None
        if not isinstance(row, dict):
            raise E3Error(f"{where}: not a JSON object")
        guard(row, where)
        rows.append((where, row))
    return rows, 0


def _number(row: dict, key: str, where: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise E3Error(f"{where}: {key} is {value!r}, not a number")
    return float(value)


def _flag(row: dict, key: str, where: str) -> bool:
    value = row.get(key)
    if not isinstance(value, bool):
        raise E3Error(f"{where}: {key} is {value!r}, not true or false")
    return value


def _count(value: object, name: str, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise E3Error(f"{where}: {name} is {value!r}, not a count")
    return value


@dataclass
class Run:
    """One run of a cell of the load plan."""
    cell: str
    run: int
    folder: str
    counts: bool
    why: str
    entries: list[dict]
    other_schema: int = 0
    left_out: int = 0
    cut: int = 0

    @property
    def not_committed(self) -> int:
        return sum(1 for e in self.entries if not e["committed"])

    @property
    def timed(self) -> list[dict]:
        """The freezes that committed, with both of their stamps exact."""
        return [e for e in self.entries if e["committed"] and e["durable_exact"] and e["exit_exact"]]

    @property
    def values(self) -> list[float]:
        return [float(e[MEASURE]) for e in self.timed]


def before_stop(entries: list[dict], stop_ms: float) -> tuple[list[dict], int]:
    """The freezes that had ended before the runner's stop of the command (the rule of the cell report)."""
    if not stop_ms or not entries:
        return entries, 0
    last = max(entries, key=lambda e: e.get("seq") or 0)
    kept = [e for e in entries if not any((e.get(k) or 0) > stop_ms for k in STOP_STAMPS)
            and not (e is last and not e["committed"])]
    return kept, len(entries) - len(kept)


def read_load_runs(root: Path | str, cfg: dict) -> tuple[list[Run], list[str]]:
    """The runs of the load plan under a folder, and the folders with a cell file that are not a run."""
    root = Path(root)
    specs = {c["id"]: c for c in cfg["window"]["cells"]}
    runs: list[Run] = []
    ignored: list[str] = []
    seen: set[tuple[str, int]] = set()
    parents: set[Path] = set()
    for cell_file in sorted(root.rglob(RUN_CELL_FILE)):
        where = str(cell_file.relative_to(root))
        try:
            meta = json.loads(cell_file.read_text(encoding="utf-8"))
        except ValueError:
            raise E3Error(f"{where}: not JSON") from None
        if not isinstance(meta, dict) or meta.get("schema") != RUN_CELL_SCHEMA:
            continue  # the cell file of another experiment
        guard(meta, where)
        named = RUN_FOLDER.match(cell_file.parent.name)
        if not named or (named["cell"], int(named["run"])) != (meta.get("cell"), meta.get("run")):
            ignored.append(str(cell_file.parent.relative_to(root)))  # a kept copy, as the cell report says
            continue
        lacks = [k for k in RUN_KEYS if k not in meta]
        if lacks:
            raise E3Error(f"{where}: no key {', '.join(lacks)}")
        spec = specs.get(meta["cell"])
        if spec is None:
            raise E3Error(f"{where}: the cell {meta['cell']!r} is not a cell of the entry {CONFIG_KEY}")
        number = _count(meta["run"], "run", where)
        if not 1 <= number <= spec["runs"]:
            raise E3Error(f"{where}: the run {number} of {meta['cell']} is not one of the cell's {spec['runs']} planned run(s); "
                          "a run of another launch is never pooled with this one's")
        if (meta["cell"], number) in seen:
            raise E3Error(f"{where}: the run {number} of {meta['cell']} is there twice")
        seen.add((meta["cell"], number))
        parents.add(cell_file.parent.parent)
        if _number(meta, "merge_gate_budget_ms", where) != spec["budget_ms"]:
            raise E3Error(f"{where}: the run's gate budget is {meta['merge_gate_budget_ms']!r} ms and the cell's is "
                          f"{spec['budget_ms']} ms; runs with and without a budget are never pooled")
        counts, timed_out = _flag(meta, "counts", where), _flag(meta, "timed_out", where)
        code = meta["command_rc"]
        if code is not None and (isinstance(code, bool) or not isinstance(code, int)):
            raise E3Error(f"{where}: command_rc is {code!r}, not a whole number or null")
        why = clean_text(meta.get("counts_why", ""), f"{where}: counts_why")
        entries: list[dict] = []
        other = cut = 0
        for path in sorted(cell_file.parent.rglob(FREEZES_FILE)):
            lines, was_cut = _jsonl(path, root, cut_last_ok=True)
            cut += was_cut
            for at, entry in lines:
                if entry.get("schema") != FREEZES_SCHEMA:
                    other += 1
                    continue
                for key in (MEASURE, "seq", "loss_window_ms", *STOP_STAMPS, *(k for _, k, _ in PARTS)):
                    _number(entry, key, at)
                for key in FREEZE_FLAGS:
                    _flag(entry, key, at)
                if _number(entry, "gate_budget_ms", at) != spec["budget_ms"]:
                    raise E3Error(f"{at}: the freeze ran with a gate budget of {entry.get('gate_budget_ms')!r} ms and "
                                  f"the cell's is {spec['budget_ms']} ms; freezes with and without a budget are never pooled")
                window = entry.get(MEASURE)
                if window is not None and window < 0:
                    raise E3Error(f"{at}: {MEASURE} is {window!r}, below 0: the commit is not before the exit")
                if window is None and entry["committed"] and entry["durable_exact"] and entry["exit_exact"]:
                    raise E3Error(f"{at}: the freeze committed with exact stamps and has no {MEASURE}")
                entries.append(entry)
        entries, left_out = before_stop(entries, _number(meta, "command_stop_mono_ms", where) or 0.0)
        if counts and spec["load"] == "none" and (code != 0 or timed_out):
            counts, why = False, "a run with no load counts only when its command ended with 0 and was not cut"
        runs.append(Run(meta["cell"], number, cell_file.parent.name, counts, why, entries, other, left_out, cut))
    if len(parents) > 1:
        raise E3Error("the run folders lie in more than one folder (" + ", ".join(sorted(
            "the folder itself" if p == root else str(p.relative_to(root)) for p in parents)) + "); the runs of one launch lie in one "
            "folder, and a run of another launch is never pooled with them")
    return runs, ignored


@dataclass
class Trial:
    """One trial of the crash plan that counts, with its agents' outcomes as this analysis counts them."""
    row: dict
    marks: bool
    agents: list[dict]  # role, outcome (after the restart report), how (flag or mark, for a reported loss), ahead (steps)

    @property
    def key(self) -> tuple:
        r = self.row
        return (r["kind"], r["hook"], r["variant"], r["policy"], self.marks)

    @property
    def target(self) -> str:
        return next(a["outcome"] for a in self.agents if a["role"] == "target")


@dataclass
class Crash:
    """What the crash driver's rows hold."""
    trials: list[Trial] = field(default_factory=list)
    void: list[dict] = field(default_factory=list)  # the rows of void trials; "_defect" says what a void row carries
    orphans: list[dict] = field(default_factory=list)  # agent rows of a trial with no trial row: trial_id, rows, outcomes, defects
    # cells of a folder's plan with fewer trial rows than planned trials: file, key, planned, ran (counted per folder)
    not_run: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    exp: str = ""


def false_report(agent: dict, where: str) -> str:
    """Why an agent's restart report is a false one by the driver's contract, or '' when it is none."""
    outcome, loss = agent["outcome"], agent.get(RESTART_LOSS)
    if loss is None:
        return ""
    if loss not in LOSS_KINDS:
        return "a kind that is not one of " + ", ".join(LOSS_KINDS)
    if outcome in ("new", "new_flagged"):
        return "a report where nothing was lost"
    if loss == "live_period" and outcome in STATE_LOST:
        return "live_period on a fresh state"
    if loss == "all_state" and outcome in PERIOD_LOST:
        return "all_state on an old state"
    gen = agent.get(LOSS_GEN)
    if gen is not None and outcome in PERIOD_LOST + STATE_LOST:
        _count(gen, LOSS_GEN, where)
        back = agent.get("snapshot_gen")
        if (loss == "all_state" and gen != 0) or (loss == "live_period" and isinstance(back, int) and gen != back):
            return "a generation that is not the one that came back"
    return ""


def _counted_outcome(agent: dict, marks: bool, told_false: int, where: str) -> tuple[str, str]:
    """An agent's outcome with the restart report taken in, and how a reported loss was reported."""
    outcome, loss = agent["outcome"], agent.get(RESTART_LOSS)
    if outcome not in OUTCOMES:
        raise E3Error(f"{where}: the outcome {outcome!r} is not one of {', '.join(OUTCOMES)}")
    if not marks and (loss is not None or outcome == FRESH_REPORTED):
        raise E3Error(f"{where}: the row reports a loss after a restart, and its trial's row does not say that the "
                      f"setting is on ({MARKS_KEY})")
    wrong = false_report(agent, where)
    if wrong:
        if not told_false:
            raise E3Error(f"{where}: the agent's {RESTART_LOSS} is a false report ({wrong}), and the trial's row counts no "
                          f"failed check {FALSE_REPORT}; the rows do not agree")
        return outcome, ("flag" if outcome in REPORTED else "")  # under its driver outcome; the failed check fails the cell
    if outcome == FRESH_REPORTED and loss is None:
        raise E3Error(f"{where}: the outcome is {FRESH_REPORTED}, and the row has no {RESTART_LOSS}")
    if loss == "live_period" and outcome == "old_silent":
        outcome = "old_reported"
    elif loss == "all_state" and outcome == "fresh":
        outcome = FRESH_REPORTED
    return outcome, (("mark" if loss is not None else "flag") if outcome in REPORTED else "")


def _check_trial(r: dict, at: str) -> None:
    """The types of a trial row. A value of the wrong type is refused and never read as true."""
    for key in TRIAL_FLAGS:
        _flag(r, key, at)
    for key in TRIAL_COUNTS:
        _count(r[key], key, at)
    _flag(r, MARKS_KEY, at)
    _flag(r, VOID_DEFECT, at)
    for key in (STANDIN_BOOT, "defect"):
        if key in r:
            _flag(r, key, at)
    if not isinstance(r["boot_id_wake"], str):
        raise E3Error(f"{at}: boot_id_wake is {r['boot_id_wake']!r}, not a text (empty when the wake wrote no boot id)")
    if WAKE_RC in r:  # needed in a row of K4 or K5 only, and checked wherever it stands
        rc = r[WAKE_RC]
        if rc is not None and rc != WAKE_LIMIT and (isinstance(rc, bool) or not isinstance(rc, int) or not -64 <= rc <= 255):
            raise E3Error(f"{at}: wake_rc is {rc!r}, not an exit code (-64 to 255), {WAKE_LIMIT} or null")
    if not isinstance(r["load"], str) or not LOAD.fullmatch(r["load"]):
        raise E3Error(f"{at}: load is {r['load']!r}, not a label of 1 to 16 of a to z, 0 to 9 and _")
    if not isinstance(r["exp"], str) or not NAME.fullmatch(r["exp"]):
        raise E3Error(f"{at}: the experiment id is {r['exp']!r}, not a name of 1 to 40 letters, digits and _")
    if not isinstance(r["trial_id"], str) or not TRIAL_ID.fullmatch(r["trial_id"]) or not isinstance(r["run_id"], str):
        raise E3Error(f"{at}: the trial id is not a name of 1 to 40 letters, digits, points, - and _, or the run id is no text")
    if not isinstance(r["outcomes"], dict) or not all(isinstance(per, dict) for per in r["outcomes"].values()):
        raise E3Error(f"{at}: outcomes is not an object of role, outcome and count")
    for role, per in r["outcomes"].items():
        for outcome, n in per.items():
            _count(n, f"outcomes.{role}.{outcome}", at)
    if not isinstance(r["checks_failed"], dict):
        raise E3Error(f"{at}: checks_failed is not an object of check and count")
    for name, n in r["checks_failed"].items():
        if not NAME.fullmatch(str(name)):  # the name of a failed check goes into the table's text
            raise E3Error(f"{at}: the check {name!r} is not a name of 1 to 40 letters, digits and _")
        _count(n, f"checks_failed.{name}", at)
    try:
        made = parse_cell(cell_text((r["kind"], r["hook"], r["variant"], r["policy"])))
    except (E3Error, TypeError) as e:
        raise E3Error(f"{at}: {e}") from None
    if made != (r["kind"], r["hook"], r["variant"], r["policy"]):
        raise E3Error(f"{at}: the kind, hook, variant and policy do not make a cell")
    if r["void"]:
        if not isinstance(r["void_why"], str) or not NAME.fullmatch(r["void_why"]):
            raise E3Error(f"{at}: the void trial's reason is {r['void_why']!r}, not a name of 1 to 40 letters, digits and _")
        return
    if r["void_why"] not in ("", None):
        raise E3Error(f"{at}: the trial counts and carries a void reason ({r['void_why']!r})")
    if r["control"] != is_control(r["kind"], r["hook"], r["policy"]):
        raise E3Error(f"{at}: control is {r['control']}, and a trial of this cell is {'a' if not r['control'] else 'no'} control")
    if r[VOID_DEFECT]:
        raise E3Error(f"{at}: the trial counts and its row says {VOID_DEFECT} true; only a void trial has a void defect")
    # A reset that the host did not make is no reset. The driver takes `rebooted` from its own look at the boot, so
    # the word must fit the kind, whatever the boot id of the wake is.
    if r["rebooted"] != (r["kind"] in EXTERNAL_KINDS):
        raise E3Error(f"{at}: the trial counts and its boot does not fit its kind (rebooted {r['rebooted']} in {r['kind']}). "
                      "That is the row of an old driver: such a trial is void")
    # With no boot id of the wake, the boot of the wake is not known. A wake's child that died, or that was ended at
    # its time limit, wrote none: the trial is taken, the report says so, and its outcomes judge its cell. A child
    # that ended well (0) writes its boot id in its last line, and with no child (null) there is no wake: then the
    # boot could not be read and nothing proves the reset.
    if r["kind"] in EXTERNAL_KINDS and r["boot_id_wake"] == "" and r[WAKE_RC] in (0, None):
        rc = "null" if r[WAKE_RC] is None else r[WAKE_RC]
        raise E3Error(f"{at}: the trial counts, its row has no boot id of the wake, and wake_rc is {rc}: the wake's "
                      "child did not die, so the boot could not be read and no reset is proved. Such a trial is void")


def _check_agent(a: dict, at: str) -> None:
    for key in ("void", "flagged"):
        _flag(a, key, at)
    for key in ("effect_top", "mark_committed"):
        _count(a[key], key, at)
    if a["outcome"] != "" and a["outcome"] not in OUTCOMES:
        raise E3Error(f"{at}: the outcome {a['outcome']!r} is not one of {', '.join(OUTCOMES)}")


def _schema_and_keys(row: dict, schema: str, lacks: list[str], at: str) -> None:
    """A row of another schema is refused by its schema; a row of this schema that lacks keys, by the keys alone."""
    if row.get("schema") != schema:
        raise E3Error(f"{at}: the schema is {row.get('schema')!r} (this analysis reads {schema})"
                      + (f", and there is no key {', '.join(lacks)}" if lacks else ""))
    if lacks:
        raise E3Error(f"{at}: there is no key {', '.join(lacks)}")


def _not_run(path: Path, root: Path, rows: list[tuple[str, dict]]) -> list[dict]:
    """The cells of the folder's plan that have fewer trial rows in the trial file than planned trials. The plan is
    the driver's cell file beside the trial file. A plan that stopped part-way leaves its later cells with no row."""
    cells_file = path.with_name(CELLS_FILE)
    if not cells_file.is_file():
        raise E3Error(f"{path.relative_to(root)}: no {CELLS_FILE} beside it. The driver writes it after every trial row, "
                      "and without it the cells of the plan that did not run are not known")
    planned: dict[str, int] = {}
    for at, c in _jsonl(cells_file, root)[0]:
        _schema_and_keys(c, CELL_SCHEMA, [k for k in CELL_KEYS if k not in c], at)
        try:
            cell = cell_text(parse_cell(c["cell"]))
        except (E3Error, TypeError, AttributeError) as e:
            raise E3Error(f"{at}: {e}") from None
        planned[cell] = planned.get(cell, 0) + _count(c["trials_planned"], "trials_planned", at)  # a cell may stand twice
    ran: dict[str, int] = {}
    for at, r in rows:
        cell = cell_text((r["kind"], r["hook"], r["variant"], r["policy"]))
        if cell not in planned:
            raise E3Error(f"{at}: the cell {cell} is not in the plan of {cells_file.relative_to(root)}")
        ran[cell] = ran.get(cell, 0) + 1
    marks = any(r[MARKS_KEY] for _, r in rows)  # one setting for each launch of the driver
    out = []
    for cell, n in planned.items():
        if ran.get(cell, 0) > n:
            raise E3Error(f"{path.relative_to(root)}: the cell {cell} has {ran[cell]} trial rows, and the plan has {n} trial(s) of it")
        if ran.get(cell, 0) < n:
            out.append({"file": str(cells_file.relative_to(root)), "key": (*parse_cell(cell), marks), "planned": n,
                        "ran": ran.get(cell, 0)})
    return out


def read_crash(root: Path | str) -> Crash:
    """The trials that count, the void trials' rows, the agent rows with no trial row, and notes on what was skipped."""
    root = Path(root)
    crash = Crash()
    seen: set[tuple[str, str]] = set()
    for path in sorted(root.rglob(TRIALS_FILE)):
        rows, cut_trials = _jsonl(path, root, cut_last_ok=True)
        agents_file = path.with_name(AGENTS_FILE)
        if not agents_file.is_file():
            raise E3Error(f"{path.relative_to(root)}: no {AGENTS_FILE} beside it")
        agent_rows, cut_agents = _jsonl(agents_file, root, cut_last_ok=True)
        by_trial: dict[tuple[str, str], list[tuple[str, dict]]] = {}
        standins = 0
        for at, a in agent_rows:
            _schema_and_keys(a, AGENT_SCHEMA, [k for k in AGENT_KEYS if k not in a], at)
            _check_agent(a, at)
            by_trial.setdefault((a["run_id"], a["trial_id"]), []).append((at, a))
        for at, r in rows:
            lacks = [k for k in TRIAL_KEYS if k not in r]
            if r.get("kind") in EXTERNAL_KINDS and WAKE_RC not in r:
                lacks.append(WAKE_RC)
            _schema_and_keys(r, TRIAL_SCHEMA, lacks, at)
            _check_trial(r, at)
            ident = (r["run_id"], r["trial_id"])
            if ident in seen:
                raise E3Error(f"{at}: the trial {r['trial_id']} of the run {r['run_id']} is there twice")
            seen.add(ident)
        for at, r in rows:
            ident = (r["run_id"], r["trial_id"])
            marks = r[MARKS_KEY]
            if r.get(STANDIN_BOOT):
                if r["exp"] not in DRY_IDS:
                    raise E3Error(f"{at}: the trial {r['trial_id']} has a test's stand-in for the boot id ({STANDIN_BOOT}), "
                                  f"and its experiment id {r['exp']} is that of a planned run; a table of a real run holds none")
                standins += 1
            mine = by_trial.get(ident, [])
            if r["void"]:
                carries = []  # what a void trial must not carry: the driver keeps such rows on purpose, and they are printed
                held: dict[str, int] = {}
                for per in r["outcomes"].values():
                    for o, n in per.items():
                        if n:
                            held[o] = held.get(o, 0) + n
                if held:
                    carries.append("outcomes in its row (" + ", ".join(f"{o} {n}" for o, n in sorted(held.items())) + ")")
                if r.get("defect"):
                    carries.append("defect true in its row")
                if r[VOID_DEFECT]:
                    carries.append(f"{VOID_DEFECT} true in its row")
                checks = {name: n for name, n in r["checks_failed"].items() if n}
                if checks:
                    carries.append("failed checks in its row (" + ", ".join(f"{name} {n}" for name, n in sorted(checks.items())) + ")")
                bad = sorted({a["outcome"] for _, a in mine if a["outcome"] in DEFECTS})
                if bad:
                    carries.append("agent rows with " + ", ".join(bad))
                if any(not a["void"] for _, a in mine):
                    carries.append("agent rows that do not say void")
                crash.void.append({**r, "_defect": "; ".join(carries)})
                continue
            if len(mine) != r["n_frozen"] + r["n_live"] + 1:
                raise E3Error(f"{at}: the trial has {len(mine)} agent row(s), and its row names "
                              f"{r['n_frozen']} frozen and {r['n_live']} live agents and the target")
            if len({a["agent"] for _, a in mine}) != len(mine):
                raise E3Error(f"{at}: an agent of the trial has more than one agent row")
            if [a["role"] for _, a in mine].count("target") != 1:
                raise E3Error(f"{at}: the trial's agent rows do not hold exactly one target")
            raw: dict[str, dict[str, int]] = {}
            agents = []
            told_false = r["checks_failed"].get(FALSE_REPORT, 0)
            for a_at, a in mine:
                if a["void"] or a["role"] not in ROLES:
                    raise E3Error(f"{a_at}: an agent row of a trial that counts is void, or its role is not one of "
                                  f"{', '.join(ROLES)}")
                outcome, how = _counted_outcome(a, marks, told_false, a_at)
                if a["outcome"] in STATE_LOST and r["policy"] != "default" and a["mark_committed"] >= 1:
                    raise E3Error(f"{a_at}: the agent {a['agent']} has the outcome {a['outcome']} with a committed state "
                                  f"(mark_committed {a['mark_committed']}) under a policy other than default. That is the row "
                                  "of an old driver: such an agent is committed_lost")
                raw.setdefault(a["role"], {})[a["outcome"]] = raw.get(a["role"], {}).get(a["outcome"], 0) + 1
                mark = int(a["var_n"]) if str(a["var_n"]).isdigit() else 0
                agents.append({"role": a["role"], "outcome": outcome, "how": how, "ahead": a["effect_top"] - mark})
            if {role: {o: n for o, n in per.items() if n} for role, per in r["outcomes"].items()
                    if any(per.values())} != raw:
                raise E3Error(f"{at}: the trial's row and its agents' rows do not give the same outcomes")
            if r["effects_doubles_after_rollback"] > sum(1 for a in agents if a["outcome"] in WENT_BACK):
                raise E3Error(f"{at}: the row counts more effects applied twice after a rollback than agents that went back")
            crash.trials.append(Trial(r, marks, agents))
        crash.not_run += _not_run(path, root, rows)
        known = {(r["run_id"], r["trial_id"]) for _, r in rows}
        left = []
        for ident, lst in sorted(by_trial.items()):
            if ident in known:
                continue
            if not TRIAL_ID.fullmatch(str(ident[1])):
                raise E3Error(f"{lst[0][0]}: the trial id is not a name of 1 to 40 letters, digits, points, - and _")
            outcomes: dict[str, int] = {}
            for _, a in lst:
                outcomes[a["outcome"] or "no outcome"] = outcomes.get(a["outcome"] or "no outcome", 0) + 1
            crash.orphans.append({"file": str(agents_file.relative_to(root)), "trial_id": ident[1], "rows": len(lst),
                                  "outcomes": outcomes, "defects": sum(n for o, n in outcomes.items() if o in DEFECTS)})
            left.append(ident[1])
        for file, cut in ((path, cut_trials), (agents_file, cut_agents)):
            if cut:
                crash.notes.append(f"{file.relative_to(root)}: a last line that was cut is skipped; trials with agent rows "
                                   f"and no trial row in this folder: {', '.join(left) or 'none'}")
        if standins:
            crash.notes.append(f"{path.relative_to(root)}: {standins} trial row(s) with a test's stand-in for the boot id (a dry run)")
    ids = sorted({t.row["exp"] for t in crash.trials} | {r["exp"] for r in crash.void})
    if len(ids) > 1:
        raise E3Error(f"the rows carry more than one experiment id ({', '.join(ids)}); launches are never pooled")
    crash.exp = ids[0] if ids else ""
    return crash


# --- Table 1 --------------------------------------------------------------------------------------------------------

def quantile(values: list[float], q: float) -> float:
    """The nearest rank: the value in place ceil(q * n) of the n values in their order."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


@dataclass
class WindowCell:
    spec: dict
    runs: list[Run]
    state: str = "no run"  # window, share, no run, stop
    median: float | None = None
    p95: float | None = None
    longest: float | None = None
    runs_above: int | None = None
    runs_compared: int | None = None

    @property
    def counted(self) -> list[Run]:
        """The runs that count and have a freeze."""
        return [r for r in self.runs if r.counts and r.entries]

    @property
    def empty(self) -> list[Run]:
        """The runs that count and have no freeze."""
        return [r for r in self.runs if r.counts and not r.entries]

    @property
    def freezes(self) -> int:
        return sum(len(r.entries) for r in self.counted)

    @property
    def not_committed(self) -> int:
        return sum(r.not_committed for r in self.counted)

    @property
    def timed(self) -> list[dict]:
        return [e for r in self.counted for e in r.timed]

    @property
    def values(self) -> list[float]:
        return [v for r in self.counted for v in r.values]

    @property
    def names(self) -> str:
        return "+".join(r.folder for r in self.counted) or "-"


@dataclass
class Window:
    cells: list[WindowCell]
    stop_freezes: int = 0  # freezes of cells with no load that did not commit
    stop_runs: list[str] = field(default_factory=list)  # the runs that hold them
    stop_empty: list[str] = field(default_factory=list)  # runs of cells with no load that count and have no freeze
    idle_medians: list[float] = field(default_factory=list)
    margin: float | None = None
    ignored: list[str] = field(default_factory=list)

    @property
    def stop(self) -> int:
        return self.stop_freezes + len(self.stop_empty)


def run_median(run: Run, cfg: dict) -> float | None:
    values = run.values
    return quantile(values, 0.5) if len(values) >= cfg["window"]["least_for_a_median"] else None


def analyse_window(runs: list[Run], cfg: dict, ignored: list[str] | None = None) -> Window:
    w = cfg["window"]
    win = Window([WindowCell(c, sorted((r for r in runs if r.cell == c["id"]), key=lambda r: r.run)) for c in w["cells"]],
                 ignored=list(ignored or []))
    for cell in win.cells:
        if cell.spec["load"] == "none":
            for r in cell.runs:  # also a run that does not count
                if r.not_committed:
                    win.stop_freezes += r.not_committed
                    win.stop_runs.append(r.folder)
            win.stop_empty += [r.folder for r in cell.empty]
    if win.stop:
        for cell in win.cells:
            cell.state = "stop"
        return win
    idle = next(c for c in win.cells if c.spec["id"] == w["idle_cell"])
    win.idle_medians = [m for m in (run_median(r, cfg) for r in idle.counted) if m is not None]
    if len(win.idle_medians) >= w["min_idle_runs"]:
        win.margin = max(win.idle_medians) - min(win.idle_medians)
    for cell in win.cells:
        if not cell.counted:
            continue
        if 100 * (cell.freezes - cell.not_committed) < w["min_committed_pct"] * cell.freezes:
            cell.state = "share"
            continue
        cell.state = "window"
        values = cell.values
        if values:
            cell.longest = max(values)
        if len(values) >= w["least_for_a_median"]:
            cell.median = quantile(values, 0.5)
        if len(values) >= w["least_for_a_p95"]:
            cell.p95 = quantile(values, 0.95)
        medians = [run_median(r, cfg) for r in cell.counted]
        if cell is idle or not win.margin or None in medians:  # no margin, or a margin of 0: nothing is compared
            continue
        hi = max(win.idle_medians) + win.margin
        cell.runs_above, cell.runs_compared = sum(1 for m in medians if m > hi), len(medians)
    return win


def part_values(cell: WindowCell, key: str) -> list[float]:
    """One part of the freezes behind a cell's window."""
    return [float(e[key]) for e in cell.timed if e.get(key) is not None]


# --- Table 2 --------------------------------------------------------------------------------------------------------

@dataclass
class OutCell:
    key: tuple
    trials: list[Trial] = field(default_factory=list)
    void: dict[str, int] = field(default_factory=dict)
    void_defects: list[str] = field(default_factory=list)  # one line for each void trial that carries a defect
    leftover_void: int = 0

    @property
    def t(self) -> int:
        return len(self.trials)

    def per_trial(self, role: str, outcome: str) -> list[int]:
        return [sum(1 for a in t.agents if a["role"] == role and a["outcome"] == outcome) for t in self.trials]

    def agents(self, roles: tuple[str, ...] = ROLES, outcomes: tuple[str, ...] = OUTCOMES) -> int:
        return sum(1 for t in self.trials for a in t.agents if a["role"] in roles and a["outcome"] in outcomes)

    def total(self, key: str) -> int:
        return sum(t.row[key] for t in self.trials)

    @property
    def by_load(self) -> dict[str, "OutCell"]:
        """The cell's trials by the load that ran beside them: the driver's label, none for no load."""
        parts: dict[str, OutCell] = {}
        for t in self.trials:
            parts.setdefault(t.row["load"], OutCell(self.key)).trials.append(t)
        return dict(sorted(parts.items()))

    @property
    def defect_outcomes(self) -> int:
        return self.agents(outcomes=DEFECTS)

    @property
    def checks_failed(self) -> int:
        return sum(sum(t.row["checks_failed"].values()) for t in self.trials)

    @property
    def defects(self) -> int:
        """Agents with a defect outcome, failed checks (a split, another agent's mark, a false report), and void
        trials with a defect. A failed control and processes left are not in the sum: a cell that fails by one of
        those alone shows 0 here, and `causes` names it."""
        return self.defect_outcomes + self.checks_failed + len(self.void_defects)

    @property
    def boot_unknown(self) -> int:
        """Trials that count whose row has no boot id of the wake: the boot of the wake is not known."""
        return sum(1 for t in self.trials if t.row["boot_id_wake"] == "")

    def causes(self, counts: bool = True) -> list[str]:
        """What failed the cell, in words that a table can print: each defect outcome by role, each failed check, a
        control that did not give new, processes left, a void trial with a defect."""
        found: list[tuple[str, int]] = []
        for role in ROLES:
            found += [(f"{role}: {CAUSE_WORDS[o]}", self.agents((role,), (o,))) for o in DEFECTS]
        checks: dict[str, int] = {}
        for t in self.trials:
            for name, n in t.row["checks_failed"].items():
                checks[name] = checks.get(name, 0) + n
        found += [(f"check: {name.replace('_', ' ')}", n) for name, n in sorted(checks.items())]
        found += [("control not new", self.controls_failed), ("processes left", self.leftover),
                  ("void trial with a defect", len(self.void_defects))]
        return [f"{what} {n}" if counts else what for what, n in found if n]

    @property
    def controls(self) -> int:
        return sum(1 for t in self.trials if t.row["control"])

    @property
    def controls_failed(self) -> int:
        """Controls whose target is not new, whatever the row says of them."""
        return sum(1 for t in self.trials if t.row["control"] and (not t.row["control_ok"] or t.target != "new"))

    @property
    def leftover(self) -> int:
        return max([t.row["leftover_after"] for t in self.trials] + [self.leftover_void])

    @property
    def served(self) -> int:
        """Trials whose target was served a state."""
        return sum(1 for t in self.trials if t.target not in NOT_SERVED + (NO_WAKE,))

    @property
    def lower_bound(self) -> bool:
        """A repeat that failed, or a cut line of the effect log: the cell's doubles are then a lower bound."""
        return any(self.total(key) > 0 for key in BOUND_KEYS)

    def doubles(self, key: str) -> str:
        return ("at least " if self.lower_bound else "") + naming.fmt_value(self.total(key), 0)

    @property
    def failed_by(self) -> dict[str, int]:
        found = {"agents with a defect outcome": self.defect_outcomes, "failed checks": self.checks_failed,
                 "controls that did not give new": self.controls_failed, "processes left after a trial": self.leftover,
                 "void trials with a defect": len(self.void_defects)}
        return {k: v for k, v in found.items() if v}

    @property
    def verdict(self) -> str:
        return "fail" if self.failed_by else "ok" if self.trials else "void"


def each_of(per_trial: list[int]) -> str:
    """'N in each of t', the form of a bystander role."""
    return f"{in_each(per_trial)} in each of {len(per_trial)}"


def in_each(per_trial: list[int]) -> str:
    lo, hi = min(per_trial), max(per_trial)
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def analyse_outcomes(crash: Crash) -> list[OutCell]:
    cells: dict[tuple, OutCell] = {}
    for t in crash.trials:
        cells.setdefault(t.key, OutCell(t.key)).trials.append(t)
    for r in crash.void:
        key = (r["kind"], r["hook"], r["variant"], r["policy"], r[MARKS_KEY])
        cell = cells.setdefault(key, OutCell(key))
        cell.void[r["void_why"]] = cell.void.get(r["void_why"], 0) + 1
        cell.leftover_void = max(cell.leftover_void, r["leftover_after"])
        if r["_defect"]:
            cell.void_defects.append(f"trial {r['trial_id']} ({r['void_why']}) carries {r['_defect']}; the cell's own counts "
                                     "leave the trial out")
    order = {k: i for i, k in enumerate(KINDS)}
    return sorted(cells.values(), key=lambda c: (c.key[4], order[c.key[0]], c.key[1:4]))


@dataclass
class Sentence:
    """A count 'k of n' interruptions, with 'a of b' agents behind it. It prints when n is at least the least count."""
    k: int = 0
    n: int = 0
    a: int = 0
    b: int = 0
    cells: str = "-"
    formula: str = ""
    what: str = ""
    at_least: bool = False  # k and a are lower bounds

    @property
    def printed(self) -> str:
        return ("at least " if self.at_least else "") + _of(self.k, self.n)

    @property
    def agents(self) -> str:
        return ("at least " if self.at_least else "") + _of(self.a, self.b)


def sentences(cells: list[OutCell], marks: bool) -> dict[str, Sentence]:
    """The counts of the result sentences, for the cells with the setting on or off. The unit is the trial."""
    mine = [c for c in cells if c.key[4] == marks]
    word = " (cells with the setting on)" if marks else ""
    out: dict[str, Sentence] = {}

    def pick(kinds: tuple[str, ...], policies: tuple[str, ...] | None = None) -> list[OutCell]:
        return [c for c in mine if c.key[0] in kinds and (policies is None or c.key[3] in policies)]

    def add(name: str, group: list[OutCell], members, good, formula: str, what: str, any_one: bool = False,
            skip=lambda t: False) -> Sentence:
        """n: the trials that hold a member. k: those whose members are all good (or, with any_one, that hold a good one)."""
        s = Sentence(cells="+".join(cell_text(c.key) for c in group) or "-", formula=formula, what=what + word)
        for t in (t for c in group for t in c.trials if not skip(t)):
            held = [a for a in t.agents if members(a)]
            fine = [a for a in held if good(a)]
            if held:
                s.n, s.b, s.a = s.n + 1, s.b + len(held), s.a + len(fine)
                s.k += bool(fine) if any_one else len(fine) == len(held)
        out[name] = s
        return s

    # A clean reboot (K5) is a restart and no crash: it is in the restarts, and not in the crashes.
    crashes, restarts, cut = ("K2", "K3", "K4"), ("K2", "K3", "K4", "K5"), KINDS[1:]
    served = lambda a: a["outcome"] not in NOT_SERVED  # noqa: E731  an agent with no wake is a defect and stays in
    add("Whole", pick(cut, ("", "adopt")), served, lambda a: a["outcome"] in WHOLE,
                "interruptions in which every agent that a wake served came back on the new generation or on its last committed "
                "one, of the interruptions with such an agent; policies other than default; a fresh agent and a defect are neither",
                "interrupted freezes with the same coordinator or adopt: every wake returned one whole generation")
    add("WholeFresh", pick(cut, ("", "adopt")), served, lambda a: a["outcome"] in STATE_LOST,
        "interruptions with an agent that came back fresh (nothing of it was committed), of the same interruptions",
        "interrupted freezes with the same coordinator or adopt: an agent started fresh", any_one=True)
    add("NotServed", pick(cut), lambda a: True, lambda a: a["outcome"] in NOT_SERVED,
        "interruptions with an agent whose wake was refused or ran out of time, of all interruptions",
        "interrupted freezes: a wake served no state", any_one=True)
    agrees = Sentence(cells="+".join(cell_text(c.key) for c in pick(cut)) or "-",
                      formula="interruptions with no agent whose file and variable differ, of the interruptions with an agent "
                      "that answered", what="interrupted freezes: the guest's file and its memory agreed" + word)
    for t in (t for c in pick(cut) for t in c.trials):
        answered = sum(1 for a in t.agents if a["outcome"] not in NOT_SERVED + (NO_WAKE,))
        if answered:
            split = min(t.row["checks_failed"].get("split", 0), answered)
            agrees.n, agrees.b, agrees.a, agrees.k = agrees.n + 1, agrees.b + answered, agrees.a + answered - split, agrees.k + (not split)
    out["FileAgrees"] = agrees
    for name, kinds, text in (("Reset", ("K4",), "a reset of the host"), ("Reboot", ("K5",), "a clean reboot"),
                              ("Kill", ("K2", "K3"), "a kill of the coordinator or of the whole stack")):
        add(name + "FrozenAdopt", pick(kinds, ("adopt",)), lambda a: a["role"] in ("frozen", "recent"), lambda a: a["outcome"] == "new",
            "interruptions in which every frozen and recent agent gave new, of the interruptions with such an agent",
            f"after {text}, policy adopt: the frozen agents woke on their committed generation")
    add("DefaultFresh", pick(restarts, ("default",)), lambda a: True, lambda a: a["outcome"] in STATE_LOST,
        "interruptions in which every agent came back fresh, of all interruptions of these cells",
        "after a restart of the coordinator (K2 to K5), the default policy: every agent started fresh")
    add("MergeLossReported", pick(("K1",)), lambda a: a["role"] == "target" and a["outcome"] in PERIOD_LOST,
        lambda a: a["outcome"] == "old_reported", "interruptions whose target gave old, reported, of those whose target went back",
        "failed merges (the helper was killed): the wake reported the loss")
    add("CrashLossReported", pick(crashes), lambda a: a["outcome"] in PERIOD_LOST + STATE_LOST, lambda a: a["outcome"] in REPORTED,
        "interruptions in which every loss was reported, of the interruptions with an agent that lost a live period or all state",
        "crashes of the coordinator or the host (K2 to K4): the wake reported every loss")
    add("AheadOneStep", pick(cut), lambda a: a["outcome"] in PERIOD_LOST, lambda a: a["ahead"] == 1,
        "interruptions in which the effect log of every agent that lost a live period is exactly one step above the guest's mark, "
        "of the interruptions with such an agent; an interruption with a cut line in its effect log is left out",
        "lost live periods: the record outside the VM was one step ahead", skip=lambda t: t.row["effects_torn_lines"] > 0)
    twice = Sentence(cells=agrees.cells, formula="interruptions in which every agent that went back applied its repeated effect twice, "
                     "of the interruptions with an agent that went back; a lower bound when a repeat failed or a line of the "
                     "effect log was cut", what="agents that went back and repeated the step: the outside effect was applied twice" + word)
    for t in (t for c in pick(cut) for t in c.trials):
        back = sum(1 for a in t.agents if a["outcome"] in WENT_BACK)
        if back:
            doubles = t.row["effects_doubles_after_rollback"]
            twice.n, twice.b, twice.a, twice.k = twice.n + 1, twice.b + back, twice.a + doubles, twice.k + (doubles == back)
            twice.at_least = twice.at_least or any(t.row[key] > 0 for key in BOUND_KEYS)
    out["DoubleAfterRepeat"] = twice
    return out


# --- the result -----------------------------------------------------------------------------------------------------

@dataclass
class Result:
    cfg: dict
    window: Window
    cells: list[OutCell]
    crash: Crash = field(default_factory=Crash)

    @property
    def notes(self) -> list[str]:
        cut = [f"{r.folder}: a last line of a freeze file that was cut is skipped" for c in self.window.cells for r in c.runs if r.cut]
        return self.crash.notes + cut

    @property
    def exp(self) -> str:
        return self.crash.exp

    @property
    def failed(self) -> list[OutCell]:
        return [c for c in self.cells if c.verdict == "fail"]

    @property
    def not_run(self) -> list[tuple[tuple, int, int]]:
        """Each cell of a plan with fewer trial rows than planned trials, with the planned and the rows that ran,
        summed over the folders in which it fell short: the gap of one folder is not filled by another's rows."""
        found: dict[tuple, list[int]] = {}
        for n in self.crash.not_run:
            got = found.setdefault(n["key"], [0, 0])
            got[0] += n["planned"]
            got[1] += n["ran"]
        return [(key, planned, ran) for key, (planned, ran) in sorted(found.items(), key=lambda kv: (cell_name(kv[0]), kv[0]))]

    def not_run_names(self) -> str:
        return ", ".join(f"{cell_name(key)} ({ran} of {planned})" for key, planned, ran in self.not_run) or "none"

    @property
    def no_result(self) -> list[OutCell]:
        """The cells that have trial rows and no trial that counts: every trial of the cell is void."""
        return [c for c in self.cells if not c.t]

    @property
    def orphan_defects(self) -> int:
        return sum(o["defects"] for o in self.crash.orphans)

    @property
    def settings(self) -> list[bool]:
        return sorted({c.key[4] for c in self.cells})

    @property
    def not_in_table(self) -> list[OutCell]:
        """The cells with rows that the paper's table has no row for."""
        rows = {(*parse_cell(r["cell"]), r["marks"]) for r in self.cfg["outcomes"]["rows"]}
        return [c for c in self.cells if c.key not in rows]

    @property
    def exit_code(self) -> int:
        return 3 if self.failed or self.orphan_defects else 4 if self.window.stop else 0


def analyse(root: Path | str, cfg: dict) -> Result:
    runs, ignored = read_load_runs(root, cfg)
    crash = read_crash(root)
    return Result(cfg, analyse_window(runs, cfg, ignored), analyse_outcomes(crash), crash)


def _ms(x: float) -> str:
    return naming.fmt_value(x, 0 if abs(x) >= 100 else 1)


def _of(k: int, n: int) -> str:
    return f"{naming.fmt_value(k, 0)} of {naming.fmt_value(n, 0)}"


def bound_pct(trials: int, level_pct: float) -> float:
    """The upper bound of a rate at the level, in %, after `trials` trials with no event."""
    return 100.0 * (1.0 - (1.0 - level_pct / 100.0) ** (1.0 / trials))


def bound_held_back(res: Result, kind: str, marks: bool) -> list[str]:
    """Why the rows support no bound on the rate of a defect for one kind: each cell that held it back, by name."""
    of_kind = [c for c in res.cells if c.key[0] == kind]
    why = [f"the cell {cell_name(c.key)} is {'failed' if c.verdict == 'fail' else 'void'}" for c in of_kind if c.verdict != "ok"]
    why += [f"a control did not give new in the cell {cell_name(c.key)}" for c in res.cells if c.controls_failed]
    if res.orphan_defects:
        why.append("agent rows with no trial row hold a defect")
    served, least = sum(c.served for c in of_kind if c.key[4] == marks), res.cfg["sentences"]["least_trials_for_a_bound"]
    if served < least:
        why.append(f"{served} trial(s) have a target that was served, and the rule asks for {least}")
    return why


def bound_trials(res: Result, kind: str, marks: bool) -> int | None:
    """The trials behind a bound on the rate of a defect for one kind, or None when the rows do not support one."""
    if not any(c.key[0] == kind for c in res.cells) or bound_held_back(res, kind, marks):
        return None
    return sum(c.served for c in res.cells if c.key[0] == kind and c.key[4] == marks)


def one_token(names: list[str], what: str) -> None:
    """Refuse two names that give one macro token: the values of the two would stand under one macro name."""
    seen: dict[str, str] = {}
    for name in sorted(names):
        token = naming.camel(name)
        if seen.setdefault(token, name) != name:
            raise E3Error(f"the {what} {seen[token]!r} and {name!r} give one macro name ({token}); the rows of the two "
                          "are never summed under one name")


BLOCKS = (("Kills", ("K1", "K2", "K3"), "kills (K1 to K3)"), ("Resets", ("K4",), "resets of the host (K4)"),
          ("Reboots", ("K5",), "clean reboots (K5)"))


def void_reasons(cells: list[OutCell]) -> dict[str, int]:
    reasons: dict[str, int] = {}
    for c in cells:
        for why, n in c.void.items():
            reasons[why] = reasons.get(why, 0) + n
    return dict(sorted(reasons.items()))


def numbers(res: Result) -> list[dict[str, str]]:
    """Every macro of E3. A value that the rules do not let print has no macro."""
    cfg, out = res.cfg, []
    w, s = cfg["window"], cfg["sentences"]

    def add(name: str, value: float | str, printed: str, cells: str, rows: int, formula: str, what: str) -> None:
        out.append({"macro": "NumRec" + name, "printed": printed, "value": value if isinstance(value, str) else repr(round(float(value), 6)),
                    "cells": cells, "rows": str(rows), "formula": formula, "what": what})

    def count(name: str, value: int, cells: str, rows: int, formula: str, what: str) -> None:
        add(name, str(value), naming.fmt_value(value, 0), cells, rows, formula, what)

    def of(name: str, k: int, n: int, cells: str, formula: str, what: str, at_least: bool = False) -> None:
        if n >= s["least_count"]:
            add(name, f"{k} of {n}", ("at least " if at_least else "") + _of(k, n), cells, n, formula, what)

    add("ExperimentId", res.exp or "none", res.exp or "none", "-", len(res.crash.trials) + len(res.crash.void),
        "the experiment id of the crash driver's rows; DRY and OLD are not of a planned launch", "the experiment id of the rows")
    win = res.window
    count("WinCutLines", sum(r.cut for c in win.cells for r in c.runs), "+".join(r.folder for c in win.cells for r in c.runs if r.cut) or "-",
          sum(r.cut for c in win.cells for r in c.runs), "cut last lines of freeze files, skipped", "freeze files with a cut last line")
    if win.stop:
        count("WinTableStop", win.stop, "+".join(win.stop_runs + win.stop_empty), win.stop, "freezes of cells with no load that did "
              "not commit, and runs of such cells that count and have no freeze", "the window table is stopped: the idle runs are no baseline")
        count("WinTableStopFreezes", win.stop_freezes, "+".join(win.stop_runs) or "-", win.stop_freezes,
              "freezes of cells with no load that did not commit, in any run", "the window table is stopped: idle freezes that did not commit")
        count("WinTableStopEmptyRuns", len(win.stop_empty), "+".join(win.stop_empty) or "-", len(win.stop_empty),
              "runs of cells with no load that count and have no freeze", "the window table is stopped: idle runs with no freeze")
    else:
        if win.margin is not None:
            names = next(c for c in win.cells if c.spec["id"] == w["idle_cell"]).names
            add("WinIdleMarginMs", win.margin, _ms(win.margin), names, len(win.idle_medians),
                "the highest less the lowest median of the idle cell's runs", "the margin for every other cell, ms")
        for c in win.cells:
            stem, what = "Win" + c.spec["token"], f"cell {c.spec['id']} ({c.spec['label']})"
            add(stem + "Runs", f"{len(c.counted)} of {c.spec['runs']}", _of(len(c.counted), c.spec["runs"]), c.names, len(c.runs),
                "runs that count and have a freeze, of the planned runs", f"{what}: runs")
            count(stem + "EmptyRuns", len(c.empty), "+".join(r.folder for r in c.empty) or "-", len(c.empty),
                  "runs that count and have no freeze", f"{what}: runs with no freeze")
            if c.state == "no run":
                continue
            count(stem + "Freezes", c.freezes, c.names, c.freezes, "freeze lines of the runs that count", f"{what}: freezes")
            of(stem + "NotCommitted", c.not_committed, c.freezes, c.names, "freezes that did not commit, of the freezes",
               f"{what}: freezes that did not commit")
            if c.state != "window":
                continue
            values = c.values
            count(stem + "Timed", len(values), c.names, len(values),
                  "freezes that committed with exact exit and durable stamps", f"{what}: freezes behind the window")
            if c.longest is not None:
                add(stem + "MaxMs", c.longest, _ms(c.longest), c.names, len(values), f"the largest {MEASURE}, pooled over the runs",
                    f"{what}: from the VM's exit to the durable commit, the longest, ms")
            if c.median is not None:
                add(stem + "MedianMs", c.median, _ms(c.median), c.names, len(values), f"median of {MEASURE} by the nearest rank, pooled "
                    "over the runs", f"{what}: from the VM's exit to the durable commit, median, ms")
                for suffix, key, text in PARTS:
                    part = part_values(c, key)
                    if len(part) >= w["least_for_a_median"]:
                        mid = quantile(part, 0.5)
                        if suffix == "SlotMib":  # bytes in the rows, MiB with two decimals in the macro and in the CSV
                            mib = round(mid / MIB, 2)
                            add(f"{stem}{suffix}Median", mib, naming.fmt_value(mib, 2), c.names, len(part), f"median of {key} by the "
                                f"nearest rank, over the freezes behind the window, divided by {MIB} and rounded to two decimals",
                                f"{what}: {text}, median")
                            continue
                        add(f"{stem}{suffix}Median", mid, _ms(mid) if suffix.endswith("Ms") else naming.fmt_value(mid, 0), c.names, len(part),
                            f"median of {key} by the nearest rank, over the freezes behind the window", f"{what}: {text}, median")
                ends = [float(e["loss_window_ms"]) - float(e[MEASURE]) for e in c.timed if e.get("loss_window_ms") is not None]
                if len(ends) >= w["least_for_a_median"]:
                    add(stem + "ProcessEndMsMedian", quantile(ends, 0.5), _ms(quantile(ends, 0.5)), c.names, len(ends),
                        f"median of loss_window_ms less {MEASURE} by the nearest rank", f"{what}: from the kill to the end of the VM's "
                        "processes, median, ms")
            if c.p95 is not None:
                add(stem + "PNineFiveMs", c.p95, _ms(c.p95), c.names, len(values), f"p95 of {MEASURE} by the nearest rank, pooled over "
                    "the runs", f"{what}: from the VM's exit to the durable commit, 95th percentile, ms")
            if c.runs_compared is not None:
                add(stem + "RunsAbove", f"{c.runs_above} of {c.runs_compared}", _of(c.runs_above, c.runs_compared), c.names,
                    c.runs_compared, "runs whose median is over the highest idle median by more than the margin, of the cell's runs",
                    f"{what}: runs above the idle cell")
    for c in res.cells:
        stem, name = "Out" + cell_token(cfg, c.key), cell_text(c.key) + (" with the setting on" if c.key[4] else "")
        count(stem + "Trials", c.t, name, c.t, "trials that are not void", f"cell {name}: trials that count")
        count(stem + "Void", sum(c.void.values()), name, sum(c.void.values()), "void trials", f"cell {name}: void trials")
        count(stem + "VoidWithDefect", len(c.void_defects), name, sum(c.void.values()), "void trials whose row says void_defect or "
              "defect, names failed checks or holds outcomes, or that have an agent row with a defect outcome or that does not say void",
              f"cell {name}: void trials with a defect")
        add(stem + "Verdict", c.verdict, c.verdict, name, c.t, "fail: a defect outcome, a failed check, a control that did not give "
            "new, a process left after a trial, or a void trial with a defect; void: no trial counts; ok: else",
            f"cell {name}: verdict")
        failed_by = ", ".join(c.causes(counts=False)) or "none"
        add(stem + "FailedBy", failed_by, failed_by, name, c.t, "what failed the cell: each defect outcome by role, each failed check, "
            "a control that did not give new, processes left after a trial, a void trial with a defect; none for a cell that is not failed",
            f"cell {name}: what failed it")
        count(stem + "Defects", c.defects, name, c.t, "agents with a defect outcome, failed checks, and void trials with a defect",
              f"cell {name}: agents with a defect outcome, failed checks, and void trials with a defect")
        if not c.t:
            continue
        one_token(list(c.by_load), f"load labels of the cell {name}")
        count(stem + "BootNotKnown", c.boot_unknown, name, c.t, "trials that count whose row has no boot id of the wake",
              f"cell {name}: trials whose boot of the wake is not known")
        for o in OUTCOMES:
            count(f"{stem}Target{naming.camel(o)}", sum(c.per_trial("target", o)), name, c.t,
                  f"trials whose target gave {o}", f"cell {name}: target, {PRINTED[o]}")
        count(stem + "TargetNotServed", c.agents(("target",), NOT_SERVED), name, c.t, "trials whose target was refused or ran out of time",
              f"cell {name}: target, no state served")
        count(stem + "Loads", len(c.by_load), name, c.t, "the loads that ran beside the cell's trials, none among them",
              f"cell {name}: loads")
        for load, part in c.by_load.items():  # the plan runs half of the kills with a second writer on the drive
            token, beside = stem + "Load" + naming.camel(load), "no load" if load == "none" else f"the load {load}"
            count(token + "Trials", part.t, name, part.t, f"trials that count, with {beside} beside them", f"cell {name}, {beside}: trials")
            for o in OUTCOMES:
                count(f"{token}Target{naming.camel(o)}", sum(part.per_trial("target", o)), name, part.t,
                      f"trials whose target gave {o}, with {beside} beside them", f"cell {name}, {beside}: target, {PRINTED[o]}")
            count(token + "Defects", part.defects, name, part.t, f"agents with a defect outcome, and failed checks, with {beside} beside them",
                  f"cell {name}, {beside}: defects and failed checks")
        for role in ROLES[1:]:
            for o in OUTCOMES:
                per = c.per_trial(role, o)
                if o in ALWAYS or sum(per):
                    add(f"{stem}{role.capitalize()}{naming.camel(o)}", str(sum(per)), each_of(per), name, c.t,
                        f"agents of the role {role} with {o}, in each trial", f"cell {name}: {role} agents, {PRINTED[o]}")
                    add(f"{stem}{role.capitalize()}{naming.camel(o)}InEach", str(sum(per)), in_each(per), name, c.t,
                        f"agents of the role {role} with {o}, in each trial, without the count of trials",
                        f"cell {name}: {role} agents in each trial, {PRINTED[o]}")
        for suffix, value, what in (
                ("DefectOutcomes", c.defect_outcomes, "agents with a defect outcome"), ("ChecksFailed", c.checks_failed, "failed checks"),
                ("ControlsFailed", c.controls_failed, "controls that did not give new"),
                ("LeftOver", c.leftover, "processes left after a trial, the most"),
                ("EffectsAhead", c.total("effects_ahead"), "agents whose effect log was ahead of the guest"),
                ("NoAnswer", c.total("effects_no_answer"), "replies effect_no_answer"),
                ("EffectsRetryFailed", c.total("effects_retry_failed"), "agents that went back and whose repeat of the step failed"),
                ("EffectsTornLines", c.total("effects_torn_lines"), "cut lines of the effect log")):
            count(stem + suffix, value, name, c.t, what, f"cell {name}: {what}")
        for suffix, key, what in (("Doubles", "effects_doubles", "effects applied twice"),
                                  ("DoublesAfterRollback", "effects_doubles_after_rollback", "effects applied twice after a rollback"),
                                  ("DoublesAfterNoAnswer", "effects_doubles_after_no_answer", "effects applied twice after effect_no_answer"),
                                  ("DoublesOther", "effects_doubles_other", "effects applied twice, other")):
            add(stem + suffix, str(c.total(key)), c.doubles(key), name, c.t, f"sum of {key}; 'at least' when the cell has a failed "
                "repeat or a cut line of the effect log", f"cell {name}: {what}")
    t = cfg["outcomes"]["tokens"]
    for marks in res.settings:
        tail, mine = (t["marks"] if marks else ""), [c for c in res.cells if c.key[4] == marks]
        word = " (cells with the setting on)" if marks else ""
        for kind, policy in sorted({(c.key[0], c.key[3]) for c in mine if c.key[0] != "none"}):
            group = [c for c in mine if (c.key[0], c.key[3]) == (kind, policy)]
            stem, names = "Loss" + t["kinds"][kind] + t["policies"].get(policy, "") + tail, "+".join(cell_text(c.key) for c in group)
            trials = sum(c.t for c in group)
            count(stem + "Trials", trials, names, trials, "trials that count", f"{kind} {policy}: trials" + word)
            for suffix, outcomes, what in (("PeriodReported", ("old_reported",), "lost live periods that were reported"),
                                           ("PeriodSilent", ("old_silent",), "lost live periods that were silent"),
                                           ("StateReported", (FRESH_REPORTED,), "lost agents (fresh) that were reported"),
                                           ("StateSilent", ("fresh",), "lost agents (fresh) that were silent")):
                count(stem + suffix, sum(c.agents(ROLES, outcomes) for c in group), names, trials, f"agents with {outcomes[0]}",
                      f"{kind} {policy}: {what}" + word)
            for how in ("flag", "mark"):
                count(stem + "By" + how.capitalize(), sum(1 for c in group for tr in c.trials for a in tr.agents if a["how"] == how),
                      names, trials, f"reported losses that the wake reported by the {'rollback flag' if how == 'flag' else 'restart mark'}",
                      f"{kind} {policy}: losses reported by the {how}" + word)
        for token, kinds, text in BLOCKS:
            group = [c for c in mine if c.key[0] in kinds]
            trials, names = sum(c.t for c in group), "+".join(cell_text(c.key) for c in group) or "-"
            count("Sent" + token + tail, trials, names, trials, "trials that count", f"interruptions: {text}" + word)
            count("Sent" + token + "Defects" + tail, sum(c.defects for c in group), names, trials,
                  "agents with a defect outcome, failed checks, and void trials with a defect",
                  f"{text}: defects, failed checks and void trials with a defect" + word)
        for kind in KINDS[1:]:
            served = bound_trials(res, kind, marks)
            if served is not None:
                names, bound = "+".join(cell_text(c.key) for c in mine if c.key[0] == kind), bound_pct(served, s["bound_level_pct"])
                stem = "Sent" + t["kinds"][kind]
                add(stem + "DefectBoundPct" + tail, bound, naming.fmt_value(math.ceil(bound * 10) / 10, 1), names, served,
                    f"100 * (1 - (1 - {s['bound_level_pct']} percent) ^ (1 over trials)), rounded up; one kind of interruption; only when "
                    "every cell of the kind is ok, every control passed, and enough trials have a target that was served",
                    f"{kind}: the rate of a defect in a trial is below this at {s['bound_level_pct']}%, %" + word)
                count(stem + "DefectBoundTrials" + tail, served, names, served, "trials of the kind whose target was served a state",
                      f"{kind}: the trials behind the bound" + word)
        cut = sum(c.t for c in mine if c.key[0] != "none")
        count("SentInterruptions" + tail, cut, "+".join(cell_text(c.key) for c in mine if c.key[0] != "none") or "-", cut,
              "trials that count, every kind but none", "interruptions of a freeze" + word)
        reasons = void_reasons(mine)
        one_token(list(reasons), "void reasons")  # two reasons with one macro name are refused, as two load labels are
        for why, n in reasons.items():
            count("OutVoid" + naming.camel(why) + tail, n, "+".join(cell_text(c.key) for c in mine if why in c.void), n,
                  f"void trials with the reason {why}", f"void trials: {why}" + word)
        for name, p in sentences(res.cells, marks).items():
            of("Sent" + name + tail, p.k, p.n, p.cells, p.formula, p.what + ", interruptions", p.at_least)
            if p.n >= s["least_count"]:
                add("Sent" + name + "Agents" + tail, f"{p.a} of {p.b}", p.agents, p.cells, p.n,
                    "the agents behind the count of interruptions: those that are as the sentence says, of those that it is about",
                    p.what + ", agents")
    names_of = lambda cells: ", ".join(cell_name(c.key) for c in cells) or "none"  # noqa: E731
    count("OutFailedCells", len(res.failed), "+".join(cell_text(c.key) for c in res.failed) or "-", len(res.cells),
          "cells with the verdict fail", "crash cells that are failed")
    add("OutFailedCellNames", names_of(res.failed), names_of(res.failed), "-", len(res.cells), "the cells with the verdict fail",
        "the names of the crash cells that are failed")
    causes = "; ".join(f"{cell_name(c.key)}: {', '.join(c.causes())}" for c in res.failed) or "none"
    add("OutFailedCellCauses", causes, causes, "-", len(res.cells), "for each cell with the verdict fail, what failed it with its count: "
        "agents with each defect outcome by role, each failed check, controls that did not give new, processes left after a trial "
        "(the most), void trials with a defect", "the crash cells that are failed, each with what failed it")
    add("OutNotRunCellNames", res.not_run_names(), res.not_run_names(), "-", len(res.crash.not_run),
        "the cells of the plan with fewer trial rows than planned trials, each with the rows of the trials that ran of those "
        "planned, counted for each folder and summed over the folders in which it fell short",
        "the names of the crash cells of the plan whose trials did not all run")
    add("OutNoResultCellNames", names_of(res.no_result), names_of(res.no_result), "-", len(res.cells),
        "the cells that have trial rows and no trial that counts", "the names of the crash cells with no trial that counts")
    with_void = [c for c in res.cells if c.void_defects]
    add("OutVoidWithDefectCellNames", names_of(with_void), names_of(with_void), "-", len(res.cells),
        "the cells that have a void trial with a defect", "the names of the crash cells that have a void trial with a defect")
    count("OutBootNotKnown", sum(c.boot_unknown for c in res.cells), "+".join(cell_text(c.key) for c in res.cells if c.boot_unknown) or "-",
          sum(c.t for c in res.cells), "trials that count whose row has no boot id of the wake",
          "trials whose boot of the wake is not known")
    bounded = [c for c in res.cells if c.lower_bound]
    count("OutLowerBoundCells", len(bounded), "+".join(cell_text(c.key) for c in bounded) or "-", len(res.cells),
          "cells with a failed repeat or a cut line of the effect log", "crash cells whose doubles are a lower bound")
    add("OutLowerBoundCellNames", names_of(bounded), names_of(bounded), "-", len(res.cells),
        "the cells with a failed repeat or a cut line of the effect log", "the names of the crash cells whose doubles are a lower bound")
    count("OutVoidWithDefect", sum(len(c.void_defects) for c in res.cells), "+".join(cell_text(c.key) for c in res.cells if c.void_defects) or "-",
          sum(sum(c.void.values()) for c in res.cells), "void trials whose row says void_defect or defect, names failed checks or holds "
          "outcomes, or that have an agent row with a defect outcome or that does not say void", "void trials with a defect")
    orphans = res.crash.orphans
    count("OutTrialsWithNoRow", len(orphans), "-", len(orphans), "trials that have agent rows and no trial row",
          "trials with agent rows and no trial row")
    count("OutAgentRowsWithNoTrial", sum(o["rows"] for o in orphans), "-", sum(o["rows"] for o in orphans),
          "agent rows of a trial that has no trial row", "agent rows with no trial row")
    count("OutAgentRowsWithNoTrialDefects", res.orphan_defects, "-", sum(o["rows"] for o in orphans),
          "agent rows with a defect outcome whose trial has no trial row", "agent rows with no trial row and a defect outcome")
    count("OutCellsNotInTable", len(res.not_in_table), "+".join(cell_text(c.key) for c in res.not_in_table) or "-", len(res.cells),
          "cells with rows that the paper's table has no row for", "crash cells that are not in the paper's table")
    return out


def render_tex(numbers_: list[dict[str, str]], exp: str = "") -> str:
    head = ("% Numbers of E3, the window and the outcomes of interrupted freezes. Made by `python3 -m analysis.e3_recovery`\n"
            "% from the rows of a run. Do not edit: change the rows, and build again.\n"
            f"% Experiment id of the crash rows: {exp or 'none'}\n")
    return head + "".join(f"\\newcommand{{\\{n['macro']}}}{{{n['printed']}}}% src={n['cells']}\n"
                          for n in sorted(numbers_, key=lambda n: n["macro"]))


# --- the report -----------------------------------------------------------------------------------------------------

def report(res: Result) -> str:
    cfg, out = res.cfg, []
    w, s = cfg["window"], cfg["sentences"]
    say = out.append
    win = res.window
    say(f"E3, what a crash in the middle of a snapshot commit costs. Experiment id of the crash rows: {res.exp or 'no row'}"
        f"{' (rows of a dry run, not of a planned launch)' if res.exp in DRY_IDS else ''}.")
    for note in res.notes:
        say(f"NOTE: {note}")
    say("")
    say(f"Table 1. From the VM's exit to the durable commit ({MEASURE}), over the freezes that committed with exact stamps. "
        "A median and a 95th percentile are the nearest rank.")
    for folder in win.ignored:
        say(f"  IGNORED: {folder} is not a run folder (<cell>-run<N> with the cell file of that run)")
    if win.stop:
        if win.stop_freezes:
            say(f"  STOP: {win.stop_freezes} freeze(s) of a cell with no load did not commit ({', '.join(win.stop_runs)}).")
        for folder in win.stop_empty:
            say(f"  STOP: {folder}: no freeze. A run with no load that counts and has no freeze is no baseline.")
        say("  The idle runs are no baseline, and no cell gets a window.")
    else:
        if win.margin is None:
            say(f"  No margin: the idle cell {w['idle_cell']} has {len(win.idle_medians)} run(s) with a median, and the rule "
                f"asks for {w['min_idle_runs']}. No cell is compared with it.")
        elif not win.margin:
            say(f"  The margin is 0: the medians of the idle cell's runs are {', '.join(_ms(m) for m in win.idle_medians)} ms. "
                "No cell is compared with it.")
        else:
            say(f"  Margin: the medians of the idle cell's runs are {', '.join(_ms(m) for m in win.idle_medians)} ms; "
                f"their spread is {_ms(win.margin)} ms. It has no error rate.")
        for c in win.cells:
            head = (f"  {c.spec['id']} ({c.spec['label']}; budget {c.spec['budget_ms']} ms): "
                    f"{len(c.counted)} of {c.spec['runs']} planned run(s) count")
            for r in c.runs:
                if not r.counts:
                    head += f"; {r.folder} does not count: {r.why}"
                elif not r.entries:
                    head += f"; {r.folder}: no freeze"
                if r.other_schema:
                    head += f"; {r.folder}: {r.other_schema} line(s) of another schema not read"
                if r.left_out:
                    head += f"; {r.folder}: {r.left_out} freeze(s) left out that had not ended before the stop"
                if r.cut:
                    head += f"; {r.folder}: {r.cut} cut last line(s) skipped"
            if c.state == "no run":
                say(f"{head}; no run that counts and has a freeze: no value")
                continue
            head += f"; {c.not_committed} of {c.freezes} freezes did not commit"
            if c.state == "share":
                say(f"{head}; fewer than {w['min_committed_pct']}% committed: that share is the cell's answer, and it has no window")
                continue
            median = f"{_ms(c.median)} ms" if c.median is not None else f"not printed (fewer than {w['least_for_a_median']} values)"
            p95 = f"{_ms(c.p95)} ms" if c.p95 is not None else f"not printed (fewer than {w['least_for_a_p95']} values)"
            longest = f", longest {_ms(c.longest)} ms" if c.longest is not None else ""
            against = (f"; {c.runs_above} of {c.runs_compared} run(s) above the idle cell" if c.runs_compared is not None
                       else "" if c.spec["id"] == w["idle_cell"] else "; not compared with the idle cell")
            say(f"{head}; {len(c.values)} timed; median {median}, 95th percentile {p95}{longest}{against}")
    for marks in res.settings:
        mine = [c for c in res.cells if c.key[4] == marks]
        say("")
        say("Table 2. The outcomes of interrupted freezes"
            + (", cells with the setting on that reports a lost live period (never pooled with the others)." if marks
               else ", cells with the setting off." if True in res.settings else "."))
        for token, kinds, text in (("", ("none",), "no interruption (the control)"), *BLOCKS):
            group = [c for c in mine if c.key[0] in kinds]
            if not group:
                continue
            say(f"  Block: {text}. {sum(c.t for c in group)} trial(s) count.")
            for c in group:
                say(f"  cell {cell_text(c.key)}: {c.t} trial(s) count, {sum(c.void.values())} void; verdict {c.verdict}")
                for why, n in sorted(c.void.items()):
                    say(f"    void: {why} {n}")
                for line in c.void_defects:
                    say(f"    VOID WITH A DEFECT: {line}")
                if c in res.not_in_table:
                    say("    NOT IN THE PAPER'S TABLE: the entry's rows have none for this cell")
                if c.boot_unknown:
                    say(f"    BOOT OF THE WAKE NOT KNOWN: {c.boot_unknown} trial(s) that count have no boot id of the wake in their "
                        "row (the wake's child wrote none); the trials are taken, and their outcomes judge the cell")
                for what, n in c.failed_by.items():
                    say(f"    FAILED: {what}: {n}")
                if not c.t:
                    continue
                for o in OUTCOMES:
                    k = sum(c.per_trial("target", o))
                    if k:
                        say(f"    target: {PRINTED[o]}: {k} of {c.t} trial(s)")
                for load, part in c.by_load.items():
                    gave = ", ".join(f"{PRINTED[o]} {sum(part.per_trial('target', o))}" for o in OUTCOMES if sum(part.per_trial("target", o)))
                    say(f"    target by load, {'no load' if load == 'none' else load}: {part.t} trial(s): {gave}; defects and failed "
                        f"checks {part.defects}")
                for role in ROLES[1:]:
                    for o in OUTCOMES:
                        per = c.per_trial(role, o)
                        if sum(per):
                            say(f"    {role}: {PRINTED[o]}: {in_each(per)} agents in each of {c.t} trials")
                say(f"    effect log ahead of the guest: {c.total('effects_ahead')} agent(s); effects applied twice: "
                    f"{c.doubles('effects_doubles')}, of these after a rollback {c.doubles('effects_doubles_after_rollback')}, "
                    f"after effect_no_answer {c.doubles('effects_doubles_after_no_answer')}, other {c.doubles('effects_doubles_other')}; "
                    f"replies effect_no_answer: {c.total('effects_no_answer')}")
                say(f"    repeats of the step that failed: {c.total('effects_retry_failed')}; cut lines of the effect log: "
                    f"{c.total('effects_torn_lines')}")
                if c.lower_bound:
                    say(f"    LOWER BOUND: the doubles of the cell {cell_text(c.key)} are a lower bound (a repeat failed, or a "
                        "line of the effect log was cut)")
        say("  Void trials, which count nowhere, by reason: "
            + (", ".join(f"{why} {n}" for why, n in void_reasons(mine).items()) or "none") + ".")
        say("  Losses by kind and policy: lost live periods reported and silent; lost agents (fresh) reported and silent.")
        for kind, policy in sorted({(c.key[0], c.key[3]) for c in mine if c.key[0] != "none"}):
            group = [c for c in mine if (c.key[0], c.key[3]) == (kind, policy)]
            say(f"    {kind} {policy or '(the same coordinator)'}: periods {sum(c.agents(ROLES, ('old_reported',)) for c in group)} "
                f"reported, {sum(c.agents(ROLES, ('old_silent',)) for c in group)} silent; agents "
                f"{sum(c.agents(ROLES, (FRESH_REPORTED,)) for c in group)} reported, {sum(c.agents(ROLES, ('fresh',)) for c in group)} "
                f"silent; in {sum(c.t for c in group)} trial(s)")
        say(f"  Result sentences, in interruptions (trials), with the agents in brackets. A count prints when its n is "
            f"{s['least_count']} or more.")
        for name, p in sentences(res.cells, marks).items():
            printed = f"{p.printed} interruptions ({p.agents} agents)" if p.n >= s["least_count"] else f"does not print (n is {p.n})"
            say(f"    {p.what}: {printed}")
        for kind in KINDS[1:]:
            served = bound_trials(res, kind, marks)
            if served is not None:
                say(f"    {kind}: no defect in {served} trial(s) whose target was served; the rate of a defect in a trial is below "
                    f"{naming.fmt_value(math.ceil(bound_pct(served, s['bound_level_pct']) * 10) / 10, 1)}% at {s['bound_level_pct']}%")
            elif any(c.key[0] == kind for c in mine):
                say(f"    {kind}: no bound on the rate of a defect. Held back: {'; '.join(bound_held_back(res, kind, marks))}")
    if not res.cells:
        say("")
        say("Table 2. No row of the crash driver is under the folder.")
    for o in res.crash.orphans:
        say(f"AGENT ROWS WITH NO TRIAL ROW: trial {o['trial_id']} ({o['file']}): {o['rows']} row(s): "
            + ", ".join(f"{name} {n}" for name, n in sorted(o["outcomes"].items()))
            + (f"; {o['defects']} with a defect outcome" if o["defects"] else ""))
    if res.not_run:
        say("")
        say(f"CELLS OF THE PLAN THAT DID NOT RUN IN FULL (trial rows of planned trials): {res.not_run_names()}")
        for n in res.crash.not_run:
            say(f"  {n['file']}: {cell_name(n['key'])}: {n['ran']} of {n['planned']} planned trial(s) have a row")
    if res.no_result:
        say("")
        say(f"CELLS WITH NO TRIAL THAT COUNTS: {', '.join(cell_name(c.key) for c in res.no_result)}")
    if res.failed:
        say("")
        say(f"FAILED CELLS: {', '.join(cell_name(c.key) for c in res.failed)}")
    return "\n".join(out) + "\n"


# --- the paper's files: names only ----------------------------------------------------------------------------------

READER = "\\providecommand{\\recv}[2]{\\ifcsname\\kname{#1}{#2}\\endcsname\\csname\\kname{#1}{#2}\\endcsname\\else--\\fi}"
IF_HAS = "\\providecommand{\\recifhas}[3]{\\ifcsname\\kname{#1}{#2}\\endcsname#3\\fi}"
WORDS_READER = "\\providecommand{\\recw}[2]{{\\raggedright\\recv{#1}{#2}\\par}}"
SMALL = "\\footnotesize\\setlength{\\tabcolsep}{3pt}%"


def row_slot(cfg: dict, row: dict) -> str:
    return "RecOut" + cell_token(cfg, (*parse_cell(row["cell"]), row["marks"]))


def slots_text(cfg: dict) -> str:
    """The text of paper/e3-slots.tex: one alias for each cell of the two tables. Names only."""
    lines = [
        "% e3-slots.tex: the alias file for E3 (the window of a freeze under disk load,",
        "% and what returns after an interrupted freeze), as k1-slots.tex is for the",
        "% first kit.",
        "%",
        "% Left: the name of a slot of the paper. Right: the stem of the macro names",
        "% that the analysis writes for it in numbers_e3.tex",
        "% (python3 -m analysis.e3_recovery). A table adds the suffix of the value.",
        "% Made by `python3 -m analysis.e3_recovery --paper paper` from the entry",
        "% recovery of analysis/contrasts.json. Do not edit: a test compares this file",
        "% with what the command writes.",
        "%",
        "% This file holds names only, and no value.",
        "",
        "% The cells of the load plan."]
    lines += [f"\\kalias{{RecWin{c['token']}}}{{NumRecWin{c['token']}}}" for c in cfg["window"]["cells"]]
    lines += ["% The cells of the crash plan that the table prints."]
    lines += [f"\\kalias{{{row_slot(cfg, r)}}}{{Num{row_slot(cfg, r)}}}" for r in cfg["outcomes"]["rows"]]
    lines += ["% The window table's margin and its stop, the losses by kind and policy, the result sentences,",
              "% what holds for all crash cells (the failed cells, the void trials with a defect), and the experiment id.",
              "\\kalias{RecWinTable}{NumRecWin}", "\\kalias{RecLoss}{NumRecLoss}", "\\kalias{RecSent}{NumRecSent}",
              "\\kalias{RecOutAll}{NumRecOut}", "\\kalias{RecRun}{NumRecExperiment}"]
    return "\n".join(lines) + "\n"


WINDOW_COLUMNS = (("Runs", "Runs"), ("Freezes", "Freezes"), ("Timed", "Timed"), ("Not committed", "NotCommitted"),
                  ("Median", "MedianMs"), ("95th pct.", "PNineFiveMs"), ("Longest", "MaxMs"), ("Runs above idle", "RunsAbove"))


def window_table_text(cfg: dict) -> str:
    """The text of paper/e3-window-table.tex. It holds no value of a run: every cell is read from a macro."""
    lines = ["% e3-window-table.tex: from the VM's exit to the durable commit, for each cell of the load plan.",
             "% Made by `python3 -m analysis.e3_recovery --paper paper`. Do not edit. Names only, no value.",
             "% Needs e3-slots.tex and, for values, numbers_e3.tex. A cell with no macro prints --.",
             "% Median, 95th percentile and longest are in ms. Timed: the freezes behind them.",
             "% For a table* of the paper's class: a test builds it there and holds its width under 7.0 inches.",
             READER, IF_HAS, "{" + SMALL,
             f"\\begin{{tabular}}{{@{{}}l{'r' * len(WINDOW_COLUMNS)}@{{}}}}", "\\hline",
             "Load beside the freezes & " + " & ".join(head for head, _ in WINDOW_COLUMNS) + "\\\\", "\\hline"]
    for c in cfg["window"]["cells"]:
        slot = "RecWin" + c["token"]
        lines.append(f"{c['label']} & " + " & ".join(f"\\recv{{{slot}}}{{{suffix}}}" for _, suffix in WINDOW_COLUMNS) + "\\\\")
    lines += ["\\hline", "\\end{tabular}",
              "\\recifhas{RecWinTable}{TableStop}{\\par\\smallskip The table is stopped, and no cell has a window: "
              "\\recv{RecWinTable}{TableStopFreezes} freeze(s) of a run with no load did not commit, and "
              "\\recv{RecWinTable}{TableStopEmptyRuns} such run(s) have no freeze. The idle runs are no baseline.}", "}"]
    return "\n".join(lines) + "\n"


def _head(*lines: str) -> str:
    """A column head of two short lines, so that a column is as narrow as its values."""
    return "\\shortstack[r]{" + "\\\\".join(lines) + "}"


TARGET_COLUMNS = (("Trials", "Trials"), ("Void", "Void"), ("New", "TargetNew"), (_head("Old,", "reported"), "TargetOldReported"),
                  (_head("Old,", "silent"), "TargetOldSilent"), ("Fresh", "TargetFresh"), (_head("Fresh,", "reported"), "TargetFreshReported"),
                  (_head("Not", "served"), "TargetNotServed"), (_head("No", "wake"), "TargetNoWake"), ("Defects", "Defects"),
                  ("Verdict", "Verdict"), ("Failed by", "FailedBy"))
WORDS = ("FailedBy",)  # a cell of words: a column of a set width, ragged right, so that a long cause breaks into lines
WORDS_WIDTH = "0.85in"
OTHER_COLUMNS = (("Trials", "Trials"), (_head("Frozen:", "new"), "FrozenNewInEach"), (_head("Recent:", "new"), "RecentNewInEach"),
                 (_head("Live: old,", "reported"), "LiveOldReportedInEach"), (_head("Live: old,", "silent"), "LiveOldSilentInEach"),
                 (_head("Live:", "fresh"), "LiveFreshInEach"), (_head("Record", "ahead"), "EffectsAhead"),
                 (_head("Effects", "applied twice"), "DoublesAfterRollback"))


def outcomes_table_text(cfg: dict) -> str:
    """The text of paper/e3-outcomes-table.tex: the target's outcomes, then the other agents. Names only."""
    lines = ["% e3-outcomes-table.tex: what returns after an interrupted freeze, for each cell of the crash plan.",
             "% Made by `python3 -m analysis.e3_recovery --paper paper`. Do not edit. Names only, no value.",
             "% Needs e3-slots.tex and, for values, numbers_e3.tex. A cell with no macro prints --.",
             "% First part: the target, as counts of trials. Defects are agents with a defect outcome, failed checks and",
             "% void trials with a defect. A control that did not give new and processes left after a trial are not in",
             "% that sum, so a row that says fail by one of those two alone shows 0 there. Failed by says in",
             "% words what failed the cell: the role and its defect outcome, the failed check, a control that did not give",
             "% new, processes left after a trial, a void trial with a defect; none for a cell that is not failed.",
             "% Second part: the other agents, as agents in each trial; the agents whose outside record was ahead of the",
             "% guest; and the outside effects that were applied twice after a rollback.",
             "% Under the parts: each failed cell with what failed it and its count, also a cell with no row here; the",
             "% cells that have a void trial with a defect; and what no row holds.",
             "% For a table* of the paper's class: a test builds it there and holds its width under 7.0 inches.",
             READER, WORDS_READER, "{" + SMALL]
    for columns in (TARGET_COLUMNS, OTHER_COLUMNS):
        spec = "".join(f"p{{{WORDS_WIDTH}}}" if suffix in WORDS else "r" for _, suffix in columns)
        lines += [f"\\begin{{tabular}}{{@{{}}l{spec}@{{}}}}", "\\hline",
                  "Interruption & " + " & ".join(head for head, _ in columns) + "\\\\", "\\hline"]
        was_external = False
        for r in cfg["outcomes"]["rows"]:
            external = parse_cell(r["cell"])[0] in EXTERNAL_KINDS
            if external and not was_external:
                lines.append("\\hline")  # resets and clean reboots stand apart from the kills
            was_external = external
            lines.append(f"{r['label']} & " + " & ".join(
                f"\\{'recw' if suffix in WORDS else 'recv'}{{{row_slot(cfg, r)}}}{{{suffix}}}" for _, suffix in columns) + "\\\\")
        lines += ["\\hline", "\\end{tabular}", "\\par\\medskip"]
    lines += ["Failed cells, with or without a row above: \\recv{RecOutAll}{FailedCells}. "
              "What failed each, with its count: \\recv{RecOutAll}{FailedCellCauses}. "
              "Cells with rows and no row above: \\recv{RecOutAll}{CellsNotInTable}. "
              "Cells of the plan whose trials did not all run (trials with a row, of those planned): "
              "\\recv{RecOutAll}{NotRunCellNames}. "
              "Cells with no trial that counts: \\recv{RecOutAll}{NoResultCellNames}. "
              "Void trials that carry a defect: \\recv{RecOutAll}{VoidWithDefect}, in the cells "
              "\\recv{RecOutAll}{VoidWithDefectCellNames}. "
              "Trials whose boot of the wake is not known: \\recv{RecOutAll}{BootNotKnown}. "
              "Agent rows with no trial row: \\recv{RecOutAll}{AgentRowsWithNoTrial}, of them with a defect outcome "
              "\\recv{RecOutAll}{AgentRowsWithNoTrialDefects}. "
              "Cells whose count of effects applied twice is a lower bound: \\recv{RecOutAll}{LowerBoundCells} "
              "(\\recv{RecOutAll}{LowerBoundCellNames}).", "}"]
    return "\n".join(lines) + "\n"


PAPER_FILES = (("e3-slots.tex", slots_text), ("e3-window-table.tex", window_table_text), ("e3-outcomes-table.tex", outcomes_table_text))


def write_paper(folder: Path | str, cfg: dict) -> None:
    for name, text in PAPER_FILES:
        (Path(folder) / name).write_text(text(cfg), encoding="utf-8")


def outputs(res: Result) -> tuple[list[dict[str, str]], dict[str, str]]:
    """The macros and the text of the three output files. Every line of them passes the repository's leak rule."""
    made = sorted(numbers(res), key=lambda n: n["macro"])
    if len({n["macro"] for n in made}) != len(made):
        raise E3Error("two values have one macro name; the numbers file would not build")
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(made)
    texts = {"numbers_e3.tex": render_tex(made, res.exp), "numbers_e3.csv": table.getvalue(), "e3_report.txt": report(res)}
    try:
        leak_check.check_tree({"numbers": made, **{name: text.splitlines() for name, text in texts.items()}})
    except leak_check.LeakRuleError as e:
        raise E3Error(f"an output would break the leak rule: {e}") from None
    return made, texts


def write(res: Result, out_dir: Path | str) -> list[dict[str, str]]:
    made, texts = outputs(res)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        (out_dir / name).write_text(texts[name], encoding="utf-8")
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", help="the folder that holds the run folders of the load plan and the crash driver's rows")
    ap.add_argument("--out", help="the folder for numbers_e3.tex, numbers_e3.csv and e3_report.txt")
    ap.add_argument("--config", help="the config file with the entry recovery (default: analysis/contrasts.json)")
    ap.add_argument("--paper", metavar="FOLDER", help="write e3-slots.tex and the two table files into the paper's folder")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.paper:
            write_paper(args.paper, cfg)
            print("e3-slots.tex, e3-window-table.tex and e3-outcomes-table.tex written")
            return 0
        if not (args.runs and args.out):
            ap.error("--runs and --out are needed for a build")
        res = analyse(args.runs, cfg)
        made = write(res, args.out)
    except (E3Error, KeyError, TypeError, AttributeError) as e:
        # A refusal. An input of a form that no check names is refused too, and never read. The files of an earlier
        # build do not stay beside a refused one.
        for name in OUTPUT_FILES:
            if args.out:
                (Path(args.out) / name).unlink(missing_ok=True)
        what = e if isinstance(e, E3Error) else f"an input has a value of a form that this analysis does not read ({type(e).__name__}: {e})"
        print(f"STOPPED: {what}", file=sys.stderr)
        return 2
    print(report(res), end="")
    print(f"numbers_e3.tex: {len(made)} macros")
    return res.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
