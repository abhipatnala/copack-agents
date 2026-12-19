"""Validator for result rows (interface contract 2) with the leak rule.

One row is one run of one cell with one seed and one fleet size. Every row
starts with the same 30 common columns. The metric columns that follow belong
to the harness that wrote the row.

``check_row`` returns the list of problems of one row. ``read_rows`` reads a
CSV or JSONL file, checks every row and refuses the whole file on the first
problem, so a bad row never reaches a number in the paper.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from copack_agents import leak_check as _leak

SCHEMA = "copack-results/1"

# (name, type) in contract order.
COMMON: list[tuple[str, type]] = [
    ("schema", str), ("run_id", str), ("experiment_id", str), ("harness", str),
    ("commit", str), ("dirty", int), ("patch_sha", str), ("harness_version", str),
    ("server", str), ("server_version", str), ("fc_version", str), ("model", str),
    ("gpu_class", str), ("host_class", str), ("instance_type", str), ("kernel", str),
    ("seed", int), ("hash_seed", str), ("start_utc", str),
    ("evict", str), ("sched", str), ("io_gate", int), ("admit_order", str),
    ("sandbox_runtime", str), ("offload", int), ("enforce_eager", int),
    ("fleet_n", int), ("workload_id", str), ("workload_sha", str), ("cell_extra", str),
]
COMMON_NAMES = [name for name, _ in COMMON]
INT_COLUMNS = {name for name, typ in COMMON if typ is int}

ENUMS = {
    "harness": {"messy", "vllm_bench", "real_agent", "density", "fc_micro", "fc_e2e", "kv_sim"},
    "server": {"vllm", "kv_sim", "none"},
    # aging, attained, vtc: the scheduler keys from the literature that the fleet harness has now.
    "sched": {"fcfs", "srpf", "vft", "none", "aging", "attained", "vtc"},
    "admit_order": {"fifo", "warm", "none"},
    "sandbox_runtime": {"process", "firecracker", "mock", "none"},
}
FLAGS = {"dirty", "io_gate", "offload", "enforce_eager"}

# Contract 2.3. Text that must never be in a string value of any column.
# These are the generic patterns. An operator adds more at run time: see
# ``extra_leak_patterns``.
# The patterns and the rules are the shared ones (copack_agents/leak_check.py), which every
# writer uses too. This file lists no deny pattern of its own.
LEAK_PATTERNS = list(_leak.GENERIC_LEAK_PATTERNS)
PATH_PATTERN = _leak.PATH_RULE
LEAK_PATTERNS_ENV = _leak.LEAK_PATTERNS_FILE_ENV
_extra_cache: tuple[str, float, list[Any]] | None = None


def extra_leak_patterns() -> list[Any]:
    """Deny patterns of the file that ``COPACK_LEAK_PATTERNS_FILE`` names, from the shared loader.

    One regular expression per line. Lines that start with ``#`` and empty
    lines are ignored. Unset means no extra patterns. The file is never part
    of the repo. A file that is named but cannot be read, or a line that is
    not a regular expression, is an error: a check that cannot run must not
    pass. A pattern is named by its number among the pattern lines, never by
    its text.
    """
    global _extra_cache
    name = os.environ.get(LEAK_PATTERNS_ENV, "")
    if not name:
        return []
    try:
        mtime = os.stat(name).st_mtime
    except OSError as e:
        raise RowError(f"{LEAK_PATTERNS_ENV} names a file that cannot be read ({e.strerror})") from None
    if _extra_cache and _extra_cache[0] == name and _extra_cache[1] == mtime:
        return _extra_cache[2]
    try:
        out = _leak.load_leak_patterns(name)[len(_leak.GENERIC_LEAK_PATTERNS):]
    except _leak.LeakRuleError as e:
        raise RowError(str(e)) from None
    _extra_cache = (name, mtime, out)
    return out


_GENERIC = [p for p in _leak.load_leak_patterns("") if p.pattern != _leak.DECIMAL_RULE]

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA16_RE = re.compile(r"^([0-9a-f]{16})?$")
_WORKLOAD_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")
_UTC_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
_EXPERIMENT_RE = re.compile(r"^(DRY|OLD|E\d\d[a-z]?)$")
_EVICT_RE = re.compile(r"^[a-z0-9_]+$")
_CELL_EXTRA_RE = re.compile(r"^[a-z0-9_]+=[^;=,]+(;[a-z0-9_]+=[^;=,]+)*$")
_METRIC_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# Metric columns each harness writes at df43d56 (the headers of the files in
# results/). A column outside its harness's set is reported as unknown.
# kv_sim wrote no results file at df43d56, so it has no list.
_GPU = (
    "gpu_util_avg_pct gpu_util_p95_pct gpu_mem_bw_avg_pct gpu_vram_peak_mb gpu_vram_total_mb "
    "gpu_power_avg_w gpu_temp_max_c host_cpu_avg_pct"
)
KNOWN_METRICS: dict[str, frozenset[str]] = {
    "messy": frozenset((
        "mode n_agents mix_simple mix_medium mix_complex mix_sleeper completed_turns nominal_sb_gb "
        "makespan_s turns_per_min gen_toks_per_s ttft_p50_ms ttft_p95_ms simple_ttft_p95_ms "
        "medium_ttft_p95_ms complex_ttft_p95_ms complex_cold_t0_p50_ms complex_warm_p50_ms "
        "complex_kv_speedup_x max_ctx_est_toks vllm_gpu_kv_hit_pct vllm_offload_kv_hit_pct "
        "vllm_total_kv_hit_pct vllm_kv_tokens_reused_m vllm_gpu_kv_peak_pct wake_p50_ms wake_p95_ms "
        "simple_avg_done_s complex_avg_done_s " + _GPU + " sb_ram_peak_mb sb_kernel_peak_mb "
        "peak_live_sandboxes kv_gc_files_deleted freezes restores avg_freeze_mb io_gate_yields "
        "oom_kills verified_agents errors first_error nvme_read_gb nvme_write_gb nvme_used_pct"
    ).split()),
    "real_agent": frozenset((
        "mode n_agents turns_per_agent completed_turns sandbox_ram_cap_mb nominal_sb_gb makespan_s "
        "avg_agent_done_s turns_per_min ttft_p50_ms ttft_p95_ms wake_p50_ms wake_p95_ms tool_p50_ms "
        "tool_p95_ms gen_toks_per_s " + _GPU + " sb_ram_peak_mb sb_kernel_mb sb_kernel_peak_mb "
        "peak_live_sandboxes active_set_peak active_set_final_cap kv_gc_files_deleted freezes restores "
        "avg_freeze_mb io_gate_yields oom_kills verified_agents errors first_error nvme_read_gb "
        "nvme_write_gb nvme_used_pct vllm_gpu_kv_hit_pct vllm_offload_kv_hit_pct vllm_total_kv_hit_pct "
        "ttft_degradation_x tool_degradation_x"
    ).split()),
    "density": frozenset((
        "workload mode n_ok status live_vms ram_cur_mb ram_peak_mb swap_peak_mb kernel_mb pagetables_mb "
        "slab_mb shmem_mb oom_kills disk_delta_gb ssd_read_gb ssd_write_gb wake_p50_ms wake_p95_ms "
        "wake_max_ms elapsed_s coord_rss_mb uffd_rss_mb host_avail_drop_gb"
    ).split()),
    "vllm_bench": frozenset((
        "policy priority makespan_s ttft_p50_ms ttft_p95_ms short_p95_ms heavy_p95_ms heavy_max_ms "
        "nvme_read_gb nvme_write_gb cpu_buf ctx_tokens cold_ms gpu_hit_ms reload_ms speedup_vs_cold "
        "nvme_read_mb"
    ).split()),
    "fc_e2e": frozenset((
        "trace profile mode kv_gb sb_gb sleep_floor_s makespan_s ttft_p50_ms ttft_p95_ms wait_p95_ms "
        "turn_p95_s sb_write_mb sb_read_mb kv_read_mb kv_cpu_hits ram_peak_gb swap_peak_gb trims diffs "
        "restores io_gate_yields oom_kills errors"
    ).split()),
    "fc_micro": frozenset((
        "backend smart_mode cycles passed final_verify wake_p50_ms wake_max_ms touch_p50_ms avg_diff_mb "
        "uffd_coalesced_pages uffd_prefetch_pages rng_unique"
    ).split()),
}


# Columns that say what ended a run: end_cause, swap_full and the runtime columns of a VM
# runtime. planned_turns is the count of turns that a run was asked for: the fleet failure
# rule needs it.
# The columns of the agent-aware swap mode (one cgroup per VM, reclaim at the end of a turn,
# read-back before a re-wake): the totals that the mode's columns() gives for a row. Each is a
# whole number of 0 or more, or empty when a file could not be read. aswap_void counts the
# read-backs that are void: pages were in swap and none was read, or the swapped pages could
# not be found. A run with a void read-back did not run the mode it is named for.
ASWAP_COLUMNS = ("aswap_reclaim_writes", "aswap_reclaim_refused", "aswap_reclaim_short", "aswap_reclaim_skipped",
                 "aswap_asked_kib", "aswap_reclaimed_kib", "aswap_readbacks", "aswap_swap_seen_kib",
                 "aswap_readback_kib", "aswap_unread_kib", "aswap_void", "aswap_parked", "aswap_vm_gone",
                 "aswap_admission", "aswap_swappiness", "aswap_reclaim_pct")
ASWAP_VOID_COLUMN = "aswap_void"
ASWAP_ROW_VOID_COLUMN = "aswap_row_void"  # the verdict of the mode itself on its row: 0 or 1
# Columns of the two wake harnesses (wakes at once, the cost of a wake) may hold a list of
# numbers: one value for each wake.
LIST_COLUMN_PREFIXES = ("burst_", "cost_")
_AMENDED = frozenset({"end_cause", "swap_full", "planned_turns", "freeze_failures", "freeze_rollbacks",
                      "stall_limit", "verify_planned", "hook_calls", "hook_errors"} | set(ASWAP_COLUMNS))
KNOWN_METRICS = {h: cols | _AMENDED for h, cols in KNOWN_METRICS.items()}


class RowError(ValueError):
    """A results row or file breaks contract 2. Nothing from it may be used."""


# The column that says what ended a run, and its closed list of values. The validator takes
# a row without the column (a DRY row need not have it), and any other value is refused. A
# row of a planned experiment without it cannot be judged: the failure rule stops the build.
END_CAUSE_COLUMN = "end_cause"
END_CAUSES = ("target_reached", "oom_kill", "admission_timeout", "rpc_timeout", "step_timeout", "ttft_limit",
              "sweep_failed", "disk_full", "harness_error")
# A density run that stalled is written as end_cause=step_timeout with the memory limit that
# stalled it in this column. Empty, or one of these two cgroup limits.
STALL_LIMIT_COLUMN = "stall_limit"
STALL_LIMITS = ("memory.max", "memory.high")

# Columns that hold a time or a count. A negative value in one is refused: a
# writer that prints -1 for "no value" would otherwise move a mean.
_TIME_COLUMN_RE = re.compile(r"_(ms|s)$")
_COUNT_SUFFIXES = ("_kills", "_agents", "_turns", "_blocks", "_yields", "_vms", "_toks", "_tokens", "_calls",
                   "_pages", "_deleted", "_sandboxes", "_hits", "_reloads", "_rollbacks", "_failures")
_COUNT_PREFIXES = ("n_", "mix_", "evicted_")
_COUNT_NAMES = {"seed", "fleet_n", "errors", "freezes", "restores", "evictions", "inserts", "touches", "trims",
                "diffs", "cycles", "samples", "rollbacks"}


def is_count(column: str) -> bool:
    """True for a column that holds a count."""
    return column in _COUNT_NAMES or column.endswith(_COUNT_SUFFIXES) or column.startswith(_COUNT_PREFIXES)


def is_time_or_count(column: str) -> bool:
    """True for a column that cannot be negative: a time (``_ms``, ``_s``) or a count."""
    return bool(_TIME_COLUMN_RE.search(column)) or is_count(column)


# A number in a results file is a plain decimal number: the digits 0 to 9, one optional
# point, an optional sign and an optional exponent. Python's float() takes more ("1_0" is
# 10, and digits of other scripts are read as numbers), so the text is matched first.
_PLAIN_NUMBER_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$", re.ASCII)


def as_number(value: object) -> float | None:
    """A cell as a float. Empty, text, a bool, NaN and infinity give None.

    Text that is not a plain decimal number gives None too, also when
    Python's ``float()`` would read it (``check_row`` refuses such a cell).
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        x = float(value)
    else:
        text = str(value).strip()
        if not _PLAIN_NUMBER_RE.match(text):
            return None
        x = float(text)
    return x if math.isfinite(x) else None


def odd_number_text(value: object) -> bool:
    """True for text that Python reads as a finite number and that is not a plain decimal number."""
    if not isinstance(value, str) or _PLAIN_NUMBER_RE.match(value.strip()):
        return False
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def leak_matches(value: str) -> list[str]:
    """Return the shared leak rules that ``value`` matches (contract 2.3).

    A run-time pattern is named by its position in its file, not by its text,
    so an error message never repeats what the operator's file holds.

    The shared rule on decimal places is left out here. It is a rule for a
    writer, a CSV file gives every number as text, and a row whose writer did
    not round must still be read.
    """
    hits = [p.pattern for p in _GENERIC + extra_leak_patterns() if p.search(value)]
    return hits + [hit for hit in (_leak.find_ipv4(value), _leak.find_ipv6(value)) if hit]


def check_row(row: dict[str, object], where: str = "row") -> list[str]:
    """Return every way ``row`` breaks contract 2. An empty list means the row is good.

    ``row`` must be typed: integers for the integer columns (``read_rows`` does
    that for CSV). Unknown metric columns are not a problem here: see
    ``unknown_columns``.
    """
    bad: list[str] = []

    def problem(msg: str) -> None:
        bad.append(f"{where}: {msg}")

    for name, typ in COMMON:
        if name not in row:
            problem(f"missing column {name}")
            continue
        v = row[name]
        if typ is int and (isinstance(v, bool) or not isinstance(v, int)):
            problem(f"{name} must be an integer, got {v!r}")
            continue
        if typ is str and not isinstance(v, str):
            problem(f"{name} must be a string, got {v!r}")
            continue
        if name in ENUMS and v not in ENUMS[name]:
            problem(f"{name}={v!r} is not one of {sorted(ENUMS[name])}")
        if name in FLAGS and v not in (0, 1):
            problem(f"{name} must be 0 or 1, got {v!r}")
    if bad:
        return bad  # the cross-field checks below need well-typed common columns

    if row["schema"] != SCHEMA:
        problem(f"schema must be {SCHEMA}")
    if not _COMMIT_RE.match(row["commit"]):  # type: ignore[arg-type]
        problem("commit must be 40 hex digits")
    if not re.match(r"^" + re.escape(str(row["harness"])) + r"-[0-9a-f]{16}$", str(row["run_id"])):
        problem("run_id must be <harness>-<16 hex>")
    for sha in ("patch_sha", "workload_sha"):
        if not _SHA16_RE.match(str(row[sha])):
            problem(f"{sha} must be empty or 16 hex digits")
    if not _WORKLOAD_RE.match(str(row["workload_id"])):
        problem("workload_id must match [A-Za-z0-9_.-]{1,48}")
    if int(row["fleet_n"]) < 0:  # type: ignore[call-overload]
        problem("fleet_n must be 0 or more")
    if not _UTC_RE.match(str(row["start_utc"])):
        problem("start_utc must be YYYY-MM-DDTHH:MM:SSZ")
    else:
        try:
            datetime.datetime.strptime(str(row["start_utc"]), "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            problem(f"start_utc {row['start_utc']} is not a date and time that exists")
    planned = str(row["experiment_id"]) not in ("DRY", "OLD")
    if planned and row["hash_seed"] == "random":
        problem("hash_seed=random in a planned experiment: the run cannot be repeated (set PYTHONHASHSEED=0)")
    if not _EXPERIMENT_RE.match(str(row["experiment_id"])):
        problem("experiment_id must be DRY, OLD or E and two digits with an optional letter")
    if not _EVICT_RE.match(str(row["evict"])):
        problem("evict must match [a-z0-9_]+")
    if row["hash_seed"] not in ("0", "random"):
        problem("hash_seed must be 0 or random")
    if (row["dirty"] == 1) != bool(row["patch_sha"]):
        problem("patch_sha is set exactly when dirty is 1")
    if row["offload"] == 0 and row["evict"] != "none":
        problem("evict must be none when offload is 0")
    extra = str(row["cell_extra"])
    if extra and not _CELL_EXTRA_RE.match(extra):
        problem("cell_extra must be key=value pairs joined with ;")
    keys = [kv.split("=")[0] for kv in extra.split(";") if kv]
    if keys != sorted(keys):
        problem("cell_extra keys must be sorted")
    if len(set(keys)) != len(keys):
        problem("cell_extra has a key twice")

    if END_CAUSE_COLUMN in row and row[END_CAUSE_COLUMN] not in END_CAUSES:
        problem(f"{END_CAUSE_COLUMN}={row[END_CAUSE_COLUMN]!r} is not one of {', '.join(END_CAUSES)}")
    if "swap_full" in row and as_number(row["swap_full"]) not in (0.0, 1.0):
        problem(f"swap_full must be 0 or 1, got {row['swap_full']!r}")
    if row.get(STALL_LIMIT_COLUMN) not in (None, "") + STALL_LIMITS:
        problem(f"{STALL_LIMIT_COLUMN} must be empty or one of {', '.join(STALL_LIMITS)}, "
                f"got {row[STALL_LIMIT_COLUMN]!r}")

    for name, v in row.items():
        if isinstance(name, str) and name.startswith(LIST_COLUMN_PREFIXES) and isinstance(v, list):
            # The wake harnesses write one value for each wake as a list. Every item is a number,
            # and -1 in a list means "not seen", so the rule against a negative time or count
            # does not hold here. No number of the build is read from a list. The leak patterns
            # run on the text of each item.
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v):
                problem(f"column {name} holds a list, and every item of it must be a number")
            else:
                for pat in dict.fromkeys(p for x in v for p in leak_matches(repr(x))):
                    problem(f"column {name} matches the leak pattern {pat}")
            continue
        if not isinstance(name, str) or (name not in COMMON_NAMES and not _METRIC_NAME_RE.match(name)):
            problem(f"column name {name!r} must match [a-z][a-z0-9_]*")
        elif is_time_or_count(name):
            x = as_number(v)
            if x is not None and x < 0:
                problem(f"column {name} is a time or a count and must not be negative, got {v!r}")
            # A count that is text ("many") cannot be judged by a failure rule. An empty cell is no value.
            if x is None and is_count(name) and v is not None and str(v).strip():
                problem(f"column {name} is a count and must hold a number, got {v!r}")
        if isinstance(name, str) and name.startswith("aswap_") and v is not None and str(v).strip():
            x = as_number(v)
            # A row of a mode that gives its own verdict (aswap_row_void) has more columns of the
            # class and of the mode than the list, text among them (aswap_rule, aswap_probe,
            # aswap_row_void_why) and times (aswap_rule_wait_ms). The list stays closed for a
            # row without the verdict, where an unknown name is most likely a misspelled one.
            own_verdict = row.get(ASWAP_ROW_VOID_COLUMN) is not None and str(row.get(ASWAP_ROW_VOID_COLUMN)).strip()
            if name not in ASWAP_COLUMNS and own_verdict:
                if x is not None and x < 0:
                    problem(f"column {name} must not be negative, got {v!r}")
            elif name not in ASWAP_COLUMNS:
                problem(f"column {name} is not a column of the agent-aware swap mode ({', '.join(ASWAP_COLUMNS)})")
            elif x is None or x < 0 or x != int(x):
                problem(f"column {name} must hold a whole number of 0 or more, got {v!r}")
        if name not in COMMON_NAMES and odd_number_text(v):
            problem(f"column {name}: {v!r} is not a plain decimal number (the digits 0 to 9, a point, a sign, "
                    "an exponent), but Python would read it as one")
        # A value is a string, a number or null. The leak patterns run on every one of them:
        # on a string as it is, and on the text of a number.
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            problem(f"column {name} must hold a string, a number or null, got a {type(v).__name__}")
            continue
        # A number is checked as the text the file holds, and as its plain decimal form too
        # (1.23456789012e11 holds a 12-digit number that its text does not show).
        texts = [v] if isinstance(v, str) else list(dict.fromkeys(
            [getattr(v, "text", repr(v)), repr(int(v)) if isinstance(v, int) else repr(float(v))]))
        for pat in dict.fromkeys(p for t in texts for p in leak_matches(t)):
            problem(f"column {name} matches the leak pattern {pat}")
    return bad


def unknown_columns(row: dict[str, object]) -> list[str]:
    """Metric columns that the row's harness did not write at df43d56."""
    known = KNOWN_METRICS.get(str(row.get("harness")))
    if known is None:
        return []
    return sorted(k for k in row if k not in COMMON_NAMES and k not in known and not k.startswith("_"))


def validate_row(row: dict[str, object], where: str = "row", *, strict_columns: bool = False) -> None:
    """Raise ``RowError`` if the row breaks the contract."""
    bad = check_row(row, where)
    if strict_columns:
        bad += [f"{where}: unknown column {c}" for c in unknown_columns(row)]
    if bad:
        raise RowError("; ".join(bad))


_INT_TEXT_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class _IntText(int):
    """An integer of a JSON file that keeps the text the file holds."""

    def __new__(cls, text: str) -> "_IntText":
        obj = super().__new__(cls, text)
        obj.text = text
        return obj


class _FloatText(float):
    """A float of a JSON file that keeps the text the file holds."""

    def __new__(cls, text: str) -> "_FloatText":
        obj = super().__new__(cls, text)
        obj.text = text
        return obj


def _no_constant(name: str) -> float:
    raise ValueError(f"{name} is not a value a results file may hold")


def loads_keeping_number_text(line: str) -> object:
    """``json.loads`` whose numbers keep their text, so the leak rule checks what the file holds.

    ``NaN`` and ``Infinity`` are not JSON and are refused.
    """
    return json.loads(line, parse_int=_IntText, parse_float=_FloatText, parse_constant=_no_constant)


def _read_csv(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        header = rd.fieldnames or []
        if header[: len(COMMON_NAMES)] != COMMON_NAMES:
            raise RowError(f"{path.name}: the 30 common columns must come first, in the contract order")
        if len(set(header)) != len(header):
            raise RowError(f"{path.name}: a column name is in the header twice")
        rows: list[dict[str, object]] = []
        for n, raw in enumerate(rd, 2):
            if None in raw or any(v is None for v in raw.values()):
                raise RowError(f"{path.name} line {n}: the row does not have the header's number of cells")
            row: dict[str, object] = dict(raw)
            for name in INT_COLUMNS:
                # Digits only: Python's int() also takes " 7", "007", "1_0" and "-3".
                if not _INT_TEXT_RE.match(raw[name]):
                    raise RowError(f"{path.name} line {n}: {name} must be an integer written in digits, "
                                   f"got {raw[name]!r}")
                row[name] = int(raw[name])
            row["_where"] = f"{path.name}:{n}"
            rows.append(row)
    return rows


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = loads_keeping_number_text(line)
        except json.JSONDecodeError as e:
            raise RowError(f"{path.name} line {n}: not JSON ({e.msg})") from None
        except ValueError as e:
            raise RowError(f"{path.name} line {n}: {e}") from None
        if not isinstance(row, dict):
            raise RowError(f"{path.name} line {n}: a row must be a JSON object")
        # Key order has no meaning in JSON, so only the CSV header's order is checked.
        row["_where"] = f"{path.name}:{n}"
        rows.append(row)
    return rows


def _renamed(row: dict[str, object], rename, where: str) -> dict[str, object]:
    """A row with each column name passed through ``rename``. Two columns with one new name are an error."""
    out: dict[str, object] = {}
    for name, value in row.items():
        new = rename(name) if isinstance(name, str) else name
        if new in out or (new != name and new in row):
            raise RowError(f"{row.get('_where', where)}: the column {name!r} gets the name {new!r}, which another "
                           "column of the row has, so one of the two values would be lost")
        out[new] = value
    return out


def read_rows(path: Path | str, *, strict_columns: bool = False, rename=None) -> list[dict[str, object]]:
    """Read and check a results file (``.csv`` or ``.jsonl``).

    Each returned row has one extra key, ``_where`` (``<file name>:<line>``).
    Raises ``RowError`` on the first file that breaks the contract. A CSV file
    holds one harness. ``rename`` maps a column name to the name the row is
    checked and returned under (``loaders.harness_column_name``).
    """
    path = Path(path)
    if path.suffix == ".csv":
        rows = _read_csv(path)
    elif path.suffix == ".jsonl":
        rows = _read_jsonl(path)
    else:
        raise RowError(f"{path.name}: a results file is .csv or .jsonl")
    if rename is not None:
        rows = [_renamed(row, rename, path.name) for row in rows]
    bad: list[str] = []
    for row in rows:
        where = str(row["_where"])
        body = {k: v for k, v in row.items() if k != "_where"}
        bad += check_row(body, where)
        if strict_columns:
            bad += [f"{where}: unknown column {c}" for c in unknown_columns(body)]
    if path.suffix == ".csv" and len({r["harness"] for r in rows}) > 1:
        bad.append(f"{path.name}: a CSV file holds one harness")
    ids = [r["run_id"] for r in rows]
    if len(set(ids)) != len(ids):
        bad.append(f"{path.name}: a run_id is in the file twice")
    if bad:
        raise RowError("; ".join(bad))
    return rows
