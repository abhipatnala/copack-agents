"""Test C's smoke: the check-only report.

    python3 -m analysis.c8_smoke --runs <folder> --out <folder>

It reads the cells of plan ``c8-smoke`` under ``--runs`` and writes ``c8_smoke_report.txt``, the same text as its
standard output. Exit 0: every stop line holds. Exit 1: a stop line fails. Exit 2: a file cannot be read, or the
folder is not one run of the smoke. Exit 3: the report meets an error that it does not handle, a fault of the
analysis and not of the run's files. A stop message names a server and a column, and never a value of the rows.

Each line is ``<key> <scope>: <values>: <holds or fails>``; a line with no rule ends after its values. The scope is
``s<i>`` for a server, ``cell`` for the cell and ``step<k>`` for a probe step. Each cell's lines follow a line
``step cell: <kind>``. The two ``measure_`` lines are not stop lines: they pick the tested reading.

**The gate, the line ``calls``.** A rule holds only for a call that was read. One report reads one run of the smoke.
A run makes all of the smoke's calls or a part of them: ``full``, ``restart``, ``probe_alonea`` (the probe alone,
its server with the large tier), ``probe_aloneb`` (the same with the small tier) and ``probe_busy``. Each cell file
and void file of the run holds the run's list in its key ``smoke_calls``. The line holds only when each call of that
list has a cell file that is not void, and it prints the name of each call that is void or absent. A file with no
list, two files with other lists, a call that is in the folder twice and a cell of a call that the list does not
name each stop the report with exit 2.

**What the report never prints.** The smoke's full cell runs every rule, and its rows could show each rule's result
before the test's rules are fixed. So the report prints, for a server or a rule, no could, no got, no miss share, no
wait, no time to first token and no count of answered calls. A line for one server prints values only as follows:
``policy`` its rule, the stats file's mode and, for ``ttl_hold``, the constant. ``r``, ``counters_grew``,
``metrics_present`` and ``lost_sessions`` print values only when they fail. ``got_le_could``, the ``measure_``
lines, ``token_unit``, ``evicted``, ``stale_share``, ``unknown_share`` and ``empty_folders`` print no value for a server, also not when they fail:
a share, a growth, a peak or a ratio of one server follows its rule. ``disk`` prints one sum over the file-tier
folders and no folder's own size. The cell's lines name no server: one gap of r between the
servers, one mean wait and one token unit over all servers, the largest server peak of memory as one number, one
count each of refused prompts, of failed calls and of answered calls with no count of cached tokens, and one time
of the last call's end past the horizon. The script has no option that
prints more. Every limit comes from the entry ``order`` of ``analysis/contrasts_c8.json``.

**The lines of the full cell,** for each server: ``policy`` (the stats file's mode is the asked rule), for every
server but the corrected order's; ``corrected_order`` for that server ("loads" or "does not load" by the same test,
or "not planned" for the cell when no server runs that rule), which is no stop line: when the corrected order does
not load, the test runs without it. Then ``got_le_could`` (the hit counters' growth is at most could), ``r`` (tokens for each prompt character from the
counters against the same from the usage: at most ``r_gap_pct`` below, and at most that plus the share of the open
calls with no first token above), ``measure_sum`` and ``measure_gap`` (the answered calls' counts of cached tokens
are at most the counters' growth, and the gap is at most the could of the open calls plus ``r_gap_pct`` of the
growth), ``counters_grew``, ``metrics_present``, ``stale_share`` and ``unknown_share`` (for a server whose rule
reads the phase table: at most ``stale_share_pct`` of its evictions were made under a stale table, and at most as
many under an unknown phase that is not stale; in both the rule orders like LRU, and the test must not run on such
a rule; a stats file with no such count fails both, and 0 evictions in the file hold both; a corrected order that
did not load has neither line, also when its stats file shows another rule), ``evicted`` (for every
server with a stats file, whatever its rule: the file holds a count of evictions above 0; the test compares eviction
orders, and a server with no eviction on record has shown nothing about them; a corrected order that did not load
has no such line), ``lost_sessions``, ``token_unit`` (server tokens
for each fleet-file token inside ``token_unit_band``) and ``empty_folders`` (a server with no file tier wrote no KV
file). For the cell: ``tested_reading``, ``cached_field``, ``r_between_servers``, ``mean_wait``, ``token_unit``,
``refused_prompts`` (no call ended with HTTP 400), ``failed_calls`` (no call of calls.csv has the state failed,
whatever its error: the harness also writes an error inside an answer's stream as such a call, and the session goes
on), ``late_end`` (how long after the horizon the last call ended, with no rule: a stream that went silent stays
open past the horizon), ``start``, ``memory`` (the guests' and the host's memory inside
their limits, and no growth of the kernel's swap-out count and of its count of OOM kills: a growth above 0 fails the
line, and so does a growth that the cell file does not hold, for which the line says "not read"), ``disk``,
``t4_cut`` and ``swap``. A probe
step prints ``probe`` and, for a GPU hit, ``gpu_block``; the probe's cells print ``probe_ratio`` and ``probe_busy``.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from fractions import Fraction
from pathlib import Path

from . import c8_order as co
from .c8_order import C8Error, Cell, Server

REPORT_FILE = "c8_smoke_report.txt"
NOT_STOP = ("measure_sum", "measure_gap")  # they pick the tested reading and do not stop C
HIT_CASES, MISS_CASES = ("gpu_hit", "cpu_hit"), ("miss", "miss_small_tier")


def line(key: str, scope: str, values: str | None, holds: bool | None = None) -> tuple[str, str, bool | None]:
    parts = [x for x in (values, None if holds is None else ("holds" if holds else "fails")) if x]
    return key, f"{key} {scope}: " + ": ".join(parts), holds


def checked(key: str, scope: str, ok: bool, values: str) -> tuple[str, str, bool | None]:
    """A line whose values print only when it fails."""
    return line(key, scope, None if ok else values, ok)


def _hits(s: Server) -> float | None:
    h, e = s.growth("prefix_hits"), s.growth("ext_hits")
    return None if h is None or e is None else h + e


def _could(s: Server, r: Fraction | None, states: tuple[str, ...], block: int) -> int | None:
    if r is None:
        return None
    return sum(co.blocks(int(c["prefix_chars"] or 0) * r, block) for c in s.calls.values() if c["state"] in states)


def counting_chars(s: Server) -> int:
    """The prompt characters of the calls that count: answered, and open with a first token."""
    return s.count("answered_prompt_chars") + s.count("open_token_prompt_chars")


def r_counters(s: Server) -> Fraction | None:
    q, chars = s.growth("prefix_queries"), counting_chars(s)
    return None if q is None or not chars else Fraction(str(q)) / chars


def r_holds(s: Server, cfg: dict) -> tuple[bool, Fraction | None, Fraction | None]:
    """(r_counters - r_usage) divided by r_usage lies from -2% to 2% plus the open no-token share. The share is the
    prompt characters of the open calls with no first token over the prompt characters of the calls that count."""
    rc, ru, chars = r_counters(s), co.usage_r(s), counting_chars(s)
    if rc is None or not ru:
        return False, rc, ru
    share = Fraction(s.count("open_no_token_prompt_chars"), chars)
    gap, rel = Fraction(str(cfg["r_gap_pct"])) / 100, (rc - ru) / ru
    return -gap <= rel <= gap + share, rc, ru


def field_absent(s: Server, cfg: dict) -> bool:
    """The count of cached tokens is absent in more than no_cached_tokens_pct of the server's answered calls."""
    return s.lacks_cached(cfg)


def measure_holds(s: Server, cfg: dict) -> tuple[bool, bool]:
    """The two checks of the count for each call against the counters, for one server-cell: the sum of the answered
    calls' cached tokens is at most the hit counters' growth, and the gap between the two is at most the could of the
    open calls plus r_gap_pct of the growth."""
    hits = _hits(s)
    if field_absent(s, cfg) or hits is None:
        return False, False
    cached = s.count("cached_tokens")
    could_open = _could(s, co.usage_r(s), ("open_token", "open_no_token"), cfg["block_tokens"])
    gap_ok = could_open is not None and hits - cached <= could_open + cfg["r_gap_pct"] / 100 * hits
    return cached <= hits, gap_ok


def metrics_absent(cell: Cell, s: Server, cfg: dict) -> list[str]:
    names = [n for n in co.metric_names(cfg) if s.file_tier or n not in cfg["tier_metrics"]]
    absent = [n for n in names if s.row.get(f"m_{n}_start") in ("", None) or s.row.get(f"m_{n}_end") in ("", None)]
    rows = [r for r in (cell.metrics or []) if co._int(r.get("server"), "server of metrics.csv") == s.index]
    absent += [n for n in co.SAMPLE_METRICS if not any(r.get(n) not in ("", None) for r in rows)]
    return absent


def _col(rows: list[dict], name: str) -> list[float]:
    vals = [co._num(r.get(name), name) for r in rows]
    return [v for v in vals if v is not None]


def _mb(x: float | None) -> str:
    return co._f(x, 1)


def start_line(cell: Cell, cfg: dict) -> tuple[str, str, bool | None]:
    m = cell.meta
    ready = m.get("ready_s") or []
    vals = (f"start_s {m.get('start_s')}, ready_s {', '.join(str(x) for x in ready) or 'none'}, stop_s {m.get('stop_s')}, "
            f"empty_s {m.get('empty_s')}")
    start = m.get("start_s")
    return line("start", "cell", vals, isinstance(start, (int, float)) and start <= cfg["start_limit_s"])


def memory_line(cell: Cell, cfg: dict) -> tuple[str, str, bool | None]:
    host = cell.host or []
    guest, avail, shm = _col(host, "guest_rss_max_mb"), _col(host, "mem_available_mb"), _col(host, "shm_used_mb")
    size = _col(host, "shm_size_mb")
    peak = max((v for s in cell.servers for v in _col(host, f"server_mem_mb_s{s.index}")), default=None)
    g, a = max(guest, default=None), min(avail, default=None)
    swap, kills = co.kernel_growth(cell.meta, "pswpout_delta"), co.kernel_growth(cell.meta, "oom_kill_delta")
    vals = (f"largest guest {_mb(g)} MiB, lowest available {_mb(a)} MiB, shm peak {_mb(max(shm, default=None))} of "
            f"{_mb(max(size, default=None))} MiB, largest server peak {_mb(peak)} MiB, pswpout_delta "
            f"{'not read' if swap is None else swap}, oom_kill_delta {'not read' if kills is None else kills}")
    # The cell runs with no swap, so the growth of the kernel's swap-out count is 0. A growth that was not read fails
    # as one above 0 does: a reading that is absent is never a 0. The same holds for the growth of the kernel's count
    # of OOM kills: the line holds only when that growth is 0, so it never says "holds" beside a kill.
    ok = g is not None and a is not None and g <= cfg["guest_rss_limit_mb"] and a >= cfg["mem_available_floor_mb"] \
        and swap == 0 and kills == 0
    return line("memory", "cell", vals, ok)


def folder_peak(cell: Cell, s: Server) -> float | None:
    """The largest size of the server's KV folder over the samples. With the collector off a folder only grows, so
    this is its size at the cell's end, also when the sampler runs on after the folders are emptied."""
    return max(_col(cell.host or [], f"kv_dir_mb_s{s.index}"), default=None)


def disk_line(cell: Cell, cfg: dict) -> tuple[str, str, bool | None]:
    """One sum over the file-tier servers' folders, scaled by disk_scale_servers divided by their count, and holds
    or fails. It fails above the limit, and when the KV collector was on or deleted a file. No folder's own size
    prints, also not when the line fails: a folder's growth follows its server's rule."""
    grow = [folder_peak(cell, s) for s in cell.servers if s.file_tier]
    scaled = None if None in grow else (sum(grow) * cfg["disk_scale_servers"] / len(grow) if grow else 0.0)  # type: ignore[arg-type]
    m = cell.meta
    ok = scaled is not None and scaled <= cfg["disk_folders_limit_gib"] * 1024 and m.get("kv_gc_on") == 0 \
        and m.get("kv_gc_files_deleted") == 0
    return line("disk", "cell", f"scaled {_mb(scaled)} MiB", ok)


def policy_line(s: Server, cfg: dict) -> tuple[str, str, bool | None]:
    """The asked rule and the stats file's mode (and the constant, for ttl_hold): the server ran its rule."""
    mode = s.stats.get("mode") if s.stats else None
    vals = f"{s.rule} {mode if mode is not None else 'no stats file'}"
    if s.rule == co.TTL_HOLD:
        hold = s.stats.get("hold_reload_s_per_block") if s.stats else None
        vals += f" {hold if hold is not None else 'no constant'}"
    return line("policy", f"s{s.index}", vals, not co.policy_fault(s, cfg))


def corrected_lines(cell: Cell, cfg: dict) -> list[tuple[str, str, bool | None]]:
    """The server of the corrected order has its own line, by the same test as the policy line. It is no stop line:
    when that rule does not load, the test runs with no corrected order."""
    ss = [s for s in sorted(cell.servers, key=lambda s: s.index) if s.rule == co.CORRECTED_RULE]
    if not ss:
        return [line("corrected_order", "cell", "not planned")]
    return [line("corrected_order", f"s{s.index}", "does not load" if co.policy_fault(s, cfg) else "loads") for s in ss]


def server_lines(cell: Cell, cfg: dict) -> tuple[list[tuple[str, str, bool | None]], bool]:
    """The lines for each server of a full cell, key by key, and whether the tested reading falls to all_calls."""
    out: list[tuple[str, str, bool | None]] = []
    ss = sorted(cell.servers, key=lambda s: s.index)
    block = cfg["block_tokens"]
    out += [policy_line(s, cfg) for s in ss if s.rule != co.CORRECTED_RULE]
    out += corrected_lines(cell, cfg)
    for s in ss:
        hits, could = _hits(s), _could(s, co.usage_r(s), ("answered", "open_token"), block)
        out.append(line("got_le_could", f"s{s.index}", None, hits is not None and could is not None and hits <= could))
    for s in ss:
        ok, rc, ru = r_holds(s, cfg)
        out.append(checked("r", f"s{s.index}", ok, f"{co._f(None if rc is None else float(rc), 4)} "
                                                 f"{co._f(None if ru is None else float(ru), 4)}"))
    failed_measure = False
    for key, n in (("measure_sum", 0), ("measure_gap", 1)):
        for s in ss:
            ok = measure_holds(s, cfg)[n]
            failed_measure |= not ok
            out.append(line(key, f"s{s.index}", "field absent" if field_absent(s, cfg) else None, ok))
    for s in ss:
        h, q = _hits(s), s.growth("prefix_queries")
        grew_h, grew_q = h is not None and h > 0, q is not None and q > 0
        out.append(checked("counters_grew", f"s{s.index}", grew_h and grew_q,
                           f"hits {'yes' if grew_h else 'no'}, queries {'yes' if grew_q else 'no'}"))
    for s in ss:
        absent = metrics_absent(cell, s, cfg)
        out.append(checked("metrics_present", f"s{s.index}", not absent, ", ".join(absent)))
    for s in ss:
        # The test compares eviction orders, so a full cell in which a server has no eviction on record has shown
        # nothing about them. Every server with a stats file has this line, whatever its rule. Holds or fails only.
        # A corrected order that did not load has its own line and none here.
        if s.stats is None or (s.rule == co.CORRECTED_RULE and co.policy_fault(s, cfg)):
            continue
        n = s.stats.get("evictions")
        out.append(line("evicted", f"s{s.index}", None, isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0))
    for s in ss:
        if s.rule == co.NO_TABLE_RULE:
            continue
        if s.rule == co.CORRECTED_RULE and co.policy_fault(s, cfg):
            # The corrected order did not load, which its own line says: the server has no stats file, or its file
            # shows another rule. Its shares are then not the corrected order's, and this server alone never moves
            # the exit code: no line, as for the line evicted.
            continue
        # Holds or fails only: a share follows the server's rule. A stats file that is absent, or that lacks a count,
        # fails. A count of 0 evictions in the file holds: no eviction is on record under a stale or unknown phase.
        sh = co.table_shares(s)
        for key, share in (("stale_share", sh.stale), ("unknown_share", sh.unknown)):
            out.append(line(key, f"s{s.index}", None, sh.zero or (share is not None and share <= cfg["stale_share_pct"])))
    for s in ss:
        lost = co._int(s.row.get("lost_sessions"), "lost_sessions")
        out.append(checked("lost_sessions", f"s{s.index}", lost == 0, str(lost)))
    low, high = cfg["token_unit_band"]
    for s in ss:  # no value for one server, also not when it fails
        u = co.token_unit([co.token_counts(cell, [s])])
        out.append(line("token_unit", f"s{s.index}", None, u is not None and low <= u <= high))
    for s in ss:
        if s.file_tier:
            continue
        out.append(line("empty_folders", f"s{s.index}", None, folder_peak(cell, s) == 0))  # holds or fails only
    return out, failed_measure


def r_gap_pct(cell: Cell) -> float | None:
    """The gap in % between the lowest and the highest r from the usage, over the servers: (highest - lowest)
    divided by the lowest."""
    rs = [co.usage_r(s) for s in cell.servers]
    known = [r for r in rs if r]
    return float((max(known) - min(known)) / min(known) * 100) if known else None


def t4_line(cell: Cell) -> tuple[str, str, bool | None]:
    cut = cell.meta.get("cut_24")
    return line("t4_cut", "cell", "not in the cell file" if cut is None else ("cut" if cut else "no cut"))


def full_cell_lines(cell: Cell, cfg: dict) -> list[tuple[str, str, bool | None]]:
    out, falls = server_lines(cell, cfg)
    out.append(line("tested_reading", "cell", "all_calls" if falls else "common_calls"))
    out.append(line("cached_field", "cell", f"{sum(s.no_cached for s in cell.servers)} answered calls with no count"))
    out.append(line("r_between_servers", "cell", f"{co._f(r_gap_pct(cell), 2)}%"))
    out.append(line("mean_wait", "cell", f"{co._f(co.mean_wait(cell.servers), 2)} s"))
    out.append(line("token_unit", "cell", co._f(co.token_unit([co.token_counts(cell, cell.servers)]), 4)))
    failed = sum(s.count("failed_calls") for s in cell.servers)
    out.append(line("failed_calls", "cell", str(failed), failed == 0))
    out.append(line("late_end", "cell", late_end(cell)))
    out += [start_line(cell, cfg), memory_line(cell, cfg), disk_line(cell, cfg), t4_line(cell)]
    return out


def late_end(cell: Cell) -> str:
    """How far past the horizon the last call ended, in s, and 0 when no call ended after the horizon. One value over
    the cell.

    The two clocks do not start together. A call's end_s counts from the run's start, and the horizon counts from the
    fleet's start, which is later. The harness's result row holds both starts in ms (run_start_mono_ms, t0_mono_ms).
    So a call's lateness is end_s, less the gap of the two starts in s, less the horizon. The horizon is the row's own
    horizon_ms, the one that the harness ran with, and not the cell file's. The harness writes a stamp of 0 when it
    has none. So with the horizon or either stamp missing or 0 the line prints "not read".
    """
    row = cell.row or {}
    horizon = co._num(row.get("horizon_ms"), "horizon_ms of the result row")
    fleet0 = co._num(row.get("t0_mono_ms"), "t0_mono_ms of the result row")
    run0 = co._num(row.get("run_start_mono_ms"), "run_start_mono_ms of the result row")
    if not horizon or not fleet0 or not run0:
        return "not read"
    ends = [co._num(c.get("end_s"), "end_s of calls.csv") for s in cell.servers for c in s.calls.values()]
    late = [e - (fleet0 - run0) / 1000.0 - horizon / 1000.0 for e in ends if e is not None]
    return f"{max(0.0, max(late, default=0.0)):.1f} s"


def refused_line(cell: Cell) -> tuple[str, str, bool | None]:
    """One count over the cell: the harness's calls and the probe's steps that ended with HTTP 400."""
    n = co.refused_prompts([c for s in cell.servers for c in s.calls.values()] + (cell.probe or []))
    return line("refused_prompts", "cell", str(n), n == 0)


def _median(rows: list[dict], case: str) -> float | None:
    vals = [float(r["ttft_ms"]) for r in rows if r.get("case") == case and r.get("ttft_ms") not in ("", None)]
    return statistics.median(vals) if vals else None


def probe_lines(cell: Cell, cfg: dict) -> list[tuple[str, str, bool | None]]:
    out = []
    block, slack = cfg["block_tokens"], cfg["probe_hit_slack_tokens"]
    for r in sorted(cell.probe or [], key=lambda r: int(r["step"])):
        case, step = r.get("case", ""), f"step{r['step']}"
        ttft = co._num(r.get("ttft_ms"), "ttft_ms of probe.csv")
        cached = co._int(r.get("cached_tokens"), "cached_tokens of probe.csv")
        usage = co._int(r.get("usage_prompt_tokens"), "usage_prompt_tokens of probe.csv")
        ok_run = str(r.get("ok")) in ("1", "true", "True")
        vals = f"{case} {co._f(ttft, 1)} ms"
        if case in MISS_CASES:
            agrees = cached == 0
        elif case in HIT_CASES:  # the prefix for a hit: all of the prompt but at most probe_hit_slack_tokens
            agrees = cached is not None and usage is not None and usage - slack <= cached <= usage
        else:
            out.append(line("probe", step, vals))
            continue
        out.append(line("probe", step, f"{vals}, agrees {'yes' if agrees else 'no'}", ok_run and agrees))
        if case == "gpu_hit":
            out.append(line("gpu_block", step, None, cached is not None and cached % block == 0))
    return out


# The calls that a run of the smoke can make, by the step names of the run script, in their order. A run makes all
# five or a part of them, and each of its cell files and void files holds the run's own list (smoke_calls).
FULL, RESTART, ALONE_LARGE, ALONE_SMALL, BUSY = "full", "restart", "probe_alonea", "probe_aloneb", "probe_busy"
CALLS = (FULL, RESTART, ALONE_LARGE, ALONE_SMALL, BUSY)
STEP_NAMES = {FULL: "smoke_full", RESTART: "smoke_restart", ALONE_LARGE: "smoke_probe_alone, large tier",
              ALONE_SMALL: "smoke_probe_alone, small tier", BUSY: "smoke_probe_busy"}
ALONE = "probe_alone"  # a void probe alone whose file does not say which of the two it is


def call_of(kind: object, tiers: list, cfg: dict) -> str:
    """Which call a file is, from its kind. The probe alone runs twice: its server has the large tier (the first
    call), and then the small tier, whose size the config holds (the second)."""
    if kind == "smoke_probe_alone":
        small = max(t for t in (c["tier_bytes"] for c in cfg["conditions"]) if t != co.LARGE)
        return ALONE if not tiers else ALONE_SMALL if all(t == small for t in tiers) else ALONE_LARGE
    return {"smoke_full": FULL, "smoke_restart": RESTART, "smoke_probe_busy": BUSY}.get(kind, str(kind))  # type: ignore[call-overload]


def void_call(v: co.VoidFile, cfg: dict) -> str:
    servers = v.meta.get("servers")
    tiers = [s.get("tier_bytes") for s in servers if isinstance(s, dict)] if isinstance(servers, list) else []
    return call_of(v.kind, tiers, cfg)


def run_calls(cells: list[Cell], voids: list[co.VoidFile]) -> tuple[str, ...]:
    """The run's list of calls, which every cell file and void file of the run holds. A file with no list, a list
    that names another call or one call twice, and two files with other lists each stop the report."""
    lists: dict[tuple[str, ...], str] = {}
    for name, meta in [(c.name, c.meta) for c in cells] + [(v.name, v.meta) for v in voids]:
        calls = meta.get("smoke_calls")
        if "smoke_calls" not in meta:
            raise C8Error(f"cell {name}: the file has no key smoke_calls, so the calls of its run are not known")
        if not isinstance(calls, list) or not calls or len(set(map(str, calls))) != len(calls) or set(calls) - set(CALLS):
            raise C8Error(f"cell {name}: smoke_calls is a list of calls out of {', '.join(CALLS)}, each once")
        lists.setdefault(tuple(calls), name)
    if len(lists) > 1:
        (a, first), (b, second) = sorted(lists.items())[:2]
        raise C8Error(f"the files of the run hold two lists of calls: {', '.join(a)} in {first}, and {', '.join(b)} in "
                      f"{second}. One report reads one run of the smoke")
    return next(iter(lists)) if lists else ()


def cells_by_call(cells: list[Cell], named: tuple[str, ...], cfg: dict) -> dict[str, Cell]:
    """Each cell under its call. A call that is in the folder twice, and a cell of a call that the run's list does
    not name, stop the report."""
    out: dict[str, Cell] = {}
    for cell in cells:
        call = call_of(cell.meta["kind"], [s.tier_bytes for s in cell.servers], cfg)
        if call in out:
            raise C8Error(f"the call {call} is in the folder twice: {out[call].name} and {cell.name}. A call runs once")
        if call not in named:
            raise C8Error(f"cell {cell.name}: its call {call} is not in the run's list of calls ({', '.join(named)})")
        out[call] = cell
    return out


def cell_report(role: str, cell: Cell, alone: Cell | None, cfg: dict) -> list[tuple[str, str, bool | None]]:
    """The lines of one call. ``alone``: the probe alone with the large tier, which the busy probe is set against."""
    out = [line("step", "cell", STEP_NAMES.get(role, role))]
    if role == FULL:
        out += full_cell_lines(cell, cfg)
    elif role == RESTART:
        out.append(start_line(cell, cfg))
    if role in (ALONE_LARGE, ALONE_SMALL, BUSY):
        out += probe_lines(cell, cfg)
    if role == ALONE_LARGE:
        miss, hit = _median(cell.probe or [], "miss"), _median(cell.probe or [], "cpu_hit")
        ratio = miss / hit if miss is not None and hit else None
        out.append(line("probe_ratio", "cell", co._f(ratio, 2), ratio is not None and ratio >= cfg["probe_ratio_min"]))
    if role == BUSY:
        a = _median(alone.probe or [], "cpu_hit") if alone else None
        b = _median(cell.probe or [], "cpu_hit")
        diff = (b - a) / a * 100 if a and b is not None else None
        text = f"alone {co._f(a, 1)} ms, busy {co._f(b, 1)} ms, difference {co._f(diff, 1)}%"
        if diff is not None and abs(diff) >= cfg["probe_busy_pct"]:
            text += f", differs by {cfg['probe_busy_pct']}% or more"
        out.append(line("probe_busy", "cell", text))
    if role != RESTART:
        out.append(refused_line(cell))
    sw = cell.meta.get("swap_total_mb")
    out.append(line("swap", "cell", "absent" if sw is None else str(sw), sw == 0))
    return out


def calls_line(named: tuple[str, ...], by_call: dict[str, Cell], voids: list[co.VoidFile], cfg: dict
               ) -> tuple[str, str, bool | None]:
    """The gate of the report. It holds only when each call that the run's list names has a cell file that is not
    void. A rule of another line holds only for a call that was read, so a void or absent call fails here. The line
    prints the name of each such call, and no value."""
    # A call is void by its void file, or by a cell file that the run script marked void.
    void = {void_call(v, cfg) for v in voids} | {call for call, c in by_call.items() if c.meta.get("void")}
    absent = [call for call in named if call not in by_call and call not in void
              and not (call in (ALONE_LARGE, ALONE_SMALL) and ALONE in void)]
    order = {call: n for n, call in enumerate(CALLS)}
    parts = (["absent: " + ", ".join(absent)] if absent else []) + \
        (["void: " + ", ".join(sorted(void, key=lambda c: (order.get(c, len(order)), c)))] if void else [])
    return line("calls", "cell", "; ".join(parts) or f"{', '.join(named)} read and none void", not absent and not void)


def report_lines(cells: list[Cell], cfg: dict, voids: list[co.VoidFile] | None = None
                 ) -> list[tuple[str, str, bool | None]]:
    out: list[tuple[str, str, bool | None]] = []
    named = run_calls(cells, voids or [])
    by_call = cells_by_call(cells, named, cfg)
    for call in CALLS:
        if call in by_call:
            out += cell_report(call, by_call[call], by_call.get(ALONE_LARGE), cfg)
    out.append(calls_line(named, by_call, voids or [], cfg))
    return out


def build(cells: list[Cell], cfg: dict, voids: list[co.VoidFile] | None = None) -> tuple[str, int]:
    lines = report_lines(cells, cfg, voids)
    fails = [t.split(":")[0] for k, t, h in lines if h is False and k not in NOT_STOP]
    lines.append(line("smoke", "cell", f"{len(fails)} stop lines fail" + (f" ({', '.join(fails)})" if fails else ""),
                      not fails))
    return "\n".join(t for _, t, _ in lines) + "\n", (1 if fails else 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="the folder that holds the smoke's cells")
    ap.add_argument("--out", required=True, help=f"the folder for {REPORT_FILE}")
    args = ap.parse_args(argv)
    try:
        cfg = co.load_config()
        cells, voids = co.read_runs(args.runs, cfg, cfg["smoke_plan"], extra=True)
        if not cells and not voids:
            raise C8Error(f"the folder of runs holds no cell file of plan {cfg['smoke_plan']}")
        text, code = build(cells, cfg, voids)
        co.check_texts({REPORT_FILE: text})
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / REPORT_FILE).write_text(text, encoding="utf-8")
        print(text, end="")
        return code
    except C8Error as e:
        print("STOPPED: " + co._safe_line(str(e)), file=sys.stderr)
        return 2
    except OSError as e:
        print("STOPPED: " + co._safe_line(f"{Path(str(e.filename or 'a file')).name} cannot be read or written"),
              file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - no trace: a trace's last line can hold a value of the rows
        # Exit 3, not 2, as the test's reader gives: a 2 says "change the run's files or the command", and this is a
        # fault of the analysis.
        print(f"STOPPED: an error that the report does not handle ({type(e).__name__}); no report was written",
              file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
