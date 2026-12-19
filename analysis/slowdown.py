"""The next-command slowdown of a cell against its reference, split into the admission wait and the rest.

Input: the commands of one run of a cell and of the reference run of the
same replicate (``commands.csv``, ``loaders.read_commands``). A pair is the
same agent, turn and step in both. For a pair, with ``since`` the time from
the turn's arrival to the command's end:

- slowdown = cell ``since`` / reference ``since``
- its admission part = cell admission wait / reference ``since``
- its rest = (cell ``since`` - cell admission wait) / reference ``since``

So the two parts add up to the slowdown, pair by pair. Over a run, the same
split of the ratio of sums adds up too (``wait_part + rest_part == of_sums``).
Percentiles do not add, so the run also gets the p50 and p95 of the slowdown
and of the slowdown without the admission wait.

Fixed rules, none of which reads a result:

- A replayed sleep (``op`` = ``SLEEP``) is a hold and not a command, so it is
  in no pair.
- A reference command whose ``since`` is 0 has no ratio and is in no pair.
- The run is void when fewer than 90% of the reference's commands have a
  pair (the plan's rule), and the function refuses it.
- A command that did not succeed (``ok`` is not 1), in the cell or in the
  reference, is refused: its time is not the time of the work.
- A percentile is the nearest rank: the value at position ceil(q x n).

The admission wait is the column ``admission_wait_ms`` of the cell's
commands. A cell whose commands do not have it cannot be split, and that is
an error. The reference has no admission wait to take off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import stats

WAIT_COLUMN = "admission_wait_ms"
SINCE_COLUMN = "since_arrival_ms"
NOT_A_COMMAND = ("SLEEP",)
# Times of a command from the run's start, in seconds, and the wake before it, in ms.
START_COLUMN, ARRIVAL_COLUMN, WAKE_COLUMN = "start_s", "arrival_s", "wake_ms"
PART_OF_COLUMN = {WAIT_COLUMN: "admission", WAKE_COLUMN: "wake"}
MIN_PAIRED_SHARE = 0.90
# The columns of a row that stand beside the slowdown of a cell.
RESERVE_COLUMN = "admission_reserve"
COUNTERS = ("oom_kills", "reserve_waits")
PEAK_COLUMN = "peak_reserved_mb"


class SlowdownError(ValueError):
    """The commands of a cell and its reference do not give a slowdown."""


@dataclass(frozen=True)
class Slowdown:
    """One run of a cell against the reference run of the same replicate."""

    pairs: int
    reference_commands: int  # the reference's commands that could have a pair
    p50: float
    p95: float
    rest_p50: float  # the slowdown without the admission wait
    rest_p95: float
    of_sums: float  # sum of the cell's times over the sum of the reference's times
    wait_part: float  # the admission wait in of_sums
    rest_part: float  # the rest; wait_part + rest_part == of_sums
    waited: int  # pairs with an admission wait above 0
    # What wait_part holds: "admission" (the cell's file has admission_wait_ms) or "wake" (it has
    # not: the wake before the command, which holds the wait at admission and the restore together).
    part: str = "admission"
    reference_ms: float = 0.0  # the sum of the reference's times over the pairs: what both parts are divided by

    @property
    def paired_share(self) -> float:
        return self.pairs / self.reference_commands


def percentile(values: list[float], q: float) -> float:
    """The nearest-rank percentile: the value at position ceil(q x n) of the sorted values."""
    if not values or not 0.0 < q <= 1.0:
        raise ValueError("a percentile needs values and a q above 0 and at most 1")
    return sorted(values)[math.ceil(q * len(values)) - 1]


def _key(cmd: dict) -> tuple:
    return (cmd["agent_id"], cmd["turn"], cmd["step"])


def _commands(cmds: list[dict], what: str) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for cmd in cmds:
        if cmd.get("op") in NOT_A_COMMAND:
            continue
        if cmd.get("ok") != 1:
            # The time of a command that failed is not the time of the work, in the cell or the reference.
            raise SlowdownError(f"{what}: command {_key(cmd)} did not succeed (ok={cmd.get('ok')!r}). A run with "
                                "a failed command is a failed run and has no slowdown")
        if not isinstance(cmd.get(SINCE_COLUMN), (int, float)) or cmd[SINCE_COLUMN] < 0:
            raise SlowdownError(f"{what}: command {_key(cmd)} has no {SINCE_COLUMN} of 0 or more")
        if _key(cmd) in out:
            raise SlowdownError(f"{what}: command {_key(cmd)} is there twice")
        out[_key(cmd)] = cmd
    return out


def before_horizon(cmds: list[dict], horizon_ms: float) -> tuple[list[dict], int]:
    """The commands that start before the horizon of the fleet file, and the count of those dropped.

    A wake that waits for admission is not cut at the horizon. When the cut
    agents free memory, the wake goes on and its commands run after the
    horizon, in a gated mode only. Such a command is not part of the window
    that every mode ran, so it is dropped before a pair is made. A command
    with no ``start_s`` cannot be placed, and that is an error.
    """
    if not isinstance(horizon_ms, (int, float)) or isinstance(horizon_ms, bool) or horizon_ms <= 0:
        raise SlowdownError("the horizon is a time in ms above 0")
    kept = []
    for cmd in cmds:
        start = cmd.get(START_COLUMN)
        if not isinstance(start, (int, float)) or isinstance(start, bool):
            raise SlowdownError(f"command {_key(cmd)} has no {START_COLUMN}, so it cannot be held against the horizon")
        if start * 1000.0 < horizon_ms:
            kept.append(cmd)
    return kept, len(cmds) - len(kept)


def lease_waits(cmds: list[dict]) -> dict[tuple, float]:
    """The lease wait of each tool, in ms: (agent, turn) to ``start_s - arrival_s - wake_ms`` of its first command.

    The time from a tool's arrival to the start of its first command holds
    the wake and the wait for the sandbox's lease. The wake has its own
    column, so the rest is the lease wait. It is reported apart: it is in
    ``since_arrival_ms`` and it is not an admission wait. The first command
    is the one with the smallest step that is not a replayed sleep.
    """
    first: dict[tuple, dict] = {}
    for cmd in cmds:
        if cmd.get("op") in NOT_A_COMMAND:
            continue
        tool = (cmd["agent_id"], cmd["turn"])
        if tool not in first or cmd["step"] < first[tool]["step"]:
            first[tool] = cmd
    out: dict[tuple, float] = {}
    for tool, cmd in sorted(first.items()):
        parts = [cmd.get(c) for c in (START_COLUMN, ARRIVAL_COLUMN, WAKE_COLUMN)]
        if any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in parts):
            raise SlowdownError(f"command {_key(cmd)} lacks a number in {START_COLUMN}, {ARRIVAL_COLUMN} or "
                                f"{WAKE_COLUMN}, so its lease wait cannot be made")
        out[tool] = (parts[0] - parts[1]) * 1000.0 - parts[2]
    return out


def split(cell_cmds: list[dict], ref_cmds: list[dict]) -> Slowdown:
    """The slowdown of one run against its reference run, with the admission wait apart."""
    cell, ref = _commands(cell_cmds, "cell"), _commands(ref_cmds, "reference")
    ref = {k: c for k, c in ref.items() if c[SINCE_COLUMN] > 0}  # a time of 0 has no ratio
    if not ref:
        raise SlowdownError("the reference has no command with a time above 0")
    keys = sorted(set(cell) & set(ref))
    if len(keys) < MIN_PAIRED_SHARE * len(ref):
        raise SlowdownError(f"{len(keys)} of the reference's {len(ref)} commands have a pair, which is under "
                            f"{MIN_PAIRED_SHARE:.0%}: the run is void")
    # The part that is taken off: the admission wait where the cell's file has that column,
    # and the wake where it has not. No run gets a split that its file does not hold.
    column = WAIT_COLUMN if any(isinstance(cell[k].get(WAIT_COLUMN), (int, float)) for k in keys) else WAKE_COLUMN
    part = PART_OF_COLUMN[column]
    total, rest, waits = [], [], []
    for k in keys:
        wait, since = cell[k].get(column), cell[k][SINCE_COLUMN]
        if not isinstance(wait, (int, float)) or isinstance(wait, bool):
            raise SlowdownError(f"cell: command {k} has no {column}, so the slowdown cannot be split"
                                + ("" if column == WAIT_COLUMN else f" (the file has no {WAIT_COLUMN} either)"))
        if wait < 0 or wait > since:
            raise SlowdownError(f"cell: command {k} has {'an' if part == 'admission' else 'a'} {part} "
                                f"{'wait' if part == 'admission' else 'time'} of {wait:g} ms, outside 0 to its "
                                f"{SINCE_COLUMN} of {since:g} ms")
        total.append(since / ref[k][SINCE_COLUMN])
        rest.append((since - wait) / ref[k][SINCE_COLUMN])
        waits.append(wait)
    ref_sum = math.fsum(ref[k][SINCE_COLUMN] for k in keys)
    cell_sum = math.fsum(cell[k][SINCE_COLUMN] for k in keys)
    wait_sum = math.fsum(waits)
    return Slowdown(len(keys), len(ref), percentile(total, 0.50), percentile(total, 0.95), percentile(rest, 0.50),
                    percentile(rest, 0.95), cell_sum / ref_sum, wait_sum / ref_sum, (cell_sum - wait_sum) / ref_sum,
                    sum(1 for w in waits if w > 0), part, ref_sum)


def over_replicates(runs: list[Slowdown]) -> dict[str, object]:
    """The slowdown of a cell over its replicates.

    A slowdown is a ratio, so p50, p95 and the ratio of sums get the
    geometric mean with the Student t interval on the logs
    (``stats.cell_interval``). The admission part can be 0, so the two parts
    get the arithmetic mean, with their smallest and largest value.
    """
    if not runs:
        raise SlowdownError("no run")
    out: dict[str, object] = {"replicates": len(runs)}
    for name in ("p50", "p95", "rest_p50", "rest_p95", "of_sums"):
        out[name] = stats.cell_interval([getattr(r, name) for r in runs], "log", seed=name)
    for name in ("wait_part", "rest_part"):
        values = [getattr(r, name) for r in runs]
        out[name] = (stats.mean(values), min(values), max(values))
    return out


def _flag(value: object) -> bool | None:
    text = str(value).strip().lower()
    return {"1": True, "true": True, "0": False, "false": False}.get(text)


def counters(rows: list[dict]) -> dict[str, object]:
    """The kills and the admission counters of the rows of one cell, to stand beside its slowdown.

    Every row must say whether the admission reserve was on, and all rows of
    a cell must say the same. A count is given as its total with its smallest
    and largest value over the runs. The peak of the reserve is the largest.
    """
    if not rows:
        raise SlowdownError("no row")
    flags = {_flag(r.get(RESERVE_COLUMN)) for r in rows}
    if None in flags or len(flags) != 1:
        raise SlowdownError(f"every row of a cell names {RESERVE_COLUMN} (true or false), and all name the same; "
                            f"got {sorted(str(r.get(RESERVE_COLUMN)) for r in rows)}")
    out: dict[str, object] = {RESERVE_COLUMN: flags.pop(), "runs": len(rows)}
    for name in COUNTERS + (PEAK_COLUMN,):
        values = [r.get(name) for r in rows]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise SlowdownError(f"every row of a cell has a number in {name}")
        out[name] = max(values) if name == PEAK_COLUMN else (sum(values), min(values), max(values))
    return out


def _count_text(triple) -> str:
    """A count as its total with its range over the runs: ``7 (0 to 4)``."""
    return f"{triple[0]:g} ({triple[1]:g} to {triple[2]:g})"


def beside(cells: dict[str, tuple[list[Slowdown], list[dict]]]) -> list[dict[str, str]]:
    """One table row per cell: the slowdown, its two parts, the kills and the admission counters.

    ``cells`` maps a cell's label to its per-replicate slowdowns and its
    rows. Use it for a cell with the reserve on beside the same cell with the
    reserve off.
    """
    table = []
    for label, (runs, rows) in cells.items():
        s, c = over_replicates(runs), counters(rows)
        table.append({
            "cell": label, "admission_reserve": "on" if c[RESERVE_COLUMN] else "off", "runs": str(c["runs"]),
            "slowdown_p50": f"{s['p50'].mean:.2f}", "slowdown_p95": f"{s['p95'].mean:.2f}",
            "slowdown_p95_without_wait": f"{s['rest_p95'].mean:.2f}",
            "admission_part": f"{s['wait_part'][0]:.3f}", "rest_part": f"{s['rest_part'][0]:.3f}",
            "oom_kills": _count_text(c["oom_kills"]), "reserve_waits": _count_text(c["reserve_waits"]),
            "peak_reserved_mb": f"{c[PEAK_COLUMN]:g}",
        })
    return table
