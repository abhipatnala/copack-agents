"""The regime map: freeze against agent-aware swap, by memory budget per agent and by idle agents per active agent.

One cell of the map is one budget and one idle ratio. Its outcome is the
contrast of the freeze mode against the swap mode on one metric, over the
replicates that both ran:

- the gain is the percent change between the two geometric means, from one
  log ratio per replicate, with the Student t interval (``stats.paired_log``);
- ``freeze better`` or ``swap better`` when the 95% interval does not hold 0;
- ``no difference shown`` when it does, and when one pair gives no interval.

A cell is marked where the kernel-memory floor binds. That is a property of
the cell's design and not of its result: with N agents, k MiB of kernel
memory for each idle VM (measured in another experiment and given by the
caller) and a budget of B MiB, the share is N x k / B, and the floor binds
when the share is at or above ``FLOOR_SHARE``. The plan uses 40% for this.

``table`` gives the map as rows, ``figure`` as a grid for one column or two.
No rule here reads an outcome to choose a threshold, a cell or a run.

The build (``python3 -m analysis``) does not call this module. It computes
the slowdown of each run (``slowdown.py``) and prints it by cell. A caller
makes the map from those values with the functions here.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import stats
from .figures import DOUBLE_IN, INK, LIGHT, MUTED, NOTE_PT, PALE, SINGLE_IN, TICK_PT, TITLE_PT, WARM
from .pdf import Canvas

FLOOR_SHARE = 0.40  # the plan's share of the budget above which the kernel-memory floor binds
FREEZE, SWAP, NONE = "freeze better", "swap better", "no difference shown"
OUTCOMES = (FREEZE, SWAP, NONE)
_FILL = {FREEZE: PALE, SWAP: WARM, NONE: LIGHT}


class MapError(ValueError):
    """The values of a map cell do not give an outcome."""


@dataclass(frozen=True)
class MapCell:
    budget_mib_per_agent: float
    idle_per_active: float
    agents: int
    pairs: int
    gain: float  # percent, positive when the freeze mode is better
    lo: float | None
    hi: float | None
    outcome: str
    kernel_share: float  # N x k / budget
    floor_binds: bool


def kernel_share(agents: int, kernel_mib_per_vm: float, budget_mib: float) -> float:
    """The share of the budget that the kernel memory of every agent's VM would hold."""
    if agents <= 0 or kernel_mib_per_vm < 0 or budget_mib <= 0:
        raise MapError("a kernel share needs agents and a budget above 0, and a kernel size of 0 or more")
    return agents * kernel_mib_per_vm / budget_mib


def outcome_of(gain: float, lo: float | None, hi: float | None, *, exact: bool = False) -> str:
    """The outcome from a gain and its interval. ``exact``: every pair gave the same ratio."""
    if lo is None or hi is None:
        if exact and gain != 0:
            return FREEZE if gain > 0 else SWAP
        return NONE
    if lo > 0:
        return FREEZE
    if hi < 0:
        return SWAP
    return NONE


def map_cell(freeze: dict, swap: dict, *, agents: int, budget_mib: float, idle_per_active: float,
             kernel_mib_per_vm: float, lower_is_better: bool = True, floor_share: float = FLOOR_SHARE) -> MapCell:
    """One cell of the map from the two modes' values (replicate -> value of the metric)."""
    if set(freeze) != set(swap) or not freeze:
        raise MapError(f"the two modes of a map cell use the same replicates; got {sorted(freeze)} and {sorted(swap)}")
    p = stats.paired_log(freeze, swap)
    gain, lo, hi = p.gain(lower_is_better)  # type: ignore[union-attr]
    share = kernel_share(agents, kernel_mib_per_vm, budget_mib)
    exact = p.interval.method == "degenerate"  # type: ignore[union-attr]
    return MapCell(budget_mib / agents, idle_per_active, agents, len(freeze), gain, lo, hi,
                   outcome_of(gain, lo, hi, exact=exact), share, share >= floor_share)


def _ordered(cells: list[MapCell]) -> list[MapCell]:
    """Largest budget first, then the smallest idle ratio: the order of the grid's rows and columns."""
    return sorted(cells, key=lambda c: (-c.budget_mib_per_agent, c.idle_per_active))


def table(cells: list[MapCell]) -> list[dict[str, str]]:
    """The map as rows of text, one per cell."""
    return [{
        "budget_mib_per_agent": f"{c.budget_mib_per_agent:.1f}", "idle_per_active": f"{c.idle_per_active:.1f}",
        "agents": str(c.agents), "pairs": str(c.pairs), "gain_pct": f"{c.gain:.1f}",
        "lo": "" if c.lo is None else f"{c.lo:.1f}", "hi": "" if c.hi is None else f"{c.hi:.1f}",
        "outcome": c.outcome, "kernel_share_pct": f"{100.0 * c.kernel_share:.1f}",
        "floor": "binds" if c.floor_binds else "",
    } for c in _ordered(cells)]


def figure(cells: list[MapCell], *, single: bool, metric: str = "next-command slowdown, p95") -> Canvas:
    """The map as a grid: one row per budget per agent, one column per idle ratio.

    A cell's fill is its outcome, its text the gain with the interval. A
    cell where the floor binds has diagonal lines and the word ``floor``.
    """
    if not cells:
        raise MapError("a map needs at least one cell")
    budgets = sorted({c.budget_mib_per_agent for c in cells}, reverse=True)
    idles = sorted({c.idle_per_active for c in cells})
    by = {(c.budget_mib_per_agent, c.idle_per_active): c for c in cells}
    if len(by) != len(cells):
        raise MapError("a map has each budget and idle ratio once")
    left, top, row_h, legend_h = 62.0, 42.0, 30.0, 26.0
    c = Canvas(SINGLE_IN if single else DOUBLE_IN, (top + row_h * len(budgets) + legend_h + 4.0) / 72.0)
    col_w = (c.w - left - 6.0) / len(idles)
    c.text(c.w / 2, 9.0, "Gain of the freeze against agent-aware swap (%)", TITLE_PT - 0.5, anchor="middle", bold=True)
    c.text(c.w / 2, 18.5, metric, TICK_PT, anchor="middle")
    c.text(left + col_w * len(idles) / 2, 29.0, "idle agents per active agent", TICK_PT, anchor="middle")
    c.text(left - 4.0, top - 3.0, "MiB per agent", NOTE_PT, anchor="end")
    for j, idle in enumerate(idles):
        c.text(left + (j + 0.5) * col_w, top - 3.0, f"{idle:.1f}", TICK_PT, anchor="middle")
    for i, budget in enumerate(budgets):
        y = top + i * row_h
        c.text(left - 4.0, y + row_h / 2 + 2.5, f"{budget:.1f}", TICK_PT, anchor="end")
        for j, idle in enumerate(idles):
            x = left + j * col_w
            cell = by.get((budget, idle))
            if cell is None:
                c.rect(x, y, col_w, row_h, None, MUTED, 0.4, (1.0, 1.5))
                c.text(x + col_w / 2, y + row_h / 2 + 2.5, "not run", NOTE_PT, anchor="middle", colour=MUTED)
                continue
            c.rect(x, y, col_w, row_h, _FILL[cell.outcome], INK, 0.5)
            if cell.floor_binds:
                c.hatch(x, y, col_w, row_h, MUTED, step=5.0)
                c.text(x + 3.0, y + 7.0, "floor", NOTE_PT - 0.5, bold=True)
            c.text(x + col_w / 2, y + row_h / 2 + 1.0, f"{cell.gain:+.1f}", TICK_PT + 0.5, anchor="middle", bold=True)
            if cell.lo is not None and cell.hi is not None:
                c.text(x + col_w / 2, y + row_h - 4.0, f"[{cell.lo:.1f}, {cell.hi:.1f}]", NOTE_PT - 0.5, anchor="middle")
    y = top + row_h * len(budgets) + 8.0
    x = 6.0
    for name in OUTCOMES:
        c.rect(x, y, 8.0, 8.0, _FILL[name], INK, 0.4)
        c.text(x + 11.0, y + 6.5, name, NOTE_PT)
        x += 11.0 + c.text_width(name, NOTE_PT) + 8.0
    c.rect(6.0, y + 11.0, 8.0, 8.0, None, INK, 0.4)
    c.hatch(6.0, y + 11.0, 8.0, 8.0, MUTED, step=3.0)
    c.text(17.0, y + 17.5, "floor: the kernel-memory floor binds in this cell", NOTE_PT)
    return c
