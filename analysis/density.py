"""Density from a ramp of fleet sizes, plain and at a re-wake latency bound.

A ramp is the rows of one replicate of one cell at growing fleet sizes
(``fleet_n``), one row per size.

- A **good** step: its ``end_cause`` is ``target_reached``, every agent was
  verified (``verified_agents`` equals ``fleet_n``), every planned turn was
  answered (``completed_turns`` equals ``planned_turns``), and it has no OOM
  kill.
- The ramp **ends** at the first step that is not good. A row whose
  ``end_cause`` is not ``target_reached`` ends it, and so does a row that
  reached its target with an agent not verified, a turn not answered or an
  OOM kill. A larger fleet after that point does not count, also when it is
  good: the result gets a note.
- The **density** is the fleet size of the last good step before the end. A
  ramp whose first step is not good has the density 0.
- The **density at a bound** is the largest fleet size up to which the
  re-wake p95 stays at or below the bound: every good step from the first to
  that one is at or below it. It is never above the density. A later step
  that is under the bound again does not count, and the result gets a note.

The bounds are fixed before the runs (the plan proposes 1 s and 100 ms). No
rule here reads a result to choose a bound, a size or a run.

Over the replicates a density is a count, so a cell gets the mean with its
smallest and largest value, not an interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import stats
from .loaders import number

BOUNDS_MS = (1000.0, 100.0)  # the plan's two proposals for the re-wake p95
REWAKE_COLUMN = "wake_p95_ms"
TARGET_REACHED = "target_reached"


class DensityError(ValueError):
    """The rows of a ramp cannot give a density."""


@dataclass(frozen=True)
class Step:
    """One fleet size of a ramp."""

    n: int
    end_cause: str
    verified_agents: float
    completed_turns: float
    planned_turns: float
    oom_kills: float
    rewake_p95_ms: float | None
    run_id: str = ""

    def why_not_good(self) -> str:
        """Why the step is not good, or ``""``."""
        if self.end_cause != TARGET_REACHED:
            return f"end_cause={self.end_cause}"
        if self.oom_kills > 0:
            return f"oom_kills={self.oom_kills:g}"
        if self.verified_agents != self.n:
            return f"verified_agents={self.verified_agents:g} of {self.n}"
        if self.completed_turns != self.planned_turns:
            return f"completed_turns={self.completed_turns:g} of {self.planned_turns:g}"
        return ""


@dataclass
class RampDensity:
    density: int
    ended_at: int | None  # the fleet size of the step that ended the ramp; None when every step is good
    ended_by: str  # why, or "" when every step is good
    at_bound: dict[float, int] = field(default_factory=dict)  # bound in ms -> fleet size
    notes: list[str] = field(default_factory=list)


def step_of_row(row: dict[str, object], rewake_column: str = REWAKE_COLUMN) -> Step:
    """A ramp step from a results row. A row that lacks a column the rule needs is an error."""
    got = {}
    for name in ("verified_agents", "completed_turns", "planned_turns", "oom_kills"):
        got[name] = number(row.get(name))
        if got[name] is None:
            raise DensityError(f"run {row.get('run_id')}: no {name} value, so the step cannot be judged")
    if row.get("end_cause") in (None, ""):
        raise DensityError(f"run {row.get('run_id')}: no end_cause, so the step cannot be judged")
    return Step(int(row["fleet_n"]), str(row["end_cause"]), got["verified_agents"], got["completed_turns"],  # type: ignore[call-overload]
                got["planned_turns"], got["oom_kills"], number(row.get(rewake_column)), str(row.get("run_id", "")))


def ramp_density(steps: list[Step], bounds_ms: tuple[float, ...] = BOUNDS_MS) -> RampDensity:
    """The density of one ramp, and the density at each bound."""
    if not steps:
        raise DensityError("a ramp needs at least one step")
    steps = sorted(steps, key=lambda s: s.n)
    sizes = [s.n for s in steps]
    if len(set(sizes)) != len(sizes) or sizes[0] <= 0:
        raise DensityError(f"a ramp has each fleet size once, and sizes above 0; got {sizes}")
    good: list[Step] = []
    out = RampDensity(0, None, "")
    for i, step in enumerate(steps):
        why = step.why_not_good()
        if why:
            out.ended_at, out.ended_by = step.n, why
            later = [s.n for s in steps[i + 1:] if not s.why_not_good()]
            if later:
                out.notes.append(f"the ramp ended at N={step.n} ({why}); the larger fleet(s) {later} are good and "
                                 "do not count")
            break
        good.append(step)
    out.density = good[-1].n if good else 0
    for bound in bounds_ms:
        under = 0
        for i, step in enumerate(good):
            if step.rewake_p95_ms is None:
                raise DensityError(f"the step at N={step.n} has no re-wake p95, so the density at a bound of "
                                   f"{bound:g} ms cannot be judged")
            if step.rewake_p95_ms > bound:
                again = [s.n for s in good[i + 1:] if s.rewake_p95_ms is not None and s.rewake_p95_ms <= bound]
                if again:
                    out.notes.append(f"the re-wake p95 passed {bound:g} ms at N={step.n}; the larger fleet(s) "
                                     f"{again} are under it again and do not count")
                break
            under = step.n
        out.at_bound[bound] = under
    return out


@dataclass
class CellDensity:
    """The densities of one cell over its replicates: (mean, smallest, largest) for each number."""

    replicates: int
    density: tuple[float, int, int]
    at_bound: dict[float, tuple[float, int, int]]
    by_replicate: dict[object, RampDensity]
    notes: list[str]


def _summary(values: list[int]) -> tuple[float, int, int]:
    return (stats.mean([float(v) for v in values]), min(values), max(values))


def cell_density(ramps: dict[object, list[Step]], bounds_ms: tuple[float, ...] = BOUNDS_MS) -> CellDensity:
    """The density of a cell from the ramps of its replicates (replicate -> steps)."""
    if not ramps:
        raise DensityError("a cell needs at least one ramp")
    by = {rep: ramp_density(steps, bounds_ms) for rep, steps in sorted(ramps.items(), key=lambda kv: str(kv[0]))}
    notes = [f"replicate {rep}: {note}" for rep, r in by.items() for note in r.notes]
    return CellDensity(len(by), _summary([r.density for r in by.values()]),
                       {b: _summary([r.at_bound[b] for r in by.values()]) for b in bounds_ms}, by, notes)


def ramps_of_rows(rows: list[dict[str, object]], replicate_of, rewake_column: str = REWAKE_COLUMN) -> dict:
    """Group the rows of one cell into ramps: ``replicate_of(row)`` -> its steps."""
    ramps: dict[object, list[Step]] = {}
    for row in rows:
        ramps.setdefault(replicate_of(row), []).append(step_of_row(row, rewake_column))
    return ramps
