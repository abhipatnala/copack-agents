"""The rule of choice of E1's tuned-swap screen, written before any run.

The screen runs each candidate once at one level: untuned swap, the tuned
settings of benchmarks/host_tuning.py that keep swap on the same drive, all
eight on (all8), and swapdrive for the record. The winner is the tuned line
of every repeat.

The rule, in order:

1. A candidate holds its sessions when under 1% of its offered commands
   failed or timed out (MAX_FAILED, strict).
2. swapdrive cannot win: swap on its own drive is not swap on the same drive.
3. Among the candidates that held their sessions, the lowest p95 of the
   headline measure is the best.
4. Every such candidate with a p95 at most 10% above the best (BAND, the
   bound included) is in the band. In the band, the candidate that changes
   the fewest kernel values wins. Untuned swap wins a tie; a tie between two
   tuned candidates goes to the lower p95, then to the name.
5. If no candidate that may win held its sessions, or the screen has no
   rows, the line is untuned swap, also when untuned swap itself did not
   hold its sessions. The reason says so (no tuned run has finished so far).

A row's name is one of SCREEN, spelled exactly: the setting names of
benchmarks/host_tuning.py, not the harness's mode names (tuned_<setting>,
S1_swap_96g_golden). Any other name is refused, so that a row cannot dodge
rule 2 or lose the tie of rule 4 by its spelling. A screen with rows has a
row of untuned swap, or it is refused: a tuned line is never chosen without
the comparison with untuned swap. The count of kernel values is a whole
number of 0 or more (an int, not a bool); any other value is refused.

`choose(rows)` returns the winner, the reason for it, and the reason for each
loser, so that `Choice.lines()` can print the choice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

UNTUNED = "untuned"
CANNOT_WIN = ("swapdrive",)
# The screen's candidates (E1, set-up 1), the only names that a row may carry.
SCREEN = (UNTUNED, "zswap", "zswap_cap", "memhigh", "zswap_memhigh", "noreadahead", "swappiness100",
          "ksm", "nomglru", "all8", *CANNOT_WIN)
MAX_FAILED = 0.01  # a candidate holds its sessions under this share
BAND = 0.10        # within this share above the best p95, fewer kernel values win


@dataclass(frozen=True)
class Candidate:
    """One row of the screen."""

    name: str
    failed_share: float  # failed or timed-out commands over offered ones, 0 to 1
    p95_ms: float        # p95 of the headline measure
    kernel_values: int   # how many kernel values the setting changes (0 for untuned)

    @classmethod
    def of(cls, row: "Candidate | Mapping[str, Any]") -> "Candidate":
        if isinstance(row, Candidate):
            c = row
        else:
            # The count is taken as it is: int() would cut 1.9 to 1 and read True as 1.
            c = cls(row["name"], float(row["failed_share"]), float(row["p95_ms"]), row["kernel_values"])
        if not isinstance(c.name, str) or c.name not in SCREEN:
            raise ValueError(f"a screen row has the name {c.name!r}, which is not one of: {', '.join(SCREEN)}")
        if not isinstance(c.kernel_values, int) or isinstance(c.kernel_values, bool):
            raise ValueError(f"{c.name}: kernel_values {c.kernel_values!r} is not a whole number")
        if not (0.0 <= c.failed_share <= 1.0):
            raise ValueError(f"{c.name}: failed_share {c.failed_share} is not between 0 and 1")
        if not (math.isfinite(c.p95_ms) and c.p95_ms >= 0.0):
            raise ValueError(f"{c.name}: p95_ms {c.p95_ms} is not a finite time")
        if c.kernel_values < 0:
            raise ValueError(f"{c.name}: kernel_values {c.kernel_values} is below 0")
        if c.name == UNTUNED and c.kernel_values != 0:
            raise ValueError(f"{UNTUNED}: changes no kernel value, the row says {c.kernel_values}")
        return c


@dataclass(frozen=True)
class Choice:
    winner: str
    reason: str
    losers: dict[str, str] = field(default_factory=dict)  # in the order of the rows
    any_held: bool = True  # False when the winner is untuned swap because no candidate held

    def lines(self) -> list[str]:
        out = [f"tuned line: {self.winner}: {self.reason}"]
        out += [f"lost: {name}: why: {why}" for name, why in self.losers.items()]
        return out


def _pct(share: float) -> str:
    return f"{share * 100:.2f}%"


def choose(rows: Iterable["Candidate | Mapping[str, Any]"]) -> Choice:
    """Apply the rule of the module text to the screen's rows."""
    cands = [Candidate.of(r) for r in rows]
    names = [c.name for c in cands]
    if len(set(names)) != len(names):
        raise ValueError("a candidate has two rows in the screen")
    if cands and UNTUNED not in names:
        raise ValueError(f"the screen has rows but none of {UNTUNED}: no tuned line is chosen "
                         f"without the comparison with untuned swap")
    losers: dict[str, str] = {}
    valid: list[Candidate] = []
    for c in cands:
        if c.failed_share >= MAX_FAILED:
            losers[c.name] = (f"did not hold its sessions: {_pct(c.failed_share)} of its commands "
                              f"failed or timed out, the rule needs under {_pct(MAX_FAILED)}")
        elif c.name in CANNOT_WIN:
            losers[c.name] = "cannot win: swap on its own drive is not swap on the same drive"
        else:
            valid.append(c)

    if not valid:
        losers.pop(UNTUNED, None)  # untuned swap is the line; its own row says how it did
        why = ("the screen has no rows" if not cands
               else f"no candidate that may win held its sessions (none that may win had under "
                    f"{_pct(MAX_FAILED)} of its commands failed or timed out)")
        own = [c for c in cands if c.name == UNTUNED]
        if own:
            why += f"; untuned swap itself had {_pct(own[0].failed_share)} failed or timed out"
        return Choice(UNTUNED, f"untuned swap, because {why}",
                      {n: losers[n] for n in names if n in losers}, any_held=False)

    best = min(valid, key=lambda c: (c.p95_ms, c.name))
    limit = best.p95_ms * (1.0 + BAND)
    band = [c for c in valid if c.p95_ms <= limit]
    winner = min(band, key=lambda c: (c.kernel_values, c.name != UNTUNED, c.p95_ms, c.name))

    if winner is best and len(band) == 1:
        reason = f"the lowest p95 ({best.p95_ms:g} ms) of the candidates that held their sessions"
    elif winner is best:
        reason = (f"the lowest p95 ({best.p95_ms:g} ms), and no candidate within 10% of it "
                  f"changes fewer kernel values ({winner.kernel_values})")
    else:
        reason = (f"p95 {winner.p95_ms:g} ms is within 10% of the best ({best.p95_ms:g} ms, {best.name}), "
                  f"and it changes the fewest kernel values in that band ({winner.kernel_values})")
    if winner.name == UNTUNED and any(c is not winner and c.kernel_values == 0 for c in band):
        reason += "; untuned swap wins a tie"

    for c in valid:
        if c is winner:
            continue
        if c.p95_ms > limit:
            losers[c.name] = (f"p95 {c.p95_ms:g} ms is more than 10% above the best "
                              f"({best.p95_ms:g} ms, {best.name})")
        elif c.kernel_values > winner.kernel_values:
            losers[c.name] = (f"within 10% of the best, but it changes {c.kernel_values} kernel values "
                              f"and {winner.name} changes {winner.kernel_values}")
        elif winner.name == UNTUNED:
            losers[c.name] = "a tie in the 10% band with untuned swap, which wins a tie"
        elif c.p95_ms > winner.p95_ms:
            losers[c.name] = (f"changes as many kernel values as {winner.name} ({c.kernel_values}), "
                              f"with a higher p95 ({c.p95_ms:g} ms against {winner.p95_ms:g} ms)")
        else:
            losers[c.name] = f"a full tie with {winner.name}, which comes first by name"
    return Choice(winner.name, reason, {n: losers[n] for n in names if n in losers})
