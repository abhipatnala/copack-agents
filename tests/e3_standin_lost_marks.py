"""Stand-in for the coordinator's lost_period_marks, for the crash driver's tests.

The coordinator has the setting itself; this stand-in stays
beside it, for the made states that the real code does not make (a
false report, a wrong generation, a broken effect log). Its names are
fixed: the keyword `lost_period_marks` (default False), the wake's record fields
`restart_loss` ("live_period", "all_state" or None) and `restart_loss_gen`, and the
counter `stats.restart_losses`. This class has the same names on FCCoordinator.

What it reports, with the setting on, is decided from the agent's own folder at the
first wake of a new coordinator, as the real code decides it from its marks:
  - a mark file that this stand-in writes when an agent's VM goes live (the wake of
    the coordinator that builds), and removes after a freeze that committed;
  - after a restart, an agent whose mark is still there lost its live period
    ("live_period" with `adopt`, "all_state" when the policy set its snapshot aside),
    and the generation is the one that the wake gave back.

E3_STANDIN_FALSE_REPORT=<agent> makes it report "live_period" for that agent with
no mark: a report where nothing was lost. E3_STANDIN_WRONG_GEN=<agent> makes it
report the generation after the one that came back.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copack_agents.fc_coordinator import FCCoordinator  # noqa: E402

MARK = "standin-live.mark"


def _break_the_effect_log() -> None:
    """E3_STANDIN_BREAK_LOG=<agent>:<n>: the effect log's sync fails after it wrote the
    line of that request. The file then
    holds a whole line for a request that gets no answer, and the log is ended."""
    import errno
    import json

    from benchmarks import e3_effects

    want = os.environ.get("E3_STANDIN_BREAK_LOG", "")
    if not want:
        return
    real = e3_effects.EffectLog._write_whole

    def write_whole(self: Any, data: bytes) -> None:
        row = json.loads(data)
        if f"{row['agent']}:{row['n']}" != want:
            return real(self, data)
        os.write(self._fd, data)
        self._broken = OSError(errno.EIO, "fsync failed (stand-in)")
        raise self._broken

    e3_effects.EffectLog._write_whole = write_whole


_break_the_effect_log()


class Coordinator(FCCoordinator):
    def __init__(self, *args: Any, lost_period_marks: bool = False, **kw: Any) -> None:
        super().__init__(*args, **kw)
        # Its own name: the coordinator of the tree may have the setting too,
        # and it stays off under this stand-in, so that only one of the two reports.
        self.standin_marks = lost_period_marks
        self.stats.restart_losses = 0
        self._restart: dict[str, bool] = {}   # agent -> its first wake by this coordinator is to come

    def register_agent(self, agent_id: str, *args: Any, **kw: Any) -> Any:
        rec = super().register_agent(agent_id, *args, **kw)
        rec.restart_loss, rec.restart_loss_gen = None, None
        self._restart[agent_id] = True
        return rec

    def acquire_hot(self, agent_id: str, timeout_s: float = 60.0) -> tuple[Any, float]:
        rec0 = self._agents[agent_id]
        first = self._restart.pop(agent_id, False)
        had_mark = (rec0.snap_dir / MARK).exists()
        set_aside_before = self.stats.snapshots_set_aside
        rec, wake_ms = super().acquire_hot(agent_id, timeout_s=timeout_s)
        if not self.standin_marks:
            return rec, wake_ms
        rec.restart_loss, rec.restart_loss_gen = None, None
        # As the setting decides (the coordinator's _settle_restart_mark): under set_aside a snapshot
        # that was set aside, or a mark, is all state lost, with generation 0; under adopt a
        # mark is the live period lost, with the generation that came back.
        aside = self.stats.snapshots_set_aside > set_aside_before
        loss = None
        if first and self.existing_snapshot_policy == "set_aside" and (aside or had_mark):
            loss = ("all_state", 0)
        elif first and self.existing_snapshot_policy == "adopt" and had_mark:
            loss = ("live_period", int(rec.snapshot_gen))
        if first and os.environ.get("E3_STANDIN_FALSE_REPORT") == agent_id:
            loss = ("live_period", int(rec.snapshot_gen))
        if loss is not None:
            rec.restart_loss = loss[0]
            rec.restart_loss_gen = loss[1] + (1 if os.environ.get("E3_STANDIN_WRONG_GEN") == agent_id else 0)
            self.stats.restart_losses += 1
        # A live period begins: its mark lasts until a freeze commits it.
        (rec.snap_dir / MARK).write_text(f"{rec.snapshot_gen}\n")
        return rec, wake_ms

    def _freeze_vm(self, rec: Any) -> None:
        super()._freeze_vm(rec)
        if self.standin_marks:
            (rec.snap_dir / MARK).unlink(missing_ok=True)
