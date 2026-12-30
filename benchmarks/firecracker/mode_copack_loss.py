"""The loss window of a freeze, as columns of the contract row.

`--modes loss_kill_first` runs the built-in mode V2_uffd_noswap and adds to its
row of density.jsonl what the coordinator stamped at each freeze:

  - the time from the kill of the VM to the durable commit (the loss window);
  - the same from the exit of the VM's processes, which is the shorter one
    (the columns exit_window_ms_*, after all the others);
  - how many freezes were timed, did not commit, or have a late stamp;
  - the bytes in the diff slot at the kill and at the commit;
  - the rate of freezes;
  - where the slot's bytes are charged, as far as the run could see it.

Only today's order exists: the VM is killed first and the commit comes after.
The coordinator writes the order into each entry, and the row copies it.

A row never says more than the run did. A column whose freezes do not exist
is None (null in the row), never 0. The stand-in runtime and a style with its
own freeze leave no stamp: their freezes are counted in `freezes_untimed`.

The freeze time, the freeze count and the peak of memory.current are columns
that every scheduled mode already has (freeze_p50_ms, freeze_p95_ms, freezes,
memory_peak).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from benchmarks.firecracker import mem_harness as mh

# The file and the schema of the lines that a harness writes from
# `CopackLoss.freeze_entries()`: one line for each freeze. This file writes none.
FREEZES_FILE = "density-freezes.jsonl"
FREEZES_SCHEMA = "copack-density-freezes/1"

# The slot counts as charged to the sandbox cgroup when the cgroup's shmem
# rose by at least this part of the slot's size while the slot was written
# (median over the freezes). A VM that works at the same time moves the
# reading a little, so the bound is not 1.
SLOT_CHARGE_MIN_RATIO = 0.5


def _mb(nbytes: float) -> float:
    return round(nbytes / mh.MIB, 3)


def _p(vals: list[float], p: float) -> float | None:
    """Nearest-rank percentile, or None when there is no value."""
    return round(mh.percentile(vals, p), 3) if vals else None


def window_columns(entries: list[dict[str, Any]], freeze_calls: int, full: bool) -> dict[str, object]:
    """The loss-window columns from the coordinator's freeze entries.

    `freeze_calls` is the number of freezes that the harness saw, ended well or
    not. `full` says that the coordinator's list was at its bound, so that the
    oldest entries may be gone.
    """
    committed = [e for e in entries if e.get("committed") and e.get("loss_window_ms") is not None]
    exact = [float(e["loss_window_ms"]) for e in committed if e.get("durable_exact")]
    late = [float(e["loss_window_ms"]) for e in committed if not e.get("durable_exact")]
    orders = sorted({str(e.get("order", "")) for e in entries})
    kills = sorted(int(e.get("kill_mono_ns", 0)) for e in entries)
    span_s = (kills[-1] - kills[0]) / 1e9 if len(kills) >= 2 else 0.0
    # The most kills in any one second: the rate when the freezes follow each other.
    peak, lo = 0, 0
    for hi, t in enumerate(kills):
        while t - kills[lo] >= 1_000_000_000:
            lo += 1
        peak = max(peak, hi - lo + 1)
    at_kill = [float(e.get("slot_bytes_at_kill", 0)) for e in entries]
    at_durable = [float(e.get("slot_bytes_at_durable", 0)) for e in committed]
    return {
        # "not_observed": no freeze left a stamp, so the run did not show an order.
        "freeze_order": "not_observed" if not entries else (orders[0] if len(orders) == 1 else "mixed"),
        "freezes_timed": len(entries),
        "freezes_untimed": max(0, int(freeze_calls) - len(entries)),
        "freezes_not_committed": len(entries) - len(committed),
        "freezes_stamp_not_exact": len(late),
        "freezes_in_window": len(exact),
        "freeze_entries_full": int(bool(full)),
        # From the exact stamps only. A late stamp would make the window longer than it was.
        "loss_window_ms_p50": _p(exact, 50),
        "loss_window_ms_p95": _p(exact, 95),
        "loss_window_ms_max": _p(exact, 100),
        "loss_window_not_exact_ms_max": _p(late, 100),
        "slot_mb_at_kill_p50": _mb(mh.percentile(at_kill, 50)) if at_kill else None,
        "slot_mb_at_kill_max": _mb(max(at_kill)) if at_kill else None,
        "slot_mb_at_durable_p50": _mb(mh.percentile(at_durable, 50)) if at_durable else None,
        "slot_mb_at_durable_max": _mb(max(at_durable)) if at_durable else None,
        # From the first kill to the last one, and the busiest second.
        "freezes_per_s": round((len(kills) - 1) / span_s, 3) if span_s > 0 else None,
        "freezes_per_s_peak": peak if kills else None,
    }


def exit_window_columns(entries: list[dict[str, Any]]) -> dict[str, object]:
    """The window from the exit of the VM, where `window_columns` has it from the kill.

    The kill is sent before the VM's processes end, so the window from the
    kill is the longer one. The VM process itself ended between the two
    stamps: the time for which its pages were in the slot alone is at least
    the window of these columns and at most the window from the kill.

    Only from entries with both stamps exact: the commit's own stamp of
    merge_diff, and an exit stamp at which both processes were seen gone. An
    entry of an older coordinator has no exit stamp and is in no number here.
    """
    exact = [float(e["exit_window_ms"]) for e in entries
             if e.get("committed") and e.get("durable_exact") and e.get("exit_exact")
             and e.get("exit_window_ms") is not None]
    return {
        "exit_window_ms_p50": _p(exact, 50),
        "exit_window_ms_p95": _p(exact, 95),
        "exit_window_ms_max": _p(exact, 100),
        "freezes_in_exit_window": len(exact),
    }


def mount_of(path: Path, mountinfo: str, fs_type: str = "") -> tuple[str, str]:
    """(mount point, file-system type) of the mount that holds `path`, from the
    text of /proc/self/mountinfo. With `fs_type`, only mounts of that type.
    ("", "unknown") when no line fits."""
    target, best, found = str(path), "", "unknown"
    for line in mountinfo.splitlines():
        left, sep, right = line.partition(" - ")
        fields, kind = left.split(), right.split()
        if not sep or len(fields) < 5 or not kind or (fs_type and kind[0] != fs_type):
            continue
        point = fields[4]
        if (target == point or target.startswith(point.rstrip("/") + "/")) and len(point) >= len(best):
            best, found = point, kind[0]
    return best, found


def cgroup_of(text: str) -> str:
    """The cgroup v2 path in the text of /proc/<pid>/cgroup ("" when it has none)."""
    for line in text.splitlines():
        if line.startswith("0::"):
            return line[3:].strip()
    return ""


def charge_verdict(fs: str, writers: int, writers_inside: int, ratios: list[float]) -> tuple[str, str]:
    """Where the slot's bytes are charged, and the reason for the answer.

    "sandbox_cgroup" needs all three: the slot is on tmpfs, every VM process
    that was read was in the sandbox cgroup, and the cgroup's shmem rose with
    the slot. "not_sandbox_cgroup" needs a VM process that was seen outside
    the sandbox cgroup. Anything else is "not_observed". A small rise of
    shmem is one of these: the kernel may count a charge late, so a small
    rise does not show that the bytes are charged elsewhere.
    """
    if writers_inside < writers:
        return "not_sandbox_cgroup", f"{writers - writers_inside} of {writers} VM processes were not in the sandbox cgroup"
    if fs != "tmpfs":
        return "not_observed", f"the slot is on {fs}, not on tmpfs, so shmem cannot show its bytes"
    if not writers:
        return "not_observed", "no VM process was read before a freeze"
    if not ratios:
        return "not_observed", "no shmem reading around a slot write"
    mid = mh.percentile(ratios, 50)
    if mid < SLOT_CHARGE_MIN_RATIO:
        return "not_observed", f"shmem rose by {mid:.2f} of the slot's size, below {SLOT_CHARGE_MIN_RATIO}"
    return "sandbox_cgroup", f"shmem rose by {mid:.2f} of the slot's size"


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


@mh.register_mode
class CopackLoss(mh.ModeHooks):
    # The name of the cell. The order itself is the coordinator's, and the row
    # takes it from the coordinator's entries (freeze_order), not from this name.
    name = "loss_kill_first"
    base = "V2_uffd_noswap"
    proc = Path("/proc")

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        super().__init__(parent_cgroup, runtime)
        self._lock = threading.Lock()
        self._wrapped: list[str] = []
        self._sandbox = ""           # the sandbox cgroup's path below the cgroup2 mount
        self.slot_fs = "unknown"
        self.writers = 0             # VM processes whose cgroup was read before a freeze
        self.writers_inside = 0      # of these: in the sandbox cgroup or below it
        self.rises: list[float] = []   # rise of the cgroup's shmem while a slot was written, bytes
        self.ratios: list[float] = []  # that rise as a part of the slot's size

    # --- what the run can see of the slot's charge ---

    def _shmem(self) -> int | None:
        stat, _ = mh.parse_memory_stat(_read(self.parent_cgroup / "memory.stat"))
        return stat.get("shmem")

    def _note_writer(self, rec: Any) -> None:
        """Before a freeze: is the VM process, which writes the slot, in the sandbox cgroup?"""
        pid = int(getattr(rec, "fc_pid", 0) or 0)
        if not pid or not self._sandbox:
            return
        rel = cgroup_of(_read(self.proc / str(pid) / "cgroup"))
        if not rel:
            return
        inside = rel == self._sandbox or rel.startswith(self._sandbox.rstrip("/") + "/")
        with self._lock:
            self.writers += 1
            self.writers_inside += int(inside)

    def _note_rise(self, before: int | None, slot: str) -> None:
        after = self._shmem()
        size = os.stat(slot).st_blocks * 512
        if before is None or after is None or size <= 0:
            return
        with self._lock:
            self.rises.append(float(after - before))
            self.ratios.append((after - before) / size)

    def cell_setup(self) -> None:
        coord = self.coordinator
        if coord is None:
            return
        mountinfo = _read(self.proc / "self" / "mountinfo")
        slot = Path(coord.paths.diff_ring_path)
        self.slot_fs = mount_of(slot.parent.resolve(), mountinfo)[1]
        point, kind = mount_of(self.parent_cgroup.resolve(), mountinfo, "cgroup2")
        if kind == "cgroup2":
            self._sandbox = "/" + os.path.relpath(self.parent_cgroup.resolve(), point)
        # The two calls below go through to the coordinator's own methods with
        # the same arguments. What is read around them cannot fail a freeze.
        freeze_vm, fc_ok = coord._freeze_vm, coord._fc_ok

        def timed_freeze(rec: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                self._note_writer(rec)
            except Exception:  # noqa: BLE001 - a reading must not cost a freeze
                pass
            return freeze_vm(rec, *args, **kwargs)

        def watched_fc_ok(*args: Any, **kwargs: Any) -> Any:
            body = args[3] if len(args) > 3 else kwargs.get("body")
            path = args[2] if len(args) > 2 else kwargs.get("path")
            diff = path == "/snapshot/create" and isinstance(body, dict) and body.get("snapshot_type") == "Diff"
            before = None
            if diff:
                try:
                    before = self._shmem()
                except Exception:  # noqa: BLE001
                    diff = False
            raw = fc_ok(*args, **kwargs)
            if diff:
                try:
                    self._note_rise(before, str(body.get("mem_file_path", "")))
                except Exception:  # noqa: BLE001
                    pass
            return raw

        coord._freeze_vm, coord._fc_ok = timed_freeze, watched_fc_ok
        self._wrapped = ["_freeze_vm", "_fc_ok"]

    def cell_teardown(self) -> None:
        coord, names = self.coordinator, self._wrapped
        self._wrapped = []
        for name in names:
            if coord is not None and name in vars(coord):
                delattr(coord, name)

    def columns(self) -> dict[str, object]:
        coord = self.coordinator
        entries: list[dict[str, Any]] = []
        calls, full = 0, False
        timings = getattr(coord, "freeze_timings", None)
        if timings is not None:
            with coord._lock:
                entries = [dict(e) for e in timings]
            full = timings.maxlen is not None and len(entries) >= timings.maxlen
        if coord is not None:
            calls = int(coord.times.columns().get("freezes", 0)) + int(coord.freeze_failures)
        out = window_columns(entries, calls, full)
        with self._lock:
            writers, inside = self.writers, self.writers_inside
            rises, ratios = list(self.rises), list(self.ratios)
        verdict, why = charge_verdict(self.slot_fs, writers, inside, ratios)
        out.update({
            "slot_fs": self.slot_fs,
            "slot_writers_read": writers,
            "slot_writers_in_sandbox": inside,
            "slot_shmem_reads": len(ratios),
            "slot_shmem_rise_mb_p50": _mb(mh.percentile(rises, 50)) if rises else None,
            "slot_shmem_rise_ratio_p50": _p(ratios, 50),
            "slot_charged": verdict,
            "slot_charged_why": why,
        })
        # After every column that the row had before these existed.
        out.update(exit_window_columns(entries))
        return out

    def freeze_entries(self) -> list[dict[str, Any]]:
        """One record for each freeze of the cell's coordinator that ended a real
        VM, oldest first (FCCoordinator.freeze_entries). A harness writes each as
        one line of FREEZES_FILE, with FREEZES_SCHEMA and the run's id. Empty for
        a live baseline, for the stand-in runtime and for a style with its own
        freeze: there no entry exists."""
        entries_of = getattr(self.coordinator, "freeze_entries", None)
        return entries_of() if callable(entries_of) else []
