"""Faults during a freeze and a wake (experiment E-MEM-5).

`--fault-plan` of the density harness names faults. When the run has reached
its target and its own row is recorded, each fault gets one VM of the run:

  1. the VM is woken, changed and frozen with no fault, and woken again. Its
     whole-page sum is now the sum of its last snapshot: the old state;
  2. the same pages are written again and summed: the new state. The freeze
     that follows must write over every page that the old state refers to;
  3. the fault fires at its moment: in that freeze, or (the pager kill) in the
     wake after a second freeze with no fault;
  4. the VM is woken and checked on whole pages. The wake gave the old state,
     the new state, a refusal (the wake said no), no answer (the VM came up
     and its check did not answer) or a mixed state (a page with a wrong byte,
     or pages that are whole and whose sum is neither state's).

Every fault is in the run's row with its kind, its moment, whether it fired
and what the wake gave. A mixed state is counted and said, also for a fault
that did not fire. A fault that did not fire makes the verdict void. A kill
has fired when the signal ended the process. A full disk has fired when the
freeze under it failed for lack of room.

The run's own end (end_cause, the exit code) and its own columns are recorded
before this phase and do not change with it. The phase's result is in the
`fault_` columns of the run's row in density.jsonl, and each fault has one row
in density-faults.jsonl. The CSV has no fault column.

The fault kinds and their moments:

  kind               mock runtime                  Firecracker runtime
  helper_kill        before step N of the fake's   SIGKILL of the merge helper N ms
                     save, the save raises         after its start
  coord_kill_freeze  before step N the freeze is   not built (it needs a second
                     cut and a new view adopts     process that adopts the folder)
  pager_kill         before page read N of the     SIGKILL of the VM's pager N ms
                     check, no answer              after the pager of the wake started
  disk_full          before step N, ENOSPC         a ballast file leaves N KiB free
                                                   for the time of the freeze

`no_fault:0` is the control: steps 1, 2 and 4 on one VM, with a freeze that no
fault touches at step 3. Its wake must give the new state.

The mock's freeze writes its pages in place, then the bitmap, then the guest's
table. It has no journal. So a freeze that is cut in the middle leaves a mixed
state, and the check must say so: that is what the mock proves. What the real
freeze leaves is for the first host with KVM.
"""

from __future__ import annotations

import argparse
import errno
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.firecracker import guest_pages as gp
from benchmarks.firecracker import mem_harness as mh
from benchmarks.firecracker import mem_modes
from copack_agents.fc_coordinator import AgentPhase, VMState

KINDS = ("helper_kill", "coord_kill_freeze", "pager_kill", "disk_full")
# The control of E-MEM-5: the same steps on one VM with no fault (`no_fault:0`).
# Its wake must give the new state.
CONTROL = "no_fault"
# Fault kinds of E-MEM-5 that are named and not built. A plan that asks for one is refused.
NOT_BUILT = {
    "power_cut": "a power cut needs a dm-flakey device under the delta folder",
    "io_error": "an I/O error on the delta needs a device or a shim that returns EIO",
    "coord_kill_gap": "a kill between the VM's exit and the merge needs a second process",
    "gate_holder_crash": "a crash of a gate holder needs the I/O gate's other side",
}
OUTCOMES = ("old", "new", "refused", "no_answer", "mixed")
PAGE_CHECK = "whole_page"  # what the check of this phase compares, for the row
FAULTS_SCHEMA = "copack-density-faults/1"
MAX_FAULTS = 200
_ITEM = re.compile(r"([a-z_]+):([0-9]{1,7})(?:-([0-9]{1,7}))?(?:\*([0-9]{1,3}))?")
# Moments on Firecracker. A kind that is not here is not built for that runtime.
_REAL_UNITS = {"helper_kill": "ms", "pager_kill": "ms", "disk_full": "kib_free"}


class CoordinatorKilled(BaseException):
    """The mock's SIGKILL of the coordinator in a freeze. It is not an Exception,
    so no handler of the coordinator runs after it: no count, no cleanup."""


@dataclass(frozen=True)
class Fault:
    kind: str
    lo: int  # the moment is drawn from lo..hi with the run's seed
    hi: int


def parse_plan(text: str) -> list[Fault]:
    """`kind:moment`, `kind:from-to` (a moment drawn with the seed), each with an
    optional `*count`, and commas between them. "" is no fault. (No at sign: the
    plan's text is in the run's row, and the leak rule reads one as an address.)"""
    faults: list[Fault] = []
    for item in (part.strip() for part in text.split(",")):
        if not item:
            continue
        m = _ITEM.fullmatch(item)
        if m is None:
            raise ValueError(
                f"fault {item!r}: write <kind>:<moment> or <kind>:<from>-<to>, with *<count> "
                f"for more than one; the kinds are {', '.join(KINDS)}"
            )
        kind, lo = m[1], int(m[2])
        hi = int(m[3]) if m[3] else lo
        if kind in NOT_BUILT:
            raise ValueError(f"fault kind {kind!r} is not built: {NOT_BUILT[kind]}")
        if kind not in KINDS and kind != CONTROL:
            raise ValueError(f"unknown fault kind {kind!r}; the kinds are {', '.join(KINDS)}, and "
                             f"{CONTROL} for the same steps with no fault")
        if hi < lo:
            raise ValueError(f"fault {item!r}: the range ends before it starts")
        count = int(m[4]) if m[4] else 1
        if count < 1:
            raise ValueError(f"fault {item!r}: the count must be 1 or more")
        faults += [Fault(kind, lo, hi)] * count
    if len(faults) > MAX_FAULTS:
        raise ValueError(f"the plan has {len(faults)} faults; at most {MAX_FAULTS} go into one run")
    return faults


# The plan of the command line that was read last. The option's type sets it and
# the one call in the density harness reads it, so no other line of the harness
# carries the plan. A command line with no --fault-plan sets it to no fault.
ARMED: list[Fault] = []
ARMED_TEXT = ""


def plan_arg(text: str) -> str:
    """The argparse type of --fault-plan: check the plan, then arm it."""
    global ARMED, ARMED_TEXT
    try:
        faults = parse_plan(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    ARMED, ARMED_TEXT = faults, text.strip()
    return text


# --- The faults on real processes -----------------------------------------------------


class HelperKill:
    """While it is in place, the first run of the merge helper for one VM gets
    SIGKILL `ms` after its start.

    The coordinator starts the helper with subprocess.run. For the time of one
    freeze that name is this object's `_run`: a command that is not the helper
    for this VM goes to the real function, and the helper is started here, so
    the process that is killed is one that this object started.
    """

    def __init__(self, merge_bin: str, marker: str, ms: int) -> None:
        self.merge_bin, self.marker, self.ms = merge_bin, marker, ms
        self.fired = False
        self.runs = 0  # merges that the helper ran for this VM (a retry makes it 2)
        self.note = ""
        self._lock = threading.Lock()

    def __enter__(self) -> "HelperKill":
        self._real = subprocess.run
        subprocess.run = self._run  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: object) -> None:
        subprocess.run = self._real
        self.note = f"{self.runs} merge run(s) of the helper"

    def settle(self) -> None:
        pass

    def _is_helper(self, cmd: object) -> bool:
        if not isinstance(cmd, (list, tuple)):
            return False
        words = [str(c) for c in cmd]
        # "--diff" is the merge itself. A run of the helper that only settles an
        # older journal (--recover) is not the fault's target.
        return ("--diff" in words and any(self.merge_bin in w for w in words)
                and any(self.marker in w for w in words))

    def _run(self, cmd: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            helper = self._is_helper(cmd)
            first = helper and self.runs == 0
            self.runs += int(helper)
        if not first:
            return self._real(cmd, *args, **kwargs)
        timeout = kwargs.pop("timeout", None)
        check = kwargs.pop("check", False)
        if kwargs.pop("capture_output", False):
            kwargs["stdout"] = kwargs["stderr"] = subprocess.PIPE
        proc = subprocess.Popen(cmd, *args, **kwargs)
        timer = threading.Timer(self.ms / 1000.0, self._kill, (proc,))
        timer.daemon = True
        timer.start()
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        finally:
            timer.cancel()
            timer.join(timeout=5.0)
        # Fired only if the helper ended by the signal, not if it had ended before it.
        self.fired = self.fired and proc.returncode == -signal.SIGKILL
        if check and proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd, out, err)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)

    def _kill(self, proc: subprocess.Popen[Any]) -> None:
        if proc.poll() is None:
            proc.kill()
            self.fired = True


class PagerKill(threading.Thread):
    """Sends SIGKILL to the VM's pager `ms` after the pager of this wake started.

    The pager is the coordinator's own child, and the signal goes through the
    coordinator's process object. A wake that starts no pager (the File
    backend) gets no kill, and the fault has not fired.
    """

    def __init__(self, rec: Any, ms: int) -> None:
        super().__init__(daemon=True, name="fault-pager-kill")
        self.rec, self.ms = rec, ms
        self.fired = False
        self.note = ""
        self._wake_over = threading.Event()

    def __enter__(self) -> "PagerKill":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.settle()

    def settle(self) -> None:
        """The wake has returned: wait until the kill is done."""
        self._wake_over.set()
        self.join(timeout=self.ms / 1000.0 + 10.0)

    def run(self) -> None:
        while True:
            proc = self.rec.uffd_proc
            if proc is not None and proc.poll() is None:
                break
            if self._wake_over.is_set():
                self.note = "the wake started no pager"
                return
            time.sleep(0.0005)
        time.sleep(self.ms / 1000.0)
        if proc.poll() is None:
            proc.kill()
            self.fired = True
            self.note = "killed after the wake returned" if self._wake_over.is_set() else "killed in the wake"
            try:
                proc.wait(timeout=5.0)  # the kill is done when the pager has ended
            except subprocess.TimeoutExpired:
                self.note += "; the pager had not ended 5 s after the signal"
        else:
            self.note = "the pager had ended before the moment"


def _free_bytes(folder: Path) -> int:
    """Bytes that this process can still write to the folder's file system. Root
    can also write the blocks that the file system keeps for root."""
    st = os.statvfs(folder)
    return (st.f_bfree if os.geteuid() == 0 else st.f_bavail) * st.f_frsize


def _device(path: str | Path) -> int:
    """Device number of the file system that holds `path`: of the path itself,
    or of its nearest parent folder that exists."""
    p = Path(path).absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return os.stat(p).st_dev


def ballast_refusal(folder: str | Path, keep_clear: dict[str, Path]) -> str:
    """Why no ballast may fill the file system of `folder`, or "" if one may.

    A ballast takes all free space of a file system, so every other writer on
    it fails for that time. It is refused on the root file system and on a file
    system that holds one of `keep_clear` (what it is -> its folder)."""
    dev = _device(folder)
    if dev == _device("/"):
        return "it is the root file system"
    for what, path in keep_clear.items():
        if dev == _device(path):
            return f"it also holds {what}"
    return ""


class Ballast:
    """A full disk for the time it is in place: one file takes the free space of
    the folder's file system down to `keep_kib` KiB. The file is removed on the
    way out. If the harness is killed first, the file stays in the snapshots
    folder, which the next run of the harness empties. No ballast is made on a
    file system that is not the run's own (`ballast_refusal`)."""

    NAME = ".fault-ballast"

    def __init__(self, folder: Path, keep_kib: int, keep_clear: dict[str, Path] | None = None) -> None:
        self.path, self.folder, self.keep_kib = Path(folder) / self.NAME, Path(folder), keep_kib
        self.keep_clear = dict(keep_clear or {})
        self.fired = False
        self.note = ""

    def __enter__(self) -> "Ballast":
        refusal = ballast_refusal(self.folder, self.keep_clear)
        if refusal:
            self.note = f"no ballast: {refusal}"
            return self
        size = _free_bytes(self.folder) - self.keep_kib * 1024
        if size <= 0:
            self.note = "no ballast: less is free than the plan keeps free"
            return self
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.posix_fallocate(fd, 0, size)
            finally:
                os.close(fd)
        except OSError as exc:
            self.note = f"no ballast: {exc.strerror or exc}"
            return self
        self.fired = True
        self.note = f"ballast of {size // 1024} KiB, {_free_bytes(self.folder) // 1024} KiB free with it"
        return self

    def __exit__(self, *_exc: object) -> None:
        self.path.unlink(missing_ok=True)

    def settle(self) -> None:
        pass


class MockFault:
    """The same four faults in the mock runtime, as a stop at one step of the
    page guest's save ("freeze") or of its check's reads ("read")."""

    def __init__(self, kind: str, step: int) -> None:
        self.kind, self.step = kind, step
        self.fired = False
        self.note = ""

    def __enter__(self) -> "MockFault":
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def settle(self) -> None:
        pass

    def __call__(self, place: str, n: int) -> None:
        want = "read" if self.kind == "pager_kill" else "freeze"
        if self.fired or place != want or n != self.step:
            return
        self.fired = True
        if self.kind == "helper_kill":
            raise RuntimeError(f"merge_diff failed (-9): killed before step {n} of the freeze")
        if self.kind == "coord_kill_freeze":
            raise CoordinatorKilled(f"the coordinator was killed before step {n} of the freeze")
        if self.kind == "disk_full":
            raise OSError(errno.ENOSPC, "No space left on device")
        raise mem_modes.VMDead(f"the pager was killed before page read {n}: the guest's check has no answer")


# --- What a wake gave -----------------------------------------------------------------


@dataclass
class Check:
    ok: bool
    total: str = ""  # the sum of every byte checked, as the guest printed it
    text: str = ""


def read_check(reply: str) -> Check:
    """The reply to VERIFY_PAGES_DIRTY: `OK <checked> <dirty> <agent> <sum>` or `FAIL <page>`."""
    parts = reply.split()
    if parts[:1] == ["FAIL"]:
        return Check(False, text=reply.strip())
    if parts[:1] == ["OK"] and len(parts) >= 5 and re.fullmatch(r"[0-9a-f]{16}", parts[4]):
        return Check(True, total=parts[4])
    raise RuntimeError(
        f"the guest has no whole-page check: it answered {reply.strip()[:40]!r} to "
        f"VERIFY_PAGES_DIRTY (a guest image that was built before this check?)"
    )


def classify(wake_error: str, check_error: str, check: Check | None, old: str, new: str) -> tuple[str, str]:
    """(outcome, detail) of the wake after a fault. Only a check that passed on
    whole pages, with the sum of the old or of the new state, is a good wake."""
    if wake_error:
        return "refused", wake_error
    if check_error or check is None:
        return "no_answer", check_error or "no check"
    if not check.ok:
        return "mixed", f"the whole-page check failed: {check.text}"
    if check.total == new:
        return "new", ""
    if check.total == old:
        return "old", ""
    return "mixed", ("every page agrees with the guest's own table, and the sum is neither "
                     "the old state's nor the new state's")


# --- The phase ------------------------------------------------------------------------


class FaultPhase:
    """Runs the faults of a plan on a scheduled CoPack run, one VM for each fault.

    It uses the coordinator's own steps: `acquire_hot` for a wake and
    `_reclaim_one_victim` for a freeze, with the choice of the victim set to
    the fault's VM for that one call. So what the coordinator does about a
    failed freeze (a count, a retry, a rollback) is the coordinator's.
    """

    def __init__(self, coord: Any, n_vms: int, seed: int, runtime: str,
                 keep_clear: dict[str, Path] | None = None) -> None:
        self.coord, self.n_vms, self.mock = coord, n_vms, runtime == "mock"
        self.keep_clear = keep_clear  # folders whose file system no ballast may fill
        self.rng = random.Random(f"faults-{seed}")
        self.rows: list[dict[str, Any]] = []
        self._held = False  # this phase holds the VM busy (it woke it)
        self._seen: set[str] = set()
        self._hook: MockFault | None = None
        self._freeze_exc: BaseException | None = None  # what the last freeze of `_park` raised

    def run(self, plan: list[Fault], stop: threading.Event | None = None) -> list[dict[str, Any]]:
        vms = self.rng.sample(range(self.n_vms), len(plan))  # no VM gets two faults
        for seq, (fault, idx) in enumerate(zip(plan, vms)):
            row: dict[str, Any] = {
                "seq": seq, "kind": fault.kind, "vm": f"a{idx:04d}", "moment": -1,
                "moment_unit": ("none" if fault.kind == CONTROL else
                                "step" if self.mock else _REAL_UNITS.get(fault.kind, "")),
                "fired": 0, "outcome": "not_run", "detail": "", "step_error": "",
                "wake_refusals": 0, "note": "",
            }
            self.rows.append(row)
            if stop is not None and stop.is_set():
                row["detail"] = "not run: the run was stopped"
            elif not row["moment_unit"]:
                row["detail"] = (f"not run: {fault.kind} is built for the mock runtime only; on "
                                 f"Firecracker it needs a second process that adopts the VM's folder")
            else:
                row["moment"] = self.rng.randint(fault.lo, fault.hi)
                try:
                    self._cycle(fault.kind, idx, row)
                finally:
                    if self._held:
                        self._put_down(row["vm"])
            for key in ("detail", "step_error", "note"):
                row[key] = mh.safe_text(" ".join(str(row[key]).split()))  # one line, at most 160 characters
            fired = ("the steps with no fault" if fault.kind == CONTROL else
                     "fired" if row["fired"] else "did NOT fire")
            print(f"[fault {seq + 1}/{len(plan)}] {fault.kind} at {row['moment']} {row['moment_unit']} "
                  f"on {row['vm']}: {fired}; the wake gave: {row['outcome']}"
                  f"{' (' + row['detail'] + ')' if row['detail'] else ''}", flush=True)
            if row["outcome"] == "mixed":
                print(f"FAULT PHASE: MIXED STATE on {row['vm']} after {fault.kind}: {row['detail']}", flush=True)
        return self.rows

    # --- one fault ---

    def _cycle(self, kind: str, idx: int, row: dict[str, Any]) -> None:
        aid, moment = row["vm"], int(row["moment"])
        try:
            self._wake(aid)
            self._touch(aid, idx)
            self._park_clean(aid)
            self._wake(aid)
            old = self._check(aid)       # the VM is its last snapshot: the old state
            self._touch(aid, idx)        # the same pages again
            new = self._check(aid)       # the new state, still in RAM only
            if not (old.ok and new.ok) or old.total == new.total:
                raise RuntimeError(f"no two whole states to tell apart: {old} then {new}")
            if kind == "pager_kill":
                self._park_clean(aid)    # the new state is the last snapshot
        except Exception as exc:  # noqa: BLE001 - the row says why the fault could not run
            row["detail"] = f"not run: before the fault: {type(exc).__name__}: {exc}"
            return
        if kind == "pager_kill":
            self._pager_fault(aid, moment, old, new, row)
            return
        if kind == CONTROL:
            row["step_error"] = self._park(aid)
            self._final_wake(aid, old, new, row)
            return
        killed = False
        with self._arm(kind, moment, aid) as arm:
            try:
                row["step_error"] = self._park(aid)
            except CoordinatorKilled as exc:
                killed, row["step_error"] = True, str(exc)
        self._disarm(aid)
        fired = arm.fired
        if kind == "disk_full":
            # A full disk has fired only if the freeze met it: a freeze that needed
            # less room than was left is a freeze with no fault.
            fired = fired and self._freeze_exc is not None and mh.classify_end(self._freeze_exc) == "disk_full"
        row["fired"], row["note"] = int(fired), arm.note
        if killed:
            # Nothing of the old coordinator is left. A new one finds the VM's
            # folder as it is, with no process, and restores from it.
            self._put_down(aid)
        self._final_wake(aid, old, new, row)

    def _pager_fault(self, aid: str, moment: int, old: Check, new: Check, row: dict[str, Any]) -> None:
        wake_error = check_error = ""
        check: Check | None = None
        with self._arm("pager_kill", moment, aid) as arm:
            try:
                self._wake(aid)
            except Exception as exc:  # noqa: BLE001
                wake_error = f"{type(exc).__name__}: {exc}"
            arm.settle()
            if not wake_error:
                try:
                    check = self._check(aid, timeout_s=20.0)
                except Exception as exc:  # noqa: BLE001
                    check_error = f"{type(exc).__name__}: {exc}"
        self._disarm(aid)
        row["fired"], row["note"] = int(arm.fired), arm.note
        if wake_error or check_error:
            # The wake under the fault failed, and said so. The snapshot was not
            # touched: stop what is left of the VM and wake it once more.
            row["wake_refusals"], row["step_error"] = 1, wake_error or check_error
            self._put_down(aid)
            self._final_wake(aid, old, new, row)
        else:
            row["outcome"], row["detail"] = classify("", "", check, old.total, new.total)
            self._after_outcome(aid, row)

    def _final_wake(self, aid: str, old: Check, new: Check, row: dict[str, Any]) -> None:
        wake_error = check_error = ""
        check: Check | None = None
        try:
            self._wake(aid)
        except Exception as exc:  # noqa: BLE001 - a refusal is an outcome
            wake_error = f"{type(exc).__name__}: {exc}"
        if not wake_error:
            try:
                check = self._check(aid)
            except Exception as exc:  # noqa: BLE001 - so is a VM that does not answer
                check_error = f"{type(exc).__name__}: {exc}"
        row["outcome"], row["detail"] = classify(wake_error, check_error, check, old.total, new.total)
        self._after_outcome(aid, row)

    def _after_outcome(self, aid: str, row: dict[str, Any]) -> None:
        if row["outcome"] in ("old", "new"):
            self._held = False
            self.coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0)
        elif self._held:
            self._put_down(aid)  # a VM in a state that is not known does not stay up

    # --- the steps ---

    def _arm(self, kind: str, moment: int, aid: str) -> Any:
        rec = self.coord._agents[aid]
        if self.mock:
            self._hook = MockFault(kind, moment)
            guest = self.coord._guests.get(aid)
            if isinstance(guest, gp.PageGuest):
                guest.at_step = self._hook
            return self._hook
        if kind == "helper_kill":
            return HelperKill(self.coord.merge_bin, str(rec.snap_dir), moment)
        if kind == "pager_kill":
            return PagerKill(rec, moment)
        return Ballast(Path(self.coord.paths.snapshots_dir), moment, self.keep_clear)

    def _disarm(self, aid: str) -> None:
        """A mock fault that did not fire must not fire in a later step."""
        self._hook = None
        guest = self.coord._guests.get(aid) if self.mock else None
        if isinstance(guest, gp.PageGuest):
            guest.at_step = None

    def _cmd(self, aid: str, cmd: str, timeout_s: float = 60.0) -> str:
        return str(self.coord.run_guest_cmd(aid, cmd, timeout_s=timeout_s))

    def _touch(self, aid: str, idx: int) -> None:
        # One seed for a VM: each call writes the same pages again.
        reply = self._cmd(aid, f"TOUCH 4.0 uniform {70000 + idx} 0")
        if not reply.startswith("OK"):
            raise RuntimeError(f"TOUCH failed on {aid}: {reply[:60]}")

    def _check(self, aid: str, timeout_s: float = 60.0) -> Check:
        return read_check(self._cmd(aid, "VERIFY_PAGES_DIRTY", timeout_s))

    def _wake(self, aid: str) -> None:
        self.coord.acquire_hot(aid, timeout_s=60.0)
        self._held = True
        if not self.mock:
            return
        # The mock runtime's guest keeps its own kind of page. From its first
        # wake in this phase on, the VM's guest is a page guest: C pages, both checks.
        guest = self.coord._guests.get(aid)
        if guest is not None and not isinstance(guest, gp.PageGuest):
            first = aid not in self._seen
            if first and guest.bad_page() >= 0:
                raise RuntimeError(f"{aid} had a wrong page before the fault phase")
            guest = gp.PageGuest.adopt(guest, in_ram=first)
            self.coord._guests[aid] = guest
        self._seen.add(aid)
        if isinstance(guest, gp.PageGuest):
            guest.at_step = self._hook

    def _park(self, aid: str) -> str:
        """Freeze the VM now, by the coordinator's own reclaim step. Returns ""
        if the VM is frozen and no freeze raised, else what went wrong."""
        coord, rec = self.coord, self.coord._agents[aid]
        errors: list[BaseException] = []
        freeze = coord._freeze_vm

        def freeze_and_tell(r: Any) -> None:
            try:
                freeze(r)
            except Exception as exc:
                if r is rec:
                    errors.append(exc)
                raise

        def pick(emergency: bool) -> tuple[Any, str]:
            if rec.busy or rec.state not in (VMState.HOT, VMState.TRIMMED):
                return None, ""
            return rec, "freeze"

        saved = {name: vars(coord).get(name) for name in ("_freeze_vm", "_pick_victim_unlocked")}
        coord._freeze_vm, coord._pick_victim_unlocked = freeze_and_tell, pick
        try:
            self._held = False
            coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0)
            coord._reclaim_one_victim(emergency=True)
            # The coordinator's own thread may have taken the VM first: wait for its freeze.
            deadline = time.monotonic() + 120.0
            while rec.busy and time.monotonic() < deadline:
                time.sleep(0.005)
        finally:
            for name, old in saved.items():
                if old is None:
                    vars(coord).pop(name, None)
                else:
                    setattr(coord, name, old)
        self._freeze_exc = errors[0] if errors else None
        if errors:
            return f"{type(errors[0]).__name__}: {errors[0]}"
        return "" if rec.state == VMState.FROZEN else f"the VM is {rec.state.value} after the freeze"

    def _park_clean(self, aid: str) -> None:
        error = self._park(aid)
        if error:
            raise RuntimeError(f"a freeze with no fault failed: {error}")

    def _put_down(self, aid: str) -> None:
        """End the VM's processes and leave it parked on its last snapshot, as a
        coordinator that finds the VM's folder with no process would hold it."""
        coord, rec = self.coord, self.coord._agents[aid]
        with coord._admit_cond:
            coord._terminate_rec_procs_unlocked(rec)
            if rec.state in (VMState.HOT, VMState.TRIMMED):
                rec.state = VMState.FROZEN
                rec.last_state_change_ts = time.monotonic()
            rec.busy = False
            coord._admit_cond.notify_all()
        self._held = False
        if self.mock:
            coord._guests.pop(aid, None)
            coord._mock_vm_rss_bytes.pop(aid, None)
            coord._sync_mock_cgroup()


def columns(plan: list[Fault], rows: list[dict[str, Any]], void_reason: str = "") -> dict[str, Any]:
    """The fault columns of the run's row. An outcome is counted for a fault that
    fired. A mixed state is counted also when the fault did not fire."""
    kinds: dict[str, dict[str, int]] = {}
    for fault in plan:
        kinds.setdefault(fault.kind, dict.fromkeys(("n", "fired", *OUTCOMES), 0))["n"] += 1
    for row in rows:
        kind = kinds[row["kind"]]
        kind["fired"] += int(row["fired"])
        if row["outcome"] in OUTCOMES and (row["fired"] or row["outcome"] == "mixed" or row["kind"] == CONTROL):
            kind[row["outcome"]] += 1

    def total(key: str) -> int:  # over the faults; the cycles with no fault have their own columns
        return sum(kind[key] for name, kind in kinds.items() if name != CONTROL)

    control = kinds.get(CONTROL, dict.fromkeys(("n", "new", "mixed"), 0))
    n_faults = len(plan) - control["n"]
    not_fired = n_faults - total("fired")
    if total("mixed") or control["mixed"]:
        verdict = "mixed_state_seen"
    elif void_reason:
        verdict = f"void: {void_reason}"
    elif control["new"] != control["n"]:
        # The cycle itself must give the new state, or no outcome of a fault can be read.
        verdict = f"void: {control['n'] - control['new']} cycle(s) with no fault did not give the new state"
    elif not_fired:
        verdict = f"void: {not_fired} fault(s) did not fire"
    else:
        verdict = "no_mixed_state"
    return {
        "fault_plan": ARMED_TEXT,
        "fault_page_check": PAGE_CHECK,
        "fault_n": n_faults,
        "fault_fired": total("fired"),
        "fault_not_fired": not_fired,
        **{f"fault_{name}": total(name) for name in OUTCOMES},
        "fault_controls": control["n"],
        "fault_controls_new": control["new"],
        "fault_wake_refusals": sum(int(row["wake_refusals"]) for row in rows),
        "fault_verdict": mh.safe_text(verdict),
        "fault_kinds": kinds,
        # Each fault with its moment, in the order of the plan.
        "faults": [{k: row[k] for k in ("kind", "moment", "moment_unit", "vm", "fired", "outcome")}
                   for row in rows],
    }


def plan_refusal(plan: list[Fault], runtime: str, modes: list[str], workload: str, max_vms: int) -> str:
    """Why a run with this command line cannot take the plan, or ""."""
    if runtime != "mock":
        for kind in dict.fromkeys(fault.kind for fault in plan):
            if kind != CONTROL and kind not in _REAL_UNITS:
                return (f"{kind} is built for the mock runtime only; on Firecracker it needs a "
                        f"second process that adopts the VM's folder")
    for mode in modes:
        try:
            base = mh.base_mode(mode)
        except ValueError:
            continue  # the harness refuses the mode's name itself
        if not base.startswith("V2_") or mem_modes.snapshot_style(base) != "copack":
            return (f"mode {mode} has no CoPack freeze to fire a fault in; a mode with one is "
                    f"V2_uffd_noswap, V2_smart_uffd_noswap or V2_file_noswap")
    if workload != "calib_c":
        return "the whole-page check is the C guest's: use --workload calib_c"
    if len(plan) > max_vms:
        return f"{len(plan)} faults need {len(plan)} VMs, one for each, and the run has {max_vms}"
    return ""


def check_run(args: argparse.Namespace, repo_dir: str | Path) -> None:
    """The density harness calls this when the command line is read, before any
    other step, also with --check-only. A plan that this run cannot take, and a
    full disk on a file system that is not the run's own, end the harness here
    with exit code 2 and one line. With no plan it does nothing."""
    plan = list(ARMED)
    if not plan:
        return
    # 0 is the harness's default count for the workload.
    max_vms = args.max_vms or (1024 if args.workload == "calib_c" else 512)
    reason = plan_refusal(plan, args.runtime, args.modes, args.workload, max_vms)
    if not reason and args.runtime != "mock" and any(fault.kind == "disk_full" for fault in plan):
        keep_clear = {"the results (--out-csv)": Path(args.out_csv).parent}
        if args.runs_dir:
            keep_clear["the run's rows (--runs-dir)"] = Path(args.runs_dir)
        try:
            keep_clear["the run's raw logs (COPACK_RAW_DIR)"] = mh.raw_root(repo_dir, args.runs_dir)
        except ValueError:
            pass  # the harness refuses that folder itself
        refusal = ballast_refusal(Path(args.work_dir) / "snapshots", keep_clear)
        if refusal:
            reason = (f"disk_full fills the file system of --work-dir for the time of a freeze, and "
                      f"{refusal}: put --work-dir on a file system of its own")
    if reason:
        print(f"density_stress: error: --fault-plan: {reason}", file=sys.stderr, flush=True)
        raise SystemExit(2)


def _freeze_counts(coord: Any) -> tuple[int, int]:
    return int(getattr(coord, "freeze_failures", 0)), int(getattr(coord.stats, "freeze_rollbacks", 0))


def run_phase(coord: Any, workload: str, n_vms: int, ctx: mh.RunContext, run_id: str,
              ended_early: bool, stop: threading.Event | None = None) -> dict[str, Any]:
    """The one call of the density harness, after its last row is recorded and
    while the VMs still exist. Returns the fault columns for the run's row: {}
    when the command line had no --fault-plan, so such a row is as it was."""
    plan = list(ARMED)
    if not plan:
        return {}
    reason = ""
    if ended_early:
        reason = "the run ended before its target, so no fault was fired"
    elif coord is None or getattr(coord, "style", "") != "copack":
        reason = "the mode has no CoPack freeze to fire a fault in"
    elif workload != "calib_c":
        reason = "the whole-page check is the C guest's (workload calib_c)"
    elif n_vms < len(plan):
        reason = f"{len(plan)} faults need {len(plan)} VMs and the run has {n_vms}"
    rows: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}
    if not reason:
        keep_clear = {"the run's raw logs": Path(ctx.runs.raw_dir)}
        if ctx.runs.enabled:
            keep_clear["the run's rows"] = Path(ctx.runs.dir)
        phase = FaultPhase(coord, n_vms, ctx.seed, ctx.runtime, keep_clear)
        before = _freeze_counts(coord)
        try:
            phase.run(plan, stop)
        except Exception as exc:  # noqa: BLE001 - the run's row must still be written
            reason = f"the fault phase failed: {type(exc).__name__}: {exc}"
        rows = phase.rows
        after = _freeze_counts(coord)
        # The run's own freeze columns were recorded before this phase.
        extra = {"fault_freeze_failures": after[0] - before[0], "fault_freeze_rollbacks": after[1] - before[1]}
    cols = {**columns(plan, rows, reason), **extra}
    for row in rows:
        ctx.runs.append_or_rescue("density-faults.jsonl", {"schema": FAULTS_SCHEMA, "run_id": run_id, **row})
    print(f"Fault phase: {cols['fault_verdict']}; {cols['fault_fired']} of {cols['fault_n']} fired; "
          + ", ".join(f"{name} {cols['fault_' + name]}" for name in OUTCOMES), flush=True)
    return cols
