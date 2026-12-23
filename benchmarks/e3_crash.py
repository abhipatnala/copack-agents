"""The crash driver of experiment E3: interrupt a freeze between the VM's exit and the commit.

CoPack freezes an idle VM in this order: it ends the VM's processes, and a
helper then merges the VM's written pages into the agent's files and commits
them. Between the exit and the commit the pages are in RAM only. This driver
interrupts a freeze at a known point of that window and says what each agent
gets back at its next wake, and what the caller is told.

One trial:

  1. A child process holds the coordinator and its VMs. It builds the state
     of the trial: agents that are frozen and committed, agents that are
     live, and the target. Each agent keeps a mark (`MARK <agent> <n>` of the
     C guest) and a set of written pages for each of its live periods.
  2. The target's freeze reaches a hook and says so in a file:
       P1  the VM's processes are gone, the helper has not started;
       P2  the helper stopped before a named step that is before the commit;
       PC  the helper stopped before the sync of the commit's rename;
       P3  the helper stopped before a named step after the commit.
  3. The driver interrupts:
       K1  SIGKILL of the helper, in each of its tries;
       K2  SIGKILL of the child only (the stopped helper is then continued
           or killed: the variants `cont` and `kill`);
       K3  SIGKILL of the child's process group, and cgroup.kill;
       K4, K5  a command of the caller (a reset or a reboot of the host).
  4. It ends what the trial left, and a NEW coordinator over the same
     folders wakes every agent (for K1 and for no interruption, the same
     coordinator does).
  5. Each agent gets an outcome from what the woken guest says and from the
     agent's ledger. The ledger is outside the snapshot folders and is synced
     after each line, so the verdict does not rest on this process's memory.

The names of the command line, the files, the rows and the ledger's lines are
fixed: analysis/e3_recovery.py reads the row files. Standard library and the
repository's own modules only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

STATE_FILE = "e3-crash-state.json"
TRIALS_FILE = "e3-crash-trials.jsonl"
AGENTS_FILE = "e3-crash-agents.jsonl"
CELLS_FILE = "e3-crash-cells.jsonl"
TABLE_FILE = "e3-crash-table.txt"
STATE_SCHEMA = "copack-e3-crash-state/1"
TRIAL_SCHEMA = "copack-e3-crash-trial/1"
AGENT_SCHEMA = "copack-e3-crash-agent/1"
CELL_SCHEMA = "copack-e3-crash-cell/1"
HOOK_SCHEMA = "copack-e3-hook/1"
HELPER_STOP_SCHEMA = "copack-helper-stop/1"

OWN_KINDS = ("none", "K1", "K2", "K3")
EXTERNAL_KINDS = ("K4", "K5")
HOOKS = ("P1", "P2", "PC", "P3")
VARIANTS = ("cont", "kill")
POLICIES = {"adopt": "adopt", "default": "set_aside"}  # the plan's word -> existing_snapshot_policy

# The helper's steps, by the names that it prints (COPACK_FAULT_LOG) and stops at.
STEPS_BEFORE_COMMIT = (
    "pwrite target (new page, in place)", "pwrite journal (page image)", "fdatasync target (new pages)",
    "fdatasync target (base image)", "fdatasync gen (old record)", "pwrite journal (page index)",
    "pwrite journal (new bitmap)", "pwrite journal (new vmstate)", "pwrite journal (header)",
    "fdatasync journal", "rename journal (COMMIT)",
)
STEP_COMMIT_SYNC = "fsync dir (commit)"  # the rename is done and is not synced
STEPS_AFTER_COMMIT = (
    "pwrite target (redo page)", "fdatasync target (redo pages)", "pwrite bitmap.tmp", "fdatasync bitmap.tmp",
    "rename bitmap", "pwrite vmstate.tmp", "fdatasync vmstate.tmp", "rename vmstate", "pwrite gen.tmp",
    "fdatasync gen.tmp", "rename gen", "fsync dir (apply)", "fsync bitmap dir (apply)",
    "fsync vmstate dir (apply)", "unlink journal",
)
# The target's freeze reaches each of these: its last live period wrote pages that the old
# generation holds and pages that it does not hold (Child.period). The step of the File
# backend is not among them.
DEFAULT_P2_STEPS = tuple(s for s in STEPS_BEFORE_COMMIT if s != "fdatasync target (base image)")
DEFAULT_P3_STEPS = ("pwrite target (redo page)", "pwrite gen.tmp", "fsync dir (apply)", "unlink journal")

OUTCOMES = ("new", "new_flagged", "old_reported", "old_silent", "committed_lost", "fresh", "fresh_reported",
            "too_old", "mixed", "refused", "wake_timeout", "no_wake")
DEFECTS = ("committed_lost", "too_old", "mixed", "no_wake")
PRINTED = {
    "new": "new", "new_flagged": "new, but flagged", "old_reported": "old, reported", "old_silent": "old, silent",
    "committed_lost": "committed, then lost (defect)", "fresh": "fresh", "fresh_reported": "fresh, reported",
    "too_old": "too old (defect)", "mixed": "mixed (defect)", "refused": "refused",
    "wake_timeout": "wake ran out of time", "no_wake": "no wake (defect)",
}
ROLES = ("target", "frozen", "recent", "live")
VOID_WHY = ("no_hook_line", "build_failed", "interrupt_missed", "interrupt_unproved", "wake_incomplete",
            "driver_restarted", "external_did_not_stop_host", "external_refused", "effect_log_broken")
# Exit codes of `run` and `resume`.
EXIT_DONE, EXIT_REFUSED, EXIT_DEFECT, EXIT_NO_STATE, EXIT_HOST_UP = 0, 2, 3, 4, 5
EXIT_FINDINGS = 6      # the plan is done, and a cell failed, a control failed or a process was left
EXIT_UNPROVED = 7      # a process of a trial that cannot be proved the trial's was left: the plan stops
EXIT_LOCKED = 8        # another driver holds OUT
EXIT_ROWS = 9          # the plan's end: the rows do not match the trials
TARGET_STATE = 2  # the target's mark at its freeze: state 1 is committed, state 2 is in RAM
# Outcomes in which the guest is in an earlier state than the caller's record.
WENT_BACK = ("old_reported", "old_silent", "committed_lost", "fresh", "fresh_reported", "too_old")
# Exit codes of an external command (the reset step of the reboot flow).
EXTERNAL_REFUSED = (3, 4)  # it triggered nothing: bad input or an armed trial (3), not the marked host (4)
EXTERNAL_STILL_UP = 5      # it triggered, waited for the host to go down, and the host is still up
BROKEN_LOG_FILE = "effect-log-broken.json"  # in a trial's folder: its effect log could not keep a line
WAKE_STARTED_FILE = "wake-started.json"     # in a trial's folder: the new coordinator's child was started
BUILD_ERROR_FILE = "build-error.json"       # in a trial's folder: why its build failed (build_failed)
BUILD_ERROR_LINES = 5                       # the build child's last lines that it keeps
NO_ANSWER = "ERR effect_no_answer"  # the guest waited for the host's answer to its effect request and got none
EFFECT_TRIES = 3  # requests for one step before the driver gives it up

_CELL = re.compile(r"([A-Za-z0-9.]+)\*([0-9]{1,5})")
_SUM = re.compile(r"[0-9a-f]{16}")


class PlanError(ValueError):
    """A plan or a command line that the driver refuses."""


# --- Files that outlive the interruption -------------------------------------------------


def ns_to_ms(ns: int) -> float | int:
    """A stamp of the monotonic clock as it goes into a file: ms with 6 decimal
    places, under a key that ends in `_mono_ms`. 0 means "no stamp" and stays 0.

    No file of this driver holds a stamp in ns. While a host is up for 100 to
    1,000 s, such a stamp has exactly 12 digits, and the repository's leak rule
    refuses a number of exactly 12 digits. After a reset the uptime starts
    again, so the trials after a reset are in that window."""
    return round(ns / 1_000_000, 6) if ns else 0


def mono_ms() -> float | int:
    return ns_to_ms(time.monotonic_ns())


def stamps_in_ms(record: dict[str, Any]) -> dict[str, Any]:
    """A copy of a record of the coordinator in which each `*_mono_ns` stamp is a
    `*_mono_ms` stamp, and no decimal has more than 6 places."""
    out: dict[str, Any] = {}
    for key, val in record.items():
        if key.endswith("_mono_ns") and isinstance(val, int) and not isinstance(val, bool):
            out[key[:-2] + "ms"] = ns_to_ms(val)
        else:
            out[key] = round(val, 6) if isinstance(val, float) else val
    return out


BOOT_ID_FILE = ["/proc/sys/kernel/random/boot_id"]  # --standin-boot-file replaces it (tests only)


def boot_id() -> str:
    """Which boot of the host this is: 16 hex digits made from the kernel's boot id.
    The id itself is not written; two values are only compared. "" when it cannot
    be read, and "" is never the same boot as anything (`same_boot`)."""
    try:
        raw = Path(BOOT_ID_FILE[0]).read_bytes().strip()
    except OSError:
        return ""
    return hashlib.sha256(raw).hexdigest()[:16] if raw else ""


def same_boot(a: str, b: str) -> bool:
    return bool(a) and a == b


def boot_state(a: str, b: str) -> str:
    """`same`, `another` or `unknown`. A boot id that could not be read proves nothing:
    it is not the same boot (no session number of it is used), and it is no reboot."""
    if not a or not b:
        return "unknown"
    return "same" if a == b else "another"


def use_options(opts: dict[str, Any]) -> None:
    """Take the settings of a run that the module's functions read."""
    if opts.get("standin_boot_file"):
        BOOT_ID_FILE[0] = str(opts["standin_boot_file"])


# --- Which process is the trial's ----------------------------------------------------------
#
# Every child of a trial starts with E3_CRASH_TAG=<run id>:<trial id> in its environment, and
# every process that it starts (the coordinator's pagers, VMs and helpers) inherits it. The
# driver signals a process only when /proc/<pid>/environ holds that tag: a session number, a
# pid or a cgroup alone is no proof, because numbers are used again. A process of the trial
# whose environment cannot be read is left alone and counted (`unproved`).

TAG_VAR = "E3_CRASH_TAG"


def trial_tag(run_id: str, trial_id: str) -> str:
    return f"{run_id}:{trial_id}"


def has_tag(pid: int, tag: str) -> bool | None:
    """True: the process carries the trial's tag. False: it carries none or another.
    None: its environment cannot be read (gone, or another user's)."""
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    return f"{TAG_VAR}={tag}".encode() in env.split(b"\0")


# --- The leak rule, for every file that leaves the host ------------------------------------
#
# Everything under OUT is uploaded by the lane except the folder OUT/host-only/, which holds
# what must name the host's paths: the run's options, the children's raw logs, the lock.

HOST_ONLY = "host-only"
OPTIONS_FILE = "e3-crash-options.json"   # in OUT/host-only/: every option of `run`, with its paths
LOCK_FILE = "e3-crash.lock"              # in OUT/host-only/: one driver at a time
NAME_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,30}")   # the guest's rule for a name
NUMBER_WORD = re.compile(r"0|[1-9][0-9]{0,11}")              # a number of the guest, short of 12 digits


def guest_word(word: str) -> str:
    """A word of the guest as a row may hold it: a name or a number by the guest's own
    rule, `-` (no mark) and `?` as the guest writes them, else `?`."""
    if word in ("-", "?") or NAME_WORD.fullmatch(word) or NUMBER_WORD.fullmatch(word):
        return word if len(word) < 12 or not word.isdigit() else "?"
    return "?"


def fit_for_upload(obj: Any) -> tuple[Any, int]:
    """A copy of a row or a file's JSON that the leak rule passes, and how many values
    were replaced. A value that the rule refuses is replaced, never dropped: text
    by the rule's free-text form (a path becomes <path>, else the fixed token), a
    number by the fixed token, a decimal past 6 places by its rounded value."""
    from copack_agents import leak_check

    pats = leak_check.load_leak_patterns()
    changed = 0

    def fit(val: Any) -> Any:
        nonlocal changed
        if isinstance(val, dict):
            return {str(k) if not leak_check.find_leak(str(k), pats) else _count(leak_check.REDACTED): fit(v)
                    for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [fit(v) for v in val]
        if isinstance(val, bool) or val is None:
            return val
        if isinstance(val, float):
            r = round(val, 6)
            if r != val:
                changed += 1
            val = r
        if isinstance(val, (int, float)):
            if leak_check.find_leak(leak_check.number_text(val), pats):
                return _count(leak_check.REDACTED)
            return val
        text = " ".join(str(val).split()) if leak_check._CONTROL.search(str(val)) else str(val)
        if leak_check.find_leak(text, pats):
            return _count(leak_check.free_text(text, pats))
        if text != val:
            changed += 1
        return text

    def _count(v: Any) -> Any:
        nonlocal changed
        changed += 1
        return v

    out = fit(obj)
    leak_check.check_tree(out, pats, where="row")
    return out, changed


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sync_dir(folder: Path) -> None:
    fd = os.open(str(folder), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_synced(path: Path, row: dict[str, Any]) -> None:
    """One JSON line at the end of the file. The file is synced, then its folder.
    Never a global sync: that would also sync the drive under test."""
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    sync_dir(path.parent)


def append_row(path: Path, row: dict[str, Any]) -> None:
    """append_synced of a row that leaves the host: the row is fitted to the leak rule first."""
    append_synced(path, fit_for_upload(row)[0])


def drop_rows_of(path: Path, trial_id: str) -> int:
    """Take the rows of one trial out of a row file (a pending trial's rows that an
    earlier driver wrote before it died), as one replace. Returns how many."""
    if not path.exists():
        return 0
    kept, dropped = [], 0
    for raw in path.read_bytes().split(b"\n"):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            row = None
        if isinstance(row, dict) and row.get("trial_id") == trial_id:
            dropped += 1
        else:
            kept.append(raw)
    if dropped:
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, b"".join(r + b"\n" for r in kept))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        sync_dir(path.parent)
    return dropped


def fit_files(folder: Path) -> int:
    """Check every JSON and JSON-lines file under the folder against the leak rule and
    write again, fitted, each one that it refuses. Returns the files written again.
    A line that is not whole JSON (cut by an interruption) stays as it is if it passes,
    else it is replaced by the fixed token."""
    from copack_agents import leak_check

    pats = leak_check.load_leak_patterns()
    fixed = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or HOST_ONLY in path.relative_to(folder).parts:
            continue
        if path.suffix not in (".json", ".jsonl", ".txt", ".prev"):
            continue
        data = path.read_bytes()
        lines, change = [], False
        for raw in data.split(b"\n"):
            try:
                obj = json.loads(raw) if raw.strip() else None
            except ValueError:
                obj = None
            if obj is not None:
                got, n = fit_for_upload(obj)
                change = change or n > 0
                lines.append(json.dumps(got, sort_keys=True).encode() if n else raw)
            else:
                text = raw.decode("utf-8", "replace")
                bad = leak_check.find_leak(text, pats) is not None
                change = change or bad
                lines.append(leak_check.REDACTED.encode() if bad else raw)
        if change:
            tmp = path.with_name(path.name + ".fit")
            tmp.write_bytes(b"\n".join(lines))
            os.replace(tmp, path)
            sync_dir(path.parent)
            fixed += 1
    return fixed


def write_synced(path: Path, payload: Any, keep_prev: bool = False) -> None:
    """Replace the file as one step: a new file, synced, renamed over the old
    one, and the folder synced. With keep_prev the old file stays as `.prev`."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    if keep_prev and read_json(path) is not None:
        # Only a whole file becomes the copy: a file that was cut must not take the place of a good copy.
        prev = path.with_name(path.name + ".prev")
        prev.unlink(missing_ok=True)
        os.link(path, prev)
    os.replace(tmp, path)
    sync_dir(path.parent)


def read_json(path: Path) -> Any | None:
    """The file's JSON, or None for a file that is missing, cut or not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The whole JSON lines of a file. A line that is not whole JSON was cut by
    an interruption and is skipped."""
    rows: list[dict[str, Any]] = []
    try:
        data = path.read_bytes()
    except OSError:
        return rows
    for raw in data.split(b"\n"):
        if raw.strip():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def make_trial_dir(tdir: Path) -> None:
    """Make OUT/trials/<trial_id> so that its name lasts: sync OUT/trials, which holds
    it, and OUT too when OUT/trials is new. A file's own sync does not make the
    entry of its folder in the folder above durable."""
    trials = tdir.parent
    if not trials.is_dir():
        trials.mkdir(parents=True)
        sync_dir(trials.parent)
    tdir.mkdir(exist_ok=True)
    sync_dir(trials)


class Ledger:
    """The outside record of a trial: one file of JSON lines for each agent."""

    def __init__(self, folder: Path, by: str) -> None:
        self.folder, self.by = folder, by
        if not folder.is_dir():
            folder.mkdir(parents=True, exist_ok=True)
            sync_dir(folder.parent)   # the folder's own name, in the folder that holds it

    def add(self, agent: str, ev: str, **more: Any) -> None:
        append_row(self.folder / f"{agent}.jsonl", {"ev": ev, "mono_ms": mono_ms(), "by": self.by, **more})


# --- The plan ------------------------------------------------------------------------------


def parse_plan(text: str, external: set[str]) -> list[dict[str, Any]]:
    """`<kind>.<hook>[.<variant>][.<policy>]*<trials>` with commas between the cells."""
    cells: list[dict[str, Any]] = []
    for item in (part.strip() for part in text.split(",")):
        if not item:
            continue
        m = _CELL.fullmatch(item)
        if m is None:
            raise PlanError(f"cell {item!r}: write <kind>.<hook>[.<variant>][.<policy>]*<trials>")
        words, trials = m[1].split("."), int(m[2])
        kind = words[0]
        if kind not in OWN_KINDS + EXTERNAL_KINDS:
            raise PlanError(f"cell {item!r}: unknown kind {kind!r}; the kinds are "
                            f"{', '.join(OWN_KINDS + EXTERNAL_KINDS)}")
        if kind in EXTERNAL_KINDS and kind not in external:
            raise PlanError(f"cell {item!r}: the kind {kind} needs --external {kind}=COMMAND")
        hook = variant = policy = ""
        for word in words[1:]:
            if word in HOOKS and not hook:
                hook = word
            elif word in VARIANTS and not variant:
                variant = word
            elif word in POLICIES and not policy:
                policy = word
            else:
                raise PlanError(f"cell {item!r}: {word!r} is not a hook, a variant or a policy (or it is there twice)")
        if trials < 1:
            raise PlanError(f"cell {item!r}: the count of trials must be 1 or more")
        if kind == "none":
            if hook or variant or policy:
                raise PlanError(f"cell {item!r}: the kind none takes no hook, variant or policy")
        else:
            if not hook:
                raise PlanError(f"cell {item!r}: the kind {kind} needs a hook: {', '.join(HOOKS)}")
            if kind == "K1" and hook == "P1":
                raise PlanError(f"cell {item!r}: K1 kills the helper, and at P1 the helper has not started")
            if kind == "K1" and policy:
                raise PlanError(f"cell {item!r}: K1 takes no policy: the same coordinator wakes the agents")
            if kind != "K1" and not policy:
                raise PlanError(f"cell {item!r}: the kind {kind} needs a policy: adopt or default")
            needs_variant = kind == "K2" and hook != "P1"
            if needs_variant and not variant:
                raise PlanError(f"cell {item!r}: K2 at {hook} needs a variant: cont (the stopped helper is "
                                f"continued) or kill (it is killed)")
            if variant and not needs_variant:
                raise PlanError(f"cell {item!r}: a variant is for K2 at P2, PC or P3 only")
        cell = ".".join(w for w in (kind, hook, variant, policy) if w)
        cells.append({"cell": cell, "cell_seq": len(cells) + 1, "kind": kind, "hook": hook, "variant": variant,
                      "policy": policy, "trials": trials})
    if not cells:
        raise PlanError("the plan has no cell")
    return cells


def step_list(text: str | None, default: tuple[str, ...], allowed: tuple[str, ...], what: str) -> list[str]:
    steps = [s.strip() for s in text.split("|") if s.strip()] if text else list(default)
    for step in steps:
        if step not in allowed:
            raise PlanError(f"{what}: {step!r} is not one of: {' | '.join(allowed)}")
    if not steps:
        raise PlanError(f"{what}: no step")
    return steps


def expand_plan(cells: list[dict[str, Any]], p2: list[str], p3: list[str]) -> list[dict[str, Any]]:
    """Every trial of the plan, in its order. The trials of a P2 or P3 cell take the steps in turn."""
    trials: list[dict[str, Any]] = []
    for cell in cells:
        for t in range(cell["trials"]):
            step = {"P2": p2[t % len(p2)], "P3": p3[t % len(p3)], "PC": STEP_COMMIT_SYNC}.get(cell["hook"], "")
            trials.append({
                "trial_id": f"c{cell['cell_seq']:02d}-t{t + 1:04d}", "cell": cell["cell"], "cell_seq": cell["cell_seq"],
                "trial": t + 1, "kind": cell["kind"], "hook": cell["hook"], "step": step,
                "variant": cell["variant"], "policy": cell["policy"],
            })
    return trials


def agent_list(n_frozen: int, n_recent: int, n_live: int) -> list[dict[str, Any]]:
    """The agents of a trial: the frozen ones (the last `n_recent` of them get a
    fresh commit), then the live ones, then the target."""
    roles = ["frozen"] * (n_frozen - n_recent) + ["recent"] * n_recent + ["live"] * n_live + ["target"]
    return [{"agent": f"a{k:03d}", "k": k, "role": role} for k, role in enumerate(roles, start=1)]


def expected_outcomes(kind: str, hook: str, variant: str, policy: str, marks: bool = False) -> dict[str, list[str]]:
    """What a reading of the code expects for each role. An outcome outside it is counted as unexpected.

    `marks`: the run has the coordinator's lost_period_marks on. A new coordinator
    then reports what a restart lost, so an old state is reported and not silent,
    and a fresh state is reported too."""
    if kind in ("none", "K1"):
        target = ["old_reported"] if (kind == "K1" and hook == "P2") else ["new"]
        return {"target": target, "frozen": ["new"], "recent": ["new"], "live": ["new"]}
    old = "old_reported" if marks else "old_silent"
    if policy == "default":
        # With the marks, every agent whose snapshot is set aside is reported: all its state.
        return dict.fromkeys(ROLES, ["fresh_reported" if marks else "fresh"])
    if hook == "P3":
        target = ["new"]
    elif hook == "PC":
        # The rename is done. A kill leaves it to the kernel; a reset of the host may lose it.
        target = ["new", old] if kind == "K4" else ["new"]
    elif hook == "P2" and kind == "K2" and variant == "cont":
        target = ["new", old]  # the orphan may commit
    else:
        target = [old]
    return {"target": target, "frozen": ["new"], "recent": ["new"], "live": [old]}


def is_control(kind: str, hook: str, policy: str) -> bool:
    """A trial whose target must give the new generation, or the base is broken."""
    return kind == "none" or (hook == "P3" and (kind == "K1" or policy == "adopt"))


def control_passes(trial: dict[str, Any], part: dict[str, Any], marks: bool = False) -> bool:
    """A control looks at every agent: the target must give the new state, and every agent
    its expected outcome (so `new_flagged` in a control fails it)."""
    if not is_control(trial["kind"], trial["hook"], trial["policy"]):
        return False
    expected = expected_outcomes(trial["kind"], trial["hook"], trial["variant"], trial["policy"], marks)
    return part["target_outcome"] == "new" and all(
        outcome in expected.get(role, []) for role, per in part["outcomes"].items() for outcome in per)


# --- Processes -----------------------------------------------------------------------------


def proc_stat(pid: int) -> tuple[str, str, int] | None:
    """(name, state, session) of a process, or None if it is gone."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    head, _, rest = raw.rpartition(")")
    fields = rest.split()
    if len(fields) < 4:
        return None
    return head.partition("(")[2], fields[0], int(fields[3])


def alive(pid: int) -> bool:
    st = proc_stat(pid)
    return st is not None and st[1] not in ("Z", "X")


def session_pids(sids: list[int]) -> list[tuple[int, str]]:
    """(pid, name) of every live process whose session is one of `sids`. The
    children of a trial start their own session, and the coordinator's helpers,
    pagers and VMs stay in it, so this finds what a trial left."""
    found: list[tuple[int, str]] = []
    if not sids:
        return found
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            st = proc_stat(int(entry))
            if st is not None and st[2] in sids and st[1] not in ("Z", "X"):
                found.append((int(entry), st[0]))
    return sorted(found)


def tagged_pids(tag: str) -> list[tuple[int, str]]:
    """(pid, name) of every live process whose environment holds the tag, whatever its
    session: a process of a trial that left its child's session (setsid) is found by its
    tag alone. The tag proves it the trial's in any boot (after a real reboot there is none)."""
    found: list[tuple[int, str]] = []
    for entry in os.listdir("/proc"):
        if entry.isdigit() and has_tag(int(entry), tag):
            st = proc_stat(int(entry))
            if st is not None and st[1] not in ("Z", "X"):
                found.append((int(entry), st[0]))
    return sorted(found)


def cgroup_pids(cgroup_dir: str) -> list[tuple[int, str]]:
    try:
        pids = [int(p) for p in (Path(cgroup_dir) / "cgroup.procs").read_text(encoding="ascii").split()]
    except (OSError, ValueError):
        return []
    return [(pid, (proc_stat(pid) or ("?", "", 0))[0]) for pid in pids if alive(pid)]


def wait_gone(pids: list[int], timeout_s: float) -> float | int:
    """The monotonic time in ms at which none of `pids` was alive, or 0 if one outlived the wait."""
    deadline = time.monotonic() + timeout_s
    while True:
        if not any(alive(pid) for pid in pids):
            return mono_ms()
        if time.monotonic() >= deadline:
            return 0
        time.sleep(0.002)


def cgroup_kill(cgroup_dir: str) -> str:
    """Write 1 to the sandboxes' cgroup.kill. `no_cgroup` when the folder is not there (a stand-in)."""
    kill_file = Path(cgroup_dir) / "cgroup.kill" if cgroup_dir else None
    if kill_file is None or not kill_file.exists():
        return "no_cgroup"
    try:
        kill_file.write_text("1\n", encoding="ascii")
        return "sent"
    except OSError:
        return "failed"


# --- The coordinator of a child ------------------------------------------------------------


def trial_data_dir(opts: dict[str, Any], trial_id: str) -> Path:
    return Path(opts["data"]) / "t" / trial_id


def trial_sockets_dir(opts: dict[str, Any], trial_id: str) -> Path:
    return Path(opts["sockets_dir"] or (Path(opts["data"]) / "sockets")) / trial_id


def run_work_dir(opts: dict[str, Any]) -> Path:
    """The coordinators' work folder, one for the whole run. It holds only the slot folder
    (work/slot), onto which each VM's own socket folder is bound in the VM's mount namespace.
    The golden snapshot pins its vsock socket at work/slot/vsock.sock of the coordinator that
    built it, and every agent snapshot keeps that path. So every coordinator of the run, in
    every trial and after a reset or a reboot, must have the same slot folder: a folder of a
    trial would be gone after that trial's row, and Firecracker cannot load the golden then."""
    return Path(opts["data"]) / "work"


GOLDEN_SLOT_FILE = "e3-golden-slot.json"   # in <data>/golden: the vsock path that the golden pins


def golden_slot_problem(opts: dict[str, Any]) -> str:
    """Why the golden snapshot in --data cannot be loaded by this run's coordinators, or "".
    A golden that this driver built names its pinned vsock path in GOLDEN_SLOT_FILE. One with
    no such file was built by another layout (a trial's own slot folder) and pins a path
    that a later trial does not have."""
    if not golden_exists(opts):
        return ""
    note = read_json(Path(opts["data"]) / "golden" / GOLDEN_SLOT_FILE)
    want = str(run_work_dir(opts) / "slot" / "vsock.sock")
    if not isinstance(note, dict) or note.get("vsock") != want:
        return ("the golden snapshot in --data pins another vsock path than this run's slot folder "
                "(it was built before the slot folder was one for the run): give a new --data")
    return ""


def cgroup_dir(opts: dict[str, Any]) -> str:
    return "" if opts["standin_vm"] else str(Path("/sys/fs/cgroup") / opts["cgroup_name"])


def coordinator_class(opts: dict[str, Any]) -> Any:
    """FCCoordinator, or (tests only) the class `Coordinator` of the file that --standin-coordinator names."""
    from copack_agents.fc_coordinator import FCCoordinator

    path = opts.get("standin_coordinator")
    if not path:
        return FCCoordinator
    import importlib.util

    spec = importlib.util.spec_from_file_location("e3_standin_coordinator", path)
    if spec is None or spec.loader is None:
        raise PlanError(f"--standin-coordinator: cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Coordinator


def takes_lost_period_marks(cls: Any) -> bool:
    import inspect

    return "lost_period_marks" in inspect.signature(cls.__init__).parameters


def make_coordinator(opts: dict[str, Any], trial_id: str, policy: str, log_dir: Path) -> Any:
    from copack_agents.config import CoordinatorConfig, PathsConfig

    tdata = trial_data_dir(opts, trial_id)
    paths = PathsConfig(
        work_dir=str(run_work_dir(opts)), snapshots_dir=str(tdata / "snapshots"),
        sockets_dir=str(trial_sockets_dir(opts, trial_id)), logs_dir=str(tdata / "logs"),
        golden_dir=str(Path(opts["data"]) / "golden"), kv_dir=str(tdata / "kv"),
    )
    for key, field in (("slot", "diff_ring_path"), ("gate", "io_gate_path"), ("bin_dir", "bin_dir"),
                       ("firecracker", "firecracker_bin"), ("kernel", "kernel_path"), ("rootfs", "rootfs_path")):
        if opts.get(key):
            setattr(paths, field, str(opts[key]))
    cfg = CoordinatorConfig(backend="uffd", cgroup_name=opts["cgroup_name"], memory_max_mb=int(opts["memory_max_mb"]),
                            guest_mem_mb=int(opts["tier_mb"]), paths=paths)
    standin = bool(opts["standin_vm"])
    # lost_period_marks goes to every coordinator of a run, the one that builds and the
    # new one: the first leaves the marks that the second reads.
    more = {"lost_period_marks": True} if opts.get("lost_period_marks") else {}
    coord = coordinator_class(opts)(cfg, mock_runtime=standin, existing_snapshot_policy=policy, **more)
    if standin:
        # Tests only: a stand-in cgroup, and a program in place of Firecracker. The
        # coordinator's own load, freeze, merge and wake paths run as on a real host.
        paths.ensure_dirs()
        coord.mock_runtime = False
        words = shlex.split(opts["standin_vm"])
        vm_log = open(log_dir / "standin-vm.log", "ab")  # noqa: SIM115 - lives as long as the child

        def spawn(sock_dir: Path, api_sock: Path) -> subprocess.Popen[bytes]:
            # E3_STANDIN_SLOT: the slot folder that Firecracker's mount namespace binds onto
            # sock_dir, so that the stand-in knows where a pinned vsock path lands.
            return subprocess.Popen([*words, str(api_sock), str(Path(sock_dir) / "vsock.sock")],
                                    stdout=vm_log, stderr=vm_log,
                                    env={**os.environ, "E3_STANDIN_SLOT": str(coord.slot_dir)})

        coord._spawn_firecracker = spawn
    if opts["standin_helper"]:
        coord.merge_bin = str(opts["standin_helper"])
    return coord


def golden_exists(opts: dict[str, Any]) -> bool:
    gdir = Path(opts["data"]) / "golden" / f"tier_{int(opts['tier_mb'])}m"
    return (gdir / "vmstate").exists() and (gdir / "mem.golden").exists()


def clean_text(text: object, opts: dict[str, Any], out: Path) -> str:
    """An error's text made fit for a row: one line, the run's folders named and
    not spelled out, and then the repository's rule for free text (any other
    path becomes <path>, an address <ip>, at most 160 characters)."""
    from copack_agents import leak_check

    return leak_check.free_text(_name_run_folders(text, opts, out))


def _name_run_folders(text: object, opts: dict[str, Any], out: Path) -> str:
    """One line, with the run's folders named and not spelled out."""
    line = " ".join(str(text).split())
    for path, word in ((str(out), "<out>"), (str(opts.get("sockets_dir") or ""), "<sockets>"),
                       (str(opts["data"]), "<data>")):
        if path:
            line = line.replace(path, word)
    return line


# Every Firecracker API path that the coordinator calls, as its message names it:
# "Firecracker <method> <path> failed (<status>): <body>" (copack_agents/fc_coordinator.py).
_API_CALL = re.compile(r"(Firecracker (?:GET|PUT|PATCH) )/(boot-source|drives/rootfs|machine-config|entropy|vsock"
                       r"|actions|vm|snapshot/create|snapshot/load)(?=\s)")


def clean_whole_text(text: object, opts: dict[str, Any], out: Path) -> str:
    """clean_text with no cut at 160 characters, for the lines of a failed build's file: a
    refusal of Firecracker's API is one line of some 330 characters, and its cause is at its
    end. The rule is the repository's free-text rule step by step, on the whole line before
    any cut: a path becomes <path>, and a later slash after one makes the line one fixed
    token; a control character becomes a space; an address becomes <ip>; a decimal is cut to
    6 places; a line that a deny pattern still matches is one fixed token. Only the cut at
    MAX_FREE_TEXT is left out, so the text is never cut before the rule has run on it.
    shortcut: it reads leak_check's own patterns (_PATH_IN_TEXT, _CONTROL, _LONG_DECIMAL); a
    test holds it equal to clean_text on every line of 160 characters or less, so a change of
    the rule there shows here."""
    from copack_agents import leak_check as lc

    # The coordinator's refusal names the API call ("Firecracker PUT /snapshot/load failed"). Its
    # slash is no path of the host, and as a path it would make the rule refuse any later slash,
    # such as that of Firecracker's own "Input/output error". So the call is named without it first.
    named = _API_CALL.sub(lambda m: m.group(1) + m.group(2).replace("/", "_"), _name_run_folders(text, opts, out))
    line = lc._PATH_IN_TEXT.sub("<path>", lc._CONTROL.sub(" ", named))
    first = line.find("<path>")
    if first >= 0 and "/" in line[first:].replace("<path>", ""):
        return lc.REDACTED
    line = lc._LONG_DECIMAL.sub(r"\1", lc.mask_addresses(line))
    return lc.REDACTED if lc.find_leak(line, lc.load_leak_patterns()) is not None else line


def after_boot_name(path: str, out: Path) -> str:
    """The reboot flow's check after a boot (E3_AFTER_BOOT), as a row holds it: relative
    to OUT when it is in OUT, else its file name, so that no row holds a path of the host.
    Empty when the variable is not set."""
    if not path:
        return ""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(out.resolve()))
    except ValueError:
        return "<outside OUT>/" + p.name[:120]


def timed_out(exc: BaseException) -> bool:
    """True when a time limit is anywhere in the error's chain."""
    seen = 0
    cur: BaseException | None = exc
    while cur is not None and seen < 8:
        if isinstance(cur, (TimeoutError, subprocess.TimeoutExpired)):
            return True
        cur, seen = cur.__cause__ or cur.__context__, seen + 1
    return False


def read_check(reply: str) -> tuple[bool, str, int]:
    """(passed, sum, pages checked) of the guest's reply to VERIFY_PAGES_DIRTY."""
    parts = reply.split()
    if parts[:1] == ["OK"] and len(parts) >= 5 and _SUM.fullmatch(parts[4]) and parts[1].isdigit():
        return True, parts[4], int(parts[1])
    return False, "", 0


class HelperStop:
    """While it is in place, each merge run of the helper for one agent is told to
    stop before a named step and to say so in the next hook file.

    The coordinator starts the helper with subprocess.run and its own
    environment. For the time of the target's freeze that name is this
    object's `_run`, which adds the three variables of the helper's stop for a
    merge of this agent and passes every other command on as it is. A run
    that only settles an older journal (--recover) gets no stop.
    """

    def __init__(self, merge_bin: str, snap_dir: str, step: str, trial_dir: Path, agent: str) -> None:
        self.merge_bin, self.snap_dir, self.step, self.trial_dir, self.agent = merge_bin, snap_dir, step, trial_dir, agent
        self.runs = 0

    def __enter__(self) -> "HelperStop":
        self._real = subprocess.run
        subprocess.run = self._run  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: object) -> None:
        subprocess.run = self._real

    def _run(self, cmd: Any, *args: Any, **kwargs: Any) -> Any:
        words = [str(c) for c in cmd] if isinstance(cmd, (list, tuple)) else []
        if "--diff" in words and any(self.merge_bin in w for w in words) and any(self.snap_dir in w for w in words):
            self.runs += 1
            env = dict(kwargs.get("env") or os.environ)
            env.update(COPACK_FAULT_STOP_AT=self.step, COPACK_FAULT_STOP_AGENT=self.agent,
                       COPACK_FAULT_STOP_MARKER=str(self.trial_dir / f"hook-{self.runs}.json"))
            kwargs["env"] = env
        return self._real(cmd, *args, **kwargs)


class Child:
    """The process that holds a coordinator: it builds a trial and freezes the
    target (phase `build`), or it is the new coordinator of a wake (phase `wake`)."""

    def __init__(self, out: Path, trial_id: str) -> None:
        state = load_state(out)
        if state is None:
            raise SystemExit("no state file")
        self.out, self.opts = out, state["options"]
        use_options(self.opts)
        self.dir = out / "trials" / trial_id
        self.raw_dir = out / HOST_ONLY / "trials" / trial_id   # the raw logs: they can name paths
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.trial = read_json(self.dir / "trial.json")
        if self.trial is None:
            raise SystemExit("no trial.json")
        self.agents = self.trial["agents"]
        self.ledger = Ledger(self.dir / "ledger", "child")
        self.coord: Any = None
        self.effects: Any = None
        self.wake_timeout = float(self.opts["wake_timeout_s"])
        self.tier = int(self.opts["tier_mb"])

    def start(self, policy: str) -> None:
        from benchmarks import e3_effects

        self.coord = make_coordinator(self.opts, self.trial["trial_id"], policy, self.raw_dir)
        self.effects = e3_effects.EffectLog(self.dir / "effects.jsonl", mode=self.opts["effects_mode"])

    # --- the guest ---

    def cmd(self, agent: str, text: str, timeout_s: float = 60.0) -> str:
        return str(self.coord.run_guest_cmd(agent, text, timeout_s=timeout_s))

    def must(self, agent: str, text: str) -> str:
        reply = self.cmd(agent, text)
        if not reply.startswith("OK"):
            raise RuntimeError(f"{text.split()[0]} failed on {agent}: {reply[:60]}")
        return reply

    def effect(self, agent: str, step: object) -> str:
        from benchmarks import e3_effects

        rec = self.coord._agents[agent]
        key = " KEY" if self.opts["effects_key"] else ""
        try:
            return e3_effects.effect_rpc(rec.vsock_path, self.coord.cfg.vsock_port, f"EFFECT {agent} {step}{key}",
                                         self.effects, timeout_s=60.0)
        except OSError as exc:
            # The log could not keep a line (a short write, or a sync that failed). After a
            # failed sync the file can hold a whole line for a request that got no answer, and
            # the rows count the file's lines. So the trial is void: this file says so. An
            # OSError of the connection to the guest, with the log whole, is not this case.
            broken = isinstance(exc, e3_effects.LogBroken) or getattr(self.effects, "_broken", None) is not None
            if broken and not (self.dir / BROKEN_LOG_FILE).exists():   # the first failure is the one kept
                write_synced(self.dir / BROKEN_LOG_FILE, {
                    "mono_ms": mono_ms(), "agent": agent, "step": str(step),
                    "error": clean_text(f"{type(exc).__name__}: {exc}", self.opts, self.out)})
            raise

    def period(self, agent: dict[str, Any], n: int, last_sum: str) -> str:
        """One live period of an agent that is awake: a dirty set, the mark n, the effect of step n, the sum."""
        aid = agent["agent"]
        # Two dirty sets. The first has one seed for the agent, so every period writes the same
        # pages again: the freeze must replace pages that the old generation holds (they go
        # through the helper's journal). The second has a seed of its own: pages that the old
        # generation does not hold, which the helper writes in place before the commit.
        touch = float(self.opts["touch_mb"])
        self.must(aid, f"TOUCH {touch} uniform {70000 + agent['k']} 0")
        self.must(aid, f"TOUCH {touch / 2} uniform {80000 + 1000 * n + agent['k']} 0")
        self.ledger.add(aid, "mark_sent", n=n)
        reply = self.cmd(aid, f"MARK {aid} {n}")
        # `ERR mark_dir_sync <errno>` is an error reply for a mark that IS set: the guest's file
        # and its variable both hold it, only the sync of the file's folder failed. So the mark
        # counts as answered, and the ledger keeps the reply as it came.
        if reply != f"OK {aid} {n}" and not reply.startswith("ERR mark_dir_sync"):
            raise RuntimeError(f"MARK failed on {aid}: {reply[:60]}")
        self.ledger.add(aid, "mark_answered", n=n, reply=reply)
        # A guest that says effect_no_answer is asked again, as a caller would. If the
        # host's log had applied the first request (a slow host), the next one is a
        # double that no rollback made. Every reply is in the ledger, so the rows can
        # tell such a double from one that follows a rollback.
        for _ in range(EFFECT_TRIES):
            reply = self.effect(aid, n)
            self.ledger.add(aid, "effect", n=n, reply=reply)
            if reply != NO_ANSWER:
                break
        if not reply.startswith("OK "):
            raise RuntimeError(f"EFFECT failed on {aid}: {reply[:60]}")
        ok, total, checked = read_check(self.cmd(aid, "VERIFY_PAGES_DIRTY"))
        if not ok or total == last_sum:
            raise RuntimeError(f"no whole state {n} on {aid} that differs from the state before it")
        self.ledger.add(aid, "sum", n=n, sum=total, checked=checked)
        return total

    # --- a freeze by the coordinator's own reclaim step ---

    def park(self, aid: str) -> BaseException | None:
        """Freeze this agent's VM now. Returns what the freeze raised, if it raised."""
        from copack_agents.fc_coordinator import AgentPhase, VMState

        coord, rec = self.coord, self.coord._agents[aid]
        errors: list[BaseException] = []
        freeze = coord._freeze_vm

        def freeze_and_tell(r: Any) -> None:
            try:
                freeze(r)
            except Exception as exc:
                errors.append(exc)
                raise

        def pick(emergency: bool) -> tuple[Any, str]:
            if rec.busy or rec.state not in (VMState.HOT, VMState.TRIMMED):
                return None, ""
            return rec, "freeze"

        coord._freeze_vm, coord._pick_victim_unlocked = freeze_and_tell, pick
        try:
            coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0)
            coord._reclaim_one_victim(emergency=True)
        finally:
            for name in ("_freeze_vm", "_pick_victim_unlocked"):
                vars(coord).pop(name, None)
        if not errors and rec.state != VMState.FROZEN:
            errors.append(RuntimeError(f"the VM is {rec.state.value} after the freeze"))
        return errors[0] if errors else None

    def freeze(self, aid: str, n: int) -> tuple[bool, str, dict[str, Any]]:
        """Freeze state n of the agent and write what came of it into its ledger.
        Returns (committed, error text, the coordinator's record of the freeze)."""
        seen = max((e["seq"] for e in self.coord.freeze_entries()), default=0)
        self.ledger.add(aid, "freeze_started", n=n)
        exc = self.park(aid)
        entry = next((e for e in self.coord.freeze_entries(after_seq=seen) if e["agent_id"] == aid), {})
        error = clean_text(f"{type(exc).__name__}: {exc}", self.opts, self.out) if exc is not None else ""
        entry = stamps_in_ms(entry)
        if entry.get("committed"):
            self.ledger.add(aid, "commit_reached", n=n, how="freeze_entry", gen=entry["gen"],
                            durable_mono_ms=entry.get("durable_mono_ms", 0), durable_exact=entry["durable_exact"])
            return True, error, entry
        self.ledger.add(aid, "freeze_failed", n=n, error=error or "the freeze left no record")
        return False, error, entry

    # --- phase build ---

    def build(self) -> int:
        from copack_agents.fc_coordinator import AgentPhase

        trial, opts = self.trial, self.opts
        self.start("set_aside")
        coord = self.coord
        problem = golden_slot_problem(opts)
        if problem:
            raise RuntimeError(problem)
        coord.build_golden_snapshot(self.tier, guest_init_cmds=[f"ALLOC {int(opts['heap_mb'])} 0"])
        note = Path(opts["data"]) / "golden" / GOLDEN_SLOT_FILE
        if not note.exists():   # the first build of the run made the golden: it pins this path
            write_synced(note, {"vsock": str(coord.slot_vsock_path)})
        sums: dict[str, str] = {}
        for agent in self.agents:
            aid = agent["agent"]
            coord.register_agent(aid, agent["k"], tier_mb=self.tier)
            coord.acquire_hot(aid, timeout_s=self.wake_timeout)
            ok, total, _ = read_check(self.cmd(aid, "VERIFY_PAGES_DIRTY"))
            if not ok:
                raise RuntimeError(f"{aid} has no whole state after its fork")
            self.ledger.add(aid, "forked", sum=total)
            self.must(aid, f"SET_AGENT {agent['k']}")
            sums[aid] = self.period(agent, 1, total)
            committed, error, _ = self.freeze(aid, 1)
            if not committed:
                raise RuntimeError(f"a freeze with no fault failed on {aid}: {error}")
        for agent in self.agents:
            if agent["role"] == "frozen":
                continue
            aid = agent["agent"]
            coord.acquire_hot(aid, timeout_s=self.wake_timeout)
            sums[aid] = self.period(agent, 2, sums[aid])
            if agent["role"] == "recent":
                committed, error, _ = self.freeze(aid, 2)
                if not committed:
                    raise RuntimeError(f"a freeze with no fault failed on {aid}: {error}")
            elif agent["role"] == "live":
                coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=3600.0)
        write_synced(self.dir / "built.json", {"mono_ms": mono_ms(), "agents": len(self.agents)})

        target = self.agents[-1]["agent"]
        rec = coord._agents[target]
        hook, kind = trial["hook"], trial["kind"]
        if hook == "P1":
            self._arm_gap(rec)
            committed, error, entry = self.freeze(target, 2)
        elif hook:
            with HelperStop(coord.merge_bin, str(rec.snap_dir), trial["step"], self.dir, target) as stop:
                committed, error, entry = self.freeze(target, 2)
            entry = {**entry, "stop_runs": stop.runs}
        else:
            committed, error, entry = self.freeze(target, 2)
        write_synced(self.dir / "freeze-ended.json", {"committed": committed, "error": error, "entry": entry})
        if kind not in ("none", "K1"):
            # The interruption is the driver's. A freeze that came back means that
            # the hook was not reached: the driver sees this file and ends the child.
            while True:
                time.sleep(3600.0)
        self.wake_all("same")
        coord.stop()
        return 0

    def _arm_gap(self, rec: Any) -> None:
        """Hook P1: when the target's freeze has ended the VM and is about to
        start the merge, say so in the hook file and wait there for the driver."""
        coord, real = self.coord, self.coord._merge_and_commit
        vm_pids = [pid for pid in (rec.fc_pid, rec.uffd_pid) if pid > 0]

        def at_gap(r: Any, diff_slot: Path, vmstate_new: Path) -> Any:
            if r is not rec:
                return real(r, diff_slot, vmstate_new)
            write_synced(self.dir / "hook-1.json", {
                "schema": HOOK_SCHEMA, "hook": "P1", "agent": rec.agent_id, "gen": int(rec.freeze_target_gen),
                "pid": os.getpid(), "mono_ms": mono_ms(),
                "exit_mono_ms": ns_to_ms(int(getattr(rec, "freeze_exit_ns", 0) or 0)),
                "vm_pids": vm_pids, "vm_gone": bool(vm_pids) and not any(alive(pid) for pid in vm_pids),
            })
            threading.Event().wait()  # until the interruption

        coord._merge_and_commit = at_gap

    # --- the wakes after the interruption ---

    def wake(self) -> int:
        if not golden_exists(self.opts):
            raise RuntimeError("the golden snapshot is not where the build left it")
        problem = golden_slot_problem(self.opts)
        if problem:
            raise RuntimeError(problem)
        self.start(POLICIES.get(self.trial["policy"], "set_aside"))
        self.coord.build_golden_snapshot(self.tier, guest_init_cmds=[f"ALLOC {int(self.opts['heap_mb'])} 0"])
        for agent in self.agents:
            self.coord.register_agent(agent["agent"], agent["k"], tier_mb=self.tier)
        self.wake_all("new")
        self.coord.stop()
        return 0

    def wake_all(self, who: str) -> None:
        """Wake every agent, the target first, and write what each wake gave."""
        from copack_agents.fc_coordinator import AgentPhase

        path = self.dir / "wake.jsonl"
        for agent in [self.agents[-1], *self.agents[:-1]]:
            aid = agent["agent"]
            obs: dict[str, Any] = {"ev": "wake", "agent": aid, "woke": False, "mono_ms": mono_ms()}
            try:
                rec, wake_ms = self.coord.acquire_hot(aid, timeout_s=self.wake_timeout)
            except Exception as exc:  # noqa: BLE001 - a refusal is an outcome
                obs.update(wake_error=clean_text(f"{type(exc).__name__}: {exc}", self.opts, self.out),
                           wake_timed_out=timed_out(exc))
                append_row(path, obs)
                continue
            obs.update(woke=True, wake_ms=round(wake_ms, 3), flagged=bool(rec.woke_from_rollback),
                       snapshot_gen=int(rec.snapshot_gen))
            if self.opts.get("lost_period_marks"):
                # What a coordinator with lost_period_marks says of a restart, on the wake's record.
                loss, gen = getattr(rec, "restart_loss", None), getattr(rec, "restart_loss_gen", None)
                obs.update(restart_loss=loss if loss is None else str(loss),
                           restart_loss_gen=gen if gen is None else int(gen))
            try:
                # The reply's first six words: OK and the five values. The seventh is the mark
                # file's path in the guest, which no file that leaves the host holds. Each
                # value is kept only if it is a name or a number by the guest's own rule.
                words = self.cmd(aid, "READMARK", self.wake_timeout).split()
                obs["readmark"] = " ".join(words[:1] + [guest_word(w) for w in words[1:6]])
                obs["check"] = self.cmd(aid, "VERIFY_PAGES_DIRTY", self.wake_timeout)
                # The agent's next step, as an agent that goes on would send it. A guest
                # that went back does not hold the answer and asks the host again.
                obs["retry_no_answer"] = 0
                for _ in range(EFFECT_TRIES):
                    obs["retry"] = self.effect(aid, "NEXT")
                    if obs["retry"] != NO_ANSWER:
                        break
                    obs["retry_no_answer"] += 1
            except Exception as exc:  # noqa: BLE001 - so is a guest that does not answer
                obs.update(guest_error=clean_text(f"{type(exc).__name__}: {exc}", self.opts, self.out),
                           guest_timed_out=timed_out(exc))
            append_row(path, obs)
            # The agent has said what it is: its VM ends here. A woken VM stays in the
            # coordinator's admission count until it is frozen, and one that was adopted
            # counts with its whole guest size, so a few of them would hold up every later wake.
            try:
                self.coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=3600.0)
                self.coord.destroy_agent(aid)
            except Exception:  # noqa: BLE001
                pass
        stats = self.coord.stats
        append_row(path, {
            "ev": "wake_done", "coordinator": who, "boot_id": boot_id(), "mono_ms": mono_ms(),
            "snapshots_adopted": int(stats.snapshots_adopted), "snapshots_set_aside": int(stats.snapshots_set_aside),
            "rollback_wakes": int(stats.rollback_wakes), "freeze_rollbacks": int(stats.freeze_rollbacks),
            **({"restart_losses": int(getattr(stats, "restart_losses", 0))}
               if self.opts.get("lost_period_marks") else {}),
        })


def child_main(args: argparse.Namespace) -> int:
    child = Child(Path(args.out), args.trial)
    return child.build() if args.phase == "build" else child.wake()


# --- The verdict, from the files of a trial ------------------------------------------------


def classify_agent(agent: dict[str, Any], ledger: list[dict[str, Any]], obs: dict[str, Any] | None,
                   marks: bool = False, policy: str = "", wake_ran: bool = True) -> dict[str, Any]:
    """The agent's row. It rests on the agent's ledger and on what the wake gave, and on nothing else.

    `marks`: the run has lost_period_marks on. The row then also holds what the
    wake's record said of a restart (`restart_loss`, `restart_loss_gen`), and the
    outcome takes it in:
      - an old state with restart_loss "live_period" is `old_reported`;
      - a fresh state with restart_loss "all_state" is `fresh_reported`;
      - a report that is not true is the failed check `false_report`: a loss
        said where nothing was lost, the wrong kind of loss, or a generation
        that is not the one that came back.
    With `marks` off the row has none of this and is as it was.
    """
    row = _agent_verdict(agent, ledger, obs, policy, wake_ran)
    row["false_report"] = False
    if not marks:
        return row
    loss = obs.get("restart_loss") if obs else None
    gen = obs.get("restart_loss_gen") if obs else None
    row.update(restart_loss=loss, restart_loss_gen=gen)
    if loss is None:
        return row
    if loss == "live_period" and row["outcome"] == "old_silent":
        row["outcome"] = "old_reported"
    elif loss == "all_state" and row["outcome"] == "fresh":
        row["outcome"] = "fresh_reported"
    out = row["outcome"]
    wrong = ""
    if out in ("new", "new_flagged"):
        wrong = f"the wake said that {loss} was lost, and the new state came back"
    elif loss == "live_period" and out in ("fresh", "fresh_reported"):
        wrong = "the wake said that a live period was lost, and all state was"
    elif loss == "all_state" and out in ("old_reported", "old_silent"):
        wrong = "the wake said that all state was lost, and the last commit came back"
    elif loss not in ("live_period", "all_state"):
        wrong = f"restart_loss {str(loss)[:20]!r} is not a known value"
    elif gen != row["snapshot_gen"]:
        wrong = f"restart_loss_gen is {gen}, and generation {row['snapshot_gen']} came back"
    if wrong:
        row["false_report"] = True
        row["detail"] = (row["detail"] + "; " if row["detail"] else "") + wrong
    return row


def _agent_verdict(agent: dict[str, Any], ledger: list[dict[str, Any]], obs: dict[str, Any] | None,
                   policy: str = "", wake_ran: bool = True) -> dict[str, Any]:
    """The outcome by the ledger and the woken guest alone, before any report of a restart.

    `policy`: the trial's policy word ("adopt", "default", or "" for the same coordinator).
    Only under "default" is a state with no mark the expected fresh fork; under any other,
    an agent with a committed state that comes back with no mark lost a commit.
    `wake_ran`: the wake's child ran. An agent with no line of it then has `no_wake`."""
    aid = agent["agent"]
    answered = {int(e["n"]) for e in ledger if e.get("ev") == "mark_answered"}
    committed = [int(e["n"]) for e in ledger if e.get("ev") == "commit_reached"]
    sums = {int(e["n"]): e.get("sum", "") for e in ledger if e.get("ev") == "sum"}
    sums[0] = next((e.get("sum", "") for e in ledger if e.get("ev") == "forked"), "")
    effect_top = max((int(e["n"]) for e in ledger if e.get("ev") == "effect"
                      and str(e.get("reply", "")).startswith("OK ")), default=0)
    no_answer: dict[int, int] = {}   # step -> replies effect_no_answer that the driver got for it
    for e in ledger:
        if e.get("ev") == "effect" and e.get("reply") == NO_ANSWER:
            no_answer[int(e["n"])] = no_answer.get(int(e["n"]), 0) + 1
    row: dict[str, Any] = {
        "effect_no_answer": sum(no_answer.values()), "retry_step": None, "no_answer_steps": no_answer,
        "agent": aid, "role": agent["role"], "mark_ram": max(answered, default=0),
        "mark_committed": max(committed, default=0), "woke": False, "wake_error": "", "wake_timed_out": False,
        "wake_ms": None, "flagged": False, "snapshot_gen": None, "var_agent": "", "var_n": "", "file_agent": "",
        "file_n": "", "file_bytes": "", "check_ok": False, "sum": "", "sum_expected": "", "effect_top": effect_top,
        "retry_reply": "", "outcome": "", "detail": "", "split": False, "other_agent": False, "effect_ahead": False,
    }
    if obs is None:
        # The wake's child ran and wrote nothing for this agent: it died or was ended in the wake.
        row["detail"] = "no line of a wake"
        if wake_ran:
            row["outcome"] = "no_wake"
        return row
    row.update(woke=bool(obs.get("woke")), wake_ms=obs.get("wake_ms"), flagged=bool(obs.get("flagged")),
               snapshot_gen=obs.get("snapshot_gen"), retry_reply=str(obs.get("retry", "")))
    if not row["woke"]:
        row.update(wake_error=str(obs.get("wake_error", "")), wake_timed_out=bool(obs.get("wake_timed_out")))
        row["outcome"] = "wake_timeout" if row["wake_timed_out"] else "refused"
        row["detail"] = row["wake_error"]
        return row
    if obs.get("guest_error"):
        row.update(wake_error=str(obs["guest_error"]), wake_timed_out=bool(obs.get("guest_timed_out")))
    words = str(obs.get("readmark", "")).split()
    if words[:1] != ["OK"] or len(words) < 6:
        # The VM came up and did not say which state it is.
        row["outcome"] = "wake_timeout" if obs.get("guest_timed_out") else "refused"
        row["detail"] = row["wake_error"] or f"READMARK answered {' '.join(words)[:60]!r}"
        return row
    words = words[:1] + [guest_word(w) for w in words[1:6]]
    row.update(var_agent=words[1], var_n=words[2], file_agent=words[3], file_n=words[4], file_bytes=words[5])
    row["split"] = (words[1], words[2]) != (words[3], words[4])
    check_ok, total, _ = read_check(str(obs.get("check", "")))
    row.update(check_ok=check_ok, sum=total)
    mark = int(words[2]) if words[2].isdigit() else 0
    row["effect_ahead"] = effect_top > mark
    # The step that the woken guest asked for next: the reply names it, else it is the one after the mark.
    retry = str(obs.get("retry", "")).split()
    step = int(retry[2]) if retry[:1] == ["OK"] and len(retry) >= 3 and retry[2].isdigit() else mark + 1
    row["retry_step"] = step
    if obs.get("retry_no_answer"):
        no_answer[step] = no_answer.get(step, 0) + int(obs["retry_no_answer"])
        row["effect_no_answer"] = sum(no_answer.values())
    if not check_ok:
        if "check" not in obs:
            row["outcome"] = "wake_timeout" if obs.get("guest_timed_out") else "refused"
            row["detail"] = row["wake_error"] or "no answer to the page check"
        else:
            row.update(outcome="mixed", detail=f"the whole-page check failed: {str(obs.get('check'))[:60]}")
        return row
    if words[1] == "-":
        row["sum_expected"] = sums[0]
        if total == sums[0] and policy != "default" and row["mark_committed"] >= 1:
            row.update(outcome="committed_lost",
                       detail=f"the ledger holds the commit of state {row['mark_committed']}, and the wake gave the "
                              f"fork's state, under the policy {policy or 'of the same coordinator'}")
        elif total == sums[0]:
            row["outcome"] = "fresh"
        else:
            row.update(outcome="mixed", detail="no mark, and the page sum is not the sum of the state after the fork")
        return row
    if words[1] != aid:
        row.update(outcome="mixed", other_agent=True, detail=f"the mark names the agent {words[1][:31]}")
        return row
    if not words[2].isdigit() or mark not in answered:
        row.update(outcome="mixed", detail=f"the mark {words[2][:20]} is not one that the ledger knows")
        return row
    row["sum_expected"] = sums.get(mark, "")
    if total != sums.get(mark):
        row.update(outcome="mixed", detail=f"the mark is {mark}, and the page sum is not the sum of state {mark}")
        return row
    top = row["mark_ram"]
    if mark == top:
        row["outcome"] = "new_flagged" if row["flagged"] else "new"
    elif mark == top - 1:
        if row["mark_committed"] >= top:
            row.update(outcome="committed_lost",
                       detail=f"the ledger holds the commit of state {top}, and the wake gave state {mark}")
        else:
            row["outcome"] = "old_reported" if row["flagged"] else "old_silent"
    else:
        row.update(outcome="too_old", detail=f"the wake gave state {mark}, and state {top} was in RAM")
    return row


def effect_counts(path: Path, agents: list[dict[str, Any]]) -> dict[str, int]:
    """The trial's effect log, with its doubles told apart by what made them.

    A double after a rollback: the woken guest was in an earlier state and asked
    again for the step after its mark. A double after `effect_no_answer`: the
    guest said that the host did not answer, the driver asked again, and the log
    had applied the first request (a slow host). No freeze made that one.
    """
    rows = [r for r in read_lines(path) if "effect_id" in r]
    applied = sum(1 for r in rows if r.get("applied"))
    doubles: dict[tuple[str, int], int] = {}
    for r in rows:
        if r.get("double"):
            step = (str(r.get("agent")), int(r.get("n", 0)))
            doubles[step] = doubles.get(step, 0) + 1
    after_rollback = after_no_answer = 0
    for a in agents:
        for (agent, n), count in doubles.items():
            if agent != a["agent"]:
                continue
            rolled = int(n == a["retry_step"] and a["outcome"] in WENT_BACK)
            after_rollback += rolled
            after_no_answer += min(count - rolled, int(a["no_answer_steps"].get(n, 0)))
    total = sum(doubles.values())
    return {"effects_requests": len(rows), "effects_applied": applied, "effects_doubles": total,
            "effects_doubles_after_rollback": after_rollback, "effects_doubles_after_no_answer": after_no_answer,
            "effects_doubles_other": total - after_rollback - after_no_answer,
            "effects_no_answer": sum(int(a["effect_no_answer"]) for a in agents),
            "effects_answered_again": len(rows) - applied,
            # An agent that went back, whose retry did not reach the log: its double is missing.
            "effects_retry_failed": sum(1 for a in agents if a["outcome"] in WENT_BACK
                                        and not str(a["retry_reply"]).startswith("OK")),
            "effects_torn_lines": torn_lines(path)}


def torn_lines(path: Path) -> int:
    """Lines of a JSON-lines file that are not whole JSON (cut by an interruption)."""
    try:
        data = path.read_bytes()
    except OSError:
        return 0
    count = 0
    for raw in data.split(b"\n"):
        if raw.strip():
            try:
                json.loads(raw)
            except ValueError:
                count += 1
    return count


def classify_trial(trial_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The outcome columns of a trial's row, and its agents' rows, from the trial's files."""
    trial = read_json(trial_dir / "trial.json") or {}
    wakes = read_lines(trial_dir / "wake.jsonl")
    by_agent = {w["agent"]: w for w in wakes if w.get("ev") == "wake"}
    done = next((w for w in wakes if w.get("ev") == "wake_done"), {})
    marks = bool(trial.get("lost_period_marks"))
    # The wake ran: the new coordinator's child was started (wake-started.json), or the same
    # coordinator outlived the target's freeze (freeze-ended.json) and went on to the wakes.
    same = trial.get("kind") in ("none", "K1")
    wake_ran = (trial_dir / ("freeze-ended.json" if same else WAKE_STARTED_FILE)).exists()
    agents = [classify_agent(a, read_lines(trial_dir / "ledger" / f"{a['agent']}.jsonl"), by_agent.get(a["agent"]),
                             marks, str(trial.get("policy", "")), wake_ran) for a in trial.get("agents", [])]
    outcomes: dict[str, dict[str, int]] = {}
    for row in agents:
        if row["outcome"]:
            per = outcomes.setdefault(row["role"], {})
            per[row["outcome"]] = per.get(row["outcome"], 0) + 1
    target = agents[-1] if agents else {}
    checks = {"split": sum(1 for r in agents if r["split"]), "agent_id": sum(1 for r in agents if r["other_agent"])}
    if marks:
        checks["false_report"] = sum(1 for r in agents if r["false_report"])
    part = {
        **({"lost_period_marks": True, "restart_losses": done.get("restart_losses")} if marks else {}),
        "coordinator": done.get("coordinator", ""),
        "commit_reached": bool(target) and target["mark_committed"] >= target["mark_ram"] > 0,
        "target_outcome": target.get("outcome", ""), "target_detail": target.get("detail", ""),
        "outcomes": outcomes, "checks_failed": checks,
        "defect": any(r["outcome"] in DEFECTS for r in agents) or any(checks.values()),
        # Only a wake that never started leaves the trial incomplete: one that started and
        # ended early gives `no_wake` for each agent that it did not reach (a defect).
        "wake_incomplete": not wake_ran,
        "effects_ahead": sum(1 for r in agents if r["effect_ahead"]),
        "snapshots_adopted": done.get("snapshots_adopted"), "snapshots_set_aside": done.get("snapshots_set_aside"),
        "rollback_wakes": done.get("rollback_wakes"), "freeze_rollbacks": done.get("freeze_rollbacks"),
        "boot_id_wake": done.get("boot_id", ""),
        **effect_counts(trial_dir / "effects.jsonl", agents),
    }
    return part, agents


# --- The outcome table of a cell -----------------------------------------------------------


def cell_rows(trials: list[dict[str, Any]], plan: list[dict[str, Any]], marks: bool = False) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for seq in sorted({t["cell_seq"] for t in plan}):
        planned = [t for t in plan if t["cell_seq"] == seq]
        rows = [r for r in trials if r["cell_seq"] == seq]
        good = [r for r in rows if not r["void"]]
        first = planned[0]
        expected = expected_outcomes(first["kind"], first["hook"], first["variant"], first["policy"], marks)
        counts: dict[str, dict[str, dict[str, int]]] = {}
        unexpected = 0
        for role in ROLES:
            for outcome in OUTCOMES:
                per_trial = [int(r["outcomes"].get(role, {}).get(outcome, 0)) for r in good]
                if sum(per_trial):
                    counts.setdefault(role, {})[outcome] = {
                        "agents": sum(per_trial), "trials": sum(1 for c in per_trial if c),
                        "per_trial_min": min(per_trial), "per_trial_max": max(per_trial),
                    }
                    if outcome not in expected.get(role, []):
                        unexpected += sum(per_trial)
        void_why: dict[str, int] = {}
        steps: dict[str, int] = {}
        for r in rows:
            if r["void"]:
                void_why[r["void_why"]] = void_why.get(r["void_why"], 0) + 1
            elif r["step"]:
                steps[r["step"]] = steps.get(r["step"], 0) + 1
        defects = sum(c["agents"] for role in counts.values() for o, c in role.items() if o in DEFECTS)
        checks = sum(sum(r["checks_failed"].values()) for r in good)
        controls = [r for r in good if r["control"]]
        controls_failed = sum(1 for r in controls if not r["control_ok"])
        left = max((int(r["leftover_after"]) for r in rows), default=0)
        retry_failed = sum(int(r.get("effects_retry_failed", 0)) for r in good)
        torn = sum(int(r.get("effects_torn_lines", 0)) for r in good)
        if defects or checks or controls_failed or left:
            verdict = "fail"
        elif not good:
            verdict = "void"
        else:
            # A retry that did not reach the effect log, or a cut line of it, makes the doubles'
            # count low: the cell is not ok, and it is no defect of the system.
            verdict = "unexpected" if (unexpected or retry_failed or torn) else "ok"
        cells.append({
            "schema": CELL_SCHEMA, "cell": first["cell"], "cell_seq": seq, "kind": first["kind"], "hook": first["hook"],
            "variant": first["variant"], "policy": first["policy"], "trials_planned": len(planned),
            "trials_run": len(rows), "trials_void": len(rows) - len(good), "void_why": void_why, "steps": steps,
            "counts": counts, "expected": expected, "unexpected": unexpected, "defects": defects,
            "checks_failed": checks, "controls": len(controls), "controls_failed": controls_failed,
            "leftover_after_max": left, "effects_ahead": sum(int(r["effects_ahead"]) for r in good),
            **{key: sum(int(r[key]) for r in good) for key in (
                "effects_doubles", "effects_doubles_after_rollback", "effects_doubles_after_no_answer",
                "effects_doubles_other", "effects_no_answer")},
            "effects_retry_failed": retry_failed, "effects_torn_lines": torn,
            # Void trials whose files show a defect: a finding of the run, in no count of the cell.
            "void_defects": sum(1 for r in rows if r["void"] and r.get("void_defect")),
            "verdict": verdict,
        })
    return cells


def table_text(cells: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for c in cells:
        t = c["trials_run"] - c["trials_void"]
        lines.append(f"cell {c['cell_seq']:02d} {c['cell']}: {t} trial(s) counted of {c['trials_run']} run and "
                     f"{c['trials_planned']} planned, {c['trials_void']} void; verdict {c['verdict']}")
        for why, n in sorted(c["void_why"].items()):
            lines.append(f"  void: {why} {n}")
        for step, n in sorted(c["steps"].items()):
            lines.append(f"  hook before the step {step!r}: {n} trial(s)")
        for role in ROLES:
            for outcome, n in c["counts"].get(role, {}).items():
                mark = "" if outcome in c["expected"].get(role, []) else "  [not expected]"
                if role == "target":
                    lines.append(f"  target: {PRINTED[outcome]}: {n['agents']} of {t} trial(s){mark}")
                elif n["per_trial_min"] == n["per_trial_max"]:
                    lines.append(f"  {role}: {PRINTED[outcome]}: {n['per_trial_min']} agents in each of {t} trials{mark}")
                else:
                    lines.append(f"  {role}: {PRINTED[outcome]}: between {n['per_trial_min']} and {n['per_trial_max']} "
                                 f"agents in each of {t} trials{mark}")
        lines.append(f"  defects {c['defects']}, failed checks {c['checks_failed']}, controls {c['controls']} "
                     f"({c['controls_failed']} failed), agents not as expected {c['unexpected']}, processes left "
                     f"after a trial (most) {c['leftover_after_max']}")
        lines.append(f"  effect log ahead of the guest: {c['effects_ahead']} agent(s)")
        lines.append(f"  effects applied twice: {c['effects_doubles']}; of these after a rollback: "
                     f"{c['effects_doubles_after_rollback']}; after the guest said effect_no_answer (a slow host, "
                     f"no rollback): {c['effects_doubles_after_no_answer']}; other: {c['effects_doubles_other']}; "
                     f"replies effect_no_answer: {c['effects_no_answer']}")
        lines.append(f"  retries that did not reach the effect log: {c.get('effects_retry_failed', 0)}; cut lines of "
                     f"the effect log: {c.get('effects_torn_lines', 0)}")
        lines.append(f"  void trials whose files show a defect: {c.get('void_defects', 0)}")
    return "\n".join(lines) + "\n"


def plan_exit(cells: list[dict[str, Any]]) -> int:
    """The exit code of a plan that is done: 0 only when no cell failed (a defect, a failed
    check, a process left after a trial), no control failed, no void trial's files show a
    defect and every cell has a trial that counts, else EXIT_FINDINGS."""
    # A cell whose verdict is `void` has no trial that counts: the plan has no result for it.
    if any(c["verdict"] in ("fail", "void") or c["controls_failed"] or c["leftover_after_max"]
           or c.get("void_defects") for c in cells):
        return EXIT_FINDINGS
    return EXIT_DONE


def write_tables(out: Path, plan: list[dict[str, Any]], marks: bool = False) -> list[dict[str, Any]]:
    cells = cell_rows(read_lines(out / TRIALS_FILE), plan, marks)
    tmp = out / (CELLS_FILE + ".tmp")
    tmp.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in cells), encoding="utf-8")
    os.replace(tmp, out / CELLS_FILE)
    tmp = out / (TABLE_FILE + ".tmp")
    tmp.write_text(table_text(cells), encoding="utf-8")
    os.replace(tmp, out / TABLE_FILE)
    return cells


# --- The state file ------------------------------------------------------------------------


# Options that name the host's paths or commands. The state file, which leaves the host, holds
# HOST_ONLY_WORD in their place; their values are in OUT/host-only/e3-crash-options.json.
PATH_OPTIONS = ("data", "slot", "gate", "sockets_dir", "bin_dir", "firecracker", "kernel", "rootfs", "standin_vm",
                "standin_helper", "standin_coordinator", "standin_boot_file", "external")
HOST_ONLY_WORD = "<host-only>"


def load_state(out: Path) -> dict[str, Any] | None:
    """The state file, or the one before it when the file is cut or not JSON, with the
    options of OUT/host-only/ in place of their marks."""
    for name in (STATE_FILE, STATE_FILE + ".prev"):
        state = read_json(out / name)
        if isinstance(state, dict) and state.get("schema") == STATE_SCHEMA:
            host = read_json(out / HOST_ONLY / OPTIONS_FILE)
            if isinstance(host, dict):
                state["options"] = {**state.get("options", {}), **host}
            return state
    return None


def save_state(out: Path, state: dict[str, Any]) -> None:
    state["updated_utc"] = utc_now()
    shown = dict(state)
    shown["options"] = {k: (HOST_ONLY_WORD if k in PATH_OPTIONS and v else v) for k, v in state["options"].items()}
    write_synced(out / STATE_FILE, shown, keep_prev=True)


# --- The driver ----------------------------------------------------------------------------


class Driver:
    def __init__(self, out: Path, state: dict[str, Any]) -> None:
        self.out, self.state, self.opts = out, state, state["options"]
        use_options(self.opts)
        self.cgroup = cgroup_dir(self.opts)

    def set_phase(self, phase: str) -> None:
        self.state.update(phase=phase, phase_boot_id=boot_id())
        save_state(self.out, self.state)

    @staticmethod
    def hold_for_a_test(where: str) -> None:
        """Tests only: with E3_TEST_HOLD=<where> the driver waits here, so that a test
        can kill it at a known point (at the hook, or while the wake's child runs)."""
        if os.environ.get("E3_TEST_HOLD") == where:
            threading.Event().wait()

    def note(self, tdir: Path, partial: dict[str, Any]) -> None:
        """The driver's own notes of a trial: the children's sessions, the stamps and what it
        sent. Whether a trial is void, `order_ok` and the row's three stamps come from it."""
        write_synced(tdir / "partial.json", partial)

    def tag(self, trial_id: str) -> str:
        return trial_tag(self.state["run_id"], trial_id)

    def spawn(self, tdir: Path, trial_id: str, phase: str) -> subprocess.Popen[bytes]:
        raw = self.out / HOST_ONLY / "trials" / trial_id
        raw.mkdir(parents=True, exist_ok=True)
        with open(raw / f"child-{phase}.log", "ab") as log:
            return subprocess.Popen(
                [sys.executable, "-m", "benchmarks.e3_crash", "child", "--out", str(self.out), "--trial", trial_id,
                 "--phase", phase], cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env={**os.environ, TAG_VAR: self.tag(trial_id)})

    def end_leftovers(self, sids: list[int], trial_id: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
        """SIGKILL every process of the trial that is still there. Returns (ended, unproved).

        A process is a candidate when its environment holds the trial's tag (one look through
        /proc: this also finds one that left its session), when its session is one of the
        trial's children's, or when it is in the sandboxes' cgroup. It gets the signal only
        when its environment holds the trial's tag. A candidate of a session or the cgroup
        whose environment cannot be read is left and returned in `unproved`; one that holds
        no tag or another is not the trial's and is not counted. The caller gives no session
        of a boot that is not proved this one: such a number may name another's process.
        The cgroup gets cgroup.kill only when every process in it is proved the trial's."""
        tag = self.tag(trial_id)
        found: list[tuple[int, str]] = []
        unproved: list[tuple[int, str]] = []
        for _ in range(5):
            # A process can start one more before its own signal comes (a coordinator that
            # tries its merge again): look until a look finds nothing.
            now = session_pids(sids)
            now += [p for p in cgroup_pids(self.cgroup) if p not in now]
            now += [p for p in tagged_pids(tag) if p not in now]
            proved = [p for p in now if has_tag(p[0], tag)]
            unproved = [p for p in now if has_tag(p[0], tag) is None and alive(p[0])]
            if not proved:
                break
            for pid, _name in proved:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            in_cgroup = cgroup_pids(self.cgroup)
            if self.cgroup and in_cgroup and all(has_tag(pid, tag) for pid, _ in in_cgroup):
                cgroup_kill(self.cgroup)
            wait_gone([pid for pid, _ in proved], 10.0)
            found += [p for p in proved if p not in found]
        return found, unproved

    # --- one trial ---

    def say_golden_slot(self) -> None:
        """One line in the driver's log when a build has just written the golden's note: the
        vsock path that the golden pins, cleaned as a row's text is."""
        note = read_json(Path(self.opts["data"]) / "golden" / GOLDEN_SLOT_FILE)
        if not isinstance(note, dict) or not note.get("vsock"):
            return
        pinned, data = str(note["vsock"]), str(self.opts["data"])
        where = (f"{os.path.relpath(pinned, data)} in <data>" if pinned.startswith(data.rstrip("/") + "/")
                 else pinned)
        print(clean_text(f"golden snapshot: it pins its vsock at {where}", self.opts, self.out), flush=True)

    def run_trial(self, trial: dict[str, Any]) -> dict[str, Any]:
        opts, tid = self.opts, trial["trial_id"]
        had_note = (Path(opts["data"]) / "golden" / GOLDEN_SLOT_FILE).exists()
        tdir = self.out / "trials" / tid
        if tdir.exists():
            shutil.rmtree(tdir)  # a trial that an earlier driver left without a row
        make_trial_dir(tdir)
        tdata = trial_data_dir(opts, tid)
        for folder in (tdata, trial_sockets_dir(opts, tid)):
            if folder.exists():
                shutil.rmtree(folder)
        agents = agent_list(int(opts["frozen"]), int(opts["recent"]), int(opts["live"]))
        write_synced(tdir / "trial.json", {**trial, "agents": agents,
                                           **({"lost_period_marks": True} if opts.get("lost_period_marks") else {})})
        partial: dict[str, Any] = {
            "started_utc": utc_now(), "t0_mono_ms": mono_ms(), "boot_id_build": boot_id(), "sids": [],
            "void_why": "", "hook_line": "", "hook_mono_ms": 0, "interrupt_mono_ms": 0, "gone_mono_ms": 0,
            "at_hook": False, "interrupts": 0, "interrupt_what": "", "orphan": "", "cgroup_kill": "",
        }
        self.note(tdir, partial)
        self.set_phase("build")
        child = self.spawn(tdir, tid, "build")
        partial["sids"] = [child.pid]
        self.note(tdir, partial)
        ledger = Ledger(tdir / "ledger", "driver")
        target = agents[-1]["agent"]
        kind = trial["kind"]
        try:
            if kind in ("none", "K1"):
                self._same_coordinator(trial, tdir, child, partial, ledger, target)
            else:
                self._interrupt(trial, tdir, child, partial, ledger, target)
        finally:
            if child.poll() is None and kind not in EXTERNAL_KINDS:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    pass
                child.wait()
        partial["build_s"] = round((mono_ms() - partial["t0_mono_ms"]) / 1000.0, 3)
        self.note(tdir, partial)
        if not had_note:
            self.say_golden_slot()
        if partial["void_why"] == "build_failed":
            self.keep_build_error(tdir, tid, child.returncode)
        return self.finish_trial(trial, partial)

    def keep_build_error(self, tdir: Path, tid: str, rc: int | None) -> None:
        """A failed build keeps its reason: the last lines of the build child's output (its
        traceback; a refusal of Firecracker's API is in it with Firecracker's own fault message),
        made fit for a file that leaves the host, in the trial's BUILD_ERROR_FILE. Each line is
        kept whole (clean_whole_text): the cause of Firecracker's fault message is at its end."""
        try:
            raw = (self.out / HOST_ONLY / "trials" / tid / "child-build.log").read_text(encoding="utf-8",
                                                                                          errors="replace")
        except OSError:
            raw = ""
        lines = [ln for ln in raw.splitlines() if ln.strip()][-BUILD_ERROR_LINES:]
        write_synced(tdir / BUILD_ERROR_FILE,
                     {"rc": rc, "lines": [clean_whole_text(ln, self.opts, self.out) for ln in lines]})

    def _wait_file(self, paths: list[Path], child: subprocess.Popen[bytes], timeout_s: float) -> Path | None:
        """The first of `paths` that holds whole JSON, or None when the child ended or the time is over."""
        deadline = time.monotonic() + timeout_s
        while True:
            for path in paths:
                if read_json(path) is not None:
                    return path
            if child.poll() is not None or time.monotonic() >= deadline:
                for path in paths:  # a last look: the child may have written and ended
                    if read_json(path) is not None:
                        return path
                return None
            time.sleep(0.002)

    def _built(self, tdir: Path, child: subprocess.Popen[bytes], partial: dict[str, Any]) -> bool:
        if self._wait_file([tdir / "built.json"], child, float(self.opts["build_timeout_s"])) is None:
            partial["void_why"] = "build_failed"
            return False
        return True

    def _read_hook(self, path: Path, trial: dict[str, Any], partial: dict[str, Any], ledger: Ledger, target: str,
                   n_try: int, child_pid: int = 0) -> dict[str, Any]:
        """Take in a hook's line: copy it into the notes and the target's ledger. For a
        hook after the commit, the ledger gets its `commit_reached` line here, synced
        before any signal goes out."""
        text = path.read_text(encoding="utf-8").strip()
        line = json.loads(text)
        stamp = line.get("mono_ms", 0)
        partial.update(hook_line=text,
                       hook_mono_ms=round(float(stamp), 6) if isinstance(stamp, (int, float)) and stamp else 0)
        step = str(line.get("step", ""))
        ledger.add(target, "hook_seen", hook=trial["hook"], step=step, **{"try": n_try}, pid=int(line.get("pid", 0)),
                   hook_mono_ms=partial["hook_mono_ms"])
        # Every hook line needs a stamp above 0, a pid, and the generation that the target's
        # freeze writes (its second: state 1 was the first freeze, state 2 the one under test).
        pid = line.get("pid")
        sound = (partial["hook_mono_ms"] > 0 and isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
                 and line.get("gen") == TARGET_STATE and line.get("agent") == target)
        if trial["hook"] == "P1":
            # The line must say that both processes of the VM were seen gone, and be the child's.
            proves = sound and line.get("schema") == HOOK_SCHEMA and line.get("vm_gone") is True and pid == child_pid
        else:
            # The first time that the step is reached, in a merge run (not a recovery run).
            proves = (sound and line.get("schema") == HELPER_STOP_SCHEMA and step == trial["step"]
                      and line.get("nth") == 1 and line.get("recover") is False)
        if not proves:
            partial["void_why"] = "no_hook_line"   # a line of another point is not this hook's line
            return {}
        if step in STEPS_AFTER_COMMIT:
            ledger.add(target, "commit_reached", n=TARGET_STATE, how="hook", step=step)
        return line

    def _stopped(self, pid: int, sid: int, tag: str = "") -> bool:
        """Wait a moment for the helper to be stopped at its hook. False if the
        process is gone or is not one of this trial (its session and, when given, its tag)."""
        deadline = time.monotonic() + 5.0
        if pid <= 0 or (tag and not has_tag(pid, tag)):
            return False
        while time.monotonic() < deadline:
            st = proc_stat(pid)
            if st is None or st[2] != sid or st[1] in ("Z", "X"):
                return False
            if st[1] in ("T", "t"):
                return True
            time.sleep(0.001)
        return False

    def _signal(self, pid: int, sig: int, partial: dict[str, Any], ledger: Ledger, target: str, kind: str,
                what: str) -> bool:
        """Send the interrupt. False when the process ended between the look and the signal:
        nothing was interrupted, and the trial is void (`interrupt_missed`)."""
        ledger.add(target, "interrupt", kind=kind, what=what, pid=pid)
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            partial.update(at_hook=False, void_why=partial["void_why"] or "interrupt_missed")
            return False
        partial["interrupt_mono_ms"] = mono_ms()
        partial["interrupts"] += 1
        partial["interrupt_what"] = (partial["interrupt_what"] + "; " if partial["interrupt_what"] else "") + what
        return True

    def _same_coordinator(self, trial: dict[str, Any], tdir: Path, child: subprocess.Popen[bytes],
                          partial: dict[str, Any], ledger: Ledger, target: str) -> None:
        """No interruption, or K1: the helper gets SIGKILL at its hook in each try, and the child lives on."""
        opts = self.opts
        whole = float(opts["build_timeout_s"]) + 300.0 + len(agent_list(int(opts["frozen"]), int(opts["recent"]),
                                                                        int(opts["live"]))) * 15.0 \
            + 3.0 * float(opts["wake_timeout_s"])
        if trial["kind"] == "K1" and self._built(tdir, child, partial):
            n_try = 0
            while True:
                n_try += 1
                hit = self._wait_file([tdir / f"hook-{n_try}.json", tdir / "freeze-ended.json"], child,
                                      float(opts["hook_timeout_s"]))
                if hit is None or hit.name == "freeze-ended.json":
                    if n_try == 1:
                        partial["void_why"] = "no_hook_line"
                    break
                line = self._read_hook(hit, trial, partial, ledger, target, n_try, child.pid)
                if not line:
                    break
                pid = int(line.get("pid", 0))
                partial["at_hook"] = self._stopped(pid, child.pid, self.tag(trial["trial_id"]))
                if not partial["at_hook"]:
                    partial["void_why"] = "interrupt_missed"
                    break
                if not self._signal(pid, signal.SIGKILL, partial, ledger, target, "K1",
                                    f"SIGKILL to the helper, try {n_try}"):
                    break
                partial["gone_mono_ms"] = wait_gone([pid], 10.0)
                if partial["gone_mono_ms"]:   # no line for a process that outlived the wait
                    ledger.add(target, "gone", pid=pid)
        elif trial["kind"] == "K1":
            return
        try:
            child.wait(timeout=whole)
        except subprocess.TimeoutExpired:
            pass
        if not partial["void_why"] and read_json(tdir / "built.json") is None:
            partial["void_why"] = "build_failed"

    def _interrupt(self, trial: dict[str, Any], tdir: Path, child: subprocess.Popen[bytes],
                   partial: dict[str, Any], ledger: Ledger, target: str) -> None:
        """K2, K3 and the external kinds: wait for the hook, then end the coordinator."""
        opts, kind = self.opts, trial["kind"]
        if not self._built(tdir, child, partial):
            return
        hit = self._wait_file([tdir / "hook-1.json", tdir / "freeze-ended.json"], child, float(opts["hook_timeout_s"]))
        if hit is None or hit.name == "freeze-ended.json":
            partial["void_why"] = "no_hook_line"
            return
        line = self._read_hook(hit, trial, partial, ledger, target, 1, child.pid)
        if not line:
            return
        hook_pid = int(line.get("pid", 0))
        helper = hook_pid if trial["hook"] != "P1" else 0
        partial["at_hook"] = (self._stopped(helper, child.pid, self.tag(trial["trial_id"])) if helper else
                              hook_pid == child.pid and child.poll() is None)
        if not partial["at_hook"]:
            partial["void_why"] = "interrupt_missed"
            return
        self.note(tdir, partial)
        self.set_phase("at_hook")
        self.hold_for_a_test("at_hook")
        if kind in EXTERNAL_KINDS:
            self._external(trial, tdir, partial, ledger, target)
            return
        if kind == "K2":
            self.set_phase("interrupt_sent")
            if not self._signal(child.pid, signal.SIGKILL, partial, ledger, target, kind,
                                "SIGKILL to the coordinator's process"):
                return
            child.wait()
            partial["gone_mono_ms"] = mono_ms()
            ledger.add(target, "gone", pid=child.pid)
            if helper:
                self._orphan(trial, helper, child.pid, partial, ledger, target)
            return
        self.set_phase("interrupt_sent")
        ledger.add(target, "interrupt", kind=kind, what="SIGKILL to the process group, and cgroup.kill", pid=child.pid)
        before = [pid for pid, _ in session_pids([child.pid])]
        os.killpg(child.pid, signal.SIGKILL)
        partial["interrupt_mono_ms"] = mono_ms()
        partial["cgroup_kill"] = cgroup_kill(self.cgroup)
        partial["interrupts"] += 1
        partial["interrupt_what"] = "SIGKILL to the coordinator's process group, and cgroup.kill"
        child.wait()
        partial["gone_mono_ms"] = wait_gone(before, 10.0)
        if partial["gone_mono_ms"]:   # no line for a process that outlived the wait
            ledger.add(target, "gone", pid=child.pid)

    def _orphan(self, trial: dict[str, Any], helper: int, sid: int, partial: dict[str, Any], ledger: Ledger,
                target: str) -> None:
        """K2 with a helper that is stopped at its hook: the coordinator is dead, and
        the helper is continued (it may commit) or killed. A helper that nobody
        continues would hold its lock, and the next wake would only measure that."""
        st = proc_stat(helper)
        if st is None or st[2] != sid or not has_tag(helper, self.tag(trial["trial_id"])):
            partial["orphan"] = "gone"
            return
        variant = trial["variant"]
        ledger.add(target, "interrupt", kind="K2", pid=helper,
                   what=f"{'SIGKILL' if variant == 'kill' else 'SIGCONT'} to the stopped helper")
        try:
            os.kill(helper, signal.SIGKILL if variant == "kill" else signal.SIGCONT)
        except ProcessLookupError:
            # It ended between the look and the signal: as a helper that was gone at the look.
            partial["orphan"] = "gone"
            return
        if variant == "kill":
            wait_gone([helper], 10.0)
            partial["orphan"] = "killed"
        elif wait_gone([helper], float(self.opts["orphan_wait_s"])):
            partial["orphan"] = "continued_ended"
        else:
            try:
                os.kill(helper, signal.SIGKILL)
            except ProcessLookupError:
                pass   # it ended by itself after the wait
            wait_gone([helper], 10.0)
            partial["orphan"] = "continued_killed_after_wait"
        partial["interrupts"] += 1
        partial["interrupt_what"] += f"; {'SIGKILL' if trial['variant'] == 'kill' else 'SIGCONT'} to the stopped helper"

    def _external(self, trial: dict[str, Any], tdir: Path, partial: dict[str, Any], ledger: Ledger, target: str) -> None:
        """K4 and K5: the caller's command stops the host. Everything that the
        verdict needs is synced, file by file, before the command runs."""
        kind = trial["kind"]
        command = self.opts["external"][kind]
        ledger.add(target, "interrupt", kind=kind, what="the external command", pid=0)
        partial["interrupt_what"] = f"the external command of {kind}"
        partial["interrupts"] = 1
        partial["interrupt_mono_ms"] = mono_ms()
        self.note(tdir, partial)
        self.set_phase("interrupt_sent")
        done = subprocess.run(["sh", "-c", command], check=False, stdin=subprocess.DEVNULL,
                              env={**os.environ, "E3_TRIAL_DIR": str(tdir), "E3_DRIVER_PID": str(os.getpid())})
        partial["external_rc"] = done.returncode
        if done.returncode in EXTERNAL_REFUSED:
            # The command refused and triggered nothing: the host stays up, no wait.
            partial["void_why"] = "external_refused"
            return
        if done.returncode != EXTERNAL_STILL_UP:
            # Any other code: the driver waits for the host to go down. Code 5 says that
            # the command has waited already, so the driver does not wait a second time.
            time.sleep(float(self.opts["external_wait_s"]))
        # Still here: the host did not go down.
        partial["void_why"] = "external_did_not_stop_host"

    # --- after the interruption: also the way in for `resume` ---

    def finish_trial(self, trial: dict[str, Any], partial: dict[str, Any], wake_done: bool = False) -> dict[str, Any]:
        """The rest of a trial after the interruption, and its rows. `wake_done`: the wake's
        child had finished (a driver that died after it): its lines are taken as they are."""
        opts, tid = self.opts, trial["trial_id"]
        tdir = self.out / "trials" / tid
        agents = (read_json(tdir / "trial.json") or {}).get("agents", [])
        target = agents[-1]["agent"] if agents else ""
        boot_build, boot_now = partial.get("boot_id_build", ""), boot_id()
        # The boot has three states. `same`: both ids were read and are equal. `another`: both
        # were read and differ, which is the only proof that the host rebooted. `unknown`: one
        # of them could not be read, which proves neither.
        boot = boot_state(boot_build, boot_now)
        same = boot == "same"
        host_rebooted = boot == "another"
        new_coordinator = trial["kind"] not in ("none", "K1")
        if (trial["kind"] in EXTERNAL_KINDS and partial.get("resumed") and boot != "another"
                and not partial["void_why"]):
            # `resume` in the boot of the build, or in a boot that could not be read: no
            # reboot is proved. No trial counts as a reset or a reboot without one.
            partial["void_why"] = "external_did_not_stop_host"
        # What the interruption left (the pagers and VMs of K2) is ended before the new
        # coordinator starts. So is the child of a driver that died: that trial is void, and
        # its processes are ended here. A session number is a candidate only in the boot of
        # the build; a process that carries the trial's tag is ended in any boot.
        left, unproved = (self.end_leftovers(partial["sids"] if same else [], tid)
                          if new_coordinator or partial["void_why"] == "driver_restarted" else ([], []))
        old_sids = len(partial["sids"])
        # The target's folder, before any wake.
        target_delta = trial_data_dir(opts, tid) / "snapshots" / target / "mem.delta"
        from copack_agents.config import PathsConfig
        from copack_agents.fc_coordinator import read_gen_record, snapshot_gen_path

        disk = {"disk_gen": None, "disk_redo": Path(str(target_delta) + ".redo").exists(),
                "disk_redo_tmp": Path(str(target_delta) + ".redo.tmp").exists(),
                "slot_left": Path(opts.get("slot") or PathsConfig().diff_ring_path).exists()}
        try:
            rec = read_gen_record(snapshot_gen_path(target_delta))
            disk["disk_gen"] = int(rec["gen"]) if rec else None
        except Exception:  # noqa: BLE001 - an unreadable record is what the row then says
            pass
        ledger = Ledger(tdir / "ledger", "driver")
        if (str(partial.get("orphan", "")).startswith("continued") and target
                and ((disk["disk_gen"] or 0) >= TARGET_STATE or disk["disk_redo"])
                and not any(e.get("ev") == "commit_reached" and e.get("n") == TARGET_STATE
                            for e in read_lines(tdir / "ledger" / f"{target}.jsonl"))):
            # The continued orphan committed: the record names the new generation, or the
            # committed journal is there. Synced before the new coordinator starts.
            ledger.add(target, "commit_reached", n=TARGET_STATE, how="orphan", disk_gen=disk["disk_gen"],
                       disk_redo=disk["disk_redo"])
        wake_t0 = time.monotonic()
        if not partial["void_why"] and new_coordinator and not wake_done:
            write_synced(tdir / WAKE_STARTED_FILE, {"mono_ms": mono_ms(), "boot_id": boot_id()})
            self.set_phase("wake")
            child = self.spawn(tdir, tid, "wake")
            partial["sids"] = [*partial["sids"], child.pid]
            self.note(tdir, partial)
            self.hold_for_a_test("wake")
            try:
                # E3_TEST_WAKE_LIMIT_S: tests only, a shorter limit, so that a test reaches it.
                child.wait(timeout=float(os.environ.get("E3_TEST_WAKE_LIMIT_S", "") or
                                         300.0 + len(agents) * 15.0 + 3.0 * float(opts["wake_timeout_s"])))
            except subprocess.TimeoutExpired:
                partial["wake_time_limit"] = True
            finally:
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    child.wait()
            partial["wake_rc"] = child.returncode
            self.note(tdir, partial)
        wake_s = time.monotonic() - wake_t0
        self.set_phase("row")
        self.hold_for_a_test("row")
        # Nothing of the trial may still run. What does is ended, and the row says how many.
        after, unproved_after = self.end_leftovers(partial["sids"] if same else partial["sids"][old_sids:], tid)
        unproved = [p for p in unproved + unproved_after if alive(p[0])]
        # Every file of the trial leaves the host: what the leak rule refuses is written again, fitted.
        fitted = fit_files(tdir)
        part, agent_rows = classify_trial(tdir)
        # An effect log that could not keep a line voids the trial, whatever else it gave:
        # its file may hold a line of a request that got no answer.
        void_why = (("effect_log_broken" if (tdir / BROKEN_LOG_FILE).exists() else "") or partial["void_why"]
                    or ("wake_incomplete" if part["wake_incomplete"] else ""))
        hook, sent, gone = partial["hook_mono_ms"], partial["interrupt_mono_ms"], partial["gone_mono_ms"]
        if trial["kind"] in EXTERNAL_KINDS:
            # The stamps before the command; the boot after it is another one (above). And the
            # wake's child, when it ended with 0, wrote the boot that it ran in: one that ended
            # well and wrote none does not prove the reset. One that died still counts (`no_wake`).
            order_ok = (bool(partial["at_hook"] and 0 < hook <= sent) and boot == "another"
                        and not (partial.get("wake_rc") == 0 and not partial.get("wake_time_limit")
                                 and not part["boot_id_wake"]))
        elif same:
            order_ok = bool(partial["at_hook"] and 0 < hook <= sent <= gone)
        else:
            order_ok = None
        if (not void_why and trial["kind"] != "none"
                and (not order_ok or (trial["kind"] == "K3" and partial["cgroup_kill"] == "failed"))):
            # The interruption is not proved: the hook, the signal and the end of the process
            # are not all stamped in that order (or the cgroup's kill failed).
            void_why = "interrupt_unproved"
        after_boot = os.environ.get("E3_AFTER_BOOT", "") if partial.get("resumed") else ""
        control = is_control(trial["kind"], trial["hook"], trial["policy"])
        control_ok = control_passes(trial, part, bool(opts.get("lost_period_marks")))
        wake_rc = partial.get("wake_rc")
        row = {
            "schema": TRIAL_SCHEMA, "run_id": self.state["run_id"], "exp": self.state.get("exp", "DRY"),
            "commit": self.state.get("commit", ""),
            "patch_sha": self.state.get("patch_sha", ""), "trial_id": tid, "cell": trial["cell"],
            "cell_seq": trial["cell_seq"], "trial": trial["trial"], "kind": trial["kind"], "hook": trial["hook"],
            "step": trial["step"], "variant": trial["variant"], "policy": trial["policy"],
            "n_frozen": int(opts["frozen"]), "n_recent": int(opts["recent"]), "n_live": int(opts["live"]),
            "target": target, "void": bool(void_why), "void_why": void_why,
            "hook_line": partial["hook_line"], "hook_mono_ms": hook, "interrupt_mono_ms": sent, "gone_mono_ms": gone,
            "order_ok": order_ok,
            "interrupts": partial["interrupts"], "interrupt_what": partial["interrupt_what"],
            "orphan": partial["orphan"], "cgroup_kill": partial["cgroup_kill"],
            "leftovers_ended": len(left), "leftovers_ended_names": sorted({name for _, name in left}),
            **disk, **{k: v for k, v in part.items() if k != "wake_incomplete"},
            "control": control, "control_ok": control_ok,
            "leftover_after": len(after) + len(unproved),
            "leftover_after_names": sorted({name for _, name in after + unproved}),
            "leftover_unproved": len(unproved), "files_fitted": fitted,
            "wake_rc": wake_rc if not partial.get("wake_time_limit") else "time_limit",
            "boot_id_build": partial.get("boot_id_build", ""),
            # Only two boot ids that were read and differ say that the host rebooted.
            "rebooted": host_rebooted or boot_state(boot_build, part["boot_id_wake"]) == "another",
            "started_utc": partial.get("started_utc", ""), "build_s": partial.get("build_s"),
            "wake_s": round(wake_s, 3),
            "wall_s": round((mono_ms() - partial["t0_mono_ms"]) / 1000.0, 3) if same else None, "data_kept": "",
        }
        # In every row, true or false: the E3 analysis reads a row without it as the setting off.
        row["lost_period_marks"] = bool(opts.get("lost_period_marks"))
        # The load that the lane ran beside this run (--load); the driver does not start it.
        row["load"] = str(opts.get("load", "none"))
        if opts.get("standin_boot_file"):
            row["standin_boot"] = True   # the boot id came from a test's file, not from the kernel
        if trial["kind"] in EXTERNAL_KINDS:
            # The exit code of the external command, and the reboot flow's check after the boot.
            row.update(external_rc=partial.get("external_rc"), after_boot=after_boot_name(after_boot, self.out))
        # A void trial whose files show a defect is a finding of the run, in every row true or
        # false. `no_wake` after a driver that died is not one: its wake was ended with it.
        shown = {a["outcome"] for a in agent_rows if a["outcome"] in DEFECTS}
        if void_why == "driver_restarted":
            shown.discard("no_wake")
        row["void_defect"] = bool(void_why) and bool(shown or any(part["checks_failed"].values()))
        if void_why:
            # A void trial has no outcome: nothing of it may count. Its failed checks stay in
            # the row by name, so that a reader sees why `void_defect` is true; no cell counts them.
            row.update(outcomes={}, target_outcome="", target_detail="", defect=False, control_ok=False)
        # The data of a trial is kept when it may show a defect: the files show one (also
        # in a void trial), a process was left, or the wake's child did not end cleanly.
        suspect = part["defect"] or after or unproved or (wake_rc not in (0, None)) or partial.get("wake_time_limit")
        keep = opts["keep_data"] == "always" or (opts["keep_data"] == "defect" and suspect)
        if keep:
            row["data_kept"] = f"t/{tid}"
        else:
            for folder in (trial_data_dir(opts, tid), trial_sockets_dir(opts, tid)):
                shutil.rmtree(folder, ignore_errors=True)
        # The agent rows of an earlier driver that died before this trial's row are dropped first.
        drop_rows_of(self.out / AGENTS_FILE, tid)
        for arow in agent_rows:
            for key in ("split", "other_agent", "effect_ahead", "no_answer_steps", "false_report"):
                arow.pop(key)
            append_row(self.out / AGENTS_FILE, {"schema": AGENT_SCHEMA, "run_id": self.state["run_id"],
                                                "trial_id": tid, "void": bool(void_why), **arow})
        append_row(self.out / TRIALS_FILE, row)
        return row

    def void_row(self, trial: dict[str, Any], why: str) -> dict[str, Any]:
        """The row of a trial that a dead driver left in the middle."""
        tdir = self.out / "trials" / trial["trial_id"]
        partial = read_json(tdir / "partial.json") or {}
        partial = {**self.empty_partial(), **partial, "void_why": why}
        if not (tdir / "trial.json").exists():
            make_trial_dir(tdir)
            write_synced(tdir / "trial.json", {**trial, "agents": []})
        return self.finish_trial(trial, partial)

    # --- the plan ---

    def run_plan(self) -> int:
        state, plan = self.state, self.state["trials"]
        rows = {r["trial_id"]: r for r in read_lines(self.out / TRIALS_FILE)}
        if state.get("phase", "idle") != "idle" and state["next"] < len(plan):
            trial = plan[state["next"]]
            if trial["trial_id"] not in rows:
                tdir = self.out / "trials" / trial["trial_id"]
                partial = read_json(tdir / "partial.json")
                wake_done = any(w.get("ev") == "wake_done" for w in read_lines(tdir / "wake.jsonl"))
                if state["phase"] == "interrupt_sent" and trial["kind"] in EXTERNAL_KINDS and partial:
                    # After the reset or the reboot. The reboot flow names its check in E3_AFTER_BOOT.
                    row = self.finish_trial(trial, {**partial, "resumed": True})
                elif (state["phase"] in ("wake", "row") and partial and wake_done
                      and same_boot(partial.get("boot_id_build", ""), boot_id())):
                    # The wake had finished and its lines are on the disk: the trial's real row
                    # comes from its files, as every row does.
                    row = self.finish_trial(trial, {**self.empty_partial(), **partial}, wake_done=True)
                else:
                    row = self.void_row(trial, "driver_restarted")
                rows[trial["trial_id"]] = row
                code = self._after_row(row)
                if code:
                    return code
        while state["next"] < len(plan):
            trial = plan[state["next"]]
            if trial["trial_id"] in rows:   # the rows are the truth for what is done
                # A row that an earlier driver wrote before it saved the state: its stop rule
                # is applied here, as if the row were new.
                code = self._after_row(rows[trial["trial_id"]], quiet=True)
                if code:
                    return code
                continue
            row = self.run_trial(trial)
            rows[trial["trial_id"]] = row
            code = self._after_row(row)
            if code:
                return code
        # One count before the plan is done: every trial of the plan has its row.
        missing = [t["trial_id"] for t in plan if t["trial_id"] not in rows]
        if missing:
            state.update(stop=f"{len(missing)} trial(s) of the plan have no row: {', '.join(missing[:5])}",
                         stop_code=EXIT_ROWS)
            save_state(self.out, state)
            return EXIT_ROWS
        state.update(done=True, phase="idle")
        save_state(self.out, state)
        return plan_exit(write_tables(self.out, plan, bool(self.opts.get("lost_period_marks"))))

    @staticmethod
    def empty_partial() -> dict[str, Any]:
        return {"sids": [], "hook_line": "", "hook_mono_ms": 0, "interrupt_mono_ms": 0, "gone_mono_ms": 0,
                "at_hook": False, "interrupts": 0, "interrupt_what": "", "orphan": "", "cgroup_kill": "",
                "t0_mono_ms": mono_ms(), "void_why": ""}

    def _after_row(self, row: dict[str, Any], quiet: bool = False) -> int:
        state = self.state
        state["next"] += 1
        state.update(phase="idle", phase_boot_id=boot_id())
        code = 0
        if row["void_why"] == "external_did_not_stop_host":
            code = EXIT_HOST_UP
            state["stop"] = f"the external command of {row['kind']} did not stop the host ({row['trial_id']})"
        elif int(row.get("leftover_unproved", 0)):
            code = EXIT_UNPROVED
            state["stop"] = f"processes of {row['trial_id']} that cannot be proved the trial's were left"
        elif (row["defect"] or row.get("void_defect")) and self.opts["stop_on_defect"]:
            code = EXIT_DEFECT
            state["stop"] = f"a defect in {'the files of the void trial ' if row['void'] else ''}{row['trial_id']}"
        if code:
            state["stop_code"] = code
        save_state(self.out, state)
        if quiet:
            return code
        write_tables(self.out, state["trials"], bool(self.opts.get("lost_period_marks")))
        # A failed build names its reason: the last line that its child wrote, whole and cleaned as
        # BUILD_ERROR_FILE keeps it (the exception that ended the child, with Firecracker's cause).
        failed = (read_json(self.out / "trials" / row["trial_id"] / BUILD_ERROR_FILE) or {}).get("lines") or [""] \
            if row["void_why"] == "build_failed" else [""]
        print(f"[{row['trial_id']}] {row['cell']}"
              + (f" before {row['step']!r}" if row["step"] else "")
              + (f": VOID ({row['void_why']}{': ' + failed[-1] if failed[-1] else ''})" if row["void"] else
                 f": target {PRINTED.get(row['target_outcome'], row['target_outcome'])}"
                 f"{'; DEFECT' if row['defect'] else ''}; left after the trial: {row['leftover_after']}")
              + ("; ITS FILES SHOW A DEFECT" if row.get("void_defect") else ""), flush=True)
        return code


# --- The commands --------------------------------------------------------------------------


def _same_fs(a: Path, b: Path) -> bool:
    return os.stat(a).st_dev == os.stat(b).st_dev


def run(args: argparse.Namespace) -> int:
    # abspath, not Path.absolute(): it takes out a "..", which the coordinator's paths refuse.
    out, data = Path(os.path.abspath(args.out)), Path(os.path.abspath(args.data))
    try:
        external: dict[str, str] = {}
        for item in args.external or []:
            kind, _, command = item.partition("=")
            if kind not in EXTERNAL_KINDS or not command.strip():
                raise PlanError(f"--external {item!r}: write K4=COMMAND or K5=COMMAND")
            external[kind] = command
        cells = parse_plan(args.plan, set(external))
        p2 = step_list(args.p2_steps, DEFAULT_P2_STEPS, STEPS_BEFORE_COMMIT, "--p2-steps")
        p3 = step_list(args.p3_steps, DEFAULT_P3_STEPS, STEPS_AFTER_COMMIT, "--p3-steps")
        if args.frozen < 0 or args.live < 0 or not 0 <= args.recent <= args.frozen:
            raise PlanError("--frozen and --live are 0 or more, and --recent is between 0 and --frozen")
        if args.frozen + args.live + 1 > 999:
            raise PlanError("a trial has at most 999 agents")
        out.mkdir(parents=True, exist_ok=True)
        data.mkdir(parents=True, exist_ok=True)
        if out == data or data in out.parents:
            raise PlanError("--out is inside --data: the outside record must not be under the snapshot folders")
        if _same_fs(out, data) and not args.same_fs_ok:
            raise PlanError("--out and --data are on one file system: give --out a folder of another drive "
                            "(or --same-fs-ok for a test)")
        if not take_lock(out):
            print("e3_crash: another driver holds this --out", file=sys.stderr)
            return EXIT_LOCKED
        if (out / STATE_FILE).exists() or (out / (STATE_FILE + ".prev")).exists():
            raise PlanError(f"{STATE_FILE} exists in --out: go on with `resume`, or give a new folder")
    except PlanError as exc:
        print(f"e3_crash: {exc}", file=sys.stderr)
        return 2
    from copack_agents import leak_check, provenance

    try:
        # COPACK_EXPERIMENT_ID: DRY (the default), OLD, or a planned id such as E62. A
        # planned id needs COPACK_LEAK_PATTERNS_FILE (an empty file is valid).
        exp = provenance.experiment_id()
        leak_check.require_patterns_file(exp)
        source = provenance.source_state()
    except (provenance.ProvenanceError, leak_check.LeakRuleError) as exc:
        print(f"e3_crash: {exc}", file=sys.stderr)
        return 2
    options = {
        "data": str(data), "frozen": args.frozen, "recent": args.recent, "live": args.live, "touch_mb": args.touch_mb,
        "heap_mb": args.heap_mb, "tier_mb": args.tier_mb, "wake_timeout_s": args.wake_timeout_s,
        "hook_timeout_s": args.hook_timeout_s, "build_timeout_s": args.build_timeout_s,
        "orphan_wait_s": args.orphan_wait_s, "external_wait_s": args.external_wait_s, "p2_steps": p2, "p3_steps": p3,
        "effects_mode": args.effects_mode, "effects_key": bool(args.effects_key), "external": external,
        "keep_data": args.keep_data, "stop_on_defect": bool(args.stop_on_defect),
        "slot": os.path.abspath(args.slot) if args.slot else "",
        "gate": os.path.abspath(args.gate) if args.gate else "",
        "sockets_dir": os.path.abspath(args.sockets_dir) if args.sockets_dir else "",
        "bin_dir": os.path.abspath(args.bin_dir) if args.bin_dir else str(REPO / "bin"),
        "firecracker": args.firecracker or "", "kernel": args.kernel or "", "rootfs": args.rootfs or "",
        "memory_max_mb": args.memory_max_mb, "cgroup_name": args.cgroup_name,
        "standin_vm": args.standin_vm or "", "standin_helper": args.standin_helper or "",
    }
    # Two options that exist only when given, so that a state file of a run without them is as it was.
    if not re.fullmatch(r"[a-z0-9_]{1,16}", args.load):
        print("e3_crash: --load: 1 to 16 of a-z, 0-9 and _ (for example none or c2)", file=sys.stderr)
        return 2
    options["load"] = args.load
    if args.lost_period_marks:
        options["lost_period_marks"] = True
    if args.standin_coordinator:
        options["standin_coordinator"] = str(Path(args.standin_coordinator).absolute())
    if args.lost_period_marks and not takes_lost_period_marks(coordinator_class(options)):
        print("e3_crash: --lost-period-marks: this tree's coordinator has no setting lost_period_marks",
              file=sys.stderr)
        return 2
    state = {
        "schema": STATE_SCHEMA, "run_id": provenance.new_run_id("e3crash"), "exp": exp, "commit": source.commit,
        "patch_sha": source.patch_sha, "plan": args.plan, "options": options, "trials": expand_plan(cells, p2, p3),
        "next": 0, "phase": "idle", "phase_boot_id": "", "done": False, "stop": "",
    }
    if args.standin_boot_file:
        options["standin_boot_file"] = os.path.abspath(args.standin_boot_file)
    use_options(options)
    state["phase_boot_id"] = boot_id()
    if not state["phase_boot_id"]:
        # Without it no trial can tell a reboot from a host that stayed up, and no session
        # number can be used. Before any trial, and before the state file.
        print(f"e3_crash: the host's boot id cannot be read ({BOOT_ID_FILE[0]})", file=sys.stderr)
        return EXIT_REFUSED
    problem = golden_slot_problem(options)
    if problem:   # every trial's build would fail at the golden's load: before any trial
        print(f"e3_crash: {problem}", file=sys.stderr)
        return EXIT_REFUSED
    # The options with their paths stay on the host; the state file holds a mark in their place.
    (out / HOST_ONLY).mkdir(exist_ok=True)
    sync_dir(out)
    write_synced(out / HOST_ONLY / OPTIONS_FILE, {k: v for k, v in options.items() if k in PATH_OPTIONS})
    save_state(out, state)
    return Driver(out, state).run_plan()


_LOCK: list[int] = []   # the open lock file of this process, held until it ends


def take_lock(out: Path) -> bool:
    """One driver at a time for one OUT: an exclusive lock on OUT/host-only/e3-crash.lock,
    held until the process ends. False when another process holds it."""
    import fcntl

    (out / HOST_ONLY).mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out / HOST_ONLY / LOCK_FILE), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return False
    _LOCK.append(fd)
    return True


def resume(out_dir: str | Path) -> int:
    """Go on with the plan of `out_dir` at its next step. The entry point for a
    boot unit after a reset or a reboot of the host, and for a driver that died."""
    out = Path(os.path.abspath(out_dir))
    if out.is_dir() and not take_lock(out):
        print("e3_crash: another driver holds this --out", file=sys.stderr)
        return EXIT_LOCKED
    state = load_state(out)
    if state is None:
        print(f"e3_crash: {STATE_FILE} and its copy are both missing or unreadable", file=sys.stderr)
        return EXIT_NO_STATE
    use_options(state["options"])
    for tmp in out.glob(STATE_FILE + ".tmp"):
        tmp.unlink(missing_ok=True)   # a write that was cut: it was never the state
    if state.get("done"):
        return plan_exit(read_lines(out / CELLS_FILE))
    if state.get("stop"):
        print(f"e3_crash: the plan stopped: {state['stop']}", file=sys.stderr)
        return int(state.get("stop_code", EXIT_DEFECT))
    # The rows take the run's experiment id from the state file. The environment
    # of a boot unit must not name another one, and a planned id needs its
    # pattern file here as at the start: the rows' free text is checked with it.
    from copack_agents import leak_check, provenance

    exp = state.get("exp", "DRY")
    try:
        if os.environ.get("COPACK_EXPERIMENT_ID") and provenance.experiment_id() != exp:
            raise provenance.ProvenanceError(f"COPACK_EXPERIMENT_ID is not the id of this run, which is {exp}")
        leak_check.require_patterns_file(exp)
    except (provenance.ProvenanceError, leak_check.LeakRuleError) as exc:
        print(f"e3_crash: {exc}", file=sys.stderr)
        return 2
    return Driver(out, state).run_plan()


def table(out_dir: str | Path) -> int:
    out = Path(out_dir).absolute()
    state = load_state(out)
    if state is None:
        print(f"e3_crash: {STATE_FILE} and its copy are both missing or unreadable", file=sys.stderr)
        return 4
    sys.stdout.write(table_text(write_tables(out, state["trials"], bool(state["options"].get("lost_period_marks")))))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="e3_crash", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="start a plan")
    r.add_argument("--out", required=True, help="the outside record; not under --data")
    r.add_argument("--data", required=True, help="the folder on the drive under test")
    r.add_argument("--plan", required=True, help="cells: <kind>.<hook>[.<variant>][.<policy>]*<trials>,...")
    r.add_argument("--frozen", type=int, default=64)
    r.add_argument("--recent", type=int, default=0)
    r.add_argument("--live", type=int, default=8)
    r.add_argument("--touch-mb", type=float, default=4.0)
    r.add_argument("--heap-mb", type=int, default=512)
    r.add_argument("--tier-mb", type=int, default=672)
    r.add_argument("--wake-timeout-s", type=float, default=90.0)
    r.add_argument("--hook-timeout-s", type=float, default=120.0)
    r.add_argument("--build-timeout-s", type=float, default=1800.0)
    r.add_argument("--orphan-wait-s", type=float, default=120.0)
    r.add_argument("--external-wait-s", type=float, default=120.0)
    r.add_argument("--p2-steps")
    r.add_argument("--p3-steps")
    r.add_argument("--effects-mode", choices=("every", "once"), default="every")
    r.add_argument("--effects-key", action="store_true")
    r.add_argument("--external", action="append", metavar="KIND=COMMAND")
    r.add_argument("--keep-data", choices=("never", "defect", "always"), default="defect")
    r.add_argument("--stop-on-defect", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--same-fs-ok", action="store_true")
    for name in ("--slot", "--gate", "--sockets-dir", "--bin-dir", "--firecracker", "--kernel", "--rootfs"):
        r.add_argument(name)
    r.add_argument("--memory-max-mb", type=int, default=5120)
    r.add_argument("--cgroup-name", default="bench_e3_crash")
    r.add_argument("--standin-vm", help="tests only: a program in place of Firecracker")
    r.add_argument("--standin-boot-file", help="tests only: a file read in place of the kernel's boot id; "
                                               "every trial row of the run then has standin_boot true")
    r.add_argument("--standin-helper", help="tests only: a program in place of bin/merge_diff")
    r.add_argument("--load", default="none",
                   help="a label of the load that runs beside the plan (for example c2); every trial row holds it")
    r.add_argument("--lost-period-marks", action="store_true",
                   help="set the coordinator's lost_period_marks on every coordinator of the run")
    r.add_argument("--standin-coordinator", help="tests only: a file whose class Coordinator replaces FCCoordinator")
    for name, text in (("resume", "go on with a plan: the entry point after a reboot"),
                       ("table", "write the outcome tables again from the rows")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--out", required=True)
    c = sub.add_parser("child", help="internal: the process that holds a coordinator")
    c.add_argument("--out", required=True)
    c.add_argument("--trial", required=True)
    c.add_argument("--phase", choices=("build", "wake"), required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in ("run", "resume"):
        # A driver that is asked to end takes its child with it: the handlers of a trial run.
        signal.signal(signal.SIGTERM, lambda _sig, _frame: sys.exit(143))
    if args.command == "run":
        return run(args)
    if args.command == "resume":
        return resume(args.out)
    if args.command == "table":
        return table(args.out)
    return child_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
