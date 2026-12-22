#!/usr/bin/env python3
"""E3: the reboot flow for a host reset (K4) and a clean reboot (K5).

    reboot_flow.py reset --kind K4|K5 [--trial-dir DIR] [--real] [--wait-s N]
    reboot_flow.py boot --boot-epoch-ms N     (called by boot.sh, after the shutdown timer)
    reboot_flow.py probe [--real] [--wait-s N]
    reboot_flow.py verify

`reset` is the command that the crash driver (benchmarks/e3_crash.py) runs at the hook,
as `--external K4="python3 scripts/e3/reboot/reboot_flow.py reset --kind K4 --real"`.
The driver gives the trial's folder in E3_TRIAL_DIR. `boot` ends in the driver's entry
point, `python3 -m benchmarks.e3_crash resume --out OUT`.

What holds in every path:
  a. Nothing here makes, wipes or repairs a file system. The experiment's drive is
     mounted by its UUID and read; a mount that fails is kept as a finding.
  b. A reset is triggered only after the records are synced on the root volume: the
     hook's line, the ledgers with the "commit reached" line, and the resume state, each
     file and its directory. There is no sync of all file systems: that would also sync
     the drive under test.
  c. The trigger is a stand-in (a line in a plain file) unless --real is given, and
     --real is refused unless the marker file names this machine.
  d. boot.sh sets the shutdown timer before it starts this file.

Every system path is taken under E3_ROOT (default /), so a test gives a folder with
stand-ins for the commands and for /proc. The commands that change the host (mount,
systemctl, the SysRq file) are called by their full path under that root, never through
PATH. bash, python3 and the two commands of the settings are found through PATH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

# The stop rule: a host that is not back 25 minutes after a reboot. It only stops the plan (the
# back line's `late` says so); it decides no outcome and no field of a driver row. E3's first
# smoke measured 845.7 s for a reset and 850.5 s for a clean reboot: 900 s left about 50 s.
LATE_S = 1500
WAIT_S = 120            # as long as the crash driver waits for the host to go down
REPORT_LIMIT_S = 120    # the time limit of the kit's report command
MAX_AHEAD_S = 43200     # an end time more than 12 hours ahead is a slip (boot.sh has the same)
KINDS = ("K4", "K5")
STATE_NAME = "e3-crash-state.json"      # the crash driver's state file, in its --out folder
EXIT_REFUSED = 3        # the reset step did not trigger: bad input, or the trial was armed before
EXIT_NOT_THIS_HOST = 4  # --real without a marker that names this machine
EXIT_STILL_UP = 5       # the real trigger was sent and the host is still up
EXIT_STOPPED = 20       # the boot flow stopped the plan

# One grammar for the marker and the settings, the same as `pairs` in boot.sh: plain ASCII,
# a line is empty, or starts with '#', or is KEY=VALUE with the key at column 0 and no
# blank before '='. Blanks at a line's end are dropped. A key that is there twice, any
# other line, and any byte outside printable ASCII and tab refuse the whole file. The
# bytes of a line are tested before the comment test, so a comment hides no byte.
LINE = re.compile(r"[ -~\t]*")
PAIR = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([ -~\t]*)")
NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
MACHINE_ID = re.compile(rb"[0-9A-Za-z-]{1,64}")
END_FORM = re.compile(r"[1-9][0-9]{9}")             # seconds since 1970, exactly 10 digits
MS_FORM = re.compile(r"[1-9][0-9]{12}")             # ms since 1970, exactly 13 digits
UUID_FORM = re.compile(r"[0-9A-Fa-f]{1,36}(-[0-9A-Fa-f]{1,36}){0,4}")
FOLDER_FORM = re.compile(r"/[!-~]{0,1023}")         # absolute, printable ASCII, no blank
# The repository's folder goes into the units' ExecStart lines, where systemd reads '%' as
# a specifier and '$' as a variable: letters, digits, '.', '_', '/' and '-' only.
REPO_FORM = re.compile(r"/[A-Za-z0-9._/-]{0,1023}")
DISK_FS = ("ext2", "ext3", "ext4", "xfs", "btrfs")  # where a record lives through a reboot


class Refused(Exception):
    """The step must not go on. Nothing was triggered."""

    def __init__(self, message: str, code: int = EXIT_REFUSED) -> None:
        super().__init__(message)
        self.code = code


# ---- paths and settings ---------------------------------------------------------

def root_dir() -> Path:
    return Path(os.environ.get("E3_ROOT") or "/")


def rooted(path: str) -> Path:
    return root_dir() / path.lstrip("/")


def read_pairs(path: Path) -> dict[str, str]:
    """KEY=VALUE lines by the one grammar. The file is read as data and never run."""
    data = path.read_bytes()
    if b"\0" in data:
        raise Refused(f"{path} holds a NUL byte")
    pairs: dict[str, str] = {}
    for number, raw in enumerate(data.split(b"\n"), 1):
        line = raw.decode("latin-1").rstrip(" \t\r")
        if not LINE.fullmatch(line):
            raise Refused(f"{path}: line {number} holds a byte outside printable ASCII and tab")
        if not line or line.startswith("#"):
            continue
        match = PAIR.fullmatch(line)
        if not match:
            raise Refused(f"{path}: line {number} is not KEY=VALUE with the key at column 0")
        if match[1] in pairs:
            raise Refused(f"{path}: the key {match[1]} is there twice")
        pairs[match[1]] = match[2]
    return pairs


def uuid_reads_as_a_number(uuid: str) -> bool:
    """True for a UUID whose last group is digits only, or that has three groups in a row of
    digits only (the three middle groups of the usual form are such). In a log, a group of
    12 digits and three groups of 4 digits read as an account number, and the leak rule
    refuses the line."""
    groups = uuid.split("-")
    return groups[-1].isdigit() or any(
        all(g.isdigit() for g in groups[i:i + 3]) for i in range(len(groups) - 2))


def machine_id() -> str:
    """The one line of /etc/machine-id, or '' when the file is anything else (as boot.sh)."""
    data = rooted("/etc/machine-id").read_bytes()
    lines = [line.rstrip(b" \t\r") for line in data.split(b"\n")]
    if b"\0" in data or any(lines[1:]) or not MACHINE_ID.fullmatch(lines[0]):
        return ""
    return lines[0].decode("ascii")


class Settings:
    """The file /etc/copack-e3/reboot.env, written once at the machine's setup."""

    def __init__(self) -> None:
        path = rooted("/etc/copack-e3/reboot.env")
        try:
            pairs = read_pairs(path)
        except OSError as exc:
            raise Refused(f"cannot read {path}: {exc}") from exc
        # What is wrong with a value. `verify` prints the list, `boot` stops the plan with
        # it, and every other command refuses.
        self.problems: list[str] = []
        self.end_epoch = pairs.get("E3_END_EPOCH", "")
        self.drive_uuid = pairs.get("E3_DRIVE_UUID", "")
        if not UUID_FORM.fullmatch(self.drive_uuid):
            self.problems.append("E3_DRIVE_UUID is not set, or holds more than a UUID's characters")
        elif uuid_reads_as_a_number(self.drive_uuid):
            self.problems.append("E3_DRIVE_UUID has a last group of digits only, or three groups in a "
                                 "row of digits only: the kit gives the drive another UUID at setup")
        self.mount_dir = self._folder(pairs, "E3_MOUNT_DIR", "/mnt/nvme")
        # The repository that the two units start boot.sh from (README, "The units").
        self.repo_dir = self._folder(pairs, "E3_REPO_DIR", "", REPO_FORM,
                                     "an absolute path of letters, digits, '.', '_', '/' and '-'")
        # This flow's own records, on the root volume.
        self.state_dir = self._folder(pairs, "E3_STATE_DIR", str(rooted("/var/lib/copack-e3")))
        # The crash driver's --out (root volume) and --data (on the drive).
        self.out_dir = self._folder(pairs, "E3_OUT_DIR", "") if pairs.get("E3_OUT_DIR") else None
        self.data_dir = self._folder(pairs, "E3_DATA_DIR", str(self.mount_dir))
        # The unit starts with a clean environment, so the run's two variables come back from
        # here after every boot (copack_agents/provenance.py reads them).
        self.experiment_id = pairs.get("COPACK_EXPERIMENT_ID", "")
        self.leak_patterns_file = pairs.get("COPACK_LEAK_PATTERNS_FILE", "")
        # Split once, here: an open quote is found before any boot, not in the middle of one.
        self.host_setup_argv = self._command(pairs, "E3_HOST_SETUP_CMD")
        self.report_argv = self._command(pairs, "E3_REPORT_CMD")

    def _folder(self, pairs: dict[str, str], key: str, default: str, form: re.Pattern = FOLDER_FORM,
                words: str = "an absolute path with no blank") -> Path:
        """An absolute path of printable ASCII with no blank, so it cannot be an option."""
        value = pairs.get(key) or default
        if not form.fullmatch(value) or ".." in value.split("/"):
            self.problems.append(f"{key} is not set, or is not {words}")
            return Path(default or "/nonexistent-e3")
        return Path(value)

    def _command(self, pairs: dict[str, str], key: str) -> list[str]:
        try:
            return shlex.split(pairs.get(key, ""))
        except ValueError as exc:
            self.problems.append(f"{key} cannot be split into words ({exc})")
            return []

    def require(self) -> None:
        if self.problems:
            raise Refused("the settings: " + "; ".join(self.problems))

    @property
    def log(self) -> Path:
        return self.state_dir / "reboot.log"

    @property
    def resets(self) -> Path:
        return self.state_dir / "resets.jsonl"

    @property
    def stopped(self) -> Path:
        return self.state_dir / "STOPPED"

    @property
    def probe(self) -> Path:
        return self.state_dir / "probe.json"


def host_is_marked() -> bool:
    """True when the marker, which only the experiment's machine gets, names this machine."""
    try:
        have = machine_id()
        want = read_pairs(rooted("/etc/copack-e3/host.marker")).get("machine_id", "")
    except (OSError, Refused):
        return False
    return bool(have) and want == have


def host_boot_id() -> str:
    """Which boot this is, made as the crash driver makes its phase_boot_id: the first 16
    hex digits of the SHA-256 of the kernel's boot id. The raw id is never written (its
    last group can be 12 decimal digits, which the leak rule refuses)."""
    try:
        raw = rooted("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    except OSError:
        return ""
    return hashlib.sha256(raw).hexdigest()[:16]


# ---- synced writes ----------------------------------------------------------------

def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_file_and_dir(path: Path) -> None:
    """fsync of one file and of its directory. Never a sync of all file systems."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    sync_dir(path.parent)


def append_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as out:
        out.write(text.rstrip("\n") + "\n")
        out.flush()
        os.fsync(out.fileno())
    sync_file_and_dir(path)


def write_json(path: Path, obj: object) -> None:
    """A whole file or none: a temporary file, synced, then one rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        json.dump(obj, out, sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)
    sync_file_and_dir(path)


# Stamps on disk are in milliseconds, never in ns: a CLOCK_MONOTONIC stamp in ns has exactly
# 12 digits while a host is up 100 to 1,000 s (right after a reboot), and the leak rule
# (copack_agents/leak_check.py) refuses a number of 12 digits and a decimal of 7 places.

def mono_ms() -> float:
    """CLOCK_MONOTONIC in ms, 6 places at most."""
    return round(time.monotonic_ns() / 1_000_000, 6)


def utc_text(epoch_ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(epoch_ms // 1000)) + f".{epoch_ms % 1000:03d}Z"


def stamps() -> dict:
    """The stamps of one line: wall clock as ms and as UTC text, and the monotonic clock."""
    epoch_ms = time.time_ns() // 1_000_000
    return {"epoch_ms": epoch_ms, "utc": utc_text(epoch_ms), "line_mono_ms": mono_ms()}


def note(cfg: Settings, text: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    append_line(cfg.log, f"{stamp} {text}")
    print(text, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    """The whole lines of a file of JSON lines. A line that a reset cut is left out."""
    rows: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def keep_clock(cfg: Settings, epoch_ms: int) -> None:
    """last-epoch-ms holds the latest wall clock that this machine has seen, in ms. boot.sh
    takes the later of it and the clock, so a clock that a reboot sets back cannot move the
    shutdown timer out. It never goes back."""
    last = read_text(cfg.state_dir / "last-epoch-ms")
    if MS_FORM.fullmatch(last) and int(last) > epoch_ms:
        epoch_ms = int(last)
    write_json(cfg.state_dir / "last-epoch-ms", epoch_ms)


def report(cfg: Settings, event: str, path: Path) -> None:
    """The kit's own command (an upload), if one is set. Its failure stops nothing."""
    if not cfg.report_argv:
        return
    try:
        rc = subprocess.call(cfg.report_argv + [event, str(path)], timeout=REPORT_LIMIT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        rc = f"error {type(exc).__name__}"
    append_line(cfg.log, f"report {event} rc={rc}")


def stop_plan(cfg: Settings, reason: str, path: Path | None = None) -> int:
    """Stop the plan for this boot and for every later one. The shutdown timer stays."""
    append_line(cfg.stopped, reason)
    note(cfg, f"PLAN STOPPED: {reason}")
    report(cfg, "stop", path or cfg.stopped)
    return EXIT_STOPPED


# ---- the crash driver's state file ---------------------------------------------------

def read_state(out_dir: Path) -> tuple[dict | None, str, list[str]]:
    """The state file, or its .prev when the file is cut: (state, the name read, errors)."""
    errors: list[str] = []
    for name in (STATE_NAME, STATE_NAME + ".prev"):
        try:
            state = json.loads((out_dir / name).read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("not a JSON object")
            return state, name, errors
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return None, "", errors


def trial_under_way(state: dict) -> dict | None:
    """The trial that the state file names as under way, with its phase, or None."""
    trials, nxt, phase = state.get("trials"), state.get("next"), state.get("phase")
    if state.get("done") or phase in (None, "", "idle"):
        return None
    if not (isinstance(trials, list) and type(nxt) is int and 0 <= nxt < len(trials)
            and isinstance(trials[nxt], dict)):
        return None
    return dict(trials[nxt], phase=phase, phase_boot_id=state.get("phase_boot_id"))


# ---- the reset step ------------------------------------------------------------------

def on_drive(path: Path, mount_dir: Path) -> bool:
    """True when the path is on the experiment's drive."""
    real, drive = path.resolve(), mount_dir.resolve()
    if real == drive or drive in real.parents:
        return True
    try:
        return os.path.ismount(drive) and os.stat(real).st_dev == os.stat(drive).st_dev
    except OSError:
        return False


def trial_records(kind: str, trial_dir: Path, cfg: Settings) -> tuple[str, list[Path], list[Path]]:
    """The driver's run id, the records of its trial that must be on the root volume
    before a reset, and the folders whose entries must be there too."""
    out_dir = trial_dir.parent.parent
    hooks = sorted(trial_dir.glob("hook-*.json"))
    if not hooks:
        raise Refused(f"no hook line in {trial_dir}: such a trial is void, so no reset is sent")
    # Every ledger of the trial: the target's holds the "commit reached" line.
    ledgers = sorted((trial_dir / "ledger").glob("*.jsonl"))
    if not ledgers:
        raise Refused(f"no ledger in {trial_dir}")
    # The driver's resume voids a trial that has no partial.json.
    partial = trial_dir / "partial.json"
    if not partial.is_file():
        raise Refused(f"no partial.json in {trial_dir}: the boot after the reset would void the trial")
    try:
        content = json.loads(partial.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        content = None
    if not (isinstance(content, dict) and content):
        raise Refused(f"partial.json in {trial_dir} is not a JSON object with content: the boot "
                      f"after the reset would void the trial")
    state_path = out_dir / STATE_NAME
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        trial = trial_under_way(state)
    except (OSError, ValueError, AttributeError) as exc:
        raise Refused(f"the resume state {state_path} cannot be read: {exc}") from exc
    # Without this state the boot after the reset would void the trial.
    want = {"trial_id": trial_dir.name, "kind": kind, "phase": "interrupt_sent"}
    have = {key: (trial or {}).get(key) for key in want}
    if have != want:
        raise Refused(f"the resume state names {have}, not {want}")
    run_id = state.get("run_id")
    if not (isinstance(run_id, str) and NAME.fullmatch(run_id)):
        raise Refused(f"the resume state {state_path} has no run_id that is a plain name")
    # The boot after the reset stops the plan when the two ids differ: refuse here.
    if state.get("exp", "DRY") != cfg.experiment_id:
        raise Refused(f"the run's id in the state file ({state.get('exp', 'DRY')!r}) is not "
                      f"COPACK_EXPERIMENT_ID of the settings ({cfg.experiment_id!r})")
    records = hooks + ledgers + [partial, state_path]
    if (out_dir / (STATE_NAME + ".prev")).is_file():
        records.append(out_dir / (STATE_NAME + ".prev"))
    # OUT/trials holds the entry of the trial's own folder. Nobody else syncs it.
    return run_id, records, [trial_dir.parent]


def trigger_path(kind: str) -> Path:
    """Where the real trigger goes. Under a stand-in root it must stay inside that root: a
    link from there to the real /proc or the real systemctl would restart this host."""
    path = rooted("/proc/sysrq-trigger" if kind == "K4" else "/usr/bin/systemctl")
    root = root_dir().resolve()
    if root != Path("/") and root not in path.resolve().parents:
        raise Refused(f"--real refused: with E3_ROOT set, {path} resolves outside it")
    return path


def trigger(kind: str, trial: str, real: bool, cfg: Settings) -> None:
    if not real:
        append_line(cfg.state_dir / "trigger.standin", f"{kind} {trial} {stamps()['utc']}")
        return
    path = trigger_path(kind)
    if kind == "K4":
        # An immediate reset: no sync, no unmount.
        with open(path, "w", encoding="ascii") as out:
            out.write("b")
    else:
        subprocess.call([str(path), "reboot"])


def resets_fault(path: Path) -> str:
    """Why resets.jsonl cannot hold the one-reset rule, or ''. A line that is not whole JSON
    may be an armed line that was cut, so it refuses every reset. No file is no line."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    except OSError as exc:
        return f"{path.name} cannot be read ({type(exc).__name__})"
    for number, raw in enumerate(data.split(b"\n"), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
        except ValueError:
            row = None
        if not isinstance(row, dict):
            return f"line {number} of {path.name} is not whole JSON"
    return ""


def armed_mark(cfg: Settings, run_id: str, trial: str, real: bool) -> Path:
    """The mark of one reset: an empty file, made before the trigger. It holds the
    one-reset rule also when resets.jsonl is gone, because no line has to be read."""
    return cfg.state_dir / "armed" / f"{run_id}.{trial}.{'real' if real else 'standin'}"


def was_sent(rows: list[dict], run_id: str, trial: str, real: bool) -> bool:
    """True when this trial of this run was armed before in the same way (real or
    stand-in) and that line was not taken back by a not_sent line."""
    sent = False
    for row in rows:
        if (row.get("run_id"), row.get("trial"), row.get("real")) != (run_id, trial, real):
            continue
        if row.get("event") == "armed":
            sent = True
        elif row.get("event") == "not_sent":
            sent = False
    return sent


def reset(kind: str, run_id: str, trial: str, records: list[Path], real: bool,
          wait_s: float | None, cfg: Settings, extra: dict | None = None,
          folders: tuple[Path, ...] | list[Path] = ()) -> int:
    """Sync the records on the root volume, then trigger. Returns only if the host is up."""
    if kind not in KINDS:
        raise Refused(f"unknown kind {kind!r}: one of {', '.join(KINDS)}")
    if not NAME.fullmatch(trial) or not NAME.fullmatch(run_id):
        raise Refused(f"the trial's id {trial!r} or the run's id {run_id!r} is not a plain name")
    if real and not host_is_marked():
        raise Refused("--real refused: no marker file names this machine as the experiment's",
                      EXIT_NOT_THIS_HOST)
    if real:
        trigger_path(kind)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    if on_drive(cfg.state_dir, cfg.mount_dir):
        raise Refused(f"{cfg.state_dir} is on the experiment's drive")
    for path in records:
        if not path.is_file():
            raise Refused(f"record {path} is not a file")
        if on_drive(path, cfg.mount_dir):
            raise Refused(f"record {path} is on the experiment's drive, not on the root volume")
    fault = resets_fault(cfg.resets)
    if fault:
        raise Refused(f"{fault}: it may be an armed line that was cut, so no reset is sent")
    mark = armed_mark(cfg, run_id, trial, real)
    if was_sent(read_jsonl(cfg.resets), run_id, trial, real) or os.path.lexists(mark):
        # A state file that did not move on would reset the host at every boot.
        raise Refused(f"trial {trial} of run {run_id} was armed before: one reset for one trial")

    key = {"run_id": run_id, "trial": trial, "kind": kind, "real": real}
    made = False
    try:
        for path in records:
            sync_file_and_dir(path)
        for folder in folders:
            sync_dir(folder)
        # The mark: made with O_EXCL, so of two reset steps at one moment only one goes on.
        mark.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(mark, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            raise Refused(f"trial {trial} of run {run_id} was armed before: one reset for "
                          f"one trial") from None
        made = True
        sync_file_and_dir(mark)
        sync_dir(cfg.state_dir)     # the entry of the folder armed/ itself
        armed = {"event": "armed", **key, **stamps(), "records": [str(p) for p in records]}
        armed.update(extra or {})
        # A clock that the reboot sets back must not move the shutdown timer out (boot.sh).
        keep_clock(cfg, armed["epoch_ms"])
        # The last line before the reset. The time of a reboot is counted from it.
        append_line(cfg.resets, json.dumps(armed, sort_keys=True))
    except OSError as exc:
        # Close the armed line, if it is there and the file can still be written. Only then
        # is the mark of this call taken back, so that the trial can be tried again.
        try:
            append_line(cfg.resets, json.dumps({"event": "not_sent", **key, **stamps(),
                                                "error": type(exc).__name__}, sort_keys=True))
            if made:
                mark.unlink()
                sync_dir(mark.parent)
        except OSError:
            pass
        raise Refused(f"a record could not be synced ({exc}): no trigger") from exc

    error = ""
    try:
        trigger(kind, trial, real, cfg)
    except OSError as exc:
        error = type(exc).__name__
    if not real and not error:
        print(f"stand-in trigger for {kind} {trial}: no reset", flush=True)
        return 0
    if not error:
        # A reset ends this process here. A clean reboot ends it in this wait.
        time.sleep(WAIT_S if wait_s is None else wait_s)
    append_line(cfg.resets, json.dumps({"event": "still_up", **key,
                                        **stamps(), "error": error}, sort_keys=True))
    return EXIT_STILL_UP


# ---- after a boot ----------------------------------------------------------------------

def run_logged(argv: list[str], out: Path, env: dict | None = None) -> int:
    """Run a command with its output in a file on the root volume."""
    try:
        with open(out, "w", encoding="utf-8") as sink:
            rc = subprocess.call(argv, stdout=sink, stderr=subprocess.STDOUT, env=env)
    except OSError as exc:
        out.write_text(f"cannot run {argv[0]}: {exc}\n", encoding="utf-8")
        rc = 127
    sync_file_and_dir(out)
    return rc


def run_captured(argv: list[str]) -> tuple[int, str]:
    """Run a command and give its exit code and its output as text."""
    try:
        res = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    except OSError as exc:
        return 127, f"cannot run {argv[0]}: {type(exc).__name__}\n"
    return res.returncode, res.stdout.decode("utf-8", "replace")


def write_text_synced(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    sync_file_and_dir(path)


def mounted_uuid(cfg: Settings) -> str:
    """The UUID of the file system mounted at the mount folder itself, or ''."""
    try:
        out = subprocess.run([str(rooted("/usr/bin/findmnt")), "-n", "-o", "UUID,TARGET",
                              "--target", str(cfg.mount_dir)],
                             capture_output=True, text=True, check=False).stdout.split()
    except OSError:
        return ""
    return out[0] if len(out) == 2 and out[1] == str(cfg.mount_dir) else ""


def mount_drive(cfg: Settings, finding: Path) -> bool:
    """Mount the drive by its UUID with nofail. False with the kernel log kept in `finding`.
    The UUID and the folder have the forms that Settings checks, so neither is an option."""
    if mounted_uuid(cfg) == cfg.drive_uuid:
        return True
    cfg.mount_dir.mkdir(parents=True, exist_ok=True)
    finding.mkdir(parents=True, exist_ok=True)
    # nofail: a drive that is not there gives no error here. The check below decides.
    rc, text = run_captured([str(rooted("/usr/bin/mount")), "-o", "noatime,nofail",
                             f"UUID={cfg.drive_uuid}", str(cfg.mount_dir)])
    have = mounted_uuid(cfg)
    if have == cfg.drive_uuid:
        return True
    # No UUID is written: a UUID can read as an account number, and lsblk lists the root
    # volume's too. Each line says only whether its UUID is the wanted one.
    at = "another file system than the wanted one" if have else "no file system of its own"
    write_text_synced(finding / "mount.txt", text.replace(cfg.drive_uuid, "<wanted>")
                      + f"mount rc={rc}; at {cfg.mount_dir}: {at}\n")
    run_logged([str(rooted("/usr/bin/dmesg"))], finding / "kernel.log")
    rc, text = run_captured([str(rooted("/usr/bin/lsblk")), "-P", "-o",
                             "NAME,UUID,FSTYPE,SIZE,MOUNTPOINT,MODEL"])
    lines = []
    for line in text.splitlines():
        fields = re.findall(r'([A-Z:]+)="([^"]*)"', line)
        if not fields:
            lines.append("(a line that is not KEY=\"value\" pairs was left out)")
            continue
        uuid = dict(fields).get("UUID", "")
        is_it = "wanted" if uuid == cfg.drive_uuid else "other" if uuid else "none"
        lines.append(" ".join(f'UUID_IS="{is_it}"' if k == "UUID" else f'{k}="{v}"' for k, v in fields))
    write_text_synced(finding / "lsblk.txt", "".join(x + "\n" for x in lines) + f"lsblk rc={rc}\n")
    sync_file_and_dir(finding)
    return False


def host_setup(cfg: Settings, out: Path) -> int:
    """The repository's host setup, the step of the limits only: sysctls that a reboot drops."""
    env = dict(os.environ, SETUP_STEPS="limits", MOUNT_DIR=str(cfg.mount_dir),
               REPO_DIR=str(cfg.repo_dir))
    return run_logged(["bash", str(cfg.repo_dir / "scripts" / "setup_kvm_vm.sh")], out, env)


def disk_state(target: Path) -> dict:
    """What the drive holds for one snapshot target. Reads only."""
    def look(path: Path) -> dict:
        try:
            st = path.stat()
        except OSError:
            return {"exists": False}
        return {"exists": True, "bytes": st.st_size,
                "mtime_epoch_ms": round(st.st_mtime_ns / 1_000_000, 6)}

    gen_path = Path(str(target) + ".gen")
    gen = look(gen_path)
    if gen["exists"]:
        try:
            gen["text"] = gen_path.read_bytes()[:64].decode("ascii", "replace").strip()
        except OSError as exc:
            gen["error"] = type(exc).__name__
    return {"target": str(target), "file": look(target), "gen": gen,
            "redo": look(Path(str(target) + ".redo")),
            "redo_tmp": look(Path(str(target) + ".redo.tmp"))}


def snapshots_on_disk(data_dir: Path, limit: int = 5000) -> list[dict]:
    """Every snapshot target under the driver's data folder, before any wake. Reads only."""
    found: list[dict] = []
    for folder, dirs, files in os.walk(data_dir):
        dirs.sort()
        for name in ("mem.delta", "mem.full"):
            if any(f == name or f.startswith(name + ".") for f in files):
                found.append(disk_state(Path(folder) / name))
        if len(found) >= limit:
            break
    return found


def last_armed(cfg: Settings) -> dict | None:
    """The armed reset that has no line after it yet."""
    rows = read_jsonl(cfg.resets)
    if rows and rows[-1].get("event") == "armed":
        return rows[-1]
    return None


def uptime_ms() -> float | None:
    """The first number of /proc/uptime (seconds since the kernel started), in ms."""
    try:
        return round(float(read_text(rooted("/proc/uptime")).split(" ")[0]) * 1000, 3)
    except ValueError:
        return None


EXPERIMENT_ID = re.compile(r"DRY|OLD|E[0-9][0-9][a-z]?")   # as copack_agents/provenance.py


def run_env_problem(cfg: Settings, state: dict | None = None) -> str:
    """Why the run's environment cannot be given to the driver after a boot, or ''.

    The id must be set (E62 for E3, E62s for its smoke launch; DRY on stand-ins): a missing
    one would turn every row after the reboot into a DRY row with no error. A planned id
    also needs its pattern file, which may be empty. The driver keeps the id that its run
    started with in the state file (key exp); its resume refuses another one."""
    exp = cfg.experiment_id
    if not EXPERIMENT_ID.fullmatch(exp):
        return (f"COPACK_EXPERIMENT_ID in the settings is {exp!r}, not DRY, OLD, or E with two "
                f"digits and an optional letter: the plan does not go on")
    if exp.startswith("E"):
        if not cfg.leak_patterns_file:
            return f"COPACK_EXPERIMENT_ID {exp} needs COPACK_LEAK_PATTERNS_FILE in the settings"
        if not Path(cfg.leak_patterns_file).is_file():
            return f"COPACK_LEAK_PATTERNS_FILE {cfg.leak_patterns_file} is not a file after this boot"
    if state is not None and state.get("exp", "DRY") != exp:
        return (f"COPACK_EXPERIMENT_ID in the settings is {exp}, and the run in the state file "
                f"started as {state.get('exp', 'DRY')!r}: the plan does not go on")
    return ""


def flow_file_problem(cfg: Settings) -> str:
    """The units start boot.sh from one repository, and the settings name one. They must be
    the same, or the host setup and the driver would come from another tree."""
    want = cfg.repo_dir / "scripts" / "e3" / "reboot" / "reboot_flow.py"
    if Path(__file__).resolve() != want.resolve():
        return f"this flow does not run from E3_REPO_DIR ({cfg.repo_dir})"
    return ""


def boot(boot_epoch_ms: int, cfg: Settings) -> int:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    keep_clock(cfg, boot_epoch_ms)
    uptime = uptime_ms()
    boot_id = host_boot_id()
    boot_utc = utc_text(boot_epoch_ms)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(boot_epoch_ms // 1000))
    note(cfg, f"boot at {boot_utc} uptime_ms={uptime} "
              f"timer={os.environ.get('E3_TIMER_NOTE', 'not given')}")

    # The first line after the reboot: it closes the armed line of the reset step.
    armed = last_armed(cfg)
    late = False
    if armed:
        elapsed_ms = boot_epoch_ms - int(armed["epoch_ms"])
        # A stand-in trigger restarts nothing, so its line can wait any time.
        late = armed.get("real") is True and elapsed_ms > LATE_S * 1000
        append_line(cfg.resets, json.dumps({
            "event": "back", "run_id": armed.get("run_id"), "trial": armed["trial"],
            "kind": armed["kind"], "real": armed.get("real"),
            "epoch_ms": boot_epoch_ms, "utc": boot_utc, "line_mono_ms": mono_ms(),
            "elapsed_ms": elapsed_ms, "uptime_ms": uptime, "late": late}, sort_keys=True))
    if cfg.stopped.exists():
        note(cfg, "the plan was stopped before this boot: nothing runs")
        report(cfg, "boot", cfg.log)
        return EXIT_STOPPED
    if cfg.problems:
        return stop_plan(cfg, "the settings: " + "; ".join(cfg.problems))

    rc = host_setup(cfg, cfg.state_dir / f"setup-{stamp}.log")
    if rc != 0:
        return stop_plan(cfg, f"the host setup ended with {rc}", cfg.state_dir / f"setup-{stamp}.log")
    finding = cfg.state_dir / "findings" / f"{stamp}-mount"
    if not mount_drive(cfg, finding):
        return stop_plan(cfg, f"the experiment's drive is not mounted at {cfg.mount_dir} "
                              f"after this boot: kernel log in {finding}", finding)
    if cfg.host_setup_argv:
        rc = run_logged(cfg.host_setup_argv, cfg.state_dir / f"setup-extra-{stamp}.log")
        if rc != 0:
            return stop_plan(cfg, f"E3_HOST_SETUP_CMD ended with {rc}")

    # The check: which trial was under way, and the drive's state before any wake.
    check: dict = {"boot_epoch_ms": boot_epoch_ms, "boot_utc": boot_utc, "uptime_ms": uptime,
                   "check_mono_ms": mono_ms(), "boot_id": boot_id,
                   "reset": armed, "out_dir": str(cfg.out_dir) if cfg.out_dir else None,
                   "state_read_from": "", "state_errors": [], "plan_done": None,
                   "trial": None, "rebooted": None, "hook_lines": {}, "disk": []}
    check_path = cfg.state_dir / f"after-boot-{stamp}.json"
    state: dict | None = None
    if cfg.out_dir:
        state, check["state_read_from"], check["state_errors"] = read_state(cfg.out_dir)
        present = [p for p in (cfg.out_dir / STATE_NAME, cfg.out_dir / (STATE_NAME + ".prev"))
                   if p.exists()]
        if state is None and present:
            # Cut in the middle of a write, and no whole copy: the step to go on with is
            # not known.
            kept = cfg.state_dir / "findings" / f"{stamp}-state-file"
            kept.mkdir(parents=True, exist_ok=True)
            for path in present:
                (kept / path.name).write_bytes(path.read_bytes())
                sync_file_and_dir(kept / path.name)
            write_json(check_path, check)
            return stop_plan(cfg, f"the state file in {cfg.out_dir} and its copy cannot be read "
                                  f"({'; '.join(check['state_errors'])}): kept in {kept}", kept)
    if state is not None:
        check["plan_done"] = bool(state.get("done"))
        trial = check["trial"] = trial_under_way(state)
        if trial:
            # Both sides are 16 hex digits of the SHA-256 of a boot id (the driver's form).
            check["rebooted"] = trial["phase_boot_id"] != boot_id
            trial_id = str(trial.get("trial_id", ""))
            if NAME.fullmatch(trial_id) and trial_id.strip("."):
                # Names and sizes only: the line itself is the driver's, in its own row.
                for path in sorted((cfg.out_dir / "trials" / trial_id).glob("hook-*.json")):
                    check["hook_lines"][path.name] = path.stat().st_size
            check["disk"] = snapshots_on_disk(cfg.data_dir)
    write_json(check_path, check)
    note(cfg, f"after boot: trial={json.dumps(check['trial'], sort_keys=True)} "
              f"snapshots_read={len(check['disk'])} check={check_path}")
    report(cfg, "boot", check_path)

    if late:
        return stop_plan(cfg, f"the host came back {elapsed_ms // 1000} s after the reset of trial "
                              f"{armed['trial']}, past {LATE_S} s: nothing more runs", check_path)
    if cfg.probe.exists() and not json.loads(cfg.probe.read_text(encoding="utf-8")).get("done"):
        rc = probe_step(cfg)
        if rc != 0 or not json.loads(cfg.probe.read_text(encoding="utf-8")).get("done"):
            return rc   # stopped, or a stand-in reset is armed: the next boot goes on
    if state is None:
        note(cfg, "no state file of the crash driver: no plan to go on with")
        return 0
    problem = run_env_problem(cfg, state)
    if problem:
        return stop_plan(cfg, problem)
    # The driver's entry point goes on with the plan: its wake and its outcome.
    env = dict(os.environ, E3_AFTER_BOOT=str(check_path),
               COPACK_EXPERIMENT_ID=cfg.experiment_id)
    env.pop("COPACK_LEAK_PATTERNS_FILE", None)
    if cfg.leak_patterns_file:
        env["COPACK_LEAK_PATTERNS_FILE"] = cfg.leak_patterns_file
    rc = subprocess.call([sys.executable, "-m", "benchmarks.e3_crash", "resume",
                          "--out", str(cfg.out_dir)], cwd=cfg.repo_dir, env=env)
    # What ran the plan before the reboot is gone: this is where the kit takes the rows.
    note(cfg, f"the driver's resume ended with {rc}")
    report(cfg, "end", cfg.out_dir)
    return rc


def boot_guarded(boot_epoch_ms: int, cfg: Settings, check_file: bool = True) -> int:
    """`boot`, with no way to end in a traceback: an error stops the plan and is reported."""
    try:
        problem = flow_file_problem(cfg) if check_file and not cfg.problems else ""
        if problem:
            cfg.problems.append(problem)
        return boot(boot_epoch_ms, cfg)
    except Exception as exc:   # every error: the timer is set, and the reason must be on disk
        reason = f"the flow ended with {type(exc).__name__}: {str(exc)[:300]}"
        try:
            return stop_plan(cfg, reason)
        except Exception as second:
            print(f"PLAN STOPPED: {reason}; and no record of it ({type(second).__name__})",
                  file=sys.stderr)
            return EXIT_STOPPED


# ---- the timing probe of the first paid launch --------------------------------------------

def probe_step(cfg: Settings, real: bool | None = None, wait_s: float | None = None) -> int:
    """One SysRq write as root and one clean reboot, each timed over the reboot."""
    plan = json.loads(cfg.probe.read_text(encoding="utf-8")) if cfg.probe.exists() else {
        "real": bool(real), "wait_s": wait_s, "next": 0, "steps": [], "done": False}
    rows = read_jsonl(cfg.resets)
    while True:
        # Close the step that was armed: by the boot's line, or by "still up".
        if plan["steps"] and "result" not in plan["steps"][-1]:
            step = plan["steps"][-1]
            after = [r for r in rows if (r.get("run_id"), r.get("trial")) == ("probe", step["trial"])
                     and r.get("event") != "armed"]
            if not after:
                return stop_plan(cfg, f"probe step {step['trial']} has no line after its reset")
            step["result"] = after[-1]
            # Still up after a write as root: the write was held back or did nothing.
            step["held_back"] = after[-1]["event"] == "still_up"
            write_json(cfg.probe, plan)
        if plan["next"] >= len(KINDS):
            plan["done"] = True
            write_json(cfg.probe, plan)
            note(cfg, f"probe done: {json.dumps(plan['steps'], sort_keys=True)}")
            report(cfg, "probe", cfg.probe)
            return 0
        kind = KINDS[plan["next"]]
        step = {"kind": kind, "trial": f"probe-{kind}",
                "sysrq_mask": read_text(rooted("/proc/sys/kernel/sysrq"))}
        plan["steps"].append(step)
        plan["next"] += 1
        write_json(cfg.probe, plan)
        rc = reset(kind, "probe", step["trial"], [cfg.probe], plan["real"], plan["wait_s"], cfg,
                   {"sysrq_mask": step["sysrq_mask"]})
        if rc == 0:
            return 0    # a stand-in trigger: the next boot goes on
        rows = read_jsonl(cfg.resets)


# ---- verify ------------------------------------------------------------------------------

def fs_type(path: Path) -> str:
    """The type of the file system that holds the path, from /proc/mounts, or ''."""
    real = path.resolve()
    best = ("", "")
    for line in read_text(rooted("/proc/mounts")).splitlines():
        parts = line.split()
        if len(parts) >= 3 and (Path(parts[1]) == real or Path(parts[1]) in real.parents) \
                and len(parts[1]) >= len(best[0]):
            best = (parts[1], parts[2])
    return best[1]


def end_problem(cfg: Settings, now_s: float) -> str:
    """The same test of the end time as boot.sh makes at every boot."""
    if not END_FORM.fullmatch(cfg.end_epoch):
        return "E3_END_EPOCH is not exactly 10 digits of seconds since 1970"
    left = int(cfg.end_epoch) - now_s
    if left < 60:
        return "E3_END_EPOCH is less than 60 s ahead: a boot would power the machine off"
    if left > MAX_AHEAD_S:
        return "E3_END_EPOCH is more than 12 hours ahead: a boot would give 5 minutes and no plan"
    return ""


def unit_problems(cfg: Settings) -> list[str]:
    """The two installed units must start boot.sh of the repository that the settings name."""
    found = []
    script = f"/bin/bash {cfg.repo_dir}/scripts/e3/reboot/boot.sh"
    for name, want in (("copack-e3-timer.service", f"ExecStart={script} timer"),
                       ("copack-e3-boot.service", f"ExecStart={script}")):
        lines = read_text(rooted("/etc/systemd/system/" + name)).splitlines()
        if [x for x in lines if x.startswith("ExecStart=")] != [want]:
            found.append(f"the unit {name} is not installed with the line '{want}'")
    return found


def verify(cfg: Settings) -> int:
    """Check the settings, the marker and the units. Changes nothing."""
    # The kit writes last-epoch-ms at setup, so that the first boot's timer has a floor
    # too: a clock that is behind then cannot move the timer out. A boot counts from the
    # later of the clock and that file, and so does this test of the end time.
    last = read_text(cfg.state_dir / "last-epoch-ms")
    clock = max(time.time(), int(last) / 1000) if MS_FORM.fullmatch(last) else time.time()
    checks = [
        (not host_is_marked(), "no marker file names this machine"),
        *[(True, text) for text in cfg.problems],
        (not MS_FORM.fullmatch(last),
         "E3_STATE_DIR holds no last-epoch-ms of 13 digits (the kit writes the clock there at setup)"),
        (True, end_problem(cfg, clock)),
        (mounted_uuid(cfg) != cfg.drive_uuid, f"{cfg.mount_dir} is not the drive E3_DRIVE_UUID"),
        (on_drive(cfg.state_dir, cfg.mount_dir), "E3_STATE_DIR is on the experiment's drive"),
        (fs_type(cfg.state_dir) not in DISK_FS,
         f"E3_STATE_DIR is on a file system of type '{fs_type(cfg.state_dir)}', not on a disk "
         f"({', '.join(DISK_FS)}): its records would not live through a reboot"),
        (cfg.out_dir is not None and on_drive(cfg.out_dir, cfg.mount_dir),
         "E3_OUT_DIR is on the experiment's drive"),
        (not on_drive(cfg.data_dir, cfg.mount_dir), "E3_DATA_DIR is not under E3_MOUNT_DIR"),
        (on_drive(cfg.repo_dir, cfg.mount_dir),
         "E3_REPO_DIR is on the experiment's drive, which is mounted after the units start"),
        (True, flow_file_problem(cfg)),
        *[(True, text) for text in unit_problems(cfg)],
        (True, run_env_problem(cfg)),
    ]
    problems = [text for bad, text in checks if bad and text]
    for text in problems:
        print(f"VERIFY: {text}")
    if cfg.out_dir is None:
        print("VERIFY: note: E3_OUT_DIR is not set, so no plan is resumed after a boot")
    print("VERIFY FAILED" if problems else "VERIFY OK")
    return 1 if problems else 0


# ---- the command line ------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_reset = sub.add_parser("reset", help="sync the trial's records, then trigger")
    p_reset.add_argument("--kind", required=True, choices=KINDS)
    p_reset.add_argument("--trial-dir", type=Path, default=None,
                         help="the driver's folder of the trial (default: E3_TRIAL_DIR)")
    p_boot = sub.add_parser("boot", help="the flow after a boot")
    p_boot.add_argument("--boot-epoch-ms", required=True, type=int)
    p_probe = sub.add_parser("probe", help="time one SysRq write and one clean reboot")
    sub.add_parser("verify", help="check the settings, the marker and the units; changes nothing")
    for p in (p_reset, p_probe):
        p.add_argument("--real", action="store_true",
                       help="send the real trigger; refused unless the marker names this machine")
        p.add_argument("--wait-s", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        cfg = Settings()
        if args.cmd == "verify":
            return verify(cfg)
        if args.cmd == "boot":
            return boot_guarded(args.boot_epoch_ms, cfg)
        if args.cmd == "reset":
            if args.real and not host_is_marked():
                raise Refused("--real refused: no marker file names this machine as the "
                              "experiment's", EXIT_NOT_THIS_HOST)
            cfg.require()
            given = args.trial_dir or os.environ.get("E3_TRIAL_DIR")
            if not given:
                raise Refused("no --trial-dir and no E3_TRIAL_DIR")
            trial_dir = Path(given).resolve()
            run_id, records, folders = trial_records(args.kind, trial_dir, cfg)
            return reset(args.kind, run_id, trial_dir.name, records, args.real, args.wait_s, cfg,
                         folders=folders)
        if args.cmd == "probe":
            if args.real and not host_is_marked():
                raise Refused("--real refused: no marker file names this machine as the "
                              "experiment's", EXIT_NOT_THIS_HOST)
            cfg.require()
            if cfg.probe.exists():
                raise Refused(f"{cfg.probe} exists: the probe runs once")
            cfg.state_dir.mkdir(parents=True, exist_ok=True)
            return probe_step(cfg, args.real, args.wait_s)
        return 2
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
