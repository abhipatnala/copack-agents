"""Host settings of the tuned swap baseline (experiments E-MEM-2 and E-MEM-2b).

A `TunedCell` holds one named setting for one cell of the density harness:

    cell = TunedCell("all", cgroup_dir=..., memory_max_mb=5120, data_dir=...,
                     journal=...)
    columns = cell.set_up()      # before the first VM
    ...                          # the cell
    columns = cell.tear_down()   # after the last VM, also when the cell is killed

`set_up` writes each kernel file of the setting, reads it back, and returns
the values read back as the row's `tuned_` columns. If the kernel does not
take a value, `set_up` puts back what it had written and raises
`SettingRefused`, whose text is one line. `tear_down` writes the old values
back and checks them.

The old values are saved in a journal file before the first write. A cell
that dies without its tear-down (SIGKILL, power loss of the harness only)
leaves the journal; the next `set_up` with that journal path, or the command
`python -m benchmarks.host_tuning restore`, puts the values back.

No path is fixed: the roots of /sys and /proc, the cgroup folder and the
journal are parameters. The tests give a stand-in tree; nothing in this file
writes outside the roots it is given.

The rights and the first kernel release of each file are in KNOBS, and
`python -m benchmarks.host_tuning list` prints them.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import signal
import stat as statmod
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from benchmarks.firecracker import mem_harness as mh

MIB = 1024 * 1024
JOURNAL_SCHEMA = "host-tuning-journal/1"
ROOT_RIGHT = "root (the file is root's, mode 0644)"
CGROUP_RIGHT = "write access to the cell's cgroup folder (root, or the user it is delegated to)"


class SettingRefused(RuntimeError):
    """The kernel did not take a setting. The text is one line for the operator."""


@dataclass(frozen=True)
class Knob:
    """One kernel file that a setting writes."""

    name: str   # the row's column is tuned_<name>
    root: str   # "sys", "proc" or "cgroup": the root that `path` is under
    path: str
    since: str  # the first kernel release that has the file
    right: str  # what a write needs
    note: str = ""


KNOBS: dict[str, Knob] = {k.name: k for k in (
    Knob("zswap_enabled", "sys", "module/zswap/parameters/enabled", "4.2", ROOT_RIGHT,
         "needs CONFIG_ZSWAP; zswap itself is in the kernel from 3.11"),
    Knob("zswap_max", "cgroup", "memory.zswap.max", "5.19", CGROUP_RIGHT,
         "the pool is charged to the cgroup from 5.19"),
    Knob("memory_high", "cgroup", "memory.high", "4.5", CGROUP_RIGHT),
    Knob("page_cluster", "proc", "sys/vm/page-cluster", "2.4", ROOT_RIGHT,
         "0 reads one page for each swap fault"),
    Knob("swappiness", "proc", "sys/vm/swappiness", "2.6", ROOT_RIGHT,
         "cgroup v2 has no swappiness of its own: reclaim in a v2 cgroup uses this value"),
    Knob("ksm_run", "sys", "kernel/mm/ksm/run", "2.6.32", ROOT_RIGHT, "needs CONFIG_KSM"),
    Knob("ksm_advisor", "sys", "kernel/mm/ksm/advisor_mode", "6.8", ROOT_RIGHT,
         "scan-time lets the kernel set the scan rate; the fixed default is 100 pages each 20 ms"),
    Knob("lru_gen", "sys", "kernel/mm/lru_gen/enabled", "6.1", ROOT_RIGHT, "needs CONFIG_LRU_GEN"),
)}

HIGH_PCT = 95          # memory.high as a percent of the cell's memory cap (E-MEM-2)
ZSWAP_CAP_MB = 1024    # the pool cap of the capped zswap cell (E-MEM-2)

# Setting name -> its parts. A part is (knob name, text to write); "@high" is
# HIGH_PCT of the cap. The other parts have no file of their own:
#   ("ksm_merge", "1")   this process asks for KSM on its memory; the VMs that
#                        it starts after that inherit the flag (prctl, 6.4;
#                        kept over an exec from 6.10)
#   ("swap_drive", "1")  a check, not a write: every active swap area is on
#                        another drive than the cell's data folder
#   ("reclaim", "psi")   the pressure loop of E-MEM-2b on the cell's cgroup
#                        (memory.reclaim 5.19, memory.pressure 4.20)
_ZSWAP = (("zswap_enabled", "Y"), ("zswap_max", "max"))
_ZSWAP_CAP = (("zswap_enabled", "Y"), ("zswap_max", str(ZSWAP_CAP_MB * MIB)))
_HIGH = (("memory_high", "@high"),)
_READAHEAD = (("page_cluster", "0"),)
_SWAPPINESS = (("swappiness", "100"),)
_KSM = (("ksm_run", "1"), ("ksm_advisor", "scan-time"), ("ksm_merge", "1"))
_MGLRU = (("lru_gen", "0"),)
_DRIVE = (("swap_drive", "1"),)

# The eight settings that keep swap on the cell's own drive, all on at once
# (E1, set-up 1): every setting below except swapdrive and reclaim_psi. Two
# pairs of them write the same kernel file:
#   zswap and zswap_cap both write memory.zswap.max, as "max" and as
#     ZSWAP_CAP_MB. all8 takes the cap. The zswap pool is charged to the
#     cell's cgroup, so a pool with no cap may take the cell's whole memory
#     cap from the live guests; zswap_memhigh and all pair zswap with the cap
#     for the same reason. zswap with no cap stays a candidate on its own.
#   memhigh and zswap_memhigh both write memory.high, both at HIGH_PCT of the
#     cap: one value, so there is nothing to choose.
# So all8 is the setting "all" without the swap-drive check.
_ALL8 = _ZSWAP_CAP + _HIGH + _READAHEAD + _SWAPPINESS + _KSM + _MGLRU

SETTINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "zswap": _ZSWAP,                      # zswap with no pool cap
    "zswap_cap": _ZSWAP_CAP,              # zswap with a 1,024 MiB cap
    "memhigh": _HIGH,                     # memory.high at 95%
    "zswap_memhigh": _ZSWAP_CAP + _HIGH,  # both
    "noreadahead": _READAHEAD,            # swap readahead off
    "swappiness100": _SWAPPINESS,
    "ksm": _KSM,
    "nomglru": _MGLRU,
    "swapdrive": _DRIVE,                  # swap on its own drive
    "all": _ZSWAP_CAP + _HIGH + _READAHEAD + _SWAPPINESS + _KSM + _MGLRU + _DRIVE,
    "reclaim_psi": (("reclaim", "psi"),),  # E-MEM-2b
    "all8": _ALL8,                        # E1: the eight same-drive settings at once
}


def _text(path: Path) -> str:
    """The value of a kernel file. A choice is shown as "none [scan-time]":
    its value is the word in brackets."""
    text = path.read_text(encoding="utf-8").strip()
    sel = re.search(r"\[([^\]]+)\]", text)
    return sel.group(1) if sel else text


def _put(path: Path, text: str) -> None:
    # No O_CREAT: a kernel file that is missing stays missing.
    fd = os.open(str(path), os.O_WRONLY | os.O_TRUNC)
    try:
        os.write(fd, (text + "\n").encode("ascii"))
    finally:
        os.close(fd)


def same(want: str, got: str) -> bool:
    """True when the kernel shows the value that was written ("0" reads back
    as "0x0000" from the MGLRU file)."""
    try:
        return int(want, 0) == int(got, 0)
    except ValueError:
        return want == got


def process_merge(on: bool) -> str:
    """Ask for KSM on all memory of this process (or end that), and return the
    flag as the kernel reports it. Processes started after the call inherit it."""
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_memory_merge, pr_get_memory_merge = 67, 68
    if libc.prctl(pr_set_memory_merge, 1 if on else 0, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return str(libc.prctl(pr_get_memory_merge, 0, 0, 0, 0))


def _standin_merge(on: bool) -> str:
    return "1" if on else "0"


def disk_of(path: str | Path, sys_root: str | Path, stat: Callable[[str], Any] = os.stat) -> str:
    """Kernel name of the drive that holds `path` (a file, a folder or a block
    device), "" if the kernel's tree does not say.

    shortcut: a device-mapper or RAID volume is named as itself (dm-0, md0),
    not by the drives under it; look under its `slaves` folder if a benchmark
    host puts swap or data on one.
    """
    st = stat(str(path))
    dev = st.st_rdev if statmod.S_ISBLK(st.st_mode) else st.st_dev
    node = Path(sys_root) / "dev" / "block" / f"{os.major(dev)}:{os.minor(dev)}"
    if not node.exists():
        return ""
    real = node.resolve()
    return real.parent.name if (real / "partition").exists() else real.name


def active_swaps(proc_root: str | Path) -> list[str]:
    """Paths of the active swap areas, from <proc>/swaps."""
    lines = (Path(proc_root) / "swaps").read_text(encoding="utf-8").splitlines()[1:]
    return [ln.split()[0].replace("\\040", " ") for ln in lines if ln.strip()]


def restore_journal(journal: str | Path, sys_root: str | Path = "/sys",
                    proc_root: str | Path = "/proc") -> list[str]:
    """Put back the values that a dead cell left in its journal, then remove
    the journal. Returns the names put back. The files are found from KNOBS and
    the roots given here, not from the journal, and cgroup files are not in it:
    a cell's cgroup ends with the cell."""
    path = Path(journal)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != JOURNAL_SCHEMA:
        raise SettingRefused(f"tuned settings: {path} is not a journal of this harness; nothing was restored")
    roots = {"sys": Path(sys_root), "proc": Path(proc_root)}
    done, failed = [], []
    for name, was in data.get("was", {}).items():
        knob = KNOBS.get(name)
        if knob is None or knob.root not in roots:
            failed.append(name)
            continue
        target = roots[knob.root] / knob.path
        try:
            _put(target, str(was))
            ok = same(str(was), _text(target))
        except OSError:
            ok = False
        (done if ok else failed).append(name)
    if failed:
        raise SettingRefused(
            f"tuned settings: could not restore {', '.join(failed)} from {path}; the journal is kept"
        )
    path.unlink()
    return done


class TunedCell:
    """One setting of SETTINGS around one cell. See the module text."""

    def __init__(
        self,
        setting: str,
        *,
        journal: str | Path,
        sys_root: str | Path = "/sys",
        proc_root: str | Path = "/proc",
        cgroup_dir: str | Path | None = None,
        memory_max_mb: int = 0,
        data_dir: str | Path | None = None,
        merge: Callable[[bool], str] | None = None,
        stat: Callable[[str], Any] = os.stat,
        dry: bool = False,
        expect_high: bool = False,
    ) -> None:
        if setting not in SETTINGS:
            raise ValueError(f"unknown tuned setting {setting!r}; one of: {', '.join(SETTINGS)}")
        self.setting = setting
        self.journal = Path(journal)
        self.sys_root, self.proc_root = Path(sys_root), Path(proc_root)
        self.cgroup_dir = Path(cgroup_dir) if cgroup_dir is not None else None
        self.memory_max_mb = memory_max_mb
        self.data_dir = Path(data_dir) if data_dir is not None else None
        # The real call only with the real /sys: a stand-in tree changes no kernel state.
        self._merge = merge or (process_merge if self.sys_root == Path("/sys") else _standin_merge)
        self._stat = stat
        self.dry = dry
        # True in a real run of the density harness: its stall rule knows of
        # memory.high only through its own --memory-high-pct, so the file must
        # hold the value already when this cell comes to it.
        self.expect_high = expect_high
        self._was: dict[str, str] = {}       # knob name -> the value before the cell
        self._merge_on = False
        self._reclaimer: mh.ProactiveReclaimer | None = None
        self._ksm_stop = threading.Event()
        self._ksm_thread: threading.Thread | None = None
        self._cols: dict[str, object] = {}
        self._up = False

    # --- what the setting is ---

    def parts(self) -> dict[str, str]:
        return dict(SETTINGS[self.setting])

    def knob_values(self) -> list[tuple[Knob, str]]:
        """The kernel files that the setting writes, with the text for each."""
        out = []
        for name, value in SETTINGS[self.setting]:
            if name in KNOBS:
                if value == "@high":
                    value = str(self._high_bytes())
                out.append((KNOBS[name], value))
        return out

    def _high_bytes(self) -> int:
        """HIGH_PCT of the cell's memory cap, in whole MiB as the harness's own
        --memory-high-pct gives it. The cap is the cgroup's memory.max if the
        caller gave none."""
        cap_mb = self.memory_max_mb
        if cap_mb <= 0:
            try:
                cap_mb = int(_text(self.file(KNOBS["memory_high"]).with_name("memory.max"))) // MIB
            except (OSError, ValueError):
                cap_mb = 0
        if cap_mb <= 0:
            raise self._refused("memory.max", "the cell's cgroup shows no memory cap to take a share of")
        return int(cap_mb * HIGH_PCT / 100.0) * MIB

    def file(self, knob: Knob) -> Path:
        if knob.root == "cgroup":
            if self.cgroup_dir is None:
                raise self._refused(knob.path, "the cell gave no cgroup folder", knob)
            return self.cgroup_dir / knob.path
        return (self.sys_root if knob.root == "sys" else self.proc_root) / knob.path

    def _refused(self, what: object, why: str, knob: Knob | None = None) -> SettingRefused:
        # The knob's name is said too: a row's text may have its paths taken out.
        label = f"{knob.name} ({what})" if knob else str(what)
        needs = f" (needs {knob.right}; in the kernel from {knob.since})" if knob else ""
        return SettingRefused(f"tuned setting {self.setting!r} refused: {label}: {why}{needs}")

    # --- columns ---

    def _read_all(self) -> dict[str, object]:
        cols: dict[str, object] = {}
        for knob in KNOBS.values():
            try:
                cols[f"tuned_{knob.name}"] = _text(self.file(knob))
            except (OSError, SettingRefused):
                cols[f"tuned_{knob.name}"] = ""
        return cols

    def columns(self) -> dict[str, object]:
        """The row's columns: every knob as the kernel showed it after the
        set-up (also the knobs that this setting does not write), and what the
        parts without a file found."""
        cols: dict[str, object] = {
            "tuned_setting": self.setting, "tuned_applied": 0, "tuned_restored": 0,
            **{f"tuned_{name}": "" for name in KNOBS},
            "tuned_ksm_merge": "", "tuned_ksm_sharing_max": 0,
            "tuned_swap_disk": "", "tuned_data_disk": "",
            "tuned_reclaim_writes": 0, "tuned_reclaim_errors": 0, "tuned_reclaim_asked_mb": 0.0,
        }
        cols.update(self._cols)
        if self._reclaimer is not None:
            cols.update({f"tuned_{k}": v for k, v in self._reclaimer.columns().items()})
        return cols

    # --- the parts without a file ---

    def _check_swap_drive(self) -> None:
        if self.data_dir is None:
            raise self._refused("swap on its own drive", "the cell gave no data folder")
        try:
            swaps = active_swaps(self.proc_root)
            data = disk_of(self.data_dir, self.sys_root, self._stat)
            disks = sorted({disk_of(p, self.sys_root, self._stat) for p in swaps})
        except OSError as exc:
            raise self._refused("swap on its own drive", exc.strerror or type(exc).__name__) from exc
        if not swaps:
            raise self._refused("swap on its own drive", "no swap area is active")
        if not data or "" in disks:
            raise self._refused("swap on its own drive", "the kernel does not name the drive of the swap or of the data")
        if data in disks:
            raise self._refused("swap on its own drive", f"swap and the cell's data are both on {data}")
        self._cols.update({"tuned_swap_disk": ",".join(disks), "tuned_data_disk": data})

    def _check_reclaim(self) -> None:
        for name in ("memory.reclaim", "memory.pressure"):
            if self.cgroup_dir is None or not (self.cgroup_dir / name).exists():
                raise self._refused(name, "the cell's cgroup does not have it "
                                    "(memory.reclaim from 5.19, pressure files from 4.20 with psi on)")

    def _watch_ksm(self) -> None:
        shared = self.sys_root / "kernel" / "mm" / "ksm" / "pages_sharing"
        while not self._ksm_stop.wait(1.0):
            try:
                now = int(_text(shared))
            except (OSError, ValueError):
                continue
            self._cols["tuned_ksm_sharing_max"] = max(int(self._cols.get("tuned_ksm_sharing_max", 0)), now)

    # --- set-up and tear-down ---

    def _write_journal(self) -> None:
        was = {n: v for n, v in self._was.items() if KNOBS[n].root != "cgroup"}
        if not was:
            return
        tmp = self.journal.with_name(self.journal.name + ".tmp")
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, json.dumps({"schema": JOURNAL_SCHEMA, "setting": self.setting,
                                     "pid": os.getpid(), "was": was}).encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, self.journal)

    def set_up(self) -> dict[str, object]:
        """Apply the setting. Call it before the first VM of the cell."""
        if self.dry:
            return self.columns()
        # A cell that died before its tear-down: put its values back first, so
        # that this cell does not save a tuned value as the old one.
        restore_journal(self.journal, self.sys_root, self.proc_root)
        parts = self.parts()
        plan = self.knob_values()
        # Everything that can be seen without a write is checked before the first write.
        for knob, value in plan:
            target = self.file(knob)
            try:
                self._was[knob.name] = _text(target)
            except OSError as exc:
                self._was.clear()
                raise self._refused(target, exc.strerror or type(exc).__name__, knob) from exc
            if knob.name == "memory_high" and self.expect_high and not same(value, self._was[knob.name]):
                was = self._was[knob.name]
                self._was.clear()
                raise self._refused(
                    target, f"it holds {was}: run the harness with --memory-high-pct {HIGH_PCT} too, "
                            f"so that its stall rule sees the limit", knob)
        try:
            if "swap_drive" in parts:
                self._check_swap_drive()
            if "reclaim" in parts:
                self._check_reclaim()
        except SettingRefused:
            self._was.clear()
            raise
        self._write_journal()
        self._up = True
        try:
            for knob, value in plan:
                target = self.file(knob)
                try:
                    _put(target, value)
                    got = _text(target)
                except OSError as exc:
                    raise self._refused(target, exc.strerror or type(exc).__name__, knob) from exc
                if not same(value, got):
                    raise self._refused(target, f"wrote {value}, the kernel shows {got}", knob)
            if "ksm_merge" in parts:
                try:
                    got = self._merge(True)
                except OSError as exc:
                    raise self._refused("prctl(PR_SET_MEMORY_MERGE)", exc.strerror or type(exc).__name__) from exc
                self._merge_on = True
                if got != "1":
                    raise self._refused("prctl(PR_SET_MEMORY_MERGE)", f"the kernel shows {got}")
                self._cols["tuned_ksm_merge"] = got
        except SettingRefused as exc:
            failed = self._restore()
            if failed:
                # Say what is still changed: the refusal alone names only the value it refused.
                raise SettingRefused(
                    f"{exc}; then could not restore {', '.join(failed)}; the old values are in {self.journal}"
                ) from exc
            raise
        self._cols.update(self._read_all())
        self._cols["tuned_applied"] = 1
        if "ksm_run" in parts:
            self._ksm_thread = threading.Thread(target=self._watch_ksm, name="ksm-watch", daemon=True)
            self._ksm_thread.start()
        if "reclaim" in parts:
            self._reclaimer = mh.ProactiveReclaimer(self.cgroup_dir, mh.ReclaimPolicy(), 1.0)  # type: ignore[arg-type]
            self._reclaimer.start()
        return self.columns()

    def _restore(self) -> list[str]:
        """Write the old values back, last written first. Returns what failed."""
        failed: list[str] = []
        if self._merge_on:
            try:
                self._merge(False)
            except OSError:
                failed.append("ksm_merge")
            self._merge_on = False
        for name in reversed(list(self._was)):
            knob, was = KNOBS[name], self._was[name]
            target = self.file(knob)
            if knob.root == "cgroup" and not target.exists():
                continue  # the cell's cgroup is gone, and its settings with it
            try:
                if same(was, _text(target)):
                    continue  # never changed, or already back
                _put(target, was)
                if not same(was, _text(target)):
                    failed.append(name)
            except OSError:
                failed.append(name)
        if not failed:
            self.journal.unlink(missing_ok=True)
            self._was.clear()
        self._up = False
        return failed

    def tear_down(self) -> dict[str, object]:
        """Restore the host. Call it after the last VM, also when the cell is
        stopped by a signal. A second call does nothing."""
        self._ksm_stop.set()
        if self._ksm_thread is not None:
            self._ksm_thread.join(timeout=5.0)
            self._ksm_thread = None
        if self._reclaimer is not None:
            self._reclaimer.stop()
        if self.dry or not self._up:
            return self.columns()
        failed = self._restore()
        if failed:
            raise SettingRefused(
                f"tuned setting {self.setting!r}: could not restore {', '.join(failed)}; "
                f"the old values are in {self.journal}"
            )
        self._cols["tuned_restored"] = 1
        return self.columns()

    def __enter__(self) -> "TunedCell":
        self.set_up()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.tear_down()


# --- the settings as modes of the density harness -----------------------------

REAL_JOURNAL = "/run/copack-tuned-settings.json"  # /run empties at a boot, as the settings do
DEFAULT_WORK_DIR = "/mnt/nvme/coloc"              # the density harness's default --work-dir


def _work_dir(argv: Sequence[str]) -> str:
    # shortcut: the seam gives a mode no argument of the run, so the folder of
    # the cell's data is read from the command line; give modes the run's
    # paths in the seam if a second mode needs one.
    for i, arg in enumerate(argv):
        if arg == "--work-dir" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--work-dir="):
            return arg.split("=", 1)[1]
    return DEFAULT_WORK_DIR


def cell_for_mode(setting: str, parent_cgroup: Path, runtime: str,
                  environ: Any = None, argv: Sequence[str] | None = None) -> TunedCell:
    """The cell of one run of the density harness.

    firecracker runtime: the real /sys and /proc, the run's cgroup, and the
    journal REAL_JOURNAL (COPACK_TUNING_JOURNAL replaces it). The data folder
    of the swap-drive check is COPACK_TUNING_DATA_DIR, else the run's
    --work-dir.

    mock runtime: nothing is read or written, unless COPACK_TUNING_ROOT names
    a stand-in tree with sys/, proc/, cgroup/ and data/. So a mock run on a
    development host cannot change that host.
    """
    env = os.environ if environ is None else environ
    root = env.get("COPACK_TUNING_ROOT", "")
    if runtime != "mock":
        if root:
            raise SettingRefused(
                f"tuned setting {setting!r} refused: COPACK_TUNING_ROOT is set; it is for the mock runtime only"
            )
        return TunedCell(
            setting, journal=env.get("COPACK_TUNING_JOURNAL") or REAL_JOURNAL, cgroup_dir=parent_cgroup,
            data_dir=env.get("COPACK_TUNING_DATA_DIR") or _work_dir(sys.argv if argv is None else argv),
            expect_high=True,
        )
    if not root:
        return TunedCell(setting, journal="unused", dry=True)
    tree = Path(root)
    return TunedCell(
        setting, journal=env.get("COPACK_TUNING_JOURNAL") or tree / "journal.json",
        sys_root=tree / "sys", proc_root=tree / "proc", cgroup_dir=tree / "cgroup", data_dir=tree / "data",
    )


class TunedMode(mh.ModeHooks):
    """Base of the tuned-swap modes. A mode file (benchmarks/mode_tuned_*.py)
    gives `name` and `setting`, and registers the class. The cell is the swap
    baseline `base` with the setting applied before its first VM and restored
    after its last one; the row gets the cell's `tuned_` columns."""

    setting = ""
    base = "S1_swap_96g_golden"  # E-MEM-2: 96 GiB of swap, the shared golden snapshot

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        super().__init__(parent_cgroup, runtime)
        self.cell: TunedCell | None = None

    def cell_setup(self) -> None:
        self.cell = cell_for_mode(self.setting, self.parent_cgroup, self.runtime)
        self.cell.set_up()

    def cell_teardown(self) -> None:
        if self.cell is not None:
            self.cell.tear_down()

    def columns(self) -> dict[str, object]:
        return self.cell.columns() if self.cell is not None else {"tuned_setting": self.setting, "tuned_applied": 0}


# --- command line -------------------------------------------------------------


def describe() -> str:
    lines = ["setting         writes"]
    for name, parts in SETTINGS.items():
        lines.append(f"{name:<15} " + ", ".join(f"{k}={v}" for k, v in parts))
    lines += ["", "knob            file | in the kernel from | a write needs"]
    for knob in KNOBS.values():
        base = {"sys": "/sys/", "proc": "/proc/", "cgroup": "<cell cgroup>/"}[knob.root]
        lines.append(f"{knob.name:<15} {base}{knob.path} | {knob.since} | {knob.right}"
                     + (f" | {knob.note}" if knob.note else ""))
    lines += [
        "ksm_merge       prctl(PR_SET_MEMORY_MERGE) of the harness process | 6.4, kept over an exec from 6.10 | no right",
        "swap_drive      reads /proc/swaps and /sys/dev/block | any | no right; it is a check, the run script places the swap",
        "reclaim         <cell cgroup>/memory.reclaim, memory.pressure | 5.19, 4.20 | " + CGROUP_RIGHT,
    ]
    return "\n".join(lines)


def _run(args: argparse.Namespace) -> int:
    sys_root = args.sys_root or (str(Path(args.root) / "sys") if args.root else "/sys")
    proc_root = args.proc_root or (str(Path(args.root) / "proc") if args.root else "/proc")
    cell = TunedCell(args.setting, journal=args.journal, sys_root=sys_root, proc_root=proc_root,
                     cgroup_dir=args.cgroup_dir, memory_max_mb=args.memory_max_mb, data_dir=args.data_dir)
    stop = threading.Event()
    got: list[int] = []
    child: list[subprocess.Popen[bytes]] = []

    def on_signal(signum: int, _frame: Any) -> None:
        # Only a flag and a forward: the restore runs in the main flow below.
        got.append(signum)
        stop.set()
        for proc in child:
            if proc.poll() is None:
                proc.send_signal(signum)

    old = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    rc = 0
    try:
        try:
            cols = cell.set_up()
        except SettingRefused as exc:
            print(f"ERROR: {exc}", flush=True)
            return 2
        try:
            print("applied " + json.dumps(cols, sort_keys=True), flush=True)
            if args.cmd:
                if not stop.is_set():
                    child.append(subprocess.Popen(args.cmd))
                    rc = child[0].wait()
            else:
                stop.wait()
        finally:
            try:
                print("restored " + json.dumps(cell.tear_down(), sort_keys=True), flush=True)
            except SettingRefused as exc:
                print(f"ERROR: {exc}", flush=True)
                rc = rc or 3
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
    return 128 + got[0] if got and rc in (0, -got[0]) else rc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tuned swap settings of the density harness")
    sub = ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("list", help="print every setting, its files, kernel release and right")
    roots = argparse.ArgumentParser(add_help=False)
    roots.add_argument("--journal", required=True, help="file that holds the old values during a cell")
    roots.add_argument("--root", default="", help="folder with sys/ and proc/ in place of the real ones")
    roots.add_argument("--sys-root", default="")
    roots.add_argument("--proc-root", default="")
    sub.add_parser("restore", parents=[roots], help="put back what a killed cell left in its journal")
    run = sub.add_parser("run", parents=[roots],
                         help="apply a setting, run the command after -- (or wait for a signal), restore")
    run.add_argument("--setting", required=True, choices=tuple(SETTINGS))
    run.add_argument("--cgroup-dir", default=None)
    run.add_argument("--memory-max-mb", type=int, default=0)
    run.add_argument("--data-dir", default=None)
    run.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    if args.verb == "list":
        print(describe())
        return 0
    if args.verb == "restore":
        sys_root = args.sys_root or (str(Path(args.root) / "sys") if args.root else "/sys")
        proc_root = args.proc_root or (str(Path(args.root) / "proc") if args.root else "/proc")
        try:
            names = restore_journal(args.journal, sys_root, proc_root)
        except SettingRefused as exc:
            print(f"ERROR: {exc}", flush=True)
            return 3
        print("restored: " + (", ".join(names) if names else "nothing to restore"), flush=True)
        return 0
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
