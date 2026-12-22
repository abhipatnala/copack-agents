"""Helpers for the memory-density harness (benchmarks/density_stress.py).

Everything here is plain Python with no Firecracker or cgroup dependency, so the
unit tests in tests/test_mem_harness_*.py run on a host without KVM.
"""

from __future__ import annotations

import contextlib
import csv
import datetime
import errno
import hashlib
import importlib.util
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from copack_agents import leak_check as _leak, provenance as _prov

# Milestones of the original ramp, then every 128 VMs up to 3,968. A run to the
# limit has its last row at 4,095.
MILESTONES = (
    8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024,
    1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
    *range(2176, 4096, 128),
)
# 4,095 agents is the size of the coordinator's phase table (ids 1 to 4,095).
MAX_VMS_LIMIT = 4095

_SWAP_IN_MODE = re.compile(r"swap_(\d+)g")


# Every mode name the harness accepts. A name outside this pattern is refused
# before any VM starts, so a typing error cannot run another mode under its label.
MODE_RE = re.compile(
    r"S[0-9]*_(noswap|swap(_[1-9][0-9]*g)?)_(golden|unique)"  # a swap size is 1 GiB or more
    r"|V2_(file|uffd|smart_uffd|fullsnap|keepalive|teardown)_noswap"
)


def check_mode(mode: str) -> str:
    """A built-in mode name, or the name of a registered mode (see ModeHooks)."""
    base_mode(mode)  # raises for any other name
    return mode


# What ended a run: one closed list, shared by every harness.
END_CAUSES = (
    "target_reached", "oom_kill", "admission_timeout", "rpc_timeout", "step_timeout",
    "ttft_limit", "sweep_failed", "disk_full", "harness_error",
)
# A run that ends on one of these exits with a code that is not 0.
FAILED_END_CAUSES = ("harness_error", "sweep_failed")
# Functions whose timeout is a guest call's timeout, not a step of the harness.
_RPC_FUNCS = frozenset({"vsock_rpc", "_recv_line", "run_guest_cmd", "_rpc"})
# The C library's texts for ENOSPC and EDQUOT, and the kernel's error name.
_DISK_FULL_TEXTS = ("No space left on device", "Disk quota exceeded", "ENOSPC")


class DiskFull(RuntimeError):
    """The run's disk has no room for what the mode keeps."""


def classify_end(exc: BaseException | None, oom_kills: int = 0) -> str:
    """Name the end of a run from the error that stopped it.

    An OOM kill wins over any error seen with it: a launch that fails in the
    wave of an OOM kill failed because of the kill.
    """
    if oom_kills > 0:
        return "oom_kill"
    if exc is None:
        return "target_reached"
    text = str(exc)
    if isinstance(exc, DiskFull) or (isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT)):
        return "disk_full"
    # A helper or Firecracker reports a full disk as text (its stderr, a 400 reply).
    if any(msg in text for msg in _DISK_FULL_TEXTS):
        return "disk_full"
    if type(exc).__name__ == "AdmissionTimeoutError":
        return "admission_timeout"
    if type(exc).__name__ == "LedgerMismatch" or "VERIFY failed" in text:
        return "sweep_failed"
    if isinstance(exc, TimeoutError):
        frames = {fr.name for fr in traceback.extract_tb(exc.__traceback__)}
        return "rpc_timeout" if frames & _RPC_FUNCS else "step_timeout"
    return "harness_error"


def swap_is_full(swap_max_mb: float, swap_peak_mb: float, swap_events: dict[str, int]) -> int:
    """1 when the cgroup met its swap limit or the host ran out of swap, else 0."""
    if swap_max_mb <= 0:
        return 0
    if swap_events.get("max", 0) > 0 or swap_events.get("fail", 0) > 0:
        return 1
    return 1 if swap_peak_mb >= swap_max_mb * 0.995 else 0


def retry_first_request(call: Callable[[], Any], deadline: float, proc: Any = None,
                        sleep_s: float = 0.02) -> Any:
    """Run the first API request to a new VM until it connects or `deadline` passes.

    A unix socket refuses a connect between the server's bind and its listen,
    and its file can be missing for a moment. On a slow or throttled host that
    gap is long. `deadline` is a time.monotonic() value. A VM process that has
    exited ends the wait at once.
    """
    while True:
        try:
            return call()
        except (ConnectionRefusedError, FileNotFoundError):
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"VM process exited ({proc.returncode}) before its API answered") from None
            if time.monotonic() >= deadline:
                raise
            time.sleep(sleep_s)


def swap_mb_for_mode(mode: str, swap_gb: int = 0) -> int:
    """Return memory.swap.max in MiB for a density mode.

    A mode with "noswap" in its name has no swap, whatever `swap_gb` says.
    A mode named "swap_<N>g" gets N GiB, as the two original modes did
    (swap_8g, swap_32g). `swap_gb` above 0 replaces the size in the name.
    A swap mode without a size in its name (for example "S_swap_golden")
    needs `swap_gb`.
    """
    mode = base_mode(mode)  # a registered mode has the swap of the built-in mode it runs on
    if swap_gb < 0:
        raise ValueError(f"swap size cannot be negative: {swap_gb}")
    if "noswap" in mode:
        return 0
    named = _SWAP_IN_MODE.search(mode)
    if named:
        return (swap_gb if swap_gb > 0 else int(named.group(1))) * 1024
    if "swap" in mode:
        if swap_gb <= 0:
            raise ValueError(f"mode {mode!r} names no swap size: pass --swap-gb")
        return swap_gb * 1024
    return 0


def percentile(vals: list[float], p: float) -> float:
    """Nearest-rank percentile, the same rule as density_stress.percentile."""
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


class StepTimes:
    """The wake split, the freeze cost and the bytes per freeze, in ms and bytes.

    fork: a cold start from the golden snapshot (CoPack) or a launch (baseline),
    up to the guest's PING reply. thaw: a restore of a frozen VM up to PING.
    admit_wait: time a wake waited for admission. rewake_verify: from the start of
    a re-wake to the guest's verified reply, so it includes fault-in of the pages
    the check reads. freeze: from the pause to the committed snapshot.
    """

    NAMES = ("fork", "thaw", "admit_wait", "rewake_verify", "freeze")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ms: dict[str, list[float]] = {n: [] for n in self.NAMES}
        self.freeze_bytes: list[int] = []
        self._rewake_seen = 0  # re-wakes that an earlier row's window has reported

    def rewake_window_columns(self) -> dict[str, object]:
        """The re-wakes since the row before this one: their count, p50, p95 and
        largest time in ms. Each call starts a new window.

        The times are those of `rewake_verify`. Only a re-wake of a VM that was
        launched before adds to that list, so no launch time is in these columns
        (the old `wake_*_ms` columns mix both). A window with no re-wake has
        empty cells, not 0: it says nothing about the re-wake time.
        """
        with self._lock:
            all_ms = self.ms["rewake_verify"]
            win = all_ms[self._rewake_seen:]
            self._rewake_seen = len(all_ms)
            total = len(all_ms)
        if not win:
            return {"rewake_n": total, "rewake_win_n": 0, "rewake_win_p50_ms": "",
                    "rewake_win_p95_ms": "", "rewake_win_max_ms": ""}
        return {
            "rewake_n": total,
            "rewake_win_n": len(win),
            "rewake_win_p50_ms": round(percentile(win, 50), 1),
            "rewake_win_p95_ms": round(percentile(win, 95), 1),
            "rewake_win_max_ms": round(max(win), 1),
        }

    def add(self, name: str, ms: float) -> None:
        with self._lock:
            self.ms[name].append(ms)

    def add_freeze(self, ms: float, nbytes: int) -> None:
        with self._lock:
            self.ms["freeze"].append(ms)
            self.freeze_bytes.append(nbytes)

    def columns(self) -> dict[str, float]:
        with self._lock:
            ms = {k: list(v) for k, v in self.ms.items()}
            fbytes = list(self.freeze_bytes)
        out: dict[str, float] = {"forks": len(ms["fork"]), "thaws": len(ms["thaw"])}
        n_frz = len(ms["freeze"])
        frz_s = sum(ms["freeze"]) / 1000.0
        for name in ("fork", "thaw", "admit_wait", "rewake_verify", "freeze"):
            if name == "freeze":
                out["freezes"] = n_frz
            out[f"{name}_p50_ms"] = round(percentile(ms[name], 50), 1)
            out[f"{name}_p95_ms"] = round(percentile(ms[name], 95), 1)
        out["ssd_mb_per_freeze"] = round(sum(fbytes) / MIB / n_frz, 2) if n_frz else 0.0
        out["freeze_mb_s"] = round(sum(fbytes) / MIB / frz_s, 1) if frz_s > 0 else 0.0
        return out


STEP_COLUMNS = [
    "forks", "thaws", "fork_p50_ms", "fork_p95_ms", "thaw_p50_ms", "thaw_p95_ms",
    "admit_wait_p50_ms", "admit_wait_p95_ms", "rewake_verify_p50_ms", "rewake_verify_p95_ms",
    "freezes", "freeze_p50_ms", "freeze_p95_ms", "ssd_mb_per_freeze", "freeze_mb_s",
]


def check_max_vms(max_vms: int) -> int:
    if not 1 <= max_vms <= MAX_VMS_LIMIT:
        raise ValueError(f"--max-vms must be 1 to {MAX_VMS_LIMIT}, got {max_vms}")
    return max_vms


def host_swap_total_mb(meminfo_text: str) -> float:
    """SwapTotal of /proc/meminfo in MiB (0.0 if the line is missing)."""
    for line in meminfo_text.splitlines():
        if line.startswith("SwapTotal:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def swap_shortfall_mb(swap_mb: int, meminfo_text: str) -> float:
    """How much host swap is missing for a cell that asks for `swap_mb`.

    mkswap keeps one page for its header, so 1 MiB of slack is allowed.
    """
    if swap_mb <= 0:
        return 0.0
    missing = swap_mb - host_swap_total_mb(meminfo_text)
    return missing if missing > 1.0 else 0.0


# --- File-descriptor limit -------------------------------------------------
#
# Firecracker sizes its descriptor table to the soft limit it inherits, and
# that table is kernel memory charged to the sandbox cgroup. So the limit is
# part of the cell and goes into every row.


def current_fd_limit() -> int:
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def check_fd_limit(fd_limit: int) -> None:
    """Refuse a --fd-limit that `set_fd_limit` could not set. Changes nothing.
    0 (or less) keeps the inherited limit and passes."""
    if fd_limit <= 0:
        return
    if fd_limit < 64:
        raise ValueError(f"--fd-limit must be at least 64, got {fd_limit}")
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < fd_limit and os.geteuid() != 0:
        raise RuntimeError(
            f"cannot set the file-descriptor limit to {fd_limit}: the hard limit is {hard} "
            f"and only root can raise it"
        )


def set_fd_limit(fd_limit: int) -> int:
    """Set the soft RLIMIT_NOFILE to exactly `fd_limit` and return it.

    The hard limit is raised only when it is below the request, which needs
    root. A request that cannot be met is an error, not a silent fallback.
    """
    if fd_limit < 64:
        raise ValueError(f"--fd-limit must be at least 64, got {fd_limit}")
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_hard = hard if hard == resource.RLIM_INFINITY or hard >= fd_limit else fd_limit
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (fd_limit, new_hard))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot set the file-descriptor limit to {fd_limit}: {exc}") from exc
    return current_fd_limit()


def check_fc_fd_limit(limit: int, mock: bool = False, proc_root: str | Path = "/proc") -> None:
    """Refuse a --fc-fd-limit that a spawn could not set. Changes nothing.
    0 sets nothing and passes. (Shape.check refuses a value from 1 to 63.)"""
    if limit <= 0 or mock:
        return
    # The kernel refuses a limit above fs.nr_open to every process, root too.
    text = (_read(Path(proc_root) / "sys" / "fs" / "nr_open") or "").strip()
    if not text.isdigit():
        raise RuntimeError("--fc-fd-limit: cannot read the kernel's fs.nr_open (/proc/sys/fs/nr_open)")
    if limit > int(text):
        raise RuntimeError(
            f"--fc-fd-limit {limit} is above the kernel's fs.nr_open of {text}: the kernel refuses "
            f"such a limit, also to root"
        )
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < limit and os.geteuid() != 0:
        raise RuntimeError(
            f"cannot set the file-descriptor limit of a VM process to {limit}: the hard limit "
            f"is {hard} and only root can raise it"
        )
    if shutil.which("prlimit") is None:
        raise RuntimeError("--fc-fd-limit needs the prlimit tool (util-linux), and it is not on the PATH")


def fc_fd_limit_words(limit: int) -> list[str]:
    """The words that go before a VM's spawn command for --fc-fd-limit ([] for 0).

    prlimit sets both limits of that one process, as Firecracker's jailer does
    (src/jailer/src/resource_limits.rs at v1.11.0), and the harness keeps its
    own. Firecracker sizes its descriptor table at its start with
    dup2(0, limit - 1) and goes on when that call fails (resize_fdtable in
    src/firecracker/src/main.rs). The call fails when descriptor 0 is closed,
    so the shell opens descriptor 0 on the null device. Each word runs the
    next with an exec, so the process id stays the one that the spawn returned.
    """
    if limit <= 0:
        return []
    return ["prlimit", f"--nofile={limit}:{limit}", "--", "sh", "-c", 'exec "$@" </dev/null', "sh"]


# --- Results rows and provenance ---------------------------------------------

RESULTS_SCHEMA = "copack-results/1"
SAMPLES_SCHEMA = "copack-density-samples/2"  # 2: every size is in KiB (1 was in bytes)
SIZE_UNIT = "KiB"

# The leak rule and the provenance columns are the shared modules
# (copack_agents/leak_check.py and copack_agents/provenance.py). The names below
# are this harness's names for them, so that its callers and tests keep working.
# No deny pattern is listed here.
LEAK_PATTERNS = list(_leak.GENERIC_LEAK_PATTERNS)
spell_version = _leak.spell_version


FAKE = {"kernel": "0.0.0-test", "host_class": "test", "instance_type": "test.none", "gpu_class": "none"}
FAKE_FC_VERSION = "0.0.0-test"

COMMON_COLUMNS = (
    "schema", "run_id", "experiment_id", "harness", "commit", "dirty", "patch_sha",
    "harness_version", "server", "server_version", "fc_version", "model", "gpu_class",
    "host_class", "instance_type", "kernel", "seed", "hash_seed", "start_utc", "evict",
    "sched", "io_gate", "admit_order", "sandbox_runtime", "offload", "enforce_eager",
    "fleet_n", "workload_id", "workload_sha", "cell_extra",
)


def env_switch(name: str, default: str) -> bool:
    """An on-off switch of the environment: only 0 or 1; unset or empty is the default."""
    return _leak.on_off(name, default)


def provenance_is_fake() -> bool:
    return env_switch("COPACK_PROVENANCE_FAKE", "0")


# What replaces a free-text value that still matches a pattern after sanitizing.
REDACTED = _leak.REDACTED


def leak_patterns() -> list[Any]:
    """The shared deny patterns, with those of COPACK_LEAK_PATTERNS_FILE. A file that is set
    and cannot be read stops the run here."""
    return _leak.load_leak_patterns()


def leak_check(obj: Any, patterns: Any = None, where: str = "row") -> None:
    """Raise ValueError if any value in `obj` breaks the shared leak rule.

    `obj` can be nested: a value is a string, a number, a bool or null, or a
    list or an object of them. A number is checked as the text the file holds.
    """
    _leak.check_tree(obj, patterns, where)


round_decimals = _leak.trim_numbers


def leak_check_diff(diff: str) -> None:
    """Check a saved diff with the shared rule: its added lines and the names of its files."""
    _leak.check_diff(diff)


def check_patterns_file(experiment_id: str) -> None:
    """Only DRY and OLD go on without COPACK_LEAK_PATTERNS_FILE; an empty file is valid.

    The shared module prints its one warning line to stderr. This harness sends it
    through its own console (sys.stdout), which survives a terminal that has gone.
    """
    with contextlib.redirect_stderr(sys.stdout):
        _leak.require_patterns_file(experiment_id)


sanitize_error = _leak.sanitize_error
safe_text = _leak.free_text
SourceState = _prov.SourceState


def source_state(repo_dir: str | Path) -> SourceState:
    """The commit and patch hash of the running tree, from the shared provenance module.

    Route 1 is git in `repo_dir`. Route 2 is COPACK_COMMIT and COPACK_PATCH_SHA,
    which a kit fills from its manifest when it ships a tree without .git. The
    harness refuses to start only when both routes fail, or when both exist
    and differ. The error is a RuntimeError, as this harness's callers expect.
    """
    try:
        return _prov.source_state(repo_dir)
    except _prov.ProvenanceError as exc:
        raise RuntimeError(f"{exc} (or pass --runs-dir '' to write no contract rows)") from None


def file_sha16(path: str | Path) -> str:
    """First 16 hex of the SHA-256 of a file's bytes ("" if it cannot be read)."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()[:16]


def tree_bytes(root: str | Path) -> int:
    """Disk space of the files under `root` (st_blocks, so a sparse file counts
    what it holds). A file that goes away during the walk is skipped."""
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_blocks * 512
            except OSError:
                pass
    return total


def free_bytes(path: str | Path) -> int:
    """Free space of the file system that holds `path`."""
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def stale_cgroups(root: str | Path, prefix: str = "bench_") -> tuple[list[str], list[str]]:
    """Cgroups an earlier run of this harness left under `root`.

    Returns (busy, empty): names with a process inside, and names with none.
    """
    busy: list[str] = []
    empty: list[str] = []
    try:
        entries = sorted(p for p in Path(root).iterdir() if p.is_dir() and p.name.startswith(prefix))
    except OSError:
        return busy, empty
    for p in entries:
        (busy if procs_in_tree(p) else empty).append(p.name)
    return busy, empty


def procs_in_tree(cg_dir: str | Path) -> int:
    """Processes in a cgroup and in the cgroups under it. A mode can give each
    VM its own child cgroup, and then the parent's own cgroup.procs is empty."""
    cg = Path(cg_dir)
    total = len((_read(cg / "cgroup.procs") or "").split())
    try:
        children = [p for p in cg.iterdir() if p.is_dir()]
    except OSError:
        children = []
    return total + sum(procs_in_tree(child) for child in children)


def remove_cgroup_tree(cg_dir: str | Path) -> bool:
    """Remove a cgroup folder and the child cgroups under it, the deepest first.
    True when the folder is gone. The kernel removes only a cgroup with no
    process, so a folder that still holds one stays, and so does its parent."""
    cg = Path(cg_dir)
    try:
        children = [p for p in cg.iterdir() if p.is_dir()]
    except OSError:
        children = []
    for child in children:
        remove_cgroup_tree(child)
    try:
        cg.rmdir()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def clear_stale_cgroups(root: str | Path, policy: str = "refuse", dry: bool = False) -> list[str]:
    """Refuse or clean the cgroups an earlier run left. Returns the names removed.

    An empty cgroup is removed. One with processes stops the start under
    `refuse`; under `clean` its processes are killed through cgroup.kill first.
    With `dry` the check is made and nothing is killed or removed: the names
    a run would remove come back.
    """
    busy, empty = stale_cgroups(root)
    if busy and policy != "clean":
        raise RuntimeError(
            f"{len(busy)} cgroup(s) of an earlier run still hold processes ({', '.join(busy[:3])}"
            f"{' ...' if len(busy) > 3 else ''}): stop them, or pass --stale-cgroups clean"
        )
    if dry:
        return busy + empty
    removed: list[str] = []
    for name in busy:
        try:
            (Path(root) / name / "cgroup.kill").write_text("1\n", encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"cannot kill the processes of cgroup {name}: {type(exc).__name__}") from None
    deadline = time.monotonic() + 10.0
    for name in busy + empty:
        path = Path(root) / name
        while True:
            if remove_cgroup_tree(path):
                removed.append(name)
                break
            if name in empty or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
    left = [name for name in busy if name not in removed]
    if left:
        raise RuntimeError(f"{len(left)} cgroup(s) of an earlier run could not be removed ({left[0]})")
    return removed


def firecracker_version(firecracker_bin: str) -> str:
    """Version number of the Firecracker binary, or "" if it cannot be read."""
    if provenance_is_fake():
        return FAKE_FC_VERSION
    try:
        out = subprocess.run(
            [firecracker_bin, "--version"], capture_output=True, text=True, check=False, timeout=10.0
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = re.search(r"v?(\d+\.\d+\.\d+)", out)
    return found.group(1) if found else ""


def utc_now(millis: bool = False) -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    if millis:
        return now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def cell_extra_text(extra: dict[str, object]) -> str:
    # A decimal becomes text here, so it gets its 6 places here.
    extra = round_decimals(extra)
    for key, val in extra.items():
        if not re.fullmatch(r"[a-z0-9_]+", key) or re.search(r"[;=,]", str(val)):
            raise ValueError(f"bad cell_extra entry {key}={val}")
    return ";".join(f"{k}={extra[k]}" for k in sorted(extra))


def provenance(
    harness: str,
    seed: int,
    cell: dict[str, object],
    *,
    commit: str,
    diff: str,
    harness_version: str,
    server: str = "none",
    server_version: str = "",
    fc_version: str = "",
    model: str = "",
    patch_sha: str | None = None,
) -> dict[str, object]:
    """Return the 30 common columns in contract order. `cell` holds the cell fields.

    `patch_sha` is given when the tree has no .git and the hash comes from the
    environment; if it is None the hash is computed from `diff`.
    """
    extra = cell.get("cell_extra", {})
    assert isinstance(extra, dict)
    if patch_sha is None:
        patch_sha = hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16] if diff else ""
    # The shared module builds and checks the row. This harness gives it the source
    # state that it read at its start, and its decimals with at most 6 places.
    state = _prov.SourceState(commit, patch_sha, diff, "git")
    # This harness's own block option wins over COPACK_BLOCK. Its 0 means "no block given".
    block = extra.get("block")
    with contextlib.redirect_stderr(sys.stdout):  # the warning line goes through this harness's console
        return _prov.provenance(
            harness, seed, {**cell, "cell_extra": round_decimals(extra)},
            server=server, server_version=server_version, fc_version=spell_version(fc_version),
            model=model, harness_version=harness_version, state=state,
            block=block if isinstance(block, int) and block >= 1 else None,
        )


def new_run_id(harness: str) -> str:
    return f"{harness}-{uuid.uuid4().hex[:16]}"


# Columns the density CSV gets after the 23 it had. Order is fixed: add at the end.
DENSITY_NEW_COLUMNS = [
    "run_id", "seed", "fd_limit", "swap_max_mb", "host_swap_total_mb",
    "frozen_vms", "peak_live_vms",
    # From the whole memory.stat of the sandbox cgroup (the samples file has every field).
    "swap_cur_mb", "anon_mb", "file_mb", "sec_pagetables_mb", "kernel_stack_mb", "percpu_mb",
    "vmalloc_mb", "slab_reclaimable_mb", "slab_unreclaimable_mb", "sock_mb", "zswap_mb",
    "zswapped_mb",
    # The final integrity sweep (zeros until it has run, and in sample mode).
    "sweep_total", "sweep_ok", "sweep_mismatch", "sweep_dead", "sweep_error",
    # The wake split, freeze cost and SSD bytes per freeze (StepTimes).
    "forks", "thaws", "fork_p50_ms", "fork_p95_ms", "thaw_p50_ms", "thaw_p95_ms",
    "admit_wait_p50_ms", "admit_wait_p95_ms", "rewake_verify_p50_ms", "rewake_verify_p95_ms",
    "freezes", "freeze_p50_ms", "freeze_p95_ms", "ssd_mb_per_freeze", "freeze_mb_s",
    # How idle VMs are parked (live, copack, fullsnap, keepalive,
    # teardown), parked VMs whose process stays, and wakes that redid turn 1.
    "park_style", "parked_alive", "rebuilds",
    # Per-cgroup tuning and the host settings at the start of the run.
    "memory_high_mb", "zswap_max_mb", "zswap_enabled", "zswap_compressor", "lru_gen_enabled",
    "swappiness", "thp_enabled",
    # The proactive reclaim loop (zeros when off).
    "reclaim_mode", "reclaim_writes", "reclaim_errors", "reclaim_asked_mb",
    # Where the golden file's page cache is charged: sandbox (old) or host.
    "golden_cache", "golden_pin_rss_mb",
    # Why the run ended (END_CAUSES), and whether swap was full at the end.
    "end_cause", "swap_full",
    # The cell's block number, the golden snapshot's hash, and what the ledger
    # compared: none, gen (C guest), digest or count (Python guest).
    "block", "golden_sha", "ledger_check",
    # Kernel memory of the sandbox cgroup without its zswap pool.
    "kernel_nozswap_mb",
    # disk_delta_gb counts the run's own snapshot files and not the golden snapshot,
    # which is here. The three dev_ columns are device-wide: other work on the
    # same device counts in them (ssd_read_gb and ssd_write_gb are device-wide too).
    "golden_disk_gb", "dev_used_delta_gb", "dev_read_gb", "dev_write_gb",
    # Freezes that failed (the VM was resumed, rolled back or lost), those of them
    # that the coordinator rolled back to the last whole snapshot, and page-cache
    # drops that failed after a whole Full snapshot. Zeros for an unscheduled baseline.
    "freeze_failures", "freeze_rollbacks", "cache_drop_failures",
    # The coordinator's counters for the two cases that the admission reserve cannot hold
    # back: a VM let in above the rule because the fleet was empty, and a tool start of a
    # live VM whose margin did not fit. Zeros for an unscheduled baseline.
    "admission_escapes", "margin_overruns",
    # The density: the largest count, in waves, at which every launch and every
    # re-wake so far had answered and verified and no OOM kill had been found.
    "density",
    # The stall rule: the window in seconds, and the limit the cgroup sat at when
    # a run ended on a stall (memory.max or memory.high; empty for every other end).
    "stall_s", "stall_limit",
    # Re-wake times only, for the re-wakes since the row before (StepTimes).
    "rewake_n", "rewake_win_n", "rewake_win_p50_ms", "rewake_win_p95_ms", "rewake_win_max_ms",
    # The shape of the cell's VMs (Shape), how they start (cold or from the golden
    # snapshot), and the huge pages in use since the first sample.
    "guest_mem_mb", "guest_heap_mb", "vcpus", "page_size", "track_dirty", "net_device", "touch",
    "boot", "hugepages_used", "thp_kb",
]


def _inside(path: Path, top: Path) -> bool:
    return path == top or top in path.parents


def raw_root(repo_dir: str | Path, runs_dir: str = "") -> Path:
    """The raw-log root: COPACK_RAW_DIR, default `raw` at the repo root.

    A run's raw logs go to <root>/runs/<experiment id>/. The root may not be
    results/ or lie inside it, nor inside the runs folder: raw logs are not
    checked, so they must stay out of every checked tree.
    """
    inside = "COPACK_RAW_DIR lies inside a results folder: raw logs must stay out of it"
    repo = Path(repo_dir).resolve()
    # The shared helper gives <root>/runs/<id> with every link followed, and refuses a results folder.
    try:
        root = _prov.raw_dir("DRY", repo).parent.parent
    except _prov.ProvenanceError:
        raise ValueError(inside) from None
    if runs_dir:
        # This harness's own rule: the runs folder is a checked tree too, wherever it is.
        runs = Path(runs_dir).resolve()
        if _inside(root, runs) or _inside(root / "runs", runs):
            raise ValueError(inside)
    return root


class RunsWriter:
    """Writes contract rows under <runs_dir>/<experiment_id>/ as JSON lines.

    A disabled writer (runs_dir == "") writes no contract file: that is the
    behaviour of the harness before it had provenance.

    Raw logs (console output, rescued rows) go to `raw_dir`, which is
    <raw root>/runs/<experiment id>/ outside results/ (see raw_root). They are
    not checked and are never committed.
    """

    def __init__(self, runs_dir: str, experiment_id: str, raw_dir: str | Path | None = None) -> None:
        self.enabled = bool(runs_dir)
        self.dir = Path(runs_dir) / experiment_id if runs_dir else Path(".")
        self.raw_dir = Path(raw_dir) if raw_dir is not None else Path("raw") / "runs" / experiment_id
        self.rescued = 0
        self._lock = threading.Lock()

    def append(self, file_name: str, obj: dict[str, Any]) -> None:
        """Check `obj` for leaks, then append it as one line. Raises before it writes."""
        if not self.enabled:
            return
        obj = round_decimals(obj)
        leak_check(obj, where=file_name)
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / file_name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def rescue(self, file_name: str, obj: Any, why: str) -> Path:
        """Save something that could not go into a results file as one JSON file
        in the raw folder. The run must then exit with a code that is not 0."""
        with self._lock:
            self.rescued += 1
            n = self.rescued
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        path = self.raw_dir / f"rescued-{utc_now().replace(':', '')}-{os.getpid()}-{n}.json"
        path.write_text(json.dumps({"file": file_name, "why": why, "row": obj}, default=str),
                        encoding="utf-8")
        print(f"ERROR: a row of {file_name} was refused ({why}); it is saved in the raw folder "
              f"as {path.name}", flush=True)
        return path

    def append_or_rescue(self, file_name: str, obj: dict[str, Any]) -> bool:
        """`append`, but a refused or unwritable row goes to the raw folder."""
        try:
            self.append(file_name, obj)
            return True
        except (ValueError, OSError) as exc:
            self.rescue(file_name, obj, str(exc))
            return False

    def save_patch(self, patch_sha: str, diff: str) -> None:
        """A dirty run keeps its diff beside its results. The diff is checked on
        its added lines first, and a match raises before anything is written."""
        if not self.enabled or not diff:
            return
        leak_check_diff(diff)
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"patch-{patch_sha}.diff"
        if not path.exists():
            path.write_text(diff, encoding="utf-8")


class ConsoleTee:
    """A stdout that also writes every line to a raw log file."""

    def __init__(self, stream: Any, log_path: Path | None = None) -> None:
        self._stream = stream
        self._log: Any = None
        self.stream_lost = False
        if log_path is not None:
            self.open_log(log_path)

    def open_log(self, log_path: Path) -> None:
        """Start the raw log. Until then only the stream gets the lines (the
        checks before a run write no file)."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log_path.open("a", encoding="utf-8")

    # A terminal that has gone (a closed pipe, a hang-up) must not stop the run:
    # the raw log keeps every line, and the stream is left alone from then on.

    def write(self, text: str) -> int:
        if self._log is not None:
            self._log.write(text)
        if not self.stream_lost:
            try:
                return self._stream.write(text)
            except (OSError, ValueError):
                self.stream_lost = True
        return len(text)

    def flush(self) -> None:
        if self._log is not None:
            self._log.flush()
        if not self.stream_lost:
            try:
                self._stream.flush()
            except (OSError, ValueError):
                self.stream_lost = True

    def close(self) -> None:
        if self._log is not None:
            self._log.close()


def check_csv_header(path: Path, fieldnames: list[str]) -> list[str] | None:
    """The header of an existing results CSV (None if there is no file or it is
    empty). A file with another header raises. Nothing is written."""
    leak_check(fieldnames, where="csv header")
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open(newline="", encoding="utf-8") as f:
        old_header = next(csv.reader(f), None)
    if old_header != fieldnames:
        raise ValueError(
            f"{path.name} exists with another header ({len(old_header or [])} columns, "
            f"this run has {len(fieldnames)}): move it away or name another --out-csv"
        )
    return old_header


class CheckedCsv:
    """A results CSV that is appended to and never emptied.

    A new file gets the header. An existing file must have exactly this header,
    or the run stops. Every row passes the leak check; a refused
    row goes to the raw folder through `runs.rescue`.
    """

    def __init__(self, path: Path, fieldnames: list[str], runs: RunsWriter) -> None:
        self.path = path
        self.fieldnames = fieldnames
        self.runs = runs
        old_header = check_csv_header(path, fieldnames)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._f, fieldnames=fieldnames, extrasaction="ignore")
        if old_header is None:
            self._writer.writeheader()
            self._f.flush()

    def writerow(self, row: dict[str, Any]) -> bool:
        cells = round_decimals({k: row.get(k, "") for k in self.fieldnames})
        try:
            leak_check(cells, where=self.path.name)
            self._writer.writerow(cells)
            self._f.flush()
            return True
        except (ValueError, OSError) as exc:
            self.runs.rescue(self.path.name, cells, str(exc))
            return False

    def close(self) -> None:
        self._f.close()


def write_summary(path: Path, prior: list[Any], rows: list[dict[str, Any]], runs: RunsWriter) -> bool:
    """Write the summary file: the rows of earlier runs, then this run's. The new
    rows pass the leak check first; if they are refused they go to the raw folder
    and the file is left as it was."""
    rows = round_decimals(rows)
    try:
        leak_check(rows, where=path.name)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(prior + rows, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except (ValueError, OSError) as exc:
        runs.rescue(path.name, rows, str(exc))
        return False


def read_summary(path: Path) -> list[Any]:
    """The rows an earlier run left in the summary file ([] if there is none).
    A file that is not a JSON list stops the run before it starts anything."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        prior = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        prior = None
    if not isinstance(prior, list):
        raise ValueError(f"{path.name} exists and is not a list of rows: move it away")
    return prior


# --- Memory samples: the whole memory.stat, /proc/meminfo, KVM slab caches ---
#
# One sample is the state of the sandbox cgroup and of the host at one sampling
# step.

VMSTAT_KEYS = (
    "pswpin", "pswpout", "oom_kill", "pgscan_direct", "pgsteal_direct", "pgscan_kswapd",
    "pgsteal_kswapd", "zswpin", "zswpout", "zswpwb", "pgmajfault",
)
KVM_SLAB_RE = re.compile(r"^(kvm\S*|x86_emulator|x86_fpu|vmx\S*|pte_list_desc|mmu_\S*|irqfd\S*|eventfd\S*)\s")
MIB = 1024.0 * 1024.0

# CSV columns filled from memory.stat (name in the CSV, field in memory.stat).
MEMSTAT_CSV_COLUMNS = (
    ("anon_mb", "anon"), ("file_mb", "file"), ("sec_pagetables_mb", "sec_pagetables"),
    ("kernel_stack_mb", "kernel_stack"), ("percpu_mb", "percpu"), ("vmalloc_mb", "vmalloc"),
    ("slab_reclaimable_mb", "slab_reclaimable"), ("slab_unreclaimable_mb", "slab_unreclaimable"),
    ("sock_mb", "sock"), ("zswap_mb", "zswap"), ("zswapped_mb", "zswapped"),
)


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    """An integer file of cgroup v2; "max" reads as -1, a missing file as None."""
    txt = _read(path)
    if txt is None:
        return None
    txt = txt.strip()
    if txt == "max":
        return -1
    try:
        return int(txt)
    except ValueError:
        return None


def parse_memory_stat(text: str) -> tuple[dict[str, int], list[str]]:
    """Every "name value" line of a flat keyed file, whatever the names are.

    Returns the fields and the names of the lines that hold no integer. No
    field name is known to the code, so a newer kernel's fields come through.
    """
    fields: dict[str, int] = {}
    unparsed: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) == 2:
            try:
                fields[parts[0]] = int(parts[1])
                continue
            except ValueError:
                pass
        unparsed.append(parts[0])
    return fields, unparsed


def parse_meminfo(text: str) -> dict[str, int]:
    """Every line of /proc/meminfo: "<Name>_kb" for sizes, "<Name>" for counts."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        vals = rest.split()
        if not name or not vals:
            continue
        try:
            num = int(vals[0])
        except ValueError:
            continue
        out[f"{name}_kb" if len(vals) > 1 and vals[1] == "kB" else name] = num
    return out


def parse_pressure(text: str) -> dict[str, dict[str, float]]:
    """memory.pressure as numbers: {"some": {"avg10": .., "total": ..}, "full": {..}}."""
    out: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        vals: dict[str, float] = {}
        for tok in parts[1:]:
            key, sep, val = tok.partition("=")
            if sep:
                try:
                    vals[key] = float(val)
                except ValueError:
                    pass
        out[parts[0]] = vals
    return out


def parse_kvm_slabs(text: str) -> dict[str, dict[str, int]]:
    """The KVM-related caches of /proc/slabinfo (readable by root only).

    `kb` is the cache's size in KiB: objects times object size, rounded down.
    """
    out: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        if not KVM_SLAB_RE.match(line):
            continue
        f = line.split()
        try:
            # name active_objs num_objs objsize objperslab pagesperslab
            out[f[0]] = {
                "active_objs": int(f[1]), "num_objs": int(f[2]),
                "kb": int(f[2]) * int(f[3]) // 1024,
            }
        except (IndexError, ValueError):
            continue
    return out


# The memory.stat fields that are sizes. The kernel gives them in bytes.
MEMSTAT_SIZE_KEYS = frozenset({
    "anon", "file", "kernel", "kernel_stack", "pagetables", "sec_pagetables", "percpu", "sock",
    "vmalloc", "shmem", "zswap", "zswapped", "file_mapped", "file_dirty", "file_writeback",
    "swapcached", "anon_thp", "file_thp", "shmem_thp", "inactive_anon", "active_anon",
    "inactive_file", "active_file", "unevictable", "slab_reclaimable", "slab_unreclaimable",
    "slab", "hugetlb",
})
# The memory.stat fields that are event counts.
MEMSTAT_COUNT_RE = re.compile(
    r"workingset_[a-z_]+|pg[a-z_]+|pswp(in|out)|swp(in|out)_zero|zswp(in|out|wb)|thp_[a-z_]+|numa_[a-z_]+"
)


def kib(value: int | None) -> int | None:
    """A byte count as a whole number of KiB, rounded down. A limit that is not
    set (-1) and a missing file (None) stay as they are."""
    if value is None or value < 0:
        return value
    return value // 1024


def memory_stat_in_kib(fields: dict[str, int]) -> tuple[dict[str, int], list[str]]:
    """memory.stat for a results file: sizes in KiB, event counts as they are.

    A field that is neither a known size nor a known count is not written as
    either: its name is returned in the second value, for `stat_unparsed`.
    A results file must hold no byte count, and the unit of an unknown field
    is not known.
    """
    out: dict[str, int] = {}
    unknown: list[str] = []
    for name, value in fields.items():
        if name in MEMSTAT_SIZE_KEYS:
            out[name] = value // 1024
        elif MEMSTAT_COUNT_RE.fullmatch(name):
            out[name] = value
        else:
            unknown.append(name)
    return out, unknown


def sample_cgroup(cg_dir: str | Path, proc_root: str | Path = "/proc") -> dict[str, Any]:
    """One memory sample of a cgroup v2 folder and of the host.

    Every size is a whole number of KiB (`size_unit`): the kernel's byte count
    divided by 1024 and rounded down. A limit that is not set is -1. Event
    counts are counts. A file that is missing gives None (or an empty object),
    so the mock runtime and old kernels still produce a sample.
    """
    cg = Path(cg_dir)
    proc = Path(proc_root)
    raw_stat, unparsed = parse_memory_stat(_read(cg / "memory.stat") or "")
    stat, unknown = memory_stat_in_kib(raw_stat)
    vm_all, _ = parse_memory_stat(_read(proc / "vmstat") or "")
    return {
        "size_unit": SIZE_UNIT,
        "t": utc_now(millis=True),
        "cg": cg.name,
        "procs": procs_in_tree(cg),  # with the VMs' own child cgroups, if a mode made them
        "memory_current": kib(_read_int(cg / "memory.current")),
        "memory_peak": kib(_read_int(cg / "memory.peak")),
        "memory_max": kib(_read_int(cg / "memory.max")),
        "memory_high": kib(_read_int(cg / "memory.high")),
        "swap_current": kib(_read_int(cg / "memory.swap.current")),
        "swap_peak": kib(_read_int(cg / "memory.swap.peak")),
        "swap_max": kib(_read_int(cg / "memory.swap.max")),
        "zswap_current": kib(_read_int(cg / "memory.zswap.current")),
        "zswap_max": kib(_read_int(cg / "memory.zswap.max")),
        "events": parse_memory_stat(_read(cg / "memory.events") or "")[0],
        "swap_events": parse_memory_stat(_read(cg / "memory.swap.events") or "")[0],
        "stat": stat,
        "stat_unparsed": unparsed + unknown,
        "pressure": parse_pressure(_read(cg / "memory.pressure") or ""),
        "host": {
            "meminfo": parse_meminfo(_read(proc / "meminfo") or ""),
            "vmstat": {k: vm_all[k] for k in VMSTAT_KEYS if k in vm_all},
            "kvm_slabs": parse_kvm_slabs(_read(proc / "slabinfo") or ""),
        },
    }


def memstat_csv_columns(sample: dict[str, Any]) -> dict[str, float]:
    """The fixed CSV columns that come from one sample."""
    stat = sample.get("stat", {})  # sizes in KiB
    row = {col: round(stat.get(fld, 0) / 1024.0, 1) for col, fld in MEMSTAT_CSV_COLUMNS}
    row["swap_cur_mb"] = round(max(0, sample.get("swap_current") or 0) / 1024.0, 1)
    # The zswap pool is kernel memory charged to the cgroup, so a tuned-swap row's
    # kernel figure holds compressed guest pages. This column leaves the pool out.
    row["kernel_nozswap_mb"] = round(max(0, stat.get("kernel", 0) - stat.get("zswap", 0)) / 1024.0, 1)
    return row


def page_check_kind(workload: str, mock: bool) -> str:
    """What a guest's own page check compares, for the row (cell_extra page_check).

    tag_gen: the C guest checks the 40-byte tag at each end of every page it
    wrote and its generation, not the bytes between (csrc/memtouch_vsock.c).
    body: every byte of each written page (the mock guest). sha256: the Python
    guest hashes every stored entry. Pages a guest never wrote are not checked.
    """
    if mock:
        return "body"
    return "tag_gen" if workload == "calib_c" else "sha256"


def check_host_swap(mode: str, swap_mb: int, meminfo_text: str) -> None:
    """Stop when the host has less swap than the cell asks for. Such a run would
    end on an OOM kill with the cgroup's swap not full, and read as another limit."""
    short = swap_shortfall_mb(swap_mb, meminfo_text)
    if short > 0:
        raise ValueError(
            f"mode {mode} asks for {swap_mb} MiB of swap and the host has {short:.0f} MiB less: "
            f"make the swap file first (SWAP_GB=<n> SETUP_STEPS=swap bash scripts/setup_kvm_vm.sh)"
        )


def memstat_row_columns(sample: dict[str, Any]) -> dict[str, int]:
    """Flat columns for the contract row: every known memory.stat field, the
    host's meminfo lines and the KVM slab caches of one sample. A size is
    `memstat_<field>_kb` in KiB; an event count is `memstat_<field>`."""
    row: dict[str, int] = {}
    for name, val in sample.get("stat", {}).items():
        row[column_name(f"memstat_{name}_kb" if name in MEMSTAT_SIZE_KEYS else f"memstat_{name}")] = val
    host = sample.get("host", {})
    for name, val in host.get("meminfo", {}).items():
        row[column_name(f"meminfo_{name}")] = val
    row.update(kvm_slab_columns(host.get("kvm_slabs", {}), "kvmslab"))
    return row


def column_name(text: str) -> str:
    """A name that the results contract takes for a metric column: lower-case letters, digits and _.

    The kernel's own names hold capitals and brackets (`Active(anon)_kb` in
    /proc/meminfo). The analysis refuses a row with such a column name, so
    `meminfo_Active(anon)_kb` is written as `meminfo_active_anon_kb`.
    """
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def kvm_slab_columns(slabs: dict[str, dict[str, int]], prefix: str) -> dict[str, int]:
    row: dict[str, int] = {}
    for name, rec in slabs.items():
        row[column_name(f"{prefix}_{name}_objs")] = rec["num_objs"]
        row[column_name(f"{prefix}_{name}_kb")] = rec["kb"]
    return row


def read_kvm_slabs(proc_root: str | Path = "/proc") -> dict[str, dict[str, int]]:
    return parse_kvm_slabs(_read(Path(proc_root) / "slabinfo") or "")


# --- Host-side integrity ledger ------------------------------------------------
#
# The guests check their own pages against a generation table that lives in the
# same guest memory, so a VM restored from an older frozen state passes its own
# check. The ledger keeps, on the host, what each VM reported right after its
# last change, and every later check must match it.


class LedgerMismatch(RuntimeError):
    """A VM's state after a wake is not the state the host recorded."""


@dataclass
class LedgerEntry:
    numeric_id: int
    gen: int = -1          # calib_c: the guest's generation counter
    ever_dirty: int = -1   # calib_c: pages the guest ever wrote
    entries: int = -1      # py314: stored entries (TURN1 entries plus mutations)
    digest: str = ""       # py314: digest of every stored byte, "" if the guest has no DIGEST
    changes: int = 0       # how many times the host recorded a change


def _kv_fields(reply: str) -> dict[str, str]:
    out = {}
    for tok in reply.split()[1:]:
        key, sep, val = tok.partition("=")
        if sep:
            out[key] = val
    return out


class IntegrityLedger:
    """Expected guest state per VM index, kept on the host."""

    def __init__(self, workload: str) -> None:
        self.workload = workload
        self.entries: dict[int, LedgerEntry] = {}
        self._turn1_entries: dict[int, int] = {}
        self._lock = threading.Lock()

    def record(self, idx: int, numeric_id: int, reply: str, extra: str = "") -> None:
        """Record the state after a change.

        calib_c: `reply` is the TOUCH reply "OK <gen> <ever_dirty>".
        py314: `reply` is the TURN1 or MUTATE reply and `extra` the DIGEST reply.
        """
        with self._lock:
            ent = self.entries.setdefault(idx, LedgerEntry(numeric_id=numeric_id))
            ent.numeric_id = numeric_id
            ent.changes += 1
            parts = reply.split()
            if self.workload == "calib_c":
                if len(parts) < 3 or parts[0] != "OK":
                    raise LedgerMismatch(f"VM {idx}: cannot read the TOUCH reply {reply!r}")
                ent.gen, ent.ever_dirty = int(parts[1]), int(parts[2])
                return
            kv = _kv_fields(reply)
            if "entries" in kv:        # TURN1 starts a new set of entries
                ent.entries = int(kv["entries"])
                self._turn1_entries[idx] = ent.entries
            elif "mut" in kv:          # MUTATE reports the count of mutations so far
                ent.entries = self._turn1_entries.get(idx, 0) + int(kv["mut"])
            dig = _kv_fields(extra)
            ent.digest = dig.get("digest", "") if extra.startswith("OK") else ""

    def mode(self) -> str:
        """What the ledger can compare: gen (C guest: generation and dirty count),
        digest (Python guest with DIGEST) or count (a Python guest image without
        DIGEST: entry counts only)."""
        if self.workload == "calib_c":
            return "gen"
        with self._lock:
            return "digest" if self.entries and all(e.digest for e in self.entries.values()) else "count"

    def check(self, idx: int, verify_reply: str, extra: str = "") -> str:
        """Compare a VM's replies with the ledger. Returns "" or the reason.

        calib_c: `verify_reply` is "OK <checked> <ever_dirty> <agent>" and `extra`
        the STATS reply. py314: "OK verified=<n> aid=<id> ..." and the DIGEST reply.
        """
        with self._lock:
            ent = self.entries.get(idx)
        if ent is None:
            return "no ledger entry"
        if not verify_reply.startswith("OK"):
            return f"guest check failed: {verify_reply[:60]}"
        if self.workload == "calib_c":
            parts = verify_reply.split()
            if len(parts) < 4:
                return f"short VERIFY reply: {verify_reply[:60]}"
            checked, ever, agent = int(parts[1]), int(parts[2]), int(parts[3])
            if agent != ent.numeric_id:
                return f"agent id {agent}, ledger has {ent.numeric_id}"
            if ever != ent.ever_dirty:
                return f"ever-dirty pages {ever}, ledger has {ent.ever_dirty}"
            if parts[0] == "OK" and checked < ent.ever_dirty:
                return f"checked {checked} pages, ledger has {ent.ever_dirty} dirty"
            stats = _kv_fields(extra)
            if "gen" not in stats:
                return f"no generation in the STATS reply: {extra[:60]}"
            if int(stats["gen"]) != ent.gen:
                return f"generation {stats['gen']}, ledger has {ent.gen}"
            return ""
        kv = _kv_fields(verify_reply)
        if int(kv.get("aid", "-1")) != ent.numeric_id:
            return f"agent id {kv.get('aid')}, ledger has {ent.numeric_id}"
        if ent.entries >= 0 and int(kv.get("verified", "-1")) != ent.entries:
            return f"verified {kv.get('verified')} entries, ledger has {ent.entries}"
        if ent.digest:
            got = _kv_fields(extra).get("digest", "")
            if got != ent.digest:
                return f"digest {got[:12]}, ledger has {ent.digest[:12]}"
        return ""


def ledger_record(ledger: IntegrityLedger | None, idx: int, reply: str, rpc: Callable[[str], str]) -> None:
    """After a guest change: store what the guest reports now. `rpc` sends one command."""
    if ledger is None:
        return
    extra = "" if ledger.workload == "calib_c" else rpc(f"DIGEST {idx + 1}")
    ledger.record(idx, idx + 1, reply, extra)


def ledger_check(ledger: IntegrityLedger | None, idx: int, verify_reply: str, rpc: Callable[[str], str]) -> None:
    """After a guest's own check passed: compare with the ledger, raise on a difference."""
    if ledger is None:
        return
    extra = rpc("STATS") if ledger.workload == "calib_c" else rpc(f"DIGEST {idx + 1}")
    reason = ledger.check(idx, verify_reply, extra)
    if reason:
        raise LedgerMismatch(f"ledger mismatch on VM {idx}: {reason}")


SWEEP_RESULTS = ("ok", "mismatch", "dead", "error")
SWEEP_COLUMNS = ["sweep_total", "sweep_ok", "sweep_mismatch", "sweep_dead", "sweep_error"]
LEDGER_SCHEMA = "copack-density-ledger/1"


def classify_sweep_error(exc: BaseException) -> str:
    """Name what went wrong with one VM of the sweep: mismatch, dead or error.

    mismatch: the VM answered and its content is not what the host recorded, or
    its own check failed. dead: the VM has no process or cannot be woken.
    error: anything else (for example a timeout).
    """
    text = str(exc)
    if isinstance(exc, LedgerMismatch) or "VERIFY failed" in text:
        return "mismatch"
    if type(exc).__name__ == "VMDead":
        return "dead"
    for mark in ("exited", "ERROR state", "not running", "Connection refused", "No such file"):
        if mark in text:
            return "dead"
    return "error"


# --- Tuned-swap settings, set per cgroup and recorded per run ------------------


def read_tuning(sys_root: str | Path = "/sys", proc_root: str | Path = "/proc") -> dict[str, str]:
    """The host's swap and reclaim settings, as text: every zswap parameter,
    the MGLRU state, swappiness and the THP mode. A missing file gives ""."""
    sys_p, proc_p = Path(sys_root), Path(proc_root)
    out: dict[str, str] = {}
    zdir = sys_p / "module" / "zswap" / "parameters"
    if zdir.is_dir():
        for p in sorted(zdir.iterdir()):
            out[f"zswap_{p.name}"] = (_read(p) or "").strip()
    out["lru_gen_enabled"] = (_read(sys_p / "kernel" / "mm" / "lru_gen" / "enabled") or "").strip()
    out["swappiness"] = (_read(proc_p / "sys" / "vm" / "swappiness") or "").strip()
    thp = (_read(sys_p / "kernel" / "mm" / "transparent_hugepage" / "enabled") or "").strip()
    sel = re.search(r"\[(\w+)\]", thp)
    out["thp_enabled"] = sel.group(1) if sel else thp
    return out


def apply_cgroup_tuning(cg_dir: str | Path, memory_max_mb: int, memory_high_pct: float,
                        zswap_max_mb: int, write: bool = True) -> dict[str, int]:
    """Write memory.high (a share of memory.max) and memory.zswap.max into a cgroup.

    0 and -1 leave the files as the kernel set them. Returns the values written,
    in MiB (memory_high_mb = 0 and zswap_max_mb = -1 when not set).
    """
    if not 0.0 <= memory_high_pct <= 100.0:
        raise ValueError(f"--memory-high-pct must be 0 to 100, got {memory_high_pct}")
    cg = Path(cg_dir)
    high_mb = int(memory_max_mb * memory_high_pct / 100.0) if memory_high_pct > 0 else 0
    if not write:
        return {"memory_high_mb": high_mb, "zswap_max_mb": zswap_max_mb}
    if high_mb > 0:
        (cg / "memory.high").write_text(f"{high_mb * 1024 * 1024}\n", encoding="utf-8")
    if zswap_max_mb >= 0:
        (cg / "memory.zswap.max").write_text(f"{zswap_max_mb * 1024 * 1024}\n", encoding="utf-8")
    return {"memory_high_mb": high_mb, "zswap_max_mb": zswap_max_mb}


# --- TMO-style proactive reclaim -----------------------------------------------


@dataclass
class ReclaimPolicy:
    """Senpai-like rule: while memory pressure stays under the target, ask the
    kernel to reclaim a small share of the cgroup; above the target, wait."""

    psi_target_avg10: float = 0.1   # percent of time stalled, `some` line
    step_frac: float = 0.005        # share of memory.current per step
    min_step_mb: float = 1.0

    def step_bytes(self, psi_some_avg10: float, current_bytes: int) -> int:
        if current_bytes <= 0 or psi_some_avg10 >= self.psi_target_avg10:
            return 0
        scale = 1.0 - psi_some_avg10 / self.psi_target_avg10
        return max(int(self.min_step_mb * MIB), int(current_bytes * self.step_frac * scale))


class ProactiveReclaimer:
    """Thread that writes memory.reclaim of one cgroup from its memory PSI."""

    def __init__(self, cg_dir: str | Path, policy: ReclaimPolicy, interval_s: float = 1.0) -> None:
        self.cg = Path(cg_dir)
        self.policy = policy
        self.interval_s = interval_s
        self.writes = 0
        self.errors = 0
        self.asked_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def step(self) -> int:
        """One decision and, if any, one write. Returns the bytes asked for."""
        psi = parse_pressure(_read(self.cg / "memory.pressure") or "").get("some", {}).get("avg10", 0.0)
        cur = _read_int(self.cg / "memory.current") or 0
        want = self.policy.step_bytes(psi, cur)
        if want <= 0:
            return 0
        try:
            (self.cg / "memory.reclaim").write_text(f"{want}\n", encoding="utf-8")
        except OSError:
            # EAGAIN when the kernel reclaims less than asked; the next step tries again.
            self.errors += 1
            return 0
        self.writes += 1
        self.asked_bytes += want
        return want

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.step()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="proactive-reclaim", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def columns(self) -> dict[str, float]:
        return {"reclaim_writes": self.writes, "reclaim_errors": self.errors,
                "reclaim_asked_mb": round(self.asked_bytes / MIB, 1)}


# --- The golden file's page cache, charged outside the sandbox cgroup ---------


class GoldenPin:
    """Read the shared golden memory file into the page cache from the harness
    process, and keep it mapped for the whole run.

    Linux charges a page-cache page to the cgroup of the task that first reads
    it. The harness is not in the sandbox cgroup, so the golden pages are then
    charged to the harness's cgroup and not to the sandboxes, and the mapping
    keeps them in memory. Without this, the first VM to fault a page pays for
    it, and that charge depends on the order of launches.
    """

    def __init__(self, path: str | Path) -> None:
        import mmap

        self.path = Path(path)
        self._f = self.path.open("rb")
        size = self.path.stat().st_size
        self._m = mmap.mmap(self._f.fileno(), size, prot=mmap.PROT_READ) if size else None
        if self._m is not None:
            for off in range(0, size, 4096):
                self._m[off]  # fault in, read-only
        self.size = size

    def rss_mb(self, proc_root: str | Path = "/proc") -> float:
        """Resident size of the pinned mapping, from this process's smaps."""
        text = _read(Path(proc_root) / "self" / "smaps") or ""
        rss_kb, inside = 0, False
        target = str(self.path.resolve())
        for line in text.splitlines():
            first = line.split(maxsplit=5)
            if first and re.fullmatch(r"[0-9a-f]+-[0-9a-f]+", first[0]):
                inside = len(first) == 6 and first[5].strip() == target
            elif inside and line.startswith("Rss:"):
                rss_kb += int(line.split()[1])
        return round(rss_kb / 1024.0, 1)

    def close(self) -> None:
        if self._m is not None:
            self._m.close()
        self._f.close()


# --- The stall rule of a density ramp -------------------------------------------

STALL_LIMITS = ("memory.max", "memory.high")


def memory_limit_hit(current_mb: float, max_mb: float, high_mb: float) -> str:
    """The limit a cgroup sits at: "memory.max" when memory.current is at 99% of
    memory.max or more, else "memory.high" when memory.high is set and
    memory.current is at or above it, else ""."""
    if max_mb > 0 and current_mb >= 0.99 * max_mb:
        return "memory.max"
    if high_mb > 0 and current_mb >= high_mb:
        return "memory.high"
    return ""


class StallWatch:
    """Ends a ramp that has stalled: the count of launched VMs did not grow for
    `window_s` seconds while the cgroup sat at a memory limit the whole time.

    `progress()` is the count of VMs launched so far. `usage()` gives
    (memory.current, memory.max, memory.high) in MiB, with 0 for a limit that is
    not set. On a stall, `limit` names the limit and `on_stall()` is called once.
    """

    def __init__(self, window_s: float, progress: Callable[[], int],
                 usage: Callable[[], tuple[float, float, float]],
                 on_stall: Callable[[], None], interval_s: float | None = None) -> None:
        self.window_s = window_s
        self.limit = ""
        self._progress, self._usage, self._on_stall = progress, usage, on_stall
        self._interval_s = interval_s if interval_s is not None else min(1.0, window_s / 4.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="stall-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def _loop(self) -> None:
        best = self._progress()
        since = time.monotonic()
        while not self._stop.wait(self._interval_s):
            try:
                count, limit = self._progress(), memory_limit_hit(*self._usage())
            except Exception:  # noqa: BLE001 - a sample that cannot be read is no stall
                count, limit = best, ""
            now = time.monotonic()
            if count > best or not limit:
                best, since = max(best, count), now
            elif now - since >= self.window_s:
                self.limit = limit
                self._on_stall()
                return


# --- The seam for the modes: three hooks ---------------------------------------
#
# A mode that needs more than a mode name (agent-aware swap, for one) gives the
# harness an object with three hooks. The harness calls them at three places
# of a VM's life:
#
#   turn_ended(vm)     the VM's turn has ended (its launch turn, and each later one)
#   before_rewake(vm)  the VM is about to be used again, after the harness has
#                      checked that the VM is not dead
#   parked(vm)         the VM is parked: idle and alive in a live baseline, or
#                      frozen by the coordinator in a scheduled mode
#
# The order for one VM is turn_ended, parked, before_rewake, turn_ended, ...
# So a mode that needs a start and a finish around a step has both: what starts
# in before_rewake can finish in turn_ended, and what starts in turn_ended can
# finish in parked.


@dataclass(frozen=True)
class VmRef:
    """One VM, as a hook sees it."""

    name: str         # the VM's name in the run, for example "a0001"
    pid: int          # process id of its Firecracker process; 0 when it has none
                      # (the mock runtime, or a VM that the coordinator has stopped)
    cgroup_dir: Path  # the VM's own cgroup folder if the mode made one, else the run's cgroup


class ModeHooks:
    """A mode: a class in its own file, found by its name.

    Write a file benchmarks/mode_<something>.py with a subclass of this class,
    give it a `name` and a `base`, and put `@register_mode` on it. The harness
    imports every benchmarks/mode_*.py when a mode name is not a built-in one,
    so no file of the harness is edited. `--modes <name>` then runs the built-in
    mode `base` (for example "S1_swap_96g_golden" or "V2_uffd_noswap") with this
    class's hooks, and the rows carry `<name>` as their mode.

    The harness makes one object for each cell: cls(parent_cgroup, runtime).
    `parent_cgroup` is the folder of the run's cgroup, the one that carries
    memory.max; `runtime` is "firecracker" or "mock".

    Every method here does nothing; a mode overrides what it needs. A hook may
    raise: the harness counts the error in the row (hook_errors) and goes on.
    Two calls differ. An error from `cell_setup` ends the cell before its first
    VM, with a row. An error from `vm_cgroup` fails that VM's launch, because
    the VM would start in another cgroup than the mode needs.
    """

    name = "none"  # the mode's name: on the command line and in the rows
    base = ""      # the built-in mode it runs on
    # The run's coordinator (mem_modes.HarnessCoordinator) when `base` is a
    # scheduled mode, None for a live baseline. The harness sets it on the
    # object after it is made and before `cell_setup`.
    coordinator: Any = None

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        self.parent_cgroup, self.runtime = Path(parent_cgroup), runtime

    def cell_setup(self) -> None:
        """Once for the cell, before its first VM: host settings, for example."""

    def cell_teardown(self) -> None:
        """Once for the cell, after its last VM has gone, also when the cell was
        stopped by a signal or ended on an error. It runs when `cell_setup` was
        called, also when that call raised. (SIGKILL ends the harness with no
        call: a mode that changes the host keeps its own way to put it back.)"""

    def vm_cgroup(self, name: str) -> Path | None:
        """Before the spawn of VM `name`: make and return its own cgroup folder,
        or None to start it in the run's cgroup."""
        return None

    def turn_ended(self, vm: VmRef) -> None:
        pass

    def before_rewake(self, vm: VmRef) -> None:
        pass

    def parked(self, vm: VmRef) -> None:
        pass

    def columns(self) -> dict[str, object]:
        """The mode's own totals for the contract row."""
        return {}


# The registry: mode name -> the mode's class (or any factory(parent_cgroup,
# runtime) of a ModeHooks object). A mode that is not here has no hooks, and
# its rows have no hook column.
MODE_HOOKS: dict[str, Callable[[Path, str], ModeHooks]] = {}
# Folders whose mode_*.py files hold modes; this file's own folder.
MODE_DIRS: list[Path] = [Path(__file__).resolve().parent]
_MODE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_mode_files_loaded = False
_mode_file_errors: dict[str, str] = {}
_mode_name_clashes: dict[str, tuple[str, str]] = {}  # name -> the two modules that asked for it


def register_mode(cls: type[ModeHooks]) -> type[ModeHooks]:
    """Class decorator: put a mode in the registry under its `name`."""
    name, base = cls.name, cls.base
    if not _MODE_NAME.fullmatch(name) or name == "none":
        raise ValueError(f"mode name {name!r}: use letters, digits and _, and a letter first")
    if MODE_RE.fullmatch(name):
        raise ValueError(f"mode name {name!r} is a built-in mode: choose another name")
    if not MODE_RE.fullmatch(base):
        raise ValueError(f"mode {name!r}: its base {base!r} is not a built-in mode")
    old = MODE_HOOKS.get(name)
    if old is not None and (getattr(old, "__module__", ""), getattr(old, "__qualname__", "")) != (
            cls.__module__, cls.__qualname__):
        # Kept, so that a run of this name stops (base_mode): which of the two
        # classes would run must not follow the order of the file names.
        _mode_name_clashes[name] = (str(getattr(old, "__module__", "?")), cls.__module__)
        raise ValueError(f"mode name {name!r} is registered twice")
    MODE_HOOKS[name] = cls
    return cls


def load_mode_files() -> None:
    """Import every mode_*.py of MODE_DIRS, once. A file that cannot be imported
    is kept with its error and does not stop a run of another mode."""
    global _mode_files_loaded
    if _mode_files_loaded:
        return
    _mode_files_loaded = True
    for folder in MODE_DIRS:
        for path in sorted(Path(folder).glob("mode_*.py")):
            module = f"benchmarks.{path.stem}"
            try:
                spec = importlib.util.spec_from_file_location(module, path)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[module] = mod
                spec.loader.exec_module(mod)
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - one bad mode file must not
                # stop the others, also when it calls exit() at import
                sys.modules.pop(module, None)
                _mode_file_errors[path.name] = f"{type(exc).__name__}: {exc}"


def base_mode(mode: str) -> str:
    """The built-in mode that `mode` runs on: itself, or the `base` of the
    registered mode of that name. Any other name is refused."""
    if MODE_RE.fullmatch(mode):
        return mode
    load_mode_files()
    if mode in _mode_name_clashes:
        first, second = _mode_name_clashes[mode]
        raise ValueError(f"mode name {mode!r} is registered by two files ({first.rsplit('.', 1)[-1]}.py "
                         f"and {second.rsplit('.', 1)[-1]}.py): give one of them another name")
    base = getattr(MODE_HOOKS.get(mode), "base", "")
    if not MODE_RE.fullmatch(base):
        known = ", ".join(sorted(k for k in MODE_HOOKS if not MODE_RE.fullmatch(k))) or "none"
        failed = "".join(f"; {name} could not be imported ({safe_text(err)})"
                         for name, err in sorted(_mode_file_errors.items()))
        raise ValueError(
            f"unknown mode {mode!r}: a baseline is S<n>_noswap_<golden|unique> or "
            f"S<n>_swap[_<N>g]_<golden|unique>, a scheduled mode is "
            f"V2_<file|uffd|smart_uffd|fullsnap|keepalive|teardown>_noswap, and the "
            f"registered modes are: {known}{failed}"
        )
    return base


def hooks_for_mode(mode: str, parent_cgroup: Path, runtime: str) -> ModeHooks | None:
    """The mode's object for one cell. A built-in mode has none, whatever a mode
    file has written into the registry under its name."""
    if MODE_RE.fullmatch(mode):
        return None
    factory = MODE_HOOKS.get(mode)
    return factory(Path(parent_cgroup), runtime) if factory is not None else None


class HookCalls:
    """Calls a mode's hooks for the harness, from any thread.

    A hook that raises is counted and its first error text is kept; the run
    goes on and its row is written. With no hooks every call returns at once
    and `columns()` is empty.
    """

    PLACES = ("turn_ended", "before_rewake", "parked")

    def __init__(self, hooks: ModeHooks | None = None) -> None:
        self.hooks = hooks
        self._lock = threading.Lock()
        self._folders: dict[str, Path] = {}
        self._setup_called = False
        self.calls = 0
        self.errors = 0
        self.first_error = ""
        self.ms: dict[str, list[float]] = {p: [] for p in self.PLACES}

    def _error(self, place: str, exc: BaseException) -> None:
        with self._lock:
            self.errors += 1
            if not self.first_error:
                self.first_error = f"{place}: {type(exc).__name__}: {exc}"

    def cell_setup(self) -> None:
        """Before the first VM. Not caught: an error ends the cell, with its row."""
        if self.hooks is not None:
            self._setup_called = True
            self.hooks.cell_setup()

    def cell_teardown(self) -> None:
        """After the last VM has gone, if the set-up was called. An error is counted."""
        if self.hooks is None or not self._setup_called:
            return
        self._setup_called = False
        try:
            self.hooks.cell_teardown()
        except Exception as exc:  # noqa: BLE001 - the row is written after this
            self._error("cell_teardown", exc)

    def vm_cgroup(self, name: str) -> Path | None:
        """The folder to start VM `name` in (None: the run's cgroup). Not caught:
        see ModeHooks."""
        if self.hooks is None:
            return None
        folder = self.hooks.vm_cgroup(name)
        if folder is not None:
            with self._lock:
                self._folders[name] = Path(folder)
        return folder

    def call(self, place: str, name: str, pid: int, run_cgroup: Path) -> None:
        if self.hooks is None:
            return
        with self._lock:
            folder = self._folders.get(name, Path(run_cgroup))
        t0 = time.monotonic()
        try:
            getattr(self.hooks, place)(VmRef(name, int(pid or 0), folder))
        except Exception as exc:  # noqa: BLE001 - a mode's error must not cost the run its row
            self._error(place, exc)
        with self._lock:
            self.calls += 1
            self.ms[place].append((time.monotonic() - t0) * 1000.0)

    def columns(self) -> dict[str, object]:
        """For the contract row: the mode's name, the calls, the errors, the time
        of the hook before a re-wake (that time is inside the re-wake time), and
        the mode's own totals."""
        if self.hooks is None:
            return {}
        own: dict[str, object] = {}
        try:
            own = dict(self.hooks.columns())
        except Exception as exc:  # noqa: BLE001
            self._error("columns", exc)
        with self._lock:
            before = list(self.ms["before_rewake"])
            out: dict[str, object] = {
                "mode_hooks": self.hooks.name,
                "mode_base": getattr(self.hooks, "base", ""),
                "hook_calls": self.calls,
                "hook_errors": self.errors,
                "hook_first_error": safe_text(self.first_error),
                "hook_ms": round(sum(sum(v) for v in self.ms.values()), 1),
                "hook_before_rewake_n": len(before),
                "hook_before_rewake_p50_ms": round(percentile(before, 50), 1),
                "hook_before_rewake_p95_ms": round(percentile(before, 95), 1),
            }
        out.update({k: v for k, v in own.items() if k not in out})
        return out


# --- The shape of a cell's VMs ----------------------------------------------------
#
# A shape is what a VM is made of: its memory size, its vCPUs, its page size,
# whether KVM tracks its dirty pages, whether it has a network device, and how a
# turn touches its memory. (The descriptor limit is the older option --fd-limit.)
# The default shape is the harness as it was, and its rows are unchanged.
# Two later fields, the size of the first turn's touch and a descriptor limit
# for the VM process alone, are columns only of a run that sets one of them
# (Shape.late_columns).

PAGE_SIZES = ("4k", "2m", "thp")
NET_DEVICES = ("none", "tap")
TOUCH_WORDS = {"scattered": "uniform", "dense": "seq"}  # the C guest's TOUCH modes
LATE_SHAPE_COLUMNS = ("touch_mb", "fc_fd_limit")  # --touch-mb and --fc-fd-limit
# After those two, in the same runs: the size that the guests wrote in their first turn.
TOUCH_WRITTEN_COLUMN = "touch_written_mb"
GOLDEN_SHAPE_FILE = "golden.shape"


def touch_reply_pages(reply: str) -> int | None:
    """The C guest's count of the pages it has ever written, from a TOUCH reply
    "OK <gen> <ever_dirty>" (None for any other reply)."""
    parts = reply.split()
    return int(parts[2]) if len(parts) == 3 and parts[0] == "OK" and parts[2].isdigit() else None


def touch_written_mb(pages: list[int], mock: bool) -> float | None:
    """The mean over the VMs of the pages each wrote in its first turn, in MiB
    with 6 decimal places. None on the stand-in runtime (its guest writes 1/64
    of the pages) and when no VM has such a count."""
    if mock or not pages:
        return None
    return round(sum(pages) / len(pages) * 4096 / MIB, 6)


@dataclass(frozen=True)
class Shape:
    guest_mem_mb: int = 672    # 512 MiB heap + 160 MiB for the guest kernel
    vcpus: int = 1
    page_size: str = "4k"      # 4k; 2m: hugetlbfs pages of 2 MiB; thp: the host's transparent huge pages
    track_dirty: int = 0       # a cold boot with KVM dirty-page tracking on (1) or off (0)
    net_device: str = "none"   # none, or one tap device for each VM
    touch: str = "scattered"   # how a turn touches memory: scattered or dense
    touch_mb: float = 36.5     # MiB that the first turn of the C guest touches
    fc_fd_limit: int = 0       # RLIMIT_NOFILE of each VM process of a live baseline; 0: what it inherits

    def heap_mb(self) -> int:
        """The heap that the C guest allocates: the guest's memory less 160 MiB for
        its kernel, and half of it for a guest under 320 MiB."""
        return self.guest_mem_mb - 160 if self.guest_mem_mb >= 320 else self.guest_mem_mb // 2

    def touch_word(self) -> str:
        return TOUCH_WORDS[self.touch]

    def needs_cold_boot(self) -> str:
        """Why this shape cannot start from a golden snapshot ("" if it can)."""
        if self.page_size != "4k":
            return (f"--page-size {self.page_size}: Firecracker v1.11.0 cannot change the page "
                    f"size at a snapshot restore, so the VMs boot cold")
        if self.track_dirty:
            return "--track-dirty 1 sets dirty-page tracking at a cold boot"
        if self.net_device != "none":
            return "--net-device tap: the golden snapshot is built with no network device"
        return ""

    def check(self, workload: str, base_modes: list[str]) -> None:
        """Refuse a shape that cannot run, before any VM."""
        if not 64 <= self.guest_mem_mb <= 16384:
            raise ValueError(f"--guest-mem-mb must be 64 to 16384, got {self.guest_mem_mb}")
        if not 1 <= self.vcpus <= 32:
            raise ValueError(f"--vcpus must be 1 to 32, got {self.vcpus}")
        if self.page_size not in PAGE_SIZES or self.net_device not in NET_DEVICES \
                or self.touch not in TOUCH_WORDS or self.track_dirty not in (0, 1):
            raise ValueError(f"unknown value in the shape {self}")
        if self.page_size == "2m" and self.guest_mem_mb % 2:
            raise ValueError("--page-size 2m needs an even --guest-mem-mb")
        if workload != "calib_c" and (self.touch != "scattered" or self.guest_mem_mb != 672):
            raise ValueError("--touch and --guest-mem-mb are options of the calib_c guest")
        if self.touch_mb != Shape().touch_mb:
            if workload != "calib_c":
                raise ValueError("--touch-mb is an option of the calib_c guest")
            # The guest touches at most its heap, and a size under one page of 4 KiB can
            # be no page: the row would name a size that the guest did not touch. (The
            # default in a smaller heap is the harness as it was: the whole heap.)
            if not 1 / 256 <= self.touch_mb <= self.heap_mb():  # also refuses nan
                raise ValueError(f"--touch-mb must be from one page (1/256 MiB) to the guest's heap "
                                 f"of {self.heap_mb()} MiB, got {self.touch_mb}")
            # A row keeps 6 decimal places: a size with more would not be the number sent.
            if round(self.touch_mb, 6) != self.touch_mb:
                raise ValueError(f"--touch-mb takes at most 6 decimal places, got {self.touch_mb!r}")
        if self.fc_fd_limit != 0 and self.fc_fd_limit < 64:
            raise ValueError(f"--fc-fd-limit must be 0 or at least 64, got {self.fc_fd_limit}")
        why = self.needs_cold_boot()
        for mode in base_modes:
            if self.fc_fd_limit and mode.startswith("V2_"):
                raise ValueError(f"mode {mode} starts its VMs through the coordinator, which "
                                 f"--fc-fd-limit does not reach: use --fd-limit, or a live baseline (S...)")
            if why and not (mode.startswith("S") and mode.endswith("_unique")):
                raise ValueError(f"mode {mode} starts its VMs from a golden snapshot, and {why}: "
                                 f"use a cold-boot mode (S<n>_..._unique)")

    def golden_key(self) -> str:
        """What a golden snapshot is built from."""
        return f"mem{self.guest_mem_mb}_heap{self.heap_mb()}_vcpu{self.vcpus}"

    def golden_suffix(self) -> str:
        """The golden folder's suffix: none for the default shape, so that its
        folder and its snapshot stay where they were."""
        return "" if self.golden_key() == Shape().golden_key() else f"_{self.golden_key()}"

    def cell_extra(self) -> dict[str, object]:
        """The options that differ from the default shape, for the cell's name."""
        base = Shape()
        return {name: getattr(self, name) for name in
                ("guest_mem_mb", "vcpus", "page_size", "track_dirty", "net_device", "touch",
                 *LATE_SHAPE_COLUMNS)
                if getattr(self, name) != getattr(base, name)}

    def late_columns(self) -> dict[str, object]:
        """The two later fields, as columns after every other column of a row.
        A shape with both defaults gives none: its files have the columns that
        they had, so a file from before these fields still takes its rows. A
        shape that sets one of them gives both, so its rows name both values."""
        base = Shape()
        late = {name: getattr(self, name) for name in LATE_SHAPE_COLUMNS}
        return late if any(late[name] != getattr(base, name) for name in late) else {}

    def columns(self, cold_boot: bool, restore_tracks: bool = False) -> dict[str, object]:
        """The shape for every row. `track_dirty` says what the VM has. A cold boot
        has the option's value. A VM restored from a snapshot has what its load
        request names (Firecracker v1.11.0 takes it from that request, not from the
        snapshot): `restore_tracks` is true for the coordinator's loads, which ask
        for tracking, and false for a live baseline, whose load names none."""
        return {
            "guest_mem_mb": self.guest_mem_mb, "guest_heap_mb": self.heap_mb(), "vcpus": self.vcpus,
            "page_size": self.page_size,
            "track_dirty": self.track_dirty if cold_boot else int(restore_tracks),
            "net_device": self.net_device, "touch": self.touch,
            "boot": "cold" if cold_boot else "golden",
        }

    def machine_config(self) -> dict[str, object]:
        """Firecracker's /machine-config for a cold boot. The default shape gives
        the two keys the harness always sent."""
        cfg: dict[str, object] = {"vcpu_count": self.vcpus, "mem_size_mib": self.guest_mem_mb}
        if self.page_size == "2m":
            cfg["huge_pages"] = "2M"
        if self.track_dirty:
            cfg["track_dirty_pages"] = True
        return cfg


SHAPE_COLUMNS = ["guest_mem_mb", "guest_heap_mb", "vcpus", "page_size", "track_dirty", "net_device",
                 "touch", "boot", "hugepages_used", "thp_kb"]


def huge_page_use(start: dict[str, int], now: dict[str, int]) -> dict[str, int]:
    """From two readings of /proc/meminfo: the 2 MiB pool pages taken since the
    start, and the growth of transparent huge pages in KiB. A huge-page cell
    whose two numbers are 0 fell back to 4 KiB pages."""
    thp = lambda mi: mi.get("AnonHugePages_kb", 0) + mi.get("ShmemHugePages_kb", 0)  # noqa: E731
    return {
        "hugepages_used": max(0, start.get("HugePages_Free", 0) - now.get("HugePages_Free", 0)),
        "thp_kb": max(0, thp(now) - thp(start)),
    }


def check_huge_page_pool(shape: Shape, max_vms: int, meminfo_text: str) -> None:
    """--page-size 2m: the host's pool must hold every VM before the run.
    Firecracker maps without a reservation, and a VM that finds the pool empty
    gets SIGBUS (its document at v1.11.0)."""
    if shape.page_size != "2m":
        return
    mi = parse_meminfo(meminfo_text)
    need = max_vms * shape.guest_mem_mb // 2
    if mi.get("Hugepagesize_kb", 0) != 2048 or mi.get("HugePages_Free", 0) < need:
        raise ValueError(
            f"--page-size 2m: {max_vms} VMs of {shape.guest_mem_mb} MiB need {need} free pages of "
            f"2 MiB, and the host has {mi.get('HugePages_Free', 0)} (page size "
            f"{mi.get('Hugepagesize_kb', 0)} KiB): set vm.nr_hugepages first "
            f"(HUGEPAGES_2M={need} SETUP_STEPS=hugepages scripts/setup_kvm_vm.sh)"
        )


def fd_size(pid: int, proc_root: str | Path = "/proc") -> int | None:
    """FDSize of a process: the slots that its descriptor table has now (None if
    the process has gone). The kernel grows the table as descriptors are opened,
    so this shows what the process uses and not the limit it was given."""
    for line in (_read(Path(proc_root) / str(pid) / "status") or "").splitlines():
        if line.startswith("FDSize:"):
            return int(line.split()[1])
    return None


def is_tap(dev_dir: Path) -> bool:
    """A tap device has the file tun_flags with the tap bit (IFF_TAP, 0x2). A tun
    device has the file without that bit; a bridge or a card has no such file."""
    try:
        return bool(int((_read(dev_dir / "tun_flags") or "0").strip(), 16) & 0x2)
    except ValueError:
        return False


def check_taps(shape: Shape, max_vms: int, prefix: str, sys_root: str | Path = "/sys") -> None:
    """--net-device tap: VM number i uses the tap device <prefix><i>, which must exist."""
    if shape.net_device != "tap":
        return
    if not re.fullmatch(r"[a-z][a-z0-9]{0,9}", prefix):
        raise ValueError(f"--tap-prefix {prefix!r}: use up to 10 lower-case letters and digits")
    net = Path(sys_root) / "class" / "net"
    missing = [i for i in range(max_vms) if not is_tap(net / f"{prefix}{i}")]
    if missing:
        first = f"{prefix}{missing[0]}"
        what = "is no tap device" if (net / first).exists() else "does not exist"
        raise ValueError(
            f"--net-device tap: {len(missing)} of {max_vms} tap devices are missing "
            f"(the first is {first}, which {what}): make them first"
        )


def check_golden_shape(tier_dir: str | Path, shape: Shape, golden_sha: str, built_now: bool) -> None:
    """A shape refuses another shape's golden snapshot, by its hash.

    The file golden.shape beside a golden snapshot holds the shape it was built
    for and the snapshot's hash. A run that built the snapshot writes it. A run
    that reuses a snapshot needs both to be its own: another shape's record, or
    a snapshot whose hash is not the recorded one, stops the run. A snapshot
    with no record is taken only by the default shape, which made every
    snapshot before this file existed.
    """
    path = Path(tier_dir) / GOLDEN_SHAPE_FILE
    mine = {"shape": shape.golden_key(), "golden_sha": golden_sha}
    if built_now:
        path.write_text(json.dumps(mine) + "\n", encoding="utf-8")
        return
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if shape.golden_key() == Shape().golden_key():
            return
        raise ValueError(
            f"the golden snapshot has no shape record and this run's shape is {shape.golden_key()}: "
            f"it may be another shape's (hash {golden_sha}). Use another --work-dir"
        ) from None
    except ValueError:
        found = {}
    if found != mine:
        raise ValueError(
            f"the golden snapshot was built for shape {found.get('shape', '?')} with hash "
            f"{found.get('golden_sha', '?')}; this run has shape {mine['shape']} and finds hash "
            f"{golden_sha}. Use another --work-dir, or move that snapshot away"
        )


@dataclass
class RunContext:
    """Switches of one density run. The defaults are the harness as it was."""

    seed: int = 42
    fd_limit: int = 0            # 0: keep the inherited limit, raised to 65,536 if lower
    merge_gate_budget_ms: int = 0  # the coordinator's setting of that name for a scheduled mode; 0: off
    runtime: str = "firecracker"  # or "mock" on a host without KVM
    runs: RunsWriter = field(default_factory=lambda: RunsWriter("", "DRY"))
    commit: str = ""
    diff: str = ""
    fc_version: str = ""
    harness_version: str = ""
    verify_sweep: str = "sample"  # "full": host ledger on, every VM checked at the end
    memory_high_pct: float = 0.0  # memory.high as a share of memory.max; 0 = unset
    zswap_max_mb: int = -1        # memory.zswap.max; -1 = unset
    reclaim: str = "off"          # "psi" runs the proactive reclaim loop
    reclaim_policy: ReclaimPolicy = field(default_factory=ReclaimPolicy)
    reclaim_interval_s: float = 1.0
    golden_cache: str = "sandbox"  # "host": GoldenPin before the first VM
    patch_sha: str | None = None   # set when the hash comes from COPACK_PATCH_SHA
    block: int = 0                 # launch number of the machine within the experiment
    settle_s: float = 0.0          # wait between cleanup and the last memory sample
    # What the CoPack style tells the coordinator as the size of a fresh VM, in MiB.
    # -1: the declared size of a VM (its guest memory). 0: nothing, the coordinator learns it.
    fresh_vm_mb: float = -1.0
    stall_s: float = 120.0         # the stall rule's window: no new VM for this long at a memory limit
    shape: Shape = field(default_factory=Shape)  # what the cell's VMs are made of
    tap_prefix: str = "fctap"      # --net-device tap: VM i uses the tap <prefix><i>
    golden_sha: dict[str, str] = field(default_factory=dict)  # golden path -> hash, per process
