"""Host-side guards of a co-located run: checks before the LLM server starts, and clean-up after.

The run script calls this module so that its risky steps are code with tests:

  host-check     cgroup v2 is mounted, and no firecracker process runs already
  server-check   every process of the LLM server is inside the server's cgroup
  cleanup        remove what ONE run made, by the names that run recorded:
                 its sandbox cgroups, its diff slots, its work folders, and
                 then the parent cgroup with the server's child

Nothing here ends a process by name, and nothing removes a file or a cgroup
that the run record does not name. A leftover of another run is reported, and
the operator decides.

Standard library only, apart from `wait_cgroup_empty` of the harness.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

CGROUP_ROOT = "/sys/fs/cgroup"
PROC_DIR = "/proc"
SHM_DIR = "/dev/shm"
_DIFF_SLOT_RE = re.compile(r"^copack_[A-Za-z0-9_.-]+_diff\.slot$")
# The step folders of the two harnesses: run_<mode>_n<N> (real-agent) and messy_<mode>_n<N> (fleet).
_WORK_DIR_RE = re.compile(r"^(run|messy)_[A-Za-z0-9_]+$")
RECORD_KINDS = ("cgroup", "diff_slot", "work_dir")
# The sandbox cgroup of a run with no parent cgroup: <harness>_<mode>_n<N>_<start second>.
_ROOT_CGROUP_RE = re.compile(r"^(messy|real_agent)_[A-Za-z0-9_]+_n[0-9]+_[0-9]+$")


class HostNotReady(RuntimeError):
    """The host cannot take a run now. The message says what to do."""


def require_cgroup_v2(cgroup_root: str = "") -> None:
    """Raise if the host does not mount cgroup v2 at the cgroup root.

    On a cgroup v1 host a root user gets plain files in place of a cgroup, and
    a run then measures and limits nothing.
    """
    mark = Path(cgroup_root or CGROUP_ROOT) / "cgroup.controllers"
    if not mark.exists():
        raise HostNotReady(
            f"cgroup v2 is not mounted at {mark.parent}: {mark.name} is missing. The sandbox "
            "limit and every memory number need cgroup v2 (the unified hierarchy)."
        )


def firecracker_pids(proc_dir: str = "") -> list[int]:
    """The process ids whose command name is `firecracker`."""
    pids = []
    for entry in Path(proc_dir or PROC_DIR).iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if comm == "firecracker":
            pids.append(int(entry.name))
    return sorted(pids)


def require_no_firecracker(proc_dir: str = "") -> None:
    """Raise if a firecracker process already runs on the host.

    It is a leftover of a killed run, or another run. Its VMs share the host's
    RAM with the new run, and the count of firecracker processes, the run's
    second witness, would include them.
    """
    pids = firecracker_pids(proc_dir)
    if pids:
        raise HostNotReady(
            f"{len(pids)} firecracker process(es) already run on this host (first pid {pids[0]}). "
            "They are the leftover of a killed run or another run. Remove that run with its own "
            "run record (cleanup), or end them by hand. This code ends no process it did not start."
        )


CLEANUP_HINT = (
    "Remove that run with its own run record, from the root of the repository: "
    'sudo env PYTHONPATH="$(pwd)" <python of the venv> -m benchmarks.fc_host_guard cleanup '
    "--record <its run-record file in the raw folder> --parent <its parent cgroup> "
    "--work-root <its work folder>"
)


def leftover_diff_slots(shm_dir: str = "") -> list[str]:
    """The names of the diff slots in the shared-memory folder. A slot is guest memory in RAM."""
    shm = Path(shm_dir or SHM_DIR)
    try:
        return sorted(p.name for p in shm.iterdir() if _DIFF_SLOT_RE.match(p.name))
    except OSError:
        return []


def require_no_diff_slot(shm_dir: str = "") -> None:
    """Raise if a diff slot of a killed run is still in the shared-memory folder.

    Its name holds the time of its run, so the next run does not reuse it. But
    it keeps RAM that the next run then lacks, and nothing else reports it
    when the killed run's cgroup is already gone.
    """
    slots = leftover_diff_slots(shm_dir)
    if slots:
        raise HostNotReady(
            f"{len(slots)} diff slot(s) of an earlier run are in the shared-memory folder "
            f"(first: {slots[0]}). Each holds guest memory in RAM. {CLEANUP_HINT}"
        )


def _ppid(proc_dir: Path, pid: int) -> int | None:
    try:
        stat = (proc_dir / str(pid) / "stat").read_text(encoding="utf-8")
    except OSError:
        return None
    # pid (comm) state ppid ...; the command name may hold spaces and brackets.
    fields = stat[stat.rfind(")") + 1 :].split()
    return int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None


def process_tree(root_pid: int, proc_dir: str = "") -> list[int]:
    """`root_pid` and every process that descends from it, as far as /proc shows."""
    proc = Path(proc_dir or PROC_DIR)
    parents: dict[int, int] = {}
    for entry in proc.iterdir():
        if entry.name.isdigit():
            ppid = _ppid(proc, int(entry.name))
            if ppid is not None:
                parents[int(entry.name)] = ppid
    tree = [root_pid] if root_pid in parents else []
    grew = bool(tree)
    while grew:
        grew = False
        for pid, ppid in parents.items():
            if ppid in tree and pid not in tree:
                tree.append(pid)
                grew = True
    return sorted(tree)


def cgroup_pids(cgroup_dir: Path) -> set[int]:
    """The processes in a cgroup and in the cgroups below it."""
    pids: set[int] = set()
    for procs in cgroup_dir.rglob("cgroup.procs"):
        try:
            pids.update(int(x) for x in procs.read_text(encoding="utf-8").split())
        except (OSError, ValueError):
            continue
    return pids


def check_server_in_cgroup(server_pid: int, cgroup_dir: str | Path, proc_dir: str = "") -> int:
    """Raise if a process of the LLM server is outside the server's cgroup.

    Returns the number of server processes. A process outside is not counted
    in the cgroup's numbers, so the rows would count less than the server.
    """
    tree = process_tree(server_pid, proc_dir)
    if not tree:
        raise HostNotReady(f"the LLM server (pid {server_pid}) is not running")
    inside = cgroup_pids(Path(cgroup_dir))
    outside = [pid for pid in tree if pid not in inside]
    if outside:
        raise HostNotReady(
            f"{len(outside)} of the {len(tree)} processes of the LLM server are outside its "
            f"cgroup (first pid {outside[0]}). The rows would count less than the server. "
            "Start the server from inside the cgroup."
        )
    return len(tree)


def remove_cgroup(cgroup_dir: Path, timeout_s: float = 5.0) -> str:
    """End every process of one cgroup and remove it. Returns "" or what went wrong."""
    from benchmarks.vllm.real_agent_stress import wait_cgroup_empty

    if not cgroup_dir.is_dir():
        return ""
    kill = cgroup_dir / "cgroup.kill"
    if kill.exists():
        try:
            kill.write_text("1\n", encoding="utf-8")
        except OSError as exc:
            return f"cgroup {cgroup_dir.name}: cannot write cgroup.kill ({exc.strerror})"
    emptied = wait_cgroup_empty(cgroup_dir, timeout_s)
    # The agent-aware swap modes make one child cgroup for each VM. The kill
    # above reached their processes; the children go first, the deepest first.
    for child in sorted((p for p in cgroup_dir.rglob("*") if p.is_dir()), reverse=True):
        try:
            child.rmdir()
        except OSError:
            pass  # the rmdir of the cgroup itself reports what is left
    try:
        cgroup_dir.rmdir()
    except OSError as exc:
        return (
            f"cgroup {cgroup_dir.name} cannot be removed ({exc.strerror}); "
            f"{'it is empty' if emptied else 'it still holds a process'}"
        )
    return ""


def read_record(record: str | Path) -> list[tuple[str, str]]:
    """The `kind value` lines of a run record. A missing file is an empty record."""
    try:
        lines = Path(record).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        kind, _, value = line.strip().partition(" ")
        if kind in RECORD_KINDS and value:
            out.append((kind, value))
    return out


def cleanup_recorded(
    record: str | Path,
    parent: str,
    cgroup_root: str = "",
    shm_dir: str = "",
    work_root: str = "",
) -> list[str]:
    """Remove what the run record names, and nothing else. Returns the problems.

    A name is used only if it has the form that the harness gives it: a cgroup
    directly below the parent, a diff slot in the shared-memory folder, a work
    folder `run_<mode>_n<N>` directly below `work_root`. Without `work_root`
    no work folder is removed: the record alone must not decide which folder
    of the host goes.

    A record that exists and names no cgroup below `parent` belongs to another
    run. Then nothing is removed, and HostNotReady is raised.
    """
    root = Path(cgroup_root or CGROUP_ROOT)
    shm = Path(shm_dir or SHM_DIR)
    problems: list[str] = []
    lines = read_record(record)

    def own(value: str) -> bool:
        """True for a cgroup of this run: a child of the parent, or with no parent a
        sandbox cgroup of a harness directly below the root."""
        path = Path(value)
        if ".." in path.parts or path.parent != Path(parent):
            return False
        return bool(parent) or bool(_ROOT_CGROUP_RE.match(path.name))

    if Path(record).exists() and not any(kind == "cgroup" and own(value) for kind, value in lines):
        raise HostNotReady(
            f"the run record names no cgroup below the parent {parent or '(none: the cgroup root)'}, so it is "
            "the record of another run, or --parent is wrong. Nothing was removed."
        )
    for kind, value in lines:
        if kind == "cgroup":
            if not own(value):
                problems.append(
                    f"record: cgroup {value} is not a child of {parent or 'the cgroup root with a harness name'}; "
                    "left alone"
                )
                continue
            problem = remove_cgroup(root / value)
            if problem:
                problems.append(problem)
        elif kind == "diff_slot":
            path = Path(value)
            if path.parent != shm or not _DIFF_SLOT_RE.match(path.name):
                problems.append(f"record: {path.name} is not a diff slot of this harness; left alone")
                continue
            path.unlink(missing_ok=True)
        elif kind == "work_dir":
            path = Path(value)
            if not work_root:
                problems.append(f"record: {path.name} was left alone, because --work-root was not given")
                continue
            inside = Path(work_root).resolve() == path.parent.resolve()
            if path.is_symlink():
                problems.append(f"record: {path.name} is a link and not a step folder; left alone")
                continue
            if not path.is_absolute() or not _WORK_DIR_RE.match(path.name) or not inside:
                problems.append(f"record: {path.name} is not a step folder of this harness; left alone")
                continue
            shutil.rmtree(path, ignore_errors=True)
    return problems


def remove_parent(parent: str, cgroup_root: str = "", server_child: str = "llm") -> list[str]:
    """End the server's child cgroup and remove the parent. Returns the problems.

    The parent lives for one fleet size, because its memory.peak covers its
    whole life. A parent that stays would give the next fleet size the old peak.
    """
    root = Path(cgroup_root or CGROUP_ROOT)
    parent_dir = root / parent
    if not parent or not parent_dir.is_dir():
        return []
    problems = []
    problem = remove_cgroup(parent_dir / server_child)
    if problem:
        problems.append(problem)
    others = sorted(p.name for p in parent_dir.iterdir() if p.is_dir())
    if others:
        problems.append(
            f"parent cgroup {parent} still has the child cgroup(s) {', '.join(others)}, "
            "which this run did not record; left alone"
        )
        return problems
    try:
        parent_dir.rmdir()
    except OSError as exc:
        problems.append(f"parent cgroup {parent} cannot be removed ({exc.strerror})")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("host-check")
    sc = sub.add_parser("server-check")
    sc.add_argument("--pid", type=int, required=True)
    sc.add_argument("--cgroup", required=True, help="the server's cgroup, below the cgroup root")
    cl = sub.add_parser("cleanup")
    cl.add_argument("--record", required=True)
    cl.add_argument("--parent", required=True, help="the parent cgroup, below the cgroup root")
    cl.add_argument("--work-root", default="", help="only step folders directly below this folder are removed")
    cl.add_argument("--keep-parent", action="store_true")
    args = ap.parse_args(argv)
    root = os.environ.get("COPACK_CGROUP_ROOT", "")
    try:
        if args.cmd == "host-check":
            require_cgroup_v2(root)
            require_no_firecracker()
            require_no_diff_slot()
            print("HOST CHECK: OK (cgroup v2, no firecracker process, no diff slot of an earlier run)")
            return 0
        if args.cmd == "server-check":
            n = check_server_in_cgroup(args.pid, Path(root or CGROUP_ROOT) / args.cgroup)
            print(f"SERVER CHECK: OK ({n} process(es) of the server, all inside {args.cgroup})")
            return 0
        problems = cleanup_recorded(args.record, args.parent, cgroup_root=root, work_root=args.work_root)
        if not args.keep_parent:
            problems += remove_parent(args.parent, cgroup_root=root)
    except HostNotReady as exc:
        print(f"{args.cmd.upper()} FAILED: {exc}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"CLEANUP: {problem}", file=sys.stderr)
    if problems:
        print(f"CLEANUP FAILED: {len(problems)} problem(s). Do not start the next run before they are gone.", file=sys.stderr)
        return 1
    print("CLEANUP: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
