"""The agent-aware swap modes of the memory harness, as hooks.

Every VM stays alive in its own cgroup under the run's cgroup. Two modes use
this class; each is one small file (benchmarks/mode_swap_agent*.py):

  swap_agent           rule "pressure": a turn end only marks the VM as idle.
                       Memory leaves idle VMs when the memory in use passes
                       90% of the run's limit: 80% of each, the largest first.
  swap_agent_turn_end  rule "turn_end": 80% of a VM's memory is reclaimed at
                       each of its turn ends.

In both, a VM's swapped pages are read back before its re-wake, after the
harness's check for a dead VM, and the re-wake time counts the read-back.

A cell starts only when the probe (benchmarks/swap_readback_probe.py) has
shown on this boot of this host that the read-back brings pages back:

    python3 -m benchmarks.swap_readback_probe --dir <folder on a disk> > <file>

The file is the one that the environment names in SWAP_AGENT_PROBE_FILE, else
PROBE_DEFAULT. In the mock runtime the gate is off unless the environment
names a file. The mock runtime has no cgroup and no process, so the class
then works on a stand-in tree of plain files in a temporary folder.

The row gets the class's `aswap_` totals and these: `aswap_rule`,
`aswap_probe`, the sum check (`aswap_sum_*`), `aswap_busy_left`,
`aswap_first_error`, `aswap_hook_calls`, `aswap_hook_errors`, and
`aswap_row_void` with `aswap_row_void_why`. A row is void when a hook raised
or no hook was called, when a reclaim of a live VM was refused or skipped,
when nothing was read back while memory went to swap, or when the VM folders'
memory.current did not sum to the run's within the tolerance (SUM_TOL_*).
The harness's own hook_errors must be 0 too: it also counts an error of
columns(), which this class cannot see.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from benchmarks import mem_harness as mh
from benchmarks.agent_swap import AgentSwap, busy_children

PROBE_ENV = "SWAP_AGENT_PROBE_FILE"
PROBE_DEFAULT = Path("/var/tmp/swap_agent_probe.txt")
PROBE_YES = "process_vm_readv_reads_back_private_file=yes"
MOCK_VM_BYTES = 42 * 1024 * 1024  # what a stand-in VM holds in the mock runtime
MOCK_FIRST_PID = 100000


def probe_gate(runtime: str, proc_root: str | Path = "/proc") -> str:
    """Refuse the cell unless the probe's output of this boot says yes.

    Returns "ok", or "mock_no_gate" in the mock runtime when the environment
    names no file. Raises RuntimeError with one line that holds no path.
    """
    named = os.environ.get(PROBE_ENV, "")
    if runtime == "mock" and not named:
        return "mock_no_gate"
    how = (f"run `python3 -m benchmarks.swap_readback_probe --dir <folder on a disk>` on this host and write "
           f"its output to the file that {PROBE_ENV} names (or to its default)")
    try:
        lines = Path(named or PROBE_DEFAULT).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"swap_agent: the probe's output cannot be read ({type(exc).__name__}): {how}") from None
    try:
        boot = (Path(proc_root) / "sys" / "kernel" / "random" / "boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        boot = ""
    # Only the last run of the probe in the file counts: its HOST line and the
    # lines after it. An older run's answer says nothing about this boot.
    hosts = [i for i, ln in enumerate(lines) if ln.startswith("HOST ")]
    if not boot or not hosts or f"boot_id={boot}" not in lines[hosts[-1]].split():
        raise RuntimeError(f"swap_agent: the probe's last output is not from this boot of this host: {how}")
    if not any(ln.startswith("DECIDE ") and PROBE_YES in ln.split() for ln in lines[hosts[-1] + 1:]):
        raise RuntimeError(f"swap_agent: the probe's last output has no line with {PROBE_YES}: the read-back is "
                           "not shown to work on this host, so the cell does not start")
    return "ok"


class SwapAgentMode(mh.ModeHooks):
    """The hooks of both modes. A mode file sets `name`, `base` and `rule`."""

    rule = "pressure"          # or "turn_end"
    SUM_EVERY = 32             # one sum check for this many parked VMs
    SUM_TOL_PCT = 5            # of the run's memory.current
    SUM_TOL_KIB = 16 * 1024
    SUM_TOL_VM_KIB = 1024      # for each VM folder: the kernel's own data of a child cgroup

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        # Fields only: an error here would cost the cell its row. The work is in cell_setup.
        super().__init__(parent_cgroup, runtime)
        self._calls = 0
        self._errors = 0
        self.swap: AgentSwap | None = None
        self.probe = "not_checked"
        self._lock = threading.Lock()
        self._pids: dict[str, int] = {}  # VM name -> its stand-in process id (mock runtime), else 0
        self._stand_in: Path | None = None
        self._parks = 0
        self._sum = {"checks": 0, "bad": 0, "worst_kib": 0}
        self._busy_left = 0
        self._first_error = ""

    # --- the cell ---

    def cell_setup(self) -> None:
        if self.rule not in ("pressure", "turn_end"):
            raise ValueError(f"swap_agent: unknown rule {self.rule!r}")
        self.probe = "refused"
        self.probe = probe_gate(self.runtime)
        if self.runtime == "mock":
            self._stand_in = Path(tempfile.mkdtemp(prefix="swap_agent_mock_"))
            parent = self._stand_in / "cg"
            parent.mkdir()
            for fname, text in (("cgroup.subtree_control", ""), ("memory.max", "max\n"), ("memory.current", "0\n")):
                (parent / fname).write_text(text, encoding="utf-8")
            (self._stand_in / "proc").mkdir()
            self.swap = AgentSwap(parent, proc_root=self._stand_in / "proc")
        else:
            self.swap = AgentSwap(self.parent_cgroup)
        busy = busy_children(self.swap.parent)
        if busy:
            raise RuntimeError(f"swap_agent: {len(busy)} child cgroup(s) of the run's cgroup hold a process "
                               f"before the first VM ({busy[0]})")
        if self.rule == "pressure":
            self.swap.watch_pressure()

    def cell_teardown(self) -> None:
        swap = self.swap
        if swap is None:
            return
        swap.stop_watch()
        with self._lock:
            names = sorted(self._pids)
        for name in names:
            if self._stand_in is not None:
                for path in swap.cgroup_dir(name).glob("*"):  # the stand-in VM has ended
                    path.unlink()
            self._note(swap.remove_cgroup(name))
        self._busy_left = len(busy_children(swap.parent))
        if self._stand_in is not None:
            shutil.rmtree(self._stand_in, ignore_errors=True)

    # --- one VM ---

    def vm_cgroup(self, name: str) -> Path:
        swap = self._swap()
        with self._lock:
            folder = swap.make_cgroup(name)
            pid = 0
            if self._stand_in is not None:
                pid = MOCK_FIRST_PID + len(self._pids)
                self._mock_vm(swap, folder, pid)
            self._pids[name] = pid
        return folder

    def turn_ended(self, vm: mh.VmRef) -> None:
        self._hook(self._turn_ended, vm)

    def before_rewake(self, vm: mh.VmRef) -> None:
        self._hook(self._before_rewake, vm)

    def parked(self, vm: mh.VmRef) -> None:
        self._hook(self._parked, vm)

    def _hook(self, body: Any, vm: mh.VmRef) -> None:
        """Run one hook and count it. An error is counted here for the void rule
        and goes on to the harness, which counts it in hook_errors."""
        with self._lock:
            self._calls += 1
        try:
            body(vm)
        except Exception:
            with self._lock:
                self._errors += 1
            raise

    def _turn_ended(self, vm: mh.VmRef) -> None:
        swap = self._swap()
        if self.rule == "pressure":
            self._note(swap.turn_idle(vm.name, self._pid(vm)))
            swap.pressure_check()  # at once, and the watch runs the rule between the turn ends
        else:
            self._note(swap.turn_ended(vm.name, self._pid(vm)))

    def _before_rewake(self, vm: mh.VmRef) -> None:
        self._note(self._swap().before_wake(vm.name, self._pid(vm)))

    def _parked(self, vm: mh.VmRef) -> None:
        self._note(self._swap().parked(vm.name, self._pid(vm)))
        with self._lock:
            self._parks += 1
            due = self._parks % self.SUM_EVERY == 1
        if due:
            self._check_sum()

    # --- the row ---

    def columns(self) -> dict[str, object]:
        cols: dict[str, Any] = dict(self.swap.columns()) if self.swap is not None else {}
        with self._lock:
            cols.update(
                aswap_rule=self.rule, aswap_probe=self.probe,
                aswap_sum_checks=self._sum["checks"], aswap_sum_bad=self._sum["bad"],
                aswap_sum_worst_kib=self._sum["worst_kib"], aswap_sum_tol_pct=self.SUM_TOL_PCT,
                aswap_sum_tol_kib=self.SUM_TOL_KIB, aswap_sum_tol_vm_kib=self.SUM_TOL_VM_KIB,
                aswap_busy_left=self._busy_left, aswap_first_error=mh.safe_text(self._first_error),
                aswap_hook_calls=self._calls, aswap_hook_errors=self._errors,
            )
        why = []
        if cols["aswap_hook_errors"] > 0:
            why.append("hook_error")
        if cols["aswap_hook_calls"] == 0:
            why.append("no_hook_call")
        if cols.get("aswap_reclaim_refused", 0) + cols.get("aswap_reclaim_skipped", 0) > 0:
            why.append("reclaim_refused_or_skipped")
        if cols.get("aswap_readback_kib", 0) == 0 and cols.get("aswap_swap_out_kib", 0) > 0:
            why.append("no_readback_after_swap_out")
        if cols["aswap_sum_bad"] > 0:
            why.append("children_sum")
        cols.update(aswap_row_void=1 if why else 0, aswap_row_void_why=";".join(why))
        return cols

    # --- inside ---

    def _swap(self) -> AgentSwap:
        if self.swap is None:
            raise RuntimeError("swap_agent: the cell's set-up did not run")
        return self.swap

    def _pid(self, vm: mh.VmRef) -> int:
        with self._lock:
            return self._pids.get(vm.name) or vm.pid

    def _note(self, rec: dict[str, Any]) -> None:
        """Keep the first error line of the cell for the row."""
        if rec.get("error") and rec.get("status") != "vm_gone":
            with self._lock:
                if not self._first_error:
                    self._first_error = f"{rec.get('event')} {rec.get('vm')}: {rec.get('status')}: {rec['error']}"

    def _check_sum(self) -> None:
        """The VM folders' memory.current beside the run's. The run's cgroup also
        holds the kernel's data of each child cgroup, so the tolerance grows
        with the number of VM folders."""
        swap = self._swap()
        with self._lock:  # no VM folder is made during the read
            got = swap.memory_sum()
        parent, children = got["parent_kib"], got["children_kib"]
        diff = abs(parent - children) if parent is not None else 0
        allowed = 0 if parent is None else (
            parent * self.SUM_TOL_PCT // 100 + self.SUM_TOL_KIB + got["children"] * self.SUM_TOL_VM_KIB)
        bad = parent is None or got["children_unread"] > 0 or diff > allowed
        with self._lock:
            self._sum["checks"] += 1
            self._sum["bad"] += 1 if bad else 0
            self._sum["worst_kib"] = max(self._sum["worst_kib"], diff)

    def _mock_vm(self, swap: AgentSwap, folder: Path, pid: int) -> None:
        """The stand-in for one VM: its cgroup files and its /proc folder."""
        for fname, text in (
            ("cgroup.procs", f"{pid}\n"), ("memory.current", f"{MOCK_VM_BYTES}\n"),
            ("memory.swap.current", "0\n"), ("memory.reclaim", ""), ("memory.stat", "anon 0\n"),
        ):
            (folder / fname).write_text(text, encoding="utf-8")
        proc = swap.proc / str(pid)
        proc.mkdir()
        (proc / "maps").write_text("", encoding="utf-8")
        (proc / "pagemap").write_bytes(b"")
        total = swap.parent / "memory.current"
        total.write_text(f"{int(total.read_text(encoding='utf-8')) + MOCK_VM_BYTES}\n", encoding="utf-8")
