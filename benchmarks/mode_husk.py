"""The husk control (experiment E-MEM-8): is it the exit, or the unmapping?

A frozen CoPack VM has no process and no mapped guest memory. This mode keeps
the first and still has the second. It runs CoPack's freeze as it is (the base
mode V2_uffd_noswap): the delta is written and the VM process ends. Then, in
the park hook, the coordinator starts the VM process again from the saved
state, with the Uffd backend and no resume. The process, the KVM VM and its
memory slots exist, no vCPU has run, and the pager has served no page. The
next wake of the VM sends the one resume.

So the control reaches the unmapped state by exit and restart, and not in
place. The pager process must stay beside the parked VM: Firecracker's Uffd
backend needs it for the life of the VM.

For each parked VM the contract row carries what the control must show on a
real host, read from /proc right after the load: the process's resident
memory, its page tables, its FDSize, and how much of the guest's memory is
mapped. That last number must be at or below a bound (MAPPED_BOUND_KIB), or
the run does not measure the control.
`benchmarks/husk_probe.py` asks that question alone on a new host.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from benchmarks import mem_harness as mh
from copack_agents.fc_coordinator import FCCoordinator

# One reading of a parked VM, in this order in the row. Sizes are in KiB.
VM_FIELDS = (
    "pid",               # the VM process (Firecracker)
    "vm_rss_kib",        # its resident memory (VmRSS)
    "vm_rss_anon_kib",   # the anonymous part of that (RssAnon)
    "vm_pte_kib",        # its page tables (VmPTE)
    "fdsize",            # slots of its descriptor table (FDSize), a count
    "guest_map_kib",     # size of its mappings that userfaultfd serves: the guest's memory
    "guest_mapped_kib",  # how much of them is resident or in swap; see MAPPED_BOUND_KIB
    "pager_rss_kib",     # the pager beside it: resident memory
    "pager_pte_kib",     # and page tables
    "guest_page_kib",    # page size of the guest's mappings (KernelPageSize); the bound is for 4
)
# The bound was fixed before any probe ran: a parked VM counts as the
# control when it maps at most this much guest memory, with 4 KiB pages. A load
# on an x86 host can fault a page or two for the KVM clock. This is the one place
# of the bound: the row carries it, and the probe's verdict reads it from the row.
MAPPED_BOUND_KIB = 64
_STATUS_KEYS = ("VmRSS", "RssAnon", "VmPTE", "FDSize")


def read_status(pid: int, proc_root: str | Path = "/proc") -> dict[str, int]:
    """VmRSS, RssAnon and VmPTE (KiB) and FDSize (a count) of a process."""
    out: dict[str, int] = {}
    for line in (Path(proc_root) / str(pid) / "status").read_text(encoding="ascii").splitlines():
        key, _, rest = line.partition(":")
        if key in _STATUS_KEYS:
            out[key] = int(rest.split()[0])
    missing = [k for k in _STATUS_KEYS if k not in out]
    if missing:
        raise ValueError(f"the status of process {pid} has no {', '.join(missing)}")
    return out


def read_guest_map(pid: int, proc_root: str | Path = "/proc") -> tuple[int, int, int]:
    """(size, mapped, page size) in KiB of the guest's memory in a VM process.

    The guest's memory is every mapping that is registered with userfaultfd
    for missing pages: `um` in the VmFlags line of /proc/<pid>/smaps. With the
    Uffd backend Firecracker registers all guest memory that way, and nothing
    else. `mapped` is what the process holds of it: resident pages and pages in
    swap. A page that the pager has not served is in neither. The page size is
    the largest KernelPageSize of those mappings, and 0 when there is none.
    """
    size = mapped = page = cur_size = cur_held = cur_page = 0
    for line in (Path(proc_root) / str(pid) / "smaps").read_text(encoding="ascii").splitlines():
        key, _, rest = line.partition(":")
        if key == "Size":
            cur_size, cur_held, cur_page = int(rest.split()[0]), 0, 0
        elif key in ("Rss", "Swap"):
            cur_held += int(rest.split()[0])
        elif key == "KernelPageSize":
            cur_page = int(rest.split()[0])
        elif key == "VmFlags" and "um" in rest.split():
            size += cur_size
            mapped += cur_held
            page = max(page, cur_page)
    return size, mapped, page


def read_vm(fc_pid: int, pager_pid: int, proc_root: str | Path = "/proc") -> dict[str, int]:
    """One reading of a parked VM: the fields of VM_FIELDS."""
    status = read_status(fc_pid, proc_root)
    guest_map, guest_mapped, guest_page = read_guest_map(fc_pid, proc_root)
    pager = read_status(pager_pid, proc_root) if pager_pid > 0 else {"VmRSS": 0, "VmPTE": 0}
    return {
        "pid": fc_pid,
        "vm_rss_kib": status["VmRSS"],
        "vm_rss_anon_kib": status["RssAnon"],
        "vm_pte_kib": status["VmPTE"],
        "fdsize": status["FDSize"],
        "guest_map_kib": guest_map,
        "guest_mapped_kib": guest_mapped,
        "pager_rss_kib": pager["VmRSS"],
        "pager_pte_kib": pager["VmPTE"],
        "guest_page_kib": guest_page,
    }


def load_unresumed(coord: FCCoordinator, rec: Any) -> None:
    """Start a frozen VM's process again from its snapshot and leave it paused.

    shortcut: this is a private call of the coordinator (`_restore_frozen` with
    the keyword `resume_vm`). The base class is named
    because the harness's subclass replaces the method without the keyword.
    Replace it when the coordinator has a public call for a load without a
    resume. tests/test_mode_husk.py fails when the coordinator's side changes.
    """
    FCCoordinator._restore_frozen(coord, rec, resume_vm=False)


@mh.register_mode
class HuskMode(mh.ModeHooks):
    # Not plain "husk": a test of the registry registers a class of that name itself.
    name = "husk_uffd"
    base = "V2_uffd_noswap"  # CoPack's freeze, no prefetch at a wake

    # The object of the newest cell in this process, for the probe.
    last: "HuskMode | None" = None
    mapped_bound_kib = MAPPED_BOUND_KIB

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        super().__init__(parent_cgroup, runtime)
        self._lock = threading.Lock()  # parked() runs in the coordinator's threads
        self.parks = 0   # loads without a resume that this mode made
        self.reads = 0   # of them, those whose processes were read from /proc
        self.park_errors = 0  # park hooks that raised: the load or the reading failed
        self.vms: dict[str, dict[str, int]] = {}  # VM name -> its newest reading
        self.guest_map_min = -1    # over every reading, not only the newest of a VM
        self.guest_mapped_max = -1
        self.guest_page_max = 0
        self.mapped_bound_kib = HuskMode.mapped_bound_kib  # the probe can set the class's value
        self._parked_pid: dict[str, int] = {}  # VM name -> the process that its park loaded
        self.dead_wakes = 0  # wakes that found that process gone and loaded again
        HuskMode.last = self

    def parked(self, vm: mh.VmRef) -> None:
        """The coordinator has frozen the VM: its delta is committed and its
        process is gone. Bring the process back, paused, and read it."""
        try:
            self._park(vm)
        except Exception:
            # The harness counts the error and goes on. The VM then stays a plain
            # frozen VM, so the cell is not the control: the row must say so.
            with self._lock:
                self.park_errors += 1
            raise

    def _park(self, vm: mh.VmRef) -> None:
        coord = self.coordinator
        if coord is None:
            raise RuntimeError("the husk mode needs the run's coordinator: its base is a scheduled mode")
        rec = coord._agents[vm.name]
        load_unresumed(coord, rec)
        with self._lock:
            self.parks += 1
            self._parked_pid[vm.name] = rec.fc_pid
        if rec.fc_pid <= 0:
            return  # the stand-in runtime has no process to read
        reading = read_vm(rec.fc_pid, rec.uffd_pid)
        with self._lock:
            self.reads += 1
            self.vms[vm.name] = reading
            size = reading["guest_map_kib"]
            self.guest_map_min = size if self.reads == 1 else min(self.guest_map_min, size)
            self.guest_mapped_max = max(self.guest_mapped_max, reading["guest_mapped_kib"])
            self.guest_page_max = max(self.guest_page_max, reading["guest_page_kib"])

    def before_rewake(self, vm: mh.VmRef) -> None:
        """The coordinator has woken the VM. If its process is not the one that
        the park loaded, the husk had died, and the wake loaded the snapshot again."""
        with self._lock:
            parked_pid = self._parked_pid.pop(vm.name, 0)
            if parked_pid > 0 and vm.pid != parked_pid:
                self.dead_wakes += 1

    def columns(self) -> dict[str, object]:
        with self._lock:
            vms = {name: dict(r) for name, r in self.vms.items()}
            parks, reads, park_errors = self.parks, self.reads, self.park_errors
            map_min, mapped_max, page_max = self.guest_map_min, self.guest_mapped_max, self.guest_page_max
            dead_wakes = self.dead_wakes
        coord = self.coordinator
        stats = getattr(coord, "stats", None)
        out: dict[str, object] = {
            "husk_parks": parks,
            "husk_reads": reads,
            "husk_park_errors": park_errors,
            # The coordinator's own counts. They are the parks, and the wakes
            # from a husk: each such wake sent one resume.
            "husk_unresumed_loads": int(getattr(stats, "unresumed_loads", 0)),
            "husk_resumes_sent": int(getattr(stats, "resumes_sent", 0)),
            "husk_guest_mem_kib": int(getattr(getattr(coord, "cfg", None), "guest_mem_mb", 0) * 1024),
            # Over every reading of the cell. Empty when no process was read.
            "husk_guest_map_kib_min": map_min if reads else "",
            "husk_guest_mapped_kib_max": mapped_max if reads else "",
            "husk_guest_page_kib_max": page_max if reads else "",
            # The row's rule: husk_guest_mapped_kib_max is at or below this bound,
            # and the pages are 4 KiB.
            "husk_mapped_bound_kib": self.mapped_bound_kib,
            # Wakes that found the husk's process dead and loaded the snapshot again.
            "husk_dead_wakes": dead_wakes,
            # VMs that admission let in above its rule (also in coordinator_summary).
            # With every VM a husk, a wake can go in above the cap.
            "husk_admission_escapes": int(getattr(stats, "admission_escapes", 0)),
            "husk_vms_read": len(vms),
            # The newest reading of each VM that was parked: its name, then VM_FIELDS.
            "husk_vm_fields": ",".join(("name",) + VM_FIELDS),
            "husk_vm_rows": [[name] + [r[f] for f in VM_FIELDS] for name, r in sorted(vms.items())],
        }
        for field in ("vm_rss_kib", "vm_pte_kib", "fdsize", "pager_rss_kib", "pager_pte_kib"):
            values = sorted(r[field] for r in vms.values())
            out[f"husk_{field}_p50"] = values[len(values) // 2] if values else ""
            out[f"husk_{field}_max"] = values[-1] if values else ""
        return out
