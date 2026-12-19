"""Probe for the first real host: does a loaded and not resumed VM map no guest memory there?

    python3 -m benchmarks.husk_probe [--husk-bound-kib N] [any switch of benchmarks.density_stress]

Give it the switches of a density run on that host (work folder, kernel, root
file system, result files) and leave out the mode, the VM count and the memory
cap. The probe runs one small cell of the husk mode through the density
harness: 32 VMs under a cap of 1024 MiB, so that the coordinator parks some of
them. For each parked VM the mode reads the process from /proc right after the
load (benchmarks/mode_husk.py).

"No guest memory" has a bound. A load on an x86 host can fault a page or two
for the KVM clock. So a parked VM counts as the control when it maps at most
64 KiB of guest memory, with 4 KiB pages (mode_husk.MAPPED_BOUND_KIB, a bound
that was fixed before any probe ran). --husk-bound-kib is for another bound.
The cell's row then carries that bound.

The last line is the answer, with the largest number that the probe read:

    HUSK_PROBE yes: ...   every parked VM process was read, all of the guest's
                          memory is in mappings that userfaultfd serves, their
                          pages are 4 KiB, and no VM maps more than the bound
    HUSK_PROBE no: ...    anything else, with the reason

The exit code is 0 for yes and 1 for no. Start no measured run of the husk
mode on a host before this line says yes there: a husk that maps guest memory
does not measure the control. A kit chains on the exit code:

    python3 -m benchmarks.husk_probe ... && python3 -m benchmarks.density_stress --modes husk_uffd ...

With -h or --help the exit code is 0 too, and no probe runs. So a caller
also matches the line `HUSK_PROBE yes`, and does not rest on the exit code
alone.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from benchmarks import density_stress
from benchmarks import mem_harness as mh

MODE = "husk_uffd"
SMALL_CELL = ["--max-vms", "32", "--memory-max-mb", "1024"]


def verdict(cols: dict[str, Any] | None, rc: int) -> tuple[bool, str]:
    """(yes or no, the reason) from the husk mode's columns and the run's exit code."""
    if cols is None:
        return False, "the husk mode did not run"
    parks, reads = int(cols["husk_parks"]), int(cols["husk_reads"])
    guest, bound = int(cols["husk_guest_mem_kib"]), int(cols["husk_mapped_bound_kib"])
    facts = f"{parks} park(s), {reads} read from /proc"
    if reads:
        facts += f", guest memory mapped at most {cols['husk_guest_mapped_kib_max']} KiB"
    if rc != 0:
        return False, f"the probe's run ended with exit code {rc}; {facts}"
    if int(cols["husk_park_errors"]) != 0:
        return False, f"{cols['husk_park_errors']} park hook(s) failed; {facts}"
    if parks == 0:
        return False, "no VM was parked: lower --memory-max-mb or raise --max-vms"
    if reads != parks:
        return False, f"not every parked VM process was read: {facts}"
    map_min, mapped_max = int(cols["husk_guest_map_kib_min"]), int(cols["husk_guest_mapped_kib_max"])
    page = int(cols["husk_guest_page_kib_max"])
    if guest <= 0 or map_min < guest:
        return False, (f"the mappings that userfaultfd serves hold {map_min} KiB of a guest of "
                       f"{guest} KiB, so the rest of the guest's memory was not read; {facts}")
    if page != 4:
        return False, (f"the guest's memory is in pages of {page} KiB, and the bound of {bound} KiB "
                       f"is for pages of 4 KiB; {facts}")
    if mapped_max > bound:
        return False, f"a parked VM maps more guest memory than the bound of {bound} KiB; {facts}"
    return True, (f"{facts} of {guest} KiB, the bound is {bound} KiB; process resident "
                  f"at most {cols['husk_vm_rss_kib_max']} KiB, page tables at most "
                  f"{cols['husk_vm_pte_kib_max']} KiB, FDSize at most {cols['husk_fdsize_max']}")


def line(cols: dict[str, Any] | None, rc: int) -> str:
    ok, why = verdict(cols, rc)
    return f"HUSK_PROBE {'yes' if ok else 'no'}: {why}"


def bound_switch(argv: list[str]) -> tuple[int | None, list[str]]:
    """Take the probe's own switch out of `argv`. The rest is the density harness's."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--husk-bound-kib", type=int, default=None)
    own, rest = ap.parse_known_args(argv)
    if own.husk_bound_kib is not None and own.husk_bound_kib < 0:
        raise ValueError(f"--husk-bound-kib cannot be negative: {own.husk_bound_kib}")
    return own.husk_bound_kib, rest


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:  # the probe's own two lines, then the density harness's switches
        print("usage: python3 -m benchmarks.husk_probe [--husk-bound-kib N] [any switch of benchmarks.density_stress]")
        print("  --husk-bound-kib N    the most guest memory in KiB that a parked VM may map "
              "(default: mode_husk.MAPPED_BOUND_KIB)", flush=True)
        try:
            density_stress.main(["--help"])
        except SystemExit:
            pass
        return 0
    cols: dict[str, Any] | None = None
    rc = 1
    try:
        bound, rest = bound_switch(argv)
        mh.base_mode(MODE)  # loads the mode files; an unknown mode is refused here
        cls = mh.MODE_HOOKS[MODE]
        cls.last, default_bound = None, cls.mapped_bound_kib
        try:
            if bound is not None:
                cls.mapped_bound_kib = bound  # the cell's mode object takes it, and its row carries it
            # A switch that the caller gives after these replaces the probe's value.
            rc = density_stress.main(["--modes", MODE, *SMALL_CELL, *rest])
        finally:
            cls.mapped_bound_kib = default_bound
        cols = cls.last.columns() if cls.last is not None else None
    except (Exception, SystemExit) as exc:  # the last line must be the answer
        print(f"husk probe: {type(exc).__name__}: {mh.safe_text(str(exc))}", flush=True)
    print(line(cols, rc), flush=True)
    return 0 if verdict(cols, rc)[0] else 1


if __name__ == "__main__":
    raise SystemExit(main())
