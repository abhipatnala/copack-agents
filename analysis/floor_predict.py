"""The cost model of the swap baseline and its predictions for new cells (experiment E2).

A live idle VM costs k MiB of host-kernel memory, which stays in RAM, and d MiB that can go to
swap. Under a memory limit of M MiB with S MiB of swap the baseline stops at the smaller of

    the swap-full stop       (M + S) over (d + k)
    the kernel-memory floor   M over k

and at the floor the swap in use is the floor times d. This module is the one place that holds
these formulas (``stop``, ``k_at_limit``). It makes three things with them:

  first  The prediction of the swap pilot as it was made before the runs at 65,536 open files:
         k from the setup check of 16 VMs on the first machine, d from five runs at 1,048,576
         open files, 8 bytes for each slot of the limit on open files. Beside what the runs gave,
         with a mark on the rows whose outcome no earlier run had shown.
  a      File A, the blind prediction for the cells of E2, from ``results/aws-pilots/`` alone,
         with the plan that is frozen with it: the cells, the bands, the miss rule, the launches.
         It holds no time and no path, so the same inputs give the same bytes.
  b      File B, the prediction from the setup checks of one launch: k and d as slopes between
         the harness rows of 16 and 64 started VMs, and the gate on the swap size. A harness row
         is written after a batch has ended its touches. A one-second sample can fall inside a
         batch, so file B reads no sample.

    python3 -m analysis.floor_predict first --results results
    python3 -m analysis.floor_predict a --results results --out results/e2/prediction-a.json
    python3 -m analysis.floor_predict b --file-a results/e2/prediction-a.json --launch f1 \\
        --check fd65536_touch36.5scattered_guest672=<density.csv> ... --out prediction-b-f1.json

What k and d follow (the terms of file A):

  k  The page tables of the VM process and of KVM follow the count of 2-MiB regions of the guest
     that hold a touched page, with one table of 4 KiB for each region in each of the two. The
     descriptor table follows the limit on open files. The rest follows neither.
  d  A fixed part, plus the pages that the touches leave dirty: heap pages, and the pages of the
     guest's two bookkeeping arrays (8 bytes and 1 byte for each heap page).

The guest draws the pages of a scattered touch with replacement, so it dirties fewer pages than
it draws. A dense touch is one run of the guest's virtual pages. The page tables follow the
guest's physical pages, so file A gives a dense cell a bracket and no point value. For each 16
launches the harness wakes one older VM again, and that VM touches 4 MiB more: about 1 VM in 18
at a stop has this second touch (``rewoken_share``). The guest is ``csrc/memtouch_vsock.c``, and
the harness ``benchmarks/density_stress.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

MIB = 1048576.0
PILOTS = "aws-pilots"
CELLS, ROWS, MODEL = "kvm_cells.csv", "kvm_rows.csv", "kvm_model.csv"
EARLIER = "density_c_1024.csv"  # the runs before the pilot, in the results folder
LIMIT_MB = 5120            # memory.max of the sandbox group in every pilot run
CHECK_LOW, CHECK_HIGH = 16, 64  # a slope is taken between the harness rows of these two counts of started VMs
PAGE_KIB, REGION_MB = 4, 2      # one last-level page table of 4 KiB maps one region of 2 MiB
GEN_BYTES, EVER_BYTES = 8, 1    # the guest's two bookkeeping arrays: bytes for each heap page
REWAKE_TOUCH_MB = 4.0           # what a VM touches when the harness wakes it again during the ramp
REWAKE_SHARE = 1 / 18           # the share of the VMs at a stop that were woken again (rewoken_share)
# The five runs behind the pilot's d, and the runs whose values at the stop are the columns of the paper's table of fields.
D_CELLS = ("s032_r1", "s096_r1", "s048_r1", "s064_r1", "s128_r1")
STOP_4096, STOP_65536 = "noswap_nofile4k", "s096_a"
# The run without swap at each limit on open files: its early rows give k at that limit.
ROW_CELLS = {4096: "noswap_nofile4k", 65536: "noswap_a", 1048576: "noswap_r1"}
FIRST_CHECK = "smoke"                       # the setup check of the first machine
FIRST_SWAPS_GIB = (0, 8, 32, 48, 64, 96, 128)
FIRST_SLOT_BYTES = 8.0                      # what the first prediction took for one slot of the limit
MIN_SAMPLES = 10                            # a run with fewer one-second samples has no stop from the sampler

# The miss rule. A cell misses when its stop is outside the band of the count, when the other
# thing stopped it, when k in the stop sample is outside its band, or when the swap is.
RULE = {
    "band_low_share": 0.97,       # the band of the count starts at band_low_share * N - band_batch_vms
    "band_batch_vms": 8,          # a stop is known to one batch. A floor cell's band ends at N + band_batch_vms:
    "band_high_share_swap_full": 1.03,  # every floor run of the pilot stopped under M over k. A swap-full cell's band has two equal sides
    "k_tolerance": 0.015,         # k in the stop sample, as a share of the predicted k
    "swap_tolerance": 0.05,       # a floor cell: swap in use, as a share of the predicted swap
    "swap_full_min_share": 0.99,  # a swap-full cell: the swap's peak (the column swap_peak_mb) over S
    "gate_swap_over_need": 1.15,  # file B: a floor cell runs only with S at this many times its need
    "husk_tolerance": 0.10,       # the husk control: k for each parked VM, as a share of the prediction
}
# What a cell's label `counted` says about the four parts of the miss rule.
COUNTED = {
    "yes": "held out: no pilot run was at this cell's setting, and all four parts test the model",
    "stop": "held out for the stop only: the cell's k is the k of a pilot run at the cell's own setting (H2b, H6) or that k less "
            "0.6% (H1), and for H6 d is the fitted d as well. So a hit on the part k repeats a measured value. The count, the "
            "kind and the swap are new: no pilot run reached this stop",
    "coarse": "held out, by a formula that no run supports yet: reported apart",
    "no": "the fitted setting: a control, never counted as a test of the model",
}
SMOKE = "smoke"  # the name of the smoke launch in the rows
LAUNCHES = {
    "smoke": {"count": 1, "names": [SMOKE]},
    "F": {"count": 3, "names": ["f1", "f2", "f3"]},
    "K": {"count": 2, "names": ["k1", "k2"]},
    "rules": ["every launch that starts is reported and scored",
              "the smoke launch's rows are never scored",
              "a launch runs a cell once, and a cell that failed is not run again in that launch"],
}
CONTROL_CELLS = [  # the K launches: the process stays and the guest is unmapped (the husk), beside three other ways to park
    {"cell": "K0", "mode": "husk_probe", "what": "does a parked husk have guest memory mapped; if it has, K1 and K2 are void"},
    {"cell": "K1", "mode": "husk_uffd", "max_vms": 256, "what": "kernel memory for each parked VM, by field"},
    {"cell": "K2", "mode": "husk_uffd", "max_vms": 2048, "what": "the same at 2,048 VMs"},
    {"cell": "K3", "mode": "V2_uffd_noswap", "max_vms": 2048, "what": "the freeze with exit"},
    {"cell": "K4", "mode": "V2_keepalive_noswap", "max_vms": 2048, "what": "the process stays with its dirty pages mapped"},
    {"cell": "C0", "what": "the process stays and its pages are in swap: the cell C0 of this file"},
]


class FloorError(ValueError):
    """An input that the model cannot be computed from."""


@dataclass(frozen=True)
class Setting:
    """What a setup check is made for: the settings that move k or d."""

    fd_limit: int = 65536
    touch_mb: float = 36.5
    touch: str = "scattered"   # scattered or dense, the harness's --touch
    guest_mem_mb: int = 672

    @property
    def key(self) -> str:
        return f"fd{self.fd_limit}_touch{self.touch_mb:g}{self.touch}_guest{self.guest_mem_mb}"


BASE = Setting()


@dataclass(frozen=True)
class Cell:
    """One cell of E2: its setting, its swap size, its memory limit, and how it counts."""

    name: str
    setting: Setting
    swap_gib: int
    counted: str               # no: fitted setting; yes: held out; stop: held out for the stop only; coarse
    role: str
    memory_max_mb: int = LIMIT_MB
    runs_if: str = ""
    bracket: bool = False      # no point value in file A: a bracket between the formula and the other reading


# The cells in the order of an F launch.
CELL_PLAN = (
    Cell("C0", BASE, 96, "no", "control at the fitted setting"),
    Cell("H1", Setting(fd_limit=2048), 128, "stop",
         "the jailer's default limit on open files, set without the jailer: the floor is at M over k, with the k of the run at 4,096"),
    Cell("H3", Setting(touch_mb=12.0), 32, "yes", "a smaller dirty set"),
    Cell("H4a", Setting(touch_mb=73.0), 96, "yes", "a larger dirty set, the swap-full stop"),
    Cell("H4b", Setting(touch_mb=73.0), 160, "yes", "a larger dirty set, the floor", runs_if="the swap file has 192 GiB"),
    Cell("H4b_s128", Setting(touch_mb=73.0), 128, "yes", "a larger dirty set, the floor", runs_if="the swap file has 144 GiB"),
    Cell("H2b", Setting(fd_limit=4096), 64, "stop",
         "the swap-full stop at 4,096 open files: the swap size is new, and k is the k of the run at this setting"),
    Cell("H6", BASE, 48, "stop", "another memory limit: only M is new, and k and d are C0's", memory_max_mb=2560),
    Cell("X2", Setting(touch_mb=0.5), 8, "yes", "a scattered touch that reaches under half of the regions", memory_max_mb=2560),
    Cell("X1", Setting(touch="dense"), 96, "yes", "dense touches; the guest's physical layout is not known, so a bracket",
         memory_max_mb=2560, bracket=True),
    Cell("G1", Setting(guest_mem_mb=2048), 48, "coarse", "a guest of 2,048 MiB, by the same rule of touched regions"),
)


# ---------------------------------------------------------------- the model


def stop(memory_max_mb: float, swap_mb: float, k: float, d: float) -> dict[str, float | str]:
    """Where the swap baseline stops: the count of live VMs, what stops it, and the swap in use (MiB)."""
    if min(memory_max_mb, k, d) <= 0 or swap_mb < 0:
        raise FloorError(f"the model needs a memory limit, k and d above 0 and no negative swap: {memory_max_mb}, {swap_mb}, {k}, {d}")
    floor, full = memory_max_mb / k, (memory_max_mb + swap_mb) / (d + k)
    if floor <= full:
        return {"vms": floor, "kind": "floor", "swap_in_use_mb": floor * d, "floor_vms": floor, "swap_full_vms": full,
                "floor_swap_mb": floor * d}
    return {"vms": full, "kind": "swap_full" if swap_mb else "no_swap", "swap_in_use_mb": swap_mb, "floor_vms": floor,
            "swap_full_vms": full, "floor_swap_mb": floor * d}


def k_at_limit(k_ref: float, limit_ref: int, limit: int, slot_bytes: float) -> float:
    """k at another limit on open files: each slot of the limit costs slot_bytes in the descriptor table."""
    return k_ref + (limit - limit_ref) * slot_bytes / MIB


def heap_mb(guest_mem_mb: int) -> int:
    """The heap that the test guest allocates, as benchmarks.mem_harness.Shape.heap_mb has it."""
    return guest_mem_mb - 160 if guest_mem_mb >= 320 else guest_mem_mb // 2


def _reached(draws: float, slots: float) -> float:
    """How many of `slots` equal slots get at least one of `draws` uniform draws."""
    return slots * (1.0 - (1.0 - 1.0 / slots) ** draws)


def rewoken_share(n_vms: int, every: int = 16) -> float:
    """The expected share of n_vms started VMs that the ramp woke again at least once. After each
    `every` launches the harness picks one VM of the older half. For a long ramp this is 1/18."""
    picks = n_vms // every
    woken = 0.0
    for vm in range(1, picks * every // 2 + 1):  # a VM is in the older half from the pick after 2 * vm launches
        never = 1.0
        for pick in range(max(1, -(-2 * vm // every)), picks + 1):
            never *= 1.0 - 2.0 / (pick * every)
        woken += 1.0 - never
    return woken / n_vms if n_vms else 0.0


def touch_of(s: Setting, rewoken: bool) -> tuple[float, float]:
    """One VM: the MiB that its touches leave dirty (heap pages and the pages of the two arrays),
    and the 2-MiB regions of the heap that they reach. `rewoken`: with the touch of one re-wake."""
    if s.touch not in ("scattered", "dense"):
        raise FloorError(f"unknown touch {s.touch!r}")
    pages = heap_mb(s.guest_mem_mb) * 1024 // PAGE_KIB
    per_page = PAGE_KIB * 1024
    regions, gen_pages, ever_pages = pages * PAGE_KIB / 1024 / REGION_MB, pages * GEN_BYTES / per_page, pages * EVER_BYTES / per_page
    first, again = min(round(s.touch_mb * 1024 / PAGE_KIB), pages), round(REWAKE_TOUCH_MB * 1024 / PAGE_KIB)
    if s.touch == "scattered":
        draws = first + (again if rewoken else 0)
        dirty = _reached(draws, pages) + _reached(draws, gen_pages) + _reached(draws, ever_pages)
        return dirty * PAGE_KIB / 1024, _reached(draws, regions)
    runs = [first] + ([again] if rewoken else [])  # each touch is one run of pages, and the two runs are apart
    heap_per_gen, heap_per_ever = per_page / GEN_BYTES, per_page / EVER_BYTES
    dirty = min(pages, sum(runs)) + min(gen_pages, sum(r / heap_per_gen + 1 for r in runs)) \
        + min(ever_pages, sum(r / heap_per_ever + 1 for r in runs))
    return dirty * PAGE_KIB / 1024, min(regions, sum(r * PAGE_KIB / 1024 / REGION_MB + 1 for r in runs))


def footprint(s: Setting) -> tuple[float, float]:
    """The mean over the VMs at a stop: MiB that the touches leave dirty, and 2-MiB regions that they reach."""
    once, twice = touch_of(s, False), touch_of(s, True)
    return ((1 - REWAKE_SHARE) * once[0] + REWAKE_SHARE * twice[0], (1 - REWAKE_SHARE) * once[1] + REWAKE_SHARE * twice[1])


@dataclass(frozen=True)
class Terms:
    """The measured terms of the model, each from a named run of the pilot."""

    k_rows: dict[int, float]   # limit on open files -> k as the slope of the early rows of the run without swap
    k_stop_4096: float         # k in the stop sample of the run at 4,096 (the paper's column)
    k_stop_65536: float        # the same at 65,536
    pagetables: float          # MiB for each VM at 65,536: page tables of the VM process
    sec_pagetables: float      # the same: KVM's second-stage page tables
    d_base: float              # MiB for each VM that can go to swap, at the base setting

    @property
    def slot_bytes(self) -> float:
        return (self.k_stop_65536 - self.k_stop_4096) * MIB / (65536 - 4096)

    @property
    def d_fixed(self) -> float:
        return self.d_base - footprint(BASE)[0]

    def k(self, s: Setting) -> float:
        """k for a setting: k at its limit, and two tables of 4 KiB for each region that its touches reach more than the base's."""
        k = self.k_rows[s.fd_limit] if s.fd_limit in self.k_rows else k_at_limit(self.k_stop_4096, 4096, s.fd_limit, self.slot_bytes)
        return k + 2 * (footprint(s)[1] - footprint(BASE)[1]) * PAGE_KIB / 1024

    def d(self, s: Setting) -> float:
        return self.d_fixed + footprint(s)[0]


# ---------------------------------------------------------------- the pilot's files


def read_tables(results_dir: Path | str) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    """The three files of the swap pilot, and the SHA-256 of each."""
    tables, shas = {}, {}
    for name in (CELLS, ROWS, MODEL):
        path = Path(results_dir) / PILOTS / name
        if not path.is_file():
            raise FloorError(f"no file {PILOTS}/{name} under the results folder")
        data = path.read_bytes()
        shas[name] = hashlib.sha256(data).hexdigest()
        tables[name] = list(csv.DictReader(data.decode("utf-8").splitlines()))
    return tables, shas


def earlier_swaps(results_dir: Path | str) -> set[int]:
    """The swap sizes (GiB) at which a run before the pilot had already stopped at an OOM kill."""
    path = Path(results_dir) / EARLIER
    if not path.is_file():
        raise FloorError(f"no file {EARLIER} under the results folder")
    known = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"].startswith("DONE:OOM") and r["mode"].startswith("S"):
                size = re.search(r"_swap_(\d+)g_", r["mode"])  # S0_noswap_golden has no swap
                known.add(int(size.group(1)) if size else 0)
    return known


def _num(row: dict[str, str], column: str, where: str) -> float:
    try:
        return float(row[column])
    except (KeyError, ValueError):
        raise FloorError(f"{where}: no number in the column {column}") from None


def calm_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The harness rows of a ramp while nothing was killed. The harness writes such a row when a
    batch has ended, its touches too."""
    return [r for r in rows if r.get("status") == "ok" and float(r.get("oom_kills") or 0) == 0]


def slope(rows: list[dict[str, str]], columns: tuple[str, ...], where: str, low: int = CHECK_LOW, high: int = CHECK_HIGH) -> float:
    """MiB for each VM between the harness rows of `low` and `high` started VMs: the sum of `columns`."""
    at = {}
    for r in calm_rows(rows):
        n = int(float(r.get("n_ok") or 0))
        if n in (low, high) and n not in at:
            if not r.get("live_vms"):
                raise FloorError(f"{where}: the row of {n} started VMs has no live count")
            if int(float(r["live_vms"])) != n:
                raise FloorError(f"{where}: the row of {n} started VMs has {r['live_vms']} live VMs")
            at[n] = sum(_num(r, c, f"{where}, row of {n} VMs") for c in columns)
    if len(at) != 2:
        raise FloorError(f"{where}: no calm row at {low} and at {high} started VMs")
    return (at[high] - at[low]) / (high - low)


def _cell(tables: dict[str, list[dict[str, str]]], name: str) -> dict[str, str]:
    found = [r for r in tables[CELLS] if r["cell"] == name]
    if len(found) != 1:
        raise FloorError(f"{CELLS}: {len(found)} rows for the cell {name}")
    return found[0]


def _rows(tables: dict[str, list[dict[str, str]]], name: str) -> list[dict[str, str]]:
    return [r for r in tables[ROWS] if r["cell"] == name]


def terms_of(tables: dict[str, list[dict[str, str]]]) -> Terms:
    at_stop = _cell(tables, STOP_65536)
    return Terms(
        k_rows={limit: slope(_rows(tables, cell), ("kernel_mb",), cell) for limit, cell in ROW_CELLS.items()},
        k_stop_4096=_num(_cell(tables, STOP_4096), "kernel_per_vm_mb", STOP_4096),
        k_stop_65536=_num(at_stop, "kernel_per_vm_mb", STOP_65536),
        pagetables=_num(at_stop, "pagetables_per_vm_mb", STOP_65536),
        sec_pagetables=_num(at_stop, "sec_pagetables_per_vm_mb", STOP_65536),
        d_base=sum(_num(_cell(tables, c), "slope_anon_plus_swap_mb", c) for c in D_CELLS) / len(D_CELLS),
    )


# ---------------------------------------------------------------- the first prediction


def first_inputs(tables: dict[str, list[dict[str, str]]]) -> tuple[float, float]:
    """k and d as the pilot's first prediction took them: the ratio in the last row of the first
    machine's setup check, and the mean slope that the model file records."""
    last = calm_rows(_rows(tables, FIRST_CHECK))[-1]
    fed = [r["value"] for r in tables[MODEL] if r["key"] == "swappable_mb_per_vm"]
    if len(fed) != 1:
        raise FloorError(f"{MODEL}: {len(fed)} rows with the key swappable_mb_per_vm")
    return _num(last, "kernel_mb", FIRST_CHECK) / _num(last, "n_ok", FIRST_CHECK), float(fed[0])


def first_prediction(tables: dict[str, list[dict[str, str]]], known_before: set[int]) -> list[dict[str, object]]:
    """The first prediction for each swap size, and each run of the second machine at 65,536 beside it.
    A row is blind when no run before the pilot had shown the outcome at its swap size."""
    k, d = first_inputs(tables)
    out: list[dict[str, object]] = []
    for swap_gib in FIRST_SWAPS_GIB:
        p = stop(LIMIT_MB, swap_gib * 1024, k, d)
        runs = [r for r in tables[CELLS] if r["mode"].startswith("S") and not r["extra_args"] and r["fd_limit"] == "65536"
                and r["status"].startswith("DONE:OOM") and int(float(r["swap_gib"])) == swap_gib]
        for r in sorted(runs, key=lambda r: r["cell"]):
            seen = _num(r, "live_vms_at_stop", r["cell"])
            used = _num(r, "swap_used_mb", r["cell"])
            # A run with fewer than MIN_SAMPLES one-second samples has no stop from the sampler: no error for it.
            resolved = _num(r, "samples", r["cell"]) >= MIN_SAMPLES
            out.append({"swap_gib": swap_gib, "blind": swap_gib not in known_before, "predicted_vms": p["vms"],
                        "predicted_kind": p["kind"], "predicted_swap_gib": float(p["swap_in_use_mb"]) / 1024, "cell": r["cell"],
                        "stop_vms": seen,
                        "stop_kind": "swap_full" if r["swap_full_at_stop"] == "1" else ("no_swap" if not swap_gib else "floor"),
                        "swap_gib_at_stop": used / 1024, "error_vms": seen / float(p["vms"]) - 1 if resolved else None,
                        "error_swap": used / float(p["swap_in_use_mb"]) - 1 if p["kind"] == "floor" else None})
    return out


def first_k_at_4096(tables: dict[str, list[dict[str, str]]]) -> tuple[float, float]:
    """The first prediction's k at 4,096 open files, and the k that the run there gave."""
    k, _ = first_inputs(tables)
    return k_at_limit(k, 65536, 4096, FIRST_SLOT_BYTES), _num(_cell(tables, STOP_4096), "kernel_per_vm_mb", STOP_4096)


def first_text(tables: dict[str, list[dict[str, str]]], known_before: set[int]) -> str:
    k, d = first_inputs(tables)
    lines = [f"the first prediction: k = {k:.3f} MiB (16 VMs, one setup check at 65,536 open files on the first machine: the kind "
             f"of file B), d = {d:.2f} MiB, memory limit {LIMIT_MB} MiB",
             f"blind: no run before the pilot had stopped at that swap size (the earlier runs: {EARLIER})",
             "swap_gib\tblind\tpredicted_vms\tpredicted_kind\tpredicted_swap_gib\tcell\tstop_vms\tstop_kind\tswap_gib_at_stop\t"
             "error_vms\terror_swap"]
    for r in first_prediction(tables, known_before):
        err = "" if r["error_swap"] is None else f"{100 * float(r['error_swap']):+.1f}%"
        err_vms = "too few samples" if r["error_vms"] is None else f"{100 * float(r['error_vms']):+.1f}%"
        lines.append(f"{r['swap_gib']}\t{'yes' if r['blind'] else 'no'}\t{float(r['predicted_vms']):.0f}\t{r['predicted_kind']}\t"
                     f"{float(r['predicted_swap_gib']):.1f}\t{r['cell']}\t{float(r['stop_vms']):.0f}\t{r['stop_kind']}\t"
                     f"{float(r['swap_gib_at_stop']):.2f}\t{err_vms}\t{err}")
    predicted, seen = first_k_at_4096(tables)
    lines.append(f"k at 4,096 open files: predicted {predicted:.2f} MiB, measured {seen:.3f} MiB, error {100 * (seen / predicted - 1):+.1f}%")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- one cell's prediction, files A and B


def predict_cell(memory_max_mb: float, swap_gib: float, k: float, d: float) -> dict[str, object]:
    """The prediction for one cell with its bands, in the form that both files hold and the score reads."""
    p = stop(memory_max_mb, swap_gib * 1024, k, d)
    n = float(p["vms"])
    high = n + RULE["band_batch_vms"] if p["kind"] == "floor" else RULE["band_high_share_swap_full"] * n + RULE["band_batch_vms"]
    out: dict[str, object] = {
        "k_mb": round(k, 4), "d_mb": round(d, 3), "vms": round(n, 1), "kind": p["kind"],
        "swap_in_use_gib": round(float(p["swap_in_use_mb"]) / 1024, 2),
        "floor_vms": round(float(p["floor_vms"]), 1), "swap_full_vms": round(float(p["swap_full_vms"]), 1),
        "floor_swap_gib": round(float(p["floor_swap_mb"]) / 1024, 2),
        "swap_over_need": round(swap_gib * 1024 / float(p["floor_swap_mb"]), 3),
        "band_vms": [round(RULE["band_low_share"] * n - RULE["band_batch_vms"], 1), round(high, 1)],
        "band_k_mb": [round(k * (1 - RULE["k_tolerance"]), 4), round(k * (1 + RULE["k_tolerance"]), 4)],
    }
    if p["kind"] == "floor":
        swap = float(p["swap_in_use_mb"]) / 1024
        out["band_swap_gib"] = [round(swap * (1 - RULE["swap_tolerance"]), 2), round(swap * (1 + RULE["swap_tolerance"]), 2)]
    else:
        out["swap_min_gib"] = round(RULE["swap_full_min_share"] * swap_gib, 2)
    return out


def bracket_cell(memory_max_mb: float, swap_gib: float, k: float, k_other: float, d: float) -> dict[str, object]:
    """A cell with no point value: between the formula's k and the middle of the two readings.

    The stop is at most the formula's (its band's upper end) and at least the stop for the mean of
    the formula's k and the other reading's k: nearer to the formula than to the other reading.
    """
    p = predict_cell(memory_max_mb, swap_gib, k, d)
    k_mid = (k + k_other) / 2
    low = stop(memory_max_mb, swap_gib * 1024, k_mid, d)
    if p["kind"] != "floor" or low["kind"] != "floor":
        raise FloorError("a bracket is for a cell that reaches the floor at both of its ends")
    p["bracket"] = "no point value: the stop is at most the formula's and at least the stop for the mean of the two readings' k"
    p["band_vms"] = [round(float(low["vms"]), 1), p["band_vms"][1]]  # type: ignore[index]
    p["band_k_mb"] = [p["band_k_mb"][0], round(k_mid, 4)]  # type: ignore[index]
    p["band_swap_gib"] = [round(float(low["swap_in_use_mb"]) / 1024 * (1 - RULE["swap_tolerance"]), 2), p["band_swap_gib"][1]]  # type: ignore[index]
    return p


def _settings(c: Cell) -> dict[str, object]:
    return {"cell": c.name, "counted": c.counted, "role": c.role, "setting": c.setting.key, "fd_limit": c.setting.fd_limit,
            "touch_mb": c.setting.touch_mb, "touch": c.setting.touch, "guest_mem_mb": c.setting.guest_mem_mb,
            "memory_max_mb": c.memory_max_mb, "swap_gib": c.swap_gib, **({"runs_if": c.runs_if} if c.runs_if else {})}


def file_a(tables: dict[str, list[dict[str, str]]], shas: dict[str, str], kit_archive_sha256: str = "") -> dict[str, object]:
    """File A: the blind prediction for every cell of E2, from the pilot's files alone, and the frozen plan."""
    t = terms_of(tables)
    tables_mb = t.pagetables + t.sec_pagetables
    husk = t.k_rows[65536] - tables_mb
    cells = []
    for c in CELL_PLAN:
        k, d = t.k(c.setting), t.d(c.setting)
        # The other reading: k does not follow the regions that the touch reaches.
        other = t.k(Setting(fd_limit=c.setting.fd_limit))
        if c.bracket:
            p = bracket_cell(c.memory_max_mb, c.swap_gib, k, other, d)
        else:
            p = predict_cell(c.memory_max_mb, c.swap_gib, k, d)
        if c.setting.guest_mem_mb == BASE.guest_mem_mb and abs(other - k) > 0.01:
            p["other_reading"] = {"what": "k does not follow the regions that the touch reaches", "k_mb": round(other, 4),
                                  "vms": round(float(stop(c.memory_max_mb, c.swap_gib * 1024, other, d)["vms"]), 1)}
        cells.append({**_settings(c), **p})
    base_dirty, base_regions = footprint(BASE)
    return {
        "file": "A",
        "experiment": "E2",
        "version": 1,
        "what": "The blind prediction of where the swap baseline stops in each cell, from the swap pilot's result files alone, "
                "and the plan that is frozen with it. Predictions, not measurements.",
        "script": "analysis/floor_predict.py",
        "inputs_sha256": {f"results/{PILOTS}/{name}": shas[name] for name in (CELLS, MODEL, ROWS)},
        "kit_archive_sha256": kit_archive_sha256,
        "kit_archive": "the SHA-256 of the archive that brings the code to each machine; empty until the kit is built",
        "replaces": f"the keys kernel_mb_per_vm_if_limit_2048 and floor_live_vms_predicted_limit_2048 of results/{PILOTS}/{MODEL}",
        "frozen": ["the cells and their order", "the bands", "the miss rule", "the launches and their counts", "the rules of the launches"],
        "launches": LAUNCHES,
        "model": {"swap_full_stop_vms": "(M + S) over (d + k)", "floor_vms": "M over k", "stop": "the smaller of the two",
                  "swap_in_use_at_the_floor": "floor_vms * d",
                  "k": "k at the cell's limit on open files, plus 4 KiB in each of the two page tables for each 2-MiB region of "
                       "the heap that the cell's touches reach more than the base setting's",
                  "d": "d_fixed_mb plus the MiB that the touches leave dirty: heap pages and the pages of the guest's two arrays",
                  "rewake": "a VM that the ramp woke again has one more scattered touch of rewake_touch_mb, or one more dense run"},
        "terms": {
            "k_rows_mb": {str(limit): round(k, 4) for limit, k in sorted(t.k_rows.items())},
            "k_rows_cells": {str(limit): cell for limit, cell in sorted(ROW_CELLS.items())},
            "k_rows_between_started_vms": [CHECK_LOW, CHECK_HIGH],
            "k_stop_mb": {"4096": t.k_stop_4096, "65536": t.k_stop_65536},
            "k_stop_cells": {"4096": STOP_4096, "65536": STOP_65536},
            "slot_bytes": round(t.slot_bytes, 3),
            "k_2048_mb": round(t.k(Setting(fd_limit=2048)), 4),
            "pagetables_mb": t.pagetables,
            "sec_pagetables_mb": t.sec_pagetables,
            "page_tables_share_of_k": round(tables_mb / t.k_stop_65536, 3),
            "fd_table_mb": {str(limit): round(limit * t.slot_bytes / MIB, 4) for limit in (2048, 4096, 65536)},
            "rest_mb": round(t.k_stop_65536 - tables_mb - 65536 * t.slot_bytes / MIB, 4),
            "d_base_mb": round(t.d_base, 3),
            "d_cells": list(D_CELLS),
            "dirty_base_mb": round(base_dirty, 3),
            "d_fixed_mb": round(t.d_fixed, 3),
            "regions_base": round(base_regions, 2),
            "rewake_touch_mb": REWAKE_TOUCH_MB,
            "rewake_share": round(REWAKE_SHARE, 4),
            "touches": {s.key: {"dirty_mb": round(footprint(s)[0], 3), "regions": round(footprint(s)[1], 2)}
                        for s in sorted({c.setting for c in CELL_PLAN}, key=lambda s: s.key)},
        },
        "rule": {**RULE,
                 "band_vms": "a floor cell: band_low_share * vms - band_batch_vms to vms + band_batch_vms; "
                             "a swap-full cell: the same lower end to band_high_share_swap_full * vms + band_batch_vms",
                 "miss": ["the stop is outside band_vms", "the other thing stopped the run than kind says",
                          "k in the stop sample is outside band_k_mb", "a floor cell: swap in use is outside band_swap_gib",
                          "a swap-full cell: the swap's peak (swap_peak_mb) is under swap_min_gib; a row with no peak is read by "
                          "the kernel's line on whether swap was full",
                          "a run that ended with no OOM kill and with more live VMs than the upper end of band_vms: "
                          "a miss on the count and on the kind"],
                 "no_stop": "a run with no stop to score (no OOM kill, at or under the upper end of band_vms; or fewer than "
                            f"{MIN_SAMPLES} one-second samples) has the verdict no_stop. It is its own verdict, reported beside "
                            "the misses, and it is never a hit",
                 "parts": "the score needs all four parts (count, kind, k, swap) for a hit in every cell, whatever counted says",
                 "stop": "live VMs in the last one-second sample before the first OOM kill"},
        "counted": COUNTED,
        "cells": cells,
        "control": {
            "cells": CONTROL_CELLS,
            "husk": {"what": "host-kernel memory for each parked VM of the husk control at 65,536 open files: k without the two page tables",
                     "k_mb": round(husk, 4), "share_of_k": round(husk / t.k_rows[65536], 3),
                     "band_k_mb": [round(husk * (1 - RULE["husk_tolerance"]), 4), round(husk * (1 + RULE["husk_tolerance"]), 4)]},
        },
    }


def dump(obj: dict[str, object]) -> str:
    return json.dumps(obj, indent=1) + "\n"


def file_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_slopes(rows: list[dict[str, str]], where: str) -> tuple[float, float | None]:
    """k and d of one setup check, from its harness rows. d is None when the rows have no column of anonymous memory."""
    k = slope(rows, ("kernel_mb",), where)
    if not rows or "anon_mb" not in rows[0]:
        return k, None
    return k, slope(rows, ("anon_mb", "swap_cur_mb") if "swap_cur_mb" in rows[0] else ("anon_mb",), where)


def file_b(a: dict[str, object], a_sha: str, checks: dict[str, list[dict[str, str]]], check_shas: dict[str, str],
           launch: str) -> dict[str, object]:
    """File B: each cell of file A again, with k and d from the setup check of its setting in this launch."""
    unknown = sorted(set(checks) - {c["setting"] for c in a["cells"]})  # type: ignore[union-attr]
    if unknown:
        raise FloorError(f"a setup check for a setting that file A does not have: {', '.join(unknown)}")
    cells = []
    for c in a["cells"]:  # type: ignore[union-attr]
        head = {key: c[key] for key in ("cell", "counted", "setting", "memory_max_mb", "swap_gib")}
        if c["setting"] not in checks:
            cells.append({**head, "gate": "no setup check for this setting"})
            continue
        k, d = check_slopes(checks[c["setting"]], f"setup check {c['setting']}")
        p = predict_cell(c["memory_max_mb"], c["swap_gib"], k, c["d_mb"] if d is None else d)
        gate = "run"
        if c["kind"] == "floor" and p["swap_over_need"] < RULE["gate_swap_over_need"]:
            gate = f"skip: the swap is {p['swap_over_need']} times what the floor needs, under {RULE['gate_swap_over_need']}"
        cells.append({**head, "d_source": "file A" if d is None else "harness rows of the setup check", **p, "gate": gate})
    return {"file": "B", "experiment": "E2", "version": 1, "launch": launch,
            "what": "The prediction from the setup checks of one launch: k and d as slopes between the harness rows of "
                    f"{CHECK_LOW} and {CHECK_HIGH} started VMs. Predictions, not measurements.",
            "script": "analysis/floor_predict.py", "file_a_sha256": a_sha,
            "checks_sha256": dict(sorted(check_shas.items())), "rule": a["rule"], "cells": cells}


# ---------------------------------------------------------------- the command


def _write(path: str, text: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("first", "a"):
        p = sub.add_parser(name)
        p.add_argument("--results", default="results", help="the results folder of the repository")
        if name == "a":
            p.add_argument("--out", required=True, help="file A, as JSON")
            p.add_argument("--kit-archive-sha256", default="", help="the SHA-256 of the kit's archive, when it is built")
    p = sub.add_parser("b")
    p.add_argument("--file-a", required=True)
    p.add_argument("--launch", required=True, help="the name of the launch, as it is in the rows")
    p.add_argument("--check", action="append", default=[], metavar="SETTING=CSV",
                   help="the density CSV (harness rows) of the setup check of one setting; once for each setting")
    p.add_argument("--out", required=True, help="file B, as JSON")
    args = ap.parse_args(argv)
    try:
        if args.what == "b":
            a_bytes = Path(args.file_a).read_bytes()
            checks, shas = {}, {}
            for item in args.check:
                setting, _, path = item.partition("=")
                if setting in checks:
                    raise FloorError(f"two setup checks for the setting {setting}: a launch has one for each setting")
                data = Path(path).read_bytes()
                checks[setting], shas[setting] = list(csv.DictReader(data.decode("utf-8").splitlines())), hashlib.sha256(data).hexdigest()
            b = file_b(json.loads(a_bytes), hashlib.sha256(a_bytes).hexdigest(), checks, shas, args.launch)
            _write(args.out, dump(b))
            for c in b["cells"]:  # type: ignore[union-attr]
                print(f"{c['cell']}: {c['gate']}")
            return 0
        tables, shas = read_tables(args.results)
        if args.what == "first":
            sys.stdout.write(first_text(tables, earlier_swaps(args.results)))
        else:
            if args.kit_archive_sha256 and (len(args.kit_archive_sha256) != 64 or set(args.kit_archive_sha256) - set("0123456789abcdef")):
                raise FloorError("--kit-archive-sha256 is not a SHA-256 in lower-case hex")
            _write(args.out, dump(file_a(tables, shas, args.kit_archive_sha256)))
    except (FloorError, OSError, json.JSONDecodeError) as exc:
        print(f"floor_predict: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
