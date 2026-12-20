"""OLD numbers: every number the paper takes from the result files of df43d56.

Each number is computed here from the loaded files. Nothing is typed. A number
keeps one or more "audit views": the text with which the numbers audit names
the same value, and the value in the audit's sign. The test
tests/test_analysis_macros.py compares every view with the audit's recomputed
value in analysis/reference/audit_rows.json.

Density values are read from the last CSV row of a mode (the row id is a line
number). The audit read the summary JSON, which holds the same rows.

``Gain`` is an improvement in percent: positive is better. For a metric where
lower is better it is the reduction against the baseline. ``Diff`` is a plain
difference, treatment minus baseline, in the metric's unit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import naming
from .loaders import OldResults
from .macros import Macro

CAP_MB = 5120.0  # the 5.0 GiB memory cap of every density run; a setting, not a result
ADAPTIVE = -1  # decimals: 2 below 10, else 1

_AUDIT_FILE = {
    "dc": "density_c_1024.summary.json", "dcs": "density_c_1024_v22_smart.summary.json",
    "dp": "density_py.summary.json", "dps": "density_py_v22_smart.summary.json",
    "fc": "fc_micro_v2.json:integrity",
}


@dataclass
class V:
    """A value, the audit's name for it, and the rows it comes from."""

    val: float
    audit: str
    rows: list[tuple[str, str]]  # (file, row id)


@dataclass
class OldNumber:
    name: str
    value: float
    decimals: int
    rows: list[tuple[str, str]]
    claims: tuple[str, ...]
    views: list[tuple[str, float]] = field(default_factory=list)

    @property
    def src(self) -> str:
        by_file: dict[str, list[str]] = {}
        for f, rid in self.rows:
            ids = by_file.setdefault(f, [])
            if rid and rid not in ids:
                ids.append(rid)
        parts = []
        for f in sorted(by_file):
            ids = sorted(by_file[f], key=lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s))
            parts.append(f + (":" + ",".join(ids) if ids else ""))
        return "+".join(parts)

    def macro(self) -> Macro:
        return Macro(self.name, naming.fmt_value(self.value, self.decimals), self.src, "-", self.claims, "OLD")


class _Builder:
    def __init__(self, old: OldResults) -> None:
        self.old = old
        self.out: list[OldNumber] = []
        self.cell_tokens: set[str] = set()

    # ---- values, with the audit's wording for each
    def audit_file(self, ds: str) -> str:
        return _AUDIT_FILE.get(ds, self.old.ds[ds].file.rsplit("/", 1)[-1])

    def cell(self, ds: str, key: object, column: str, div: float = 1.0) -> V:
        d = self.old.ds[ds]
        raw = float(d.rows[key][column])  # type: ignore[arg-type]
        k = ",".join(str(x) for x in key) if isinstance(key, tuple) else key
        text = f"{self.audit_file(ds)} [{k}] {column}"
        if div != 1.0:
            text += f" / {div:g}"
        return V(raw / div, text, [(d.file, d.ids[key])])

    def status(self, ds: str, key: str, pattern: str) -> V:
        d = self.old.ds[ds]
        st = str(d.rows[key]["status"])
        m = re.search(pattern, st)
        if not m:
            raise ValueError(f"{d.file} [{key}]: status {st!r} does not match {pattern!r}")
        return V(int(m.group(1)), f"{self.audit_file(ds)} [{key}] status '{st}'", [(d.file, d.ids[key])])

    def colmax(self, ds: str, mode: str, column: str) -> V:
        d = self.old.ds[ds]
        rows = [(n, float(r[column])) for n, r in self.old.series[ds] if r["mode"] == mode]
        n, top = max(rows, key=lambda t: t[1])
        name = d.file.rsplit("/", 1)[-1]
        return V(top, f"{name} max {column} over {len(rows)} rows mode={mode}", [(d.file, str(n))])

    @staticmethod
    def red(a: V, b: V) -> V:  # percent reduction of a against b
        return V((1 - a.val / b.val) * 100, f"(1 - {a.val:g}/{b.val:g})x100; {a.audit} vs {b.audit}", a.rows + b.rows)

    @staticmethod
    def chg(a: V, b: V) -> V:  # signed percent change of a against b
        return V((a.val / b.val - 1) * 100, f"({a.val:g}/{b.val:g} - 1)x100; {a.audit} vs {b.audit}", a.rows + b.rows)

    @staticmethod
    def rat(a: V, b: V) -> V:
        return V(a.val / b.val, f"{a.val:g}/{b.val:g}; {a.audit} vs {b.audit}", a.rows + b.rows)

    @staticmethod
    def dif(a: V, b: V) -> V:
        return V(a.val - b.val, f"{a.val:g} - {b.val:g}; {a.audit} vs {b.audit}", a.rows + b.rows)

    def share(self, ds: str, part: str, whole: str = "evictions") -> V:
        p, w = self.cell(ds, "all", part), self.cell(ds, "all", whole)
        return V(100 * p.val / w.val, f"100x{p.val:g}/{w.val:g}; {self.audit_file(ds)} {part}/{whole}", p.rows)

    # ---- numbers
    def add(self, name: str, v: V, decimals: int, claims: str, *more: V) -> None:
        views = [(x.audit, x.val) for x in (v,) + more]
        self.out.append(OldNumber(name, v.val, decimals, v.rows, tuple(c for c in claims.split(",") if c), views))

    def name(self, area: str, cell: list[str], metric: str, stat: str = "") -> str:
        for token in cell:  # every cell token is in naming.CELL_TOKENS or made by one of its rules
            if not naming.is_cell_token(token):
                raise ValueError(f"cell token {token!r} is not in naming.CELL_TOKENS")
            self.cell_tokens.add(token)
        return naming.macro_name(area, cell, metric, stat, old=True)

    def gain(self, area: str, cell: list[str], column: str, a: V, b: V, claims: str, *, lower: bool) -> None:
        """Improvement of a against b in percent. The audit has it as a reduction or as a change."""
        metric = naming.metric_token(column)
        if lower:
            red, chg = self.red(a, b), self.chg(a, b)
            # Second view: the audit also prints this number as a signed change (minus the gain).
            self.add(self.name(area, cell, metric, "Gain"), red, 1, claims, chg)
        else:
            self.add(self.name(area, cell, metric, "Gain"), self.chg(a, b), 1, claims)


def _columns(b: _Builder, area: str, cell: list[str], ds: str, key: object, cols, claims: str,
             col_claims: dict[str, str] | None = None) -> None:
    """One number per results column. A column in milliseconds with ``sec`` set is printed in seconds.

    ``col_claims`` gives other claim ids for some columns.
    """
    for col, dec, sec in cols:
        if col not in b.old.ds[ds].rows[key] or str(b.old.ds[ds].rows[key][col]) == "":
            continue
        cl = (col_claims or {}).get(col, claims)
        v = b.cell(ds, key, col, 1000) if sec else b.cell(ds, key, col)
        if dec == ADAPTIVE:  # as the paper's tables print seconds: 9.55 s but 11.6 s
            dec = 2 if abs(v.val) < 10 else 1
        # A time carries its unit token: Sec for a millisecond column printed in seconds, else the column's.
        b.add(b.name(area, cell, naming.value_token(col, "Sec" if sec else None)), v, dec, cl)


def _density(b: _Builder) -> None:
    cols = [("n_ok", 0, 0), ("oom_kills", 0, 0), ("live_vms", 0, 0), ("ram_peak_mb", 0, 0), ("kernel_mb", 0, 0),
            ("swap_peak_mb", 0, 0), ("disk_delta_gb", 2, 0), ("wake_p50_ms", 1, 0), ("wake_p95_ms", 1, 0),
            ("elapsed_s", 1, 0), ("coord_rss_mb", 1, 0)]
    modes = [("S0_noswap_unique", "NoSwapUniq"), ("S0_noswap_golden", "NoSwapGold"),
             ("S1_swap_8g_golden", "SwapEightG"), ("S2_swap_32g_golden", "SwapThreeTwoG"), ("V2_uffd_noswap", "Base")]
    # Table 1 is claim M21. The CoPack rows' VM and OOM counts are also claim M4.
    m4 = {"n_ok": "M4", "oom_kills": "M4", "swap_peak_mb": "M6"}
    for ds, wl in (("dc", "C"), ("dp", "Py")):
        for mode, tok in modes:
            if mode in b.old.ds[ds].rows:
                _columns(b, "Den", [tok, wl], ds, mode, cols, "M21", m4 if tok == "Base" else None)
    for ds, wl in (("dcs", "C"), ("dps", "Py")):
        _columns(b, "Den", ["Clus", wl], ds, "V2_smart_uffd_noswap", cols, "M21", m4)

    s2, s1, base, clus = "S2_swap_32g_golden", "S1_swap_8g_golden", "V2_uffd_noswap", "V2_smart_uffd_noswap"
    n = b.name
    b.add(n("Den", ["SwapThreeTwoG", "C"], "OomAt"), b.status("dc", s2, r"N=(\d+)"), 0, "M1")
    b.add(n("Den", ["SwapEightG", "C"], "OomAt"), b.status("dc", s1, r"N=(\d+)"), 0, "M3")
    b.add(n("Den", ["SwapEightG", "Py"], "OomAt"), b.status("dp", s1, r"N=(\d+)"), 0, "M3")
    b.add(n("Den", ["Base", "C"], "Verified"), b.status("dc", base, r"CAP_OK:(\d+)/"), 0, "M22")
    b.add(n("Den", ["Base", "Py"], "Verified"), b.status("dp", base, r"CAP_OK:(\d+)/"), 0, "M22")
    b.add(n("Den", ["SwapThreeTwoG", "C"], "KernelGib"), b.cell("dc", s2, "kernel_mb", 1024), 2, "M1")
    b.add(n("Den", ["SwapEightG", "C"], "KernelGib"), b.cell("dc", s1, "kernel_mb", 1024), 2, "M3")
    b.add(n("Den", ["Base", "C"], "KernelGib"), b.cell("dc", base, "kernel_mb", 1024), 2, "M5")
    b.add(n("Den", ["SwapThreeTwoG", "C"], "SwapPeakGib"), b.cell("dc", s2, "swap_peak_mb", 1024), 1, "M1")
    k2 = b.cell("dc", s2, "kernel_mb")
    b.add(n("Den", ["SwapThreeTwoG", "C"], "KernelCapPct"),
          V(100 * k2.val / CAP_MB, f"100 x kernel_mb/5120; {b.audit_file('dc')} [{s2}]", k2.rows), 1, "M1")
    b.add(n("Den", ["SwapThreeTwoG", "C"], "KernelPerVm"), b.rat(k2, b.cell("dc", s2, "n_ok")), 2, "M2")
    pk_lo, pk_hi = b.colmax("dc", base, "kernel_mb"), b.colmax("dcs", clus, "kernel_mb")
    b.add(n("Den", ["Base", "C"], "KernelPeak"), pk_lo, 0, "M5")
    b.add(n("Den", ["Clus", "C"], "KernelPeak"), pk_hi, 0, "M5")
    b.add(n("Den", ["Base", "C"], "KernelPeakGib"),
          V(pk_lo.val / 1024, f"max kernel_mb {base} / 1024; density_c_1024.csv", pk_lo.rows), 2, "M5")
    b.add(n("Den", ["Base", "C"], "Kernel", "Ratio"), b.rat(k2, b.cell("dc", base, "kernel_mb")), 1, "M5")
    b.add(n("Den", ["Clus", "C"], "KernelPeak", "Ratio"), b.rat(k2, pk_hi), 1, "M5")
    kp, np_ = b.cell("dp", s1, "kernel_mb"), b.cell("dp", s1, "n_ok")
    b.add(n("Den", ["SwapEightG", "Py"], "KernelPerVm"), b.rat(kp, np_), 2, "M23")
    full = b.cell("dp", base, "n_ok")  # the Python target: 512 VMs
    b.add(n("Den", ["SwapEightG", "Py"], "KernelProjected"),
          V(kp.val / np_.val * full.val, f"{kp.val:g}/{np_.val:g} x {full.val:g}; {b.audit_file('dp')} [{s1}]",
            kp.rows + full.rows), 0, "M23")
    b.gain("Den", ["Clus", "Py"], "disk_delta_gb", b.cell("dps", clus, "disk_delta_gb"),
           b.cell("dp", base, "disk_delta_gb"), "M24", lower=True)
    b.gain("Den", ["Clus", "C"], "disk_delta_gb", b.cell("dcs", clus, "disk_delta_gb"),
           b.cell("dc", base, "disk_delta_gb"), "M24", lower=True)
    b.add(n("Den", ["Clus", "Py"], "Elapsed", "Ratio"),
          b.rat(b.cell("dp", base, "elapsed_s"), b.cell("dps", clus, "elapsed_s")), 2, "M24")
    tops = [b.cell(ds, mode, "coord_rss_mb") for ds, mode in (("dc", base), ("dcs", clus), ("dp", base), ("dps", clus))]
    top = max(tops, key=lambda v: v.val)
    b.add(n("Den", [], "CoordRssMax"),
          V(top.val, "max coord_rss_mb over the four CoPack density summaries", top.rows), 1, "M11")


def _micro(b: _Builder) -> None:
    cols = [("cycles", 0, 0), ("wake_p50_ms", 1, 0), ("wake_max_ms", 1, 0), ("touch_p50_ms", 1, 0), ("avg_diff_mb", 1, 0)]
    for key, tok in ((("file", False), "File"), (("uffd", False), "Uffd"), (("uffd", True), "UffdClus")):
        _columns(b, "Mic", [tok], "fc", key, cols, "M19,M20")
    fc, rng = b.old.ds["fc"], b.old.ds["fc_rng"]
    passed = [k for k, r in fc.rows.items() if r["passed"] is True]
    b.add(b.name("Mic", [], "BackendsPassed"),
          V(len(passed), "fc_micro_v2.json integrity entries", [(fc.file, fc.ids[k]) for k in passed]), 0, "M19")
    unique = [k for k, r in rng.rows.items() if r["rng_unique"] is True]
    b.add(b.name("Mic", [], "BackendsRngUnique"),
          V(len(unique), "fc_micro_v2.json rng entries (file, uffd); clustered uffd has no rng entry",
            [(rng.file, rng.ids[k]) for k in unique]), 0, "M19")


def _cliff(b: _Builder) -> None:
    for ds, model in (("s14", "OneFourB"), ("s7", "SevenB")):
        for (buf, ctx), row in b.old.ds[ds].rows.items():
            gib = re.match(r"([0-9.]+)G", str(buf))
            cell = ["Buf" + naming.spell(gib.group(1)) + "G", model, "Ctx" + naming.spell(str(ctx))]  # type: ignore[union-attr]
            claims = "I2" if "cliff" in str(buf) else "I4" if ds == "s14" else ""
            key = (buf, ctx)
            b.add(b.name("Cliff", cell, "ColdSec"), b.cell(ds, key, "cold_ms", 1000), 2, claims)
            b.add(b.name("Cliff", cell, "ReloadSec"), b.cell(ds, key, "reload_ms", 1000), 2, claims)
            b.add(b.name("Cliff", cell, "GpuHitSec"), b.cell(ds, key, "gpu_hit_ms", 1000), 2, claims)
            b.add(b.name("Cliff", cell, "SpeedupVsCold"), b.cell(ds, key, "speedup_vs_cold"), 2, claims)
            b.add(b.name("Cliff", cell, "NvmeReadMb"), b.cell(ds, key, "nvme_read_mb"), 0, claims)


_POLICY = {"lru_fcfs": ["Lru", "Fcfs"], "arc_pri": ["Arc", "Vft"], "arc_fcfs": ["Arc", "Fcfs"],
           "high_q_pri": ["Hiq", "Vft"], "high_q_fcfs": ["Hiq", "Fcfs"], "low_q_pri": ["Loq", "Vft"],
           "low_q_fcfs": ["Loq", "Fcfs"], "auto_belady_aged_pri": ["Ab", "Vft"]}
_EVICTED = ("evicted_thinking", "evicted_acting", "evicted_idle", "evicted_shared", "evicted_closed", "evicted_unknown")


def _eviction_mix(b: _Builder, area: str, cell: list[str], ds: str, claims: str) -> None:
    row = b.old.ds[ds].rows["all"]
    for col in ("evictions", "phase_reloads") + _EVICTED:
        if col in row:
            b.add(b.name(area, cell, naming.metric_token(col)), b.cell(ds, "all", col), 0, claims)
    for col in _EVICTED:
        if col in row:
            dec = 1 if b.share(ds, col).val >= 1 else 2
            b.add(b.name(area, cell, naming.metric_token(col) + "Pct"), b.share(ds, col), dec, claims)


def _sweep(b: _Builder) -> None:
    # Decimals as Table 2 prints them.
    a = ADAPTIVE
    cols = [("makespan_s", 1, 0), ("ttft_p50_ms", 2, 1), ("ttft_p95_ms", a, 1), ("short_p95_ms", a, 1),
            ("heavy_p95_ms", a, 1), ("heavy_max_ms", a, 1), ("nvme_read_gb", 1, 0), ("nvme_write_gb", 2, 0)]
    for ds, model, claim in (("t14", "OneFourB", "I22"), ("t7", "SevenB", "I23")):
        for policy in b.old.ds[ds].rows:
            _columns(b, "Sweep", _POLICY[str(policy)] + [model], ds, policy, cols, claim)
    ab, m = "auto_belady_aged_pri", "OneFourB"

    def c(policy: str, col: str) -> V:
        return b.cell("t14", policy, col)

    for col in ("makespan_s", "ttft_p50_ms", "short_p95_ms", "heavy_p95_ms", "nvme_read_gb"):
        b.gain("Sweep", ["Ab", "Vft", "VsArcVft", m], col, c(ab, col), c("arc_pri", col), "I24", lower=True)
    b.gain("Sweep", ["Ab", "Vft", m], "makespan_s", c(ab, "makespan_s"), c("lru_fcfs", "makespan_s"), "I25", lower=True)
    b.add(b.name("Sweep", ["Ab", "Vft", m], "TtftPFiveZero", "Ratio"),
          b.rat(c("lru_fcfs", "ttft_p50_ms"), c(ab, "ttft_p50_ms")), 2, "I25")
    for col in ("makespan_s", "ttft_p50_ms"):
        b.gain("Sweep", ["Ab", "Vft", "VsLoqVft", m], col, c(ab, col), c("low_q_pri", col), "I26", lower=True)
    b.gain("Sweep", ["Hiq", "Vft", m], "nvme_read_gb", c("high_q_pri", "nvme_read_gb"), c("lru_fcfs", "nvme_read_gb"),
           "I6", lower=True)
    b.add(b.name("Sweep", ["Hiq", "Vft", "VsLoqVft", m], naming.value_token("makespan_s"), "Diff"),
          b.dif(c("high_q_pri", "makespan_s"), c("low_q_pri", "makespan_s")), 1, "I6")
    b.add(b.name("Sweep", ["Ab", "Vft", "VsArcFcfs", "SevenB"], "HeavyMax", "Ratio"),
          b.rat(b.cell("t7", ab, "heavy_max_ms"), b.cell("t7", "arc_fcfs", "heavy_max_ms")), 2, "I28")
    _eviction_mix(b, "Sweep", ["Ab", "Vft", m], "st_14b_auto", "I27")
    _eviction_mix(b, "Sweep", ["Ab", "Vft", "SevenB"], "st_7b_auto", "I28")


_LOWER = {"makespan_s": True, "gen_toks_per_s": False, "ttft_p50_ms": True, "ttft_p95_ms": True,
          "simple_avg_done_s": True, "complex_avg_done_s": True, "nvme_read_gb": True, "nvme_write_gb": True,
          "turns_per_min": False}


def _fleet(b: _Builder) -> None:
    cols = [("n_agents", 0, 0), ("mix_simple", 0, 0), ("mix_medium", 0, 0), ("mix_complex", 0, 0),
            ("mix_sleeper", 0, 0), ("completed_turns", 0, 0), ("nominal_sb_gb", 2, 0), ("makespan_s", 1, 0),
            ("turns_per_min", 1, 0), ("gen_toks_per_s", 1, 0), ("ttft_p50_ms", 1, 1), ("ttft_p95_ms", 1, 1),
            ("complex_cold_t0_p50_ms", 1, 1), ("complex_warm_p50_ms", ADAPTIVE, 1), ("max_ctx_est_toks", 0, 0),
            ("vllm_gpu_kv_hit_pct", 1, 0), ("vllm_total_kv_hit_pct", 1, 0), ("vllm_kv_tokens_reused_m", 2, 0),
            ("simple_avg_done_s", 1, 0), ("complex_avg_done_s", 1, 0), ("gpu_util_avg_pct", 1, 0),
            ("sb_ram_peak_mb", 0, 0), ("sb_kernel_peak_mb", 1, 0), ("io_gate_yields", 0, 0), ("oom_kills", 0, 0),
            ("verified_agents", 0, 0), ("errors", 0, 0), ("nvme_read_gb", 1, 0), ("nvme_write_gb", 2, 0),
            ("nvme_used_pct", 1, 0)]
    mode_tok = {"unscheduled": ["Unsched"], "delta_lru_fcfs": ["Lru", "Fcfs"], "coloc_v24": ["Ab", "Vft"]}
    for (mode, n_agents) in b.old.ds["mx"].rows:
        claim = "I34,I32" if (mode, n_agents) == ("coloc_v24", 96) else "I32"
        _columns(b, "Fleet", mode_tok[mode] + ["N" + naming.spell(str(n_agents))], "mx", (mode, n_agents), cols, claim)
    for n_agents, claim in ((48, "I33"), (96, "I35")):
        cell = ["Ab", "Vft", "N" + naming.spell(str(n_agents))]
        a, c = ("coloc_v24", n_agents), ("delta_lru_fcfs", n_agents)
        for col, lower in _LOWER.items():
            b.gain("Fleet", cell, col, b.cell("mx", a, col), b.cell("mx", c, col), claim, lower=lower)
        for col in ("vllm_total_kv_hit_pct", "nvme_read_gb"):
            b.add(b.name("Fleet", cell, naming.value_token(col), "Diff"),
                  b.dif(b.cell("mx", a, col), b.cell("mx", c, col)), 1 if col.endswith("pct") else 2, claim)
        b.add(b.name("Fleet", cell, "ComplexColdTZeroPFiveZero", "Ratio"),
              b.rat(b.cell("mx", a, "complex_cold_t0_p50_ms"), b.cell("mx", c, "complex_cold_t0_p50_ms")), 2, claim)
        b.add(b.name("Fleet", cell, "ComplexWarmPFiveZero", "Ratio"),
              b.rat(b.cell("mx", c, "complex_warm_p50_ms"), b.cell("mx", a, "complex_warm_p50_ms")), 2, claim)
    key = ("unscheduled", 48)  # the mix is the same in every N=48 row
    for tier in ("simple", "medium", "complex", "sleeper"):
        part, whole = b.cell("mx", key, f"mix_{tier}"), b.cell("mx", key, "n_agents")
        b.add(b.name("Fleet", ["NFourEight"], f"Mix{tier.capitalize()}Pct"),
              V(100 * part.val / whole.val, f"100 x mix_{tier}/n_agents at N=48; messy_real_world_stress.csv", part.rows),
              1, "")
    _eviction_mix(b, "Fleet", ["Ab", "Vft"], "st_messy_v24", "I36")


def _ramp(b: _Builder) -> None:
    cols = [("makespan_s", 1, 0), ("gen_toks_per_s", 1, 0), ("ttft_p50_ms", 2, 1), ("ttft_p95_ms", 2, 1),
            ("nominal_sb_gb", 2, 0), ("gpu_util_avg_pct", 1, 0), ("gpu_power_avg_w", 1, 0), ("sb_ram_peak_mb", 0, 0),
            ("sb_kernel_peak_mb", 1, 0), ("avg_freeze_mb", 1, 0), ("vllm_total_kv_hit_pct", 1, 0),
            ("oom_kills", 0, 0), ("verified_agents", 0, 0), ("errors", 0, 0), ("nvme_read_gb", 2, 0),
            ("nvme_write_gb", 2, 0)]
    mode_tok = {"unscheduled": ["Unsched"], "coloc_v22": ["Coloc"]}
    ra2 = b.old.ds["ra2"]
    for (mode, n_agents) in ra2.rows:
        _columns(b, "Fc", mode_tok[mode] + ["N" + naming.spell(str(n_agents))], "ra2", (mode, n_agents), cols, "I30")
    b.add(b.name("Fc", ["Coloc", "NOneTwoEight"], "SandboxRamCapGib"),
          b.cell("ra2", ("coloc_v22", 128), "sandbox_ram_cap_mb", 1024), 1, "I30")
    unsched = sorted(n for (mode, n) in ra2.rows if mode == "unscheduled")
    first_oom = next(n for n in unsched if float(ra2.rows[("unscheduled", n)]["oom_kills"]) > 0)  # type: ignore[arg-type]
    last_ok = max(n for n in unsched if float(ra2.rows[("unscheduled", n)]["oom_kills"]) == 0)  # type: ignore[arg-type]
    b.add(b.name("Fc", ["Unsched"], "OomAt"),
          V(first_oom, "real_agent_stress.csv first unscheduled N with oom_kills>0",
            [(ra2.file, ra2.ids[("unscheduled", first_oom)])]), 0, "I30")
    b.add(b.name("Fc", ["Unsched"], "LastOkAt"),
          V(last_ok, "real_agent_stress.csv last unscheduled N with 0 OOM",
            [(ra2.file, ra2.ids[("unscheduled", last_ok)])]), 0, "I30")
    for ds, tok in (("r22", "VTwoTwo"), ("r24", "VTwoFour")):
        for n_agents in b.old.ds[ds].rows:
            _columns(b, "Fc", ["FourTurn", tok, "N" + naming.spell(str(n_agents))], ds, n_agents, cols, "I31")
    for n_agents in (64, 128):
        cell = ["FourTurn", "VTwoFour", "N" + naming.spell(str(n_agents))]
        for col, lower in (("makespan_s", True), ("gen_toks_per_s", False), ("nvme_write_gb", True)):
            b.gain("Fc", cell, col, b.cell("r24", n_agents, col), b.cell("r22", n_agents, col), "I31", lower=lower)
        for col in ("ttft_p50_ms", "ttft_p95_ms"):
            b.add(b.name("Fc", cell, naming.metric_token(col), "Ratio"),
                  b.rat(b.cell("r24", n_agents, col), b.cell("r22", n_agents, col)), 2, "I31")


def _e2e(b: _Builder) -> None:
    b.add(b.name("Sim", ["TThree", "Swap"], "SbReadGib"), b.cell("e3", "B0_swap_golden", "sb_read_mb", 1024), 1, "M25")
    b.add(b.name("Sim", ["TFive", "Clus"], "Errors"), b.cell("e5", "V5_smart_uffd", "errors"), 0, "M25")
    b.gain("Sim", ["TFive", "Clus"], "makespan_s", b.cell("e5", "V5_smart_uffd", "makespan_s"),
           b.cell("e5", "V4_uffd", "makespan_s"), "M25", lower=True)


# Audit sources that no macro covers, each with the reason. The macro test
# fails when the audit has a results-backed source that is neither covered by
# a view nor listed here.
NOT_COVERED = {
    "density_c_1024_v22_smart.summary.json coordinator_summary.uffd_prefetch_pages":
        "a field of the summary JSON's coordinator block; the paper uses it once as a remark",
    "density_c_1024_v22_smart.summary.json coordinator_summary.effective_wm_frac":
        "a setting that the summary JSON echoes, not a result",
    "13 complex x 22000 tok x 57344 B / 2^30; messy_real_world_stress.csv [coloc_v24,96] mix_complex, "
    "max_ctx_est_toks; config.py 7B bytes/token":
        "a model that multiplies two result cells by a code constant",
    "vllm_stage0b_14b.csv cpu_buf label '2.0G_cliff'": "a setting read from a row label",
    "max nvme_used_pct over messy_real_world_stress.csv and real_agent_stress_v24_true_concurrent.csv":
        "a maximum over two files; each row's nvme_used_pct has its own macro",
    "sum kv_gc_files_deleted over the same two files": "a sum over two files that is 0",
    "128/16; real_agent_stress.csv": "a ratio of two fleet sizes, which are settings",
    "n_agents - mix_complex at N=96": "a difference of two counts that have their own macros",
}
# Audit sources that are arithmetic on code constants or counts of source
# lines. They have no results row, so they get no macro in this file.
FROM_CODE = (
    "48 layers x 8 KV heads x 128 dim x 2 (K,V) x 2 B (FP16)",
    "196608/1024",
    "24576 tok x 196608 B / 2^30",
    "6.0 GiB / 4.50 GiB",
    "(64 + 4095 x 64)/1024; copack_agents/phase_shm.py:47-50",
    "(20000+5000+25000)/1000",
    "line count copack_agents/*.py (repo, not results)",
    "line count csrc/* (repo, not results)",
    "def test_ count in tests/test_scheduler.py",
    "def test_ count",
)


def audit_source_kind(source: str) -> str:
    """Why an audit source has no macro: ``code``, ``listed`` or ``open`` (a gap)."""
    if "(not a results file)" in source or source in FROM_CODE:
        return "code"
    return "listed" if source in NOT_COVERED else "open"


def _build(old: OldResults) -> _Builder:
    b = _Builder(old)
    for part in (_density, _micro, _cliff, _sweep, _fleet, _ramp, _e2e):
        part(b)
    names = [x.name for x in b.out]
    twice = sorted({x for x in names if names.count(x) > 1})
    if twice:
        raise ValueError(f"OLD macro names are defined twice: {', '.join(twice)}")
    return b


def build_old(old: OldResults) -> list[OldNumber]:
    """Every OLD number, in a fixed order. The names are unique."""
    return _build(old).out


def old_cell_tokens(old: OldResults) -> set[str]:
    """Every cell token that an OLD macro name uses. Each is in ``naming.CELL_TOKENS`` or made by a rule."""
    return _build(old).cell_tokens
