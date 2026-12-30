#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures directly from raw results/*.csv & *.json.

Zero external dependencies (Python 3.11+ stdlib only) so figures are 100% reproducible
in CI and on any developer machine.
"""

from __future__ import annotations

import csv
import json
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "paper1_gcp"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Colorblind-safe academic palette (inspired by Okabe-Ito / IEEE/USENIX)
NAVY = "#1B365D"
TEAL = "#0D9488"
BLUE = "#2563EB"
CRIMSON = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_SLATE = "#94A3B8"
GRID = "#E2E8F0"
BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
TEXT = "#0F172A"
MUTED = "#475569"
FONT = "Inter, 'Helvetica Neue', Arial, sans-serif"


def _read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _svg_open(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">',
        f"  <title>{escape(title)}</title>",
        "  <defs>",
        '    <marker id="arrow-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{NAVY}"/>',
        "    </marker>",
        '    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{TEAL}"/>',
        "    </marker>",
        '    <marker id="arrow-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{AMBER}"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{BG}"/>',
    ]


def _text(
    x: float,
    y: float,
    txt: str,
    size: int = 11,
    weight: str = "400",
    fill: str = TEXT,
    anchor: str = "start",
    rotate: float | None = None,
) -> str:
    rot = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}"{rot}>{escape(txt)}</text>'
    )


def _rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = PANEL_BG,
    stroke: str = "none",
    sw: float = 1.0,
    rx: float = 0.0,
    dash: str = "",
) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'
    )


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = GRID,
    sw: float = 1.0,
    dash: str = "",
    marker_end: str = "",
    marker_start: str = "",
) -> str:
    extra = ""
    if dash:
        extra += f' stroke-dasharray="{dash}"'
    if marker_end:
        extra += f' marker-end="url(#{marker_end})"'
    if marker_start:
        extra += f' marker-start="url(#{marker_start})"'
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'


def build_fig1_architecture() -> None:
    """Fig 1: Unified-Memory Single-Box Architecture Diagram."""
    W, H = 880, 445
    s = _svg_open(W, H, "CoPack-Agents v0.0.1 System Architecture")

    # Title banner
    s.append(_text(W / 2, 24, "CoPack-Agents (v0.0.1) — Shared-Memory AI Agent & vLLM Co-Packing Architecture", 13.5, "700", NAVY, "middle"))
    s.append(_text(W / 2, 41, "Zero-Swap Sandbox Pool  |  Lock-Free Phase Signaling  |  Virtual Finish Time Priority  |  Shared NVMe Gate", 10.5, "400", MUTED, "middle"))

    # Top layer: Agent fleet + VFT Priority Proxy
    s.append(_rect(24, 56, 832, 62, "#F1F5F9", "#CBD5E1", 1.2, 8))
    s.append(_text(40, 74, "Heterogeneous Stateful AI Agent Fleet (N concurrent sessions: short 2-3t, medium 4-6t, long 8-12t / 22k ctx, sleeper 15-26s IDLE)", 10.2, "700", NAVY))
    s.append(_rect(40, 82, 430, 28, "#FFFFFF", NAVY, 1.1, 5))
    s.append(_text(255, 100, "PrioritySchedulerHelper: Starvation-Free Virtual Finish Time (VFT) Deadlines", 10, "600", NAVY, "middle"))
    s.append(_rect(486, 82, 354, 28, "#FFFFFF", TEAL, 1.1, 5))
    s.append(_text(663, 100, "CacheSaltRegistry: 128-bit Per-Agent HMAC-SHA256 Salt Isolation", 10, "600", TEAL, "middle"))

    # Left container: Zero-Swap Sandbox Pool
    s.append(_rect(24, 146, 338, 198, "#F8FAFC", NAVY, 1.6, 8))
    s.append(_rect(24, 146, 338, 28, NAVY, NAVY, 1.0, 6))
    s.append(_text(193, 164, "Zero-Swap Sandbox Pool (cgroup v2, swap.max = 0)", 11, "700", "#FFFFFF", "middle"))

    s.append(_rect(38, 184, 310, 44, "#FFFFFF", "#CBD5E1", 1.0, 5))
    s.append(_text(193, 200, "Hard RAM Admission + SplitPhaseMemoryBudget", 10, "700", TEXT, "middle"))
    s.append(_text(193, 216, "Observed VmRSS + pytest burst lease + Linux PSI backoff (0 OOM)", 9, "400", MUTED, "middle"))

    s.append(_rect(38, 236, 310, 46, "#FFFFFF", "#CBD5E1", 1.0, 5))
    s.append(_text(193, 252, "Firecracker MicroVMs (KVM) / OS-Process Delta Sandboxes (L4)", 9.5, "700", TEXT, "middle"))
    s.append(_text(193, 268, "Shared Golden Base + Dirty Deltas -> Exit Idle Sandbox (0 Guest RAM)", 9, "400", MUTED, "middle"))

    s.append(_rect(38, 290, 310, 44, "#EFF6FF", BLUE, 1.0, 5))
    s.append(_text(193, 306, "C11 Helpers (-O2 -Werror): uffd_daemon (O_DIRECT 32 KiB)", 9.5, "700", BLUE, "middle"))
    s.append(_text(193, 322, "merge_diff (SEEK_DATA + .h128) | pagemap_trim | memtouch_vsock", 9, "400", NAVY, "middle"))

    # Center Shared-Memory Control Plane
    s.append(_rect(380, 158, 120, 82, "#ECFDF5", TEAL, 1.4, 8))
    s.append(_text(440, 177, "PhaseMapSHM", 10.5, "700", TEAL, "middle"))
    s.append(_text(440, 193, "64B Lock-Free", 9, "600", TEXT, "middle"))
    s.append(_text(440, 206, "mmap Seqlock", 9, "400", MUTED, "middle"))
    s.append(_text(440, 221, "CLOSED / IDLE", 8.5, "700", CRIMSON, "middle"))
    s.append(_text(440, 233, "THINK / ACT", 8.5, "600", TEAL, "middle"))

    s.append(_rect(380, 254, 120, 78, "#FFFBEB", AMBER, 1.4, 8))
    s.append(_text(440, 273, "NVMeIOGate", 10.5, "700", AMBER, "middle"))
    s.append(_text(440, 289, "64B Atomic SHM", 9, "600", TEXT, "middle"))
    s.append(_text(440, 304, "Yields Sandbox", 9, "400", MUTED, "middle"))
    s.append(_text(440, 317, "Writes on KV Read", 9, "400", MUTED, "middle"))

    # Right container: Live vLLM 0.35.0 Engine
    s.append(_rect(518, 146, 338, 198, "#F8FAFC", TEAL, 1.6, 8))
    s.append(_rect(518, 146, 338, 28, TEAL, TEAL, 1.0, 6))
    s.append(_text(687, 164, "Live vLLM 0.35.0 Engine (Single GPU + Offload Tier)", 11, "700", "#FFFFFF", "middle"))

    s.append(_rect(532, 184, 310, 44, "#FFFFFF", "#CBD5E1", 1.0, 5))
    s.append(_text(687, 200, "Native --scheduling-policy priority + GPU VRAM KV", 10, "700", TEXT, "middle"))
    s.append(_text(687, 216, "Served in VFT deadline order; Prometheus /metrics telemetry", 9, "400", MUTED, "middle"))

    s.append(_rect(532, 236, 310, 46, "#FFFFFF", "#CBD5E1", 1.0, 5))
    s.append(_text(687, 252, "VLLMPhaseAwareCachePolicy (auto_belady Plugin)", 10, "700", TEXT, "middle"))
    s.append(_text(687, 268, "Quantized ETA eviction: CLOSED -> IDLE -> 4-bucket THINK/ACT", 9, "400", MUTED, "middle"))

    s.append(_rect(532, 290, 310, 44, "#F0FDFA", TEAL, 1.0, 5))
    s.append(_text(687, 306, "Static CPU KV Staging Buffer (Cliff-Guarded) + NVMeKVGC", 9.5, "700", TEAL, "middle"))
    s.append(_text(687, 322, "copack-agents gen-vllm-config (>= 1.25x prompt KV) + mtime GC", 9, "400", NAVY, "middle"))

    # Bottom layer: Shared NVMe SSD
    s.append(_rect(24, 372, 832, 54, "#1E293B", "#0F172A", 1.4, 8))
    s.append(_text(440, 392, "Shared Local NVMe SSD  (XFS reflink=1, -o relatime/noatime — avoid -o discard)", 11, "700", "#FFFFFF", "middle"))
    s.append(_text(215, 412, "mem.golden (shared RO) + sparse mem.delta + dirty.bm / hot.bm", 9.5, "400", "#CBD5E1", "middle"))
    s.append(_text(665, 412, "TieringOffloadingSpec fs KV blocks (16R/16W threads) + NVMe GC", 9.5, "400", "#CBD5E1", "middle"))
    s.append(_line(440, 399, 440, 420, "#475569", 1.0, "3,3"))

    # Arrows connecting components
    # Top to Left & Right
    s.append(_line(193, 118, 193, 144, NAVY, 1.5, "", "arrow-dark"))
    s.append(_line(687, 118, 687, 144, TEAL, 1.5, "", "arrow-teal"))
    # Left <-> PhaseMapSHM -> Right
    s.append(_line(362, 199, 378, 199, TEAL, 1.5, "", "arrow-teal"))
    s.append(_line(500, 199, 516, 199, TEAL, 1.5, "", "arrow-teal"))
    # Right -> NVMeIOGate -> Left
    s.append(_line(518, 293, 502, 293, AMBER, 1.5, "", "arrow-amber"))
    s.append(_line(380, 293, 364, 293, AMBER, 1.5, "", "arrow-amber"))
    # Pools <-> NVMe SSD
    s.append(_line(193, 344, 193, 370, NAVY, 1.5, "", "arrow-dark", "arrow-dark"))
    s.append(_line(687, 344, 687, 370, TEAL, 1.5, "", "arrow-teal", "arrow-teal"))

    s.append("</svg>")
    (OUT_DIR / "fig1_architecture.svg").write_text("\n".join(s), encoding="utf-8")


def build_fig2_kvm_density() -> None:
    """Fig 2: KVM Firecracker 1,024-VM Density & Kernel-Metadata OOM Wall."""
    c_sum = {r["mode"]: r for r in _read_json("density_c_1024.summary.json")}
    c_smart = _read_json("density_c_1024_v22_smart.summary.json")[0]
    c_rows = _read_csv("density_c_1024.csv")

    W, H = 880, 360
    s = _svg_open(W, H, "Firecracker MicroVM Density and Kernel Metadata Wall in Strict 5 GiB RAM")
    s.append(_text(W / 2, 22, "Firecracker Zero-Swap MicroVM Density in Strict 5.0 GiB RAM (1,024 Calibrated C VMs = 512 GiB Nominal)", 13, "700", NAVY, "middle"))

    # --- Panel (a): Max VMs Packed ---
    px, py, pw, ph = 52, 54, 375, 232
    s.append(_rect(px, py, pw, ph, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(px + pw / 2, py - 10, "(a) VMs Packed Before OOM Wall (5.0 GiB Cap)", 11, "700", TEXT, "middle"))

    bars = [
        ("No-Swap\nUnique", c_sum["S0_noswap_unique"]["n_ok"], CRIMSON, "11 (OOM)"),
        ("No-Swap\nGolden", c_sum["S0_noswap_golden"]["n_ok"], "#EA580C", "128 (OOM)"),
        ("8G Swap\nGolden", c_sum["S1_swap_8g_golden"]["n_ok"], AMBER, "320 (OOM)"),
        ("32G Swap\nGolden", c_sum["S2_swap_32g_golden"]["n_ok"], "#B45309", "904 (OOM)"),
        ("CoPack\nBase uffd", c_sum["V2_uffd_noswap"]["n_ok"], BLUE, "1,024"),
        ("CoPack\nClustered", c_smart["n_ok"], TEAL, "1,024"),
    ]
    ymax = 1180.0
    for tick in (0, 256, 512, 768, 1024):
        yy = py + ph - (tick / ymax) * ph
        s.append(_line(px, yy, px + pw, yy, GRID, 1.0, "3,3" if tick > 0 else ""))
        s.append(_text(px - 6, yy + 3.5, str(tick), 9.5, "500", MUTED, "end"))

    # Target line at 1024
    y1024 = py + ph - (1024 / ymax) * ph
    s.append(_line(px, y1024, px + pw, y1024, TEAL, 1.2, "5,3"))

    bw = 40
    gap = (pw - 24 - bw * len(bars)) / (len(bars) - 1)
    for idx, (lbl, val, col, tag) in enumerate(bars):
        bx = px + 12 + idx * (bw + gap)
        bh = (val / ymax) * ph
        by = py + ph - bh
        s.append(_rect(bx, by, bw, bh, col, "none", 0, 3))
        s.append(_text(bx + bw / 2, by - 5, tag, 9, "700", col, "middle"))
        lines = lbl.split("\n")
        s.append(_text(bx + bw / 2, py + ph + 14, lines[0], 9, "600", TEXT, "middle"))
        s.append(_text(bx + bw / 2, py + ph + 26, lines[1], 8.5, "400", MUTED, "middle"))

    s.append(_text(14, py + ph / 2, "VMs Intact", 10, "600", MUTED, "middle", -90))
    # SSD note
    s.append(_text(px + pw / 2, H - 14, f"CoPack clustered SSD delta: {c_smart['disk_delta_gb']:.2f} GiB (0 OOM, 100/100 checksum verified)", 9.5, "500", MUTED, "middle"))

    # --- Panel (b): Kernel Metadata RAM Growth vs N ---
    qx, qy, qw, qh = 492, 54, 362, 232
    s.append(_rect(qx, qy, qw, qh, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(qx + qw / 2, qy - 10, "(b) Non-Swappable Kernel RAM vs. Packed VMs", 11, "700", TEXT, "middle"))

    kmax = 3200.0
    nmax = 1050.0
    for kt in (0, 512, 1024, 1536, 2048, 2560, 3072):
        yy = qy + qh - (kt / kmax) * qh
        s.append(_line(qx, yy, qx + qw, yy, GRID, 1.0, "3,3" if kt > 0 else ""))
        s.append(_text(qx - 6, yy + 3.5, f"{kt/1024:.1f}G", 9, "500", MUTED, "end"))
    for nt in (0, 256, 512, 768, 1024):
        xx = qx + (nt / nmax) * qw
        s.append(_line(xx, qy, xx, qy + qh, GRID, 0.8, "2,4" if nt > 0 else ""))
        s.append(_text(xx, qy + qh + 14, str(nt), 9.5, "500", MUTED, "middle"))
    s.append(_text(qx + qw / 2, qy + qh + 30, "Number of Packed MicroVMs (N)", 10, "600", MUTED, "middle"))
    s.append(_text(446, qy + qh / 2, "Kernel RAM (GiB)", 10, "600", MUTED, "middle", -90))

    def _series(mode_name: str) -> list[tuple[float, float]]:
        pts = [(float(r["n_ok"]), float(r["kernel_mb"])) for r in c_rows if r["mode"] == mode_name]
        pts.sort(key=lambda t: t[0])
        return pts

    for mode_name, col, dash, label_end in (
        ("S2_swap_32g_golden", CRIMSON, "", "32G Swap: 2.81 GiB (56.1% OOM wall)"),
        ("S1_swap_8g_golden", AMBER, "4,3", "8G Swap: 0.99 GiB (OOM @ 321)"),
        ("V2_uffd_noswap", TEAL, "", "Zero-Swap uffd: 0.25 GiB flat (1,024 ✓)"),
    ):
        pts = _series(mode_name)
        coords = " ".join(
            f"{qx + (n / nmax) * qw:.1f},{qy + qh - (k / kmax) * qh:.1f}" for n, k in pts
        )
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4"{da} points="{coords}"/>')
        ln, lk = pts[-1]
        lx = qx + (ln / nmax) * qw
        ly = qy + qh - (lk / kmax) * qh
        s.append(f'  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        if mode_name == "S2_swap_32g_golden":
            s.append(_text(lx - 6, ly - 9, "OOM @ 905 (2.81 GiB)", 9, "700", CRIMSON, "end"))
        elif mode_name == "S1_swap_8g_golden":
            s.append(_text(lx + 6, ly + 3, "OOM @ 321", 8.5, "700", AMBER, "start"))
        else:
            s.append(_text(lx - 4, ly - 10, "0.25 GiB @ 1,024 (0 OOM)", 9, "700", TEAL, "end"))

    # Legend in panel b
    s.append(_rect(qx + 10, qy + 8, 198, 56, "#FFFFFF", GRID, 1.0, 4))
    for i, (col, dash, lbl) in enumerate((
        (CRIMSON, "", "Linux 32 GiB Swap (OOM @ 905)"),
        (AMBER, "4,3", "Linux 8 GiB Swap (OOM @ 321)"),
        (TEAL, "", "CoPack Zero-Swap (1,024 ok)"),
    )):
        ly = qy + 22 + i * 16
        s.append(_line(qx + 18, ly - 3, qx + 36, ly - 3, col, 2.3, dash))
        s.append(_text(qx + 42, ly, lbl, 9, "600", TEXT))

    s.append(_text(qx + qw / 2, H - 14, "Idle VM exit holds kernel RAM flat at 0.25 GiB end / 0.31 GiB peak (vs. 2.81 GiB)", 9, "600", NAVY, "middle"))
    s.append("</svg>")
    (OUT_DIR / "fig2_kvm_density.svg").write_text("\n".join(s), encoding="utf-8")


def build_fig3_vllm_autobelady_cliff() -> None:
    """Fig 3: Live vLLM 0.35.0 14B-AWQ auto_belady Sweep & Stage 0b Staging Cliff."""
    t4 = {r["policy"]: r for r in _read_csv("vllm_t4_14b.csv")}
    s0b = _read_csv("vllm_stage0b_14b.csv")

    W, H = 880, 355
    s = _svg_open(W, H, "Live vLLM 0.35.0 Qwen2.5-Coder-14B-AWQ auto_belady and Staging-Buffer Cliff")
    s.append(_text(W / 2, 22, "Live vLLM 0.35.0 on NVIDIA L4 (Qwen2.5-Coder-14B-AWQ): Phase-Aware auto_belady & Staging-Buffer Cliff", 13, "700", NAVY, "middle"))

    # --- Panel (a): Normalized Makespan, TTFT p50, NVMe Read (vs LRU = 100%) ---
    px, py, pw, ph = 52, 56, 425, 224
    s.append(_rect(px, py, pw, ph, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(px + pw / 2, py - 10, "(a) 14B-AWQ T4 (8 GiB CPU KV, 96 Turns) — LRU=FCFS, Others=+Pri", 10, "700", TEXT, "middle"))

    lru = t4["lru_fcfs"]
    lru_mk = float(lru["makespan_s"])
    lru_p50 = float(lru["ttft_p50_ms"])
    lru_rd = float(lru["nvme_read_gb"])

    pols = [
        ("lru_fcfs", "Stock\nLRU+FCFS"),
        ("arc_pri", "vLLM\nARC+Pri"),
        ("high_q_pri", "Static\nHigh-Q+Pri"),
        ("low_q_pri", "Static\nLow-Q+Pri"),
        ("auto_belady_aged_pri", "CoPack\nauto_belady+Pri"),
    ]
    ymax = 115.0
    for pct in (0, 25, 50, 75, 100):
        yy = py + ph - (pct / ymax) * ph
        s.append(_line(px, yy, px + pw, yy, GRID, 1.0, "3,3" if pct > 0 else ""))
        s.append(_text(px - 6, yy + 3.5, f"{pct}%", 9, "500", MUTED, "end"))
    s.append(_text(14, py + ph / 2, "% of Stock LRU", 10, "600", MUTED, "middle", -90))

    grp_w = (pw - 24) / len(pols)
    bw = 18
    cols = (NAVY, TEAL, AMBER)
    for i, (pkey, plbl) in enumerate(pols):
        r = t4[pkey]
        vals = [
            100.0 * float(r["makespan_s"]) / lru_mk,
            100.0 * float(r["ttft_p50_ms"]) / lru_p50,
            100.0 * float(r["nvme_read_gb"]) / lru_rd,
        ]
        gx = px + 12 + i * grp_w + (grp_w - 3 * bw - 6) / 2
        if pkey == "auto_belady_aged_pri":
            s.append(_rect(gx - 6, py + 4, 3 * bw + 18, ph - 8, "#ECFEFF", TEAL, 1.2, 4, "3,2"))
        for j, v in enumerate(vals):
            bx = gx + j * (bw + 3)
            bh = min(v, ymax) / ymax * ph
            by = py + ph - bh
            s.append(_rect(bx, by, bw, bh, cols[j], "none", 0, 2))
            if pkey == "auto_belady_aged_pri":
                lbl_v = f"{v:.0f}%"
                s.append(_text(bx + bw / 2, by - 4, lbl_v, 8, "700", cols[j], "middle"))
        lines = plbl.split("\n")
        cx = gx + (3 * bw + 6) / 2
        s.append(_text(cx, py + ph + 14, lines[0], 9, "700" if pkey == "auto_belady_aged_pri" else "600", TEAL if pkey == "auto_belady_aged_pri" else TEXT, "middle"))
        s.append(_text(cx, py + ph + 26, lines[1], 8.5, "600" if pkey == "auto_belady_aged_pri" else "400", TEAL if pkey == "auto_belady_aged_pri" else MUTED, "middle"))

    # Legend for Panel (a)
    for j, (col, name) in enumerate(((NAVY, "Makespan (413 vs 439s)"), (TEAL, "TTFT p50 (6.95 vs 8.39s)"), (AMBER, "NVMe Rd (145 vs 159G)"))):
        lx = px + 6 + j * 142
        s.append(_rect(lx, H - 22, 10, 10, col, "none", 0, 2))
        s.append(_text(lx + 14, H - 13, name, 8.3, "600", TEXT))

    # --- Panel (b): Stage 0b Staging-Buffer Cliff ---
    qx, qy, qw, qh = 540, 56, 316, 224
    s.append(_rect(qx, qy, qw, qh, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(qx + qw / 2, qy - 10, "(b) Stage 0b CPU Staging-Buffer Cliff (14B-AWQ)", 11, "700", TEXT, "middle"))

    smax = 3.4
    for st in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        yy = qy + qh - (st / smax) * qh
        is_one = abs(st - 1.0) < 1e-6
        s.append(_line(qx, yy, qx + qw, yy, CRIMSON if is_one else GRID, 1.3 if is_one else 1.0, "5,3" if is_one else "3,3"))
        s.append(_text(qx - 6, yy + 3.5, f"{st:.1f}x", 9, "700" if is_one else "500", CRIMSON if is_one else MUTED, "end"))
    s.append(_text(500, qy + qh / 2, "Reload Speedup vs. Cold", 10, "600", MUTED, "middle", -90))
    # Shaded thrash zone (< 1.0x)
    y1x = qy + qh - (1.0 / smax) * qh
    s.append(_rect(qx + 1, y1x, qw - 2, qy + qh - y1x - 1, "#FEE2E2", "none", 0, 0))
    s.append(_text(qx + qw / 2, qy + qh - 9, "Below 1.0x (slower than cold prefill)", 8.5, "600", CRIMSON, "middle"))

    ctxs = ["8192", "16384", "24576"]
    cliff_map = {r["ctx_tokens"]: float(r["speedup_vs_cold"]) for r in s0b if r["cpu_buf"] == "2.0G_cliff"}
    fixed_map = {r["ctx_tokens"]: float(r["speedup_vs_cold"]) for r in s0b if r["cpu_buf"] == "6.0G_fixed"}

    xs = [qx + 56, qx + qw / 2, qx + qw - 56]
    for i, c in enumerate(ctxs):
        s.append(_text(xs[i], qy + qh + 15, f"{int(c)//1024}k tok", 9.5, "600", TEXT, "middle"))
    s.append(_text(qx + qw / 2, qy + qh + 30, "Prompt Context Length", 10, "600", MUTED, "middle"))

    for cmap, col, lbl, dy in (
        (fixed_map, TEAL, "6.0 GiB Buffer (Safe: 2.60x–2.85x)", -10),
        (cliff_map, CRIMSON, "2.0 GiB Buffer (Cliff: 0.79x–0.87x)", 15),
    ):
        pts = [(xs[i], qy + qh - (cmap[c] / smax) * qh) for i, c in enumerate(ctxs)]
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        s.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.6" points="{coords}"/>')
        for i, (x, y) in enumerate(pts):
            s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')
            v = cmap[ctxs[i]]
            off = -9 if (col == TEAL or i == 0) else 15
            if col == CRIMSON and i == 0:
                off = 15
            s.append(_text(x, y + off, f"{v:.2f}x", 9.5, "700", col, "middle"))

    # Legend panel b
    s.append(_rect(qx + 10, qy + 8, 206, 40, "#FFFFFF", GRID, 1.0, 4))
    s.append(_line(qx + 18, qy + 21, qx + 36, qy + 21, TEAL, 2.5))
    s.append(_text(qx + 42, qy + 24, "6.0 GiB CPU KV (cliff-guarded)", 9, "600", TEXT))
    s.append(_line(qx + 18, qy + 37, qx + 36, qy + 37, CRIMSON, 2.5))
    s.append(_text(qx + 42, qy + 40, "2.0 GiB CPU KV (undersized cliff)", 9, "600", TEXT))

    s.append(_text(qx + qw / 2, H - 13, "CLI `copack-agents gen-vllm-config` enforces >= 1.25x prompt KV", 9, "600", NAVY, "middle"))
    s.append("</svg>")
    (OUT_DIR / "fig3_vllm_autobelady_cliff.svg").write_text("\n".join(s), encoding="utf-8")


def build_fig4_stress_scaling() -> None:
    """Fig 4: 2-Turn OOM Scaling Curve & 4-Turn Uncapped CoPack-Agents vs Full-Dump."""
    r2 = _read_csv("real_agent_stress.csv")
    v22_4 = {int(r["n_agents"]): r for r in _read_csv("real_agent_stress_4turn_v22.csv")}
    v24_4 = {int(r["n_agents"]): r for r in _read_csv("real_agent_stress_v24_true_concurrent.csv")}

    W, H = 880, 355
    s = _svg_open(W, H, "Co-Located Real Coding-Agent Scaling: 2-Turn OOM Wall and 4-Turn Uncapped CoPack-Agents")
    s.append(_text(W / 2, 22, "Co-Located Real OSS Coding Agents (click/flask/httpx/requests + pytest + live vLLM in 3.0 GiB SB RAM)", 13, "700", NAVY, "middle"))

    # --- Panel (a): 2-turn scaling ---
    px, py, pw, ph = 48, 56, 392, 222
    s.append(_rect(px, py, pw, ph, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(px + pw / 2, py - 10, "(a) 2-Turn Scaling: Unscheduled OOM Wall vs. Zero-Swap", 11, "700", TEXT, "middle"))

    v22_2 = [r for r in r2 if r["mode"] == "coloc_v22"]
    un_2 = [r for r in r2 if r["mode"] == "unscheduled"]
    ns = [int(r["n_agents"]) for r in v22_2]
    xs = [px + 20 + i * ((pw - 40) / (len(ns) - 1)) for i in range(len(ns))]
    x_by_n = dict(zip(ns, xs))

    # Left axis: Decode tok/s (0..55), Right axis scaled visually: GPU Util % (0..110 -> mapped as util/2)
    ymax = 55.0
    for tk in (0, 10, 20, 30, 40, 50):
        yy = py + ph - (tk / ymax) * ph
        s.append(_line(px, yy, px + pw, yy, GRID, 1.0, "3,3" if tk > 0 else ""))
        s.append(_text(px - 6, yy + 3.5, str(tk), 9, "500", NAVY, "end"))
        s.append(_text(px + pw + 5, yy + 3.5, f"{tk*2}%", 8.5, "500", TEAL, "start"))
    s.append(_text(14, py + ph / 2, "Decode Throughput (tok/s)", 9.5, "600", NAVY, "middle", -90))
    s.append(_text(px + pw + 38, py + ph / 2, "GPU Util (%)", 9.5, "600", TEAL, "middle", 90))

    for n, x in zip(ns, xs):
        s.append(_text(x, py + ph + 15, str(n), 8.5, "600", TEXT, "middle"))
    s.append(_text(px + pw / 2, py + ph + 30, "Concurrent Real Coding Agents (N)", 10, "600", MUTED, "middle"))

    # Bars for coloc_v22 tok/s
    for r in v22_2:
        n = int(r["n_agents"])
        tok = float(r["gen_toks_per_s"])
        oom = int(r["oom_kills"])
        x = x_by_n[n]
        bh = (tok / ymax) * ph
        col = AMBER if oom > 0 else NAVY
        s.append(_rect(x - 9, py + ph - bh, 18, bh, col, "none", 0, 2))
        if n in (64, 128, 192):
            s.append(_text(x, py + ph - bh - 5, f"{tok:.1f}", 8.5, "700", col, "middle"))

    # Line for coloc_v22 GPU util (%)
    gpu_pts = [(x_by_n[int(r["n_agents"])], py + ph - (float(r["gpu_util_avg_pct"]) / 2.0 / ymax) * ph) for r in v22_2]
    s.append('  <polyline fill="none" stroke="' + TEAL + '" stroke-width="2.4" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in gpu_pts) + '"/>')
    for x, y in gpu_pts:
        s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{TEAL}" stroke="#FFFFFF" stroke-width="1.1"/>')

    # Unscheduled OOM crash vertical marker at N=24
    x24 = x_by_n[24]
    s.append(_line(x24, py + 4, x24, py + ph, CRIMSON, 1.8, "4,3"))
    s.append(_rect(x24 + 4, py + 12, 148, 30, "#FEF2F2", CRIMSON, 1.0, 4))
    s.append(_text(x24 + 10, py + 25, "unscheduled OOM WALL", 8.5, "700", CRIMSON))
    s.append(_text(x24 + 10, py + 37, "N=24 OOM (safe max 16, 8x<128)", 7.8, "600", TEXT))

    # Annotation for soft-admission limit at N=192
    x192 = x_by_n[192]
    s.append(_text(x192, py + ph - (37.4 / ymax) * ph - 16, "4 OOM", 8, "700", CRIMSON, "middle"))

    # Legend Panel (a)
    s.append(_rect(px + 4, H - 24, 10, 10, NAVY, "none", 0, 2))
    s.append(_text(px + 18, H - 15, "Full-dump freeze tok/s (amber: soft-admit OOM)", 8, "600", TEXT))
    s.append(_line(px + 252, H - 19, px + 270, H - 19, TEAL, 2.4))
    s.append(_text(px + 275, H - 15, "GPU Util % (98.5%–99%)", 8, "600", TEXT))

    # --- Panel (b): 4-Turn Uncapped Concurrent: CoPack-Agents (v0.0.1) vs Full-Dump Baseline ---
    qx, qy, qw, qh = 566, 56, 294, 222
    s.append(_rect(qx, qy, qw, qh, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(qx + qw / 2, qy - 10, "(b) 4-Turn Uncapped Concurrent: CoPack vs. Full-Dump", 10.5, "700", TEXT, "middle"))

    tmax = 82.0
    for tk in (0, 20, 40, 60, 80):
        yy = qy + qh - (tk / tmax) * qh
        s.append(_line(qx, yy, qx + qw, yy, GRID, 1.0, "3,3" if tk > 0 else ""))
        s.append(_text(qx - 6, yy + 3.5, str(tk), 9, "500", MUTED, "end"))
    s.append(_text(526, qy + qh / 2, "Decode Throughput (tok/s)", 9.5, "600", MUTED, "middle", -90))

    groups = [
        (64, "N = 64\n(256 turns, 8.8 GiB)"),
        (128, "N = 128\n(512 turns, 17.5 GiB)"),
    ]
    bw2 = 44
    for gi, (n, lbl) in enumerate(groups):
        cx = qx + 78 + gi * 140
        t22 = float(v22_4[n]["gen_toks_per_s"])
        t24 = float(v24_4[n]["gen_toks_per_s"])
        m22 = float(v22_4[n]["makespan_s"])
        m24 = float(v24_4[n]["makespan_s"])
        gain = 100.0 * (t24 - t22) / t22
        mk_d = 100.0 * (m24 - m22) / m22

        h22 = (t22 / tmax) * qh
        h24 = (t24 / tmax) * qh
        s.append(_rect(cx - bw2 - 4, qy + qh - h22, bw2, h22, LIGHT_SLATE, "none", 0, 3))
        s.append(_rect(cx + 4, qy + qh - h24, bw2, h24, TEAL, "none", 0, 3))
        s.append(_text(cx - bw2 / 2 - 4, qy + qh - h22 - 5, f"{t22:.1f}", 9.5, "700", SLATE, "middle"))
        s.append(_text(cx + bw2 / 2 + 4, qy + qh - h24 - 5, f"{t24:.1f}", 9.5, "700", TEAL, "middle"))
        s.append(_text(cx + bw2 / 2 + 4, qy + qh - h24 - 18, f"+{gain:.1f}%", 9, "700", NAVY, "middle"))
        # Makespan pill inside bottom of bars
        s.append(_text(cx - bw2 / 2 - 4, qy + qh - 8, f"{m22:.0f}s", 8.5, "700", "#FFFFFF", "middle"))
        s.append(_text(cx + bw2 / 2 + 4, qy + qh - 8, f"{m24:.0f}s", 8.5, "700", "#FFFFFF", "middle"))
        lines = lbl.split("\n")
        s.append(_text(cx, qy + qh + 14, lines[0], 9.5, "700", TEXT, "middle"))
        s.append(_text(cx, qy + qh + 26, f"{lines[1]} ({mk_d:.1f}% time)", 8, "600", TEAL, "middle"))

    # Legend Panel (b)
    s.append(_rect(qx + 10, qy + 8, 148, 38, "#FFFFFF", GRID, 1.0, 4))
    s.append(_rect(qx + 18, qy + 15, 10, 10, LIGHT_SLATE, "none", 0, 2))
    s.append(_text(qx + 33, qy + 23, "Full-dump + soft admit", 8.5, "600", TEXT))
    s.append(_rect(qx + 18, qy + 30, 10, 10, TEAL, "none", 0, 2))
    s.append(_text(qx + 33, qy + 38, "CoPack v0.0.1 (uncapped)", 8.5, "600", TEXT))

    s.append(_text(qx + qw / 2, H - 15, "N=128: 0 OOM, -56.6% writes, but TTFT p95 11.9 -> 117.1 s (GPU queue)", 8.2, "500", MUTED, "middle"))
    s.append("</svg>")
    (OUT_DIR / "fig4_stress_scaling.svg").write_text("\n".join(s), encoding="utf-8")


def build_fig5_messy_pure_scheduler() -> None:
    """Fig 5: Randomized Messy Real-World Pure-Scheduler Head-to-Head (N=48 & N=96)."""
    rows = {(r["mode"], int(r["n_agents"])): r for r in _read_csv("messy_real_world_stress.csv")}
    c48 = rows[("delta_lru_fcfs", 48)]
    v48 = rows[("coloc_v24", 48)]
    c96 = rows[("delta_lru_fcfs", 96)]
    v96 = rows[("coloc_v24", 96)]
    u48 = rows[("unscheduled", 48)]

    W, H = 880, 365
    s = _svg_open(W, H, "Randomized Messy Real-World Pure-Scheduler Head-to-Head (N=48 and N=96)")
    s.append(_text(W / 2, 22, "Randomized Heterogeneous Coding Fleet (seed=42, per-agent salt) — Combined Scheduler Bundle vs. LRU+FCFS", 12, "700", NAVY, "middle"))

    # --- Panel (a): N=48 Scheduler Bundle Impact across 6 Metrics (normalized to LRU+FCFS = 100%) ---
    px, py, pw, ph = 52, 56, 424, 226
    s.append(_rect(px, py, pw, ph, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(px + pw / 2, py - 10, "(a) N = 48: CoPack (VFT + auto_belady + I/O Gate) vs. LRU+FCFS", 10, "700", TEXT, "middle"))

    metrics = [
        ("Makespan\n(Lower ↓)", float(v48["makespan_s"]) / float(c48["makespan_s"]) * 100, f"-13.2%\n493s", TEAL),
        ("Simple Done\n(Lower ↓)", float(v48["simple_avg_done_s"]) / float(c48["simple_avg_done_s"]) * 100, f"-33.1%\n79.3s", TEAL),
        ("Complex Done\n(Lower ↓)", float(v48["complex_avg_done_s"]) / float(c48["complex_avg_done_s"]) * 100, f"-11.7%\n431s", TEAL),
        ("NVMe Read\n(Lower ↓)", float(v48["nvme_read_gb"]) / float(c48["nvme_read_gb"]) * 100, f"-28.3%\n129G", TEAL),
        ("Decode tok/s\n(Higher ↑)", float(v48["gen_toks_per_s"]) / float(c48["gen_toks_per_s"]) * 100, f"+21.4%\n44.3", BLUE),
        ("KV Hit %\n(Higher ↑)", float(v48["vllm_total_kv_hit_pct"]) / float(c48["vllm_total_kv_hit_pct"]) * 100, f"+13.6pt\n70.1%", BLUE),
    ]
    ymax = 145.0
    for tk in (0, 25, 50, 75, 100, 125):
        yy = py + ph - (tk / ymax) * ph
        is_base = tk == 100
        s.append(_line(px, yy, px + pw, yy, SLATE if is_base else GRID, 1.3 if is_base else 1.0, "4,3" if is_base else "3,3"))
        s.append(_text(px - 6, yy + 3.5, f"{tk}%", 9, "700" if is_base else "500", TEXT if is_base else MUTED, "end"))
    s.append(_text(14, py + ph / 2, "% of Control (LRU+FCFS)", 9.5, "600", MUTED, "middle", -90))

    bw = 38
    gap = (pw - 24 - bw * len(metrics)) / (len(metrics) - 1)
    for idx, (lbl, pct, badge, col) in enumerate(metrics):
        bx = px + 12 + idx * (bw + gap)
        bh = (pct / ymax) * ph
        by = py + ph - bh
        s.append(_rect(bx, by, bw, bh, col, "none", 0, 3))
        blines = badge.split("\n")
        if 82.0 <= pct <= 105.0:
            # Place cleanly inside top of bar so the 100% dashed reference line never crosses text
            s.append(_text(bx + bw / 2, by + 13, blines[0], 8.5, "700", "#FFFFFF", "middle"))
            s.append(_text(bx + bw / 2, by + 24, blines[1], 8, "600", "#E0F2FE", "middle"))
        else:
            s.append(_text(bx + bw / 2, by - 14, blines[0], 8.5, "700", col, "middle"))
            s.append(_text(bx + bw / 2, by - 3.5, blines[1], 8, "600", TEXT, "middle"))
        lines = lbl.split("\n")
        s.append(_text(bx + bw / 2, py + ph + 14, lines[0], 8.5, "600", TEXT, "middle"))
        s.append(_text(bx + bw / 2, py + ph + 25, lines[1], 8, "400", MUTED, "middle"))

    s.append(_text(px + pw / 2, H - 14, f"Note: unscheduled @ N=48 crashed with {u48['oom_kills']} OOM kills (0/7 Complex survived); both delta runs = 0 OOM", 8.5, "600", CRIMSON, "middle"))

    # --- Panel (b): N=48 -> N=96 KV Hit Rate & Static 3.0 GiB CPU KV Wall ---
    qx, qy, qw, qh = 540, 56, 316, 226
    s.append(_rect(qx, qy, qw, qh, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(qx + qw / 2, qy - 10, "(b) N=48 → N=96: Total KV Hit % & 3 GiB Static Wall", 11, "700", TEXT, "middle"))

    kmax = 85.0
    for kt in (0, 20, 40, 60, 80):
        yy = qy + qh - (kt / kmax) * qh
        s.append(_line(qx, yy, qx + qw, yy, GRID, 1.0, "3,3" if kt > 0 else ""))
        s.append(_text(qx - 6, yy + 3.5, f"{kt}%", 9, "500", MUTED, "end"))
    s.append(_text(502, qy + qh / 2, "Total vLLM KV Hit Rate (%)", 9.5, "600", MUTED, "middle", -90))

    pairs = [
        ("N = 48 (216 turns)\nActive KV fits 3G+VRAM", float(c48["vllm_total_kv_hit_pct"]), float(v48["vllm_total_kv_hit_pct"]), c48["simple_avg_done_s"], v48["simple_avg_done_s"]),
        ("N = 96 (425 turns)\n~15G live KV > 3G static", float(c96["vllm_total_kv_hit_pct"]), float(v96["vllm_total_kv_hit_pct"]), c96["simple_avg_done_s"], v96["simple_avg_done_s"]),
    ]
    bw2 = 44
    for gi, (lbl, cv, vv, cd, vd) in enumerate(pairs):
        cx = qx + 84 + gi * 148
        hc = (cv / kmax) * qh
        hv = (vv / kmax) * qh
        s.append(_rect(cx - bw2 - 4, qy + qh - hc, bw2, hc, LIGHT_SLATE, "none", 0, 3))
        s.append(_rect(cx + 4, qy + qh - hv, bw2, hv, TEAL, "none", 0, 3))
        s.append(_text(cx - bw2 / 2 - 4, qy + qh - hc - 5, f"{cv:.1f}%", 9.5, "700", SLATE, "middle"))
        s.append(_text(cx + bw2 / 2 + 4, qy + qh - hv - 5, f"{vv:.1f}%", 9.5, "700", TEAL, "middle"))
        # Simple done annotation
        s.append(_text(cx, qy + qh + 14, lbl.split("\n")[0], 9.5, "700", TEXT, "middle"))
        s.append(_text(cx, qy + qh + 26, lbl.split("\n")[1], 8, "600", CRIMSON if gi == 1 else TEAL, "middle"))

    # Callout box explaining N=96 static CPU KV wall
    s.append(_rect(qx + 150, qy + 12, 158, 66, "#FFFBEB", AMBER, 1.2, 5))
    s.append(_text(qx + 229, qy + 27, "Static 3.0 GiB KV Limit", 9, "700", "#92400E", "middle"))
    s.append(_text(qx + 229, qy + 41, "VFT: 96/96 ok, 0 timeouts", 8.5, "600", TEAL, "middle"))
    s.append(_text(qx + 229, qy + 54, "Simple done: -25.8% (198s)", 8.5, "600", NAVY, "middle"))
    s.append(_text(qx + 229, qy + 68, "Needs elastic KV slabs", 8.5, "600", "#92400E", "middle"))

    # Legend Panel (b)
    s.append(_rect(qx + 10, qy + 12, 132, 38, "#FFFFFF", GRID, 1.0, 4))
    s.append(_rect(qx + 18, qy + 19, 10, 10, LIGHT_SLATE, "none", 0, 2))
    s.append(_text(qx + 33, qy + 27, "LRU + FCFS (control)", 8.5, "600", TEXT))
    s.append(_rect(qx + 18, qy + 34, 10, 10, TEAL, "none", 0, 2))
    s.append(_text(qx + 33, qy + 42, "CoPack v0.0.1 (VFT)", 8.5, "600", TEXT))

    s.append(_text(qx + qw / 2, H - 14, "vLLM /metrics: 1.38M vs 1.12M reused @ N=48; Cplx Cold T0 67.1 vs 33.1s", 8.2, "600", NAVY, "middle"))
    s.append("</svg>")
    (OUT_DIR / "fig5_messy_pure_scheduler.svg").write_text("\n".join(s), encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_architecture()
    build_fig2_kvm_density()
    build_fig3_vllm_autobelady_cliff()
    build_fig4_stress_scaling()
    build_fig5_messy_pure_scheduler()
    print(f"Generated 5 vector SVG figures in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
