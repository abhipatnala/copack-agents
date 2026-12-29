#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures for Paper 2 directly from raw DGX Spark CSV/JSON/traces.

Zero external dependencies (Python 3.11+ stdlib only) so figures are 100% reproducible
in CI and on any developer machine.
"""

from __future__ import annotations

import csv
import json
import math
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "paper2_dgx_spark"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Colorblind-safe academic palette (consistent with Paper 1 / USENIX / Okabe-Ito)
NAVY = "#1B365D"
TEAL = "#0D9488"
BLUE = "#2563EB"
CRIMSON = "#DC2626"
AMBER = "#D97706"
PURPLE = "#7C3AED"
SLATE = "#475569"
LIGHT_SLATE = "#94A3B8"
GRID = "#E2E8F0"
BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
TEXT = "#0F172A"
MUTED = "#475569"
FONT = "Inter, 'Helvetica Neue', Arial, sans-serif"


def _read_csv(rel: str) -> list[dict[str, str]]:
    with (RESULTS / rel).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(rel: str) -> Any:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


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
        '    <marker id="arrow-crimson" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{CRIMSON}"/>',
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
    fill: str,
    stroke: str = "none",
    sw: float = 1.0,
    rx: float = 0.0,
    opacity: float = 1.0,
    dash: str = "",
) -> str:
    op = f' fill-opacity="{opacity}"' if opacity < 1.0 else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" fill="{fill}"{op} stroke="{stroke}" stroke-width="{sw}"{da}/>'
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
    da = f' stroke-dasharray="{dash}"' if dash else ""
    me = f' marker-end="url(#{marker_end})"' if marker_end else ""
    ms = f' marker-start="url(#{marker_start})"' if marker_start else ""
    return (
        f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{sw}"{da}{ms}{me}/>'
    )


def _polyline(
    pts: list[tuple[float, float]],
    stroke: str,
    sw: float = 2.0,
    dash: str = "",
    fill: str = "none",
    opacity: float = 1.0,
) -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' opacity="{opacity}"' if opacity < 1.0 else ""
    return f'  <polyline points="{pstr}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{da}{op}/>'


def _polygon(pts: list[tuple[float, float]], fill: str, opacity: float = 0.16) -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'  <polygon points="{pstr}" fill="{fill}" fill-opacity="{opacity}" stroke="none"/>'


def _circle(cx: float, cy: float, r: float, fill: str, stroke: str = BG, sw: float = 1.2) -> str:
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def _write_svg(name: str, lines: list[str]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text("\n".join(lines + ["</svg>"]) + "\n", encoding="utf-8")
    return p


def _downsample(rows: list[dict[str, str]], max_pts: int = 240) -> list[dict[str, str]]:
    if len(rows) <= max_pts:
        return rows
    step = len(rows) / float(max_pts)
    out: list[dict[str, str]] = []
    idx = 0.0
    while int(idx) < len(rows):
        out.append(rows[int(idx)])
        idx += step
    if out[-1] is not rows[-1]:
        out.append(rows[-1])
    return out


# =============================================================================
# Figure 1: Paper 2 Elastic Unified-Memory Architecture Diagram
# =============================================================================
def gen_fig1_architecture() -> Path:
    w, h = 920, 410
    s = _svg_open(w, h, "CoPack-Agents v0.0.2 Elastic Unified-Memory Architecture")

    # Title banner
    s.append(_text(w / 2, 22, "CoPack-Agents (v0.0.2): Elastic Unified-Memory Co-Packing Architecture (TP=1)", 13, "700", NAVY, "middle"))
    s.append(_text(w / 2, 38, "Single-node unified memory (DGX Spark / Strix Halo / Apple Silicon): bidirectional mmap/munmap slab swapping + lifecycle-aware admission", 10, "400", MUTED, "middle"))

    # Top: Agent Fleet & copackd Admission Proxy
    s.append(_rect(24, 52, 872, 66, "#F1F5F9", NAVY, 1.3, 7))
    s.append(_text(38, 70, "AI Agent Fleet (Coding, GUI/VLM, RAG, Stateless API)  -->  copackd OpenAI Proxy & Smooth WFQ QueuePacingGate", 11, "700", NAVY))
    # Sub-boxes inside top plane
    boxes_top = [
        (38, 78, 195, 32, "#EFF6FF", BLUE, "QoS Lanes (HIGH / NORMAL / BATCH)", "Reserved HIGH slots + warm-KV first"),
        (246, 78, 210, 32, "#ECFDF5", TEAL, "Smooth WFQ Wait-Credit Aging", "Bounds BATCH tail without cliff jumps"),
        (469, 78, 200, 32, "#FFFBEB", AMBER, "Multimodal + Lifecycle Tracker", "Base64-free token est. + idle TTL reap"),
        (682, 78, 200, 32, "#F5F3FF", PURPLE, "Pluggable Engine Adapters", "vLLM / SGLang / llama.cpp + cache_salt"),
    ]
    for bx, by, bw, bh, bg, st, t1, t2 in boxes_top:
        s.append(_rect(bx, by, bw, bh, bg, st, 1.0, 5))
        s.append(_text(bx + bw / 2, by + 13, t1, 9, "700", TEXT, "middle"))
        s.append(_text(bx + bw / 2, by + 25, t2, 8, "400", MUTED, "middle"))

    # Middle Left: Sandbox Memory Pool
    s.append(_rect(24, 146, 286, 178, "#F8FAFC", BLUE, 1.4, 7))
    s.append(_text(167, 165, "Sandbox Memory Pool", 11, "700", BLUE, "middle"))
    s.append(_text(167, 179, "SandboxMemoryDriver (cgroup v2 / POSIX)", 9, "600", MUTED, "middle"))

    s.append(_rect(38, 190, 258, 44, "#FFFFFF", "#CBD5E1", 1.0, 5))
    s.append(_text(167, 206, "Zero-Swap Sandboxes (Firecracker / Process)", 9, "700", TEXT, "middle"))
    s.append(_text(167, 219, "effective_working_bytes (strips clean inactive_file)", 8, "400", MUTED, "middle"))
    s.append(_text(167, 229, "Linux PSI + waiting_admitters pressure telemetry", 8, "400", MUTED, "middle"))

    s.append(_rect(38, 244, 258, 34, "#EFF6FF", BLUE, 1.0, 5))
    s.append(_text(167, 258, "Dynamic memory.max Ceiling", 9, "700", BLUE, "middle"))
    s.append(_text(167, 270, "pre_shrink_hook freezes IDLE before tightening", 8, "400", MUTED, "middle"))

    s.append(_rect(38, 286, 258, 28, "#FFFFFF", LIGHT_SLATE, 0.9, 5))
    s.append(_text(167, 303, "destroy_agent() -> authoritative PHASE_CLOSED", 8.5, "600", NAVY, "middle"))

    # Middle Center: Control Plane (SHM + Orchestrator)
    s.append(_rect(326, 146, 232, 178, "#FFFBEB", AMBER, 1.4, 7))
    s.append(_text(442, 165, "Shared-Memory Control Plane", 11, "700", "#92400E", "middle"))

    s.append(_rect(338, 176, 208, 42, "#FFFFFF", AMBER, 1.0, 5))
    s.append(_text(442, 191, "PhaseMapSHM (256 KiB Seqlock)", 9, "700", TEXT, "middle"))
    s.append(_text(442, 204, "CLOSED | IDLE | THINKING | ACTING + QoS", 8, "400", MUTED, "middle"))
    s.append(_text(442, 214, "Stale-slot reclaim + bounded closed history", 7.8, "400", MUTED, "middle"))

    s.append(_rect(338, 225, 208, 44, "#FFFFFF", TEAL, 1.1, 5))
    s.append(_text(442, 240, "BudgetSHM v2 (256 B Dual-Cacheline)", 9, "700", TEAL, "middle"))
    s.append(_text(442, 253, "L0: target_kv + req_seq | L1: acked + alloc_kv", 7.8, "400", MUTED, "middle"))
    s.append(_text(442, 263, "TP=1 PID ownership guard + 64-bit slabs", 7.8, "400", MUTED, "middle"))

    s.append(_rect(338, 276, 208, 40, "#FEF3C7", AMBER, 1.0, 5))
    s.append(_text(442, 291, "ElasticMemoryOrchestrator", 9, "700", "#92400E", "middle"))
    s.append(_text(442, 303, "Two-phase shrink-before-grow conservation", 8, "400", TEXT, "middle"))
    s.append(_text(442, 312, "Proportional multi-slab burst (max_step=8)", 7.8, "400", MUTED, "middle"))

    # Middle Right: Inference & Two-Tier Elastic KV Hierarchy
    s.append(_rect(574, 146, 322, 178, "#F0FDFA", TEAL, 1.4, 7))
    s.append(_text(735, 165, "Local LLM Engine (vLLM 0.35.0, TP=1)", 11, "700", TEAL, "middle"))
    s.append(_text(735, 179, "Tier-Specialized Eviction + Elastic Slab Pool", 9, "600", MUTED, "middle"))

    s.append(_rect(588, 189, 294, 34, "#FFFFFF", NAVY, 1.0, 5))
    s.append(_text(735, 203, "Tier-1 Pinned CPU DMA Gateway (low_queue)", 9, "700", NAVY, "middle"))
    s.append(_text(735, 215, "Prevents Two-Tier Policy Inversion (no THINKING thrash)", 8, "400", MUTED, "middle"))

    s.append(_rect(588, 230, 294, 52, "#CCFBF1", TEAL, 1.2, 5))
    s.append(_text(735, 245, "Tier-2 ElasticRAMSlabTierManager (auto_belady)", 9, "700", "#0F766E", "middle"))
    s.append(_text(735, 258, "Slot-aligned OS mmap/munmap slabs (256-512 MiB)", 8, "400", TEXT, "middle"))
    s.append(_text(735, 269, "Proactive CLOSED reap + lock-free dual-pin compaction", 8, "400", TEXT, "middle"))
    s.append(_text(735, 279, "Hot-chunk evacuation on shrink; acks physical munmap()", 7.8, "400", MUTED, "middle"))

    s.append(_rect(588, 288, 294, 28, "#FFFFFF", CRIMSON, 1.0, 5))
    s.append(_text(735, 300, "Tier-3 ExclusiveDiskSpillStore (Write-on-Evict Only)", 8.5, "700", CRIMSON, "middle"))
    s.append(_text(735, 311, "0 write-amp for DRAM hits; per-gen spill + bounded queue", 7.8, "400", MUTED, "middle"))

    # Bottom Unified Physical Memory Conservation Bar
    s.append(_rect(24, 344, 872, 48, "#0F172A", NAVY, 1.2, 7))
    s.append(_text(460, 362, "Shared Physical Unified Memory Pool  (Strict Conservation: M_sb(t) + M_T1 + M_T2_alloc(t) <= M_total)", 10.5, "700", "#FFFFFF", "middle"))
    s.append(_rect(44, 370, 320, 14, BLUE, "none", 0, 3))
    s.append(_text(204, 380, "Sandbox Pool M_sb(t)  <-- shrinks/grows", 8.5, "700", "#FFFFFF", "middle"))
    s.append(_rect(370, 370, 120, 14, AMBER, "none", 0, 3))
    s.append(_text(430, 380, "Tier-1 DMA (fixed)", 8.5, "700", "#FFFFFF", "middle"))
    s.append(_rect(496, 370, 380, 14, TEAL, "none", 0, 3))
    s.append(_text(686, 380, "grows/shrinks -->  Tier-2 Elastic Slabs M_T2(t)", 8.5, "700", "#FFFFFF", "middle"))

    # Connecting Arrows
    # Top -> Left, Center, Right
    s.append(_line(167, 118, 167, 144, NAVY, 1.3, marker_end="arrow-dark"))
    s.append(_line(442, 118, 442, 144, AMBER, 1.3, marker_end="arrow-amber"))
    s.append(_line(735, 118, 735, 144, TEAL, 1.3, marker_end="arrow-teal"))
    # Bidirectional Left <-> Center <-> Right
    s.append(_line(310, 200, 325, 200, AMBER, 1.4, marker_start="arrow-amber", marker_end="arrow-amber"))
    s.append(_line(310, 260, 325, 260, NAVY, 1.4, marker_start="arrow-dark", marker_end="arrow-dark"))
    s.append(_line(558, 200, 573, 200, AMBER, 1.4, marker_end="arrow-amber"))
    s.append(_line(558, 250, 573, 250, TEAL, 1.4, marker_start="arrow-teal", marker_end="arrow-teal"))
    # Pools -> Bottom bar
    s.append(_line(167, 324, 167, 342, BLUE, 1.4, marker_start="arrow-dark", marker_end="arrow-dark"))
    s.append(_line(735, 324, 735, 342, TEAL, 1.4, marker_start="arrow-teal", marker_end="arrow-teal"))

    return _write_svg("fig1_architecture.svg", s)


# =============================================================================
# Figure 2: E1 Matched 24 GiB Pool + Two-Tier Policy Inversion Proof
# =============================================================================
def gen_fig2_e1_matched_and_inversion() -> Path:
    rows = _read_csv("e1_n192_matched24g.csv")
    thrash_rows = _read_csv("ablation_t1_thrash_proof/e1_n192_matched24g.csv")
    thrash_pol = _read_json("ablation_t1_thrash_proof/policy_stats_e1_static_50_50.json")
    fixed_pol = _read_json("stats/policy_stats_e1_m2m3_full.json")

    # E1 rows in order: stock_vllm, static_50_50, m2m3_full, m2_elastic, static_kv_heavy, static_sb_heavy
    e1_items = [
        ("Stock vLLM", rows[0], SLATE),
        ("Static 50/50", rows[1], LIGHT_SLATE),
        ("Static KV-Hvy", rows[4], AMBER),
        ("Static SB-Hvy", rows[5], CRIMSON),
        ("M2 Elastic", rows[3], BLUE),
        ("M2+M3 Full", rows[2], TEAL),
    ]

    w, h = 920, 345
    s = _svg_open(w, h, "E1 Matched 24 GiB A/B and Two-Tier Policy Inversion Proof")
    s.append(_text(w / 2, 20, "E1: Strictly Matched 24.0 GiB Pool (N=192, Qwen2.5-Coder-7B FP8) & Two-Tier Policy Inversion", 12.5, "700", NAVY, "middle"))

    # --- Panel A: Left (NVMe Read & Write + HIGH p95 callout) ---
    ax0, ay0, aw, ah = 54, 52, 505, 226
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) Physical NVMe Traffic (dm-2, GiB) Across All 6 Matched 24 GiB Splits", 10.5, "700", TEXT, "middle"))

    max_y = 260.0
    for tick in (0, 50, 100, 150, 200, 250):
        yy = ay0 + ah - (tick / max_y) * ah
        s.append(_line(ax0, yy, ax0 + aw, yy, GRID, 0.8))
        s.append(_text(ax0 - 6, yy + 3.5, str(tick), 9, "400", MUTED, "end"))
    s.append(_text(16, ay0 + ah / 2, "Physical NVMe I/O (GiB)", 9.5, "600", TEXT, "middle", rotate=-90))

    n_grp = len(e1_items)
    grp_w = aw / n_grp
    bar_w = 24.0
    for idx, (lbl, r, col) in enumerate(e1_items):
        nv_r = float(r["nvme_read_gb"])
        nv_w = float(r["nvme_write_gb"])
        hi_p50 = float(r["high_qos_ttft_p50_ms"]) / 1000.0
        cx = ax0 + (idx + 0.5) * grp_w

        hr = (nv_r / max_y) * ah
        hw = (nv_w / max_y) * ah
        x_r = cx - bar_w - 2
        x_w = cx + 2
        s.append(_rect(x_r, ay0 + ah - hr, bar_w, hr, col, "none", 0, 2))
        s.append(_rect(x_w, ay0 + ah - hw, bar_w, hw, col, col, 0.8, 2, opacity=0.35))

        s.append(_text(x_r + bar_w / 2, ay0 + ah - hr - 4, f"{nv_r:.1f}", 8.5, "700", col, "middle"))
        s.append(_text(x_w + bar_w / 2, ay0 + ah - hw - 4, f"{nv_w:.1f}", 8, "600", MUTED, "middle"))
        s.append(_text(cx, ay0 + ah + 14, lbl, 8.8, "700" if lbl == "M2+M3 Full" else "500", TEAL if lbl == "M2+M3 Full" else TEXT, "middle"))
        s.append(_text(cx, ay0 + ah + 26, f"HIGH p50: {hi_p50:.1f}s", 7.8, "600" if lbl == "M2+M3 Full" else "400", TEAL if lbl == "M2+M3 Full" else MUTED, "middle"))

    # Legend inside Panel A
    s.append(_rect(ax0 + 10, ay0 + 8, 178, 36, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(ax0 + 18, ay0 + 15, 11, 9, NAVY, "none", 0, 1))
    s.append(_text(ax0 + 34, ay0 + 23, "Solid: NVMe Read (GiB)", 8.3, "600", TEXT))
    s.append(_rect(ax0 + 18, ay0 + 29, 11, 9, NAVY, NAVY, 0.8, 1, opacity=0.35))
    s.append(_text(ax0 + 34, ay0 + 37, "Light: NVMe Write (GiB)", 8.3, "500", MUTED))

    # Callout badge on M2+M3 Full
    s.append(_rect(ax0 + aw - 155, ay0 + 12, 146, 36, "#CCFBF1", TEAL, 1.0, 4))
    s.append(_text(ax0 + aw - 82, ay0 + 26, "-92.1% NVMe Read vs Stock", 8.5, "700", "#0F766E", "middle"))
    s.append(_text(ax0 + aw - 82, ay0 + 39, "11.8x lower Engine TTFT p50", 8.2, "600", "#0F766E", "middle"))

    # --- Panel B: Right (Two-Tier Policy Inversion Proof) ---
    bx0, by0, bw, bh = 602, 52, 294, 226
    s.append(_rect(bx0, by0, bw, bh, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bw / 2, 42, "(b) Two-Tier Policy Inversion Discovery (N=192)", 10.5, "700", TEXT, "middle"))

    bad_ev = thrash_pol["evictions"] / 1000.0  # 142.2k
    good_ev = fixed_pol["evictions"] / 1000.0  # 36.6k
    bad_ms = float(thrash_rows[1]["makespan_s"])  # 1009.7
    good_ms = float(rows[2]["makespan_s"])  # 585.3
    bad_nv = float(thrash_rows[1]["nvme_read_gb"])  # 262.4
    good_nv = float(rows[2]["nvme_read_gb"])  # 8.3

    metrics_b = [
        ("Tier-1 Evictions (k)", bad_ev, good_ev, 160.0, lambda v: f"{v:.1f}k"),
        ("Makespan (s)", bad_ms, good_ms, 1150.0, lambda v: f"{v:.0f}s"),
        ("NVMe Read (GiB)", bad_nv, good_nv, 300.0, lambda v: f"{v:.1f}G"),
    ]
    row_h = 54.0
    for i, (mlbl, v_bad, v_good, vmax, fmt) in enumerate(metrics_b):
        ry = by0 + 26 + i * row_h
        s.append(_text(bx0 + 12, ry, mlbl, 9, "700", TEXT))
        bar_max_w = bw - 82
        wb = max(4.0, (v_bad / vmax) * bar_max_w)
        wg = max(4.0, (v_good / vmax) * bar_max_w)
        s.append(_rect(bx0 + 12, ry + 5, wb, 14, CRIMSON, "none", 0, 2))
        s.append(_text(bx0 + 16 + wb, ry + 16, fmt(v_bad), 8.5, "700", CRIMSON))
        s.append(_rect(bx0 + 12, ry + 23, wg, 14, TEAL, "none", 0, 2))
        s.append(_text(bx0 + 16 + wg, ry + 34, fmt(v_good), 8.5, "700", TEAL))

    # Legend at bottom of Panel B
    s.append(_rect(bx0 + 10, by0 + bh - 38, bw - 20, 32, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(bx0 + 18, by0 + bh - 32, 10, 9, CRIMSON, "none", 0, 1))
    s.append(_text(bx0 + 32, by0 + bh - 24, "1.5G T1 auto_belady (140k THINKING evict!)", 7.8, "600", CRIMSON))
    s.append(_rect(bx0 + 18, by0 + bh - 18, 10, 9, TEAL, "none", 0, 1))
    s.append(_text(bx0 + 32, by0 + bh - 10, "4.0G T1 low_queue + M2+M3 Full", 7.8, "700", TEAL))
    s.append(_text(bx0 + bw / 2, by0 + bh + 14, "Tier specialization eliminates T1 re-promotion thrash", 8.2, "700", TEXT, "middle"))
    s.append(_text(bx0 + bw / 2, by0 + bh + 26, "-74.3% T1 evictions  |  -42.0% makespan  |  -96.8% NVMe R", 7.9, "500", MUTED, "middle"))

    # Clean footer note
    s.append(_text(w / 2, h - 10, "All 6 E1 conditions complete 192/192 verified (0 OOM, 0 err, seed=42). M2+M3 reaps 4,064 closed chunks & frees 47 slabs (11.75 GiB).", 8.5, "400", MUTED, "middle"))
    return _write_svg("fig2_e1_matched_and_inversion.svg", s)


# =============================================================================
# Figure 3: E2 Single-Factor M3 Ablation Ladder (6 Rungs)
# =============================================================================
def gen_fig3_e2_ablation_ladder() -> Path:
    e1 = _read_csv("e1_n192_matched24g.csv")
    e2 = _read_csv("e2_ablation_ladder.csv")

    rungs = [
        ("R0\nM2 Base", e1[3]),
        ("R1\n+Reap", e2[0]),
        ("R2\n+ExclSpill", e2[1]),
        ("R3\n+PropStep", e2[2]),
        ("R4\n+Pacing", e2[3]),
        ("R5\n+WFQ Age", e1[2]),
    ]

    w, h = 920, 345
    s = _svg_open(w, h, "E2 Single-Factor M3 Ablation Ladder")
    s.append(_text(w / 2, 20, "E2: Single-Factor M3 Ablation Ladder (N=192, Matched 24.0 GiB Pool, 0 Errors Across All 6 Rungs)", 12.5, "700", NAVY, "middle"))

    # --- Panel A: NVMe Read & Write GiB + Control Shifts ---
    ax0, ay0, aw, ah = 54, 54, 400, 218
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) Physical NVMe Read/Write (GiB) & Elastic Shift Count", 10.5, "700", TEXT, "middle"))

    max_gb = 56.0
    for tick in (0, 10, 20, 30, 40, 50):
        yy = ay0 + ah - (tick / max_gb) * ah
        s.append(_line(ax0, yy, ax0 + aw, yy, GRID, 0.8))
        s.append(_text(ax0 - 6, yy + 3.5, str(tick), 9, "400", MUTED, "end"))
    s.append(_text(16, ay0 + ah / 2, "Physical NVMe I/O (GiB)", 9.5, "600", TEXT, "middle", rotate=-90))

    gw = aw / len(rungs)
    bw = 21.0
    for i, (lbl, r) in enumerate(rungs):
        cx = ax0 + (i + 0.5) * gw
        nvr = float(r["nvme_read_gb"])
        nvw = float(r["nvme_write_gb"])
        sh = int(r["elastic_shifts_to_kv"]) + int(r["elastic_shifts_to_sb"])
        hr = (nvr / max_gb) * ah
        hw = (nvw / max_gb) * ah
        s.append(_rect(cx - bw - 1.5, ay0 + ah - hr, bw, hr, BLUE, "none", 0, 2))
        s.append(_rect(cx + 1.5, ay0 + ah - hw, bw, hw, AMBER, "none", 0, 2))
        s.append(_text(cx - bw / 2 - 1.5, ay0 + ah - hr - 3, f"{nvr:.1f}", 8, "700", BLUE, "middle"))
        s.append(_text(cx + bw / 2 + 1.5, ay0 + ah - hw - 3, f"{nvw:.1f}", 8, "700", "#B45309", "middle"))
        l1, l2 = lbl.split("\n")
        s.append(_text(cx, ay0 + ah + 13, l1, 8.8, "700", TEXT, "middle"))
        s.append(_text(cx, ay0 + ah + 24, l2, 8.2, "500", MUTED, "middle"))
        s.append(_text(cx, ay0 + ah + 36, f"{sh} shifts", 7.8, "600", TEAL if sh <= 9 else SLATE, "middle"))

    s.append(_rect(ax0 + aw - 146, ay0 + 8, 138, 34, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(ax0 + aw - 138, ay0 + 14, 10, 9, BLUE, "none", 0, 1))
    s.append(_text(ax0 + aw - 124, ay0 + 22, "NVMe Read (GiB)", 8.2, "600", TEXT))
    s.append(_rect(ax0 + aw - 138, ay0 + 27, 10, 9, AMBER, "none", 0, 1))
    s.append(_text(ax0 + aw - 124, ay0 + 35, "NVMe Write (GiB)", 8.2, "600", TEXT))

    # Annotation R1 -> R2 (-71% write) and R4 (0 spill)
    s.append(_text(ax0 + 2.5 * gw, ay0 + 96, "-71% write", 8.5, "700", TEAL, "middle"))
    s.append(_text(ax0 + 4.5 * gw, ay0 + 148, "0 evict", 8.2, "700", TEAL, "middle"))
    s.append(_text(ax0 + 4.5 * gw, ay0 + 159, "0 spill", 8.2, "700", TEAL, "middle"))

    # --- Panel B: Engine TTFT p95 vs BATCH p95 & HIGH p95 ---
    bx0, by0, bwp, bhp = 506, 54, 392, 218
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 42, "(b) Latency Decomposition: Engine p95 vs BATCH p95 (WFQ Pareto)", 10.5, "700", TEXT, "middle"))

    max_s = 410.0
    for tick in (0, 80, 160, 240, 320, 400):
        yy = by0 + bhp - (tick / max_s) * bhp
        s.append(_line(bx0, yy, bx0 + bwp, yy, GRID, 0.8))
        s.append(_text(bx0 - 6, yy + 3.5, str(tick), 9, "400", MUTED, "end"))
    s.append(_text(470, by0 + bhp / 2, "TTFT p95 (seconds)", 9.5, "600", TEXT, "middle", rotate=-90))

    pts_eng: list[tuple[float, float]] = []
    pts_bat: list[tuple[float, float]] = []
    pts_hi: list[tuple[float, float]] = []
    gwb = bwp / len(rungs)
    for i, (lbl, r) in enumerate(rungs):
        cx = bx0 + (i + 0.5) * gwb
        eng95 = float(r["engine_ttft_p95_ms"]) / 1000.0
        bat95 = float(r["batch_ttft_p95_ms"]) / 1000.0
        hi95 = float(r["high_qos_ttft_p95_ms"]) / 1000.0
        ms = float(r["makespan_s"])

        ye = by0 + bhp - (eng95 / max_s) * bhp
        yb = by0 + bhp - (bat95 / max_s) * bhp
        yh = by0 + bhp - (hi95 / max_s) * bhp
        pts_eng.append((cx, ye))
        pts_bat.append((cx, yb))
        pts_hi.append((cx, yh))

        l1, l2 = lbl.split("\n")
        s.append(_text(cx, by0 + bhp + 13, l1, 8.8, "700", TEXT, "middle"))
        s.append(_text(cx, by0 + bhp + 24, l2, 8.2, "500", MUTED, "middle"))
        s.append(_text(cx, by0 + bhp + 36, f"{ms:.0f}s", 7.8, "700" if i == 5 else "400", TEAL if i == 5 else MUTED, "middle"))

    s.append(_polyline(pts_bat, CRIMSON, 2.3))
    s.append(_polyline(pts_eng, NAVY, 2.3))
    s.append(_polyline(pts_hi, TEAL, 2.0, dash="4,3"))

    for i, ((cx, ye), (_, yb), (_, yh)) in enumerate(zip(pts_eng, pts_bat, pts_hi)):
        eng95 = float(rungs[i][1]["engine_ttft_p95_ms"]) / 1000.0
        bat95 = float(rungs[i][1]["batch_ttft_p95_ms"]) / 1000.0
        s.append(_circle(cx, yb, 4.0, CRIMSON))
        s.append(_circle(cx, ye, 4.0, NAVY))
        s.append(_circle(cx, yh, 3.2, TEAL))
        if i == 5:
            s.append(_text(cx + 6, yb - 6, f"{bat95:.0f}s", 8.2, "700", CRIMSON, "start"))
        else:
            s.append(_text(cx, yb - 8, f"{bat95:.0f}s", 8.2, "700", CRIMSON, "middle"))
        off_y = -9 if i < 4 else -10
        s.append(_text(cx, ye + off_y, f"{eng95:.1f}s" if eng95 < 20 else f"{eng95:.0f}s", 8.2, "700", NAVY, "middle"))

    # Legend inside Panel B (clean top-left sky above 313s)
    s.append(_rect(bx0 + 8, by0 + 6, 174, 42, "#FFFFFF", GRID, 0.9, 4))
    s.append(_line(bx0 + 16, by0 + 15, bx0 + 34, by0 + 15, CRIMSON, 2.3))
    s.append(_text(bx0 + 40, by0 + 18, "BATCH User TTFT p95", 8.1, "600", CRIMSON))
    s.append(_line(bx0 + 16, by0 + 27, bx0 + 34, by0 + 27, NAVY, 2.3))
    s.append(_text(bx0 + 40, by0 + 30, "Engine TTFT p95 (vLLM)", 8.1, "600", NAVY))
    s.append(_line(bx0 + 16, by0 + 39, bx0 + 34, by0 + 39, TEAL, 2.0, dash="4,3"))
    s.append(_text(bx0 + 40, by0 + 42, "HIGH QoS p95 (3.8-7.9s)", 8.1, "600", TEAL))

    # Annotation R4 -> R5 (-64.3% BATCH p95)
    s.append(_rect(bx0 + bwp - 126, by0 + 82, 118, 30, "#FEF2F2", CRIMSON, 0.9, 4))
    s.append(_text(bx0 + bwp - 67, by0 + 95, "WFQ Aging (R4->R5):", 7.9, "700", CRIMSON, "middle"))
    s.append(_text(bx0 + bwp - 67, by0 + 106, "-64.3% BATCH p95", 8.2, "700", TEAL, "middle"))

    s.append(_text(w / 2, h - 10, "Bottom row in (b) shows makespan: R5 achieves fastest makespan (585s) while exposing batch_max_wait_s as an explicit spill-vs-fairness knob.", 8.4, "400", MUTED, "middle"))
    return _write_svg("fig3_e2_ablation_ladder.svg", s)


# =============================================================================
# Figure 4: E3 Live 3-Wave Bidirectional Phase-Shift Trace & Outcome Bars
# =============================================================================
def gen_fig4_e3_bidirectional_trace() -> Path:
    trace_full = _downsample(_read_csv("traces/e3_m2m3_full_trace.csv"), 260)
    e3_rows = _read_csv("e3_phase_shift.csv")
    # e3_rows: static_50_50, m2_elastic, m2m3_full

    w, h = 920, 360
    s = _svg_open(w, h, "E3 Live 3-Wave Bidirectional RAM Breathing on DGX Spark")
    s.append(_text(w / 2, 20, "E3: Live 3-Wave Bidirectional KV <-> Sandbox RAM Breathing (24.0 GiB Matched Pool, DGX Spark)", 12.5, "700", NAVY, "middle"))

    # --- Panel A: Time-Series Breathing Trace ---
    ax0, ay0, aw, ah = 54, 52, 540, 232
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 41, "(a) Live Elastic Memory & Real vLLM OS RSS Trace (M2+M3 Full)", 10.5, "700", TEXT, "middle"))

    max_t = 345.0
    max_g = 34.0

    def tx(t: float) -> float:
        return ax0 + (t / max_t) * aw

    def gy(gb: float) -> float:
        return ay0 + ah - (gb / max_g) * ah

    # Wave shading bands (Wave 1: 0..168.8, Wave 2: 168.8..177.8, Wave 3: 177.8..338.3)
    w1_end = float(e3_rows[2]["wave1_s"])
    w2_end = w1_end + float(e3_rows[2]["wave2_s"])
    s.append(_rect(tx(0), ay0, tx(w1_end) - tx(0), ah, TEAL, "none", 0, 0, opacity=0.05))
    s.append(_rect(tx(w1_end), ay0, max(12.0, tx(w2_end) - tx(w1_end)), ah, AMBER, "none", 0, 0, opacity=0.22))
    s.append(_rect(tx(w2_end), ay0, tx(338.3) - tx(w2_end), ah, TEAL, "none", 0, 0, opacity=0.05))

    s.append(_text((tx(0) + tx(w1_end)) / 2, ay0 + 13, "Wave 1: 56 Long-Ctx LLM", 8.5, "700", "#0F766E", "middle"))
    s.append(_text(tx(w1_end) + 8, ay0 + 26, "Wave 2: 80 SB Surge", 8.2, "700", "#B45309", "middle"))
    s.append(_text((tx(w2_end) + tx(338.3)) / 2, ay0 + 13, "Wave 3: 56 Long-Ctx LLM", 8.5, "700", "#0F766E", "middle"))

    # Grid lines
    for tick in (0, 6, 12, 18, 24, 30):
        yy = gy(tick)
        s.append(_line(ax0, yy, ax0 + aw, yy, GRID, 0.8))
        s.append(_text(ax0 - 6, yy + 3.5, f"{tick}", 9, "400", MUTED, "end"))
    for tt in (0, 60, 120, 180, 240, 300):
        xx = tx(tt)
        s.append(_line(xx, ay0, xx, ay0 + ah, GRID, 0.7, dash="2,3"))
        s.append(_text(xx, ay0 + ah + 14, f"{tt}s", 8.8, "400", MUTED, "middle"))
    s.append(_text(16, ay0 + ah / 2, "Memory (GiB)", 9.5, "600", TEXT, "middle", rotate=-90))
    s.append(_text(ax0 + aw / 2, ay0 + ah + 28, "Elapsed Wall Time (seconds)", 9, "600", TEXT, "middle"))

    pts_kv_tgt = [(tx(float(r["t_s"])), gy(float(r["kv_target_mb"]) / 1024.0)) for r in trace_full]
    pts_kv_use = [(tx(float(r["t_s"])), gy(float(r["kv_used_mb"]) / 1024.0)) for r in trace_full]
    pts_sb_cap = [(tx(float(r["t_s"])), gy(float(r["sb_cap_mb"]) / 1024.0)) for r in trace_full]
    pts_rss = [(tx(float(r["t_s"])), gy(float(r["kv_pid_rss_mb"]) / 1024.0)) for r in trace_full]

    # Filled area under kv_used
    poly_kv = [(pts_kv_use[0][0], gy(0))] + pts_kv_use + [(pts_kv_use[-1][0], gy(0))]
    s.append(_polygon(poly_kv, TEAL, 0.14))
    s.append(_polyline(pts_rss, PURPLE, 1.5, dash="4,3", opacity=0.85))
    s.append(_polyline(pts_sb_cap, BLUE, 2.2))
    s.append(_polyline(pts_kv_tgt, TEAL, 2.3))
    s.append(_polyline(pts_kv_use, "#0F766E", 1.5))

    # Legend inside Panel A (bottom-left clear zone)
    s.append(_rect(ax0 + 8, ay0 + ah - 56, 224, 50, "#FFFFFF", GRID, 0.9, 4))
    s.append(_line(ax0 + 16, ay0 + ah - 45, ax0 + 34, ay0 + ah - 45, TEAL, 2.3))
    s.append(_text(ax0 + 40, ay0 + ah - 42, "Tier-2 KV Budget (3.0 <-> 17.0 GiB)", 8.0, "600", TEAL))
    s.append(_line(ax0 + 16, ay0 + ah - 33, ax0 + 34, ay0 + ah - 33, BLUE, 2.2))
    s.append(_text(ax0 + 40, ay0 + ah - 30, "Sandbox cgroup Cap (17.0 <-> 3.0 GiB)", 8.0, "600", BLUE))
    s.append(_line(ax0 + 16, ay0 + ah - 21, ax0 + 34, ay0 + ah - 21, PURPLE, 1.6, dash="4,3"))
    s.append(_text(ax0 + 40, ay0 + ah - 18, "Measured vLLM OS RSS (munmap drop!)", 8.0, "600", PURPLE))

    # Annotation arrow for 4.2s Wave 2 swing
    s.append(_rect(tx(176) + 8, ay0 + 42, 126, 30, "#FFFBEB", AMBER, 0.9, 4))
    s.append(_text(tx(176) + 71, ay0 + 54, "4.2s Burst Swing:", 8.0, "700", "#92400E", "middle"))
    s.append(_text(tx(176) + 71, ay0 + 66, "SB 3->17G (7 steps)", 8.0, "700", BLUE, "middle"))

    # --- Panel B: E3 Outcome Summary Bars ---
    bx0, by0, bwp, bhp = 626, 52, 270, 232
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 41, "(b) E3 Outcome Comparison (3 Waves)", 10.5, "700", TEXT, "middle"))

    conds = [
        ("Static 50/50", e3_rows[0], SLATE),
        ("M2 Elastic", e3_rows[1], BLUE),
        ("M2+M3 Full", e3_rows[2], TEAL),
    ]
    groups_b = [
        ("NVMe Read (GiB)", lambda r: float(r["nvme_read_gb"]), 85.0, lambda v: f"{v:.1f}" if v >= 1 else f"{v:.2f}"),
        ("NVMe Write (GiB)", lambda r: float(r["nvme_write_gb"]), 48.0, lambda v: f"{v:.1f}"),
        ("W3 TTFT p50 (s)", lambda r: float(r["w3_ttft_p50_ms"]) / 1000.0, 40.0, lambda v: f"{v:.1f}s"),
        ("Makespan (s)", lambda r: float(r["total_s"]), 420.0, lambda v: f"{v:.0f}s"),
    ]
    gh = (bhp - 28) / len(groups_b)
    for gi, (glbl, fn, vmax, fmt) in enumerate(groups_b):
        gy0 = by0 + 10 + gi * gh
        s.append(_text(bx0 + 10, gy0 + 8, glbl, 8.6, "700", TEXT))
        bar_max = bwp - 122
        for ci, (clbl, crow, ccol) in enumerate(conds):
            val = fn(crow)
            bw_c = max(3.0, (val / vmax) * bar_max)
            ry = gy0 + 13 + ci * 11
            s.append(_rect(bx0 + 74, ry, bw_c, 8.5, ccol, "none", 0, 1.5))
            s.append(_text(bx0 + 70, ry + 7.5, clbl.split()[0], 7.4, "600" if ci == 2 else "400", ccol, "end"))
            s.append(_text(bx0 + 78 + bw_c, ry + 7.5, fmt(val), 7.8, "700" if ci == 2 else "500", ccol))

    s.append(_text(bx0 + bwp / 2, by0 + bhp + 14, "-99.3% NVMe Read  |  -85.8% Write", 8.6, "700", TEAL, "middle"))
    s.append(_text(bx0 + bwp / 2, by0 + bhp + 27, "4,037 reaped, 112 slabs (28 GiB) freed, 2 hot evac", 8.0, "500", MUTED, "middle"))

    s.append(_text(w / 2, h - 10, "M2+M3 Full also cuts total 3-wave makespan -8.4% (369.2 -> 338.3s) and Wave-2 sandbox freezes -38.6% vs M2 step=1 (44 -> 27).", 8.4, "400", MUTED, "middle"))
    return _write_svg("fig4_e3_bidirectional_trace.svg", s)


# =============================================================================
# Figure 5: E4 Generality — 32B FP8 Larger Model (E4a) + Multimodal VLM (E4b)
# =============================================================================
def gen_fig5_e4_32b_and_vlm() -> Path:
    e4a = _read_csv("e4a_32b_matched32g.csv")
    e4b = _read_csv("e4b_vlm_noncoding.csv")
    e4b_ver = _read_csv("e4b_vlm_noncoding_reap_verify.csv")
    e4b_stats = _read_json("stats/elastic_stats_e4b_vlm_copackd_reap_verify.json")

    w, h = 920, 345
    s = _svg_open(w, h, "E4 Generality: 32B FP8 Model and Multimodal VLM Fleet")
    s.append(_text(w / 2, 20, "E4: Generality Beyond 7B Text Coding — 32B FP8 (64-Layer, 32 MiB KV) & Multimodal VLM via copackd", 12.2, "700", NAVY, "middle"))

    # --- Panel A: E4a 32B FP8 (N=64, 32 GiB matched) ---
    ax0, ay0, aw, ah = 56, 54, 412, 214
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) E4a: Qwen2.5-32B-FP8 (N=64, Matched 32.0 GiB Pool)", 10.3, "700", TEXT, "middle"))

    # Use log10 scale nicely or two side-by-side metric clusters? Side-by-side normalized bars with exact labels!
    # Actually grouped bars in two clean sub-zones: Left = NVMe Read (GiB, log-friendly or broken bar? Better: horizontal log/linear or clean horizontal bars!)
    conds_a = [
        ("Stock vLLM\n(64/64 ok)", e4a[0], SLATE),
        ("Static 50/50\n(13 timeouts!)", e4a[1], CRIMSON),
        ("M2+M3 Full\n(64/64 ok)", e4a[2], TEAL),
    ]
    metrics_a = [
        ("NVMe Read (GiB)", lambda r: float(r["nvme_read_gb"]), 1050.0, lambda v: f"{v:.1f} GiB"),
        ("Engine TTFT p50 (s)", lambda r: float(r["engine_ttft_p50_ms"]) / 1000.0, 155.0, lambda v: f"{v:.1f} s"),
        ("HIGH QoS p50 (s)", lambda r: float(r["high_qos_ttft_p50_ms"]) / 1000.0, 155.0, lambda v: f"{v:.1f} s"),
        ("HIGH QoS p95 (s)", lambda r: float(r["high_qos_ttft_p95_ms"]) / 1000.0, 280.0, lambda v: f"{v:.1f} s"),
    ]
    row_h = (ah - 14) / len(metrics_a)
    for mi, (mlbl, fn, vmax, fmt) in enumerate(metrics_a):
        ry0 = ay0 + 8 + mi * row_h
        s.append(_text(ax0 + 10, ry0 + 9, mlbl, 8.8, "700", TEXT))
        bar_max = aw - 178
        for ci, (clbl, crow, ccol) in enumerate(conds_a):
            val = fn(crow)
            bw_c = max(4.0, (val / vmax) * bar_max)
            ry = ry0 + 14 + ci * 11
            short = clbl.split("\n")[0]
            s.append(_text(ax0 + 84, ry + 7.5, short, 7.7, "700" if ci == 2 else "400", ccol, "end"))
            s.append(_rect(ax0 + 90, ry, bw_c, 8.5, ccol, "none", 0, 1.5))
            extra = " (13 err!)" if (ci == 1 and mi == 0) else ""
            s.append(_text(ax0 + 95 + bw_c, ry + 7.5, fmt(val) + extra, 8.0, "700" if ci >= 1 else "500", ccol))

    s.append(_text(ax0 + aw / 2, ay0 + ah + 14, "-97.7% NVMe Read vs Stock  |  19.0x faster HIGH p50", 8.6, "700", TEAL, "middle"))
    s.append(_text(ax0 + aw / 2, ay0 + ah + 27, "2.87 TiB served from Tier-2 (512 MiB slabs); 13->KV / 2->SB shifts", 8.0, "500", MUTED, "middle"))

    # --- Panel B: E4b Multimodal VLM via copackd ---
    bx0, by0, bwp, bhp = 502, 54, 394, 214
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 42, "(b) E4b: Qwen2.5-VL-7B Multimodal Fleet via copackd (0 Client Edits)", 10.3, "700", TEXT, "middle"))

    d_row = e4b[0]       # direct_vllm
    c_row = e4b_ver[0]   # copackd_full post-reaper-fix verify
    vlm_groups = [
        ("HIGH\np50", float(d_row["high_p50_ms"]) / 1000.0, float(c_row["high_p50_ms"]) / 1000.0),
        ("HIGH\np95", float(d_row["high_p95_ms"]) / 1000.0, float(c_row["high_p95_ms"]) / 1000.0),
        ("RAG\np50", float(d_row["rag_p50_ms"]) / 1000.0, float(c_row["rag_p50_ms"]) / 1000.0),
        ("BATCH\np50", float(d_row["batch_p50_ms"]) / 1000.0, float(c_row["batch_p50_ms"]) / 1000.0),
        ("BATCH\np95", float(d_row["batch_p95_ms"]) / 1000.0, float(c_row["batch_p95_ms"]) / 1000.0),
    ]
    max_v = 56.0
    for tick in (0, 10, 20, 30, 40, 50):
        yy = by0 + bhp - (tick / max_v) * bhp
        s.append(_line(bx0, yy, bx0 + bwp, yy, GRID, 0.8))
        s.append(_text(bx0 - 6, yy + 3.5, f"{tick}s", 8.8, "400", MUTED, "end"))

    gwb = bwp / len(vlm_groups)
    bwv = 24.0
    for i, (glbl, vd, vc) in enumerate(vlm_groups):
        cx = bx0 + (i + 0.5) * gwb
        hd = (vd / max_v) * bhp
        hc = (vc / max_v) * bhp
        s.append(_rect(cx - bwv - 1.5, by0 + bhp - hd, bwv, hd, SLATE, "none", 0, 2))
        s.append(_rect(cx + 1.5, by0 + bhp - hc, bwv, hc, TEAL, "none", 0, 2))
        s.append(_text(cx - bwv / 2 - 1.5, by0 + bhp - hd - 4, f"{vd:.1f}", 8.2, "600", SLATE, "middle"))
        s.append(_text(cx + bwv / 2 + 1.5, by0 + bhp - hc - 4, f"{vc:.1f}", 8.2, "700", TEAL, "middle"))
        l1, l2 = glbl.split("\n")
        s.append(_text(cx, by0 + bhp + 13, l1, 8.6, "700", TEXT, "middle"))
        s.append(_text(cx, by0 + bhp + 24, l2, 8.0, "500", MUTED, "middle"))

    # Legend & Speedup callout inside Panel B
    s.append(_rect(bx0 + 10, by0 + 8, 166, 34, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(bx0 + 18, by0 + 14, 10, 9, SLATE, "none", 0, 1))
    s.append(_text(bx0 + 32, by0 + 22, "direct_vllm (Stock FCFS)", 8.1, "600", SLATE))
    s.append(_rect(bx0 + 18, by0 + 27, 10, 9, TEAL, "none", 0, 1))
    s.append(_text(bx0 + 32, by0 + 35, "copackd_full (Elastic T2)", 8.1, "700", TEAL))

    s.append(_rect(bx0 + 184, by0 + 8, 200, 44, "#CCFBF1", TEAL, 1.0, 4))
    s.append(_text(bx0 + 284, by0 + 21, "31.0x / 25.4x faster HIGH p50/p95", 8.3, "700", "#0F766E", "middle"))
    s.append(_text(bx0 + 284, by0 + 33, f"88/88 TTL closed; {e4b_stats['closed_reaped']} VLM chunks", 7.9, "600", "#0F766E", "middle"))
    s.append(_text(bx0 + 284, by0 + 44, f"& {e4b_stats['reaped_slabs_released']} slabs (1.75 GiB) munmap()'d", 7.9, "600", "#0F766E", "middle"))

    s.append(_text(w / 2, h - 10, "E4a trades +11.3% makespan vs Stock (1,765 vs 1,586s) for -97.7% NVMe read & 0 timeouts; E4b runs real 224x224 PNG base64 VLM requests.", 8.3, "400", MUTED, "middle"))
    return _write_svg("fig5_e4_32b_and_vlm.svg", s)


# =============================================================================
# Figure 6: E5 Open-Loop Poisson Steady State (E5a) + N=512 Showdown (E5b)
# =============================================================================
def gen_fig6_e5_poisson_and_n512() -> Path:
    e5a = _read_csv("e5a_poisson_matched32g.csv")
    e5b = _read_csv("e5b_n512_matched48g.csv")
    trace_5a = _downsample(_read_csv("traces/e5a_poisson_m2m3_full_trace.csv"), 180)
    stats_5a = _read_json("stats/elastic_stats_e5a_poisson_m2m3_full.json")

    w, h = 920, 355
    s = _svg_open(w, h, "E5 Open-Loop Poisson Steady State and High-Density N=512 Showdown")
    s.append(_text(w / 2, 20, "E5: Open-Loop Poisson Steady State (N=256) & High-Density N=512 Matched 48.0 GiB Showdown", 12.4, "700", NAVY, "middle"))

    # --- Panel A: E5a Open-Loop Poisson (Top: Bars, Bottom: Bounded KV Memory Trace) ---
    ax0, ay0, aw, ah = 54, 52, 396, 118
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 41, "(a) E5a: Open-Loop Poisson (N=256 @ 0.5/s, 32 GiB Pool)", 10.2, "700", TEXT, "middle"))

    p_metrics = [
        ("NVMe Write (GiB)", float(e5a[0]["nvme_write_gb"]), float(e5a[1]["nvme_write_gb"]), 58.0, lambda v: f"{v:.1f}G"),
        ("HIGH TTFT p95 (s)", float(e5a[0]["high_qos_ttft_p95_ms"]) / 1000.0, float(e5a[1]["high_qos_ttft_p95_ms"]) / 1000.0, 9.0, lambda v: f"{v:.2f}s"),
        ("NORMAL p95 (s)", float(e5a[0]["normal_ttft_p95_ms"]) / 1000.0, float(e5a[1]["normal_ttft_p95_ms"]) / 1000.0, 9.0, lambda v: f"{v:.2f}s"),
    ]
    for mi, (mlbl, vs, vm, vmax, fmt) in enumerate(p_metrics):
        ry = ay0 + 12 + mi * 35
        s.append(_text(ax0 + 8, ry + 8, mlbl, 8.3, "700", TEXT))
        bmax = aw - 156
        ws = max(4.0, (vs / vmax) * bmax)
        wm = max(4.0, (vm / vmax) * bmax)
        s.append(_rect(ax0 + 102, ry - 1, ws, 10, SLATE, "none", 0, 1.5))
        s.append(_text(ax0 + 106 + ws, ry + 7.5, f"Stock: {fmt(vs)}", 7.8, "500", SLATE))
        s.append(_rect(ax0 + 102, ry + 11, wm, 10, TEAL, "none", 0, 1.5))
        s.append(_text(ax0 + 106 + wm, ry + 19.5, f"M2+M3: {fmt(vm)}", 7.9, "700", TEAL))

    # Sub-panel A2: Steady-State Zero-Drift KV Trace
    tx0, ty0, tw, th = 54, 184, 396, 104
    s.append(_rect(tx0, ty0, tw, th, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(tx0 + 8, ty0 + 13, "Steady-State Tier-2 KV Used vs Budget (Zero Memory Drift)", 8.5, "700", NAVY))
    s.append(_text(tx0 + tw - 8, ty0 + 13, f"0 evict | 0 spill | {stats_5a['reaped_slabs_released']} slabs freed", 8.0, "700", TEAL, "end"))

    max_t5 = 760.0
    max_g5 = 20.0
    for tick in (0, 6, 12, 18):
        yy = ty0 + th - 14 - (tick / max_g5) * (th - 30)
        s.append(_line(tx0 + 26, yy, tx0 + tw - 8, yy, GRID, 0.7))
        s.append(_text(tx0 + 22, yy + 3, f"{tick}G", 7.8, "400", MUTED, "end"))
    pts_5t = [(tx0 + 26 + (float(r["t_s"]) / max_t5) * (tw - 34), ty0 + th - 14 - (float(r["kv_target_mb"]) / 1024.0 / max_g5) * (th - 30)) for r in trace_5a]
    pts_5u = [(tx0 + 26 + (float(r["t_s"]) / max_t5) * (tw - 34), ty0 + th - 14 - (float(r["kv_used_mb"]) / 1024.0 / max_g5) * (th - 30)) for r in trace_5a]
    poly_5u = [(pts_5u[0][0], ty0 + th - 14)] + pts_5u + [(pts_5u[-1][0], ty0 + th - 14)]
    s.append(_polygon(poly_5u, TEAL, 0.16))
    s.append(_polyline(pts_5t, NAVY, 1.5, dash="4,3"))
    s.append(_polyline(pts_5u, TEAL, 2.0))
    for tt in (0, 200, 400, 600, 750):
        xx = tx0 + 26 + (tt / max_t5) * (tw - 34)
        s.append(_text(xx, ty0 + th - 3, f"{tt}s", 7.6, "400", MUTED, "middle"))
    s.append(_text(tx0 + tw / 2, ty0 + th + 15, "-94.5% NVMe Write (51.1 -> 2.83 GiB) | 6,031 chunks reaped", 8.4, "700", TEAL, "middle"))

    # --- Panel B: E5b N=512 Showdown (48.0 GiB matched pool) ---
    bx0, by0, bwp, bhp = 486, 52, 410, 236
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 41, "(b) E5b: N=512 Showdown (2,352 Turns, Matched 48.0 GiB Pool)", 10.2, "700", TEXT, "middle"))

    conds_b = [
        ("Stock vLLM", e5b[0], SLATE, "15 timeouts!"),
        ("Static 50/50", e5b[1], CRIMSON, "109 timeouts!"),
        ("M2+M3 Full", e5b[2], TEAL, "512/512 (0 err)"),
    ]
    metrics_b = [
        ("Verified Agents (/512)", lambda r: float(r["verified_agents"]), 560.0, lambda v: f"{int(v)}/512"),
        ("NVMe Read (GiB, dm-2)", lambda r: float(r["nvme_read_gb"]), 700.0, lambda v: f"{v:.1f} GiB"),
        ("Engine TTFT p50 (s)", lambda r: float(r["engine_ttft_p50_ms"]) / 1000.0, 108.0, lambda v: f"{v:.1f} s"),
        ("HIGH QoS p50 (s)", lambda r: float(r["high_qos_ttft_p50_ms"]) / 1000.0, 108.0, lambda v: f"{v:.1f} s"),
        ("HIGH QoS p95 (s)", lambda r: float(r["high_qos_ttft_p95_ms"]) / 1000.0, 390.0, lambda v: f"{v:.1f} s"),
    ]
    rh = (bhp - 12) / len(metrics_b)
    for mi, (mlbl, fn, vmax, fmt) in enumerate(metrics_b):
        ry0 = by0 + 7 + mi * rh
        s.append(_text(bx0 + 10, ry0 + 9, mlbl, 8.4, "700", TEXT))
        bmax = bwp - 186
        for ci, (clbl, crow, ccol, tag) in enumerate(conds_b):
            val = fn(crow)
            bw_c = max(4.0, (val / vmax) * bmax)
            ry = ry0 + 13 + ci * 10.2
            s.append(_text(bx0 + 76, ry + 7.2, clbl, 7.6, "700" if ci == 2 else "400", ccol, "end"))
            s.append(_rect(bx0 + 82, ry, bw_c, 8.0, ccol, "none", 0, 1.5))
            suffix = f" ({tag})" if mi == 0 else ""
            s.append(_text(bx0 + 86 + bw_c, ry + 7.2, fmt(val) + suffix, 7.7, "700" if ci == 2 else "500", ccol))

    s.append(_text(bx0 + bwp / 2, by0 + bhp + 15, "Only M2+M3 completes 512/512 (0 err) | -82.7% NVMe Read | 53.5x HIGH p50", 8.4, "700", TEAL, "middle"))
    s.append(_text(w / 2, h - 10, "In E5b, M2+M3 executes 14 SB->KV & 7 KV->SB bidirectional shifts, reaps 13,509 chunks, and frees 203 slabs (50.75 GiB) with 0 B left on disk.", 8.3, "400", MUTED, "middle"))
    return _write_svg("fig6_e5_poisson_and_n512.svg", s)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = [
        gen_fig1_architecture(),
        gen_fig2_e1_matched_and_inversion(),
        gen_fig3_e2_ablation_ladder(),
        gen_fig4_e3_bidirectional_trace(),
        gen_fig5_e4_32b_and_vlm(),
        gen_fig6_e5_poisson_and_n512(),
    ]
    for f in figs:
        print(f"Generated {f.relative_to(ROOT)} ({f.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
