#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures for Paper 2 directly from raw DGX Spark CSV/JSON/traces.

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
    size: float = 11,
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
    w, h = 920, 412
    s = _svg_open(w, h, "CoPack-Agents v0.0.2 Elastic Unified-Memory Architecture")

    # Title banner
    s.append(_text(w / 2, 22, "CoPack (CoPack-Agents v0.0.2): Elastic Unified-Memory Co-Packing Architecture (TP=1)", 12.8, "700", NAVY, "middle"))
    s.append(_text(w / 2, 38, "Single-node unified memory (evaluated on Linux DGX Spark + vLLM 0.35.0): bidirectional mmap/munmap slab swapping + lifecycle-aware admission", 9.6, "400", MUTED, "middle"))

    # Top: Agent Fleet & copackd Admission Proxy
    s.append(_rect(24, 52, 872, 66, "#F1F5F9", NAVY, 1.3, 7))
    s.append(_text(38, 70, "AI Agent Fleet (Coding, GUI/VLM, RAG, Stateless API)  -->  copackd OpenAI Proxy & Smooth-WFQ QueuePacingGate", 10.8, "700", NAVY))
    boxes_top = [
        (38, 78, 195, 32, "#EFF6FF", BLUE, "QoS Bands (HIGH / NORMAL / BATCH)", "Reserved HIGH + batch_headroom"),
        (246, 78, 210, 32, "#ECFDF5", TEAL, "Smooth WFQ Wait-Credit Aging", "Band promotion + continuous credit_s"),
        (469, 78, 200, 32, "#FFFBEB", AMBER, "Multimodal + Lifecycle Tracker", "85/512/1024 ViT est. + idle TTL reap"),
        (682, 78, 200, 32, "#F5F3FF", PURPLE, "Engine Adapters (vLLM Live)", "SGLang / llama.cpp unit-tested only"),
    ]
    for bx, by, bw, bh, bg, st, t1, t2 in boxes_top:
        s.append(_rect(bx, by, bw, bh, bg, st, 1.0, 5))
        s.append(_text(bx + bw / 2, by + 13, t1, 8.8, "700", TEXT, "middle"))
        s.append(_text(bx + bw / 2, by + 25, t2, 7.8, "400", MUTED, "middle"))

    # Middle Left: Sandbox Memory Pool
    s.append(_rect(24, 146, 286, 178, "#F8FAFC", BLUE, 1.4, 7))
    s.append(_text(167, 165, "Sandbox Memory Pool", 11, "700", BLUE, "middle"))
    s.append(_text(167, 179, "CgroupV2Controller (POSIX driver unit-tested)", 8.6, "600", MUTED, "middle"))

    s.append(_rect(38, 190, 258, 44, "#FFFFFF", "#CBD5E1", 1.0, 5))
    s.append(_text(167, 206, "Zero-Swap OS Process Sandboxes", 9, "700", TEXT, "middle"))
    s.append(_text(167, 219, "M_eff strips inactive_file + slab_reclaimable", 7.9, "400", MUTED, "middle"))
    s.append(_text(167, 229, "Linux PSI + waiting_admitters pressure telemetry", 7.9, "400", MUTED, "middle"))

    s.append(_rect(38, 244, 258, 34, "#EFF6FF", BLUE, 1.0, 5))
    s.append(_text(167, 258, "Dynamic memory.max Ceiling", 9, "700", BLUE, "middle"))
    s.append(_text(167, 270, "pre_shrink_hook freezes IDLE + memory.reclaim", 7.9, "400", MUTED, "middle"))

    s.append(_rect(38, 286, 258, 28, "#FFFFFF", LIGHT_SLATE, 0.9, 5))
    s.append(_text(167, 303, "destroy_agent() -> authoritative PHASE_CLOSED", 8.5, "600", NAVY, "middle"))

    # Middle Center: Control Plane (SHM + Orchestrator)
    s.append(_rect(326, 146, 232, 178, "#FFFBEB", AMBER, 1.4, 7))
    s.append(_text(442, 165, "Shared-Memory Control Plane", 11, "700", "#92400E", "middle"))

    s.append(_rect(338, 176, 208, 42, "#FFFFFF", AMBER, 1.0, 5))
    s.append(_text(442, 191, "PhaseMapSHM (256 KiB Seqlock)", 9, "700", TEXT, "middle"))
    s.append(_text(442, 204, "CLOSED | IDLE | THINKING | ACTING + QoS", 8, "400", MUTED, "middle"))
    s.append(_text(442, 214, "Stale-slot reclaim + bounded closed history", 7.7, "400", MUTED, "middle"))

    s.append(_rect(338, 225, 208, 44, "#FFFFFF", TEAL, 1.1, 5))
    s.append(_text(442, 240, "BudgetSHM v2 (256 B Dual-Cacheline)", 9, "700", TEAL, "middle"))
    s.append(_text(442, 253, "L0: req_seq, target_kv | L1: acked, slab_size", 7.6, "400", MUTED, "middle"))
    s.append(_text(442, 263, "L1: alloc_kv, kv_pid (TP=1 guard), drain_us", 7.6, "400", MUTED, "middle"))

    s.append(_rect(338, 276, 208, 40, "#FEF3C7", AMBER, 1.0, 5))
    s.append(_text(442, 291, "ElasticMemoryOrchestrator", 9, "700", "#92400E", "middle"))
    s.append(_text(442, 303, "Two-phase shrink-before-grow conservation", 8, "400", TEXT, "middle"))
    s.append(_text(442, 312, "Proportional burst (max_step=8) + rollback", 7.7, "400", MUTED, "middle"))

    # Middle Right: Inference & Two-Tier Elastic KV Hierarchy
    s.append(_rect(574, 146, 322, 178, "#F0FDFA", TEAL, 1.4, 7))
    s.append(_text(735, 165, "Local LLM Engine (vLLM 0.35.0, TP=1)", 11, "700", TEAL, "middle"))
    s.append(_text(735, 179, "Tier-Specialized Eviction + Elastic Slab Pool", 9, "600", MUTED, "middle"))

    s.append(_rect(588, 189, 294, 34, "#FFFFFF", NAVY, 1.0, 5))
    s.append(_text(735, 203, "Tier-1 Pinned CPU DMA Gateway (low_queue)", 9, "700", NAVY, "middle"))
    s.append(_text(735, 215, "Avoids Two-Tier Policy Inversion (Section 6, Lesson 1)", 7.9, "400", MUTED, "middle"))

    s.append(_rect(588, 230, 294, 52, "#CCFBF1", TEAL, 1.2, 5))
    s.append(_text(735, 245, "Tier-2 ElasticRAMSlabTierManager (auto_belady)", 9, "700", "#0F766E", "middle"))
    s.append(_text(735, 258, "Geometry-aligned OS mmap/munmap slabs (256-512 MiB)", 7.9, "400", TEXT, "middle"))
    s.append(_text(735, 269, "Proactive CLOSED reap + dual-pinned compaction", 7.9, "400", TEXT, "middle"))
    s.append(_text(735, 279, "Hot-chunk evacuation; acks physical munmap()", 7.8, "400", MUTED, "middle"))

    s.append(_rect(588, 288, 294, 28, "#FFFFFF", CRIMSON, 1.0, 5))
    s.append(_text(735, 300, "Tier-3 ExclusiveDiskSpillStore (Write-on-Evict)", 8.5, "700", CRIMSON, "middle"))
    s.append(_text(735, 311, "256 MiB pending cap; gen-IDs; startup sweep; fadvise", 7.6, "400", MUTED, "middle"))

    # Bottom Unified Physical Memory Conservation Bar
    s.append(_rect(24, 344, 872, 50, "#0F172A", NAVY, 1.2, 7))
    s.append(_text(460, 362, "Shared Physical Unified Memory Pool  (Strict Conservation: M_sb(t) + M_T1 + M_T2,alloc(t) <= M_total)", 10.3, "700", "#FFFFFF", "middle"))
    s.append(_rect(44, 371, 320, 14, BLUE, "none", 0, 3))
    s.append(_text(204, 381, "Sandbox Pool M_sb(t)  <-- shrinks/grows", 8.5, "700", "#FFFFFF", "middle"))
    s.append(_rect(370, 371, 120, 14, AMBER, "none", 0, 3))
    s.append(_text(430, 381, "Tier-1 DMA (fixed)", 8.5, "700", "#FFFFFF", "middle"))
    s.append(_rect(496, 371, 380, 14, TEAL, "none", 0, 3))
    s.append(_text(686, 381, "grows/shrinks -->  Tier-2 Elastic Slabs M_T2(t)", 8.5, "700", "#FFFFFF", "middle"))

    # Connecting Arrows
    s.append(_line(167, 118, 167, 144, NAVY, 1.3, marker_end="arrow-dark"))
    s.append(_line(442, 118, 442, 144, AMBER, 1.3, marker_end="arrow-amber"))
    s.append(_line(735, 118, 735, 144, TEAL, 1.3, marker_end="arrow-teal"))
    s.append(_line(310, 200, 325, 200, AMBER, 1.4, marker_start="arrow-amber", marker_end="arrow-amber"))
    s.append(_line(310, 260, 325, 260, NAVY, 1.4, marker_start="arrow-dark", marker_end="arrow-dark"))
    s.append(_line(558, 200, 573, 200, AMBER, 1.4, marker_end="arrow-amber"))
    s.append(_line(558, 250, 573, 250, TEAL, 1.4, marker_start="arrow-teal", marker_end="arrow-teal"))
    s.append(_line(167, 324, 167, 342, BLUE, 1.4, marker_start="arrow-dark", marker_end="arrow-dark"))
    s.append(_line(735, 324, 735, 342, TEAL, 1.4, marker_start="arrow-teal", marker_end="arrow-teal"))

    return _write_svg("fig1_architecture.svg", s)


# =============================================================================
# Figure 2: E1 Matched 24 GiB Pool + Two-Tier Policy Inversion (Apples-to-Apples)
# =============================================================================
def gen_fig2_e1_matched_and_inversion() -> Path:
    rows = _read_csv("e1_n192_matched24g.csv")
    thrash_rows = _read_csv("ablation_t1_thrash_proof/e1_n192_matched24g.csv")
    thrash_pol = _read_json("ablation_t1_thrash_proof/policy_stats_e1_static_50_50.json")
    static_v2_pol = _read_json("stats/policy_stats_e1_static_50_50.json")
    full_stats = _read_json("stats/elastic_stats_e1_m2m3_full.json")

    spill_r_gib = full_stats["spill_stats"]["spill_read_bytes"] / (1024.0 ** 3)  # 15.39 GiB

    # E1 rows: 0=stock, 1=static_50_50, 2=full, 3=elastic_basic, 4=static_kv_heavy, 5=static_sb_heavy
    e1_items = [
        ("Stock vLLM", rows[0], SLATE),
        ("Static 50/50", rows[1], LIGHT_SLATE),
        ("Static KV-Hvy", rows[4], AMBER),
        ("Static SB-Hvy", rows[5], CRIMSON),
        ("Elastic-Basic", rows[3], BLUE),
        ("CoPack (Full)", rows[2], TEAL),
    ]

    w, h = 920, 355
    s = _svg_open(w, h, "E1 Matched 24 GiB Comparison and Apples-to-Apples Two-Tier Policy Inversion")
    s.append(_text(w / 2, 20, "E1: Matched 24.0 GiB Pool (N=192, Qwen2.5-Coder-7B FP8) & Two-Tier Policy Inversion", 12.4, "700", NAVY, "middle"))

    # --- Panel A: Left (Physical dm-2 NVMe Read/Write + User/HIGH TTFT labels) ---
    ax0, ay0, aw, ah = 54, 52, 505, 222
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) Physical NVMe I/O (dm-2, GiB) Across All 6 Matched 24 GiB Splits", 10.3, "700", TEXT, "middle"))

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
        usr_p95 = float(r["ttft_p95_ms"]) / 1000.0
        hi_p50 = float(r["high_qos_ttft_p50_ms"]) / 1000.0
        cx = ax0 + (idx + 0.5) * grp_w

        hr = (nv_r / max_y) * ah
        hw = (nv_w / max_y) * ah
        x_r = cx - bar_w - 2
        x_w = cx + 2
        s.append(_rect(x_r, ay0 + ah - hr, bar_w, hr, col, "none", 0, 2))
        s.append(_rect(x_w, ay0 + ah - hw, bar_w, hw, col, col, 0.8, 2, opacity=0.35))

        lbl_r = f"{nv_r:.1f}*" if lbl == "CoPack (Full)" else f"{nv_r:.1f}"
        s.append(_text(x_r + bar_w / 2, ay0 + ah - hr - 4, lbl_r, 8.4, "700", col, "middle"))
        s.append(_text(x_w + bar_w / 2, ay0 + ah - hw - 4, f"{nv_w:.1f}", 8, "600", MUTED, "middle"))
        is_cp = lbl == "CoPack (Full)"
        s.append(_text(cx, ay0 + ah + 13, lbl, 8.5, "700" if is_cp else "500", TEAL if is_cp else TEXT, "middle"))
        s.append(_text(cx, ay0 + ah + 24, f"HI p50: {hi_p50:.1f}s", 7.6, "600" if is_cp else "400", TEAL if is_cp else MUTED, "middle"))
        s.append(_text(cx, ay0 + ah + 34, f"Usr p95: {usr_p95:.0f}s", 7.4, "400", MUTED, "middle"))

    # Legend inside Panel A
    s.append(_rect(ax0 + 10, ay0 + 8, 174, 34, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(ax0 + 18, ay0 + 14, 11, 9, NAVY, "none", 0, 1))
    s.append(_text(ax0 + 34, ay0 + 22, "Solid: dm-2 Read (GiB)", 8.1, "600", TEXT))
    s.append(_rect(ax0 + 18, ay0 + 27, 11, 9, NAVY, NAVY, 0.8, 1, opacity=0.35))
    s.append(_text(ax0 + 34, ay0 + 35, "Light: dm-2 Write (GiB)", 8.1, "500", MUTED))

    # Honest callout badge on CoPack (showing BOTH logical and physical)
    s.append(_rect(ax0 + aw - 178, ay0 + 8, 170, 44, "#CCFBF1", TEAL, 1.0, 4))
    s.append(_text(ax0 + aw - 93, ay0 + 21, f"-84.9% Logical Read ({spill_r_gib:.1f}G)", 8.1, "700", "#0F766E", "middle"))
    s.append(_text(ax0 + aw - 93, ay0 + 33, "-92.1%* Physical dm-2 Read", 8.0, "600", "#0F766E", "middle"))
    s.append(_text(ax0 + aw - 93, ay0 + 45, "+6.5% Makespan | +16.6% Usr p95", 7.6, "500", SLATE, "middle"))

    # --- Panel B: Right (Apples-to-Apples Static 50/50 Two-Tier Policy Inversion) ---
    bx0, by0, bw, bh = 594, 52, 302, 222
    s.append(_rect(bx0, by0, bw, bh, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bw / 2, 42, "(b) Two-Tier Inversion: Static 50/50 v1 vs v2", 10.3, "700", TEXT, "middle"))

    bad_ev = thrash_pol["evictions"] / 1000.0        # 142.2k
    good_ev = static_v2_pol["evictions"] / 1000.0    # 45.8k (-67.8%)
    bad_ms = float(thrash_rows[1]["makespan_s"])     # 1009.7
    good_ms = float(rows[1]["makespan_s"])           # 599.6 (-40.6%)
    bad_nv = float(thrash_rows[1]["nvme_read_gb"])   # 262.4
    good_nv = float(rows[1]["nvme_read_gb"])         # 122.4 (-53.4%)

    metrics_b = [
        ("Tier-1 Evictions (k)  [-67.8%]", bad_ev, good_ev, 165.0, lambda v: f"{v:.1f}k"),
        ("Makespan (s)  [-40.6%]", bad_ms, good_ms, 1180.0, lambda v: f"{v:.0f}s"),
        ("NVMe dm-2 Read (GiB)  [-53.4%]", bad_nv, good_nv, 305.0, lambda v: f"{v:.1f}G"),
    ]
    row_h = 53.0
    for i, (mlbl, v_bad, v_good, vmax, fmt) in enumerate(metrics_b):
        ry = by0 + 22 + i * row_h
        s.append(_text(bx0 + 12, ry, mlbl, 8.6, "700", TEXT))
        bar_max_w = bw - 82
        wb = max(4.0, (v_bad / vmax) * bar_max_w)
        wg = max(4.0, (v_good / vmax) * bar_max_w)
        s.append(_rect(bx0 + 12, ry + 5, wb, 13, CRIMSON, "none", 0, 2))
        s.append(_text(bx0 + 16 + wb, ry + 15, fmt(v_bad), 8.2, "700", CRIMSON))
        s.append(_rect(bx0 + 12, ry + 22, wg, 13, BLUE, "none", 0, 2))
        s.append(_text(bx0 + 16 + wg, ry + 32, fmt(v_good), 8.2, "700", BLUE))

    # Legend at bottom of Panel B
    s.append(_rect(bx0 + 10, by0 + bh - 40, bw - 20, 34, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(bx0 + 18, by0 + bh - 34, 10, 9, CRIMSON, "none", 0, 1))
    s.append(_text(bx0 + 32, by0 + bh - 26, "Static v1: 1.5G T1 auto_belady (98.4% THINK)", 7.6, "600", CRIMSON))
    s.append(_rect(bx0 + 18, by0 + bh - 20, 10, 9, BLUE, "none", 0, 1))
    s.append(_text(bx0 + 32, by0 + bh - 12, "Static v2: 4.0G T1 low_queue (same 24G pool)", 7.6, "700", BLUE))
    s.append(_text(bx0 + bw / 2, by0 + bh + 14, "Apples-to-apples Static 50/50 (T2 reads -74.7%)", 8.1, "700", TEXT, "middle"))
    s.append(_text(bx0 + bw / 2, by0 + bh + 25, "Note: v1->v2 changed T1 size (1.5->4G) & policy", 7.6, "500", MUTED, "middle"))
    s.append(_text(bx0 + bw / 2, by0 + bh + 35, "simultaneously (see Section 6, Lesson 1).", 7.6, "500", MUTED, "middle"))

    s.append(_text(w / 2, h - 8, "*CoPack buffered spill reads benefited from Linux page cache (8.3G dm-2 vs 15.4G logical spill). All 6 runs: 192/192 verified, 0 OOM, 0 err.", 8.2, "400", MUTED, "middle"))
    return _write_svg("fig2_e1_matched_and_inversion.svg", s)


# =============================================================================
# Figure 3: E2 Single-Factor Mechanism Ablation (6 Rungs)
# =============================================================================
def gen_fig3_e2_ablation_ladder() -> Path:
    e1 = _read_csv("e1_n192_matched24g.csv")
    e2 = _read_csv("e2_ablation_ladder.csv")

    rungs = [
        ("R0\nElastic-Basic", e1[3]),
        ("R1\n+Reap", e2[0]),
        ("R2\n+ExclSpill", e2[1]),
        ("R3\n+PropStep", e2[2]),
        ("R4\n+Pacing", e2[3]),
        ("R5\n+WFQ", e1[2]),
    ]

    w, h = 920, 355
    s = _svg_open(w, h, "E2 Single-Factor Mechanism Ablation")
    s.append(_text(w / 2, 20, "E2: Single-Factor Mechanism Ablation (N=192, Matched 24.0 GiB Pool, 0 Errors Across All 6 Rungs)", 12.2, "700", NAVY, "middle"))

    # --- Panel A: Physical dm-2 NVMe Read/Write GiB + Shift Count ---
    ax0, ay0, aw, ah = 54, 54, 400, 216
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) Physical NVMe I/O (dm-2, GiB) & Elastic Shift Count", 10.2, "700", TEXT, "middle"))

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
        s.append(_text(cx, ay0 + ah + 13, l1, 8.6, "700", TEXT, "middle"))
        s.append(_text(cx, ay0 + ah + 24, l2, 7.6, "500", MUTED, "middle"))
        s.append(_text(cx, ay0 + ah + 36, f"{sh} shifts", 7.8, "600", TEAL if sh <= 9 else SLATE, "middle"))

    s.append(_rect(ax0 + aw - 148, ay0 + 8, 140, 34, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(ax0 + aw - 140, ay0 + 14, 10, 9, BLUE, "none", 0, 1))
    s.append(_text(ax0 + aw - 126, ay0 + 22, "dm-2 Read (GiB)", 8.1, "600", TEXT))
    s.append(_rect(ax0 + aw - 140, ay0 + 27, 10, 9, AMBER, "none", 0, 1))
    s.append(_text(ax0 + aw - 126, ay0 + 35, "dm-2 Write (GiB)", 8.1, "600", TEXT))

    s.append(_text(ax0 + 2.5 * gw, ay0 + 96, "-71% write", 8.4, "700", TEAL, "middle"))
    s.append(_text(ax0 + 4.5 * gw, ay0 + 138, "0 evict", 8.1, "700", TEAL, "middle"))
    s.append(_text(ax0 + 4.5 * gw, ay0 + 149, "0 spill*", 8.1, "700", TEAL, "middle"))

    # --- Panel B: Full Latency Decomposition (BATCH p95, User p95, Engine p95, HIGH p95) ---
    bx0, by0, bwp, bhp = 506, 54, 392, 216
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 42, "(b) Latency Decomposition: User vs Engine vs BATCH p95", 10.2, "700", TEXT, "middle"))

    max_s = 410.0
    for tick in (0, 80, 160, 240, 320, 400):
        yy = by0 + bhp - (tick / max_s) * bhp
        s.append(_line(bx0, yy, bx0 + bwp, yy, GRID, 0.8))
        s.append(_text(bx0 - 6, yy + 3.5, str(tick), 9, "400", MUTED, "end"))
    s.append(_text(470, by0 + bhp / 2, "TTFT p95 (seconds)", 9.5, "600", TEXT, "middle", rotate=-90))

    pts_eng: list[tuple[float, float]] = []
    pts_usr: list[tuple[float, float]] = []
    pts_bat: list[tuple[float, float]] = []
    pts_hi: list[tuple[float, float]] = []
    gwb = bwp / len(rungs)
    for i, (lbl, r) in enumerate(rungs):
        cx = bx0 + (i + 0.5) * gwb
        eng95 = float(r["engine_ttft_p95_ms"]) / 1000.0
        usr95 = float(r["ttft_p95_ms"]) / 1000.0
        bat95 = float(r["batch_ttft_p95_ms"]) / 1000.0
        hi95 = float(r["high_qos_ttft_p95_ms"]) / 1000.0
        ms = float(r["makespan_s"])

        pts_eng.append((cx, by0 + bhp - (eng95 / max_s) * bhp))
        pts_usr.append((cx, by0 + bhp - (usr95 / max_s) * bhp))
        pts_bat.append((cx, by0 + bhp - (bat95 / max_s) * bhp))
        pts_hi.append((cx, by0 + bhp - (hi95 / max_s) * bhp))

        l1, l2 = lbl.split("\n")
        s.append(_text(cx, by0 + bhp + 13, l1, 8.6, "700", TEXT, "middle"))
        s.append(_text(cx, by0 + bhp + 24, l2, 7.6, "500", MUTED, "middle"))
        s.append(_text(cx, by0 + bhp + 36, f"{ms:.0f}s", 7.8, "700" if i == 5 else "400", TEAL if i == 5 else MUTED, "middle"))

    s.append(_polyline(pts_bat, CRIMSON, 2.2))
    s.append(_polyline(pts_usr, AMBER, 2.0, dash="5,3"))
    s.append(_polyline(pts_eng, NAVY, 2.2))
    s.append(_polyline(pts_hi, TEAL, 1.8, dash="3,2"))

    for i in range(len(rungs)):
        cx, ye = pts_eng[i]
        _, yu = pts_usr[i]
        _, yb = pts_bat[i]
        _, yh = pts_hi[i]
        eng95 = float(rungs[i][1]["engine_ttft_p95_ms"]) / 1000.0
        usr95 = float(rungs[i][1]["ttft_p95_ms"]) / 1000.0
        bat95 = float(rungs[i][1]["batch_ttft_p95_ms"]) / 1000.0
        s.append(_circle(cx, yb, 3.8, CRIMSON))
        s.append(_circle(cx, yu, 3.6, AMBER))
        s.append(_circle(cx, ye, 3.8, NAVY))
        s.append(_circle(cx, yh, 3.0, TEAL))

        # Label BATCH p95
        if i == 5:
            s.append(_text(cx + 5, yb - 5, f"{bat95:.0f}s", 8.0, "700", CRIMSON, "start"))
        else:
            s.append(_text(cx, yb - 8, f"{bat95:.0f}s", 8.0, "700", CRIMSON, "middle"))

        # Label User p95 where it diverges from Engine p95 (R4, R5)
        if i == 4:
            s.append(_text(cx, yu - 8, f"Usr {usr95:.0f}s", 7.6, "700", "#B45309", "middle"))
            s.append(_text(cx, ye - 8, f"{eng95:.1f}s", 7.8, "700", NAVY, "middle"))
        elif i == 5:
            s.append(_text(cx, yu + 12, f"Usr {usr95:.0f}s", 7.6, "700", "#B45309", "middle"))
            s.append(_text(cx, ye - 8, f"{eng95:.1f}s", 7.8, "700", NAVY, "middle"))
        else:
            s.append(_text(cx, ye - 9, f"{eng95:.0f}s", 7.9, "700", NAVY, "middle"))

    # Legend inside Panel B
    s.append(_rect(bx0 + 8, by0 + 6, 178, 52, "#FFFFFF", GRID, 0.9, 4))
    s.append(_line(bx0 + 16, by0 + 14, bx0 + 34, by0 + 14, CRIMSON, 2.2))
    s.append(_text(bx0 + 40, by0 + 17, "BATCH User TTFT p95", 7.9, "600", CRIMSON))
    s.append(_line(bx0 + 16, by0 + 25, bx0 + 34, by0 + 25, AMBER, 2.0, dash="5,3"))
    s.append(_text(bx0 + 40, by0 + 28, "Overall User TTFT p95", 7.9, "600", "#B45309"))
    s.append(_line(bx0 + 16, by0 + 36, bx0 + 34, by0 + 36, NAVY, 2.2))
    s.append(_text(bx0 + 40, by0 + 39, "Engine TTFT p95 (vLLM)", 7.9, "600", NAVY))
    s.append(_line(bx0 + 16, by0 + 47, bx0 + 34, by0 + 47, TEAL, 1.8, dash="3,2"))
    s.append(_text(bx0 + 40, by0 + 50, "HIGH QoS p95 (3.8-7.9s)", 7.9, "600", TEAL))

    # Annotation R4 -> R5
    s.append(_rect(bx0 + bwp - 128, by0 + 68, 120, 30, "#FEF2F2", CRIMSON, 0.9, 4))
    s.append(_text(bx0 + bwp - 68, by0 + 80, "WFQ Aging (R4->R5):", 7.8, "700", CRIMSON, "middle"))
    s.append(_text(bx0 + bwp - 68, by0 + 91, "-64.3% BATCH p95", 8.0, "700", TEAL, "middle"))

    s.append(_text(w / 2, h - 8, "*R4 achieves 0 evictions / 0 spills (zero page-cache confounder; peak KV 12.24 GiB) but spikes User p95 to 139s & BATCH p95 to 313s.", 8.2, "400", MUTED, "middle"))
    return _write_svg("fig3_e2_ablation_ladder.svg", s)


# =============================================================================
# Figure 4: E3 Live 3-Wave Bidirectional Phase-Shift Trace & Honest Outcomes
# =============================================================================
def gen_fig4_e3_bidirectional_trace() -> Path:
    trace_full = _downsample(_read_csv("traces/e3_m2m3_full_trace.csv"), 260)
    e3_rows = _read_csv("e3_phase_shift.csv")
    e3_stats = _read_json("stats/elastic_stats_e3_m2m3_full.json")
    # e3_rows: 0=static_50_50, 1=elastic_basic, 2=copack_full

    spill_r = e3_stats["spill_stats"]["spill_read_bytes"] / (1024.0 ** 3)  # 6.92 GiB
    spill_w = e3_stats["spill_stats"]["spill_write_bytes"] / (1024.0 ** 3)  # 9.38 GiB

    w, h = 920, 365
    s = _svg_open(w, h, "E3 Live 3-Wave Bidirectional RAM Breathing on DGX Spark")
    s.append(_text(w / 2, 20, "E3: Live 3-Wave Bidirectional KV <-> Sandbox RAM Breathing (24.0 GiB Matched Pool, DGX Spark)", 12.3, "700", NAVY, "middle"))

    # --- Panel A: Time-Series Breathing Trace ---
    ax0, ay0, aw, ah = 54, 52, 534, 232
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 41, "(a) Live Elastic Memory & Real vLLM OS RSS Trace (CoPack Full)", 10.3, "700", TEXT, "middle"))

    max_t = 345.0
    max_g = 34.0

    def tx(t: float) -> float:
        return ax0 + (t / max_t) * aw

    def gy(gb: float) -> float:
        return ay0 + ah - (gb / max_g) * ah

    w1_end = float(e3_rows[2]["wave1_s"])
    w2_end = w1_end + float(e3_rows[2]["wave2_s"])
    s.append(_rect(tx(0), ay0, tx(w1_end) - tx(0), ah, TEAL, "none", 0, 0, opacity=0.05))
    s.append(_rect(tx(w1_end), ay0, max(12.0, tx(w2_end) - tx(w1_end)), ah, AMBER, "none", 0, 0, opacity=0.22))
    s.append(_rect(tx(w2_end), ay0, tx(338.3) - tx(w2_end), ah, TEAL, "none", 0, 0, opacity=0.05))

    s.append(_text((tx(0) + tx(w1_end)) / 2, ay0 + 13, "Wave 1: 56 Long-Ctx LLM", 8.4, "700", "#0F766E", "middle"))
    s.append(_text(tx(w1_end) + 8, ay0 + 26, "Wave 2: 9.0s SB Burst", 8.0, "700", "#B45309", "middle"))
    s.append(_text((tx(w2_end) + tx(338.3)) / 2, ay0 + 13, "Wave 3: 56 Long-Ctx LLM", 8.4, "700", "#0F766E", "middle"))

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

    poly_kv = [(pts_kv_use[0][0], gy(0))] + pts_kv_use + [(pts_kv_use[-1][0], gy(0))]
    s.append(_polygon(poly_kv, TEAL, 0.14))
    s.append(_polyline(pts_rss, PURPLE, 1.5, dash="4,3", opacity=0.85))
    s.append(_polyline(pts_sb_cap, BLUE, 2.2))
    s.append(_polyline(pts_kv_tgt, TEAL, 2.3))
    s.append(_polyline(pts_kv_use, "#0F766E", 1.5))

    # Legend inside Panel A
    s.append(_rect(ax0 + 8, ay0 + ah - 56, 232, 50, "#FFFFFF", GRID, 0.9, 4))
    s.append(_line(ax0 + 16, ay0 + ah - 45, ax0 + 34, ay0 + ah - 45, TEAL, 2.3))
    s.append(_text(ax0 + 40, ay0 + ah - 42, "Tier-2 KV Budget (3.0 <-> 17.0 GiB)", 7.9, "600", TEAL))
    s.append(_line(ax0 + 16, ay0 + ah - 33, ax0 + 34, ay0 + ah - 33, BLUE, 2.2))
    s.append(_text(ax0 + 40, ay0 + ah - 30, "Sandbox cgroup Cap (17.0 <-> 3.0 GiB)", 7.9, "600", BLUE))
    s.append(_line(ax0 + 16, ay0 + ah - 21, ax0 + 34, ay0 + ah - 21, PURPLE, 1.6, dash="4,3"))
    s.append(_text(ax0 + 40, ay0 + ah - 18, "vLLM OS RSS (W1 peak 27.6G; munmap drop)", 7.9, "600", PURPLE))

    # Annotation box for 4.2s Wave 2 swing
    s.append(_rect(tx(176) + 8, ay0 + 42, 134, 30, "#FFFBEB", AMBER, 0.9, 4))
    s.append(_text(tx(176) + 75, ay0 + 54, "4.2s Swing (7 steps):", 7.9, "700", "#92400E", "middle"))
    s.append(_text(tx(176) + 75, ay0 + 66, "SB 3->17G (peak 5.2G)", 7.9, "700", BLUE, "middle"))

    # --- Panel B: Honest E3 Outcome Summary Bars (no buggy engine-only TTFT!) ---
    bx0, by0, bwp, bhp = 618, 52, 278, 232
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 41, "(b) E3 Honest Outcomes (3 Waves)", 10.3, "700", TEXT, "middle"))

    conds = [
        ("Static", e3_rows[0], SLATE),
        ("Elast-Bas", e3_rows[1], BLUE),
        ("CoPack", e3_rows[2], TEAL),
    ]
    groups_b = [
        ("NVMe dm-2 Read (GiB)", lambda r: float(r["nvme_read_gb"]), 85.0, lambda v, ci: f"{v:.2f} (log {spill_r:.1f}G)*" if ci == 2 else f"{v:.1f}G"),
        ("NVMe dm-2 Write (GiB)", lambda r: float(r["nvme_write_gb"]), 48.0, lambda v, ci: f"{v:.1f} (log {spill_w:.1f}G)*" if ci == 2 else f"{v:.1f}G"),
        ("Wave-2 Freezes (count)", lambda r: float(r["freezes"]), 52.0, lambda v, ci: f"{int(v)}"),
        ("Total Makespan (s)", lambda r: float(r["total_s"]), 430.0, lambda v, ci: f"{v:.1f}s"),
    ]
    gh = (bhp - 20) / len(groups_b)
    for gi, (glbl, fn, vmax, fmt) in enumerate(groups_b):
        gy0 = by0 + 8 + gi * gh
        s.append(_text(bx0 + 10, gy0 + 8, glbl, 8.4, "700", TEXT))
        bar_max = bwp - 148
        for ci, (clbl, crow, ccol) in enumerate(conds):
            val = fn(crow)
            bw_c = max(3.0, (val / vmax) * bar_max)
            ry = gy0 + 13 + ci * 11
            s.append(_rect(bx0 + 58, ry, bw_c, 8.5, ccol, "none", 0, 1.5))
            s.append(_text(bx0 + 54, ry + 7.5, clbl, 7.2, "700" if ci == 2 else "400", ccol, "end"))
            s.append(_text(bx0 + 62 + bw_c, ry + 7.5, fmt(val, ci), 7.5, "700" if ci == 2 else "500", ccol))

    s.append(_text(bx0 + bwp / 2, by0 + bhp + 13, "-90.8% Logical Read | -8.4% Makespan vs Static", 8.0, "700", TEAL, "middle"))
    s.append(_text(bx0 + bwp / 2, by0 + bhp + 25, "104 reaped + 8 shrink = 112 slabs (28 GiB) freed", 7.6, "500", MUTED, "middle"))

    s.append(_text(w / 2, h - 8, "*CoPack buffered spill hit Linux page cache (0.53G dm-2 vs 6.92G logical). Static 50/50 had fewer Wave-2 freezes (18 vs 27); W1/W3 TTFT omitted due to harness bug (§5.3).", 7.8, "400", MUTED, "middle"))
    return _write_svg("fig4_e3_bidirectional_trace.svg", s)


# =============================================================================
# Figure 5: E4 Generality — 32B FP8 Larger Model (E4a) + Multimodal VLM (E4b)
# =============================================================================
def gen_fig5_e4_32b_and_vlm() -> Path:
    e4a = _read_csv("e4a_32b_matched32g.csv")
    e4b = _read_csv("e4b_vlm_noncoding.csv")
    e4b_ver = _read_csv("e4b_vlm_noncoding_reap_verify.csv")
    e4a_stats = _read_json("stats/elastic_stats_e4a_32b_m2m3_full.json")
    e4b_stats = _read_json("stats/elastic_stats_e4b_vlm_copackd_reap_verify.json")

    spill_r_4a = e4a_stats["spill_stats"]["spill_read_bytes"] / (1024.0 ** 3)  # 43.81 GiB
    t2_tib_4a = float(e4a[2]["tier2_dram_read_gb"]) / 1024.0  # 2.80 TiB

    w, h = 920, 355
    s = _svg_open(w, h, "E4 Generality: 32B FP8 Model and Multimodal VLM Fleet")
    s.append(_text(w / 2, 20, "E4: Generality Beyond 7B Coding — 32B FP8 (64-Layer, 32 MiB KV) & Multimodal VLM via copackd", 12.1, "700", NAVY, "middle"))

    # --- Panel A: E4a 32B FP8 (N=64, 32 GiB matched) ---
    ax0, ay0, aw, ah = 42, 54, 422, 218
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) E4a: Qwen2.5-32B-FP8 (N=64, Matched 32.0 GiB Pool)", 10.1, "700", TEXT, "middle"))

    conds_a = [
        ("Stock vLLM", e4a[0], SLATE),
        ("Static 50/50*", e4a[1], CRIMSON),
        ("CoPack (Full)", e4a[2], TEAL),
    ]
    metrics_a = [
        ("NVMe dm-2 Read (GiB)", lambda r: float(r["nvme_read_gb"]), 1050.0, lambda v, ci: f"{v:.1f}G (log {spill_r_4a:.1f}G)*" if ci == 2 else (f"{v:.1f}G (13 err)" if ci == 1 else f"{v:.1f}G")),
        ("User TTFT p95 (s)", lambda r: float(r["ttft_p95_ms"]) / 1000.0, 290.0, lambda v, ci: f"{v:.1f} s"),
        ("Engine TTFT p50 (s)", lambda r: float(r["engine_ttft_p50_ms"]) / 1000.0, 155.0, lambda v, ci: f"{v:.1f} s"),
        ("HIGH QoS p50 (s)", lambda r: float(r["high_qos_ttft_p50_ms"]) / 1000.0, 155.0, lambda v, ci: f"{v:.1f} s"),
    ]
    row_h = (ah - 14) / len(metrics_a)
    for mi, (mlbl, fn, vmax, fmt) in enumerate(metrics_a):
        ry0 = ay0 + 8 + mi * row_h
        s.append(_text(ax0 + 10, ry0 + 9, mlbl, 8.5, "700", TEXT))
        bar_max = aw - 196
        for ci, (clbl, crow, ccol) in enumerate(conds_a):
            val = fn(crow)
            bw_c = max(4.0, (val / vmax) * bar_max)
            ry = ry0 + 14 + ci * 11
            s.append(_text(ax0 + 80, ry + 7.5, clbl, 7.5, "700" if ci == 2 else "400", ccol, "end"))
            s.append(_rect(ax0 + 86, ry, bw_c, 8.5, ccol, "none", 0, 1.5))
            s.append(_text(ax0 + 91 + bw_c, ry + 7.5, fmt(val, ci), 7.6, "700" if ci >= 1 else "500", ccol))

    s.append(_text(ax0 + aw / 2, ay0 + ah + 14, "-83.3% Logical / -97.7%* dm-2 Read | 19.0x HIGH p50", 8.2, "700", TEAL, "middle"))
    s.append(_text(ax0 + aw / 2, ay0 + ah + 26, f"{t2_tib_4a:.2f} TiB T2 DRAM (512 MiB slabs); +11.3% makespan; +6.3% Usr p95", 7.6, "500", MUTED, "middle"))

    # --- Panel B: E4b Multimodal VLM via copackd (including honest GUI & API regressions!) ---
    bx0, by0, bwp, bhp = 498, 54, 400, 218
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 42, "(b) E4b: Qwen2.5-VL-7B via copackd (All Agent Classes)", 10.1, "700", TEXT, "middle"))

    d_row = e4b[0]       # direct_vllm
    c_row = e4b_ver[0]   # copackd_full post-reaper-fix verify
    vlm_groups = [
        ("HIGH\np50", float(d_row["high_p50_ms"]) / 1000.0, float(c_row["high_p50_ms"]) / 1000.0),
        ("HIGH\np95", float(d_row["high_p95_ms"]) / 1000.0, float(c_row["high_p95_ms"]) / 1000.0),
        ("RAG\np50", float(d_row["rag_p50_ms"]) / 1000.0, float(c_row["rag_p50_ms"]) / 1000.0),
        ("GUI\np50", float(d_row["gui_p50_ms"]) / 1000.0, float(c_row["gui_p50_ms"]) / 1000.0),
        ("API\np50", float(d_row["api_p50_ms"]) / 1000.0, float(c_row["api_p50_ms"]) / 1000.0),
        ("BATCH\np95", float(d_row["batch_p95_ms"]) / 1000.0, float(c_row["batch_p95_ms"]) / 1000.0),
    ]
    max_v = 56.0
    for tick in (0, 10, 20, 30, 40, 50):
        yy = by0 + bhp - (tick / max_v) * bhp
        s.append(_line(bx0, yy, bx0 + bwp, yy, GRID, 0.8))
        s.append(_text(bx0 - 6, yy + 3.5, f"{tick}s", 8.6, "400", MUTED, "end"))

    gwb = bwp / len(vlm_groups)
    bwv = 20.0
    for i, (glbl, vd, vc) in enumerate(vlm_groups):
        cx = bx0 + (i + 0.5) * gwb
        hd = (vd / max_v) * bhp
        hc = (vc / max_v) * bhp
        reg = vc > vd * 1.15
        col_c = AMBER if reg else TEAL
        s.append(_rect(cx - bwv - 1.5, by0 + bhp - hd, bwv, hd, SLATE, "none", 0, 2))
        s.append(_rect(cx + 1.5, by0 + bhp - hc, bwv, hc, col_c, "none", 0, 2))
        s.append(_text(cx - bwv / 2 - 1.5, by0 + bhp - hd - 4, f"{vd:.1f}", 7.8, "600", SLATE, "middle"))
        s.append(_text(cx + bwv / 2 + 1.5, by0 + bhp - hc - 4, f"{vc:.1f}", 7.8, "700", col_c, "middle"))
        l1, l2 = glbl.split("\n")
        s.append(_text(cx, by0 + bhp + 13, l1, 8.3, "700", TEXT, "middle"))
        s.append(_text(cx, by0 + bhp + 24, l2, 7.8, "500", MUTED, "middle"))

    # Legend & Callout inside Panel B
    s.append(_rect(bx0 + 8, by0 + 7, 174, 44, "#FFFFFF", GRID, 0.9, 4))
    s.append(_rect(bx0 + 16, by0 + 13, 10, 8, SLATE, "none", 0, 1))
    s.append(_text(bx0 + 30, by0 + 20, "Direct vLLM (Stock FCFS)", 7.7, "600", SLATE))
    s.append(_rect(bx0 + 16, by0 + 25, 10, 8, TEAL, "none", 0, 1))
    s.append(_text(bx0 + 30, by0 + 32, "CoPack Proxy (improved/flat)", 7.7, "700", TEAL))
    s.append(_rect(bx0 + 16, by0 + 37, 10, 8, AMBER, "none", 0, 1))
    s.append(_text(bx0 + 30, by0 + 44, "CoPack Proxy (regressed)", 7.7, "700", "#B45309"))

    s.append(_rect(bx0 + 188, by0 + 7, 204, 44, "#CCFBF1", TEAL, 1.0, 4))
    s.append(_text(bx0 + 290, by0 + 19, "HIGH: 31.0x / 25.4x faster p50/p95", 8.0, "700", "#0F766E", "middle"))
    s.append(_text(bx0 + 290, by0 + 31, "Trade-off: GUI 5.7x & API 45.7x slower", 7.6, "600", "#B45309", "middle"))
    s.append(_text(bx0 + 290, by0 + 43, f"88/88 TTL closed; {e4b_stats['closed_reaped']} chunks / {e4b_stats['reaped_slabs_released']} slabs", 7.6, "600", "#0F766E", "middle"))

    s.append(_text(w / 2, h - 8, "*E4a: 85.9% of CoPack spill reads hit Linux page cache; Static 50/50 ran unpaced & gate wait sat outside 600s HTTP timeout (§5.4). E4b net makespan +8.6%.", 7.9, "400", MUTED, "middle"))
    return _write_svg("fig5_e4_32b_and_vlm.svg", s)


# =============================================================================
# Figure 6: E5 Open-Loop Poisson Steady State (E5a) + N=512 Showdown (E5b)
# =============================================================================
def gen_fig6_e5_poisson_and_n512() -> Path:
    e5a = _read_csv("e5a_poisson_matched32g.csv")
    e5b = _read_csv("e5b_n512_matched48g.csv")
    trace_5a = _downsample(_read_csv("traces/e5a_poisson_m2m3_full_trace.csv"), 180)
    stats_5a = _read_json("stats/elastic_stats_e5a_poisson_m2m3_full.json")
    stats_5b = _read_json("stats/elastic_stats_e5b_n512_m2m3_full.json")

    spill_r_5b = stats_5b["spill_stats"]["spill_read_bytes"] / (1024.0 ** 3)  # 94.83 GiB
    peak_kv_5a = float(e5a[1]["elastic_kv_used_peak_mb"]) / 1024.0  # 13.30 GiB

    w, h = 920, 362
    s = _svg_open(w, h, "E5 Open-Loop Poisson Steady State and High-Density N=512 Showdown")
    s.append(_text(w / 2, 20, "E5: Open-Loop Poisson Steady State (N=256) & High-Density N=512 Matched 48.0 GiB Showdown", 12.2, "700", NAVY, "middle"))

    # --- Panel A: E5a Open-Loop Poisson (Top: Bars incl. BATCH p95, Bottom: Zero-Drift Trace) ---
    ax0, ay0, aw, ah = 46, 52, 404, 124
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 41, "(a) E5a: Open-Loop Poisson (N=256 @ 0.5/s, Zero Spills)", 10.0, "700", TEXT, "middle"))

    p_metrics = [
        ("NVMe Write (GiB)", float(e5a[0]["nvme_write_gb"]), float(e5a[1]["nvme_write_gb"]), 58.0, lambda v: f"{v:.1f}G", False),
        ("HIGH TTFT p95 (s)", float(e5a[0]["high_qos_ttft_p95_ms"]) / 1000.0, float(e5a[1]["high_qos_ttft_p95_ms"]) / 1000.0, 10.0, lambda v: f"{v:.2f}s", False),
        ("NORMAL p95 (s)", float(e5a[0]["normal_ttft_p95_ms"]) / 1000.0, float(e5a[1]["normal_ttft_p95_ms"]) / 1000.0, 10.0, lambda v: f"{v:.2f}s", False),
        ("BATCH p95 (s)", float(e5a[0]["batch_ttft_p95_ms"]) / 1000.0, float(e5a[1]["batch_ttft_p95_ms"]) / 1000.0, 44.0, lambda v: f"{v:.1f}s", True),
    ]
    for mi, (mlbl, vs, vm, vmax, fmt, is_reg) in enumerate(p_metrics):
        ry = ay0 + 10 + mi * 28.5
        s.append(_text(ax0 + 8, ry + 7.5, mlbl, 8.0, "700", TEXT))
        bmax = aw - 178
        ws = max(4.0, (vs / vmax) * bmax)
        wm = max(4.0, (vm / vmax) * bmax)
        col_m = AMBER if is_reg else TEAL
        s.append(_rect(ax0 + 98, ry - 1, ws, 8.5, SLATE, "none", 0, 1.5))
        s.append(_text(ax0 + 102 + ws, ry + 6.5, f"Stock: {fmt(vs)}", 7.5, "500", SLATE))
        s.append(_rect(ax0 + 98, ry + 9, wm, 8.5, col_m, "none", 0, 1.5))
        s.append(_text(ax0 + 102 + wm, ry + 16.5, f"CoPack: {fmt(vm)}", 7.6, "700", col_m))

    # Sub-panel A2: Steady-State Zero-Drift KV Trace
    tx0, ty0, tw, th = 46, 188, 404, 104
    s.append(_rect(tx0, ty0, tw, th, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(tx0 + 8, ty0 + 13, f"Steady-State Tier-2 KV (Peak {peak_kv_5a:.2f} GiB, Zero Drift)", 8.3, "700", NAVY))
    s.append(_text(tx0 + tw - 8, ty0 + 13, f"0 evict | 0 spill | {stats_5a['reaped_slabs_released']} slabs", 7.8, "700", TEAL, "end"))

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
    s.append(_text(tx0 + tw / 2, ty0 + th + 15, "-94.5% True NVMe Write (0 page-cache confounder) | Usr p95 +14.7%", 8.0, "700", TEAL, "middle"))

    # --- Panel B: E5b N=512 Showdown (48.0 GiB matched pool) ---
    bx0, by0, bwp, bhp = 476, 52, 422, 240
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 41, "(b) E5b: N=512 Showdown (2,352 Turns, Matched 48.0 GiB Pool)", 10.0, "700", TEXT, "middle"))

    conds_b = [
        ("Stock vLLM", e5b[0], SLATE, "15 err"),
        ("Static 50/50*", e5b[1], CRIMSON, "109 err"),
        ("CoPack (Full)*", e5b[2], TEAL, "0 err"),
    ]
    metrics_b = [
        ("Verified Agents (/512)*", lambda r: float(r["verified_agents"]), 560.0, lambda v, ci: f"{int(v)}/512 ({conds_b[ci][3]})"),
        ("NVMe dm-2 Read (GiB)", lambda r: float(r["nvme_read_gb"]), 700.0, lambda v, ci: f"{v:.1f}G (spill {spill_r_5b:.1f}G)" if ci == 2 else f"{v:.1f}G"),
        ("User TTFT p95 (s)", lambda r: float(r["ttft_p95_ms"]) / 1000.0, 400.0, lambda v, ci: f"{v:.1f} s"),
        ("Engine TTFT p50 (s)", lambda r: float(r["engine_ttft_p50_ms"]) / 1000.0, 108.0, lambda v, ci: f"{v:.1f} s"),
        ("HIGH QoS p50 (s)", lambda r: float(r["high_qos_ttft_p50_ms"]) / 1000.0, 108.0, lambda v, ci: f"{v:.1f} s"),
    ]
    rh = (bhp - 12) / len(metrics_b)
    for mi, (mlbl, fn, vmax, fmt) in enumerate(metrics_b):
        ry0 = by0 + 7 + mi * rh
        s.append(_text(bx0 + 10, ry0 + 9, mlbl, 8.2, "700", TEXT))
        bmax = bwp - 196
        for ci, (clbl, crow, ccol, _tag) in enumerate(conds_b):
            val = fn(crow)
            bw_c = max(4.0, (val / vmax) * bmax)
            ry = ry0 + 13 + ci * 10.2
            s.append(_text(bx0 + 82, ry + 7.2, clbl, 7.4, "700" if ci == 2 else "400", ccol, "end"))
            s.append(_rect(bx0 + 88, ry, bw_c, 8.0, ccol, "none", 0, 1.5))
            s.append(_text(bx0 + 92 + bw_c, ry + 7.2, fmt(val, ci), 7.5, "700" if ci == 2 else "500", ccol))

    s.append(_text(bx0 + bwp / 2, by0 + bhp + 15, "-84.7% Logical / -82.7% dm-2 Read | 53.5x HIGH p50 | +18.5% dm-2 Write", 7.8, "700", TEAL, "middle"))
    s.append(_text(w / 2, h - 8, "*E5b: CoPack frees 189 reaped + 14 shrink = 203 slabs (50.75 GiB); Static ran unpaced & gate wait sat outside 600s HTTP timeout (see §5.5 & §7).", 7.9, "400", MUTED, "middle"))
    return _write_svg("fig6_e5_poisson_and_n512.svg", s)


# =============================================================================
# Figure 7: E6 Zero-Confounder 6-Way 60 s Real-SLO Density Sweep (fadvise=True)
# =============================================================================
def gen_fig7_e6_60s_density_sweep() -> Path:
    closed_rows = _read_csv("density_sweep_60s/density_sweep_closed_32g.csv")
    poisson_rows = _read_csv("density_sweep_60s/density_sweep_poisson_32g.csv")

    c64 = {r["config_label"]: r for r in closed_rows if int(r["n_agents"]) == 64}
    p10 = {r["config_label"]: r for r in poisson_rows if abs(float(r["arrival_rate_per_s"]) - 1.0) < 1e-6}

    order = [
        ("stock_vllm", ("Stock", "vLLM"), SLATE),
        ("stock_vllm_paced", ("Stock", "+Pace"), LIGHT_SLATE),
        ("static_50_50_paced", ("Static", "50/50"), PURPLE),
        ("copack_v2_elastic", ("CoPack", "Static"), BLUE),
        ("copack_v2_elastic_unpaced", ("CoPack", "Unpaced"), TEAL),
        ("copack_v2_elastic_autopace", ("CoPack", "AutoPace"), AMBER),
    ]

    w, h = 920, 366
    s = _svg_open(w, h, "E6 Zero-Confounder 6-Way 60s Real-SLO Density Sweep with POSIX_FADV_DONTNEED")
    s.append(
        _text(
            w / 2,
            20,
            "E6: Zero-Confounder 6-Way 60 s Real-SLO Sweep (32.0 GiB Pool, Unified 60 s Deadline, fadvise_dontneed=True)",
            11.8,
            "700",
            NAVY,
            "middle",
        )
    )

    # --- Panel A: Closed-Wave N=64 (Zero-Error Knee) ---
    ax0, ay0, aw, ah = 50, 54, 404, 214
    s.append(_rect(ax0, ay0, aw, ah, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(ax0 + aw / 2, 42, "(a) Closed-Wave N=64: HIGH p95, User p95 & Real dm-2 Writes", 9.8, "700", TEXT, "middle"))

    max_y_a = 40.0
    for tick in (0, 10, 20, 30, 40):
        yy = ay0 + ah - (tick / max_y_a) * ah
        s.append(_line(ax0, yy, ax0 + aw, yy, GRID, 0.8))
        s.append(_text(ax0 - 6, yy + 3.5, f"{tick}s", 8.4, "400", MUTED, "end"))
    # 5s HIGH SLO threshold line
    y_hi5 = ay0 + ah - (5.0 / max_y_a) * ah
    s.append(_line(ax0, y_hi5, ax0 + aw, y_hi5, CRIMSON, 1.0, dash="4,3"))
    s.append(_rect(ax0 + aw - 70, y_hi5 - 12.5, 66, 11.5, "#FFFFFF", "none", 0, 2, opacity=0.92))
    s.append(_text(ax0 + aw - 37, y_hi5 - 4.0, "HIGH 5s SLO", 7.3, "700", CRIMSON, "middle"))

    gwa = aw / len(order)
    bw = 18.0
    for i, (key, (lbl1, lbl2), col) in enumerate(order):
        r = c64[key]
        hi_s = float(r["high_user_p95_ms"]) / 1000.0
        us_s = float(r["user_ttft_p95_ms"]) / 1000.0
        nw_g = float(r["nvme_write_gb"])
        ver = int(r["verified_agents"])
        cx = ax0 + (i + 0.5) * gwa
        h_hi = max(3.0, (hi_s / max_y_a) * ah)
        h_us = max(3.0, (us_s / max_y_a) * ah)

        # Left bar = HIGH p95 (solid), Right bar = User p95 (translucent)
        s.append(_rect(cx - bw - 1.2, ay0 + ah - h_hi, bw, h_hi, col, "none", 0, 2))
        s.append(_rect(cx + 1.2, ay0 + ah - h_us, bw, h_us, col, col, 0.9, 2, opacity=0.35))
        s.append(_text(cx - bw / 2 - 1.2, ay0 + ah - h_hi - 3.5, f"{hi_s:.1f}", 7.4, "700", col, "middle"))
        s.append(_text(cx + bw / 2 + 1.2, ay0 + ah - h_us - 3.5, f"{us_s:.1f}", 7.2, "600", MUTED, "middle"))

        s.append(_text(cx, ay0 + ah + 12, lbl1, 7.7, "700" if key == "copack_v2_elastic_unpaced" else "600", TEXT, "middle"))
        s.append(_text(cx, ay0 + ah + 22, lbl2, 7.4, "600" if key == "copack_v2_elastic_unpaced" else "500", MUTED, "middle"))
        w_col = TEAL if nw_g < 2.0 else SLATE
        s.append(_text(cx, ay0 + ah + 33, f"{nw_g:.2f}G W", 7.3, "700", w_col, "middle"))
        if ver < 64:
            s.append(_text(cx, ay0 + ah + 43, f"{ver}/64 (1 TO)", 7.0, "700", CRIMSON, "middle"))
        else:
            s.append(_text(cx, ay0 + ah + 43, "64/64 OK", 7.0, "600", TEAL if key.startswith("copack") else MUTED, "middle"))

    # Legend inside Panel A
    s.append(_rect(ax0 + 8, ay0 + 6, 178, 22, "#FFFFFF", GRID, 0.9, 3))
    s.append(_rect(ax0 + 14, ay0 + 12, 10, 9, TEAL, "none", 0, 1))
    s.append(_text(ax0 + 28, ay0 + 20, "HIGH p95", 7.6, "700", TEXT))
    s.append(_rect(ax0 + 84, ay0 + 12, 10, 9, TEAL, TEAL, 0.8, 1, opacity=0.35))
    s.append(_text(ax0 + 98, ay0 + 20, "User p95 (incl. gate)", 7.6, "600", MUTED))

    # --- Panel B: Open-Loop Poisson lambda=1.0/s (Overload Regime) ---
    bx0, by0, bwp, bhp = 496, 54, 404, 214
    s.append(_rect(bx0, by0, bwp, bhp, PANEL_BG, GRID, 1.0, 4))
    s.append(_text(bx0 + bwp / 2, 42, "(b) Open-Loop Poisson λ=1.0/s (N=192): SLOs, Verified & dm-2 Writes", 9.6, "700", TEXT, "middle"))

    max_y_b = 55.0
    for tick in (0, 15, 30, 45):
        yy = by0 + bhp - (tick / max_y_b) * bhp
        s.append(_line(bx0, yy, bx0 + bwp, yy, GRID, 0.8))
        s.append(_text(bx0 - 6, yy + 3.5, f"{tick}s", 8.4, "400", MUTED, "end"))
    # 15s User SLO line & 5s HIGH SLO line
    y_u15 = by0 + bhp - (15.0 / max_y_b) * bhp
    y_bhi5 = by0 + bhp - (5.0 / max_y_b) * bhp
    s.append(_line(bx0, y_u15, bx0 + bwp, y_u15, BLUE, 1.0, dash="4,3"))
    s.append(_line(bx0, y_bhi5, bx0 + bwp, y_bhi5, CRIMSON, 0.9, dash="2,2"))

    gwb = bwp / len(order)
    for i, (key, (lbl1, lbl2), col) in enumerate(order):
        r = p10[key]
        hi_s = float(r["high_user_p95_ms"]) / 1000.0
        us_s = float(r["user_ttft_p95_ms"]) / 1000.0
        nw_g = float(r["nvme_write_gb"])
        ver = int(r["verified_agents"])
        cx = bx0 + (i + 0.5) * gwb
        h_hi = max(3.0, (hi_s / max_y_b) * bhp)
        h_us = max(3.0, (us_s / max_y_b) * bhp)

        s.append(_rect(cx - bw - 1.2, by0 + bhp - h_hi, bw, h_hi, col, "none", 0, 2))
        s.append(_rect(cx + 1.2, by0 + bhp - h_us, bw, h_us, col, col, 0.9, 2, opacity=0.35))
        # Avoid colliding bar value with the 5s red line (lift 3.3 slightly into white pill)
        hi_lbl_y = by0 + bhp - h_hi - 4.0
        if 2.0 <= hi_s <= 4.2:
            s.append(_rect(cx - bw - 1.0, hi_lbl_y - 7.5, bw, 9.0, "#FFFFFF", "none", 0, 1.5, opacity=0.92))
        s.append(_text(cx - bw / 2 - 1.2, hi_lbl_y, f"{hi_s:.1f}", 7.3, "700", col, "middle"))
        s.append(_text(cx + bw / 2 + 1.2, by0 + bhp - h_us - 3.5, f"{us_s:.1f}", 7.2, "600", MUTED, "middle"))

        s.append(_text(cx, by0 + bhp + 12, lbl1, 7.7, "700" if key == "copack_v2_elastic_unpaced" else "600", TEXT, "middle"))
        s.append(_text(cx, by0 + bhp + 22, lbl2, 7.4, "600" if key == "copack_v2_elastic_unpaced" else "500", MUTED, "middle"))
        w_col = TEAL if nw_g < 8.0 else SLATE
        s.append(_text(cx, by0 + bhp + 33, f"{nw_g:.1f}G W", 7.3, "700", w_col, "middle"))
        v_col = TEAL if ver == 165 else (CRIMSON if ver < 140 else MUTED)
        s.append(_text(cx, by0 + bhp + 43, f"{ver}/192", 7.2, "700" if ver in (165, 128) else "600", v_col, "middle"))

    # Place SLO line badges cleanly in open whitespace above CoPack Unpaced (column 4)
    u_cx = bx0 + 4.5 * gwb
    s.append(_rect(u_cx - 32, y_u15 - 12.5, 64, 11.2, "#FFFFFF", "none", 0, 2, opacity=0.92))
    s.append(_text(u_cx, y_u15 - 4.2, "User 15s SLO", 7.2, "700", BLUE, "middle"))
    s.append(_rect(bx0 + 3.0 * gwb - 28, y_bhi5 - 12.5, 56, 11.0, "#FFFFFF", "none", 0, 2, opacity=0.92))
    s.append(_text(bx0 + 3.0 * gwb, y_bhi5 - 4.2, "HIGH 5s SLO", 7.0, "700", CRIMSON, "middle"))

    # Callout inside Panel B
    s.append(_rect(bx0 + 8, by0 + 6, 250, 34, "#CCFBF1", TEAL, 1.0, 4))
    s.append(_text(bx0 + 133, by0 + 18, "Unpaced CoPack: ONLY arm <=15s User (9.6s) & <=5s HIGH (2.6s)", 7.4, "700", "#0F766E", "middle"))
    s.append(_text(bx0 + 133, by0 + 30, "165/192 best | AutoPace: best HIGH (2.3s), -85.8% W, 128/192", 7.2, "600", "#0F766E", "middle"))

    s.append(
        _text(
            w / 2,
            h - 8,
            "All 6 arms share 32.0 GiB host RAM, seed=42, unified 60 s deadline, and fadvise_dontneed=True (unmasked physical dm-2 SSD writes: -85.1% to -94.7%).",
            7.9,
            "400",
            MUTED,
            "middle",
        )
    )
    return _write_svg("fig7_e6_60s_density_sweep.svg", s)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = [
        gen_fig1_architecture(),
        gen_fig2_e1_matched_and_inversion(),
        gen_fig3_e2_ablation_ladder(),
        gen_fig4_e3_bidirectional_trace(),
        gen_fig5_e4_32b_and_vlm(),
        gen_fig6_e5_poisson_and_n512(),
        gen_fig7_e6_60s_density_sweep(),
    ]
    for f in figs:
        print(f"Generated {f.relative_to(ROOT)} ({f.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
