"""Figures in IEEE style, drawn as vector PDF with embedded fonts.

Each figure has a double-column form (7.16 in wide, panels side by side) and,
for figures with data, a single-column form (3.5 in wide, panels stacked).
Text is 7 to 8 pt. Series differ in grey as well as in colour: fills are
spaced in luminance, a second bar series is hatched, and lines differ in dash
and marker. Every value and every label number comes from the loaded rows.

The five figures redraw the five figures of the paper at df43d56 from the old
results. ``fig_contrasts`` draws the NEW paired gains with their intervals.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import naming
from .loaders import OldResults
from .pdf import Canvas, luminance

SINGLE_IN = 3.5
DOUBLE_IN = 7.16
PANEL_H_IN = 2.25
TITLE_PT = 8.0
LABEL_PT = 7.5
TICK_PT = 7.0
NOTE_PT = 6.5

INK = "#111111"
MUTED = "#555555"
GRID = "#D9D9D9"
# Fill colours, ordered by luminance so neighbours stay apart in grey.
DARK = "#1F3A5F"  # luminance about 0.04
MID = "#3E7CB1"  # about 0.19
WARM = "#E08A2C"  # about 0.35
LIGHT = "#BFBFBF"  # about 0.52
PALE = "#F2D7A6"  # about 0.71
SERIES = (DARK, WARM, LIGHT)
LINE_STYLES = (((), "circle"), ((3.0, 1.5), "square"), ((1.0, 1.2), "triangle"), ((4.0, 1.5, 1.0, 1.5), "diamond"))


def fmt(x: float, decimals: int) -> str:
    """A number label. It rounds as the macros do, so a figure and a macro never print two values."""
    return naming.fmt_value(x, decimals)


@dataclass
class Axes:
    """A plot area in points, with data limits. y grows up in data, down on the canvas."""

    c: Canvas
    x: float
    y: float
    w: float
    h: float
    xlim: tuple[float, float]
    ylim: tuple[float, float]

    def px(self, v: float) -> float:
        lo, hi = self.xlim
        return self.x + (v - lo) / (hi - lo) * self.w

    def py(self, v: float) -> float:
        lo, hi = self.ylim
        v = min(max(v, lo), hi)
        return self.y + self.h - (v - lo) / (hi - lo) * self.h

    def frame(self) -> None:
        self.c.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, INK, 0.6)
        self.c.line(self.x, self.y, self.x, self.y + self.h, INK, 0.6)

    def yticks(self, ticks: list[float], label: Callable[[float], str], *, right: bool = False,
               grid: bool = True) -> None:
        for t in ticks:
            yy = self.py(t)
            if grid and not right:
                self.c.line(self.x, yy, self.x + self.w, yy, GRID, 0.4)
            if right:
                self.c.line(self.x + self.w, yy, self.x + self.w + 2, yy, INK, 0.5)
                self.c.text(self.x + self.w + 3.5, yy + 2.4, label(t), TICK_PT, colour=INK)
            else:
                self.c.line(self.x - 2, yy, self.x, yy, INK, 0.5)
                self.c.text(self.x - 3.5, yy + 2.4, label(t), TICK_PT, anchor="end", colour=INK)
        if right:
            self.c.line(self.x + self.w, self.y, self.x + self.w, self.y + self.h, INK, 0.6)

    def xticks(self, ticks: list[float], label: Callable[[float], str]) -> None:
        for t in ticks:
            xx = self.px(t)
            self.c.line(xx, self.y + self.h, xx, self.y + self.h + 2, INK, 0.5)
            self.c.text(xx, self.y + self.h + 9, label(t), TICK_PT, anchor="middle", colour=INK)

    def ylabel(self, text: str, *, right: bool = False, offset: float = 24.0) -> None:
        xx = self.x + self.w + offset if right else self.x - offset
        self.c.text(xx, self.y + self.h / 2, text, LABEL_PT, anchor="middle", rotate=-90 if right else 90, colour=INK)

    def xlabel(self, text: str) -> None:
        self.c.text(self.x + self.w / 2, self.y + self.h + 19, text, LABEL_PT, anchor="middle", colour=INK)

    def title(self, text: str) -> None:
        self.c.text(self.x + self.w / 2, self.y - 6, text, TITLE_PT, anchor="middle", bold=True, colour=INK)

    def bar(self, cx: float, width: float, value: float, fill: str, *, hatch: bool = False) -> None:
        top, base = self.py(value), self.py(max(self.ylim[0], 0.0))
        self.c.rect(cx - width / 2, top, width, base - top, fill=fill, stroke=INK, width=0.4)
        if hatch:
            self.c.hatch(cx - width / 2, top, width, base - top, "#FFFFFF" if luminance(fill) < 0.3 else INK)

    def series(self, pts: list[tuple[float, float]], style: int, colour: str = INK) -> None:
        dash, shape = LINE_STYLES[style % len(LINE_STYLES)]
        coords = [(self.px(a), self.py(b)) for a, b in pts]
        self.c.polyline(coords, colour, 1.0, dash)
        for x, y in coords:
            self.c.marker(x, y, shape, colour)


def legend(c: Canvas, x: float, y: float, items: list[tuple[str, str, object]]) -> None:
    """Items are (kind, label, style): kind ``bar`` with (fill, hatch), or ``line`` with (style index, colour)."""
    for i, (kind, label, style) in enumerate(items):
        yy = y + i * 9.5
        if kind == "bar":
            fill, hatched = style  # type: ignore[misc]
            c.rect(x, yy - 5.5, 7, 6, fill=fill, stroke=INK, width=0.4)
            if hatched:
                c.hatch(x, yy - 5.5, 7, 6, "#FFFFFF" if luminance(fill) < 0.3 else INK, step=2.0)
        else:
            idx, colour = style  # type: ignore[misc]
            dash, shape = LINE_STYLES[idx % len(LINE_STYLES)]
            c.polyline([(x - 2, yy - 2.5), (x + 9, yy - 2.5)], colour, 1.0, dash)
            c.marker(x + 3.5, yy - 2.5, shape, colour, 2.0)
        c.text(x + 11, yy, label, NOTE_PT + 0.5, colour=INK)


def legend_row(c: Canvas, cx: float, y: float, items: list[tuple[str, str, object]]) -> None:
    """The same items as ``legend``, in one row centred on cx (for below a plot)."""
    widths = [14 + c.text_width(label, NOTE_PT + 0.5) + 10 for _, label, _ in items]
    x = cx - sum(widths) / 2
    for item, wd in zip(items, widths):
        legend(c, x + 2, y, [item])
        x += wd


# A panel draws itself into the box (x, y, w, h) of a canvas.
Panel = Callable[[Canvas, float, float, float, float], None]


def layout(panels: list[Panel], *, single: bool, height_in: float = PANEL_H_IN) -> Canvas:
    """Double column: panels side by side. Single column: panels stacked."""
    if single:
        c = Canvas(SINGLE_IN, height_in * len(panels))
        for i, p in enumerate(panels):
            p(c, 0.0, i * height_in * 72.0, c.w, height_in * 72.0)
    else:
        c = Canvas(DOUBLE_IN, height_in)
        pw = c.w / len(panels)
        for i, p in enumerate(panels):
            p(c, i * pw, 0.0, pw, c.h)
    return c


def _inner(x: float, y: float, w: float, h: float, *, left: float = 38.0, right: float = 8.0, top: float = 16.0,
           bottom: float = 30.0) -> tuple[float, float, float, float]:
    return x + left, y + top, w - left - right, h - top - bottom


def _categories(ax: Axes, labels: list[str]) -> list[float]:
    """Centres of equal slots along the x axis, with two-line labels below."""
    n = len(labels)
    slot = ax.w / n
    xs = [ax.x + slot * (i + 0.5) for i in range(n)]
    for xx, lab in zip(xs, labels):
        for k, part in enumerate(lab.split("\n")):
            ax.c.text(xx, ax.y + ax.h + 9 + 8 * k, part, TICK_PT, anchor="middle", colour=INK)
    return xs


def _nice_max(v: float, steps=(1, 2, 2.5, 5, 10)) -> tuple[float, float]:
    """An axis maximum above v and a tick step that gives 4 to 6 ticks."""
    import math

    if v <= 0:
        return 1.0, 0.25
    mag = 10 ** math.floor(math.log10(v))
    for s in steps:
        step = s * mag / 5
        top = step * math.ceil(v * 1.08 / step)
        if top / step <= 6:
            return top, step
    return 10 * mag, 2 * mag


def _ticks(top: float, step: float) -> list[float]:
    out, t = [], 0.0
    while t <= top + 1e-9:
        out.append(round(t, 9))
        t += step
    return out


# ------------------------------------------------------------------ Figure 1


def fig1_architecture() -> Canvas:
    """The system at a glance: no data. Boxes left to right, shared parts in the middle."""
    c = Canvas(DOUBLE_IN, 2.6)
    W = c.w

    def box(x: float, y: float, w: float, h: float, title: str, lines: list[str], fill: str = "#FFFFFF") -> None:
        c.rect(x, y, w, h, fill=fill, stroke=INK, width=0.6)
        c.text(x + w / 2, y + 10, title, LABEL_PT, anchor="middle", bold=True)
        for k, ln in enumerate(lines):
            c.text(x + w / 2, y + 19.5 + 8.5 * k, ln, NOTE_PT + 0.5, anchor="middle", colour=MUTED)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        c.line(x1, y1, x2, y2, INK, 0.8)
        dx, dy = x2 - x1, y2 - y1
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        ux, uy = dx / n, dy / n
        c.polygon([(x2, y2), (x2 - 4 * ux + 2 * uy, y2 - 4 * uy - 2 * ux), (x2 - 4 * ux - 2 * uy, y2 - 4 * uy + 2 * ux)],
                  fill=INK)

    box(8, 6, W - 16, 28, "Agent fleet", ["N sessions; each turn: think (LLM call), act (tool), idle"], "#F2F2F2")
    lw, mw = 168.0, 122.0
    lx, mx_, rx = 8.0, (W - mw) / 2, W - 8 - lw
    rows = (48.0, 84.0, 120.0)
    bh = 30.0
    box(lx, rows[0], lw, bh, "Admission and reaper", ["hard RAM cap, no swap; idle VMs exit"])
    box(lx, rows[1], lw, bh, "Sandboxes (VMs or processes)", ["shared golden base + dirty delta"])
    box(lx, rows[2], lw, bh, "Freeze and wake helpers", ["delta merge, userfaultfd restore"])
    box(mx_, 52, mw, 38, "Phase table", ["shared memory, one slot", "per agent: phase, ETA"], "#EAEAEA")
    box(mx_, 106, mw, 38, "NVMe I/O gate", ["sandbox writes yield", "to KV reads"], "#EAEAEA")
    box(rx, rows[0], lw, bh, "Priority helper", ["deadline per request"])
    box(rx, rows[1], lw, bh, "vLLM engine", ["priority queue, GPU KV cache"])
    box(rx, rows[2], lw, bh, "Phase-aware KV eviction", ["CPU tier; spills to NVMe"])
    box(8, 162, W - 16, 18, "Shared local NVMe SSD", [], "#D0D0D0")
    arrow(lx + lw / 2, 34, lx + lw / 2, rows[0])
    arrow(rx + lw / 2, 34, rx + lw / 2, rows[0])
    arrow(lx + lw, 66, mx_, 66)  # sandboxes publish their phase
    arrow(mx_ + mw, 76, rx, 76)  # the KV side reads it
    arrow(rx, 125, mx_ + mw, 125)  # KV reads take the gate
    arrow(mx_, 125, lx + lw, 125)  # sandbox writes yield
    arrow(lx + lw / 2, rows[2] + bh, lx + lw / 2, 162)
    arrow(rx + lw / 2, rows[2] + bh, rx + lw / 2, 162)
    return c


# ------------------------------------------------------------------ Figure 2


def _status_oom(status: str) -> int | None:
    m = re.search(r"OOM.*?N=(\d+)", status)
    return int(m.group(1)) if m else None


def fig2_density(old: OldResults, *, single: bool) -> Canvas:
    dc, dcs = old.ds["dc_sum"].rows, old.ds["dcs_sum"].rows
    bars = [("No swap\nunique", dc["S0_noswap_unique"]), ("No swap\ngolden", dc["S0_noswap_golden"]),
            ("8 GiB\nswap", dc["S1_swap_8g_golden"]), ("32 GiB\nswap", dc["S2_swap_32g_golden"]),
            ("CoPack\nbase", dc["V2_uffd_noswap"]), ("CoPack\nclust.", dcs["V2_smart_uffd_noswap"])]

    def panel_a(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h, bottom=34), (0, 1), (0, 1200))
        ax.yticks([0, 256, 512, 768, 1024], lambda t: fmt(t, 0))
        ax.ylabel("VMs intact")
        ax.title("(a) C VMs packed in a 5 GiB cap")
        xs = _categories(ax, [b[0] for b in bars])
        bw = ax.w / len(bars) * 0.55
        for xx, (_, row) in zip(xs, bars):
            copack = str(row["mode"]).startswith("V2")
            v = float(row["n_ok"])
            ax.bar(xx, bw, v, DARK if copack else LIGHT)
            tag = fmt(v, 0) + (" OOM" if float(row["oom_kills"]) > 0 else "")
            c.text(xx, ax.py(v) - 2.5, tag, NOTE_PT, anchor="middle")
        ax.frame()

    series = [("S2_swap_32g_golden", "32 GiB swap"), ("S1_swap_8g_golden", "8 GiB swap"),
              ("V2_uffd_noswap", "CoPack base")]

    def panel_b(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h), (0, 1100), (0, 3.2))
        ax.yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], lambda t: fmt(t, 1))
        ax.xticks([0, 256, 512, 768, 1024], lambda t: fmt(t, 0))
        ax.ylabel("Kernel memory (GiB)")
        ax.xlabel("VMs packed (N)")
        ax.title("(b) Kernel memory against N")
        items = []
        for i, (mode, label) in enumerate(series):
            # File order: the milestones in run order. The last row is the end state.
            pts = [(float(r["n_ok"]), float(r["kernel_mb"]) / 1024) for _, r in old.series["dc"] if r["mode"] == mode]
            ax.series(pts, i)
            oom = _status_oom(str(dc[mode]["status"]))
            end = f"OOM at N={oom}" if oom else f"{fmt(pts[-1][1], 2)} GiB at N={fmt(pts[-1][0], 0)}"
            c.text(ax.px(pts[-1][0]) - 3, ax.py(pts[-1][1]) - 5, end, NOTE_PT, anchor="end")
            items.append(("line", label, (i, INK)))
        legend(c, ax.x + 6, ax.y + 10, items)
        ax.frame()

    return layout([panel_a, panel_b], single=single)


# ------------------------------------------------------------------ Figure 3


def fig3_vllm(old: OldResults, *, single: bool) -> Canvas:
    t4 = old.ds["t14"].rows
    base = t4["lru_fcfs"]
    pols = [("lru_fcfs", "LRU\nFCFS"), ("arc_pri", "ARC\nPri"), ("high_q_pri", "High-Q\nPri"),
            ("low_q_pri", "Low-Q\nPri"), ("auto_belady_aged_pri", "CoPack\nPri")]
    metrics = [("makespan_s", "Makespan"), ("ttft_p50_ms", "TTFT p50"), ("nvme_read_gb", "NVMe read")]

    def panel_a(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h, bottom=34), (0, 1), (0, 140))
        ax.yticks([0, 25, 50, 75, 100, 125], lambda t: fmt(t, 0))
        ax.ylabel("% of LRU+FCFS")
        ax.title("(a) 14B on the T4 trace")
        xs = _categories(ax, [p[1] for p in pols])
        slot = ax.w / len(pols)
        bw = slot * 0.24
        for xx, (pol, _) in zip(xs, pols):
            for j, (col, _) in enumerate(metrics):
                v = 100.0 * float(t4[pol][col]) / float(base[col])  # type: ignore[arg-type]
                ax.bar(xx + (j - 1) * bw, bw, v, SERIES[j], hatch=j == 1)
                if pol == "auto_belady_aged_pri":
                    c.text(xx + (j - 1) * bw, ax.py(v) - 2.5, fmt(v, 0), NOTE_PT - 0.5, anchor="middle")
        legend_row(c, ax.x + ax.w / 2, ax.y + 9, [("bar", m[1], (SERIES[j], j == 1)) for j, m in enumerate(metrics)])
        ax.frame()

    s0 = old.ds["s14"].rows
    ctxs = sorted({ctx for _, ctx in s0})

    def panel_b(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h), (ctxs[0] - 3000, ctxs[-1] + 3000), (0, 3.4))
        ax.yticks([0, 1, 2, 3], lambda t: fmt(t, 1))
        ax.xticks([float(v) for v in ctxs], lambda t: f"{int(t) // 1024}k")
        ax.ylabel("Reload speed-up against cold")
        ax.xlabel("Prompt length (tokens)")
        ax.title("(b) CPU staging buffer")
        c.line(ax.x, ax.py(1.0), ax.x + ax.w, ax.py(1.0), INK, 0.6, (2.0, 2.0))
        c.text(ax.x + 4, ax.py(1.0) + 8, "below 1.0: slower than cold", NOTE_PT, colour=MUTED)
        items = []
        for i, buf in enumerate(sorted({b for b, _ in s0}, reverse=True)):
            pts = [(float(ctx), float(s0[(buf, ctx)]["speedup_vs_cold"])) for ctx in ctxs]
            ax.series(pts, i)
            for px_, py_ in pts:
                # The larger buffer is the upper line: its labels go above, the other's below.
                dy = -4.5 if i == 0 else 9.5
                c.text(ax.px(px_), ax.py(py_) + dy, fmt(py_, 2), NOTE_PT, anchor="middle")
            items.append(("line", f"{str(buf).split('G')[0]} GiB buffer", (i, INK)))
        legend(c, ax.x + 6, ax.y + 10, items)
        ax.frame()

    return layout([panel_a, panel_b], single=single)


# ------------------------------------------------------------------ Figure 4


def fig4_scaling(old: OldResults, *, single: bool) -> Canvas:
    ra2 = old.ds["ra2"].rows
    ns = sorted(n for mode, n in ra2 if mode == "coloc_v22")
    first_oom = min(n for mode, n in ra2 if mode == "unscheduled" and float(ra2[(mode, n)]["oom_kills"]) > 0)  # type: ignore[arg-type]

    def panel_a(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h, right=36, bottom=40), (0, 1), (0, 55))
        ax.yticks([0, 10, 20, 30, 40, 50], lambda t: fmt(t, 0))
        right = Axes(c, ax.x, ax.y, ax.w, ax.h, (0, 1), (0, 110))
        right.yticks([0, 20, 40, 60, 80, 100], lambda t: fmt(t, 0), right=True)
        ax.ylabel("Decode throughput (tok/s)")
        right.ylabel("GPU use (%)", right=True, offset=24)
        ax.title("(a) Two turns per agent")
        xs = _categories(ax, [str(n) for n in ns])
        c.text(ax.x + ax.w / 2, ax.y + ax.h + 20, "Agents (N)", LABEL_PT, anchor="middle")
        bw = ax.w / len(ns) * 0.55
        for xx, n in zip(xs, ns):
            row = ra2[("coloc_v22", n)]
            oom = float(row["oom_kills"]) > 0  # type: ignore[arg-type]
            ax.bar(xx, bw, float(row["gen_toks_per_s"]), WARM if oom else DARK, hatch=oom)  # type: ignore[arg-type]
        util = [(xx, float(ra2[("coloc_v22", n)]["gpu_util_avg_pct"])) for xx, n in zip(xs, ns)]  # type: ignore[arg-type]
        coords = [(xx, right.py(v)) for xx, v in util]
        c.polyline(coords, INK, 1.0, LINE_STYLES[1][0])
        for xx, yy in coords:
            c.marker(xx, yy, LINE_STYLES[1][1], INK)
        if first_oom in ns:
            xo = xs[ns.index(first_oom)]
            c.line(xo, ax.y, xo, ax.y + ax.h, INK, 0.6, (2.0, 2.0))
            c.text(xo + 2, ax.y + 8, f"no scheduler: OOM at N={first_oom}", NOTE_PT, colour=INK)
        legend_row(c, ax.x + ax.w / 2, ax.y + ax.h + 31, [("bar", "tok/s, 0 OOM", (DARK, False)),
                                                          ("bar", "tok/s, OOM", (WARM, True)),
                                                          ("line", "GPU use", (1, INK))])
        ax.frame()

    r22, r24 = old.ds["r22"].rows, old.ds["r24"].rows
    groups = sorted(set(r22) & set(r24))

    def panel_b(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        top = max(float(r[n]["gen_toks_per_s"]) for r in (r22, r24) for n in groups)  # type: ignore[arg-type]
        ymax, step = _nice_max(top * 1.3)  # room for the legend above the bars
        ax = Axes(c, *_inner(x, y, w, h), (0, 1), (0, ymax))
        ax.yticks(_ticks(ymax, step), lambda t: fmt(t, 0))
        ax.ylabel("Decode throughput (tok/s)")
        ax.title("(b) Four turns: full dump vs CoPack")
        xs = _categories(ax, [f"N={n}" for n in groups])
        bw = ax.w / len(groups) * 0.3
        for xx, n in zip(xs, groups):
            for j, (rows, fill) in enumerate(((r22, LIGHT), (r24, DARK))):
                v = float(rows[n]["gen_toks_per_s"])  # type: ignore[arg-type]
                cx = xx + (j - 0.5) * bw * 1.1
                ax.bar(cx, bw, v, fill, hatch=j == 0)
                c.text(cx, ax.py(v) - 2.5, fmt(v, 1), NOTE_PT, anchor="middle")
                mk = float(rows[n]["makespan_s"])  # type: ignore[arg-type]
                c.text(cx, ax.py(0) - 4, f"{fmt(mk, 0)} s", NOTE_PT - 0.5, anchor="middle",
                       colour="#FFFFFF" if j else INK)
        legend(c, ax.x + 6, ax.y + 10, [("bar", "full dump (v22)", (LIGHT, True)), ("bar", "CoPack (v24)", (DARK, False))])
        ax.frame()

    return layout([panel_a, panel_b], single=single)


# ------------------------------------------------------------------ Figure 5


def fig5_fleet(old: OldResults, *, single: bool) -> Canvas:
    mx = old.ds["mx"].rows
    c48, v48 = mx[("delta_lru_fcfs", 48)], mx[("coloc_v24", 48)]
    metrics = [("makespan_s", "Make-\nspan", True), ("simple_avg_done_s", "Simple\ndone", True),
               ("complex_avg_done_s", "Complex\ndone", True), ("nvme_read_gb", "NVMe\nread", True),
               ("gen_toks_per_s", "Decode\ntok/s", False), ("vllm_total_kv_hit_pct", "KV hit\nrate", False)]

    def panel_a(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h, bottom=34), (0, 1), (0, 140))
        ax.yticks([0, 25, 50, 75, 100, 125], lambda t: fmt(t, 0))
        ax.ylabel("% of LRU+FCFS")
        ax.title("(a) N=48: CoPack against LRU+FCFS")
        xs = _categories(ax, [m[1] for m in metrics])
        c.line(ax.x, ax.py(100), ax.x + ax.w, ax.py(100), INK, 0.6, (2.0, 2.0))
        bw = ax.w / len(metrics) * 0.55
        for xx, (col, _, lower) in zip(xs, metrics):
            a, b = float(v48[col]), float(c48[col])  # type: ignore[arg-type]
            v = 100.0 * a / b
            ax.bar(xx, bw, v, DARK if lower else MID, hatch=not lower)
            if col.endswith("_pct"):
                tag = f"{a - b:+.1f} pt"
            else:
                tag = f"{100.0 * (a / b - 1):+.1f}%"
            c.text(xx, ax.py(max(v, 100)) - 2.5, tag, NOTE_PT, anchor="middle")
        legend(c, ax.x + 4, ax.y + 8, [("bar", "lower is better", (DARK, False)),
                                       ("bar", "higher is better", (MID, True))])
        ax.frame()

    ns = sorted(n for mode, n in mx if mode == "coloc_v24" and ("delta_lru_fcfs", n) in mx)

    def panel_b(c: Canvas, x: float, y: float, w: float, h: float) -> None:
        ax = Axes(c, *_inner(x, y, w, h), (0, 1), (0, 85))
        ax.yticks([0, 20, 40, 60, 80], lambda t: fmt(t, 0))
        ax.ylabel("vLLM KV hit rate (%)")
        ax.title("(b) KV hit rate at N=48 and N=96")
        xs = _categories(ax, [f"N={n}" for n in ns])
        bw = ax.w / len(ns) * 0.3
        for xx, n in zip(xs, ns):
            for j, (mode, fill) in enumerate((("delta_lru_fcfs", LIGHT), ("coloc_v24", DARK))):
                v = float(mx[(mode, n)]["vllm_total_kv_hit_pct"])  # type: ignore[arg-type]
                cx = xx + (j - 0.5) * bw * 1.1
                ax.bar(cx, bw, v, fill, hatch=j == 0)
                c.text(cx, ax.py(v) - 2.5, fmt(v, 1), NOTE_PT, anchor="middle")
        legend(c, ax.x + ax.w - 70, ax.y + 8, [("bar", "LRU+FCFS", (LIGHT, True)), ("bar", "CoPack", (DARK, False))])
        ax.frame()

    return layout([panel_a, panel_b], single=single)


# ------------------------------------------------------------------ NEW contrasts


POINT = "#8A8A8A"  # the per-run points


def _whisker(c: Canvas, ax: Axes, yy: float, value: float, lo: float | None, hi: float | None, shape: str,
             colour: str) -> None:
    if lo is not None and hi is not None:
        c.line(ax.px(lo), yy, ax.px(hi), yy, INK, 0.8)
        c.line(ax.px(lo), yy - 2, ax.px(lo), yy + 2, INK, 0.8)
        c.line(ax.px(hi), yy - 2, ax.px(hi), yy + 2, INK, 0.8)
    c.marker(ax.px(value), yy, shape, colour)


MAX_LABEL_SHARE = 0.62  # of a panel's width


def _label_room(c: Canvas, width: float, texts: list[tuple[str, bool]]) -> float:
    """The room for the labels at the left of a panel: as wide as the longest label needs.

    A label that needs more than MAX_LABEL_SHARE of the panel is an error:
    the config gives a contrast and a metric a short label for the figures.
    """
    need = max(c.text_width(t, NOTE_PT, bold) for t, bold in texts) + 8.0
    if need > MAX_LABEL_SHARE * width:
        longest = max(texts, key=lambda tb: c.text_width(tb[0], NOTE_PT, tb[1]))[0]
        raise ValueError(f"the label {longest!r} is too long for the figure; give the contrast or the metric a "
                         "shorter label in the config")
    return max(need, 0.25 * width)


def fig_contrasts(contrasts: list, *, single: bool, plan_names: dict[str, str] | None = None) -> Canvas | None:
    """Gains with their 95% intervals and the gain of each pair alone, one line per contrast.

    ``contrasts`` are ``new_numbers.ContrastStat`` items with the statistic
    ``Gain``. None when there is none. The small grey points are the pairs:
    five runs cannot show a mode that one run in five has, so the reader
    sees every pair and not only the interval.
    """
    gains = [r for r in contrasts if r.statistic == "Gain"]
    if not gains:
        return None
    plan_names = plan_names or {}
    rows: list = []  # a str is the header line of an experiment: its id and the plan's name
    for exp in dict.fromkeys(r.experiment for r in gains):
        rows.append(exp + (f" ({plan_names[exp]})" if exp in plan_names else ""))
        rows += [r for r in gains if r.experiment == exp]
    n = len(rows)
    height = max(1.4, 0.32 + 0.2 * n)
    c = Canvas(SINGLE_IN if single else DOUBLE_IN, height)
    vals = [v for r in gains for v in [r.value, r.lo, r.hi] + r.pair_values if v is not None]
    span = max(1.0, max(abs(v) for v in vals))
    _, step = _nice_max(span)
    texts = [(r, True) if isinstance(r, str) else (f"{r.label} (n={len(r.pair_values)})", False) for r in rows]
    left = _label_room(c, c.w, texts)
    # The axis holds 0 and every value. It is not made even about 0, so one column keeps its width.
    lo_k = min(0, math.floor(min(vals) / step * 1.0001))
    hi_k = max(0, math.ceil(max(vals) / step * 1.0001))
    ax = Axes(c, left, 14, c.w - left - 10, c.h - 40, (lo_k * step, hi_k * step), (0, n))
    every = 1
    while ax.w / max(1, (hi_k - lo_k) // every) < 20.0:  # keep the tick labels apart
        every *= 2
    ticks = [k * step for k in range(lo_k, hi_k + 1) if k % every == 0]
    for t in ticks:
        c.line(ax.px(t), ax.y, ax.px(t), ax.y + ax.h, GRID if t else INK, 0.4 if t else 0.6)
    ax.xticks(ticks, lambda t: fmt(t, 0) if step >= 1 else fmt(t, 1))
    # Right-aligned at the page edge: the axis can be narrower than its label in one column.
    c.text(c.w - 6, ax.y + ax.h + 19, "Gain (%), 95% interval; points: each pair", LABEL_PT, anchor="end", colour=INK)
    for i, r in enumerate(rows):
        yy = ax.y + (i + 0.5) * ax.h / n
        if isinstance(r, str):
            c.text(4, yy + 2.4, r, NOTE_PT, bold=True)
            continue
        c.text(ax.x - 4, yy + 2.4, f"{r.label} (n={len(r.pair_values)})", NOTE_PT, anchor="end")
        for v in r.pair_values:
            c.marker(ax.px(v), yy + 3.2, "circle", POINT, 1.0)
        resolved = r.decision == "resolved"
        _whisker(c, ax, yy - 1.0, r.value, r.lo, r.hi, "circle" if resolved else "square", DARK if resolved else WARM)
    ax.frame()
    return c


def fig_cells(experiment: str, cells: list, *, single: bool) -> Canvas | None:
    """The cell values of one experiment with their intervals and every run's value.

    ``cells`` are ``new_numbers.CellStat`` items. One panel per metric, one
    line per cell. The marker is the cell value (the geometric mean on a log
    scale, the arithmetic mean on a linear scale), the bar is its 95%
    interval, and the small grey points are the runs. A cell with a far run
    has a ``!`` after its label.
    """
    mine = [s for s in cells if s.experiment == experiment]
    metrics = list(dict.fromkeys(s.metric for s in mine))
    if not metrics:
        return None
    ncols = 1 if single else 2
    rows_per = max(len([s for s in mine if s.metric == m]) for m in metrics)
    panel_h = 16.0 + 11.0 * rows_per + 26.0
    nrows = -(-len(metrics) // ncols)
    c = Canvas(SINGLE_IN if single else DOUBLE_IN, (panel_h * nrows + 4.0) / 72.0)
    pw = c.w / ncols
    for i, metric in enumerate(metrics):
        stats_ = [s for s in mine if s.metric == metric]
        x0, y0 = (i % ncols) * pw, (i // ncols) * panel_h
        vals = [v for s in stats_ for v in [s.value, s.lo, s.hi] + s.values if v is not None]
        lo_v, hi_v = min(vals + [0.0]), max(vals)
        top, step = _nice_max(hi_v if hi_v > 0 else 1.0)
        bottom = 0.0 if lo_v >= 0 else -_nice_max(-lo_v)[0]
        labels = [s.label + (" !" if s.far else "") for s in stats_]
        try:
            left = x0 + _label_room(c, pw, [(text, False) for text in labels])
        except ValueError:
            # The name tokens of a cell with long factor values do not fit: the factor values stand for them.
            labels = [(getattr(s, "short", "") or s.label) + (" !" if s.far else "") for s in stats_]
            left = x0 + _label_room(c, pw, [(text, False) for text in labels])
        ax = Axes(c, left, y0 + 16.0, x0 + pw - left - 18.0, 11.0 * len(stats_), (bottom, top), (0, len(stats_)))
        ticks = [t for t in _ticks(top, step)] + ([bottom] if bottom < 0 else [])
        for t in ticks:
            c.line(ax.px(t), ax.y, ax.px(t), ax.y + ax.h, GRID, 0.4)
        ax.xticks(ticks, lambda t: fmt(t, 0) if step >= 1 else fmt(t, 2))
        what = "geometric mean" if stats_[0].scale == "log" else "mean"
        unit = ""
        if naming.time_unit(metric):  # a time is drawn in the unit its macros carry
            unit = " (s)" if stats_[0].token.endswith("Sec") else " (ms)"
        c.text(x0 + pw / 2, y0 + 10.0, f"{naming.COLUMN_MEANING.get(metric, metric)}{unit}: {what}, runs",
               TITLE_PT - 0.5, anchor="middle", bold=True)
        for k, s in enumerate(stats_):
            yy = ax.y + (k + 0.5) * ax.h / len(stats_)
            c.text(ax.x - 4, yy + 2.4, labels[k], NOTE_PT, anchor="end")
            for v in s.values:
                c.marker(ax.px(v), yy + 3.0, "circle", POINT, 1.0)
            _whisker(c, ax, yy - 1.0, s.value, s.lo, s.hi, "circle", DARK)
        ax.frame()
    return c


def build_old_figures(old: OldResults, out_dir: Path, *, svg: bool = False) -> list[Path]:
    """Write the five figures of the paper. Data figures in both widths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    p = out_dir / "fig1_architecture.pdf"
    fig1_architecture().save(p, svg=svg)
    written.append(p)
    for name, fn in (("fig2_density", fig2_density), ("fig3_vllm", fig3_vllm), ("fig4_scaling", fig4_scaling),
                     ("fig5_fleet", fig5_fleet)):
        for single, suffix in ((False, "double"), (True, "single")):
            p = out_dir / f"{name}_{suffix}.pdf"
            fn(old, single=single).save(p, svg=svg)
            written.append(p)
    return written
