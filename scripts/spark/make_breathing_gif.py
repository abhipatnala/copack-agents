#!/usr/bin/env python3
"""Generate the animated RAM-breathing GIF from the real NVIDIA DGX Spark E3 trace.

Reads `results/paper2_dgx_spark/traces/e3_m2m3_full_trace.csv` and writes
`results/paper2_dgx_spark/ram_breathing.gif` (800x400, ~76 frames, looping, <=2 MiB) using
ONLY the Python standard library (built-in bitmap font + pure-Python GIF89a LZW
encoder — no Pillow, matplotlib, ffmpeg, or ImageMagick required).

Usage:
    python3 scripts/spark/make_breathing_gif.py
    python3 scripts/spark/make_breathing_gif.py --trace path/to/trace.csv --out out.gif
"""

from __future__ import annotations

import argparse
import csv
import struct
import time
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Trace model
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACE = REPO_ROOT / "results" / "paper2_dgx_spark" / "traces" / "e3_m2m3_full_trace.csv"
DEFAULT_OUT = REPO_ROOT / "results" / "paper2_dgx_spark" / "ram_breathing.gif"

CAPTION = "Live NVIDIA DGX Spark trace: RAM moves 3\u219417 GiB between sandboxes and KV cache"
TITLE = "CoPack-Agents: Elastic RAM Breathing (20 GiB Fixed Pool)"

# Exact Wave boundaries from results/paper2_dgx_spark/e3_phase_shift.csv (e3_m2m3_full):
# wave1_s = 168.80, wave2_s = 9.03, wave3_s = 160.45
WAVE2_START_S = 168.80
WAVE2_END_S = 177.83
POOL_GIB = 20.0


@dataclass(frozen=True)
class TraceRow:
    t_s: float
    sb_cap_gib: float
    sb_cur_gib: float
    kv_target_gib: float
    kv_used_gib: float
    kv_rss_gib: float
    waiting: int
    action: str


def load_trace(path: Path) -> list[TraceRow]:
    rows: list[TraceRow] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                TraceRow(
                    t_s=float(r["t_s"]),
                    sb_cap_gib=float(r["sb_cap_mb"]) / 1024.0,
                    sb_cur_gib=float(r["sb_cur_mb"]) / 1024.0,
                    kv_target_gib=float(r["kv_target_mb"]) / 1024.0,
                    kv_used_gib=float(r["kv_used_mb"]) / 1024.0,
                    kv_rss_gib=float(r["kv_pid_rss_mb"]) / 1024.0,
                    waiting=int(float(r.get("waiting_admitters", 0) or 0)),
                    action=str(r.get("action", "hold")),
                )
            )
    if not rows:
        raise ValueError(f"Empty trace CSV: {path}")
    return rows


def row_at_time(rows: list[TraceRow], t_s: float) -> TraceRow:
    """Return the latest trace sample with timestamp <= t_s (binary search)."""
    lo, hi = 0, len(rows) - 1
    if t_s <= rows[0].t_s:
        return rows[0]
    if t_s >= rows[hi].t_s:
        return rows[hi]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if rows[mid].t_s <= t_s:
            lo = mid
        else:
            hi = mid - 1
    return rows[lo]


# ---------------------------------------------------------------------------
# Built-in 5x7 bitmap font (proportional advance, ASCII + arrows/punctuation)
# Each glyph is 7 rows of 5-bit integers (MSB = leftmost pixel, bit 4..0).
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04),
    "%": (0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06),
    "/": (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F),
    "3": (0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    ":": (0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08),
    "g": (0x00, 0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15),
    "n": (0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
    "|": (0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "\u2194": (0x00, 0x04, 0x0A, 0x1F, 0x0A, 0x04, 0x00),  # <-> (overridden below to 7px)
    "\u2192": (0x00, 0x04, 0x02, 0x1F, 0x02, 0x04, 0x00),  # ->
    "\u00b7": (0x00, 0x00, 0x00, 0x06, 0x06, 0x00, 0x00),  # middle dot
}

# Wider 9-bit double-headed arrow (with 1-bit padding on each side) so 3<->17 reads crisply
_WIDE_GLYPHS: dict[str, tuple[int, tuple[int, ...]]] = {
    "\u2194": (
        9,
        (
            0b000000000,
            0b001000100,
            0b011000110,
            0b111111111,
            0b011000110,
            0b001000100,
            0b000000000,
        ),
    ),
}


def _glyph_cols(ch: str) -> tuple[int, int, tuple[int, ...]]:
    """Return (width_bits, left_trim, rows) for proportional rendering."""
    if ch in _WIDE_GLYPHS:
        w, rows = _WIDE_GLYPHS[ch]
        return w, 0, rows
    rows = _FONT_5X7.get(ch, _FONT_5X7[" "])
    if ch == " ":
        return 3, 0, rows
    mask = 0
    for r in rows:
        mask |= r
    if mask == 0:
        return 3, 0, rows
    # Trim empty left/right columns while keeping at least 2 px for thin glyphs
    left = 0
    while left < 4 and not (mask & (0x10 >> left)):
        left += 1
    right = 4
    while right > left and not (mask & (0x10 >> right)):
        right -= 1
    w = right - left + 1
    return w, left, rows


def measure_text(text: str, scale: int = 1, gap: int = 1, mono: bool = False) -> int:
    if not text:
        return 0
    total = 0
    for i, ch in enumerate(text):
        if i:
            total += gap
        if mono and ch not in _WIDE_GLYPHS:
            total += 5 * scale
        else:
            w, _, _ = _glyph_cols(ch)
            total += w * scale
    return total


# ---------------------------------------------------------------------------
# Color palette (32 entries = 5-bit GIF Global Color Table)
# ---------------------------------------------------------------------------

PALETTE: list[tuple[int, int, int]] = [
    (255, 255, 255),  # 0:  BG_WHITE
    (248, 250, 252),  # 1:  PLOT_BG (#F8FAFC)
    (226, 232, 240),  # 2:  GRID (#E2E8F0)
    (203, 213, 225),  # 3:  BORDER (#CBD5E1)
    (15, 23, 42),     # 4:  INK_DARK (#0F172A)
    (71, 85, 105),    # 5:  INK_MUTED (#475569)
    (59, 130, 246),   # 6:  SB_VIVID (#3B82F6)   - Sandbox cap (left of cursor)
    (219, 234, 254),  # 7:  SB_GHOST (#DBEAFE)   - Sandbox cap preview (right of cursor)
    (29, 78, 216),    # 8:  SB_DEEP (#1D4ED8)    - Sandbox accent / text / border
    (20, 184, 166),   # 9:  KV_VIVID (#14B8A6)   - Tier-2 KV budget (left of cursor)
    (204, 251, 241),  # 10: KV_GHOST (#CCFBF1)   - Tier-2 KV preview (right of cursor)
    (15, 118, 110),   # 11: KV_DEEP (#0F766E)    - KV used fill / deep teal accent
    (245, 158, 11),   # 12: KV_USED_LINE (#F59E0B) - Amber KV used curve
    (254, 243, 199),  # 13: AMBER_BG (#FEF3C7)
    (30, 41, 59),     # 14: CURSOR (#1E293B)
    (239, 68, 68),    # 15: RED_DOT (#EF4444)
    (239, 246, 255),  # 16: PILL_BLUE_BG (#EFF6FF)
    (240, 253, 250),  # 17: PILL_TEAL_BG (#F0FDFA)
    (100, 116, 139),  # 18: SLATE_MID (#64748B)
    (147, 197, 253),  # 19: SB_BORDER_SOFT (#93C5FD)
    (251, 191, 36),   # 20: AMBER_SOFT (#FBBF24)
    (13, 148, 136),   # 21: KV_MID (#0D9488)     - KV used fill (richer than KV_VIVID)
    (94, 234, 212),   # 22: KV_BORDER_SOFT (#5EEAD4)
    (6, 95, 70),      # 23: EMERALD_DARK (#065F46)
    (209, 250, 229),  # 24: EMERALD_BG (#D1FAE5)
    (241, 245, 249),  # 25: FOOTER_BG (#F1F5F9)
    (180, 83, 9),     # 26: AMBER_TEXT (#B45309)
    (191, 219, 254),  # 27: SB_GHOST_BORDER (#BFDBFE)
    (153, 246, 228),  # 28: KV_GHOST_USED (#99F6E4)
    (220, 38, 38),    # 29: RED_TEXT (#DC2626)
    (254, 226, 226),  # 30: RED_BG (#FEE2E2)
    (148, 163, 184),  # 31: SLATE_LIGHT (#94A3B8)
]
assert len(PALETTE) == 32

BG_WHITE = 0
PLOT_BG = 1
GRID = 2
BORDER = 3
INK_DARK = 4
INK_MUTED = 5
SB_VIVID = 6
SB_GHOST = 7
SB_DEEP = 8
KV_VIVID = 9
KV_GHOST = 10
KV_DEEP = 11
KV_USED_LINE = 12
AMBER_BG = 13
CURSOR = 14
RED_DOT = 15
PILL_BLUE_BG = 16
PILL_TEAL_BG = 17
SLATE_MID = 18
SB_BORDER_SOFT = 19
AMBER_SOFT = 20
KV_MID = 21
KV_BORDER_SOFT = 22
EMERALD_DARK = 23
EMERALD_BG = 24
FOOTER_BG = 25
AMBER_TEXT = 26
SB_GHOST_BORDER = 27
KV_GHOST_USED = 28
RED_TEXT = 29
RED_BG = 30
SLATE_LIGHT = 31


# ---------------------------------------------------------------------------
# Fast indexed-color canvas
# ---------------------------------------------------------------------------


class Canvas:
    def __init__(self, width: int, height: int, bg: int = BG_WHITE) -> None:
        self.w = width
        self.h = height
        self.buf = bytearray([bg]) * (width * height)

    def copy(self) -> "Canvas":
        c = Canvas.__new__(Canvas)
        c.w = self.w
        c.h = self.h
        c.buf = bytearray(self.buf)
        return c

    def set_px(self, x: int, y: int, col: int) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            self.buf[y * self.w + x] = col

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, col: int) -> None:
        """Fill inclusive-exclusive rectangle [x0, x1) x [y0, y1)."""
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(self.w, x1)
        y1 = min(self.h, y1)
        if x0 >= x1 or y0 >= y1:
            return
        row_bytes = bytes([col]) * (x1 - x0)
        w = self.w
        buf = self.buf
        for y in range(y0, y1):
            off = y * w + x0
            buf[off : off + (x1 - x0)] = row_bytes

    def rect_outline(self, x0: int, y0: int, x1: int, y1: int, col: int, thickness: int = 1) -> None:
        self.fill_rect(x0, y0, x1, y0 + thickness, col)
        self.fill_rect(x0, y1 - thickness, x1, y1, col)
        self.fill_rect(x0, y0, x0 + thickness, y1, col)
        self.fill_rect(x1 - thickness, y0, x1, y1, col)

    def pill(self, x0: int, y0: int, x1: int, y1: int, fill: int, border: int) -> None:
        """Draw a slightly rounded 1px-corner pill rectangle."""
        self.fill_rect(x0 + 1, y0 + 1, x1 - 1, y1 - 1, fill)
        self.fill_rect(x0 + 2, y0, x1 - 2, y0 + 1, border)
        self.fill_rect(x0 + 2, y1 - 1, x1 - 2, y1, border)
        self.fill_rect(x0, y0 + 2, x0 + 1, y1 - 2, border)
        self.fill_rect(x1 - 1, y0 + 2, x1, y1 - 2, border)
        for cx, cy in ((x0 + 1, y0 + 1), (x1 - 2, y0 + 1), (x0 + 1, y1 - 2), (x1 - 2, y1 - 2)):
            self.set_px(cx, cy, border)

    def vline_dashed(self, x: int, y0: int, y1: int, col: int, dash: int = 4, gap: int = 3) -> None:
        y = y0
        while y < y1:
            self.fill_rect(x, y, x + 1, min(y1, y + dash), col)
            y += dash + gap

    def line(self, x0: int, y0: int, x1: int, y1: int, col: int, thickness: int = 1) -> None:
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        r0 = thickness // 2
        r1 = thickness - r0
        while True:
            self.fill_rect(x0 - r0, y0 - r0, x0 + r1, y0 + r1, col)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def circle(self, cx: int, cy: int, radius: int, fill: int, border: int | None = None) -> None:
        r2 = radius * radius
        rb2 = (radius - 1) * (radius - 1) if border is not None else r2 + 1
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                d2 = dx * dx + dy * dy
                if d2 <= r2:
                    col = border if (border is not None and d2 > rb2) else fill
                    self.set_px(cx + dx, cy + dy, col)

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        col: int,
        scale: int = 1,
        gap: int = 1,
        mono: bool = False,
        align: str = "left",
    ) -> int:
        tw = measure_text(text, scale=scale, gap=gap, mono=mono)
        if align == "center":
            cx = x - tw // 2
        elif align == "right":
            cx = x - tw
        else:
            cx = x
        cur_x = cx
        for ch in text:
            if ch in _WIDE_GLYPHS:
                w, rows = _WIDE_GLYPHS[ch]
                left_trim = 0
                bit_top = 1 << (w - 1)
            else:
                if mono:
                    rows = _FONT_5X7.get(ch, _FONT_5X7[" "])
                    w = 5
                    left_trim = 0
                else:
                    w, left_trim, rows = _glyph_cols(ch)
                bit_top = 0x10 >> left_trim
            if ch != " ":
                for ry, row_bits in enumerate(rows):
                    if not row_bits:
                        continue
                    py = y + ry * scale
                    for rx in range(w):
                        if row_bits & (bit_top >> rx):
                            px = cur_x + rx * scale
                            if scale == 1:
                                self.set_px(px, py, col)
                            else:
                                self.fill_rect(px, py, px + scale, py + scale, col)
            cur_x += w * scale + gap
        return tw

    def draw_text_vertical(
        self,
        x: int,
        cy: int,
        text: str,
        col: int,
        scale: int = 1,
        gap: int = 1,
        upward: bool = True,
    ) -> None:
        """Draw text rotated 90 deg CCW (upward=True) or CW (upward=False), centered at cy."""
        tw = measure_text(text, scale=scale, gap=gap, mono=False)
        cur = cy + tw // 2 if upward else cy - tw // 2
        for ch in text:
            if ch in _WIDE_GLYPHS:
                w, rows = _WIDE_GLYPHS[ch]
                left_trim = 0
                bit_top = 1 << (w - 1)
            else:
                w, left_trim, rows = _glyph_cols(ch)
                bit_top = 0x10 >> left_trim
            if ch != " ":
                for ry, row_bits in enumerate(rows):
                    if not row_bits:
                        continue
                    for rx in range(w):
                        if row_bits & (bit_top >> rx):
                            if upward:
                                px = x + ry * scale
                                py = cur - (rx + 1) * scale
                            else:
                                px = x + (6 - ry) * scale
                                py = cur + rx * scale
                            if scale == 1:
                                self.set_px(px, py, col)
                            else:
                                self.fill_rect(px, py, px + scale, py + scale, col)
            step = w * scale + gap
            cur = cur - step if upward else cur + step


# ---------------------------------------------------------------------------
# Pure-Python GIF89a LZW encoder
# ---------------------------------------------------------------------------


def _lzw_encode(pixels: bytes | bytearray, min_code_size: int = 5) -> bytes:
    """GIF89a variable-width LZW encoder (LSB-first packing, 6..12 bit codes)."""
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1
    code_size = min_code_size + 1
    next_code = eoi_code + 1
    max_code_for_size = 1 << code_size

    out = bytearray()
    bit_buf = 0
    bit_cnt = 0

    def emit(code: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf |= code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

    emit(clear_code)
    if not pixels:
        emit(eoi_code)
        if bit_cnt:
            out.append(bit_buf & 0xFF)
        return bytes(out)

    table: dict[int, int] = {}
    prefix = pixels[0]
    for px in pixels[1:]:
        key = (prefix << 8) | px
        nxt = table.get(key)
        if nxt is not None:
            prefix = nxt
        else:
            emit(prefix)
            if next_code < 4096:
                table[key] = next_code
                next_code += 1
                if next_code > max_code_for_size and code_size < 12:
                    code_size += 1
                    max_code_for_size = 1 << code_size
            else:
                emit(clear_code)
                table.clear()
                code_size = min_code_size + 1
                next_code = eoi_code + 1
                max_code_for_size = 1 << code_size
            prefix = px

    emit(prefix)
    emit(eoi_code)
    if bit_cnt:
        out.append(bit_buf & 0xFF)
    return bytes(out)


def _pack_subblocks(data: bytes) -> bytes:
    chunks = bytearray()
    n = len(data)
    i = 0
    while i < n:
        end = min(n, i + 255)
        chunks.append(end - i)
        chunks.extend(data[i:end])
        i = end
    chunks.append(0)
    return bytes(chunks)


def write_gif89a(
    path: Path,
    width: int,
    height: int,
    palette: list[tuple[int, int, int]],
    frames: list[tuple[bytearray, int]],
    loop_count: int = 0,
) -> int:
    """Write a looping GIF89a from a list of (indexed_pixels, delay_centiseconds)."""
    gct_bits = 5
    assert len(palette) == (1 << gct_bits)
    out = bytearray()
    out.extend(b"GIF89a")
    # Global color table flag=1, color res=7 (8-bit), sort=0, size=gct_bits-1
    packed = 0x80 | (7 << 4) | (gct_bits - 1)
    out.extend(struct.pack("<HHBBB", width, height, packed, 0, 0))
    for r, g, b in palette:
        out.extend((r, g, b))
    # Netscape 2.0 Application Extension for looping
    out.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01")
    out.extend(struct.pack("<H", loop_count))
    out.append(0)

    for idx, (buf, delay_cs) in enumerate(frames):
        # Compute minimal changed bounding box vs previous frame (keeps 1 image descriptor/frame!)
        if idx == 0:
            x0, y0, x1, y1 = 0, 0, width, height
            sub_pixels = bytes(buf)
        else:
            prev = frames[idx - 1][0]
            # Fast row scan using memoryview slices
            mv_cur = memoryview(buf)
            mv_prv = memoryview(prev)
            y0 = 0
            while y0 < height and mv_cur[y0 * width : (y0 + 1) * width] == mv_prv[y0 * width : (y0 + 1) * width]:
                y0 += 1
            if y0 == height:
                # Identical frame (e.g. hold frame): emit 1x1 unchanged pixel
                x0, y0, x1, y1 = 0, 0, 1, 1
                sub_pixels = bytes((buf[0],))
            else:
                y1 = height
                while y1 > y0 and mv_cur[(y1 - 1) * width : y1 * width] == mv_prv[(y1 - 1) * width : y1 * width]:
                    y1 -= 1
                # Tighten horizontal bounds across changed rows
                x0, x1 = width, 0
                for y in range(y0, y1):
                    row_off = y * width
                    r_cur = buf[row_off : row_off + width]
                    r_prv = prev[row_off : row_off + width]
                    if r_cur != r_prv:
                        # Find leftmost diff
                        lx = 0
                        while lx < x0 and r_cur[lx] == r_prv[lx]:
                            lx += 1
                        if lx < x0:
                            x0 = lx
                        rx = width
                        while rx > x1 and r_cur[rx - 1] == r_prv[rx - 1]:
                            rx -= 1
                        if rx > x1:
                            x1 = rx
                if x0 == 0 and x1 == width:
                    sub_pixels = bytes(buf[y0 * width : y1 * width])
                else:
                    cropped = bytearray((y1 - y0) * (x1 - x0))
                    cw = x1 - x0
                    for i_row, y in enumerate(range(y0, y1)):
                        off = y * width + x0
                        cropped[i_row * cw : (i_row + 1) * cw] = buf[off : off + cw]
                    sub_pixels = bytes(cropped)

        # Graphic Control Extension (disposal=1: leave in place)
        out.extend(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0x04, max(2, int(delay_cs)), 0, 0))
        # Image Descriptor
        out.extend(struct.pack("<BHHHHB", 0x2C, x0, y0, x1 - x0, y1 - y0, 0x00))
        # LZW Minimum Code Size + Sub-blocks
        out.append(gct_bits)
        out.extend(_pack_subblocks(_lzw_encode(sub_pixels, min_code_size=gct_bits)))

    out.append(0x3B)  # GIF Trailer
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return len(out)


# ---------------------------------------------------------------------------
# Chart rendering (800 x 400)
# ---------------------------------------------------------------------------


def build_frame_schedule(t_max: float, target_frames: int = 76) -> list[tuple[float, int]]:
    """Return list of (cursor_time_s, delay_centiseconds).

    Uses linear x-axis in time, with denser frame sampling across the dramatic
    Wave 2 80-sandbox burst (166..196 s) so every 2 GiB step of the 3->17 GiB
    hand-off is visibly crisp, plus a gentle hold at the end before looping.
    """
    n_hold = 2
    n_active = max(20, target_frames - n_hold)
    # Allocate ~36% Wave 1, ~28% Wave 2 burst+surge (165..198s), ~36% Wave 3
    n_w1 = max(8, int(round(n_active * 0.36)))
    n_w2 = max(8, int(round(n_active * 0.28)))
    n_w3 = max(8, n_active - n_w1 - n_w2)

    t_w2_lo = 165.0
    t_w2_hi = 198.0

    sched: list[tuple[float, int]] = []
    # Wave 1: 0 .. 165s
    for i in range(n_w1):
        t = t_w2_lo * (i / float(n_w1))
        sched.append((t, 8))
    # Wave 2 burst & surge: 165 .. 198s (slightly slower per frame so 3->17 GiB snap is clear)
    for i in range(n_w2):
        t = t_w2_lo + (t_w2_hi - t_w2_lo) * (i / float(n_w2))
        delay = 11 if 168.0 <= t <= 179.0 else 9
        sched.append((t, delay))
    # Wave 3: 198 .. t_max
    for i in range(n_w3):
        frac = i / float(max(1, n_w3 - 1))
        t = t_w2_hi + (t_max - t_w2_hi) * frac
        sched.append((t, 8))
    # Brief hold on full final chart so readers can absorb the completed breathing profile
    sched.append((t_max, 90))
    sched.append((t_max, 90))
    return sched


def render_breathing_gif(
    trace_path: Path = DEFAULT_TRACE,
    out_path: Path = DEFAULT_OUT,
    width: int = 800,
    height: int = 400,
    target_frames: int = 76,
) -> dict[str, object]:
    t0_wall = time.monotonic()
    rows = load_trace(trace_path)
    t_max = rows[-1].t_s

    # Geometry (exact 4 * 57 = 228 px plot height for 0..20 GiB -> exact integer 5 GiB gridlines)
    px0, px1 = 68, width - 68  # 664 px wide
    py0, py1 = 92, 320  # 228 px tall
    pw = px1 - px0
    ph = py1 - py0

    def t_to_x(t: float) -> int:
        return px0 + int(round(pw * max(0.0, min(1.0, t / t_max))))

    def kv_to_y(gib: float) -> int:
        # 0 GiB KV at bottom (py1), 20 GiB KV at top (py0)
        return py1 - int(round(ph * max(0.0, min(POOL_GIB, gib)) / POOL_GIB))

    # Precompute trace values for every pixel column x in [px0, px1)
    col_kv_y: list[int] = [py1] * pw
    col_used_y: list[int] = [py1] * pw
    for dx in range(pw):
        t = t_max * (dx / float(max(1, pw - 1)))
        r = row_at_time(rows, t)
        col_kv_y[dx] = kv_to_y(r.kv_target_gib)
        col_used_y[dx] = kv_to_y(min(r.kv_used_gib, r.kv_target_gib))

    # --- Build static base canvas (everything except live HUD + vivid cursor fill) ---
    base = Canvas(width, height, bg=BG_WHITE)
    # Subtle outer card border
    base.rect_outline(0, 0, width, height, BORDER, thickness=1)

    # Top Title (14px crisp, airy 2px gap)
    base.draw_text(width // 2, 9, TITLE, INK_DARK, scale=2, gap=2, align="center")

    # Wave labels row (y = 66..86) — zero overlap
    x_w2_l = t_to_x(WAVE2_START_S)
    x_w2_r = t_to_x(WAVE2_END_S)
    x_w2_mid = (x_w2_l + x_w2_r) // 2

    # Wave 1 label
    base.draw_text((px0 + x_w2_l - 84) // 2, 68, "Wave 1: LLM", KV_DEEP, scale=2, gap=2, align="center")
    # Wave 2 burst badge centered over burst with downward pointer tick
    w2_txt = "Wave 2: 80-sandbox burst"
    w2_tw = measure_text(w2_txt, scale=2, gap=2)
    bx0 = x_w2_mid - w2_tw // 2 - 10
    bx1 = x_w2_mid + w2_tw // 2 + 10
    base.pill(bx0, 63, bx1, 86, fill=PILL_BLUE_BG, border=SB_DEEP)
    base.draw_text(x_w2_mid, 68, w2_txt, SB_DEEP, scale=2, gap=2, align="center")
    base.fill_rect(x_w2_mid - 1, 86, x_w2_mid + 1, py0, SB_DEEP)
    # Wave 3 label
    base.draw_text((x_w2_r + 84 + px1) // 2, 68, "Wave 3: LLM", KV_DEEP, scale=2, gap=2, align="center")

    # Plot ghost background (full trace preview in soft pastel tints)
    base.fill_rect(px0, py0, px1, py1, PLOT_BG)
    for dx in range(pw):
        x = px0 + dx
        ky = col_kv_y[dx]
        uy = col_used_y[dx]
        # Sandbox cap preview (top: py0 .. ky)
        if ky > py0:
            base.fill_rect(x, py0, x + 1, ky, SB_GHOST)
        # Tier-2 KV budget preview (ky .. uy)
        if uy > ky:
            base.fill_rect(x, ky, x + 1, uy, KV_GHOST)
        # KV used preview (uy .. py1)
        if py1 > uy:
            base.fill_rect(x, uy, x + 1, py1, KV_GHOST_USED)

    # Subtle horizontal 5 GiB gridlines across ghost plot
    for gib in (5, 10, 15):
        gy = kv_to_y(gib)
        base.fill_rect(px0, gy, px1, gy + 1, GRID)

    # Ghost partition & KV-used thin curves
    for dx in range(1, pw):
        base.line(px0 + dx - 1, col_kv_y[dx - 1], px0 + dx, col_kv_y[dx], SLATE_LIGHT, thickness=1)
        base.line(px0 + dx - 1, col_used_y[dx - 1], px0 + dx, col_used_y[dx], AMBER_SOFT, thickness=1)

    # Vertical dashed wave dividers at Wave 2 start & end
    base.vline_dashed(x_w2_l, py0 + 2, py1 - 1, SLATE_MID, dash=4, gap=3)
    base.vline_dashed(x_w2_r, py0 + 2, py1 - 1, SLATE_MID, dash=4, gap=3)

    # Plot border box
    base.rect_outline(px0 - 1, py0 - 1, px1 + 1, py1 + 1, SLATE_MID, thickness=1)

    # Left Y-axis (Tier-2 KV budget: 0..20 GiB bottom-to-top)
    for gib in (0, 5, 10, 15, 20):
        gy = kv_to_y(gib)
        base.fill_rect(px0 - 5, gy, px0 - 1, gy + 1, KV_DEEP)
        base.draw_text(px0 - 9, gy - 7, f"{gib}", KV_DEEP, scale=2, gap=2, align="right")
    base.draw_text_vertical(10, (py0 + py1) // 2, "Tier-2 KV (GiB)", KV_DEEP, scale=2, gap=2, upward=True)

    # Right Y-axis (Sandbox cap: 0..20 GiB top-to-bottom — exact 20 GiB complement!)
    for sb_gib in (0, 5, 10, 15, 20):
        gy = kv_to_y(POOL_GIB - sb_gib)
        base.fill_rect(px1 + 1, gy, px1 + 5, gy + 1, SB_DEEP)
        base.draw_text(px1 + 9, gy - 7, f"{sb_gib}", SB_DEEP, scale=2, gap=2, align="left")
    base.draw_text_vertical(
        width - 24, (py0 + py1) // 2, "Sandbox cap (GiB)", SB_DEEP, scale=2, gap=2, upward=False
    )

    # Bottom X-axis ticks (clean uniform 60s intervals)
    for ts in (0, 60, 120, 180, 240, 300):
        tx = t_to_x(ts)
        base.fill_rect(tx, py1 + 1, tx + 1, py1 + 5, SLATE_MID)
        base.draw_text(tx, py1 + 8, f"{ts}s", INK_MUTED, scale=2, gap=2, align="center")

    # Legend strip (y = 345..361, cleanly centered with generous spacing — zero overlap)
    ly = 346
    legend_items = (
        ("box", SB_VIVID, SB_DEEP, "Sandbox cap"),
        ("box", KV_VIVID, KV_DEEP, "Tier-2 KV budget"),
        ("line", KV_USED_LINE, KV_USED_LINE, "KV used (mmap)"),
    )
    item_gap = 28
    swatch_w = 20
    total_lw = (
        sum(swatch_w + measure_text(lbl, scale=2, gap=2) for _, _, _, lbl in legend_items)
        + item_gap * (len(legend_items) - 1)
    )
    lx = (width - total_lw) // 2
    for kind, fill_c, border_c, lbl in legend_items:
        if kind == "box":
            base.fill_rect(lx, ly + 1, lx + 14, ly + 13, fill_c)
            base.rect_outline(lx, ly + 1, lx + 14, ly + 13, border_c, 1)
        else:
            base.fill_rect(lx, ly + 5, lx + 14, ly + 9, fill_c)
        lx += swatch_w
        lx += base.draw_text(lx, ly, lbl, INK_DARK, scale=2, gap=2) + item_gap

    # Footer caption band (y = 368..399)
    base.fill_rect(1, 368, width - 1, height - 1, FOOTER_BG)
    base.fill_rect(1, 368, width - 1, 369, BORDER)
    base.draw_text(width // 2, 376, CAPTION, INK_DARK, scale=2, gap=1, align="center")

    # --- Render sweeping animation frames ---
    schedule = build_frame_schedule(t_max, target_frames=target_frames)
    frames: list[tuple[bytearray, int]] = []

    # Cache the vivid plot columns incrementally so we don't redraw columns 0..cur_dx from scratch!
    progressive = base.copy()
    painted_dx = 0

    for cursor_t, delay_cs in schedule:
        cur_x = t_to_x(cursor_t)
        cur_dx = max(0, min(pw - 1, cur_x - px0))
        cur_row = row_at_time(rows, cursor_t)

        # Paint newly swept vivid columns [painted_dx .. cur_dx] onto progressive canvas
        for dx in range(painted_dx, cur_dx + 1):
            x = px0 + dx
            ky = col_kv_y[dx]
            uy = col_used_y[dx]
            # Vivid Sandbox cap (top: py0 .. ky)
            if ky > py0:
                progressive.fill_rect(x, py0, x + 1, ky, SB_VIVID)
            # Vivid Tier-2 KV budget headroom (ky .. uy)
            if uy > ky:
                progressive.fill_rect(x, ky, x + 1, uy, KV_VIVID)
            # Vivid KV used fill (uy .. py1)
            if py1 > uy:
                progressive.fill_rect(x, uy, x + 1, py1, KV_MID)
            # Crisp 2px white moving partition line at y = ky
            progressive.fill_rect(x, max(py0, ky - 1), x + 1, min(py1, ky + 1), BG_WHITE)
            # Crisp 2px amber KV-used curve (connect from previous dx for steep drops!)
            if dx > 0:
                progressive.line(x - 1, col_used_y[dx - 1], x, uy, KV_USED_LINE, thickness=2)
                # Keep steep vertical partition transitions crisp white too
                if abs(col_kv_y[dx] - col_kv_y[dx - 1]) > 2:
                    progressive.line(x - 1, col_kv_y[dx - 1], x, ky, BG_WHITE, thickness=2)
            else:
                progressive.fill_rect(x, max(py0, uy - 1), x + 1, min(py1, uy + 1), KV_USED_LINE)
            # Re-stamp subtle dashed wave dividers when swept past them
            if x == x_w2_l or x == x_w2_r:
                progressive.vline_dashed(x, py0 + 2, py1 - 1, BG_WHITE, dash=4, gap=3)

        painted_dx = max(painted_dx, cur_dx + 1)

        # Copy progressive state and draw ephemeral HUD + sweeping cursor line + marker dots
        frame = progressive.copy()

        # Live HUD strip (y = 33..57)
        hud_y = 33
        hud_h = 24
        # Time readout pill
        frame.pill(px0, hud_y, px0 + 104, hud_y + hud_h, fill=FOOTER_BG, border=BORDER)
        frame.draw_text(px0 + 52, hud_y + 5, f"t={cursor_t:5.1f}s", INK_DARK, scale=2, gap=2, align="center")

        # Live breathing 20 GiB bar (102 px wide) right inside the HUD!
        bar_x0 = px0 + 113
        bar_w = 102
        bar_x1 = bar_x0 + bar_w
        sb_px = int(round(bar_w * cur_row.sb_cap_gib / POOL_GIB))
        frame.fill_rect(bar_x0, hud_y + 4, bar_x0 + sb_px, hud_y + hud_h - 4, SB_VIVID)
        frame.fill_rect(bar_x0 + sb_px, hud_y + 4, bar_x1, hud_y + hud_h - 4, KV_VIVID)
        if 1 < sb_px < bar_w - 1:
            frame.fill_rect(bar_x0 + sb_px - 1, hud_y + 4, bar_x0 + sb_px + 1, hud_y + hud_h - 4, BG_WHITE)
        frame.rect_outline(bar_x0 - 1, hud_y + 3, bar_x1 + 1, hud_y + hud_h - 3, SLATE_MID, 1)

        # Sandbox cap pill
        sb_x0 = bar_x1 + 9
        sb_x1 = sb_x0 + 152
        frame.pill(sb_x0, hud_y, sb_x1, hud_y + hud_h, fill=PILL_BLUE_BG, border=SB_BORDER_SOFT)
        frame.draw_text(
            (sb_x0 + sb_x1) // 2,
            hud_y + 5,
            f"SB: {cur_row.sb_cap_gib:4.1f} GiB",
            SB_DEEP,
            scale=2,
            gap=2,
            align="center",
        )

        # Tier-2 KV budget pill
        kv_x0 = sb_x1 + 7
        kv_x1 = kv_x0 + 148
        frame.pill(kv_x0, hud_y, kv_x1, hud_y + hud_h, fill=PILL_TEAL_BG, border=KV_BORDER_SOFT)
        frame.draw_text(
            (kv_x0 + kv_x1) // 2,
            hud_y + 5,
            f"KV: {cur_row.kv_target_gib:4.1f} GiB",
            KV_DEEP,
            scale=2,
            gap=2,
            align="center",
        )

        # KV used pill
        u_x0 = kv_x1 + 7
        u_x1 = px1
        frame.pill(u_x0, hud_y, u_x1, hud_y + hud_h, fill=AMBER_BG, border=AMBER_SOFT)
        frame.draw_text(
            (u_x0 + u_x1) // 2,
            hud_y + 5,
            f"Used: {cur_row.kv_used_gib:4.1f}G",
            AMBER_TEXT,
            scale=2,
            gap=2,
            align="center",
        )

        # Vertical sweeping time cursor + live intersection dots
        frame.fill_rect(cur_x, py0, min(px1, cur_x + 2), py1, CURSOR)
        ky_cur = col_kv_y[cur_dx]
        uy_cur = col_used_y[cur_dx]
        frame.circle(cur_x, ky_cur, 5, fill=BG_WHITE, border=CURSOR)
        frame.circle(cur_x, ky_cur, 2, fill=RED_DOT if WAVE2_START_S <= cursor_t <= WAVE2_END_S else SB_DEEP)
        frame.circle(cur_x, uy_cur, 4, fill=KV_USED_LINE, border=CURSOR)

        frames.append((frame.buf, delay_cs))

    n_bytes = write_gif89a(out_path, width, height, PALETTE, frames, loop_count=0)
    return {
        "out_path": str(out_path),
        "width": width,
        "height": height,
        "frames": len(frames),
        "bytes": n_bytes,
        "kb": round(n_bytes / 1024.0, 1),
        "trace_rows": len(rows),
        "elapsed_s": round(time.monotonic() - t0_wall, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate results/paper2_dgx_spark/ram_breathing.gif from DGX Spark trace")
    ap.add_argument("--trace", type=Path, default=DEFAULT_TRACE, help="Path to e3_m2m3_full_trace.csv")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output GIF path")
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--frames", type=int, default=76)
    args = ap.parse_args(argv)

    rep = render_breathing_gif(
        trace_path=args.trace,
        out_path=args.out,
        width=args.width,
        height=args.height,
        target_frames=args.frames,
    )
    print(
        f"Wrote {rep['out_path']} ({rep['width']}x{rep['height']}, "
        f"{rep['frames']} frames, {rep['kb']} KiB in {rep['elapsed_s']}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
