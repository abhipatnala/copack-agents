"""A small vector PDF writer with embedded TrueType fonts. Standard library only.

The figure scripts draw with this module, so the build needs no plotting
library. It needs no display. It writes lines, rectangles,
polygons, circles and text, in points (1/72 in), with the origin at the top
left. Text uses two fonts, regular and bold, embedded whole as ``FontFile2``.
The output has no date, so the same drawing gives the same bytes.

shortcut: each PDF embeds the two whole font files (about 1 MB before
compression); subset the glyphs if file size starts to matter.
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

FONT_ENV = "COPACK_FIGURE_FONT_DIR"
FONT_FILES = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf"}
_FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/TTF",
              "/usr/local/share/fonts", "/Library/Fonts")


class FontError(RuntimeError):
    """A needed font file is missing or cannot be read."""


def find_font(kind: str) -> Path:
    """The font file for ``regular`` or ``bold``. ``COPACK_FIGURE_FONT_DIR`` comes first."""
    name = FONT_FILES[kind]
    dirs = [os.environ[FONT_ENV]] if os.environ.get(FONT_ENV) else []
    for d in dirs + list(_FONT_DIRS):
        p = Path(d) / name
        if p.is_file():
            return p
    for root in ("/usr/share/fonts",):
        if Path(root).is_dir():
            hits = sorted(Path(root).rglob(name))
            if hits:
                return hits[0]
    raise FontError(f"font file {name} not found; install DejaVu fonts or set {FONT_ENV}")


@dataclass
class TrueType:
    """The parts of a TrueType file that a PDF simple font needs."""

    data: bytes
    ps_name: str
    units: int
    bbox: tuple[int, int, int, int]
    ascent: int
    descent: int
    cap_height: int
    widths: dict[int, int]  # code point -> advance width in font units

    @classmethod
    def read(cls, path: Path) -> "TrueType":
        data = path.read_bytes()
        if data[:4] not in (b"\x00\x01\x00\x00", b"true"):
            raise FontError(f"{path.name} is not a TrueType file")
        (num_tables,) = struct.unpack(">H", data[4:6])
        tables = {}
        for i in range(num_tables):
            tag, _, off, length = struct.unpack(">4sIII", data[12 + 16 * i: 28 + 16 * i])
            tables[tag.decode("latin-1")] = (off, length)

        def tab(tag: str) -> bytes:
            if tag not in tables:
                raise FontError(f"{path.name} has no {tag} table")
            off, length = tables[tag]
            return data[off: off + length]

        head = tab("head")
        units = struct.unpack(">H", head[18:20])[0]
        bbox = struct.unpack(">hhhh", head[36:44])
        hhea = tab("hhea")
        ascent, descent = struct.unpack(">hh", hhea[4:8])
        n_hmetrics = struct.unpack(">H", hhea[34:36])[0]
        hmtx = tab("hmtx")
        advances = [struct.unpack(">H", hmtx[4 * i: 4 * i + 2])[0] for i in range(n_hmetrics)]
        cap = ascent
        if "OS/2" in tables:
            os2 = tab("OS/2")
            if struct.unpack(">H", os2[0:2])[0] >= 2 and len(os2) >= 90:
                cap = struct.unpack(">h", os2[88:90])[0]
        cmap = _cmap4(tab("cmap"))
        widths = {cp: advances[min(g, n_hmetrics - 1)] for cp, g in cmap.items()}
        widths[-1] = advances[0]
        return cls(data, _ps_name(tab("name")) or path.stem, units, bbox, ascent, descent, cap, widths)

    def advance(self, ch: str) -> float:
        """Advance of one character in 1/1000 of the font size."""
        w = self.widths.get(ord(ch), self.widths[-1])
        return 1000.0 * w / self.units


def _cmap4(cmap: bytes) -> dict[int, int]:
    """Code point -> glyph id from the Windows Unicode (3, 1) format 4 subtable."""
    n = struct.unpack(">H", cmap[2:4])[0]
    for i in range(n):
        plat, enc, off = struct.unpack(">HHI", cmap[4 + 8 * i: 12 + 8 * i])
        if (plat, enc) == (3, 1) and struct.unpack(">H", cmap[off: off + 2])[0] == 4:
            sub = cmap[off:]
            seg2 = struct.unpack(">H", sub[6:8])[0]
            seg = seg2 // 2
            ends = struct.unpack(f">{seg}H", sub[14: 14 + seg2])
            starts = struct.unpack(f">{seg}H", sub[16 + seg2: 16 + 2 * seg2])
            deltas = struct.unpack(f">{seg}h", sub[16 + 2 * seg2: 16 + 3 * seg2])
            ro_pos = 16 + 3 * seg2
            ranges = struct.unpack(f">{seg}H", sub[ro_pos: ro_pos + seg2])
            out = {}
            for k in range(seg):
                for c in range(starts[k], min(ends[k], 0x24FF) + 1):
                    if c == 0xFFFF:
                        continue
                    if ranges[k] == 0:
                        g = (c + deltas[k]) & 0xFFFF
                    else:
                        p = ro_pos + 2 * k + ranges[k] + 2 * (c - starts[k])
                        g = struct.unpack(">H", sub[p: p + 2])[0]
                        if g:
                            g = (g + deltas[k]) & 0xFFFF
                    if g:
                        out[c] = g
            return out
    raise FontError("the font has no Windows Unicode format 4 cmap")


def _ps_name(name: bytes) -> str:
    count, string_off = struct.unpack(">HH", name[2:6])
    for i in range(count):
        plat, enc, _lang, nid, length, off = struct.unpack(">6H", name[6 + 12 * i: 18 + 12 * i])
        if nid != 6:
            continue
        raw = name[string_off + off: string_off + off + length]
        text = raw.decode("utf-16-be") if plat == 3 else raw.decode("latin-1")
        return "".join(ch for ch in text if ch.isalnum() or ch in "-_")
    return ""


_FONT_CACHE: dict[str, TrueType] = {}


def font(kind: str) -> TrueType:
    if kind not in _FONT_CACHE:
        _FONT_CACHE[kind] = TrueType.read(find_font(kind))
    return _FONT_CACHE[kind]


def _num(x: float) -> str:
    text = f"{x:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _rgb(colour: str) -> tuple[float, float, float]:
    c = colour.lstrip("#")
    return int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0


def luminance(colour: str) -> float:
    """Relative luminance (sRGB, as in WCAG). It is what a grey print keeps of a colour."""
    def lin(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(v) for v in _rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class Canvas:
    """One PDF page. Units are points, origin at the top left, y grows down."""

    def __init__(self, width_in: float, height_in: float) -> None:
        self.w = width_in * 72.0
        self.h = height_in * 72.0
        self.ops: list[str] = []
        self.svg: list[str] = []  # the same drawing as SVG, for a quick look in a browser
        self.used_fonts: set[str] = set()
        self.text_boxes: list[tuple[float, float, float, float, str]] = []  # (x0, y0, x1, y1, text)
        self._clip = 0

    def texts_outside_the_page(self, margin: float = 0.0) -> list[str]:
        """The texts whose box does not lie inside the page."""
        return [t for x0, y0, x1, y1, t in self.text_boxes
                if x0 < -margin or y0 < -margin or x1 > self.w + margin or y1 > self.h + margin]

    # -- state
    def _stroke(self, colour: str, width: float, dash: tuple[float, ...]) -> None:
        r, g, b = _rgb(colour)
        self.ops.append(f"{_num(r)} {_num(g)} {_num(b)} RG {_num(width)} w")
        self.ops.append("[" + " ".join(_num(d) for d in dash) + "] 0 d")

    def _fill(self, colour: str) -> None:
        r, g, b = _rgb(colour)
        self.ops.append(f"{_num(r)} {_num(g)} {_num(b)} rg")

    def _y(self, y: float) -> float:
        return self.h - y

    # -- shapes
    def line(self, x1: float, y1: float, x2: float, y2: float, colour: str = "#000000", width: float = 0.5,
             dash: tuple[float, ...] = ()) -> None:
        self.polyline([(x1, y1), (x2, y2)], colour, width, dash)

    @staticmethod
    def _svg_stroke(colour: str | None, width: float, dash: tuple[float, ...]) -> str:
        if not colour:
            return 'stroke="none"'
        da = f' stroke-dasharray="{",".join(_num(d) for d in dash)}"' if dash else ""
        return f'stroke="{colour}" stroke-width="{_num(width)}"{da}'

    def polyline(self, pts: list[tuple[float, float]], colour: str = "#000000", width: float = 0.5,
                 dash: tuple[float, ...] = ()) -> None:
        self._stroke(colour, width, dash)
        path = [f"{_num(pts[0][0])} {_num(self._y(pts[0][1]))} m"]
        path += [f"{_num(x)} {_num(self._y(y))} l" for x, y in pts[1:]]
        self.ops.append(" ".join(path) + " S")
        pts_s = " ".join(f"{_num(x)},{_num(y)}" for x, y in pts)
        self.svg.append(f'<polyline points="{pts_s}" fill="none" {self._svg_stroke(colour, width, dash)}/>')

    def rect(self, x: float, y: float, w: float, h: float, fill: str | None = None, stroke: str | None = None,
             width: float = 0.5, dash: tuple[float, ...] = ()) -> None:
        if fill is None and stroke is None:
            return
        if fill:
            self._fill(fill)
        if stroke:
            self._stroke(stroke, width, dash)
        op = "B" if fill and stroke else "f" if fill else "S"
        self.ops.append(f"{_num(x)} {_num(self._y(y + h))} {_num(w)} {_num(h)} re {op}")
        self.svg.append(f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}" '
                        f'fill="{fill or "none"}" {self._svg_stroke(stroke, width, dash)}/>')

    def polygon(self, pts: list[tuple[float, float]], fill: str | None = None, stroke: str | None = None,
                width: float = 0.5) -> None:
        if fill:
            self._fill(fill)
        if stroke:
            self._stroke(stroke, width, ())
        path = [f"{_num(pts[0][0])} {_num(self._y(pts[0][1]))} m"]
        path += [f"{_num(x)} {_num(self._y(y))} l" for x, y in pts[1:]]
        op = "b" if fill and stroke else "f" if fill else "s"
        self.ops.append(" ".join(path) + f" h {op}")
        pts_s = " ".join(f"{_num(x)},{_num(y)}" for x, y in pts)
        self.svg.append(f'<polygon points="{pts_s}" fill="{fill or "none"}" {self._svg_stroke(stroke, width, ())}/>')

    def hatch(self, x: float, y: float, w: float, h: float, colour: str, step: float = 2.5,
              width: float = 0.4) -> None:
        """Diagonal lines inside a rectangle, so a bar reads apart from its neighbour in grey."""
        if w <= 0 or h <= 0:
            return
        self.ops.append("q")
        self.ops.append(f"{_num(x)} {_num(self._y(y + h))} {_num(w)} {_num(h)} re W n")
        self._stroke(colour, width, ())
        k = -h
        segs, svg_segs = [], []
        while k < w:
            segs.append(f"{_num(x + k)} {_num(self._y(y + h))} m {_num(x + k + h)} {_num(self._y(y))} l")
            svg_segs.append(f"M{_num(x + k)} {_num(y + h)}L{_num(x + k + h)} {_num(y)}")
            k += step
        self.ops.append(" ".join(segs) + " S")
        self.ops.append("Q")
        self._clip += 1
        cid = f"c{self._clip}"
        self.svg.append(f'<clipPath id="{cid}"><rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" '
                        f'height="{_num(h)}"/></clipPath><path clip-path="url(#{cid})" d="{"".join(svg_segs)}" '
                        f'fill="none" {self._svg_stroke(colour, width, ())}/>')

    def marker(self, x: float, y: float, shape: str, colour: str, size: float = 2.4) -> None:
        """A point marker: ``circle``, ``square``, ``triangle`` or ``diamond``, filled, with a white edge."""
        s = size
        if shape == "square":
            pts = [(x - s, y - s), (x + s, y - s), (x + s, y + s), (x - s, y + s)]
        elif shape == "triangle":
            pts = [(x, y - 1.2 * s), (x + 1.1 * s, y + 0.8 * s), (x - 1.1 * s, y + 0.8 * s)]
        elif shape == "diamond":
            pts = [(x, y - 1.3 * s), (x + 1.3 * s, y), (x, y + 1.3 * s), (x - 1.3 * s, y)]
        else:
            pts = [(x + s * math.cos(2 * math.pi * k / 16), y + s * math.sin(2 * math.pi * k / 16)) for k in range(16)]
        self.polygon(pts, fill=colour, stroke="#FFFFFF", width=0.4)

    # -- text
    def text_width(self, text: str, size: float, bold: bool = False) -> float:
        f = font("bold" if bold else "regular")
        return sum(f.advance(ch) for ch in text) * size / 1000.0

    def text(self, x: float, y: float, text: str, size: float = 8.0, *, anchor: str = "start", bold: bool = False,
             colour: str = "#000000", rotate: float = 0.0) -> None:
        """Text with its baseline at y. ``anchor`` is start, middle or end. ``rotate`` is degrees anticlockwise."""
        try:
            raw = text.encode("cp1252")
        except UnicodeEncodeError:
            raise ValueError(f"figure text must be in the Windows-1252 set: {text!r}") from None
        kind = "bold" if bold else "regular"
        self.used_fonts.add(kind)
        wdt = self.text_width(text, size, bold)
        shift = {"start": 0.0, "middle": wdt / 2.0, "end": wdt}[anchor]
        a = math.radians(rotate)
        c, s = math.cos(a), math.sin(a)
        px, py = x - shift * c, self._y(y) - shift * s
        esc = raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
        r, g, b = _rgb(colour)
        fid = "F1" if kind == "regular" else "F2"
        self.ops.append(
            f"BT {_num(r)} {_num(g)} {_num(b)} rg /{fid} {_num(size)} Tf "
            f"{_num(c)} {_num(s)} {_num(-s)} {_num(c)} {_num(px)} {_num(py)} Tm ("
            + esc.decode("latin-1") + ") Tj ET"
        )
        # The box of the text on the page (top-left origin): the baseline from its start to its
        # end, and the same line one font size above it. A test keeps every box inside the page.
        sx, sy = x - shift * c, y + shift * s
        ex, ey = sx + wdt * c, sy - wdt * s
        ux, uy = -size * s, -size * c
        xs, ys = (sx, ex, sx + ux, ex + ux), (sy, ey, sy + uy, ey + uy)
        self.text_boxes.append((min(xs), min(ys), max(xs), max(ys), text))
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        rot = f' transform="rotate({_num(-rotate)} {_num(x)} {_num(y)})"' if rotate else ""
        svg_anchor = {"start": "start", "middle": "middle", "end": "end"}[anchor]
        self.svg.append(f'<text x="{_num(x)}" y="{_num(y)}" font-family="DejaVu Sans" font-size="{_num(size)}" '
                        f'font-weight="{"bold" if bold else "normal"}" fill="{colour}" '
                        f'text-anchor="{svg_anchor}"{rot}>{safe}</text>')

    # -- output
    def to_bytes(self) -> bytes:
        objs: list[bytes] = []

        def add(body: bytes) -> int:
            objs.append(body)
            return len(objs)

        def stream(extra: str, data: bytes) -> bytes:
            packed = zlib.compress(data, 9)
            return (f"<< /Length {len(packed)} /Filter /FlateDecode{extra} >>\nstream\n").encode() + packed + b"\nendstream"

        font_refs = {}
        for kind, fid in (("regular", "F1"), ("bold", "F2")):
            if kind not in self.used_fonts:
                continue
            f = font(kind)
            file_id = add(stream(f" /Length1 {len(f.data)}", f.data))
            scale = 1000.0 / f.units
            bbox = " ".join(str(round(v * scale)) for v in f.bbox)
            desc = add((f"<< /Type /FontDescriptor /FontName /{f.ps_name} /Flags 32 /FontBBox [{bbox}] "
                        f"/ItalicAngle 0 /Ascent {round(f.ascent * scale)} /Descent {round(f.descent * scale)} "
                        f"/CapHeight {round(f.cap_height * scale)} /StemV {120 if kind == 'bold' else 80} "
                        f"/FontFile2 {file_id} 0 R >>").encode())
            widths = []
            for code in range(32, 256):
                try:
                    ch = bytes([code]).decode("cp1252")
                except UnicodeDecodeError:
                    ch = "\x00"
                widths.append(str(round(f.advance(ch))))
            font_refs[fid] = add((f"<< /Type /Font /Subtype /TrueType /BaseFont /{f.ps_name} /FirstChar 32 "
                                  f"/LastChar 255 /Widths [{' '.join(widths)}] /Encoding /WinAnsiEncoding "
                                  f"/FontDescriptor {desc} 0 R >>").encode())
        content = add(stream("", "\n".join(self.ops).encode("latin-1")))
        fonts = " ".join(f"/{fid} {ref} 0 R" for fid, ref in font_refs.items())
        pages_id = len(objs) + 2
        page = add((f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {_num(self.w)} {_num(self.h)}] "
                    f"/Resources << /Font << {fonts} >> >> /Contents {content} 0 R >>").encode())
        add(f"<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>".encode())
        root = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
        out += f"trailer\n<< /Size {len(objs) + 1} /Root {root} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        return bytes(out)

    def to_svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_num(self.w)}pt" height="{_num(self.h)}pt" '
                f'viewBox="0 0 {_num(self.w)} {_num(self.h)}">\n<rect width="100%" height="100%" fill="#FFFFFF"/>\n'
                + "\n".join(self.svg) + "\n</svg>\n")

    def save(self, path: Path | str, *, svg: bool = False) -> None:
        """Write the PDF. With ``svg``, also write the same drawing as SVG beside it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())
        if svg:
            path.with_suffix(".svg").write_text(self.to_svg(), encoding="utf-8")
