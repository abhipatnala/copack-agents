"""Check that every font of a PDF is embedded. Standard library only.

This module reads the file itself, so the check needs no PDF tool (pdffonts,
qpdf, ghostscript). It does not trust the writer: it finds the objects by
their ``N 0 obj`` markers, follows each font's descriptor to its font file
stream, inflates the stream and checks the font file's own header.

Run: python3 -m analysis.pdfcheck FILE.pdf ...   (prints one line per font)
"""

from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path

_OBJ = re.compile(rb"(\d+) 0 obj\s*(.*?)\s*endobj", re.S)
_REF = rb"(\d+) 0 R"


def objects(data: bytes) -> dict[int, bytes]:
    return {int(m.group(1)): m.group(2) for m in _OBJ.finditer(data)}


def _stream(body: bytes) -> bytes:
    m = re.search(rb"stream\r?\n(.*)\r?\nendstream", body, re.S)
    if not m:
        raise ValueError("object has no stream")
    raw = m.group(1)
    length = re.search(rb"/Length (\d+)", body)
    if length:
        raw = raw[: int(length.group(1))]
    return zlib.decompress(raw) if b"/FlateDecode" in body.split(b"stream", 1)[0] else raw


def fonts(path: Path | str) -> list[dict[str, object]]:
    """One entry per font object: name, type, embedded (bool), file kind and size."""
    data = Path(path).read_bytes()
    if not data.startswith(b"%PDF-"):
        raise ValueError(f"{path}: not a PDF file")
    objs = objects(data)
    out = []
    for num, body in sorted(objs.items()):
        head = body.split(b"stream", 1)[0]
        if not re.search(rb"/Type\s*/Font\b", head):
            continue
        name = re.search(rb"/BaseFont\s*/([^\s/<>\[\]]+)", head)
        sub = re.search(rb"/Subtype\s*/(\w+)", head)
        entry: dict[str, object] = {"object": num, "name": name.group(1).decode() if name else "?",
                                    "subtype": sub.group(1).decode() if sub else "?", "embedded": False,
                                    "file": "", "bytes": 0}
        desc = re.search(rb"/FontDescriptor\s+" + _REF, head)
        if desc:
            dbody = objs.get(int(desc.group(1)), b"")
            ff = re.search(rb"/(FontFile2|FontFile3|FontFile)\s+" + _REF, dbody)
            if ff:
                fbody = objs.get(int(ff.group(2)), b"")
                font_bytes = _stream(fbody)
                length1 = re.search(rb"/Length1 (\d+)", fbody)
                ok_head = font_bytes[:4] in (b"\x00\x01\x00\x00", b"true", b"OTTO") or ff.group(1) != b"FontFile2"
                ok_len = length1 is None or int(length1.group(1)) == len(font_bytes)
                entry.update(embedded=bool(font_bytes) and ok_head and ok_len, file=ff.group(1).decode(),
                             bytes=len(font_bytes))
        out.append(entry)
    return out


def all_embedded(path: Path | str) -> bool:
    found = fonts(path)
    return bool(found) and all(f["embedded"] for f in found)


def main(argv: list[str]) -> int:
    bad = 0
    for p in argv:
        found = fonts(p)
        if not found:
            print(f"{p}: no font")
        for f in found:
            print(f"{Path(p).name}: {f['name']} {f['subtype']} embedded={'yes' if f['embedded'] else 'NO'} "
                  f"{f['file']} {f['bytes']} bytes")
            bad += not f["embedded"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
