"""The C guest's page, in Python, and a mock guest that keeps such pages.

The C guest (csrc/memtouch_vsock.c) fills each 4 KiB page from three numbers:
the agent, the page index and the page's generation. `c_page` gives the same
4096 bytes. A test builds the guest's own code for the host and compares.

The guest has two checks of its pages:
  - the tag check (VERIFY, VERIFY_DIRTY): the 40-byte tag at each end of a page;
  - the whole-page check (VERIFY_PAGES, VERIFY_PAGES_DIRTY): every byte, and a
    sum of every byte checked.
A byte that changes between the two tags passes the first and fails the second.
`PageGuest` has both, so the difference can be shown without a VM.
"""

from __future__ import annotations

import functools
import json
import struct
from pathlib import Path
from typing import Callable

from benchmarks.firecracker import mem_modes

PAGE = 4096
TAG = 40  # bytes of the tag at each end of a page: five 64-bit numbers
HALF = PAGE // 2
MAGIC = 0x434F4C4F43504732
_M64 = (1 << 64) - 1
_CODE = b"def agent_step(ctx, tool_out): return parse_ast(ctx.state, tool_out)\n"


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def _xorshift64(x: int) -> int:
    x ^= (x << 13) & _M64
    x ^= x >> 7
    x ^= (x << 17) & _M64
    return x


def page_tag(agent: int, idx: int, gen: int) -> bytes:
    """The tag at each end of the page. Generation 1 is the golden content,
    which every agent shares, so its tag carries agent 0."""
    aid = 0 if gen == 1 else agent
    cksum = _splitmix64(aid ^ _splitmix64(idx ^ _splitmix64(gen ^ MAGIC)))
    return struct.pack("<5Q", MAGIC, aid, idx, gen, cksum)


@functools.lru_cache(maxsize=4096)
def c_page(agent: int, idx: int, gen: int) -> bytes:
    """Every byte of the C guest's page (agent, idx, gen)."""
    tag = page_tag(agent, idx, gen)
    aid = 0 if gen == 1 else agent
    text = (_CODE * (HALF // len(_CODE) + 1))[: HALF - TAG]
    state = _splitmix64((((aid + 1) * 1315423911) ^ (idx + 7) ^ (gen * 2654435761)) & _M64) or 1
    words = []
    for _ in range((HALF - TAG) // 8):
        state = _xorshift64(state)
        words.append(state)
    return tag + text + struct.pack(f"<{len(words)}Q", *words) + tag


def page_sum(total: int, idx: int, page: bytes) -> int:
    """The guest's running sum, taken on by one page: its index, then its 512 words."""
    total = _splitmix64(total ^ idx)
    for word in struct.unpack(f"<{PAGE // 8}Q", page):
        total = _splitmix64(total ^ word)
    return total


class PageGuest(mem_modes.MockGuest):
    """The mock guest with the C guest's pages and the C guest's two checks.

    VERIFY_DIRTY reads the two tags of each written page, as the C guest's does.
    VERIFY_PAGES and VERIFY_PAGES_DIRTY compare every byte and reply with the
    sum. A written page of the mock has a generation of 1 or more; the C guest
    keeps 1 for the golden content, so the mock's generation g is the C page's
    generation g + 1.

    The save goes one step at a time: each page in RAM is written in place,
    then the bitmap, then the guest's own table. The check reads one page of
    the delta file at a time. `at_step(place, n)` is called before step `n` of
    a save ("freeze") and before read `n` of a check ("read"). What it raises
    stops the save or the check there, with the earlier steps done.
    """

    at_step: Callable[[str, int], None] | None = None

    @staticmethod
    def page_bytes(numeric_id: int, idx: int, gen: int) -> bytes:
        return c_page(numeric_id, idx, gen + 1)

    @classmethod
    def adopt(cls, guest: mem_modes.MockGuest, in_ram: bool) -> "PageGuest":
        """A page guest with the tables of `guest`. With in_ram, every written
        page counts as in RAM (a running VM), so the next save writes them all
        as C pages. Without, the pages are read from the delta file."""
        new = cls(guest.numeric_id, guest.delta_path)
        new.gen, new.entries, new.mut = guest.gen, guest.entries, guest.mut
        new.page_gen = dict(guest.page_gen)
        new.ram_pages = set(new.page_gen) if in_ram else set()
        return new

    def _step(self, place: str, n: int) -> None:
        if self.at_step is not None:
            self.at_step(place, n)

    def _read_pages(self) -> list[tuple[int, bytes, bytes]]:
        """(index, the bytes the guest has, the bytes its table asks for) of every
        written page, in index order. A page in RAM has what it must have."""
        out = []
        has_file = self.delta_path is not None and self.delta_path.exists()
        f = self.delta_path.open("rb") if has_file else None  # type: ignore[union-attr]
        reads = 0
        try:
            for idx in sorted(self.page_gen):
                want = self.page_bytes(self.numeric_id, idx, self.page_gen[idx])
                got = want
                if idx not in self.ram_pages:
                    self._step("read", reads)
                    reads += 1
                    got = b""
                    if f is not None:
                        f.seek(idx * PAGE)
                        got = f.read(PAGE)
                out.append((idx, got, want))
        finally:
            if f is not None:
                f.close()
        return out

    def tag_bad_page(self) -> int:
        """The tag check: index of the first page with a wrong tag, or -1."""
        for idx, got, want in self._read_pages():
            if got[:TAG] != want[:TAG] or got[-TAG:] != want[-TAG:] or len(got) != PAGE:
                return idx
        return -1

    def whole_check(self) -> tuple[int, int]:
        """The whole-page check: (index of the first page with a wrong byte or
        -1, the sum of every byte checked)."""
        total = 0
        for idx, got, want in self._read_pages():
            if got != want:
                return idx, 0
            total = page_sum(total, idx, got)
        return -1, total

    def bad_page(self) -> int:
        return self.whole_check()[0]

    def handle(self, cmd: str) -> str:
        if cmd in ("VERIFY_PAGES", "VERIFY_PAGES_DIRTY"):
            bad, total = self.whole_check()
            if bad >= 0:
                return f"FAIL {bad}"
            checked = mem_modes.MOCK_PAGES if cmd == "VERIFY_PAGES" else len(self.page_gen)
            return f"OK {checked} {len(self.page_gen)} {self.numeric_id} {total:016x}"
        if cmd == "VERIFY_DIRTY":
            bad = self.tag_bad_page()
            if bad >= 0:
                return f"FAIL {bad}"
            return f"OK {len(self.page_gen)} {len(self.page_gen)} {self.numeric_id}"
        return super().handle(cmd)

    def save(self, snap_dir: Path, delta_path: Path, bitmap_path: Path) -> int:
        """`MockGuest.save`, one step at a time (see the class). Returns the bytes written."""
        step = 0
        with delta_path.open("r+b" if delta_path.exists() else "w+b") as f:
            for idx in sorted(self.ram_pages):
                self._step("freeze", step)
                step += 1
                f.seek(idx * PAGE)
                f.write(self.page_bytes(self.numeric_id, idx, self.page_gen[idx]))
        self._step("freeze", step)  # then the bitmap
        bitmap = bytearray((mem_modes.MOCK_PAGES + 7) // 8)
        for idx in self.page_gen:
            bitmap[idx // 8] |= 1 << (idx % 8)
        bitmap_path.write_bytes(bytes(bitmap))
        self._step("freeze", step + 1)  # then the guest's own table
        meta = {
            "numeric_id": self.numeric_id, "gen": self.gen, "entries": self.entries,
            "mut": self.mut, "page_gen": {str(k): v for k, v in self.page_gen.items()},
        }
        (snap_dir / mem_modes.MOCK_META).write_text(json.dumps(meta), encoding="utf-8")
        written = len(self.ram_pages) * PAGE
        self.ram_pages.clear()
        return written

    def freeze_steps(self) -> int:
        """Steps of the next save: one for each page in RAM, the bitmap, the table."""
        return len(self.ram_pages) + 2
