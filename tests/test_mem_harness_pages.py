"""The whole-page check (for E-MEM-5).

The C guest's old check reads the tag at each end of a page. One changed byte
between the tags passes it. The whole-page check reads every byte. These tests
run the guest's own C code on the host, through tests/memtouch_host_test.c,
and the mock guest that keeps the same pages.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks import guest_pages as gp
from benchmarks import mem_modes

REPO = Path(__file__).resolve().parent.parent
_BUILD: tempfile.TemporaryDirectory[str] | None = None
_DRIVER: Path | None = None


def setUpModule() -> None:
    """Build the host driver once, with the flags of the Makefile."""
    global _BUILD, _DRIVER
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        return
    _BUILD = tempfile.TemporaryDirectory(prefix="memtouch-host-")
    out = Path(_BUILD.name) / "memtouch_host_test"
    subprocess.run(
        [cc, "-O2", "-Wall", "-Wextra", "-Werror", "-std=c11", "-o", str(out),
         str(REPO / "tests" / "memtouch_host_test.c")],
        check=True, capture_output=True, text=True,
    )
    _DRIVER = out


def tearDownModule() -> None:
    if _BUILD is not None:
        _BUILD.cleanup()


def guest(*commands: str) -> list[str]:
    """Run the commands through the C guest's code; one reply line for each."""
    assert _DRIVER is not None
    res = subprocess.run([str(_DRIVER)], input="\n".join(commands) + "\n",
                         capture_output=True, text=True, check=True, timeout=60)
    lines = res.stdout.splitlines()
    assert len(lines) == len(commands), (commands, lines)
    return lines


@unittest.skipIf(shutil.which("gcc") is None and shutil.which("cc") is None, "no C compiler on this host")
class CGuestWholePageTest(unittest.TestCase):
    SETUP = ("ALLOC 2 0", "SET_AGENT 7", "TOUCH 0.5 uniform 10003 0")

    def test_one_flipped_byte_passes_the_tag_check_and_fails_the_whole_page_check(self) -> None:
        dirty = int(guest(*self.SETUP, "FIRSTDIRTY")[-1].split()[1])
        self.assertGreaterEqual(dirty, 0)
        for off in (gp.TAG, 1000, gp.HALF, 3000, gp.PAGE - gp.TAG - 1):
            with self.subTest(offset=off):
                out = guest(*self.SETUP, "VERIFY_PAGES_DIRTY", "VERIFY_PAGES", f"FLIP {dirty} {off}",
                            "VERIFY_DIRTY", "VERIFY", "VERIFY_PAGES_DIRTY", "VERIFY_PAGES")
                before_dirty, before_all, flipped, tag_dirty, tag_all, whole_dirty, whole_all = out[3:]
                self.assertRegex(before_dirty, r"^OK 110 110 7 [0-9a-f]{16}$")
                self.assertRegex(before_all, r"^OK 512 110 7 [0-9a-f]{16}$")
                self.assertEqual(flipped, "FLIPPED")
                # The tag check passes the page ...
                self.assertEqual(tag_dirty, "OK 110 110 7")
                self.assertEqual(tag_all, "OK 512 110 7")
                # ... and the whole-page check names it.
                self.assertEqual(whole_dirty, f"FAIL {dirty}")
                self.assertEqual(whole_all, f"FAIL {dirty}")

    def test_a_flipped_byte_of_a_page_never_written_fails_the_full_check_only(self) -> None:
        out = guest("ALLOC 2 0", "SET_AGENT 7", "TOUCH 0.01 seq 5 0", "FLIP 400 1234",
                    "VERIFY", "VERIFY_PAGES_DIRTY", "VERIFY_PAGES")
        self.assertEqual(out[4], "OK 512 3 7")  # the tag check passes it
        self.assertRegex(out[5], r"^OK 3 3 7 [0-9a-f]{16}$")  # the dirty pages are whole
        self.assertEqual(out[6], "FAIL 400")

    def test_a_flipped_tag_byte_fails_both_checks(self) -> None:
        dirty = int(guest(*self.SETUP, "FIRSTDIRTY")[-1].split()[1])
        out = guest(*self.SETUP, f"FLIP {dirty} 3", "VERIFY_DIRTY", "VERIFY_PAGES_DIRTY")
        self.assertEqual(out[-2:], [f"FAIL {dirty}", f"FAIL {dirty}"])

    def test_the_sum_follows_the_content(self) -> None:
        """The same state gives the same sum; another state gives another sum."""
        one = guest(*self.SETUP, "VERIFY_PAGES_DIRTY")[-1]
        two = guest(*self.SETUP, "VERIFY_PAGES_DIRTY", "VERIFY_PAGES_DIRTY")
        self.assertEqual([one, one], two[-2:])
        later = guest(*self.SETUP, "TOUCH 0.5 uniform 10003 0", "VERIFY_PAGES_DIRTY")[-1]
        self.assertRegex(later, r"^OK 110 110 7 [0-9a-f]{16}$")  # the same pages, written again
        self.assertNotEqual(one.split()[4], later.split()[4])
        other_agent = guest("ALLOC 2 0", "SET_AGENT 8", "TOUCH 0.5 uniform 10003 0", "VERIFY_PAGES_DIRTY")[-1]
        self.assertNotEqual(one.split()[4], other_agent.split()[4])

    def test_the_check_before_alloc_is_refused(self) -> None:
        self.assertEqual(guest("VERIFY_PAGES"), ["ERR no_alloc"])

    def test_the_python_page_is_the_c_guests_page(self) -> None:
        """Golden pages (generation 1, agent 0) and written pages, byte for byte."""
        dirty = int(guest(*self.SETUP, "FIRSTDIRTY")[-1].split()[1])
        out = guest(*self.SETUP, "DUMP 300", f"DUMP {dirty}", "TOUCH 0.5 uniform 10003 0", f"DUMP {dirty}",
                    "VERIFY_PAGES_DIRTY")
        self.assertEqual(bytes.fromhex(out[3]), gp.c_page(7, 300, 1))
        self.assertEqual(bytes.fromhex(out[3]), gp.c_page(0, 300, 1))  # golden: no agent in it
        self.assertEqual(bytes.fromhex(out[4]), gp.c_page(7, dirty, 2))
        self.assertEqual(bytes.fromhex(out[6]), gp.c_page(7, dirty, 3))
        self.assertEqual(len(gp.c_page(7, dirty, 3)), gp.PAGE)

    def test_the_python_sum_is_the_c_guests_sum(self) -> None:
        out = guest("ALLOC 2 0", "SET_AGENT 7", "TOUCH 0.01 seq 5 0", "VERIFY_PAGES_DIRTY")
        total = 0
        for idx in (5, 6, 7):  # "seq 5": the three pages from index 5
            total = gp.page_sum(total, idx, gp.c_page(7, idx, 2))
        self.assertEqual(out[-1], f"OK 3 3 7 {total:016x}")


class MockGuestWholePageTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="page-guest-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.delta = self.dir / "mem.delta"
        self.guest = gp.PageGuest(7, self.delta)
        self.guest.handle("TOUCH 8.0 uniform 11 0")
        self.guest.save(self.dir, self.delta, self.dir / "dirty.bm")
        self.pages = sorted(self.guest.page_gen)

    def flip(self, idx: int, off: int) -> None:
        with self.delta.open("r+b") as f:
            f.seek(idx * gp.PAGE + off)
            byte = f.read(1)[0]
            f.seek(idx * gp.PAGE + off)
            f.write(bytes([byte ^ 0x01]))

    def test_the_mock_guest_catches_one_flipped_byte_that_the_tag_check_passes(self) -> None:
        n = len(self.pages)
        self.assertRegex(self.guest.handle("VERIFY_PAGES_DIRTY"), rf"^OK {n} {n} 7 [0-9a-f]{{16}}$")
        victim = self.pages[len(self.pages) // 2]
        self.flip(victim, 1000)
        self.assertEqual(self.guest.handle("VERIFY_DIRTY"), f"OK {n} {n} 7")  # the tag check passes it
        self.assertEqual(self.guest.tag_bad_page(), -1)
        self.assertEqual(self.guest.handle("VERIFY_PAGES_DIRTY"), f"FAIL {victim}")
        self.assertEqual(self.guest.handle("VERIFY_PAGES"), f"FAIL {victim}")

    def test_a_flipped_tag_byte_fails_both_checks(self) -> None:
        victim = self.pages[0]
        self.flip(victim, gp.PAGE - 1)
        self.assertEqual(self.guest.handle("VERIFY_DIRTY"), f"FAIL {victim}")
        self.assertEqual(self.guest.handle("VERIFY_PAGES_DIRTY"), f"FAIL {victim}")

    def test_a_snapshot_is_read_back_whole_and_the_sum_names_the_state(self) -> None:
        first = self.guest.handle("VERIFY_PAGES_DIRTY")
        loaded = gp.PageGuest.adopt(mem_modes.MockGuest.load(self.dir, self.delta), in_ram=False)
        self.assertEqual(loaded.handle("VERIFY_PAGES_DIRTY"), first)
        loaded.handle("TOUCH 8.0 uniform 11 0")  # the same pages again: another state
        second = loaded.handle("VERIFY_PAGES_DIRTY")
        self.assertTrue(second.startswith("OK"))
        self.assertNotEqual(second.split()[4], first.split()[4])

    def test_a_save_can_be_stopped_at_a_step(self) -> None:
        self.guest.handle("TOUCH 8.0 uniform 11 0")  # every page again: all are overwrites
        steps = self.guest.freeze_steps()
        self.assertEqual(steps, len(self.pages) + 2)

        def stop(place: str, n: int) -> None:
            if (place, n) == ("freeze", 3):
                raise RuntimeError("stopped")

        self.guest.at_step = stop
        with self.assertRaises(RuntimeError):
            self.guest.save(self.dir, self.delta, self.dir / "dirty.bm")
        # Three pages are new in the file and the table is the old one: the old
        # table's whole-page check names the first of them. The tag check does too,
        # because a page of another generation has another tag.
        old = gp.PageGuest.adopt(mem_modes.MockGuest.load(self.dir, self.delta), in_ram=False)
        self.assertEqual(old.handle("VERIFY_PAGES_DIRTY"), f"FAIL {self.pages[0]}")


class DefaultGuestTest(unittest.TestCase):
    def test_the_plain_mock_guest_is_as_it_was(self) -> None:
        """The harness's own mock guest does not know the new commands and keeps its pages."""
        plain = mem_modes.MockGuest(7)
        plain.handle("TOUCH 8.0 uniform 11 0")
        self.assertEqual(plain.handle("VERIFY_PAGES_DIRTY"), "OK")
        self.assertEqual(len(mem_modes.MockGuest.page_bytes(7, 3, 1)), gp.PAGE)
        self.assertNotEqual(mem_modes.MockGuest.page_bytes(7, 3, 1), gp.PageGuest.page_bytes(7, 3, 1))


if __name__ == "__main__":
    unittest.main()
