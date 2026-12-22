"""The C guest's commands that tell which state a wake gave back (E3).

MARK and READMARK, the effect request to the host, and the count of physical
frames. The tests run the guest's own C code on the host, through
tests/memtouch_host_test.c. No VM runs here: a folder stands in for the
guest's tmpfs, a file for its pagemap, and the driver's SNAP and ROLLBACK for a
snapshot and a wake from it. The host's side is the real one
(benchmarks/e3_effects.py, and the coordinator's `vsock_rpc`).
"""

from __future__ import annotations

import contextlib
import os
import resource
import shutil
import threading
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import BinaryIO, Iterator

from benchmarks import e3_effects as fx
from copack_agents.fc_coordinator import vsock_rpc

REPO = Path(__file__).resolve().parent.parent
BASE_REPLIES = REPO / "tests" / "data" / "memtouch_base_replies.tsv"
PORT = 5252
NO_CC = shutil.which("gcc") is None and shutil.which("cc") is None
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


def guest_env(mark_dir: Path | None, wait_ms: int = 300) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMTOUCH_")}
    env["MEMTOUCH_EFFECT_WAIT_MS"] = str(wait_ms)
    if mark_dir is not None:
        env["MEMTOUCH_MARK_DIR"] = str(mark_dir)
    return env


def guest(commands: list[str], mark_dir: Path | None = None, file_limit: int | None = None) -> list[str]:
    """Run the commands through the C guest's code, one process for all. Every line that came back.
    file_limit: the largest file that the guest may write (RLIMIT_FSIZE), to make a write fail."""
    assert _DRIVER is not None

    def limit() -> None:
        if file_limit is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))

    # Python ignores SIGXFSZ, and the guest keeps that, so a write past the limit fails with EFBIG.
    res = subprocess.run([str(_DRIVER)], input="\n".join(commands) + "\n", env=guest_env(mark_dir),
                         capture_output=True, text=True, check=True, timeout=60, preexec_fn=limit,
                         restore_signals=False)
    return res.stdout.splitlines()


class GuestCase(unittest.TestCase):
    """A folder for the mark file. `self.tmpfs` stands in for the guest's tmpfs:
    it exists, and the folder e3 in it does not."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="e3-guest-")
        self.addCleanup(tmp.cleanup)
        self.tmpfs = Path(tmp.name)
        self.mark_dir = self.tmpfs / "e3"
        self.mark_file = self.mark_dir / "mark"


class ServedGuestCase(GuestCase):
    """The C guest behind a socket that answers as Firecracker's vsock socket does."""

    def setUp(self) -> None:
        super().setUp()
        assert _DRIVER is not None
        self.sock_path = self.tmpfs / "v.sock"
        self.proc = subprocess.Popen([str(_DRIVER), "--serve", str(self.sock_path)], env=guest_env(self.mark_dir),
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop)
        assert self.proc.stdout is not None
        self.assertEqual(self.proc.stdout.readline(), "READY\n")
        self.log = fx.EffectLog(self.tmpfs / "effects.jsonl")
        self.addCleanup(self.log.close)

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.communicate(timeout=10)

    def rpc(self, cmd: str) -> str:
        """One command with the coordinator's own client: the host answers no request."""
        return vsock_rpc(self.sock_path, PORT, cmd, timeout_s=10.0)

    def effect(self, cmd: str, log: fx.EffectLog | None = None) -> str:
        return fx.effect_rpc(self.sock_path, PORT, cmd, log or self.log, timeout_s=10.0)

    @contextlib.contextmanager
    def raw(self, cmd: str) -> Iterator[BinaryIO]:
        """A connection after the handshake and the command, for a host that the
        test plays by hand. The stand-in serves one connection at a time, so
        the test hangs up before its next call."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(10.0)
            sock.connect(str(self.sock_path))
            with sock.makefile("rwb") as f:
                f.write(f"CONNECT {PORT}\n{cmd}\n".encode())
                f.flush()
                self.assertEqual(f.readline(), f"OK {PORT}\n".encode())
                yield f


@unittest.skipIf(NO_CC, "no C compiler on this host")
class OldCommandsTest(GuestCase):
    """The replies of the guest at the base commit were recorded from its code
    (tests/data/memtouch_base_replies.tsv). Each old command answers the same bytes.

    Two stated exceptions, not in the recorded lines. No harness sends either.
    1. A line of more than 1,023 bytes. The old guest ran its tail as a command;
       the guest now drops the whole line (OldCommandsOverTheSocketTest).
    2. A line that crosses the end of the 1,023 bytes after a line with a NUL
       byte, also a short one. The old guest ran its rest as a command; the guest
       now drops it whole (the test of the overlong line after a NUL line)."""

    def recorded(self) -> list[tuple[str, str]]:
        rows = [line.split("\t") for line in BASE_REPLIES.read_text(encoding="ascii").splitlines()]
        self.assertGreater(len(rows), 60)
        return [(cmd, reply) for cmd, reply in rows]

    def test_every_old_command_answers_as_recorded(self) -> None:
        rows = self.recorded()
        got = guest([cmd for cmd, _ in rows])
        self.assertEqual(got, [reply for _, reply in rows])

    def test_the_replies_are_the_same_after_the_new_commands(self) -> None:
        """A mark in the guest, and each new command sent first, change no old reply."""
        rows = self.recorded()
        before = ["MARK a7 3", "EFFECT a7 3", "READMARK", "EFFECTS", "FRAMES"]
        got = guest(before + [cmd for cmd, _ in rows], self.mark_dir)
        self.assertEqual(got[:2], ["OK a7 3", "EFFECT_REQ a7 3 -"])
        self.assertEqual(got[-len(rows):], [reply for _, reply in rows])

    def test_rng_gives_32_hex_digits(self) -> None:
        self.assertRegex(guest(["RNG"])[0], r"^RNG [0-9a-f]{32}$")


@unittest.skipIf(NO_CC, "no C compiler on this host")
class OldCommandsOverTheSocketTest(ServedGuestCase):
    def test_every_old_command_answers_as_recorded_over_the_socket(self) -> None:
        rows = [line.split("\t") for line in BASE_REPLIES.read_text(encoding="ascii").splitlines()]
        for cmd, reply in rows:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.rpc(cmd), reply)

    def send(self, data: bytes) -> bytes:
        """Send data, half-close, and read all that the guest wrote."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(10.0)
            sock.connect(str(self.sock_path))
            sock.sendall(f"CONNECT {PORT}\n".encode() + data)
            sock.shutdown(socket.SHUT_WR)
            out = b""
            while chunk := sock.recv(65536):
                out += chunk
        self.assertTrue(out.startswith(f"OK {PORT}\n".encode()), out)
        return out[len(f"OK {PORT}\n"):]

    def test_the_stated_exception_a_line_of_more_than_1023_bytes_is_dropped_whole(self) -> None:
        """The old guest answered PONG to "Z" * 1023 + "PING": it ran the tail. Now the whole line goes."""
        for size in (1023, 1024, 3000, 5000):
            with self.subTest(size=size):
                self.assertEqual(self.send(b"Z" * size + b"PING\nPING\n"), b"PONG\n")
        # A line of 1,022 bytes and its newline still fits, and is answered as before.
        self.assertEqual(self.send(b"Z" * 1022 + b"\nPING\n"), b"ERR unknown\nPONG\n")
        # Two long lines in a row, and a long line that ends the connection.
        self.assertEqual(self.send(b"A" * 2000 + b"\n" + b"B" * 2000 + b"\nSTATS\n"),
                         b"STATS pages=0 ever_dirty=0 gen=1 agent=0\n")
        self.assertEqual(self.send(b"A" * 2000), b"")
        self.assertEqual(self.rpc("PING"), "PONG")

    def test_an_overlong_line_after_a_line_with_a_nul_byte_is_dropped_whole(self) -> None:
        """The guest does not see the newline behind a NUL byte, so the
        buffer fills inside the second line. The tail of that line ran as a command."""
        path = str(self.mark_file)
        out = self.send(b"\0\n" + b"A" * 1021 + b"MARK a 9\nREADMARK\n")
        self.assertEqual(out, f"OK - - - - - {path}\n".encode())
        self.assertFalse(self.mark_file.exists())
        out = self.send(b"\0\n" + b"A" * 3000 + b"EFFECT a 1\nPING\n")
        self.assertEqual(out, b"PONG\n")
        # A full buffer that ends at a newline ends at a line end: the next line is served.
        self.assertEqual(self.send(b"\0\n" + b"A" * 1020 + b"\nPING\n"), b"PONG\n")
        self.assertEqual(self.send(b"\0" + b"A" * 1021 + b"\nPING\n"), b"PONG\n")
        # The line that crosses the end of the 1,023 bytes is short
        # (528 bytes). It is dropped whole; the guest of 37ce9b9 answered PONG to its rest.
        self.assertEqual(self.send(b"\0" + b"B" * 498 + b"\n" + b"A" * 523 + b"PING\n"), b"")

    def test_a_short_line_with_no_newline_gets_no_reply_and_no_hang(self) -> None:
        """The stand-in read a short line with no newline for ever."""
        for data in (b"PING", b"MARK a 1", b"EFFECT a 1", b"SNAP"):
            with self.subTest(data=data):
                self.assertEqual(self.send(data), b"")
        self.assertEqual(self.rpc("PING"), "PONG")


@unittest.skipIf(NO_CC, "no C compiler on this host")
class MarkTest(GuestCase):
    def test_a_mark_is_in_the_variable_and_in_the_file(self) -> None:
        out = guest(["READMARK", "MARK a7 3", "READMARK", "MARK a7 4", "READMARK", "MARK 17 0", "READMARK"],
                    self.mark_dir)
        path = str(self.mark_file)
        self.assertEqual(out, [
            f"OK - - - - - {path}",
            "OK a7 3", f"OK a7 3 a7 3 5 {path}",
            "OK a7 4", f"OK a7 4 a7 4 5 {path}",
            "OK 17 0", f"OK 17 0 17 0 5 {path}",
        ])
        self.assertEqual(self.mark_file.read_bytes(), b"17 0\n")

    def test_the_widest_mark_passes(self) -> None:
        agent, n = "A" + "z9_.-" * 6, 2 ** 64 - 1
        out = guest([f"MARK {agent} {n}", "READMARK"], self.mark_dir)
        self.assertEqual(out, [f"OK {agent} {n}", f"OK {agent} {n} {agent} {n} 53 {self.mark_file}"])
        self.assertEqual(self.mark_file.read_bytes(), f"{agent} {n}\n".encode())

    def test_a_bad_mark_is_refused_and_changes_nothing(self) -> None:
        bad = ["MARK ", "MARK a7", "MARK a7 x", "MARK a7 -1", "MARK a7 +1", "MARK a7 1.5", "MARK a7 01",
               "MARK a7 1 2", "MARK a7 18446744073709551616", "MARK -a 1", "MARK a/b 1", "MARK a:b 1",
               "MARK " + "x" * 32 + " 1", "MARK a7\t1", "MARK  1"]
        out = guest(["MARK a7 3"] + bad + ["READMARK"], self.mark_dir)
        self.assertEqual(out[1:-1], ["ERR bad_mark"] * len(bad))
        self.assertEqual(out[-1], f"OK a7 3 a7 3 5 {self.mark_file}")
        self.assertEqual(self.mark_file.read_bytes(), b"a7 3\n")
        # No space after the word: no such command, as with the old ones. READMARK takes no word.
        self.assertEqual(guest(["MARK", "MARKS", "READMARK now", "mark a7 1"], self.mark_dir), ["ERR unknown"] * 4)

    def test_a_long_folder_path_works(self) -> None:
        """A path of 128 bytes or more failed with ENAMETOOLONG; the folder of a host test can be that long."""
        deep = self.tmpfs / ("d" * 120) / ("e" * 120)
        deep.mkdir(parents=True)
        mark_dir = deep / "e3"
        out = guest(["MARK a7 3", "READMARK", "SNAP", "MARK a7 4", "ROLLBACK", "READMARK"], mark_dir)
        path = str(mark_dir / "mark")
        self.assertGreater(len(path), 256)
        self.assertEqual(out, ["OK a7 3", f"OK a7 3 a7 3 5 {path}", "SNAPPED", "OK a7 4", "ROLLED_BACK",
                               f"OK a7 3 a7 3 5 {path}"])

    def test_a_mark_goes_in_by_a_rename(self) -> None:
        out = guest(["MARK a7 3", "MARK a7 4"], self.mark_dir)
        self.assertEqual(out, ["OK a7 3", "OK a7 4"])
        self.assertEqual(sorted(p.name for p in self.mark_dir.iterdir()), ["mark"])  # no mark.tmp is left

    def test_a_mark_that_fails_to_write_leaves_the_file_and_the_variable_as_they_were(self) -> None:
        """The file may grow to 5 bytes: "a7 3\\n" fits, "a7 12\\n" does not."""
        path = str(self.mark_file)
        out = guest(["MARK a7 3", "READMARK", "MARK a7 12", "READMARK", "MARK a7 4", "READMARK"],
                    self.mark_dir, file_limit=5)
        self.assertEqual(out, ["OK a7 3", f"OK a7 3 a7 3 5 {path}",
                               "ERR mark_file 27", f"OK a7 3 a7 3 5 {path}",  # 27: the file is too large
                               "OK a7 4", f"OK a7 4 a7 4 5 {path}"])
        self.assertEqual(sorted(p.name for p in self.mark_dir.iterdir()), ["mark"])
        # A first MARK that fails leaves no file and no variable.
        (self.tmpfs / "second").mkdir()
        other = self.tmpfs / "second" / "e3"
        out = guest(["MARK a7 12", "READMARK"], other, file_limit=5)
        self.assertEqual(out, ["ERR mark_file 27", f"OK - - - - - {other / 'mark'}"])
        self.assertEqual(list(other.iterdir()), [])

    def test_a_mark_that_cannot_rename_leaves_the_file_and_the_variable_as_they_were(self) -> None:
        guest(["MARK a7 3"], self.mark_dir)
        blocker = self.mark_dir / "mark"
        blocker.unlink()
        blocker.mkdir()  # a folder with a file in it: rename() over it fails
        (blocker / "x").write_text("x")
        out = guest(["MARK a7 4", "READMARK"], self.mark_dir)
        self.assertEqual(out[0], "ERR mark_file 21")  # 21: is a folder
        self.assertTrue(out[1].startswith("OK - - ? ? "), out[1])  # no variable; the folder is no mark
        self.assertEqual(sorted(p.name for p in self.mark_dir.iterdir()), ["mark"])

    def test_a_mark_with_no_tmpfs_is_refused_and_the_variable_stays(self) -> None:
        gone = self.tmpfs / "not-mounted" / "e3"
        out = guest(["MARK a7 3", "READMARK"], gone)
        self.assertEqual(out, ["ERR mark_file 2", f"OK - - - - - {gone / 'mark'}"])  # 2: no such folder
        # The driver gives the guest no folder unless the test names one.
        out = guest(["MARK a7 3", "READMARK"])
        self.assertEqual(out, ["ERR mark_file 20", "OK - - - - - /dev/null/e3/mark"])  # 20: not a folder

    def test_a_wake_from_an_earlier_state_gives_the_earlier_mark(self) -> None:
        out = guest(["MARK a7 3", "SNAP", "MARK a7 4", "READMARK", "ROLLBACK", "READMARK"], self.mark_dir)
        path = str(self.mark_file)
        self.assertEqual(out, ["OK a7 3", "SNAPPED", "OK a7 4", f"OK a7 4 a7 4 5 {path}", "ROLLED_BACK",
                               f"OK a7 3 a7 3 5 {path}"])
        # A state from before the first mark has no mark and no file (another guest: a new tmpfs).
        (self.tmpfs / "second").mkdir()
        other = self.tmpfs / "second" / "e3"
        out = guest(["SNAP", "MARK a7 4", "ROLLBACK", "READMARK"], other)
        self.assertEqual(out[-1], f"OK - - - - - {other / 'mark'}")


@unittest.skipIf(NO_CC, "no C compiler on this host")
class ReadMarkFileTest(ServedGuestCase):
    """READMARK reads the file again each time: what the test writes into it shows."""

    def test_a_file_that_differs_from_the_variable_shows(self) -> None:
        path = str(self.mark_file)
        self.assertEqual(self.rpc("MARK a7 3"), "OK a7 3")
        self.assertEqual(self.rpc("READMARK"), f"OK a7 3 a7 3 5 {path}")
        self.mark_file.write_bytes(b"a7 9\n")
        self.assertEqual(self.rpc("READMARK"), f"OK a7 3 a7 9 5 {path}")
        self.mark_file.write_bytes(b"b8 3\n")
        self.assertEqual(self.rpc("READMARK"), f"OK a7 3 b8 3 5 {path}")
        self.mark_file.unlink()
        self.assertEqual(self.rpc("READMARK"), f"OK a7 3 - - - {path}")

    def test_a_file_with_other_text_shows_as_such_with_its_size(self) -> None:
        path = str(self.mark_file)
        self.assertEqual(self.rpc("MARK a7 3"), "OK a7 3")
        for text in (b"", b"a7 3", b"a7 3\n\n", b"a7  3\n", b"a7 3 \n", b" a7 3\n", b"a7 03\n", b"a7\n",
                     b"a7 3\na7 4\n", b"a7 3\x00\n", b"-a 3\n", b"a7 3\n" + b"x" * 200):
            with self.subTest(text=text):
                self.mark_file.write_bytes(text)
                self.assertEqual(self.rpc("READMARK"), f"OK a7 3 ? ? {len(text)} {path}")
        self.assertEqual(self.rpc("MARK a7 4"), "OK a7 4")  # the next mark writes the file whole
        self.assertEqual(self.rpc("READMARK"), f"OK a7 4 a7 4 5 {path}")


@unittest.skipIf(NO_CC, "no C compiler on this host")
class EffectTest(ServedGuestCase):
    def test_the_guest_asks_the_host_once_and_keeps_the_answer(self) -> None:
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")
        self.assertEqual(self.effect("EFFECT a1 1"), "OK a1 1 e1 asked")
        self.assertEqual(self.effect("EFFECT a1 1"), "OK a1 1 e1 kept")
        self.assertEqual(self.rpc("EFFECT a1 1"), "OK a1 1 e1 kept")  # it asks nobody, so any client can send it
        self.assertEqual(self.effect("EFFECT a2 1"), "OK a2 1 e2 asked")
        self.assertEqual(self.effect("EFFECT a1 0"), "OK a1 0 e3 asked")
        self.assertEqual(self.rpc("EFFECTS"), "OK 3 3 a1:1:e1 a2:1:e2 a1:0:e3")
        self.assertEqual(self.log.summary(), {"requests": 3, "applied": 3, "answered_again": 0, "steps": 3,
                                              "doubles": 0, "torn_lines": 0})

    def test_next_is_the_step_after_the_highest_that_the_guest_holds(self) -> None:
        self.assertEqual(self.effect("EFFECT a1 NEXT"), "OK a1 1 e1 asked")
        self.assertEqual(self.effect("EFFECT a1 NEXT"), "OK a1 2 e2 asked")
        self.assertEqual(self.effect("EFFECT a1 7"), "OK a1 7 e3 asked")
        self.assertEqual(self.effect("EFFECT a1 NEXT"), "OK a1 8 e4 asked")
        self.assertEqual(self.effect("EFFECT a2 NEXT"), "OK a2 1 e5 asked")
        self.assertEqual(self.effect(f"EFFECT a3 {2 ** 64 - 1}"), f"OK a3 {2 ** 64 - 1} e6 asked")
        self.assertEqual(self.effect("EFFECT a3 NEXT"), "ERR bad_effect")  # no number after the last one

    def test_a_guest_that_went_back_asks_again_by_itself_and_the_log_shows_a_double(self) -> None:
        self.assertEqual(self.effect("EFFECT a1 1"), "OK a1 1 e1 asked")
        self.assertEqual(self.rpc("SNAP"), "SNAPPED")  # the state that a wake will give back
        self.assertEqual(self.effect("EFFECT a1 2"), "OK a1 2 e2 asked")
        self.assertEqual(self.rpc("ROLLBACK"), "ROLLED_BACK")
        self.assertEqual(self.rpc("EFFECTS"), "OK 1 1 a1:1:e1")  # the answer for step 2 is gone
        # The driver sends the same words as before the wake. The guest finds its own next step.
        self.assertEqual(self.effect("EFFECT a1 NEXT"), "OK a1 2 e3 asked")
        self.assertEqual(self.log.doubles(), [("a1", 2, 2)])
        self.assertEqual(self.log.summary()["doubles"], 1)
        self.assertEqual(self.rpc("EFFECTS"), "OK 2 2 a1:1:e1 a1:2:e3")
        # The step that the guest still holds is not asked again.
        self.assertEqual(self.effect("EFFECT a1 1"), "OK a1 1 e1 kept")
        self.assertEqual(self.log.summary()["requests"], 3)

    def test_a_guest_that_did_not_go_back_asks_for_nothing_twice(self) -> None:
        self.assertEqual(self.effect("EFFECT a1 1"), "OK a1 1 e1 asked")
        self.assertEqual(self.effect("EFFECT a1 2"), "OK a1 2 e2 asked")
        self.assertEqual(self.effect("EFFECT a1 2"), "OK a1 2 e2 kept")
        self.assertEqual(self.effect("EFFECT a1 NEXT"), "OK a1 3 e3 asked")
        self.assertEqual(self.log.doubles(), [])

    def test_with_a_key_the_second_request_is_not_applied(self) -> None:
        self.assertEqual(self.effect("EFFECT a1 1 KEY"), "OK a1 1 e1 asked")
        self.assertEqual(self.rpc("SNAP"), "SNAPPED")
        self.assertEqual(self.effect("EFFECT a1 2 KEY"), "OK a1 2 e2 asked")
        self.assertEqual(self.rpc("ROLLBACK"), "ROLLED_BACK")
        self.assertEqual(self.effect("EFFECT a1 NEXT KEY"), "OK a1 2 e2 asked")  # asked again, the first effect
        self.assertEqual(self.log.doubles(), [])
        self.assertEqual(self.log.summary(), {"requests": 3, "applied": 2, "answered_again": 1, "steps": 2,
                                              "doubles": 0, "torn_lines": 0})
        rows = self.log.path.read_text(encoding="ascii").splitlines()
        self.assertIn('"key": "a1.2"', rows[1])
        self.assertIn('"key": "a1.2"', rows[2])

    def test_in_the_once_mode_the_second_request_is_not_applied(self) -> None:
        once = fx.EffectLog(self.tmpfs / "once.jsonl", "once")
        self.addCleanup(once.close)
        self.assertEqual(self.effect("EFFECT a1 1", once), "OK a1 1 e1 asked")
        self.assertEqual(self.rpc("SNAP"), "SNAPPED")
        self.assertEqual(self.effect("EFFECT a1 2", once), "OK a1 2 e2 asked")
        self.assertEqual(self.rpc("ROLLBACK"), "ROLLED_BACK")
        self.assertEqual(self.effect("EFFECT a1 2", once), "OK a1 2 e2 asked")
        self.assertEqual(once.doubles(), [])
        self.assertEqual(once.summary()["answered_again"], 1)

    def test_a_host_that_hangs_up_gets_no_effect_kept(self) -> None:
        # The coordinator's client reads one line and closes: that line is the guest's request.
        self.assertEqual(self.rpc("EFFECT a1 5"), "EFFECT_REQ a1 5 -")
        self.assertEqual(self.rpc("PING"), "PONG")  # the guest serves on
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")
        self.assertEqual(self.effect("EFFECT a1 5"), "OK a1 5 e1 asked")  # so it asks again
        self.assertEqual(self.log.doubles(), [])

    def test_a_host_that_says_nothing_is_not_waited_for_without_end(self) -> None:
        with self.raw("EFFECT a1 5") as f:
            self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
            start = time.monotonic()
            self.assertEqual(f.readline(), b"ERR effect_no_answer\n")  # after the wait of 300 ms
            self.assertGreater(time.monotonic() - start, 0.25)
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")

    def test_a_wrong_answer_of_the_host_is_not_kept(self) -> None:
        cases = [
            ("EFFECT_ACK a2 5 e9", "ERR effect_bad_answer"),  # another agent
            ("EFFECT_ACK a1 6 e9", "ERR effect_bad_answer"),  # another step
            ("EFFECT_ACK a1 5", "ERR effect_bad_answer"),
            ("EFFECT_ACK a1 5 e9 more", "ERR effect_bad_answer"),
            ("EFFECT_ACK a1 5 -e9", "ERR effect_bad_answer"),
            ("EFFECT_ACK a1 5 " + "e" * 32, "ERR effect_bad_answer"),
            ("OK a1 5 e9", "ERR effect_bad_answer"),
            ("", "ERR effect_bad_answer"),
            ("x" * 400, "ERR effect_bad_answer"),
            ("EFFECT_NAK bad_request", "ERR effect_refused"),
        ]
        for answer, reply in cases:
            with self.subTest(answer=answer), self.raw("EFFECT a1 5") as f:
                self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
                f.write(answer.encode() + b"\n")
                f.flush()
                self.assertEqual(f.readline(), reply.encode() + b"\n")
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")
        # A command that follows the answer on the same connection is served.
        with self.raw("EFFECT a1 5") as f:
            self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
            f.write(b"EFFECT_ACK a1 5 e9\r\nEFFECTS\nPING\n")
            f.flush()
            self.assertEqual([f.readline() for _ in range(3)],
                             [b"OK a1 5 e9 asked\n", b"OK 1 1 a1:5:e9\n", b"PONG\n"])

    def test_an_answer_with_a_nul_byte_keeps_nothing(self) -> None:
        """The words before the NUL were a right answer."""
        for answer in (b"EFFECT_ACK a1 5 e9\x00 junk words here", b"EFFECT_ACK a1 5 e9\x00", b"\x00EFFECT_ACK a1 5 e9",
                       b"EFFECT_NAK\x00 x"):
            with self.subTest(answer=answer), self.raw("EFFECT a1 5") as f:
                self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
                f.write(answer + b"\n")
                f.flush()
                self.assertEqual(f.readline(), b"ERR effect_bad_answer\n")
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")

    def test_an_overlong_answer_keeps_nothing_and_its_tail_is_not_a_command(self) -> None:
        """In the answer: 2,000 bytes, then a MARK on the same line."""
        with self.raw("EFFECT a1 5") as f:
            self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
            f.write(b"EFFECT_ACK a1 5 " + b"e" * 2000 + b"MARK a9 9\nPING\n")
            f.flush()
            self.assertEqual([f.readline(), f.readline()], [b"ERR effect_bad_answer\n", b"PONG\n"])
        # An overlong answer whose newline comes after the wait: its rest is dropped too.
        with self.raw("EFFECT a1 5") as f:
            self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
            f.write(b"x" * 1500)
            f.flush()
            self.assertEqual(f.readline(), b"ERR effect_no_answer\n")
            f.write(b"y" * 600 + b"MARK a9 9\nPING\n")
            f.flush()
            self.assertEqual(f.readline(), b"PONG\n")
        self.assertEqual(self.rpc("READMARK"), f"OK - - - - - {self.mark_file}")
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")

    def test_the_wait_for_an_answer_is_one_total(self) -> None:
        """One byte every 100 ms used to start the wait of 300 ms again each time."""
        with self.raw("EFFECT a1 5") as f:
            self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
            stop = threading.Event()

            def drip() -> None:
                for b in b"EFFECT_ACK a1 5 e9":
                    if stop.wait(0.1):
                        return
                    with contextlib.suppress(OSError, ValueError):
                        f.write(bytes([b]))
                        f.flush()

            thread = threading.Thread(target=drip)
            start = time.monotonic()
            thread.start()
            try:
                self.assertEqual(f.readline(), b"ERR effect_no_answer\n")
                took = time.monotonic() - start
            finally:
                stop.set()
                thread.join()
        self.assertLess(took, 1.0)  # the 18 bytes would take 1.8 s
        self.assertGreater(took, 0.25)

    def test_the_line_after_a_request_is_the_answer_whatever_it_holds(self) -> None:
        """The wire rule: a command sent in place of the answer is not run."""
        with self.raw("EFFECT a1 5") as f:
            self.assertEqual(f.readline(), b"EFFECT_REQ a1 5 -\n")
            f.write(b"PING\nPING\n")
            f.flush()
            self.assertEqual([f.readline(), f.readline()], [b"ERR effect_bad_answer\n", b"PONG\n"])

    def test_a_bad_effect_command_is_refused_before_any_request(self) -> None:
        bad = ["EFFECT ", "EFFECT a1", "EFFECT a1 x", "EFFECT a1 next", "EFFECT a1 -1", "EFFECT a1 01",
               "EFFECT a1 18446744073709551616", "EFFECT a1 1 key", "EFFECT a1 1 KEY more", "EFFECT a1 1 a1.1",
               "EFFECT -a 1", "EFFECT a/b 1", "EFFECT " + "x" * 32 + " 1", "EFFECT a1 1 " + "K" * 200]
        for cmd in bad:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.effect(cmd), "ERR bad_effect")
        self.assertEqual(self.effect("EFFECT"), "ERR unknown")
        self.assertEqual(self.effect("EFFECTS now"), "ERR unknown")
        self.assertEqual(self.log.summary()["requests"], 0)
        self.assertEqual(self.rpc("EFFECTS"), "OK 0 0")

    def test_the_guest_holds_the_last_64_answers(self) -> None:
        for n in range(1, 71):
            self.assertEqual(self.effect(f"EFFECT a1 {n}"), f"OK a1 {n} e{n} asked")
        words = self.rpc("EFFECTS").split()
        self.assertEqual(words[:3], ["OK", "64", "70"])
        self.assertEqual(words[3:], [f"a1:{n}:e{n}" for n in range(7, 71)])
        self.assertEqual(self.effect("EFFECT a1 70"), "OK a1 70 e70 kept")
        self.assertEqual(self.effect("EFFECT a1 NEXT"), "OK a1 71 e71 asked")
        # The limit: a step older than the last 64 answers is asked again.
        self.assertEqual(self.effect("EFFECT a1 1"), "OK a1 1 e72 asked")
        self.assertEqual(self.log.doubles(), [("a1", 1, 2)])

    def test_with_no_host_on_the_line_the_guest_says_so(self) -> None:
        """The driver's plain mode has nobody to answer."""
        out = guest(["EFFECT a1 1", "EFFECTS"], self.mark_dir)
        self.assertEqual(out, ["EFFECT_REQ a1 1 -", "ERR effect_no_answer", "OK 0 0"])


@unittest.skipIf(NO_CC, "no C compiler on this host")
class FailedAllocTest(GuestCase):
    """An ALLOC that fails after a good one frees the heap and keeps the page count.
    The guest of 37ce9b9 then read a null pointer at VERIFY."""

    def test_the_checks_after_a_failed_alloc_are_refused(self) -> None:
        out = guest(["ALLOC 1 1", "TOUCH 0.1 seq 0 0", "ALLOC 0 1", "STATS", "VERIFY", "VERIFY_ALL", "VERIFY_DIRTY",
                     "VERIFY_PAGES", "VERIFY_PAGES_DIRTY", "FRAMES", "TOUCH 0.1 seq 0 0", "FIRSTDIRTY", "DUMP 0",
                     "FLIP 0 0", "ALLOC 1 2", "VERIFY"])
        self.assertEqual(out, [
            "OK 256", "OK 2 26", "ERR alloc_failed",
            "STATS pages=256 ever_dirty=26 gen=2 agent=1",  # as the old guest answered
            "ERR no_alloc", "ERR no_alloc", "ERR no_alloc", "ERR no_alloc", "ERR no_alloc", "ERR no_alloc",
            "OK 2 26", "DIRTY -1", "ERR dump", "ERR flip",
            "OK 256", "OK 256 0 2",  # a new ALLOC gives a heap again
        ])

    def test_before_any_alloc_the_checks_answer_as_before(self) -> None:
        self.assertEqual(guest(["ALLOC 0 1", "VERIFY", "VERIFY_DIRTY", "STATS"]),
                         ["ERR alloc_failed", "OK 0 0 0", "OK 0 0 0", "STATS pages=0 ever_dirty=0 gen=1 agent=0"])


@unittest.skipIf(NO_CC, "no C compiler on this host")
class FramesTest(GuestCase):
    """600 pages from page 0 of a 1024-page heap are written: 2.34375 MiB."""

    SETUP = ["ALLOC 4 0", "SET_AGENT 7", "TOUCH 2.34375 seq 0 0"]

    def frames(self, *pagemap: str) -> dict[str, str]:
        fake = self.tmpfs / "pagemap"
        out = guest(self.SETUP + ([f"PAGEMAP {fake}"] + list(pagemap) if pagemap else []) + ["FRAMES"])
        self.assertEqual(out[2], "OK 2 600")
        for line in out[3:-1]:
            self.assertIn(line, ("PAGEMAP", "PFN", "NOPFN"))
        word, *fields = out[-1].split()
        self.assertEqual(word, "OK", out[-1])
        self.assertEqual([f.split("=")[0] for f in fields],
                         ["touched", "present", "phys_2m", "phys_runs", "virt_2m", "pfn"])
        return dict(f.split("=") for f in fields)

    def test_before_alloc_it_is_refused(self) -> None:
        self.assertEqual(guest(["FRAMES", "FRAMES 1"]), ["ERR no_alloc", "ERR unknown"])

    def test_with_no_page_written_there_is_nothing_to_count(self) -> None:
        self.assertEqual(guest(["ALLOC 4 0", "FRAMES"])[1],
                         "OK touched=0 present=0 phys_2m=0 phys_runs=0 virt_2m=0 pfn=none")

    def test_the_real_pagemap_of_this_host(self) -> None:
        """As root the kernel gives frame numbers, as another user it hides them. Both are answered."""
        got = self.frames()
        self.assertEqual((got["touched"], got["present"]), ("600", "600"))
        self.assertIn(int(got["virt_2m"]), (2, 3))  # 600 pages: 2 regions, or 3 by where the heap starts
        self.assertIn(got["pfn"], ("yes", "hidden"))
        if got["pfn"] == "hidden":
            self.assertEqual((got["phys_2m"], got["phys_runs"]), ("0", "0"))
        else:
            self.assertTrue(1 <= int(got["phys_2m"]) <= 600)
            self.assertTrue(1 <= int(got["phys_runs"]) <= 600)

    def test_one_run_of_physical_pages(self) -> None:
        # Frame numbers 1024 to 1623: two frames of 2 MiB (512 pages each), one run.
        got = self.frames("PFN 0 600 1024 1")
        self.assertEqual(got, {"touched": "600", "present": "600", "phys_2m": "2", "phys_runs": "1",
                               "virt_2m": got["virt_2m"], "pfn": "yes"})
        # A run that starts in the middle of a frame reaches a third one.
        self.assertEqual(self.frames("PFN 0 600 1500 1")["phys_2m"], "3")

    def test_a_virtual_run_that_is_scattered_in_physical_memory(self) -> None:
        got = self.frames("PFN 0 600 512 512")  # each page in a frame of its own
        self.assertEqual((got["phys_2m"], got["phys_runs"], got["pfn"]), ("600", "600", "yes"))
        got = self.frames("PFN 0 300 4096 1", "PFN 300 300 1048576 1")  # two runs, far apart
        self.assertEqual((got["phys_2m"], got["phys_runs"]), ("2", "2"))
        got = self.frames("PFN 0 600 2047 0")  # every page at the same frame number
        self.assertEqual((got["phys_2m"], got["phys_runs"]), ("1", "600"))

    def test_only_the_written_pages_count(self) -> None:
        # Pages 600 to 1023 were not written: where they are does not matter.
        got = self.frames("PFN 0 600 1024 1", "PFN 600 424 1048576 3")
        self.assertEqual((got["touched"], got["phys_2m"], got["phys_runs"]), ("600", "2", "1"))

    def test_a_page_that_is_not_in_ram_has_no_frame(self) -> None:
        got = self.frames("PFN 0 600 1024 1", "NOPFN 10 5")
        self.assertEqual((got["touched"], got["present"], got["phys_2m"], got["phys_runs"]),
                         ("600", "595", "2", "1"))
        got = self.frames("PFN 0 600 1024 1", "NOPFN 512 88")  # the second frame holds no written page now
        self.assertEqual((got["present"], got["phys_2m"]), ("512", "1"))
        got = self.frames("NOPFN 0 600")
        self.assertEqual((got["present"], got["phys_2m"], got["pfn"]), ("0", "0", "none"))

    def test_a_kernel_that_hides_the_frame_numbers(self) -> None:
        got = self.frames("PFN 0 600 0 0")  # in RAM, frame number 0: what a process with no right reads
        self.assertEqual((got["present"], got["phys_2m"], got["phys_runs"], got["pfn"]), ("600", "0", "0", "hidden"))
        self.assertIn(int(got["virt_2m"]), (2, 3))  # the virtual count is still known

    def test_a_guest_with_no_pagemap(self) -> None:
        fake = self.tmpfs / "no-such-pagemap"
        out = guest(self.SETUP + [f"PAGEMAP {fake}", "FRAMES"])
        self.assertRegex(out[-1], r"^OK touched=600 present=0 phys_2m=0 phys_runs=0 virt_2m=[23] pfn=nofile$")

    def test_a_frame_number_past_the_limit_is_refused(self) -> None:
        fake = self.tmpfs / "pagemap"
        out = guest(self.SETUP + [f"PAGEMAP {fake}", f"PFN 0 600 {2 ** 33} 1", "FRAMES"])
        self.assertEqual(out[-1], "ERR frames_range")
        out = guest(self.SETUP + [f"PAGEMAP {fake}", f"PFN 0 600 {2 ** 33 - 600} 1", "FRAMES"])
        self.assertTrue(out[-1].startswith("OK touched=600 present=600 phys_2m=2 "), out[-1])

    def test_a_scattered_touch_counts_each_frame_once(self) -> None:
        # 110 pages of 512 are written, in no order; the whole heap is one physical run from frame number 5120.
        fake = self.tmpfs / "pagemap"
        out = guest(["ALLOC 2 0", "SET_AGENT 7", "TOUCH 0.5 uniform 10003 0", f"PAGEMAP {fake}", "PFN 0 512 5120 1",
                     "FRAMES"])
        self.assertEqual(out[2], "OK 2 110")
        self.assertTrue(out[-1].startswith("OK touched=110 present=110 phys_2m=1 phys_runs=1 "), out[-1])


if __name__ == "__main__":
    unittest.main()
