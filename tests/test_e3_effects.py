"""The host's log of applied effects (benchmarks/e3_effects.py).

A step that is applied twice must show as a double, unless the request carries
an idempotence key or the log applies each step once. The tests of the guest's
side are in tests/test_e3_guest.py.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import e3_effects as fx

REPO = Path(__file__).resolve().parent.parent


class EffectLogTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="e3-effects-")
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "effects.jsonl"

    def open(self, mode: str = "every") -> fx.EffectLog:
        log = fx.EffectLog(self.path, mode)
        self.addCleanup(log.close)
        return log

    def rows(self) -> list[dict]:
        return [json.loads(line) for line in self.path.read_text(encoding="ascii").splitlines()]

    def test_the_same_step_applied_twice_shows_as_a_double(self) -> None:
        log = self.open()
        first = log.apply("a1", 3)
        other = log.apply("a1", 4)
        again = log.apply("a1", 3)
        self.assertEqual(first, fx.Applied("e1", applied=True, double=False))
        self.assertEqual(other, fx.Applied("e2", applied=True, double=False))
        self.assertEqual(again, fx.Applied("e3", applied=True, double=True))
        self.assertEqual(log.doubles(), [("a1", 3, 2)])
        self.assertEqual(log.summary(), {"requests": 3, "applied": 3, "answered_again": 0, "steps": 2,
                                         "doubles": 1, "torn_lines": 0})
        # The same number of another agent is another step.
        self.assertEqual(log.apply("a2", 3), fx.Applied("e4", applied=True, double=False))
        # A third time is a second double of the same step.
        self.assertTrue(log.apply("a1", 3).double)
        self.assertEqual(log.doubles(), [("a1", 3, 3)])
        self.assertEqual(log.summary()["doubles"], 2)

    def test_a_request_with_an_idempotence_key_is_not_applied_twice(self) -> None:
        log = self.open()
        first = log.apply("a1", 3, key="a1.3")
        again = log.apply("a1", 3, key="a1.3")
        self.assertEqual(first, fx.Applied("e1", applied=True, double=False))
        self.assertEqual(again, fx.Applied("e1", applied=False, double=False))
        self.assertEqual(log.doubles(), [])
        self.assertEqual(log.summary(), {"requests": 2, "applied": 1, "answered_again": 1, "steps": 1,
                                         "doubles": 0, "torn_lines": 0})

    def test_a_key_guards_only_the_requests_that_carry_it(self) -> None:
        log = self.open()
        log.apply("a1", 3)  # no key
        keyed = log.apply("a1", 3, key="a1.3")  # the key is new, so the step is applied again
        self.assertEqual(keyed, fx.Applied("e2", applied=True, double=True))
        self.assertEqual(log.apply("a1", 3, key="a1.3"), fx.Applied("e2", applied=False, double=False))
        self.assertTrue(log.apply("a1", 3).double)  # and a request with no key is applied once more
        self.assertEqual(log.doubles(), [("a1", 3, 3)])

    def test_the_once_mode_applies_each_step_once(self) -> None:
        log = self.open("once")
        first = log.apply("a1", 3)
        self.assertEqual(first, fx.Applied("e1", applied=True, double=False))
        self.assertEqual(log.apply("a1", 3), fx.Applied("e1", applied=False, double=False))
        self.assertEqual(log.apply("a1", 3, key="other"), fx.Applied("e1", applied=False, double=False))
        self.assertEqual(log.apply("a1", 4), fx.Applied("e4", applied=True, double=False))
        self.assertEqual(log.doubles(), [])
        self.assertEqual(log.summary(), {"requests": 4, "applied": 2, "answered_again": 2, "steps": 2,
                                         "doubles": 0, "torn_lines": 0})

    def test_a_key_of_another_step_is_refused_and_nothing_is_logged(self) -> None:
        log = self.open()
        log.apply("a1", 3, key="k")
        for agent, n in (("a1", 4), ("a2", 3)):
            with self.assertRaisesRegex(ValueError, "belongs to step 3 of a1"):
                log.apply(agent, n, key="k")
        self.assertEqual(log.summary()["requests"], 1)
        self.assertEqual(len(self.rows()), 1)

    def test_bad_input_is_refused(self) -> None:
        log = self.open()
        for agent in ("", "-a", "a b", "a/b", "a\n", "x" * 32, 7, None):
            with self.subTest(agent=agent), self.assertRaisesRegex(ValueError, "bad agent"):
                log.apply(agent, 1)  # type: ignore[arg-type]
        for n in (-1, 2 ** 64, True, "1", 1.0, None):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "bad step number"):
                log.apply("a1", n)  # type: ignore[arg-type]
        for key in ("", "-", "a b", "k" * 64, 5):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "bad idempotence key"):
                log.apply("a1", 1, key=key)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown mode"):
            fx.EffectLog(self.path, "twice")
        self.assertEqual(log.summary()["requests"], 0)
        self.assertEqual(self.path.read_bytes(), b"")
        # The widest values pass.
        self.assertTrue(log.apply("x" * 31, 2 ** 64 - 1, key="k" * 63).applied)
        self.assertTrue(log.apply("0", 0).applied)

    def test_the_file_has_one_line_for_each_request(self) -> None:
        log = self.open()
        log.apply("a1", 3)
        log.apply("a1", 3, key="a1.3")
        log.apply("a1", 3, key="a1.3")
        rows = self.rows()
        self.assertEqual([r["seq"] for r in rows], [1, 2, 3])
        self.assertEqual([(r["agent"], r["n"], r["key"]) for r in rows],
                         [("a1", 3, None), ("a1", 3, "a1.3"), ("a1", 3, "a1.3")])
        self.assertEqual([(r["applied"], r["double"], r["effect_id"]) for r in rows],
                         [(True, False, "e1"), (True, True, "e2"), (False, False, "e2")])
        self.assertEqual({r["mode"] for r in rows}, {"every"})
        self.assertTrue(all(isinstance(r["ts"], float) for r in rows))

    def test_a_new_process_goes_on_from_the_file(self) -> None:
        first = self.open()
        first.apply("a1", 3)
        first.apply("a1", 4, key="a1.4")
        first.close()
        second = self.open()
        self.assertEqual(second.summary()["requests"], 2)
        self.assertEqual(second.apply("a1", 3), fx.Applied("e3", applied=True, double=True))
        self.assertEqual(second.apply("a1", 4, key="a1.4"), fx.Applied("e2", applied=False, double=False))
        self.assertEqual(second.doubles(), [("a1", 3, 2)])
        self.assertEqual([r["seq"] for r in self.rows()], [1, 2, 3, 4])
        second.close()
        # The other mode reads the same file.
        third = self.open("once")
        self.assertEqual(third.apply("a1", 4), fx.Applied("e2", applied=False, double=False))

    def test_a_line_that_a_crash_cut_is_not_counted(self) -> None:
        first = self.open()
        first.apply("a1", 3)
        first.close()
        with self.path.open("ab") as f:
            f.write(b'{"agent": "a1", "n": 4, "ke')  # a write that stopped in the line
        second = self.open()
        self.assertEqual(second.summary()["requests"], 1)
        self.assertEqual(second.summary()["torn_lines"], 1)
        self.assertEqual(second.apply("a1", 4), fx.Applied("e2", applied=True, double=False))
        second.close()
        # The next line began on a line of its own, and a later process counts the same.
        lines = self.path.read_bytes().split(b"\n")
        self.assertEqual(json.loads(lines[2])["effect_id"], "e2")
        third = self.open()
        self.assertEqual(third.summary(), {"requests": 2, "applied": 2, "answered_again": 0, "steps": 2,
                                           "doubles": 0, "torn_lines": 1})

    def test_a_file_that_is_no_effect_log_is_refused(self) -> None:
        self.path.write_text('{"some": "other file"}\n', encoding="ascii")
        with self.assertRaisesRegex(ValueError, "line 1 is not a line of an effect log"):
            fx.EffectLog(self.path)

    def test_requests_from_many_threads_are_all_logged(self) -> None:
        log = self.open()
        out: list[fx.Applied] = []

        def work(k: int) -> None:
            for n in range(25):
                out.append(log.apply(f"a{k}", n))

        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len({a.effect_id for a in out}), 200)
        self.assertEqual(log.summary()["requests"], 200)
        self.assertEqual(sorted(r["seq"] for r in self.rows()), list(range(1, 201)))
        self.assertEqual(log.doubles(), [])


class OneWriterTest(unittest.TestCase):
    """The log's file has one writer, and a line that did not reach the disk whole ends the log."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="e3-effects-")
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "effects.jsonl"

    def test_a_second_writer_is_refused(self) -> None:
        one = fx.EffectLog(self.path)
        self.addCleanup(one.close)
        one.apply("a", 1)
        with self.assertRaisesRegex(fx.LogBusy, "another writer holds this effect log"):
            fx.EffectLog(self.path)
        with self.assertRaises(fx.LogBusy):
            fx.EffectLog(self.path, "once")
        # The first writer goes on, and counts the double that a second writer would have hidden.
        self.assertEqual(one.apply("a", 1), fx.Applied("e2", applied=True, double=True))
        one.close()
        two = fx.EffectLog(self.path)  # after the first one closed
        self.addCleanup(two.close)
        self.assertEqual(two.summary()["doubles"], 1)
        self.assertEqual(two.apply("a", 1).effect_id, "e3")

    def test_a_writer_in_another_process_is_refused(self) -> None:
        one = fx.EffectLog(self.path)
        self.addCleanup(one.close)
        code = ("import sys; sys.path.insert(0, sys.argv[2]); from benchmarks import e3_effects as fx\n"
                "try:\n    fx.EffectLog(sys.argv[1])\nexcept fx.LogBusy:\n    print('BUSY')\n")
        res = subprocess.run([sys.executable, "-c", code, str(self.path), str(REPO)], capture_output=True,
                             text=True, timeout=60, check=True)
        self.assertEqual(res.stdout, "BUSY\n")

    def test_a_fork_after_the_log_is_open_leaves_one_writer(self) -> None:
        """A child of fork() shares the open file and its lock,
        so the lock does not stop it. Both applied step 1 as e1, and neither saw the double."""
        code = (
            "import os, sys; sys.path.insert(0, sys.argv[2]); from benchmarks import e3_effects as fx\n"
            "log = fx.EffectLog(sys.argv[1])\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    try:\n        r = log.apply('a', 1); print('CHILD ANSWERED', r.effect_id, flush=True)\n"
            "    except fx.LogBusy as e:\n        print('CHILD BUSY', 'another process opened' in str(e), flush=True)\n"
            "    try:\n        fx.answer_line('EFFECT_REQ a 1 -', log); print('CHILD LINE ANSWERED', flush=True)\n"
            "    except fx.LogBusy:\n        print('CHILD LINE BUSY', flush=True)\n"
            "    os._exit(0)\n"
            "os.waitpid(pid, 0)\n"
            "r = log.apply('a', 1); print('PARENT', r.effect_id, r.double, flush=True)\n"
        )
        res = subprocess.run([sys.executable, "-c", code, str(self.path), str(REPO)], capture_output=True,
                             text=True, timeout=60, check=True)
        self.assertEqual(res.stdout, "CHILD BUSY True\nCHILD LINE BUSY\nPARENT e1 False\n")
        again = fx.EffectLog(self.path)
        self.addCleanup(again.close)
        self.assertEqual(again.summary(), {"requests": 1, "applied": 1, "answered_again": 0, "steps": 1,
                                           "doubles": 0, "torn_lines": 0})

    def test_a_short_write_gets_no_answer_and_ends_the_log(self) -> None:
        log = fx.EffectLog(self.path)
        self.addCleanup(log.close)
        log.apply("a", 1)
        real_write = os.write
        with mock.patch.object(fx.os, "write", side_effect=lambda fd, data: real_write(fd, data[:20])):
            with self.assertRaisesRegex(fx.LogBroken, "20 of .* bytes written"):
                log.apply("a", 2)
        self.assertEqual(log.summary()["requests"], 1)  # the counts did not take the request
        with self.assertRaisesRegex(fx.LogBroken, "ended after an earlier write failed"):
            log.apply("a", 3)
        log.close()
        again = fx.EffectLog(self.path)
        self.addCleanup(again.close)
        self.assertEqual((again.summary()["requests"], again.summary()["torn_lines"]), (1, 1))

    def test_a_failed_sync_gets_no_answer_and_ends_the_log(self) -> None:
        log = fx.EffectLog(self.path)
        self.addCleanup(log.close)
        with mock.patch.object(fx.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")):
            with self.assertRaisesRegex(OSError, "sync failed"):
                log.apply("a", 1)
        self.assertEqual(log.summary()["requests"], 0)
        with self.assertRaises(fx.LogBroken):
            log.apply("a", 2)

    def test_a_write_that_the_file_size_limit_cuts_is_not_answered(self) -> None:
        """A real short write: the limit lets 20 bytes of the second line through."""
        code = (
            "import os, resource, sys; sys.path.insert(0, sys.argv[2]); from benchmarks import e3_effects as fx\n"
            "log = fx.EffectLog(sys.argv[1]); log.apply('a', 1)\n"
            "size = os.path.getsize(sys.argv[1])\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (size + 20, size + 20))\n"
            "try:\n    r = log.apply('a', 2); print('ANSWERED', r.effect_id)\n"
            "except fx.LogBroken as e:\n    print('BROKEN', e)\n"
        )
        res = subprocess.run([sys.executable, "-c", code, str(self.path), str(REPO)], capture_output=True,
                             text=True, timeout=60, check=True)
        self.assertRegex(res.stdout, r"^BROKEN .*: 20 of \d+ bytes written\n$")
        again = fx.EffectLog(self.path)
        self.addCleanup(again.close)
        self.assertEqual((again.summary()["requests"], again.summary()["torn_lines"]), (1, 1))

    def test_a_request_to_a_broken_log_gets_no_answer_on_the_wire(self) -> None:
        log = fx.EffectLog(self.path)
        self.addCleanup(log.close)
        with mock.patch.object(fx.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")):
            with self.assertRaises(OSError):
                fx.answer_line("EFFECT_REQ a 1 -", log)
        with self.assertRaises(fx.LogBroken):
            fx.answer_line("EFFECT_REQ a 1 -", log)


class AnswerLineTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="e3-effects-")
        self.addCleanup(tmp.cleanup)
        self.log = fx.EffectLog(Path(tmp.name) / "effects.jsonl")
        self.addCleanup(self.log.close)

    def test_a_request_is_applied_and_answered(self) -> None:
        self.assertEqual(fx.answer_line("EFFECT_REQ a1 3 -", self.log), "EFFECT_ACK a1 3 e1")
        self.assertEqual(fx.answer_line("EFFECT_REQ a1 3 -", self.log), "EFFECT_ACK a1 3 e2")
        self.assertEqual(fx.answer_line("EFFECT_REQ a1 4 a1.4", self.log), "EFFECT_ACK a1 4 e3")
        self.assertEqual(fx.answer_line("EFFECT_REQ a1 4 a1.4", self.log), "EFFECT_ACK a1 4 e3")
        self.assertEqual(self.log.doubles(), [("a1", 3, 2)])

    def test_a_line_that_is_no_request_is_the_guests_reply(self) -> None:
        for line in ("OK a1 3 e1 asked", "OK a1 3 e1 kept", "ERR bad_effect", "PONG", "", "EFFECT_REQUEST a 1 -"):
            with self.subTest(line=line):
                self.assertIsNone(fx.answer_line(line, self.log))
        self.assertEqual(self.log.summary()["requests"], 0)

    def test_a_bad_request_is_refused_and_nothing_is_applied(self) -> None:
        for line in ("EFFECT_REQ", "EFFECT_REQ a1", "EFFECT_REQ a1 3", "EFFECT_REQ a1 3 - more",
                     "EFFECT_REQ a1 x -", "EFFECT_REQ a1 -3 -", "EFFECT_REQ a1 03 -", "EFFECT_REQ a1 3.0 -",
                     "EFFECT_REQ a1 18446744073709551616 -", "EFFECT_REQ -a 3 -", "EFFECT_REQ a1 3 /key",
                     "EFFECT_REQ a1  3 -"):
            with self.subTest(line=line):
                self.assertEqual(fx.answer_line(line, self.log), "EFFECT_NAK bad_request")
        self.log.apply("a1", 3, key="k")
        self.assertEqual(fx.answer_line("EFFECT_REQ a1 4 k", self.log), "EFFECT_NAK bad_request")
        self.assertEqual(self.log.summary()["requests"], 1)


class EffectRpcTest(unittest.TestCase):
    """`effect_rpc` against a stand-in that speaks the guest's lines. The guest's
    own code is on the other end in tests/test_e3_guest.py."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="e3-effects-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log = fx.EffectLog(self.dir / "effects.jsonl")
        self.addCleanup(self.log.close)
        self.sock_path = self.dir / "v.sock"
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(self.server.close)
        self.server.bind(str(self.sock_path))
        self.server.listen(1)
        self.seen: list[str] = []

    def serve(self, script: list[str], handshake: str = "OK 5252") -> threading.Thread:
        """Take one connection. After the command, send each line of `script`;
        a line that is a request waits for the host's answer."""

        def run() -> None:
            conn, _ = self.server.accept()
            with conn, conn.makefile("rwb") as f:
                self.seen.append(f.readline().decode().rstrip("\n"))
                f.write(handshake.encode() + b"\n")
                f.flush()
                if not handshake.startswith("OK"):
                    return
                self.seen.append(f.readline().decode().rstrip("\n"))
                for line in script:
                    f.write(line.encode() + b"\n")
                    f.flush()
                    if line.startswith("EFFECT_REQ"):
                        self.seen.append(f.readline().decode().rstrip("\n"))

        thread = threading.Thread(target=run)
        thread.start()
        self.addCleanup(thread.join)
        return thread

    def test_a_request_on_the_connection_is_applied_before_the_reply(self) -> None:
        self.serve(["EFFECT_REQ a1 3 -", "OK a1 3 e1 asked"])
        reply = fx.effect_rpc(self.sock_path, 5252, "EFFECT a1 3", self.log, timeout_s=10.0)
        self.assertEqual(reply, "OK a1 3 e1 asked")
        self.assertEqual(self.seen, ["CONNECT 5252", "EFFECT a1 3", "EFFECT_ACK a1 3 e1"])
        self.assertEqual(self.log.summary()["applied"], 1)

    def test_a_command_with_no_request_is_a_plain_call(self) -> None:
        self.serve(["OK a1 3 e1 kept"])
        self.assertEqual(fx.effect_rpc(self.sock_path, 5252, "EFFECT a1 3", self.log, timeout_s=10.0),
                         "OK a1 3 e1 kept")
        self.assertEqual(self.log.summary()["requests"], 0)

    def test_a_bad_request_gets_a_refusal_and_the_reply_comes_back(self) -> None:
        self.serve(["EFFECT_REQ a1 x -", "ERR effect_refused"])
        self.assertEqual(fx.effect_rpc(self.sock_path, 5252, "EFFECT a1 3", self.log, timeout_s=10.0),
                         "ERR effect_refused")
        self.assertEqual(self.seen[-1], "EFFECT_NAK bad_request")
        self.assertEqual(self.log.summary()["requests"], 0)

    def test_a_failed_handshake_raises(self) -> None:
        self.serve([], handshake="FAIL")
        with self.assertRaisesRegex(RuntimeError, "vsock CONNECT failed"):
            fx.effect_rpc(self.sock_path, 5252, "EFFECT a1 3", self.log, timeout_s=10.0)


if __name__ == "__main__":
    unittest.main()
