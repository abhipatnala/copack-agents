"""CgroupV2Controller.spawn_in_cgroup: the child's output can go to a raw log.

The default must stay as it was: the output is dropped.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from copack_agents.cgroup import CgroupV2Controller

CHILD = [sys.executable, "-c", "import sys; print('to stdout'); print('to stderr', file=sys.stderr)"]


class SpawnRawLogTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def controllers(self) -> list[tuple[str, CgroupV2Controller]]:
        # "files": the code path of a real cgroup, with a plain folder in place of the cgroup.
        real = CgroupV2Controller("cg", 1 << 30, root=self.tmp / "cgroot")
        real.path.mkdir(parents=True)
        return [("mock", CgroupV2Controller("cg", 1 << 30, mock=True)), ("files", real)]

    def test_raw_log_gets_stdout_and_stderr_and_is_appended_to(self) -> None:
        for kind, cg in self.controllers():
            with self.subTest(kind=kind):
                log = self.tmp / f"{kind}.log"
                log.write_text("earlier line\n", encoding="utf-8")
                for _ in range(2):
                    proc = cg.spawn_in_cgroup(CHILD, raw_log=log)
                    self.assertEqual(proc.wait(timeout=30), 0)
                lines = log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(lines[0], "earlier line")
                self.assertEqual(sorted(lines[1:]), ["to stderr"] * 2 + ["to stdout"] * 2)

    def test_default_drops_the_output(self) -> None:
        for kind, cg in self.controllers():
            with self.subTest(kind=kind):
                proc = cg.spawn_in_cgroup(CHILD)
                self.assertEqual(proc.wait(timeout=30), 0)
                self.assertIsNone(proc.stdout)
                self.assertIsNone(proc.stderr)
                self.assertEqual([p.name for p in self.tmp.iterdir() if p.suffix == ".log"], [])

    def test_stdout_and_stderr_arguments_work_as_before(self) -> None:
        cg = CgroupV2Controller("cg", 1 << 30, mock=True)
        proc = cg.spawn_in_cgroup(CHILD, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = proc.communicate(timeout=30)
        self.assertEqual((out.strip(), err.strip()), (b"to stdout", b"to stderr"))

    def test_raw_log_with_another_output_is_refused(self) -> None:
        cg = CgroupV2Controller("cg", 1 << 30, mock=True)
        with self.assertRaises(ValueError):
            cg.spawn_in_cgroup(CHILD, stdout=subprocess.PIPE, raw_log=self.tmp / "x.log")
        self.assertFalse((self.tmp / "x.log").exists())

    def test_missing_folder_fails_before_the_child_starts(self) -> None:
        cg = CgroupV2Controller("cg", 1 << 30, mock=True)
        with self.assertRaises(FileNotFoundError):
            cg.spawn_in_cgroup(CHILD, raw_log=self.tmp / "no-such-folder" / "x.log")

    def test_the_child_joins_the_cgroup(self) -> None:
        cg = CgroupV2Controller("cg", 1 << 30, root=self.tmp / "cgroot")
        cg.path.mkdir(parents=True)
        proc = cg.spawn_in_cgroup(CHILD, raw_log=self.tmp / "y.log")
        self.assertEqual(proc.wait(timeout=30), 0)
        self.assertEqual((cg.path / "cgroup.procs").read_text(encoding="utf-8").strip(), str(proc.pid))


if __name__ == "__main__":
    unittest.main()
