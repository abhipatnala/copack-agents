"""A run whose error stream has gone still ends with its own exit code.

A warning of the coordinator's log is written to the error stream. When the
terminal has gone, that write fails, and the interpreter's last flush of the
stream would turn the exit code of a good run into 120.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_mem_harness_common import TEST_COMMIT

REPO = Path(__file__).resolve().parents[1]

CHILD = """
import logging, sys
from pathlib import Path
from benchmarks import density_stress
density_stress.REPO_DIR = Path(sys.argv[1])  # a tree with no .git: the commit comes from the environment
def warn(coord, base_runner):
    logging.getLogger("copack_agents.fc_coordinator").warning("a warning of the coordinator's log")
density_stress._SWEEP_HOOK = warn
sys.exit(density_stress.main(sys.argv[2:]))
"""


class LostErrorStreamTest(unittest.TestCase):
    def test_a_warning_to_an_error_stream_that_has_gone_leaves_the_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            top = Path(td)
            envs = dict(os.environ, COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="DRY",
                        COPACK_RAW_DIR=str(top / "raw"), COPACK_COMMIT=TEST_COMMIT,
                        COPACK_PATCH_SHA="", PYTHONPATH=str(REPO))
            envs.pop("COPACK_LEAK_PATTERNS_FILE", None)
            args = ["--runtime", "mock", "--modes", "V2_uffd_noswap", "--max-vms", "16",
                    "--memory-max-mb", "4096", "--work-dir", str(top / "w"), "--nvme-mount", td,
                    "--out-csv", str(top / "o" / "d.csv"), "--runs-dir", str(top / "runs")]
            proc = subprocess.Popen([sys.executable, "-c", CHILD, str(top / "no-git"), *args],
                                    cwd=td, env=envs, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                assert proc.stderr is not None
                proc.stderr.close()  # the terminal goes: the warning meets a closed pipe
                self.assertEqual(proc.wait(timeout=120), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=30)
            rows = [json.loads(line) for line in
                    (top / "runs" / "DRY" / "density.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["end_cause"] for r in rows], ["target_reached"])

    def test_a_run_that_starts_with_no_error_stream_keeps_its_exit_code(self) -> None:
        # The shell closes descriptor 2 before the interpreter starts. The interpreter
        # then has no error stream (sys.stderr is None), and the child notes that.
        note = "import sys\nwith open(sys.argv[1] + '.stream', 'w') as f:\n    f.write(repr(sys.stderr))\n"
        with tempfile.TemporaryDirectory() as td:
            top = Path(td)
            envs = dict(os.environ, COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="DRY",
                        COPACK_RAW_DIR=str(top / "raw"), COPACK_COMMIT=TEST_COMMIT,
                        COPACK_PATCH_SHA="", PYTHONPATH=str(REPO))
            envs.pop("COPACK_LEAK_PATTERNS_FILE", None)
            args = ["--runtime", "mock", "--modes", "V2_uffd_noswap", "--max-vms", "16",
                    "--memory-max-mb", "4096", "--work-dir", str(top / "w"), "--nvme-mount", td,
                    "--out-csv", str(top / "o" / "d.csv"), "--runs-dir", str(top / "runs")]
            res = subprocess.run(["sh", "-c", 'exec "$@" 2>&-', "sh", sys.executable, "-c", note + CHILD,
                                  str(top / "no-git"), *args],
                                 cwd=td, env=envs, stdout=subprocess.DEVNULL, check=False, timeout=120)
            self.assertEqual((top / "no-git.stream").read_text(encoding="utf-8"), "None")
            self.assertEqual(res.returncode, 0)  # a good run: not 1 from an error about the stream
            rows = [json.loads(line) for line in
                    (top / "runs" / "DRY" / "density.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["end_cause"] for r in rows], ["target_reached"])


if __name__ == "__main__":
    unittest.main()
