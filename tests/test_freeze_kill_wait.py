"""A VM process that does not end within the wait after its SIGKILL.

The freeze ends the VM with SIGTERM, waits 0.4 s, sends SIGKILL and waits 1.0 s. A process in
an uninterruptible wait in the kernel can outlast that second. The wait then raises
subprocess.TimeoutExpired. Older code did not catch it: the freeze ended before it set the
agent to ERROR, and the paused VM still counted as HOT. Now the freeze goes on: the process
had SIGKILL, so it runs no more code of its own, and the record lets it go.

The stand-in: the fake Firecracker of tests/fake_firecracker.py, behind a handle whose wait
always times out and whose poll never sees it end. Its signals go to the real process.
The main checks use only what the coordinator had before the catch, so the test can run on the
older code too and show the defect there.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import SCRATCH, LimitedTest, image, require_binaries, short_link  # noqa: E402
from test_freeze_crash_safe import AGENT  # noqa: E402
from test_freeze_time_stamps import GEN2, freeze_by_reaper, running_vm  # noqa: E402
from test_resume_vm_keyword import N  # noqa: E402

from copack_agents.fc_coordinator import VMState  # noqa: E402


def tearDownModule() -> None:
    SCRATCH.finish()


class StuckAfterKill:
    """A process handle that is never seen to end: wait() times out and poll() says it runs.
    terminate() and kill() reach the real process, which does end."""

    def __init__(self, real: subprocess.Popen[bytes]) -> None:
        self.real, self.pid, self.signals = real, real.pid, []

    def poll(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired(self.real.args, timeout)

    def terminate(self) -> None:
        self.signals.append("TERM")
        self.real.terminate()

    def kill(self) -> None:
        self.signals.append("KILL")
        self.real.kill()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


class KillWaitTimesOut(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_a_vm_that_outlasts_the_wait_after_sigkill(self) -> None:
        with SCRATCH.case("kill_wait") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            real = rec.fc_proc
            stuck = StuckAfterKill(real)
            rec.fc_proc = stuck
            try:
                ok, _before, _after = freeze_by_reaper(fx)
                print(f"RESULT VM not gone after its SIGKILL: freeze ok={ok}, state={rec.state.value}, "
                      f"signals={stuck.signals}, process handle kept={rec.fc_proc is not None}, "
                      f"freeze_errors={coord.stats.freeze_errors}", file=sys.stderr)
                self.assertEqual(stuck.signals, ["TERM", "KILL"], "the freeze sent both signals")
                self.assertTrue(ok, "the freeze went on past the wait and committed")
                self.assertEqual(rec.state, VMState.FROZEN, "not a paused VM that counts as HOT")
                self.assertIsNone(rec.fc_proc, "the record let the process go")
                self.assertEqual(rec.fc_pid, 0)
                self.assertNotIn(stuck.pid, coord._tracked_pids)
                self.assertEqual((coord.stats.freeze_errors, coord.stats.freeze_rollbacks), (0, 0))
                entries = getattr(coord, "freeze_entries", None)
                if entries is not None:
                    (e,) = entries()
                    # The exit stamp was taken when the wait gave up, not when the process was seen gone.
                    self.assertIs(e["exit_exact"], False)
                    self.assertTrue(e["kill_mono_ns"] <= e["exit_mono_ns"] <= e["durable_mono_ns"])
                    self.assertTrue(e["committed"] and e["durable_exact"])
                    self.assertIs(e["rolled_back"], False)
                # The next wake loads what the freeze committed.
                coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(fx.out.read_bytes(), image(N, 1, GEN2))
            finally:
                if real.poll() is None:
                    real.kill()
                real.wait(timeout=5.0)
                fx.close()


if __name__ == "__main__":
    unittest.main()
