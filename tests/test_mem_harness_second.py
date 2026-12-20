"""The density harness on the coordinator's real freeze and thaw path, its end
on a signal, and the checks that refuse a run before it starts.

RealPathTest runs the coordinator with its mock runtime off. Firecracker's API
and the VM processes are stand-ins; the file layout, the merge helper and the
snapshot checks are the real ones. It needs bin/merge_diff (make bin/merge_diff).
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from copack_agents import fc_coordinator
from copack_agents.config import CoordinatorConfig, PathsConfig
from copack_agents.fc_coordinator import AgentPhase
from tests.test_mem_harness_common import D12, GROUPED, TEST_COMMIT, MockRun, env

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "scripts" / "setup_kvm_vm.sh"
PAGE = 4096
GOLDEN_PAGES = 64
TIER = 672
DOC_ADDRESS = "192.0.2.7"  # from the address block that is kept for documentation
HUNK = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1,2 @@\n-old = 0\n+new = 1\n"


# --- The real freeze and thaw path of each style, against a stand-in Firecracker ---------


class FakeFirecracker:
    """A coordinator with its mock runtime off, and stand-ins for what needs KVM.

    The stand-in API writes the files that Firecracker writes: a sparse Diff
    snapshot with one new dirty page per freeze, or a Full snapshot of all
    memory. A VM process is a sleeping process that this object owns.
    """

    def __init__(self, case: unittest.TestCase, td: str, style: str, backend: str) -> None:
        merge_bin = REPO / "bin" / "merge_diff"
        if not merge_bin.exists():
            case.fail("bin/merge_diff is missing: build it with `make bin/merge_diff`")
        w = Path(td) / "w"
        paths = PathsConfig(
            work_dir=str(w), snapshots_dir=str(w / "snapshots"), sockets_dir=str(w / "sockets"),
            logs_dir=str(w / "logs"), golden_dir=str(w / "golden"), kv_dir=str(w / "kv"),
            diff_ring_path=str(Path(td) / "diff.slot"), io_gate_path=str(Path(td) / "gate.shm"),
            phase_map_path=str(Path(td) / "phases.json"), bin_dir=str(REPO / "bin"),
        )
        cfg = CoordinatorConfig(backend=backend, cgroup_name="bench_t", memory_max_mb=1024,
                                guest_mem_mb=TIER, enable_io_gate=False, paths=paths)
        self.coord = mem_modes.HarnessCoordinator(cfg, mock_runtime=True, style=style)
        self.coord.mock_runtime = False  # from here on the real code runs
        self.coord.trim_bin = "true"     # the trim acts on a Firecracker process; there is none
        gdir = w / "golden"
        gdir.mkdir(parents=True, exist_ok=True)
        self.golden = gdir / "mem.golden"
        self.golden.write_bytes(b"G" * (GOLDEN_PAGES * PAGE))
        vm0 = gdir / "vmstate.golden"
        vm0.write_bytes(b"vmstate-golden" * 100)
        self.coord.register_golden_snapshot(TIER, vm0, self.golden)
        self.rec = self.coord.register_agent("a0000", 1, tier_mb=TIER)
        self.procs: list[subprocess.Popen[bytes]] = []
        self.calls: list[str] = []
        self.loads: list[dict[str, Any]] = []
        self.creates = 0
        self.coord._spawn_firecracker = self._spawn  # type: ignore[method-assign]
        self.coord.cgroup.spawn_in_cgroup = self._spawn  # type: ignore[method-assign]
        self.coord._fc_ok = self._fc_ok  # type: ignore[method-assign]
        self._patches = [
            mock.patch.object(fc_coordinator, "wait_file", lambda *a, **k: None),
            mock.patch.object(fc_coordinator, "wait_guest_ready", lambda *a, **k: None),
            mock.patch.object(fc_coordinator, "fc_api_request", self._load),
        ]
        if hasattr(fc_coordinator, "fc_api_first_request"):
            self._patches.append(mock.patch.object(fc_coordinator, "fc_api_first_request", self._load))

    def __enter__(self) -> "FakeFirecracker":
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        for p in self._patches:
            p.stop()
        self.coord.stop()
        for proc in self.procs:  # this object's own processes, through their Popen objects
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)

    def _spawn(self, *_a: object, **_k: object) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(["sleep", "600"])
        self.procs.append(proc)
        return proc

    def _load(self, _sock: object, method: str, path: str, body: dict[str, Any], *_a: object,
              **_k: object) -> tuple[int, str]:
        self.calls.append(f"{method} {path}")
        self.loads.append(body)
        return 204, ""

    def dirty_page(self, n: int) -> tuple[int, bytes]:
        """The page that freeze number `n` (from 1) finds dirty, and its content."""
        return 4 + n, bytes([ord("C") + n]) * PAGE

    def _fc_ok(self, _sock: object, method: str, path: str, body: dict[str, Any]) -> str:
        self.calls.append(f"{method} {path} {body.get('state') or body.get('snapshot_type') or ''}".strip())
        if path == "/snapshot/create":
            self.creates += 1
            Path(body["snapshot_path"]).write_bytes(b"vmstate-%d" % self.creates * 100)
            with open(body["mem_file_path"], "wb") as f:
                if body["snapshot_type"] == "Full":
                    f.write(self.golden.read_bytes())
                    pages = range(1, self.creates + 1)
                else:
                    f.truncate(GOLDEN_PAGES * PAGE)
                    pages = range(self.creates, self.creates + 1)
                for n in pages:
                    idx, content = self.dirty_page(n)
                    f.seek(idx * PAGE)
                    f.write(content)
        return ""

    def alive(self) -> int:
        return sum(1 for p in self.procs if p.poll() is None)

    def page(self, path: Path, idx: int) -> bytes:
        with path.open("rb") as f:
            f.seek(idx * PAGE)
            return f.read(PAGE)

    def turn(self) -> str:
        """Wake the VM as the ramp does, and end the turn. Returns the wake's kind."""
        self.coord.acquire_hot("a0000", timeout_s=10.0)
        kind = str(self.coord.last_wake()["kind"])
        self.coord.release_after_turn("a0000", AgentPhase.IDLE, expected_idle_s=60.0)
        return kind

    def freeze(self, case: unittest.TestCase) -> None:
        """Park the VM through the coordinator's own reclaim step. That step
        swallows a failed freeze and counts it, so the counts are checked."""
        for _ in range(3):  # CoPack's File backend trims a VM before it freezes it
            if self.rec.state.value == "FROZEN":
                break
            ok = self.coord._reclaim_one_victim(emergency=True)
            case.assertTrue(ok, f"the reclaim step failed: {getattr(self.rec, 'last_error', '')} "
                                f"after {self.calls[-3:]}")
        case.assertEqual(self.rec.state.value, "FROZEN")
        case.assertEqual(self.coord.stats.errors, 0)

    def counts(self) -> tuple[object, object]:
        """(failed freezes, failed page-cache drops) as the row will hold them."""
        return (getattr(self.coord, "freeze_failures", None),
                getattr(self.coord, "cache_drop_failures", None))


class RealPathTest(unittest.TestCase):
    """Fork, freeze, thaw, freeze, thaw of one VM in each style."""

    def cycle(self, style: str, backend: str) -> FakeFirecracker:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        fc = FakeFirecracker(self, self.td.name, style, backend)
        with fc:
            self.assertEqual(fc.turn(), "fork")
            self.assertEqual(fc.alive(), 2 if backend == "uffd" else 1)
            fc.freeze(self)
            self.after_freeze(fc, style, 1)
            self.assertEqual(fc.turn(), "thaw")
            self.assertEqual(fc.rec.state.value, "HOT")
            fc.freeze(self)
            self.after_freeze(fc, style, 2)
            self.assertEqual(fc.turn(), "thaw")
            self.assertEqual(fc.coord.stats.errors, 0)
            self.assertEqual(fc.counts(), (0, 0))
            self.live = fc.alive()
        self.assertEqual(fc.alive(), 0)  # stop() ended every process of the run
        return fc

    def after_freeze(self, fc: FakeFirecracker, style: str, n: int) -> None:
        rec = fc.rec
        if style == "teardown":
            self.assertEqual(fc.alive(), 0)
            self.assertEqual(fc.creates, 0)  # nothing is kept
            return
        self.assertEqual(fc.creates, n)
        target = {"copack": rec.mem_delta_path if fc.coord.cfg.backend == "uffd" else rec.mem_full_path,
                  "fullsnap": rec.snap_dir / "mem.full", "keepalive": rec.mem_delta_path}[style]
        for k in range(1, n + 1):  # every freeze's page is in the snapshot
            idx, content = fc.dirty_page(k)
            self.assertEqual(fc.page(target, idx), content, f"page of freeze {k} in {target.name}")
        self.assertEqual(rec.vmstate_path.read_bytes(), b"vmstate-%d" % n * 100)
        self.assertEqual(fc.alive(), 1 if style == "keepalive" else 0)

    def test_copack_with_the_pager(self) -> None:
        fc = self.cycle("copack", "uffd")
        self.assertEqual((fc.coord.stats.forks, fc.coord.stats.restores), (1, 2))
        self.assertEqual(fc.coord.stats.diffs_merged, 2)
        self.assertEqual(fc.loads[-1]["mem_backend"]["backend_type"], "Uffd")
        self.assertEqual(fc.rec.dirty_bm_path.read_bytes()[0], 0b01100000)  # pages 5 and 6
        self.assertEqual(self.live, 2)

    def test_copack_with_the_file_backend(self) -> None:
        fc = self.cycle("copack", "file")
        self.assertEqual((fc.coord.stats.forks, fc.coord.stats.restores), (1, 2))
        self.assertEqual(fc.page(fc.rec.mem_full_path, 0), b"G" * PAGE)
        self.assertEqual(fc.loads[-1]["mem_backend"],
                         {"backend_type": "File", "backend_path": str(fc.rec.mem_full_path)})

    def test_full_snapshot(self) -> None:
        fc = self.cycle("fullsnap", "file")
        self.assertEqual((fc.coord.stats.forks, fc.coord.stats.restores), (1, 2))
        own = fc.rec.snap_dir / "mem.full"
        self.assertEqual(fc.loads[0]["mem_backend"]["backend_path"], str(fc.golden))
        self.assertEqual(fc.loads[-1]["mem_backend"]["backend_path"], str(own))
        self.assertEqual(fc.page(own, 0), b"G" * PAGE)
        self.assertIn("PUT /snapshot/create Full", fc.calls)
        self.assertNotIn("PUT /snapshot/create Diff", fc.calls)
        if mem_modes.load_takes_track_keyword():
            self.assertEqual([b["track_dirty_pages"] for b in fc.loads], [False] * 3)

    def test_keep_alive(self) -> None:
        fc = self.cycle("keepalive", "file")
        self.assertEqual((fc.coord.stats.forks, fc.coord.stats.restores), (1, 2))
        self.assertEqual(len(fc.procs), 1)  # the one process lived through both parks
        self.assertEqual(fc.calls.count("PATCH /vm Resumed"), 2)
        self.assertEqual(len(fc.loads), 1)

    def test_teardown(self) -> None:
        fc = self.cycle("teardown", "uffd")
        self.assertEqual(fc.coord.stats.forks, 3)  # each wake after a teardown is a fresh fork
        self.assertEqual(len(fc.loads), 3)

    def test_a_failed_freeze_is_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td, FakeFirecracker(self, td, "copack", "uffd") as fc:
            fc.turn()
            fc.coord.merge_bin = "false"  # the merge helper fails
            fc.coord.merge_retries = 0
            self.assertFalse(fc.coord._reclaim_one_victim(emergency=True))
            self.assertEqual(fc.counts(), (1, 0))
            self.assertIsNone(fc.coord.disk_full_error)

    def test_a_failed_page_cache_drop_does_not_fail_a_whole_full_snapshot(self) -> None:
        def no_descriptor(_path: Path) -> None:
            raise OSError(errno.EMFILE, "Too many open files")

        with tempfile.TemporaryDirectory() as td, FakeFirecracker(self, td, "fullsnap", "file") as fc, \
                mock.patch.object(mem_modes, "drop_file_page_cache", no_descriptor):
            fc.turn()
            fc.freeze(self)  # asserts FROZEN and no error in the reclaim step
            self.assertEqual(fc.counts(), (0, 1))
            self.assertEqual(fc.coord.stats.diffs_merged, 1)
            self.assertEqual(fc.turn(), "thaw")

    def test_a_full_disk_in_a_full_snapshot_is_kept_for_the_row(self) -> None:
        with tempfile.TemporaryDirectory() as td, FakeFirecracker(self, td, "fullsnap", "file") as fc:
            fc.turn()

            def full(_sock: object, method: str, path: str, body: dict[str, Any]) -> str:
                fc.calls.append(f"{method} {path}")
                if path == "/snapshot/create":
                    raise RuntimeError('Firecracker PUT /snapshot/create failed (400): {"fault_message":'
                                       '"Cannot write memory file: No space left on device (os error 28)"}')
                return ""

            fc.coord._fc_ok = full  # type: ignore[method-assign]
            self.assertFalse(fc.coord._reclaim_one_victim(emergency=True))
            self.assertEqual(fc.counts(), (1, 0))
            self.assertEqual(mh.classify_end(fc.coord.disk_full_error), "disk_full")
            self.assertEqual(fc.rec.state.value, "HOT")  # resumed, as before


# --- A stop signal at any moment -----------------------------------------------------------

CHILD = """
import os, sys, time
from pathlib import Path
from benchmarks import density_stress, mem_modes
density_stress.REPO_DIR = Path(sys.argv[1])  # a tree with no .git: the commit comes from the environment
marks = Path(sys.argv[1]).parent / "marks"
marks.mkdir(exist_ok=True)
slow = float(os.environ.get("TEST_SLOW_STOP_S", "0"))
if slow:
    real_stop = mem_modes.HarnessCoordinator.stop
    def stop(self):
        (marks / "stop_started").write_text("1")
        time.sleep(slow)
        real_stop(self)
        (marks / "stop_done").write_text("1")
    mem_modes.HarnessCoordinator.stop = stop
rc = density_stress.main(sys.argv[2:])
(marks / "main_returned").write_text(str(rc))
sys.exit(rc)
"""


class Child:
    """The harness in a process of this test, signalled through its Popen object."""

    def __init__(self, case: unittest.TestCase, td: str, max_vms: int, *extra: str,
                 slow_stop_s: float = 0.0, modes: tuple[str, ...] = ("V2_uffd_noswap",)) -> None:
        case.addCleanup(self.reap)
        self.td = Path(td)
        envs = dict(os.environ, COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="DRY",
                    COPACK_RAW_DIR=str(self.td / "raw"), COPACK_COMMIT=TEST_COMMIT,
                    COPACK_PATCH_SHA="", PYTHONPATH=str(REPO), TEST_SLOW_STOP_S=str(slow_stop_s))
        envs.pop("COPACK_LEAK_PATTERNS_FILE", None)
        args = ["--runtime", "mock", "--modes", *modes, "--max-vms", str(max_vms),
                "--memory-max-mb", "4096", "--work-dir", str(self.td / "w"),
                "--nvme-mount", td, "--out-csv", str(self.td / "o" / "d.csv"),
                "--runs-dir", str(self.td / "runs"), *extra]
        self.proc = subprocess.Popen([sys.executable, "-c", CHILD, str(self.td / "no-git"), *args],
                                     cwd=td, env=envs, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
        self.out = ""

    def reap(self) -> None:
        """A failed test leaves no child behind."""
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=30)
        if self.proc.stdout is not None and not self.proc.stdout.closed:
            self.proc.stdout.close()

    def read_until(self, text: str) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.out += line
            if text in line:
                return
        raise AssertionError(f"the child ended before it printed {text!r}: {self.out[-1500:]}")

    def wait_mark(self, name: str, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not (self.td / "marks" / name).exists():
            if time.monotonic() > deadline or self.proc.poll() is not None:
                raise AssertionError(f"no mark {name}: {self.out[-1500:]}")
            time.sleep(0.01)

    def finish(self) -> int:
        try:
            rest, _ = self.proc.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.communicate()
            raise AssertionError(f"the child did not end: {self.out[-1500:]}") from None
        self.out += rest or ""
        return self.proc.returncode

    def marks(self) -> list[str]:
        return sorted(p.name for p in (self.td / "marks").iterdir())

    def rows(self, name: str = "density.jsonl") -> list[dict[str, Any]]:
        path = self.td / "runs" / "DRY" / name
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def console_log(self) -> str:
        return "".join(p.read_text() for p in sorted((self.td / "raw" / "runs" / "DRY").glob("console-*")))


class StopSignalTest(unittest.TestCase):
    def test_each_signal_in_the_ramp_ends_the_run_through_its_cleanup(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(sig=sig.name), tempfile.TemporaryDirectory() as td:
                child = Child(self, td, 2048, modes=("V2_uffd_noswap", "S0_noswap_golden"))
                child.read_until("N=64 (ok)")
                child.proc.send_signal(sig)
                self.assertEqual(child.finish(), 128 + sig, child.out[-1500:])
                rows = child.rows()
                self.assertEqual([(r["end_cause"], r["status"]) for r in rows],
                                 [("harness_error", f"DONE:stopped by {sig.name}")])
                self.assertEqual(rows[0]["procs_left"], 0)
                self.assertLess(rows[0]["n_ok"], 2048)
                self.assertIn("after_cleanup", [s["status"] for s in child.rows("density-samples.jsonl")])
                self.assertIn(f"Stopped by {sig.name}: mode V2_uffd_noswap went through its cleanup, "
                              f"its VMs were ended and its row is written; 1 mode(s) after it did not run",
                              child.out)
                self.assertEqual(child.marks(), ["main_returned"])
                self.assertEqual(len(json.loads((Path(td) / "o" / "d.summary.json").read_text())), 1)

    def test_a_signal_during_the_cleanup_does_not_cut_it_short(self) -> None:
        for sigs in ((signal.SIGTERM,), (signal.SIGINT, signal.SIGINT), (signal.SIGHUP, signal.SIGTERM)):
            with self.subTest(sigs=[s.name for s in sigs]), tempfile.TemporaryDirectory() as td:
                child = Child(self, td, 16, slow_stop_s=1.0, modes=("V2_uffd_noswap", "S0_noswap_golden"))
                child.wait_mark("stop_started")
                for sig in sigs:  # the cleanup of the mode is under way
                    child.proc.send_signal(sig)
                    time.sleep(0.1)
                self.assertEqual(child.finish(), 128 + sigs[0], child.out[-1500:])
                self.assertEqual(child.marks(), ["main_returned", "stop_done", "stop_started"])
                rows = child.rows()
                # The run had ended at its target before the signal: its row says so.
                self.assertEqual([(r["end_cause"], r["status"]) for r in rows],
                                 [("target_reached", "CAP_OK:16/16")])
                self.assertIn("its VMs were ended and its row is written; 1 mode(s) after it did not run",
                              child.out)

    def test_a_hang_up_with_the_terminal_gone(self) -> None:
        for sig in (signal.SIGHUP, signal.SIGTERM):
            with self.subTest(sig=sig.name), tempfile.TemporaryDirectory() as td:
                child = Child(self, td, 2048)
                child.read_until("N=64 (ok)")
                assert child.proc.stdout is not None
                child.proc.stdout.close()  # the terminal goes: every later print meets a closed pipe
                child.proc.send_signal(sig)
                self.assertEqual(child.proc.wait(timeout=120), 128 + sig)
                self.assertEqual([r["end_cause"] for r in child.rows()], ["harness_error"])
                self.assertIn("after_cleanup", [s["status"] for s in child.rows("density-samples.jsonl")])
                self.assertEqual(len(json.loads((Path(td) / "o" / "d.summary.json").read_text())), 1)
                self.assertEqual(child.marks(), ["main_returned"])
                self.assertIn(f"Stopped by {sig.name}", child.console_log())  # the raw log has every line

    def test_a_run_whose_terminal_goes_with_no_signal_still_ends_well(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            child = Child(self, td, 64)
            assert child.proc.stdout is not None
            child.proc.stdout.close()
            self.assertEqual(child.proc.wait(timeout=120), 0)
            self.assertEqual([r["end_cause"] for r in child.rows()], ["target_reached"])
            self.assertIn("Saved CSV", child.console_log())


def signal_at(run: MockRun, patch_target: tuple[object, str], when: Any = None,
              sig: int = signal.SIGTERM) -> MockRun:
    """Run the harness, and run its signal handler at the moment `patch_target`
    is called (and `when(args)` holds). That is what a signal at that moment does."""
    owner, name = patch_target
    real = getattr(owner, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if when is None or when(args):
            density_stress._on_stop_signal(sig, None)
        return real(*args, **kwargs)

    with mock.patch.object(owner, name, wrapper):
        return run.run()


class StopMomentTest(unittest.TestCase):
    def one_row(self, run: MockRun) -> dict[str, Any]:
        rows = run.jsonl("density.jsonl")
        self.assertEqual(len(rows), 1)
        return rows[0]

    def test_before_the_first_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = signal_at(MockRun(td, modes=("V2_uffd_noswap", "S0_noswap_golden")), (mh, "read_tuning"))
            self.assertEqual(run.rc, 128 + signal.SIGTERM)
            row = self.one_row(run)
            self.assertEqual((row["n_ok"], row["end_cause"], row["status"]),
                             (0, "harness_error", "DONE:stopped by SIGTERM"))

    def test_during_the_last_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def stop(_coord: object, _base: object) -> None:
                density_stress._on_stop_signal(signal.SIGHUP, None)

            with mock.patch.object(density_stress, "_SWEEP_HOOK", stop):
                run = MockRun(td, "--verify-sweep", "full").run()
            self.assertEqual(run.rc, 128 + signal.SIGHUP)
            row = self.one_row(run)
            self.assertEqual((row["n_ok"], row["end_cause"], row["status"]),
                             (16, "harness_error", "DONE:stopped by SIGHUP"))

    def test_during_the_settle_wait(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def later(*_a: object) -> None:
                threading.Timer(0.3, density_stress._on_stop_signal, (signal.SIGINT, None)).start()

            def after_cleanup(args: tuple[Any, ...]) -> bool:
                if args[1] == "density-samples.jsonl" and args[2].get("status") == "after_cleanup":
                    later()
                return False

            t0 = time.monotonic()
            run = signal_at(MockRun(td, "--settle-s", "20"), (mh.RunsWriter, "append_or_rescue"),
                            when=after_cleanup)
            self.assertLess(time.monotonic() - t0, 15.0)  # the wait ended at the signal
            self.assertEqual(run.rc, 128 + signal.SIGINT)
            row = self.one_row(run)
            self.assertEqual((row["end_cause"], row["status"]), ("target_reached", "CAP_OK:16/16"))
            self.assertNotIn("after_settle", [s["status"] for s in run.jsonl("density-samples.jsonl")])

    def test_ctrl_c_under_pythons_own_handler_still_writes_the_row(self) -> None:
        def interrupt(self: mem_modes.MockBaselineRunner, idx: int, mutate: bool = True) -> float:
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "rewake_and_verify", interrupt):
            try:
                run = MockRun(td, modes=("S0_noswap_golden",), max_vms=32).run()
            except KeyboardInterrupt:
                self.fail("Ctrl-C went through the harness: its row was not written")
            self.assertEqual(self.one_row(run)["status"], "DONE:stopped by SIGINT")
            self.assertEqual(run.rc, 128 + signal.SIGINT)

    def test_the_console_goes_on_when_its_stream_fails(self) -> None:
        class Gone:
            def write(self, _text: str) -> int:
                raise BrokenPipeError(errno.EPIPE, "Broken pipe")

            def flush(self) -> None:
                raise BrokenPipeError(errno.EPIPE, "Broken pipe")

        with tempfile.TemporaryDirectory() as td:
            tee = mh.ConsoleTee(Gone(), Path(td) / "console.log")
            self.assertEqual(tee.write("one\n"), 4)
            tee.flush()
            tee.write("two\n")
            tee.close()
            self.assertTrue(tee.stream_lost)
            self.assertEqual((Path(td) / "console.log").read_text(), "one\ntwo\n")


# --- What ends a run, and what the row says ---------------------------------------------------


class DiskFullTest(unittest.TestCase):
    def test_a_full_disk_is_named_whatever_layer_reports_it(self) -> None:
        for exc in (
            OSError(errno.ENOSPC, "No space left on device"),
            OSError(errno.EDQUOT, "Disk quota exceeded"),
            RuntimeError("merge_diff failed (1): merge_diff: pwrite: No space left on device"),
            RuntimeError('Firecracker PUT /snapshot/create failed (400): {"fault_message":"Cannot '
                         'write memory file: No space left on device (os error 28)"}'),
            RuntimeError("reflink copy failed: cp: error writing: Disk quota exceeded"),
            mh.DiskFull("disk: no room"),
        ):
            with self.subTest(exc=str(exc)[:40]):
                self.assertEqual(mh.classify_end(exc), "disk_full")
        self.assertEqual(mh.classify_end(RuntimeError("merge_diff failed (1): bad header")), "harness_error")
        self.assertEqual(mh.classify_end(OSError(errno.EIO, "Input/output error")), "harness_error")

    def test_failed_freezes_end_the_run_as_disk_full_and_are_counted(self) -> None:
        real = mem_modes.HarnessCoordinator._mock_freeze
        calls = [0]

        def freeze(self: mem_modes.HarnessCoordinator, rec: object) -> None:
            calls[0] += 1
            if calls[0] <= 3:  # the first freezes meet a full disk; the VM stays as it was
                raise RuntimeError("merge_diff failed (1): merge_diff: pwrite: No space left on device")
            real(self, rec)

        for mode in ("V2_uffd_noswap", "V2_fullsnap_noswap", "V2_keepalive_noswap"):
            calls[0] = 0
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(mem_modes.HarnessCoordinator, "_mock_freeze", freeze):
                run = MockRun(td, modes=(mode,), max_vms=64).run()
                last = run.csv_rows()[-1]
                self.assertEqual(last["end_cause"], "disk_full")
                self.assertGreaterEqual(int(last["freeze_failures"]), 1)
                self.assertEqual(last["status"], f"DONE:disk full: {last['freeze_failures']} freeze(s) failed")
                self.assertLess(int(last["n_ok"]), 64)
                self.assertEqual(run.rc, 0)
                row = run.jsonl("density.jsonl")[0]
                self.assertEqual((row["end_cause"], row["freeze_failures"], row["freeze_rollbacks"],
                                  row["cache_drop_failures"]),
                                 ("disk_full", int(last["freeze_failures"]), 0, 0))

    def test_a_launch_that_reports_a_full_disk_as_text(self) -> None:
        from tests.test_mem_harness_review import run_with_launch

        def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 9:
                raise RuntimeError('snapshot/load failed (400): {"fault_message":"No space left on device"}')

        with tempfile.TemporaryDirectory() as td:
            run = run_with_launch(td, hook)
            self.assertEqual(run.csv_rows()[-1]["end_cause"], "disk_full")

    def test_the_new_columns_are_the_last_ones_and_zero_without_failures(self) -> None:
        names = ["freeze_failures", "freeze_rollbacks", "cache_drop_failures"]
        # They follow dev_write_gb, where they were added. Later columns come after them.
        at = mh.DENSITY_NEW_COLUMNS.index("dev_write_gb") + 1
        self.assertEqual(mh.DENSITY_NEW_COLUMNS[at:at + 3], names)
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("V2_uffd_noswap", "S0_noswap_golden")).run()
            self.assertEqual(run.csv_header()[:23], density_stress.FIELDNAMES)
            self.assertEqual(run.csv_header()[23 + at:23 + at + 3], names)
            for row in run.csv_rows():
                self.assertEqual([row[k] for k in names], ["0", "0", "0"])


# --- Checks that refuse a run before it starts -----------------------------------------------


def tree(td: str) -> list[str]:
    return sorted(str(p.relative_to(td)) for p in Path(td).rglob("*"))


class RefusedBeforeTheStartTest(unittest.TestCase):
    def refused(self, *extra: str, modes: tuple[str, ...] = ("V2_uffd_noswap",), **envs: str) -> str:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as caught:
                MockRun(td, *extra, modes=modes).run(**envs)
            self.assertEqual(tree(td), [], "a refused run left files")
            return str(caught.exception)

    def test_a_swap_mode_with_size_zero_in_its_name(self) -> None:
        for mode in ("S1_swap_0g_golden", "S_swap_0g_unique", "S1_swap_00g_golden", "S1_swap_08g_golden"):
            with self.subTest(mode=mode):
                self.assertIn("unknown mode", self.refused(modes=(mode,)))
                with self.assertRaises(ValueError):
                    mh.swap_mb_for_mode(mode, 8)  # --swap-gb does not rescue the name
        for mode, mb in (("S1_swap_8g_golden", 8192), ("S2_swap_32g_golden", 32768),
                         ("S1_swap_10g_unique", 10240), ("S_swap_1g_golden", 1024)):
            self.assertEqual(mh.swap_mb_for_mode(mode), mb)

    def test_settle_s_has_a_range(self) -> None:
        real_sleep = time.sleep

        def short_sleep(seconds: float) -> None:  # a value that is not refused must not hold the test
            if seconds > 5:
                raise AssertionError(f"the harness went to sleep for {seconds} s")
            real_sleep(seconds)

        for value in ("inf", "-inf", "nan", "-1", "-0.001", "600.5", "1e12"):
            with self.subTest(value=value), mock.patch("time.sleep", short_sleep):
                self.assertIn("--settle-s must be from 0 to 600", self.refused(f"--settle-s={value}"))
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(MockRun(td, "--settle-s", "600", "--check-only").run().rc, 0)
            self.assertEqual(MockRun(td, "--settle-s", "0.05").run().rc, 0)

    def test_the_two_switches_of_the_environment_take_0_or_1(self) -> None:
        for name in ("COPACK_ENFORCE_EAGER", "COPACK_PROVENANCE_FAKE"):
            for value in ("yes", "true", "2", "on"):
                with self.subTest(name=name, value=value):
                    self.assertIn(f"{name} must be 0 or 1", self.refused(**{name: value}))
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(MockRun(td).run(COPACK_ENFORCE_EAGER="0").rc, 0)

    def test_the_raw_folder_is_never_the_runs_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # The logs go to <raw root>/runs/<id>/: with the runs folder at <raw root>/runs
            # they would lie beside the rows.
            with self.assertRaises(ValueError) as caught:
                MockRun(td).run(COPACK_RAW_DIR=td)
            self.assertIn("COPACK_RAW_DIR", str(caught.exception))
            self.assertEqual(tree(td), [])
            x = Path(td) / "x"
            with env(COPACK_RAW_DIR=str(x)):
                for runs_dir in (x / "runs", x, x.parent, x / "runs" / ".." / "runs"):
                    with self.subTest(runs_dir=str(runs_dir.relative_to(td))), self.assertRaises(ValueError):
                        mh.raw_root(REPO, str(runs_dir))
                self.assertEqual(mh.raw_root(REPO, str(Path(td) / "other" / "runs")), x.resolve())
                self.assertEqual(mh.raw_root(REPO, str(x / "rows")), x.resolve())


class CheckOnlyTest(unittest.TestCase):
    def argv(self, td: str, *extra: str) -> list[str]:
        modes = () if "--modes" in extra else ("--modes", "V2_uffd_noswap")
        return ["--check-only", "--work-dir", str(Path(td) / "w"), "--nvme-mount", td,
                "--out-csv", str(Path(td) / "o" / "d.csv"), "--runs-dir", str(Path(td) / "runs"),
                *modes, *extra]

    def check(self, td: str, *extra: str, meminfo: str = "SwapTotal: 0 kB\nSwapFree: 0 kB\n",
              free_gib: int = 10**6) -> int:
        (Path(td) / "meminfo").write_text(meminfo)
        out = io.StringIO()
        with env(COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="DRY", COPACK_COMMIT=TEST_COMMIT,
                 COPACK_PATCH_SHA="", COPACK_RAW_DIR=str(Path(td) / "raw"), COPACK_LEAK_PATTERNS_FILE=None), \
                mock.patch.object(density_stress, "REPO_DIR", Path(td) / "no-git"), \
                mock.patch.object(density_stress, "CGROUP_ROOT", Path(td) / "cg"), \
                mock.patch.object(density_stress, "MEMINFO_PATH", Path(td) / "meminfo"), \
                mock.patch.object(mh, "free_bytes", lambda _p: free_gib * 2**30), \
                contextlib.redirect_stdout(out):
            try:
                return density_stress.main(self.argv(td, *extra))
            finally:
                self.stdout = out.getvalue()

    def test_it_makes_every_check_and_touches_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            earlier = Path(td) / "w" / "snapshots" / "a0000" / "mem.delta"
            earlier.parent.mkdir(parents=True)
            earlier.write_bytes(b"an earlier run's snapshot")
            (Path(td) / "cg" / "bench_base_x_1").mkdir(parents=True)  # an empty cgroup of an earlier run
            before = tree(td)
            # The default runtime: the checks of a real run, and no VM, cgroup or file.
            self.assertEqual(self.check(td, "--modes", "V2_uffd_noswap", "V2_fullsnap_noswap",
                                        "S0_noswap_golden"), 0)
            self.assertEqual(tree(td), sorted(before + ["meminfo"]))
            self.assertEqual(earlier.read_bytes(), b"an earlier run's snapshot")
            self.assertIn("every check passed for 3 mode(s) with 1024 VMs", self.stdout)
            self.assertIn("a run would remove 1 cgroup(s)", self.stdout)
            # With the mock runtime too (a mock run empties the snapshots folder).
            self.assertEqual(self.check(td, "--runtime", "mock"), 0)
            self.assertEqual(tree(td), sorted(before + ["meminfo"]))

    def test_each_check_of_a_real_run_can_refuse(self) -> None:
        cases: list[tuple[tuple[str, ...], type[BaseException], str]] = [
            (("--modes", "V2_uffd_swap"), ValueError, "unknown mode"),
            (("--modes", "S1_swap_8g_golden"), ValueError, "asks for 8192 MiB of swap"),
            (("--max-vms", "4096"), ValueError, ""),
            (("--settle-s", "601"), ValueError, "--settle-s"),
            (("--fd-limit", "10"), ValueError, "--fd-limit must be at least 64"),
            (("--block=-1",), ValueError, "--block"),
        ]
        for extra, kind, text in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(kind) as caught:
                    self.check(td, *extra)
                self.assertIn(text, str(caught.exception))
                self.assertEqual(tree(td), ["meminfo"])

    def test_old_cgroups_a_csv_with_another_header_and_a_full_disk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            busy = Path(td) / "cg" / "bench_fc2_y_2"
            busy.mkdir(parents=True)
            (busy / "cgroup.procs").write_text("4242\n")
            with self.assertRaises(RuntimeError) as caught:
                self.check(td)
            self.assertIn("earlier run", str(caught.exception))
            # "clean" would kill and remove; a check only says so.
            self.assertEqual(self.check(td, "--stale-cgroups", "clean"), 0)
            self.assertFalse((busy / "cgroup.kill").exists())
            self.assertTrue(busy.exists())
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "o" / "d.csv"
            csv_path.parent.mkdir()
            csv_path.write_text("workload,mode\ncalib_c,x\n")
            with self.assertRaises(ValueError) as caught:
                self.check(td)
            self.assertIn("another header", str(caught.exception))
            self.assertEqual(csv_path.read_text(), "workload,mode\ncalib_c,x\n")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(mh.DiskFull):  # 1,024 full memory files do not fit in 10 GiB
                self.check(td, "--modes", "V2_fullsnap_noswap", free_gib=10)
            self.assertEqual(self.check(td, "--modes", "V2_uffd_noswap", free_gib=10), 0)

    def test_enough_host_swap_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb = 9 * 1024 * 1024
            self.assertEqual(self.check(td, "--modes", "S1_swap_8g_golden",
                                        meminfo=f"SwapTotal: {kb} kB\nSwapFree: {kb} kB\n"), 0)


class SetupSwitchTest(unittest.TestCase):
    """SETUP_STEPS=none names no step, so the script changes nothing in any of these runs."""

    def run_setup(self, **switches: str) -> subprocess.CompletedProcess[str]:
        envs = {k: v for k, v in os.environ.items()
                if k not in ("DRY_RUN", "SWAP_RESIZE", "ALLOW_ROOT_DISK", "TUNED_SWAP", "SWAP_GB")}
        envs.update({"SETUP_STEPS": "none", **switches})
        return subprocess.run(["bash", str(SETUP)], env=envs, capture_output=True, text=True, timeout=60)

    def test_a_switch_takes_0_or_1_only(self) -> None:
        for name in ("DRY_RUN", "SWAP_RESIZE", "ALLOW_ROOT_DISK", "TUNED_SWAP"):
            for value in ("true", "yes", "2", "01", "on", " 1"):
                with self.subTest(name=name, value=value):
                    res = self.run_setup(**{name: value})
                    self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
                    self.assertIn(f"{name} must be 0 or 1", res.stderr)
                    self.assertEqual(res.stdout, "")  # stopped before any step
            for value in ("0", "1", ""):  # empty is the default
                with self.subTest(name=name, value=value):
                    res = self.run_setup(**{name: value})
                    self.assertEqual(res.returncode, 0, res.stderr)

    def test_the_tuned_step_does_not_read_yes_as_put_back(self) -> None:
        res = self.run_setup(TUNED_SWAP="yes", DRY_RUN="1", SETUP_STEPS="tuned")
        self.assertEqual(res.returncode, 2)
        self.assertNotIn("4b", res.stdout)


# --- The leak rule ---------------------------------------------------------------------------------


class SourceTreeTest(unittest.TestCase):
    def git(self, cwd: Path, *args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", *args], cwd=cwd,
                              capture_output=True, text=True, check=True).stdout.strip()

    def test_the_git_route_is_taken_only_when_the_tree_is_its_own_repository(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            outer = Path(td).resolve() / "outer"
            kit = outer / "kit"
            kit.mkdir(parents=True)
            (kit / "file.txt").write_text("x\n")
            self.git(outer, "init", "-q")
            self.git(outer, "add", ".")
            self.git(outer, "commit", "-q", "-m", "c")
            head = self.git(outer, "rev-parse", "HEAD")
            with env(COPACK_COMMIT=None, COPACK_PATCH_SHA=None):
                state = mh.source_state(outer)
                self.assertEqual((state.route, state.commit), ("git", head))
                # A kit's tree unpacked inside another repository has no commit of its own.
                with self.assertRaises(RuntimeError) as caught:
                    mh.source_state(kit)
                self.assertIn("found none", str(caught.exception))
            with env(COPACK_COMMIT=TEST_COMMIT, COPACK_PATCH_SHA=""):
                state = mh.source_state(kit)
                self.assertEqual((state.route, state.commit, state.patch_sha), ("env", TEST_COMMIT, ""))
                with self.assertRaises(RuntimeError):  # the repository itself: both routes, and they differ
                    mh.source_state(outer)

    def test_the_harness_runs_from_a_tree_inside_another_repository(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            outer = Path(td).resolve()
            self.git(outer, "init", "-q")
            self.git(outer, "commit", "-q", "--allow-empty", "-m", "c")
            # MockRun runs the harness from <its folder>/no-git: here a plain folder
            # inside the repository `outer`, with the commit in the environment.
            (outer / "kit" / "no-git").mkdir(parents=True)
            run = MockRun(str(outer / "kit")).run()
            self.assertEqual(run.rc, 0)
            self.assertEqual(run.jsonl("density.jsonl")[0]["commit"], TEST_COMMIT)


class LeakRuleTest(unittest.TestCase):
    def refused(self, value: object) -> str:
        with env(COPACK_LEAK_PATTERNS_FILE=None), self.assertRaises(ValueError) as caught:
            mh.leak_check({"col": value}, where="row")
        self.assertIn("row.col", str(caught.exception))
        self.assertIn("nothing was written", str(caught.exception))
        return str(caught.exception)

    def passes(self, value: object) -> None:
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            mh.leak_check({"col": value})

    def test_a_value_is_a_string_a_number_a_bool_or_null(self) -> None:
        class Label:
            def __str__(self) -> str:
                return "/srv/x"

        for value in (Path("/srv/x"), b"/srv/x", {1, 2}, Label(), object(), 1 + 2j):
            with self.subTest(kind=type(value).__name__):
                # The wording up to here is also that of the shared leak check.
                self.assertIn("a value is a string, a number", self.refused(value))
        for value in ("text", 7, 1.5, True, False, None, [1, "a", None], {"k": [2.5]}, (1, 2)):
            self.passes(value)

    def test_the_csv_writer_writes_no_value_it_did_not_check(self) -> None:
        with tempfile.TemporaryDirectory() as td, env(COPACK_LEAK_PATTERNS_FILE=None):
            runs = mh.RunsWriter(str(Path(td) / "runs"), "DRY", raw_dir=Path(td) / "raw")
            out = Path(td) / "d.csv"
            writer = mh.CheckedCsv(out, ["a", "b"], runs)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(writer.writerow({"a": 1, "b": Path("/srv/x")}))
            self.assertTrue(writer.writerow({"a": 1, "b": "fine"}))
            writer.close()
            self.assertEqual(out.read_text().splitlines(), ["a,b", "1,fine"])
            self.assertEqual(runs.rescued, 1)

    def test_an_address_and_the_grouped_account_form_are_refused_in_every_value(self) -> None:
        for value in (DOC_ADDRESS, f"up at {DOC_ADDRESS}:8000", "1.2.3.4", f"host={DOC_ADDRESS}",
                      "999.1.1.1", "1.2.3.4.5", "127.0.0.1.5"):
            with self.subTest(value=value):
                self.assertIn("an IPv4 address", self.refused(value))
        for value in (GROUPED, GROUPED.replace("-", " "), f"owner {GROUPED}", f"id={GROUPED};x=1"):
            with self.subTest(value=value):
                self.refused(value)
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            for nested in ({"a": {"b": [1, DOC_ADDRESS]}}, [[GROUPED]], {"a": (None, {"b": GROUPED})}):
                with self.assertRaises(ValueError):
                    mh.leak_check(nested)
        for value in ("127.0.0.1", "0.0.0.0", "1.2.3", "1.11.0", "0.0.0-test",
                      "6.8.0-1015-test", "2026-12-19T03:39:49Z", "2026-12-19", GROUPED + "5",
                      "a" + GROUPED, GROUPED[:-1], "1234-5678", "CAP_OK:1024/1024", 1.5, 1024):
            with self.subTest(value=value):
                self.passes(value)

    def test_a_host_label_with_an_address_reaches_no_file(self) -> None:
        for label in (DOC_ADDRESS, GROUPED):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError):
                    MockRun(td).run(COPACK_PROVENANCE_FAKE="0", COPACK_HOST_CLASS=label)
                self.assertFalse((Path(td) / "runs").exists())
                for path in (p for p in Path(td).rglob("*") if p.is_file() and p.suffix in (".csv", ".json")):
                    self.assertNotIn(label, path.read_text(), path.name)

    def test_a_version_of_four_numbers_is_spelled_so_that_it_passes(self) -> None:
        self.assertEqual(mh.spell_version("5.10.0.123-generic"), "5.10.0-123-generic")
        self.assertEqual(mh.spell_version("6.8.0-1015-test"), "6.8.0-1015-test")
        self.assertEqual(mh.spell_version("1.11.0"), "1.11.0")
        self.passes(mh.spell_version("5.10.0.123-generic"))
        with env(COPACK_PROVENANCE_FAKE="0", COPACK_LEAK_PATTERNS_FILE=None, COPACK_EXPERIMENT_ID="DRY"), \
                mock.patch("platform.release", return_value="5.10.0.123-generic"):
            row = mh.provenance("density", 1, {"cell_extra": {}}, commit=TEST_COMMIT, diff="",
                                harness_version="0.0.1", fc_version="1.2.3.4")
        self.assertEqual((row["kernel"], row["fc_version"]), ("5.10.0-123-generic", "1.2.3-4"))

    def test_an_added_diff_line_that_starts_with_two_plus_signs_is_checked(self) -> None:
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            mh.leak_check_diff(HUNK)
            mh.leak_check_diff(HUNK + "+++counter\n")  # an added line "++counter"
            for added in ("+++p = '/srv/x'\n", "++ /srv/x\n", f"+++{DOC_ADDRESS}\n", f"++++ {GROUPED}\n"):
                with self.subTest(added=added):
                    with self.assertRaises(ValueError) as caught:
                        mh.leak_check_diff(HUNK + added)
                    self.assertIn("line 7", str(caught.exception))
            # The header of a second file is not read as an added line "++ b/y.py".
            second = "diff --git a/y.py b/y.py\n--- a/y.py\n+++ b/y.py\n@@ -1 +1 @@\n-a\n+b\n"
            mh.leak_check_diff(HUNK + second)
            with self.assertRaises(ValueError):
                mh.leak_check_diff(HUNK + second + "+c = '/srv/x'\n")
            # Removed and context lines are in the commit already.
            mh.leak_check_diff(HUNK + "-p = '/srv/x'\n p = '/srv/x'\n")
            with self.assertRaises(ValueError):  # no hunk: its added lines cannot be told
                mh.leak_check_diff("+p = 1\n")
            mh.leak_check_diff("")

    def test_a_decimal_inside_a_text_value_is_rounded_to_6_places(self) -> None:
        long_decimal = float("12." + D12)
        self.assertEqual(mh.cell_extra_text({"mem_high_pct": long_decimal, "n": 3, "label": "x"}),
                         "label=x;mem_high_pct=12.123457;n=3")
        self.assertEqual(mh.cell_extra_text({"a": 0.5, "b": 1e-9}), "a=0.5;b=0.0")
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--memory-high-pct", "12." + D12).run()
            self.assertEqual(run.rc, 0)
            row = run.jsonl("density.jsonl")[0]
            self.assertIn("mem_high_pct=12.123457;", row["cell_extra"])
            for path in sorted((Path(td) / "runs" / "DRY").iterdir()) + [run.csv_path]:
                self.assertNotIn(D12, path.read_text(), path.name)


if __name__ == "__main__":
    unittest.main()
