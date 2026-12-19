"""Edge cases of the memory harness, one class for each.

A tree with no .git, the first API request to a new VM, signals and old
cgroups, a second run into the same folder, the full-snapshot and keep-alive
styles on Firecracker paths, mode names, what a row says about the end of a
run, the samples around a run, the checks before any VM, the leak rule for
every file under results/, and the page check.
"""

from __future__ import annotations

import errno
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from copack_agents.cgroup import CgroupSnapshot, CgroupV2Controller
from copack_agents.config import CoordinatorConfig, PathsConfig
from copack_agents.fc_coordinator import FCCoordinator, fc_api_request
from tests.test_mem_harness_common import TEST_COMMIT, MockRun, env

REPO = Path(__file__).resolve().parents[1]
IN_A_CLONE = (REPO / ".git").exists()  # false in an export of the tree, such as a kit ships


def mock_paths(td: str) -> PathsConfig:
    w = Path(td) / "w"
    return PathsConfig(
        work_dir=str(w), snapshots_dir=str(w / "snapshots"), sockets_dir=str(w / "sockets"),
        logs_dir=str(w / "logs"), golden_dir=str(w / "golden"), kv_dir=str(w / "kv"),
        diff_ring_path=str(Path(td) / "diff.slot"), io_gate_path=str(Path(td) / "gate.shm"),
        phase_map_path=str(Path(td) / "phases.json"),
    )


# --- A tree with no .git ----------------------------------------------------------


class NoGitTest(unittest.TestCase):
    def test_env_route_gives_commit_and_patch_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td, \
                env(COPACK_COMMIT=TEST_COMMIT, COPACK_PATCH_SHA="0123456789abcdef"):
            st = mh.source_state(td)
        self.assertEqual((st.commit, st.patch_sha, st.diff, st.route),
                         (TEST_COMMIT, "0123456789abcdef", "", "env"))

    def test_both_routes_missing_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as td, env(COPACK_COMMIT=None, COPACK_PATCH_SHA=None):
            with self.assertRaises(RuntimeError) as caught:
                mh.source_state(td)
        self.assertIn("COPACK_COMMIT", str(caught.exception))

    @unittest.skipUnless(IN_A_CLONE, "needs the git clone: an export of the tree has no .git")
    def test_both_routes_that_differ_refuse(self) -> None:
        with env(COPACK_COMMIT="f" * 40, COPACK_PATCH_SHA=None):
            with self.assertRaises(RuntimeError):
                mh.source_state(REPO)
        with env(COPACK_COMMIT=None, COPACK_PATCH_SHA="ffffffffffffffff"):
            with self.assertRaises(RuntimeError):
                mh.source_state(REPO)

    @unittest.skipUnless(IN_A_CLONE, "needs the git clone: an export of the tree has no .git")
    def test_both_routes_that_agree_pass(self) -> None:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        with env(COPACK_COMMIT=head, COPACK_PATCH_SHA=None):
            self.assertEqual(mh.source_state(REPO).route, "git")

    def test_bad_values_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for commit, sha in (("abc", ""), (TEST_COMMIT, "xyz")):
                with env(COPACK_COMMIT=commit, COPACK_PATCH_SHA=sha):
                    with self.assertRaises(RuntimeError):
                        mh.source_state(td)

    def test_harness_runs_from_a_tree_with_no_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td).run(COPACK_PATCH_SHA="00112233445566ff")
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual(run.rc, 0)
            self.assertEqual((row["commit"], row["patch_sha"], row["dirty"]),
                             (TEST_COMMIT, "00112233445566ff", 1))


# --- The first API request to a new VM ----------------------------------------------


def read_whole_request(conn: socket.socket) -> bytes:
    """One HTTP request from a connection: its head, and as many bytes of body as
    Content-Length names. The client writes the head and the body with two sends."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            return data
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
    while len(body) < length:
        chunk = conn.recv(65536)
        if not chunk:
            break
        body += chunk
    return head + b"\r\n\r\n" + body


class SlowListener:
    """A unix socket that binds at once and listens only after `delay` seconds,
    as a server does between its bind and its listen."""

    def __init__(self, path: Path, delay: float) -> None:
        self.path = path
        self.request = b""
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(path))
        self.thread = threading.Thread(target=self._serve, args=(delay,), daemon=True)
        self.thread.start()

    def _serve(self, delay: float) -> None:
        time.sleep(delay)
        self.sock.listen(1)
        conn, _ = self.sock.accept()
        # The whole request, before the answer and the close. One read can return with the
        # head alone. A close at that point breaks the client's write of the body, and
        # that is the stand-in's fault: a server answers a request that it has read.
        self.request = read_whole_request(conn)
        conn.sendall(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
        conn.close()
        self.sock.close()  # one request is all it serves


class FirstRequestTest(unittest.TestCase):
    def test_a_refused_connect_is_retried_until_the_socket_listens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "api.sock"
            server = SlowListener(sock, 0.3)
            st, _raw = mh.retry_first_request(
                lambda: fc_api_request(sock, "PUT", "/snapshot/load", {}), time.monotonic() + 10.0)
            self.assertEqual(st, 204)
            server.thread.join(timeout=10.0)
            # The stand-in answered a request that it had read whole: the head and the body.
            self.assertTrue(server.request.startswith(b"PUT /snapshot/load "), server.request[:40])
            self.assertTrue(server.request.endswith(b"\r\n\r\n{}"), server.request[-20:])

    def test_the_stand_in_reads_a_request_that_comes_in_two_writes(self) -> None:
        # The HTTP client writes the head and the body of a request with two sends. A stand-in
        # that answered and closed after one read broke the second send on a busy host.
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "api.sock"
            server = SlowListener(sock, 0.0)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.addCleanup(client.close)
            client.settimeout(10.0)
            mh.retry_first_request(lambda: client.connect(str(sock)), time.monotonic() + 10.0)
            client.sendall(b"PUT /snapshot/load HTTP/1.1\r\nContent-Length: 2\r\n\r\n")
            time.sleep(0.1)  # the stand-in has the head now, and must wait for the body
            client.sendall(b"{}")
            self.assertTrue(client.recv(65536).startswith(b"HTTP/1.1 204 "))
            server.thread.join(timeout=10.0)
            self.assertTrue(server.request.endswith(b"\r\n\r\n{}"), server.request[-20:])

    def test_the_deadline_ends_the_wait(self) -> None:
        def refuse() -> None:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")
        t0 = time.monotonic()
        with self.assertRaises(ConnectionRefusedError):
            mh.retry_first_request(refuse, time.monotonic() + 0.2)
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_a_dead_process_ends_the_wait(self) -> None:
        class Dead:
            returncode = 1

            def poll(self) -> int:
                return 1

        def refuse() -> None:
            raise FileNotFoundError(errno.ENOENT, "gone")
        with self.assertRaises(RuntimeError):
            mh.retry_first_request(refuse, time.monotonic() + 30.0, Dead())

    def test_launch_and_init_retries_its_first_request(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runner = density_stress.UnscheduledBaselineRunner.__new__(density_stress.UnscheduledBaselineRunner)
            runner.mode, runner.workload, runner.paths = "S0_noswap_golden", "calib_c", mock_paths(td)
            runner.guest_mem_mb, runner.use_golden = 672, True
            runner.golden_vmstate = runner.golden_mem = Path(td) / "golden"
            runner.slot_dir = Path(td)
            runner.slot_vsock = Path(td) / "v.sock"
            runner.ledger, runner.times = None, mh.StepTimes()
            runner._lock, runner._procs = threading.Lock(), {}

            class Proc:
                returncode = None

                def poll(self) -> None:
                    return None

            runner.cgroup = mock.Mock()
            runner.cgroup.spawn_in_cgroup.return_value = Proc()
            calls = {"n": 0}

            def api(*_a: object, **_k: object) -> tuple[int, str]:
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")
                return 204, ""

            with mock.patch.object(density_stress, "fc_api_request", api), \
                    mock.patch.object(density_stress, "wait_file", lambda *a, **k: None), \
                    mock.patch.object(density_stress, "wait_guest_ready", lambda *a, **k: 1.0), \
                    mock.patch.object(density_stress, "vsock_rpc", lambda *a, **k: "OK 2 9344"):
                runner.launch_and_init(0)
            self.assertEqual(calls["n"], 3)


# --- Signals and old cgroups ------------------------------------------------------------

CHILD = """
import sys
from pathlib import Path
from benchmarks import density_stress
density_stress.REPO_DIR = Path(sys.argv[1])  # a tree with no .git: the commit comes from the environment
sys.exit(density_stress.main(sys.argv[2:]))
"""


class SignalTest(unittest.TestCase):
    def test_sigterm_ends_the_run_through_its_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            envs = dict(os.environ, COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="DRY",
                        COPACK_RAW_DIR=str(Path(td) / "raw"), COPACK_COMMIT=TEST_COMMIT,
                        COPACK_PATCH_SHA="", PYTHONPATH=str(REPO))
            envs.pop("COPACK_LEAK_PATTERNS_FILE", None)
            args = ["--runtime", "mock", "--modes", "V2_uffd_noswap", "--max-vms", "2048",
                    "--memory-max-mb", "4096", "--work-dir", str(Path(td) / "w"),
                    "--nvme-mount", td, "--out-csv", str(Path(td) / "o" / "d.csv"),
                    "--runs-dir", str(Path(td) / "runs")]
            # The child is this test's own process; it is signalled through its Popen object.
            child = subprocess.Popen([sys.executable, "-c", CHILD, str(Path(td) / "no-git"), *args],
                                     cwd=str(Path(td)),
                                     env=envs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert child.stdout is not None
            for line in child.stdout:
                if "N=64 (ok)" in line:
                    break
            child.send_signal(signal.SIGTERM)
            out, _ = child.communicate(timeout=120)
            self.assertEqual(child.returncode, 128 + signal.SIGTERM, out[-2000:])
            rows = [json.loads(x) for x in (Path(td) / "runs" / "DRY" / "density.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["end_cause"], "harness_error")
            self.assertEqual(rows[0]["status"], "DONE:stopped by SIGTERM")
            self.assertIn("its VMs were ended and its row is written", out)

    def test_old_cgroups_with_processes_refuse_the_start(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cg"
            (root / "bench_fc2_calib_c_V2_uffd_noswap_1").mkdir(parents=True)
            (root / "bench_fc2_calib_c_V2_uffd_noswap_1" / "cgroup.procs").write_text("4242\n")
            out_csv = Path(td) / "o" / "d.csv"
            with mock.patch.object(density_stress, "CGROUP_ROOT", root), \
                    env(COPACK_RAW_DIR=str(Path(td) / "raw"), COPACK_EXPERIMENT_ID="DRY"):
                with self.assertRaises(RuntimeError) as caught:
                    density_stress.main(["--modes", "V2_uffd_noswap", "--runs-dir", "",
                                         "--work-dir", str(Path(td) / "w"), "--out-csv", str(out_csv)])
            self.assertIn("earlier run", str(caught.exception))
            self.assertFalse(out_csv.exists())
            self.assertFalse((Path(td) / "w").exists())

    def test_clean_kills_old_processes_and_removes_empty_groups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench_base_x_1").mkdir()
            (root / "other_group").mkdir()
            self.assertEqual(mh.clear_stale_cgroups(root, "refuse"), ["bench_base_x_1"])
            self.assertTrue((root / "other_group").exists())
            busy = root / "bench_fc2_y_2"
            busy.mkdir()
            (busy / "cgroup.procs").write_text("4242\n")
            with self.assertRaises(RuntimeError):  # a plain folder cannot be removed with a file in it
                mh.clear_stale_cgroups(root, "clean")
            self.assertEqual((busy / "cgroup.kill").read_text(), "1\n")


# --- A second run into the same folder -------------------------------------------------


class SecondRunTest(unittest.TestCase):
    def test_a_second_run_appends(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            first = MockRun(td).run()
            n1 = len(first.csv_rows())
            second = MockRun(td).run()
            rows = second.csv_rows()
            self.assertEqual(len(rows), 2 * n1)
            self.assertEqual(len({r["run_id"] for r in rows}), 2)
            self.assertEqual(len(second.summary()), 2)
            self.assertEqual(second.csv_header()[:23], density_stress.FIELDNAMES)

    def test_another_header_stops_before_any_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td)
            run.csv_path.parent.mkdir(parents=True)
            run.csv_path.write_text("workload,mode\ncalib_c,x\n")
            with self.assertRaises(ValueError):
                run.run()
            self.assertEqual(run.csv_path.read_text(), "workload,mode\ncalib_c,x\n")
            self.assertFalse((Path(td) / "work" / "golden_calib_c").exists())

    def test_a_summary_that_is_not_a_list_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td)
            run.csv_path.parent.mkdir(parents=True)
            run.csv_path.with_suffix(".summary.json").write_text('{"a": 1}')
            with self.assertRaises(ValueError):
                run.run()


# --- The full-snapshot and keep-alive styles on Firecracker paths, with a stand-in API ---------------


def fc_coord(td: str, style: str) -> tuple[mem_modes.HarnessCoordinator, object, list[str]]:
    cfg = CoordinatorConfig(backend="file", cgroup_name="bench_t", memory_max_mb=1024,
                            guest_mem_mb=672, paths=mock_paths(td))
    coord = mem_modes.HarnessCoordinator(cfg, mock_runtime=True, style=style)
    rec = coord.register_agent("a0000", 1, tier_mb=672)
    calls: list[str] = []
    return coord, rec, calls


class PausedVmTest(unittest.TestCase):
    def _api(self, calls: list[str], fail: set[str]):  # type: ignore[no-untyped-def]
        def fc_ok(_sock: object, method: str, path: str, body: dict) -> str:
            key = f"{method} {path} {body.get('state') or body.get('snapshot_type') or ''}".strip()
            calls.append(key)
            if key in fail:
                raise RuntimeError(f"stand-in: {key} failed")
            if path == "/snapshot/create":
                Path(body["snapshot_path"]).write_bytes(b"VMSTATE")
                Path(body["mem_file_path"]).write_bytes(b"\x01" * 8192)
            return ""
        return fc_ok

    def test_full_snapshot_failure_resumes_the_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord, rec, calls = fc_coord(td, "fullsnap")
            rec.state = rec.state.HOT
            coord._fc_ok = self._api(calls, {"PUT /snapshot/create Full"})  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                coord._freeze_full(rec)
            self.assertEqual(calls, ["PATCH /vm Paused", "PUT /snapshot/create Full", "PATCH /vm Resumed"])
            self.assertEqual(rec.state.value, "HOT")
            self.assertFalse((rec.snap_dir / "mem.full.new").exists())

    def test_a_vm_that_cannot_resume_is_not_left_hot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord, rec, calls = fc_coord(td, "fullsnap")
            rec.state = rec.state.HOT
            coord._fc_ok = self._api(calls, {"PUT /snapshot/create Full", "PATCH /vm Resumed"})  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                coord._freeze_full(rec)
            self.assertEqual(rec.state.value, "ERROR")

    def test_keepalive_failure_resumes_the_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord, rec, calls = fc_coord(td, "keepalive")
            coord._fc_ok = self._api(calls, {"PUT /snapshot/create Diff"})  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                coord._park_keepalive(rec)
            self.assertEqual(calls[-1], "PATCH /vm Resumed")

    def test_full_snapshot_drops_its_page_cache_after_the_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord, rec, calls = fc_coord(td, "fullsnap")
            coord._fc_ok = self._api(calls, set())  # type: ignore[method-assign]
            dropped: list[Path] = []
            with mock.patch.object(mem_modes, "drop_file_page_cache", dropped.append):
                coord._freeze_full(rec)
            self.assertEqual(dropped, [rec.snap_dir / "mem.full"])
            self.assertTrue((rec.snap_dir / "mem.full").exists())

    def test_full_snapshot_loads_without_dirty_tracking_when_it_can(self) -> None:
        seen: list[dict] = []

        def with_kw(self: object, rec: object, g_mem: Path, *, track_dirty_pages: bool = True) -> None:
            seen.append({"track_dirty_pages": track_dirty_pages})

        def without_kw(self: object, rec: object, g_mem: Path) -> None:
            seen.append({})

        with tempfile.TemporaryDirectory() as td:
            for fake, want in ((with_kw, {"track_dirty_pages": False}), (without_kw, {})):
                seen.clear()
                with mock.patch.object(FCCoordinator, "_launch_and_load_snapshot", fake):
                    coord, rec, _ = fc_coord(td, "fullsnap")
                    coord._launch_and_load_snapshot(rec, Path(td) / "g")
                    self.assertEqual(seen, [want])
                    copack, rec2, _ = fc_coord(td, "copack")
                    seen.clear()
                    copack._launch_and_load_snapshot(rec2, Path(td) / "g")
                    self.assertEqual(seen, [{"track_dirty_pages": True} if fake is with_kw else {}])

    def test_the_row_says_how_the_full_snapshot_ran(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = MockRun(td, "--verify-sweep", "full", modes=("V2_fullsnap_noswap",)).run().jsonl("density.jsonl")[0]
            self.assertIn("snap_cache_drop=1", row["cell_extra"])
            self.assertIn("snap_track_dirty=", row["cell_extra"])


# --- Mode names ------------------------------------------------------------------------------


class ModeNameTest(unittest.TestCase):
    def test_typing_errors_are_refused_before_any_vm(self) -> None:
        for bad in ("V2_fulsnap_noswap", "S_swp_golden", "V2_uffd", "S1_swap_8g", "V2_teardown_swap",
                    "S0_noswap_golden_x", ""):
            with self.subTest(mode=bad), tempfile.TemporaryDirectory() as td:
                run = MockRun(td, modes=(bad,))
                with self.assertRaises(ValueError):
                    run.run()
                self.assertFalse(run.csv_path.exists())

    def test_every_known_mode_passes(self) -> None:
        for good in ("S0_noswap_unique", "S3_swap_32g_unique", "S0_noswap_golden", "S1_swap_8g_golden",
                     "S2_swap_32g_golden", "S_swap_golden", "S_swap_96g_golden", "V2_file_noswap",
                     "V2_uffd_noswap", "V2_smart_uffd_noswap", "V2_fullsnap_noswap",
                     "V2_keepalive_noswap", "V2_teardown_noswap"):
            self.assertEqual(mh.check_mode(good), good)


# --- What a row says ---------------------------------------------------------------------------


def run_with_launch(td: str, hook, *extra: str, modes=("S0_noswap_golden",), max_vms: int = 32):  # type: ignore[no-untyped-def]
    real = mem_modes.MockBaselineRunner.launch_and_init

    def launch(self: mem_modes.MockBaselineRunner, idx: int) -> float:
        hook(self, idx)
        return real(self, idx)

    with mock.patch.object(mem_modes.MockBaselineRunner, "launch_and_init", launch):
        return MockRun(td, *extra, modes=modes, max_vms=max_vms).run()


def vsock_rpc(*_a: object) -> None:  # named as the guest call, so its timeout is an rpc_timeout
    raise TimeoutError("guest did not answer")


class EndCauseTest(unittest.TestCase):
    def last(self, run: MockRun) -> dict[str, str]:
        return run.csv_rows()[-1]

    def test_target_reached(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td).run()
            self.assertEqual((self.last(run)["end_cause"], run.rc), ("target_reached", 0))
            self.assertEqual(run.jsonl("density.jsonl")[0]["end_cause"], "target_reached")
            self.assertEqual(self.last(run)["swap_full"], "0")

    def test_a_launch_error_in_the_wave_of_an_oom_kill_is_an_oom_kill(self) -> None:
        def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 19:
                self.cgroup.snapshot = lambda: CgroupSnapshot(oom_kill_events=2)  # type: ignore[method-assign]
                raise RuntimeError("Connection refused")
        with tempfile.TemporaryDirectory() as td:
            run = run_with_launch(td, hook)
            self.assertEqual(self.last(run)["end_cause"], "oom_kill")
            self.assertTrue(self.last(run)["status"].startswith("DONE:OOM (2 kills)"))
            self.assertEqual(run.rc, 0)

    def test_each_cause_from_its_error(self) -> None:
        from copack_agents.active_set import AdmissionTimeoutError
        cases = {
            "admission_timeout": AdmissionTimeoutError("cap stayed full"),
            "harness_error": RuntimeError("boom"),
            "disk_full": OSError(errno.ENOSPC, "No space left on device"),
        }
        for cause, err in cases.items():
            def hook(self: mem_modes.MockBaselineRunner, idx: int, err: BaseException = err) -> None:
                if idx == 10:
                    raise err
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as td:
                run = run_with_launch(td, hook)
                self.assertEqual(self.last(run)["end_cause"], cause)
                self.assertEqual(run.rc, 1 if cause in mh.FAILED_END_CAUSES else 0)

        def rpc_hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 10:
                vsock_rpc()
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(self.last(run_with_launch(td, rpc_hook))["end_cause"], "rpc_timeout")
        self.assertEqual(mh.classify_end(TimeoutError("x")), "step_timeout")

    def test_a_failed_sweep_exits_non_zero(self) -> None:
        def damage(coord: object, base: object) -> None:
            assert isinstance(base, mem_modes.MockBaselineRunner)
            base._guests[3].page_gen[1] = 99  # its expected content no longer matches
        with tempfile.TemporaryDirectory() as td, mock.patch.object(density_stress, "_SWEEP_HOOK", damage):
            run = MockRun(td, "--verify-sweep", "full", modes=("S0_noswap_golden",)).run()
            self.assertEqual(self.last(run)["end_cause"], "sweep_failed")
            self.assertEqual(run.rc, 1)

    def test_the_end_cause_list_is_closed(self) -> None:
        self.assertEqual(mh.END_CAUSES, (
            "target_reached", "oom_kill", "admission_timeout", "rpc_timeout", "step_timeout",
            "ttft_limit", "sweep_failed", "disk_full", "harness_error"))

    def test_swap_full(self) -> None:
        self.assertEqual(mh.swap_is_full(8192, 8192.0, {}), 1)
        self.assertEqual(mh.swap_is_full(98304, 17761.7, {"max": 0, "fail": 0}), 0)
        self.assertEqual(mh.swap_is_full(98304, 100.0, {"fail": 3}), 1)
        self.assertEqual(mh.swap_is_full(0, 0.0, {"fail": 3}), 0)

    def test_check_line_with_fewer_vms_than_the_sample(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(self.last(MockRun(td, max_vms=64).run())["status"], "CAP_OK:64/64")

    def test_block_golden_hash_and_ledger_kind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--block", "3").run(COPACK_BLOCK="9")
            row = run.jsonl("density.jsonl")[0]
            self.assertIn("block=3", row["cell_extra"])
            self.assertEqual(row["block"], 3)
            self.assertRegex(row["golden_sha"], r"^[0-9a-f]{32}$")
            self.assertEqual(row["ledger_check"], "none")
        with tempfile.TemporaryDirectory() as td:
            row = MockRun(td, "--verify-sweep", "full").run(COPACK_BLOCK="9").jsonl("density.jsonl")[0]
            self.assertIn("block=9", row["cell_extra"])
            self.assertEqual(row["ledger_check"], "gen")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                MockRun(td).run(COPACK_BLOCK="x7")

    def test_a_run_time_pattern_is_named_by_its_number(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pats = Path(td) / "p.txt"
            pats.write_text("# comment\nfirstmark\nzorbyx[0-9]+\n")
            with env(COPACK_LEAK_PATTERNS_FILE=str(pats)):
                with self.assertRaises(ValueError) as caught:
                    mh.leak_check({"k": "zorbyx7"})
            self.assertIn("pattern 2", str(caught.exception))  # named by its number, never by its text
            self.assertNotIn("zorbyx", str(caught.exception))


# --- Samples that bound the host-wide change --------------------------------------------------


class SamplesTest(unittest.TestCase):
    def test_before_launch_and_after_settle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            samples = MockRun(td, "--settle-s", "0.05").run().jsonl("density-samples.jsonl")
            self.assertEqual(samples[0]["status"], "before_launch")
            self.assertEqual((samples[0]["n_ok"], samples[0]["live_vms"]), (0, 0))
            self.assertEqual([s["status"] for s in samples[-2:]], ["after_cleanup", "after_settle"])
            self.assertIn("MemAvailable_kb", samples[-1]["host"]["meminfo"])
            self.assertLess(samples[-2]["t"], samples[-1]["t"])

    def test_kernel_without_the_zswap_pool(self) -> None:
        # A sample's sizes are in KiB.
        cols = mh.memstat_csv_columns({"stat": {"kernel": 6 * 1024 ** 2, "zswap": 2 * 1024 ** 2}})
        self.assertEqual(cols["kernel_nozswap_mb"], 4096.0)


# --- Checks before any VM --------------------------------------------------------------------


class BeforeAnyVmTest(unittest.TestCase):
    def test_too_little_host_swap_stops_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mi = Path(td) / "meminfo"
            mi.write_text("MemTotal: 1000 kB\nSwapTotal: 33554428 kB\n")
            out_csv = Path(td) / "o" / "d.csv"
            with mock.patch.object(density_stress, "MEMINFO_PATH", mi), \
                    env(COPACK_RAW_DIR=str(Path(td) / "raw")):
                with self.assertRaises(ValueError) as caught:
                    density_stress.main(["--modes", "S_swap_golden", "--swap-gb", "96", "--runs-dir", "",
                                         "--work-dir", str(Path(td) / "w"), "--out-csv", str(out_csv)])
            self.assertIn("asks for 98304 MiB of swap", str(caught.exception))
            self.assertFalse(out_csv.exists())

    def test_too_little_disk_ends_a_full_snapshot_run_as_disk_full(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(mh, "free_bytes", lambda _p: 1024 ** 3):
            run = MockRun(td, modes=("V2_fullsnap_noswap",), max_vms=64).run()
            last = run.csv_rows()[-1]
            self.assertEqual((last["end_cause"], last["n_ok"], last["forks"]), ("disk_full", "0", "0"))
            self.assertTrue(last["status"].startswith("DONE:DiskFull: disk:"), last["status"])
            self.assertEqual(run.rc, 0)


# --- Nothing unchecked under results/ -----------------------------------------------------------


class LeakRuleTest(unittest.TestCase):
    def test_the_path_rule(self) -> None:
        refused = ["/var/lib/x.sock", "~/x", "./a", "../a", "see /x", "k=/x", "k:/x", "'/x'", '"./x"']
        passed = ["CAP_OK:100/100", "Org/Model-7B", "DONE:Sweep 47/48 ok", "a/b", "<path>"]
        for value in refused:
            with self.subTest(value=value), env(COPACK_LEAK_PATTERNS_FILE=None):
                with self.assertRaises(ValueError):
                    mh.leak_check(value)
        for value in passed:
            with self.subTest(value=value), env(COPACK_LEAK_PATTERNS_FILE=None):
                mh.leak_check(value)

    def test_free_text_is_sanitized_or_redacted(self) -> None:
        self.assertEqual(mh.safe_text("Timed out waiting for file /var/x/api.sock"),
                         "Timed out waiting for file <path>")
        self.assertEqual(mh.safe_text("peer 10.1.2.3 refused"), "peer <ip> refused")
        with tempfile.TemporaryDirectory() as td:
            pats = Path(td) / "p.txt"
            pats.write_text("zorbyx\n")
            with env(COPACK_LEAK_PATTERNS_FILE=str(pats)):
                self.assertEqual(mh.safe_text("host zorbyx-3 failed"), "<redacted>")

    def test_a_path_in_a_launch_error_reaches_no_file(self) -> None:
        def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 5:
                raise TimeoutError("Timed out waiting for file /srv/work/sockets/a0005/api.sock")
        with tempfile.TemporaryDirectory() as td:
            run = run_with_launch(td, hook)
            for f in [run.csv_path, run.csv_path.with_suffix(".summary.json"),
                      *sorted((Path(td) / "runs" / "DRY").iterdir())]:
                self.assertNotIn("/srv/", f.read_text(), f.name)
            self.assertIn("<path>", run.csv_rows()[-1]["status"])

    def test_a_refused_row_is_rescued_to_the_raw_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pats = Path(td) / "p.txt"
            # Only the rows (not the provenance checked at the start) hold this value.
            pats.write_text("^copack$\n")
            run = MockRun(td).run(COPACK_LEAK_PATTERNS_FILE=str(pats))
            self.assertEqual(run.rc, 1)
            self.assertEqual(len(run.csv_rows()), 0)
            rescued = [p for p in run.raw_files() if p.name.startswith("rescued-")]
            self.assertGreater(len(rescued), 0)
            self.assertTrue(any(p.name.startswith("console-") for p in run.raw_files()))

    def test_the_raw_folder_stays_out_of_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for raw in (str(REPO / "results"), str(REPO / "results" / "runs" / "raw")):
                with env(COPACK_RAW_DIR=raw):
                    with self.assertRaises(ValueError):
                        mh.raw_root(REPO, "results/runs")
            runs = Path(td) / "results" / "runs"
            with env(COPACK_RAW_DIR=str(runs / "E01" / "raw")):
                with self.assertRaises(ValueError):
                    mh.raw_root(REPO, str(runs))
            with env(COPACK_RAW_DIR=None):
                self.assertEqual(mh.raw_root(REPO, str(runs)), REPO / "raw")

    def test_a_planned_id_needs_the_patterns_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                MockRun(td).run(COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE=None)
            empty = Path(td) / "empty.txt"
            empty.write_text("")
            run = MockRun(td).run(COPACK_EXPERIMENT_ID="E01", COPACK_LEAK_PATTERNS_FILE=str(empty))
            self.assertEqual(run.rc, 0)
            self.assertTrue((Path(td) / "runs" / "E01" / "density.jsonl").exists())

    def test_a_saved_diff_is_checked_on_its_added_lines(self) -> None:
        diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n- old = '/old/path'\n+new = 1\n"
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            mh.leak_check_diff(diff)
            with self.assertRaises(ValueError):
                mh.leak_check_diff(diff + "+p = '/srv/x'\n")
            with tempfile.TemporaryDirectory() as td:
                w = mh.RunsWriter(td, "DRY", raw_dir=Path(td) / "raw")
                with self.assertRaises(ValueError):
                    w.save_patch("0123456789abcdef", diff + "+p = '/srv/x'\n")
                self.assertFalse((Path(td) / "DRY").exists())

    def test_the_disk_column_counts_the_runs_own_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            last = MockRun(td, "--verify-sweep", "full", max_vms=48).run().csv_rows()[-1]
            own = mh.tree_bytes(Path(td) / "work" / "snapshots")
            self.assertEqual(float(last["disk_delta_gb"]), round(own / 1024 ** 3, 2))
            self.assertIn("golden_disk_gb", last)
            self.assertIn("dev_used_delta_gb", last)


# --- What the page check is -------------------------------------------------------------------


class PageCheckTest(unittest.TestCase):
    def test_the_row_names_the_page_check(self) -> None:
        self.assertEqual(mh.page_check_kind("calib_c", False), "tag_gen")
        self.assertEqual(mh.page_check_kind("py314", False), "sha256")
        self.assertEqual(mh.page_check_kind("calib_c", True), "body")
        with tempfile.TemporaryDirectory() as td:
            row = MockRun(td).run().jsonl("density.jsonl")[0]
            self.assertIn("page_check=body", row["cell_extra"])


if __name__ == "__main__":
    unittest.main()
