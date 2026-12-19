"""sandbox_runtime on CoLocatedSandboxCoordinator: values, errors, and the mock runtime's edges."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_agent_stress as ras
from copack_agents.config import CoordinatorConfig, PathsConfig
from copack_agents.fc_coordinator import AgentPhase, VMState
from copack_agents.vllm_phase_policy import PHASE_IDLE, PHASE_THINKING

from test_harness_fc_support import env, fake_pytest, make_repos, short_tmpdir

REPO_ROOT = Path(__file__).resolve().parents[1]
DAEMON = REPO_ROOT / "benchmarks" / "real_coding_sandbox_daemon.py"

# Every name that the fleet harness calls on the coordinator (contract 4a).
FLEET_NAMES = (
    "register", "start", "acquire_hot", "release", "acquire_tool_burst_lease",
    "release_tool_burst_lease", "destroy_agent", "stop", "cgroup", "peak_live",
    "freezes", "restores", "freeze_mb_samples", "_lock", "_slots",
)


def make_coord(td: Path, runtime: str = "mock", mode: str = "coloc_v24", ram_mb: int = 512, **kw):
    return ras.CoLocatedSandboxCoordinator(
        mode=mode,
        cgroup_name="hfc_test",
        sandbox_ram_mb=ram_mb,
        work_dir=td / "work",
        daemon_script=DAEMON,
        python_bin=sys.executable,
        pytest_bin=fake_pytest(td),
        sandbox_runtime=runtime,
        **kw,
    )


def rpc(slot, **payload):
    return ras.unix_json_rpc(slot.sock_path, payload, timeout_s=20.0)


def wait_for(cond, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


class TestRuntimeValues(unittest.TestCase):
    def test_last_parameter_defaults_to_process(self) -> None:
        params = list(inspect.signature(ras.CoLocatedSandboxCoordinator.__init__).parameters.values())
        self.assertEqual(params[-1].name, "sandbox_runtime")
        self.assertEqual(params[-1].default, "process")
        self.assertEqual(ras.SANDBOX_RUNTIMES, ("process", "firecracker", "mock"))

    def test_unknown_value_raises_value_error_and_creates_nothing(self) -> None:
        with short_tmpdir() as td:
            for bad in ("docker", "", "Firecracker", "fc"):
                with self.assertRaises(ValueError) as ctx:
                    make_coord(td, runtime=bad)
                self.assertIn("sandbox_runtime", str(ctx.exception))
            self.assertFalse((td / "work").exists())

    def test_firecracker_without_kvm_names_kvm_and_does_not_fall_back(self) -> None:
        with short_tmpdir() as td:
            missing = str(td / "no-kvm-here")
            real = fcr.KVM_DEVICE
            fcr.KVM_DEVICE = missing
            try:
                with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                    make_coord(td, runtime="firecracker")
            finally:
                fcr.KVM_DEVICE = real
            msg = str(ctx.exception)
            self.assertIn("KVM", msg)
            self.assertIn(missing, msg)
            self.assertIn("does not fall back", msg)
            self.assertIsInstance(ctx.exception, RuntimeError)
            # Nothing was started in place of the microVMs: no work directory, no sandbox.
            self.assertFalse((td / "work").exists())

    def test_kvm_that_cannot_be_opened_is_named(self) -> None:
        with short_tmpdir() as td:
            locked = td / "kvm"
            locked.write_bytes(b"")
            locked.chmod(0o000)
            real = fcr.KVM_DEVICE
            fcr.KVM_DEVICE = str(locked)
            try:
                if os.geteuid() == 0:
                    fcr.require_kvm()  # root can open every file
                else:
                    with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                        fcr.require_kvm()
                    self.assertIn("cannot open", str(ctx.exception))
            finally:
                fcr.KVM_DEVICE = real

    def test_missing_vm_files_are_named_and_built_helpers_are_found(self) -> None:
        # This test needs the two helpers. It fails, and does not skip, without them.
        for helper in ("merge_diff", "uffd_daemon"):
            self.assertTrue(
                (REPO_ROOT / "bin" / helper).exists(),
                f"bin/{helper} is missing: run `make bin/merge_diff bin/uffd_daemon`",
            )
        with short_tmpdir() as td:
            cfg = fcr.build_fc_config(
                mock=False, cgroup_name="lane0/sb", sandbox_ram_mb=3072, work_dir=td,
                io_gate_path="", high_wm_frac=0.72, admit_cap_frac=0.82, overlay={},
            )
            cfg.paths.firecracker_bin = str(td / "firecracker")
            cfg.paths.kernel_path = str(td / "vmlinux")
            cfg.paths.rootfs_path = str(td / "rootfs.ext4")
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                fcr.require_firecracker_files(cfg)
            msg = str(ctx.exception)
            for role in ("Firecracker binary", "guest kernel", "agent root file system"):
                self.assertIn(role, msg)
            self.assertNotIn("merge_diff", msg)
            self.assertNotIn("uffd_daemon", msg)
            self.assertIn("does not fall back", msg)
            for name in ("firecracker", "vmlinux", "rootfs.ext4"):
                (td / name).write_bytes(b"")
            fcr.require_firecracker_files(cfg)  # all present: no error

    def test_firecracker_config_defaults(self) -> None:
        with short_tmpdir() as td:
            cfg = fcr.build_fc_config(
                mock=False, cgroup_name="lane0/sb", sandbox_ram_mb=3072, work_dir=td,
                io_gate_path="", high_wm_frac=0.72, admit_cap_frac=0.82, overlay={},
            )
            self.assertEqual((cfg.backend, cfg.memory_max_mb, cfg.swap_max_mb), ("uffd", 3072, 0))
            self.assertEqual(cfg.cgroup_name, "lane0/sb")
            self.assertTrue(cfg.smart_mode)
            self.assertEqual(cfg.paths.rootfs_path, fcr.GUEST_ROOTFS_DEFAULT)
            self.assertEqual(cfg.paths.diff_ring_path, "/dev/shm/copack_lane0_sb_diff.slot")
            self.assertEqual(Path(cfg.paths.bin_dir), REPO_ROOT / "bin")
            cfg.apply_smart_defaults()
            cfg.validate()

    def test_firecracker_version_is_parsed(self) -> None:
        with short_tmpdir() as td:
            fake = td / "firecracker"
            fake.write_text("#!/bin/sh\necho 'Firecracker v1.10.1'\n", encoding="utf-8")
            fake.chmod(0o755)
            self.assertEqual(fcr.firecracker_version(str(fake)), "1.10.1")
            self.assertEqual(fcr.firecracker_version(str(td / "absent")), "")


class TestOverlay(unittest.TestCase):
    def _build(self, td: Path, overlay: dict) -> CoordinatorConfig:
        return fcr.build_fc_config(
            mock=True, cgroup_name="sb", sandbox_ram_mb=1024, work_dir=td, io_gate_path="",
            high_wm_frac=0.72, admit_cap_frac=0.82, overlay=overlay,
        )

    def test_overlay_sets_fields(self) -> None:
        with short_tmpdir() as td:
            cfg = self._build(
                td,
                {"backend": "file", "swap_max_mb": 16384, "smart_mode": False, "cooldown_s": 1,
                 "reaper": False, "paths": {"firecracker_bin": "/opt/fc/firecracker"}},
            )
            self.assertEqual((cfg.backend, cfg.swap_max_mb, cfg.smart_mode), ("file", 16384, False))
            self.assertEqual(cfg.cooldown_s, 1.0)
            self.assertEqual(cfg.paths.firecracker_bin, "/opt/fc/firecracker")
            self.assertEqual(cfg.memory_max_mb, 1024)

    def test_unknown_fixed_and_mistyped_keys_are_errors(self) -> None:
        with short_tmpdir() as td:
            for overlay in (
                {"swap_gb": 16},
                {"paths": {"rootfs": "x"}},
                {"cgroup_name": "other"},
                {"memory_max_mb": 9999},
                {"swap_max_mb": "16384"},
                {"smart_mode": 1},
                {"reaper": "no"},
                {"paths": "x"},
            ):
                with self.assertRaises(ValueError, msg=str(overlay)) as ctx:
                    self._build(td, overlay)
                self.assertIn(fcr.FC_CONFIG_ENV, str(ctx.exception))

    def test_overlay_file_is_read_hashed_and_leak_checked(self) -> None:
        with short_tmpdir() as td:
            self.assertEqual(fcr.load_fc_overlay(), ({}, "", ""))
            good = td / "cell_a.json"
            good.write_text(json.dumps({"swap_max_mb": 16384, "reaper": False}), encoding="utf-8")
            with env(COPACK_FC_CONFIG=str(good)):
                overlay, sha, text = fcr.load_fc_overlay()
            self.assertEqual(overlay, {"swap_max_mb": 16384, "reaper": False})
            self.assertEqual(sha, hashlib.sha256(good.read_bytes()).hexdigest()[:16])
            self.assertEqual(json.loads(text), overlay)

            # A value outside `paths` is published as it is, so it must pass the leak check.
            leaky = td / "leaky.json"
            leaky.write_text(json.dumps({"backend": "see /home/someone/x"}), encoding="utf-8")
            with env(COPACK_FC_CONFIG=str(leaky)):
                with self.assertRaises(ValueError) as ctx:
                    fcr.load_fc_overlay()
            self.assertIn("leak pattern", str(ctx.exception))
            self.assertIn(fcr.FC_CONFIG_ENV, str(ctx.exception))

            with env(COPACK_FC_CONFIG=str(td / "absent.json")):
                with self.assertRaises(ValueError):
                    fcr.load_fc_overlay()

    def test_overlay_reaches_the_mock_coordinator(self) -> None:
        with short_tmpdir() as td:
            cell = td / "cell_k.json"
            cell.write_text(json.dumps({"swap_max_mb": 2048, "reaper": False}), encoding="utf-8")
            with env(COPACK_FC_CONFIG=str(cell)):
                coord = make_coord(td)
            try:
                self.assertEqual(coord._fc.cfg.swap_max_mb, 2048)
                self.assertFalse(coord._fc.reaper_enabled)
                extra = coord._fc.cell_extra()
                self.assertEqual(extra["fc_config"], hashlib.sha256(cell.read_bytes()).hexdigest()[:16])
                self.assertEqual(extra["fc_reaper"], 0)
            finally:
                coord.stop()


class TestMockRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = short_tmpdir()
        self.td = self._tmp.__enter__()
        self.repos = make_repos(self.td / "repos")
        self.coord = None

    def tearDown(self) -> None:
        if self.coord is not None:
            self.coord.stop()
        self._tmp.__exit__(None, None, None)

    def _fleet(self, n: int, ram_mb: int = 512, mode: str = "coloc_v24"):
        self.coord = make_coord(self.td, ram_mb=ram_mb, mode=mode)
        ids = [f"a{i:02d}" for i in range(n)]
        for i, aid in enumerate(ids):
            self.coord.register(aid, self.repos[i % len(self.repos)], 140.0)
        self.coord.start()
        return self.coord, ids

    def _turn(self, coord, aid: str, turn: int, next_phase: str = PHASE_IDLE) -> None:
        slot, _ = coord.acquire_hot(aid, timeout_s=None)
        try:
            if turn == 0:
                res = rpc(slot, op="ANALYZE", query="", max_chars=2000)
            else:
                coord.acquire_tool_burst_lease()
                try:
                    res = rpc(slot, op="PATCH_AND_TEST", turn_idx=turn)
                finally:
                    coord.release_tool_burst_lease()
            self.assertTrue(res.get("ok"), res)
        finally:
            coord.release(aid, next_phase)
        with coord._lock:
            coord._slots[aid].phase = next_phase

    def test_fleet_names_exist(self) -> None:
        coord, ids = self._fleet(1)
        for name in FLEET_NAMES:
            self.assertTrue(hasattr(coord, name), name)
        self.assertEqual(coord.sandbox_runtime, "mock")
        self.assertTrue(coord._fc.fc.mock_runtime)
        snap = coord.cgroup.snapshot()
        self.assertEqual(snap.oom_kill_events, 0)
        self.assertEqual(coord._slots[ids[0]].phase, PHASE_IDLE)

    def test_one_agent_runs_all_three_tools(self) -> None:
        coord, (aid,) = self._fleet(1)
        slot, wake_ms = coord.acquire_hot(aid, timeout_s=None)
        self.assertGreaterEqual(wake_ms, 0.0)
        self.assertIs(slot, coord._slots[aid])
        an = rpc(slot, op="ANALYZE", query="", max_chars=1500)
        self.assertTrue(an["ok"])
        self.assertIn(f"# FILE: {aid}/pkg/mod0.py", an["context_text"])
        self.assertIn("Module 0 of alpha", an["context_text"])
        coord.release(aid, PHASE_THINKING)
        slot, _ = coord.acquire_hot(aid, timeout_s=240.0)
        coord.acquire_tool_burst_lease()
        pt = rpc(slot, op="PATCH_AND_TEST", turn_idx=1)
        coord.release_tool_burst_lease()
        self.assertTrue(pt["ok"])
        for key in ("pytest_rc", "git_status", "pytest_out"):
            self.assertIn(key, pt)
        self.assertEqual(pt["pytest_rc"], 0)
        vr = rpc(slot, op="VERIFY", agent_id=aid, expected_turns=1)
        self.assertTrue(vr["ok"], vr)
        bad = rpc(slot, op="VERIFY", agent_id=aid, expected_turns=7)
        self.assertFalse(bad["ok"])
        coord.release(aid, PHASE_THINKING)
        self.assertEqual(coord.peak_live, 1)
        self.assertEqual(coord._tool_burst_reserved_bytes, 0)
        coord.destroy_agent(aid)
        coord.destroy_agent(aid)  # a second destroy is harmless
        self.assertEqual(coord._slots[aid].fc_rec.phase, AgentPhase.CLOSED)
        self.assertEqual(coord.live_count(), 0)

    def test_tool_call_without_acquire_is_refused(self) -> None:
        coord, (aid,) = self._fleet(1)
        slot = coord._slots[aid]
        res = rpc(slot, op="ANALYZE", query="", max_chars=100)
        self.assertFalse(res["ok"])
        self.assertIn("not acquired", res["error"])
        slot, _ = coord.acquire_hot(aid, timeout_s=None)
        self.assertFalse(rpc(slot, op="SAVE_STATE", snap_path="x")["ok"])  # not a tool of the fleet
        self.assertTrue(rpc(slot, op="PING")["ok"])
        coord.release(aid, PHASE_IDLE)
        self.assertFalse(rpc(slot, op="PING")["ok"])

    def test_phase_written_on_the_slot_reaches_fccoordinator(self) -> None:
        coord, (aid,) = self._fleet(1)
        slot, _ = coord.acquire_hot(aid, timeout_s=None)
        self.assertEqual(slot.fc_rec.phase, AgentPhase.ACTING)
        coord.release(aid, PHASE_THINKING)
        self.assertEqual(slot.fc_rec.phase, AgentPhase.THINKING)
        with coord._lock:
            coord._slots[aid].phase = PHASE_IDLE
        self.assertEqual(slot.fc_rec.phase, AgentPhase.IDLE)
        self.assertEqual(coord._slots[aid].phase, PHASE_IDLE)

    def test_agent_destroyed_while_frozen(self) -> None:
        coord, ids = self._fleet(6)
        for aid in ids:
            self._turn(coord, aid, 0)
        self.assertTrue(wait_for(lambda: coord.freezes >= 2), "the reaper froze nothing")
        frozen = [a for a in ids if coord._slots[a].fc_rec.state == VMState.FROZEN]
        self.assertTrue(frozen)
        victim, survivor = frozen[0], frozen[-1]
        rec = coord._slots[victim].fc_rec
        sock = coord._slots[victim].sock_path
        self.assertTrue(sock.exists())
        coord.destroy_agent(victim)
        self.assertEqual(rec.state, VMState.COLD)
        self.assertEqual(rec.phase, AgentPhase.CLOSED)
        self.assertFalse(rec.snap_dir.exists())
        self.assertFalse(sock.exists())
        self.assertEqual(coord._slots[victim].state, "DESTROYED")
        self.assertEqual(coord.restores, 0)  # the frozen VM was not woken to destroy it
        # The rest of the fleet goes on, and a frozen agent still has its state.
        if survivor == victim:
            survivor = next(a for a in ids if a != victim)
        self._turn(coord, survivor, 1)
        slot, _ = coord.acquire_hot(survivor, timeout_s=None)
        self.assertTrue(rpc(slot, op="VERIFY", agent_id=survivor, expected_turns=1)["ok"])
        coord.release(survivor, PHASE_IDLE)
        self.assertEqual(coord._fc.fc.stats.errors, 0)
        self.assertEqual(len(coord.freeze_mb_samples), coord._fc.fc.stats.diffs_merged)

    def test_tool_burst_lease_held_across_a_freeze(self) -> None:
        coord, ids = self._fleet(6)
        holder = ids[0]
        self._turn(coord, holder, 0, next_phase=PHASE_THINKING)
        slot, _ = coord.acquire_hot(holder, timeout_s=None)
        coord.acquire_tool_burst_lease()
        try:
            self.assertEqual(coord._tool_burst_reserved_bytes, fcr.TOOL_BURST_BYTES)
            before = coord.freezes
            for aid in ids[1:]:
                self._turn(coord, aid, 0)
            self.assertTrue(wait_for(lambda: coord.freezes > before), "nothing was frozen")
            # The holder is busy, so it is never the victim, and its tool still runs.
            self.assertEqual(slot.fc_rec.state, VMState.HOT)
            self.assertTrue(slot.fc_rec.busy)
            self.assertTrue(rpc(slot, op="PATCH_AND_TEST", turn_idx=1)["ok"])
            self.assertEqual(coord._tool_burst_reserved_bytes, fcr.TOOL_BURST_BYTES)
        finally:
            coord.release_tool_burst_lease()
            coord.release(holder, PHASE_IDLE)
        self.assertEqual(coord._tool_burst_reserved_bytes, 0)
        self.assertEqual(coord._fc.fc.stats.errors, 0)

    def test_second_lease_waits_for_room_and_then_gets_it(self) -> None:
        # 576 MiB: the admission reserve counts a fresh VM at its declared 140 MiB, and the
        # third one must fit below the admission cap together with the margins of the first two.
        coord, ids = self._fleet(3, ram_mb=576)
        slots = [coord.acquire_hot(aid, timeout_s=10.0)[0] for aid in ids]  # 3 busy VMs, about 420 MiB
        self.assertGreater(coord.cgroup.read_memory_current(), 380 * 1024 * 1024)
        coord.acquire_tool_burst_lease()  # no burst is running: given at once
        got = threading.Event()

        def second() -> None:
            coord.acquire_tool_burst_lease()
            got.set()

        t = threading.Thread(target=second, daemon=True)
        t.start()
        self.assertFalse(got.wait(0.4), "the second lease did not wait for room")
        coord.release_tool_burst_lease()
        self.assertTrue(got.wait(3.0), "the second lease was never given")
        coord.release_tool_burst_lease()
        self.assertEqual(coord._tool_burst_reserved_bytes, 0)
        for s in slots:
            coord.release(s.agent_id, PHASE_IDLE)

    def test_two_agents_wake_at_once(self) -> None:
        coord, ids = self._fleet(6)
        for aid in ids:
            self._turn(coord, aid, 0)
        self.assertTrue(
            wait_for(lambda: sum(coord._slots[a].fc_rec.state == VMState.FROZEN for a in ids) >= 2),
            "fewer than two agents were frozen",
        )
        pair = [a for a in ids if coord._slots[a].fc_rec.state == VMState.FROZEN][:2]
        gate = threading.Barrier(2)
        out: dict[str, object] = {}

        def wake(aid: str) -> None:
            gate.wait(timeout=5.0)
            try:
                slot, wake_ms = coord.acquire_hot(aid, timeout_s=None)
                out[aid] = (slot.fc_rec.state, slot.fc_rec.busy, wake_ms)
                out[aid + ":verify"] = rpc(slot, op="VERIFY", agent_id=aid, expected_turns=0)
                coord.release(aid, PHASE_IDLE)
            except Exception as exc:  # shown by the assertions below
                out[aid] = exc

        threads = [threading.Thread(target=wake, args=(a,), daemon=True) for a in pair]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
        for aid in pair:
            self.assertIsInstance(out.get(aid), tuple, out.get(aid))
            self.assertEqual(out[aid][0], VMState.HOT)
            self.assertTrue(out[aid][1])
            self.assertTrue(out[aid + ":verify"]["ok"], out[aid + ":verify"])
        self.assertGreaterEqual(coord.restores, 2)
        self.assertEqual(coord._fc.fc.stats.errors, 0)
        self.assertLessEqual(coord.cgroup.snapshot().memory_peak_bytes, 512 * 1024 * 1024)

    def test_destroy_waits_for_a_busy_agent(self) -> None:
        coord, (aid,) = self._fleet(1)
        coord.acquire_hot(aid, timeout_s=None)
        done = threading.Event()
        t = threading.Thread(target=lambda: (coord.destroy_agent(aid), done.set()), daemon=True)
        t.start()
        self.assertFalse(done.wait(0.3), "destroy did not wait for the tool to end")
        coord.release(aid, PHASE_IDLE)
        self.assertTrue(done.wait(5.0))

    def test_unscheduled_mode_starts_no_reaper(self) -> None:
        coord, ids = self._fleet(2, mode="unscheduled")
        self.assertFalse(coord._fc.reaper_enabled)
        for aid in ids:
            slot, _ = coord.acquire_hot(aid, timeout_s=240.0)
            coord.acquire_tool_burst_lease()  # no lease outside the delta modes, as with processes
            self.assertEqual(coord._tool_burst_reserved_bytes, 0)
            coord.release_tool_burst_lease()
            coord.release(aid, PHASE_IDLE)
        time.sleep(0.7)
        self.assertEqual(coord.freezes, 0)

    def test_stop_with_live_agents(self) -> None:
        coord, ids = self._fleet(2)
        for aid in ids:
            self._turn(coord, aid, 0)
        socks = [coord._slots[a].sock_path for a in ids]
        coord.stop()
        self.coord = None
        for s in socks:
            self.assertFalse(s.exists())


if __name__ == "__main__":
    unittest.main()
