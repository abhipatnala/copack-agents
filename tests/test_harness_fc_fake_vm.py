"""The firecracker branch of the runtime, with a stand-in for FCCoordinator.

A host without KVM cannot start a microVM. These tests still run the code
that sandbox_runtime="firecracker" takes in benchmarks/fc_sandbox_runtime.py:
FakeFC has FCCoordinator's public interface, and its guest command goes to the
real guest code of the sandbox daemon, with one workspace per VM. What stays
unproven is FCCoordinator itself with real VMs.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_agent_stress as ras
import benchmarks.real_coding_sandbox_daemon as daemon
from copack_agents.cgroup import CgroupV2Controller
from copack_agents.fc_coordinator import AgentPhase, AgentRecord, CoordinatorStats, VMState
from copack_agents.io_gate import NVMeIOGate
from copack_agents.vllm_phase_policy import PHASE_IDLE, PHASE_THINKING

from test_harness_fc_fleet import run_real_agent
from test_harness_fc_support import fake_pytest, make_repos, patched, short_tmpdir

DAEMON = Path(ras.__file__).resolve().parent / "real_coding_sandbox_daemon.py"


class FakeFC:
    """FCCoordinator's public interface, with the guest daemon's own code as the guest."""

    last: "FakeFC | None" = None
    guest_root: Path = Path(".")
    pytest_bin: str = "pytest"

    def __init__(self, cfg, io_gate=None, phase_shm=None, mock_runtime=False) -> None:
        del phase_shm
        self.cfg, self.io_gate, self.mock_runtime = cfg, io_gate, mock_runtime
        self.cgroup = CgroupV2Controller(cfg.cgroup_name, cfg.memory_max_mb * 1024 * 1024, mock=True)
        self.stats = CoordinatorStats()
        self.fresh_vm_mb = 0.0  # as FCCoordinator: the size of a fresh VM, 0 = not given
        self.recs: dict[str, AgentRecord] = {}
        self.guests: dict[str, daemon.RealCodingAgentState] = {}
        self.calls: list[tuple] = []
        FakeFC.last = self

    def build_golden_snapshot(self, tier_mb, guest_init_cmds=None, force=False):
        self.calls.append(("golden", tier_mb))

    def register_agent(self, agent_id, numeric_id, tier_mb=None, *, fresh_vm_mb=None):
        base = Path(self.cfg.paths.snapshots_dir) / agent_id
        base.mkdir(parents=True, exist_ok=True)
        rec = AgentRecord(agent_id, numeric_id, tier_mb or 0, snap_dir=base, sock_dir=base / "s",
                          vmstate_path=base / "vmstate", fresh_bytes=int((fresh_vm_mb or 0.0) * 1024 * 1024))
        self.recs[agent_id] = rec
        self.guests[agent_id] = daemon.RealCodingAgentState()  # the guest process of this VM
        self.calls.append(("register", agent_id, numeric_id, tier_mb))
        return rec

    def start(self) -> None:
        self.calls.append(("start",))

    def stop(self) -> None:
        self.calls.append(("stop",))

    def acquire_hot(self, agent_id, timeout_s=60.0):
        rec = self.recs[agent_id]
        assert not rec.busy
        rec.busy, rec.state, rec.phase = True, VMState.HOT, AgentPhase.ACTING
        self.stats.peak_live_vms = max(self.stats.peak_live_vms, self.live_vm_count())
        self.calls.append(("acquire_hot", agent_id, timeout_s))
        return rec, 1.0

    def release_after_turn(self, agent_id, next_phase=AgentPhase.IDLE, expected_idle_s=10.0, dirty_mb_hint=None):
        rec = self.recs[agent_id]
        rec.busy, rec.phase = False, next_phase

    def set_phase(self, agent_id, phase, expected_idle_s=10.0) -> None:
        self.recs[agent_id].phase = phase

    def destroy_agent(self, agent_id) -> None:
        rec = self.recs[agent_id]
        rec.state, rec.phase = VMState.COLD, AgentPhase.CLOSED
        self.calls.append(("destroy_agent", agent_id))

    def run_guest_cmd(self, agent_id, cmd, timeout_s=60.0) -> str:
        assert self.recs[agent_id].busy, "a guest command to a VM that is not held"
        ws = FakeFC.guest_root / agent_id  # each VM has its own tmpfs
        ws.mkdir(parents=True, exist_ok=True)
        return daemon.guest_reply(self.guests[agent_id], cmd, FakeFC.pytest_bin, str(ws))

    def live_vm_count(self) -> int:
        return sum(1 for r in self.recs.values() if r.state == VMState.HOT)


def fake_vm_host(td: Path):
    """Patches that let the firecracker branch run here: a KVM device file, the VM files, the fake VMs."""
    kvm = td / "kvm"
    kvm.write_bytes(b"")
    FakeFC.guest_root = td / "guest_tmpfs"
    FakeFC.pytest_bin = fake_pytest(td)
    return patched(
        fcr,
        KVM_DEVICE=str(kvm),
        FCCoordinator=FakeFC,
        GUEST_REPOS_ROOT=str(td / "image_repos"),
        require_firecracker_files=lambda cfg: None,
        firecracker_version=lambda path: "1.10.1",
    )


class TestFirecrackerBranch(unittest.TestCase):
    def test_tools_run_in_the_guest_and_not_on_the_host(self) -> None:
        with short_tmpdir() as td, fake_vm_host(td):
            repos = make_repos(td / "image_repos")  # the repositories are in the guest image
            gate_path = td / "gate.shm"
            NVMeIOGate(gate_path, create=True).close()
            coord = ras.CoLocatedSandboxCoordinator(
                mode="coloc_v24", cgroup_name="sb", sandbox_ram_mb=3072, work_dir=td / "work",
                daemon_script=DAEMON, python_bin=sys.executable, pytest_bin="unused-on-the-host",
                io_gate_path=str(gate_path), sandbox_runtime="firecracker",
            )
            fc = FakeFC.last
            try:
                self.assertFalse(fc.mock_runtime)
                self.assertEqual(coord.fc_version, "1.10.1")
                self.assertEqual((fc.cfg.backend, fc.cfg.memory_max_mb, fc.cfg.swap_max_mb), ("uffd", 3072, 0))
                self.assertEqual(fc.io_gate.path, gate_path)  # the harness's gate, not a second one
                self.assertFalse(fc.cfg.enable_io_gate)

                coord.register("a00", repos[0], 140.0)
                coord.register("a01", repos[0], 140.0)
                coord.start()
                self.assertIn(("golden", fc.cfg.guest_mem_mb), fc.calls)
                self.assertIn(("start",), fc.calls)
                self.assertEqual([c[1:3] for c in fc.calls if c[0] == "register"], [("a00", 1), ("a01", 2)])
                # No copy of the repository on the host: the guest has its own.
                self.assertEqual(list((td / "work" / "workspaces").iterdir()), [])

                slot, _ = coord.acquire_hot("a00", timeout_s=None)
                self.assertEqual(fc.calls[-1], ("acquire_hot", "a00", fcr._FOREVER_S))
                an = ras.unix_json_rpc(slot.sock_path, {"op": "ANALYZE", "query": "", "max_chars": 3000})
                self.assertTrue(an["ok"], an)
                self.assertIn("# FILE: a00/pkg/mod0.py", an["context_text"])
                self.assertTrue((td / "guest_tmpfs" / "a00" / "a00" / "pkg" / "mod0.py").exists())
                coord.release("a00", PHASE_THINKING)
                self.assertEqual(fc.recs["a00"].phase, AgentPhase.THINKING)

                slot, _ = coord.acquire_hot("a00", timeout_s=240.0)
                coord.acquire_tool_burst_lease()
                pt = ras.unix_json_rpc(slot.sock_path, {"op": "PATCH_AND_TEST", "turn_idx": 1})
                coord.release_tool_burst_lease()
                self.assertEqual((pt["ok"], pt["pytest_rc"]), (True, 0))
                vr = ras.unix_json_rpc(slot.sock_path, {"op": "VERIFY", "agent_id": "a00", "expected_turns": 1})
                self.assertTrue(vr["ok"], vr)
                coord.release("a00", PHASE_IDLE)
                # The patch went into the guest's files. The image is as it was.
                self.assertFalse(list(repos[0].glob("test_coloc_agent_*")))
                self.assertTrue(list((td / "guest_tmpfs" / "a00" / "a00").glob("test_coloc_agent_*")))

                snap_dir = fc.recs["a00"].snap_dir
                coord.destroy_agent("a00")
                self.assertIn(("destroy_agent", "a00"), fc.calls)
                self.assertFalse(snap_dir.exists())
                self.assertEqual(coord.cell_extra()["fc_backend"], "uffd")
            finally:
                coord.stop()
            self.assertEqual(fc.calls[-1], ("stop",))

    def test_failed_guest_init_releases_the_vm(self) -> None:
        with short_tmpdir() as td, fake_vm_host(td):
            repos = make_repos(td / "host_only")  # not in the guest image
            coord = ras.CoLocatedSandboxCoordinator(
                mode="coloc_v24", cgroup_name="sb", sandbox_ram_mb=3072, work_dir=td / "work",
                daemon_script=DAEMON, python_bin=sys.executable, pytest_bin="x", sandbox_runtime="firecracker",
            )
            try:
                coord.register("a00", repos[0], 140.0)
                coord.start()
                with self.assertRaises(RuntimeError) as ctx:
                    coord.acquire_hot("a00", timeout_s=None)
                self.assertIn("Sandbox INIT failed", str(ctx.exception))
                self.assertFalse(FakeFC.last.recs["a00"].busy)
                self.assertFalse(coord._slots["a00"].busy)
                self.assertFalse(coord._slots["a00"].has_run_turn)
            finally:
                coord.stop()

    def test_fleet_through_the_firecracker_branch_matches_mock(self) -> None:
        n, turns = 4, 3
        with short_tmpdir() as td:
            with fake_vm_host(td):
                make_repos(td / "image_repos")
                row_f, log_f, _ = run_real_agent(td, "firecracker", n, turns)
            row_m, log_m, _ = run_real_agent(td, "mock", n, turns)
        for row in (row_f, row_m):
            self.assertEqual(row["errors"], 0, row["first_error"])
            self.assertEqual(row["verified_agents"], n)
            self.assertEqual(row["completed_turns"], n * turns)
        self.assertEqual(log_f.calls, log_m.calls)
        self.assertEqual(row_f["peak_live_sandboxes"], n)


if __name__ == "__main__":
    unittest.main()
