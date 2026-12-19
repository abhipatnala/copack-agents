"""Firecracker and mock sandbox runtimes for CoLocatedSandboxCoordinator.

`sandbox_runtime="firecracker"` runs each sandbox of the fleet harness as a
microVM through FCCoordinator. `sandbox_runtime="mock"` uses
FCCoordinator(mock_runtime=True), for a host without KVM. The fleet harness
keeps every name it calls on the coordinator (see FCSandboxRuntime).

How one tool call travels with these runtimes:

  harness -> unix_json_rpc(slot.sock_path, request)
          -> a UNIX socket that this module serves on the host (one per agent)
          -> firecracker: FCCoordinator.run_guest_cmd(agent, <request as one JSON line>)
                          -> vsock -> real_coding_sandbox_daemon.py --vsock in the guest
             mock:        the same request handler, run in this process

FCCoordinator is used through its public interface only: the constructor,
build_golden_snapshot, register_agent, start, stop, acquire_hot,
release_after_turn, set_phase, destroy_agent, run_guest_cmd, live_vm_count,
summary, and the public fields cfg, cgroup, stats and AgentRecord.

Limits of the mock runtime: the VM life cycle, the memory numbers and the
freeze are FCCoordinator's mock. The tools are real (the same request handler
as the OS-process daemon, with real pytest and git), but they run in the
harness process, so a mock run measures no sandbox memory and no wake latency.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from copack_agents.active_set import AdmissionTimeoutError
from copack_agents.config import CoordinatorConfig, PathsConfig, ensure_private_dir
from copack_agents.fc_coordinator import AgentPhase, FCCoordinator
from copack_agents.io_gate import NVMeIOGate

from .agent_swap import AgentSwap
from .real_agent_provenance import PATH_TOKEN, check_fc_config_copy
from .real_agent_stress import (
    ASWAP_COLUMNS,
    RUNTIME_COLUMNS,
    CodingSandboxSlot,
    check_socket_path_len,
    wait_cgroup_empty,
)
from .real_coding_sandbox_daemon import RealCodingAgentState, handle_request

FC_CONFIG_ENV = "COPACK_FC_CONFIG"
KVM_DEVICE = "/dev/kvm"
GUEST_REPOS_ROOT = "/opt/copack/repos"  # where scripts/build_agent_rootfs.sh puts the repositories
GUEST_ROOTFS_DEFAULT = "/mnt/nvme/coloc/assets/rootfs_agent.ext4"
GUEST_OPS = ("PING", "ANALYZE", "PATCH_AND_TEST", "VERIFY")
FREEZE_MODES = ("coloc_v22", "coloc_v23", "coloc_v24", "delta_lru_fcfs")
TOOL_BURST_BYTES = 80 * 1024 * 1024  # as SplitPhaseMemoryBudget.tool_burst_bytes of the process runtime
_FOREVER_S = 7 * 24 * 3600.0  # the harness's timeout_s=None: FCCoordinator needs a number
_OVERLAY_FIXED_BY_HARNESS = ("cgroup_name", "memory_max_mb")
# Overlay keys of this runtime, not of CoordinatorConfig. Each is true or false.
#   reaper:            start FCCoordinator's reaper (default: the mode decides)
#   first_wake_guard:  hold a first wake while the starts in flight would pass the admission cap (default: true)
_OVERLAY_SWITCHES = ("reaper", "first_wake_guard")
# The paths that an overlay may set: what the host installs, not what a step makes.
_OVERLAY_PATH_KEYS = ("firecracker_bin", "kernel_path", "rootfs_path", "bin_dir")
# The sandbox modes that the overlay key "sandbox_mode" may name:
#   copack      idle VMs are frozen to disk, no swap, and admission holds a wake
#               while the cap has no room.
#   swap_plain  every VM stays live and the kernel swaps under the cap. Nothing
#               holds a wake.
#   swap_agent_turn_end
#               swap_plain, with one cgroup for each VM and the calls of
#               AgentSwap: a reclaim from the VM at each turn end (the submit
#               of its LLM call), a read-back that starts when the answer
#               arrives, and a wait for the rest of it before the next command.
#   swap_agent  the same, but a turn end only marks the VM idle (turn_idle), and
#               the class's pressure watch reclaims from idle VMs when the
#               memory in use passes its share of the sandbox cgroup's limit.
#   swap_tuned  swap_plain with one tuned swap setting of the host, which the
#               overlay key tuned_setting names (no default). It is applied
#               before the first VM and put back after the last. The settings
#               are another module's: see tuned_swap_cell.
#   dram        the reference: every VM stays live, with no swap. The VM manager
#               still checks the cap at each wake, so the caller gives a cap
#               above the fleet's peak, and admit_waits in the row must be 0.
# A run that names no mode is `copack` when it is exactly that, else `custom`.
AGENT_SWAP_MODES = ("swap_agent", "swap_agent_turn_end")
SANDBOX_MODES = ("copack", "swap_plain", "swap_tuned", *AGENT_SWAP_MODES, "dram")


def tuned_swap_cell(setting: str, parent_cgroup: Path, runtime: str, work_dir: Path) -> Any:
    """The one seam to the tuned swap settings, for sandbox_mode swap_tuned.

    `setting` is the name of one setting of that module (the overlay key
    tuned_setting; `all` is one of them). Returns the cell of this run: an
    object with set_up() (before the first VM), tear_down() (after the last
    VM; raises when a value cannot be put back) and columns(). Making the cell
    changes nothing on the host. The settings are benchmarks/host_tuning.py,
    which is not in every tree; without it, or with a name it does not know,
    the mode is refused before a VM starts.
    """
    try:
        from . import host_tuning
    except ImportError:
        raise ValueError(
            "sandbox_mode swap_tuned needs benchmarks/host_tuning.py (the tuned swap settings), "
            "which this tree does not have"
        ) from None
    return host_tuning.cell_for_mode(
        setting, Path(parent_cgroup), runtime, argv=["--work-dir", str(work_dir)]
    )


def tuned_setting_of(overlay: dict[str, Any], sandbox_mode: str) -> str:
    """The overlay's tuned_setting: needed by swap_tuned, with no default; refused elsewhere."""
    setting = overlay.get("tuned_setting")
    if sandbox_mode == "swap_tuned":
        if setting is None:
            raise ValueError(
                f"{FC_CONFIG_ENV}: sandbox_mode swap_tuned needs tuned_setting, the name of one "
                "tuned swap setting; it has no default"
            )
        return str(setting)
    if setting is not None:
        raise ValueError(f"{FC_CONFIG_ENV}: tuned_setting is for sandbox_mode swap_tuned only")
    return ""


def require_swap_area(proc_root: str | Path = "/proc") -> None:
    """A swap mode on a real host needs an active swap area."""
    try:
        areas = Path(proc_root, "swaps").read_text(encoding="utf-8").splitlines()[1:]
    except OSError:
        areas = []
    if not [line for line in areas if line.strip()]:
        raise SandboxRuntimeUnavailable(
            "a swap sandbox mode needs an active swap area on the host, and the kernel names none"
        )


def preflight_sandbox_mode(runtime: str, mode: str, step_dir: Path, sandbox_ram_mb: int) -> str:
    """The checks of the sandbox mode that can stop a cell, with nothing made. Returns the mode's name.

    The mode's name and its swap size, the tuned setting and its module, and
    for firecracker in a swap mode an active swap area.
    """
    overlay, _sha, _copy = load_fc_overlay()
    cfg = build_fc_config(
        mock=runtime == "mock", cgroup_name="preflight", sandbox_ram_mb=sandbox_ram_mb,
        work_dir=step_dir, io_gate_path="", high_wm_frac=0.65, admit_cap_frac=0.82, overlay=overlay,
    )
    name, _reaper, _guard = resolve_sandbox_mode(overlay, mode, cfg.swap_max_mb)
    setting = tuned_setting_of(overlay, name)
    if name == "swap_tuned":
        tuned_swap_cell(setting, Path("preflight"), runtime, Path(step_dir))
    if runtime == "firecracker" and name.startswith("swap_"):
        require_swap_area()
    return name


def resolve_sandbox_mode(
    overlay: dict[str, Any], harness_mode: str, swap_max_mb: int
) -> tuple[str, bool, bool]:
    """(the mode's name, freeze idle VMs, hold first wakes) of one run."""
    named = overlay.get("sandbox_mode")
    if named is None:
        reaper = bool(overlay.get("reaper", harness_mode in FREEZE_MODES))
        guard = bool(overlay.get("first_wake_guard", True))
        return ("copack" if reaper and guard and swap_max_mb == 0 else "custom"), reaper, guard
    for key in _OVERLAY_SWITCHES:
        if key in overlay:
            raise ValueError(f"{FC_CONFIG_ENV}: sandbox_mode sets {key}; give one of the two")
    swap = named.startswith("swap_")
    if swap != (swap_max_mb > 0):
        raise ValueError(
            f"{FC_CONFIG_ENV}: sandbox_mode {named} needs swap_max_mb "
            + ("above 0" if swap else "of 0")
        )
    return named, named == "copack", named == "copack"


def diff_slot_path(cgroup_name: str) -> str:
    """The diff slot of a firecracker run: guest memory in RAM, one name per sandbox cgroup."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", cgroup_name)
    return f"/dev/shm/copack_{safe}_diff.slot"


def preflight_vm_runtime(
    runtime: str,
    mode: str,
    step_dir: Path,
    sandbox_ram_mb: int,
    agent_ids: list[str],
) -> str:
    """Every check of a VM runtime that can stop a cell, with nothing made and no server needed.

    The overlay (keys, types, the copy to publish), the length of the socket
    paths below `step_dir`, and for firecracker: KVM, cgroup v2, no firecracker
    process that already runs, and the files a microVM needs. Returns the
    overlay's id, or "". Raises ValueError or SandboxRuntimeUnavailable.
    """
    from . import fc_host_guard

    if runtime == "firecracker":
        require_kvm()
        fc_host_guard.require_cgroup_v2()
        fc_host_guard.require_no_firecracker()
        fc_host_guard.require_no_diff_slot()
    overlay, sha, _copy = load_fc_overlay()
    cfg = build_fc_config(
        mock=runtime == "mock",
        cgroup_name="preflight",
        sandbox_ram_mb=sandbox_ram_mb,
        work_dir=step_dir,
        io_gate_path="",
        high_wm_frac=0.72 if mode in FREEZE_MODES[1:] else 0.65,
        admit_cap_frac=0.82,
        overlay=overlay,
    )
    if runtime == "firecracker":
        cfg.apply_smart_defaults()
        cfg.validate()
        require_firecracker_files(cfg)
    longest_id = max(agent_ids, key=len) if agent_ids else "x" * 8
    check_socket_path_len(
        [
            *fc_socket_paths(cfg, [longest_id, f"golden_{cfg.guest_mem_mb}"]),
            Path(step_dir) / "socks" / f"{longest_id}.sock",
        ]
    )
    preflight_sandbox_mode(runtime, mode, Path(step_dir), sandbox_ram_mb)
    return sha


def fc_socket_paths(cfg: CoordinatorConfig, names: list[str]) -> list[Path]:
    """The longest UNIX socket path that FCCoordinator makes for each VM name."""
    sockets = Path(cfg.paths.sockets_dir)
    # Firecracker listens for the guest's vsock connection at <vsock path>_<port>.
    return [sockets / name / f"vsock.sock_{cfg.vsock_port}" for name in names]


class SandboxRuntimeUnavailable(RuntimeError):
    """The host cannot run the sandbox runtime that was asked for. There is no fallback."""


def require_kvm() -> None:
    """Raise if this host cannot run microVMs. Never falls back to another runtime."""
    if not os.path.exists(KVM_DEVICE):
        raise SandboxRuntimeUnavailable(
            f"sandbox_runtime='firecracker' needs KVM, and {KVM_DEVICE} is missing on this host. "
            "The harness does not fall back to another runtime. Run on a bare-metal or "
            "nested-KVM host, or ask for sandbox_runtime='mock' for a dry run without VMs."
        )
    if not os.access(KVM_DEVICE, os.R_OK | os.W_OK):
        raise SandboxRuntimeUnavailable(
            f"sandbox_runtime='firecracker' needs KVM, and this user cannot open {KVM_DEVICE} "
            "for reading and writing. The harness does not fall back to another runtime."
        )


def require_firecracker_files(cfg: CoordinatorConfig) -> None:
    """Raise if a file that a microVM needs is missing. Names every missing file's role."""
    bin_dir = Path(cfg.paths.bin_dir)
    wanted = {
        "the Firecracker binary (paths.firecracker_bin)": Path(cfg.paths.firecracker_bin),
        "the guest kernel (paths.kernel_path)": Path(cfg.paths.kernel_path),
        "the agent root file system (paths.rootfs_path)": Path(cfg.paths.rootfs_path),
        "bin/merge_diff (make bin/merge_diff)": bin_dir / "merge_diff",
    }
    if cfg.backend == "uffd":
        wanted["bin/uffd_daemon (make bin/uffd_daemon)"] = bin_dir / "uffd_daemon"
    else:
        wanted["bin/pagemap_trim (make bin/pagemap_trim)"] = bin_dir / "pagemap_trim"
    missing = [role for role, path in wanted.items() if not path.exists()]
    if missing:
        raise SandboxRuntimeUnavailable(
            "sandbox_runtime='firecracker' cannot start, because these are missing: "
            + "; ".join(missing)
            + ". The harness does not fall back to another runtime."
        )


def firecracker_version(firecracker_bin: str) -> str:
    """The version number that `firecracker --version` prints, or ""."""
    try:
        out = subprocess.run(
            [firecracker_bin, "--version"], capture_output=True, text=True, timeout=5.0, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    m = re.search(r"(\d+\.\d+\.\d+)", out)
    return m.group(1) if m else ""


def load_fc_overlay() -> tuple[dict[str, Any], str, str]:
    """Read the JSON overlay that COPACK_FC_CONFIG names.

    Returns (overlay, first 16 hex of the SHA-256 of the file's bytes, the copy
    to publish). Unset means no overlay: ({}, "", ""). The file itself may
    name the kernel or the root file system under any folder. The copy that
    goes beside the results holds a fixed token in place of every value under
    `paths`, and that copy must pass the leak check.
    """
    path = os.environ.get(FC_CONFIG_ENV, "")
    if not path:
        return {}, "", ""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"{FC_CONFIG_ENV} names a file that cannot be read ({exc.strerror})") from None

    def no_twice(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"{FC_CONFIG_ENV}: the key {key!r} is given twice")
            out[key] = value
        return out

    try:
        overlay = json.loads(raw.decode("utf-8"), object_pairs_hook=no_twice)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{FC_CONFIG_ENV}: the file is not JSON ({exc})") from None
    if not isinstance(overlay, dict):
        raise ValueError(f"{FC_CONFIG_ENV}: the file must hold one JSON object")
    copy = dict(overlay)
    if isinstance(copy.get("paths"), dict):
        copy["paths"] = {key: PATH_TOKEN for key in copy["paths"]}
    copy_text = json.dumps(copy, indent=2, sort_keys=True) + "\n"
    try:
        check_fc_config_copy(copy_text)
    except ValueError as exc:
        raise ValueError(f"{FC_CONFIG_ENV}: {exc}") from None
    return overlay, hashlib.sha256(raw).hexdigest()[:16], copy_text


def _set_field(obj: Any, name: str, value: Any, where: str) -> None:
    fields = {f.name for f in dataclasses.fields(obj)}
    if name not in fields:
        raise ValueError(f"{FC_CONFIG_ENV}: unknown key {where}{name!r}")
    old = getattr(obj, name)
    if isinstance(old, bool):
        ok = isinstance(value, bool)
    elif isinstance(old, int):
        # A whole-number field: the kernel refuses a size such as 17180393472.0.
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(old, float):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = isinstance(value, type(old))
    if not ok:
        raise ValueError(
            f"{FC_CONFIG_ENV}: {where}{name} must be of type {type(old).__name__}, got {value!r}"
        )
    setattr(obj, name, type(old)(value) if isinstance(old, float) else value)


def build_fc_config(
    *,
    mock: bool,
    cgroup_name: str,
    sandbox_ram_mb: int,
    work_dir: Path,
    io_gate_path: str,
    high_wm_frac: float,
    admit_cap_frac: float,
    overlay: dict[str, Any],
) -> CoordinatorConfig:
    """The FCCoordinator configuration of one run: defaults, then the overlay.

    The overlay may set every CoordinatorConfig field except the two that the
    harness arguments own (cgroup_name, memory_max_mb), every PathsConfig field
    under "paths", "reaper" (true or false) to switch freezing on or off
    whatever the mode is, and "sandbox_mode" (one of SANDBOX_MODES). An unknown
    key is an error.
    """
    fc_dir = Path(work_dir) / "fc"
    repo_root = Path(__file__).resolve().parents[1]
    defaults = PathsConfig()
    paths = PathsConfig(
        work_dir=str(fc_dir),
        snapshots_dir=str(fc_dir / "snapshots"),
        sockets_dir=str(fc_dir / "sockets"),
        logs_dir=str(fc_dir / "logs"),
        golden_dir=str(fc_dir / "golden"),
        kv_dir=str(fc_dir / "kv"),
        # One diff slot per coordinator, so two lanes on one host do not share it.
        diff_ring_path=str(fc_dir / "diff.slot") if mock else diff_slot_path(cgroup_name),
        io_gate_path=io_gate_path or str(fc_dir / "io_gate.shm"),
        phase_map_path=str(fc_dir / "phases.json"),
        bin_dir=str(repo_root / "bin"),
        firecracker_bin=defaults.firecracker_bin,
        kernel_path=defaults.kernel_path,
        rootfs_path=GUEST_ROOTFS_DEFAULT,
    )
    cfg = CoordinatorConfig(
        backend="uffd",
        cgroup_name=cgroup_name,
        memory_max_mb=int(sandbox_ram_mb),
        swap_max_mb=0,
        high_wm_frac=high_wm_frac,
        admit_cap_frac=admit_cap_frac,
        smart_mode=True,
        # The harness owns the gate file. FCCoordinator gets the open gate, or none.
        enable_io_gate=False,
        paths=paths,
    )
    for key, value in overlay.items():
        if key in _OVERLAY_SWITCHES:
            if not isinstance(value, bool):
                raise ValueError(f"{FC_CONFIG_ENV}: {key} must be true or false")
        elif key == "sandbox_mode":
            if value not in SANDBOX_MODES:
                raise ValueError(f"{FC_CONFIG_ENV}: sandbox_mode must be one of {SANDBOX_MODES}")
        elif key == "tuned_setting":
            if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9_]{1,32}", value):
                raise ValueError(f"{FC_CONFIG_ENV}: tuned_setting must be a name of [a-z0-9_], 1 to 32 characters")
        elif key == "paths":
            if not isinstance(value, dict):
                raise ValueError(f"{FC_CONFIG_ENV}: paths must be an object")
            for pkey, pvalue in value.items():
                if pkey in dataclasses.asdict(cfg.paths) and pkey not in _OVERLAY_PATH_KEYS:
                    # The folders of a step are below its work folder. The step
                    # records that one folder, and the clean-up after a killed
                    # run removes it. A folder moved elsewhere would be in no record.
                    raise ValueError(
                        f"{FC_CONFIG_ENV}: paths.{pkey} is a folder or a file of the step, which the "
                        "harness places below --work-dir. The overlay may set only "
                        + ", ".join(f"paths.{k}" for k in _OVERLAY_PATH_KEYS)
                    )
                _set_field(cfg.paths, pkey, pvalue, "paths.")
        elif key in _OVERLAY_FIXED_BY_HARNESS:
            raise ValueError(
                f"{FC_CONFIG_ENV}: {key} comes from the harness arguments and cannot be in the overlay"
            )
        else:
            _set_field(cfg, key, value, "")
    return cfg


@dataclass
class FCSandboxSlot(CodingSandboxSlot):
    """The harness's view of one microVM sandbox.

    The harness sets `phase` directly (as it does for an OS-process sandbox),
    and the freeze victim is chosen inside FCCoordinator. So a write to
    `phase` is passed on to FCCoordinator.set_phase.
    """

    fc_rec: Any = None
    on_phase: Callable[[str, str], None] | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name == "phase":
            cb = self.__dict__.get("on_phase")
            if cb is not None:
                cb(self.agent_id, value)


class _RpcBridge:
    """Serves `unix_json_rpc(slot.sock_path, request)`: one UNIX socket and one thread per agent."""

    def __init__(self, handler: Callable[[str, dict[str, Any]], dict[str, Any]]) -> None:
        self._handler = handler
        self._lock = threading.Lock()
        self._socks: dict[str, tuple[socket.socket, Path]] = {}

    def add(self, agent_id: str, sock_path: Path) -> None:
        sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        srv.listen(4)
        with self._lock:
            self._socks[agent_id] = (srv, sock_path)
        threading.Thread(
            target=self._serve, args=(agent_id, srv), name=f"fc-rpc-{agent_id}", daemon=True
        ).start()

    def remove(self, agent_id: str) -> None:
        with self._lock:
            entry = self._socks.pop(agent_id, None)
        if entry is None:
            return
        srv, sock_path = entry
        try:
            srv.shutdown(socket.SHUT_RDWR)  # wakes the thread that waits in accept()
        except OSError:
            pass
        srv.close()
        sock_path.unlink(missing_ok=True)

    def close(self) -> None:
        with self._lock:
            agents = list(self._socks)
        for agent_id in agents:
            self.remove(agent_id)

    def _serve(self, agent_id: str, srv: socket.socket) -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            try:
                f = conn.makefile("rwb", buffering=0)
                while True:
                    line = f.readline()
                    if not line:
                        break
                    try:
                        resp = self._handler(agent_id, json.loads(line.decode("utf-8")))
                    except Exception as exc:
                        resp = {"ok": False, "error": str(exc)}
                    f.write((json.dumps(resp) + "\n").encode("utf-8"))
            except OSError:
                pass
            finally:
                conn.close()


class _VsockGuest:
    """The guest daemon of a real microVM, reached with FCCoordinator.run_guest_cmd."""

    def __init__(self, fc: FCCoordinator) -> None:
        self._fc = fc

    def init_request(self, slot: FCSandboxSlot) -> dict[str, Any]:
        return {
            "op": "INIT",
            "agent_id": slot.agent_id,
            "repo_dir": f"{GUEST_REPOS_ROOT}/{slot.repo_name}",
            "target_rss_mb": slot.target_rss_mb,
        }

    def call(self, slot: FCSandboxSlot, req: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        raw = self._fc.run_guest_cmd(slot.agent_id, json.dumps(req), timeout_s=timeout_s)
        if not raw:
            raise RuntimeError(f"the guest of {slot.agent_id} closed the connection without a reply")
        reply = json.loads(raw)
        if not isinstance(reply, dict):
            raise RuntimeError(f"the guest of {slot.agent_id} sent no JSON object: {raw[:80]!r}")
        return reply

    def forget(self, agent_id: str) -> None:
        del agent_id


class _MockGuest:
    """Stands in for the guest when FCCoordinator runs with mock_runtime=True.

    The request handler is the one of the sandbox daemon, with one state object
    per agent in this process. After each request the mock VM's memory is set
    through the mock's own guest command (TOUCH), so that FCCoordinator's
    admission and reaper see memory rise and fall as a fleet would cause.
    """

    def __init__(self, fc: FCCoordinator, pytest_bin: str) -> None:
        self._fc = fc
        self._pytest_bin = pytest_bin
        self._lock = threading.Lock()
        self._states: dict[str, RealCodingAgentState] = {}

    def init_request(self, slot: FCSandboxSlot) -> dict[str, Any]:
        return {
            "op": "INIT",
            "agent_id": slot.agent_id,
            "repo_dir": str(slot.workspace_dir),
            "target_rss_mb": 0.0,  # no padding: the state lives in the harness process
        }

    def _touch(self, slot: FCSandboxSlot, state: RealCodingAgentState, burst_mb: float = 0.0) -> None:
        # The mock adds its own 45 MiB base to the number it is given.
        vm_mb = slot.target_rss_mb + 8.0 * state.turns_completed + burst_mb
        self._fc.run_guest_cmd(slot.agent_id, f"TOUCH {max(1.0, vm_mb - 45.0):.1f}")

    def call(self, slot: FCSandboxSlot, req: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        del timeout_s
        with self._lock:
            if req.get("op") == "INIT":
                self._states[slot.agent_id] = RealCodingAgentState()
            state = self._states.get(slot.agent_id)
        if state is None:
            return {"ok": False, "error": "the sandbox has no state: INIT did not run"}
        if req.get("op") == "PATCH_AND_TEST":
            self._touch(slot, state, burst_mb=TOOL_BURST_BYTES / (1024.0 * 1024.0))
        try:
            resp = handle_request(state, req, self._pytest_bin)
        finally:
            self._touch(slot, state)
        return resp if resp is not None else {"ok": True}

    def forget(self, agent_id: str) -> None:
        with self._lock:
            self._states.pop(agent_id, None)


class FCSandboxRuntime:
    """What CoLocatedSandboxCoordinator delegates to when the runtime is not `process`.

    `owner` is the CoLocatedSandboxCoordinator. Its `_lock`, `_cond`, `_slots`
    and `_tool_burst_reserved_bytes` stay the one place for that state, so the
    harness and the tests read the same fields with every runtime.
    """

    def __init__(
        self,
        owner: Any,
        runtime: str,
        cgroup_name: str,
        sandbox_ram_mb: int,
        io_gate_path: str,
    ) -> None:
        self.owner = owner
        self.mock = runtime == "mock"
        if not self.mock:
            require_kvm()
        self.overlay, self.overlay_sha, self.overlay_text = load_fc_overlay()
        self.cfg = build_fc_config(
            mock=self.mock,
            cgroup_name=cgroup_name,
            sandbox_ram_mb=sandbox_ram_mb,
            work_dir=owner.work_dir,
            io_gate_path=io_gate_path,
            high_wm_frac=owner.high_wm_frac,
            admit_cap_frac=owner.admit_cap_frac,
            overlay=self.overlay,
        )
        self.sandbox_mode, self.reaper_enabled, self.first_wake_guard = resolve_sandbox_mode(
            self.overlay, owner.mode, self.cfg.swap_max_mb
        )
        self.tuned_setting = tuned_setting_of(self.overlay, self.sandbox_mode)
        self.fc_version = ""
        self._gate: NVMeIOGate | None = None
        # A socket path that is too long shows only as a guest that never answers.
        check_socket_path_len(fc_socket_paths(self.cfg, ["x" * 8, f"golden_{self.cfg.guest_mem_mb}"]))
        if not self.mock:
            self.cfg.apply_smart_defaults()
            self.cfg.validate()
            require_firecracker_files(self.cfg)
            self.fc_version = firecracker_version(self.cfg.paths.firecracker_bin)
            if io_gate_path and os.path.exists(io_gate_path):
                self._gate = NVMeIOGate(io_gate_path, create=False)
        # Nothing of an earlier run with this work folder may reach this one: a
        # killed run leaves its golden snapshot and its agents' snapshots here.
        shutil.rmtree(Path(owner.work_dir) / "fc", ignore_errors=True)
        self._wake_reserved_bytes = 0
        self._wake_reservations: dict[str, int] = {}
        self._wake_holds = 0
        self._wake_failures = 0
        self.fc = FCCoordinator(self.cfg, io_gate=self._gate, mock_runtime=self.mock)
        self.cgroup = self.fc.cgroup
        self._guest: _VsockGuest | _MockGuest = (
            _MockGuest(self.fc, owner.pytest_bin) if self.mock else _VsockGuest(self.fc)
        )
        self._bridge = _RpcBridge(self._guest_rpc)
        self._golden_lock = threading.Lock()
        self._golden_ready = False
        self._next_numeric_id = 0
        # The agent-aware swap modes: one cgroup for each VM, and AgentSwap.
        self.swap: AgentSwap | None = None
        self._vm_cgroups: set[str] = set()   # VMs whose own cgroup exists
        self._readbacks: set[str] = set()    # VMs with a read-back in flight
        self._turn_ends: dict[str, threading.Thread] = {}  # VMs whose turn-end call runs
        self._idle_vms: set[str] = set()     # VMs whose turn ended, with no read-back started since
        self._owed_wake_ms: dict[str, float] = {}  # waits that the VM's next wake time takes
        self._turn_end_wait_ms = 0.0
        # What the harness told, by kind, in every mode; and turn-end calls that raised.
        # `tool` is the pause after a tool. It has no column of its own: it is
        # in the step's end line (counters()).
        self._idle_signals = {"llm": 0, "pause": 0, "end": 0, "tool": 0, "errors": 0}
        self._spawn_vm = threading.local()   # .name: the VM that this thread wakes
        if self.sandbox_mode in AGENT_SWAP_MODES:
            self._start_agent_swap()
        # The tuned swap mode: the cell that applies the host's settings.
        self.tuned: Any = None
        # What the tuned cell said of itself after its set-up; the row's two tuned values.
        self._tuned_row: dict[str, Any] = {"tuned_applied": 0, "tuned_memory_high": ""}
        self._memory_high_was: tuple[Path, str] | None = None  # what memory.high held before a tuned cell
        if self.sandbox_mode == "swap_tuned":
            self.tuned = tuned_swap_cell(
                self.tuned_setting, self.cgroup.path, runtime, Path(owner.work_dir)
            )

    # --- what the harness reads after a run ---

    @property
    def freezes(self) -> int:
        return self.fc.stats.freezes

    @property
    def restores(self) -> int:
        return self.fc.stats.restores

    @property
    def peak_live(self) -> int:
        return self.fc.stats.peak_live_vms

    @property
    def freeze_mb_samples(self) -> list[float]:
        # FCCoordinator publishes totals, not one size per freeze. The list holds
        # the mean once per merged diff, so its length and its average are right.
        n = self.fc.stats.diffs_merged
        if n <= 0:
            return []
        mean_mb = self.fc.stats.diff_bytes_merged / (1024.0 * 1024.0) / n
        return [round(mean_mb, 2)] * n

    def live_count(self) -> int:
        return self.fc.live_vm_count()

    def cell_extra(self) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "fc_backend": self.cfg.backend,
            "fc_reaper": int(self.reaper_enabled),
            "first_wake_guard": int(self.first_wake_guard),
            "guest_mem_mb": self.cfg.guest_mem_mb,
        }
        if self.overlay_sha:
            extra["fc_config"] = self.overlay_sha
        return extra

    def runtime_columns(self) -> dict[str, Any]:
        """Extra result columns of a VM runtime. The names are RUNTIME_COLUMNS in every run.

        shortcut: FCCoordinator counts failed freezes and failed wakes in one
        number (stats.errors). The wakes that failed are counted here, and the
        rest is taken as failed freezes. Upgrade when FCCoordinator has one
        counter for each.
        """
        stats = self.fc.stats
        values = {
            "freeze_failures": max(0, int(getattr(stats, "errors", 0)) - self._wake_failures),
            "freeze_rollbacks": int(getattr(stats, "freeze_rollbacks", 0)),
            "admission_escapes": int(getattr(stats, "admission_escapes", 0)),
            "margin_overruns": int(getattr(stats, "margin_overruns", 0)),
            "sandbox_mode": self.sandbox_mode,
            # 1: a wake can be held. The VM manager holds one while the reaper
            # runs or there is no swap; the first-wake guard holds first wakes.
            "admission_gated": int(
                self.reaper_enabled or self.first_wake_guard or self.cfg.swap_max_mb == 0
            ),
            "admit_waits": int(getattr(stats, "admit_waits", 0)),
            # A VM manager without the admission reserve has neither field: the
            # reserve is off, and no wake waited for it.
            "admission_reserve": int(bool(getattr(self.fc, "admission_reserve", False))),
            "reserve_waits": int(getattr(stats, "reserve_waits", 0)),
            **(self.swap.columns() if self.swap is not None else dict.fromkeys(ASWAP_COLUMNS, "")),
            # shortcut: of the tuned cell's columns only these are in the row;
            # the others are in the step's end line. Upgrade when the analysis
            # needs one more of them in the row.
            # tuned_applied is the cell's own flag: 0 for a cell that wrote
            # nothing (the mock with no stand-in tree). tuned_memory_high is
            # memory.high of the sandbox cgroup as the cell read it after its set-up.
            "tuned_setting": self.tuned_setting,
            **(self._tuned_row if self.sandbox_mode == "swap_tuned" else dict.fromkeys(self._tuned_row, "")),
            # The idle signals that the harness gave, by kind; equal in every mode of one fleet file.
            "idle_llm_signals": self._idle_signals["llm"],
            "idle_pause_signals": self._idle_signals["pause"],
            "idle_end_signals": self._idle_signals["end"],
            # Turn-end calls of the swap class that raised, and the time that
            # answers waited for a turn-end reclaim (it is in the wake times too).
            "idle_signal_errors": self._idle_signals["errors"],
            "turn_end_wait_ms": round(self._turn_end_wait_ms, 3),
        }
        assert tuple(values) == RUNTIME_COLUMNS
        return values

    def counters(self) -> dict[str, int]:
        """Counters of this runtime that are no result columns. Printed at the end of a step."""
        return {
            "vm_errors": int(getattr(self.fc.stats, "errors", 0)),
            "wake_failures": self._wake_failures,
            "wake_guard_holds": self._wake_holds,
            "idle_tool_signals": self._idle_signals["tool"],
        }

    # --- life cycle ---

    def register(self, agent_id: str, repo_src: Path, target_rss_mb: float) -> FCSandboxSlot:
        owner = self.owner
        if self.mock:
            ws = owner.ws_dir / agent_id
            if ws.exists():
                shutil.rmtree(ws, ignore_errors=True)
            shutil.copytree(repo_src, ws, symlinks=True)
        else:
            # The repository is in the guest image, and the guest copies it into its own RAM.
            ws = Path(GUEST_REPOS_ROOT) / repo_src.name
        with owner._lock:
            self._next_numeric_id += 1
            numeric_id = self._next_numeric_id
        check_socket_path_len(
            [*fc_socket_paths(self.cfg, [agent_id]), owner.socks_dir / f"{agent_id}.sock"]
        )
        # The agent's snapshot folder is this run's. A snapshot that an earlier
        # run left under the same name must not be restored into this one.
        shutil.rmtree(Path(self.cfg.paths.snapshots_dir) / agent_id, ignore_errors=True)
        if self.swap is not None:
            self.swap.make_cgroup(agent_id)
            with owner._lock:
                self._vm_cgroups.add(agent_id)
        # The admission reserve counts a fresh VM at the size that the harness declares for
        # a sandbox. A larger fresh_vm_mb of the config overlay stays.
        rec = self.fc.register_agent(
            agent_id, numeric_id, tier_mb=self.cfg.guest_mem_mb,
            fresh_vm_mb=max(float(target_rss_mb), self.fc.fresh_vm_mb),
        )
        slot = FCSandboxSlot(
            agent_id=agent_id,
            repo_name=repo_src.name,
            repo_src=repo_src,
            workspace_dir=ws,
            sock_path=owner.socks_dir / f"{agent_id}.sock",
            snap_path=rec.vmstate_path,
            golden_base_path=Path(self.cfg.paths.golden_dir),
            target_rss_mb=target_rss_mb,
            last_active_ts=time.monotonic(),
            fc_rec=rec,
        )
        slot.on_phase = self._on_phase
        self._bridge.add(agent_id, slot.sock_path)
        with owner._lock:
            owner._slots[agent_id] = slot
        return slot

    def _ensure_golden(self) -> None:
        with self._golden_lock:
            if not self._golden_ready:
                # force: never reuse a golden snapshot that is already on disk.
                self.fc.build_golden_snapshot(self.cfg.guest_mem_mb, force=True)
                self._golden_ready = True

    def start(self) -> None:
        if self.tuned is not None:
            # Before the first VM. stop() puts the settings back, also after a
            # set-up that failed half-way.
            self._set_memory_high_for_tuned()
            self.tuned.set_up()
            cols = self.tuned.columns()
            self._tuned_row = {
                "tuned_applied": int(cols.get("tuned_applied", 0)),
                "tuned_memory_high": cols.get("tuned_memory_high", ""),
            }
        if self.swap is not None and self.sandbox_mode == "swap_agent":
            # The class's pressure rule: it reclaims from idle VMs when the
            # memory in use passes its share of the sandbox cgroup's limit.
            self.swap.watch_pressure()
        self._ensure_golden()
        if self.reaper_enabled:
            self.fc.start()

    def stop(self) -> None:
        """End every VM and remove what this run made. Safe after a start that failed."""
        self._bridge.close()
        try:
            print(
                "VM manager at the end of the step: "
                f"{json.dumps({**self.fc.summary(), **self.counters(), **self.runtime_columns()}, default=str)}",
                flush=True,
            )
        except Exception as exc:  # a summary must never stop the clean-up
            print(f"VM manager summary failed: {type(exc).__name__}", flush=True)
        if self.swap is not None:
            self.swap.stop_watch()
        self.fc.stop()
        self.cgroup.kill_all()
        if self._gate is not None:
            self._gate.close()
            self._gate = None
        tuned_error: Exception | None = None
        if self.tuned is not None:
            # After the last VM has ended, and before the sandbox cgroup goes.
            if not self.mock:
                wait_cgroup_empty(self.cgroup.path)
            try:
                self._tear_down_tuned()
            except Exception as exc:  # the clean-up below must still run
                tuned_error = exc
        # cgroup.kill returns before the processes are gone.
        emptied = self.mock or wait_cgroup_empty(self.cgroup.path)
        if self.swap is not None:
            # The sandbox cgroup cannot be removed before its children. The row
            # is built before this point, so this line is the only count of
            # the children that stay after the kill.
            print(
                f"Child cgroups of the sandbox cgroup that stayed: {self._remove_child_cgroups()}",
                flush=True,
            )
        if not self.mock:
            try:
                self.cgroup.path.rmdir()
            except FileNotFoundError:
                pass
            except OSError as exc:
                print(
                    f"The sandbox cgroup {self.cgroup.path.name} stays ({exc.strerror}; "
                    f"empty: {emptied}). Its parent cannot be removed before it.",
                    flush=True,
                )
        if tuned_error is not None:
            # A host whose settings are not put back gives no row: the step fails.
            raise tuned_error

    def _set_memory_high_for_tuned(self) -> None:
        """Give the cell's cgroup the memory.high that a setting with `memory_high` expects.

        On a real host the settings' cell does not write memory.high. It checks
        that the harness has set it to the setting's share of the cap, as the
        density harness does with its own option, and it refuses the setting
        when the file still holds `max`. The fleet harness has no such option,
        so the runtime writes the share here, before the cell's set-up, and
        puts the old text back after its tear-down.
        """
        cell = self.tuned
        cgroup_dir = getattr(cell, "cgroup_dir", None)
        parts = getattr(cell, "parts", None)
        if cgroup_dir is None or parts is None or "memory_high" not in parts():
            return
        from . import host_tuning

        mib = 1024 * 1024
        try:
            cap_mb = int((Path(cgroup_dir) / "memory.max").read_text(encoding="utf-8").strip()) // mib
        except (OSError, ValueError):
            cap_mb = int(self.cfg.memory_max_mb)  # the cap that the harness gave the sandbox cgroup
        target = Path(cgroup_dir) / "memory.high"
        self._memory_high_was = (target, target.read_text(encoding="utf-8"))
        target.write_text(f"{int(cap_mb * host_tuning.HIGH_PCT / 100.0) * mib}\n", encoding="utf-8")

    def _tear_down_tuned(self) -> None:
        """Put the host's settings back. Raises when a value cannot be put back."""
        cell, self.tuned = self.tuned, None
        if cell is None:
            return
        still_set = self._tuned_still_set(cell)  # before the values are put back
        try:
            cell.tear_down()
            if self._memory_high_was is not None:
                target, text = self._memory_high_was
                self._memory_high_was = None
                target.write_text(text, encoding="utf-8")
        finally:
            line = {**cell.columns(), "tuned_still_set": still_set}
            print(f"Tuned swap settings at the end of the step: {json.dumps(line, default=str)}", flush=True)

    @staticmethod
    def _tuned_still_set(cell: Any) -> dict[str, int]:
        """For each kernel file that the setting wrote: 1 when it still reads as set, else 0.

        Read after the last VM and before the tear-down. A value that another
        writer changed during the step is 0 here, though the cell's columns
        hold what it read at its set-up. Empty for a cell that wrote nothing.
        """
        if not cell.columns().get("tuned_applied") or not hasattr(cell, "knob_values"):
            return {}
        from . import host_tuning

        out: dict[str, int] = {}
        try:
            for knob, value in cell.knob_values():
                try:
                    # The cell's own reader: it knows a file that shows a choice in brackets.
                    out[knob.name] = int(host_tuning.same(value, host_tuning._text(cell.file(knob))))
                except OSError:
                    out[knob.name] = 0
        except Exception:  # the end line must never stop the tear-down
            pass
        return out

    def _on_phase(self, agent_id: str, phase: str) -> None:
        try:
            self.fc.set_phase(agent_id, AgentPhase(phase))
        except ValueError:
            pass  # a phase that only the KV policy knows (UNKNOWN, SHARED)

    def acquire_hot(self, agent_id: str, timeout_s: float | None) -> tuple[FCSandboxSlot, float]:
        owner = self.owner
        t0 = time.monotonic()
        slot = owner._slots[agent_id]
        self._ensure_golden()
        budget_s = _FOREVER_S if timeout_s is None else float(timeout_s)
        with owner._lock:
            first = not slot.has_run_turn
        if self.first_wake_guard and first:
            self._hold_wake(slot, budget_s)
        try:
            self._spawn_vm.name = agent_id
            try:
                self.fc.acquire_hot(
                    agent_id,
                    # What the guard's hold used comes off the caller's limit.
                    timeout_s=budget_s
                    if timeout_s is None
                    else max(0.05, budget_s - (time.monotonic() - t0)),
                )
            except Exception as exc:
                with owner._lock:
                    self._wake_failures += 1
                if isinstance(exc, TimeoutError) and not isinstance(exc, AdmissionTimeoutError):
                    raise AdmissionTimeoutError(str(exc)) from exc
                raise
            finally:
                self._spawn_vm.name = None
            # The command waits for the VM's read-back: the rest of the one that
            # the answer started, or a whole one after a pause. The wait is
            # inside this call, so it is in the wake time.
            self._wake_for_command(agent_id)
            with owner._lock:
                slot.busy = True
                object.__setattr__(slot, "phase", AgentPhase.ACTING.value)
                slot.last_active_ts = time.monotonic()
                slot.state = "HOT"
                first_wake = not slot.has_run_turn
            if first_wake:
                try:
                    res = self._guest.call(slot, self._guest.init_request(slot), timeout_s=60.0)
                    if not res.get("ok"):
                        raise RuntimeError(f"Sandbox INIT failed: {res}")
                except Exception:
                    self.release(agent_id, AgentPhase.IDLE.value)
                    raise
                with owner._lock:
                    slot.has_run_turn = True
        finally:
            # The wake is over: the cgroup's own number counts the VM now.
            self._release_wake(agent_id)
        with owner._lock:
            # What the agent waited for its VM since its last command, outside this call.
            owed_ms = self._owed_wake_ms.pop(agent_id, 0.0)
        return slot, (time.monotonic() - t0) * 1000.0 + owed_ms

    def _hold_wake(self, slot: FCSandboxSlot, budget_s: float) -> None:
        """Reserve what a VM's first wake will add, and hold the wake while there is no room.

        FCCoordinator admits a VM by the memory in use at that moment, with a
        reserve of at most 140 MiB that it learns from VMs just after their
        fork. A new VM then grows by its agent state during INIT. So first
        wakes that are admitted together can pass the cap together. This guard
        counts what the starts in flight will still add. The reservation ends
        when acquire_hot ends, after INIT, when the cgroup's own number counts
        the VM's state.

        It holds only while another start is in flight, and a start in flight
        depends on no other call of its caller. With none in flight,
        FCCoordinator's own admission decides. The hold ends at the caller's
        limit (timeout_s) with AdmissionTimeoutError. A caller that gives no
        limit waits as long as the start in flight waits in FCCoordinator.

        shortcut: this covers the first wake only. A thawed VM also grows
        after it was admitted, while its tool pages its memory back in, and a
        tool burst adds to that. Only a reserve per VM inside FCCoordinator
        covers those; upgrade when it has one.
        """
        need = int(slot.target_rss_mb * 1024 * 1024)
        cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
        deadline = time.monotonic() + budget_s
        owner = self.owner
        held = False
        with owner._cond:
            while (
                self._wake_reserved_bytes > 0
                and self.cgroup.read_memory_current() + self._wake_reserved_bytes + need > cap_bytes
            ):
                if not held:
                    held = True
                    self._wake_holds += 1
                if time.monotonic() >= deadline:
                    raise AdmissionTimeoutError(
                        f"wake of {slot.agent_id}: no room below the admission cap in time"
                    )
                owner._cond.wait(timeout=0.025)
            self._wake_reserved_bytes += need
            self._wake_reservations[slot.agent_id] = need

    def _release_wake(self, agent_id: str) -> None:
        owner = self.owner
        with owner._cond:
            reserved = self._wake_reservations.pop(agent_id, 0)
            if reserved:
                self._wake_reserved_bytes = max(0, self._wake_reserved_bytes - reserved)
                owner._cond.notify_all()

    def release(self, agent_id: str, next_phase: str) -> None:
        owner = self.owner
        with owner._cond:
            slot = owner._slots[agent_id]
            object.__setattr__(slot, "phase", next_phase)
            slot.last_active_ts = time.monotonic()
            slot.busy = False
            owner._cond.notify_all()
        try:
            fc_phase = AgentPhase(next_phase)
        except ValueError:
            fc_phase = AgentPhase.IDLE
        self.fc.release_after_turn(agent_id, next_phase=fc_phase)

    def destroy_agent(self, agent_id: str) -> None:
        owner = self.owner
        with owner._cond:
            slot = owner._slots.get(agent_id)
            if slot is None or slot.state == "DESTROYED":
                return
            while slot.busy:
                owner._cond.wait(timeout=0.02)
            slot.busy = True
            slot.state = "DESTROYED"
        try:
            self._release_wake(agent_id)
            rec = slot.fc_rec
            # A freeze by FCCoordinator's reaper may be in flight on this VM. Wait
            # for it, so the VM's processes are not killed under the snapshot.
            # shortcut: the wait and the destroy are not one atomic step; the
            # reaper can still pick this VM in between. Only a destroy that waits
            # inside FCCoordinator closes that window.
            deadline = time.monotonic() + 60.0
            while rec.busy and time.monotonic() < deadline:
                time.sleep(0.005)
            # The teardown never waits for a read-back. The VM ends first, and a
            # read-back that is still in flight is left: it ends by itself when
            # the VM's process is gone, and the class forgets it with the cgroup.
            self.fc.destroy_agent(agent_id)
            self._finish_turn_end(agent_id)
            with owner._lock:
                self._readbacks.discard(agent_id)
                self._idle_vms.discard(agent_id)
            self._remove_vm_cgroup(agent_id)
            self._bridge.remove(agent_id)
            self._guest.forget(agent_id)
            # FCCoordinator keeps the snapshot files of a destroyed agent. Remove
            # them, as the process runtime removes its snapshot and workspace.
            shutil.rmtree(rec.snap_dir, ignore_errors=True)
            shutil.rmtree(rec.sock_dir, ignore_errors=True)
            if self.mock and slot.workspace_dir.exists():
                shutil.rmtree(slot.workspace_dir, ignore_errors=True)
        finally:
            with owner._cond:
                slot.busy = False
                owner._cond.notify_all()

    # --- agent-aware swap ---

    def _start_agent_swap(self) -> None:
        """Make the AgentSwap of the run, with the sandbox cgroup as its parent."""
        parent = self.cgroup.path
        if self.mock:
            # The mock has no cgroup files. A folder of this run stands for the
            # sandbox cgroup, with the memory controller already on.
            parent = Path(self.cfg.paths.work_dir) / "cgroup"
            parent.mkdir(parents=True, exist_ok=True)
            (parent / "cgroup.subtree_control").write_text("memory\n", encoding="utf-8")
        self.swap = AgentSwap(parent)
        if not self.mock:
            # A cgroup with child cgroups may hold no process itself. FCCoordinator
            # starts every process of a VM through cgroup.spawn_in_cgroup, so that
            # call now starts it in the VM's own cgroup. A process of no VM (the
            # golden VM) goes to the child `aux`.
            (parent / "aux").mkdir(exist_ok=True)
            self.cgroup.spawn_in_cgroup = self._spawn_in_vm_cgroup  # type: ignore[method-assign]

    def _spawn_in_vm_cgroup(
        self, cmd: list[str], stdout: Any = subprocess.DEVNULL, stderr: Any = subprocess.DEVNULL
    ) -> subprocess.Popen[bytes]:
        assert self.swap is not None
        vm = getattr(self._spawn_vm, "name", None)
        folder = self.swap.cgroup_dir(vm) if vm else self.swap.parent / "aux"
        procs_file = str(folder / "cgroup.procs")

        def _preexec() -> None:
            with open(procs_file, "w", encoding="utf-8") as f:
                f.write(f"{os.getpid()}\n")

        return subprocess.Popen(cmd, stdout=stdout, stderr=stderr, preexec_fn=_preexec)

    def _finish_readback(self, agent_id: str) -> None:
        """Wait for the rest of the VM's read-back, if one is in flight."""
        self._finish_turn_end(agent_id)
        with self.owner._lock:
            in_flight = agent_id in self._readbacks
            self._readbacks.discard(agent_id)
        if in_flight and self.swap is not None:
            self.swap.finish_wake(agent_id)

    # The idle signals. A harness tells the coordinator each idle period of an
    # agent's sandbox: the LLM call (llm_submitted), a pause of the fleet file
    # before a call, and the pause at the agent's end (agent_idle). CoPack's
    # reaper gets the same periods through the sandbox's phase. The agent-aware
    # swap modes act on them here, and every mode counts them for the row.

    def llm_submitted(self, agent_id: str) -> None:
        """The agent's LLM call was sent: its turn ended, and its VM waits for the answer."""
        self._idle_signal(agent_id, "llm")

    def agent_idle(self, agent_id: str, kind: str) -> None:
        """A pause of the agent began: `pause` (before a call) or `end` (after its last step)."""
        self._idle_signal(agent_id, kind)

    def _idle_signal(self, agent_id: str, kind: str) -> None:
        with self.owner._lock:
            self._idle_signals[kind] += 1
            already_idle = agent_id in self._idle_vms
            # A read-back in flight: the answer before was told, so a command
            # follows this pause. The time from that answer to the command is
            # not idle time for the class; the signal is counted and no more.
            awaited = agent_id in self._readbacks
        slot = self.owner._slots[agent_id]
        if self.swap is None or not slot.has_run_turn or already_idle or awaited:
            # No swap class, no VM yet, an idle period that goes on, or a VM
            # that a command waits for: the VM stays as the signal before left it.
            return
        # The class's call at a turn end. swap_agent_turn_end reclaims from the
        # VM now; swap_agent only marks it idle.
        turn_end = (
            self.swap.turn_ended if self.sandbox_mode == "swap_agent_turn_end" else self.swap.turn_idle
        )

        def run() -> None:
            try:
                turn_end(agent_id, slot.fc_rec.fc_pid)
            except Exception:  # nobody waits on this thread for a result
                with self.owner._lock:
                    self._idle_signals["errors"] += 1

        # It runs beside the LLM call and not before it, so the call is not sent late.
        thread = threading.Thread(target=run, name="aswap-turn-end", daemon=True)
        with self.owner._lock:
            self._turn_ends[agent_id] = thread
            self._idle_vms.add(agent_id)
        thread.start()

    def _finish_turn_end(self, agent_id: str) -> float:
        """Wait for the VM's turn-end call, if it still runs. Returns the wait in ms."""
        with self.owner._lock:
            thread = self._turn_ends.pop(agent_id, None)
        if thread is None:
            return 0.0
        t0 = time.monotonic()
        thread.join()
        return (time.monotonic() - t0) * 1000.0

    def _start_readback(self, agent_id: str) -> float:
        """Start the VM's read-back; it does not wait for it. Returns the wait for the turn-end call in ms."""
        assert self.swap is not None
        waited_ms = self._finish_turn_end(agent_id)
        with self.owner._lock:
            self._idle_vms.discard(agent_id)
            self._readbacks.add(agent_id)
        self.swap.start_wake(agent_id, self.owner._slots[agent_id].fc_rec.fc_pid)
        return waited_ms

    def llm_answered(self, agent_id: str) -> None:
        """The answer arrived and a tool command follows it, at once or after a
        pause: start the VM's read-back, so that the command finds it under way.

        A turn-end reclaim that still runs is waited for first. That wait is
        the agent's, between its answer and its next command: it is added to
        the VM's next wake time and to turn_end_wait_ms.
        """
        if self.swap is None or not self.owner._slots[agent_id].has_run_turn:
            return
        with self.owner._lock:
            idle = agent_id in self._idle_vms
        if not idle:
            return
        waited_ms = self._start_readback(agent_id)
        with self.owner._lock:
            self._turn_end_wait_ms += waited_ms
            self._owed_wake_ms[agent_id] = self._owed_wake_ms.get(agent_id, 0.0) + waited_ms

    def _wake_for_command(self, agent_id: str) -> None:
        """A command needs the VM: start its read-back if the VM is idle and none is in flight, then wait for it."""
        if self.swap is None:
            return
        with self.owner._lock:
            idle = agent_id in self._idle_vms and agent_id not in self._readbacks
        if idle:
            self._start_readback(agent_id)
        self._finish_readback(agent_id)

    def _remove_child_cgroups(self) -> int:
        """Remove the cgroup of each VM that is left, and `aux`. Returns how many stayed."""
        assert self.swap is not None
        for agent_id in sorted(self._vm_cgroups):
            # An agent that failed during its LLM call left its turn-end call running.
            self._finish_turn_end(agent_id)
            self._remove_vm_cgroup(agent_id)
        stayed = len(self._vm_cgroups)
        try:
            (self.swap.parent / "aux").rmdir()
        except FileNotFoundError:
            pass
        except OSError:
            stayed += 1
        return stayed

    def _remove_vm_cgroup(self, agent_id: str) -> None:
        if self.swap is not None and agent_id in self._vm_cgroups:
            if self.swap.remove_cgroup(agent_id)["status"] != "refused":
                self._vm_cgroups.discard(agent_id)

    # --- tool burst lease ---

    def _tool_burst_lease_on(self) -> bool:
        """The lease is part of admission. A mode that the VM manager does not gate has none.

        The VM manager skips admission when there is swap and no reaper. Under
        that same condition a lease would let one tool run at a time below a
        cap that the fleet does not fit in, and the row would still say that
        nothing gates the mode.
        """
        return self.owner.is_v23 and not (self.cfg.swap_max_mb > 0 and not self.reaper_enabled)

    def acquire_tool_burst_lease(self) -> None:
        """Hold back a pytest burst while the sandbox cgroup has no room for it.

        The process runtime waits on the same sum. One thing differs on purpose:
        when no other burst is running, the lease is given at once. Every waiter
        keeps its own VM busy, so with no burst running nobody else can free
        memory for it, and a wait would never end.
        """
        owner = self.owner
        if not self._tool_burst_lease_on():
            return
        cap_bytes = int(self.cgroup.memory_max_bytes * self.cfg.admit_cap_frac)
        with owner._cond:
            while (
                owner._tool_burst_reserved_bytes > 0
                and self.cgroup.read_memory_current()
                + owner._tool_burst_reserved_bytes
                + TOOL_BURST_BYTES
                > cap_bytes
                and self.fc.live_vm_count() > 1
            ):
                owner._cond.wait(timeout=0.025)
            owner._tool_burst_reserved_bytes += TOOL_BURST_BYTES

    def release_tool_burst_lease(self) -> None:
        owner = self.owner
        if not self._tool_burst_lease_on():
            return
        with owner._cond:
            owner._tool_burst_reserved_bytes = max(
                0, owner._tool_burst_reserved_bytes - TOOL_BURST_BYTES
            )
            owner._cond.notify_all()

    # --- tool calls ---

    def _guest_rpc(self, agent_id: str, req: dict[str, Any]) -> dict[str, Any]:
        owner = self.owner
        with owner._lock:
            slot = owner._slots.get(agent_id)
            held = slot is not None and slot.busy and slot.state == "HOT" and slot.has_run_turn
        if not held:
            return {"ok": False, "error": f"sandbox {agent_id} is not acquired: call acquire_hot first"}
        op = req.get("op")
        if op not in GUEST_OPS:
            return {"ok": False, "error": f"unknown op {op}"}
        return self._guest.call(slot, req, timeout_s=90.0)
