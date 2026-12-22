"""Configuration dataclasses, security validation, and vLLM staging-cliff guards."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Measured FP16/BF16 KV bytes per token for common open models
# (AWQ/GPTQ quantize weights to INT4 while KV cache remains FP16/BF16).
MODEL_KV_BYTES_PER_TOKEN: dict[str, int] = {
    "Qwen/Qwen2.5-7B-Instruct": 56 * 1024,            # 28L x 4 KVH x 128 x 4B = 56 KiB/tok
    "Qwen/Qwen2.5-7B-Instruct-AWQ": 56 * 1024,        # 56 KiB/tok
    "Qwen/Qwen2.5-Coder-7B-Instruct": 56 * 1024,      # 56 KiB/tok
    "Qwen/Qwen2.5-14B-Instruct": 192 * 1024,          # 48L x 8 KVH x 128 x 4B = 192 KiB/tok
    "Qwen/Qwen2.5-14B-Instruct-AWQ": 192 * 1024,      # 192 KiB/tok
    "Qwen/Qwen2.5-Coder-14B-Instruct": 192 * 1024,    # 192 KiB/tok
    "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ": 192 * 1024,# 192 KiB/tok
    "Qwen/Qwen3-30B-A3B-GPTQ-Int4": 96 * 1024,        # 96 KiB/tok
}


def ensure_private_dir(path: str | Path, mode: int = 0o700) -> Path:
    """Create directory with restricted permissions (0700 by default)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, mode)
    return p


def atomic_write_json(path: str | Path, payload: Any, mode: int = 0o600) -> None:
    """Atomically write JSON with O_NOFOLLOW and restricted mode (0600)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    fd = os.open(str(tmp), flags, mode)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, mode)
    os.replace(tmp, target)


def check_no_symlink(path: str | Path) -> None:
    p = Path(path)
    if p.exists() and p.is_symlink():
        raise ValueError(f"Refusing symlink path for security: {p}")


@dataclass
class PathsConfig:
    work_dir: str = "/mnt/nvme/coloc"
    snapshots_dir: str = "/mnt/nvme/coloc/snapshots"
    sockets_dir: str = "/mnt/nvme/coloc/sockets"
    logs_dir: str = "/mnt/nvme/coloc/logs"
    golden_dir: str = "/mnt/nvme/coloc/golden"
    kv_dir: str = "/mnt/nvme/coloc/kvcache"
    diff_ring_path: str = "/dev/shm/coloc_diff_ring.slot"
    io_gate_path: str = "/dev/shm/coloc_io_gate.shm"
    phase_map_path: str = "/dev/shm/coloc_agent_phases.json"
    bin_dir: str = "./bin"
    firecracker_bin: str = "/usr/local/bin/firecracker"
    kernel_path: str = "/mnt/nvme/coloc/assets/vmlinux"
    rootfs_path: str = "/mnt/nvme/coloc/assets/rootfs.ext4"

    def validate(self) -> None:
        for attr in (
            "work_dir",
            "snapshots_dir",
            "sockets_dir",
            "logs_dir",
            "golden_dir",
            "kv_dir",
            "diff_ring_path",
            "io_gate_path",
            "phase_map_path",
        ):
            val = getattr(self, attr)
            if not val or ".." in Path(val).parts:
                raise ValueError(f"Invalid path for {attr}: {val!r}")
            check_no_symlink(val)

    def ensure_dirs(self) -> None:
        self.validate()
        for d in (
            self.work_dir,
            self.snapshots_dir,
            self.sockets_dir,
            self.logs_dir,
            self.golden_dir,
            self.kv_dir,
        ):
            ensure_private_dir(d, 0o700)


REAPER_ORDERS = ("score", "oldest_idle")


@dataclass
class CoordinatorConfig:
    backend: str = "uffd"  # "uffd" | "file"
    cgroup_name: str = "bench_fc2"
    memory_max_mb: int = 5120  # 5.0 GiB strict cap
    swap_max_mb: int = 0       # 0 = zero-swap enforced
    high_wm_frac: float = 0.72
    admit_cap_frac: float = 0.88
    inflight_reserve_mb: float = 80.0
    cooldown_s: float = 0.5
    thrash_window_s: float = 10.0
    guest_mem_mb: int = 672    # 512 MiB workload + 160 MiB kernel headroom
    vcpu_count: int = 1
    vsock_port: int = 5252
    # File backend tuning
    drop_shadow_cache: bool = True
    share_golden_file: bool = False  # True for no-freeze swap baseline (MAP_PRIVATE on single inode)
    # UFFD backend tuning (base defaults: cluster_kb=4, prefetch_hot=False)
    uffd_cluster_kb: int = 4
    uffd_prefetch_hot: bool = False
    uffd_zero_fastpath: bool = False
    # Smart-mode optimizations (opt-in so baseline and smart modes can be A/B tested)
    smart_mode: bool = False
    adaptive_watermark: bool = False
    psi_backoff_threshold_avg10: float = 2.0
    smart_max_wm_frac: float = 0.84
    merge_in_cgroup: bool = False
    merge_direct_io: bool = False
    enable_io_gate: bool = True
    # Admission reserve. The coordinator reads these three when its caller gives no keyword.
    #   admission_reserve: an admitted VM counts at the size it is expected to reach.
    #   admission_burst_mb: the margin for a tool burst of a busy VM.
    #   fresh_vm_mb: the size that a fresh VM reaches in its first turn, as the harness
    #     declares it. 0 means not given: the coordinator then learns it from the first VM.
    admission_reserve: bool = True
    admission_burst_mb: float = 16.0
    fresh_vm_mb: float = 0.0
    # The most time, in whole ms, that one run of the merge helper waits at the I/O
    # gate over all of its chunks (merge_diff --gate-budget-ms). Each try of a merge
    # has its own. 0 = no budget, the default: the merge waits as it always did.
    # 250 is the one value of the experiments.
    merge_gate_budget_ms: int = 0
    # A synced mark (live.mark) in an agent's folder for each live period, so that a
    # coordinator that starts over existing folders can tell the agent that it lost
    # one. False, the default: no mark, no call, no report.
    lost_period_marks: bool = False
    # Which VM the reaper parks first.
    #   "score", the default: the phase-aware score, with smart_mode's back-off after
    #     repeated freezes and its skip of a short thinking pause.
    #   "oldest_idle": the oldest idle VM first, the VM with the longest time since its
    #     last use. It has the cooldown, the emergency path and the same freeze, and none
    #     of the score's own rules: no phase factor, no trim factor, no back-off after
    #     repeated freezes, no break-even skip. So the gap between the two orders measures
    #     the whole picking rule, not the sort alone. The watermarks and admission are
    #     the same for both.
    reaper_order: str = "score"
    paths: PathsConfig = field(default_factory=PathsConfig)

    def apply_smart_defaults(self) -> None:
        """Enable adaptive optimizations when smart_mode=True."""
        if not self.smart_mode:
            return
        self.adaptive_watermark = True
        self.merge_in_cgroup = True
        # Buffered pwrite + fdatasync + POSIX_FADV_DONTNEED coalesces scattered 4 KiB
        # random diffs much faster than per-page O_DIRECT while dropping page cache.
        self.merge_direct_io = False
        if self.backend == "uffd":
            if self.uffd_cluster_kb == 4:
                self.uffd_cluster_kb = 32
            self.uffd_prefetch_hot = True
            self.uffd_zero_fastpath = True

    def validate(self) -> None:
        if self.backend not in ("uffd", "file"):
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        if self.memory_max_mb < 256:
            raise ValueError(f"memory_max_mb too small: {self.memory_max_mb}")
        if self.swap_max_mb < 0:
            raise ValueError(f"swap_max_mb cannot be negative: {self.swap_max_mb}")
        if not (0.30 <= self.high_wm_frac < self.admit_cap_frac <= 0.98):
            raise ValueError(
                f"Invalid watermarks: high_wm_frac={self.high_wm_frac}, "
                f"admit_cap_frac={self.admit_cap_frac}"
            )
        if self.uffd_cluster_kb not in (4, 8, 16, 32, 64, 128, 256):
            raise ValueError(f"uffd_cluster_kb must be power of 2 in 4..256: {self.uffd_cluster_kb}")
        if not isinstance(self.lost_period_marks, bool):
            raise ValueError(f"lost_period_marks must be true or false: {self.lost_period_marks!r}")
        if self.reaper_order not in REAPER_ORDERS:
            raise ValueError(f"reaper_order must be one of {REAPER_ORDERS}: {self.reaper_order!r}")
        budget = self.merge_gate_budget_ms
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 <= budget <= 2147483647:
            raise ValueError(
                f"merge_gate_budget_ms must be a whole number of ms from 0 (off) to 2147483647: {budget!r}"
            )
        self.paths.validate()


@dataclass
class VLLMConfig:
    model: str = "Qwen/Qwen2.5-Coder-14B-Instruct"
    max_prompt_tokens: int = 24576
    cpu_bytes_to_use: int = int(6.0 * 1024**3)
    kv_bytes_per_token: int | None = None
    nvme_dir: str = "/mnt/nvme/coloc/kvcache"
    block_size: int = 256
    policy_mode: str = "auto_belady"  # "high_queue" | "low_queue" | "eta_s" | "auto_belady"
    scheduling_policy: str = "priority"  # "fcfs" | "priority"
    safety_margin: float = 1.25

    def single_prompt_kv_bytes(self) -> int:
        bpt = self.kv_bytes_per_token or MODEL_KV_BYTES_PER_TOKEN.get(self.model)
        if bpt is None:
            raise ValueError(
                f"Unknown kv_bytes_per_token for model {self.model!r}; specify explicitly."
            )
        return self.max_prompt_tokens * bpt

    def validate(self) -> None:
        if self.policy_mode not in ("high_queue", "low_queue", "eta_s", "auto_belady"):
            raise ValueError(f"Invalid policy_mode: {self.policy_mode!r}")
        if self.scheduling_policy not in ("fcfs", "priority"):
            raise ValueError(f"Invalid scheduling_policy: {self.scheduling_policy!r}")
        single_kv = self.single_prompt_kv_bytes()
        min_cpu = int(single_kv * self.safety_margin)
        if self.cpu_bytes_to_use < min_cpu:
            # The two ratios are measured, not derived from a constant: cold_ms / reload_ms
            # of the 2.0G_cliff rows at 16384 and 24576 tokens in results/vllm_stage0b_14b.csv
            # (Qwen2.5-Coder-14B-Instruct-AWQ, one probe each). At 192 KiB per token those
            # prompts hold 3.0 and 4.5 GiB of KV, so the 2.0 GiB buffer was 0.67x and 0.44x of
            # one prompt. The 8192-token row (1.5 GiB of KV, buffer 1.33x) reloads faster than
            # cold prefill. No buffer between 0.67x and 1.33x was tested, so safety_margin is
            # a heuristic.
            raise ValueError(
                f"vLLM CPU staging-buffer cliff detected! "
                f"Single {self.max_prompt_tokens}-tok prompt KV for {self.model} is "
                f"{single_kv / (1024**3):.2f} GiB, requiring cpu_bytes_to_use >= "
                f"{min_cpu / (1024**3):.2f} GiB (got {self.cpu_bytes_to_use / (1024**3):.2f} GiB). "
                f"Below this guard, NVMe reload was slower than cold prefill in the one recorded probe "
                f"(0.79x-0.87x of cold-prefill speed for 16384- and 24576-token prompts, with the buffer "
                f"at 0.67x and 0.44x of one prompt's KV; vLLM 0.35.0, Qwen2.5-Coder-14B-AWQ, one L4). "
                f"The {self.safety_margin:.2f}x margin is a heuristic between the tested ratios "
                f"(0.67x and 1.33x), not a measured threshold."
            )

    def to_kv_transfer_config(self, phase_map_path: str | None = None) -> dict[str, Any]:
        """Build vLLM 0.35.0 --kv-transfer-config JSON payload.

        Note: vLLM's TieringOffloadingSpec constructs VLLMPhaseAwareCachePolicy(cache_capacity)
        without forwarding custom extra-config keys; configure phase map & mode via env vars
        (COPACK_PHASE_SHM_PATH / COPACK_PHASE_MAP_PATH and COPACK_POLICY_MODE).
        """
        del phase_map_path
        self.validate()
        return {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": self.cpu_bytes_to_use,
                "block_size": self.block_size,
                "eviction_policy": "VLLMPhaseAwareCachePolicy",
                "cache_policy_module_path": "copack_agents.vllm_phase_policy",
                "secondary_tiers": [
                    {
                        "type": "fs",
                        "root_dir": self.nvme_dir,
                        "n_read_threads": 16,
                        "n_write_threads": 16,
                    }
                ],
            },
        }


def save_config(cfg: CoordinatorConfig, path: str | Path) -> None:
    cfg.validate()
    atomic_write_json(path, asdict(cfg), mode=0o600)


def load_config(path: str | Path) -> CoordinatorConfig:
    check_no_symlink(path)
    st = os.stat(path)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Symlink rejected: {path}")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    paths = PathsConfig(**raw.pop("paths", {}))
    cfg = CoordinatorConfig(paths=paths, **raw)
    cfg.apply_smart_defaults()
    cfg.validate()
    return cfg
