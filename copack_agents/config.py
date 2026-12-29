"""Configuration dataclasses, general KV geometry calculator, security validation, and cliff guards."""

from __future__ import annotations

import json
import os
import stat
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Measured FP16/BF16 KV bytes per token for common open LLM & VLM families
# (AWQ/GPTQ quantize weights to INT4 while KV cache remains FP16/BF16 unless kv_cache_dtype=fp8).
MODEL_KV_BYTES_PER_TOKEN: dict[str, int] = {
    # Qwen2.5 & Qwen2.5-Coder family
    "Qwen/Qwen2.5-3B-Instruct": 36 * 1024,             # 36L x 2 KVH x 128 x 4B
    "Qwen/Qwen2.5-Coder-3B-Instruct": 36 * 1024,
    "Qwen/Qwen2.5-7B-Instruct": 56 * 1024,             # 28L x 4 KVH x 128 x 4B
    "Qwen/Qwen2.5-7B-Instruct-AWQ": 56 * 1024,
    "Qwen/Qwen2.5-Coder-7B-Instruct": 56 * 1024,
    "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": 56 * 1024,
    "Qwen/Qwen2.5-14B-Instruct": 192 * 1024,           # 48L x 8 KVH x 128 x 4B
    "Qwen/Qwen2.5-14B-Instruct-AWQ": 192 * 1024,
    "Qwen/Qwen2.5-Coder-14B-Instruct": 192 * 1024,
    "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ": 192 * 1024,
    "Qwen/Qwen2.5-32B-Instruct": 256 * 1024,           # 64L x 8 KVH x 128 x 4B
    "Qwen/Qwen2.5-32B-Instruct-AWQ": 256 * 1024,
    "Qwen/Qwen2.5-Coder-32B-Instruct": 256 * 1024,
    "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ": 256 * 1024,
    "Qwen/Qwen2.5-72B-Instruct": 320 * 1024,           # 80L x 8 KVH x 128 x 4B
    "Qwen/Qwen2.5-72B-Instruct-AWQ": 320 * 1024,
    # Qwen2.5-VL multimodal family
    "Qwen/Qwen2.5-VL-7B-Instruct": 56 * 1024,
    "Qwen/Qwen2.5-VL-32B-Instruct": 256 * 1024,
    "Qwen/Qwen2.5-VL-72B-Instruct": 320 * 1024,
    # Qwen3 dense & MoE family
    "Qwen/Qwen3-8B": 144 * 1024,                       # 36L x 8 KVH x 128 x 4B
    "Qwen/Qwen3-14B": 160 * 1024,                      # 40L x 8 KVH x 128 x 4B
    "Qwen/Qwen3-30B-A3B": 96 * 1024,                   # 48L x 4 KVH x 128 x 4B
    "Qwen/Qwen3-30B-A3B-GPTQ-Int4": 96 * 1024,
    "Qwen/Qwen3-32B": 256 * 1024,                      # 64L x 8 KVH x 128 x 4B
    # Meta Llama-3.x family
    "meta-llama/Llama-3.1-8B-Instruct": 128 * 1024,    # 32L x 8 KVH x 128 x 4B
    "meta-llama/Llama-3.1-70B-Instruct": 320 * 1024,   # 80L x 8 KVH x 128 x 4B
    "meta-llama/Llama-3.3-70B-Instruct": 320 * 1024,
    # Yi / Mistral / Mixtral / Gemma / DeepSeek
    "01-ai/Yi-1.5-34B-Chat": 240 * 1024,               # 60L x 8 KVH x 128 x 4B
    "mistralai/Mistral-7B-Instruct-v0.3": 128 * 1024,
    "mistralai/Mistral-Small-24B-Instruct-2501": 160 * 1024,  # 40L x 8 KVH x 128 x 4B
    "mistralai/Mixtral-8x7B-Instruct-v0.1": 128 * 1024,
    "mistralai/Mixtral-8x22B-Instruct-v0.1": 224 * 1024,  # 56L x 8 KVH x 128 x 4B
    "google/gemma-2-9b-it": 168 * 1024,                # 42L x 4 KVH x 256 x 4B
    "google/gemma-2-27b-it": 368 * 1024,               # 46L x 16 KVH x 128 x 4B
    "google/gemma-3-12b-it": 192 * 1024,               # 48L x 4 KVH x 256 x 4B
    "google/gemma-3-27b-it": 248 * 1024,               # 62L x 4 KVH x 256 x 4B (upper bound)
    "deepseek-ai/DeepSeek-V3": 70_272,                 # 61L x (512 + 64) latent x 2B MLA
    "deepseek-ai/DeepSeek-R1": 70_272,
}


def compute_kv_bytes_per_token(
    num_hidden_layers: int,
    num_key_value_heads: int = 0,
    head_dim: int = 128,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int = 64,
    dtype_bytes: float = 2.0,
) -> int:
    """Compute KV cache bytes per token for any GQA/MHA/MQA or MLA transformer architecture.

    - Standard GQA/MHA/MQA: `2 * num_hidden_layers * num_key_value_heads * head_dim * dtype_bytes`.
    - MLA (DeepSeek-V2/V3): `num_hidden_layers * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes`.
    """
    if num_hidden_layers <= 0:
        raise ValueError(f"num_hidden_layers must be > 0, got {num_hidden_layers}")
    if kv_lora_rank and kv_lora_rank > 0:
        return int(round(num_hidden_layers * (int(kv_lora_rank) + int(qk_rope_head_dim)) * dtype_bytes))
    if num_key_value_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"num_key_value_heads ({num_key_value_heads}) and head_dim ({head_dim}) must be > 0"
        )
    return int(round(2 * num_hidden_layers * num_key_value_heads * head_dim * dtype_bytes))


def kv_bytes_per_token_from_hf_config(config_path: str | Path) -> int:
    """Parse a local HuggingFace `config.json` (including VLM `text_config`) into BF16 KV bytes/token."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cfg = raw.get("text_config", raw) if isinstance(raw, dict) else {}
    n_layers = int(cfg.get("num_hidden_layers", 0) or 0)
    kv_lora = cfg.get("kv_lora_rank")
    if kv_lora:
        qk_rope = int(cfg.get("qk_rope_head_dim", 64) or 64)
        return compute_kv_bytes_per_token(
            num_hidden_layers=n_layers,
            kv_lora_rank=int(kv_lora),
            qk_rope_head_dim=qk_rope,
            dtype_bytes=2.0,
        )
    n_heads = int(cfg.get("num_attention_heads", 0) or 0)
    n_kv = int(cfg.get("num_key_value_heads", n_heads) or 0)
    head_dim = int(cfg.get("head_dim", 0) or 0)
    if head_dim <= 0 and n_heads > 0:
        hidden = int(cfg.get("hidden_size", 0) or 0)
        head_dim = hidden // n_heads if hidden > 0 else 128
    return compute_kv_bytes_per_token(
        num_hidden_layers=n_layers,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        dtype_bytes=2.0,
    )


def ensure_private_dir(path: str | Path, mode: int = 0o700) -> Path:
    """Create directory with restricted permissions (0700 by default)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, mode)
    return p


def atomic_write_json(path: str | Path, payload: Any, mode: int = 0o600) -> None:
    """Atomically write JSON with O_NOFOLLOW, fchmod, thread-unique temp path, and full write loop."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    fd = os.open(str(tmp), flags, mode)
    try:
        try:
            os.fchmod(fd, mode)
        except OSError:
            pass
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write to {tmp}")
            written += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    else:
        os.close(fd)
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
    budget_shm_path: str = "/dev/shm/copack_budget.shm"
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
            "budget_shm_path",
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
    memory_max_mb: int = 5120
    swap_max_mb: int = 0
    high_wm_frac: float = 0.72
    admit_cap_frac: float = 0.88
    inflight_reserve_mb: float = 80.0
    cooldown_s: float = 0.5
    thrash_window_s: float = 10.0
    guest_mem_mb: int = 672
    vcpu_count: int = 1
    vsock_port: int = 5252
    drop_shadow_cache: bool = True
    share_golden_file: bool = False
    uffd_cluster_kb: int = 4
    uffd_prefetch_hot: bool = False
    uffd_zero_fastpath: bool = False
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
        if not self.smart_mode:
            return
        self.adaptive_watermark = True
        self.merge_in_cgroup = True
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
    hf_config_path: str | None = None
    num_hidden_layers: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int = 128
    kv_lora_rank: int | None = None
    sliding_window: int | None = None
    tensor_parallel_size: int = 1
    nvme_dir: str = "/mnt/nvme/coloc/kvcache"
    block_size: int = 256
    policy_mode: str = "auto_belady"
    scheduling_policy: str = "priority"
    kv_cache_dtype: str = "auto"
    safety_margin: float = 1.25
    # Optional Tier-2 Elastic RAM Slab Pool (zero vLLM fork)
    elastic_max_bytes: int = 0
    elastic_initial_bytes: int | None = None
    elastic_slab_bytes: int = 128 * 1024 * 1024
    auto_align_slab: bool = False
    budget_shm_path: str = "/dev/shm/copack_budget.shm"
    phase_shm_path: str = "/dev/shm/coloc_phase_table.shm"
    include_nvme_tier: bool = True
    proactive_reap_closed: bool = True
    exclusive_spill_dir: str | None = None
    exclusive_spill_max_bytes: int | None = None

    def resolved_kv_bytes_per_token(self) -> int:
        if self.kv_bytes_per_token is not None and self.kv_bytes_per_token > 0:
            return int(self.kv_bytes_per_token)
        if self.hf_config_path:
            return kv_bytes_per_token_from_hf_config(self.hf_config_path)
        if self.num_hidden_layers is not None:
            return compute_kv_bytes_per_token(
                num_hidden_layers=self.num_hidden_layers,
                num_key_value_heads=self.num_key_value_heads or 0,
                head_dim=self.head_dim,
                kv_lora_rank=self.kv_lora_rank,
                dtype_bytes=2.0,
            )
        bpt = MODEL_KV_BYTES_PER_TOKEN.get(self.model)
        if bpt is None:
            raise ValueError(
                f"Unknown kv_bytes_per_token for model {self.model!r}; specify --kv-bytes-per-token, "
                "--hf-config, or model architecture dimensions explicitly."
            )
        return bpt

    def single_block_kv_bytes(self) -> int:
        bpt = self.resolved_kv_bytes_per_token()
        scale = 0.5 if self.kv_cache_dtype.lower().startswith("fp8") else 1.0
        return int(self.block_size * bpt * scale)

    def single_prompt_kv_bytes(self) -> int:
        bpt = self.resolved_kv_bytes_per_token()
        scale = 0.5 if self.kv_cache_dtype.lower().startswith("fp8") else 1.0
        eff_toks = self.max_prompt_tokens
        if self.sliding_window and self.sliding_window > 0:
            eff_toks = min(eff_toks, self.sliding_window)
        return int(eff_toks * bpt * scale)

    def recommended_elastic_slab_bytes(self) -> int:
        slot = self.single_block_kv_bytes()
        if slot <= 0:
            return self.elastic_slab_bytes
        n_slots = max(2, round(self.elastic_slab_bytes / slot))
        raw = n_slots * slot
        page = 4096
        return ((raw + page - 1) // page) * page

    def validate(self) -> None:
        if self.tensor_parallel_size != 1:
            raise ValueError(
                f"Unsupported tensor_parallel_size={self.tensor_parallel_size}. "
                "CoPack-Agents targets single-node unified-memory machines (TP=1: DGX Spark, "
                "AMD Strix Halo, Apple Silicon Macs)."
            )
        if self.policy_mode not in ("high_queue", "low_queue", "eta_s", "auto_belady", "auto_belady_v2"):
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
        del phase_map_path
        self.validate()
        secondary_tiers: list[dict[str, Any]] = []
        if self.elastic_max_bytes > 0:
            slab_bytes = (
                self.recommended_elastic_slab_bytes()
                if self.auto_align_slab
                else self.elastic_slab_bytes
            )
            init_b = (
                self.elastic_initial_bytes
                if self.elastic_initial_bytes is not None
                else min(self.elastic_max_bytes, slab_bytes * 4)
            )
            tier2_cfg: dict[str, Any] = {
                "type": "ElasticRAMSlabTierManager",
                "module_path": "copack_agents.elastic_kv_tier",
                "slab_size_bytes": slab_bytes,
                "initial_budget_bytes": init_b,
                "max_budget_bytes": self.elastic_max_bytes,
                "budget_shm_path": self.budget_shm_path,
                "phase_shm_path": self.phase_shm_path,
                "policy_mode": self.policy_mode,
                "proactive_reap_closed": self.proactive_reap_closed,
            }
            if self.exclusive_spill_dir:
                tier2_cfg["spill_dir"] = self.exclusive_spill_dir
                if self.exclusive_spill_max_bytes:
                    tier2_cfg["max_spill_bytes"] = self.exclusive_spill_max_bytes
            secondary_tiers.append(tier2_cfg)
        if self.include_nvme_tier:
            secondary_tiers.append(
                {
                    "type": "fs",
                    "root_dir": self.nvme_dir,
                    "n_read_threads": 16,
                    "n_write_threads": 16,
                }
            )
        return {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": self.cpu_bytes_to_use,
                "block_size": self.block_size,
                "eviction_policy": "VLLMPhaseAwareCachePolicy",
                "cache_policy_module_path": "copack_agents.vllm_phase_policy",
                "secondary_tiers": secondary_tiers,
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
