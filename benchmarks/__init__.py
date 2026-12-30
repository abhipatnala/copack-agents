"""CoPack-Agents benchmark harnesses grouped by platform/runtime domain.

Subpackage layout:
  - ``benchmarks.spark``        NVIDIA DGX Spark unified-memory & density sweep harnesses
  - ``benchmarks.firecracker``  Firecracker KVM microVM density, freeze, and fault harnesses
  - ``benchmarks.vllm``         vLLM serving, KV simulator, and coding-agent fleet harnesses

All legacy flat module paths (e.g., ``benchmarks.spark_density_sweep``,
``benchmarks.vllm_bench``) remain 100% import- and ``python3 -m``-compatible
via ``copack_agents.common.compat.install_legacy_module_aliases``.
"""

from __future__ import annotations

from typing import Any

from copack_agents.common.compat import install_legacy_module_aliases, resolve_legacy_attr

_LEGACY_MODULE_MAP: dict[str, str] = {
    "benchmarks.elastic_ram_bench": "benchmarks.spark.elastic_ram_bench",
    "benchmarks.m3_local_bench": "benchmarks.spark.m3_local_bench",
    "benchmarks.spark_density_sweep": "benchmarks.spark.spark_density_sweep",
    "benchmarks.spark_phase_shift_bench": "benchmarks.spark.spark_phase_shift_bench",
    "benchmarks.spark_vlm_noncoding_bench": "benchmarks.spark.spark_vlm_noncoding_bench",
    "benchmarks.agent_swap": "benchmarks.firecracker.agent_swap",
    "benchmarks.density_stress": "benchmarks.firecracker.density_stress",
    "benchmarks.fault_plan": "benchmarks.firecracker.fault_plan",
    "benchmarks.fc_e2e_runner": "benchmarks.firecracker.fc_e2e_runner",
    "benchmarks.fc_host_guard": "benchmarks.firecracker.fc_host_guard",
    "benchmarks.fc_micro_bench": "benchmarks.firecracker.fc_micro_bench",
    "benchmarks.fc_sandbox_runtime": "benchmarks.firecracker.fc_sandbox_runtime",
    "benchmarks.freeze_cycles": "benchmarks.firecracker.freeze_cycles",
    "benchmarks.guest_pages": "benchmarks.firecracker.guest_pages",
    "benchmarks.host_tuning": "benchmarks.firecracker.host_tuning",
    "benchmarks.mem_harness": "benchmarks.firecracker.mem_harness",
    "benchmarks.mem_modes": "benchmarks.firecracker.mem_modes",
    "benchmarks.mode_copack_loss": "benchmarks.firecracker.mode_copack_loss",
    "benchmarks.kv_sim_server": "benchmarks.vllm.kv_sim_server",
    "benchmarks.messy_real_world_stress": "benchmarks.vllm.messy_real_world_stress",
    "benchmarks.real_agent_provenance": "benchmarks.vllm.real_agent_provenance",
    "benchmarks.real_agent_stress": "benchmarks.vllm.real_agent_stress",
    "benchmarks.real_coding_sandbox_daemon": "benchmarks.vllm.real_coding_sandbox_daemon",
    "benchmarks.vllm_bench": "benchmarks.vllm.vllm_bench",
    "benchmarks.workloads": "benchmarks.vllm.workloads",
}

install_legacy_module_aliases("benchmarks", _LEGACY_MODULE_MAP)


def __getattr__(name: str) -> Any:
    return resolve_legacy_attr("benchmarks", name, _LEGACY_MODULE_MAP)
