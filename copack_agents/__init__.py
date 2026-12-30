"""CoPack-Agents: elastic unified-memory KV-sandbox coordinator and QoS proxy.

Subpackage layout:
  - ``copack_agents.common``       Shared zero-dependency POSIX, HTTP, and alias helpers
  - ``copack_agents.ipc``          Lock-free shared-memory protocols (BudgetSHM, PhaseMapSHM)
  - ``copack_agents.memory``       Elastic mmap/munmap KV slabs, cgroup v2, NVMe GC, rebalancer
  - ``copack_agents.scheduling``   VFT priority proxy, smooth-WFQ pacing, I/O gate, vLLM policy
  - ``copack_agents.runtime``      Backend/OS adapters, standalone ``copackd``, coordinator, demo
  - ``copack_agents.telemetry``    Access logs, leak checks, and benchmark provenance
  - ``copack_agents.integrations`` External agent-framework integrations (OpenClaw)

All legacy flat module paths (e.g., ``copack_agents.budget_shm``,
``copack_agents.vllm_phase_policy``, ``copack_agents.copackd``) remain 100%
import-compatible via ``install_legacy_module_aliases``.
"""

from __future__ import annotations

from typing import Any

from copack_agents.common.compat import install_legacy_module_aliases, resolve_legacy_attr

__version__ = "1.0.0"

_LEGACY_MODULE_MAP: dict[str, str] = {
    "copack_agents.budget_shm": "copack_agents.ipc.budget_shm",
    "copack_agents.phase_shm": "copack_agents.ipc.phase_shm",
    "copack_agents.cgroup": "copack_agents.memory.cgroup",
    "copack_agents.elastic_slab_pool": "copack_agents.memory.elastic_slab_pool",
    "copack_agents.elastic_kv_tier": "copack_agents.memory.elastic_kv_tier",
    "copack_agents.nvme_kv_gc": "copack_agents.memory.nvme_kv_gc",
    "copack_agents.rebalancer": "copack_agents.memory.rebalancer",
    "copack_agents.active_set": "copack_agents.scheduling.active_set",
    "copack_agents.io_gate": "copack_agents.scheduling.io_gate",
    "copack_agents.priority_proxy": "copack_agents.scheduling.priority_proxy",
    "copack_agents.vllm_phase_policy": "copack_agents.scheduling.vllm_phase_policy",
    "copack_agents.adapters": "copack_agents.runtime.adapters",
    "copack_agents.copackd": "copack_agents.runtime.copackd",
    "copack_agents.demo": "copack_agents.runtime.demo",
    "copack_agents.fc_coordinator": "copack_agents.runtime.fc_coordinator",
    "copack_agents.access_log": "copack_agents.telemetry.access_log",
    "copack_agents.leak_check": "copack_agents.telemetry.leak_check",
    "copack_agents.provenance": "copack_agents.telemetry.provenance",
    "copack_agents.openclaw": "copack_agents.integrations.openclaw",
}

install_legacy_module_aliases("copack_agents", _LEGACY_MODULE_MAP)


def __getattr__(name: str) -> Any:
    return resolve_legacy_attr("copack_agents", name, _LEGACY_MODULE_MAP)


__all__ = ["__version__"]
