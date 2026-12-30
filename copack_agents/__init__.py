"""CoPack-Agents: elastic unified-memory KV-sandbox coordinator and QoS proxy.

Subpackage layout:
  - ``copack_agents.common``       Shared zero-dependency POSIX & loopback HTTP helpers
  - ``copack_agents.ipc``          Lock-free shared-memory protocols (BudgetSHM, PhaseMapSHM)
  - ``copack_agents.memory``       Elastic mmap/munmap KV slabs, cgroup v2, NVMe GC, rebalancer
  - ``copack_agents.scheduling``   VFT priority proxy, smooth-WFQ pacing, I/O gate, vLLM policy
  - ``copack_agents.runtime``      Backend/OS adapters, standalone ``copackd``, coordinator, demo
  - ``copack_agents.telemetry``    Access logs, leak checks, and benchmark provenance
  - ``copack_agents.integrations`` External agent-framework integrations (OpenClaw)

All legacy flat module paths (e.g., ``copack_agents.budget_shm``,
``copack_agents.vllm_phase_policy``, ``copack_agents.copackd``) remain 100%
import-compatible via an alias meta-path finder that binds directly to the
canonical module object (zero duplicate module instances).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType
from typing import Any, Sequence

__version__ = "0.0.2"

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


class _LegacyAliasLoader(importlib.abc.Loader):
    """Loads the canonical subpackage module and aliases it under its legacy flat name."""

    def __init__(self, alias_name: str, target_name: str) -> None:
        self.alias_name = alias_name
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        del spec
        mod = importlib.import_module(self.target_name)
        sys.modules[self.alias_name] = mod
        pkg = sys.modules.get("copack_agents")
        if pkg is not None:
            setattr(pkg, self.alias_name.rsplit(".", 1)[-1], mod)
        return mod

    def exec_module(self, module: ModuleType) -> None:
        del module

    def get_code(self, fullname: str) -> Any:
        del fullname
        target_spec = importlib.util.find_spec(self.target_name)
        if target_spec is not None and target_spec.loader is not None and hasattr(target_spec.loader, "get_code"):
            return target_spec.loader.get_code(self.target_name)
        return None


class _LegacyAliasFinder(importlib.abc.MetaPathFinder):
    """Redirects legacy `copack_agents.<module>` imports to their canonical subpackages."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        del path, target
        target_name = _LEGACY_MODULE_MAP.get(fullname)
        if target_name is None:
            return None
        target_spec = importlib.util.find_spec(target_name)
        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_LegacyAliasLoader(fullname, target_name),
            origin=(target_spec.origin if target_spec is not None else None),
        )


if not any(isinstance(f, _LegacyAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LegacyAliasFinder())


def __getattr__(name: str) -> Any:
    alias = f"copack_agents.{name}"
    if alias in _LEGACY_MODULE_MAP:
        return importlib.import_module(alias)
    raise AttributeError(f"module 'copack_agents' has no attribute {name!r}")


__all__ = ["__version__"]
