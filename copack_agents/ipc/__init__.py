"""Lock-free cross-process shared-memory channels (`BudgetSHM` v2 and `PhaseMapSHM`)."""

from .budget_shm import BUDGET_SHM_MAGIC, BUDGET_SHM_VERSION, BudgetAck, BudgetRequest, BudgetSHM
from .phase_shm import (
    QOS_BATCH,
    QOS_HIGH,
    QOS_NORMAL,
    PhaseMapSHM,
    ShmPhaseSnapshot,
    normalize_agent_id,
)

__all__ = [
    "BUDGET_SHM_MAGIC",
    "BUDGET_SHM_VERSION",
    "BudgetAck",
    "BudgetRequest",
    "BudgetSHM",
    "PhaseMapSHM",
    "QOS_BATCH",
    "QOS_HIGH",
    "QOS_NORMAL",
    "ShmPhaseSnapshot",
    "normalize_agent_id",
]
