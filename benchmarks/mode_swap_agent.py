"""Mode swap_agent: agent-aware swap with the reclaim under memory pressure.

A turn end only marks the VM as idle. When the memory in use passes 90% of
the run's limit, 80% of the memory of idle VMs is reclaimed, the largest
first. A VM's swapped pages are read back before its re-wake.
See benchmarks/agent_swap_mode.py.
"""

from benchmarks import mem_harness as mh
from benchmarks.agent_swap_mode import SwapAgentMode


@mh.register_mode
class SwapAgent(SwapAgentMode):
    name = "swap_agent"
    base = "S1_swap_96g_golden"  # a live baseline on the golden snapshot; --swap-gb replaces the size
    rule = "pressure"
