"""Mode swap_agent_turn_end: agent-aware swap with a reclaim at each turn end.

When a VM's turn ends, 80% of its memory is reclaimed at once. A VM's
swapped pages are read back before its re-wake.
See benchmarks/agent_swap_mode.py.
"""

from benchmarks import mem_harness as mh
from benchmarks.agent_swap_mode import SwapAgentMode


@mh.register_mode
class SwapAgentTurnEnd(SwapAgentMode):
    name = "swap_agent_turn_end"
    base = "S1_swap_96g_golden"  # a live baseline on the golden snapshot; --swap-gb replaces the size
    rule = "turn_end"
