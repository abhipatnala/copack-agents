"""Tuned swap, E-MEM-2: memory.high at 95% of the cell's memory cap.

A real run needs --memory-high-pct 95 too: the harness's stall rule knows of
memory.high only through that switch, and the cell refuses to start without it.
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedMemHigh(ht.TunedMode):
    name = "tuned_memhigh"
    setting = "memhigh"
