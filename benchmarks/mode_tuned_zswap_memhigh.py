"""Tuned swap, E-MEM-2 "both": zswap with the 1,024 MiB cap, and memory.high at 95%.

A real run needs --memory-high-pct 95 too (see mode_tuned_memhigh.py).
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedZswapMemHigh(ht.TunedMode):
    name = "tuned_zswap_memhigh"
    setting = "zswap_memhigh"
