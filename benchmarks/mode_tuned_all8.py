"""Tuned swap, E1 set-up 1 "all eight on": the eight settings that keep swap
on the cell's own drive at once. zswap with the 1,024 MiB cap, memory.high at
95%, swap readahead off, swappiness 100, KSM on and MGLRU off. It is the mode
tuned_all without the swap-drive check (see SETTINGS in host_tuning.py).

A real run needs --memory-high-pct 95 too (see mode_tuned_memhigh.py).
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedAll8(ht.TunedMode):
    name = "tuned_all8"
    setting = "all8"
