"""Tuned swap, E-MEM-2 "all settings on": zswap with the 1,024 MiB cap,
memory.high at 95%, swap readahead off, swappiness 100, KSM on, MGLRU off,
and swap on its own drive.

A real run needs --memory-high-pct 95 too (see mode_tuned_memhigh.py), and
the swap on another drive than the cell's data (see mode_tuned_swapdrive.py).
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedAll(ht.TunedMode):
    name = "tuned_all"
    setting = "all"
