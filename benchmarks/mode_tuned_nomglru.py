"""Tuned swap, E-MEM-2: MGLRU off (the classic two-list reclaim)."""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedNoMglru(ht.TunedMode):
    name = "tuned_nomglru"
    setting = "nomglru"
