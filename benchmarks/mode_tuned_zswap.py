"""Tuned swap, E-MEM-2: zswap on, with no pool cap for the cell's cgroup."""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedZswap(ht.TunedMode):
    name = "tuned_zswap"
    setting = "zswap"
