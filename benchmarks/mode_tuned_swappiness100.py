"""Tuned swap, E-MEM-2: vm.swappiness 100."""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedSwappiness100(ht.TunedMode):
    name = "tuned_swappiness100"
    setting = "swappiness100"
