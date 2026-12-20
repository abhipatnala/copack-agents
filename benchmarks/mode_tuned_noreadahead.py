"""Tuned swap, E-MEM-2: swap readahead off (vm.page-cluster 0)."""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedNoReadahead(ht.TunedMode):
    name = "tuned_noreadahead"
    setting = "noreadahead"
