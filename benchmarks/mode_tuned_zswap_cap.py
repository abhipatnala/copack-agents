"""Tuned swap, E-MEM-2: zswap on, with a pool cap of 1,024 MiB for the cell's cgroup."""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedZswapCap(ht.TunedMode):
    name = "tuned_zswap_cap"
    setting = "zswap_cap"
