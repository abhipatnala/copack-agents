"""Tuned swap, E-MEM-2b: the pressure loop.

The loop of the harness's own --proactive-reclaim psi (the same class, policy
and period), started before the first VM and stopped after the last one. Do
not give both: two loops would then run on one cgroup.
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedReclaimPsi(ht.TunedMode):
    name = "tuned_reclaim_psi"
    setting = "reclaim_psi"
