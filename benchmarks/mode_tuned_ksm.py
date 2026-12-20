"""Tuned swap, E-MEM-2: KSM on.

Three parts: the KSM thread runs, the kernel sets its scan rate (advisor
scan-time), and the harness process asks for merging of all its memory, which
the VMs that it starts inherit. Without the third part KSM scans nothing of a
Firecracker process, which does not ask for merging by itself.
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedKsm(ht.TunedMode):
    name = "tuned_ksm"
    setting = "ksm"
