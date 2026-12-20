"""Tuned swap, E-MEM-2: swap on its own drive.

The mode does not move the swap: the run script places it (mkswap, swapon).
The mode checks, before the first VM, that every active swap area is on
another drive than the cell's data, and puts both drive names in the row.
"""

from benchmarks import host_tuning as ht
from benchmarks import mem_harness as mh


@mh.register_mode
class TunedSwapDrive(ht.TunedMode):
    name = "tuned_swapdrive"
    setting = "swapdrive"
