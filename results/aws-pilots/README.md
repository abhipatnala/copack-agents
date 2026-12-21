# Result files of the AWS pilots

These tables hold the measured values of the pilots that the paper prints
numbers or statements from. Each pilot ran once on 18 and 19 December 2026 (UTC). A
pilot value comes from one to three runs and has no interval.

| File | Pilot | One row is |
|---|---|---|
| `kvm_cells.csv` | The swap baseline, the limits on open files and CoPack's runs of 1,024 and 2,048 VMs, on `c5d.metal` | One run (a cell of the pilot's queue): its values in the last one-second sample before the first OOM kill, the slopes over its ramp, and the harness's last row |
| `kvm_rows.csv` | The same runs | One row that the density harness wrote, at a count of started VMs and at the end |
| `kvm_copack_fit.csv` | CoPack's four runs | One run: the fit of the group's kernel memory on its live and its frozen VMs together, from the harness's rows. It gives the kernel memory for each frozen VM with the live count held fixed. (`copack_slope_over_frozen_alone_mb` in `kvm_cells.csv` is the slope over the frozen count alone. It moves with the choice of rows, and the paper prints nothing from it.) |
| `kvm_hosts.csv` | The same runs | One setting of one of the three machines: kernel, swap device, swappiness, huge pages, zswap, multi-generation LRU |
| `kvm_model.csv` | The same runs | One value of the cost model. These are predictions and not measurements. `results/e2/prediction-a.json` replaces rows 13 and 14 (`kernel_mb_per_vm_if_limit_2048`, `floor_live_vms_predicted_limit_2048`; the header is row 1) with one value for a limit of 2,048 open files |
| `kvm_prediction.csv` | The same runs | One line of the record of the prediction that was written before the runs at 65,536 open files: when it was written, its inputs, its model, each predicted value, what was known before, the kind of each value, and its correction note. One part holds an earlier estimate of the floor, from the earlier runs, that the record names. No command makes this file, and its values do not change |
| `one_host_vms.csv` | 256 microVMs beside vLLM on one `g4dn.metal` host | One row of the density harness, in four runs: 64 and 256 VMs, alone and beside the server |
| `one_host_llm.csv` | The same pilot | One load phase of the server: before, beside the VM runs, and after |
| `one_host_host.csv` | The same pilot | One setting of the server, or one value of a host monitor in a window |
| `reload_sweep.csv` | The reload of offloaded KV against a prefill, on `g6.8xlarge` | One cell of tier size and prompt length, one run each |
| `hole_punch_snapshots.csv` | A hole punched into the CPU tier of a running vLLM server, with a control run, on two GPU types | One memory snapshot of the server's process and of the host |
| `hole_punch_runs.csv` | The same probe | One phase of one run: its requests, the tokens that the GPU cache and the tier answered, the prompts whose second pass gave the first pass's text, and the punch call's own numbers |
| `lambda_resumes.csv` | Suspend and resume of AWS Lambda MicroVMs | One cell of heap size and idle gap, 10 resumes each |

Units are in the column names: `_mb` is MiB, `_gb` and `_gib` are GiB,
`_ms` is milliseconds, `_s` is seconds. An empty cell means that the raw
file has no such value.

How the files are made, from the pilots' raw folders (they are not in the
repository):

    python3 -m analysis.pilot_export --bench <folder of the pilots> --out results/aws-pilots

How the paper's pilot numbers are built from them:

    python3 -m analysis.pilots --results results --out <folder>

The second command writes `numbers_pilots.tex` (the macros) and
`numbers_pilots.csv` (for each macro: the file, the rows, the column and
the formula). Do not edit a table by hand. If a raw file holds a wrong
value, correct the raw file or the export and run the export again.

No row holds an instance id, an account, a bucket, a host name, an
address, a user name or a path. The export checks every value and stops
if one could be such a thing.
