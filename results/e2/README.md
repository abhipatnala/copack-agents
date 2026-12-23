# Result files of experiment E2

Experiment E2 asks one question: does the floor model predict where the swap
baseline stops in settings that it was not fitted on? The prediction was
written and frozen first. Then six launches ran on `c5d.metal` on 22 December
2026 (UTC), as run `k3e2-1221`: one smoke launch (`smoke`), three launches of
the floor cells (`f1`, `f2`, `f3`) and two launches of the control cells
(`k1`, `k2`). Each launch ran each of its cells once, so a value comes from
one run and has no interval.

| File | What it is | One row is |
|---|---|---|
| `prediction-a.json` | File A: the blind prediction for each cell, from the pilot's result files alone, with the bands, the miss rule and the plan of launches. Predictions, not measurements | One cell (in `cells`) |
| `prediction-b-<launch>.json` | File B of one launch: the prediction from that launch's own setup checks. The machine wrote it before its first cell. Six files | One cell (in `cells`) |
| `checks/<launch>/<setting>.csv` | One setup check of one launch: 64 VMs at one setting, with no swap. File B is made from the 8 checks of its launch. 48 files | One row that the density harness wrote, at a count of started VMs and at the end |
| `cells.csv` | The table of runs of the floor cells, 34 rows: 10 of each F launch, C0 of each K launch, and H1 and H6 of the smoke launch | One run: its values in the last one-second sample before the first OOM kill, the harness's last status, and the hashes of the files that the run was tied to |
| `control_cells.csv` | The runs of the control cells K0 to K4, 11 rows: 5 of `k1`, 5 of `k2`, and K0 of the smoke launch. The same columns as `cells.csv` | One run. No run of a control cell ended at an OOM kill, so its values are those of the last sample with the most processes |
| `ledger-<launch>.tsv` | What each launch did with each step of its plan. No header line. Six files | One step: `check` or `cell`, its name, its state (`ran`, `not_run`), the reason or `-`, and the harness's exit code and the step's seconds (`-` for a step that did not run) |
| `score.csv` | The score of the runs against files A and B, 79 rows | One launch, cell and file: the prediction and its band, the measured stop, a verdict for each of the four parts, and the verdict of the line |

## The order of the prediction and the runs

File A's SHA-256 is
`50a6f75b8f9164743eb9eaf67da4852f7e818e8f1d54540d60ab38a7da29ec34`. It reached
`main` before the run: the merge commit `7fd6dd4` has GitHub's time 09:56 UTC
on 22 December 2026, and the first launch started at 17:41 UTC on that day.
Every row of `cells.csv` and `control_cells.csv` carries file A's hash and the
hash of its own launch's file B (`file_a_sha256`, `file_b_sha256`). Every file B
carries file A's hash.

## How the score is made

    python3 -m analysis.floor_score --file-a results/e2/prediction-a.json \
        --file-a-sha256 50a6f75b8f9164743eb9eaf67da4852f7e818e8f1d54540d60ab38a7da29ec34 \
        --file-b f1=results/e2/prediction-b-f1.json \
        --file-b f2=results/e2/prediction-b-f2.json \
        --file-b f3=results/e2/prediction-b-f3.json \
        --cells results/e2/cells.csv --out results/e2/score.csv

The command gives the same bytes each time. The bands are read from files A
and B. The score never computes a band again: the file is the rule. A line is
a hit only when all four parts hit.

File B of a launch can be made again from this folder, byte for byte:

    python3 -m analysis.floor_predict b --file-a results/e2/prediction-a.json --launch f1 \
        --check <setting>=results/e2/checks/f1/<setting>.csv   (once for each of the 8 settings) \
        --out <file>

## Who wrote the tables

The launch kit's export script wrote `cells.csv` and `control_cells.csv` on
each machine, from the one-second samples of the run's cgroup and the harness's
last row. That script and the samples are not in the repository. Here the six
launches' tables are joined under one header, byte for byte: `cells.csv` in the
order `f1`, `f2`, `f3`, `k1`, `k2`, `smoke`, and `control_cells.csv` in the
order `k1`, `k2`, `smoke`. The control rows have their own file because the
score stops on a row of a cell that file A's list of cells does not have. The
density harness wrote each check file. Do not edit a table by hand.

## What the columns mean

In `cells.csv` and `control_cells.csv`:

- `live_vms_at_stop` is the stop: the count of processes in the run's cgroup
  in the last one-second sample before the first sample that shows an OOM
  kill. It is not `n_ok`. `n_ok` is the harness's count of VMs that it started,
  killed ones included.
- `kernel_per_vm_mb` is the cgroup's kernel memory in that sample over the
  processes of that sample.
- `swap_used_mb` is the swap in use in that sample. `swap_peak_mb` is the
  largest swap peak of the run. `swap_full_at_stop` is 1 when the swap in use
  or the peak is at 99.5% of the swap limit or more.
- In a husk row (K0, K1, K2) the processes are twice the VMs, because each
  parked VM has its pager process beside it. So `live_vms_at_stop` is twice
  `n_ok` there, and `kernel_per_vm_mb` is the kernel memory for each process,
  not for each VM.

In `score.csv`:

- `counted` is the cell's class in file A (`yes`, `stop`, `coarse`, `no`).
  File A's key `counted` says what each class means.
- `file` is `A` or `B`: the file that the line's prediction is from.
  `prediction_sha256` is that file's SHA-256.
- `predicted_vms`, `predicted_kind`, `band_low_vms`, `band_high_vms`,
  `predicted_k_mb` and `predicted_swap_gib` are read from that file.
- `stop_vms` is `live_vms_at_stop`. `k_mb` is `kernel_per_vm_mb`. `swap_gib`
  and `swap_peak_gib` are `swap_used_mb` and `swap_peak_mb` in GiB.
  `stop_kind` says whether swap was full at the stop.
- `count`, `kind`, `k` and `swap` are the four parts, each `hit` or `miss`.
- `verdict` is `hit`, `miss`, `no_stop`, `not_run`, `gated` or `not_scored`.
  `why` gives the reason for a miss, a gate or a line that is not scored.

Units are in the column names: `_mb` is MiB, `_gb` and `_gib` are GiB, `_kb`
is KiB, `_vms` is a count of VMs, `_ms` is milliseconds, `_s` and `seconds`
are seconds, and `_utc` is a time in UTC. Three columns of a check file do not
follow the last part of their name alone: `freeze_mb_s` is MiB for each second,
`ssd_mb_per_freeze` is MiB for each freeze, and `thp_kb` is the growth of
transparent huge pages in KiB. An empty cell means that the line has no such
value.

## What is not scored, and why

- **The smoke launch.** File A's rule says that the smoke launch's rows are
  never scored. Its 11 lines are `not_scored`.
- **H4b_s128.** H4b and H4b_s128 are one cell with two swap sizes. A launch
  runs H4b when its swap file has 192 GiB, and H4b_s128 when it has 144 GiB.
  Every machine had 192 GiB, so H4b ran. The line of H4b_s128 is `not_run`
  against file A. Against file B it is `gated`: by each launch's own setup
  check, 128 GiB of swap is under 1.15 times what the floor needs.
- **K0 to K4.** Nothing scores the control cells. File A gives one number for
  them, in its key `control.husk`: `k_mb` is 0.9771 MiB, and `what` is
  "host-kernel memory for each parked VM of the husk control at 65,536 open
  files: k without the two page tables". The number is built as the k of a
  live VM less its two page tables, so the pager is not in it. It has no
  measured counterpart here, because the rows hold the husk and its pager
  together.
- **The K launches' C0.** Each K launch has one line, C0 against file A. No
  line reads the files B of `k1`, `k2` and `smoke`. They are here so that a
  reader can check the hash in each row.

No row holds an instance id, an account, a bucket, a host name, an address, a
user name or a path. In a check file, `run_id` is the harness's own random
name for the run, and `golden_sha` is a checksum of the guest snapshot.
