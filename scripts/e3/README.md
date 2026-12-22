# SSD contention cells for the freeze's window

A freeze ends the VM's processes before its last pages are committed to the
SSD. These files put a load on the same drive while a density run freezes
VMs, so that the time from the end of the processes to the commit can be
read with and without that load. They need one host with KVM and one local
drive. They need no GPU.

## The cells

`cells.json` holds the plan. Each run is one density run (`calib_c`, mode
`loss_kill_first`, 384 VMs, a 5 GiB limit, scattered touches) with the
cell's load beside it.

| Cell | Load | Gate | Budget | Runs | What it shows |
|---|---|---|---|---|---|
| C0 | none | made, no holder | 250 ms | 3 | The window alone, on an idle drive. The spread of its runs is the margin for every other cell. |
| C1 | KV reader | made, no holder: the reader does not touch it | 250 ms | 1 | The reads of C3 with the gate out of play. |
| C2 | fio: writes with a sync after each one | made, no holder | 250 ms | 3 | The load that meets the syncs of a commit. |
| C3 | KV reader | held by the reader around its own reads | 250 ms | 3 | The gate at work: the freeze gives way to the reads, and the window grows by its waits, up to the budget. |
| C3-coded | KV reader | as C3 | as coded | 1 | C3 with no bound on the waits of a whole merge. |
| C4 | KV reader | held by the reader all the time | 250 ms | 1 | A gate that never opens, with the budget: does each merge go on after its budget? The run is stopped after 6 minutes. |
| C4-coded | KV reader | as C4 | as coded | 1 | A gate that never opens, as coded: do merges reach their timeout and roll back? The run is stopped after 6 minutes. |
| C0-dense (optional) | none | made, no holder | 250 ms | 1 | C0 with a dirty set in one piece (`--touch dense`), to show what the count of extents does. The first cell to cut. |

That is 13 runs, and 14 with the optional cell.

**The budget** is the density run's `--merge-gate-budget-ms`: the most that
one merge waits at the gate in all. "As coded" is 0: the helper waits before
each chunk with no bound for the whole merge. With no holder the budget
changes nothing, so C0, C1 and C2 run with the 250 ms of the main set-up.

- **The KV reader** (`benchmarks/e3_kv_reader.py`) is one process. It reads
  14 MiB blocks with O_DIRECT from a ring file, with the read loop of the KV
  stand-in, and holds the gate around its own reads. In C3 it holds the gate
  for each request from the request's start to its first-token time, as the
  LLM client does, or to the end of the reads if that is later. It counts
  the bytes that its reads returned, not the bytes that it asked for, and it
  does not say that it reached its rate when the file system gave no
  O_DIRECT.
- **The trace** (`trace_one_host.jsonl`) gives the start and the first-token
  time of 744 requests of the one-host pilot, in its phase beside the VM
  runs. By the trace the gate is closed for 42.1% of the time. The share that
  a run had is `gate_closed_share` in the reader's summary: it is higher when
  the drive needs longer for a request's reads than the request's
  first-token time. No result file holds the bytes that one request read. So
  each request reads 7 blocks, which gives 273.3 MiB/s: the mean read rate
  of the drive in the row `coloc_v24` with 48 agents of
  `results/messy_real_world_stress.csv` (268.7 MiB/s, with the reads of the
  sandboxes in it).
- **fio** runs `c2_sync_writes.fio`: 128 KiB buffered writes with `fdatasync`
  after each, 200 a second, on the file system of the delta folder. The rate
  is a choice of this plan (`rate_iops` in `cells.json`), not a measured
  value.

The trace is built from the pilot's log of requests, which is not in the
repository. This command gives the committed file byte for byte:

    LOG=<the pilot's log of its phase beside the VM runs, vllm_with_density.jsonl>
    python3 scripts/e3/make_trace.py --requests $LOG --read-mib-per-s 268.7 \
        --source "One-host pilot, phase with_density: the start and the first-token time of each of its 744 requests. Its summary is the row with_density of results/aws-pilots/one_host_llm.csv." \
        --read-rule "The same count for each request, set to the mean read rate of the drive in the row coloc_v24 with 48 agents of results/messy_real_world_stress.csv: 129.47 GiB in 493.42 s, 268.7 MiB/s. That rate holds the reads of the sandboxes too. No file holds a read size for each request." \
        --out scripts/e3/trace_one_host.jsonl

## One run

    RUN=<out>/C3-run1
    COPACK_EXPERIMENT_ID=E62 COPACK_LEAK_PATTERNS_FILE=<a pattern file> COPACK_RAW_DIR=<raw> \
    python3 scripts/e3/run_cell.py --cell C3 --run 1 --out-dir <out> \
        --load-dir <a folder on the drive under test> --device <the drive, as iostat names it> -- \
        python3 -m benchmarks.density_stress --workload calib_c --modes loss_kill_first \
            --max-vms 384 --memory-max-mb 5120 --touch scattered --merge-gate-budget-ms 250 \
            --work-dir <work folder on the drive> --nvme-mount <mount of the drive> \
            --out-csv $RUN/density.csv --runs-dir $RUN/runs

- `COPACK_EXPERIMENT_ID` is the planned id of the experiment: `E62` for this
  plan, and `E62s` for its smoke launch. Without it the rows of the density
  run are marked `DRY`. A planned id needs `COPACK_LEAK_PATTERNS_FILE`, the
  host's own leak patterns. An empty file is valid. The kit's lane for this
  experiment sets both variables. The runner does not set or check them.
- `RUN` is the folder that the runner makes for this run. `<out>` and the
  work folder are absolute paths. `<raw>` is the raw folder, outside `<out>`
  or beside the run folders: the runner refuses a raw folder that lies in
  the run's folder.
- For `C3-coded` and `C4-coded` leave `--merge-gate-budget-ms` out. For
  `C0-dense` write `--touch dense`.
- Keep the density run's default check (`--verify-sweep sample`). With the
  full check a run with a rollback fails: it ends at a re-wake of a VM that
  woke on an older generation, or at the last sweep. Its row is still
  written.

Before anything is made or started the runner refuses:

- a command whose `--workload`, `--modes`, `--max-vms`, `--memory-max-mb`,
  `--touch` or `--merge-gate-budget-ms` is not the plan's. A command with no
  `--merge-gate-budget-ms` counts as 0, and one with no `--touch` as
  `scattered`. A shortened name of one of these options (`--touc`), which
  the harness would take, is refused too: write the full name;
- a cell with no `--load-dir`, also a cell with no load. Give every cell the
  same load folder: the mark of a running load is kept there;
- a start while the load of an earlier cell still runs, for a cell with no
  load too, or while a holder still enters the gate. The runner watches the
  gate for 3.5 s for that. After a runner was killed with no cleanup, end
  its load by hand before the next cell;
- a `--load-dir` whose block device is not `--device` or a partition of it,
  for a cell with a load;
- a raw folder that lies in the folder of any run of `<out>`, and a raw
  folder of this run that exists: an earlier try left it, so move it away.

Then it makes the gate file with no holder and starts `iostat` for the drive.
With no report within 3 s the cell does not start. It starts the load, runs
the command, and stops the load and `iostat` when the command has ended, at
the cell's time limit, at an error and at a stop signal. A stop signal sets
a flag and cannot cut that cleanup. When the load dies in a run, the command
is ended, because the run cannot count. At its end a cell removes the mark
and the ring file of the load that it started, and no other. To end a command the runner sends
SIGTERM to the command's own process, so that the density run's cleanup
stays in charge of its helpers and VMs, and SIGKILL to its process group
after 300 s. Start one cell after the other.

`<out>/<cell>-run<n>/` then holds:

| File | What |
|---|---|
| `cell.json` | The cell, the command (option names and plan values, with each path written as `<path>`), its exit code, the load's own count, what `iostat` saw, the gate's numbers before and after, the count of freeze entries, and `counts` with its reason |
| `iostat.log` | One report a second for the drive, each after a line `# mono_ms=` with the clock of the freeze entries, in ms |
| `kv_reader.summary.json`, `kv_reader.reads.jsonl` | The reader's set and reached rate, and one line for each request with its stamps on the same clock |
| what the density run writes | Its CSV and its `runs` folder, by its own rules |

Each of the runner's and the reader's files passes the repository's leak rule
before it is written: the JSON files through `leak_check.check_tree`, each
line of `iostat.log` through the rule's patterns. They hold no path. What
cannot pass goes to the raw folder, `<raw>/e3/<cell>-run<n>/`: the output of
the load and of the command (`load.log`, `command.log`) and fio's own JSON
(`fio.json`), which names its folder. `cell.json` keeps the fields that the
runner reads from fio's file.

A clock stamp in these files is a number of milliseconds on CLOCK_MONOTONIC
with at most 6 decimal places, under a key that ends in `_mono_ms`. No file
holds a stamp in ns: for a host that is up for 100 to 1,000 s such a stamp
has exactly 12 digits, which the repository's leak rule refuses. A stamp of
0 means "no stamp".

A count of bytes in these files is in MiB with 3 decimal places
(`read_mib_due`, `read_mib_done`, and `read_mib` for each request), for the
same reason: at the plan's rate the reader's count has exactly 12 digits in
bytes from 349 s to 3,490 s of a run.

## When a cell counts, and where its effect is read

A cell counts when its load was there: the reader or fio reached its set rate
by its own count, the reader's reads used O_DIRECT, and `iostat` shows that
amount on the drive with a report for each second. A cell with no load counts
when `iostat` has its reports and the command ended with code 0 and was not
cut. The latency of the load is not used.

The effect of the load is read on the freeze's side:

    python3 scripts/e3/cell_report.py --out-dir <out> --json <out>/report.json

For each run it gives the median, the 95th percentile and the maximum of the
freeze entries' `exit_window_ms`, `loss_window_ms`, `scan_ms`,
`prepare_sync_ms`, `commit_ms` and `io_gate_yields`, and the count and the
share of the freezes that did not commit. A median is the nearest rank: of
1, 2, 3 and 100 it is 3. A run's median is compared with the medians of the
C0 runs. The margin is the spread of the C0 medians. It is the spread of
three runs on an idle drive and has no error rate: with six keys for each
run, some "above" by chance is to be expected, and the report prints that.

- A window answer is given only for a run in which at least 95% of the
  freezes committed. Below that the medians are those of the freezes that
  survived, and the share that did not commit is the run's answer. That is
  the question of C4.
- A C0 run is in the spread only when it counts, its command ended with code
  0, it was not cut, and its budget is that of C0 in the plan (`--plan`, by
  default `cells.json`). The report prints the command's code for each run.
- When the runner ended a run's command (at the time limit of C4, for one),
  the freezes that had not ended before that stop are left out.
- A freeze that does not commit in C1 to C4 is a result. One in a cell with
  no load is not, in any run of C0 or of `C0-dense`: the report prints
  `STOP`, gives no answer for any run and ends with code 4.
- The runs with the helper as coded (`C3-coded`, `C4-coded`) are kept apart
  from the runs with a budget: the report lists them last, under their own
  line, and in a list of their own in its JSON (`runs_as_coded`). No number
  of the report is made from runs of both kinds.
- Only a folder whose name is exactly `<cell>-run<N>` is a run (`C0-run01`
  is not run 1). Another folder with a `cell.json` is listed as ignored. A density run that writes no
  `density-freezes.jsonl` gives a report with no window, and lines of
  another schema in that file are said and not read.

## What only a real host can show

The tests run the reader on a small file, with stand-ins for `fio`, `iostat`
and the VMs. They do not show:

- what the drive does under the reads and the sync writes, and whether the
  reader keeps 273.3 MiB/s on it;
- that the real `fio` takes the job file, starts to write within the 3 s
  that the runner waits, and writes its JSON after SIGTERM to its own
  process; that the `runtime` of its writes holds the waits of the rate
  limit, on which the count of writes a second rests; and its version (fio 2
  wrote `io_bytes` in KiB, fio 3 in bytes, and the runner reads bytes);
- that the real `iostat` prints the columns that the runner reads, and
  writes each report into the pipe when it has it. The runner starts it
  under `stdbuf -oL` for that. If it still holds reports back, the
  `# mono_ms=` lines are late and the last reports are lost at the stop;
- whether a density run's own writes cover the check of C2: the runner
  compares fio's count with all that the drive wrote;
- the count of extents of a real diff, and so how many waits a held gate
  costs a merge;
- a merge that runs out of time behind a held gate, and a density run of
  real VMs that goes on after it.
