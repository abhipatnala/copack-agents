# The eviction order in the simulator: 46 settings, 10 seeds

`rows.csv` holds one row for each run of the simulator matrix on the 46
settings of the policy study: 23 pairs of a workload and a size of the CPU
tier, each under two queue orders. Each setting ran with and without
published session ends, with six eviction levels, on the seeds 200 to 209.
That gives 46 x 2 x 6 x 10 = 5,520 rows.

Every value is from a simulator. It has no GPU and reads nothing from a
drive: a miss costs a fixed time. A count of misses supports no claim on
time.

## The command that makes the rows

Run it in a tree whose `benchmarks/kv_sim_matrix.py` has `--cells study46`.
The column `commit` names the tree of these rows.

```
PYTHONHASHSEED=0 COPACK_PROVENANCE_FAKE=1 COPACK_LEAK_PATTERNS_FILE=<your file of leak patterns> \
  python3 -B -m benchmarks.kv_sim_matrix --out rows.jsonl --cells study46 --seeds 200-209 --settings A,B \
  --evict lru,arc,closed_only,auto_belady,phase_eta_v1,phase_eta_v1_oracle --replay --publish-deadline --workers 24
```

The simulator runs in virtual time and draws nothing at random beside the
seeded workload, so the same tree gives the same counts. In a tree with no
`.git`, set `COPACK_COMMIT` to the commit id and `COPACK_PATCH_SHA` to an
empty value.

The simulator writes a JSONL file with more columns. This command copies
the columns below into `rows.csv`, sorted by setting, level and seed:

```
python3 -m analysis.simstudy --export rows.jsonl --results results
```

## The command that builds the numbers

```
python3 -m analysis.simstudy --results results --out <folder>
```

It writes `numbers_sim.tex` (the macros `\NumSim...`) and `numbers_sim.csv`
(for each macro: the rows that it reads and its formula). The head of
`analysis/simstudy.py` defines the two measures: fewer misses, and the
share of the miss gap.

## The columns

| Column | What it holds |
|---|---|
| `study` | `study46`, the name of the cell set |
| `cell_label` | The study's name of the workload: `base`, a shape of it, a larger fleet, or another trace |
| `trace`, `shape`, `fleet_n` | The trace, its shape and the count of agents |
| `cpu_kv_gb` | The size of the CPU tier, GiB |
| `sched` | The queue order: `fcfs` is arrival order, `vft` is the simulator's priority order |
| `setting` | `A`: no session end is published. `B`: the driver publishes the phase CLOSED for an agent after its last turn |
| `evict` | The eviction level. `phase_eta_v1` is the paper's order. `closed_only` is LRU that evicts the blocks of closed sessions first |
| `seed` | The seed of the workload |
| `nvme_hit_blocks` | The misses of the CPU tier: blocks that a turn read back from the drive |
| `own_stream_min_misses` | The least count of misses that an offline replay of this run's own stream of equal blocks can reach |
| `own_stream_lru_misses`, `own_stream_closed_only_misses`, `own_stream_phase_eta_v1_misses` | The misses of that level when it is replayed on this run's stream. An LRU row has the three. A row of another level has at most its own |
| `capacity_blocks` | The blocks that the CPU tier holds |
| `close_on_exit`, `publish_deadline` | 1 if the driver published session ends, and 1 if a run under the priority order published its deadlines |
| `model` | The simulator's profile of a model and a GPU |
| `commit`, `dirty` | The tree that ran, and 0 for a clean tree |
