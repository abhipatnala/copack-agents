# CoPack-Agents (`v0.0.1`)

[![CI](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**`copack-agents` (`v0.0.1`)** is a Linux research prototype for packing stateful AI agents alongside a local `vLLM 0.35.0` server when both share the same tight physical RAM pool and local NVMe SSD (motivated by single-GPU Linux servers and future unified-memory workstations such as NVIDIA DGX Spark and AMD Strix Halo).

It combines a zero-swap Firecracker microVM memory coordinator, four small C11 memory/paging helpers, a lock-free shared-memory phase table, an out-of-tree `vLLM 0.35.0` KV-cache eviction plugin, and a deadline key for `vLLM`'s request queue (label `vft` in code and result rows).

> **Technical Report & Runbook:** [paper/main.pdf](paper/main.pdf) ([LaTeX](paper/main.tex) | [BibTeX](paper/references.bib)) &middot; [Replication Guide](docs/REPLICATION_GUIDE.md) &middot; [Kits and their code versions](docs/kits.md)

This file has two parts. The first part is the design, the recorded results of `v0.0.1` and the [Quickstart](#quickstart). The second part starts at [Checks](#checks). It tells you how to check the tree, set up a host, start each kind of run and read a result row. [What ran on a real host](#what-ran-on-a-real-host) gives the limits of the second part.

## What is in each folder

| Folder | Content |
|---|---|
| `copack_agents/` | The library: the memory coordinator, the admission budget, the phase table, the `vLLM` eviction plugin, the deadline key, the I/O gate. It also holds the two modules that every results writer uses: `provenance.py` (the common columns of a row) and `leak_check.py` (the leak rule). |
| `csrc/` | The four C11 helpers. `make build` puts them in `bin/`. |
| `benchmarks/` | The harnesses that write result rows: memory density, the `vLLM` buffer sweep, the agent fleet, real agents in microVMs, and a KV-cache simulator. `benchmarks/trace_replay/` makes fleet files from public agent traces and has its own README. |
| `scripts/` | Host setup, guest image builds and run scripts. `scripts/archive/` holds scripts of earlier versions. |
| `analysis/` | The build that turns result rows into number macros (`numbers.tex`), a report and figures. `analysis/contrasts.json` is its config. |
| `plan/` | `experiment-ids.csv`: the 32 planned experiment ids (`E01` and so on) with their names. |
| `results/` | The recorded result files of `v0.0.1`. `results/archive/` holds older runs. A new run writes under `results/runs/<experiment id>/`. |
| `results/aws-pilots/` | The result files of the pilots that ran on AWS on 18 and 19 December 2026 (UTC). Its own `README.md` says what each file is. |
| `results/kv-sim-study46/` | The rows of a study of the eviction order in the KV-cache simulator: 46 settings and 10 seeds. Each value is from a simulator, with no GPU and no drive. Its own `README.md` names the command that makes the rows. |
| `paper/` | The earlier technical report, its figures and the scripts that build them. |
| `paper-ieee/` | The paper in the IEEE conference class, with its own build script and `BUILD.md`. |
| `docs/` | The replication guide of the recorded runs, and the kits table. |
| `tests/` | The test suite. `tests/test_scheduler.py` holds the 27 scheduler tests of `v0.0.1`. |

---

## Problem Summary

Running stateful AI agents and a local LLM on one tight-RAM Linux host exposes three failure modes in stock Linux and stock `vLLM 0.35.0`:

1. **Swap runs out of RAM due to kernel metadata.** Linux swap pages out anonymous guest memory, but idle microVMs stay alive as host processes whose page tables, KVM structures, and slab caches cannot be swapped. Inside a strict `5.0 GiB` cgroup v2 cap, even `32 GiB` of NVMe swap hits OOM at `N = 905` calibrated microVMs because kernel metadata alone reaches `2.81 GiB` (`56.1%` of the cap).
2. **`vLLM` KV eviction is blind to agent state, and undersized CPU staging buffers thrash.** Default LRU eviction treats KV blocks from destroyed sandboxes the same as active turns. Separately, when `cpu_bytes_to_use` is smaller than `1.25×` a single prompt's KV footprint (`4.50 GiB` for `Qwen2.5-Coder-14B-AWQ` at 24k tokens, 48 layers), NVMe reloads run slower than cold recomputation (`0.79×–0.87×`).
3. **Static priority queues can delay long-context Turn-0 agents.** `vLLM`'s `--scheduling-policy priority` assigns a fixed arrival integer and never re-ages queued requests. Under mixed fleets (short 2-turn tasks alongside 22k-token multi-step runs), with static shortest-prefill-first scheduling, continuous short arrivals can delay heavy Turn-0 requests past HTTP timeouts.

---

## System Overview

![CoPack-Agents Architecture](paper/figures/fig1_architecture.svg)

`copack-agents` (`v0.0.1`) targets these bottlenecks on Linux (`cgroup v2`, `userfaultfd`, `O_DIRECT`, `vLLM 0.35.0`) with zero external Python runtime dependencies, no turn-count hints, and no artificial concurrency caps:

- **Zero-swap dirty-page freeze/thaw (`copack_agents/fc_coordinator.py`, `csrc/`):** MicroVMs fork from one shared read-only golden snapshot with fresh guest entropy (`PUT /entropy`). Under memory pressure, the coordinator kills the idle VM process immediately (reclaiming 100% of guest RAM and kernel page tables) and merges only changed 4 KiB dirty pages into sparse `mem.delta` via `merge_diff` (buffered `pwrite` + `fdatasync` + `POSIX_FADV_DONTNEED`, with a validated `.h128` golden-hash filter; `--direct` is opt-in). On restore, `uffd_daemon` faults back touched pages via `userfaultfd` and `O_DIRECT` (with optional 32 KiB clustering and hot-set prefetching).
- **Hard RAM admission (`copack_agents/active_set.py`):** `SplitPhaseMemoryBudget` admits sandboxes only when `current + inflight + tool_burst + observed_VmRSS` stays within a Linux PSI-scaled cgroup v2 headroom cap.
- **Lock-free phase table & `auto_belady` KV eviction (`copack_agents/phase_shm.py`, `copack_agents/vllm_phase_policy.py`):** A 256 KiB seqlock shared-memory table (`PhaseMapSHM`) publishes live agent phases (`CLOSED`, `IDLE`, `THINKING`, `ACTING`) to `vLLM`. `PHASE_CLOSED` is emitted strictly on `destroy_agent()` (and pruned from `SHARED` owner sets). The `vLLM` plugin computes quantized time-to-reuse estimates from observed queue-wait and tool-duration EWMAs. `auto_belady` is the label of this mode in code and result rows: the rule estimates the next request of an agent, not the next use of a block, and it makes no optimality claim.
- **Deadline key (label `vft`) & per-agent `cache_salt` (`copack_agents/priority_proxy.py`):** Sets each request's `vLLM` priority integer once, at submission, to its arrival time in monotonic wall-clock milliseconds plus a size term capped at `20 s`, minus two bounded bonuses (`5 s` for a warm session, and a credit for earlier delays). `vLLM` then serves the earliest deadline first, and arrival cut-in inside its static priority queue is bounded to `50 s` at the default settings, a bound that limits who may go ahead, not how long a request waits, and that holds only when one helper stamps every request once. This is not a virtual finish time: it keeps no account of the service an agent has received, so it gives no fairness among agents. The helper also sets a 128-bit per-agent `HMAC-SHA256` `cache_salt`, which stops prefix reuse across agents: a mitigation, not an isolation boundary.
- **Shared NVMe coordination (`copack_agents/io_gate.py`, `copack_agents/nvme_kv_gc.py`):** A 64-byte atomic shared-memory I/O gate pauses background sandbox checkpoint writes during active `vLLM` KV prefills, and an `st_mtime`-based disk-quota GC keeps NVMe KV cache growth bounded (recorded `0` deletions in our runs since disk usage peaked at `23.9%` of the drive).

---

## Key Measured Results (GCP)

All datasets are checked into [`results/`](results/). Because GCP L4 GPU instances do not expose nested `/dev/kvm`, Firecracker KVM density (`n2-standard-32`) and live GPU co-location (`g2-standard-8`/`12`, NVIDIA L4, `--enforce-eager`, OS-process delta sandboxes) ran on separate VMs. See [`paper/main.pdf`](paper/main.pdf) for full methodology, regressions, and recorded-run caveats.

### 1. Firecracker MicroVM Density in Strict `5.0 GiB` RAM (Nested KVM)
- **Calibrated C microVMs (`512 GiB` nominal):** `1,024 / 1,024` intact, `0` OOM, `0` swap, `256–266 MiB` end (`321–331 MiB` mid-ramp peak) kernel RAM. Linux `32 GiB` swap OOM-killed at `N = 905` (`2.81 GiB` kernel RAM). Clustered mode saved `7.5%` SSD delta (`40.58 → 37.53 GiB`) but regressed wake p50 (`369.9 → 676.5 ms`) and sweep time (`729 → 1,149 s`) on uniform-random page touches.
- **Real Alpine Python 3.14 microVMs:** `512 / 512` intact, `0` OOM, `0` swap. On spatially local Python heaps, clustering cut wake p50 (`223.2 → 185.7 ms`), SSD delta by `25.4%` (`24.65 → 18.40 GiB`), and sweep time by `2.42×` (`345.5 → 142.6 s`). Linux `8 GiB` swap OOM-killed at `N = 313` (`32 GiB` swap was not run on Python).

### 2. Live `vLLM 0.35.0` Policy Sweep (`14B-AWQ` & `7B`, NVIDIA L4)
- **`Qwen2.5-Coder-14B-Instruct-AWQ` (`8.0 GiB` CPU KV, 96 turns):** Against same-priority `ARC + Pri`, `auto_belady + Pri` reduced makespan by **`5.9%`** (`439.0 → 413.2 s`), TTFT p50 by **`17.1%`** (`8.39 → 6.95 s`), and NVMe reads by **`8.5%`** (`158.9 → 145.5 GiB`) with comparable TTFT p95 (`115.2` vs `114.5 s`). Against `LRU + FCFS` (no `LRU + Pri` run collected), combined gains were `-19.3%` makespan and `4.10×` TTFT p50. *(Recorded `T4` runs passed trace sleep into `expected_tool_s` and used `cache_salt=None`; the trace-sleep leak is fixed in `v0.0.1`.)*
- **Staging-buffer cliff (`14B-AWQ`):** `2.0 GiB` CPU KV thrashed to `0.79×` (`16k`) and `0.87×` (`24k`); raising to `6.0 GiB` restored `2.60×` and `2.85×` reload speedups.

### 3. Randomized Heterogeneous Coding Fleet (Live L4 `vLLM` + `3.0 GiB` SB + `3.0 GiB` CPU KV)
*Both `LRU + FCFS` (control) and `CoPack-Agents (vft)` run zero-swap delta checkpointing + `destroy_agent()` with per-agent `cache_salt` and `seed = 42`. Table compares the combined scheduler bundle (`vft + auto_belady + PhaseMapSHM + NVMeIOGate + warm-session admit order`) against `LRU + FCFS`.*

| Scheduler | `N` (Turns) | OK / OOM / Err | Makespan | Decode `tok/s` | TTFT p50 / p95 | Simple / Cplx Done | Cplx Cold / Warm p50 | Total KV Hit % | NVMe Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unscheduled (no freeze) | 48 (`100/216`) | 28/48 / **20 OOM** / 20 | 160.6 s *(crash)* | 53.8 | 18.3 / 68.3 s | 97.2 s / *0 ok* | 34.0 s / *crash* | 44.6% | 5.4 GiB |
| `LRU + FCFS` (control) | 48 (`216/216`) | 48/48 / 0 / 0 | 568.6 s | 36.5 | 21.6 / 73.7 s | 118.6 / 487.7 s | **33.1** / 11.5 s | 56.5% | 180.6 GiB |
| **CoPack-Agents (`v0.0.1`, `vft`)** | **48 (`216/216`)** | **48/48 / 0 / 0** | **493.4 s (`-13.2%`)** | **44.3 (`+21.4%`)** | **14.6 / 57.0 s** | **79.3 / 430.6 s** | 67.1 / **9.19 s** | **70.1% (`+13.6 pts`)** | **129.5 GiB (`-28.3%`)** |
| `LRU + FCFS` (control) | 96 (`425/425`) | 96/96 / 0 / 0 | **1,293.7 s** | 29.8 | 97.8 / 158.0 s | 267.0 / **1,151.7 s** | **85.6** / 81.4 s | 25.8% | 523.9 GiB |
| **CoPack-Agents (`v0.0.1`, `vft`)** | **96 (`425/425`)** | **96/96 / 0 / 0** | 1,312.3 s (`+1.4%`) | **30.5 (`+2.3%`)** | **86.0 / 148.7 s** | **198.0** / 1,153.0 s | 115.2 / **75.2 s** | **28.7% (`+2.9 pts`)** | **500.9 GiB (`-4.4%`)** |

![Messy Heterogeneous Scheduler Comparison](paper/figures/fig5_messy_pure_scheduler.svg)

---

## Quickstart

```bash
git clone https://github.com/abhipatnala/copack-agents.git
cd copack-agents

# Install editable (Python >= 3.11, stdlib only)
pip install -e .

# Run compile checks and the test suite
make check

# On Linux: compile all 4 C11 helpers (-O2 -Wall -Wextra -Werror)
make build
```

[Checks](#checks) says what `make check` and `make build` need.

### CLI Commands (`copack-agents`)
```bash
# Check Linux host prerequisites (KVM, cgroup v2, XFS -o discard, sysctls, stale /dev/shm)
copack-agents doctor --nvme-mount /mnt/nvme

# Generate cliff-safe vLLM 0.35.0 TieringOffloadingSpec JSON (rejects undersized CPU buffers)
copack-agents gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ \
  --max-prompt-tokens 24576 \
  --cpu-gb 6.0 \
  --nvme-dir /mnt/nvme/coloc/kvcache \
  --policy-mode auto_belady

# Validate a CoordinatorConfig JSON file
copack-agents validate config.json

# Clean stale /dev/shm/vllm_offload_*.mmap* segments after abnormal vLLM shutdown
copack-agents cleanup-shm
```

`doctor` only reads the host. It exits with 1 when it finds an error, such as no `/dev/kvm`. `cleanup-shm` deletes files. Without the install, `python3 -m copack_agents.cli` takes the same commands.

### Running `vLLM 0.35.0` with the Phase-Aware Policy
```bash
KV_CFG=$(copack-agents gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --max-prompt-tokens 28672 \
  --cpu-gb 3.0 \
  --policy-mode auto_belady)

mkdir -p raw

COPACK_PHASE_SHM_PATH=/dev/shm/coloc_phase_table.shm \
COPACK_POLICY_MODE=auto_belady \
COPACK_POLICY_STATS_OUT=raw/policy_stats.json \
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 28672 \
  --scheduling-policy priority \
  --enable-prefix-caching \
  --enforce-eager \
  --kv-transfer-config "$KV_CFG"
```

- `COPACK_POLICY_MODE` sets the eviction level of the plugin. `--policy-mode` of `gen-vllm-config` does not go into the JSON. `auto_belady` is the default and the level of the recorded runs. The other levels are in `VALID_MODES` of `copack_agents/vllm_phase_policy.py`, for example `closed_only` and `phase_eta_v1`.
- The statistics file is a raw log, so it goes under `raw/` and not under `results/`. The plugin does not make the folder. If it cannot write the file, it goes on with no message.
- The fleet script starts its server with the same options, and with `--gpu-memory-utilization 0.86` or `--kv-cache-memory=BYTES` in addition. Its `--dry-run` prints the line.

---

## Checks

Run every command of this file from the repository root. You need Linux, Python 3.11 or later and a C compiler. The Python code uses the standard library only.

```bash
make check
```

`make check` does three steps:

1. It builds the three C helpers that the tests use, in `bin/`.
2. It compiles every Python file of `copack_agents/`, `benchmarks/`, `analysis/` and `tests/`.
3. It runs the whole test suite.

The suite needs no variable of the environment and no patterns file. It starts no microVM and no LLM server, and it does not use a GPU or `sudo`. It also runs in a copy of the tree that has no `.git` folder. Three tests need a clone, and the suite skips them there.

```bash
COPACK_LEAK_PATTERNS_FILE=<patterns file> make check
```

`COPACK_LEAK_PATTERNS_FILE` names a file with the deny patterns of your own site: one regular expression on each line. The code ignores lines that start with `#`, and an empty file is valid. Keep this file outside the repository. The suite must pass with the variable set and with it not set.

The crash-safety tests use `userfaultfd`. The CI workflow sets `vm.unprivileged_userfaultfd=1` before the suite, and that command needs root. The suite was not checked on a host where this setting is 0.

```bash
make build
```

`make build` builds all four helpers. The compiler links the fourth helper, `memtouch_vsock`, with `-static`. Thus this command also needs the static C library of your system (the CI workflow installs `libc6-dev` on Ubuntu). `make check` does not build this helper.

### The leak rule

No results file may hold a host name, a user name or an account number of the host that ran the benchmark. It may also not hold an address or a path of that host. `copack_agents/leak_check.py` holds the rule, and every writer of a results file calls it. The rule refuses a value that looks like one of these:

- a path
- a number of exactly 12 digits that stands alone
- an IPv4 or IPv6 address (but not `127.0.0.1`, `0.0.0.0`, `::` and `::1`)
- the id of a cloud instance, network, image or volume
- a decimal with more than 6 places
- a match of a pattern from your patterns file

A run with a planned experiment id (`E` and two digits, with an optional letter) does not start without `COPACK_LEAK_PATTERNS_FILE`. A run with the id `DRY` or `OLD` goes on without it and prints one warning line. A row that the rule refuses does not go into a results file.

The leak rule protects result files only. It does not read source files or commit messages. [CONTRIBUTING.md](CONTRIBUTING.md) has the rule for commits.

## Host setup

Two scripts set up a host. Each one changes the host, needs `sudo` and downloads packages. Each one has a mode that changes nothing. Run that mode first.

**A host with KVM and local NVMe drives (memory runs):**

```bash
DRY_RUN=1 bash scripts/setup_kvm_vm.sh
```

- With `DRY_RUN=1` the script prints each command that changes the host and runs none of them. Without it, the same command line does the setup.
- The setup installs packages with `apt-get`. It joins the free local drives into one XFS file system at `/mnt/nvme`. It sets kernel limits and makes a swap file. It installs Firecracker `v1.11.0` and a guest kernel. Then it builds the C helpers and the guest images.
- It needs: a Debian or Ubuntu system, `sudo`, a network connection, and an `lsblk` that knows the `PTTYPE` column.
- It never formats a drive that holds something. It formats a drive only when `lsblk` and `wipefs --no-act` both show nothing on it. It stops with exit code 3 when it finds no free local drive, an existing array, or a mount folder that holds files. Then it makes nothing, and `/mnt/nvme` does not go on the root disk.
- Switches: `SETUP_STEPS`, `SWAP_GB`, `SWAP_RESIZE`, `TUNED_SWAP`, `TUNED_STATE_FILE`, `LOCAL_DRIVES`, `LOCAL_MODEL_RE`, `ALLOW_ROOT_DISK`, and for the steps `hugepages` and `taps`: `HUGEPAGES_2M`, `TAP_COUNT`, `TAP_REMOVE`. The header of the script describes each one.

**A host with a GPU (`vLLM` runs):**

```bash
bash scripts/setup_gpu_vm.sh --print-disks
```

- With `--print-disks` the script prints the drives that it would use and changes nothing. It makes no `sudo` call. With no argument, the script does the setup.
- The setup puts the local NVMe drive or drives at `/mnt/nvme` for the KV tier. Then it installs `vLLM 0.35.0` in a virtual environment.
- It formats only a whole disk that holds nothing, and never the disk under the root file system. It looks at the drives a second time directly before the format. It stops when a drive holds something, when it cannot tell, or when the mount folder holds files.
- With no free local drive it stops and changes nothing. `ALLOW_ROOT_DISK=1` lets it use a folder on the root disk.
- Switches: `LOCAL_DISKS`, `SKIP_DISK_MODELS`, `ALLOW_ROOT_DISK`, `MOUNT_DIR`, `VLLM_VERSION`. The header of the script describes each one.

The run scripts expect what the setup makes: the mount folder `/mnt/nvme`, the virtual environment `/mnt/nvme/venv` and the helpers in `bin/`. The [Replication Guide](docs/REPLICATION_GUIDE.md) has the host steps of the recorded runs, such as the GPU driver, and the commands of the `copack-agents` CLI.

## Runs

Each harness has a mode that makes every check of a command line and starts nothing. Each command below is in that mode. To start the run, set up the host first and then take the check option out.

Start a run from a clean tree. A harness reads the diff of the tree against its commit and checks it with the leak rule. If a line of that diff matches a pattern, the harness stops, also in its check mode. Commit the change or take it out.

### The variables of a run

| Variable | Meaning |
|---|---|
| `COPACK_EXPERIMENT_ID` | `DRY` (the default), `OLD`, or a planned id from `plan/experiment-ids.csv`. A planned id needs `COPACK_LEAK_PATTERNS_FILE`. |
| `COPACK_SEED` | The seed of the run for the run scripts (default 42). The memory harness has `--seed`. |
| `COPACK_BLOCK` | The number of the machine within the experiment: a whole number of 1 or more. |
| `COPACK_HOST_CLASS`, `COPACK_INSTANCE_TYPE`, `COPACK_GPU_CLASS` | Labels of the host for the row. The code never reads the host name. |
| `COPACK_RAW_DIR` | The folder for raw logs (default `raw`). Raw logs are not checked against the leak rule, so this folder must not be under `results/`. |
| `COPACK_COMMIT`, `COPACK_PATCH_SHA` | For a tree with no `.git` only: the commit id (40 hex digits) and the patch hash (16 hex digits, or empty for a clean tree). |
| `COPACK_DRY_RUN` | `1` puts the scripts `run_vllm_suite.sh`, `run_vllm_part2.sh`, `run_fc_colo_pathfinder.sh` and `run_v24_true_concurrent_gpu.sh` in their check mode. |

### The memory harness

```bash
python3 -m benchmarks.density_stress --workload calib_c --modes V2_uffd_noswap --max-vms 2048 --fd-limit 65536 --out-csv results/runs/DRY/density.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only
```

- The harness starts microVMs in a cgroup with a memory cap (`--memory-max-mb`, default 5,120 MiB) until the cap, a limit or the target stops it. Then it writes one row for each mode.
- `--check-only` checks the command line and exits with 0 if it is valid. It starts, writes and deletes nothing.
- It checks these parts of the command line:
  - the mode names, the swap sizes and the count of microVMs
  - the shape of the guest against the modes
  - the limit on open files
  - the experiment id and the patterns file
  - the diff of the tree against the leak rule
  - the header of the output file
- It also makes five checks of the host:
  - the pool of huge pages, for a shape that needs it
  - the tap devices, for a shape that needs them
  - the swap of the host, for a swap mode
  - the cgroups that an earlier run left
  - the room on the drive, for the full-snapshot mode
- It does not check these:
  - that the host has KVM and cgroup v2 (`copack-agents doctor` checks these two)
  - that you are root
  - that Firecracker, the guest kernel, the guest image and the helpers are there

  Thus exit code 0 does not say that this host can do the run. The line above exits with 0 on a machine that has none of these.
- `--runtime mock` runs the coordinator with no microVM. Its rows are not measurements. With it, `--check-only` leaves the first four checks of the host out.
- A real run needs root, KVM, cgroup v2 and the setup of a KVM host.
- A value of `--fd-limit` above the hard limit of the shell needs root.

The modes that the first kit (K1 in [docs/kits.md](docs/kits.md)) runs:

| Mode | What it is |
|---|---|
| `S0_noswap_golden` | Baseline: every microVM stays alive, no swap. |
| `S_swap_golden` | Baseline: Linux swap. `--swap-gb` gives the size. |
| `V2_uffd_noswap` | CoPack: freeze to a delta of dirty pages, restore through `userfaultfd`. |
| `V2_smart_uffd_noswap` | The same with clustered restore. |
| `V2_fullsnap_noswap` | The stock full snapshot, with exit of the microVM. |
| `V2_file_noswap` | The diff merged into a full file, with file restore. |
| `V2_keepalive_noswap` | A delta while the microVM stays alive. |
| `V2_teardown_noswap` | Teardown and rebuild. |

#### More modes and options

The harness finds a mode from a file by the glob `benchmarks/mode_*.py`. A copy of the tree for a host must hold these files and the modules that they use.

| To run | Name or command | Base |
|---|---|---|
| The husk control | `--modes husk_uffd` | `V2_uffd_noswap` |
| Agent-aware swap | `--modes swap_agent` (under pressure), `--modes swap_agent_turn_end` (at each turn end) | `S1_swap_96g_golden` |
| Tuned swap settings | `--modes tuned_all`, `tuned_ksm`, `tuned_memhigh`, `tuned_nomglru`, `tuned_noreadahead`, `tuned_reclaim_psi`, `tuned_swapdrive`, `tuned_swappiness100`, `tuned_zswap`, `tuned_zswap_cap`, `tuned_zswap_memhigh` | `S1_swap_96g_golden` |
| Freeze cycles | `python3 -m benchmarks.freeze_cycles --cycles N --cycle-agents M` and the arguments of a density run | A scheduled mode |
| Faults | `--fault-plan "<kind>:<range>*<count>"` on a density run | A scheduled mode |
| Shapes on any mode | `--guest-mem-mb`, `--vcpus`, `--touch` | |
| Shapes on a cold-boot mode (`S<n>_..._unique`) | `--page-size`, `--track-dirty`, `--net-device` | |

One command line of each kind, in its check form:

```bash
python3 -m benchmarks.density_stress --workload calib_c --modes husk_uffd --max-vms 160 --fd-limit 65536 --out-csv results/runs/DRY/smokehusk.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only

python3 -m benchmarks.density_stress --workload calib_c --modes tuned_all --memory-high-pct 95 --swap-gb 96 --max-vms 8 --fd-limit 65536 --out-csv results/runs/DRY/smoketuned.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only

python3 -m benchmarks.freeze_cycles --workload calib_c --cycles 2 --cycle-agents 1 --modes V2_uffd_noswap --max-vms 8 --memory-max-mb 5120 --fd-limit 65536 --out-csv results/runs/DRY/smokecycles_uffd.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only

python3 -m benchmarks.density_stress --workload calib_c --modes V2_uffd_noswap --max-vms 16 --memory-max-mb 5120 --fd-limit 65536 --fault-plan "helper_kill:0-30*2" --out-csv results/runs/DRY/smokefault.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only
```

The check of a swap mode, such as `tuned_all` or `swap_agent`, stops on a host that has less swap than the mode asks for. Its message names the setup step that makes the swap file. With `--runtime mock` the check does not look at the host's swap.

#### Before a cell on a rented host

1. Add `--check-only` to every line first. Each line must pass. A pass says that the line is valid. It does not say that the host can run it (see the first command of this part).
2. Run each cell as its own call of the harness. The check for cgroup folders that an earlier run left runs one time for each call.
3. For the husk mode, run the probe first and start the cell only when the probe exits with 0: `python3 -m benchmarks.husk_probe <switches> && python3 -m benchmarks.density_stress --modes husk_uffd <switches>`. No code holds the cell back.
4. For the `swap_agent` modes, write the probe file after each boot: `python3 -m benchmarks.swap_readback_probe --dir <folder on a disk> > <file>`. Use `>`, so that the file holds one run. The file is the one that `SWAP_AGENT_PROBE_FILE` names, or `/var/tmp/swap_agent_probe.txt`. A cell with no probe file ends with `harness_error` and starts no microVM. `--check-only` does not test this file.
5. The tuned modes need three things from you:
   - `--memory-high-pct 95` for `tuned_memhigh`, `tuned_zswap_memhigh` and `tuned_all`.
   - Swap on another drive than the data of the cell, for `tuned_swapdrive` and `tuned_all`. The mode checks this and does not make the swap.
   - Root.

   Do not give `--proactive-reclaim psi` with `tuned_reclaim_psi`. A killed cell leaves a journal. `python3 -m benchmarks.host_tuning restore` puts the values of the host back.
6. The faults need a new guest, because `csrc/memtouch_vsock.c` has two new commands. Build the guest, build the root file system again and make a new golden snapshot. An old guest answers `ERR unknown`, and then every fault is `not_run`. The `disk_full` kind needs `--work-dir` on a file system of its own. The harness refuses `coord_kill_freeze` on Firecracker.
7. The freeze cycles need `bin/merge_diff` (`make bin/merge_diff`). A cycle that fails makes the run fail.
8. The huge-page cells and the tap cells need their host step first: `HUGEPAGES_2M=<pages> SETUP_STEPS=hugepages bash scripts/setup_kvm_vm.sh`, or `TAP_COUNT=<n> SETUP_STEPS=taps bash scripts/setup_kvm_vm.sh`. The harness checks the pool and the taps, and it refuses the run without them. Put `DRY_RUN=1` in front to see the commands of a step.

#### How to read the rows of these modes

- The columns of a mode are in `density.jsonl` only. The CSV has none of them.
- `husk_uffd`: a row is the control only with `hook_errors` 0, `husk_parks` above 0, `husk_guest_mapped_kib_max` at or below 64, and `husk_reads` equal to `husk_parks`.
- `swap_agent`: a row counts only with `aswap_row_void` 0, `hook_errors` 0, `hook_calls` above 0 and `aswap_reclaim_interrupted` 0.
- Tuned modes: the 18 columns that start with `tuned_` say what the kernel took. A mock run says `tuned_applied` 0.
- Cycles: `density-cycles.jsonl` has one row for each cycle. Join it to the row of the mode on `run_id`.
- Faults: the row has the columns that start with `fault_`, and `density-faults.jsonl` has one row for each fault. A fault that did not fire makes the verdict void.
- `track_dirty` says what the microVM has. It is 0 for a live baseline from the golden snapshot. Each milestone sample of `density-samples.jsonl` has `vm_fdsize`.

#### Wakes at once, the cost of one wake, and the loss window

| To run | Command | Notes |
|---|---|---|
| Wakes at once | `python3 -m benchmarks.wake_burst --wakes N --admission-reserve on` (or `off`), and the arguments of a density run | It takes no `--modes`. The driver makes the mode `wake<N>_res` or `wake<N>_nores`. |
| The cost of one wake | `python3 -m benchmarks.wake_cost --path pager` (or `clustered`, `file`) `--heap-mb M --wakes K`, and the arguments of a density run | It takes no `--modes` and no `--max-vms`. `--guest-mem-mb 2048` gives the larger guest. |
| The loss window of a freeze | `--modes loss_kill_first` on a density run | The base is `V2_uffd_noswap`. Only one order exists: the kill comes first. |

The two drivers are commands of their own. They are not calls of `benchmarks.density_stress`. One command line of each kind, in its check form:

```bash
python3 -m benchmarks.wake_burst --workload calib_c --wakes 8 --admission-reserve on --max-vms 64 --memory-max-mb 2048 --fd-limit 65536 --out-csv results/runs/DRY/smokewakeburst.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only

python3 -m benchmarks.wake_cost --workload calib_c --path pager --heap-mb 64 --wakes 2 --memory-max-mb 5120 --fd-limit 65536 --out-csv results/runs/DRY/smokewakecost.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only

python3 -m benchmarks.density_stress --workload calib_c --modes loss_kill_first --max-vms 160 --memory-max-mb 5120 --fd-limit 65536 --out-csv results/runs/DRY/smokeloss.csv --golden-cache host --verify-sweep full --seed 42 --stale-cgroups clean --check-only
```

How to read their rows:

1. A cell of the burst with the reserve off that ends on `oom_kill` is a result. It is not a failed run. Do not run it again as a failure.
2. A good cell of the burst has `burst_valid` 1 and `end_cause` `target_reached`. It has 0 in `burst_dead_woken`, `burst_dead_other` and `burst_dead_pager`. `burst_peak_mb` is the peak of the whole run.
3. A good set of the cost has `cost_valid` 1 and `end_cause` `target_reached`. `cost_wakes` and `cost_wakes_ok` are equal to the count that you asked for. A value of -1 in a list means "not seen".
4. The columns of the loss mode are in `density.jsonl` only. A mock run has `freezes_timed` 0 and null in each window column.
5. Read 0.0 in `slot_mb_at_kill_p50` or `slot_mb_at_durable_p50` as "not known".
6. Start the harness with an error stream that exists.

On a real host, read the smoke row of the loss mode before a cell on a rented host starts. No script reads it for you. The row must show these:

- `freezes_timed` above 0, and `freeze_order` `kill_first`
- `freezes_untimed` equal to the freezes that failed before the kill (0 in a clean run)
- `loss_window_ms_p50` above 0, and `freezes_stamp_not_exact` 0 or small
- `slot_writers_read` equal to `freezes` plus `freeze_failures`, and `slot_writers_in_sandbox` equal to it
- `slot_shmem_rise_ratio_p50` near 1. If it is far from 1 while the lines above hold, compare `slot_shmem_rise_mb_p50` with `slot_mb_at_kill_p50` before you call that cell void.

### The GPU sweep script

```bash
COPACK_DRY_RUN=1 bash scripts/run_vllm_part2.sh sweep --ctx-list 4096 --sweep-ratios 1.5 --sweep-repeats 1
```

- The `sweep` step plans CPU buffer sizes for the KV tier against one `vLLM` server. Then it starts the server one time for each buffer and measures reloads.
- With `COPACK_DRY_RUN=1` the script makes every check that a real run makes before a server starts. Then it stops. It starts, stops, deletes and writes nothing.
- The checks need the mount folder `/mnt/nvme`. On a host that is not set up, the dry run passes the plan check and then stops with exit code 2 at that folder.
- A real run needs a GPU and the setup of a GPU host.

### The fleet script

```bash
bash scripts/run_messy_real_world_gpu.sh --cells default --n-list 48 --seeds 42 --dry-run
```

- The script runs a fleet of coding agents against one `vLLM` server. A cell names the eviction order, the scheduler, the I/O gate and the admit order. `--help` lists the cells.
- With `--dry-run` the script makes every check that a real run makes before a server starts. Then it prints each server command line, its environment and each harness command line. It starts and deletes nothing. This mode needs no `sudo` and no set-up host.
- A real run needs a GPU, `sudo` and the setup of a GPU host. It stops every `vLLM` server on the host and empties the KV folder. Run one experiment on a host at a time.

#### A replay of fleet files

```bash
bash scripts/run_messy_real_world_gpu.sh --cells lru.fcfs.gate.warm,phase_eta_v1.fcfs.gate.warm --seeds 42 --fleet-file fleets/ghcp-n48-s42-0601T1400w120f60h600.json --fleet-sha 32331e81073780fc --access-log-dir raw/gsmoke/access --block 1 --dry-run
```

This line is a smoke call: one stock cell and one plugin cell on one fleet file. `fleets/` stands for the folder of your built fleet files ([Fleet files and their short twins](#fleet-files-and-their-short-twins)).

- `--fleet-file F` replays the fleet file `F` in each run. Seed s runs on the fleet file of selection seed s.
- `--fleet-sha HEX16` is the hash that the file must have: the first 16 hex digits of its SHA-256, as `benchmarks/trace_replay/fleets.built` has it. Another file stops the call before a server starts.
- `--access-log-dir D` gives each run its own access log in `D`. A real run makes the folder. The files of a run have the names of the cell, the fleet file and the seed. In a folder that has files of an earlier run, a run takes names with `.r2` and does not append.
- `--block N` is the number of the machine within the experiment. The analysis needs it in every row.
- `--kv-cache-memory BYTES` starts the server with `--kv-cache-memory=BYTES` in the place of `--gpu-memory-utilization 0.86`. Use it on a GPU with more memory, to give the server the KV memory of the smaller GPU. The row then has `kv_memory_asked_bytes`, `kv_memory_log_gib` (the size that the server printed) and `kv_memory_ok`. `kv_memory_ok` is 1 when the two sizes agree within 1%. A row with 0 is not a good row.
- `COPACK_KV_CHUNK_BYTES` is the size of one chunk of the server's CPU KV tier in bytes (default 14,680,064). Each run of a plugin level gets it.
- The eviction levels of a cell are `lru` and `arc` (the server's own classes) and the plugin's levels, such as `lru_logged`, `closed_only`, `phase_eta_v1`, `ttl_hold` and `idle_share`. The scheduler keys are `fcfs`, `srpf`, `vft`, `aging`, `attained` and `vtc`.
- `python3 -m benchmarks.e_kv_1b_commands --files twin-M --fleets-dir DIR --access-log-dir DIR` prints the calls of the experiment `E11b` on the short twins. `--files long` prints the calls on the long files. Each call of this command must name `--files`, because the table has a long file and a twin for each seed at 48 agents. With no name, the command stops with exit code 2. With `--experiment E-KV-1d` it prints the calls of `E11d`.

Before the cells on a rented host:

1. Start with the smoke call on one machine. It must give 2 rows.
2. Read `evict_source` in both rows. `server` means that the server's side named the level. `launched` means that nothing named it, and the level is the one that the script asked for. A cell that stops before its fleet with "the server's log says eviction_policy ..." had a server that printed another level.
3. Read `kv_capacity_blocks` in the plugin row. It must be 219 with the default chunk size. If it is not, set `COPACK_KV_CHUNK_BYTES` to 3,221,225,472 divided by that number.
4. With `--kv-cache-memory`, read `kv_memory_ok` in the rows of the smoke call.
5. Do not set `COPACK_POLICY_MODE` in the shell of the fleet script. The plugin reads it before the value of the script.
6. Use a clean tree and a new results folder. The harness refuses a results file of an older build, because that file has another header.

What a row tells you, and what it does not:

- `cuda_graphs`, `access_log_bytes` and `phase_table_published` are facts that the harness reads after the run. Each one is empty when the harness cannot read it.
- A row does not hold the time of an eviction decision or the blocks that the server stored into the tier. These are in the statistics file of the policy and in the access log, in the raw folder.
- The harness refuses the oracle order and the reserve order by name. Five more things have no option: one agent alone, another tier size, another model, a longer context window, and a stale phase table. They cannot run.

#### The offline reference for cache misses

After the runs of an experiment, one command compares the cache misses of each call with an offline reference. It reads the results files of those runs and their access logs. It starts no server.

```bash
python3 -m benchmarks.kv_reference results/runs/E11b/*.csv --access-logs raw/access --out results/kv_reference/E11b/kv_reference.csv --block-tokens 256
```

- The first arguments are the results files of the fleet harness. One row is one call.
- `--access-logs DIR` is the folder that `--access-log-dir` named. The command looks for the logs at each depth below it. You can give the option more than one time.
- `--out FILE` is the CSV file. Put it at `results/kv_reference/<experiment id>/kv_reference.csv`: beside `results/runs/`, and not below it. The analysis build reads each `.csv` file below `results/runs/` as rows of runs.
- The command writes the file whole or not at all. On an error it prints `kv_reference: <reason>; nothing was written` and ends with exit code 2.
- `--block-tokens N` is the number of tokens in one block of the server. Without it, the column `gap_tokens` is empty.

The file has one line for each call. Join it to the rows on `run_id`. Read the column `status` first:

| `status` | Meaning |
|---|---|
| `ok` | The command replayed the log. Only this value has counts. |
| `no_operation` | The log is whole and holds no request for a block of the CPU tier. `refs` is 0: a real zero. |
| `stock_level` | The eviction level is `lru` or `arc`. The server's own class writes no access log. |
| `no_kv_tier` | The eviction level is `none`. |
| `no_access_log_in_row` | The row of a plugin level names no log. |
| `log_not_found`, `log_found_twice` | No file, or more than one file, of that name is below the folders. |
| `no_side_file` | The log is there and its `.aux.jsonl` file is not. |
| `empty_log` | The log has no line. |
| `several_segments` | The log holds more than one server start. |
| `level_differs` | The start line of the log names another level than the row. |
| `mixed_block_sizes` | The blocks of the log differ in size. |
| `unreadable_log` | A line is not JSON, or the log and its side file do not fit. The column `note` has the reason. |

Each value but `ok` and `no_operation` means "no number". With `ok`, `live_misses` is the count of the order that ran and `reference_misses` is the count of the reference. `gap_blocks` is the first minus the second.

What the numbers are, and are not:

- The reference is the smallest count of misses for the one recorded sequence of requests. It is a count in blocks.
- It is not a bound for another run, because another order changes the sequence. It says nothing about time.
- `live_misses` is an upper count of reads from the drive.
- A stock level has no count. Thus the `lru` cells have no gap, and the `lru_logged` cells are the LRU order with a log.

### Fleet files and their short twins

A fleet file lists every agent of a run and every LLM call of each agent. [benchmarks/trace_replay/README.md](benchmarks/trace_replay/README.md) has the steps that get the public trace and make fleet files from it. `benchmarks/trace_replay/fleets.manifest` has one line for each fleet file that an experiment needs. `benchmarks/trace_replay/fleets.built` is the tracked table of the built files, with the id and the SHA-256 of each one.

```bash
python3 -m benchmarks.trace_replay.fleets --manifest benchmarks/trace_replay/fleets.manifest --data "$DATA-slim" --out-dir "$OUT" --verify benchmarks/trace_replay/fleets.built --check-only
```

- With `--check-only` the command checks the manifest and the pools and builds nothing. Without it, the command writes `OUT/<workload_id>.json` for each line. `--verify` compares the build with the tracked table.
- `DATA-slim` is the folder of the trace data, and `OUT` is a folder that exists outside the repository.

A replay sends each call with `max_tokens` set to the `output_tokens` of the file. Thus the output tokens of a file say how long a run against a real server can last. This command prints what fleet files ask of a server:

```bash
python3 -m benchmarks.trace_replay.demand "$OUT"/ghcp-n48-s42-*.json
```

It prints one line for each file. The line has the calls, the output tokens and the prompt tokens that are not cached. It also has the calls for each agent, the agents with fewer than three calls, and the active count.

A short twin is a fleet file for a cell that must be short:

- A manifest line with the word `calls=<m>` is the twin of the same line without the word. Each agent keeps its first m calls, or all of its calls if it has fewer.
- The sessions, the arrivals, the idle factor, the horizon and the selection seed are those of the long file. The id of the twin has `m<m>` after the horizon.
- The rule for m: take the largest m at which each file of a family asks for at most 150,000 output tokens. A family has the files of the seeds 42 to 46. The rule gives 9 for the 48-agent capped files, 16 for the 48-agent fit files and 9 for the 48-agent files of idle factor 10.
- The word `draw=<horizon_s>` makes a file with a shorter horizon. The manifest has two such files of seed 42. They are for tests of the pipeline only, and no experiment uses them.

### The fleet harness with microVM sandboxes

The fleet harness can replay a fleet file with one Firecracker microVM for each agent. A stand-in for the LLM server answers each call after the time that the fleet file gives, so this run needs KVM and no GPU.

```bash
COPACK_FC_CONFIG=<overlay file> python3 -m benchmarks.messy_real_world_stress --base-url http://127.0.0.1:8000 --mode delta --sandbox-runtime firecracker --evict none --sched fcfs --no-io-gate --admit-order none --sandbox-ram-mb 131072 --seed 42 --fleet-file <fleet file> --run-record raw/ref/run_record.txt --out-csv results/runs/DRY/map.csv --preflight
```

- With `--preflight` the harness makes each check that can stop the cell and then exits. It prints one line that starts with `PREFLIGHT OK:` and exits with 0, or it prints one line with the cause and exits with 2. It needs no LLM server and makes nothing. With `--dry-run` it prints the cell and the common columns of the row.
- On a host with no KVM, the check of the runtime `firecracker` stops at `/dev/kvm`. Put `mock` in the place of `firecracker` to check the other parts of the line.
- `--base-url` is the root of the server, with no `/v1` at its end. The harness adds `/v1/completions`, `/version` and `/metrics`. With `/v1` in the option, each LLM call gets HTTP 404.
- `--sandbox-ram-mb` is the memory cap of the sandboxes in MiB.
- `--run-record FILE` gets the names of the things that each step makes. The clean-up after a killed run reads it.

**The sandbox mode.** `COPACK_FC_CONFIG` names a JSON file, the overlay of the cell. Its key `sandbox_mode` names the mode, for example `{"sandbox_mode": "copack"}`.

| `sandbox_mode` | The overlay must also have | What the runtime does |
|---|---|---|
| `dram` | no `swap_max_mb`, or 0 | The reference. Each microVM stays live, with no swap. |
| `copack` | no `swap_max_mb`, or 0 | It freezes idle microVMs to disk. Admission holds a wake while the cap has no room. |
| `swap_plain` | `swap_max_mb` above 0 | Each microVM stays live. The kernel swaps under the cap. |
| `swap_tuned` | `swap_max_mb` above 0, and `tuned_setting` | `swap_plain` with one tuned setting of the host, for example `"tuned_setting": "all"`. |
| `swap_agent` | `swap_max_mb` above 0 | One cgroup for each microVM. A turn end marks the microVM idle, and a pressure watch reclaims. |
| `swap_agent_turn_end` | `swap_max_mb` above 0 | One cgroup for each microVM. It reclaims from the microVM at each turn end. |

The runtime refuses an overlay whose swap size contradicts its mode.

**The steps of one cell.** One stand-in serves one harness line. A second line on the same stand-in fails.

1. Check the fleet file: `python3 -m benchmarks.fleet_llm_standin --fleet-file <fleet file> --check`.
2. Start the stand-in on that file: the same command with `--port 8000` and `--log-file <log>` in the place of `--check`.
3. Run the harness line.
4. Stop the stand-in and keep its exit code. Then get the verdict: `python3 -m benchmarks.fleet_run_verdict --standin-log <log> --standin-exit <code> --open-turns <open_turns of the row>`. Exit code 0 is a clean run. A verdict that is not clean makes the line void.
5. After a time-out or a kill of the harness, run `python3 -m benchmarks.fc_host_guard cleanup --record <record file> --parent <parent cgroup> --work-root <work folder>`, and then `python3 -m benchmarks.fc_host_guard host-check`. The harness has no signal handler, so a killed run leaves its microVMs and cgroups.

**The reference and the budgets.** Run the reference (`dram`) first, with a cap above the peak of the fleet. Then this command prints the caps of the other cells, 50% and 20% of the peak of the reference:

```bash
python3 -m benchmarks.fleet_budgets --results results/runs/DRY/map.csv --workload-sha <first 16 hex digits of the fleet file's SHA-256>
```

It exits with 2 when the file does not have one clean reference row for that fleet file. Run it only after a clean verdict of the reference, and only when `completed_turns` of the reference row is above 0.

**What a row must show before it counts:**

- Read the row, and not the exit code. The harness ends with code 1 only for `harness_error`. A row with `oom_kill` ends with code 0.
- In each row with `errors` 0, `completed_turns` plus `open_turns` plus `unstarted_turns` is equal to the number of calls in the fleet file. `open_turns` is at least the `marked_calls` of the file.
- The reference row has `end_cause` `target_reached`, 0 errors, 0 OOM kills, `admit_waits` 0 and a peak below its cap.
- A row of `copack` has `freezes` and `restores` above 0 when its cap is below the peak of the reference.
- A row of `swap_agent` has `aswap_turn_idle` above 0, and a row of `swap_agent_turn_end` has `aswap_reclaim_writes` above 0. Each has `aswap_swap_out_kib` and `aswap_readback_kib` above 0. Each has 0 in `aswap_reclaim_refused`, `aswap_void`, `aswap_pressure_errors`, `aswap_remove_refused` and `idle_signal_errors`. The output of the step has the line `Child cgroups of the sandbox cgroup that stayed: 0`. The `end_cause` of the row does not cover these.
- A row of `swap_tuned` has `tuned_applied` 1.
- The column `server` says `llm_standin` for a run on the stand-in.
- A `makespan_s` above the horizon of the fleet file is not a fault.

**What the tuned mode does not do.** For `swap_tuned`, the runtime writes `memory.high` of the cell before the setting and writes the old value back after the cell. It does not do these things, so you must do them:

- It makes no swap area and chooses no drive. `--preflight` checks only that a swap area is active. The settings `swapdrive` and `all` need the swap on another drive than the data of the cell.
- It does not get root. Start the cell as root.
- It does not put the host's values back after a killed cell. Run `python3 -m benchmarks.host_tuning restore` before and after each harness line, and run one harness on a host at a time.

### Real agents in microVMs on one host

| Script | What it does |
|---|---|
| `scripts/run_fc_colo_pathfinder.sh` | It puts microVM sandboxes and a `vLLM` server on one host, in one parent cgroup, for each fleet size of a list. |
| `scripts/run_one_host.py`, with the overlays `scripts/one_host/*.json` | It runs a whole set of cells on one GPU, one server and one drive, one cell at a time. Each cell is one call of the script above with one fleet size. An overlay holds the sandbox settings of one kind of cell. |

`scripts/run_fc_colo_pathfinder.sh` needs KVM, a GPU, `sudo` and both setups. With `COPACK_DRY_RUN=1` it makes its checks and then prints each command of the run with `DRY:` at its start. Its checks read the virtual environment under `/mnt/nvme` and call `sudo`. Thus this dry run works only on a host after both setups. The header of the script gives its command line.

`scripts/run_one_host.py` first makes each check, then runs a ramp of small fleets, then runs the cells seed by seed. Its `--help` lists the options, and the header of the script gives the order of a run. Its dry run needs no set-up host:

```bash
python3 scripts/run_one_host.py --dry-run --made-up-rows tests/data/one_host_made_up_rows.csv --harness replay --fleet-dir <folder of built fleet files> --workload-id ghcp-n48-s42-0601T1400w120f60h600m9 --seeds 42 --instance-type g7.metal
```

- With `--dry-run` the script prints each check, each call and each value that it computes. It starts nothing.
- Read the lines that start with `CHECK THAT A REAL RUN WOULD FAIL`. The exit code of a dry run does not say that a real run would pass.
- `--fleet-dir` is the folder of your built fleet files ([Fleet files and their short twins](#fleet-files-and-their-short-twins)). `--workload-id` names one fleet file for each seed.
- A real run needs KVM, a GPU, `sudo` and both setups.

### The analysis build

```bash
python3 -m analysis --results results --out OUT --config analysis/contrasts.json --experiment-ids plan/experiment-ids.csv
```

- `OUT` is a new folder. `make analysis` runs the same command with the folder `analysis/out`, which git ignores.
- The build reads the recorded files in `results/` and the rows of new runs under `results/runs/<experiment id>/`.
- It writes `numbers.tex` (one macro for each number), `build_report.txt`, `stop_rule.csv` and `figures/`.
- On this tree, which has no row under `results/runs/`, the build ends with exit code 0. It writes the macros of the recorded results, and its report lists each planned cell that has no row.

Three more commands build numbers from files that the build above does not read:

```bash
python3 -m analysis.pilots --results results --out <folder>
python3 -m analysis.earlier --results results --out <folder>
python3 -m analysis.simstudy --results results --out <folder>
```

- The first reads the result files of the pilots in `results/aws-pilots/`. It writes `numbers_pilots.tex` (the macros) and `numbers_pilots.csv`. For each macro, the CSV file names the file, the rows, the column and the formula.
- The second computes the numbers of the recorded `v0.0.1` runs again, from the files at the top of `results/`. It writes `numbers_earlier.csv` and `earlier_rows.tex`.
- Each of these two commands stops with exit code 2 when a value that it needs is not there. Neither one writes into `results/`.
- The third reads `results/kv-sim-study46/rows.csv`, the rows of the simulator's study. It writes `numbers_sim.tex` (the macros) and `numbers_sim.csv`. For each macro, the CSV file names the rows that it reads and its formula. The head of `analysis/simstudy.py` defines the two measures of the study.

Two words in the comments of the analysis code name documents of the authors that are not in this repository:

- "The plan" is the experiment plan. It names each experiment, its cells, its seeds and its stop rule. `plan/experiment-ids.csv` has the id, the name, the section and the title of each planned experiment, and `analysis/contrasts.json` has the planned cells that the build reads.
- "Contract" with a number is a section of the interface contracts between the harnesses and the analysis. Contract 1 is the fleet file, contract 2 the results row, and contract 3 the block access log. Contract 4 is the switches of a run, contract 5 the number macros, and contract 6 the ids of the claims.

### The paper

`paper/` holds the earlier technical report, of `v0.0.1`. Section 5 of the [Replication Guide](docs/REPLICATION_GUIDE.md) has its two build commands, `make figures` and `make pdf`. The analysis build computes the recorded numbers of that report again. `analysis/reference/audit_rows.json` lists the result: 6 numbers of `paper/main.tex` differ from the value that the build computes, and 18 have no source in the result files.

`paper-ieee/` holds the paper in the IEEE conference class. Its build needs Docker and `python3`. Run it in that folder, with the numbers file of the analysis build:

```bash
NUMBERS=<path>/numbers.tex ./build.sh icdcs
```

- With `NUMBERS`, each table and sentence that has a number of a run reads its macro from the file. Without it, the paper prints working numbers and placeholders such as `[n]`.
- A planned cell that did not run has the value `NOTRUN` in the numbers file. That value stops no build and does not print as a number.
- [paper-ieee/BUILD.md](paper-ieee/BUILD.md) has the details of the build. It describes the image, the variants and switches, and how the build takes its numbers. It also says what the paper prints for a cell that did not run, and what the build checks at its end.

## The provenance columns of a row

Each new row starts with the same 30 columns. `copack_agents/provenance.py` builds them and gives them to the leak rule before a server or a fleet starts.

| Column | Meaning |
|---|---|
| `schema` | The version of the row format, `copack-results/1`. |
| `run_id` | A new id for each run. |
| `experiment_id` | `DRY`, `OLD` or the planned id. The analysis drops `DRY` rows. |
| `harness`, `harness_version` | The harness that wrote the row, and the version of the package. |
| `commit` | The commit id of the code that ran. It comes from git, or from `COPACK_COMMIT` in a tree with no `.git`. |
| `dirty`, `patch_sha` | `dirty` is 1 when the tree differed from its commit. `patch_sha` is then the first 16 hex digits of the SHA-256 of that diff. For a clean tree, `dirty` is 0 and `patch_sha` is empty. |
| `server`, `server_version`, `fc_version`, `model` | The LLM server and its version, the Firecracker version, and the model id. |
| `host_class`, `instance_type`, `gpu_class` | The labels that the operator or the run script set. |
| `kernel` | The kernel release of the host, spelled as a version. |
| `seed`, `hash_seed` | The seed of the run, and `PYTHONHASHSEED`. |
| `start_utc` | The start of the run in UTC. |
| `evict`, `sched`, `io_gate`, `admit_order`, `sandbox_runtime`, `offload`, `enforce_eager`, `fleet_n` | The factors of the cell. |
| `workload_id`, `workload_sha` | The name of the workload, and the hash of its fleet file. `workload_sha` is empty for a run with no fleet file. |
| `cell_extra` | More settings of the cell as `name=value` pairs. `block` is the number of the machine within the experiment. It pairs runs and is not a factor of the cell. |

A run with a planned id stops when a code file is not tracked by git. Such a row could not name its code.

The `commit` of a row from a kit can be a commit that is not in the history of this repository. [docs/kits.md](docs/kits.md) ties each kit to its commit and to the hash of its tree, and tells you how to check a tree against that hash.

The same holds for the rows of a result folder. This table gives the commit that the rows of each such folder name, and the tree hash of that commit:

| Result folder | Commit in its rows | Tree hash of that commit | In the history of this repository |
|---|---|---|---|
| `results/kv-sim-study46/` | `dfc33f410aac45b47b87e3c44ff95a38eb058139` | `fc3fac37365c1c0851895f339adce120ba34151f` | No |
| `results/aws-pilots/` | `df43d56833c6888fa08ed88415686c9242996a54` | `3451d13373d455dd0b1dabcf8a1f100634c13a3d` | Yes: the commit of `v0.0.1` |

`git rev-parse "<commit>^{tree}"` prints the tree hash of a commit that you have. You cannot get the tree of the simulator's rows from this repository, so that line of the table is the authors' record. The simulator's rows have `dirty` 0. The memory pilot ran its commit with a patch that is not in this repository ([What ran on a real host](#what-ran-on-a-real-host)).

---

## Current Limitations & Roadmap

1. **Static CPU KV Buffer in Stock `vLLM 0.35.0`:** `TieringOffloadingSpec` allocates one fixed `pin_memory=True` CPU buffer at startup. At `N = 96` (`70.1% → 28.7%` KV hits once live KV reaches `~15 GiB`), idle RAM in the sandbox cgroup cannot yet shift to CPU KV (`copack_agents/rebalancer.py` is currently an experimental, unwired prototype). Future goal: **elastic slab-based KV ↔ sandbox RAM swapping** (`128–256 MiB` slabs).
2. **Engine & OS Coupling:** `v0.0.1` is Linux-only (`cgroup v2`, `/dev/kvm`, `userfaultfd`, 4 KiB pages) and binds tightly to `vLLM 0.35.0`'s internal `LRUCachePolicy` hooks (`_iter_evictable`, `_unindex`). Next engineering milestone: clean `SandboxBackend` and `InferenceEngineAdapter` abstractions + OpenAI-compatible proxy server.
3. **Separate KVM and L4 Hosts & Open Single-Factor Ablations:** GCP's L4 VMs lack nested `/dev/kvm`, so Firecracker and live GPU runs used separate instances; follow-up runs on combined bare-metal Linux+GPU hardware will also add `LRU + vft` and `auto_belady + FCFS` single-factor ablations.

### What ran on a real host

- **Real hosts:** the recorded runs of `v0.0.1`. Their files are in `results/` and `results/archive/`. They ran on GCP, with the KVM runs and the GPU runs on separate VMs.
- **Pilots on AWS:** five pilots ran on 18 and 19 December 2026 (UTC). Their result files are in `results/aws-pilots/`, and the `README.md` of that folder says what each file is.
  - The swap baseline, the limits on open files, and CoPack's runs of 1,024 and 2,048 microVMs, on three `c5d.metal` machines.
  - 64 and 256 microVMs alone and beside a `vLLM` server on one `g4dn.metal` host. The server ran its own LRU order, not the plugin.
  - The reload of offloaded KV against a prefill, on `g6.8xlarge`.
  - A hole punched into the CPU tier of a running `vLLM` server, on `g6.8xlarge` and `g7.2xlarge`.
  - Suspend and resume of AWS Lambda MicroVMs. These rows name no host type and no commit.

  Each row that names a commit names `df43d56`, the commit of `v0.0.1`. The memory pilot ran the density harness of that commit with a patch. `kvm_cells.csv` has the SHA-256 of the patch, and the patch is not in this repository. A value of a pilot comes from one to three runs and has no interval. The rows of the pilots are not rows of a planned experiment. They have no experiment id, they are not under `results/runs/`, and the analysis build does not read them.
- **A simulator:** the rows of `results/kv-sim-study46/` are from the KV-cache simulator. It has no GPU and reads nothing from a drive, so a count of its misses supports no claim on time.
- **A development machine only:** the code that came after `v0.0.1`. Up to this commit, that code ran on a development machine in four places:
  - The test suite, with mock and stub runtimes.
  - The analysis commands that build number files from the tracked results: `python3 -m analysis`, `python3 -m analysis.pilots` and `python3 -m analysis.simstudy`.
  - The build of `paper-ieee/`, which runs the last two of these commands itself.
  - One rerun of the simulator's study, with the command of `results/kv-sim-study46/README.md`. It gave 5,520 rows. They are equal to the tracked rows in each column but `commit`.

  That code did not run with a real microVM, a real LLM server, a GPU, real cgroup files or root. No kit ran.
- That code includes these parts: the admission reserve, the crash-safe freeze, and the modes of the memory harness. It includes the checks and dry runs of the run scripts, and the drive checks of the setup scripts. It also includes the KV-cache simulator, the trace replay, the analysis build, the common columns and the leak rule. It includes the fleet harness with microVM sandboxes and its stand-in, the two wake drivers and the offline reference.
- No run script ran as a whole at this commit, and `scripts/run_one_host.py` is one of them. The setup scripts did not run in their real mode at this commit. Their drive checks ran against recorded drive listings in the tests.
- This tree holds no row of a planned experiment: it has no folder `results/runs/`. [docs/kits.md](docs/kits.md) lists the kits and what each one's plan runs.
- The checks of this file ran with Python 3.12 on one Linux machine. The CI workflow also names Python 3.11.

## License

[Apache License 2.0](LICENSE)
