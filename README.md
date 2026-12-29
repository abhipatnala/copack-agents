# CoPack-Agents

[![CI](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml)
[![arXiv Paper 1](https://img.shields.io/badge/arXiv-2612.35695-b31b1b.svg)](https://arxiv.org/abs/2612.35695)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**`copack-agents`** packs stateful AI agent sandboxes alongside a local LLM server (`vLLM 0.35.0`, SGLang, llama.cpp) when both share one tight physical RAM pool and local NVMe SSD — built for single-GPU Linux hosts and single-node unified-memory workstations (`TP = 1`: NVIDIA DGX Spark, AMD Strix Halo, Apple Silicon).

![Live NVIDIA DGX Spark RAM Breathing Trace (3 ↔ 17 GiB)](docs/assets/ram_breathing.gif)

*Reproducible live NVIDIA DGX Spark (`GB10`) trace ([`e3_m2m3_full_trace.csv`](results/paper2_dgx_spark/traces/e3_m2m3_full_trace.csv)): inside one fixed `20 GiB` elastic host pool, RAM shifts bidirectionally between `3 ↔ 17 GiB` across an LLM wave, an 80-sandbox burst, and a second LLM wave with `0` conservation violations and `0` OOMs. Regenerate with `python3 scripts/make_breathing_gif.py`.*

## Try It in 60 Seconds (No GPU, No vLLM, No Root)

Run the stdlib-only local simulation on any macOS or Linux laptop — it exercises the real `ElasticSlabPool` (`mmap`/`munmap`), `BudgetSHM` two-phase conservation, `ElasticMemoryOrchestrator`, `PhaseMapSHM`, and proactive `PHASE_CLOSED` slab reaping through a 3-wave workload (local simulation with real `mmap`/`munmap`; no GPU/LLM):

```bash
git clone https://github.com/abhipatnala/copack-agents.git
cd copack-agents
python3 -m copack_agents.demo          # ~34 s full 3-wave breathing demo (or --fast for ~10 s)
# or after `pip install --no-deps -e .`:
copack-agents demo --fast
```

> **Papers & Datasets**
> - **Paper 1 (`v0.0.1`, *CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents*):** [arXiv:2612.35695](https://arxiv.org/abs/2612.35695) &middot; [paper-v0.0.1/main.pdf](paper-v0.0.1/main.pdf) ([LaTeX](paper-v0.0.1/main.tex) | [GCP results](results/))
> - **Paper 2 (`v0.0.2`, *Elastic Unified-Memory Co-Packing*):** [paper2/main.pdf](paper2/main.pdf) ([LaTeX](paper2/main.tex) | [BibTeX](paper2/references.bib) | [DGX Spark dataset](results/paper2_dgx_spark/))
> - **IEEE *Freeze and Exit* manuscript & pilots:** [paper/main.pdf](paper/main.pdf) ([LaTeX](paper/main.tex) | [arXiv bundle](paper/arxiv/main.tex) | [pilot logs](results/aws-pilots/))
> - **Guides:** [Replication Guide](docs/REPLICATION_GUIDE.md) &middot; [Kits and their code versions](docs/kits.md)

---

## What Changed from `v0.0.1` → `v0.0.2`

| Dimension | `v0.0.1` (Paper 1, [arXiv:2612.35695](https://arxiv.org/abs/2612.35695)) | `v0.0.2` (Paper 2: *Elastic Unified-Memory Co-Packing*) |
|---|---|---|
| **Host RAM boundary** | Static RAM split between Firecracker/delta sandboxes and `vLLM`'s startup-pinned CPU KV tier | **Bidirectional elastic shared pool:** `BudgetSHM` v2 seqlock + `ElasticMemoryOrchestrator` two-phase shrink-before-grow protocol + `ElasticSlabPool` (`mmap`/`munmap` slabs) + `effective_working_bytes` stripping dead cgroup v2 `inactive_file` |
| **KV eviction & NVMe tier** | Single-tier `auto_belady` over write-through `fs` tier | **Tier-specialized hierarchy:** `COPACK_TIER1_POLICY_MODE=low_queue` on the small Tier-1 DMA gateway (fixes Two-Tier Policy Inversion), workload-adaptive `auto_belady_v2` + QoS classes on Tier-2, proactive `PHASE_CLOSED` slab reaping + sparse compaction, and write-on-evict `ExclusiveDiskSpillStore` (`POSIX_FADV_DONTNEED` default on Linux) |
| **Request pacing (`QueuePacingGate`)** | Removed active-agent SLA concurrency cap so CoPack never caps running agents; static deadline key (`vft`) only | **Zero active-agent cap** (all `N` agent sandboxes remain live/running concurrently). Adds `QueuePacingGate` (smooth WFQ pacing on in-flight *LLM HTTP calls* only, with reserved `HIGH` QoS lanes + `BATCH` wait-credit aging) to prevent `192–512` simultaneous prefills from swamping `vLLM`'s internal queue; also benchmarked against pure unpaced elastic RAM (`--pacing-max-inflight 0`) |
| **Models & inference engines** | `vLLM 0.35.0` text-only coding agents (`Qwen2.5-Coder-7B` / `14B-AWQ`) | Engine-agnostic `copackd` OpenAI reverse proxy, multimodal VLM prompt/image token estimator, and `VLLMAdapter` / `SGLangAdapter` / `LlamaCppAdapter` / `GenericOpenAIAdapter` (`TP = 1` unified-memory workstations) |
| **Hardware validation** | **GCP (`n2-standard-32` Firecracker KVM density + `g2-standard-8`/`12` NVIDIA L4 24 GiB live `vLLM` co-location)** | Live **NVIDIA DGX Spark (`GB10`, 121 GiB unified memory, `0 B` swap)** across `7B` FP8, `32B` FP8, `7B` VLM, `N = 32..512`, and open-loop Poisson steady state |

---

## Observed Improvements in Paper 2 (Live NVIDIA DGX Spark `GB10`)

Every row compares **strictly matched total host RAM pools** (sandbox cgroup `memory.max` + Tier-1 CPU + Tier-2 Elastic DRAM) on live `vllm/vllm-openai:v0.35.0` ([`results/paper2_dgx_spark/`](results/paper2_dgx_spark/)).

| Experiment | Matched Host Pool | Baseline | CoPack `v0.0.2` (`Elastic`) | Observed Improvement & Honest Trade-Off |
|---|---|---|---|---|
| **E1: Mixed fleet (`N = 192`, `7B` FP8)** | `24.0 GiB` | `Stock vLLM`: `549.6 s` makespan, `20.5 / 80.4 s` Eng TTFT, `83.8 s` `HIGH` p95, `105.1 / 42.3 GiB` `dm-2` R/W | `585.3 s` makespan, `1.73 / 10.84 s` Eng TTFT, `7.91 s` `HIGH` p95, `8.30 / 27.44 GiB` `dm-2` R/W (`47` slabs reaped) | **-92.1% NVMe reads, -35.1% writes, 10.6× lower `HIGH` p95.** Trade-off: `+6.5%` makespan (Tier-1↔Tier-2 copy tax); paced `User TTFT p95` `93.8 s` vs. Stock's `80.4 s` |
| **E2: Single-factor ablation (`N = 192`)** | `24.0 GiB` | `Elastic-Basic` (`R0`, unpaced, inclusive `fs`): `26.0 / 47.9 GiB` R/W, `252.1 s` `BATCH` p95, `32` shifts | `R3` (unpaced + Reap + ExclSpill + PropStep): `7.7 / 12.5 GiB` R/W, `9` shifts; `R5` (+WFQ Pacing): `111.7 s` `BATCH` p95 | Exclusive spill cuts writes **-71.0%** (`R1→R2`); proportional steps cut resizes **3.6×**; WFQ aging cuts `BATCH` p95 **-64.3%** vs. unaged pacing (`R4→R5`) |
| **E3: 3-wave phase shift (`56 → 80 SB → 56`)** | `24.0 GiB` | `Static 50/50`: `369.2 s`, `75.6 / 41.1 GiB` R/W, `57.1%` KV hit, fixed `12 / 8 GiB` | `338.3 s` (`-8.4%`), `0.53 / 5.82 GiB` R/W, `63.2%` KV hit, `3 ↔ 17 GiB` elastic swing (`112` slabs freed, `0` violations) | **-99.3% NVMe reads, -85.8% writes, 5.1× / 7.7× lower W1 / W3 engine TTFT p50**, full bidirectional RAM breathing with `0` OOMs |
| **E4a: Frontier `Qwen2.5-32B-FP8` (`N = 64`)** | `32.0 GiB` | `Stock vLLM`: `1,585.8 s`, `254.8 s` `HIGH` p95, `262.9 / 53.9 GiB` R/W; `Static 50/50`: **`13/64` timeouts**, `996.1 GiB` reads | **`64/64` (`0` errors)**, `1,765.4 s`, `38.6 s` `HIGH` p95, `6.17 / 39.72 GiB` R/W (`65 × 512 MiB` slabs freed) | **-97.7% NVMe reads, -26.3% writes, 6.6× lower `HIGH` p95** vs. Stock; eliminates Static 50/50's `20.3%` failure cliff. Trade-off: `+11.3%` makespan vs. Stock |
| **E4b: Multimodal `Qwen2.5-VL-7B` (`copackd`, `88` agents)** | `20.0 GiB` KV | `Direct vLLM`: `52.8 s`, `32.5 / 33.5 s` `HIGH` p50/p95, `0` slabs reaped | `61.8 s`, `1.05 / 1.32 s` `HIGH` p50/p95, `88/88` TTL-closed, `128` VLM chunks / `7` slabs reaped | **31.0× / 25.4× lower `HIGH` p50/p95** with zero client changes. Trade-off: `+17%` makespan and higher `GUI`/`API` p50 under `max_inflight=16` |
| **E5a: Open-loop Poisson (`N = 256`, `0.5/s`)** | `32.0 GiB` | `Stock vLLM`: `735.9 s`, `7.37 s` `HIGH` p95, `4.13 / 51.14 GiB` R/W | `755.3 s`, `3.22 s` `HIGH` p95, `5.69 s` `NORMAL` p95, `0.96 / 2.83 GiB` R/W (`0` spills, `103` slabs reaped) | **-76.8% NVMe reads, -94.5% writes, 2.3× lower `HIGH` p95, -25.1% `NORMAL` p95** (`+2.6%` makespan, `BATCH` p95 `37.3 s`) |
| **E5b: High-density `N = 512` (`66.3 GiB` nominal SB)** | `48.0 GiB` | `Static 50/50`: **`509/512` failed (`99.4%` failure)**, `92.8 s` `HIGH` p95 | **`512/512` (`100%` verified, `0` errors)**, `34.1 s` `HIGH` p95, `37.1 / 12.1 GiB` R/W (`202` slabs reaped) | **Survives `N = 512` with `0` errors where Static 50/50 collapses**, `2.7×` lower `HIGH` p95 |

> **Honest Trade-Offs & Confounder Fixes:**
> 1. **Tier-1↔Tier-2 copy tax:** Out-of-tree elasticity behind `vLLM 0.35.0`'s startup-pinned Tier-1 buffer adds CPU↔CPU `memcpy` overhead (`+2.6%` to `+11.3%` makespan vs. Stock in `E1`/`E4a`/`E5a`); removing it requires an in-tree elastic CPU allocator in `vLLM`.
> 2. **Buffered spill page-cache disclosure & fix:** In the original `E1–E5` runs, `ExclusiveDiskSpillStore` used buffered POSIX file I/O (reporting both logical `spill_stats` `-83.3%` to `-90.8%` and physical `dm-2`). `v0.0.2` now enables `fdatasync` + `POSIX_FADV_DONTNEED` (`fadvise_dontneed=True`) by default on Linux so physical `dm-2` measurements cannot be masked by the OS page cache.
> 3. **Real-SLO 60 s Density Verification (`spark-63a7`, `fadvise_dontneed=True`, unified 60 s deadline including gate wait):** In our live matched `32.0 GiB` closed-wave sweep (`N = 32, 64, 96`), `copack_v2_elastic` cut **real physical `dm-2` SSD writes by `91.8%–93.7%`** (`0.54–1.00 GiB` vs. `6.50–15.90 GiB` Stock) with `fadvise_dontneed=True`, passed `HIGH <= 5 s` (`1.58 s` vs. Stock's `11.0 s`), and hit the fastest `N = 64` makespan (`202.9 s`, `64/64` zero-error vs. Stock's `63/64`); all 4 configs hit the single-GPU compute wall at `N = 96` (`t = 0` burst). Open-loop Poisson (`λ = 0.5..2.0/s`) and pure unpaced elastic (`copack_v2_elastic_unpaced`, `--pacing-max-inflight 0`) results are being appended in `scripts/run_density_sweep_spark.sh`.

---

## *Freeze and Exit* Manuscript Overview (`paper/`)

In addition to `v0.0.1` ([arXiv:2612.35695](https://arxiv.org/abs/2612.35695), [paper-v0.0.1/main.pdf](paper-v0.0.1/main.pdf)) and `v0.0.2` ([paper2/main.pdf](paper2/main.pdf)), this repository also contains the code and pilot data of the *Freeze and Exit: Parking Idle Agent MicroVMs Beside a Local LLM Server* manuscript ([paper/main.pdf](paper/main.pdf)). That paper asks where the plain way to pack idle agent sandboxes on a Linux host stops, and why more swap stops helping.

The plain way keeps each Firecracker microVM alive and lets Linux swap its memory out. The answer is a floor of host-kernel memory that swap leaves in RAM for each live VM: the memory limit divided by that memory is where swap stops adding VMs. A short check of `16` VMs, made before the runs at the paper's setting, put that stop at `1,566` live VMs, and the runs with enough swap then stopped at `1,568` to `1,584` ([part 1 of the results](#1-idle-microvms-under-swap-the-kernel-memory-floor-c5dmetal)). Then the paper describes CoPack, which *freezes* an idle microVM: it ends the VM process and keeps the pages that the guest wrote as a delta over one base image. One run created `2,048` sandboxes, its target and not a limit that it found: `95` live and `1,953` frozen. The VM process ends before the new pages are committed, and the paper says what a failure or a crash then loses ([part 2](#2-the-freeze-under-the-same-limit-c5dmetal)). A table of agent phases connects the sandboxes to the KV cache of the LLM server. Its measurements are pilots on AWS and a study in a simulator ([Results](#results-pilots-on-aws-and-a-simulator)).

The code combines a zero-swap Firecracker microVM memory coordinator, four small C11 memory/paging helpers, a lock-free shared-memory phase table, an out-of-tree `vLLM 0.35.0` KV-cache eviction plugin, a deadline key for `vLLM`'s request queue (label `vft` in code and result rows), and (in `v0.0.2`) elastic `mmap`/`munmap` Tier-2 KV slabs, `BudgetSHM` two-phase memory conservation, smooth WFQ `QueuePacingGate`, and the `copackd` OpenAI proxy. The package version is `0.0.2`.

This file has two parts. The first part is the design, the results and the [Quickstart](#quickstart). The second part starts at [Checks](#checks). It tells you how to check the tree, set up a host, start each kind of run and read a result row. [What ran on a real host](#what-ran-on-a-real-host) gives the limits of the second part.

## What is in each folder

| Folder | Content |
|---|---|
| `copack_agents/` | The library: the memory coordinator, the admission budget, the phase table, the `vLLM` eviction plugin, the deadline key, the I/O gate. It also holds the two modules that every results writer uses: `provenance.py` (the common columns of a row) and `leak_check.py` (the leak rule). |
| `csrc/` | The four C11 helpers. `make build` puts them in `bin/`. |
| `benchmarks/` | The harnesses that write result rows: memory density, the `vLLM` buffer sweep, the agent fleet, real agents in microVMs, and a KV-cache simulator. `benchmarks/trace_replay/` makes fleet files from public agent traces and has its own README. |
| `scripts/` | Host setup, guest image builds and run scripts. `scripts/archive/` holds scripts of earlier versions. |
| `analysis/` | The build that turns result rows into number macros (`numbers.tex`), a report and figures. `analysis/contrasts.json` is its config. |
| `plan/` | `experiment-ids.csv`: the 34 planned experiment ids (`E01` and so on) with their names. |
| `results/` | The recorded result files of `v0.0.1`. `results/archive/` holds older runs. A new run writes under `results/runs/<experiment id>/`. |
| `results/aws-pilots/` | The result files of the pilots that ran on AWS on 18 and 19 December 2026 (UTC). Its own `README.md` says what each file is. |
| `results/kv-sim-study46/` | The rows of a study of the eviction order in the KV-cache simulator: 46 settings and 10 seeds. Each value is from a simulator, with no GPU and no drive. Its own `README.md` names the command that makes the rows. |
| `results/paper2_dgx_spark/` | Live NVIDIA DGX Spark (`E1`–`E5`) CSVs, traces, and elastic/policy JSON stats for Paper 2 (`v0.0.2`). |
| `paper/` | The paper in the IEEE conference class, with its own build script and `BUILD.md`. `main.pdf` is its arXiv form, with the appendices. |
| `paper2/` | Paper 2 (`v0.0.2`, Elastic Unified-Memory Co-Packing) LaTeX source, vector figure generator (`paper2/generate_figures.py`), figures, and compiled `paper2/main.pdf`. |
| `paper-v0.0.1/` | The earlier version of the paper: the technical report of `v0.0.1`, its figures and the scripts that build them. |
| `docs/` | The replication guide of the recorded runs, and the kits table. |
| `tests/` | The test suite. `tests/test_scheduler.py` holds the 27 scheduler tests of `v0.0.1`. |

---

## Problem Summary

Running stateful AI agents and a local LLM on one tight-RAM Linux host raises three problems in stock Linux and stock `vLLM 0.35.0`. The paper measures the first one on real hosts. For the other two it has one pilot, a simulator and a proof. Each number below is a pilot number: it comes from one run of a setting, or from a few, and it has no interval. [Results](#results-pilots-on-aws-and-a-simulator) has each number with its limits and its source.

1. **Swap leaves the host-kernel memory of each idle microVM in RAM.** Linux swap pages out anonymous guest memory. But an idle microVM stays alive as a host process, and its page tables, KVM structures and slab caches stayed in RAM in the pilots. On `c5d.metal`, each live idle VM held `3.22 MiB` of host-kernel memory (the mean of `13` baseline runs, for one guest size, untuned swap and a limit of `65,536` open files). In a cgroup v2 limit of `5,120 MiB`, the swap baseline stopped in one of two ways. In the `5` runs with `8`, `32` or `48 GiB` of swap, it stopped because swap was full. In the `7` runs with `64 GiB` of swap or more, the first OOM kill came with swap not full, at `1,568` to `1,584` live VMs. Kernel memory was then `98.7%` to `99.6%` of the limit. So swap does pack idle VMs, and more swap packs more of them, up to that floor. Before those runs, one setup check of `16` VMs with no swap gave `3.269 MiB` of kernel memory for each VM, and the limit divided by it put the floor at `1,566` live VMs. Two later checks on the other machines agree. That the prediction came before the runs rests on the authors' record of the pilot, which [`results/aws-pilots/kvm_prediction.csv`](results/aws-pilots/kvm_prediction.csv) copies. No outside clock holds its time.
2. **`vLLM` KV eviction is blind to agent state, and a small CPU staging buffer can make a reload slower than a prefill.** Default LRU eviction treats KV blocks from destroyed sandboxes the same as active turns. Separately, offload pays only where a reload of a prompt's KV is faster than a prefill from an empty cache. In the pilot on `g6.8xlarge` (one run for each cell), with a CPU tier of `2.0 GiB` the reloads of prompts of `16,384` and `24,576` tokens ran at `0.89×` and `0.93×` the speed of the prefill. With `6.0 GiB` they ran `4.50×` and `4.28×` faster. The pilot timed two tier sizes, with one reload at a time, so it gives no rule for the size of the buffer. An eviction order that reads the phase of the agent ran only in a simulator.
3. **A static priority puts no limit on how often later requests go ahead of an earlier one.** `vLLM`'s `--scheduling-policy priority` takes one priority integer for each request and never re-ages a queued request. With a key such as shortest prefill first, each later short request can go ahead of an earlier long one. For its deadline key, the paper proves a bound on this overtaking. It measures no effect of the key, and no run of the paper timed a request that such a queue delayed.

---

## System Overview

This part describes the code. [Results](#results-pilots-on-aws-and-a-simulator) says which parts of it the paper measures on a real host: the freeze is, and the phase table, the eviction order, the deadline key, the I/O gate and the disk-quota GC are not.

`copack-agents` targets these bottlenecks on Linux (`cgroup v2`, `userfaultfd`, `O_DIRECT`, `vLLM 0.35.0`) with zero external Python runtime dependencies, no turn-count hints, and no artificial concurrency caps:

- **Zero-swap dirty-page freeze/thaw (`copack_agents/fc_coordinator.py`, `csrc/`):** MicroVMs fork from one shared read-only golden snapshot with fresh guest entropy (`PUT /entropy`). Under memory pressure, the coordinator first pauses an idle VM and takes a diff snapshot: the VM state and the pages that the guest wrote since the last snapshot. Then it ends the VM process, which returns the guest memory and the page tables to the memory limit. The dirty pages stay in RAM until the merge commits them. In the pilots a frozen VM kept a small rest of kernel memory ([part 2 of the results](#2-the-freeze-under-the-same-limit-c5dmetal)). The merge writes only the changed 4 KiB dirty pages into sparse `mem.delta` via `merge_diff` (buffered `pwrite` + `fdatasync` + `POSIX_FADV_DONTNEED`, with a validated `.h128` golden-hash filter; `--direct` is opt-in). On restore, `uffd_daemon` faults back touched pages via `userfaultfd` and `O_DIRECT` (with optional 32 KiB clustering and hot-set prefetching).
- **RAM admission (`copack_agents/active_set.py`):** `SplitPhaseMemoryBudget` admits sandboxes only when `current + inflight + tool_burst + observed_VmRSS` stays within a Linux PSI-scaled cgroup v2 headroom cap. The paper calls this check an earlier form: it guards only sandboxes that are OS processes, and not microVMs. For a microVM, a wake or a first start waits until the memory in use and the reserves of the starts fit under a fixed share of the memory limit. That rule bounds how many VMs start at once, and not the memory of the VMs that run.
- **Lock-free phase table & `auto_belady` KV eviction (`copack_agents/phase_shm.py`, `copack_agents/vllm_phase_policy.py`):** A 256 KiB seqlock shared-memory table (`PhaseMapSHM`) publishes live agent phases (`CLOSED`, `IDLE`, `THINKING`, `ACTING`) to `vLLM`. `PHASE_CLOSED` is emitted strictly on `destroy_agent()` (and pruned from `SHARED` owner sets). The `vLLM` plugin computes quantized time-to-reuse estimates from observed queue-wait and tool-duration EWMAs. `auto_belady` is the label of this mode in code and result rows: the rule estimates the next request of an agent, not the next use of a block, and it makes no optimality claim. Two rules have a name here. `auto_belady` is the earlier form, which Appendix A of the paper gives in full. `phase_eta_v1` is the later level: it is the eviction order that the paper describes, and the one that ran in the simulator.
- **Deadline key (label `vft`) & per-agent `cache_salt` (`copack_agents/priority_proxy.py`):** Sets each request's `vLLM` priority integer once, at submission, to its arrival time in monotonic wall-clock milliseconds plus a size term capped at `20 s`, minus two bounded bonuses (`5 s` for a warm session, and a credit for earlier delays). `vLLM` then serves the earliest deadline first, and arrival cut-in inside its static priority queue is bounded to `50 s` at the default settings, a bound that limits who may go ahead, not how long a request waits, and that holds only when one helper stamps every request once. This is not a virtual finish time: it keeps no account of the service an agent has received, so it gives no fairness among agents. The helper also sets a 128-bit per-agent `HMAC-SHA256` `cache_salt`, which stops prefix reuse across agents: a mitigation, not an isolation boundary.
- **Shared NVMe coordination (`copack_agents/io_gate.py`, `copack_agents/nvme_kv_gc.py`):** A 64-byte shared-memory I/O gate delays the SSD writes of a freeze while a request waits for its first token. The merge waits up to 40 times 2.5 ms before each chunk of at most 2 MiB of one extent of the diff, so by the code a gate that stays busy can carry a scattered merge past its timeout and roll the freeze back (not run). `copack_agents/nvme_kv_gc.py` is an `st_mtime`-based disk-quota GC for the KV files on the NVMe drive. The paper does not describe this GC and measures nothing of it.

---

## Results: pilots on AWS and a simulator

These are the results of the paper ([paper/main.pdf](paper/main.pdf)). It measures two things: pilots that ran on AWS on 18 and 19 December 2026 (UTC), and a study of the eviction order in a simulator. Read each number below with these limits:

- **A pilot** is one run of a setting, or a few (one to three), with no seeds. A pilot number is the value of one run, or the range or the mean of a few runs. It has no interval. It shows that something ran, and not how large an effect is. Compare a number only with numbers from the same host type.
- **The simulator** has no GPU and reads nothing from a drive. A miss costs a fixed time, so its counts of misses support no claim on time.
- **No planned experiment ran.** [docs/kits.md](docs/kits.md) lists the kits of the planned evaluation on AWS, and each one is "built, not run". So that evaluation, with its seeds, is not in the paper.

The result files are in [`results/aws-pilots/`](results/aws-pilots/) and [`results/kv-sim-study46/`](results/kv-sim-study46/). [Where each number comes from](#where-each-number-comes-from) names the command and the macro of each number below.

### 1. Idle microVMs under swap: the kernel-memory floor (`c5d.metal`)

The baseline keeps each idle Firecracker microVM alive in one cgroup with a memory limit of `5,120 MiB`, and Linux swaps. The harness adds VMs until the first OOM kill. Swap is untuned, the limit on open files is `65,536`, and no `vLLM` server runs on this host.

| Swap (GiB) | Runs | Live VMs at the stop | Stopped by | Swap in use (GiB) | Kernel memory, share of the limit |
|---:|---:|---:|---|---:|---:|
| 0 | 1 | no kill at 96 started, a kill at 128 | no swap | 0.0 | 6.1% (at 96 VMs) |
| 8 | 1 | 304 | swap full | 7.6 | 19.1% |
| 32 | 3 | 896 to 904 | swap full | 31.9 | 56.4% to 56.6% |
| 48 | 1 | 1,280 | swap full | 47.7 | 80.6% |
| 64 | 3 | 1,576 to 1,584 | kernel memory | 60.0 | 99.2% to 99.6% |
| 96 | 3 | 1,576 to 1,584 | kernel memory | 59.9 to 60.0 | 99.2% to 99.6% |
| 128 | 1 | 1,568 | kernel memory | 59.7 | 98.7% |

- The cost model was written down before the runs at `65,536` open files, from one setup check of `16` VMs (`3.269 MiB` for each VM) and a swap term from runs at another limit. It put the floor at `1,566` live VMs and the swap in use there at `59.5 GiB`. The `7` stops were `1,568` to `1,584` with `59.7` to `60.0 GiB` in use. It put the stops with full swap at `1,286` (48 GiB, measured `1,280`), `898` (32 GiB, measured `896` to `904`) and `315` (8 GiB, measured `304`). The last two were known before from the earlier report. Its kernel memory at `4,096` open files, `2.80 MiB`, missed the measured `2.73 MiB`. With no swap it put the stop at `121`; that run is too short for the sampler, and the harness's rows put its stop between `96` and `128` started VMs. Section II of the paper has the table. An earlier estimate, from the kernel memory for each live VM in the earlier runs, had put the floor at `1,598` VMs with `60.9 GiB` of swap before the pilot, by the time of the authors' own working file. Every stop lies below it. The floor itself had shown first at `1,048,576` open files, in the runs that gave the swap term, so what was predicted is its count at `65,536`.
- Each live idle VM held `3.22 MiB` of host-kernel memory at the stop (`3.205` to `3.229 MiB` in the `13` runs of the table). In one run with `96 GiB` of swap, page tables are `2.25 MiB` of its `3.222 MiB`: the tables of the VM process and the second-stage tables of KVM.
- Part of the figure is a setting. Firecracker grows the descriptor table of its process to the limit on open files. Kernel memory for each live VM was `2.732 MiB` at a limit of `4,096` (one run, with no swap), `3.22 MiB` at `65,536` and `11.1 MiB` at `1,048,576`. At the largest limit, on another machine of the same type, the baseline stopped at `448` to `456` live VMs with swap not full (`5` runs with `32 GiB` of swap or more).
- Tuned swap has no result. `5` runs changed one or two swap settings: zswap, a soft memory limit, or both. None reached a stop. Each ended when the harness gave up, with `0` OOM kills.
- The first OOM kill is a stop that is generous to the baseline on the count of VMs. It says nothing on latency.
- The figure holds for one guest size, one page size and one count of vCPUs, on one host type. The runs of the table ran on one machine, so each range is from run to run on one host.

### 2. The freeze under the same limit (`c5d.metal`)

CoPack's freeze ends the VM process of an idle sandbox and keeps its dirty pages as a delta on the SSD. The same harness ran it under the same memory limit and limit on open files, with no swap.

- The harness created `2,048` sandboxes. That was its target, and not a limit that it found. When it reached the target, `95` VMs were live and `1,953` frozen, and in its rows `94` to `97` VMs were live. The run had `0` OOM kills and a swap peak of `0 MiB`.
- An agent's durable state is its last committed freeze. The freeze ends the VM before the new pages are committed. A merge that fails then, while the coordinator lives, loses the agent's last live period. The next wake restores the last committed delta and sets one field on the record that it returns, which no harness reads. After a crash of the coordinator or of the host, the default start-up sets the committed deltas aside and starts each agent from the base image, and nothing reports a loss. The guest has no disk that it can write (one read-only root image for all VMs, its files in a tmpfs), so its files go back with its memory. The window's length is not measured. Section III-B of the paper gives each case with its code lines.
- At its end the harness woke `100` sandboxes drawn at random, and `100` passed the guest's own check of its written pages. That check cannot see a state that was rolled back, because the guest's table of its pages goes back with its memory.
- The peak memory of the run was `4,578 MiB` of the `5,120 MiB`. The run did not trace what the peak held. So this is a run in which no kill was seen, and not a bound.
- A fit of the group's kernel memory on its live and its frozen VMs gives `0.0051` to `0.0054 MiB` for each frozen VM, in four runs at two limits on open files and two targets. It gives `3.43` to `3.44 MiB` for each live VM under CoPack at `65,536` open files.
- The freeze moves the stored pages and does not make them smaller. The four runs stored `37.2` to `38.7 MiB` on disk for each created VM. A VM of the baseline held `38.8 MiB` of anonymous memory and swap. So the two ways need about the same storage for each VM, and what the freeze gains is RAM.
- The paper gives no wake time. The wake column of the harness mixes the first start of each VM with its wakes, so it is not the time to wake a frozen VM.
- No stock way to park an idle VM ran beside the freeze: no full snapshot with an exit, no kept process and no teardown.

### 3. MicroVMs beside a `vLLM` server on one host (`g4dn.metal`)

This pilot is one run. On one `g4dn.metal` host, the freeze mode of the harness created `256` microVMs under the same memory limit, with `82` to `87` live at a time. Beside them, `vLLM 0.35.0` served `8` closed-loop streams of a small model on one T4 GPU, with its KV offload to a file tier on the local SSD.

- The VM run had `0` OOM kills, and the server had `0` failed requests.
- The time to first token at p95 was `574`, `574` and `575 ms` in the load phases before, beside and after the VM runs. So it shows no effect of the VMs.
- The ramp to `256` VMs took `168.9 s` beside the server and `164.9 s` alone.
- The server was stock `vLLM` with its own LRU order. It loaded neither CoPack's eviction order nor the phase table. Mean CPU use was `4.5%`. So the two sides ran together on a lightly loaded host, and the pilot shows no more than that. It does not show what the phase table or the I/O gate change.

### 4. Reload of offloaded KV against a prefill (`g6.8xlarge`)

One run for each cell, on one L4 GPU, with `vLLM 0.35.0` and `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ`. The ratio is the prefill time over the reload time.

| CPU tier (GiB) | Prompt (tokens) | Prefill (ms) | Reload (ms) | Ratio |
|---:|---:|---:|---:|---:|
| 2.0 | 8,192 | 4,382 | 689 | 6.36 |
| 2.0 | 16,384 | 9,067 | 10,153 | 0.89 |
| 2.0 | 24,576 | 14,725 | 15,818 | 0.93 |
| 6.0 | 8,192 | 4,455 | 688 | 6.47 |
| 6.0 | 16,384 | 9,079 | 2,018 | 4.50 |
| 6.0 | 24,576 | 14,704 | 3,439 | 4.28 |

At `2.0 GiB`, the reloads of the two longer prompts each read `4,032 MiB` from the drive, which is more than the tier holds. So the paper does not say that the tier served them. The sweep times one reload at a time, so it says nothing on reloads that run together.

### 5. A managed reference: AWS Lambda MicroVMs

A function ran, was suspended and was resumed, with a heap of 0 to `1,024 MiB` and an idle gap of 10 to `3,600 s`, in `10` resumes for each cell. The median resume of a cell took `0.62` to `0.63 s` after idle gaps of up to 5 minutes, and `0.86 s` after gaps of 15 minutes or more. This is context, and not a baseline. The paper measured no wake time of CoPack to set beside it, and the two differ in hardware and in what a wake is. These rows name no host type.

### 6. The eviction order in a simulator

The eviction order of the paper (the level `phase_eta_v1` of the plugin) ran only in a simulator of the CPU tier. A setting is a simulated workload, a size of the CPU tier and a queue order. The study has `23` pairs of a workload and a tier size, each under two queue orders: `46` settings, each on `10` seeds. The base setting has `16` agents and a CPU tier of `3.0 GiB`. The simulator counts the misses of the CPU tier in blocks.

| Reference, and what our order saw | Settings where our order has fewer misses | No difference | More misses | Base setting, arrival order | Base setting, priority order |
|---|---:|---:|---:|---:|---:|
| LRU; published session ends | 46 | 0 | 0 | 49.5% fewer | 43.0% fewer |
| LRU; no session end | 38 | 8 | 0 | 42.5% fewer | 30.0% fewer |
| LRU with closed sessions first; published session ends | 34 | 10 | 2 | 43.2% fewer | 33.6% fewer |

- A difference counts if the 95% bootstrap interval of its mean over the seeds does not hold zero.
- Where our order showed no difference to LRU, the tool times are heavy-tailed or the human waits are mixed.
- The `2` settings with more misses than LRU with closed sessions first have heavy-tailed tool times at `3.0 GiB`, one under each queue order. There our order had `8.9%` and `10.7%` more misses.
- No run on a GPU measured the eviction order or the deadline key. The key has a proved bound on overtaking and no measured effect.

### 7. Earlier runs of `v0.0.1`: the record of the earlier report

Before the pilots, earlier runs were made on GCP. Their result files and their report came out with the release `v0.0.1`, so this file calls them the runs of `v0.0.1`. The code that ran them is older than that release: it is a version from before the first public commit. It is not the commit that the tag `v0.0.1` names, which is the commit that the pilots ran. The paper supersedes that report. The appendix of its arXiv form is the record of the report's runs: it prints the results of the report's evaluation that a results file still holds, but for those that its last part names, each computed again from its file, and it says what each result does not show. It is not a second evaluation, and no claim of the paper rests on a row of it. It has four parts:

- **Idle Firecracker microVMs in one cgroup, under nested KVM.** The table below with the rows that it lacks, the times and the disk use of every row, a graph of kernel memory against the live VMs, and freeze and wake cycles on each memory backend of the earlier code.
- **A live `vLLM` server on one L4 GPU.** A sweep of eviction orders, the counters of the eviction policy of that time, and the reload probes of the CPU staging buffer.
- **Scripted coding agents as OS processes beside that server.** A ramp of agents with the load of the server and of the GPU, and a longer run on two versions of the whole stack.
- **A mixed fleet of such agents**, without scheduling and on two stacks, with the server's evictions by phase.

One row for each of the two models of the sweep and one stack of the mixed fleet ran an earlier form of the paper's eviction order, in the code of that time. The order of the paper itself ran only in the simulator of part 6.

This file gives one table of the first part. It is a second sample of the one value that the paper compares with its own results, the kernel memory of a live VM. Read every table of the appendix with these limits:

- Each row or column is one run of one setting, with no repeat and no interval. Only the file of the mixed fleet names a seed, the same one in every row.
- No results file of these runs names a host, a kernel, a date or a commit. The host types, `n2-standard-32` with nested KVM and one L4 GPU, are from the authors' run notes.
- The code is from before the first public commit. After it, the freeze got a commit through a journal, and the admission check and the harness were reworked. So no row measures the system of the paper.
- The appendix prints the values of the files. It prints no difference, percent or ratio between two modes or two runs, because the modes differ in more than one thing.

| Guest and mode | Started (VMs) | Live (VMs) | Swap (GiB) | Kernel (MiB) | Kernel for each live VM (MiB) | OOM kills |
|---|---:|---:|---:|---:|---:|---:|
| C, no swap | 128 | 122 | 0.0 | 391 | 3.20 | 6 |
| C, 8 GiB swap | 320 | 315 | 8.0 | 1,009 | 3.20 | 5 |
| C, 32 GiB swap | 904 | 897 | 32.0 | 2,873 | 3.20 | 7 |
| C, freeze and exit | 1,024 | 76 | 0.0 | 256 | 3.37 | 0 |
| Python, 8 GiB swap | 312 | 305 | 8.0 | 527 | 1.73 | 7 |
| Python, freeze and exit | 512 | 84 | 0.0 | 155 | 1.85 | 0 |

"Live" is the count at the stop (swap rows) or at the end (freeze rows).

- The swap rows keep every VM alive and stop at the first OOM kill. At each of the three swap stops, the swap in use equals the size of the swap device. The RAM in use plus the swap in use, over the live VMs, is `42.3` and `42.2 MiB` for the C guest and `43.2 MiB` for the Python guest. So the swap device was full at each of these stops. They do not show a limit of swap, and no run tried a larger swap device.
- Kernel memory grew with the live VMs. It is `3.20 MiB` for each live VM of the C guest in all three baseline rows. That is close to the `3.22 MiB` of part 1, on another host type and under nested KVM. It is `1.73 MiB` for the Python guest, which is lower. The files do not say why, because they record no guest size.
- In the freeze rows, the earlier code started `1,024` C VMs and `512` Python VMs and froze idle ones to disk. At most `105` and `84` VMs were live at once, and `948` and `428` were frozen at the end. The frozen state took `40.6` and `24.7 GiB` of disk. A last sample of `100` and `64` VMs passed a check in the guest after a wake. The runs did not check every VM.
- Do not read from this table that swap cannot hold `1,024` VMs, that `1,024` VMs were resident at once, or how long a wake takes.

**What the other tables of the appendix do not show.** The earlier report ([paper-v0.0.1/main.pdf](paper-v0.0.1/main.pdf)) and the files at the top of [`results/`](results/) hold more runs of `v0.0.1`. The appendix prints them, and this file gives none of their numbers. The source of each part ([paper/sections/earlier-q1.tex](paper/sections/earlier-q1.tex) to [earlier-q4.tex](paper/sections/earlier-q4.tex)) says what its tables do not show. In short:

- **The wake times and the run times of the density runs.** The harness did not time every row in the same way. The table has one group of rows for each way, and no column reads across the groups.
- **The reload probes of the CPU staging buffer on one L4 GPU.** Each cell is one probe, only two buffer sizes ran, and the context sizes are nominal. So the probes give no threshold, and they support no rule for the size of the buffer. Part 4 has the reload pilot of the paper.
- **Scripted agents as OS processes beside a `vLLM` server.** The agents were not microVMs. The freeze mode let a waiting agent in after a timeout, which the system of the paper does not. The two modes ran `vLLM` with different policies. So the runs give no capacity ratio, and they say nothing on latency.
- **The policy sweep on the L4 GPU.** The phase policy got the future tool times of its trace, which the code no longer does. So the sweep does not show what the eviction order gains.
- **The mixed fleet.** Its two stacks differ in many things at once, and they did not get the same prompts. So its table does not compare two schedulers.
- **The run over four turns.** Its two files are of two versions of the whole stack, not of two settings of one stack.

**What the appendix does not print.** Its last part ([paper/sections/appendix-earlier-end.tex](paper/sections/appendix-earlier-end.tex)) lists what the earlier report or its results files give and the appendix leaves out:

- Every difference, percent and ratio between two modes or two runs. The values behind each one are in the tables. The one ratio that is printed is a results file's own column: a cold prefill over a reload of the same prompt on the same server.
- The graph panels of the report that draw such a comparison, or a count that a table holds. Each part draws one graph of the files' values.
- Each number that no results file holds: forecasts, settings of the host and of the software, and the rule for the size of the CPU buffer.
- The folder [`results/archive/`](results/archive/). By its own note it holds the rows of intermediate runs, with mechanisms that were taken out before the earlier report.
- Values that a results file holds and that the appendix leaves out, each for the reason that its part gives: all but one value of the two traces beside a simulated KV server, which the earlier report left out of its claims; the times of the reload probe of the second model, no row of which read from NVMe; three files of eviction counts that do not say which rows they cover; and kernel memory as a share of the memory limit and for each VM started, which the appendix gives for each live VM.

### What the paper does not measure

The section "Threats to Validity and Limitations" of the paper lists it. The main points:

- No stock way to park an idle VM ran beside the freeze. No tuned swap reached a stop, and no swap baseline follows the phase of the agent.
- The time of a wake and of a freeze, many wakes at once, and a fault that is injected on a real host. The commit is tested by kills and by a model of power loss, on stand-in VMs only.
- The length of the window between the end of the VM and the commit, and a restart of a coordinator or of a host over frozen agents.
- The effect of the phase table, of the I/O gate and of the deadline key.
- The eviction order on a GPU.
- Any experiment on a replay of agent sessions. No result comes from an agent workload: the test guest of the memory runs runs no tool.
- Each memory result of the pilots comes from one host class, one kernel and one Firecracker version, and each GPU pilot from one GPU type.

### Where each number comes from

The number files are build output, and git does not track them. Three commands write them from the tracked result files ([The analysis build](#the-analysis-build)):

```bash
python3 -m analysis.pilots --results results --out <folder>     # numbers_pilots.csv
python3 -m analysis.simstudy --results results --out <folder>   # numbers_sim.csv
python3 -m analysis.earlier --results results --out <folder>    # numbers_earlier.csv
```

In each file, the column `printed` holds the number as this file gives it. A setting, such as a swap size, a tier size, a prompt length or the memory limit, is in the column `what`, `rows` or `formula` of its macro.

| Part | File | Macros (column `macro`) or ids (column `id`) |
|---|---|---|
| Problem Summary, point 1 | `numbers_pilots.csv` | `NumPilotKernelPerVm`, `NumPilotKernelPerVmRuns`, `NumPilotSwapFullRuns`, `NumPilotFloorRuns`, `NumPilotFloorVmsMin`, `NumPilotFloorVmsMax`, `NumPilotFloorKernelSharePctMin`, `NumPilotFloorKernelSharePctMax` |
| Problem Summary, point 2 | `numbers_pilots.csv` | The four `Ratio` macros of part 4 for 16,384 and 24,576 tokens |
| 1, the table | `numbers_pilots.csv` | `NumPilotSwap<Size>` with the endings `Runs`, `VmsMin`, `VmsMax`, `SwapFullRuns`, `SwapUsedGibMin`, `SwapUsedGibMax`, `KernelSharePctMin`, `KernelSharePctMax`. `<Size>` is `Zero`, `Eight`, `ThreeTwo`, `FourEight`, `SixFour`, `NineSix` or `OneTwoEight`. The row with no swap also reads `NumPilotNoSwapSixtyFiveK` with the endings `StartedNoKill`, `StartedAtKill`, `KernelSharePct`. "Stopped by" is "swap full" when `SwapFullRuns` is equal to `Runs`, and "kernel memory" when it is 0. |
| 1, the prediction | `numbers_pilots.csv` | `NumPilotPredInputCheckVms`, `NumPilotPredInputKernelPerVm`, `NumPilotPredFloorVms`, `NumPilotPredFloorSwapGib`, `NumPilotFloorRuns`, `NumPilotFloorVmsMin`, `NumPilotFloorVmsMax`, `NumPilotFloorSwapUsedGibMin`, `NumPilotFloorSwapUsedGibMax`, `NumPilotPredSwapFourEightVms`, `NumPilotSwapFourEightVmsMin`, `NumPilotPredSwapThreeTwoVms`, `NumPilotSwapThreeTwoVmsMin`, `NumPilotSwapThreeTwoVmsMax`, `NumPilotPredSwapEightVms`, `NumPilotSwapEightVmsMin`, `NumPilotPredKernelPerVmFourK`, `NumPilotPredKernelPerVmFourKMeasured`, `NumPilotPredSwapZeroVms`, `NumPilotNoSwapSixtyFiveKStartedNoKill`, `NumPilotNoSwapSixtyFiveKStartedAtKill`, `NumPilotPredEarlierFloorVms`, `NumPilotPredEarlierFloorSwapGib` |
| 1, the list | `numbers_pilots.csv` | `NumPilotKernelPerVm`, `NumPilotKernelPerVmMin`, `NumPilotKernelPerVmMax`, `NumPilotKernelPerVmRuns`, `NumPilotLimitSixtyFiveKPageTablesBothPerVm`, `NumPilotLimitSixtyFiveKKernelPerVm`, `NumPilotLimitFourKKernelPerVm`, `NumPilotLimitFourKRuns`, `NumPilotLimitOneMKernelPerVmMean`, `NumPilotLimitOneMFloorVmsMin`, `NumPilotLimitOneMFloorVmsMax`, `NumPilotLimitOneMFloorRuns`, `NumPilotTunedRuns`, `NumPilotTunedOomKills` |
| Opening, the check | `numbers_pilots.csv` | `NumPilotPredInputCheckVms`, `NumPilotPredFloorVms`, `NumPilotFloorVmsMin`, `NumPilotFloorVmsMax`, `NumPilotCopackCreated`, `NumPilotCopackRunTwoKSixtyFiveKLiveAtTarget`, `NumPilotCopackRunTwoKSixtyFiveKFrozenAtTarget` |
| Problem Summary, point 1, the check | `numbers_pilots.csv` | `NumPilotPredInputCheckVms`, `NumPilotPredInputKernelPerVm`, `NumPilotPredFloorVms`, `NumPilotPredLaterChecks`. The record of the prediction is `results/aws-pilots/kvm_prediction.csv` |
| 2 | `numbers_pilots.csv` | `NumPilotCopackRunTwoKSixtyFiveKLiveAtTarget`, `NumPilotCopackRunTwoKSixtyFiveKFrozenAtTarget`, `NumPilotCopackRunTwoKSixtyFiveKEndCheckSandboxes`, `NumPilotCopackRunTwoKSixtyFiveKEndCheckPassed`, and `NumPilotCopack` with the endings `Created`, `LiveMin`, `LiveMax`, `OomKills`, `SwapPeakMb`, `RamPeakMb`, `FrozenVmKernelMibMin`, `FrozenVmKernelMibMax`, `FitRuns`, `FitLiveVmKernelMibMin`, `FitLiveVmKernelMibMax`. The disk for each created VM is the smallest and the largest of the four macros `NumPilotCopackRun<Run>DiskMibPerVm`. The baseline's value is `NumPilotRamSwapPerVm`. |
| 3 | `numbers_pilots.csv` | `NumPilotOneHost` with the endings `Vms`, `LiveMin`, `LiveMax`, `Streams`, `OomKills`, `LlmErrors`, `TtftPNineFiveMsAloneBefore`, `TtftPNineFiveMsBeside`, `TtftPNineFiveMsAloneAfter`, `RampSecBeside`, `RampSecAlone`, `CpuPctBeside` |
| 4 | `numbers_pilots.csv` | `NumPilotReload<Cell>` with the endings `PrefillMs`, `ReloadMs`, `Ratio`, `ReadMib`. `<Cell>` is `TierTwo` or `TierSix`, then `CtxEightK`, `CtxSixteenK` or `CtxTwentyFourK`. The model is `NumPilotReloadModel`. |
| 5 | `numbers_pilots.csv` | `NumPilotLambda` with the endings `HeapMibMax`, `GapSecMax`, `ResumesPerCellMin`, `ResumeSecShortGapMin`, `ResumeSecShortGapMax`, `ResumeSecLongGapMin`, `ResumeSecLongGapMax` |
| 6 | `numbers_sim.csv` | `NumSimPairs`, `NumSimSettings`, `NumSimSeeds`, `NumSimBaseAgents`, `NumSimBaseTierGib`. A row of the table is `NumSim<Row>` with the endings `Fewer`, `NoDiff`, `More`, `BaseArrivalPct`, `BasePriorityPct`. `<Row>` is `EndsLru`, `NoEndLru` or `EndsClosedFirst`. The list reads `NumSimEndsClosedFirstMorePctMin` and `NumSimEndsClosedFirstMorePctMax`. |
| 7 | `numbers_earlier.csv` | `A1.<guest>.<mode>.<field>`. `<guest>` is `C` or `Py`. `<mode>` is `S0_noswap_golden`, `S1_swap_8g_golden`, `S2_swap_32g_golden` or `V2_uffd_noswap`. `<field>` is `n_ok`, `live`, `swap_gib`, `kernel`, `kernel_per_live`, `oom`, `total_per_live`, `peak_live`, `frozen`, `disk_gib` or `sample_n`. The memory limit is `A1.cap_mib`. These are the ids of the table of this file. The file holds the ids of the whole appendix: `A1` and `A11` to `A17` for the idle microVMs, `A2` and `A21` to `A23` for the `vLLM` server, `A3` and `A32` to `A35` for the agents as OS processes, and `A41` to `A43` for the mixed fleet. The heads of `analysis/earlier.py` and of the four files `analysis/earlier_q*.py` name the results file of each group. |
| Limitations, point 1 | `numbers_pilots.csv` | `NumPilotHolePunchOtherText`, `NumPilotHolePunchPrompts`, `NumPilotHolePunchControlOtherText`, `NumPilotHolePunchControlPrompts` |

The host types and the dates of the pilots are in [results/aws-pilots/README.md](results/aws-pilots/README.md). The host types of the earlier runs are in no results file.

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

`gen-vllm-config` refuses a CPU buffer below a margin over the KV size of one prompt (`safety_margin` in `copack_agents/config.py`). This check is a guard from `v0.0.1`, and its margin is a heuristic. It is not a result of the paper, whose reload pilot gives no rule for the size of the buffer.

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

- `COPACK_POLICY_MODE` sets the eviction level of the plugin. `--policy-mode` of `gen-vllm-config` does not go into the JSON. `auto_belady` is the default and the level of the recorded runs. The other levels are in `VALID_MODES` of `copack_agents/vllm_phase_policy.py`, for example `closed_only`, `phase_eta_v1` and `think_as_acting` (the order of `phase_eta_v1` on a table whose `THINKING` entries are read as `ACTING`).
- `COPACK_HOLD_RELOAD_S_PER_BLOCK` sets the block cost of the level `ttl_hold` in seconds. Unset, the plugin's default of 1.44 holds. A value that is not a number above 0 stops the server's start.
- The statistics file is a raw log, so it goes under `raw/` and not under `results/`. The plugin does not make the folder. If it cannot write the file, it goes on with no message. It writes the file when it is built, at the first eviction call that returns victims and at each 25th such call after that, so its last counts can lag by up to 24 calls.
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
| Tuned swap settings | `--modes tuned_all`, `tuned_all8`, `tuned_ksm`, `tuned_memhigh`, `tuned_nomglru`, `tuned_noreadahead`, `tuned_reclaim_psi`, `tuned_swapdrive`, `tuned_swappiness100`, `tuned_zswap`, `tuned_zswap_cap`, `tuned_zswap_memhigh` | `S1_swap_96g_golden` |
| Freeze cycles | `python3 -m benchmarks.freeze_cycles --cycles N --cycle-agents M` and the arguments of a density run | A scheduled mode |
| Faults | `--fault-plan "<kind>:<range>*<count>"` on a density run | A scheduled mode |
| Shapes on any mode | `--guest-mem-mb`, `--vcpus`, `--touch`, `--touch-mb` | |
| What a run with `--touch-mb` or `--fc-fd-limit` adds to each row | `touch_mb`: the size that the first turn's `TOUCH` asked for. `touch_written_mb`: the mean size that the guests wrote in it, from the guest's count of pages (empty on `--runtime mock`). A scattered touch writes less than it asks for, as pages repeat | |
| A limit on open files for each microVM process alone | `--fc-fd-limit` | A live baseline (`S...`) |
| A budget in ms for one merge's waits at the I/O gate | `--merge-gate-budget-ms` (0: off) | A scheduled mode |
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
- The eviction levels of a cell are `lru` and `arc` (the server's own classes) and the plugin's levels, such as `lru_logged`, `closed_only`, `phase_eta_v1`, `think_as_acting`, `ttl_hold` and `idle_share`. The scheduler keys are `fcfs`, `srpf`, `vft`, `aging`, `attained` and `vtc`.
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
| `snap_full` | no `swap_max_mb`, or 0 | The stock snapshot of Firecracker in the place of the freeze. It parks an idle microVM with a Full snapshot and ends its process. It wakes the microVM from its own memory file. The reaper and the admission are those of `copack`. The drive must have room for one memory file of the guest's size for each microVM. |
| `swap_plain` | `swap_max_mb` above 0 | Each microVM stays live. The kernel swaps under the cap. |
| `swap_tuned` | `swap_max_mb` above 0, and `tuned_setting` | `swap_plain` with one tuned setting of the host, for example `"tuned_setting": "all"`. |
| `swap_agent` | `swap_max_mb` above 0 | One cgroup for each microVM. A turn end marks the microVM idle, and a pressure watch reclaims. |
| `swap_agent_turn_end` | `swap_max_mb` above 0 | One cgroup for each microVM. It reclaims from the microVM at each turn end. |
| any of the four `swap_` modes, with `"swap_file_backend": true` | `swap_max_mb` above 0 | The same mode, but each microVM maps the one golden memory file with the File backend of Firecracker. It has no pager process and no dirty-page tracking. Without the key, each microVM of a swap mode has a pager process, as a microVM of `copack` has. |

The runtime refuses an overlay whose swap size contradicts its mode. It refuses `swap_file_backend` in a mode that is not a `swap_` mode.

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
- The second computes the numbers of the recorded `v0.0.1` runs again, from the files at the top of `results/`. It writes `numbers_earlier.csv`, `earlier_rows.tex` and the text of the pictures of the paper's appendix of earlier runs (`earlier-*.tikz`, the files that `paper/figures/` tracks).
- Each of these two commands stops with exit code 2 when a value that it needs is not there. Neither one writes into `results/`.
- The third reads `results/kv-sim-study46/rows.csv`, the rows of the simulator's study. It writes `numbers_sim.tex` (the macros) and `numbers_sim.csv`. For each macro, the CSV file names the rows that it reads and its formula. The head of `analysis/simstudy.py` defines the two measures of the study.

Two words in the comments of the analysis code name documents of the authors that are not in this repository:

- "The plan" is the experiment plan. It names each experiment, its cells, its seeds and its stop rule. `plan/experiment-ids.csv` has the id, the name, the section and the title of each planned experiment, and `analysis/contrasts.json` has the planned cells that the build reads.
- "Contract" with a number is a section of the interface contracts between the harnesses and the analysis. Contract 1 is the fleet file, contract 2 the results row, and contract 3 the block access log. Contract 4 is the switches of a run, contract 5 the number macros, and contract 6 the ids of the claims.

### The paper

`paper/` holds the paper, in the IEEE conference class. [paper/main.pdf](paper/main.pdf) is the one tracked PDF: the arXiv form, with the appendices and without draft marks. The conference form is a build variant, and git does not track its PDF. The numbers of the paper are those of [Results](#results-pilots-on-aws-and-a-simulator).

The build needs Docker and `python3`. Run it in `paper/`. Each run writes into `paper/out/`, which git ignores:

```bash
DRAFT=off ./build.sh arxiv             # the arXiv form: out/main-arxiv-final.pdf
DRAFT=off ./build.sh icdcs             # the conference form: out/main-final.pdf
cp out/main-arxiv-final.pdf main.pdf   # the copy step that refreshes the tracked PDF
```

- No run of `build.sh` writes `paper/main.pdf`. Only the copy step does.
- A rebuild gives the same text as the tracked PDF, and not the same bytes. The build takes the date of the PDF from the last commit that touched the folder.
- Without `DRAFT=off` the build makes a draft with status marks. `./build.sh` writes the draft of the conference form, `out/main.pdf`, and `./build.sh arxiv` writes the draft of the arXiv form, `out/main-arxiv.pdf`. `./build.sh anon` writes the form for double-blind review, `out/main-anon.pdf`.
- The build runs `python3 -m analysis.pilots` and `python3 -m analysis.simstudy` itself, and the paper reads its numbers from their macros.
- `NUMBERS=<path>/numbers.tex ./build.sh icdcs` gives the build the numbers file of the analysis build. Then each table and sentence that has a number of a planned run reads its macro from the file. Without it, the paper prints working numbers and placeholders such as `[n]`.
- A planned cell that did not run has the value `NOTRUN` in the numbers file. That value stops no build and does not print as a number.
- [paper/BUILD.md](paper/BUILD.md) has the details of the build. It describes the image, the variants and switches, and how the build takes its numbers. It also says what the paper prints for a cell that did not run, and what the build checks at its end.

`paper-v0.0.1/` holds the earlier version: the technical report of `v0.0.1`, [paper-v0.0.1/main.pdf](paper-v0.0.1/main.pdf). The paper supersedes it. `make figures` and `make pdf` build that report, and Section 5 of the [Replication Guide](docs/REPLICATION_GUIDE.md) has both commands. The analysis build computes the recorded numbers of that report again. `analysis/reference/audit_rows.json` lists the result: 6 numbers of the report's `main.tex` differ from the value that the build computes, and 18 have no source in the result files. The column `where` of that file names the report as `paper/main.tex`, which is its path in the tree that the audit read.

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
| `results/aws-pilots/` | `df43d56833c6888fa08ed88415686c9242996a54` | `3451d13373d455dd0b1dabcf8a1f100634c13a3d` | Yes: the commit that the tag `v0.0.1` names |

`git rev-parse "<commit>^{tree}"` prints the tree hash of a commit that you have. You cannot get the tree of the simulator's rows from this repository, so that line of the table is the authors' record. The simulator's rows have `dirty` 0. The memory pilot ran its commit with a patch that is not in this repository ([What ran on a real host](#what-ran-on-a-real-host)).

---

## Current Limitations & Roadmap

1. **Static CPU KV Buffer in Stock `vLLM 0.35.0`:** `TieringOffloadingSpec` allocates one fixed `pin_memory=True` CPU buffer at startup. Idle RAM in the sandbox cgroup cannot yet shift to CPU KV (`copack_agents/rebalancer.py` is currently an experimental, unwired prototype). CoPack moves no RAM between the memory limit of the sandboxes and the CPU tier. In one pilot on AWS with stock `vLLM` on an L4 GPU, a hole punched into the shared-memory files of the tier did not raise the free memory of the host. After it, `11` of `16` prompts got another text than before, against `0` of `16` in the control run. So a tier that gives memory back needs a change inside `vLLM`. Future goal: **elastic slab-based KV ↔ sandbox RAM swapping** (`128–256 MiB` slabs).
2. **Engine & OS Coupling:** `v0.0.1` is Linux-only (`cgroup v2`, `/dev/kvm`, `userfaultfd`, 4 KiB pages) and binds tightly to `vLLM 0.35.0`'s internal `LRUCachePolicy` hooks (`_iter_evictable`, `_unindex`). Next engineering milestone: clean `SandboxBackend` and `InferenceEngineAdapter` abstractions + OpenAI-compatible proxy server.
3. **Both Sides on One Host & Open Single-Factor Ablations:** GCP's L4 VMs lack nested `/dev/kvm`, so the Firecracker runs and the live GPU runs of `v0.0.1` used separate instances. One pilot on AWS ran microVMs beside a `vLLM` server on one bare-metal `g4dn.metal` host ([part 3 of the results](#3-microvms-beside-a-vllm-server-on-one-host-g4dnmetal)). Its server was stock `vLLM` with its own LRU order, so the effect of the phase table and of the I/O gate on one host is not measured. No run on a GPU has the `LRU + vft` or the `auto_belady + FCFS` single-factor ablation. The planned runs on bare-metal hosts with GPUs are in the kits of [docs/kits.md](docs/kits.md), and no kit ran.

### What ran on a real host

- **Real hosts:** the recorded runs of `v0.0.1`. Their files are in `results/` and `results/archive/`. They ran on GCP, with the KVM runs and the GPU runs on separate VMs. The appendix of the paper is their record, and no claim of the paper rests on them ([Earlier runs](#7-earlier-runs-of-v001-the-record-of-the-earlier-report)).
- **Pilots on AWS:** five pilots ran on 18 and 19 December 2026 (UTC). Their result files are in `results/aws-pilots/`, and the `README.md` of that folder says what each file is.
  - The swap baseline, the limits on open files, and CoPack's runs to targets of 1,024 and 2,048 created microVMs, on three `c5d.metal` machines.
  - 64 and 256 microVMs alone and beside a `vLLM` server on one `g4dn.metal` host. The server ran its own LRU order, not the plugin.
  - The reload of offloaded KV against a prefill, on `g6.8xlarge`.
  - A hole punched into the CPU tier of a running `vLLM` server, on `g6.8xlarge` and `g7.2xlarge`.
  - Suspend and resume of AWS Lambda MicroVMs. These rows name no host type and no commit.

  Each row that names a commit names `df43d56`, the commit that the tag `v0.0.1` names. That is the code of the release. It is not the older code of the earlier runs on GCP, which is from before the first public commit. The memory pilot ran the density harness of that commit with a patch. `kvm_cells.csv` has the SHA-256 of the patch, and the patch is not in this repository. A value of a pilot comes from one to three runs and has no interval. The rows of the pilots are not rows of a planned experiment. They have no experiment id, they are not under `results/runs/`, and the analysis build does not read them.
- **A simulator:** the rows of `results/kv-sim-study46/` are from the KV-cache simulator. It has no GPU and reads nothing from a drive, so a count of its misses supports no claim on time.
- **A development machine only:** the code that came after `v0.0.1`. Up to this commit, that code ran on a development machine in four places:
  - The test suite, with mock and stub runtimes.
  - The analysis commands that build number files from the tracked results: `python3 -m analysis`, `python3 -m analysis.pilots` and `python3 -m analysis.simstudy`.
  - The build of `paper/`, which runs the last two of these commands itself.
  - One rerun of the simulator's study, with the command of `results/kv-sim-study46/README.md`. It gave 5,520 rows. They are equal to the tracked rows in each column but `commit`.

  That code did not run with a real microVM, a real LLM server, a GPU, real cgroup files or root. No kit ran.
- That code includes these parts: the admission reserve, the crash-safe freeze, and the modes of the memory harness. It includes the checks and dry runs of the run scripts, and the drive checks of the setup scripts. It also includes the KV-cache simulator, the trace replay, the analysis build, the common columns and the leak rule. It includes the fleet harness with microVM sandboxes and its stand-in, the two wake drivers and the offline reference.
- No run script ran as a whole at this commit, and `scripts/run_one_host.py` is one of them. The setup scripts did not run in their real mode at this commit. Their drive checks ran against recorded drive listings in the tests.
- This tree holds no row of a planned experiment: it has no folder `results/runs/`. [docs/kits.md](docs/kits.md) lists the kits and what each one's plan runs.
- The checks of this file ran with Python 3.12 on one Linux machine. The CI workflow also names Python 3.11.

## License

[Apache License 2.0](LICENSE)
