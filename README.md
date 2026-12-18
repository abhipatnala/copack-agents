# Coloco (`coloc-agent-sandbox` v0.0.1)

[![CI](https://github.com/avinashpatnala/coloc-agent-sandbox/actions/workflows/ci.yml/badge.svg)](https://github.com/avinashpatnala/coloc-agent-sandbox/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**Coloco (`v0.0.1`)** is a prototype scheduler for running large fleets of stateful AI coding agents alongside a local LLM on a single tight-RAM Linux machine (such as an NVIDIA DGX Spark, an AMD Strix Halo workstation, or a single-GPU server).

It combines a zero-swap Firecracker microVM coordinator, four small C11 memory/paging helpers, a lock-free shared-memory phase table, a phase-aware `vLLM 0.35.0` KV-cache eviction plugin, and Virtual Finish Time (VFT) request scheduling.

> **Paper & Runbook:** [paper/main.pdf](paper/main.pdf) ([LaTeX](paper/main.tex) | [BibTeX](paper/references.bib)) &middot; [Replication Guide](docs/REPLICATION_GUIDE.md)

---

## Problem Summary

Running stateful coding agents and a local LLM on the same box breaks in three ways under stock Linux and stock `vLLM 0.35.0`:

1. **Swap runs out of RAM due to kernel metadata.** Linux swap moves guest anonymous pages to SSD, but idle microVMs remain live processes whose page tables, KVM structures, and slab metadata cannot be swapped. In a strict `5.0 GiB` cgroup v2 cap, `32 GiB` of NVMe swap still hits OOM at `N = 905` calibrated microVMs because kernel metadata alone reaches `2.81 GiB` (`56.1%` of the cap).
2. **`vLLM` KV eviction is blind to agent state, and small CPU buffers thrash.** Default LRU eviction drops KV blocks for active agents while retaining blocks for sleeping or destroyed sandboxes. Separately, if `vLLM`'s pinned CPU staging buffer is smaller than `1.25×` a single prompt's KV footprint, NVMe reloads run slower than cold recomputation (`0.79×–0.87×` on `Qwen2.5-Coder-14B-AWQ` at 16k–24k tokens).
3. **Static priority queues starve long-context agents.** `vLLM`'s `--scheduling-policy priority` assigns a fixed arrival integer and never re-ages queued requests. Under mixed fleets (short 2-turn tasks alongside 22k-token multi-turn debugging runs), simple shortest-prefill-first scheduling starves heavy Turn-0 prompts past client timeouts (`12/13` complex agents timed out at `N = 96`).

---

## System Overview

![Coloco Architecture](paper/figures/fig1_architecture.svg)

Coloco (`v0.0.1`) addresses these failure modes with no future-knowledge oracles, no artificial concurrency caps, and zero external Python runtime dependencies:

- **Zero-swap dirty-page freeze/thaw (`coloc_sandbox/fc_coordinator.py`, `csrc/`):** All microVMs fork from one shared read-only golden snapshot with fresh guest entropy (`PUT /entropy`). Under memory pressure, the coordinator merges only changed 4 KiB dirty pages into a sparse `mem.delta` file (`merge_diff --direct`) and exits the idle VM process completely—reclaiming 100% of guest RAM and kernel page tables. On the next tool call, `uffd_daemon` faults back only touched pages via `userfaultfd` and `O_DIRECT` (32 KiB fault clustering + hot-set prefetching), bypassing the Linux page cache.
- **Hard RAM admission (`coloc_sandbox/active_set.py`):** Admits sandboxes only when `current + inflight + tool_burst + observed_VmRSS` stays within a Linux PSI-scaled cgroup v2 headroom cap.
- **Lock-free phase signaling & `auto_belady` KV eviction (`coloc_sandbox/phase_shm.py`, `coloc_sandbox/vllm_phase_policy.py`):** A 64-byte seqlock shared-memory table publishes live agent state (`CLOSED`, `IDLE`, `THINKING`, `ACTING`) to `vLLM`. `PHASE_CLOSED` is written strictly on `SANDBOX DESTROY` (`destroy_agent()`). The `vLLM` plugin estimates time-to-next-reuse from live queue-wait and tool-duration EWMAs, automatically adapting eviction order between short-queue (`7B`) and deep-queue (`14B`) workloads.
- **Virtual Finish Time (VFT) priority & per-agent `cache_salt` (`coloc_sandbox/priority_proxy.py`):** Anchors `vLLM` priorities to monotonic wall-clock milliseconds with bounded SRPF slack (`20 s`) and warm-KV affinity (`5 s`), preventing Turn-0 starvation inside `vLLM`'s static priority queue while enforcing 128-bit per-agent `HMAC-SHA256` `cache_salt` isolation.
- **Shared NVMe coordination (`coloc_sandbox/io_gate.py`, `coloc_sandbox/nvme_kv_gc.py`):** A 64-byte atomic shared-memory I/O gate pauses background sandbox checkpoint writes during live `vLLM` KV prefills, and a background GC keeps NVMe KV cache disk usage bounded.

---

## Key Measured Results (GCP)

All datasets are checked into [`results/`](results/). Experiments ran on GCP nested-KVM (`n2-standard-32`) and single-L4 GPU (`g2-standard-8`/`12`) hosts with strict zero-swap cgroup v2 caps, strict per-agent `cache_salt`, and zero artificial concurrency caps.

### 1. MicroVM Density in Strict `5.0 GiB` RAM (KVM Firecracker)
- **Calibrated C microVMs (`512 GiB` nominal):** `1,024 / 1,024` intact, `0` OOM, `0` swap, `256–266 MiB` kernel RAM, `37.53 GiB` SSD delta (`-31.1%` vs unoptimized baseline). Linux `32 GiB` swap OOM-killed at `N = 905` (`2.81 GiB` kernel RAM).
- **Real Alpine Python 3.14 microVMs:** `512 / 512` intact, `0` OOM, `0` swap, `185.7 ms` wake p50, `18.40 GiB` SSD delta (`-25.8%`). Linux `8 GiB` swap OOM-killed at `N = 313`.
- **Co-located `10 GiB` budget (`T3-100`, 100 VMs):** Zero-swap `uffd` beat swap on makespan (`-3.5%`), TTFT p95 (`2.95×` faster), and sandbox NVMe reads (`-94.9%`).

### 2. Live `vLLM 0.35.0` Policy Sweep (`7B` & `14B-AWQ`)
- **`Qwen2.5-Coder-14B-Instruct-AWQ` (`8.0 GiB` CPU KV, 96 turns):** `auto_belady` + priority beat stock LRU, ARC, and both static phase policies: **`-19.3%` makespan** (`413.2 s` vs `512.3 s`), **`4.10×` faster TTFT p50** (`6.95 s` vs `28.5 s`), **`-27.8%` NVMe reads** (`145.5` vs `201.3 GiB`), `evicted_unknown = 0`.
- **Staging-buffer cliff (`14B-AWQ`):** `2.0 GiB` CPU KV thrashed to `0.79×` (`16k`) and `0.87×` (`24k`); raising to `6.0 GiB` restored `2.60×` and `2.85×` reload speedups.

### 3. Randomized Messy Real-World Coding Fleet (Pure-Scheduler Control)
*Identical delta-checkpoint runtime + `destroy_agent()` in both `LRU + FCFS` (control) and `Coloco` (VFT); randomized mix (`seed = 42`) of Simple (`2–3t`), Medium (`4–6t`), Complex (`8–12t`, `10k→22k` tok), and Sleeper (`15–26 s` pause) agents in `3.0 GiB` SB + `3.0 GiB` CPU KV.*

| Scheduler | `N` (Turns) | Verified / OOM / Err | Makespan | Decode `tok/s` | TTFT p50 / p95 | Simple / Complex Avg Done | Total KV Hit % | NVMe Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unscheduled (no freeze) | 48 (`100/216`) | 28/48 / **20 OOM** / 20 | 160.6 s *(crash)* | 53.8 | 18.3 / 68.3 s | 97.2 s / *0 ok* | 44.6% | 5.4 GiB |
| Identical-runtime `LRU + FCFS` | 48 (`216/216`) | 48/48 / 0 / 0 | 568.6 s | 36.5 | 21.6 / 73.7 s | 118.6 / 487.7 s | 56.5% | 180.6 GiB |
| **Coloco (`v0.0.1`, VFT)** | **48 (`216/216`)** | **48/48 / 0 / 0** | **493.4 s (`-13.2%`)** | **44.3 (`+21.4%`)** | **14.6 / 57.0 s** | **79.3 / 430.6 s** | **70.1% (`+13.6 pts`)** | **129.5 GiB (`-28.3%`)** |
| Identical-runtime `LRU + FCFS` | 96 (`425/425`) | 96/96 / 0 / 0 | 1,293.7 s | 29.8 | 97.8 / 158.0 s | 267.0 / 1,151.7 s | 25.8% | 523.9 GiB |
| **Coloco (`v0.0.1`, VFT)** | **96 (`425/425`)** | **96/96 / 0 / 0** | 1,312.3 s (`+1.4%`) | **30.5 (`+2.3%`)** | **86.0 / 148.7 s** | **198.0 / 1,153.0 s** | **28.7% (`+2.9 pts`)** | **500.9 GiB (`-4.4%`)** |

![Messy Pure-Scheduler Comparison](paper/figures/fig5_messy_pure_scheduler.svg)

---

## Quickstart

```bash
git clone https://github.com/<your-username>/coloc-agent-sandbox.git
cd coloc-agent-sandbox

# Install editable (Python >= 3.11, stdlib only)
pip install --no-build-isolation --no-deps -e .

# Run compile checks and all 21 unit tests
make check

# On Linux: compile all 4 C11 helpers (-O2 -Wall -Wextra -Werror)
make build
```

### CLI Commands (`coloc-sandbox`)
```bash
# Check Linux host prerequisites (KVM, cgroup v2, XFS -o discard, sysctls, stale /dev/shm)
coloc-sandbox doctor --nvme-mount /mnt/nvme

# Generate cliff-safe vLLM 0.35.0 TieringOffloadingSpec JSON (rejects undersized CPU buffers)
coloc-sandbox gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-14B-Instruct \
  --max-prompt-tokens 24576 \
  --cpu-gb 6.0 \
  --nvme-dir /mnt/nvme/coloc/kvcache \
  --policy-mode auto_belady

# Validate a CoordinatorConfig JSON file
coloc-sandbox validate config.json

# Clean stale /dev/shm/vllm_offload_*.mmap* segments after abnormal vLLM shutdown
coloc-sandbox cleanup-shm
```

### Running `vLLM 0.35.0` with Coloco
```bash
KV_CFG=$(coloc-sandbox gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --max-prompt-tokens 28672 \
  --cpu-gb 3.0 \
  --policy-mode auto_belady)

COLOC_PHASE_SHM_PATH=/dev/shm/coloc_phase_table.shm \
COLOC_POLICY_MODE=auto_belady \
COLOC_POLICY_STATS_OUT=results/policy_stats.json \
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 28672 \
  --scheduling-policy priority \
  --enable-prefix-caching \
  --kv-transfer-config "$KV_CFG"
```

---

## Current Limitations & Roadmap

1. **Static CPU KV Buffer in Stock `vLLM 0.35.0`:** `vLLM`'s `TieringOffloadingSpec` allocates one fixed `pin_memory=True` CPU buffer at startup. As our `N = 96` messy run shows (`70.1% → 28.7%` KV hits once live KV reaches `~15 GiB`), idle RAM inside the sandbox cgroup cannot yet be lent dynamically to CPU KV cache at runtime. Next release target: **elastic slab-based KV ↔ sandbox RAM swapping** (`128–256 MiB` slabs coordinated with cgroup v2 `memory.max`).
2. **Separate KVM and L4 Hosts on GCP:** GCP's L4 instances do not expose nested `/dev/kvm`, so Firecracker microVM density and live GPU stress tests ran on separate VMs (using OS-process delta sandboxes on the L4 VM). Bare-metal Linux machines with both `/dev/kvm` and a GPU run both layers together.

---

## Reproducing Results, Figures, & Paper

See [docs/REPLICATION_GUIDE.md](docs/REPLICATION_GUIDE.md) for full GCP and bare-metal instructions.

```bash
# Regenerate all 5 vector figures from raw CSV/JSON data
make figures

# Rebuild paper/main.pdf (or compile paper/main.tex directly in TeX Live / Overleaf)
make pdf
```

## License

[Apache License 2.0](LICENSE)
