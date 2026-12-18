# Coloco (`coloc-agent-sandbox` v0.0.1)

[![CI](https://github.com/avinashpatnala/coloc-agent-sandbox/actions/workflows/ci.yml/badge.svg)](https://github.com/avinashpatnala/coloc-agent-sandbox/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**Coloco (`v0.0.1`)** is a Linux research prototype for running stateful AI coding agents alongside a local `vLLM 0.35.0` server on a single tight-RAM host (motivated by single-GPU Linux servers and future unified-memory workstations such as NVIDIA DGX Spark and AMD Strix Halo).

It combines a zero-swap Firecracker microVM coordinator, four small C11 memory/paging helpers, a lock-free shared-memory phase table, an out-of-tree `vLLM 0.35.0` KV-cache eviction plugin, and Virtual Finish Time (VFT) request scheduling.

> **Technical Report & Runbook:** [paper/main.pdf](paper/main.pdf) ([LaTeX](paper/main.tex) | [BibTeX](paper/references.bib)) &middot; [Replication Guide](docs/REPLICATION_GUIDE.md)

---

## Problem Summary

Running stateful coding agents and a local LLM on one tight-RAM Linux host exposes three failure modes in stock Linux and stock `vLLM 0.35.0`:

1. **Swap runs out of RAM due to kernel metadata.** Linux swap pages out anonymous guest memory, but idle microVMs stay alive as host processes whose page tables, KVM structures, and slab caches cannot be swapped. Inside a strict `5.0 GiB` cgroup v2 cap, even `32 GiB` of NVMe swap hits OOM at `N = 905` calibrated microVMs because kernel metadata alone reaches `2.81 GiB` (`56.1%` of the cap).
2. **`vLLM` KV eviction is blind to agent state, and undersized CPU staging buffers thrash.** Default LRU eviction treats KV blocks from destroyed sandboxes the same as active turns. Separately, when `cpu_bytes_to_use` is smaller than `1.25×` a single prompt's KV footprint (`4.50 GiB` for `Qwen2.5-Coder-14B-AWQ` at 24k tokens, 48 layers), NVMe reloads run slower than cold recomputation (`0.79×–0.87×`).
3. **Static priority queues starve long-context Turn-0 agents.** `vLLM`'s `--scheduling-policy priority` assigns a fixed arrival integer and never re-ages queued requests. Under mixed fleets (short 2-turn edits alongside 22k-token debugging runs), static shortest-prefill-first scheduling lets continuous short arrivals starve heavy Turn-0 requests past HTTP timeouts.

---

## System Overview

![Coloco Architecture](paper/figures/fig1_architecture.svg)

Coloco (`v0.0.1`) targets these bottlenecks on Linux (`cgroup v2`, `userfaultfd`, `O_DIRECT`, `vLLM 0.35.0`) with zero external Python runtime dependencies, no turn-count hints, and no artificial concurrency caps:

- **Zero-swap dirty-page freeze/thaw (`coloc_sandbox/fc_coordinator.py`, `csrc/`):** MicroVMs fork from one shared read-only golden snapshot with fresh guest entropy (`PUT /entropy`). Under memory pressure, the coordinator kills the idle VM process immediately (reclaiming 100% of guest RAM and kernel page tables) and merges only changed 4 KiB dirty pages into sparse `mem.delta` via `merge_diff` (buffered `pwrite` + `fdatasync` + `POSIX_FADV_DONTNEED`, with a validated `.h128` golden-hash filter; `--direct` is opt-in). On restore, `uffd_daemon` faults back touched pages via `userfaultfd` and `O_DIRECT` (with optional 32 KiB clustering and hot-set prefetching).
- **Hard RAM admission (`coloc_sandbox/active_set.py`):** `SplitPhaseMemoryBudget` admits sandboxes only when `current + inflight + tool_burst + observed_VmRSS` stays within a Linux PSI-scaled cgroup v2 headroom cap.
- **Lock-free phase table & `auto_belady` KV eviction (`coloc_sandbox/phase_shm.py`, `coloc_sandbox/vllm_phase_policy.py`):** A 256 KiB seqlock shared-memory table (`PhaseMapSHM`) publishes live agent phases (`CLOSED`, `IDLE`, `THINKING`, `ACTING`) to `vLLM`. `PHASE_CLOSED` is emitted strictly on `destroy_agent()` (and pruned from `SHARED` owner sets). The `vLLM` plugin computes quantized time-to-reuse estimates from observed queue-wait and tool-duration EWMAs.
- **Virtual Finish Time (VFT) priority & per-agent `cache_salt` (`coloc_sandbox/priority_proxy.py`):** Anchors `vLLM` priority integers to monotonic wall-clock milliseconds with bounded SRPF slack (`20 s`) and warm-KV affinity (`5 s`), bounding arrival cut-in to `50 s` inside `vLLM`'s static priority queue while enforcing 128-bit per-agent `HMAC-SHA256` `cache_salt` isolation.
- **Shared NVMe coordination (`coloc_sandbox/io_gate.py`, `coloc_sandbox/nvme_kv_gc.py`):** A 64-byte atomic shared-memory I/O gate pauses background sandbox checkpoint writes during active `vLLM` KV prefills, and an `st_mtime`-based disk-quota GC keeps NVMe KV cache growth bounded (recorded `0` deletions in our runs since disk usage peaked at `23.9%`).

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
*Both `LRU + FCFS` (control) and `Coloco (VFT)` run zero-swap delta checkpointing + `destroy_agent()` with per-agent `cache_salt` and `seed = 42`. Table compares the combined Coloco scheduler bundle (`VFT + auto_belady + PhaseMapSHM + NVMeIOGate + warm-session admit order`) against `LRU + FCFS`.*

| Scheduler | `N` (Turns) | OK / OOM / Err | Makespan | Decode `tok/s` | TTFT p50 / p95 | Simple / Cplx Done | Cplx Cold / Warm p50 | Total KV Hit % | NVMe Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unscheduled (no freeze) | 48 (`100/216`) | 28/48 / **20 OOM** / 20 | 160.6 s *(crash)* | 53.8 | 18.3 / 68.3 s | 97.2 s / *0 ok* | 34.0 s / *crash* | 44.6% | 5.4 GiB |
| `LRU + FCFS` (control) | 48 (`216/216`) | 48/48 / 0 / 0 | 568.6 s | 36.5 | 21.6 / 73.7 s | 118.6 / 487.7 s | **33.1** / 11.5 s | 56.5% | 180.6 GiB |
| **Coloco (`v0.0.1`, VFT)** | **48 (`216/216`)** | **48/48 / 0 / 0** | **493.4 s (`-13.2%`)** | **44.3 (`+21.4%`)** | **14.6 / 57.0 s** | **79.3 / 430.6 s** | 67.1 / **9.19 s** | **70.1% (`+13.6 pts`)** | **129.5 GiB (`-28.3%`)** |
| `LRU + FCFS` (control) | 96 (`425/425`) | 96/96 / 0 / 0 | **1,293.7 s** | 29.8 | 97.8 / 158.0 s | 267.0 / **1,151.7 s** | **85.6** / 81.4 s | 25.8% | 523.9 GiB |
| **Coloco (`v0.0.1`, VFT)** | **96 (`425/425`)** | **96/96 / 0 / 0** | 1,312.3 s (`+1.4%`) | **30.5 (`+2.3%`)** | **86.0 / 148.7 s** | **198.0** / 1,153.0 s | 115.2 / **75.2 s** | **28.7% (`+2.9 pts`)** | **500.9 GiB (`-4.4%`)** |

![Messy Heterogeneous Scheduler Comparison](paper/figures/fig5_messy_pure_scheduler.svg)

---

## Quickstart

```bash
git clone https://github.com/<your-username>/coloc-agent-sandbox.git
cd coloc-agent-sandbox

# Install editable (Python >= 3.11, stdlib only)
pip install --no-build-isolation --no-deps -e .

# Run compile checks and all 27 unit & regression tests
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
  --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ \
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
  --enforce-eager \
  --kv-transfer-config "$KV_CFG"
```

---

## Current Limitations & Roadmap

1. **Static CPU KV Buffer in Stock `vLLM 0.35.0`:** `TieringOffloadingSpec` allocates one fixed `pin_memory=True` CPU buffer at startup. At `N = 96` (`70.1% → 28.7%` KV hits once live KV reaches `~15 GiB`), idle RAM in the sandbox cgroup cannot yet shift to CPU KV (`coloc_sandbox/rebalancer.py` is currently an experimental, unwired prototype). Future goal: **elastic slab-based KV ↔ sandbox RAM swapping** (`128–256 MiB` slabs).
2. **Engine & OS Coupling:** `v0.0.1` is Linux-only (`cgroup v2`, `/dev/kvm`, `userfaultfd`, 4 KiB pages) and binds tightly to `vLLM 0.35.0`'s internal `LRUCachePolicy` hooks (`_iter_evictable`, `_unindex`). Next engineering milestone: clean `SandboxBackend` and `InferenceEngineAdapter` abstractions + OpenAI-compatible proxy server.
3. **Separate KVM and L4 Hosts & Open Single-Factor Ablations:** GCP's L4 VMs lack nested `/dev/kvm`, so Firecracker and live GPU runs used separate instances; follow-up runs on combined bare-metal Linux+GPU hardware will also add `LRU + VFT` and `auto_belady + FCFS` single-factor ablations.

---

## Reproducing Results, Figures, & Paper

See [docs/REPLICATION_GUIDE.md](docs/REPLICATION_GUIDE.md) for full Linux/GCP instructions.

```bash
# Regenerate all 5 vector SVG figures from raw CSV/JSON data
make figures

# Rebuild paper/main.pdf (or compile paper/main.tex directly in TeX Live / Overleaf)
make pdf
```

## License

[Apache License 2.0](LICENSE)
