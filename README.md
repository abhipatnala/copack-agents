# CoPack-Agents (`v0.0.2`)

[![CI](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**`copack-agents` (`v0.0.2`)** is a platform-agnostic elastic memory coordinator, phase-aware KV slab pool, and QoS admission proxy for packing hundreds of stateful AI agents alongside a local open-weights LLM on **single-node unified-memory workstations (`TP = 1`)** such as NVIDIA DGX Spark (`121 GiB`), AMD Strix Halo, and Apple Silicon.

> **Papers & Runbooks:**
> - **Paper 2 (`v0.0.2`, Elastic Unified-Memory Co-Packing on DGX Spark):** [paper2/main.pdf](paper2/main.pdf) ([LaTeX](paper2/main.tex) | [BibTeX](paper2/references.bib) | [Raw `E1–E5` Data](results/paper2_dgx_spark/))
> - **Paper 1 (`v0.0.1`, Zero-Swap Firecracker Density & Phase-Aware Scheduling):** [arXiv:2612.35695](https://arxiv.org/abs/2612.35695) · [paper/main.pdf](paper/main.pdf) ([LaTeX](paper/main.tex) | [Replication Guide](docs/REPLICATION_GUIDE.md))

---

## System Overview (`v0.0.2`)

![CoPack-Agents v0.0.2 Architecture](paper2/figures/fig1_architecture.svg)

`copack-agents` requires **zero external Python runtime dependencies**, **zero kernel patches**, and **zero core `vLLM` forks**, targeting single-node unified-memory machines (`TP = 1` enforced fail-fast):

- **Elastic `mmap`/`munmap` Tier-2 KV Slab Pool (`copack_agents/elastic_slab_pool.py`, `copack_agents/elastic_kv_tier.py`):** Out-of-tree `vLLM 0.35.0` `SecondaryTierManager` allocating OS-mapped slabs (`256–512 MiB`) aligned to each model's exact KV block geometry (`7 MiB` for 7B FP8, `14 MiB` for VL-7B BF16, `32 MiB` for 32B FP8 = `16/16` exact slots). Supports per-slot I/O pinning, hot-chunk evacuation, proactive `PHASE_CLOSED` reaping, lock-free dual-pinned sparse-slab compaction, and immediate kernel `munmap()`.
- **Two-Phase Shrink-Before-Grow Conservation (`copack_agents/budget_shm.py`, `copack_agents/rebalancer.py`):** Dual 128 B cache-line seqlock channel (`BudgetSHM` v2) enforcing $M_{\text{sb}}(t) + M_{\text{T1}} + M_{\text{T2,alloc}}(t) \le M_{\text{total}}$ with proportional multi-slab bursts (`max_step_slabs`) and clean-cache-stripped cgroup working memory (`effective_working_bytes = memory.current - inactive_file`).
- **Tier-Specialized Eviction (`copack_agents/vllm_phase_policy.py`):** Fixes the empirical **Two-Tier Policy Inversion** pathology by running `low_queue` on the Tier-1 DMA gateway (`COPACK_TIER1_POLICY_MODE=low_queue`) and `auto_belady` + overdue `ACTING -> IDLE` decay on Tier-2.
- **Exclusive Write-on-Evict Disk Spill (`ExclusiveDiskSpillStore`):** Replaces `vLLM`'s inclusive write-through `fs` tier with write-on-evict-only NVMe spill (`0` write amplification for DRAM hits or closed sessions, per-generation filenames, bounded `256 MiB` pending queue, and `0 B` left on disk).
- **Engine-Agnostic `copackd` OpenAI Proxy & Smooth WFQ `QueuePacingGate` (`copack_agents/copackd.py`, `copack_agents/priority_proxy.py`, `copack_agents/adapters.py`):** Zero-client-change HTTP/SSE proxy with reserved `HIGH` QoS lanes, smooth wait-credit aging (`batch_max_wait_s`), base64-stripped multimodal VLM token estimation, automatic `idle_close_ttl_s` reaping, `vLLM`/`SGLang`/`llama.cpp` adapters, and `PortablePosixDriver` (Linux `/proc` + zero-subprocess macOS `libSystem.proc_listchildpids`).
- **Zero-Swap Firecracker MicroVM Foundation (`v0.0.1`):** Dirty-page delta freezing (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`), `PhaseMapSHM`, and `NVMeIOGate`.

---

## Key Measured Results on NVIDIA DGX Spark (`v0.0.2`, `E1–E5`)

All `E1–E5` runs executed on a live **NVIDIA DGX Spark** (`GB10`, `121 GiB` unified memory, `0 B` swap, `TP = 1`) with Docker `vllm/vllm-openai:v0.35.0`, **strictly matched total host RAM pools**, exact physical tenant NVMe telemetry (`dm-2`), and separated `engine_ttft` / `gate_wait` / `user_ttft` accounting. Raw CSVs, 48 stats JSONs, and 11 sub-second traces are checked into [`results/paper2_dgx_spark/`](results/paper2_dgx_spark/).

| Experiment (Strictly Matched Pool) | Baseline vs. CoPack `v0.0.2` (`M2+M3 Full`) | Verified / Errors | **NVMe Read / Write (`dm-2`)** | **Engine TTFT p50 / p95** | **`HIGH` QoS p50 / p95** | Key Mechanism Proof |
|---|---|---:|---:|---:|---:|---|
| **E1:** `7B-FP8`, `N=192` (`24 GiB` pool) | Stock `vLLM` → **`M2+M3 Full`** | `192/192` (`0` err) | `105.1/42.3` → **`8.3/27.4 GiB`** (**-92.1% R**) | `20.5/80.4` → **`1.7/10.8 s`** (**11.8×**) | `20.5/83.8` → **`1.7/7.9 s`** (**12.0×**) | `4,064` reaped, `47` slabs freed, `99.96%` spill hit (`+6.5%` makespan trade-off) |
| **E2:** Single-Factor Ablation (`N=192`) | `R0 (M2)` → `R2 (+Excl)` → `R4 (+Pace)` → **`R5 (+WFQ)`** | `192/192` (`0` err) | `47.9W` → **`14.1W (-71%)`** → **`5.1W (0 spill)`** → `27.4W` | `102.8` → **`9.4`** → `10.8 s` (p95) | `5.0` → **`3.9`** → `7.9 s` (p95) | Isolates every M3 feature; `batch_max_wait_s` cuts `BATCH` p95 **-64.3%** (`313 → 112 s`) |
| **E3:** 3-Wave Phase Shift (`24 GiB` pool) | Static 50/50 → **`M2+M3 Full`** | `0` err / `0` OOM | `75.6/41.1` → **`0.53/5.82 GiB`** (**-99.3% R / -85.8% W**) | W3 p50: `32.5` → **`4.2 s`** (**7.7×**) | Makespan: `369.2` → **`338.3 s`** (**-8.4%**) | Full **`3.0 ↔ 17.0 GiB`** bidirectional swing in `4.2 s`, `112` slabs (`28 GiB`) freed, `2` `hot_evac` |
| **E4a:** **`32B-FP8`**, `N=64` (`32 GiB` pool) | Stock (`0` err) / Static (**`13` err**) → **`M2+M3 Full`** | **`64/64` (`0` err)** | `262.9` / `996.1` → **`6.17 GiB`** (**-97.7% R**) | `134.3/240.0` → **`24.9/113.4 s`** (**5.4×**) | `136.5/254.8` → **`7.2/38.6 s`** (**19.0×**) | `512 MiB` slabs (`32 MiB` blocks), `2.87 TiB` Tier-2 DRAM hits, `13/2` shifts (`+11.3%` makespan) |
| **E4b:** **`Qwen2.5-VL-7B`** (`copackd`, `20 GiB`) | `direct_vllm` → **`copackd_full`** | **`88/88` (`0` err)** | Zero client edits (live PNG base64 VLM) | — | `32.5/33.5` → **`1.05/1.32 s`** (**31.0× / 25.4×**) | `88/88` TTL closed, `24` aged `BATCH`, `128` VLM chunks / `7` slabs reaped standalone |
| **E5a:** Open-Loop Poisson (`N=256`, `32 GiB`) | Stock `vLLM` → **`M2+M3 Full`** | `256/256` (`0` err) | `4.13/51.14` → **`0.96/2.83 GiB`** (**-94.5% W**) | `1.21/7.67` → **`1.05/4.46 s`** | `1.28/7.37` → **`0.97/3.22 s`** (**2.3×**) | Zero memory drift, **`0` evictions, `0` spills**, `103` slabs (`25.8 GiB`) recycled |
| **E5b:** **`N = 512`** (`48 GiB`, `2,352` turns) | Stock (**`15` err**) / Static (**`109` err**) → **`M2+M3 Full`** | **`512/512` (`0` err)** | `634.7` → **`109.8 GiB`** (**-82.7% R**) | `93.4/345.5` → **`3.0/28.0 s`** (**30.9×**) | `93.2/353.2` → **`1.7/19.1 s`** (**53.5×**) | Only system completing `2,352/2,352` turns (`14/7` shifts, `13,509` reaped, `203` slabs freed) |

![E3 Live Bidirectional RAM Breathing on DGX Spark](paper2/figures/fig4_e3_bidirectional_trace.svg)

---

## Quickstart

```bash
git clone https://github.com/abhipatnala/copack-agents.git
cd copack-agents

# Install editable (Python >= 3.11, stdlib only)
pip install -e .

# Run compile checks and all 62 unit & production-hardening tests
make check

# On Linux: compile all 4 C11 Firecracker helpers (-O2 -Wall -Wextra -Werror)
make build
```

### Generate Elastic `vLLM 0.35.0` Config & Launch `copackd`
```bash
# 1. Generate cliff-safe Tier-1 (low_queue) + Tier-2 Elastic Slab + Exclusive Spill config
KV_CFG=$(copack-agents gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --max-prompt-tokens 28672 \
  --cpu-gb 4.0 \
  --kv-cache-dtype fp8 \
  --elastic-init-gb 12.0 \
  --elastic-max-gb 24.0 \
  --elastic-slab-mb 256 \
  --exclusive-spill-dir /workspace/kvcache_spill \
  --policy-mode auto_belady)

# 2. Launch engine-agnostic OpenAI proxy with smooth WFQ QoS pacing & idle-TTL reaping
copack-agents serve \
  --backend-url http://127.0.0.1:8000 \
  --backend-type vllm \
  --listen-port 8080 \
  --max-inflight 48 \
  --high-qos-reserve 12 \
  --batch-max-wait-s 60 \
  --idle-close-ttl-s 300
```

### Regenerating Figures & Papers

```bash
# Regenerate all Paper 1 (5) and Paper 2 (6) vector SVG figures from raw CSV/JSON/traces
make figures

# Rebuild paper/main.pdf and paper2/main.pdf (or compile *.tex directly in TeX Live / Overleaf)
make pdf
```

## License

[Apache License 2.0](LICENSE)
