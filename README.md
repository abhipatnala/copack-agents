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
- **Two-Phase Shrink-Before-Grow Conservation (`copack_agents/budget_shm.py`, `copack_agents/rebalancer.py`):** Dual 128 B cache-line seqlock channel (`BudgetSHM` v2) enforcing $M_{\text{sb}}(t) + M_{\text{T1}} + M_{\text{T2,alloc}}(t) \le M_{\text{total}}$ with proportional multi-slab bursts (`max_step_slabs`), clean-cache-stripped cgroup working memory (`effective_working_bytes = max(anon + shmem, memory.current - inactive_file - slab_reclaimable)`), and shrink-abort enforcement on both cgroup and `copackd` driver hooks.
- **Tier-Specialized Eviction (`copack_agents/vllm_phase_policy.py`):** Fixes the empirical **Two-Tier Policy Inversion** pathology by auto-selecting `low_queue` on the Tier-1 DMA gateway whenever Tier-2 elastic env vars are configured (or via `COPACK_TIER1_POLICY_MODE=low_queue`) while keeping `auto_belady` + overdue `ACTING -> IDLE` decay on Tier-2.
- **Exclusive Write-on-Evict Disk Spill (`ExclusiveDiskSpillStore`):** Replaces `vLLM`'s inclusive write-through `fs` tier with write-on-evict-only NVMe spill (`0` write amplification for DRAM hits or closed sessions, per-generation filenames, bounded `256 MiB` pending queue, startup orphan sweep, proactive `PHASE_CLOSED` spill cleanup, and `POSIX_FADV_DONTNEED` page-cache bypass on Linux).
- **Engine-Agnostic `copackd` OpenAI Proxy & Smooth WFQ `QueuePacingGate` (`copack_agents/copackd.py`, `copack_agents/priority_proxy.py`, `copack_agents/adapters.py`):** Zero-client-change HTTP/SSE proxy with reserved `HIGH` QoS lanes, smooth wait-credit aging (`batch_max_wait_s`), base64-stripped multimodal VLM token estimation (`85` low / `512` default / `1024` high), automatic `idle_close_ttl_s` reaping, and unit-tested portability adapters (`SGLang`/`llama.cpp` + macOS/Linux `PortablePosixDriver`; hardware evaluation below uses `vLLM 0.35.0` on DGX Spark).
- **Zero-Swap Firecracker MicroVM Foundation (`v0.0.1`):** Dirty-page delta freezing (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`), `PhaseMapSHM`, and `NVMeIOGate`.

---

## Key Measured Results on NVIDIA DGX Spark (`v0.0.2`, `E1–E5`)

All `E1–E5` runs executed on a live **NVIDIA DGX Spark** (`GB10`, `121 GiB` unified memory, `0 B` swap, `TP = 1`) with Docker `vllm/vllm-openai:v0.35.0`, **matched host-RAM pool configurations** (`0` Eq. (1) conservation violations across all 11 sub-second traces), physical tenant NVMe telemetry (`dm-2`) alongside logical KV spill volume (`spill_stats`), and separated `engine_ttft` / `gate_wait` / `user_ttft` reporting. Raw CSVs, 48 stats JSONs, and 11 sub-second traces are checked into [`results/paper2_dgx_spark/`](results/paper2_dgx_spark/).

| Experiment (Matched Pool) | Baseline → **CoPack (`v0.0.2`)** | **Physical `dm-2` R/W & Logical KV Spill** | **Engine TTFT p50 / p95** | **User TTFT p50 / p95** | **`HIGH` QoS p50 / p95** | Key Mechanism Proof & Trade-offs |
|---|---|---:|---:|---:|---:|---|
| **E1:** `7B-FP8`, `N=192` (`24 GiB`) | Stock `vLLM` → **`CoPack`** (`192/192`, `0` err) | `dm-2`: `105.1/42.3` → **`8.3/27.4 GiB`** (`-92.1%` R); logical spill R `15.4` vs `101.8 GiB` `fs` (**`-84.9%`**) | `20.5/80.4` → **`1.7/10.8 s`** (`11.8×/7.4×`) | `20.5/80.4` → **`20.9/93.8 s`** (`+2%/+16.6%`) | `20.5/83.8` → **`1.7/7.9 s`** (`12.0×`) | `4,064` reaped, `47` slabs freed; `+6.5%` makespan copy tax (`549.6→585.3 s`), `BATCH` p95 `+43.8%` |
| **E2:** Single-Factor Mechanism Ablation (`N=192`) | `R0 (Elastic-Basic)` → `R2 (+Excl)` → `R4 (+Pace)` → **`R5 (+WFQ / CoPack)`** (`192/192`) | `dm-2` W: `47.9` → **`14.1`** (`-71%`, `2.8G` spill) → **`5.1`** (`0` spill) → `27.4 GiB` (`15.4G` spill) | `102.7` → `93.0` → **`9.4`** → `10.8 s` (p95) | `8.3/102.7` → `9.2/93.0` → `4.4/139.0` → `20.9/93.8 s` | `5.0` → **`3.8`** → `4.9` → `7.9 s` (p95) | `R1` frees `82` slabs; `R3` cuts shifts `32→9`; `R4` hits `0` evict/`0` spill (`313 s` `BATCH`); `R5` cuts `BATCH` p95 **-64.3%** (`313→112 s`) |
| **E3:** 3-Wave Phase Shift (`24 GiB`) | `Static 50/50` → **`CoPack`** (`0` err / `0` OOM) | `dm-2`: `75.6/41.1` → **`0.53/5.82 GiB`** (`-99.3%` R); logical spill R `6.92` vs `75.6 GiB` `fs` (**`-90.8%`**, W `9.38 GiB`) | W3 p50: `32.5` → `4.2 s` *(eng-only†)* | *Unlogged in E3 CSV†* (makespan `369.2→338.3 s`, `-8.4%`) | W2 wake p95 `5.04→6.93 s`; freezes `18→27` (`9 s` W2) | Live **`3.0↔17.0 GiB`** swing in `4.2 s`, `104` reaped / `112` total slabs freed, `2` `hot_evac`, `0` conservation violations |
| **E4a:** **`32B-FP8`**, `N=64` (`32 GiB`) | `Stock` (`0` err) / `Static` (`13` err‡) → **`CoPack`** (`64/64`, `0` err) | `dm-2`: `262.9/53.9` (`Stock`) → **`6.17/39.72 GiB`** (`-97.7%` R); logical spill R `43.81` vs `262.94 GiB` `fs` (**`-83.3%`**, W `47.00 GiB`) | `134.3/240.0` → **`24.9/113.4 s`** (`5.4×`) | `134.3/240.0` → **`127.1/255.2 s`** (`-5.3%/+6.3%`) | `136.5/254.8` → **`7.2/38.6 s`** (`19.0×`) | `512 MiB` slabs (`32 MiB` blocks), `2.80 TiB` T2 DRAM hits, `61` reaped / `65` total slabs; `+11.3%` makespan copy tax (`1,585.8→1,765.4 s`) |
| **E4b:** **`Qwen2.5-VL-7B`** (`copackd`, `20 GiB`) | `Direct vLLM` → **`CoPack Proxy (copackd)`** (`88/88`, `0` err) | Standalone proxy (no elastic orchestrator); zero client edits (live PNG base64 VLM) | — | NORMAL / GUI / API p50: `4.8 / 3.0 / 0.77` → `8.3 / 17.4 / 35.1 s` | `32.5/33.5` → **`1.05/1.32 s`** (`31.0×/25.4×`) | `88/88` TTL closed, `24` aged `BATCH`, `128` VLM chunks / `7` slabs reaped (post-fix run); net makespan `+8.6%` (`52.8→57.3 s`) |
| **E5a:** Open-Loop Poisson (`N=256`, `32 GiB`) | Stock `vLLM` → **`CoPack`** (`256/256`, `0` err) | `dm-2`: `4.13/51.14` → **`0.96/2.83 GiB`** (**`-94.5%` W**, **`0` spills** — zero page-cache confounder) | `1.21/7.67` → **`1.05/4.46 s`** | `1.21/7.67` → **`1.25/8.80 s`** (`+3.3%/+14.7%`) | `1.28/7.37` → **`0.97/3.22 s`** (`2.3×`) | Zero drift (`13.30 GiB` peak KV), **`0` evictions / `0` spills**, `103` slabs recycled; `BATCH` p95 `7.9→37.3 s`, `+2.6%` makespan |
| **E5b:** **`N = 512`** (`48 GiB`, `2,352` turns) | `Stock` (`15` err) / `Static` (`109` err‡) → **`CoPack`** (`512/512`, `0` err) | `dm-2`: `634.7/119.6` (`Stock`) → **`109.8/141.6 GiB`** (`-82.7%` R, **`+18.5%` W**); logical spill R `94.83` vs `621.18 GiB` `fs` (**`-84.7%`**, W `98.60 GiB`) | `93.4/345.5` → **`3.0/28.0 s`** (`30.9×`) | `93.4/345.5` → **`98.9/353.2 s`** (`+5.9%/+2.2%`) | `93.2/353.2` → **`1.7/19.1 s`** (`53.5×`) | `14/7` shifts, `13,509` reaped, `189` reaped / `203` total slabs (`213` backpressure spill drops); `BATCH` p95 `+35.2%` |

> **Key Experimental Caveats & Trade-offs:**
> - **Host page-cache confounder on buffered spill (`E1`, `E2-R5`, `E3`, `E4a`):** The checked-in DGX Spark traces ran before `POSIX_FADV_DONTNEED` was enabled in `ExclusiveDiskSpillStore`, while `vLLM`'s `fs` tier uses direct I/O; free host DRAM outside the pool absorbed a large fraction of buffered spill reads (`85.9%` in `E4a`, `>92%` in `E3`). Logical `spill_read_bytes` still drop **`-83.3%` to `-90.8%`** vs. `fs`, and `E2-R4` / `E5a` incurred `0` spills (zero page-cache confounder). `ExclusiveDiskSpillStore` now defaults to `fadvise_dontneed=True` on Linux.
> - **Timeout-placement & pacing-symmetry caveats (`†` / `‡`):** In `E4a` and `E5b`, `Static 50/50` ran unpaced (`‡`) and `QueuePacingGate.acquire()` executed outside `stream_vllm_completion(timeout_s=600)` (extending effective end-to-end deadline headroom on paced runs). In `E3` (`†`), the original `spark_phase_shift_bench.py` recorded engine-only TTFT without `gate_wait_ms` on paced runs; `spark_phase_shift_bench.py` now records both `*_eng_ttft_*`, `*_user_ttft_*`, and `*_gate_wait_p95_ms`.
> - **Tier-1↔Tier-2 makespan copy tax & per-class trade-offs:** Out-of-tree elasticity behind `vLLM 0.35.0`'s startup-pinned Tier-1 staging buffer incurs CPU↔CPU `memcpy` overhead (`+6.5%` makespan in `E1`, `+11.3%` in `E4a`, `+2.6%` in `E5a`), and `HIGH` lane reservation/pacing trades higher `BATCH` / unprioritized `User TTFT` p95 (and `GUI`/`API` p50 under `E4b`'s `max_inflight=16`) for `HIGH` QoS isolation and bounded memory.

![E3 Live Bidirectional RAM Breathing on DGX Spark](paper2/figures/fig4_e3_bidirectional_trace.svg)

---

## Quickstart

```bash
git clone https://github.com/abhipatnala/copack-agents.git
cd copack-agents

# Install editable (Python >= 3.11, stdlib only)
pip install -e .

# Run compile checks and all unit & production-hardening tests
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
  --no-nvme-tier \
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
