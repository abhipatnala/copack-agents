# CoPack-Agents

[![CI](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml)
[![arXiv Paper 1](https://img.shields.io/badge/arXiv-2612.35695-b31b1b.svg)](https://arxiv.org/abs/2612.35695)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**`copack-agents`** packs stateful AI agent sandboxes alongside a local LLM server (`vLLM 0.35.0`, SGLang, llama.cpp) inside one tight physical RAM pool and local NVMe SSD — built for single-GPU Linux hosts and single-node unified-memory workstations (`TP = 1`: NVIDIA DGX Spark, AMD Strix Halo, Apple Silicon).

![Live NVIDIA DGX Spark RAM Breathing Trace (3 ↔ 17 GiB)](docs/assets/ram_breathing.gif)

*Live NVIDIA DGX Spark (`GB10`) trace ([`e3_m2m3_full_trace.csv`](results/paper2_dgx_spark/traces/e3_m2m3_full_trace.csv)): inside one fixed `20 GiB` elastic host pool, RAM moves bidirectionally (`3 ↔ 17 GiB`) across an LLM wave, an 80-sandbox burst, and a second LLM wave with `0` conservation violations and `0` OOMs (`python3 scripts/media/make_breathing_gif.py`).*

## Try It in 60 Seconds (No GPU, No vLLM, No Root)

Stdlib-only local simulation exercising real OS `mmap`/`munmap` slabs (`ElasticSlabPool`), `BudgetSHM` two-phase conservation, `ElasticMemoryOrchestrator`, `PhaseMapSHM`, and proactive `PHASE_CLOSED` reaping (local simulation; no GPU/LLM):

```bash
git clone https://github.com/abhipatnala/copack-agents.git
cd copack-agents
python3 -m copack_agents.demo          # ~34 s full 3-wave breathing demo (or --fast for ~10 s)
# or after `pip install --no-deps -e .`:
copack-agents demo --fast
```

## OpenClaw Plugins (Local Laptops & DGX Spark)

Run multiple [OpenClaw](https://openclaw.ai) agents, cron loops, and spawned subagents against one local LLM without stalling interactive chat or thrashing RAM ([full plugin docs](plugins/openclaw/README.md)):

| Plugin | Target Hardware & Engines | How It Works |
|---|---|---|
| **[`copack-laptop`](plugins/openclaw/copack-laptop/)** | MacBook / Mac Studio (Apple Silicon), WSL, Linux laptops (`Ollama`, `llama.cpp`, `MLX`, LM Studio) | Engine-agnostic `--pacing-auto-engage` protects `HIGH` interactive chat while shedding `BATCH` crons; `before_tool_call` caps concurrent heavy tools (`exec`/`browser`/`docker`); `subagent_ended`/`session_end` erases `llama-server` KV slots immediately |
| **[`copack-dgx-spark`](plugins/openclaw/copack-dgx-spark/)** | NVIDIA DGX Spark (`GB10`), AMD Strix Halo Linux (`vLLM 0.35.0+` + Docker `cgroup v2`) | Unpaced native-priority `vLLM` (`--max-inflight 0`) + bidirectional `mmap`/`munmap` KV slabs ↔ `openclaw-sandboxes.slice`; pushes OpenClaw hooks (`llm_input`, `before/after_tool_call`, `subagent_ended`, `session_end`) into `PhaseMapSHM` for instant `PHASE_CLOSED` slab reaping |

```bash
copack-agents openclaw detect                                         # inspect OS, RAM, GPU, local backends
copack-agents openclaw init --profile auto --out-dir ./copack-setup   # emits openclaw.snippet.json + start-copackd.sh
openclaw plugins install ./plugins/openclaw/copack-laptop             # or ./plugins/openclaw/copack-dgx-spark
```

## Papers & Deeper Reading

- **Paper 1 (`v0.0.1`):** *CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents* — [arXiv:2612.35695](https://arxiv.org/abs/2612.35695) &middot; [PDF](paper-v0.0.1/main.pdf) &middot; [LaTeX](paper-v0.0.1/main.tex) &middot; [GCP results](results/paper1_gcp/)
- **Paper 2 (`v0.0.2`):** *Elastic Unified-Memory Co-Packing for Multi-Agent LLM Workloads* — [PDF](paper-v0.0.2/main.pdf) &middot; [LaTeX](paper-v0.0.2/main.tex) &middot; [DGX Spark E1–E6 dataset](results/paper2_dgx_spark/)
- **Replication & Setup:** [Replication Guide](docs/REPLICATION_GUIDE.md) &middot; [Changelog](CHANGELOG.md)

---

## `v0.0.1` vs. `v0.0.2` — What Changed

| Area | `v0.0.1` (Paper 1, [arXiv:2612.35695](https://arxiv.org/abs/2612.35695)) | `v0.0.2` (Paper 2, [paper-v0.0.2/main.pdf](paper-v0.0.2/main.pdf)) |
|---|---|---|
| **Core idea** | Zero-swap dirty-page sandbox freezing (`userfaultfd` + `O_DIRECT` delta paging), `PhaseMapSHM`, `auto_belady` KV eviction, and `vft` deadline queue key | **Bidirectional elastic RAM sharing** between sandboxes and `vLLM`'s offloaded KV cache inside one conserved host RAM pool |
| **Host RAM boundary** | Static RAM split (sandbox cgroup vs. startup-pinned `vLLM` CPU KV tier) | `BudgetSHM` v2 two-phase shrink-before-grow conservation + `ElasticSlabPool` (`mmap`/`munmap` slabs) + `effective_working_bytes` stripping dead cgroup v2 `inactive_file` |
| **KV eviction & NVMe tier** | Single-tier `auto_belady` over write-through `fs` tier | Tier-specialized `low_queue` on Tier-1 DMA gateway (fixes Two-Tier Policy Inversion), workload-adaptive `auto_belady_v2` + QoS on Tier-2, proactive `PHASE_CLOSED` slab reaping + sparse compaction, and write-on-evict `ExclusiveDiskSpillStore` (`POSIX_FADV_DONTNEED` default on Linux) |
| **Scheduling & pacing** | Removed active-agent SLA cap (never caps running agents); static `vft` deadline key¹ | **Zero active-agent cap** (all `N` sandboxes stay running). Adds `QueuePacingGate` (smooth WFQ pacing on in-flight *LLM HTTP requests* only, with `HIGH` reserve + `BATCH` aging, plus opt-in engine-agnostic `--pacing-auto-engage` across `3B–70B` models); benchmarked 6-way against pure unpaced elastic RAM (`--pacing-max-inflight 0`) |
| **Engines & workloads** | `vLLM 0.35.0` text coding agents (`7B` / `14B-AWQ`) | Engine-agnostic `copackd` OpenAI reverse proxy, multimodal VLM token estimator, and `VLLMAdapter` / `SGLangAdapter` / `LlamaCppAdapter` (`TP = 1`) |
| **Validated hardware** | **GCP** (`n2-standard-32` Firecracker KVM + `g2-standard-8`/`12` NVIDIA L4 24 GiB) | **NVIDIA DGX Spark** (`GB10`, 121 GiB unified LPDDR5X, `0 B` swap) across `7B` FP8, `32B` FP8, `7B` VLM, `N = 32..512`, and Poisson steady state |

*¹ Note on `v0.0.1`'s static deadline key (`vft`): arrival cut-in inside `vLLM`'s static priority queue is bounded to `50 s` at the default settings, a bound that limits who may go ahead, not how long a request waits, and that holds only when one helper stamps every request once.*

---

## Paper 2 Observed Improvements (Live NVIDIA DGX Spark `GB10`)

Strictly matched total host RAM pools (sandbox cgroup `memory.max` + Tier-1 CPU + Tier-2 Elastic DRAM) on live `vllm/vllm-openai:v0.35.0` ([`results/paper2_dgx_spark/`](results/paper2_dgx_spark/)). Full methodology and ablations are in [paper-v0.0.2/main.pdf](paper-v0.0.2/main.pdf).

| Experiment | Matched Pool | Baseline | CoPack `v0.0.2` (`Elastic`) | Observed Improvement & Honest Trade-Off |
|---|---:|---|---|---|
| **E1: Mixed fleet (`N = 192`, `7B` FP8)** | `24 GiB` | `Stock vLLM`: `549.6 s`, `83.8 s` `HIGH` p95, `105.1 / 42.3 GiB` R/W | `585.3 s`, `7.91 s` `HIGH` p95, `8.30 / 27.44 GiB` R/W (`47` slabs reaped) | **-92.1% NVMe reads, -35.1% writes, 10.6× lower `HIGH` p95.** Trade-off: `+6.5%` makespan (Tier-1↔2 copy tax); paced `User p95` `93.8 s` vs. `80.4 s` |
| **E2: Ablation ladder (`N = 192`)** | `24 GiB` | `Elastic-Basic` (`R0`, unpaced, `fs`): `26.0 / 47.9 GiB` R/W, `252.1 s` `BATCH` p95, `32` shifts | `R3` (unpaced + Reap/ExclSpill/Prop): `7.7 / 12.5 GiB` R/W, `9` shifts; `R5` (+WFQ): `111.7 s` `BATCH` p95 | Exclusive spill cuts writes **-71.0%**; proportional steps cut resizes **3.6×**; WFQ aging cuts `BATCH` p95 **-64.3%** vs. unaged pacing |
| **E3: 3-wave phase shift (`56 → 80 SB → 56`)** | `24 GiB` | `Static 50/50`: `369.2 s`, `75.6 / 41.1 GiB` R/W, `57.1%` KV hit | `338.3 s` (`-8.4%`), `0.53 / 5.82 GiB` R/W, `63.2%` KV hit, `3 ↔ 17 GiB` swing (`112` slabs freed) | **-99.3% NVMe reads, -85.8% writes, 5.1× / 7.7× lower W1 / W3 engine TTFT p50**, `0` conservation violations |
| **E4a: Frontier `Qwen2.5-32B-FP8` (`N = 64`)** | `32 GiB` | `Stock`: `1,585.8 s`, `254.8 s` `HIGH` p95, `262.9 / 53.9 GiB` R/W; `Static 50/50`: **`13/64` timeouts** | **`64/64` (`0` err)**, `1,765.4 s`, `38.6 s` `HIGH` p95, `6.17 / 39.72 GiB` R/W (`65` slabs freed) | **-97.7% NVMe reads, 6.6× lower `HIGH` p95**, eliminates Static 50/50's `20.3%` failure cliff (`+11.3%` makespan vs. Stock) |
| **E4b: Multimodal `Qwen2.5-VL-7B` (`copackd`, `88` agents)** | `20 GiB` | `Direct vLLM`: `52.8 s`, `32.5 / 33.5 s` `HIGH` p50/p95 | `61.8 s`, `1.05 / 1.32 s` `HIGH` p50/p95, `88/88` TTL-closed, `128` chunks / `7` slabs reaped | **31.0× / 25.4× lower `HIGH` p50/p95**, zero client changes (`+17%` makespan; higher `GUI`/`API` p50 under `max_inflight=16`) |
| **E5a: Poisson steady state (`N = 256`, `0.5/s`)** | `32 GiB` | `Stock`: `735.9 s`, `7.37 s` `HIGH` p95, `4.13 / 51.14 GiB` R/W | `755.3 s`, `3.22 s` `HIGH` p95, `5.69 s` `NORMAL` p95, `0.96 / 2.83 GiB` R/W (`103` slabs freed) | **-76.8% NVMe reads, -94.5% writes, 2.3× lower `HIGH` p95, -25.1% `NORMAL` p95** (`+2.6%` makespan) |
| **E5b: High-density `N = 512` (`66.3 GiB` SB)** | `48 GiB` | `Static 50/50`: **`509/512` failed (`99.4%`)**, `92.8 s` `HIGH` p95 | **`512/512` (`0` err)**, `34.1 s` `HIGH` p95, `37.1 / 12.1 GiB` R/W (`202` slabs freed) | **100% completion where Static 50/50 collapses**, `2.7×` lower `HIGH` p95 |

> **Honest disclosures:** Out-of-tree elasticity behind `vLLM 0.35.0`'s startup-pinned Tier-1 buffer pays a CPU↔CPU `memcpy` makespan tax (`+2.6%`–`+11.3%` in `E1`/`E4a`/`E5a`). In original `E1–E5`, `ExclusiveDiskSpillStore` used buffered POSIX I/O; `v0.0.2` now enables `fdatasync` + `POSIX_FADV_DONTNEED` (`fadvise_dontneed=True`) by default on Linux and validates real physical `dm-2` writes below.

---

## `v0.0.2` Real-SLO Density Results (DGX Spark `GB10`, `60 s` Hard Deadline)

Matched **`32.0 GiB`** host pool, `Qwen2.5-Coder-7B-Instruct` FP8 (`--gpu-mem-util 0.20`), **`fadvise_dontneed=True`** (zero OS page-cache masking), and a unified **`60 s` end-to-end deadline** (`gate_wait + engine_ttft + decode <= 60 s`) via [run_density_sweep_spark.sh](scripts/spark/run_density_sweep_spark.sh) ([raw 6-way CSVs](results/paper2_dgx_spark/density_sweep_60s/)).

### Closed-Wave Burst (`t = 0` simultaneous arrival, `N = 32, 64, 96`)

| Config | `N = 32` (`User p95` / `HIGH p95` / `dm-2 W`) | `N = 64` (`Verified` / `HIGH p95` / `NORMAL p95` / `dm-2 W`) | `N = 96` (`Verified` / `User p95` / `HIGH p95` / `dm-2 W`) | `N_max` (`0-Err` / `HIGH <=5s`) |
|---|---|---|---|---|
| `stock_vllm` *(unpaced)* | `9.2 s` / `11.0 s` / `6.50 GiB` | `63/64` (`1` TO) / `24.2 s` / `19.5 s` / `12.07 GiB` | `79/96` / `31.5 s` / `31.2 s` / `15.78 GiB` | `32` / `0` |
| `stock_vllm_paced` *(static `48`)* | `9.5 s` / `11.0 s` / `6.50 GiB` | `64/64` / `13.2 s` / `20.2 s` / `12.46 GiB` | `74/96` / `35.6 s` / `12.3 s` / `15.56 GiB` | `64` / `0` |
| `static_50_50_paced` *(static `48`)* | `9.3 s` / `3.48 s` / `6.49 GiB` | `64/64` / `10.0 s` / `19.5 s` / `12.46 GiB` | `77/96` / `33.3 s` / `3.73 s` / `15.90 GiB` | `64` / `32` |
| `copack_v2_elastic` *(static `48`)* | **`8.4 s`** / **`1.58 s`** / **`0.54 GiB`** | `64/64` / `9.50 s` / `19.5 s` / **`0.96 GiB`** | `76/96` / `34.9 s` / `5.43 s` / **`1.00 GiB`** | `64` / `32` |
| **`copack_v2_elastic_unpaced`** *(0 gate)* | `10.3 s` / `1.63 s` / **`0.54 GiB (-91.8%)`** | **`64/64` / `2.16 s` / `13.3 s` / `0.95 GiB (-92.1%)`** | `72/96` / **`17.4 s`** / `2.65 s` / **`1.00 GiB (-93.6%)`** | **`64` / `64`** |
| `copack_v2_elastic_autopace` *(engine-agnostic auto)* | `10.0 s` / `1.66 s` / **`0.54 GiB`** | `64/64` / `2.35 s` / `26.1 s` / **`0.96 GiB`** | `75/96` / `42.9 s` / **`2.46 s`** / **`1.04 GiB`** | **`64` / `64`** |

### Open-Loop Poisson Steady State (`N = 192`, `λ = 0.5, 1.0 agents/s`)

| Config | `λ = 0.5/s` (`Verified` / `User p95` / `HIGH p95` / `dm-2 W`) | `λ = 1.0/s` (`Verified` / `User p95` / `HIGH p95` / `NORMAL p95` / `dm-2 W`) |
|---|---|---|
| `stock_vllm` *(unpaced)* | `192/192` / `2.80 s` / `2.76 s` / `38.55 GiB` | `164/192` (`28` TO) / `18.1 s` / `16.3 s` / `17.5 s` / `33.72 GiB` |
| `stock_vllm_paced` *(static `48`)* | `192/192` / `2.75 s` / `2.53 s` / `38.66 GiB` | `161/192` (`31` TO) / `30.3 s` / `6.08 s` / `21.9 s` / `35.13 GiB` |
| `static_50_50_paced` *(static `48`)* | `192/192` / `2.67 s` / `2.32 s` / `38.86 GiB` | `162/192` (`30` TO) / `29.5 s` / `3.33 s` / `24.7 s` / `34.55 GiB` |
| `copack_v2_elastic` *(static `48`)* | **`192/192` / `2.61 s` / `2.40 s` / `2.04 GiB`** | `161/192` (`31` TO) / `31.2 s` / `2.79 s` / `27.3 s` / `4.86 GiB` |
| **`copack_v2_elastic_unpaced`** *(0 gate)* | `192/192` / `2.71 s` / `2.59 s` / **`2.04 GiB (-94.7%)`** | **`165/192` (`27` TO) / `9.61 s` (<=15s ✅) / `2.63 s` / `5.42 s` / `5.02 GiB (-85.1%)`** |
| `copack_v2_elastic_autopace` *(engine-agnostic auto)* | `192/192` / `6.92 s` / `2.51 s` / **`2.03 GiB (-94.7%)`** | `128/192` (`64` TO) / `47.3 s` / **`2.29 s`** / `47.3 s` / **`4.79 GiB (-85.8%)`** |

*Takeaway:* Under a strict `60 s` real-time SLO, a single `GB10` hits its GPU compute ceiling (~`120–143 gen tok/s` at `91–95%` GPU) at `N = 96` (`t = 0` burst) and `λ = 1.0/s`. **`copack_v2_elastic_unpaced`** (Elastic RAM + native `vLLM` priority + proactive slab reaping, `0` gate wait) is the clear overall winner: it doubles zero-error closed-wave density (`32 → 64`), is the **only** config passing `User p95 <= 15 s` (`9.61 s`) and `HIGH <= 5 s` (`2.63 s`) at `λ = 1.0/s` with the highest completions (`165/192`), and cuts **real physical `dm-2` NVMe writes by `85.1%–94.7%`** (`fadvise_dontneed=True`, `13–92` slabs reaped). Static pacing (`48`) and opt-in engine-agnostic auto-pacing (`--pacing-auto-engage`) trade higher `NORMAL`/`BATCH` gate wait (`17–47 s`) for tighter `HIGH` isolation (`2.29–2.46 s` across every overload point) and preemption safety at `N = 256–512` (Paper 2 `E5b`) or on engines without native priority queues.

---

## Quickstart & Repo Layout

```bash
pip install --no-deps -e .
python3 -m unittest discover -s tests   # full unit suite (C helpers: `make build` on Linux)

# Generate vLLM 0.35.0 elastic Tier-2 config (includes staging-cliff guard)
copack-agents gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-7B-Instruct --max-prompt-tokens 28672 \
  --cpu-gb 4.0 --elastic-init-gb 12.0 --elastic-max-gb 22.0 \
  --exclusive-spill-dir /workspace/kvcache_spill --no-nvme-tier

# Or drop `copackd` in front of any OpenAI-compatible server (default: unpaced --max-inflight 0;
# opt-in engine-agnostic auto-pacing via --pacing-auto-engage or static cap via --max-inflight 48)
copack-agents serve --backend-url http://127.0.0.1:8000 --listen-port 8080
```

- `copack_agents/` — Core stdlib package organized by domain: `common/`, `ipc/` (`BudgetSHM`, `PhaseMapSHM`), `memory/` (`ElasticSlabPool`, `cgroup`, `rebalancer`), `scheduling/` (`QueuePacingGate`, `vLLM` policy), `runtime/` (`copackd`, adapters, coordinator, demo), `telemetry/`, `integrations/` (`openclaw`), `cli.py`, `config.py`.
- `plugins/openclaw/` — Native TypeScript plugins for [local laptops](plugins/openclaw/copack-laptop/) and [DGX Spark](plugins/openclaw/copack-dgx-spark/) + shared core & Node E2E tests.
- `csrc/` — Four C11 helpers (`uffd_daemon`, `merge_diff`, `pagemap_trim`, `memtouch_vsock`).
- `benchmarks/` & `scripts/` — Organized by platform: `spark/`, `firecracker/` (`gcp/`), `vllm/`, and `media/`.
- `results/` — [`paper1_gcp/`](results/paper1_gcp/) (Paper 1 KVM + L4) and [`paper2_dgx_spark/`](results/paper2_dgx_spark/) (Paper 2 DGX Spark E1–E6).
- `paper-v0.0.1/` & `paper-v0.0.2/` — Paper 1 (`arXiv:2612.35695`) and Paper 2 (`v0.0.2`) LaTeX, figure scripts, and PDFs.
- `docs/` — [Replication Guide](docs/REPLICATION_GUIDE.md) and animated breathing trace GIF.
