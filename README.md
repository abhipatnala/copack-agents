# CoPack-Agents

[![CI](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/abhipatnala/copack-agents/actions/workflows/ci.yml)
[![ClawHub](https://img.shields.io/badge/ClawHub-openclaw--copack-111827.svg)](https://clawhub.ai)
[![arXiv Paper 1](https://img.shields.io/badge/arXiv-2612.35695-b31b1b.svg)](https://arxiv.org/abs/2612.35695)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**`copack-agents`** lets you run many stateful AI agents alongside a local LLM server (`vLLM`, Ollama, `llama.cpp`, SGLang, MLX) on a single machine without RAM thrashing, swap storms, or background agents stalling interactive chat.

Built for single-GPU Linux hosts and unified-memory workstations (`TP = 1`: NVIDIA DGX Spark, AMD Strix Halo, Apple Silicon), with **zero external runtime dependencies** in its Python 3.11+ core.

## Why CoPack-Agents?

When multiple coding agents, cron loops, and subagents share one local machine with an LLM server, two failure modes hit immediately:
- **Static memory splits waste RAM or OOM:** LLM KV cache and agent sandboxes peak at opposite times, yet fixed RAM partitions starve whichever pool bursts next.
- **Background work stalls interactive chat:** Cron jobs, batch subagents, and heavy local tools (`exec`, browser, builds) pile up behind a single local LLM queue and thrash host memory.

`copack-agents` solves both via:
1. **Bidirectional Elastic RAM (`BudgetSHM` + `ElasticSlabPool`):** Shifts physical RAM back and forth between Linux `cgroup v2` sandboxes and `vLLM 0.35.0`'s offloaded KV cache via real OS `mmap`/`munmap` slabs, proactively reaping `PHASE_CLOSED` sessions and spilling to NVMe only on eviction.
2. **Engine-Agnostic QoS Proxy (`copackd`):** Drops in front of any OpenAI-compatible local LLM (`vLLM`, Ollama, `llama.cpp`, MLX, SGLang) to classify sessions (`HIGH` interactive / `NORMAL` subagents / `BATCH` crons), cap concurrent heavy tools, and apply optional queue pacing (`--pacing-auto-engage` or native `vLLM` priority).
3. **Zero-Swap MicroVM Freezing (Optional, Standalone Linux KVM):** C11 `userfaultfd` + `O_DIRECT` helpers (`csrc/`) for extreme idle-sandbox RAM overcommit (`500–1,000+` Firecracker microVMs on a zero-swap host). *Not required for `copackd`, elastic `vLLM` + Docker `cgroup v2`, or the OpenClaw plugin.*

---

## Try It in 60 Seconds (No GPU, No vLLM, No Root)

Run the local simulation exercising real OS `mmap`/`munmap` slabs, two-phase conservation, `PhaseMapSHM`, and proactive session reaping:

```bash
git clone https://github.com/abhipatnala/copack-agents.git
cd copack-agents
python3 -m copack_agents.demo --fast   # ~10 s (omit --fast for full ~34 s 3-wave run)
```

---

## How to Use

### 1. Install

```bash
pip install copack-agents              # zero external runtime dependencies (Python 3.11+)
# or from source for local development / running tests:
pip install --no-deps -e .
python3 -m unittest discover -s tests  # verify local test suite (Linux C helpers: `make build`)
```

### 2. Use with OpenClaw (`openclaw-copack`)

Install the unified, zero-dependency TypeScript plugin from [ClawHub](https://clawhub.ai) ([`plugins/openclaw/copack/`](plugins/openclaw/copack/), plugin ID `copack`) — one package adapts automatically (`mode: "auto"`) across any OS and local LLM backend ([full plugin docs](plugins/openclaw/README.md)):

| Mode | Best For | What It Does |
|---|---|---|
| **`qos`** | Any OS (`macOS`, Linux, Windows/WSL) with `Ollama`, `llama.cpp`, `MLX`, LM Studio, SGLang | Engine-agnostic `--pacing-auto-engage` protects `HIGH` interactive chat while shedding `BATCH` crons; `before_tool_call` caps concurrent heavy tools; session end erases `llama-server` KV slots immediately |
| **`elastic`** | Linux unified-memory & single-GPU hosts (`vLLM 0.35.0+` + Docker `cgroup v2`) | Unpaced native-priority `vLLM` (`--max-inflight 0`) + bidirectional KV slabs ↔ `openclaw-sandboxes.slice`; pushes OpenClaw lifecycle hooks into `PhaseMapSHM` for instant slab reaping |

```bash
openclaw plugins install openclaw-copack                              # install from ClawHub
copack-agents openclaw detect                                         # inspect OS, RAM, GPU, local backends
copack-agents openclaw init --profile auto --out-dir ./copack-setup   # generates openclaw.snippet.json + start-copackd.sh
```

### 3. Use Standalone (`copackd` OpenAI Proxy)

Drop `copackd` in front of any OpenAI-compatible local LLM server and point your agents to `http://127.0.0.1:8080/v1`:

```bash
# Default (unpaced native priority — recommended for vLLM):
copack-agents serve --backend-url http://127.0.0.1:8000 --listen-port 8080

# Local laptops / engines without native priority queues (Ollama, llama.cpp, MLX):
copack-agents serve --backend-url http://127.0.0.1:11434 --backend-type ollama \
  --listen-port 8080 --pacing-auto-engage
```

### 4. Generate `vLLM 0.35.0` Elastic Tier-2 KV Config

```bash
copack-agents gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-7B-Instruct --max-prompt-tokens 28672 \
  --cpu-gb 4.0 --elastic-init-gb 12.0 --elastic-max-gb 22.0 \
  --exclusive-spill-dir /workspace/kvcache_spill --no-nvme-tier
```

---

## Papers, Results & Releases

![Live NVIDIA DGX Spark RAM Breathing Trace (3 ↔ 17 GiB)](https://raw.githubusercontent.com/abhipatnala/copack-agents/main/results/paper2_dgx_spark/ram_breathing.gif)

*Live NVIDIA DGX Spark (`GB10`) trace ([`e3_m2m3_full_trace.csv`](results/paper2_dgx_spark/traces/e3_m2m3_full_trace.csv)): inside one fixed `20 GiB` host pool, RAM moves bidirectionally (`3 ↔ 17 GiB`) between the LLM KV cache and an 80-sandbox burst with `0` conservation violations and `0` OOMs.*

- **Experimental Results & Benchmarks:** [results/README.md](results/README.md) — Paper 2 `E1–E5` DGX Spark summary, `E6` 6-way `60 s` real-SLO density sweep, honest trade-offs, and raw datasets ([`paper1_gcp/`](results/paper1_gcp/), [`paper2_dgx_spark/`](results/paper2_dgx_spark/)).
- **Paper 1 (`v0.0.1`):** *CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents* — [arXiv:2612.35695](https://arxiv.org/abs/2612.35695) &middot; [PDF](papers/v0.0.1/main.pdf) &middot; [LaTeX](papers/v0.0.1/main.tex)
- **Paper 2 (`v0.0.2`):** *Elastic Unified-Memory Co-Packing for Multi-Agent LLM Workloads* — [PDF](papers/v0.0.2/main.pdf) &middot; [LaTeX](papers/v0.0.2/main.tex)
- **Release Notes (`v1.0.0`):** [GitHub Releases](https://github.com/abhipatnala/copack-agents/releases) &middot; [Changelog](CHANGELOG.md) &middot; [Security Policy](SECURITY.md)

## Repository Layout

- `copack_agents/` — Core stdlib package (`common/`, `ipc/`, `memory/`, `scheduling/`, `runtime/`, `telemetry/`, `integrations/`, `cli.py`, `config.py`).
- `plugins/openclaw/` — Unified publish-ready TypeScript plugin ([`openclaw-copack`](plugins/openclaw/copack/), `qos` & `elastic` modes) + Node E2E and `npm pack` tests.
- `csrc/` — Optional C11 Linux KVM helpers (`uffd_daemon`, `merge_diff`, `pagemap_trim`, `memtouch_vsock`) used only by the standalone Firecracker microVM coordinator (not needed for `copackd` or OpenClaw).
- `benchmarks/` & `scripts/` — Evaluation harnesses and launch scripts (`spark/`, `firecracker/`, `gcp/`, `vllm/`).
- `results/` — [Benchmark summary](results/README.md) and raw datasets (`paper1_gcp/`, `paper2_dgx_spark/`).
- `papers/` — Paper LaTeX sources, figure generators (`make figures`), and compiled PDFs (`v0.0.1/`, `v0.0.2/`).
