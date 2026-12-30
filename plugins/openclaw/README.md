# CoPack-Agents Plugins for OpenClaw

Two native, zero-dependency TypeScript plugins connecting [OpenClaw](https://openclaw.ai) multi-agent fleets to `copack-agents` (`copackd`) across both major local hardware deployments:

| Feature | Case 1: `copack-laptop` | Case 2: `copack-dgx-spark` |
|---|---|---|
| **Hardware / OS** | MacBook Pro / Mac Studio (macOS), WSL, Linux laptops | NVIDIA DGX Spark (`GB10`), AMD Strix Halo (Linux `cgroup v2`) |
| **Local LLM Backends** | Ollama, `llama.cpp` (`llama-server`), MLX, LM Studio | `vLLM 0.35.0+` (with `ElasticRAMSlabTierManager`), `SGLang` |
| **Admission Regime** | `--pacing-auto-engage` (engine-agnostic; protects `HIGH` chat on non-priority backends) | `--max-inflight 0` (unpaced native-priority pass-through; Paper 2 real-SLO winner) |
| **Memory Coordination** | macOS/POSIX pressure-aware heavy-tool admission (`before_tool_call` gate) | Bidirectional `mmap`/`munmap` KV slabs ↔ Linux Docker `cgroup v2` slice (`openclaw-sandboxes.slice`) |
| **Dead-Subagent Cleanup** | Instant `llama-server` `POST /slots/{id}?action=erase` on `subagent_ended` / `session_end` | Instant `PHASE_CLOSED` in `PhaseMapSHM` → proactive Tier-2 slab reaping & `munmap()` |
| **Agent Tools** | `copack_laptop_status`, `copack_reap_session` | `copack_elastic_status`, `copack_reap_session` |

## Auto-Detect Your Host & Generate Config

```bash
# 1. Inspect OS, RAM, GPU, cgroup v2, and running local LLM servers
copack-agents openclaw detect

# 2. Generate ready-to-use OpenClaw snippet + start-copackd.sh
copack-agents openclaw init --profile auto --out-dir ./openclaw-copack-setup
```

## Official OpenClaw Lifecycle Hooks Used

Both plugins register standard OpenClaw hooks via `api.on(...)` (`openclaw.plugin.json` manifest, zero runtime npm dependencies):
- `subagent_spawned` → registers child session (`NORMAL` QoS)
- `llm_input` / `llm_output` → classifies session QoS (`main`/messaging → `HIGH`, `subagent` → `NORMAL`, `cron`/heartbeat → `BATCH`) and updates `PHASE_THINKING` / `PHASE_IDLE`
- `before_tool_call` / `after_tool_call` → updates `PHASE_ACTING`, gates concurrent heavy tools (`exec`, `bash`, `browser`, `playwright`, `docker`) via `copackd`, and records actual tool-duration EWMAs
- `subagent_ended` / `session_end` → immediately triggers `DELETE /v1/copack/agents/<sessionKey>` for instant KV slot erasure (`llama-server`) or proactive Tier-2 slab reaping (`vLLM`)

## Running the End-to-End Test Suite

```bash
# Python unit + HTTP API + CLI tests
python3 -m unittest tests/test_openclaw_integration.py -v

# Node.js end-to-end plugin tests (spawns live copackd + mock llama-server & vLLM!)
node --test plugins/openclaw/tests/openclaw_plugins.test.ts
```
