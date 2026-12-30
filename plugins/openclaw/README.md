# OpenClaw Plugin (`copack-agents`)

A single self-contained, zero-dependency TypeScript plugin ([`copack-agents/`](copack-agents/)) that connects [OpenClaw](https://openclaw.ai) multi-agent fleets to `copackd` across any OS and local LLM backend:

| Mode (`config.mode`) | Target Setup | Key Capabilities |
|---|---|---|
| **`qos`** | Any OS (`macOS`, Linux, Windows/WSL) with `Ollama`, `llama.cpp`, `MLX`, LM Studio, SGLang | `HIGH`/`NORMAL`/`BATCH` QoS classification, `--pacing-auto-engage` protection for interactive chat, `before_tool_call` heavy-tool concurrency gating, instant `llama-server` KV slot erasure |
| **`elastic`** | Linux unified-memory & single-GPU workstations (`vLLM 0.35.0+` + Docker `cgroup v2`) | Unpaced native-priority `vLLM` (`--max-inflight 0`), real-time `PhaseMapSHM` transitions, instant `PHASE_CLOSED` Tier-2 `mmap`/`munmap` slab reaping, bidirectional KV ↔ `openclaw-sandboxes.slice` RAM telemetry |
| **`auto`** *(default)* | Automatically switches between `qos` and `elastic` based on live `copackd` capabilities | Zero manual hardware configuration |

## Local Development & Testing

```bash
# Run the full Node.js E2E test suite (live Python copackd + npm pack self-contained tarball test):
node --test plugins/openclaw/tests/openclaw_plugins.test.ts

# Link locally into OpenClaw:
openclaw plugins install --link ./plugins/openclaw/copack-agents
```

## Publishing to npm & ClawHub

[`plugins/openclaw/copack-agents/`](copack-agents/) is a self-contained npm & ClawHub package (zero imports outside its package root):

```bash
cd plugins/openclaw/copack-agents

# 1. Build compiled ESM JS runtime (dist/) and verify tarball contents
npm run build
npm pack --dry-run

# 2. Publish to npm
npm login
npm publish --access public

# 3. Validate and publish to ClawHub
npm i -g clawhub
clawhub login
clawhub package publish . --family code-plugin --dry-run
clawhub package publish . --family code-plugin
```
