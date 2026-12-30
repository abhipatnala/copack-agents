# CoPack OpenClaw Plugin — Local Laptops (`copack-laptop`)

Designed for **macOS (Apple Silicon MacBook Pro / Mac Studio)**, Windows WSL, and Linux laptops running **Ollama**, **`llama.cpp` (`llama-server`)**, **MLX**, or **LM Studio** alongside multiple OpenClaw agents, cron jobs, and spawned subagents.

## What It Solves on Laptops

1. **Interactive chat never freezes behind background agents:** Ollama, `llama.cpp`, and MLX lack native priority queues. Pairing `copack-laptop` with `copack-agents serve --pacing-auto-engage` automatically classifies OpenClaw's main chat (`main` / Telegram / WhatsApp / Slack / Discord) as `HIGH` (bypass), spawned subagents as `NORMAL`, and cron/heartbeat loops as `BATCH` (shed whenever TTFT degrades).
2. **Prevents swap storms during parallel subagent tool bursts:** `before_tool_call` gates heavy local tools (`exec`, `bash`, `browser`, `playwright`, `docker`) through `copackd`'s `ToolConcurrencyGate`, keeping dedicated reserve slots for `HIGH` interactive work while queueing or shedding `BATCH` bursts under macOS memory pressure.
3. **Instant KV slot reclamation (`llama-server`):** When `subagent_ended` or `session_end` fires, `copack-laptop` calls `DELETE /v1/copack/agents/<sessionKey>`, triggering `POST /slots/{id}?action=erase` on `llama-server` immediately.

## 60-Second Setup

### 1. Generate config & start `copackd`
```bash
# Ollama (default :11434)
copack-agents openclaw init --profile laptop --backend-type ollama --out-dir ./openclaw-copack-setup

# Or llama.cpp llama-server (with instant KV slot erasure!)
copack-agents openclaw init --profile laptop --backend-type llamacpp --backend-url http://127.0.0.1:8081 --out-dir ./openclaw-copack-setup

# Launch copackd
./openclaw-copack-setup/start-copackd.sh
```

### 2. Install the plugin in OpenClaw
```bash
openclaw plugins install ./plugins/openclaw/copack-laptop
```

Merge the generated `./openclaw-copack-setup/openclaw.snippet.json` into your `~/.openclaw/openclaw.json`, then restart the OpenClaw Gateway.

### 3. Verify inside OpenClaw
Ask your agent to run `copack_laptop_status`, or query directly:
```bash
curl -s http://127.0.0.1:8089/v1/copack/status | python3 -m json.tool
```
