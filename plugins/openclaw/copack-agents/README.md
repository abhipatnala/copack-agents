# `copack-agents` — CoPack-Agents Plugin for OpenClaw

Zero-dependency plugin (`id: "copack-agents"`) connecting [OpenClaw](https://openclaw.ai) multi-agent fleets to [`copack-agents`](https://github.com/abhipatnala/copack-agents) (`copackd`).

One plugin adapts automatically (`mode: "auto"`) to any local hardware and OpenAI-compatible LLM engine:

- **`qos` mode (macOS, Linux, Windows/WSL — Ollama, `llama.cpp`, MLX, LM Studio, SGLang):**
  - Classifies sessions into `HIGH` (main / messaging chat), `NORMAL` (spawned subagents), and `BATCH` (cron / heartbeats).
  - Pairs with `copackd --pacing-auto-engage` so background subagent or cron bursts never stall interactive chat.
  - Gates concurrent heavy tools (`exec`, `browser`, `playwright`, `docker`) via `before_tool_call` to prevent swap storms (never blocks `HIGH` sessions).
  - Immediately erases `llama-server` KV slots on `subagent_ended` and `session_end`.
- **`elastic` mode (Linux unified-memory & single-GPU hosts — `vLLM 0.35.0+` + Docker `cgroup v2`):**
  - Everything in `qos` mode, plus real-time `PhaseMapSHM` transitions (`THINKING` → `ACTING` → `CLOSED`), per-agent tool-duration EWMA updates for `auto_belady`, instant `PHASE_CLOSED` Tier-2 KV slab reaping, and live `BudgetSHM` ↔ `openclaw-sandboxes.slice` elastic RAM telemetry.
  - Pairs with unpaced native-priority `vLLM` (`--max-inflight 0`).

## Install

```bash
# From ClawHub:
openclaw plugins install clawhub:@abhipatnala/copack-agents

# Or directly from a local clone of copack-agents:
openclaw plugins install ./plugins/openclaw/copack-agents
```

## Quick Setup with `copack-agents`

```bash
pip install copack-agents
copack-agents openclaw detect                                        # inspect OS, RAM, GPU, local backends
copack-agents openclaw init --profile auto --out-dir ./copack-setup  # generates openclaw.snippet.json + start-copackd.sh
./copack-setup/start-copackd.sh
```

Merge `./copack-setup/openclaw.snippet.json` into `~/.openclaw/openclaw.json`, then restart OpenClaw.

## Minimal OpenClaw Config

```json
{
  "plugins": {
    "entries": {
      "copack-agents": {
        "enabled": true,
        "config": {
          "mode": "auto",
          "copackUrl": "http://127.0.0.1:8089",
          "enableToolGate": true,
          "failOpen": true
        }
      }
    }
  }
}
```

## Tools & Security Model

- **Transport & credential isolation:** `copackUrl` permits plaintext `http://` **only** for validated loopback hosts (`localhost`, `127.0.0.0/8`, `::1`) and requires `https://` for remote daemons. All requests set `redirect: "error"` and pin target paths to the validated origin. Routine telemetry/lifecycle/tool-gate calls use optional `controlToken` (`X-CoPack-Control-Token`, never valid for cross-session reaping); `adminToken` (`X-CoPack-Admin-Token`) is retained and sent **only** on explicit cross-session `copack_admin_reap_session` calls when `allowAdminReap: true`.
- `copack_status` — Read-only telemetry showing live effective mode (`qos` or `elastic`), active sessions by QoS, pacing state, heavy-tool gate utilization, host memory pressure, and (in `elastic` mode) `BudgetSHM` Tier-2 slab / `cgroup v2` metrics.
- `copack_reap_session` — Closes and reaps **only the invoking session**, bound strictly to OpenClaw's authenticated tool execution context (`toolCtx.sessionKey`) with a session-scoped HMAC proof verified by `copackd`. Accepts no model-supplied target parameter and fails closed (tool withheld) if caller identity is unavailable.
- `copack_admin_reap_session` *(disabled by default)* — Optional cross-session administrative cleanup exposed **only** when `allowAdminReap: true`, `toolCtx.senderIsOwner === true`, and `adminToken` matches `copackd --admin-token`. Every allowed and denied reap decision is audit-logged without logging tokens.
