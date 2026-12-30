/**
 * OpenClaw Plugin — Case 1: Local Laptops (macOS Apple Silicon / Windows-WSL / Linux)
 * with Ollama, llama.cpp (`llama-server`), MLX, or LM Studio.
 *
 * Bridges OpenClaw's session, LLM, tool, and subagent lifecycle hooks to `copackd`
 * running with engine-agnostic `--pacing-auto-engage` and RAM-aware heavy-tool gating:
 *   - Interactive chat (`main`, Telegram/WhatsApp/Discord/Slack) -> HIGH QoS
 *   - Spawned subagents (`sessions_spawn`) -> NORMAL QoS, instant slot erase on end
 *   - Cron / heartbeat / scheduled background jobs -> BATCH QoS (shed under pressure)
 */

import {
  CoPackClient,
  attachCoPackLifecycleHooks,
  formatCoPackStatus,
  type OpenClawPluginApi,
  type OpenClawPluginDefinition,
} from "../../shared/copack-core.ts";

export interface CoPackLaptopConfig {
  copackUrl?: string;
  adminToken?: string;
  backendType?: "ollama" | "llamacpp" | "mlx" | "generic";
  enableToolGate?: boolean;
  heavyToolTimeoutMs?: number;
  blockOnToolReject?: boolean;
  heavyTools?: string[];
  reapOnSubagentEnd?: boolean;
  reapOnSessionEnd?: boolean;
  highPatterns?: string[];
  batchPatterns?: string[];
  failOpen?: boolean;
}

const DEFAULT_HEAVY_TOOLS = [
  "exec",
  "bash",
  "shell",
  "browser",
  "playwright",
  "docker",
];

const copackLaptopPlugin: OpenClawPluginDefinition = {
  id: "copack-laptop",
  name: "CoPack for Local Laptops (Ollama / llama.cpp / MLX)",
  description:
    "Protects interactive OpenClaw chat on local laptops via engine-agnostic auto-pacing, llama-server KV slot erasure on subagent exit, and memory-aware heavy-tool gating.",

  register(api: OpenClawPluginApi): void {
    const cfg = (api.pluginConfig ?? {}) as CoPackLaptopConfig;
    const backendLabel = cfg.backendType ?? "ollama";
    const client = new CoPackClient({
      copackUrl: cfg.copackUrl ?? "http://127.0.0.1:8089",
      adminToken: cfg.adminToken,
      failOpen: cfg.failOpen ?? true,
      logger: api.logger,
    });

    attachCoPackLifecycleHooks(api, client, {
      enableToolGate: cfg.enableToolGate ?? true,
      heavyTools: cfg.heavyTools ?? DEFAULT_HEAVY_TOOLS,
      heavyToolTimeoutMs: cfg.heavyToolTimeoutMs ?? 15000,
      blockOnToolReject: cfg.blockOnToolReject ?? true,
      neverBlockHighQoS: true,
      reapOnSubagentEnd: cfg.reapOnSubagentEnd ?? true,
      reapOnSessionEnd: cfg.reapOnSessionEnd ?? true,
      highPatterns: cfg.highPatterns,
      batchPatterns: cfg.batchPatterns,
    });

    api.registerTool({
      name: "copack_laptop_status",
      description:
        "Inspect live CoPack laptop proxy telemetry: auto-pacing state, active sessions by QoS (HIGH/NORMAL/BATCH), heavy-tool concurrency gate, and host memory pressure.",
      parameters: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      async execute() {
        const status = await client.getStatus();
        return {
          content: [
            {
              type: "text",
              text: formatCoPackStatus(status, `Laptop/${backendLabel}`),
            },
          ],
          details: status ?? undefined,
        };
      },
    });

    api.registerTool({
      name: "copack_reap_session",
      description:
        "Explicitly close an OpenClaw session in CoPack, releasing any held heavy-tool leases and erasing its llama-server KV slot if using llama.cpp.",
      parameters: {
        type: "object",
        properties: {
          sessionKey: {
            type: "string",
            description: "The OpenClaw sessionKey or agentId to close and reap.",
          },
        },
        required: ["sessionKey"],
        additionalProperties: false,
      },
      async execute(_id, params) {
        const key = String(params.sessionKey ?? "").trim();
        if (!key) {
          return {
            content: [{ type: "text", text: "Error: sessionKey is required." }],
          };
        }
        const ok = await client.closeAgent(key);
        return {
          content: [
            {
              type: "text",
              text: ok
                ? `Closed and reaped CoPack session '${key}'.`
                : `Failed to reach CoPack daemon while reaping '${key}'.`,
            },
          ],
          details: { closed: ok, sessionKey: key },
        };
      },
    });

    api.logger?.info?.(
      `[copack-laptop] Active -> ${client.baseUrl} (backend=${backendLabel}, toolGate=${String(cfg.enableToolGate ?? true)})`,
    );
  },
};

export default copackLaptopPlugin;
