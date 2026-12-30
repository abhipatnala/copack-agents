/**
 * OpenClaw Plugin — Case 2: NVIDIA DGX Spark & Linux Unified-Memory Workstations
 * (`vLLM 0.35.0+` + elastic `mmap`/`munmap` Tier-2 KV slabs + Docker `cgroup v2`).
 *
 * Bridges OpenClaw's real-time agent/subagent lifecycle to `copackd` (`--max-inflight 0`
 * unpaced native-priority pass-through + `PhaseMapSHM` + `BudgetSHM` v2):
 *   - `llm_input`       -> PHASE_THINKING + QoS classification (HIGH / NORMAL / BATCH)
 *   - `before_tool_call`-> PHASE_ACTING + Linux cgroup v2 PSI-aware heavy-tool admission
 *   - `after_tool_call` -> updates per-agent observed tool duration EWMA for auto_belady
 *   - `subagent_ended`  -> immediate PHASE_CLOSED -> proactive Tier-2 KV slab reaping + munmap
 *   - `session_end`     -> immediate PHASE_CLOSED -> proactive Tier-2 KV slab reaping + munmap
 */

import {
  CoPackClient,
  attachCoPackLifecycleHooks,
  formatCoPackStatus,
  type OpenClawPluginApi,
  type OpenClawPluginDefinition,
} from "../../shared/copack-core.ts";

export interface CoPackDgxSparkConfig {
  copackUrl?: string;
  adminToken?: string;
  sandboxCgroupSlice?: string;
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

const copackDgxSparkPlugin: OpenClawPluginDefinition = {
  id: "copack-dgx-spark",
  name: "CoPack for DGX Spark & Linux Unified-Memory (vLLM + Elastic Slabs)",
  description:
    "Connects OpenClaw sessions and Linux Docker sandboxes to CoPack's bidirectional mmap/munmap KV-Sandbox slab swapping, PhaseMapSHM proactive reaping, and unpaced native-priority vLLM serving.",

  register(api: OpenClawPluginApi): void {
    const cfg = (api.pluginConfig ?? {}) as CoPackDgxSparkConfig;
    const sliceName = cfg.sandboxCgroupSlice ?? "openclaw-sandboxes.slice";
    const client = new CoPackClient({
      copackUrl: cfg.copackUrl ?? "http://127.0.0.1:8089",
      adminToken: cfg.adminToken,
      failOpen: cfg.failOpen ?? true,
      logger: api.logger,
    });

    attachCoPackLifecycleHooks(api, client, {
      enableToolGate: cfg.enableToolGate ?? true,
      heavyTools: cfg.heavyTools ?? DEFAULT_HEAVY_TOOLS,
      heavyToolTimeoutMs: cfg.heavyToolTimeoutMs ?? 20000,
      blockOnToolReject: cfg.blockOnToolReject ?? false,
      neverBlockHighQoS: true,
      reapOnSubagentEnd: cfg.reapOnSubagentEnd ?? true,
      reapOnSessionEnd: cfg.reapOnSessionEnd ?? true,
      highPatterns: cfg.highPatterns,
      batchPatterns: cfg.batchPatterns,
    });

    api.registerTool({
      name: "copack_elastic_status",
      description:
        "Inspect live DGX Spark elastic unified-memory state: BudgetSHM Tier-2 KV slabs & hit rate, openclaw-sandboxes.slice cgroup v2 working RAM & PSI, active sessions by QoS, and vLLM queue/pacing metrics.",
      parameters: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      async execute() {
        const status = await client.getStatus();
        const header = `DGX Spark / ${sliceName}`;
        return {
          content: [
            {
              type: "text",
              text: formatCoPackStatus(status, header),
            },
          ],
          details: status ?? undefined,
        };
      },
    });

    api.registerTool({
      name: "copack_reap_session",
      description:
        "Emit PHASE_CLOSED to PhaseMapSHM for an OpenClaw session so CoPack immediately reaps its Tier-2 KV blocks and munmaps emptied OS slabs.",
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
                ? `Emitted PHASE_CLOSED and reaped Tier-2 KV slabs for session '${key}'.`
                : `Failed to reach CoPack daemon while reaping '${key}'.`,
            },
          ],
          details: { closed: ok, sessionKey: key },
        };
      },
    });

    api.logger?.info?.(
      `[copack-dgx-spark] Active -> ${client.baseUrl} (slice=${sliceName}, reapOnSubagentEnd=${String(cfg.reapOnSubagentEnd ?? true)})`,
    );
  },
};

export default copackDgxSparkPlugin;
