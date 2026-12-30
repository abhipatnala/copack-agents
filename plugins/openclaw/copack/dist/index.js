// Auto-generated from src/ by scripts/build.mjs — do not edit directly.
/**
 * Unified CoPack-Agents Plugin for OpenClaw (`openclaw-copack`, id: `copack`).
 *
 * Works across any OS and local OpenAI-compatible inference engine with two
 * capability modes (auto-detected by default via `mode: "auto"`):
 *   - `qos`     — Engine-agnostic QoS session classification (HIGH/NORMAL/BATCH),
 *                 RAM-aware heavy-tool concurrency gating, and immediate KV slot
 *                 erasure on `llama-server` (`Ollama`, `llama.cpp`, `MLX`, LM Studio).
 *   - `elastic` — Everything in `qos` plus real-time `PhaseMapSHM` lifecycle transitions
 *                 (`THINKING` -> `ACTING` -> `CLOSED`), proactive Tier-2 `mmap`/`munmap`
 *                 KV slab reaping, and Linux `cgroup v2` bidirectional RAM telemetry
 *                 (`vLLM 0.35.0+` + Docker `openclaw-sandboxes.slice`).
 */

import {
  CoPackClient,
  attachCoPackLifecycleHooks,
  formatCoPackStatus,
                         
                                
} from "./core.js";

export * from "./core.js";

                                                    

                                     
                    
                     
                      
                                                                                       
                              
                           
                              
                              
                        
                              
                             
                          
                           
                     
 

const DEFAULT_HEAVY_TOOLS = [
  "exec",
  "bash",
  "shell",
  "browser",
  "playwright",
  "docker",
];

function extractBackendType(status                                )                     {
  if (!status) return undefined;
  if (typeof status.backend === "string") return status.backend;
  if (status.backend && typeof status.backend === "object") {
    const t = (status.backend                           ).type;
    if (typeof t === "string" && t.length > 0) return t;
  }
  return undefined;
}

export function resolveEffectiveMode(
  configuredMode            ,
  status                                ,
)                    {
  if (configuredMode === "qos" || configuredMode === "elastic") {
    return configuredMode;
  }
  if (status && (status.budget_shm != null || status.elastic != null)) {
    return "elastic";
  }
  const backendType = extractBackendType(status);
  const pacing = status?.pacing_gate                                       ;
  if (backendType === "vllm" && pacing?.enabled === false) {
    return "elastic";
  }
  return "qos";
}

const copackPlugin                           = {
  id: "copack",
  name: "CoPack-Agents (QoS Pacing & Elastic KV-Sandbox RAM)",
  description:
    "Protects interactive OpenClaw chat via QoS session classification, heavy-tool concurrency gating, and (on Linux vLLM + cgroup v2 hosts) bidirectional elastic KV-sandbox RAM sharing and instant slab reaping.",

  register(api                   )       {
    const cfg = (api.pluginConfig ?? {})                      ;
    const configuredMode             = cfg.mode ?? "auto";
    const sliceName = cfg.sandboxCgroupSlice ?? "openclaw-sandboxes.slice";
    const backendLabel = cfg.backendType ?? "auto";

    const client = new CoPackClient({
      copackUrl: cfg.copackUrl ?? "http://127.0.0.1:8089",
      adminToken: cfg.adminToken,
      failOpen: cfg.failOpen ?? true,
      logger: api.logger,
    });

    const isExplicitElastic = configuredMode === "elastic";

    attachCoPackLifecycleHooks(api, client, {
      enableToolGate: cfg.enableToolGate ?? true,
      heavyTools: cfg.heavyTools ?? DEFAULT_HEAVY_TOOLS,
      heavyToolTimeoutMs: cfg.heavyToolTimeoutMs ?? (isExplicitElastic ? 20000 : 15000),
      blockOnToolReject: cfg.blockOnToolReject ?? !isExplicitElastic,
      neverBlockHighQoS: true,
      reapOnSubagentEnd: cfg.reapOnSubagentEnd ?? true,
      reapOnSessionEnd: cfg.reapOnSessionEnd ?? true,
      highPatterns: cfg.highPatterns,
      batchPatterns: cfg.batchPatterns,
    });

    api.registerTool({
      name: "copack_status",
      description:
        "Inspect live CoPack daemon telemetry: active mode (qos or elastic), sessions by QoS (HIGH/NORMAL/BATCH), pacing and heavy-tool concurrency gate, host memory pressure, and (in elastic mode) BudgetSHM Tier-2 KV slabs and cgroup v2 sandbox RAM.",
      parameters: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      async execute() {
        const status = await client.getStatus();
        const effectiveMode = resolveEffectiveMode(configuredMode, status);
        const engine =
          backendLabel !== "auto"
            ? backendLabel
            : (extractBackendType(status) ?? (effectiveMode === "elastic" ? "vllm" : "local"));
        const header =
          effectiveMode === "elastic"
            ? `elastic / ${engine} / ${sliceName}`
            : `qos / ${engine}`;
        return {
          content: [
            {
              type: "text",
              text: formatCoPackStatus(status, header),
            },
          ],
          details: status
            ? { ...status, effective_mode: effectiveMode }
            : { effective_mode: effectiveMode },
        };
      },
    });

    api.registerTool({
      name: "copack_reap_session",
      description:
        "Immediately close an OpenClaw session in CoPack, releasing held heavy-tool leases, emitting PHASE_CLOSED to PhaseMapSHM (reaping vLLM Tier-2 KV slabs), or erasing its llama-server KV slot.",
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
      `[copack] Active -> ${client.baseUrl} (mode=${configuredMode}, backend=${backendLabel}, toolGate=${String(cfg.enableToolGate ?? true)})`,
    );
  },
};

export default copackPlugin;
