// Auto-generated from src/ by scripts/build.mjs — do not edit directly.
/**
 * Unified CoPack-Agents Plugin for OpenClaw (`copack-agents`).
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
 *
 * Security boundary (session-scoped reaping):
 *   - `copack_reap_session` is bound exclusively to the invoking session from
 *     OpenClaw's authenticated tool context (fails closed if caller identity is
 *     unavailable; never accepts a model-supplied target session).
 *   - Cross-session cleanup (`copack_admin_reap_session`) is disabled by default
 *     and exposed only when `allowAdminReap: true`, `toolCtx.senderIsOwner === true`,
 *     and a server-verified `adminToken` is configured.
 */

import {
  CoPackClient,
  attachCoPackLifecycleHooks,
  formatCoPackStatus,
  recordReapAudit,
  resolveTrustedToolSession,
                         
                                
                           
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
  id: "copack-agents",
  name: "CoPack-Agents",
  description:
    "Protects interactive OpenClaw chat via QoS session classification, heavy-tool concurrency gating, and (on Linux vLLM + cgroup v2 hosts) bidirectional elastic KV-sandbox RAM sharing and instant slab reaping.",

  register(api                   )       {
    const cfg = (api.pluginConfig ?? {})                      ;
    const configuredMode             = cfg.mode ?? "auto";
    const sliceName = cfg.sandboxCgroupSlice ?? "openclaw-sandboxes.slice";
    const backendLabel = cfg.backendType ?? "auto";
    const allowAdminReap = cfg.allowAdminReap === true;
    const hasAdminToken = Boolean(cfg.adminToken && cfg.adminToken.trim().length > 0);

    const client = new CoPackClient({
      copackUrl: cfg.copackUrl ?? "http://127.0.0.1:8089",
      controlToken: cfg.controlToken,
      // Scope adminToken strictly to opt-in cross-session administrative cleanup;
      // never pass or retain it in the client when allowAdminReap is disabled.
      adminToken: allowAdminReap ? cfg.adminToken : undefined,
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

    // Routine cleanup: strictly self-scoped via authenticated OpenClaw tool context.
    // Fails closed (returns null) if caller identity is unavailable.
    api.registerTool((toolCtx                     ) => {
      const invokingSession = resolveTrustedToolSession(toolCtx);
      const caller = toolCtx?.requesterSenderId ?? "unknown";
      const isOwner = toolCtx?.senderIsOwner === true;
      if (!invokingSession) {
        recordReapAudit(api.logger, {
          action: "register_copack_reap_session",
          caller,
          invokingSession: null,
          targetSession: null,
          senderIsOwner: isOwner,
          authorized: false,
          reason: "missing_trusted_caller_context",
          result: "tool_withheld_fail_closed",
        });
        return null;
      }

      return {
        name: "copack_reap_session",
        description:
          "Close and reap ONLY the current invoking OpenClaw session in CoPack, releasing its heavy-tool leases and freeing its KV-cache slot/slabs. Always bound to trusted caller identity.",
        parameters: {
          type: "object",
          properties: {},
          additionalProperties: false,
        },
        async execute(_id, params) {
          toolCtx.assertInvocationCurrent?.();
          const currentSession = resolveTrustedToolSession(toolCtx);
          if (!currentSession) {
            recordReapAudit(api.logger, {
              action: "copack_reap_session",
              caller,
              invokingSession: null,
              targetSession: null,
              senderIsOwner: isOwner,
              authorized: false,
              reason: "missing_trusted_caller_context",
              result: "denied",
            });
            return {
              content: [
                {
                  type: "text",
                  text: "Denied: trusted caller session identity is unavailable (fail-closed).",
                },
              ],
              details: { closed: false, authorized: false, reason: "missing_trusted_caller_context" },
            };
          }

          // Defense in depth: reject any unexpected model-supplied target parameter.
          const suppliedTarget =
            params && typeof params.sessionKey === "string"
              ? params.sessionKey.trim()
              : "";
          if (suppliedTarget && suppliedTarget !== currentSession) {
            recordReapAudit(api.logger, {
              action: "copack_reap_session",
              caller,
              invokingSession: currentSession,
              targetSession: suppliedTarget,
              senderIsOwner: isOwner,
              authorized: false,
              reason: "cross_session_target_rejected",
              result: "denied",
            });
            return {
              content: [
                {
                  type: "text",
                  text: "Denied: copack_reap_session may only reap the invoking session. Cross-session cleanup requires an authorized administrator.",
                },
              ],
              details: {
                closed: false,
                authorized: false,
                reason: "cross_session_target_rejected",
                invokingSession: currentSession,
                targetSession: suppliedTarget,
              },
            };
          }

          const res = await client.closeOwnSession(currentSession, caller);
          const authorized = res.status !== 401 && res.status !== 403;
          recordReapAudit(api.logger, {
            action: "copack_reap_session",
            caller,
            invokingSession: currentSession,
            targetSession: currentSession,
            senderIsOwner: isOwner,
            authorized,
            reason: res.ok ? "self_session_reap" : (res.code ?? `http_${res.status}`),
            result: res.ok ? "closed" : (authorized ? "daemon_error" : "denied_by_daemon"),
          });
          return {
            content: [
              {
                type: "text",
                text: res.ok
                  ? `Closed and reaped invoking CoPack session '${currentSession}'.`
                  : !authorized
                    ? `Denied by CoPack daemon (${res.code ?? res.status}) while reaping '${currentSession}'.`
                    : `Failed to reach CoPack daemon while reaping '${currentSession}'.`,
              },
            ],
            details: {
              closed: res.ok,
              authorized,
              status: res.status,
              sessionKey: currentSession,
            },
          };
        },
      };
    }, { name: "copack_reap_session" });

    // Administrative cross-session cleanup: disabled by default and strictly limited
    // to authenticated owner sessions when allowAdminReap=true AND adminToken is set.
    api.registerTool((toolCtx                     ) => {
      const invokingSession = resolveTrustedToolSession(toolCtx);
      const caller = toolCtx?.requesterSenderId ?? "unknown";
      const isOwner = toolCtx?.senderIsOwner === true;

      if (!allowAdminReap || !isOwner || !invokingSession || !hasAdminToken) {
        return null;
      }

      return {
        name: "copack_admin_reap_session",
        description:
          "Administrator-only: close and reap a specified OpenClaw session in CoPack. Requires authenticated owner context, allowAdminReap=true, and server-verified adminToken.",
        parameters: {
          type: "object",
          properties: {
            sessionKey: {
              type: "string",
              description: "Target OpenClaw sessionKey to close and reap (admin-only).",
            },
          },
          required: ["sessionKey"],
          additionalProperties: false,
        },
        async execute(_id, params) {
          toolCtx.assertInvocationCurrent?.();
          const currentSession = resolveTrustedToolSession(toolCtx);
          const targetKey = String(params?.sessionKey ?? "").trim();

          if (!allowAdminReap || toolCtx?.senderIsOwner !== true || !currentSession || !hasAdminToken) {
            recordReapAudit(api.logger, {
              action: "copack_admin_reap_session",
              caller,
              invokingSession: currentSession,
              targetSession: targetKey || null,
              senderIsOwner: toolCtx?.senderIsOwner === true,
              authorized: false,
              reason: "admin_privilege_required",
              result: "denied",
            });
            return {
              content: [
                {
                  type: "text",
                  text: "Denied: cross-session reap requires authenticated owner context, allowAdminReap=true, and configured adminToken.",
                },
              ],
              details: { closed: false, authorized: false, reason: "admin_privilege_required" },
            };
          }

          if (!targetKey) {
            return {
              content: [{ type: "text", text: "Error: target sessionKey is required." }],
              details: { closed: false, authorized: false, reason: "missing_target_session" },
            };
          }

          const res = await client.adminCloseSession(targetKey, currentSession, caller);
          const authorized = res.status !== 401 && res.status !== 403;
          recordReapAudit(api.logger, {
            action: "copack_admin_reap_session",
            caller,
            invokingSession: currentSession,
            targetSession: targetKey,
            senderIsOwner: true,
            authorized,
            reason: res.ok
              ? (targetKey === currentSession ? "self_session_reap" : "authorized_admin_cross_session_reap")
              : (res.code ?? `http_${res.status}`),
            result: res.ok ? "closed" : (authorized ? "daemon_error" : "denied_by_daemon"),
          });
          return {
            content: [
              {
                type: "text",
                text: res.ok
                  ? `Administrator closed and reaped CoPack session '${targetKey}'.`
                  : !authorized
                    ? `Denied by CoPack daemon (${res.code ?? res.status}) for target '${targetKey}'.`
                    : `Failed to reach CoPack daemon while reaping '${targetKey}'.`,
              },
            ],
            details: {
              closed: res.ok,
              authorized,
              status: res.status,
              invokingSession: currentSession,
              sessionKey: targetKey,
            },
          };
        },
      };
    }, { name: "copack_admin_reap_session", optional: true });

    api.logger?.info?.(
      `[copack] Active -> ${client.baseUrl} (mode=${configuredMode}, backend=${backendLabel}, toolGate=${String(cfg.enableToolGate ?? true)}, adminReap=${String(allowAdminReap && hasAdminToken)})`,
    );
  },
};

export default copackPlugin;
