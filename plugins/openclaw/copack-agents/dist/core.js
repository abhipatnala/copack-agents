// Auto-generated from src/ by scripts/build.mjs — do not edit directly.
/**
 * Shared zero-dependency TypeScript core for CoPack-Agents OpenClaw plugins.
 *
 * Compatible with OpenClaw's native plugin loader (`openclaw.plugin.json` +
 * `register(api)`) and runs directly under Node 22+/26+ with zero npm runtime
 * dependencies.
 */

                                                   
                                                                   

                                      
                   
                      
                     
                 
                     
                     
 

                                    
                    
                      
                                   
                 
                 
                    
                  
                        
                      
                           
                            
                      
                   
                  
                 
 

                                           
                  
                       
 

                                     
                                                 
                                    
 

                                   
               
                      
                                      
            
                       
                                    
                                                        
 

                                      
                      
                   
                        
                          
                             
                          
                       
                                       
 

                                   
                           
                                         

                                                  
                
                   
                     
 

                                 
                                               
                                               
                                                
                                                
 

                                    
                                         
                                   
                          
       
                     
              
                               
                                
                                                                                    
            
                 
                                                          
                                           
            
 

const INVALID_CALLER_IDENTITIES = new Set(["unknown", "anonymous", "none", "null", "undefined"]);

/**
 * Extract an authenticated caller session identifier exclusively from OpenClaw's
 * trusted tool execution context. Returns null (fail-closed) when unavailable.
 */
export function resolveTrustedToolSession(ctx                             )                {
  if (!ctx || typeof ctx !== "object") {
    return null;
  }
  const raw =
    (typeof ctx.sessionKey === "string" && ctx.sessionKey.trim()) ||
    (typeof ctx.agentId === "string" && ctx.agentId.trim()) ||
    "";
  if (!raw || INVALID_CALLER_IDENTITIES.has(raw.toLowerCase())) {
    return null;
  }
  return raw;
}

                                 
                 
                 
                                 
                               
                         
                      
                 
                 
 

/**
 * Emit a structured audit log for destructive session-reap decisions.
 * Never logs admin tokens, bearer secrets, or session HMAC tokens.
 */
export function recordReapAudit(
  logger                            ,
  entry                ,
)       {
  const safeMeta = {
    action: entry.action,
    caller: entry.caller || "unknown",
    invokingSession: entry.invokingSession,
    targetSession: entry.targetSession,
    senderIsOwner: Boolean(entry.senderIsOwner),
    authorized: Boolean(entry.authorized),
    reason: entry.reason,
    result: entry.result,
  };
  const msg =
    `[copack-audit] action=${safeMeta.action} caller=${safeMeta.caller} ` +
    `invoking=${String(safeMeta.invokingSession ?? "none")} ` +
    `target=${String(safeMeta.targetSession ?? "none")} ` +
    `owner=${String(safeMeta.senderIsOwner)} authorized=${String(safeMeta.authorized)} ` +
    `reason=${safeMeta.reason} result=${safeMeta.result}`;
  if (safeMeta.authorized) {
    logger?.info?.(msg, safeMeta);
  } else {
    logger?.warn?.(msg, safeMeta);
  }
}

                                           
             
               
                      
                                             
 

                                        
                  
                     
                                                        
 

                                    
                          
                           
                                         
 

const DEFAULT_INTERACTIVE_CHANNELS = new Set([
  "telegram",
  "whatsapp",
  "discord",
  "slack",
  "imessage",
  "signal",
  "webchat",
  "dm",
  "cli",
  "tui",
]);

const DEFAULT_BATCH_KEYWORDS = [
  "cron",
  "heartbeat",
  "schedule",
  "nightly",
  "batch",
  "digest",
  "background",
  "backfill",
];

const DEFAULT_SUBAGENT_KEYWORDS = [
  "subagent",
  "spawn",
  "worker",
  "delegate",
  "child",
];

export function resolveSessionAgentId(
  event                    ,
  ctx                      ,
)         {
  const candidates = [
    event?.targetSessionKey,
    event?.childSessionKey,
    ctx?.sessionKey,
    event?.sessionKey,
    ctx?.sessionId,
    ctx?.agentId,
    event?.runId,
  ];
  for (const val of candidates) {
    if (typeof val === "string" && val.trim().length > 0) {
      return val.trim();
    }
  }
  return "openclaw:default";
}

function matchesAny(haystack        , patterns                   )          {
  const lower = haystack.toLowerCase();
  for (const pat of patterns) {
    if (pat && lower.includes(pat.toLowerCase())) {
      return true;
    }
  }
  return false;
}

export function classifyOpenClawSession(
  event                    ,
  ctx                      ,
  opts                    = {},
)                        {
  const agentId = resolveSessionAgentId(event, ctx);
  const lowerId = agentId.toLowerCase();
  const channel = (ctx?.channelId ?? "").toLowerCase();
  const label = (event?.label ?? "").toLowerCase();
  const combined = `${lowerId} ${label} ${channel}`;

  if (opts.highPatterns && matchesAny(combined, opts.highPatterns)) {
    return { agentId, qosClass: "HIGH", sessionKind: "main" };
  }
  if (opts.batchPatterns && matchesAny(combined, opts.batchPatterns)) {
    return { agentId, qosClass: "BATCH", sessionKind: "cron" };
  }
  if (matchesAny(combined, DEFAULT_BATCH_KEYWORDS)) {
    return { agentId, qosClass: "BATCH", sessionKind: "cron" };
  }
  if (
    opts.spawnedSubagents?.has(agentId) ||
    event?.targetKind === "subagent" ||
    matchesAny(combined, DEFAULT_SUBAGENT_KEYWORDS)
  ) {
    return { agentId, qosClass: "NORMAL", sessionKind: "subagent" };
  }
  if (
    lowerId === "main" ||
    lowerId.endsWith(":main") ||
    lowerId.includes(":main:") ||
    DEFAULT_INTERACTIVE_CHANNELS.has(channel)
  ) {
    return { agentId, qosClass: "HIGH", sessionKind: "main" };
  }
  return { agentId, qosClass: "NORMAL", sessionKind: "session" };
}

                                     
                    
                      
                            
                     
                          
 

                                    
                   
                          
                  
                 
                         
 

                                     
              
                 
                
                 
 

export class CoPackClient {
           baseUrl        ;
           adminToken         ;
           requestTimeoutMs        ;
           failOpen         ;
           logger                 ;
                   sessionTokens = new Map                ();

  constructor(cfg                    ) {
    this.baseUrl = cfg.copackUrl.replace(/\/+$/, "");
    this.adminToken = cfg.adminToken;
    this.requestTimeoutMs = Math.max(250, cfg.requestTimeoutMs ?? 2500);
    this.failOpen = cfg.failOpen ?? true;
    this.logger = cfg.logger;
  }

          buildHeaders(
    hasJsonBody         ,
    extraHeaders                         ,
  )                         {
    const headers                         = {};
    if (hasJsonBody) {
      headers["Content-Type"] = "application/json";
    }
    if (this.adminToken) {
      headers["X-CoPack-Admin-Token"] = this.adminToken;
    }
    if (extraHeaders) {
      for (const [k, v] of Object.entries(extraHeaders)) {
        headers[k] = v;
      }
    }
    return headers;
  }

          async requestJson   (
    method                           ,
    path        ,
    body                          ,
    timeoutMs         ,
    extraHeaders                         ,
  )                                                           {
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(),
      Math.max(250, timeoutMs ?? this.requestTimeoutMs),
    );
    try {
      const resp = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers: this.buildHeaders(body !== undefined, extraHeaders),
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      const text = await resp.text();
      let parsed           = null;
      if (text) {
        try {
          parsed = JSON.parse(text)     ;
        } catch {
          parsed = null;
        }
      }
      return { ok: resp.ok, status: resp.status, data: parsed };
    } catch (err) {
      this.logger?.debug?.(`[copack] ${method} ${path} failed: ${String(err)}`);
      if (!this.failOpen) {
        throw err;
      }
      return { ok: false, status: 0, data: null };
    } finally {
      clearTimeout(timer);
    }
  }

  async setPhase(
    agentId        ,
    phase            ,
    opts   
                          
                    
                             
                           
                     
                        
      = {},
  )                   {
    const payload                          = { phase };
    if (opts.qosClass) payload.qos_class = opts.qosClass;
    if (opts.etaS !== undefined) payload.eta_s = opts.etaS;
    if (opts.expectedToolS !== undefined) payload.expected_tool_s = opts.expectedToolS;
    if (opts.sessionKind) payload.session_kind = opts.sessionKind;
    if (opts.model) payload.model = opts.model;
    if (opts.provider) payload.provider = opts.provider;
    const res = await this.requestJson                         (
      "POST",
      `/v1/copack/agents/${encodeURIComponent(agentId)}/phase`,
      payload,
    );
    const tok = res.data?.session_token;
    if (res.ok && typeof tok === "string" && tok.length > 0) {
      this.sessionTokens.set(agentId, tok);
    }
    return res.ok;
  }

  async closeAgent(
    agentId        ,
    opts   
                             
                               
                                  
      = {},
  )                              {
    const extra                         = {};
    if (opts.callerSession !== undefined) {
      extra["X-CoPack-Caller-Session"] = opts.callerSession;
    }
    if (opts.callerPrincipal) {
      extra["X-CoPack-Caller-Principal"] = opts.callerPrincipal;
    }
    if (opts.adminCrossSession) {
      if (!this.adminToken || !this.adminToken.trim()) {
        return {
          ok: false,
          status: 403,
          code: "admin_token_not_configured",
          error: "adminToken must be configured for cross-session reaping",
        };
      }
      extra["X-CoPack-Admin-Action"] = "cross-session-reap";
    } else {
      const sessTok = this.sessionTokens.get(agentId);
      if (sessTok) {
        extra["X-CoPack-Session-Token"] = sessTok;
      }
    }
    const res = await this.requestJson                         (
      "DELETE",
      `/v1/copack/agents/${encodeURIComponent(agentId)}`,
      undefined,
      undefined,
      extra,
    );
    if (res.ok) {
      this.sessionTokens.delete(agentId);
    }
    return {
      ok: res.ok,
      status: res.status,
      code: typeof res.data?.code === "string" ? res.data.code : undefined,
      error: typeof res.data?.error === "string" ? res.data.error : undefined,
    };
  }

  async closeOwnSession(
    invokingSession        ,
    callerPrincipal         ,
  )                              {
    const clean = invokingSession.trim();
    if (!clean || INVALID_CALLER_IDENTITIES.has(clean.toLowerCase())) {
      return {
        ok: false,
        status: 403,
        code: "missing_caller_identity",
        error: "valid invoking session identity is required",
      };
    }
    return this.closeAgent(clean, {
      callerSession: clean,
      callerPrincipal: callerPrincipal || "session-agent",
      adminCrossSession: false,
    });
  }

  async adminCloseSession(
    targetSession        ,
    invokingSession        ,
    callerPrincipal         ,
  )                              {
    const cleanTarget = targetSession.trim();
    const cleanInvoking = invokingSession.trim();
    if (!cleanInvoking || INVALID_CALLER_IDENTITIES.has(cleanInvoking.toLowerCase())) {
      return {
        ok: false,
        status: 403,
        code: "missing_caller_identity",
        error: "valid administrator invoking session identity is required",
      };
    }
    if (!cleanTarget) {
      return {
        ok: false,
        status: 400,
        code: "missing_target_session",
        error: "target sessionKey is required",
      };
    }
    return this.closeAgent(cleanTarget, {
      callerSession: cleanInvoking,
      callerPrincipal: callerPrincipal || "owner-admin",
      adminCrossSession: cleanTarget !== cleanInvoking,
    });
  }

  async acquireToolLease(
    agentId        ,
    toolName        ,
    qosClass          ,
    timeoutMs        ,
  )                             {
    const timeoutS = Math.max(0.0, timeoutMs / 1000.0);
    const res = await this.requestJson                   (
      "POST",
      "/v1/copack/tools/acquire",
      {
        agent_id: agentId,
        tool_name: toolName,
        qos_class: qosClass,
        timeout_s: timeoutS,
      },
      Math.max(this.requestTimeoutMs, timeoutMs + 2000),
    );
    if (res.data) {
      return res.data;
    }
    if (this.failOpen) {
      return {
        granted: true,
        lease_id: null,
        wait_ms: 0,
        reason: "copackd_unreachable_fail_open",
      };
    }
    return {
      granted: false,
      lease_id: null,
      wait_ms: 0,
      reason: "copackd_unreachable",
    };
  }

  async releaseToolLease(
    leaseId               ,
    agentId        ,
    toolName        ,
    durationS         ,
  )                   {
    const payload                          = {
      agent_id: agentId,
      tool_name: toolName,
    };
    if (leaseId) payload.lease_id = leaseId;
    if (durationS !== undefined && Number.isFinite(durationS)) {
      payload.duration_s = durationS;
    }
    const res = await this.requestJson("POST", "/v1/copack/tools/release", payload);
    return res.ok;
  }

  async getStatus()                                          {
    const res = await this.requestJson                         (
      "GET",
      "/v1/copack/status",
    );
    return res.ok ? res.data : null;
  }

  async getHealth()                                          {
    const res = await this.requestJson                         ("GET", "/health");
    return res.data;
  }
}

                                       
                          
                       
                             
                             
                             
                             
                            
                          
                           
 

                            
                         
                      
                  
                   
                     
 

export function isHeavyTool(toolName        , heavyTools                   )          {
  const lower = toolName.toLowerCase();
  for (const pat of heavyTools) {
    const p = pat.toLowerCase().trim();
    if (!p) continue;
    if (lower === p || lower.includes(p)) {
      return true;
    }
  }
  return false;
}

export function attachCoPackLifecycleHooks(
  api                   ,
  client              ,
  opts                      ,
)   
                                
                                             
  {
  const spawnedSubagents = new Set        ();
  const activeTools = new Map                          ();

  const classify = (event                    , ctx                      ) =>
    classifyOpenClawSession(event, ctx, {
      highPatterns: opts.highPatterns,
      batchPatterns: opts.batchPatterns,
      spawnedSubagents,
    });

  const makeCallKey = (agentId        , toolName        , callId         ) =>
    callId ? `${agentId}::${callId}` : `${agentId}::${toolName}`;

  api.on("subagent_spawned", async (event, ctx) => {
    const childKey = event?.childSessionKey || resolveSessionAgentId(event, ctx);
    spawnedSubagents.add(childKey);
    const cls = classify({ ...event, targetSessionKey: childKey, targetKind: "subagent" }, ctx);
    await client.setPhase(childKey, "IDLE", {
      qosClass: cls.qosClass,
      sessionKind: cls.sessionKind,
    });
  });

  api.on("llm_input", async (event, ctx) => {
    const cls = classify(event, ctx);
    await client.setPhase(cls.agentId, "THINKING", {
      qosClass: cls.qosClass,
      sessionKind: cls.sessionKind,
      model: event?.model,
      provider: event?.provider,
    });
  });

  api.on("llm_output", async (event, ctx) => {
    const cls = classify(event, ctx);
    await client.setPhase(cls.agentId, "IDLE", {
      qosClass: cls.qosClass,
      sessionKind: cls.sessionKind,
    });
  });

  api.on("before_tool_call", async (event, ctx) => {
    const cls = classify(event, ctx);
    const toolName = event?.toolName || "unknown_tool";
    const key = makeCallKey(cls.agentId, toolName, event?.toolCallId);
    const startedAtMs = Date.now();

    if (opts.enableToolGate && isHeavyTool(toolName, opts.heavyTools)) {
      const lease = await client.acquireToolLease(
        cls.agentId,
        toolName,
        cls.qosClass,
        opts.heavyToolTimeoutMs,
      );
      if (!lease.granted) {
        const shouldBlock =
          opts.blockOnToolReject && !(opts.neverBlockHighQoS && cls.qosClass === "HIGH");
        if (shouldBlock) {
          return {
            block: true,
            blockReason:
              `[CoPack] Deferred heavy tool '${toolName}' for ${cls.qosClass} session ` +
              `(${lease.reason}; host pressure=${lease.host_pressure ?? "n/a"}). Retry shortly.`,
          };
        }
      }
      activeTools.set(key, {
        leaseId: lease.lease_id,
        startedAtMs,
        agentId: cls.agentId,
        toolName,
        qosClass: cls.qosClass,
      });
      return;
    }

    activeTools.set(key, {
      leaseId: null,
      startedAtMs,
      agentId: cls.agentId,
      toolName,
      qosClass: cls.qosClass,
    });
    await client.setPhase(cls.agentId, "ACTING", {
      qosClass: cls.qosClass,
      sessionKind: cls.sessionKind,
    });
  });

  api.on("after_tool_call", async (event, ctx) => {
    const cls = classify(event, ctx);
    const toolName = event?.toolName || "unknown_tool";
    const key = makeCallKey(cls.agentId, toolName, event?.toolCallId);
    const rec = activeTools.get(key) ?? activeTools.get(makeCallKey(cls.agentId, toolName));
    if (rec) {
      activeTools.delete(key);
      activeTools.delete(makeCallKey(cls.agentId, toolName));
    }
    const durationS = rec ? Math.max(0.01, (Date.now() - rec.startedAtMs) / 1000.0) : undefined;
    await client.releaseToolLease(rec?.leaseId ?? null, cls.agentId, toolName, durationS);
  });

  api.on("subagent_ended", async (event, ctx) => {
    const targetKey = event?.targetSessionKey || resolveSessionAgentId(event, ctx);
    spawnedSubagents.delete(targetKey);
    for (const [k, rec] of activeTools.entries()) {
      if (rec.agentId === targetKey) {
        activeTools.delete(k);
      }
    }
    if (opts.reapOnSubagentEnd) {
      await client.closeAgent(targetKey, {
        callerSession: targetKey,
        callerPrincipal: "openclaw-gateway-subagent-ended",
      });
    }
  });

  api.on("session_end", async (event, ctx) => {
    const sessionKey = resolveSessionAgentId(event, ctx);
    spawnedSubagents.delete(sessionKey);
    for (const [k, rec] of activeTools.entries()) {
      if (rec.agentId === sessionKey) {
        activeTools.delete(k);
      }
    }
    if (opts.reapOnSessionEnd) {
      await client.closeAgent(sessionKey, {
        callerSession: sessionKey,
        callerPrincipal: "openclaw-gateway-session-end",
      });
    }
  });

  return { spawnedSubagents, activeTools };
}

function fmtGiB(bytes         )         {
  const n = typeof bytes === "number" ? bytes : 0;
  return `${(n / 1024 ** 3).toFixed(2)} GiB`;
}

export function formatCoPackStatus(
  status                                ,
  profileLabel        ,
)         {
  if (!status) {
    return `[CoPack ${profileLabel}] Daemon unreachable. Verify copack-agents serve is running.`;
  }
  const backend = (status.backend ?? {})                           ;
  const pacing = (status.pacing_gate ?? {})                           ;
  const toolGate = (status.tool_gate ?? {})                           ;
  const byQos = (status.sessions_by_qos ?? {})                           ;
  const budget = status.budget_shm                                       ;
  const sb = status.sandbox_driver                                       ;

  const lines = [
    `CoPack (${profileLabel}) — ${String(status.listen ?? "")}`,
    `Backend: ${String(backend.type ?? "?")} @ ${String(backend.url ?? "?")}`,
    `Sessions: ${String(status.agents_active ?? 0)} active (HIGH=${String(byQos.HIGH ?? 0)}, NORMAL=${String(byQos.NORMAL ?? 0)}, BATCH=${String(byQos.BATCH ?? 0)}), ${String(status.agents_closed ?? 0)} closed`,
    `Requests: ${String(status.requests_total ?? 0)} total, ${String(status.errors_total ?? 0)} errors | Host memory pressure: ${String(status.host_memory_pressure ?? 0)}`,
    `Pacing gate: enabled=${String(pacing.enabled ?? false)}, auto_engage=${String(pacing.auto_engage ?? false)}, engaged=${String(pacing.engaged ?? false)}`,
    `Heavy-tool gate: enabled=${String(toolGate.enabled ?? false)}, active=${String(toolGate.active ?? 0)}/${String(toolGate.max_concurrent ?? 0)} (+${String(toolGate.high_qos_reserve ?? 0)} HIGH reserve), rejected=${String(toolGate.rejected_total ?? 0)}`,
  ];

  if (budget) {
    const hits = Number(budget.tier2_hits ?? 0);
    const misses = Number(budget.tier2_misses ?? 0);
    const hitRate = hits + misses > 0 ? `${((100 * hits) / (hits + misses)).toFixed(1)}%` : "n/a";
    lines.push(
      `Elastic KV (BudgetSHM): used=${fmtGiB(budget.used_kv_bytes)} / acked=${fmtGiB(budget.acked_kv_bytes)} (${String(budget.active_slabs ?? 0)} slabs), Tier-2 hit rate=${hitRate}, evictions=${String(budget.tier2_evictions ?? 0)}`,
    );
    lines.push(`Sandbox cap (BudgetSHM): ${fmtGiB(budget.sandbox_cap_bytes)}`);
  }
  if (sb) {
    lines.push(
      `Sandbox driver (${String(sb.driver ?? "?")}): working=${fmtGiB(sb.memory_current_bytes)} / max=${fmtGiB(sb.memory_max_bytes)}, PSI=${String(sb.psi_some_avg10 ?? 0)}, PIDs=${String(sb.live_pids ?? 0)}`,
    );
  }
  return lines.join("\n");
}
