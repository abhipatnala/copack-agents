/**
 * Shared zero-dependency TypeScript core for CoPack-Agents OpenClaw plugins.
 *
 * Compatible with OpenClaw's native plugin loader (`openclaw.plugin.json` +
 * `register(api)`) and runs directly under Node 22+/26+ with zero npm runtime
 * dependencies.
 */

export type QoSClass = "HIGH" | "NORMAL" | "BATCH";
export type AgentPhase = "CLOSED" | "IDLE" | "THINKING" | "ACTING";

export interface OpenClawHookContext {
  agentId?: string;
  sessionKey?: string;
  sessionId?: string;
  runId?: string;
  channelId?: string;
  accountId?: string;
}

export interface OpenClawHookEvent {
  toolName?: string;
  toolCallId?: string;
  params?: Record<string, unknown>;
  runId?: string;
  model?: string;
  provider?: string;
  prompt?: string;
  systemPrompt?: string;
  sessionKey?: string;
  childSessionKey?: string;
  targetSessionKey?: string;
  targetKind?: string;
  outcome?: string;
  reason?: string;
  label?: string;
}

export interface OpenClawToolCallDecision {
  block?: boolean;
  blockReason?: string;
}

export interface OpenClawToolResult {
  content: Array<{ type: "text"; text: string }>;
  details?: Record<string, unknown>;
}

export interface OpenClawToolSpec {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  execute: (
    toolCallId: string,
    params: Record<string, unknown>,
  ) => Promise<OpenClawToolResult> | OpenClawToolResult;
}

export interface OpenClawToolContext {
  sessionKey?: string;
  agentId?: string;
  workspaceDir?: string;
  messageChannel?: string;
  requesterSenderId?: string;
  senderIsOwner?: boolean;
  signal?: AbortSignal;
  assertInvocationCurrent?: () => void;
}

export type OpenClawToolFactory = (
  ctx: OpenClawToolContext,
) => OpenClawToolSpec | null | undefined;

export interface OpenClawToolRegistrationOptions {
  name?: string;
  names?: string[];
  optional?: boolean;
}

export interface OpenClawLogger {
  info?: (msg: string, meta?: unknown) => void;
  warn?: (msg: string, meta?: unknown) => void;
  error?: (msg: string, meta?: unknown) => void;
  debug?: (msg: string, meta?: unknown) => void;
}

export interface OpenClawPluginApi {
  pluginConfig?: Record<string, unknown>;
  config?: Record<string, unknown>;
  logger?: OpenClawLogger;
  on: (
    hookName: string,
    handler: (
      event: OpenClawHookEvent,
      ctx?: OpenClawHookContext,
    ) => Promise<OpenClawToolCallDecision | void> | OpenClawToolCallDecision | void,
  ) => void;
  registerTool: (
    specOrFactory: OpenClawToolSpec | OpenClawToolFactory,
    opts?: OpenClawToolRegistrationOptions,
  ) => void;
}

const INVALID_CALLER_IDENTITIES = new Set(["unknown", "anonymous", "none", "null", "undefined"]);

/**
 * Extract an authenticated caller session identifier exclusively from OpenClaw's
 * trusted tool execution context. Returns null (fail-closed) when unavailable.
 */
export function resolveTrustedToolSession(ctx?: OpenClawToolContext | null): string | null {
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

export interface ReapAuditEntry {
  action: string;
  caller: string;
  invokingSession: string | null;
  targetSession: string | null;
  senderIsOwner: boolean;
  authorized: boolean;
  reason: string;
  result: string;
}

/**
 * Emit a structured audit log for destructive session-reap decisions.
 * Never logs admin tokens, bearer secrets, or session HMAC tokens.
 */
export function recordReapAudit(
  logger: OpenClawLogger | undefined,
  entry: ReapAuditEntry,
): void {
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

export interface OpenClawPluginDefinition {
  id: string;
  name: string;
  description: string;
  register: (api: OpenClawPluginApi) => void;
}

export interface SessionClassification {
  agentId: string;
  qosClass: QoSClass;
  sessionKind: "main" | "subagent" | "cron" | "session";
}

export interface ClassifierOptions {
  highPatterns?: string[];
  batchPatterns?: string[];
  spawnedSubagents?: ReadonlySet<string>;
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
  event?: OpenClawHookEvent,
  ctx?: OpenClawHookContext,
): string {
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

function matchesAny(haystack: string, patterns: readonly string[]): boolean {
  const lower = haystack.toLowerCase();
  for (const pat of patterns) {
    if (pat && lower.includes(pat.toLowerCase())) {
      return true;
    }
  }
  return false;
}

export function classifyOpenClawSession(
  event?: OpenClawHookEvent,
  ctx?: OpenClawHookContext,
  opts: ClassifierOptions = {},
): SessionClassification {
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

export interface CoPackClientConfig {
  copackUrl: string;
  /** Optional routine control-plane token (X-CoPack-Control-Token); never grants cross-session admin reap. */
  controlToken?: string;
  /** Optional privileged admin token (X-CoPack-Admin-Token); attached ONLY to explicit cross-session admin reap requests. */
  adminToken?: string;
  requestTimeoutMs?: number;
  failOpen?: boolean;
  logger?: OpenClawLogger;
}

export interface ValidatedCoPackUrl {
  baseUrl: string;
  origin: string;
  protocol: "http:" | "https:";
  isLoopback: boolean;
}

const IPV4_LOOPBACK_RE = /^127(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}$/;

/**
 * Returns true strictly for validated loopback hostnames/addresses
 * (`localhost`, `127.0.0.0/8`, `::1`, `[::1]`).
 */
export function isLoopbackHost(hostname: string): boolean {
  const lower = hostname.trim().toLowerCase();
  if (!lower) return false;
  if (lower === "localhost" || lower === "::1" || lower === "[::1]") {
    return true;
  }
  return IPV4_LOOPBACK_RE.test(lower);
}

/**
 * Strictly validate and normalize the configured CoPack daemon URL:
 *   - Only `http:` and `https:` schemes are accepted.
 *   - Embedded URL credentials (`user:pass@`), query strings, and fragments are rejected.
 *   - Plaintext `http:` is permitted ONLY for explicitly validated loopback destinations.
 *   - Remote (non-loopback) destinations MUST use `https:`.
 */
export function validateCoPackUrl(rawUrl: string): ValidatedCoPackUrl {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) {
    throw new Error("CoPackClient: copackUrl must be a non-empty URL string");
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    throw new Error(`CoPackClient: invalid copackUrl (${rawUrl})`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(
      `CoPackClient: unsupported copackUrl scheme '${parsed.protocol}' (only http: on loopback or https: are allowed)`,
    );
  }
  if (parsed.username || parsed.password) {
    throw new Error("CoPackClient: copackUrl must not contain embedded userinfo credentials");
  }
  if (parsed.search || parsed.hash) {
    throw new Error("CoPackClient: copackUrl must not contain query parameters or fragments");
  }
  const loopback = isLoopbackHost(parsed.hostname);
  if (parsed.protocol === "http:" && !loopback) {
    throw new Error(
      `CoPackClient: plaintext http:// is permitted only for loopback hosts; use https:// for remote host '${parsed.hostname}'`,
    );
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, "");
  return {
    baseUrl: `${parsed.origin}${cleanPath}`,
    origin: parsed.origin,
    protocol: parsed.protocol,
    isLoopback: loopback,
  };
}

export type CoPackAuthScope = "none" | "control" | "session" | "admin";

export interface ToolLeaseResponse {
  granted: boolean;
  lease_id: string | null;
  wait_ms: number;
  reason: string;
  host_pressure?: number;
}

export interface CloseSessionResult {
  ok: boolean;
  status: number;
  code?: string;
  error?: string;
}

export class CoPackClient {
  readonly baseUrl: string;
  readonly origin: string;
  readonly protocol: "http:" | "https:";
  readonly isLoopback: boolean;
  readonly controlToken?: string;
  readonly adminToken?: string;
  readonly requestTimeoutMs: number;
  readonly failOpen: boolean;
  readonly logger?: OpenClawLogger;
  private readonly sessionTokens = new Map<string, string>();

  constructor(cfg: CoPackClientConfig) {
    const validated = validateCoPackUrl(cfg.copackUrl);
    this.baseUrl = validated.baseUrl;
    this.origin = validated.origin;
    this.protocol = validated.protocol;
    this.isLoopback = validated.isLoopback;
    this.controlToken = cfg.controlToken?.trim() || undefined;
    this.adminToken = cfg.adminToken?.trim() || undefined;
    this.requestTimeoutMs = Math.max(250, cfg.requestTimeoutMs ?? 2500);
    this.failOpen = cfg.failOpen ?? true;
    this.logger = cfg.logger;
  }

  private sessionTokenKey(agentId: string): string {
    return `${this.origin}::${agentId}`;
  }

  private resolveTargetUrl(path: string): string {
    if (!path.startsWith("/") || path.startsWith("//")) {
      throw new Error(`CoPackClient: invalid relative request path '${path}'`);
    }
    const target = new URL(`${this.baseUrl}${path}`);
    if (target.origin !== this.origin || target.protocol !== this.protocol) {
      throw new Error(
        `CoPackClient: resolved URL origin mismatch (expected ${this.origin}, got ${target.origin})`,
      );
    }
    return target.toString();
  }

  private buildHeaders(
    hasJsonBody: boolean,
    authScope: CoPackAuthScope,
    extraHeaders?: Record<string, string>,
  ): Record<string, string> {
    const headers: Record<string, string> = {};
    if (hasJsonBody) {
      headers["Content-Type"] = "application/json";
    }
    if ((authScope === "control" || authScope === "session") && this.controlToken) {
      headers["X-CoPack-Control-Token"] = this.controlToken;
    } else if (authScope === "admin" && this.adminToken) {
      headers["X-CoPack-Admin-Token"] = this.adminToken;
    }
    if (extraHeaders) {
      for (const [k, v] of Object.entries(extraHeaders)) {
        headers[k] = v;
      }
    }
    return headers;
  }

  private async requestJson<T>(
    method: "GET" | "POST" | "DELETE",
    path: string,
    body?: Record<string, unknown>,
    timeoutMs?: number,
    extraHeaders?: Record<string, string>,
    authScope: CoPackAuthScope = "control",
  ): Promise<{ ok: boolean; status: number; data: T | null }> {
    const targetUrl = this.resolveTargetUrl(path);
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(),
      Math.max(250, timeoutMs ?? this.requestTimeoutMs),
    );
    try {
      const resp = await fetch(targetUrl, {
        method,
        headers: this.buildHeaders(body !== undefined, authScope, extraHeaders),
        body: body !== undefined ? JSON.stringify(body) : undefined,
        redirect: "error",
        signal: controller.signal,
      });
      if (resp.redirected || (resp.status >= 300 && resp.status < 400)) {
        throw new Error(`CoPackClient: unexpected HTTP redirect (${resp.status}) blocked`);
      }
      const text = await resp.text();
      let parsed: T | null = null;
      if (text) {
        try {
          parsed = JSON.parse(text) as T;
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
    agentId: string,
    phase: AgentPhase,
    opts: {
      qosClass?: QoSClass;
      etaS?: number;
      expectedToolS?: number;
      sessionKind?: string;
      model?: string;
      provider?: string;
    } = {},
  ): Promise<boolean> {
    const payload: Record<string, unknown> = { phase };
    if (opts.qosClass) payload.qos_class = opts.qosClass;
    if (opts.etaS !== undefined) payload.eta_s = opts.etaS;
    if (opts.expectedToolS !== undefined) payload.expected_tool_s = opts.expectedToolS;
    if (opts.sessionKind) payload.session_kind = opts.sessionKind;
    if (opts.model) payload.model = opts.model;
    if (opts.provider) payload.provider = opts.provider;
    const res = await this.requestJson<Record<string, unknown>>(
      "POST",
      `/v1/copack/agents/${encodeURIComponent(agentId)}/phase`,
      payload,
      undefined,
      undefined,
      "control",
    );
    const tok = res.data?.session_token;
    if (res.ok && typeof tok === "string" && tok.length > 0) {
      this.sessionTokens.set(this.sessionTokenKey(agentId), tok);
    }
    return res.ok;
  }

  async closeAgent(
    agentId: string,
    opts: {
      callerSession?: string;
      callerPrincipal?: string;
      adminCrossSession?: boolean;
    } = {},
  ): Promise<CloseSessionResult> {
    const extra: Record<string, string> = {};
    if (opts.callerSession !== undefined) {
      extra["X-CoPack-Caller-Session"] = opts.callerSession;
    }
    if (opts.callerPrincipal) {
      extra["X-CoPack-Caller-Principal"] = opts.callerPrincipal;
    }
    let authScope: CoPackAuthScope = "session";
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
      authScope = "admin";
    } else {
      const sessTok = this.sessionTokens.get(this.sessionTokenKey(agentId));
      if (sessTok) {
        extra["X-CoPack-Session-Token"] = sessTok;
      }
    }
    const res = await this.requestJson<Record<string, unknown>>(
      "DELETE",
      `/v1/copack/agents/${encodeURIComponent(agentId)}`,
      undefined,
      undefined,
      extra,
      authScope,
    );
    if (res.ok) {
      this.sessionTokens.delete(this.sessionTokenKey(agentId));
    }
    return {
      ok: res.ok,
      status: res.status,
      code: typeof res.data?.code === "string" ? res.data.code : undefined,
      error: typeof res.data?.error === "string" ? res.data.error : undefined,
    };
  }

  async closeOwnSession(
    invokingSession: string,
    callerPrincipal?: string,
  ): Promise<CloseSessionResult> {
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
    targetSession: string,
    invokingSession: string,
    callerPrincipal?: string,
  ): Promise<CloseSessionResult> {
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
    agentId: string,
    toolName: string,
    qosClass: QoSClass,
    timeoutMs: number,
  ): Promise<ToolLeaseResponse> {
    const timeoutS = Math.max(0.0, timeoutMs / 1000.0);
    const res = await this.requestJson<ToolLeaseResponse>(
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
    leaseId: string | null,
    agentId: string,
    toolName: string,
    durationS?: number,
  ): Promise<boolean> {
    const payload: Record<string, unknown> = {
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

  async getStatus(): Promise<Record<string, unknown> | null> {
    const res = await this.requestJson<Record<string, unknown>>(
      "GET",
      "/v1/copack/status",
      undefined,
      undefined,
      undefined,
      "control",
    );
    return res.ok ? res.data : null;
  }

  async getHealth(): Promise<Record<string, unknown> | null> {
    const res = await this.requestJson<Record<string, unknown>>(
      "GET",
      "/health",
      undefined,
      undefined,
      undefined,
      "none",
    );
    return res.data;
  }
}

export interface LifecycleHookOptions {
  enableToolGate: boolean;
  heavyTools: string[];
  heavyToolTimeoutMs: number;
  blockOnToolReject: boolean;
  neverBlockHighQoS: boolean;
  reapOnSubagentEnd: boolean;
  reapOnSessionEnd: boolean;
  highPatterns?: string[];
  batchPatterns?: string[];
}

interface ActiveToolRecord {
  leaseId: string | null;
  startedAtMs: number;
  agentId: string;
  toolName: string;
  qosClass: QoSClass;
}

export function isHeavyTool(toolName: string, heavyTools: readonly string[]): boolean {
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
  api: OpenClawPluginApi,
  client: CoPackClient,
  opts: LifecycleHookOptions,
): {
  spawnedSubagents: Set<string>;
  activeTools: Map<string, ActiveToolRecord>;
} {
  const spawnedSubagents = new Set<string>();
  const activeTools = new Map<string, ActiveToolRecord>();

  const classify = (event?: OpenClawHookEvent, ctx?: OpenClawHookContext) =>
    classifyOpenClawSession(event, ctx, {
      highPatterns: opts.highPatterns,
      batchPatterns: opts.batchPatterns,
      spawnedSubagents,
    });

  const makeCallKey = (agentId: string, toolName: string, callId?: string) =>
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

function fmtGiB(bytes: unknown): string {
  const n = typeof bytes === "number" ? bytes : 0;
  return `${(n / 1024 ** 3).toFixed(2)} GiB`;
}

export function formatCoPackStatus(
  status: Record<string, unknown> | null,
  profileLabel: string,
): string {
  if (!status) {
    return `[CoPack ${profileLabel}] Daemon unreachable. Verify copack-agents serve is running.`;
  }
  const backend = (status.backend ?? {}) as Record<string, unknown>;
  const pacing = (status.pacing_gate ?? {}) as Record<string, unknown>;
  const toolGate = (status.tool_gate ?? {}) as Record<string, unknown>;
  const byQos = (status.sessions_by_qos ?? {}) as Record<string, unknown>;
  const budget = status.budget_shm as Record<string, unknown> | undefined;
  const sb = status.sandbox_driver as Record<string, unknown> | undefined;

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
