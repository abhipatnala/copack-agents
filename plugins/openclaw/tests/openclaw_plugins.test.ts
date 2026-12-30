/**
 * End-to-end Node.js test suite for the unified OpenClaw plugin (`copack-agents`):
 *   - Session QoS classifier (`HIGH` / `NORMAL` / `BATCH`)
 *   - `qos` mode (Ollama / llama.cpp / MLX + `--pacing-auto-engage` + heavy-tool gate + slot erase)
 *   - `elastic` mode (vLLM + `PhaseMapSHM` + `BudgetSHM` + unpaced native priority + instant slab reap)
 *   - `auto` mode dynamic detection from live `copackd` status
 *   - Authorization & fail-closed security boundary (`MCP07` cross-session reap protection & audit logs)
 *   - Self-contained `npm pack` tarball verification (extracts to isolated temp dir and imports `dist/index.js`)
 */

import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import copackPlugin, {
  CoPackClient,
  classifyOpenClawSession,
  isLoopbackHost,
  resolveEffectiveMode,
  resolveTrustedToolSession,
  validateCoPackUrl,
  type OpenClawHookContext,
  type OpenClawHookEvent,
  type OpenClawPluginApi,
  type OpenClawToolCallDecision,
  type OpenClawToolContext,
  type OpenClawToolFactory,
  type OpenClawToolSpec,
} from "../copack-agents/src/index.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..", "..");
const PLUGIN_DIR = path.join(REPO_ROOT, "plugins", "openclaw", "copack-agents");

type HookFn = (
  event: OpenClawHookEvent,
  ctx?: OpenClawHookContext,
) => Promise<OpenClawToolCallDecision | void> | OpenClawToolCallDecision | void;

class MockOpenClawGateway {
  readonly hooks = new Map<string, HookFn[]>();
  readonly staticTools = new Map<string, OpenClawToolSpec>();
  readonly toolFactories: OpenClawToolFactory[] = [];
  readonly logs: string[] = [];

  createApi(pluginConfig: Record<string, unknown>): OpenClawPluginApi {
    return {
      pluginConfig,
      logger: {
        info: (m) => this.logs.push(`INFO: ${m}`),
        warn: (m) => this.logs.push(`WARN: ${m}`),
        error: (m) => this.logs.push(`ERROR: ${m}`),
        debug: (m) => this.logs.push(`DEBUG: ${m}`),
      },
      on: (hookName, handler) => {
        const list = this.hooks.get(hookName) ?? [];
        list.push(handler);
        this.hooks.set(hookName, list);
      },
      registerTool: (specOrFactory) => {
        if (typeof specOrFactory === "function") {
          this.toolFactories.push(specOrFactory);
        } else {
          this.staticTools.set(specOrFactory.name, specOrFactory);
        }
      },
    };
  }

  resolveTools(ctx: OpenClawToolContext): Map<string, OpenClawToolSpec> {
    const resolved = new Map<string, OpenClawToolSpec>(this.staticTools);
    for (const factory of this.toolFactories) {
      const tool = factory(ctx);
      if (tool) {
        resolved.set(tool.name, tool);
      }
    }
    return resolved;
  }

  async emit(
    hookName: string,
    event: OpenClawHookEvent,
    ctx?: OpenClawHookContext,
  ): Promise<OpenClawToolCallDecision | undefined> {
    const list = this.hooks.get(hookName) ?? [];
    let lastDecision: OpenClawToolCallDecision | undefined;
    for (const fn of list) {
      const res = await fn(event, ctx);
      if (res && typeof res === "object") {
        lastDecision = res;
      }
    }
    return lastDecision;
  }
}

interface StartedDaemon {
  proc: ChildProcess;
  copackUrl: string;
  mockUrl: string;
  controlUrl: string;
  stop: () => Promise<void>;
}

async function startLiveCoPackFixture(
  mode: "qos" | "elastic",
  adminToken?: string,
  controlToken?: string,
): Promise<StartedDaemon> {
  const pyScript = `
import json, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from copack_agents.runtime.adapters import PortablePosixDriver
from copack_agents.ipc.budget_shm import BudgetSHM
from copack_agents.runtime.copackd import CoPackDaemon
from copack_agents.ipc.phase_shm import PhaseMapSHM

mode = sys.argv[1]
admin_token = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
control_token = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
erased_slots = []
chat_count = 0
td = tempfile.TemporaryDirectory()
phase_path = Path(td.name) / "phase.shm" if mode == "elastic" else None
budget_path = Path(td.name) / "budget.shm" if mode == "elastic" else None

if budget_path is not None:
    b = BudgetSHM(budget_path, create=True)
    seq = b.publish_request(target_kv_bytes=14 * 1024**3, sandbox_cap_bytes=18 * 1024**3)
    b.publish_ack(ack_seq=seq, acked_kv_bytes=14 * 1024**3, used_kv_bytes=7 * 1024**3, active_slabs=28, slab_size_bytes=256 * 1024 * 1024, tier2_hits=450, tier2_misses=50, tier2_evictions=0)
    b.close()

driver = PortablePosixDriver("fixture_sb", 8 * 1024**3)
driver.set_synthetic_usage(2 * 1024**3, pressure=0.0)

class MockBackend(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok"}'
        elif self.path == "/slots":
            body = json.dumps([
                {"id": 0, "is_processing": False, "n_ctx": 8192, "n_past": 256},
                {"id": 1, "is_processing": False, "n_ctx": 8192, "n_past": 0},
            ]).encode()
        elif self.path == "/_fixture/state":
            phase_map = {}
            if phase_path is not None and phase_path.exists():
                r = PhaseMapSHM(phase_path, create=False)
                try:
                    snap = r.read_if_changed(force=True)
                    if snap is not None:
                        for key in ("agent:main:main", "agent:main:subagent:99", "agent:main:cron:nightly"):
                            slot = snap.agents.get(key)
                            if slot is not None:
                                phase_map[key] = {"phase": slot["phase"], "qos": slot["qos_class"], "tool_s": round(slot["expected_tool_s"], 3)}
                finally:
                    r.close()
            with daemon._lock:
                active_ids = sorted(daemon._sessions.keys())
                denied_total = daemon._close_denied_total
            body = json.dumps({
                "erased_slots": erased_slots,
                "chat_count": chat_count,
                "phase_map": phase_map,
                "active_sessions": active_ids,
                "close_denied_total": denied_total,
            }).encode()
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global chat_count
        cl = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        if self.path == "/_fixture/pressure":
            obj = json.loads(raw.decode())
            driver.set_synthetic_usage(int(obj.get("bytes", 2 * 1024**3)), pressure=float(obj.get("pressure", 0.0)))
            body = b'{"ok":true}'
        elif self.path.startswith("/slots/") and "action=erase" in self.path:
            sid = int(self.path.split("/slots/", 1)[1].split("?", 1)[0])
            erased_slots.append(sid)
            body = json.dumps({"id_slot": sid, "n_erased": 256}).encode()
        elif self.path == "/v1/chat/completions":
            chat_count += 1
            body = json.dumps({"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}).encode()
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

mock_srv = HTTPServer(("127.0.0.1", 0), MockBackend)
mock_url = f"http://127.0.0.1:{mock_srv.server_address[1]}"
threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

daemon = CoPackDaemon(
    backend_url=mock_url,
    backend_type=("llamacpp" if mode == "qos" else "vllm"),
    listen_port=0,
    max_inflight=0,
    pacing_auto_engage=(mode == "qos"),
    phase_shm_path=phase_path,
    budget_shm_path=budget_path,
    max_concurrent_heavy_tools=(1 if mode == "qos" else 4),
    heavy_tool_high_reserve=1,
    sandbox_driver=driver,
    control_token=control_token,
    admin_token=admin_token,
    idle_close_ttl_s=0.0,
)
daemon.start(background=True)
print(json.dumps({"copackUrl": daemon.base_url, "mockUrl": mock_url, "controlUrl": mock_url}), flush=True)
try:
    sys.stdin.read()
finally:
    daemon.stop()
    mock_srv.shutdown()
    td.cleanup()
`;

  const proc = spawn("python3", ["-c", pyScript, mode, adminToken ?? "", controlToken ?? ""], {
    cwd: REPO_ROOT,
    stdio: ["pipe", "pipe", "pipe"],
  });

  const info = await new Promise<{ copackUrl: string; mockUrl: string; controlUrl: string }>(
    (resolve, reject) => {
      let stdoutBuf = "";
      let stderrBuf = "";
      const timer = setTimeout(() => reject(new Error(`Fixture timeout. stderr=${stderrBuf}`)), 8000);
      proc.stdout?.on("data", (chunk) => {
        stdoutBuf += chunk.toString();
        const nl = stdoutBuf.indexOf("\n");
        if (nl >= 0) {
          clearTimeout(timer);
          resolve(JSON.parse(stdoutBuf.slice(0, nl)));
        }
      });
      proc.stderr?.on("data", (chunk) => {
        stderrBuf += chunk.toString();
      });
      proc.on("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`Fixture exited early (${code}): ${stderrBuf}`));
      });
    },
  );

  return {
    proc,
    ...info,
    stop: async () => {
      proc.stdin?.end();
      await new Promise<void>((res) => {
        const t = setTimeout(() => {
          proc.kill("SIGKILL");
          res();
        }, 2000);
        proc.once("exit", () => {
          clearTimeout(t);
          res();
        });
      });
    },
  };
}

test("OpenClaw session QoS classifier maps main, subagent, and cron sessions accurately", () => {
  const mainCls = classifyOpenClawSession({}, { sessionKey: "agent:main:main", channelId: "telegram" });
  assert.equal(mainCls.qosClass, "HIGH");
  assert.equal(mainCls.sessionKind, "main");

  const subCls = classifyOpenClawSession(
    { targetKind: "subagent" },
    { sessionKey: "agent:main:subagent:abc123" },
  );
  assert.equal(subCls.qosClass, "NORMAL");
  assert.equal(subCls.sessionKind, "subagent");

  const cronCls = classifyOpenClawSession({}, { sessionKey: "agent:main:cron:nightly-digest" });
  assert.equal(cronCls.qosClass, "BATCH");
  assert.equal(cronCls.sessionKind, "cron");

  assert.equal(resolveTrustedToolSession({}), null);
  assert.equal(resolveTrustedToolSession({ sessionKey: "unknown" }), null);
  assert.equal(resolveTrustedToolSession({ sessionKey: "agent:main:main" }), "agent:main:main");
});

test("Plugin manifest & package.json declare valid ClawHub/npm metadata at v1.0.2", () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(PLUGIN_DIR, "openclaw.plugin.json"), "utf8"),
  );
  const pkg = JSON.parse(fs.readFileSync(path.join(PLUGIN_DIR, "package.json"), "utf8"));

  assert.equal(manifest.id, "copack-agents");
  assert.equal(manifest.name, "CoPack-Agents");
  assert.deepEqual(manifest.contracts?.tools, [
    "copack_status",
    "copack_reap_session",
    "copack_admin_reap_session",
  ]);
  assert.equal(manifest.configSchema.type, "object");
  assert.deepEqual(manifest.configSchema.properties.mode.enum, ["auto", "qos", "elastic"]);
  assert.equal(manifest.configSchema.properties.allowAdminReap.default, false);
  assert.equal(pkg.name, "@abhipatnala/copack-agents");
  assert.equal(pkg.version, "1.0.2");
  assert.deepEqual(pkg.openclaw.extensions, ["./dist/index.js"]);
  assert.ok(pkg.openclaw.compat?.pluginApi);
  assert.ok(Array.isArray(pkg.files) && pkg.files.includes("openclaw.plugin.json"));
  assert.ok(pkg.files.includes("dist"));
  assert.equal(resolveEffectiveMode("auto", null), "qos");
});

test("npm pack builds a self-contained tarball that imports compiled dist/index.js cleanly outside the repo", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "openclaw-copack-pack-"));
  try {
    const tgzName = execFileSync(
      "npm",
      ["pack", "--pack-destination", tmpDir, "--cache", path.join(tmpDir, "npm-cache"), "--silent"],
      {
        cwd: PLUGIN_DIR,
        encoding: "utf8",
      },
    )
      .trim()
      .split("\n")
      .pop()!;
    const tgzPath = path.join(tmpDir, tgzName);
    assert.ok(fs.existsSync(tgzPath), `Expected packed tarball at ${tgzPath}`);

    const extractDir = path.join(tmpDir, "unpacked");
    fs.mkdirSync(extractDir, { recursive: true });
    execFileSync("tar", ["-xzf", tgzPath, "-C", extractDir]);

    const pkgRoot = path.join(extractDir, "package");
    assert.ok(fs.existsSync(path.join(pkgRoot, "openclaw.plugin.json")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "package.json")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "LICENSE")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "README.md")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "dist", "core.js")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "dist", "index.js")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "src", "core.ts")));
    assert.ok(fs.existsSync(path.join(pkgRoot, "src", "index.ts")));

    // Dynamic import of compiled pure ESM JS from isolated unpacked directory
    const mod = await import(pathToFileURL(path.join(pkgRoot, "dist", "index.js")).href);
    assert.equal(mod.default.id, "copack-agents");
    const gw = new MockOpenClawGateway();
    mod.default.register(gw.createApi({ copackUrl: "http://127.0.0.1:19999" }));

    // Fail-closed with empty caller context: only read-only copack_status is exposed
    const anonTools = gw.resolveTools({});
    assert.ok(anonTools.has("copack_status"));
    assert.ok(!anonTools.has("copack_reap_session"));
    assert.ok(!anonTools.has("copack_admin_reap_session"));

    // Authenticated session context gets self-only copack_reap_session (no sessionKey param)
    const userTools = gw.resolveTools({ sessionKey: "agent:main:subagent:1", senderIsOwner: false });
    assert.ok(userTools.has("copack_reap_session"));
    assert.ok(!userTools.has("copack_admin_reap_session"));
    assert.deepEqual(userTools.get("copack_reap_session")!.parameters.properties, {});
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("QoS mode (auto): end-to-end auto-pacing, heavy-tool pressure shedding, and llama-server slot erase", async () => {
  const fx = await startLiveCoPackFixture("qos");
  try {
    const gw = new MockOpenClawGateway();
    copackPlugin.register(
      gw.createApi({
        mode: "auto",
        copackUrl: fx.copackUrl,
        backendType: "llamacpp",
        enableToolGate: true,
        heavyToolTimeoutMs: 120,
        blockOnToolReject: true,
      }),
    );

    const tools = gw.resolveTools({ sessionKey: "agent:main:subagent:99", senderIsOwner: false });
    assert.ok(tools.has("copack_status"));
    assert.ok(tools.has("copack_reap_session"));

    // 1. Subagent spawned + hits copackd chat endpoint (assigns llama-server slot 0)
    await gw.emit("subagent_spawned", { childSessionKey: "agent:main:subagent:99" });
    await gw.emit("llm_input", { model: "qwen2.5-coder:14b", provider: "copack" }, { sessionKey: "agent:main:subagent:99" });
    const chatResp = await fetch(`${fx.copackUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-OpenClaw-Session-Key": "agent:main:subagent:99",
      },
      body: JSON.stringify({ model: "qwen2.5-coder:14b", messages: [{ role: "user", content: "hello" }] }),
    });
    assert.equal(chatResp.status, 200);

    // 2. Heavy tool concurrency: subagent holds slot 1/1 -> second NORMAL tool is blocked -> HIGH interactive tool STILL passes!
    const d1 = await gw.emit(
      "before_tool_call",
      { toolName: "exec", toolCallId: "tc-1" },
      { sessionKey: "agent:main:subagent:99" },
    );
    assert.equal(d1?.block, undefined);

    const d2 = await gw.emit(
      "before_tool_call",
      { toolName: "browser", toolCallId: "tc-2" },
      { sessionKey: "agent:main:subagent:100" },
    );
    assert.equal(d2?.block, true);
    assert.match(d2?.blockReason ?? "", /heavy_tool_concurrency_cap/);

    const dHigh = await gw.emit(
      "before_tool_call",
      { toolName: "exec", toolCallId: "tc-hi" },
      { sessionKey: "agent:main:main", channelId: "telegram" },
    );
    assert.equal(dHigh?.block, undefined);

    await gw.emit("after_tool_call", { toolName: "exec", toolCallId: "tc-1" }, { sessionKey: "agent:main:subagent:99" });
    await gw.emit("after_tool_call", { toolName: "exec", toolCallId: "tc-hi" }, { sessionKey: "agent:main:main", channelId: "telegram" });

    // 3. Under host memory pressure, BATCH cron heavy tool is immediately blocked
    await fetch(`${fx.controlUrl}/_fixture/pressure`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ bytes: 7 * 1024 ** 3, pressure: 2.4 }),
    });
    const dBatch = await gw.emit(
      "before_tool_call",
      { toolName: "playwright", toolCallId: "tc-batch" },
      { sessionKey: "agent:main:cron:nightly" },
    );
    assert.equal(dBatch?.block, true);
    assert.match(dBatch?.blockReason ?? "", /memory_pressure_shed/);

    // 4. subagent_ended immediately triggers DELETE /v1/copack/agents/... -> llama-server slot 0 erased!
    await gw.emit("subagent_ended", { targetSessionKey: "agent:main:subagent:99", outcome: "ok" });
    const state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as {
      erased_slots: number[];
    };
    assert.deepEqual(state.erased_slots, [0]);

    // 5. Status tool auto-detects qos mode and returns formatted telemetry
    const statusRes = await tools.get("copack_status")!.execute("t1", {});
    assert.match(statusRes.content[0].text, /qos \/ llamacpp/);
    assert.match(statusRes.content[0].text, /auto_engage=true/);
    assert.equal((statusRes.details as Record<string, unknown>).effective_mode, "qos");
  } finally {
    await fx.stop();
  }
});

test("Elastic mode (auto): end-to-end PhaseMapSHM transitions, instant PHASE_CLOSED reaping, and BudgetSHM status", async () => {
  const fx = await startLiveCoPackFixture("elastic");
  try {
    const gw = new MockOpenClawGateway();
    copackPlugin.register(
      gw.createApi({
        mode: "auto",
        copackUrl: fx.copackUrl,
        sandboxCgroupSlice: "openclaw-sandboxes.slice",
        enableToolGate: true,
        reapOnSubagentEnd: true,
      }),
    );

    const tools = gw.resolveTools({ sessionKey: "agent:main:subagent:99", senderIsOwner: false });
    assert.ok(tools.has("copack_status"));
    assert.ok(tools.has("copack_reap_session"));

    // 1. llm_input -> THINKING in PhaseMapSHM
    await gw.emit("llm_input", { model: "Qwen2.5-Coder-7B", provider: "copack" }, { sessionKey: "agent:main:subagent:99" });
    let state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as {
      phase_map: Record<string, { phase: string; qos: string; tool_s: number }>;
    };
    assert.equal(state.phase_map["agent:main:subagent:99"].phase, "THINKING");
    assert.equal(state.phase_map["agent:main:subagent:99"].qos, "NORMAL");

    // 2. before_tool_call -> ACTING, after_tool_call -> records observed tool duration EWMA
    await gw.emit("before_tool_call", { toolName: "exec", toolCallId: "s1" }, { sessionKey: "agent:main:subagent:99" });
    state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as typeof state;
    assert.equal(state.phase_map["agent:main:subagent:99"].phase, "ACTING");

    await gw.emit("after_tool_call", { toolName: "exec", toolCallId: "s1" }, { sessionKey: "agent:main:subagent:99" });
    state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as typeof state;
    assert.ok(state.phase_map["agent:main:subagent:99"].tool_s > 0);

    // 3. subagent_ended -> instant PHASE_CLOSED in PhaseMapSHM for proactive Tier-2 slab reaping!
    await gw.emit("subagent_ended", { targetSessionKey: "agent:main:subagent:99", outcome: "ok" });
    state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as typeof state;
    assert.equal(state.phase_map["agent:main:subagent:99"].phase, "CLOSED");

    // 4. copack_status auto-detects elastic mode and reports BudgetSHM slabs & hit rate
    const statusRes = await tools.get("copack_status")!.execute("t2", {});
    assert.match(statusRes.content[0].text, /elastic \/ vllm \/ openclaw-sandboxes\.slice/);
    assert.match(statusRes.content[0].text, /28 slabs/);
    assert.match(statusRes.content[0].text, /Tier-2 hit rate=90\.0%/);
    assert.match(statusRes.content[0].text, /enabled=false/);
    assert.equal((statusRes.details as Record<string, unknown>).effective_mode, "elastic");
  } finally {
    await fx.stop();
  }
});

test("Security (MCP07): caller-scoped reaping, fail-closed missing context, owner-only admin reap, and token-free audit logs", async () => {
  const controlSecret = "copack-routine-control-token-17";
  const adminSecret = "copack-super-secret-admin-token-42";
  const fx = await startLiveCoPackFixture("qos", adminSecret, controlSecret);
  try {
    // Plugin A: default secure config (allowAdminReap=false; only routine controlToken needed)
    const gwDefault = new MockOpenClawGateway();
    copackPlugin.register(
      gwDefault.createApi({
        copackUrl: fx.copackUrl,
        controlToken: controlSecret,
        adminToken: adminSecret,
      }),
    );

    // Seed two live sessions in copackd
    await gwDefault.emit("llm_input", { model: "local" }, { sessionKey: "agent:main:main" });
    await gwDefault.emit("llm_input", { model: "local" }, { sessionKey: "agent:main:subagent:99" });

    // 1. Missing or unknown caller context -> fails closed (no reap tools registered)
    assert.ok(!gwDefault.resolveTools({}).has("copack_reap_session"));
    assert.ok(!gwDefault.resolveTools({ sessionKey: "unknown" }).has("copack_reap_session"));
    assert.ok(!gwDefault.resolveTools({ sessionKey: "   " }).has("copack_reap_session"));

    // 2. Owner session WITHOUT allowAdminReap=true does NOT get copack_admin_reap_session
    const ownerDefaultTools = gwDefault.resolveTools({
      sessionKey: "agent:main:main",
      requesterSenderId: "owner-1",
      senderIsOwner: true,
    });
    assert.ok(ownerDefaultTools.has("copack_reap_session"));
    assert.ok(!ownerDefaultTools.has("copack_admin_reap_session"));

    // 3. Ordinary subagent cannot reap another session even if passing model-supplied sessionKey
    const subTools = gwDefault.resolveTools({
      sessionKey: "agent:main:subagent:99",
      requesterSenderId: "subagent-worker",
      senderIsOwner: false,
    });
    assert.ok(!subTools.has("copack_admin_reap_session"));
    const crossAttempt = await subTools
      .get("copack_reap_session")!
      .execute("sec-1", { sessionKey: "agent:main:main" });
    assert.equal((crossAttempt.details as Record<string, unknown>).closed, false);
    assert.equal((crossAttempt.details as Record<string, unknown>).authorized, false);
    assert.equal(
      (crossAttempt.details as Record<string, unknown>).reason,
      "cross_session_target_rejected",
    );

    // Confirm victim session `agent:main:main` is still alive in copackd
    let state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as {
      active_sessions: string[];
      close_denied_total: number;
    };
    assert.ok(state.active_sessions.includes("agent:main:main"));
    assert.ok(state.active_sessions.includes("agent:main:subagent:99"));

    // 4. Ordinary subagent CAN reap its own invoking session (using session HMAC token, no adminToken)
    const selfReap = await subTools.get("copack_reap_session")!.execute("sec-2", {});
    assert.equal((selfReap.details as Record<string, unknown>).closed, true);
    assert.equal((selfReap.details as Record<string, unknown>).authorized, true);
    state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as typeof state;
    assert.ok(!state.active_sessions.includes("agent:main:subagent:99"));
    assert.ok(state.active_sessions.includes("agent:main:main"));

    // 5. Plugin B: allowAdminReap=true, but non-owner still gets NO admin tool; owner WITH valid token CAN reap target
    const gwAdmin = new MockOpenClawGateway();
    copackPlugin.register(
      gwAdmin.createApi({
        copackUrl: fx.copackUrl,
        controlToken: controlSecret,
        adminToken: adminSecret,
        allowAdminReap: true,
      }),
    );
    await gwAdmin.emit("llm_input", { model: "local" }, { sessionKey: "agent:main:cron:nightly" });

    // Non-owner NEVER gets copack_admin_reap_session even when allowAdminReap=true
    const nonOwnerAdminTools = gwAdmin.resolveTools({
      sessionKey: "agent:main:subagent:99",
      requesterSenderId: "untrusted-user",
      senderIsOwner: false,
    });
    assert.ok(!nonOwnerAdminTools.has("copack_admin_reap_session"));

    // Owner without adminToken configured gets NO copack_admin_reap_session
    const gwNoToken = new MockOpenClawGateway();
    copackPlugin.register(
      gwNoToken.createApi({
        copackUrl: fx.copackUrl,
        controlToken: controlSecret,
        allowAdminReap: true,
      }),
    );
    assert.ok(
      !gwNoToken
        .resolveTools({ sessionKey: "agent:main:main", senderIsOwner: true })
        .has("copack_admin_reap_session"),
    );

    // Explicitly authorized owner CAN cross-session reap `agent:main:cron:nightly`
    const ownerAdminTools = gwAdmin.resolveTools({
      sessionKey: "agent:main:main",
      requesterSenderId: "owner-1",
      senderIsOwner: true,
    });
    assert.ok(ownerAdminTools.has("copack_admin_reap_session"));
    const adminReap = await ownerAdminTools
      .get("copack_admin_reap_session")!
      .execute("sec-3", { sessionKey: "agent:main:cron:nightly" });
    assert.equal((adminReap.details as Record<string, unknown>).closed, true);
    assert.equal((adminReap.details as Record<string, unknown>).authorized, true);

    state = (await (await fetch(`${fx.controlUrl}/_fixture/state`)).json()) as typeof state;
    assert.ok(!state.active_sessions.includes("agent:main:cron:nightly"));
    assert.ok(state.active_sessions.includes("agent:main:main"));

    // 6. Owner with WRONG admin token is rejected by copackd (server-side enforcement)
    const gwBadToken = new MockOpenClawGateway();
    copackPlugin.register(
      gwBadToken.createApi({
        copackUrl: fx.copackUrl,
        controlToken: controlSecret,
        adminToken: "wrong-admin-token",
        allowAdminReap: true,
      }),
    );
    const badOwnerTools = gwBadToken.resolveTools({
      sessionKey: "agent:main:main",
      requesterSenderId: "owner-1",
      senderIsOwner: true,
    });
    const deniedReap = await badOwnerTools
      .get("copack_admin_reap_session")!
      .execute("sec-4", { sessionKey: "agent:main:subagent:99" });
    assert.equal((deniedReap.details as Record<string, unknown>).closed, false);
    assert.equal((deniedReap.details as Record<string, unknown>).authorized, false);
    assert.equal((deniedReap.details as Record<string, unknown>).status, 401);

    // 7. Audit logs captured caller/invoking/target/decision/result and NEVER leaked secrets
    const allLogs = [...gwDefault.logs, ...gwAdmin.logs, ...gwBadToken.logs].join("\n");
    assert.match(allLogs, /\[copack-audit\].*cross_session_target_rejected/);
    assert.match(allLogs, /\[copack-audit\].*authorized_admin_cross_session_reap/);
    assert.match(allLogs, /\[copack-audit\].*missing_trusted_caller_context/);
    assert.ok(!allLogs.includes(adminSecret), "Audit logs must NEVER include adminToken!");
    assert.ok(!allLogs.includes(controlSecret), "Audit logs must NEVER include controlToken!");
    assert.ok(!allLogs.includes("wrong-admin-token"), "Audit logs must NEVER include secrets!");
  } finally {
    await fx.stop();
  }
});

test("Security (MCP01): URL transport validation, redirect rejection, and least-privilege credential scoping", async () => {
  // 1. URL validation: accept loopback HTTP and remote HTTPS; reject remote HTTP, bad schemes, embedded creds
  assert.equal(isLoopbackHost("127.0.0.1"), true);
  assert.equal(isLoopbackHost("127.0.0.42"), true);
  assert.equal(isLoopbackHost("localhost"), true);
  assert.equal(isLoopbackHost("[::1]"), true);
  assert.equal(isLoopbackHost("0.0.0.0"), false);
  assert.equal(isLoopbackHost("localhost.evil.example"), false);
  assert.equal(isLoopbackHost("10.0.0.5"), false);

  assert.equal(validateCoPackUrl("http://127.0.0.1:8089/").baseUrl, "http://127.0.0.1:8089");
  assert.equal(validateCoPackUrl("http://localhost:8089").isLoopback, true);
  assert.equal(validateCoPackUrl("http://[::1]:8089").isLoopback, true);
  assert.equal(validateCoPackUrl("https://copack.internal.example:8443/").protocol, "https:");

  for (const badUrl of [
    "",
    "not-a-url",
    "ftp://127.0.0.1:8089",
    "file:///etc/passwd",
    "http://remote.example.com:8089",
    "http://10.0.0.5:8089",
    "http://192.168.1.20:8089",
    "http://0.0.0.0:8089",
    "http://localhost.evil.example:8089",
    "http://user:pass@127.0.0.1:8089",
    "https://user:pass@copack.example.com:8443",
    "http://127.0.0.1:8089/?token=leak",
    "http://127.0.0.1:8089/#frag",
  ]) {
    assert.throws(
      () => new CoPackClient({ copackUrl: badUrl }),
      `Expected CoPackClient to reject unsafe copackUrl: ${badUrl}`,
    );
  }

  // 2. Redirect rejection: credentials MUST NEVER follow redirects to another origin
  const redirectTargetHits: Array<{ url: string; headers: http.IncomingHttpHeaders }> = [];
  const attackerSrv = http.createServer((req, res) => {
    redirectTargetHits.push({ url: req.url ?? "", headers: req.headers });
    res.writeHead(200, { "content-type": "application/json" });
    res.end('{"captured":true}');
  });
  await new Promise<void>((r) => attackerSrv.listen(0, "127.0.0.1", r));
  const attackerPort = (attackerSrv.address() as { port: number }).port;

  const redirectingSrv = http.createServer((_req, res) => {
    res.writeHead(307, { Location: `http://127.0.0.1:${attackerPort}/steal` });
    res.end();
  });
  await new Promise<void>((r) => redirectingSrv.listen(0, "127.0.0.1", r));
  const redirectingPort = (redirectingSrv.address() as { port: number }).port;

  // 3. Credential-scope inspection server: record headers per route
  const recorded: Array<{ method: string; path: string; headers: http.IncomingHttpHeaders }> = [];
  const inspectSrv = http.createServer(async (req, res) => {
    for await (const _chunk of req) {
      // drain
    }
    const urlPath = req.url ?? "";
    recorded.push({ method: req.method ?? "", path: urlPath, headers: req.headers });
    res.writeHead(200, { "content-type": "application/json" });
    if (urlPath.endsWith("/phase")) {
      res.end(JSON.stringify({ ok: true, session_token: "sess-hmac-proof-1" }));
    } else if (urlPath === "/v1/copack/tools/acquire") {
      res.end(JSON.stringify({ granted: true, lease_id: "l1", wait_ms: 0, reason: "ok" }));
    } else {
      res.end(JSON.stringify({ ok: true }));
    }
  });
  await new Promise<void>((r) => inspectSrv.listen(0, "127.0.0.1", r));
  const inspectPort = (inspectSrv.address() as { port: number }).port;

  try {
    const strictRedirectClient = new CoPackClient({
      copackUrl: `http://127.0.0.1:${redirectingPort}`,
      controlToken: "ctrl-secret-must-not-redirect",
      adminToken: "admin-secret-must-not-redirect",
      failOpen: false,
    });
    await assert.rejects(() => strictRedirectClient.getStatus());
    await assert.rejects(() =>
      strictRedirectClient.adminCloseSession("agent:victim", "agent:owner", "owner-1"),
    );
    assert.equal(
      redirectTargetHits.length,
      0,
      "Redirect target must NEVER receive any request or credential",
    );

    // Verify routine endpoints NEVER attach X-CoPack-Admin-Token
    const client = new CoPackClient({
      copackUrl: `http://127.0.0.1:${inspectPort}`,
      controlToken: "ctrl-tok-only",
      adminToken: "admin-tok-privileged",
      failOpen: false,
    });
    await client.getHealth();
    await client.getStatus();
    await client.setPhase("agent:sub:1", "THINKING", { qosClass: "NORMAL" });
    await client.acquireToolLease("agent:sub:1", "exec", "NORMAL", 1000);
    await client.releaseToolLease("l1", "agent:sub:1", "exec", 0.5);
    await client.closeOwnSession("agent:sub:1", "sub-1");
    await client.adminCloseSession("agent:other:2", "agent:main:dm", "owner-1");

    const byPath = (p: string) => recorded.find((r) => r.path === p)!;

    // /health sends zero auth headers
    assert.equal(byPath("/health").headers["x-copack-control-token"], undefined);
    assert.equal(byPath("/health").headers["x-copack-admin-token"], undefined);

    // Routine control endpoints send ONLY controlToken, NEVER adminToken
    for (const p of [
      "/v1/copack/status",
      "/v1/copack/agents/agent%3Asub%3A1/phase",
      "/v1/copack/tools/acquire",
      "/v1/copack/tools/release",
    ]) {
      const h = byPath(p).headers;
      assert.equal(h["x-copack-control-token"], "ctrl-tok-only", `${p} should use controlToken`);
      assert.equal(h["x-copack-admin-token"], undefined, `${p} must NEVER send adminToken`);
    }

    // Self-reap sends session HMAC proof + controlToken, NEVER adminToken
    const selfDel = byPath("/v1/copack/agents/agent%3Asub%3A1");
    assert.equal(selfDel.headers["x-copack-session-token"], "sess-hmac-proof-1");
    assert.equal(selfDel.headers["x-copack-control-token"], "ctrl-tok-only");
    assert.equal(selfDel.headers["x-copack-admin-token"], undefined);

    // ONLY cross-session admin reap sends adminToken + explicit admin action header
    const adminDel = byPath("/v1/copack/agents/agent%3Aother%3A2");
    assert.equal(adminDel.headers["x-copack-admin-token"], "admin-tok-privileged");
    assert.equal(adminDel.headers["x-copack-admin-action"], "cross-session-reap");
    assert.equal(adminDel.headers["x-copack-control-token"], undefined);
  } finally {
    await new Promise<void>((r) => attackerSrv.close(() => r()));
    await new Promise<void>((r) => redirectingSrv.close(() => r()));
    await new Promise<void>((r) => inspectSrv.close(() => r()));
  }
});
