/**
 * End-to-end Node.js test suite for BOTH OpenClaw plugins:
 *   - Case 1: `copack-laptop`    (Ollama / llama.cpp / MLX + --pacing-auto-engage + heavy-tool gate + slot erase)
 *   - Case 2: `copack-dgx-spark` (vLLM + PhaseMapSHM + BudgetSHM + unpaced native priority + instant slab reap)
 *
 * Spawns a real Python `CoPackDaemon` backed by a live local HTTP mock backend,
 * loads both TypeScript plugins directly, fires official OpenClaw plugin hooks,
 * and asserts live end-to-end state transitions.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  classifyOpenClawSession,
  type OpenClawHookContext,
  type OpenClawHookEvent,
  type OpenClawPluginApi,
  type OpenClawToolCallDecision,
  type OpenClawToolSpec,
} from "../shared/copack-core.ts";
import copackLaptopPlugin from "../copack-laptop/src/index.ts";
import copackDgxSparkPlugin from "../copack-dgx-spark/src/index.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..", "..");

type HookFn = (
  event: OpenClawHookEvent,
  ctx?: OpenClawHookContext,
) => Promise<OpenClawToolCallDecision | void> | OpenClawToolCallDecision | void;

class MockOpenClawGateway {
  readonly hooks = new Map<string, HookFn[]>();
  readonly tools = new Map<string, OpenClawToolSpec>();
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
      registerTool: (spec) => {
        this.tools.set(spec.name, spec);
      },
    };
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

async function startLiveCoPackFixture(mode: "laptop" | "dgx-spark"): Promise<StartedDaemon> {
  const pyScript = `
import json, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from copack_agents.adapters import PortablePosixDriver
from copack_agents.budget_shm import BudgetSHM
from copack_agents.copackd import CoPackDaemon
from copack_agents.phase_shm import PhaseMapSHM

mode = sys.argv[1]
erased_slots = []
chat_count = 0
td = tempfile.TemporaryDirectory()
phase_path = Path(td.name) / "phase.shm" if mode == "dgx-spark" else None
budget_path = Path(td.name) / "budget.shm" if mode == "dgx-spark" else None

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
            body = json.dumps({"erased_slots": erased_slots, "chat_count": chat_count, "phase_map": phase_map}).encode()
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
    backend_type=("llamacpp" if mode == "laptop" else "vllm"),
    listen_port=0,
    max_inflight=0,
    pacing_auto_engage=(mode == "laptop"),
    phase_shm_path=phase_path,
    budget_shm_path=budget_path,
    max_concurrent_heavy_tools=(1 if mode == "laptop" else 4),
    heavy_tool_high_reserve=1,
    sandbox_driver=driver,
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

  const proc = spawn("python3", ["-c", pyScript, mode], {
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
});

test("Both plugin manifests declare valid IDs and entrypoints", () => {
  for (const id of ["copack-laptop", "copack-dgx-spark"]) {
    const manifestPath = path.join(REPO_ROOT, "plugins", "openclaw", id, "openclaw.plugin.json");
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    assert.equal(manifest.id, id);
    assert.equal(manifest.configSchema.type, "object");
  }
});

test("Case 1 (copack-laptop): end-to-end auto-pacing, heavy-tool pressure shedding, and llama-server slot erase", async () => {
  const fx = await startLiveCoPackFixture("laptop");
  try {
    const gw = new MockOpenClawGateway();
    copackLaptopPlugin.register(
      gw.createApi({
        copackUrl: fx.copackUrl,
        backendType: "llamacpp",
        enableToolGate: true,
        heavyToolTimeoutMs: 120,
        blockOnToolReject: true,
      }),
    );

    assert.ok(gw.tools.has("copack_laptop_status"));
    assert.ok(gw.tools.has("copack_reap_session"));

    // 1. Subagent spawned + hits copackd chat endpoint (assigns llama-server slot 0)
    await gw.emit("subagent_spawned", { childSessionKey: "agent:main:subagent:99" });
    await gw.emit("llm_input", { model: "qwen2.5-coder:14b", provider: "copack-local" }, { sessionKey: "agent:main:subagent:99" });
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

    // Release both leases via after_tool_call
    await gw.emit("after_tool_call", { toolName: "exec", toolCallId: "tc-1" }, { sessionKey: "agent:main:subagent:99" });
    await gw.emit("after_tool_call", { toolName: "exec", toolCallId: "tc-hi" }, { sessionKey: "agent:main:main", channelId: "telegram" });

    // 3. Under macOS/host memory pressure, BATCH cron heavy tool is immediately blocked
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

    // 5. Status tool returns formatted telemetry
    const statusRes = await gw.tools.get("copack_laptop_status")!.execute("t1", {});
    assert.match(statusRes.content[0].text, /Laptop\/llamacpp/);
    assert.match(statusRes.content[0].text, /auto_engage=true/);
  } finally {
    await fx.stop();
  }
});

test("Case 2 (copack-dgx-spark): end-to-end PhaseMapSHM transitions, instant PHASE_CLOSED reaping, and BudgetSHM status", async () => {
  const fx = await startLiveCoPackFixture("dgx-spark");
  try {
    const gw = new MockOpenClawGateway();
    copackDgxSparkPlugin.register(
      gw.createApi({
        copackUrl: fx.copackUrl,
        sandboxCgroupSlice: "openclaw-sandboxes.slice",
        enableToolGate: true,
        reapOnSubagentEnd: true,
      }),
    );

    assert.ok(gw.tools.has("copack_elastic_status"));
    assert.ok(gw.tools.has("copack_reap_session"));

    // 1. llm_input -> THINKING in PhaseMapSHM
    await gw.emit("llm_input", { model: "Qwen2.5-Coder-7B", provider: "copack-spark" }, { sessionKey: "agent:main:subagent:99" });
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

    // 4. copack_elastic_status reports BudgetSHM slabs, hit rate, and unpaced native-priority mode
    const statusRes = await gw.tools.get("copack_elastic_status")!.execute("t2", {});
    assert.match(statusRes.content[0].text, /DGX Spark \/ openclaw-sandboxes\.slice/);
    assert.match(statusRes.content[0].text, /28 slabs/);
    assert.match(statusRes.content[0].text, /Tier-2 hit rate=90\.0%/);
    assert.match(statusRes.content[0].text, /enabled=false/);
  } finally {
    await fx.stop();
  }
});
