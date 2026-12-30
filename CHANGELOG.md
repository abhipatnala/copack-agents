# Changelog

All notable changes to `copack-agents` are documented here.

## [1.0.2] - 2026-12-30

### Security & Hardening (`MCP01` Remediation)
- **Strict daemon URL & redirect validation (`plugins/openclaw/copack-agents/src/core.ts`):** Added `validateCoPackUrl()` enforcing `new URL(...)` parsing, rejecting unsupported schemes and embedded URL credentials, restricting plaintext `http://` strictly to validated loopback hosts (`localhost`, `127.0.0.0/8`, `::1`), requiring `https://` for remote daemons, pinning request paths to the validated origin, and setting `redirect: "error"` on every `fetch(...)` call so credentials are never forwarded across redirects or downgraded to HTTP.
- **Least-privilege credential separation (`copack_agents/runtime/copackd.py`, `copack_agents/cli.py`, `plugins/openclaw/copack-agents/src/core.ts`, `src/index.ts`):** Added `--control-token` / `controlToken` (`X-CoPack-Control-Token`) for routine control-plane telemetry, phase updates, and heavy-tool gating (strictly rejected with `403` for cross-session reaping), scoped `X-CoPack-Session-Token` per `(origin, sessionKey)` for self-reaping without requiring admin credentials, stripped all auth headers from `/health`, and restricted `adminToken` (`X-CoPack-Admin-Token`) strictly to explicit owner-authorized `copack_admin_reap_session` calls when `allowAdminReap: true`.
- **Test suite cleanup & regression coverage:** Added `MCP01` transport, redirect-rejection, and credential-scope tests in `plugins/openclaw/tests/openclaw_plugins.test.ts` and `tests/test_openclaw_integration.py`, and removed brittle prose/comment meta-lint tests (`tests/test_prose_limits.py`, `tests/test_policy_names.py`, `tests/test_ci_workflow.py`).

## [1.0.1] - 2026-12-30

### Fixed
- **OpenClaw `contracts.tools` manifest declaration (`plugins/openclaw/copack-agents/openclaw.plugin.json`, `src/index.ts`):** Declared explicit `contracts.tools` (`copack_status`, `copack_reap_session`, `copack_admin_reap_session`) and factory tool names required by OpenClaw `2026.5+` so `openclaw plugins doctor` reports zero diagnostics and all tools register cleanly.
- **Scoped ClawHub package name (`@abhipatnala/copack-agents`):** Published under the publisher-scoped package name required by ClawHub's `/api/v1/packages/<name>` resolver so `openclaw plugins install clawhub:@abhipatnala/copack-agents` installs directly out of the box.

## [1.0.0] - 2026-12-29

First stable release of `copack-agents` on both PyPI and ClawHub, hardening cross-session authorization across the daemon and OpenClaw plugin (`MCP07` remediation) with zero impact on inference hot paths or benchmark performance.

### Security & Hardening
- **Caller-scoped OpenClaw session reaping (`plugins/openclaw/copack-agents/src/index.ts`, `src/core.ts`):** Bound `copack_reap_session` strictly to OpenClaw's authenticated tool factory execution context (`api.registerTool((toolCtx) => ...)`), removed model-supplied target parameters, and failed closed (withholding the tool) when trusted caller identity is unavailable.
- **Separated owner-only admin reaping:** Added opt-in `copack_admin_reap_session` (disabled by default via `allowAdminReap: false`), exposed exclusively when `allowAdminReap: true`, `toolCtx.senderIsOwner === true`, a valid invoking session is present, and `adminToken` is configured for server-side verification.
- **Daemon-side ownership & HMAC session tokens (`copack_agents/runtime/copackd.py`):** Minted per-daemon, session-scoped 256-bit HMAC proofs (`X-CoPack-Session-Token`), enforced fail-closed `403 Forbidden` checks across `DELETE /v1/copack/agents/<id>`, `POST /v1/copack/agents/<id>/close`, and `POST /v1/copack/agents/<id>/phase` (`CLOSED`) for mismatched session tokens, missing/unknown caller identities, or cross-session deletion without `--admin-token` + `X-CoPack-Admin-Action: cross-session-reap`.
- **Token-free destructive audit logging & authorization tests:** Added structured audit records on every allowed/denied close decision (never logging tokens) and end-to-end Python + Node authorization regression tests (`tests/test_openclaw_integration.py`, `plugins/openclaw/tests/openclaw_plugins.test.ts`).

### Added & Changed
- **PyPI distribution & Trusted Publishing (`.github/workflows/publish.yml`):** Clean `copack_agents*`-only wheel, isolated venv wheel smoke tests, and OIDC Trusted Publishing to PyPI.
- **Compiled ESM plugin runtime (`plugins/openclaw/copack-agents/dist/`):** Zero-dependency `scripts/build.mjs` emitting `dist/core.js` and `dist/index.js` for Node 20+ and ClawHub compatibility.
- **Streamlined repository layout:** Consolidated papers under `papers/` (`v0.0.1/`, `v0.0.2/`), benchmark tables under `results/README.md`, and breathing trace GIF under `results/paper2_dgx_spark/`.

## [0.0.2] - 2026-12-29

Elastic unified-memory co-packing release (`v0.0.2`), validated across the full Paper 2 (`E1–E6`) evaluation matrix on live NVIDIA DGX Spark (`GB10`, 121 GiB unified memory, `TP = 1`), plus native OpenClaw plugins and a domain-organized repository layout.

### `v0.0.1` vs. `v0.0.2` — What Changed

| Area | `v0.0.1` (Paper 1, [arXiv:2612.35695](https://arxiv.org/abs/2612.35695)) | `v0.0.2` (Paper 2, [papers/v0.0.2/main.pdf](papers/v0.0.2/main.pdf)) |
|---|---|---|
| **Core idea** | Zero-swap dirty-page sandbox freezing (`userfaultfd` + `O_DIRECT` delta paging), `PhaseMapSHM`, `auto_belady` KV eviction, and `vft` deadline queue key | **Bidirectional elastic RAM sharing** between sandboxes and `vLLM`'s offloaded KV cache inside one conserved host RAM pool |
| **Host RAM boundary** | Static RAM split (sandbox cgroup vs. startup-pinned `vLLM` CPU KV tier) | `BudgetSHM` v2 two-phase shrink-before-grow conservation + `ElasticSlabPool` (`mmap`/`munmap` slabs) + `effective_working_bytes` stripping dead cgroup v2 `inactive_file` |
| **KV eviction & NVMe tier** | Single-tier `auto_belady` over write-through `fs` tier | Tier-specialized `low_queue` on Tier-1 DMA gateway (fixes Two-Tier Policy Inversion), workload-adaptive `auto_belady_v2` + QoS on Tier-2, proactive `PHASE_CLOSED` slab reaping + sparse compaction, and write-on-evict `ExclusiveDiskSpillStore` (`POSIX_FADV_DONTNEED` default on Linux) |
| **Scheduling & pacing** | Removed active-agent SLA cap (never caps running agents); static `vft` deadline key¹ | **Zero active-agent cap** (all `N` sandboxes stay running). Adds `QueuePacingGate` (smooth WFQ pacing on in-flight *LLM HTTP requests* only, with `HIGH` reserve + `BATCH` aging, plus opt-in engine-agnostic `--pacing-auto-engage` across `3B–70B` models); benchmarked 6-way against pure unpaced elastic RAM (`--pacing-max-inflight 0`) |
| **Engines & workloads** | `vLLM 0.35.0` text coding agents (`7B` / `14B-AWQ`) | Engine-agnostic `copackd` OpenAI reverse proxy, multimodal VLM token estimator, and `VLLMAdapter` / `SGLangAdapter` / `LlamaCppAdapter` (`TP = 1`) |
| **Validated hardware** | **GCP** (`n2-standard-32` Firecracker KVM + `g2-standard-8`/`12` NVIDIA L4 24 GiB) | **NVIDIA DGX Spark** (`GB10`, 121 GiB unified LPDDR5X, `0 B` swap) across `7B` FP8, `32B` FP8, `7B` VLM, `N = 32..512`, and Poisson steady state |

*¹ Note on `v0.0.1`'s static deadline key (`vft`): arrival cut-in inside `vLLM`'s static priority queue is bounded to `50 s` at the default settings, a bound that limits who may go ahead, not how long a request waits, and that holds only when one helper stamps every request once.*

### Added
- **Elastic `mmap`/`munmap` Tier-2 KV slab pool** (`copack_agents/memory/elastic_slab_pool.py`, `copack_agents/memory/elastic_kv_tier.py`): out-of-tree `vLLM 0.35.0` `SecondaryTierManager` with slot-aligned OS slabs (`256–512 MiB`), per-slot pinning, duplicate-put dedup, hot-chunk evacuation, proactive `PHASE_CLOSED` reaping (both `BudgetSHM` and standalone modes), lock-free dual-pinned sparse-slab compaction, and write-on-evict `ExclusiveDiskSpillStore` (`fdatasync` + `POSIX_FADV_DONTNEED` enabled by default on Linux).
- **Two-phase shrink-before-grow conservation & `BudgetSHM` v2** (`copack_agents/ipc/budget_shm.py`, `copack_agents/memory/rebalancer.py`): dual 128 B cache-line seqlocks with 64-bit slab fields, `TP = 1` PID ownership enforcement, proportional multi-slab burst control (`max_step_slabs`), decoupled Tier-2 DRAM vs. GPU HBM pressure, and `effective_working_bytes` stripping clean `inactive_file` from cgroup v2 (`copack_agents/memory/cgroup.py`).
- **Tier-specialized eviction (`COPACK_TIER1_POLICY_MODE=low_queue`)** (`copack_agents/scheduling/vllm_phase_policy.py`): resolves the Two-Tier Policy Inversion thrash loop on small Tier-1 DMA gateways while keeping `auto_belady` + overdue `ACTING -> IDLE` decay on Tier-2.
- **Engine-agnostic `copackd` OpenAI proxy & smooth WFQ `QueuePacingGate`** (`copack_agents/runtime/copackd.py`, `copack_agents/scheduling/priority_proxy.py`, `copack_agents/runtime/adapters.py`): reserved `HIGH` QoS lanes, smooth wait-credit aging (`batch_max_wait_s`), opt-in engine-agnostic `--pacing-auto-engage` (defaulting to unpaced `--max-inflight 0`), QoS-aware `ToolConcurrencyGate`, `BaseException`-safe slot leases, base64-stripped multimodal VLM token estimation, rolling-prefix `warm` detection, automatic `idle_close_ttl_s` reaping, `VLLMAdapter`/`SGLangAdapter`/`LlamaCppAdapter`, and zero-subprocess macOS child-tree RSS tracking.
- **Unified OpenClaw plugin (`plugins/openclaw/copack-agents/`, package `copack-agents`) & CLI generator (`copack_agents/integrations/openclaw.py`)**: self-contained, zero-dependency plugin (`id: "copack-agents"`, `mode: "auto" | "qos" | "elastic"`), `copack-agents openclaw detect|init`, and Node 24 E2E + `npm pack` CI tests (`plugins/openclaw/tests/openclaw_plugins.test.ts`).
- **Paper 2 technical report, zero-dependency vector figure pipeline, and DGX Spark `E1–E6` dataset** (`papers/v0.0.2/`, `results/paper2_dgx_spark/`, `benchmarks/spark/`, `scripts/spark/`).
- **Provenance & leak verification** (`copack_agents/telemetry/provenance.py`, `copack_agents/telemetry/leak_check.py`, `copack_agents/telemetry/access_log.py`) plus comprehensive unit and integration test suites (`tests/`).

### Changed
- **Domain package layout:** Organized `copack_agents/` (`common/`, `ipc/`, `memory/`, `scheduling/`, `runtime/`, `telemetry/`, `integrations/`), `benchmarks/` (`spark/`, `firecracker/`, `vllm/`), `scripts/` (`spark/`, `gcp/`), `papers/` (`v0.0.1/`, `v0.0.2/`), and `results/` (`paper1_gcp/`, `paper2_dgx_spark/`) with shared backward-compatible module aliases in `copack_agents/common/compat.py`.

## [0.0.1] - 2026-12-18

Initial open-source release of `copack-agents` (`v0.0.1`, [arXiv:2612.35695](https://arxiv.org/abs/2612.35695)).

### Included
- **Zero-swap Firecracker microVM coordinator** (`copack_agents/runtime/fc_coordinator.py`) with four C11 helpers (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`) using `O_DIRECT` demand paging, optional 32 KiB clustering and hot-set prefetching, sparse `SEEK_DATA`/`SEEK_HOLE` delta merges with validated `.h128` golden-hash caching, and fresh guest entropy (`PUT /entropy`).
- **Hard RAM admission & split-phase memory budget** (`copack_agents/scheduling/active_set.py`) driven by per-agent observed `VmRSS`, transient tool burst leases, and Linux cgroup v2 PSI (`memory.pressure`).
- **Lock-free shared-memory phase plane** (`copack_agents/ipc/phase_shm.py`) with 64-byte seqlock slots, `CLOSED`-slot recycling, deterministic hashing for `> 32`-byte agent IDs, and authoritative `PHASE_CLOSED` emitted strictly on sandbox teardown (`destroy_agent()`).
- **Phase-aware `vLLM 0.35.0` KV-cache eviction plugin** (`copack_agents/scheduling/vllm_phase_policy.py`) implementing quantized `auto_belady` reuse-time estimation with closed-owner pruning on shared blocks.
- **Deadline-key priority scheduling (label `vft`) & per-agent `cache_salt`** (`copack_agents/scheduling/priority_proxy.py`), bounding Turn-0 arrival cut-in inside `vLLM`'s static priority queue and deriving 128-bit per-agent `HMAC-SHA256` salts.
- **Cross-pool NVMe coordination & disk GC** (`copack_agents/scheduling/io_gate.py`, `copack_agents/memory/nvme_kv_gc.py`) plus CLI diagnostics and staging-buffer cliff checks (`copack_agents/cli.py`).
- **Paper 1 technical report, GCP datasets, and benchmark harness** (`papers/v0.0.1/`, `results/paper1_gcp/`, `benchmarks/firecracker/`, `benchmarks/vllm/`, `scripts/gcp/`).
