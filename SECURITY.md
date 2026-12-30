# Security Policy

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Instead, please report them privately using **GitHub Private Vulnerability Reporting**:

1. Go to the **Security** tab of `abhipatnala/copack-agents`.
2. Click **Advisories** → **Report a vulnerability**.

If GitHub Private Vulnerability Reporting is unavailable, open a minimal issue asking for a private contact channel without including exploit details.

### What to Include
- Component affected (e.g., `csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `copack_agents/runtime/copackd.py`, `plugins/openclaw/copack-agents/`, `PhaseMapSHM` / `BudgetSHM`, `copack_agents/runtime/fc_coordinator.py`)
- Reproduction steps or proof-of-concept
- Affected OS, kernel version, Python/Node version, and commit SHA

We aim to acknowledge reports within **72 hours** and provide a remediation plan or status update within **7 days**.

## Security Scope & Deployment Hardening Notes

`copack-agents` is a single-node co-packing runtime (`cgroup v2`, shared memory, local OpenAI-compatible LLM proxy, and optional Firecracker/KVM helpers). When deploying or testing:

- **`copackd` OpenAI reverse proxy (`copack_agents/runtime/copackd.py`):**
  - Always bind to `127.0.0.1` unless fronted by TLS/reverse-proxy authentication.
  - Set `--control-token` to protect routine `/v1/copack/*` and `/metrics` control-plane calls without granting cross-session cleanup privileges, and reserve `--admin-token` exclusively for privileged cross-session administrative cleanup.
- **Session-Scoped Cleanup & Cross-Session Authorization (`v1.0.0+`):**
  - `copackd` mints a per-daemon, session-scoped 256-bit HMAC token (`X-CoPack-Session-Token`) bound strictly to each `agent_id` on `POST /v1/copack/agents/<id>/phase`.
  - Destructive session-close endpoints (`DELETE /v1/copack/agents/<id>`, `POST /v1/copack/agents/<id>/close`, and `POST /v1/copack/agents/<id>/phase` with `phase="CLOSED"`) enforce caller ownership:
    - If `X-CoPack-Session-Token` is presented, it must cryptographically match the target session (`403 session_token_mismatch` otherwise).
    - If `X-CoPack-Caller-Session` is empty or unknown (`""`, `"unknown"`, `"anonymous"`), the request fails closed (`403 missing_caller_identity`).
    - Cross-session deletion (`X-CoPack-Caller-Session != target`) is rejected (`403 cross_session_reap_forbidden`) unless `--admin-token` is configured on `copackd`, a matching admin token is presented, **and** `X-CoPack-Admin-Action: cross-session-reap` is explicitly supplied.
  - Every allowed and denied destructive close is recorded in structured audit logs (caller principal, invoking session, target session, authorization decision, reason, and result) without logging tokens or secrets.
- **OpenClaw Plugin (`copack-agents`, `plugins/openclaw/copack-agents/`):**
  - **Transport & redirect hardening (`v1.0.2+`):** `CoPackClient` strictly validates `copackUrl` with `new URL(...)`, rejects embedded URL credentials and unsupported schemes, permits plaintext `http://` **only** for explicitly validated loopback hosts (`localhost`, `127.0.0.0/8`, `::1`), requires `https://` for any remote host, pins every request path to the validated origin, and sets `redirect: "error"` on all outbound `fetch(...)` calls so credentials are never forwarded across redirects or downgraded to HTTP.
  - **Least-privilege credential separation (`v1.0.2+`):** Routine telemetry, lifecycle phase updates, and heavy-tool gating use optional `controlToken` (`X-CoPack-Control-Token`, which `copackd` never accepts for cross-session reaping), self-reaping uses the origin- and session-bound HMAC `X-CoPack-Session-Token`, `/health` sends no credentials, and `adminToken` (`X-CoPack-Admin-Token`) is passed to `CoPackClient` and attached **exclusively** on explicit owner-authorized `copack_admin_reap_session` cross-session cleanup when `allowAdminReap: true`.
  - `copack_reap_session` is registered via OpenClaw's tool factory (`api.registerTool((ctx) => ...)`) and bound strictly to the authenticated invoking session from OpenClaw's trusted execution context. It accepts **no** model-supplied target session parameter and **fails closed** (tool withheld) whenever caller identity is unavailable.
  - Arbitrary cross-session reaping is separated into `copack_admin_reap_session`, which is **disabled by default** (`allowAdminReap: false`) and exposed only when `allowAdminReap: true`, `toolCtx.senderIsOwner === true`, a trusted invoking session is present, **and** `adminToken` is configured for server-side verification in `copackd`.
- **Shared memory segments (`PhaseMapSHM`, `BudgetSHM`, `NVMeIOGate`):** Created with restrictive permissions (`0o600` / `0o660`) and symlink checks. Do not place shared-memory files in world-writable directories with untrusted multi-tenant local users.
- **Per-agent `cache_salt`:** `HMAC-SHA256` per-agent `cache_salt` prevents accidental prefix-cache sharing across agents inside `vLLM`, but is a mitigation — not a cryptographic isolation boundary against side-channel attacks on shared GPU hardware.
- **C11 helpers (`csrc/`):** Optional standalone Linux KVM helpers compiled with `-O2 -Wall -Wextra -Werror` (not used by `copackd` or OpenClaw). Run `uffd_daemon` and `merge_diff` with minimal required privileges (`vm.unprivileged_userfaultfd=1` or scoped `CAP_SYS_PTRACE`) rather than broad root privileges where possible.
