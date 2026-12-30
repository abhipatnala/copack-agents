# Security Policy

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Instead, please report them privately using **GitHub Private Vulnerability Reporting**:

1. Go to the **Security** tab of `abhipatnala/copack-agents`.
2. Click **Advisories** → **Report a vulnerability**.

If GitHub Private Vulnerability Reporting is unavailable, open a minimal issue asking for a private contact channel without including exploit details.

### What to Include
- Component affected (e.g., `csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `copack_agents/runtime/copackd.py`, `PhaseMapSHM` / `BudgetSHM`, `copack_agents/runtime/fc_coordinator.py`)
- Reproduction steps or proof-of-concept
- Affected OS, kernel version, Python version, and commit SHA

We aim to acknowledge reports within **72 hours** and provide a remediation plan or status update within **7 days**.

## Security Scope & Deployment Hardening Notes

`copack-agents` is a systems research prototype targeting single-node hosts (`cgroup v2`, `userfaultfd`, shared memory, and local OpenAI-compatible LLM proxies). When deploying or testing:

- **`copackd` OpenAI reverse proxy (`copack_agents/runtime/copackd.py`):** Always bind to `127.0.0.1` unless fronted by TLS/reverse-proxy authentication, and set an admin bearer token (`--admin-token` / `COPACKD_ADMIN_TOKEN`) when exposing `/copack/v1/*` control endpoints.
- **Shared memory segments (`PhaseMapSHM`, `BudgetSHM`, `NVMeIOGate`):** Created with restrictive permissions (`0o600` / `0o660`) and symlink checks. Do not place shared-memory files in world-writable directories with untrusted multi-tenant local users.
- **Per-agent `cache_salt`:** `HMAC-SHA256` per-agent `cache_salt` prevents accidental prefix-cache sharing across agents inside `vLLM`, but is a mitigation — not a cryptographic isolation boundary against side-channel attacks on shared GPU hardware.
- **C11 helpers (`csrc/`):** Compiled with `-O2 -Wall -Wextra -Werror`. Run `uffd_daemon` and `merge_diff` with minimal required privileges (`vm.unprivileged_userfaultfd=1` or scoped `CAP_SYS_PTRACE`) rather than broad root privileges where possible.
