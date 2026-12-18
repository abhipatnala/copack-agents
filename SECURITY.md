# Security Policy

## Threat Model & Built-in Isolation Controls

`coloc-agent-sandbox` is designed for multi-agent execution on a shared single-box host:

- **Cross-agent KV-cache timing side-channel defense:** `CacheSaltRegistry` derives 128-bit per-agent `HMAC-SHA256(master_secret, verified_agent_id)` tokens and overwrites any caller-supplied `cache_salt` before forwarding requests to `vLLM`. Default scope is strictly per-agent (`scope="agent"`).
- **MicroVM isolation & entropy hygiene:** Firecracker microVMs run with KVM hardware virtualization and receive fresh guest RNG seeding (`PUT /entropy`) on snapshot restore so forked agents never share identical CSPRNG streams.
- **Filesystem & symlink hardening:** Config loaders reject symlinks (`O_NOFOLLOW` / `is_symlink()`), runtime directories are created with `0o700` permissions, and shared-memory metadata files expose only phase/timing telemetry (no prompt text, tokens, or secrets).

## Reporting a Vulnerability

If you discover a security issue (e.g., KV cache isolation bypass, cgroup escape, or shared-memory corruption), please report it privately via GitHub Security Advisories rather than opening a public issue.
