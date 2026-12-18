# Changelog

All notable changes to Coloco (`coloc-agent-sandbox`) are documented here.

## [0.0.1] - 2026-12-18

Initial open-source release of Coloco (`v0.0.1`).

### Included
- **Zero-swap Firecracker microVM coordinator** (`coloc_sandbox/fc_coordinator.py`) with four C11 helpers (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`) using `O_DIRECT` demand paging, 32 KiB fault clustering, hot-set prefetching, sparse `SEEK_DATA`/`SEEK_HOLE` delta merges, and fresh guest entropy (`PUT /entropy`).
- **Hard RAM admission & split-phase memory budget** (`coloc_sandbox/active_set.py`) driven by per-agent observed `VmRSS`, transient tool burst leases, and Linux cgroup v2 PSI (`memory.pressure`).
- **Lock-free shared-memory phase plane** (`coloc_sandbox/phase_shm.py`) with 64-byte seqlock slots and authoritative `PHASE_CLOSED` emitted strictly on sandbox teardown (`destroy_agent()`).
- **Phase-aware `vLLM 0.35.0` KV-cache eviction plugin** (`coloc_sandbox/vllm_phase_policy.py`) implementing self-adapting `auto_belady` reuse-time estimation.
- **Virtual Finish Time (VFT) priority scheduling & `cache_salt` isolation** (`coloc_sandbox/priority_proxy.py`), preventing Turn-0 starvation of long-context agents inside `vLLM`'s static priority queue and deriving 128-bit per-agent `HMAC-SHA256` salts.
- **Cross-pool NVMe coordination & disk GC** (`coloc_sandbox/io_gate.py`, `coloc_sandbox/nvme_kv_gc.py`) plus CLI diagnostics and staging-buffer cliff checks (`coloc_sandbox/cli.py`).
- **Benchmark suite, raw GCP datasets, replication guide, and systems paper** (`benchmarks/`, `results/`, `docs/REPLICATION_GUIDE.md`, `paper/`).
