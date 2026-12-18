# Changelog

All notable changes to Coloco (`coloc-agent-sandbox`) are documented here.

## [0.0.1] - 2026-12-18

Initial open-source release of Coloco (`v0.0.1`).

### Included
- **Zero-swap Firecracker microVM coordinator** (`coloc_sandbox/fc_coordinator.py`) with four C11 helpers (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`) using `O_DIRECT` demand paging, optional 32 KiB clustering and hot-set prefetching, sparse `SEEK_DATA`/`SEEK_HOLE` delta merges with validated `.h128` golden-hash caching, and fresh guest entropy (`PUT /entropy`).
- **Hard RAM admission & split-phase memory budget** (`coloc_sandbox/active_set.py`) driven by per-agent observed `VmRSS`, transient tool burst leases, and Linux cgroup v2 PSI (`memory.pressure`).
- **Lock-free shared-memory phase plane** (`coloc_sandbox/phase_shm.py`) with 64-byte seqlock slots, `CLOSED`-slot recycling, deterministic hashing for `> 32`-byte agent IDs, and authoritative `PHASE_CLOSED` emitted strictly on sandbox teardown (`destroy_agent()`).
- **Phase-aware `vLLM 0.35.0` KV-cache eviction plugin** (`coloc_sandbox/vllm_phase_policy.py`) implementing quantized `auto_belady` reuse-time estimation with closed-owner pruning on shared blocks.
- **Virtual Finish Time (VFT) priority scheduling & `cache_salt` isolation** (`coloc_sandbox/priority_proxy.py`), bounding Turn-0 arrival cut-in inside `vLLM`'s static priority queue and deriving 128-bit per-agent `HMAC-SHA256` salts.
- **Cross-pool NVMe coordination & disk GC** (`coloc_sandbox/io_gate.py`, `coloc_sandbox/nvme_kv_gc.py`) plus CLI diagnostics and staging-buffer cliff checks (`coloc_sandbox/cli.py`).
- **Benchmark suite, raw GCP datasets, 27 unit & regression tests, replication guide, and technical report** (`benchmarks/`, `results/`, `tests/`, `docs/REPLICATION_GUIDE.md`, `paper/`).
