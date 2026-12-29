# Changelog

All notable changes to `copack-agents` are documented here.

## [0.0.2] - 2026-12-29

Elastic unified-memory co-packing release (`v0.0.2`), validated across the full Paper 2 (`E1–E5`) evaluation matrix on live NVIDIA DGX Spark (`GB10`, 121 GiB unified memory, `TP = 1`).

### Added
- **Elastic `mmap`/`munmap` Tier-2 KV slab pool** (`copack_agents/elastic_slab_pool.py`, `copack_agents/elastic_kv_tier.py`): out-of-tree `vLLM 0.35.0` `SecondaryTierManager` with slot-aligned OS slabs (`256–512 MiB`), per-slot pinning, duplicate-put dedup, hot-chunk evacuation, proactive `PHASE_CLOSED` reaping (both `BudgetSHM` and standalone modes), lock-free dual-pinned sparse-slab compaction, and write-on-evict `ExclusiveDiskSpillStore`.
- **Two-phase shrink-before-grow conservation & `BudgetSHM` v2** (`copack_agents/budget_shm.py`, `copack_agents/rebalancer.py`): dual 128 B cache-line seqlocks with 64-bit slab fields, `TP = 1` PID ownership enforcement, proportional multi-slab burst control (`max_step_slabs`), decoupled Tier-2 DRAM vs. GPU HBM pressure, and `effective_working_bytes` stripping clean `inactive_file` from cgroup v2 (`copack_agents/cgroup.py`).
- **Tier-specialized eviction (`COPACK_TIER1_POLICY_MODE=low_queue`)** (`copack_agents/vllm_phase_policy.py`): resolves the Two-Tier Policy Inversion thrash loop on small Tier-1 DMA gateways while keeping `auto_belady` + overdue `ACTING -> IDLE` decay on Tier-2.
- **Engine-agnostic `copackd` OpenAI proxy & smooth WFQ `QueuePacingGate`** (`copack_agents/copackd.py`, `copack_agents/priority_proxy.py`, `copack_agents/adapters.py`): reserved `HIGH` QoS lanes, smooth wait-credit aging (`batch_max_wait_s`), `BaseException`-safe slot leases, base64-stripped multimodal VLM token estimation, rolling-prefix `warm` detection, automatic `idle_close_ttl_s` reaping, `VLLMAdapter`/`SGLangAdapter`/`LlamaCppAdapter`, and `PortablePosixDriver` with zero-subprocess macOS `libSystem.proc_listchildpids` child-tree RSS tracking.
- **Production hardening test suite (`65/65` tests)** (`tests/test_elastic_ram.py`, `tests/test_milestone3.py`, `tests/test_production_hardening.py`).
- **Spill cache bypass & `copackd` shrink-abort hardening:** Default `POSIX_FADV_DONTNEED` (`fadvise_dontneed=True`) on `ExclusiveDiskSpillStore` writes/reads (portable no-op on macOS), explicit `False` abort handling on `ElasticMemoryOrchestrator.post_resize_hook` when `cgroup=None`, expanded Tier-1 `low_queue` env-var auto-detection, and separated User/Engine TTFT + `gate_wait` logging in `spark_phase_shift_bench.py`.
- **Paper 2 technical report, zero-dependency vector figure pipeline, and full DGX Spark `E1–E5` dataset** (`paper2/`, `results/paper2_dgx_spark/`, `benchmarks/spark_phase_shift_bench.py`, `benchmarks/spark_vlm_noncoding_bench.py`, `scripts/spark_vllm_ctl.py`).

## [0.0.1] - 2026-12-18

Initial open-source release of `copack-agents` (`v0.0.1`).

### Included
- **Zero-swap Firecracker microVM coordinator** (`copack_agents/fc_coordinator.py`) with four C11 helpers (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`) using `O_DIRECT` demand paging, optional 32 KiB clustering and hot-set prefetching, sparse `SEEK_DATA`/`SEEK_HOLE` delta merges with validated `.h128` golden-hash caching, and fresh guest entropy (`PUT /entropy`).
- **Hard RAM admission & split-phase memory budget** (`copack_agents/active_set.py`) driven by per-agent observed `VmRSS`, transient tool burst leases, and Linux cgroup v2 PSI (`memory.pressure`).
- **Lock-free shared-memory phase plane** (`copack_agents/phase_shm.py`) with 64-byte seqlock slots, `CLOSED`-slot recycling, deterministic hashing for `> 32`-byte agent IDs, and authoritative `PHASE_CLOSED` emitted strictly on sandbox teardown (`destroy_agent()`).
- **Phase-aware `vLLM 0.35.0` KV-cache eviction plugin** (`copack_agents/vllm_phase_policy.py`) implementing quantized `auto_belady` reuse-time estimation with closed-owner pruning on shared blocks.
- **Virtual Finish Time (VFT) priority scheduling & `cache_salt` isolation** (`copack_agents/priority_proxy.py`), bounding Turn-0 arrival cut-in inside `vLLM`'s static priority queue and deriving 128-bit per-agent `HMAC-SHA256` salts.
- **Cross-pool NVMe coordination & disk GC** (`copack_agents/io_gate.py`, `copack_agents/nvme_kv_gc.py`) plus CLI diagnostics and staging-buffer cliff checks (`copack_agents/cli.py`).
- **Benchmark suite, raw GCP datasets, 27 unit & regression tests, replication guide, and technical report** (`benchmarks/`, `results/`, `tests/`, `docs/REPLICATION_GUIDE.md`, `paper/`).
