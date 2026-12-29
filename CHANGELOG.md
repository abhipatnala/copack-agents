# Changelog

All notable changes to `copack-agents` are documented here.

## [0.0.2] - 2026-12-29

Elastic unified-memory co-packing release (`v0.0.2`), validated across the full Paper 2 (`E1–E5`) evaluation matrix on live NVIDIA DGX Spark (`GB10`, 121 GiB unified memory, `TP = 1`).

This release also contains all of the work merged to `main` after `v0.0.1` (provenance columns, leak rule, AWS pilot harness and results, the IEEE paper in `paper/`, the v0.0.1 report moved to `paper-v0.0.1/`, `analysis/`). The package version is now `0.0.2`, so the `harness_version` of a new row is `0.0.2`; the `commit` column still tells the code apart.

### Added
- **Elastic `mmap`/`munmap` Tier-2 KV slab pool** (`copack_agents/elastic_slab_pool.py`, `copack_agents/elastic_kv_tier.py`): out-of-tree `vLLM 0.35.0` `SecondaryTierManager` with slot-aligned OS slabs (`256–512 MiB`), per-slot pinning, duplicate-put dedup, hot-chunk evacuation, proactive `PHASE_CLOSED` reaping (both `BudgetSHM` and standalone modes), lock-free dual-pinned sparse-slab compaction, and write-on-evict `ExclusiveDiskSpillStore`.
- **Two-phase shrink-before-grow conservation & `BudgetSHM` v2** (`copack_agents/budget_shm.py`, `copack_agents/rebalancer.py`): dual 128 B cache-line seqlocks with 64-bit slab fields, `TP = 1` PID ownership enforcement, proportional multi-slab burst control (`max_step_slabs`), decoupled Tier-2 DRAM vs. GPU HBM pressure, and `effective_working_bytes` stripping clean `inactive_file` from cgroup v2 (`copack_agents/cgroup.py`).
- **Tier-specialized eviction (`COPACK_TIER1_POLICY_MODE=low_queue`)** (`copack_agents/vllm_phase_policy.py`): resolves the Two-Tier Policy Inversion thrash loop on small Tier-1 DMA gateways while keeping `auto_belady` + overdue `ACTING -> IDLE` decay on Tier-2.
- **Engine-agnostic `copackd` OpenAI proxy & smooth WFQ `QueuePacingGate`** (`copack_agents/copackd.py`, `copack_agents/priority_proxy.py`, `copack_agents/adapters.py`): reserved `HIGH` QoS lanes, smooth wait-credit aging (`batch_max_wait_s`), `BaseException`-safe slot leases, base64-stripped multimodal VLM token estimation, rolling-prefix `warm` detection, automatic `idle_close_ttl_s` reaping, `VLLMAdapter`/`SGLangAdapter`/`LlamaCppAdapter`, and `PortablePosixDriver` with zero-subprocess macOS `libSystem.proc_listchildpids` child-tree RSS tracking.
- **Production hardening test suite (`65/65` tests)** (`tests/test_elastic_ram.py`, `tests/test_milestone3.py`, `tests/test_production_hardening.py`).
- **Spill cache bypass & `copackd` shrink-abort hardening:** Default `POSIX_FADV_DONTNEED` (`fadvise_dontneed=True`) on `ExclusiveDiskSpillStore` writes/reads (portable no-op on macOS), explicit `False` abort handling on `ElasticMemoryOrchestrator.post_resize_hook` when `cgroup=None`, expanded Tier-1 `low_queue` env-var auto-detection, and separated User/Engine TTFT + `gate_wait` logging in `spark_phase_shift_bench.py`.
- **Paper 2 technical report, zero-dependency vector figure pipeline, and full DGX Spark `E1–E5` dataset** (`paper2/`, `results/paper2_dgx_spark/`, `benchmarks/spark_phase_shift_bench.py`, `benchmarks/spark_vlm_noncoding_bench.py`, `scripts/spark_vllm_ctl.py`).
- **Admission reserve and crash-safe freeze** in the microVM coordinator (`copack_agents/fc_coordinator.py`).
- **Common columns of a results row** (`copack_agents/provenance.py`) and **the leak rule** for every results file (`copack_agents/leak_check.py`).
- **Memory harness** (`benchmarks/density_stress.py`): baseline and freeze modes by name, modes from files (`benchmarks/mode_*.py`), guest shapes, fault plans, and `--check-only`.
- **More memory runs**: freeze cycles (`benchmarks/freeze_cycles.py`), the two wake drivers (`benchmarks/wake_burst.py`, `benchmarks/wake_cost.py`), probes (`benchmarks/husk_probe.py`, `benchmarks/swap_readback_probe.py`) and tuned swap settings (`benchmarks/host_tuning.py`).
- **KV eviction levels and scheduler keys** of the plugin and the fleet script, and a block access log (`copack_agents/access_log.py`).
- **A replay and an offline reference for cache misses** (`benchmarks/kv_replay.py`, `benchmarks/kv_reference.py`), and a KV-cache simulator (`benchmarks/kv_sim_matrix.py`).
- **Trace replay**: fleet files from public agent traces, with short twins (`benchmarks/trace_replay/`, `scripts/fetch_copilot_traces.sh`).
- **Fleet harness with microVM sandboxes** (`benchmarks/fc_sandbox_runtime.py`), a stand-in for the LLM server (`benchmarks/fleet_llm_standin.py`), its verdict and budgets (`benchmarks/fleet_run_verdict.py`, `benchmarks/fleet_budgets.py`), and host guards (`benchmarks/fc_host_guard.py`).
- **One-host runs**: `scripts/run_fc_colo_pathfinder.sh`, `scripts/run_one_host.py` with the overlays of `scripts/one_host/`, and the guest image script `scripts/build_agent_rootfs.sh`.
- **Dry runs and checks** of the run scripts, and drive checks, steps and a dry run of the setup scripts.
- **Analysis build** (`analysis/`, `make analysis`) with the planned experiment ids (`plan/experiment-ids.csv`).
- **Result files of the AWS pilots** (`results/aws-pilots/`) and the commands that build their numbers and the numbers of the earlier runs (`analysis/pilots.py`, `analysis/earlier.py`, `analysis/pilot_export.py`).
- **Rows of the simulator's study of the eviction order** (`results/kv-sim-study46/`) and the command that builds its numbers (`analysis/simstudy.py`).
- **The paper in the IEEE conference class** (`paper/`), with its build script and its arXiv form as a tracked PDF (`paper/main.pdf`).
- **A standalone TeX source of that PDF** (`paper/arxiv/main.tex` and `paper/arxiv/main.bbl`), the script that writes it (`paper/make_arxiv.py`) and a test that the tracked source is what the script writes (`tests/test_paper_arxiv.py`). The script takes out the text that the arXiv form does not print (draft notes, the branches of the switch macros that are not taken, dead branches) and gives the draft macros names that tell of no working state, so the source holds the text that the paper prints, the values of its numbers files and two error messages for a missing value (`paper/BUILD.md`, "The arXiv source").
- **The record of the runs of `v0.0.1` as an appendix of the paper's arXiv form** (`paper/sections/appendix-earlier.tex`, `earlier-q1.tex` to `earlier-q4.tex`, `appendix-earlier-end.tex`, four pictures `paper/figures/earlier-*.tikz`): the results of the earlier report that a results file still holds, but for those that its last part names, computed again by `analysis/earlier.py` with `analysis/earlier_q1.py` to `earlier_q4.py`. It is not a second evaluation, and no claim of the paper rests on it.
- **Kits table** (`docs/kits.md`), and README parts on checks, host setup, runs, the provenance columns and what ran on a real host.

### Changed
- The test suite grew beyond the scheduler tests of `tests/test_scheduler.py`. `make check` runs it.
- The option names of `docs/REPLICATION_GUIDE.md` follow the harnesses (`--out`, `--max-vms`, `--memory-max-mb`).
- The README tells the story of the paper: its first paragraphs say what the paper studies, its results are the pilots on AWS and the simulator's study, and "Problem Summary" follows the paper. Of the runs of `v0.0.1` it keeps one table, and it says what the paper's appendix prints of the others. It names the technical report of `v0.0.1` (`paper-v0.0.1/`) as the earlier version that the paper (`paper/`) supersedes, and it names the command and the macro of each number.
- **The paper is in `paper/`.** The folder was `paper-ieee/`. `paper/main.tex` and `paper/main.pdf` are now the paper. The paper's build writes into `paper/out/`, which git ignores, and never writes the tracked PDF (`paper/BUILD.md`).
- **The technical report of `v0.0.1` is in `paper-v0.0.1/`**, with its figures and its two scripts. The folder was `paper/`. Its `main.tex` lost the line with the e-mail address, and no other file in it changed. The paper supersedes the report, which stays for the record of the earlier runs. `make figures` and `make pdf` build the report at its new path.

## [0.0.1] - 2026-12-18

Initial open-source release of `copack-agents` (`v0.0.1`).

### Included
- **Zero-swap Firecracker microVM coordinator** (`copack_agents/fc_coordinator.py`) with four C11 helpers (`csrc/uffd_daemon.c`, `csrc/merge_diff.c`, `csrc/pagemap_trim.c`, `csrc/memtouch_vsock.c`) using `O_DIRECT` demand paging, optional 32 KiB clustering and hot-set prefetching, sparse `SEEK_DATA`/`SEEK_HOLE` delta merges with validated `.h128` golden-hash caching, and fresh guest entropy (`PUT /entropy`).
- **Hard RAM admission & split-phase memory budget** (`copack_agents/active_set.py`) driven by per-agent observed `VmRSS`, transient tool burst leases, and Linux cgroup v2 PSI (`memory.pressure`).
- **Lock-free shared-memory phase plane** (`copack_agents/phase_shm.py`) with 64-byte seqlock slots, `CLOSED`-slot recycling, deterministic hashing for `> 32`-byte agent IDs, and authoritative `PHASE_CLOSED` emitted strictly on sandbox teardown (`destroy_agent()`).
- **Phase-aware `vLLM 0.35.0` KV-cache eviction plugin** (`copack_agents/vllm_phase_policy.py`) implementing quantized `auto_belady` reuse-time estimation with closed-owner pruning on shared blocks.
- **Deadline-key priority scheduling (label `vft`) & per-agent `cache_salt`** (`copack_agents/priority_proxy.py`), bounding Turn-0 arrival cut-in inside `vLLM`'s static priority queue and deriving 128-bit per-agent `HMAC-SHA256` salts.
- **Cross-pool NVMe coordination & disk GC** (`copack_agents/io_gate.py`, `copack_agents/nvme_kv_gc.py`) plus CLI diagnostics and staging-buffer cliff checks (`copack_agents/cli.py`).
- **Benchmark suite, raw GCP datasets, 27 unit & regression tests, replication guide, and technical report** (`benchmarks/`, `results/`, `tests/`, `docs/REPLICATION_GUIDE.md`, `paper/`).
