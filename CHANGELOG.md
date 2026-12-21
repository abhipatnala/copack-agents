# Changelog

All notable changes to `copack-agents` are documented here.

## [Unreleased]

Code after `v0.0.1`. The package version is still `0.0.1`, so the `harness_version` of a new row is `0.0.1` too. The `commit` column of a row tells the code apart. The [README](README.md) says which parts ran on a real host.

### Added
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
- **A standalone TeX source of that PDF** (`paper/arxiv/main.tex` and `paper/arxiv/main.bbl`), the script that writes it (`paper/make_arxiv.py`) and a test that the tracked source is what the script writes (`tests/test_paper_arxiv.py`). It is the base of an upload to arXiv and is not ready for one yet (`paper/BUILD.md`, "The arXiv source").
- **Kits table** (`docs/kits.md`), and README parts on checks, host setup, runs, the provenance columns and what ran on a real host.

### Changed
- The test suite grew beyond the scheduler tests of `tests/test_scheduler.py`. `make check` runs it.
- The option names of `docs/REPLICATION_GUIDE.md` follow the harnesses (`--out`, `--max-vms`, `--memory-max-mb`).
- The README tells the story of the paper: its first paragraphs say what the paper studies, its results are the pilots on AWS and the simulator's study, and "Problem Summary" follows the paper. Of the runs of `v0.0.1` it keeps the one table that the paper prints. It names the technical report of `v0.0.1` (`paper-v0.0.1/`) as the earlier version that the paper (`paper/`) supersedes, and it names the command and the macro of each number.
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
