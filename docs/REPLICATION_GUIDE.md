# Execution & Replication Guide (`copack-agents` `v0.0.1`)

This runbook reproduces every experiment, table, and figure in the technical report of `v0.0.1`, [`paper-v0.0.1/main.pdf`](../paper-v0.0.1/main.pdf), from scratch on Linux / Google Cloud Platform (GCP), plus local unit-test and figure verification on macOS or Linux.

> This guide gives the steps of the recorded `v0.0.1` runs. The scripts changed after those runs, and they did not run as a whole after the change. See "What ran on a real host" in the [README](../README.md). The two density commands of section 3.3 name recorded files of `results/` as their output. Today's harness stops at such a file, because the file has another header: name another `--out-csv` for a new run.

---

## 1. Local Verification (No Cloud Required)

Verify the core library, CLI validators, the test suite, and figure regeneration:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q copack_agents benchmarks tests
python3 paper-v0.0.1/generate_figures.py
```

Verify the `vLLM` staging-buffer cliff CLI guard:

```bash
# Must FAIL with exit code 2 (2.0 GiB < 5.62 GiB minimum for 14B-AWQ @ 24k context)
python3 -m copack_agents.cli gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ \
  --max-prompt-tokens 24576 --cpu-gb 2.0

# Must SUCCEED and emit valid TieringOffloadingSpec JSON
python3 -m copack_agents.cli gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ \
  --max-prompt-tokens 24576 --cpu-gb 6.0
```

---

## 2. Host Prerequisites (Single-Host Linux)

`copack-agents` `v0.0.1` requires Linux (`cgroup v2`, `userfaultfd`, `/dev/kvm` for Firecracker, 4 KiB host pages). Run `copack-agents doctor --nvme-mount /mnt/nvme` before benchmarking:

1. **Kernel & cgroup v2:** Linux `>= 6.1` with unified cgroup v2 mounted at `/sys/fs/cgroup` and `memory` controller delegated.
2. **XFS on NVMe (`reflink=1`, avoid `-o discard`):**
   ```bash
   mkfs.xfs -f -m reflink=1 /dev/md0
   mount -o relatime /dev/md0 /mnt/nvme
   ```
   > **Note:** Avoid `-o discard` (online TRIM triggers synchronous 4 KiB extent-free stalls on sparse `mem.delta` files; use periodic `fstrim` instead). Use `-o relatime` if you configure `NVMeKVGarbageCollector(timestamp_mode="max_mtime_atime")`; on `-o noatime` mounts, Linux freezes `st_atime` so the GC defaults to `st_mtime` (creation-age order).
3. **File descriptor & mmap limits for 512–1,024 microVMs:**
   ```bash
   sudo sysctl -w fs.mount-max=500000 fs.file-max=2097152 vm.max_map_count=524288
   ulimit -n 65536
   ```
4. **Compile C11 helpers (`-O2 -Wall -Wextra -Werror`):**
   ```bash
   make build
   ```

---

## 3. Experiment Suite A — KVM Firecracker Zero-Swap Density

Reproduces **Table 1** and **Figure 2** (`1,024` calibrated C VMs, `512` real Alpine Python 3.14 VMs, and Stage 0 25-cycle `splitmix64` integrity / `getrandom()` RNG checks inside a strict `5.0 GiB` zero-swap cgroup v2 cap).

### 3.1 Provision Nested-KVM VM on GCP
```bash
export GCP_PROJECT="<your-gcp-project-id>"
export ZONE="us-central1-a"

gcloud compute instances create copack-kvm-vm \
  --project="$GCP_PROJECT" --zone="$ZONE" \
  --machine-type=n2-standard-32 \
  --enable-nested-virtualization \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --local-ssd=interface=NVME --local-ssd=interface=NVME \
  --local-ssd=interface=NVME --local-ssd=interface=NVME
```

### 3.2 Bootstrap Firecracker, RAID-0 XFS, Rootfs & C Helpers
```bash
# Inside copack-kvm-vm:
bash scripts/gcp/setup_kvm_vm.sh
make build
sudo bash scripts/gcp/build_c_rootfs.sh
sudo bash scripts/gcp/build_py_rootfs.sh
```

### 3.3 Run KVM Benchmarks
```bash
# Stage 0: 25-cycle splitmix64 integrity + getrandom() RNG uniqueness
sudo PYTHONPATH=. python3 -m benchmarks.fc_micro_bench \
  --out results/fc_micro_v2.json

# 1,024 Calibrated C VMs (512 GiB nominal in strict 5.0 GiB zero-swap cap)
sudo PYTHONPATH=. python3 -m benchmarks.density_stress \
  --workload calib_c --max-vms 1024 --memory-max-mb 5120 \
  --out-csv results/density_c_1024.csv

# 512 Real Alpine Python 3.14 Coding VMs in strict 5.0 GiB zero-swap cap
sudo PYTHONPATH=. python3 -m benchmarks.density_stress \
  --workload py314 --max-vms 512 --memory-max-mb 5120 \
  --rootfs /mnt/nvme/coloc/assets/rootfs_py.ext4 \
  --out-csv results/density_py.csv
```

*(Optional: `benchmarks/fc_e2e_runner.py` can also run Firecracker + simulated KV traces using the fixed shared-inode swap baseline `share_golden_file=True`; note that the legacy `results/e2e_t3_100.csv` and `results/e2e_t5.csv` runs predated that fix and are excluded from paper claims.)*

> **Always delete the VM immediately after downloading `results/`:**
> `gcloud compute instances delete copack-kvm-vm --project="$GCP_PROJECT" --zone="$ZONE" --quiet`

---

## 4. Experiment Suite B — Live `vLLM 0.35.0` GPU Benchmarks (`7B`, `14B-AWQ`, & Coding-Agent Stress)

Reproduces **Tables 2–3** and **Figures 3–5** on a single NVIDIA L4 (`24 GB` VRAM, `--enforce-eager`) + Local NVMe SSD.

### 4.1 Provision Single-L4 GPU VM on GCP
```bash
export GCP_PROJECT="<your-gcp-project-id>"
export ZONE="us-east4-a"

gcloud compute instances create copack-gpu-vm \
  --project="$GCP_PROJECT" --zone="$ZONE" \
  --machine-type=g2-standard-8 \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --local-ssd=interface=NVME
```

### 4.2 Bootstrap NVIDIA Driver, `vLLM 0.35.0`, and Cloned OSS Repos
```bash
# Inside copack-gpu-vm:
bash scripts/gcp/setup_gpu_vm.sh
bash scripts/gcp/setup_real_agents_gpu.sh   # clones click, flask, httpx, requests to /mnt/nvme/repos
```

### 4.3 Run `vLLM 0.35.0` Stage 0b Cliff + `T4` (`7B` & `14B-AWQ`) — Table 2 & Figure 3
```bash
bash scripts/gcp/run_vllm_suite.sh
bash scripts/gcp/run_vllm_part2.sh
```
Outputs: `results/vllm_stage0b.csv`, `results/vllm_stage0b_14b.csv`, `results/vllm_t4_7b.csv`, `results/vllm_t4_14b.csv`, `results/stats_{7b,14b}_{auto,hiq,loq}.json`.

### 4.4 Run 4-Turn Uncapped Concurrent Stress — Figure 4
```bash
bash scripts/gcp/run_v24_true_concurrent_gpu.sh
```
Outputs: `results/real_agent_stress_v24_true_concurrent.csv`, `results/stats_v24_true_concurrent.json`.

### 4.5 Run Randomized Heterogeneous Coding Fleet — Table 3 & Figure 5
```bash
# Run detached so long GPU sweeps survive SSH disconnects:
setsid bash -c 'bash scripts/gcp/run_messy_real_world_gpu.sh > results/messy_run.log 2>&1 && echo EXIT=0 > results/messy_run.done || echo EXIT=1 > results/messy_run.done' < /dev/null > /dev/null 2>&1 &
```
A real run of this script owns its host: it stops every vLLM server on the host and empties the KV folder, so run one experiment on a host at a time.

To re-run only the scheduler treatment while preserving baseline rows in `results/messy_real_world_stress.csv`:
```bash
RUN_V24_ONLY=1 bash scripts/gcp/run_messy_real_world_gpu.sh
```
Outputs: `results/messy_real_world_stress.csv`, `results/stats_messy_v24.json`.

> **Always delete the GPU VM immediately after downloading `results/`:**
> `gcloud compute instances delete copack-gpu-vm --project="$GCP_PROJECT" --zone="$ZONE" --quiet`

---

## 5. Regenerating Paper Figures & PDF

Once raw CSV/JSON logs are in `results/`:

```bash
# Regenerate all 5 vector SVG figures from raw CSV/JSON files
make figures

# Build paper-v0.0.1/main.pdf (and vector paper-v0.0.1/figures/*.pdf for pdflatex/Overleaf)
make pdf
```

These two targets build the technical report of `v0.0.1` in `paper-v0.0.1/`. The paper in `paper/` has its own build: see [`paper/BUILD.md`](../paper/BUILD.md).

---

## 6. Common Troubleshooting Traps

| Symptom | Root Cause | Fix |
|---|---|---|
| `vLLM` NVMe reload runs *slower* than a prefill from an empty cache | A small CPU staging buffer (`cpu_bytes_to_use`) can make a reload slower than a prefill. The runs give no threshold and no rule for the size of the buffer | Run `copack-agents gen-vllm-config`. It refuses a CPU buffer below a margin over the KV size of one prompt. This check is a guard from `v0.0.1` and its margin is a heuristic, not a result of the paper |
| `vLLM` logs `PermissionError` reading `/dev/shm/coloc_agent_phases.json` | Coordinator ran under `sudo` with `0o600` while `vLLM` runs unprivileged | Set `phase_map_mode=0o644` (default in benchmark scripts) and remove stale `/dev/shm/coloc_*` before launching `vLLM` |
| High `evicted_unknown` count in `stats_*.json` | Slow JSON polling or mismatched `COPACK_PHASE_SHM_PATH` | Enable `PhaseMapSHM` (`COPACK_PHASE_SHM_PATH=/dev/shm/coloc_phase_table.shm`) |
| Later requests keep going ahead of an earlier long request under `--scheduling-policy priority` | `vLLM` takes one priority integer for each request and never re-ages a queued request, so a static priority puts no limit on this overtaking | Use `PrioritySchedulerHelper` (one deadline key per request, enabled by default in `v0.0.1`). Its bound on overtaking is proved. No run measured its effect, and no run timed a request that such a queue delayed |
| Stale `/dev/shm/vllm_offload_*.mmap*` files consume RAM after `SIGKILL` | Abnormal `vLLM` exit leaves shared memory segments behind | Run `copack-agents cleanup-shm` |
