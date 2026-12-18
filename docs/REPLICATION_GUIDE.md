# Execution & Replication Guide (Coloco `v0.0.1`)

This runbook reproduces every experiment, table, and figure in [`paper/main.pdf`](../paper/main.pdf) from scratch on Linux / Google Cloud Platform (GCP), plus local unit-test and figure verification on macOS or Linux.

---

## 1. Local Verification (No Cloud Required)

Verify the core library, CLI validators, all 21 unit tests, and figure regeneration in < 5 seconds:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q coloc_sandbox benchmarks tests
python3 paper/generate_figures.py
```

Verify the `vLLM` staging-buffer cliff CLI guard:

```bash
# Must FAIL with exit code 2 (2.0 GiB < 5.62 GiB minimum for 14B @ 24k context)
python3 -m coloc_sandbox.cli gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-14B-Instruct \
  --max-prompt-tokens 24576 --cpu-gb 2.0

# Must SUCCEED and emit valid TieringOffloadingSpec JSON
python3 -m coloc_sandbox.cli gen-vllm-config \
  --model Qwen/Qwen2.5-Coder-14B-Instruct \
  --max-prompt-tokens 24576 --cpu-gb 6.0
```

---

## 2. Host Prerequisites (Single-Box Linux / Unified-Memory Workstation)

Run `coloc-sandbox doctor --nvme-mount /mnt/nvme` before benchmarking. Required host configuration:

1. **Kernel & cgroup v2:** Linux `>= 6.1` with unified cgroup v2 mounted at `/sys/fs/cgroup` and `memory` controller delegated.
2. **XFS on NVMe (`reflink=1`, NO `-o discard`):**
   ```bash
   mkfs.xfs -f -m reflink=1 /dev/md0
   mount -o noatime /dev/md0 /mnt/nvme
   ```
   > **Warning:** Mounting XFS with `-o discard` triggers synchronous 4 KiB extent-free stalls on sparse `mem.delta` files. Use `-o noatime` and periodic `fstrim`.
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

## 3. Experiment Suite A — KVM Firecracker Zero-Swap Density & Co-Location

Reproduces **Tables 1–2** and **Figure 2** (`512` real Python 3.14 VMs, `1,024` calibrated C VMs, Stage 0 integrity/RNG, and `T3-100`/`T5` co-located traces inside strict `5.0 GiB` / `10.0 GiB` zero-swap caps).

### 3.1 Provision Nested-KVM VM on GCP
```bash
export GCP_PROJECT="<your-gcp-project-id>"
export ZONE="us-central1-a"

gcloud compute instances create coloc-v2-kvm-vm \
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
# Inside coloc-v2-kvm-vm:
bash scripts/setup_kvm_vm.sh
make build
sudo bash scripts/build_c_rootfs.sh
sudo bash scripts/build_py_rootfs.sh
```

### 3.3 Run KVM Benchmarks
```bash
# Stage 0: 25-cycle splitmix64 integrity + getrandom() RNG uniqueness
sudo PYTHONPATH=. python3 -m benchmarks.fc_micro_bench \
  --out-json results/fc_micro_v2.json

# 1,024 Calibrated C VMs (512 GiB nominal in strict 5.0 GiB zero-swap cap)
sudo PYTHONPATH=. python3 -m benchmarks.density_stress \
  --workload calib_c --max-n 1024 --ram-cap-gb 5.0 \
  --out-csv results/density_c_1024.csv

# 512 Real Alpine Python 3.14 Coding VMs in strict 5.0 GiB zero-swap cap
sudo PYTHONPATH=. python3 -m benchmarks.density_stress \
  --workload py314 --max-n 512 --ram-cap-gb 5.0 \
  --rootfs /mnt/nvme/coloc/assets/rootfs_py.ext4 \
  --out-csv results/density_py.csv

# Co-located 10 GiB budget traces (T3-100 & T5)
sudo PYTHONPATH=. python3 -m benchmarks.fc_e2e_runner \
  --trace T3_sparse_desktop_n100 --out-csv results/e2e_t3_100.csv
sudo PYTHONPATH=. python3 -m benchmarks.fc_e2e_runner \
  --trace T5_hetero_burst_n24 --out-csv results/e2e_t5.csv
```

> **Always delete the VM immediately after downloading `results/`:**
> `gcloud compute instances delete coloc-v2-kvm-vm --project="$GCP_PROJECT" --zone="$ZONE" --quiet`

---

## 4. Experiment Suite B — Live `vLLM 0.35.0` GPU Benchmarks (`7B`, `14B-AWQ`, & Coding-Agent Stress)

Reproduces **Tables 3–6** and **Figures 3–5** on a single NVIDIA L4 (`24 GB` VRAM) + Local NVMe SSD.

### 4.1 Provision Single-L4 GPU VM on GCP
```bash
export GCP_PROJECT="<your-gcp-project-id>"
export ZONE="us-east4-a"

gcloud compute instances create coloc-v2-gpu-vm \
  --project="$GCP_PROJECT" --zone="$ZONE" \
  --machine-type=g2-standard-8 \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --local-ssd=interface=NVME
```

### 4.2 Bootstrap NVIDIA Driver, `vLLM 0.35.0`, and Cloned OSS Repos
```bash
# Inside coloc-v2-gpu-vm:
bash scripts/setup_gpu_vm.sh
bash scripts/setup_real_agents_gpu.sh   # clones click, flask, httpx, requests to /mnt/nvme/repos
```

### 4.3 Run `vLLM 0.35.0` Stage 0b Cliff + `T4` (`7B` & `14B-AWQ`)
```bash
bash scripts/run_vllm_suite.sh
bash scripts/run_vllm_part2.sh
```
Outputs: `results/vllm_stage0b.csv`, `results/vllm_stage0b_14b.csv`, `results/vllm_t4_7b.csv`, `results/vllm_t4_14b.csv`, `results/stats_{7b,14b}_{auto,hiq,loq}.json`.

### 4.4 Run 4-Turn True Uncapped Concurrent Stress (`v2.4` vs `v2.2`)
```bash
bash scripts/run_v24_true_concurrent_gpu.sh
```
Outputs: `results/real_agent_stress_v24_true_concurrent.csv`, `results/stats_v24_true_concurrent.json`.

### 4.5 Run Randomized Messy Real-World Pure-Scheduler Stress (`unscheduled` vs `delta_lru_fcfs` vs `coloc_v24` VFT)
```bash
# Run detached so long GPU sweeps survive SSH disconnects:
setsid bash -c 'bash scripts/run_messy_real_world_gpu.sh > results/messy_run.log 2>&1 && echo EXIT=0 > results/messy_run.done || echo EXIT=1 > results/messy_run.done' < /dev/null > /dev/null 2>&1 &
```
To re-run only `coloc_v24` while preserving baseline rows in `results/messy_real_world_stress.csv`:
```bash
RUN_V24_ONLY=1 bash scripts/run_messy_real_world_gpu.sh
```
Outputs: `results/messy_real_world_stress.csv`, `results/stats_messy_v24.json`.

> **Always delete the GPU VM immediately after downloading `results/`:**
> `gcloud compute instances delete coloc-v2-gpu-vm --project="$GCP_PROJECT" --zone="$ZONE" --quiet`

---

## 5. Regenerating Paper Figures & PDF

Once raw CSV/JSON logs are in `results/`:

```bash
# Regenerate all 5 vector SVG figures from raw CSV/JSON files
make figures

# Build paper/main.pdf
make pdf
```

---

## 6. Common Troubleshooting Traps

| Symptom | Root Cause | Fix |
|---|---|---|
| `vLLM` NVMe reload runs *slower* than cold prefill (`0.79×–0.87×`) | `cpu_bytes_to_use` is smaller than `1.25×` single-prompt KV size | Run `coloc-sandbox gen-vllm-config` to enforce the staging-buffer lower bound |
| `vLLM` logs `PermissionError` reading `/dev/shm/coloc_agent_phases.json` | Coordinator ran under `sudo` with `0o600` while `vLLM` runs unprivileged | Set `phase_map_mode=0o644` (default in benchmark scripts) and remove stale `/dev/shm/coloc_*` before launching `vLLM` |
| High `evicted_unknown` count in `stats_*.json` | Slow JSON polling or mismatched `COLOC_PHASE_SHM_PATH` | Enable `PhaseMapSHM` (`COLOC_PHASE_SHM_PATH=/dev/shm/coloc_phase_table.shm`) |
| Heavy Turn-0 requests time out under `--scheduling-policy priority` | Static integer priorities never age inside `vLLM`'s waiting queue | Use `PrioritySchedulerHelper` (Virtual Finish Time deadlines, enabled by default in `v0.0.1`) |
| Stale `/dev/shm/vllm_offload_*.mmap*` files consume RAM after `SIGKILL` | Abnormal `vLLM` exit leaves shared memory segments behind | Run `coloc-sandbox cleanup-shm` |
