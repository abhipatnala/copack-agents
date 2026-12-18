#!/usr/bin/env bash
# Prepare real OSS repositories (click, flask, requests, httpx) + pytest on L4 GPU VM
# and run progressive single-box co-located stress test (Unscheduled vs Co-Located v2.2)!
set -euo pipefail

source /mnt/nvme/venv/bin/activate
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

REPOS_DIR=/mnt/nvme/repos
KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
mkdir -p "$REPOS_DIR" "$KV_DIR" results

echo "=== 1. Installing pytest & cloning real OSS Python repos ==="
pip install -q pytest werkzeug jinja2 itsdangerous blinker idna certifi charset-normalizer urllib3 anyio httpcore h11 sniffio

clone_repo() {
  local name="$1"
  local url="$2"
  if [[ ! -d "$REPOS_DIR/$name" ]]; then
    git clone --depth 1 --quiet "$url" "$REPOS_DIR/$name"
  fi
}

clone_repo click    https://github.com/pallets/click.git
clone_repo flask    https://github.com/pallets/flask.git
clone_repo requests https://github.com/psf/requests.git
clone_repo httpx    https://github.com/encode/httpx.git

echo "Cloned real OSS repos:"
du -sh "$REPOS_DIR"/*

cleanup_vllm() {
  pkill -9 -f 'vllm serve' 2>/dev/null || true
  pkill -9 -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
  rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
}

start_vllm() {
  local MODEL="$1"
  local CPU_BYTES="$2"
  local EVICT_POL="$3"
  local POLICY_MODE="$4"
  local SCHED_POL="$5"
  local STATS_OUT="$6"

  cleanup_vllm
  sudo rm -f "$PHASE_MAP" "$STATS_OUT"

  local MOD_FIELD=""
  if [[ "$EVICT_POL" == "VLLMPhaseAwareCachePolicy" ]]; then
    MOD_FIELD='"cache_policy_module_path":"coloc_sandbox.vllm_phase_policy",'
  fi

  local KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_BYTES},\"block_size\":256,\"eviction_policy\":\"${EVICT_POL}\",${MOD_FIELD}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

  echo "=== Starting LIVE vLLM ($EVICT_POL / $POLICY_MODE / $SCHED_POL) ==="
  COLOC_PHASE_MAP_PATH="$PHASE_MAP" \
  COLOC_POLICY_MODE="$POLICY_MODE" \
  COLOC_POLICY_STATS_OUT="$STATS_OUT" \
  vllm serve "$MODEL" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 28672 \
    --gpu-memory-utilization 0.86 \
    --scheduling-policy "$SCHED_POL" \
    --enable-prefix-caching \
    --kv-transfer-config "$KV_CFG" \
    --enforce-eager > results/vllm_stress_server.log 2>&1 &

  local deadline=$((SECONDS + 240))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      return 0
    fi
    sleep 2
  done
  tail -n 30 results/vllm_stress_server.log
  return 1
}

trap cleanup_vllm EXIT

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM pool!
SB_CAP_MB=3072

if [[ "${SKIP_UNSCHED:-0}" != "1" ]]; then
  sudo rm -f results/real_agent_stress.csv
  # --- Ramp 1: UNSCHEDULED (LRU + FCFS, zero-swap 3.0 GiB sandbox cap) ---
  # Dynamically ramps N = 4 -> 8 -> 16 -> 24 -> 32 -> 48 -> ... until OOM collapse!
  start_vllm "$MODEL" "$CPU_KV_BYTES" "lru" "high_queue" "fcfs" "results/stats_stress_unsched.json"
  sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress \
    --model "$MODEL" --mode unscheduled \
    --start-n 4 --max-n 2048 \
    --turns 2 --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 2.0 \
    --out-csv results/real_agent_stress.csv
fi

# --- Ramp 2: CO-LOCATED v2.2 SCHEDULER (auto_belady + aged priority + zero-swap freeze/thaw!) ---
# Dynamically ramps N = 4 -> 8 -> 16 -> 24 -> 32 -> 48 -> 64 -> 96 -> 128 -> 192 -> 256 -> ...
# until hitting either real OOMs or severe GPU/NVMe performance collapse (>90s p95 TTFT)!
start_vllm "$MODEL" "$CPU_KV_BYTES" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "results/stats_stress_v22.json"
sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress \
  --model "$MODEL" --mode coloc_v22 --priority \
  --start-n 4 --max-n 2048 \
  --turns 2 --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 2.0 \
  --out-csv results/real_agent_stress.csv

cat results/stats_stress_v22.json 2>/dev/null || true
echo "=== REAL-WORLD CO-LOCATED STRESS TEST COMPLETE ==="
