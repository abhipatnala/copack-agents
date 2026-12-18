#!/usr/bin/env bash
# Head-to-head 4-turn real-world coding-agent stress test: coloc_v22 vs coloc_v23!
set -euo pipefail

source /mnt/nvme/venv/bin/activate
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

REPOS_DIR=/mnt/nvme/repos
KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
PHASE_SHM=/dev/shm/coloc_phase_table.shm
IO_GATE=/dev/shm/coloc_io_gate.shm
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
  sudo rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
}

start_vllm() {
  local MODEL="$1"
  local CPU_BYTES="$2"
  local EVICT_POL="$3"
  local POLICY_MODE="$4"
  local SCHED_POL="$5"
  local STATS_OUT="$6"
  local USE_SHM="$7"

  cleanup_vllm
  sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE" "$STATS_OUT"

  local MOD_FIELD=""
  if [[ "$EVICT_POL" == "VLLMPhaseAwareCachePolicy" ]]; then
    MOD_FIELD='"cache_policy_module_path":"coloc_sandbox.vllm_phase_policy",'
  fi

  local KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_BYTES},\"block_size\":256,\"eviction_policy\":\"${EVICT_POL}\",${MOD_FIELD}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

  local SHM_ENV=""
  if [[ "$USE_SHM" == "1" ]]; then
    SHM_ENV="$PHASE_SHM"
  fi

  echo "=== Starting LIVE vLLM ($EVICT_POL / $POLICY_MODE / $SCHED_POL / shm=$USE_SHM) ==="
  COLOC_PHASE_MAP_PATH="$PHASE_MAP" \
  COLOC_PHASE_SHM_PATH="$SHM_ENV" \
  COLOC_POLICY_MODE="$POLICY_MODE" \
  COLOC_POLICY_STATS_OUT="$STATS_OUT" \
  vllm serve "$MODEL" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 28672 \
    --gpu-memory-utilization 0.86 \
    --scheduling-policy "$SCHED_POL" \
    --enable-prefix-caching \
    --kv-transfer-config "$KV_CFG" \
    --enforce-eager > results/vllm_stress_v23_server.log 2>&1 &

  local deadline=$((SECONDS + 360))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      return 0
    fi
    sleep 2
  done
  tail -n 35 results/vllm_stress_v23_server.log
  return 1
}

trap cleanup_vllm EXIT

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM pool!
SB_CAP_MB=3072
TURNS=4

sudo rm -f results/real_agent_stress_v23.csv

# --- Ramp 1: coloc_v22 baseline on genuine 4-turn real coding agents ---
if [[ "${SKIP_V22:-0}" != "1" ]]; then
  start_vllm "$MODEL" "$CPU_KV_BYTES" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "results/stats_4turn_v22.json" "0"
  sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress \
    --model "$MODEL" --mode coloc_v22 --priority --salt-scope agent \
    --n-list "16,32,64,128" \
    --turns "$TURNS" --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 1.5 \
    --out-csv results/real_agent_stress_v23.csv
  cat results/stats_4turn_v22.json 2>/dev/null || true
  echo ""
fi

# --- Ramp 2: coloc_v23 (ALL 6 upgrades: Hard Admission + ActiveWorkingSetGate + Delta Checkpoints + Split-Phase PSI + IO Gate + PhaseMapSHM + Repo Prefix Sharing!) ---
start_vllm "$MODEL" "$CPU_KV_BYTES" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "results/stats_4turn_v23.json" "1"
sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress \
  --model "$MODEL" --mode coloc_v23 --priority --salt-scope repo \
  --n-list "16,32,64,128,192,256" \
  --turns "$TURNS" --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 1.5 \
  --out-csv results/real_agent_stress_v23.csv

cat results/stats_4turn_v23.json 2>/dev/null || true
echo ""
echo "=== 4-TURN REAL-WORLD v2.2 vs v2.3 STRESS TEST COMPLETE ==="
