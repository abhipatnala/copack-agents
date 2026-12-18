#!/usr/bin/env bash
# TRUE CONCURRENT DENSITY STRESS TEST: coloc_v24 with NO active_set_cap gate!
# All N agents (64 -> 128 -> 192 -> 256 -> 384 -> 512 -> 768 -> 1024) enter and progress
# simultaneously from Turn 0 with strict unique per-agent cache_salt (zero benchmaxxing!).
# Keeps ramping until hitting real OOMs, severe TTFT collapse (>=90s p95), or failure!
set -euo pipefail

source /mnt/nvme/venv/bin/activate
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
PHASE_SHM=/dev/shm/coloc_phase_table.shm
IO_GATE=/dev/shm/coloc_io_gate.shm
mkdir -p "$KV_DIR" results

cleanup_vllm() {
  pkill -9 -f 'vllm serve' 2>/dev/null || true
  pkill -9 -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
  sudo rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
}
trap cleanup_vllm EXIT

cleanup_vllm
sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE" results/stats_v24_true_concurrent.json results/real_agent_stress_v24_true_concurrent.csv

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM!
KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_KV_BYTES},\"block_size\":256,\"eviction_policy\":\"VLLMPhaseAwareCachePolicy\",\"cache_policy_module_path\":\"copack_agents.vllm_phase_policy\",\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

echo "=== Starting LIVE vLLM for TRUE CONCURRENT DENSITY v2.4 (NO active_set_cap, salt_scope=agent) ==="
COLOC_PHASE_MAP_PATH="$PHASE_MAP" \
COLOC_PHASE_SHM_PATH="$PHASE_SHM" \
COLOC_POLICY_MODE="auto_belady" \
COLOC_POLICY_STATS_OUT="results/stats_v24_true_concurrent.json" \
vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 28672 \
  --gpu-memory-utilization 0.86 \
  --scheduling-policy priority \
  --enable-prefix-caching \
  --kv-transfer-config "$KV_CFG" \
  --enforce-eager > results/vllm_stress_v24_true_concurrent.log 2>&1 &

deadline=$((SECONDS + 240))
while [[ $SECONDS -lt $deadline ]]; do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "vLLM ready!"
    break
  fi
  sleep 2
done
curl -sf http://127.0.0.1:8000/health >/dev/null

sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress \
  --model "$MODEL" --mode coloc_v24 --no-active-gate --priority --salt-scope agent \
  --n-list "64,128,192,256,384,512,768,1024" \
  --turns 4 --sandbox-ram-mb 3072 --target-rss-mb 140 --idle-s 1.5 \
  --max-step-s 3600 --max-ttft-p95-ms 90000 \
  --out-csv results/real_agent_stress_v24_true_concurrent.csv

cat results/stats_v24_true_concurrent.json 2>/dev/null || true
echo ""
echo "=== TRUE CONCURRENT DENSITY v2.4 STRESS TEST COMPLETE ==="
