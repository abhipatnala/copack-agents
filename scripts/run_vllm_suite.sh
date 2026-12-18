#!/usr/bin/env bash
# End-to-end live vLLM 0.35.0 benchmark runner on NVIDIA L4 24 GB + Local NVMe SSD
set -euo pipefail

source /mnt/nvme/venv/bin/activate
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
mkdir -p results "$KV_DIR"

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
  local EVICT_POL="$3"       # lru | arc | VLLMPhaseAwareCachePolicy
  local POLICY_MODE="$4"     # high_queue | low_queue | auto_belady
  local SCHED_POL="$5"       # fcfs | priority
  local GPU_UTIL="$6"
  local STATS_OUT="$7"
  local EXTRA_ARGS="${8:-}"

  cleanup_vllm
  rm -f "$PHASE_MAP" "$STATS_OUT"

  local MOD_FIELD=""
  if [[ "$EVICT_POL" == "VLLMPhaseAwareCachePolicy" ]]; then
    MOD_FIELD='"cache_policy_module_path":"copack_agents.vllm_phase_policy",'
  fi

  local KV_CFG
  KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_BYTES},\"block_size\":256,\"eviction_policy\":\"${EVICT_POL}\",${MOD_FIELD}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

  echo "=== Starting vLLM: model=$MODEL cpu_bytes=$CPU_BYTES pol=$EVICT_POL($POLICY_MODE) sched=$SCHED_POL ==="
  COLOC_PHASE_MAP_PATH="$PHASE_MAP" \
  COLOC_POLICY_MODE="$POLICY_MODE" \
  COLOC_POLICY_STATS_OUT="$STATS_OUT" \
  vllm serve "$MODEL" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 28672 \
    --gpu-memory-utilization "$GPU_UTIL" \
    --scheduling-policy "$SCHED_POL" \
    --enable-prefix-caching \
    --kv-transfer-config "$KV_CFG" \
    --enforce-eager \
    $EXTRA_ARGS > results/vllm_server.log 2>&1 &

  local deadline=$((SECONDS + 240))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: vLLM failed to start. Tail of log:"
  tail -n 40 results/vllm_server.log
  return 1
}

trap cleanup_vllm EXIT

# ---------------------------------------------------------------------------
# 1. Qwen2.5-Coder-7B-Instruct (BF16, 14.28 GiB weights, 56 KiB/tok KV)
#    - cache_salt isolation
#    - Stage 0b Cold vs GPU vs NVMe (4k/8k/16k/24k)
#    - Live T4 (16 agents x 6 turns = 96 real-code turns, i=16, 3.0 GiB CPU KV):
#      lru+fcfs, arc+fcfs, high_queue+fcfs, low_queue+fcfs, auto_belady+priority!
# ---------------------------------------------------------------------------
MODEL_7B="Qwen/Qwen2.5-Coder-7B-Instruct"

start_vllm "$MODEL_7B" 2147483648 "lru" "high_queue" "fcfs" "0.86" "results/stats_7b_s0b.json"
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode salt
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode stage0b --cpu-gb-label "2.0G" --ctx-list 4096 8192 16384 24576 --out-csv results/vllm_stage0b.csv

# T4 on 7B with 3.0 GiB CPU KV (forces real CPU->NVMe evictions across 16 agents!)
CPU_7B=3221225472
start_vllm "$MODEL_7B" "$CPU_7B" "lru" "high_queue" "fcfs" "0.86" "results/stats_7b_lru.json"
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode t4 --policy-label "lru_fcfs" --out-csv results/vllm_t4_7b.csv

start_vllm "$MODEL_7B" "$CPU_7B" "arc" "high_queue" "fcfs" "0.86" "results/stats_7b_arc.json"
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode t4 --policy-label "arc_fcfs" --out-csv results/vllm_t4_7b.csv

start_vllm "$MODEL_7B" "$CPU_7B" "VLLMPhaseAwareCachePolicy" "high_queue" "fcfs" "0.86" "results/stats_7b_hiq.json"
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode t4 --policy-label "high_q_fcfs" --out-csv results/vllm_t4_7b.csv

start_vllm "$MODEL_7B" "$CPU_7B" "VLLMPhaseAwareCachePolicy" "low_queue" "fcfs" "0.86" "results/stats_7b_loq.json"
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode t4 --policy-label "low_q_fcfs" --out-csv results/vllm_t4_7b.csv

start_vllm "$MODEL_7B" "$CPU_7B" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "0.86" "results/stats_7b_auto.json"
python3 -m benchmarks.vllm_bench --model "$MODEL_7B" --mode t4 --priority --policy-label "auto_belady_aged_pri" --out-csv results/vllm_t4_7b.csv

# ---------------------------------------------------------------------------
# 2. Qwen2.5-Coder-14B-Instruct-AWQ (INT4 ~8.5 GiB weights, 192 KiB/tok KV!)
#    - Reproduces exact 2.0 GiB staging-buffer cliff (16k=3.0G, 24k=4.5G KV!)
#      and 6.0 GiB cliff fix!
#    - Live T4 (16 agents x 6 turns = 96 real-code turns, 8.0 GiB CPU KV):
#      lru+fcfs, arc+priority, high_queue+priority, low_queue+priority, auto_belady+aged_pri!
# ---------------------------------------------------------------------------
MODEL_14B="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ"

# Stage 0b cliff (2.0 GiB CPU buffer) vs fix (6.0 GiB CPU buffer)
start_vllm "$MODEL_14B" 2147483648 "lru" "high_queue" "fcfs" "0.78" "results/stats_14b_cliff2g.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode salt
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode stage0b --cpu-gb-label "2.0G_cliff" --ctx-list 8192 16384 24576 --out-csv results/vllm_stage0b.csv

start_vllm "$MODEL_14B" 6442450944 "lru" "high_queue" "fcfs" "0.78" "results/stats_14b_fix6g.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode stage0b --cpu-gb-label "6.0G_fixed" --ctx-list 8192 16384 24576 --out-csv results/vllm_stage0b.csv

# Live T4 on 14B-AWQ with 8.0 GiB CPU KV (matches Paper Table 3!)
CPU_14B=8589934592
start_vllm "$MODEL_14B" "$CPU_14B" "lru" "high_queue" "fcfs" "0.78" "results/stats_14b_lru.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode t4 --policy-label "lru_fcfs" --out-csv results/vllm_t4_14b.csv

start_vllm "$MODEL_14B" "$CPU_14B" "arc" "high_queue" "priority" "0.78" "results/stats_14b_arc.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode t4 --priority --policy-label "arc_pri" --out-csv results/vllm_t4_14b.csv

start_vllm "$MODEL_14B" "$CPU_14B" "VLLMPhaseAwareCachePolicy" "high_queue" "priority" "0.78" "results/stats_14b_hiq.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode t4 --priority --policy-label "high_q_pri" --out-csv results/vllm_t4_14b.csv

start_vllm "$MODEL_14B" "$CPU_14B" "VLLMPhaseAwareCachePolicy" "low_queue" "priority" "0.78" "results/stats_14b_loq.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode t4 --priority --policy-label "low_q_pri" --out-csv results/vllm_t4_14b.csv

start_vllm "$MODEL_14B" "$CPU_14B" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "0.78" "results/stats_14b_auto.json" "--quantization awq_marlin --dtype half"
python3 -m benchmarks.vllm_bench --model "$MODEL_14B" --mode t4 --priority --policy-label "auto_belady_aged_pri" --out-csv results/vllm_t4_14b.csv

echo "=== ALL LIVE vLLM 0.35.0 BENCHMARKS COMPLETE ==="
