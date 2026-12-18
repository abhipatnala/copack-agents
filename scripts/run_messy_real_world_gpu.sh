#!/usr/bin/env bash
# Randomized Messy Real-World Heterogeneous Stress Test — PURE SCHEDULER IMPACT!
# Holds the sandbox runtime IDENTICAL (same delta checkpoints + same shared golden base +
# same sandbox destroy teardown + strict unique per-agent cache_salt!) between:
#   1. unscheduled    (no zero-swap sandbox freeze/thaw + LRU + FCFS) -> OOM baseline @ N=48
#   2. delta_lru_fcfs (IDENTICAL delta runtime + teardown, dumb LRU + FCFS scheduler, no gate/IO gate)
#   3. coloc_v24      (IDENTICAL delta runtime + teardown, FULL oracle-free v2.4 scheduler!)
# Randomized fleet mix (seed=42): ~45% Simple (2-3t, 1.5k->3.5k), ~35% Medium (4-6t, 4k->10k),
# ~15% Complex (8-12t, 10k->22k KV expansion!), ~5% Sleeper (3-5t, 15-26s IDLE pauses).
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
    --enforce-eager > results/vllm_messy_server.log 2>&1 &

  local deadline=$((SECONDS + 240))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      return 0
    fi
    sleep 2
  done
  tail -n 30 results/vllm_messy_server.log
  return 1
}

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM!
SB_CAP_MB=3072
SEED=42

if [[ "${RUN_V24_ONLY:-0}" != "1" ]]; then
  sudo rm -f results/messy_real_world_stress.csv

  # 1. Baseline A: unscheduled (no sandbox freezing, LRU + FCFS) on randomized messy N=48 -> OOM wall
  start_vllm "$MODEL" "$CPU_KV_BYTES" "lru" "high_queue" "fcfs" "results/stats_messy_unsched.json" "0"
  sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.messy_real_world_stress \
    --model "$MODEL" --mode unscheduled --salt-scope agent \
    --n-list "48" --seed "$SEED" --sandbox-ram-mb "$SB_CAP_MB" \
    --out-csv results/messy_real_world_stress.csv

  # 2. Baseline B (PURE SCHEDULER CONTROL!): identical delta-checkpoint + destroy runtime,
  #    but dumb LRU + FCFS scheduler (no auto_belady, no priority, no active gate, no IO gate)
  start_vllm "$MODEL" "$CPU_KV_BYTES" "lru" "high_queue" "fcfs" "results/stats_messy_ctrl.json" "0"
  sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.messy_real_world_stress \
    --model "$MODEL" --mode delta_lru_fcfs --salt-scope agent \
    --n-list "48,96" --seed "$SEED" --sandbox-ram-mb "$SB_CAP_MB" \
    --out-csv results/messy_real_world_stress.csv
else
  # Preserve existing baseline rows (unscheduled + delta_lru_fcfs) and strip any old coloc_v24 rows
  if [[ -f results/messy_real_world_stress.csv ]]; then
    sudo python3 -c "import pathlib; p=pathlib.Path('results/messy_real_world_stress.csv'); lines=[l for l in p.read_text().splitlines() if not l.startswith('coloc_v24,')]; p.write_text('\n'.join(lines)+'\n')"
  fi
fi

# 3. Oracle-Free coloc_v24 (IDENTICAL delta + destroy runtime + FULL v2.4 VFT scheduler!)
#    -> 100% of delta vs Baseline B is PURE SCHEDULER IMPACT!
start_vllm "$MODEL" "$CPU_KV_BYTES" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "results/stats_messy_v24.json" "1"
sudo PYTHONPATH="$(pwd)" /mnt/nvme/venv/bin/python3 -u -m benchmarks.messy_real_world_stress \
  --model "$MODEL" --mode coloc_v24 --priority --salt-scope agent \
  --n-list "48,96,160" --seed "$SEED" --sandbox-ram-mb "$SB_CAP_MB" \
  --out-csv results/messy_real_world_stress.csv
cat results/stats_messy_v24.json 2>/dev/null || true
echo ""
echo "=== MESSY REAL-WORLD PURE-SCHEDULER STRESS TEST COMPLETE ==="
