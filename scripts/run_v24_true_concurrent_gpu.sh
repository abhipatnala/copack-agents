#!/usr/bin/env bash
# TRUE CONCURRENT DENSITY STRESS TEST: coloc_v24 with NO active_set_cap gate!
# All N agents (64 -> 128 -> 192 -> 256 -> 384 -> 512 -> 768 -> 1024) enter and progress
# simultaneously from Turn 0 with strict unique per-agent cache_salt (zero benchmaxxing!).
# Keeps ramping until hitting real OOMs, severe TTFT collapse (>=90s p95), or failure!
# A real fleet run owns its host (one experiment per host): after its checks this script ends, by
# name, every process whose command line holds `vllm serve` or `VLLM::EngineCore` and that it
# may signal (pkill with no user filter: as root, the servers of every user). It removes the
# vLLM offload files in /dev/shm and empties the KV folder.
#
# Switches (all optional):
#   COPACK_SEED            run seed, default 42
#   COPACK_ENFORCE_EAGER   1 (default) starts vLLM with --enforce-eager, 0 without
#   COPACK_EXPERIMENT_ID   experiment id of the result rows, default DRY
#   COPACK_BLOCK           launch number of the machine within the experiment
#   COPACK_HOST_CLASS, COPACK_INSTANCE_TYPE, COPACK_GPU_CLASS   host labels of the rows
#   COPACK_RAW_DIR         folder of the raw logs, default raw (never inside results/)
#   COPACK_DRY_RUN         1 makes every check and then prints each command of the run,
#                          and makes none of them
# Rows go to results/runs/<COPACK_EXPERIMENT_ID>/. The old files in results/ are not touched.
# The server log, its stats file and the console output go to
# <COPACK_RAW_DIR>/runs/<COPACK_EXPERIMENT_ID>/.
set -euo pipefail

source /mnt/nvme/venv/bin/activate
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

# One seed for the run, one fixed hash seed for every process.
SEED="${COPACK_SEED:-42}"
export PYTHONHASHSEED=0

# One switch for --enforce-eager. The default keeps the flag. 0 or 1 only.
export COPACK_ENFORCE_EAGER="${COPACK_ENFORCE_EAGER:-1}"
EAGER_FLAG=""
if [[ "$COPACK_ENFORCE_EAGER" == "1" ]]; then
  EAGER_FLAG="--enforce-eager"
elif [[ "$COPACK_ENFORCE_EAGER" != "0" ]]; then
  echo "COPACK_ENFORCE_EAGER must be 0 or 1, got '$COPACK_ENFORCE_EAGER'" >&2
  exit 2
fi

# Labels for the result rows come from the operator, never from the host.
export COPACK_EXPERIMENT_ID="${COPACK_EXPERIMENT_ID:-DRY}"
export COPACK_HOST_CLASS="${COPACK_HOST_CLASS:-unknown}"
export COPACK_INSTANCE_TYPE="${COPACK_INSTANCE_TYPE:-unknown}"
export COPACK_GPU_CLASS="${COPACK_GPU_CLASS:-none}"
# Raw logs are not checked against the leak rule, so they stay out of results/.
export COPACK_RAW_DIR="${COPACK_RAW_DIR:-$(pwd)/raw}"

# sudo drops the environment, so every variable goes on the command line.
COPACK_ENV=(
  "PYTHONPATH=$(pwd)"
  "PYTHONHASHSEED=0"
  "COPACK_ENFORCE_EAGER=$COPACK_ENFORCE_EAGER"
  "COPACK_EXPERIMENT_ID=$COPACK_EXPERIMENT_ID"
  "COPACK_HOST_CLASS=$COPACK_HOST_CLASS"
  "COPACK_INSTANCE_TYPE=$COPACK_INSTANCE_TYPE"
  "COPACK_GPU_CLASS=$COPACK_GPU_CLASS"
  "COPACK_RAW_DIR=$COPACK_RAW_DIR"
)
# This script puts its server in no cgroup. With a parent cgroup the row would
# say parent_cgroup=1 while the parent holds the sandboxes only.
if [[ -n "${COPACK_PARENT_CGROUP:-}" ]]; then
  echo "COPACK_PARENT_CGROUP is set, and this script does not put the server into a parent cgroup. Use scripts/run_fc_colo_pathfinder.sh for a run with one, or unset the variable." >&2
  exit 2
fi
for name in COPACK_PROVENANCE_FAKE COPACK_LEAK_PATTERNS_FILE COPACK_ACCESS_LOG COPACK_FC_CONFIG COPACK_BLOCK; do
  if [[ -n "${!name:-}" ]]; then
    COPACK_ENV+=("$name=${!name}")
  fi
done

KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
PHASE_SHM=/dev/shm/coloc_phase_table.shm
IO_GATE=/dev/shm/coloc_io_gate.shm
OUT_DIR="results/runs/${COPACK_EXPERIMENT_ID}"
RAW_DIR="$COPACK_RAW_DIR/runs/${COPACK_EXPERIMENT_ID}"
OUT_CSV="$OUT_DIR/real_agent_v24_true_concurrent.csv"
# The server writes the stats file and its log. Nothing checks them, so they are raw files.
STATS_OUT="$RAW_DIR/stats_v24_true_concurrent.json"
SERVER_LOG="$RAW_DIR/vllm_stress_v24_true_concurrent.log"

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
HARNESS=(sudo env "${COPACK_ENV[@]}" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress
  --model "$MODEL" --mode coloc_v24 --no-active-gate --priority --salt-scope agent
  --seed "$SEED" --evict auto_belady
  --n-list "64,128,192,256,384,512,768,1024"
  --turns 4 --sandbox-ram-mb 3072 --target-rss-mb 140 --idle-s 1.5
  --max-step-s 3600 --max-ttft-p95-ms 90000
  --out-csv "$OUT_CSV")

# Every check that can stop a cell runs before the server starts.
"${HARNESS[@]}" --preflight

CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM!
KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_KV_BYTES},\"block_size\":256,\"eviction_policy\":\"VLLMPhaseAwareCachePolicy\",\"cache_policy_module_path\":\"copack_agents.vllm_phase_policy\",\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

# --- dry run ---
# COPACK_DRY_RUN=1: every check above has run. This part prints each command that a real run
# makes after the checks, in the order of the run, and makes none of them.
case "${COPACK_DRY_RUN:-0}" in
  0) ;;
  1)
    dry() { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; }
    dry mkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"
    echo "DRY: from here the console output also goes to $RAW_DIR/console_v24_true_concurrent.log"
    dry pkill -9 -f 'vllm serve'
    dry pkill -9 -f 'VLLM::EngineCore'
    dry sudo rm -f '/dev/shm/vllm_offload_*.mmap*'
    dry rm -rf "$KV_DIR/*"
    dry sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE" "$STATS_OUT"
    # $EAGER_FLAG is unquoted on purpose: an empty value adds no argument.
    dry env "COLOC_PHASE_MAP_PATH=$PHASE_MAP" "COLOC_PHASE_SHM_PATH=$PHASE_SHM" \
      "COLOC_POLICY_MODE=auto_belady" "COLOC_POLICY_STATS_OUT=$STATS_OUT" \
      vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 28672 \
      --gpu-memory-utilization 0.86 --scheduling-policy priority --enable-prefix-caching \
      --kv-transfer-config "$KV_CFG" $EAGER_FLAG
    echo "DRY: the server runs in the background, and its output goes to $SERVER_LOG"
    dry curl -sf http://127.0.0.1:8000/health
    dry "${HARNESS[@]}"
    dry cat "$STATS_OUT"
    echo "DRY: at the end the two pkill lines and the two rm lines above run once more"
    echo "=== DRY RUN COMPLETE: every check passed; nothing was started, stopped, made or deleted ==="
    exit 0
    ;;
  *)
    echo "COPACK_DRY_RUN must be 0 or 1, got '${COPACK_DRY_RUN}'" >&2
    exit 2
    ;;
esac
# --- end of the dry run ---

# Every check has passed. Only now the folders are made and the console log starts.
mkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"
# Console output is a raw log too.
exec > >(tee -a "$RAW_DIR/console_v24_true_concurrent.log") 2>&1

cleanup_vllm() {
  pkill -9 -f 'vllm serve' 2>/dev/null || true
  pkill -9 -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
  sudo rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
}
trap cleanup_vllm EXIT

cleanup_vllm
sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE" "$STATS_OUT"

echo "=== Starting LIVE vLLM for TRUE CONCURRENT DENSITY v2.4 (NO active_set_cap, salt_scope=agent, seed=$SEED, enforce_eager=$COPACK_ENFORCE_EAGER) ==="
# $EAGER_FLAG is unquoted on purpose: an empty value adds no argument.
COLOC_PHASE_MAP_PATH="$PHASE_MAP" \
COLOC_PHASE_SHM_PATH="$PHASE_SHM" \
COLOC_POLICY_MODE="auto_belady" \
COLOC_POLICY_STATS_OUT="$STATS_OUT" \
vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 28672 \
  --gpu-memory-utilization 0.86 \
  --scheduling-policy priority \
  --enable-prefix-caching \
  --kv-transfer-config "$KV_CFG" \
  $EAGER_FLAG > "$SERVER_LOG" 2>&1 &

deadline=$((SECONDS + 240))
while [[ $SECONDS -lt $deadline ]]; do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "vLLM ready!"
    break
  fi
  sleep 2
done
curl -sf http://127.0.0.1:8000/health >/dev/null

"${HARNESS[@]}"

cat "$STATS_OUT" 2>/dev/null || true
echo ""
echo "=== TRUE CONCURRENT DENSITY v2.4 STRESS TEST COMPLETE ==="
