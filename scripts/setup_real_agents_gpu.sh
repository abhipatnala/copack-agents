#!/usr/bin/env bash
# Prepare real OSS repositories (click, flask, requests, httpx) + pytest on L4 GPU VM
# and run progressive single-box co-located stress test (Unscheduled vs Co-Located v2.2)!
# A real fleet run owns its host (one experiment per host): after its checks this script ends, by
# name, every process whose command line holds `vllm serve` or `VLLM::EngineCore` and that it
# may signal (pkill with no user filter: as root, the servers of every user). It removes the
# vLLM offload files in /dev/shm and empties the KV folder.
#
# Order: every check that needs no install, then the install (pytest, the four
# repositories), then the checks again with the installed parts. Only after
# that are folders made, a server stopped or a file removed.
#
# Switches (all optional):
#   COPACK_SEED            run seed, default 42
#   COPACK_ENFORCE_EAGER   1 (default) starts vLLM with --enforce-eager, 0 without
#   COPACK_EXPERIMENT_ID   experiment id of the result rows, default DRY
#   COPACK_BLOCK           launch number of the machine within the experiment
#   COPACK_HOST_CLASS, COPACK_INSTANCE_TYPE, COPACK_GPU_CLASS   host labels of the rows
#   COPACK_RAW_DIR         folder of the raw logs, default raw (never inside results/)
#   SKIP_UNSCHED           1 leaves the unscheduled ramp out, default 0
# Rows go to results/runs/<COPACK_EXPERIMENT_ID>/. The old files in results/ are not touched.
# The server log, its stats files and the console output go to
# <COPACK_RAW_DIR>/runs/<COPACK_EXPERIMENT_ID>/.
set -euo pipefail

source /mnt/nvme/venv/bin/activate
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

# One seed for the run, one fixed hash seed for every process.
SEED="${COPACK_SEED:-42}"
export PYTHONHASHSEED=0

# One switch for --enforce-eager. The default keeps the flag.
export COPACK_ENFORCE_EAGER="${COPACK_ENFORCE_EAGER:-1}"
EAGER_FLAG=""
if [[ "$COPACK_ENFORCE_EAGER" == "1" ]]; then
  EAGER_FLAG="--enforce-eager"
elif [[ "$COPACK_ENFORCE_EAGER" != "0" ]]; then
  echo "COPACK_ENFORCE_EAGER must be 0 or 1, got '$COPACK_ENFORCE_EAGER'" >&2
  exit 2
fi
# SKIP_UNSCHED=1 leaves the unscheduled ramp out. 0 or 1 only.
SKIP_UNSCHED="${SKIP_UNSCHED:-0}"
if [[ "$SKIP_UNSCHED" != "0" && "$SKIP_UNSCHED" != "1" ]]; then
  echo "SKIP_UNSCHED must be 0 or 1, got '$SKIP_UNSCHED'" >&2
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

REPOS_DIR=/mnt/nvme/repos
KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
OUT_DIR="results/runs/${COPACK_EXPERIMENT_ID}"
RAW_DIR="$COPACK_RAW_DIR/runs/${COPACK_EXPERIMENT_ID}"
OUT_CSV="$OUT_DIR/real_agent_stress.csv"
# The server writes its log and its stats files. Nothing checks them, so they are raw files.
SERVER_LOG="$RAW_DIR/vllm_stress_server.log"

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM pool!
SB_CAP_MB=3072

UNSCHED=(sudo env "${COPACK_ENV[@]}" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress
  --model "$MODEL" --mode unscheduled
  --seed "$SEED" --evict lru
  --start-n 4 --max-n 2048
  --turns 2 --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 2.0
  --out-csv "$OUT_CSV")
V22=(sudo env "${COPACK_ENV[@]}" /mnt/nvme/venv/bin/python3 -u -m benchmarks.real_agent_stress
  --model "$MODEL" --mode coloc_v22 --priority
  --seed "$SEED" --evict auto_belady
  --start-n 4 --max-n 2048
  --turns 2 --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 2.0
  --out-csv "$OUT_CSV")

# --- Checks, part 1: everything that needs no install. Nothing is installed before it. ---
if [[ "$SKIP_UNSCHED" != "1" ]]; then
  "${UNSCHED[@]}" --preflight --no-install-checks
fi
"${V22[@]}" --preflight --no-install-checks

echo "=== 1. Installing pytest & cloning real OSS Python repos ==="
mkdir -p "$REPOS_DIR"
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

# --- Checks, part 2: the same checks with the installed parts (the repositories, pytest). ---
if [[ "$SKIP_UNSCHED" != "1" ]]; then
  "${UNSCHED[@]}" --preflight
fi
"${V22[@]}" --preflight

# Every check has passed. Only now the folders are made and the console log starts.
mkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"
# Console output is a raw log too.
exec > >(tee -a "$RAW_DIR/console_real_agent_stress.log") 2>&1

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
    MOD_FIELD='"cache_policy_module_path":"copack_agents.vllm_phase_policy",'
  fi

  local KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_BYTES},\"block_size\":256,\"eviction_policy\":\"${EVICT_POL}\",${MOD_FIELD}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

  echo "=== Starting LIVE vLLM ($EVICT_POL / $POLICY_MODE / $SCHED_POL, seed=$SEED, enforce_eager=$COPACK_ENFORCE_EAGER) ==="
  # $EAGER_FLAG is unquoted on purpose: an empty value adds no argument.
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
    $EAGER_FLAG > "$SERVER_LOG" 2>&1 &

  local deadline=$((SECONDS + 240))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      return 0
    fi
    sleep 2
  done
  tail -n 30 "$SERVER_LOG"
  return 1
}

# Set after every check: a check that refuses must stop no server and remove no file.
trap cleanup_vllm EXIT

if [[ "$SKIP_UNSCHED" != "1" ]]; then
  # --- Ramp 1: UNSCHEDULED (LRU + FCFS, zero-swap 3.0 GiB sandbox cap) ---
  # Dynamically ramps N = 4 -> 8 -> 16 -> 24 -> 32 -> 48 -> ... until OOM collapse!
  start_vllm "$MODEL" "$CPU_KV_BYTES" "lru" "high_queue" "fcfs" "$RAW_DIR/stats_stress_unsched.json"
  "${UNSCHED[@]}"
fi

# --- Ramp 2: CO-LOCATED v2.2 SCHEDULER (auto_belady + aged priority + zero-swap freeze/thaw!) ---
# Dynamically ramps N = 4 -> 8 -> 16 -> 24 -> 32 -> 48 -> 64 -> 96 -> 128 -> 192 -> 256 -> ...
# until hitting either real OOMs or severe GPU/NVMe performance collapse (>90s p95 TTFT)!
start_vllm "$MODEL" "$CPU_KV_BYTES" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "$RAW_DIR/stats_stress_v22.json"
"${V22[@]}"

cat "$RAW_DIR/stats_stress_v22.json" 2>/dev/null || true
echo "=== REAL-WORLD CO-LOCATED STRESS TEST COMPLETE ==="
