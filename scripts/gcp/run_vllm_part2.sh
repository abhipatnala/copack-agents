#!/usr/bin/env bash
# Continuation of live vLLM 0.35.0 suite (7B phase policies + 14B-AWQ cliff & 5-policy ablation)
# A real run owns its host (one experiment per host): after its checks this script ends, by
# name, every process whose command line holds `vllm serve` or `VLLM::EngineCore` and that it
# may signal (pkill with no user filter: as root, the servers of every user). It removes the
# vLLM offload files in /dev/shm and empties the KV folder.
#
# Environment:
#   COPACK_SEED, COPACK_EXPERIMENT_ID, COPACK_ENFORCE_EAGER (0 or 1)
#   COPACK_LEAK_PATTERNS_FILE  file of this site's extra leak patterns, one regular
#       expression per line. A planned experiment (an id other than DRY and OLD)
#       needs it, and an empty file is a valid answer. It is passed on to the harness.
#   COPACK_MODEL_ROOT  folder that holds local weights as <root>/<model id>. The
#       server loads that folder and answers to the model id, so the requests and
#       the rows hold the model id and never the folder.
#   COPACK_RAW_DIR  folder for raw logs (default raw): the server log, the policy
#       stats and the console output of the plan step go to
#       <COPACK_RAW_DIR>/runs/<experiment id>/. Raw logs are not checked against
#       the leak patterns, so they never go under results/.
#   COPACK_DRY_RUN  1 makes every check that a real run makes before a server
#       starts, then stops. A dry run starts nothing, stops nothing, deletes
#       nothing and writes nothing.
set -euo pipefail

# One seed for the run, and one fixed hash seed for the server and the harness.
SEED="${COPACK_SEED:-42}"
export PYTHONHASHSEED=0

# One switch for --enforce-eager. The default 1 passes the flag.
# Without it the server may capture CUDA graphs at start, so it gets more time.
export COPACK_ENFORCE_EAGER="${COPACK_ENFORCE_EAGER:-1}"
case "$COPACK_ENFORCE_EAGER" in
  0|1) ;;
  *) echo "ERROR: COPACK_ENFORCE_EAGER must be 0 or 1" >&2; exit 2 ;;
esac
EAGER_FLAG=""
HEALTH_WAIT_S=600
if [[ "$COPACK_ENFORCE_EAGER" == "1" ]]; then
  EAGER_FLAG="--enforce-eager"
  HEALTH_WAIT_S=240
fi

# New rows go under results/runs/<experiment id>/, never into the older files.
export COPACK_EXPERIMENT_ID="${COPACK_EXPERIMENT_ID:-DRY}"
OUT_DIR="results/runs/$COPACK_EXPERIMENT_ID"

# The file of extra leak patterns goes on to the harness. It is checked here too,
# so that a missing file stops the run before the first server start.
if [[ -n "${COPACK_LEAK_PATTERNS_FILE:-}" ]]; then
  if [[ ! -f "$COPACK_LEAK_PATTERNS_FILE" || ! -r "$COPACK_LEAK_PATTERNS_FILE" ]]; then
    echo "ERROR: COPACK_LEAK_PATTERNS_FILE names a file that cannot be read" >&2
    exit 2
  fi
  export COPACK_LEAK_PATTERNS_FILE
elif [[ "$COPACK_EXPERIMENT_ID" != "DRY" && "$COPACK_EXPERIMENT_ID" != "OLD" ]]; then
  echo "ERROR: a planned experiment needs COPACK_LEAK_PATTERNS_FILE; an empty file is a valid answer" >&2
  exit 2
fi

# Raw logs (server log, policy stats, console output) are not results and are not checked.
export COPACK_RAW_DIR="${COPACK_RAW_DIR:-raw}"
RAW_DIR="$COPACK_RAW_DIR/runs/$COPACK_EXPERIMENT_ID"

# No raw log goes under results/. The whole folder is resolved, with every link,
# and results/ is taken from the repository root and from the working folder.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." 2>/dev/null && pwd -P || pwd -P)"
raw_dir_ok() {
  local RAW RES
  RAW="$(realpath -m -- "$RAW_DIR")"
  for RES in "$(realpath -m -- "${REPO_ROOT:-.}/results")" "$(realpath -m -- results)"; do
    if [[ "$RAW" == "$RES" || "$RAW" == "$RES"/* ]]; then
      echo "ERROR: COPACK_RAW_DIR must not be results/, a folder in it, or a link into it" >&2
      return 1
    fi
  done
}
raw_dir_ok || exit 2

DRY_RUN="${COPACK_DRY_RUN:-0}"
case "$DRY_RUN" in
  0|1) ;;
  *) echo "ERROR: COPACK_DRY_RUN must be 0 or 1" >&2; exit 2 ;;
esac

# What to run. Without arguments it is the suite.
#   run_vllm_part2.sh                          the suite
#   run_vllm_part2.sh sweep [settings] [args]  staging-buffer sweep
#   run_vllm_part2.sh rvr   [settings] [args]  reload against recompute probe
# settings, in any order: kv_root=DIR (mount that holds the KV files),
#   model=NAME (a model id or a label, never a folder: local weights go under
#   COPACK_MODEL_ROOT), gpu_util=FRACTION
# args go to `vllm_bench --mode sweep-plan`, for example
#   --sweep-ratios 0.5 0.75 1.0 1.1 1.25 1.5 2.0 --sweep-repeats 5 --sweep-conc 2 4
# No argument at all means the suite. An empty first argument is an unknown step.
STEP="${1-all}"
shift || true
KV_ROOT=/mnt/nvme
SWEEP_MODEL="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ"
SWEEP_GPU_UTIL="0.72"
while [[ $# -gt 0 && "$1" != -* ]]; do
  # A setting with no value, or with an option as its value, is a typing error.
  case "$1" in
    *=|*=--*) echo "ERROR: setting ${1%%=*}= needs a value" >&2; exit 2 ;;
  esac
  case "$1" in
    kv_root=*) KV_ROOT="${1#*=}" ;;
    model=*) SWEEP_MODEL="${1#*=}" ;;
    gpu_util=*) SWEEP_GPU_UTIL="${1#*=}" ;;
    *) echo "ERROR: unknown setting: $1" >&2; exit 2 ;;
  esac
  shift
done
PLAN_ARGS=("$@")
case "$STEP" in
  all|sweep|rvr) ;;
  *) echo "ERROR: unknown step: $STEP (all, sweep or rvr)" >&2; exit 2 ;;
esac
# The arguments go on to the plan step. An option that the script sets itself
# would change what the checks check, and a help option would end the plan step
# with exit 0 and no plan. Both forms count: `--mode x` and `--mode=x`.
for ARG in ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"}; do
  case "${ARG%%=*}" in
    -h*|--help|--mode|--model|--plan-file|--plan-cell|--out-csv|--seed|--evict|--cpu-kv-bytes|--nvme-mount|--check-only)
      echo "ERROR: ${ARG%%=*} cannot be passed on: the script sets it itself, or it stops the plan step" >&2
      exit 2 ;;
  esac
done
if [[ "$STEP" == "all" && ${#PLAN_ARGS[@]} -gt 0 ]]; then
  echo "ERROR: the suite takes no options; only sweep and rvr pass arguments on" >&2
  exit 2
fi
# The model name goes into every request and every row, so it is never a folder.
case "$SWEEP_MODEL" in
  /*|"~"*|./*|../*)
    echo "ERROR: model= takes a model id or a label; put local weights under COPACK_MODEL_ROOT" >&2
    exit 2 ;;
esac

# A dry run checks the inputs of the run. It does not need the benchmark host's
# virtual environment; a real run does.
VENV_ACTIVATE=/mnt/nvme/venv/bin/activate
if [[ "$DRY_RUN" == "1" && ! -f "$VENV_ACTIVATE" ]]; then
  echo "DRY RUN: no virtual environment on this host; the checks use the python3 on PATH"
  VENV_ACTIVATE=/dev/null
fi
source "$VENV_ACTIVATE"
export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"

KV_DIR="$KV_ROOT/coloc/kvcache"
PHASE_MAP=/dev/shm/coloc_agent_phases.json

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
  local GPU_UTIL="$6"
  local STATS_OUT="$7"
  local EXTRA_ARGS="${8:-}"

  # Weights in a local folder: the server loads <COPACK_MODEL_ROOT>/<model id> and
  # answers to the model id. Without the variable the server gets the model id.
  local MODEL_SRC="$MODEL"
  local NAME_ARGS=()
  if [[ -n "${COPACK_MODEL_ROOT:-}" ]]; then
    if [[ ! -d "$COPACK_MODEL_ROOT/$MODEL" ]]; then
      echo "ERROR: COPACK_MODEL_ROOT holds no folder for model $MODEL" >&2
      exit 2
    fi
    MODEL_SRC="$COPACK_MODEL_ROOT/$MODEL"
    NAME_ARGS=(--served-model-name "$MODEL")
  fi

  # What this server runs with, for the results rows that bench() writes.
  CUR_CPU_BYTES="$CPU_BYTES"
  CUR_EVICT="$EVICT_POL"

  local MOD_FIELD=""
  if [[ "$EVICT_POL" == "VLLMPhaseAwareCachePolicy" ]]; then
    MOD_FIELD='"cache_policy_module_path":"copack_agents.vllm_phase_policy",'
    CUR_EVICT="$POLICY_MODE"
  fi

  # The check phase stops here: it starts nothing, stops nothing and deletes nothing.
  if [[ "${PHASE:-run}" == "check" ]]; then
    return 0
  fi

  # Once more, directly before the server log is written.
  raw_dir_ok || exit 2
  cleanup_vllm
  rm -f "$PHASE_MAP" "$STATS_OUT"

  local KV_CFG
  KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_BYTES},\"block_size\":256,\"eviction_policy\":\"${EVICT_POL}\",${MOD_FIELD}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

  echo "=== Starting vLLM: model=$MODEL cpu_bytes=$CPU_BYTES pol=$EVICT_POL($POLICY_MODE) sched=$SCHED_POL ==="
  COLOC_PHASE_MAP_PATH="$PHASE_MAP" \
  COLOC_POLICY_MODE="$POLICY_MODE" \
  COLOC_POLICY_STATS_OUT="$STATS_OUT" \
  vllm serve "$MODEL_SRC" \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 28672 \
    --gpu-memory-utilization "$GPU_UTIL" \
    --scheduling-policy "$SCHED_POL" \
    --enable-prefix-caching \
    --kv-transfer-config "$KV_CFG" \
    ${NAME_ARGS[@]+"${NAME_ARGS[@]}"} \
    $EAGER_FLAG \
    $EXTRA_ARGS > "$RAW_DIR/vllm_server.log" 2>&1 &

  local deadline=$((SECONDS + HEALTH_WAIT_S))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: vLLM failed to start. Tail of log:"
  tail -n 40 "$RAW_DIR/vllm_server.log"
  return 1
}

# Every harness call goes through here, so each one gets the run seed and the
# policy and buffer size of the server that start_vllm started last. In the
# check phase the harness makes its checks and sends no request.
bench() {
  local CMD=(python3 -m benchmarks.vllm_bench --seed "$SEED" --evict "$CUR_EVICT" --cpu-kv-bytes "$CUR_CPU_BYTES" "$@")
  if [[ "${PHASE:-run}" != "check" ]]; then
    "${CMD[@]}"
    return
  fi
  # A check must say that it checked this call's mode. A call that prints
  # something else and exits 0 (a help text, for one) has checked nothing.
  local OUT MODE="t4" PREV="" A
  for A in "$@"; do
    if [[ "$PREV" == "--mode" ]]; then MODE="$A"; fi
    PREV="$A"
  done
  OUT="$("${CMD[@]}" --check-only)"
  printf '%s\n' "$OUT"
  if [[ "$OUT" != "CHECK OK $MODE" ]]; then
    echo "ERROR: the harness did not check its $MODE call; nothing was started" >&2
    exit 2
  fi
}

# The policy stats of the server that just ran, on the console. The check phase
# prints none: a file there would be the raw log of an older run.
show_stats() {
  [[ "${PHASE:-run}" == "check" ]] || cat "$1" 2>/dev/null || true
}

# run_sweep NAME [sweep-plan args]: plan the buffer sizes against a running
# server, then start the server once per plan cell and probe that cell.
run_sweep() {
  local NAME="$1"
  shift
  local PLAN="$OUT_DIR/${NAME}_plan.json"
  local EXTRA=""
  if [[ "$SWEEP_MODEL" == *-AWQ ]]; then
    EXTRA="--quantization awq_marlin --dtype half"
  fi

  # The plan step only asks the server to count tokens, so any buffer size serves.
  start_vllm "$SWEEP_MODEL" 2147483648 "lru" "high_queue" "fcfs" "$SWEEP_GPU_UTIL" "$RAW_DIR/stats_${NAME}_plan.json" "$EXTRA"
  if [[ "$PHASE" == "check" ]]; then
    # No server, so no plan yet: check the plan's inputs, then the header and
    # the row head of the cells' results file.
    bench --model "$SWEEP_MODEL" --mode sweep-plan --plan-file "$PLAN" "$@"
    bench --model "$SWEEP_MODEL" --mode sweep --nvme-mount "$KV_ROOT" --out-csv "$OUT_DIR/vllm_${NAME}.csv"
    return 0
  fi
  # The console output of the plan step is a raw log. The plan file is checked by the harness.
  bench --model "$SWEEP_MODEL" --mode sweep-plan --plan-file "$PLAN" "$@" | tee "$RAW_DIR/${NAME}_plan.txt"

  # The cells are read before the loop, so that nothing in it can read them away.
  local CELLS IDX BYTES
  mapfile -t CELLS < <(grep '^CELL ' "$RAW_DIR/${NAME}_plan.txt")
  for CELL in "${CELLS[@]}"; do
    read -r _ IDX BYTES <<< "$CELL"
    start_vllm "$SWEEP_MODEL" "$BYTES" "lru" "high_queue" "fcfs" "$SWEEP_GPU_UTIL" "$RAW_DIR/stats_${NAME}_${IDX}.json" "$EXTRA"
    bench --model "$SWEEP_MODEL" --mode sweep --plan-file "$PLAN" --plan-cell "$IDX" \
      --nvme-mount "$KV_ROOT" --out-csv "$OUT_DIR/vllm_${NAME}.csv"
  done
}

# The steps of the run. They run twice: first as checks, then for real.
run_steps() {
if [[ "$STEP" == "sweep" ]]; then
  run_sweep staging_sweep ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"}
  [[ "$PHASE" == "check" ]] || echo "=== STAGING-BUFFER SWEEP COMPLETE ==="
  return 0
fi

if [[ "$STEP" == "rvr" ]]; then
  # One buffer of twice the largest prompt serves every context size, so a reload
  # is not slowed by the buffer. The cold prefill of each probe is the recompute time.
  run_sweep reload_vs_recompute --sweep-ratio-base largest --sweep-ratios 2.0 \
    --ctx-list 4096 8192 12288 16384 24576 --sweep-repeats 5 ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"}
  [[ "$PHASE" == "check" ]] || echo "=== RELOAD AGAINST RECOMPUTE PROBE COMPLETE ==="
  return 0
fi

# 1. Finish 7B phase policies (lru_fcfs and arc_fcfs already completed in results/vllm_t4_7b.csv!)
MODEL_7B="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_7B=3221225472

start_vllm "$MODEL_7B" "$CPU_7B" "VLLMPhaseAwareCachePolicy" "high_queue" "fcfs" "0.86" "$RAW_DIR/stats_7b_hiq.json"
bench --model "$MODEL_7B" --mode t4 --policy-label "high_q_fcfs" --out-csv "$OUT_DIR"/vllm_t4_7b.csv
show_stats "$RAW_DIR"/stats_7b_hiq.json 2>/dev/null || true

start_vllm "$MODEL_7B" "$CPU_7B" "VLLMPhaseAwareCachePolicy" "low_queue" "fcfs" "0.86" "$RAW_DIR/stats_7b_loq.json"
bench --model "$MODEL_7B" --mode t4 --policy-label "low_q_fcfs" --out-csv "$OUT_DIR"/vllm_t4_7b.csv
show_stats "$RAW_DIR"/stats_7b_loq.json 2>/dev/null || true

start_vllm "$MODEL_7B" "$CPU_7B" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "0.86" "$RAW_DIR/stats_7b_auto.json"
bench --model "$MODEL_7B" --mode t4 --priority --policy-label "auto_belady_aged_pri" --out-csv "$OUT_DIR"/vllm_t4_7b.csv
show_stats "$RAW_DIR"/stats_7b_auto.json 2>/dev/null || true

# 2. Qwen2.5-Coder-14B-Instruct-AWQ (INT4 weights ~8.5 GiB, 192 KiB/tok KV -> exact 14B KV footprint!)
MODEL_14B="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ"

# Stage 0b staging-buffer cliff (2.0 GiB CPU vs 6.0 GiB CPU) + cache_salt check
start_vllm "$MODEL_14B" 2147483648 "lru" "high_queue" "fcfs" "0.72" "$RAW_DIR/stats_14b_cliff2g.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode salt
bench --model "$MODEL_14B" --mode stage0b --cpu-gb-label "2.0G_cliff" --ctx-list 8192 16384 24576 --out-csv "$OUT_DIR"/vllm_stage0b_14b.csv

start_vllm "$MODEL_14B" 6442450944 "lru" "high_queue" "fcfs" "0.72" "$RAW_DIR/stats_14b_fix6g.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode stage0b --cpu-gb-label "6.0G_fixed" --ctx-list 8192 16384 24576 --out-csv "$OUT_DIR"/vllm_stage0b_14b.csv

# Live T4 on 14B-AWQ with 8.0 GiB CPU KV (matches Paper Table 3!)
CPU_14B=8589934592
start_vllm "$MODEL_14B" "$CPU_14B" "lru" "high_queue" "fcfs" "0.72" "$RAW_DIR/stats_14b_lru.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode t4 --policy-label "lru_fcfs" --out-csv "$OUT_DIR"/vllm_t4_14b.csv

start_vllm "$MODEL_14B" "$CPU_14B" "arc" "high_queue" "priority" "0.72" "$RAW_DIR/stats_14b_arc.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode t4 --priority --policy-label "arc_pri" --out-csv "$OUT_DIR"/vllm_t4_14b.csv

start_vllm "$MODEL_14B" "$CPU_14B" "VLLMPhaseAwareCachePolicy" "high_queue" "priority" "0.72" "$RAW_DIR/stats_14b_hiq.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode t4 --priority --policy-label "high_q_pri" --out-csv "$OUT_DIR"/vllm_t4_14b.csv
show_stats "$RAW_DIR"/stats_14b_hiq.json 2>/dev/null || true

start_vllm "$MODEL_14B" "$CPU_14B" "VLLMPhaseAwareCachePolicy" "low_queue" "priority" "0.72" "$RAW_DIR/stats_14b_loq.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode t4 --priority --policy-label "low_q_pri" --out-csv "$OUT_DIR"/vllm_t4_14b.csv
show_stats "$RAW_DIR"/stats_14b_loq.json 2>/dev/null || true

start_vllm "$MODEL_14B" "$CPU_14B" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "0.72" "$RAW_DIR/stats_14b_auto.json" "--quantization awq_marlin --dtype half"
bench --model "$MODEL_14B" --mode t4 --priority --policy-label "auto_belady_aged_pri" --out-csv "$OUT_DIR"/vllm_t4_14b.csv
show_stats "$RAW_DIR"/stats_14b_auto.json 2>/dev/null || true

[[ "$PHASE" == "check" ]] || echo "=== ALL LIVE vLLM 0.35.0 GPU BENCHMARKS COMPLETE ==="
}

# Checks first: every harness call of the run is made once with --check-only,
# and start_vllm starts nothing in this phase. So a bad option, label, switch,
# header or provenance column stops the run before a server starts.
PHASE=check
run_steps
if [[ "$DRY_RUN" == "1" ]]; then
  echo "=== DRY RUN COMPLETE: every check passed; nothing was started, stopped or deleted ==="
  exit 0
fi

# The real run. The exit trap stops vLLM and empties the KV folder, so it is set
# only here, after all inputs are checked.
raw_dir_ok || exit 2
mkdir -p "$OUT_DIR" "$RAW_DIR" "$KV_DIR"
trap cleanup_vllm EXIT
PHASE=run
run_steps
