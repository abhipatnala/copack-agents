#!/usr/bin/env bash
# Zero-Confounder Active-Agent Density & Arrival-Rate Sweep for NVIDIA DGX Spark.
#
# Runs ALL FIVE strictly matched 32.0 GiB host-pool conditions in sequence on
# Qwen/Qwen2.5-Coder-7B-Instruct (FP8 weights + FP8 KV, --gpu-mem-util 0.20),
# enforcing a strict unified 60s end-to-end deadline (gate_wait + engine_ttft +
# decode <= 60s) and cold-starting a fresh vLLM 0.35.0 container per sweep point:
#   1. stock_vllm                (16G SB / 16G CPU + fs, unpaced)
#   2. stock_vllm_paced          (16G SB / 16G CPU + fs + QueuePacingGate max_inflight=48)
#   3. static_50_50_paced        (16G SB / 4G T1 + 12G T2 + fs + QueuePacingGate max_inflight=48)
#   4. copack_v2_elastic         (4G T1 low_queue + 28G Elastic [init 16G SB / 12G T2,
#                                 min 6G SB -> max 22G T2] + reap + compact +
#                                 ExclusiveDiskSpillStore fadvise_dontneed=True +
#                                 QueuePacingGate max_inflight=48)
#   5. copack_v2_elastic_unpaced (identical to copack_v2_elastic, EXCEPT --pacing-max-inflight 0
#                                 for pure elastic RAM without admission pacing)
#
# Runs BOTH:
#   - Block 1: Closed-wave ascending density sweep (--n-list 32,64,96,128,192,256)
#   - Block 2: Open-loop Poisson arrival-rate sweep (--rate-list 0.5,1.0,1.5,2.0, N=192)
#
# Usage:
#   bash scripts/run_density_sweep_spark.sh [--detach] [--dry-run] [--block all|closed|poisson] [--only <config_label>]
set -euo pipefail

DETACH=0
DRY_RUN=0
SWEEP_BLOCK="${SWEEP_BLOCK:-all}"
ONLY_CONFIG="${ONLY_CONFIG:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --detach) DETACH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --block)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --block requires one of: all, closed, poisson" >&2
        exit 2
      fi
      SWEEP_BLOCK="$2"
      shift 2
      ;;
    --only)
      if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
        echo "ERROR: --only requires a config label" >&2
        exit 2
      fi
      ONLY_CONFIG="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$SWEEP_BLOCK" in
  all|closed|poisson) ;;
  *)
    echo "ERROR: --block must be one of: all, closed, poisson (got '$SWEEP_BLOCK')" >&2
    exit 2
    ;;
esac

case "$ONLY_CONFIG" in
  ""|stock_vllm|stock_vllm_paced|static_50_50_paced|copack_v2_elastic|copack_v2_elastic_unpaced|copack_v2_elastic_autopace) ;;
  *)
    echo "ERROR: --only must be one of: stock_vllm, stock_vllm_paced, static_50_50_paced, copack_v2_elastic, copack_v2_elastic_unpaced, copack_v2_elastic_autopace (got '$ONLY_CONFIG')" >&2
    exit 2
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-/workspace/results/density_sweep}"
STATS_DIR="${STATS_DIR:-$OUT_DIR/stats}"
TRACE_DIR="${TRACE_DIR:-$OUT_DIR/traces}"
LOG_FILE="${LOG_FILE:-$OUT_DIR/density_sweep.log}"

if [[ "$DETACH" == "1" && "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT_DIR"
  DETACH_ARGS=(--block "$SWEEP_BLOCK")
  if [[ -n "$ONLY_CONFIG" ]]; then
    DETACH_ARGS+=(--only "$ONLY_CONFIG")
  fi
  nohup bash "$0" "${DETACH_ARGS[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
  PID=$!
  echo "Launched detached DGX Spark density sweep: PID=$PID"
  echo "Follow logs: tail -f $LOG_FILE"
  exit 0
fi

# Deterministic, matched benchmark parameters
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.20}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-28672}"
PORT="${PORT:-8000}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${PORT}}"
HOST_POOL_GB="${HOST_POOL_GB:-32.0}"
E2E_DEADLINE_S="${E2E_DEADLINE_S:-60.0}"
MAX_ERROR_RATE="${MAX_ERROR_RATE:-0.05}"
SEED="${SEED:-42}"
REPOS_DIR="${REPOS_DIR:-/workspace/repos}"
WORK_DIR="${WORK_DIR:-/workspace/coloc_density_sweep}"
NVME_MOUNT="${NVME_MOUNT:-/workspace}"

# Closed-wave density list & open-loop Poisson arrival-rate list
N_LIST="${N_LIST:-32,64,96,128,192,256}"
RATE_LIST="${RATE_LIST:-0.5,1.0,1.5,2.0}"
POISSON_N="${POISSON_N:-192}"

# Pacing gate parameters tuned for realistic 60s end-to-end SLOs
PACING_MAX_INFLIGHT="${PACING_MAX_INFLIGHT:-48}"
PACING_HIGH_RESERVE="${PACING_HIGH_RESERVE:-12}"
PACING_BATCH_WAIT_S="${PACING_BATCH_WAIT_S:-25}"
PACING_COLD_WAIT_S="${PACING_COLD_WAIT_S:-15}"
HIGH_QOS_FRAC="${HIGH_QOS_FRAC:-0.10}"
BATCH_QOS_FRAC="${BATCH_QOS_FRAC:-0.20}"

CLOSED_CSV="$OUT_DIR/density_sweep_closed_32g.csv"
POISSON_CSV="$OUT_DIR/density_sweep_poisson_32g.csv"
SUMMARY_JSON="$OUT_DIR/density_sweep_summary.json"

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

cleanup() {
  if [[ "$DRY_RUN" != "1" ]]; then
    "$PYTHON_BIN" "$REPO_ROOT/scripts/spark/spark_vllm_ctl.py" stop || true
  fi
}

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT_DIR" "$STATS_DIR" "$TRACE_DIR"
  trap cleanup EXIT
fi

run_condition() {
  local CONFIG_LABEL="$1"
  local MODE="$2"
  local VLLM_START_CMD="$3"
  local OUT_CSV="$4"
  shift 4
  local SWEEP_ARGS=("$@")

  if [[ -n "$ONLY_CONFIG" && "$CONFIG_LABEL" != "$ONLY_CONFIG" ]]; then
    return 0
  fi

  local CMD=(
    "$PYTHON_BIN" -u -m benchmarks.spark_density_sweep
    --config-label "$CONFIG_LABEL"
    --base-url "$BASE_URL"
    --model "$MODEL"
    --mode "$MODE"
    --host-pool-gb "$HOST_POOL_GB"
    --sandbox-ram-mb 16384
    --e2e-deadline-s "$E2E_DEADLINE_S"
    --seed "$SEED"
    --salt-scope agent
    --high-qos-frac "$HIGH_QOS_FRAC"
    --batch-qos-frac "$BATCH_QOS_FRAC"
    --repos-dir "$REPOS_DIR"
    --work-dir "$WORK_DIR"
    --nvme-mount "$NVME_MOUNT"
    --stats-dir "$STATS_DIR"
    --elastic-trace-dir "$TRACE_DIR"
    --vllm-start-cmd "$VLLM_START_CMD"
    --stop-on-fail
    --max-error-rate "$MAX_ERROR_RATE"
    --out-csv "$OUT_CSV"
    --summary-json "$SUMMARY_JSON"
    "${SWEEP_ARGS[@]}"
  )

  echo "============================================================"
  echo "[density-sweep] Condition: $CONFIG_LABEL (csv=$(basename "$OUT_CSV"))"
  echo "============================================================"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY-RUN:'
    printf ' %q' "${CMD[@]}"
    printf '\n'
    return 0
  fi
  cd "$REPO_ROOT"
  "${CMD[@]}"
}

# Build spark_vllm_ctl.py start templates for all five matched 32.0 GiB conditions
VLLM_COMMON="$PYTHON_BIN $REPO_ROOT/scripts/spark/spark_vllm_ctl.py start --run-id {run_id} --model $MODEL --quantization fp8 --kv-cache-dtype fp8 --max-model-len $MAX_MODEL_LEN --gpu-mem-util $GPU_MEM_UTIL --port $PORT --stats-dir {stats_dir}"

VLLM_STOCK_CMD="$VLLM_COMMON --scheduling-policy fcfs --stock-lru --cpu-gb 16.0 --elastic-init-gb 0.0 --elastic-max-gb 0.0"

VLLM_STATIC_50_50_CMD="$VLLM_COMMON --scheduling-policy priority --policy-mode auto_belady --tier1-policy-mode low_queue --cpu-gb 4.0 --elastic-init-gb 12.0 --elastic-max-gb 12.0 --elastic-slab-mb 256 --no-proactive-reap"

VLLM_COPACK_ELASTIC_CMD="$VLLM_COMMON --scheduling-policy priority --policy-mode auto_belady --tier1-policy-mode low_queue --cpu-gb 4.0 --elastic-init-gb 12.0 --elastic-max-gb 22.0 --elastic-slab-mb 256 --use-budget-shm --exclusive-spill-dir /workspace/kvcache_spill --no-nvme-tier"

PACING_ARGS=(
  --pacing-max-inflight "$PACING_MAX_INFLIGHT"
  --pacing-high-qos-reserve "$PACING_HIGH_RESERVE"
  --pacing-batch-max-wait-s "$PACING_BATCH_WAIT_S"
  --pacing-cold-max-wait-s "$PACING_COLD_WAIT_S"
)

ELASTIC_ARGS=(
  --elastic-total-ram-mb 32768
  --elastic-kv-pinned-mb 4096
  --elastic-min-sb-mb 6144
  --elastic-slab-mb 256
  --elastic-max-step-slabs 8
  --fadvise-enabled
)

run_all_conditions() {
  local OUT_CSV="$1"
  shift
  local SWEEP_SELECTOR=("$@")

  # 1. stock_vllm: 16G SB / 16G CPU + fs, unpaced
  run_condition "stock_vllm" "delta_lru_fcfs" "$VLLM_STOCK_CMD" "$OUT_CSV" \
    --pacing-max-inflight 0 \
    "${SWEEP_SELECTOR[@]}"

  # 2. stock_vllm_paced: 16G SB / 16G CPU + fs + QueuePacingGate(max_inflight=48)
  run_condition "stock_vllm_paced" "delta_lru_fcfs" "$VLLM_STOCK_CMD" "$OUT_CSV" \
    "${PACING_ARGS[@]}" \
    "${SWEEP_SELECTOR[@]}"

  # 3. static_50_50_paced: 16G SB / 4G T1 + 12G T2 + fs + QueuePacingGate(max_inflight=48)
  run_condition "static_50_50_paced" "coloc_v24" "$VLLM_STATIC_50_50_CMD" "$OUT_CSV" \
    --priority \
    "${PACING_ARGS[@]}" \
    "${SWEEP_SELECTOR[@]}"

  # 4. copack_v2_elastic: 4G T1 low_queue + 28G Elastic [init 16G SB/12G T2, min 6G SB -> max 22G T2]
  #    + reap + compact + ExclusiveDiskSpillStore(fadvise_dontneed=True) + QueuePacingGate(max_inflight=48)
  run_condition "copack_v2_elastic" "coloc_v24" "$VLLM_COPACK_ELASTIC_CMD" "$OUT_CSV" \
    --priority \
    "${PACING_ARGS[@]}" \
    "${ELASTIC_ARGS[@]}" \
    "${SWEEP_SELECTOR[@]}"

  # 5. copack_v2_elastic_unpaced: identical to copack_v2_elastic, EXCEPT --pacing-max-inflight 0
  #    for pure elastic RAM without admission pacing
  run_condition "copack_v2_elastic_unpaced" "coloc_v24" "$VLLM_COPACK_ELASTIC_CMD" "$OUT_CSV" \
    --priority \
    --pacing-max-inflight 0 \
    "${ELASTIC_ARGS[@]}" \
    "${SWEEP_SELECTOR[@]}"

  # 6. copack_v2_elastic_autopace: self-engaging engine-agnostic elastic pacing (starts in 0-gate
  #    bypass, engages on latency-ratio / queue-ratio / KV / preemption / timeout degradation,
  #    HIGH bypass + BATCH-first shedding, hysteresis disengage)
  run_condition "copack_v2_elastic_autopace" "coloc_v24" "$VLLM_COPACK_ELASTIC_CMD" "$OUT_CSV" \
    --priority \
    "${PACING_ARGS[@]}" \
    --pacing-auto-engage \
    "${ELASTIC_ARGS[@]}" \
    "${SWEEP_SELECTOR[@]}"
}

if [[ "$SWEEP_BLOCK" == "all" || "$SWEEP_BLOCK" == "closed" ]]; then
  echo ""
  echo "### BLOCK 1: CLOSED-WAVE DENSITY SWEEP (N_LIST=$N_LIST, deadline=${E2E_DEADLINE_S}s) ###"
  run_all_conditions "$CLOSED_CSV" --n-list "$N_LIST"
fi

if [[ "$SWEEP_BLOCK" == "all" || "$SWEEP_BLOCK" == "poisson" ]]; then
  echo ""
  echo "### BLOCK 2: OPEN-LOOP POISSON ARRIVAL-RATE SWEEP (RATE_LIST=$RATE_LIST, N=$POISSON_N, deadline=${E2E_DEADLINE_S}s) ###"
  run_all_conditions "$POISSON_CSV" --rate-list "$RATE_LIST" --n-agents "$POISSON_N"
fi

echo ""
echo "=== DGX SPARK ZERO-CONFOUNDER DENSITY SWEEP COMPLETE ==="
echo "Closed-wave CSV : $CLOSED_CSV"
echo "Poisson CSV     : $POISSON_CSV"
echo "Capacity summary: $SUMMARY_JSON"
