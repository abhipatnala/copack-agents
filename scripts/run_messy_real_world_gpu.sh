#!/usr/bin/env bash
# Randomized Messy Real-World Heterogeneous Stress Test.
#
# With no arguments this script runs the three stages of df43d56, one vLLM
# server per stage:
#   1. unscheduled    (no zero-swap sandbox freeze/thaw + LRU + FCFS) -> OOM baseline @ N=48
#   2. delta_lru_fcfs (delta runtime + teardown, LRU + FCFS, no I/O gate, FIFO admission)
#   3. coloc_v24      (delta runtime + teardown, auto_belady + priority, I/O gate, warm admission)
# Stages 2 and 3 differ in more than one factor, and one server serves two fleet
# sizes. Use --cells for an experiment: each cell names every factor, and every
# cell, fleet size and seed gets a fresh server.
#
# Order of work: read the arguments, check every one of them, let the harness
# check every run, and only then start, stop or delete anything. A dry run
# stops after the checks and prints what a real run would start.
#
# Randomized fleet mix (seed=42): ~45% Simple (2-3t, 1.5k->3.5k), ~35% Medium (4-6t, 4k->10k),
# ~15% Complex (8-12t, 10k->22k KV expansion!), ~5% Sleeper (3-5t, 15-26s IDLE pauses).
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/run_messy_real_world_gpu.sh [options]

  (no option)          The three stages of df43d56 (see the header of this file).
  --cells LIST         Comma-separated cells. A cell is <evict>.<sched>.<gate>.<admit>:
                         evict  lru | arc | none | a plugin mode such as auto_belady
                                (none: the server has no KV connector)
                         sched  fcfs | srpf | vft | aging | attained | vtc
                                (fcfs: the server's arrival order. Each other name is a key
                                of the priority helper; vft is its deadline key.)
                         gate   gate | nogate
                         admit  warm | fifo | none (none: a VM runtime, which applies no order)
                       Short names: default = auto_belady.vft.gate.warm
                                    kv1     = {lru,arc,auto_belady} x {fcfs,srpf,vft}, gate, warm
                                    kv2     = default with one factor changed at a time:
                                              nogate; fifo; none+fcfs; none+vft; and the
                                              stock bundle lru.fcfs.nogate.fifo
  --n-list LIST        Fleet sizes for --cells (default 48,96).
  --seeds LIST         Run seeds for --cells (default: COPACK_SEED, or 42).
  --sandbox-runtime R  Sandbox runtime for --cells: process (default), firecracker or mock.
  --salt-scope S       cache_salt for --cells: agent (default), repo or none.
  --trace-seed T       Workload seed for --cells (default: the run seed). With it, the
                       run seeds repeat one workload.
  --fleet-file F       Replay this fleet file in each --cells run. --n-list is then ignored.
  --fleet-sha HEX16    The workload_sha that the fleet file must have. Another file stops
                       the call before a server starts.
  --kv-cache-memory B  The GPU KV memory of the server in bytes, for --cells. The server
                       then starts with --kv-cache-memory=B in the place of its
                       --gpu-memory-utilization. The row holds B beside the size that the
                       server printed, and kv_memory_ok=0 when the two differ by more than 1%.
  --access-log-dir D   Give each --cells run its own COPACK_ACCESS_LOG file in D.
  --block N            The block of the experiment that these runs are in (1 or more).
                       It goes into cell_extra as block=N. Without it, COPACK_BLOCK is used.
  --health-wait-s N    Seconds to wait for the server (default 240).
  --dry-run            Make every check a real run makes before a server starts, then
                       print each server command line, its environment and each
                       harness command line. Start nothing, delete nothing.

A real run stops every vLLM server on the host and empties the KV folder, so
one experiment runs on a host at a time.

An option's value must not be empty and must not start with "-".

Environment: COPACK_SEED, COPACK_ENFORCE_EAGER (1, the default, passes
--enforce-eager to vllm serve; 0 leaves it out), COPACK_EXPERIMENT_ID, COPACK_HOST_CLASS,
COPACK_INSTANCE_TYPE, COPACK_GPU_CLASS, COPACK_PROVENANCE_FAKE,
COPACK_LEAK_PATTERNS_FILE (needed for a planned experiment id), COPACK_RAW_DIR
(default raw: server logs, console logs, policy statistics and refused rows go to
<COPACK_RAW_DIR>/runs/<experiment id>/, never under results/), COPACK_ACCESS_LOG,
COPACK_BLOCK, RUN_V24_ONLY, COPACK_KV_CHUNK_BYTES (the bytes of one chunk of the server's
CPU KV tier, default 14680064; each --cells run of a plugin level gets it, and the plugin
writes it into the access log). COPACK_ENFORCE_EAGER, COPACK_PROVENANCE_FAKE and RUN_V24_ONLY
take 0 or 1; unset or empty means the default.
EOF
}

die() {
  echo "$*" >&2
  echo "nothing was started and nothing was deleted" >&2
  exit 2
}

# check_flag NAME: an on-off switch from the environment is 0 or 1 when it is set.
check_flag() {
  local name="$1"
  local value="${!name:-}"
  # Unset or empty means the documented default.
  if [[ -n "$value" && "$value" != "0" && "$value" != "1" ]]; then
    die "$name must be 0 or 1 when it is set"
  fi
}

# ---- 1. Read the arguments. Nothing else happens here. ----
CELLS=""
N_LIST="48,96"
SEEDS=""
SANDBOX_RUNTIME="process"
SALT_SCOPE="agent"
TRACE_SEED=""
FLEET_FILE=""
FLEET_SHA=""
KV_CACHE_MEMORY=""
HEALTH_WAIT_S=240
ACCESS_LOG_DIR=""
BLOCK=""
DRY_RUN=0
CELLS_OPTION=""   # the first option that has a meaning only with --cells
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cells|--n-list|--seeds|--sandbox-runtime|--salt-scope|--trace-seed|--fleet-file|--fleet-sha|--access-log-dir|--kv-cache-memory|--block|--health-wait-s)
      # A lost value must not turn the next option (such as --dry-run) into a value.
      if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
        die "$1 needs a value that is not empty and does not start with '-'"
      fi
      case "$1" in
        --cells) CELLS="$2" ;;
        --n-list) N_LIST="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --seeds) SEEDS="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --sandbox-runtime) SANDBOX_RUNTIME="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --salt-scope) SALT_SCOPE="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --trace-seed) TRACE_SEED="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --fleet-file) FLEET_FILE="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --fleet-sha) FLEET_SHA="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --kv-cache-memory) KV_CACHE_MEMORY="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --access-log-dir) ACCESS_LOG_DIR="$2"; CELLS_OPTION="${CELLS_OPTION:-$1}" ;;
        --block) BLOCK="$2" ;;
        --health-wait-s) HEALTH_WAIT_S="$2" ;;
      esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

# ---- 2. Check every argument and every variable. ----
for v in COPACK_PROVENANCE_FAKE COPACK_ENFORCE_EAGER RUN_V24_ONLY; do
  check_flag "$v"
done
if [[ -z "$CELLS" && -n "$CELLS_OPTION" ]]; then
  die "$CELLS_OPTION has a meaning only with --cells"
fi
SEED="${COPACK_SEED:-42}"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  die "COPACK_SEED must be an integer of 0 or more"
fi
SEED_LIST="${SEEDS:-$SEED}"
if [[ ! "$SEED_LIST" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  die "bad --seeds '$SEED_LIST': expected integers of 0 or more with commas between them"
fi
if [[ ! "$N_LIST" =~ ^[1-9][0-9]{0,3}(,[1-9][0-9]{0,3})*$ ]]; then
  die "bad --n-list '$N_LIST': expected integers from 1 to 4095 with commas between them"
fi
for n in ${N_LIST//,/ }; do
  if (( n > 4095 )); then
    # 4095 is the size of the phase table.
    die "bad --n-list '$N_LIST': a fleet has at most 4095 agents"
  fi
done
case "$SANDBOX_RUNTIME" in
  process|firecracker|mock) ;;
  *) die "bad --sandbox-runtime '$SANDBOX_RUNTIME': expected process, firecracker or mock" ;;
esac
case "$SALT_SCOPE" in
  agent|repo|none) ;;
  *) die "bad --salt-scope '$SALT_SCOPE': expected agent, repo or none" ;;
esac
if [[ -n "$TRACE_SEED" && ! "$TRACE_SEED" =~ ^[0-9]+$ ]]; then
  die "bad --trace-seed '$TRACE_SEED': expected an integer of 0 or more"
fi
# The block: --block wins; if it is not given, COPACK_BLOCK; with neither, no block key.
if [[ -z "$BLOCK" ]]; then
  BLOCK="${COPACK_BLOCK:-}"
fi
if [[ -n "$BLOCK" && ! "$BLOCK" =~ ^[1-9][0-9]{0,8}$ ]]; then
  die "bad block '$BLOCK' (--block or COPACK_BLOCK): expected an integer of 1 or more"
fi
if [[ ! "$HEALTH_WAIT_S" =~ ^[1-9][0-9]{0,4}$ ]]; then
  die "bad --health-wait-s '$HEALTH_WAIT_S': expected an integer from 1 to 99999"
fi
# A cell list holds cell names and commas only. A new line or a space in it
# would hide the cells behind it from the check below.
if [[ -n "$CELLS" && ! "$CELLS" =~ ^[a-z0-9_.,]+$ ]]; then
  die "bad --cells: expected cell names with commas between them and nothing else"
fi
for v in "$FLEET_FILE" "$ACCESS_LOG_DIR"; do
  if [[ "$v" == *[[:cntrl:]]* ]]; then
    die "a file or folder name holds a control character"
  fi
done
# A run's files are named after its fleet file, so the file's name must be plain.
FLEET_TAG=""
if [[ -n "$FLEET_FILE" ]]; then
  FLEET_TAG="$(basename "$FLEET_FILE")"
  FLEET_TAG="${FLEET_TAG%.json}"
  if [[ ! "$FLEET_TAG" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    die "bad --fleet-file name '$FLEET_TAG': the files of a run are named after it; expected letters, digits, '_', '.' and '-'"
  fi
fi
if [[ -n "$FLEET_SHA" ]]; then
  if [[ -z "$FLEET_FILE" ]]; then
    die "--fleet-sha needs --fleet-file: it is the workload_sha that the file must have"
  fi
  if [[ ! "$FLEET_SHA" =~ ^[0-9a-f]{16}$ ]]; then
    die "bad --fleet-sha '$FLEET_SHA': expected 16 lower-case hex characters"
  fi
fi
if [[ -n "$KV_CACHE_MEMORY" && ! "$KV_CACHE_MEMORY" =~ ^[1-9][0-9]*$ ]]; then
  die "bad --kv-cache-memory '$KV_CACHE_MEMORY': expected a whole number of bytes above 0, with no unit"
fi
# The size of one chunk of the server's CPU KV tier, for the access log. It is
# set here once for every run of this call. The default is one block of 256
# tokens of the 7B model: 2 x 28 layers x 4 KV heads x 128 x 2 bytes for each token.
KV_CHUNK_BYTES="${COPACK_KV_CHUNK_BYTES:-14680064}"
if [[ ! "$KV_CHUNK_BYTES" =~ ^[1-9][0-9]*$ ]]; then
  die "COPACK_KV_CHUNK_BYTES must be a whole number of bytes above 0"
fi

export HF_HOME=/mnt/nvme/hf_cache
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTHONPATH="$(pwd)"
# One fixed string-hash seed for the server, the harness and their children.
# It is a guard, not a factor: no code may depend on hash() of a string.
export PYTHONHASHSEED=0
# One switch for --enforce-eager; the default 1 keeps the server line of df43d56.
export COPACK_ENFORCE_EAGER="${COPACK_ENFORCE_EAGER:-1}"
EAGER_FLAG=()
if [[ "$COPACK_ENFORCE_EAGER" == "1" ]]; then
  EAGER_FLAG=(--enforce-eager)
fi
# Labels for the results row come from the operator, never from the host.
export COPACK_EXPERIMENT_ID="${COPACK_EXPERIMENT_ID:-DRY}"
export COPACK_HOST_CLASS="${COPACK_HOST_CLASS:-unknown}"
export COPACK_INSTANCE_TYPE="${COPACK_INSTANCE_TYPE:-unknown}"
export COPACK_GPU_CLASS="${COPACK_GPU_CLASS:-none}"
if [[ ! "$COPACK_EXPERIMENT_ID" =~ ^(DRY|OLD|E[0-9][0-9][a-z]?)$ ]]; then
  die "COPACK_EXPERIMENT_ID must be DRY, OLD or E and two digits with an optional letter"
fi
# A planned experiment must run with the operator's extra leak patterns.
if [[ -z "${COPACK_LEAK_PATTERNS_FILE:-}" ]]; then
  if [[ "$COPACK_EXPERIMENT_ID" == E* ]]; then
    die "experiment id $COPACK_EXPERIMENT_ID needs COPACK_LEAK_PATTERNS_FILE; an empty file is valid"
  fi
  if [[ "$COPACK_EXPERIMENT_ID" == "DRY" || "$COPACK_EXPERIMENT_ID" == "OLD" ]]; then
    echo "warning: COPACK_LEAK_PATTERNS_FILE is not set; only the tracked patterns are checked" >&2
  fi
fi
# Raw logs are not results: they are not checked against the leak rule, so they
# go to their own folder, which is kept out of git.
export COPACK_RAW_DIR="${COPACK_RAW_DIR:-raw}"
# The harness's check refuses every raw folder that resolves to the root folder
# or lies in results/. The plain spelling of the root folder stops here already.
if [[ "$COPACK_RAW_DIR" =~ ^/+$ ]]; then
  die "COPACK_RAW_DIR must not be the root folder"
fi
# sudo drops the environment, so each variable goes on its command line.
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
# COPACK_FC_CONFIG is the overlay of a cell with --sandbox-runtime firecracker. COPACK_COMMIT
# and COPACK_PATCH_SHA name the commit of a tree with no .git. sudo drops all three otherwise.
for v in COPACK_PROVENANCE_FAKE COPACK_LEAK_PATTERNS_FILE COPACK_ACCESS_LOG COPACK_FC_CONFIG \
         COPACK_COMMIT COPACK_PATCH_SHA; do
  if [[ -n "${!v:-}" ]]; then
    COPACK_ENV+=("$v=${!v}")
  fi
done
# What a dry run prints of the server's environment: the variables this script sets.
DRY_ENV_FILTER='^(COLOC_|COPACK_|VLLM_|HF_HOME=|PYTHONPATH=|PYTHONHASHSEED=)'

KV_DIR=/mnt/nvme/coloc/kvcache
PHASE_MAP=/dev/shm/coloc_agent_phases.json
PHASE_SHM=/dev/shm/coloc_phase_table.shm
IO_GATE=/dev/shm/coloc_io_gate.shm
RESULTS_DIR="results/runs/$COPACK_EXPERIMENT_ID"
RAW_DIR="$COPACK_RAW_DIR/runs/$COPACK_EXPERIMENT_ID"
OUT_CSV="$RESULTS_DIR/messy_real_world_stress.csv"
HARNESS_PYTHON=/mnt/nvme/venv/bin/python3
# A dry run needs no sudo and no benchmark host: it uses the venv's Python if
# there is one, and the python3 of the PATH if not.
CHECK_PYTHON="$HARNESS_PYTHON"
if [[ ! -x "$CHECK_PYTHON" ]]; then
  CHECK_PYTHON=python3
fi

cleanup_vllm() {
  pkill -9 -f 'vllm serve' 2>/dev/null || true
  pkill -9 -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
  sudo rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
}

# Extra variables of one run, for the server and for the harness.
RUN_ENV=()
# 1 for a --cells run: the harness reads the eviction level back from the
# server's side, and the run starts files of its own.
READ_BACK=0
SERVER_STARTED_UTC="AT_SERVER_START"

# start_vllm MODEL CPU_BYTES EVICT_POL POLICY_MODE SCHED_POL STATS_OUT USE_SHM LABEL SERVER_LOG
# EVICT_POL "none" starts the server with prefix caching and no KV connector.
start_vllm() {
  local MODEL="$1"
  local CPU_BYTES="$2"
  local EVICT_POL="$3"
  local POLICY_MODE="$4"
  local SCHED_POL="$5"
  local STATS_OUT="$6"
  local USE_SHM="$7"
  local LABEL="$8"
  local SERVER_LOG="$9"

  if [[ "$DRY_RUN" != "1" ]]; then
    cleanup_vllm
    sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE" "$STATS_OUT"
  fi

  # The GPU memory of the server: a share of the device, or, with
  # --kv-cache-memory, the KV memory itself in bytes (in the share's place).
  local GPU_MEM_ARGS=(--gpu-memory-utilization "$GPU_MEM_UTIL")
  if [[ -n "$KV_CACHE_MEMORY" ]]; then
    GPU_MEM_ARGS=("--kv-cache-memory=$KV_CACHE_MEMORY")
  fi
  local SERVER_CMD=(
    vllm serve "$MODEL"
    --host 127.0.0.1 --port 8000
    --max-model-len 28672
    "${GPU_MEM_ARGS[@]}"
    --scheduling-policy "$SCHED_POL"
    --enable-prefix-caching
  )
  if [[ "$EVICT_POL" != "none" ]]; then
    local MOD_FIELD=""
    if [[ "$EVICT_POL" == "VLLMPhaseAwareCachePolicy" ]]; then
      MOD_FIELD='"cache_policy_module_path":"copack_agents.vllm_phase_policy",'
    fi
    local KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_BYTES},\"block_size\":256,\"eviction_policy\":\"${EVICT_POL}\",${MOD_FIELD}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"
    SERVER_CMD+=(--kv-transfer-config "$KV_CFG")
  fi
  SERVER_CMD+=(${EAGER_FLAG[@]+"${EAGER_FLAG[@]}"})

  local SHM_ENV=""
  if [[ "$USE_SHM" == "1" ]]; then
    SHM_ENV="$PHASE_SHM"
  fi
  local SERVER_ENV=(
    "COLOC_PHASE_MAP_PATH=$PHASE_MAP"
    "COLOC_PHASE_SHM_PATH=$SHM_ENV"
    "COLOC_POLICY_MODE=$POLICY_MODE"
    "COLOC_POLICY_STATS_OUT=$STATS_OUT"
    ${RUN_ENV[@]+"${RUN_ENV[@]}"}
  )

  echo "=== Starting LIVE vLLM ($EVICT_POL / $POLICY_MODE / $SCHED_POL / shm=$USE_SHM) ==="
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY %s server-argv:' "$LABEL"
    printf ' %q' "${SERVER_CMD[@]}"
    printf '\n'
    env "${SERVER_ENV[@]}" env | grep -E "$DRY_ENV_FILTER" | LC_ALL=C sort | while IFS= read -r line; do
      printf 'DRY %s server-env: %s\n' "$LABEL" "$line"
    done
    printf 'DRY %s server-log: %s\n' "$LABEL" "$SERVER_LOG"
    return 0
  fi
  # The time of this server's start. The harness takes the server's word on its
  # eviction level only from lines that are not older than this.
  SERVER_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ "$READ_BACK" == "1" ]]; then
    # A --cells run starts its own log: its name is new (see TAG), so nothing is appended.
    env "${SERVER_ENV[@]}" "${SERVER_CMD[@]}" > "$SERVER_LOG" 2>&1 &
  else
    env "${SERVER_ENV[@]}" "${SERVER_CMD[@]}" >> "$SERVER_LOG" 2>&1 &
  fi

  local deadline=$((SECONDS + HEALTH_WAIT_S))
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

# check_harness LABEL HARNESS_ARGS...
# The harness checks one run with its own --dry-run: the switches, the labels,
# the fleet file, the uncommitted change and the header of the results file.
check_harness() {
  local LABEL="$1"
  shift
  if [[ "$DRY_RUN" == "1" ]]; then
    local out
    if ! out="$(env "${COPACK_ENV[@]}" ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        "$CHECK_PYTHON" -m benchmarks.messy_real_world_stress "$@" --dry-run 2>&1)"; then
      printf '%s\n' "$out" >&2
      die "the harness refused run $LABEL"
    fi
    echo "DRY $LABEL harness-check: ok"
    return 0
  fi
  if ! sudo env "${COPACK_ENV[@]}" ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
      "$HARNESS_PYTHON" -u -m benchmarks.messy_real_world_stress "$@" --dry-run; then
    die "the harness refused run $LABEL"
  fi
}

# run_harness LABEL HARNESS_ARGS...
run_harness() {
  local LABEL="$1"
  shift
  local HARNESS_CMD=(
    sudo env "${COPACK_ENV[@]}" ${RUN_ENV[@]+"${RUN_ENV[@]}"}
    "$HARNESS_PYTHON" -u -m benchmarks.messy_real_world_stress "$@"
  )
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY %s harness-argv:' "$LABEL"
    printf ' %q' "${HARNESS_CMD[@]}"
    printf '\n'
    return 0
  fi
  # The console output is a raw log: it goes to the raw folder as well.
  "${HARNESS_CMD[@]}" 2>&1 | tee -a "$RAW_DIR/harness_${LABEL}.log"
}

# one_run LABEL EVICT_POL POLICY_MODE SCHED_POL STATS_NAME USE_SHM HARNESS_ARGS...
# In the check phase the harness checks the run. In the run phase the server
# starts and the harness runs (or, in a dry run, both lines are printed).
PHASE="check"
one_run() {
  local LABEL="$1" EVICT_POL="$2" POLICY_MODE="$3" SCHED_POL="$4" STATS_NAME="$5" USE_SHM="$6"
  shift 6
  if [[ "$PHASE" == "check" ]]; then
    check_harness "$LABEL" "$@"
    return 0
  fi
  start_vllm "$MODEL" "$CPU_KV_BYTES" "$EVICT_POL" "$POLICY_MODE" "$SCHED_POL" \
    "$RAW_DIR/$STATS_NAME" "$USE_SHM" "$LABEL" "$RAW_DIR/vllm_server_${LABEL}.log"
  if [[ "$READ_BACK" == "1" ]]; then
    # A --cells run tells the harness when its server started. A dry run starts
    # no server and prints the fixed word in the time's place.
    run_harness "$LABEL" "$@" --server-started-utc "$SERVER_STARTED_UTC"
  else
    run_harness "$LABEL" "$@"
  fi
}

MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV + 3.0 GiB Sandbox Cap = 6.0 GiB strict shared RAM!
CPU_KV_GB=3.0
GPU_MEM_UTIL=0.86
SB_CAP_MB=3072
# Factors of every cell that the harness cannot see; they go into cell_extra.
# The server's GPU memory is a factor of the cell: the share of the device, or
# the KV memory in bytes when --kv-cache-memory takes the share's place.
GPU_MEM_EXTRA="gpu_mem_util=$GPU_MEM_UTIL"
if [[ -n "$KV_CACHE_MEMORY" ]]; then
  GPU_MEM_EXTRA="kv_cache_memory=$KV_CACHE_MEMORY"
fi
SERVER_EXTRA=(--cell-extra "cpu_kv_gb=$CPU_KV_GB" --cell-extra "$GPU_MEM_EXTRA")
BLOCK_EXTRA=()
if [[ -n "$BLOCK" ]]; then
  BLOCK_EXTRA=(--cell-extra "block=$BLOCK")
fi

CELL_LIST=()
N_ARR=()
SEED_ARR=()
if [[ -n "$CELLS" ]]; then
  CELLS="${CELLS//default/auto_belady.vft.gate.warm}"
  CELLS="${CELLS//kv1/lru.fcfs.gate.warm,lru.srpf.gate.warm,lru.vft.gate.warm,arc.fcfs.gate.warm,arc.srpf.gate.warm,arc.vft.gate.warm,auto_belady.fcfs.gate.warm,auto_belady.srpf.gate.warm,auto_belady.vft.gate.warm}"
  CELLS="${CELLS//kv2/auto_belady.vft.nogate.warm,auto_belady.vft.gate.fifo,none.fcfs.gate.warm,none.vft.gate.warm,lru.fcfs.nogate.fifo}"
  IFS=',' read -r -a CELL_LIST <<< "$CELLS"
  IFS=',' read -r -a N_ARR <<< "$N_LIST"
  IFS=',' read -r -a SEED_ARR <<< "$SEED_LIST"
  if [[ -n "$FLEET_FILE" ]]; then
    # The fleet size is the file's: one run per cell and seed.
    N_ARR=("file")
  fi
  if [[ ${#CELL_LIST[@]} -eq 0 ]]; then
    die "--cells holds no cell"
  fi
  for CELL in "${CELL_LIST[@]}"; do
    if [[ ! "$CELL" =~ ^[a-z0-9_]+\.(fcfs|srpf|vft|aging|attained|vtc)\.(gate|nogate)\.(warm|fifo|none)$ ]]; then
      die "bad cell '$CELL': expected <evict>.<fcfs|srpf|vft|aging|attained|vtc>.<gate|nogate>.<warm|fifo|none>"
    fi
  done
fi

# all_runs: every run of this call, in order. It runs once to check and once to run.
all_runs() {
  if [[ -z "$CELLS" ]]; then
    # ---- The three stages of df43d56. Rows are appended; no results file is deleted. ----
    RUN_ENV=()
    if [[ "${RUN_V24_ONLY:-0}" != "1" ]]; then
      # 1. Baseline A: unscheduled (no sandbox freezing, LRU + FCFS) on randomized messy N=48 -> OOM wall
      one_run "unscheduled" "lru" "high_queue" "fcfs" "stats_messy_unsched.json" "0" \
        --model "$MODEL" --mode unscheduled --salt-scope agent \
        --n-list "48" --seed "$SEED" --sandbox-ram-mb "$SB_CAP_MB" \
        "${SERVER_EXTRA[@]}" ${BLOCK_EXTRA[@]+"${BLOCK_EXTRA[@]}"} --out-csv "$OUT_CSV"

      # 2. Baseline B: identical delta-checkpoint + destroy runtime,
      #    but LRU + FCFS (no auto_belady, no priority, no I/O gate, FIFO admission)
      one_run "delta_lru_fcfs" "lru" "high_queue" "fcfs" "stats_messy_ctrl.json" "0" \
        --model "$MODEL" --mode delta_lru_fcfs --salt-scope agent \
        --n-list "48,96" --seed "$SEED" --sandbox-ram-mb "$SB_CAP_MB" \
        "${SERVER_EXTRA[@]}" ${BLOCK_EXTRA[@]+"${BLOCK_EXTRA[@]}"} --out-csv "$OUT_CSV"
    fi

    # 3. coloc_v24 (identical delta + destroy runtime + auto_belady + priority + gate + warm admission)
    one_run "coloc_v24" "VLLMPhaseAwareCachePolicy" "auto_belady" "priority" "stats_messy_v24.json" "1" \
      --model "$MODEL" --mode coloc_v24 --priority --salt-scope agent \
      --n-list "48,96,160" --seed "$SEED" --sandbox-ram-mb "$SB_CAP_MB" \
      "${SERVER_EXTRA[@]}" ${BLOCK_EXTRA[@]+"${BLOCK_EXTRA[@]}"} --out-csv "$OUT_CSV"
    if [[ "$PHASE" == "run" && "$DRY_RUN" != "1" ]]; then
      cat "$RAW_DIR/stats_messy_v24.json" 2>/dev/null || true
    fi
    return 0
  fi

  # ---- One-factor cells: a fresh server for every cell, fleet size and seed. ----
  local S N CELL EVICT SCHED GATE ADMIT TAG EVICT_POL POLICY_MODE USE_SHM SCHED_POL GATE_FLAG GATE_STATE
  local CELL_EXTRA HARNESS_ARGS
  for S in "${SEED_ARR[@]}"; do
    for N in "${N_ARR[@]}"; do
      for CELL in "${CELL_LIST[@]}"; do
        IFS='.' read -r EVICT SCHED GATE ADMIT <<< "$CELL"
        # The name of a run's files: the cell, the workload and the seed. With a
        # fleet file the workload is the file's own name, so two fleet files of
        # one seed (48 and 96 agents) never share a file name.
        TAG="${CELL}_n${N}_s${S}"
        if [[ -n "$FLEET_FILE" ]]; then
          TAG="${CELL}_${FLEET_TAG}_s${S}"
        fi
        # A run never writes into a file of an earlier run. If a file of this
        # name is there, the run takes the next free name: <name>.r2, .r3, ...
        RUN_NO=1
        BASE_TAG="$TAG"
        while [[ -e "$RAW_DIR/vllm_server_${TAG}.log" || -e "$RAW_DIR/harness_${TAG}.log" \
              || -e "$RAW_DIR/stats_messy_${TAG}.json" \
              || ( -n "$ACCESS_LOG_DIR" && ( -e "$ACCESS_LOG_DIR/access_${TAG}.jsonl" \
                   || -e "$ACCESS_LOG_DIR/access_${TAG}.jsonl.aux.jsonl" ) ) ]]; do
          RUN_NO=$((RUN_NO + 1))
          TAG="${BASE_TAG}.r${RUN_NO}"
        done
        case "$EVICT" in
          lru|arc) EVICT_POL="$EVICT"; POLICY_MODE="high_queue"; USE_SHM=0 ;;
          none) EVICT_POL="none"; POLICY_MODE="high_queue"; USE_SHM=0 ;;
          *) EVICT_POL="VLLMPhaseAwareCachePolicy"; POLICY_MODE="$EVICT"; USE_SHM=1 ;;
        esac
        SCHED_POL="priority"
        if [[ "$SCHED" == "fcfs" ]]; then
          SCHED_POL="fcfs"
        fi
        GATE_FLAG="--io-gate"
        GATE_STATE="on"
        if [[ "$GATE" == "nogate" ]]; then
          GATE_FLAG="--no-io-gate"
          GATE_STATE="off"
        fi
        RUN_ENV=()
        if [[ -n "$ACCESS_LOG_DIR" ]]; then
          RUN_ENV=("COPACK_ACCESS_LOG=$ACCESS_LOG_DIR/access_${TAG}.jsonl")
        fi
        if [[ -n "$ACCESS_LOG_DIR" || -n "${COPACK_ACCESS_LOG:-}" ]]; then
          # A run with an access log names the size of a chunk. The plugin
          # writes it into the log's first line. It is one value for every cell.
          RUN_ENV+=("COPACK_KV_CHUNK_BYTES=$KV_CHUNK_BYTES")
        fi
        # Without a KV connector there is no CPU KV tier to describe.
        CELL_EXTRA=("${SERVER_EXTRA[@]}")
        if [[ "$EVICT" == "none" ]]; then
          CELL_EXTRA=(--cell-extra "$GPU_MEM_EXTRA")
        fi
        HARNESS_ARGS=(
          --model "$MODEL" --mode delta
          --evict "$EVICT" --sched "$SCHED" "$GATE_FLAG" --io-gate-path "$IO_GATE" --admit-order "$ADMIT"
          --salt-scope "$SALT_SCOPE"
          --seed "$S" --sandbox-ram-mb "$SB_CAP_MB"
          "${CELL_EXTRA[@]}" ${BLOCK_EXTRA[@]+"${BLOCK_EXTRA[@]}"} --out-csv "$OUT_CSV"
        )
        # The harness reads a stock eviction level back from the server's own log.
        HARNESS_ARGS+=(--server-log "$RAW_DIR/vllm_server_${TAG}.log")
        READ_BACK=1
        if [[ -n "$KV_CACHE_MEMORY" ]]; then
          # The size that was asked for. The harness reads the server's own size from its log.
          HARNESS_ARGS+=(--kv-cache-memory "$KV_CACHE_MEMORY")
        fi
        if [[ -n "$FLEET_FILE" ]]; then
          HARNESS_ARGS+=(--fleet-file "$FLEET_FILE")
          if [[ -n "$FLEET_SHA" ]]; then
            HARNESS_ARGS+=(--workload-sha "$FLEET_SHA")
          fi
        else
          HARNESS_ARGS+=(--n-list "$N")
        fi
        if [[ -n "$TRACE_SEED" ]]; then
          HARNESS_ARGS+=(--trace-seed "$TRACE_SEED")
        fi
        # The default runtime adds no argument, so the line stays that of a process run.
        if [[ "$SANDBOX_RUNTIME" != "process" ]]; then
          HARNESS_ARGS+=(--sandbox-runtime "$SANDBOX_RUNTIME")
        fi
        if [[ "$PHASE" == "run" && "$DRY_RUN" == "1" ]]; then
          echo "DRY $TAG cell: evict=$EVICT sched=$SCHED io_gate=$GATE admit_order=$ADMIT fleet_n=$N seed=$S"
          echo "DRY $TAG io-gate: state=$GATE_STATE path=$IO_GATE"
        fi
        one_run "$TAG" "$EVICT_POL" "$POLICY_MODE" "$SCHED_POL" "stats_messy_${TAG}.json" "$USE_SHM" \
          "${HARNESS_ARGS[@]}"
      done
    done
  done
}

# ---- 3. The harness checks every run. Still nothing is started or deleted. ----
PHASE="check"
all_runs

# ---- 4. Run. Only a real run goes past this line with side effects. ----
PHASE="run"
if [[ "$DRY_RUN" != "1" ]]; then
  source /mnt/nvme/venv/bin/activate
  mkdir -p "$KV_DIR" "$RESULTS_DIR" "$RAW_DIR"
  if [[ -n "$ACCESS_LOG_DIR" ]]; then
    # The plugin opens its access log and makes no folder. Without the folder
    # the first plugin cell of a call does not start.
    mkdir -p "$ACCESS_LOG_DIR"
  fi
  # The exit trap stops vLLM and empties the KV folder, so it is set only here,
  # after every argument, every cell and every run has passed its check.
  trap cleanup_vllm EXIT
fi
all_runs
echo ""
echo "=== MESSY REAL-WORLD PURE-SCHEDULER STRESS TEST COMPLETE ==="
