#!/usr/bin/env bash
# Pathfinder for the firecracker sandbox runtime of the fleet harness:
# microVM sandboxes and a real vLLM server on ONE host, in ONE parent cgroup.
#
# Usage, from the repository root on a host with KVM and a GPU:
#   scripts/run_fc_colo_pathfinder.sh [firecracker|mock] [N_LIST] [MODEL]
# Defaults: firecracker, "8,32", Qwen/Qwen2.5-Coder-7B-Instruct.
#   N=8 fits the 3 GiB sandbox cap. N=32 does not, so sandboxes must freeze and thaw.
#   "mock" runs the same path with FCCoordinator's mock, on a host without KVM.
#
# Before the first run: scripts/setup_kvm_vm.sh (Firecracker, kernel), the venv and
# repositories of scripts/setup_real_agents_gpu.sh, `make bin/merge_diff bin/uffd_daemon`,
# and `sudo scripts/build_agent_rootfs.sh` (the guest image).
#
# Order of a run:
#   1. Every check that can stop a cell, BEFORE the LLM server starts.
#   2. For each fleet size: a new parent cgroup, the server started inside its
#      child cgroup, a check that every server process is inside, the fleet, and
#      the removal of what this size made. The parent lives for one fleet size,
#      because its memory.peak covers its whole life.
#   3. The verdict.
# A leftover of another run stops the script in part 1, and the script removes
# none of it: a parent cgroup with this name, a firecracker process, a diff
# slot, an offload file of a vLLM server, a file in the KV folder, or a server
# that answers the health URL. Nothing is made, stopped or removed before
# every check has passed.
# What it removes after that is what this run made. By the names that the
# harness records: sandbox cgroups, diff slots and work folders. Through its
# own cgroup: its server. By a fixed name: the offload files and the KV folder
# (part 1 has shown that they held nothing), and the three phase files in
# /dev/shm, which the harness makes new for each run. It ends no process by name.
# What it changes on the host and does not put back: it turns the memory controller
# on at the cgroup root (+memory in /sys/fs/cgroup/cgroup.subtree_control), and the
# controller stays on after the run. The cgroup writes, the harness, the host guard
# and the removals run through sudo.
#
# Switches (all optional):
#   COPACK_SEED            run seed, default 42
#   COPACK_ENFORCE_EAGER   1 (default) starts vLLM with --enforce-eager, 0 without
#   COPACK_EXPERIMENT_ID   experiment id of the result rows, default DRY
#   COPACK_BLOCK           launch number of the machine within the experiment
#   COPACK_HOST_CLASS, COPACK_INSTANCE_TYPE, COPACK_GPU_CLASS   host labels of the rows
#   COPACK_PARENT_CGROUP   parent cgroup of the sandboxes and the server, default copack_colo
#   COPACK_FC_CONFIG       JSON overlay on the FCCoordinator configuration of the cell
#   COPACK_RAW_DIR         folder of the raw logs, default raw (never inside results/)
#   COPACK_VLLM_VERSION    the vLLM version that the run must have, default 0.35.0
#   COPACK_DRY_RUN         1 makes every check of part 1 and then prints each command of
#                          parts 2 and 3, and makes none of them. It prints the
#                          pathfinder's own cell, so it refuses a switch of a cell
# Switches of one cell, for the one-host run script (scripts/run_one_host.py).
# Each default is the value of the pathfinder's own cell:
#   COPACK_SB_CAP_MB        the sandbox budget in MiB, default 3072
#   COPACK_CPU_KV_BYTES     the CPU KV tier of the server in bytes, default 3221225472
#   COPACK_KV_CACHE_MEMORY  the GPU KV memory of the server in bytes. Set, the server
#                           starts with --kv-cache-memory=<bytes> in place of
#                           --gpu-memory-utilization 0.86, and its log line
#                           "Available KV cache memory" must be that value within 1%
#   COPACK_MODE             the harness mode, default coloc_v24
#   COPACK_EVICT            the policy level of the server and of the row, default
#                           auto_belady. lru is the server's own LRU, with no policy module
#   COPACK_SCHED            priority (default) or fcfs, for the server and the harness
#   COPACK_HARNESS          real (default): the real-agent harness. replay: the
#                           fleet harness (benchmarks.messy_real_world_stress) in the same
#                           runtime, after the same checks. Then COPACK_MODE is delta by
#                           default, the cell's sandbox mode comes from COPACK_FC_CONFIG,
#                           and the script gives no pathfinder verdict
#   COPACK_FLEET_FILE       with replay: the fleet file of the cell. Without it the fleet
#                           harness makes its own fleet of each size
#   COPACK_IO_GATE          1 (default) or 0. 0 is for replay only: the real-agent harness
#                           has no option that turns the gate off
#   COPACK_HARNESS_EXTRA    more harness options, words with a space between them
#   COPACK_RUN_TAG          the tag in every file name of this run, default the start time
#   COPACK_VERDICT          1 (default) ends with the pathfinder's verdict, 0 without it
#   COPACK_CHECKS_ONLY      1 runs part 1 (every check) and ends. It makes nothing
#   COPACK_PRINT_ONLY       1 prints every cgroup write and every command of parts 2
#                           and 3 with the cell's switches, and does none of them. No
#                           check runs, nothing starts. Not with COPACK_DRY_RUN=1
# Rows go to results/runs/<COPACK_EXPERIMENT_ID>/. The server log, the console
# output and the run record go to <COPACK_RAW_DIR>/runs/<COPACK_EXPERIMENT_ID>/.
# Beside them, for each fleet size: fleet_<tag>_n<N>.start and .stop (the fleet's
# time window), gate_<tag>_n<N>.json (the gate's numbers, read-only samples) and,
# with COPACK_KV_CACHE_MEMORY, kv_memory_<tag>_n<N>.txt (the GiB of the log line).
# The last lines say `PATHFINDER: PASS` or `PATHFINDER: FAIL`.
set -euo pipefail

RUNTIME="${1:-firecracker}"
N_LIST="${2:-8,32}"
MODEL="${3:-Qwen/Qwen2.5-Coder-7B-Instruct}"

# Every fleet size is a whole number of 1 or more. An empty or odd item must not reach a server.
if [[ ! "$N_LIST" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
  echo "The fleet sizes '$N_LIST' must be whole numbers of 1 or more with a comma between them (as 8,32)." >&2
  exit 2
fi

# The switches of one cell. A value of the wrong form must not reach a server.
SB_CAP_MB="${COPACK_SB_CAP_MB:-3072}"
CPU_TIER="${COPACK_CPU_KV_BYTES:-3221225472}"
# The size of one chunk of the server's CPU KV tier, for the access log. The policy plugin does
# not start with COPACK_ACCESS_LOG set and no size. The default is the fleet run script's: one
# block of 256 tokens of the 7B model (2 x 28 layers x 4 KV heads x 128 x 2 bytes for each token).
KV_CHUNK="${COPACK_KV_CHUNK_BYTES:-14680064}"
KV_MEM="${COPACK_KV_CACHE_MEMORY:-}"
# One switch picks the harness. real is the real-agent harness.
HARNESS_KIND="${COPACK_HARNESS:-real}"
FLEET_FILE="${COPACK_FLEET_FILE:-}"
GATE_ON="${COPACK_IO_GATE:-1}"
if [[ "$HARNESS_KIND" != "real" && "$HARNESS_KIND" != "replay" ]]; then
  echo "COPACK_HARNESS must be real or replay, got '$HARNESS_KIND'" >&2
  exit 2
fi
if [[ "$GATE_ON" != "0" && "$GATE_ON" != "1" ]]; then
  echo "COPACK_IO_GATE must be 0 or 1, got '$GATE_ON'" >&2
  exit 2
fi
if [[ "$HARNESS_KIND" == "real" && ( "$GATE_ON" == "0" || -n "$FLEET_FILE" ) ]]; then
  echo "COPACK_IO_GATE=0 and COPACK_FLEET_FILE are for COPACK_HARNESS=replay: the real-agent harness has no such option" >&2
  exit 2
fi
DEFAULT_MODE=coloc_v24
if [[ "$HARNESS_KIND" == "replay" ]]; then
  DEFAULT_MODE=delta
fi
MODE="${COPACK_MODE:-$DEFAULT_MODE}"
EVICT="${COPACK_EVICT:-auto_belady}"
SCHED="${COPACK_SCHED:-priority}"
HARNESS_EXTRA="${COPACK_HARNESS_EXTRA:-}"
VERDICT="${COPACK_VERDICT:-1}"
CHECKS_ONLY="${COPACK_CHECKS_ONLY:-0}"
PRINT="${COPACK_PRINT_ONLY:-0}"
# Name and value with a space between them. The test of the dry run
# (tests/test_harness_fc_seams.py, TestScriptDryRun) takes the script from the first line that sets the tier, so no line before that one has the tier's name and "=".
for pair in "COPACK_SB_CAP_MB $SB_CAP_MB" "COPACK_CPU_KV_BYTES $CPU_TIER" "COPACK_KV_CACHE_MEMORY ${KV_MEM:-1}" \
            "COPACK_KV_CHUNK_BYTES $KV_CHUNK"; do
  if [[ ! "${pair#* }" =~ ^[1-9][0-9]*$ ]]; then
    echo "${pair%% *} must be a whole number of 1 or more, got '${pair#* }'" >&2
    exit 2
  fi
done
for pair in "COPACK_VERDICT $VERDICT" "COPACK_CHECKS_ONLY $CHECKS_ONLY" "COPACK_PRINT_ONLY $PRINT"; do
  if [[ "${pair#* }" != "0" && "${pair#* }" != "1" ]]; then
    echo "${pair%% *} must be 0 or 1, got '${pair#* }'" >&2
    exit 2
  fi
done
if [[ ! "$MODE" =~ ^[a-z0-9_]+$ || ! "$EVICT" =~ ^[a-z0-9_]+$ ]]; then
  echo "COPACK_MODE and COPACK_EVICT are names of small letters, digits and _, got '$MODE' and '$EVICT'" >&2
  exit 2
fi
if [[ "$SCHED" != "priority" && "$SCHED" != "fcfs" ]]; then
  echo "COPACK_SCHED must be priority or fcfs, got '$SCHED'" >&2
  exit 2
fi
# The GPU KV memory: the server's flag in place of the memory share.
GPU_MEM_ARGS="--gpu-memory-utilization 0.86"
if [[ -n "$KV_MEM" ]]; then
  GPU_MEM_ARGS="--kv-cache-memory=$KV_MEM"
fi

# COPACK_DRY_RUN=1 is the dry run with the checks: it makes the checks and prints the commands of
# the pathfinder's own cell. Its lines name auto_belady, priority and the memory share, so with
# a switch of a cell they would not be the cell's commands.
if [[ "${COPACK_DRY_RUN:-0}" == "1" ]]; then
  if [[ "$PRINT" == "1" || "$HARNESS_KIND" != "real" || "$EVICT" != "auto_belady" || "$SCHED" != "priority" \
        || -n "$KV_MEM" || "$CPU_TIER" != "3221225472" ]]; then
    echo "COPACK_DRY_RUN=1 prints the pathfinder's own cell. For a cell with COPACK_HARNESS, COPACK_EVICT, COPACK_SCHED, COPACK_KV_CACHE_MEMORY or COPACK_CPU_KV_BYTES, give COPACK_PRINT_ONLY=1 alone" >&2
    exit 2
  fi
fi

# A print reads no file of the host, so it needs no environment of the host.
[[ "$PRINT" == "1" ]] || source /mnt/nvme/venv/bin/activate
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
export COPACK_PARENT_CGROUP="${COPACK_PARENT_CGROUP:-copack_colo}"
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
  "COPACK_PARENT_CGROUP=$COPACK_PARENT_CGROUP"
  "COPACK_RAW_DIR=$COPACK_RAW_DIR"
)
# COPACK_COMMIT and COPACK_PATCH_SHA: a kit's tree has no .git, and its manifest gives the commit
# in these two. Without them the harness under sudo finds no commit and stops in its checks.
for name in COPACK_PROVENANCE_FAKE COPACK_LEAK_PATTERNS_FILE COPACK_ACCESS_LOG COPACK_FC_CONFIG COPACK_BLOCK \
            COPACK_COMMIT COPACK_PATCH_SHA; do
  if [[ -n "${!name:-}" ]]; then
    COPACK_ENV+=("$name=${!name}")
  fi
done

KV_DIR=/mnt/nvme/coloc/kvcache
WORK_DIR=/mnt/nvme/coloc_real_stress
if [[ "$HARNESS_KIND" == "replay" ]]; then
  WORK_DIR=/mnt/nvme/coloc_messy_stress
fi
PHASE_MAP=/dev/shm/coloc_agent_phases.json
PHASE_SHM=/dev/shm/coloc_phase_table.shm
IO_GATE=/dev/shm/coloc_io_gate.shm
PY=/mnt/nvme/venv/bin/python3
OUT_DIR="results/runs/${COPACK_EXPERIMENT_ID}"
RAW_DIR="$COPACK_RAW_DIR/runs/${COPACK_EXPERIMENT_ID}"
STAMP="${COPACK_RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$STAMP" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "COPACK_RUN_TAG is a part of file names: letters, digits, '_', '.' and '-' only, got '$STAMP'" >&2
  exit 2
fi
OUT_CSV="$OUT_DIR/real_agent_fc_pathfinder_${RUNTIME}_${STAMP}.csv"
if [[ "$HARNESS_KIND" == "replay" ]]; then
  OUT_CSV="$OUT_DIR/fleet_fc_lane_${RUNTIME}_${STAMP}.csv"
fi
STATS_OUT="$RAW_DIR/stats_fc_pathfinder_${RUNTIME}_${STAMP}.json"
VM_PROCS="$RAW_DIR/firecracker_procs_${STAMP}.txt"
RUN_RECORD="$RAW_DIR/run-record_${STAMP}.txt"
CG="/sys/fs/cgroup/$COPACK_PARENT_CGROUP"

GUARD=(sudo env "${COPACK_ENV[@]}" "$PY" -m benchmarks.fc_host_guard)
HARNESS=(sudo env "${COPACK_ENV[@]}" "$PY" -u -m benchmarks.real_agent_stress
  --model "$MODEL" --mode "$MODE" --no-active-gate --salt-scope agent
  --sandbox-runtime "$RUNTIME"
  --seed "$SEED" --evict "$EVICT"
  --turns 3 --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 1.5
  --max-step-s 1800 --max-ttft-p95-ms 90000
  --work-dir "$WORK_DIR" --run-record "$RUN_RECORD"
  --out-csv "$OUT_CSV")
if [[ "$SCHED" == "priority" ]]; then
  HARNESS+=(--priority)
fi
# The replay: the fleet harness in the same runtime. Mode delta bundles nothing, so the
# four switches of the cell are all given. The fleet harness writes the same run record
# as the real-agent harness, so the clean-up after a killed fleet run is the same line.
if [[ "$HARNESS_KIND" == "replay" ]]; then
  FLEET_SCHED=fcfs
  if [[ "$SCHED" == "priority" ]]; then
    FLEET_SCHED=vft
  fi
  GATE_FLAG=--io-gate
  if [[ "$GATE_ON" == "0" ]]; then
    GATE_FLAG=--no-io-gate
  fi
  HARNESS=(sudo env "${COPACK_ENV[@]}" "$PY" -u -m benchmarks.messy_real_world_stress
    --model "$MODEL" --mode "$MODE" --salt-scope agent
    --sandbox-runtime "$RUNTIME"
    --seed "$SEED" --evict "$EVICT" --sched "$FLEET_SCHED" "$GATE_FLAG" --admit-order none
    --sandbox-ram-mb "$SB_CAP_MB"
    --work-dir "$WORK_DIR" --run-record "$RUN_RECORD"
    --out-csv "$OUT_CSV")
  if [[ -n "$FLEET_FILE" ]]; then
    HARNESS+=(--fleet-file "$FLEET_FILE")
  fi
fi
# The words of COPACK_HARNESS_EXTRA are options of the harness, one word each.
read -r -a EXTRA_WORDS <<< "$HARNESS_EXTRA"
HARNESS+=(${EXTRA_WORDS[@]+"${EXTRA_WORDS[@]}"})

# In a dry run a step is printed and not done.
show() {
  printf 'DRY command:'
  printf ' %q' "$@"
  printf '\n'
}

# --- 1. Every check that can stop a cell. No server runs yet, so a refusal costs no run. ---
# The lines of part 1 are not indented, although they are inside this test of COPACK_PRINT_ONLY.
if [[ "$PRINT" != "1" ]]; then
if [[ "$RUNTIME" == "firecracker" ]]; then
  [[ -e /dev/kvm ]] || { echo "No /dev/kvm on this host: the firecracker runtime cannot run here." >&2; exit 1; }
  for f in /usr/local/bin/firecracker /mnt/nvme/coloc/assets/vmlinux /mnt/nvme/coloc/assets/rootfs_agent.ext4 bin/uffd_daemon bin/merge_diff; do
    [[ -e "$f" ]] || { echo "Missing $f (see the header of this script)." >&2; exit 1; }
  done
  /usr/local/bin/firecracker --version | head -n 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# The scripts depend on the connector names of one vLLM version.
WANT_VLLM="${COPACK_VLLM_VERSION:-0.35.0}"
HAVE_VLLM="$("$PY" -c 'import vllm; print(vllm.__version__)')"
echo "vLLM version: $HAVE_VLLM"
if [[ "$HAVE_VLLM" != "$WANT_VLLM" ]]; then
  echo "vLLM is $HAVE_VLLM, and the run needs $WANT_VLLM (COPACK_VLLM_VERSION). Install that version." >&2
  exit 1
fi
# cgroup v2, no firecracker process and no diff slot of a killed run or of another run.
"${GUARD[@]}" host-check
# A leftover of another run stops this one. This run removes none of it. So the
# lines below that remove by a fixed name meet only this run's own files.
CLEANUP_HINT="sudo env PYTHONPATH=\"$(pwd)\" $PY -m benchmarks.fc_host_guard cleanup --record <its run-record file in $RAW_DIR> --parent $COPACK_PARENT_CGROUP --work-root $WORK_DIR"
if compgen -G '/dev/shm/vllm_offload_*.mmap*' >/dev/null; then
  echo "An offload file /dev/shm/vllm_offload_*.mmap* exists: another vLLM server runs here, or a killed run left the file. This run does not remove it. Stopping." >&2
  exit 1
fi
if [[ -d "$KV_DIR" && -n "$(find "$KV_DIR" -mindepth 1 -type f -print -quit 2>/dev/null)" ]]; then
  echo "The KV folder $KV_DIR holds a file: another run uses the folder, or a killed run left the file. This run does not remove it. Stopping." >&2
  exit 1
fi
if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "A server already answers at http://127.0.0.1:8000/health. It is not this run's server. Stopping." >&2
  exit 1
fi
# A parent cgroup that exists is another run's, or a killed run left it. It would give this run its old peak.
if [[ -d "$CG" ]]; then
  echo "The parent cgroup $COPACK_PARENT_CGROUP exists already: another run uses it, or a killed run left it. This run does not remove it. Stopping." >&2
  echo "Remove that run with its own record, from this folder:" >&2
  echo "  $CLEANUP_HINT" >&2
  exit 1
fi
# The harness's own checks: on-off variables, experiment id and pattern file,
# overlay, socket path length, the folders, the pytest program, header of the
# results file, commit, host labels.
# The fleet harness of the replay has the same option: its labels, its results file, its
# fleet file, the VM runtime, the overlay and its sandbox mode. It makes nothing.
"${HARNESS[@]}" --n-list "$N_LIST" --preflight
else
  echo "DRY RUN of the pathfinder: no check runs, and nothing is made, started or stopped."
  echo "DRY checks of part 1, in order: /dev/kvm and the files of the firecracker runtime; the GPU; the vLLM"
  echo "DRY   version; the host check (cgroup v2, no firecracker process, no diff slot); no offload file; no"
  echo "DRY   file in the KV folder; no server at the health URL; no parent cgroup $COPACK_PARENT_CGROUP; then:"
  show "${HARNESS[@]}" --n-list "$N_LIST" --preflight
fi
if [[ "$CHECKS_ONLY" == "1" ]]; then
  [[ "$PRINT" == "1" ]] || echo "CHECKS OK: every check of part 1 has passed, and nothing was made, started or stopped."
  exit 0
fi

CPU_KV_BYTES=3221225472  # 3.0 GiB CPU KV tier + 3.0 GiB sandbox cap
KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_KV_BYTES},\"block_size\":256,\"eviction_policy\":\"VLLMPhaseAwareCachePolicy\",\"cache_policy_module_path\":\"copack_agents.vllm_phase_policy\",\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"

# --- dry run ---
# COPACK_DRY_RUN=1: every check above has run. This part prints each command that a real run
# makes after the checks, in the order of the run, and makes none of them.
case "${COPACK_DRY_RUN:-0}" in
  0) ;;
  1)
    dry() { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; }
    dry mkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"
    echo "DRY: from here the console output also goes to $RAW_DIR/console_fc_pathfinder_${RUNTIME}_${STAMP}.log"
    dry sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE"
    dry rm -rf "$KV_DIR/*"
    IFS=',' read -r -a DRY_SIZES <<< "$N_LIST"
    for N in "${DRY_SIZES[@]}"; do
      echo "DRY: --- fleet size N=$N ---"
      dry sudo tee /sys/fs/cgroup/cgroup.subtree_control '<<<' +memory
      dry sudo mkdir "${CG}"
      dry sudo tee "${CG}/cgroup.subtree_control" '<<<' +memory
      dry sudo mkdir "${CG}/llm"
      echo "DRY: the server's shell writes its own process id to $CG/llm/cgroup.procs and then becomes the server"
      # $EAGER_FLAG is unquoted on purpose: an empty value adds no argument.
      dry env "COLOC_PHASE_MAP_PATH=$PHASE_MAP" "COLOC_PHASE_SHM_PATH=$PHASE_SHM" \
        "COLOC_POLICY_MODE=auto_belady" "COLOC_POLICY_STATS_OUT=$STATS_OUT" \
        vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 28672 \
        --gpu-memory-utilization 0.86 --scheduling-policy priority --enable-prefix-caching \
        --kv-transfer-config "$KV_CFG" $EAGER_FLAG
      echo "DRY: the server runs in the background, and its output goes to $RAW_DIR/vllm_fc_pathfinder_${STAMP}_n${N}.log"
      dry curl -sf http://127.0.0.1:8000/health
      dry "${GUARD[@]}" server-check --pid '<the server process id>' --cgroup "$COPACK_PARENT_CGROUP/llm"
      echo "DRY: a count of firecracker processes (pgrep -c -x firecracker) goes to $VM_PROCS each second"
      dry "${HARNESS[@]}" --n-list "$N"
      dry "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR"
      dry sudo rm -f '/dev/shm/vllm_offload_*.mmap*'
      dry rm -rf "$KV_DIR/*"
      echo "DRY: a fleet that does not end with target_reached ends the loop here"
    done
    dry python3 -m benchmarks.fc_pathfinder_check "$OUT_CSV" --runtime "$RUNTIME"
    echo "DRY: the check also gets --vm-procs-file $VM_PROCS for the firecracker runtime, and --fits-the-cap when the largest fleet fits the cap"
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
if [[ "$PRINT" == "1" ]]; then
  show mkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"
else
mkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"
# Console output is a raw log too.
exec > >(tee -a "$RAW_DIR/console_fc_pathfinder_${RUNTIME}_${STAMP}.log") 2>&1
fi

# The gate's numbers: read-only samples of the gate file during each fleet.
GATE_SAMPLER=(sudo env "${COPACK_ENV[@]}" "$PY" -m copack_agents.io_gate sample --path "$IO_GATE")
GATE_PID=""
FLEET_STOP=""
SAMPLER_PID=""
HARNESS_PID=""
HARNESS_RC=0
VLLM_PID=""
PARENT_MADE=0
server_alive() {
  # Another server can answer the health URL. Only the process id says that this run's own server lives.
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "This run's own server (pid $VLLM_PID) is not alive $1. Stopping: the fleet must use no other server." >&2
    exit 1
  fi
}
remove_this_size() {
  # Only what this run made: the cgroups, diff slots and work folders that the
  # harness recorded, then the server's child cgroup (its processes go with
  # it) and the parent.
  local rc=0
  if [[ "$PARENT_MADE" == "1" ]]; then
    "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR" || rc=1
    PARENT_MADE=0
  fi
  # The server's own files of this lane.
  sudo rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
  return "$rc"
}
cleanup() {
  [[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null || true
  # The gate's sampler ends when the fleet's stop file exists.
  if [[ -n "$GATE_PID" && -n "$FLEET_STOP" ]]; then
    touch "$FLEET_STOP" 2>/dev/null || true
  fi
  remove_this_size || echo "CLEANUP FAILED: see the lines above. Do not start the next run before it is clean." >&2
}
on_signal() {
  # Pass the signal on, so that the harness ends through its own cleanup first.
  echo "Signal received: ending the harness through its cleanup." >&2
  if [[ -n "$HARNESS_PID" ]]; then
    sudo kill -TERM "$HARNESS_PID" 2>/dev/null || true
    wait "$HARNESS_PID" 2>/dev/null || true
  fi
  exit 143
}
if [[ "$PRINT" == "1" ]]; then
  show sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE"
  echo "DRY command: rm -rf $KV_DIR/*   (part 1 has shown that the KV folder holds no file)"
else
trap cleanup EXIT
trap on_signal TERM HUP INT
sudo rm -f "$PHASE_MAP" "$PHASE_SHM" "$IO_GATE"
rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
fi

# The CPU KV tier and the policy level of the cell. lru is the server's own LRU.
# This takes the place of the dry run's own value above, which is the pathfinder's cell.
if [[ "$EVICT" == "lru" ]]; then
  POLICY_FIELDS="\"eviction_policy\":\"lru\","
else
  POLICY_FIELDS="\"eviction_policy\":\"VLLMPhaseAwareCachePolicy\",\"cache_policy_module_path\":\"copack_agents.vllm_phase_policy\","
fi
KV_CFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${CPU_TIER},\"block_size\":256,${POLICY_FIELDS}\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"${KV_DIR}\",\"n_read_threads\":16,\"n_write_threads\":16}]}}"
# $GPU_MEM_ARGS is unquoted on purpose: it is one option or an option and its value.
SERVER_ARGS=(--host 127.0.0.1 --port 8000 --max-model-len 28672 $GPU_MEM_ARGS
  --scheduling-policy "$SCHED" --enable-prefix-caching --kv-transfer-config "$KV_CFG")

SERVER_STARTED_UTC=""
HARNESS_BASE=("${HARNESS[@]}")
server_facts() {
  # What the fleet harness needs to read the server's side back into its row: this run's
  # server log, the time of the server's start, and the GPU KV memory that the cell asked for.
  # Then the row says which level the server had, and not only which level the lane asked for.
  # The options go into the harness command of this fleet size. The real-agent harness has none.
  HARNESS=("${HARNESS_BASE[@]}")
  if [[ "$HARNESS_KIND" == "replay" ]]; then
    HARNESS+=(--server-log "$SERVER_LOG" --server-started-utc "$SERVER_STARTED_UTC")
    if [[ -n "$KV_MEM" ]]; then
      HARNESS+=(--kv-cache-memory "$KV_MEM")
    fi
  fi
}

# --- 2. One fleet size at a time, each in a new parent cgroup. ---
IFS=',' read -r -a SIZES <<< "$N_LIST"
[[ "$PRINT" == "1" ]] || : > "$VM_PROCS"
for N in "${SIZES[@]}"; do
  SERVER_LOG="$RAW_DIR/vllm_fc_pathfinder_${STAMP}_n${N}.log"
  FLEET_START="$RAW_DIR/fleet_${STAMP}_n${N}.start"
  FLEET_STOP="$RAW_DIR/fleet_${STAMP}_n${N}.stop"
  GATE_OUT="$RAW_DIR/gate_${STAMP}_n${N}.json"
  KV_MEM_OUT="$RAW_DIR/kv_memory_${STAMP}_n${N}.txt"
  if [[ "$PRINT" == "1" ]]; then
    # The steps of one fleet size, in the order of the lines below this block.
    echo "DRY === N=$N (runtime=$RUNTIME, seed=$SEED, mode=$MODE, evict=$EVICT, sched=$SCHED, sandbox budget $SB_CAP_MB MiB, CPU tier $CPU_TIER bytes) ==="
    echo "DRY cgroup write: +memory > /sys/fs/cgroup/cgroup.subtree_control"
    show sudo mkdir "$CG"
    echo "DRY cgroup write: +memory > $CG/cgroup.subtree_control"
    show sudo mkdir "$CG/llm"
    echo "DRY cgroup write: <pid of the server's shell> > $CG/llm/cgroup.procs"
    echo "DRY environment of the server: COLOC_PHASE_MAP_PATH=$PHASE_MAP COLOC_PHASE_SHM_PATH=$PHASE_SHM COLOC_POLICY_MODE=$EVICT COLOC_POLICY_STATS_OUT=$STATS_OUT COPACK_KV_CHUNK_BYTES=$KV_CHUNK${COPACK_ACCESS_LOG:+ COPACK_ACCESS_LOG=$COPACK_ACCESS_LOG}"
    show vllm serve "$MODEL" "${SERVER_ARGS[@]}" $EAGER_FLAG
    echo "DRY   the server's output goes to $SERVER_LOG"
    echo "DRY wait: up to 300 s for http://127.0.0.1:8000/health, then this run's own server must be alive"
    if [[ -n "$KV_MEM" ]]; then
      echo "DRY check: the server's log line 'Available KV cache memory' must be $KV_MEM bytes within 1%; its GiB go to $KV_MEM_OUT"
    fi
    show "${GUARD[@]}" server-check --pid "<pid of the server>" --cgroup "$COPACK_PARENT_CGROUP/llm"
    show touch "$FLEET_START"
    show "${GATE_SAMPLER[@]}" --out "$GATE_OUT" --stop-file "$FLEET_STOP"
    echo "DRY command: one count of firecracker processes each second, to $VM_PROCS"
    SERVER_STARTED_UTC="<UTC time of the server's start>"
    server_facts
    show "${HARNESS[@]}" --n-list "$N"
    show touch "$FLEET_STOP"
    show "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR"
    echo "DRY command: sudo rm -f /dev/shm/vllm_offload_*.mmap*   (this run's own offload files)"
    echo "DRY command: rm -rf $KV_DIR/*   (this run's own KV files)"
    echo "DRY rule: a larger fleet runs only if this row's end_cause is target_reached and the harness's exit code is 0"
    continue
  fi
  # The server in the child "llm", the sandboxes in a child that the harness makes.
  echo "+memory" | sudo tee /sys/fs/cgroup/cgroup.subtree_control >/dev/null || true
  sudo mkdir "$CG"
  PARENT_MADE=1
  echo "+memory" | sudo tee "$CG/cgroup.subtree_control" >/dev/null
  sudo mkdir "$CG/llm"

  echo "=== N=$N: starting LIVE vLLM inside $COPACK_PARENT_CGROUP/llm (runtime=$RUNTIME, seed=$SEED, enforce_eager=$COPACK_ENFORCE_EAGER, mode=$MODE, evict=$EVICT, sandbox budget $SB_CAP_MB MiB, CPU tier $CPU_TIER bytes) ==="
  # The shell below moves itself into the server's cgroup and then becomes the
  # server. So the server is inside from its first process on.
  # $EAGER_FLAG is unquoted on purpose: an empty value adds no argument.
  # The time of the server's start, in whole seconds. The fleet harness reads the server's
  # side back only from lines and files that are not older than it.
  SERVER_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    self="$BASHPID"
    echo "$self" | sudo tee "$CG/llm/cgroup.procs" >/dev/null
    export COLOC_PHASE_MAP_PATH="$PHASE_MAP" COLOC_PHASE_SHM_PATH="$PHASE_SHM"
    export COLOC_POLICY_MODE="$EVICT" COLOC_POLICY_STATS_OUT="$STATS_OUT"
    export COPACK_KV_CHUNK_BYTES="$KV_CHUNK"
    if [[ -n "$KV_MEM" ]]; then
      # The cell names the GPU KV memory: that option in place of the memory share.
      exec vllm serve "$MODEL" "${SERVER_ARGS[@]}" $EAGER_FLAG > "$SERVER_LOG" 2>&1
    fi
    # Without it, the server command with each option written out. The tests of
    # the script's text read the options of this command, so they are not inside SERVER_ARGS here.
    exec vllm serve "$MODEL" \
      --host 127.0.0.1 --port 8000 --max-model-len 28672 \
      --gpu-memory-utilization 0.86 --scheduling-policy "$SCHED" --enable-prefix-caching \
      --kv-transfer-config "$KV_CFG" $EAGER_FLAG > "$SERVER_LOG" 2>&1
  ) &
  VLLM_PID=$!

  READY=0
  deadline=$((SECONDS + 300))
  while [[ $SECONDS -lt $deadline ]]; do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "vLLM ready!"
      READY=1
      break
    fi
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "The server ended. Last lines of its log:" >&2; tail -n 30 "$SERVER_LOG" >&2; exit 1; }
    sleep 2
  done
  if [[ "$READY" != "1" ]]; then
    echo "The server did not get ready within 300 s. Stopping. Its log: $SERVER_LOG" >&2
    exit 1
  fi
  server_alive "after the ready line"
  # The GPU KV memory: the server's own log line against the flag.
  if [[ -n "$KV_MEM" ]]; then
    KV_GIB="$(grep -o 'Available KV cache memory: [0-9.]* GiB' "$SERVER_LOG" | tail -n 1 | awk '{print $5}')" || true
    if ! awk -v got="$KV_GIB" -v want="$KV_MEM" 'BEGIN { if (got == "") exit 1; d = got * 1073741824 - want; if (d < 0) d = -d; exit !(d <= want * 0.01) }'; then
      echo "The server's log line says 'Available KV cache memory: ${KV_GIB:-<no such line>} GiB', and the flag asked for $KV_MEM bytes. That is not within 1%. Stopping. The log: $SERVER_LOG" >&2
      exit 1
    fi
    echo "KV memory of the server: $KV_GIB GiB in its log line, $KV_MEM bytes asked for: within 1%."
    echo "$KV_GIB" > "$KV_MEM_OUT"
  fi
  # End of the KV memory check.
  # Every process of the server must be inside its cgroup, or the rows count less than the server.
  "${GUARD[@]}" server-check --pid "$VLLM_PID" --cgroup "$COPACK_PARENT_CGROUP/llm"

  # The fleet, with one count of firecracker processes each second as a second witness,
  # and read-only samples of the gate. The two fleet files are the fleet's time window.
  touch "$FLEET_START"
  "${GATE_SAMPLER[@]}" --out "$GATE_OUT" --stop-file "$FLEET_STOP" &
  GATE_PID=$!
  ( while true; do pgrep -c -x firecracker || true; sleep 1; done ) >> "$VM_PROCS" &
  SAMPLER_PID=$!
  server_facts
  "${HARNESS[@]}" --n-list "$N" &
  HARNESS_PID=$!
  wait "$HARNESS_PID" || HARNESS_RC=$?
  HARNESS_PID=""
  kill "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=""
  touch "$FLEET_STOP"
  wait "$GATE_PID" 2>/dev/null || echo "The gate's sampler ended with an error: the row has no gate numbers." >&2
  GATE_PID=""
  # A server that ended during the fleet means that the row is not this run's proof.
  server_alive "after the fleet of N=$N"

  # End this size: the next one gets a new parent, and so a new peak.
  if ! remove_this_size; then
    echo "The parent cgroup of N=$N cannot be removed, so the next fleet size would get its peak. Stopping." >&2
    exit 1
  fi
  # One rule for the ramp: it stops at the first fleet whose end is not target_reached.
  # end_cause is the last column of the row.
  LAST_END="$(tail -n 1 "$OUT_CSV" 2>/dev/null | awk -F, '{print $NF}' | tr -d '\r')"
  if [[ "$HARNESS_KIND" == "replay" ]]; then
    # In a row of the fleet harness end_cause is not the last column, and a cell can hold a comma.
    LAST_END="$(python3 -c 'import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
print(rows[-1].get("end_cause", "") if rows else "")' "$OUT_CSV" 2>/dev/null || true)"
  fi
  if [[ "$HARNESS_RC" != "0" || "$LAST_END" != "target_reached" ]]; then
    echo "The fleet of N=$N ended with end_cause '${LAST_END:-no row}' and exit code $HARNESS_RC. No larger fleet is run." >&2
    break
  fi
done

# --- 3. The verdict. ---
# A run whose largest fleet fits the cap (a first, small step) can show no
# freeze. The checker then asks for none, and its last line says so.
CHECK_FLAGS=()
MAX_N=0
for N in "${SIZES[@]}"; do
  if (( N > MAX_N )); then MAX_N="$N"; fi
done
if (( MAX_N * 140 <= SB_CAP_MB )); then
  CHECK_FLAGS+=(--fits-the-cap)
fi
# The pathfinder's checker reads rows of the real-agent harness. A replay has no such verdict.
if [[ "$HARNESS_KIND" == "replay" ]]; then
  VERDICT=0
fi
if [[ "$PRINT" == "1" ]]; then
  if [[ "$VERDICT" == "1" ]]; then
    show python3 -m benchmarks.fc_pathfinder_check "$OUT_CSV" --runtime "$RUNTIME" ${CHECK_FLAGS[@]+"${CHECK_FLAGS[@]}"}
  fi
  echo "DRY RUN END of the pathfinder: nothing was made, started or stopped."
  exit 0
fi
echo "=== Rows: $OUT_CSV ==="
# A cell of the one-host run is judged by its own script, from the row.
if [[ "$VERDICT" != "1" ]]; then
  echo "No verdict was asked for (COPACK_VERDICT=0). Exit code of the harness: $HARNESS_RC"
  exit "$HARNESS_RC"
fi
if [[ "$RUNTIME" == "firecracker" ]]; then
  python3 -m benchmarks.fc_pathfinder_check "$OUT_CSV" --runtime firecracker --vm-procs-file "$VM_PROCS" ${CHECK_FLAGS[@]+"${CHECK_FLAGS[@]}"} || HARNESS_RC=1
else
  python3 -m benchmarks.fc_pathfinder_check "$OUT_CSV" --runtime "$RUNTIME" ${CHECK_FLAGS[@]+"${CHECK_FLAGS[@]}"} || HARNESS_RC=1
fi
exit "$HARNESS_RC"
