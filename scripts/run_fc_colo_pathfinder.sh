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
#                           --gpu-memory-utilization 0.86, and the KV memory that its log
#                           line gives must be that value within 1%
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
#   COPACK_KV_GC            on or off, for replay only: the fleet harness's collector of KV
#                           files (--kv-gc), which deletes the oldest KV files when the drive
#                           is over 70% full. Unset (default): the harness's own rule, as
#                           before this switch (on with every COPACK_EVICT but none)
#   COPACK_RUN_TAG          the tag in every file name of this run, default the start time
#   COPACK_VERDICT          1 (default) ends with the pathfinder's verdict, 0 without it
#   COPACK_CHECKS_ONLY      1 runs part 1 (every check) and ends. It makes nothing
#   COPACK_PRINT_ONLY       1 prints every cgroup write and every command of parts 2
#                           and 3 with the cell's switches, and does none of them. No
#                           check runs, nothing starts. Not with COPACK_DRY_RUN=1
# Switches of a cell of E1 (scripts/run_one_host.py --plan e1). Each needs COPACK_E1=1:
#   COPACK_E1               1 makes the cell an E1 cell, with COPACK_HARNESS=replay and
#                           COPACK_SCHED=fcfs (arrival order in the server's queue). The
#                           parent gets three children: `sandboxes` with memory.max
#                           COPACK_SB_CAP_MB, the parent of the harness's own cgroup;
#                           `server` with memory.max COPACK_SERVER_MAX_MB, the server's;
#                           and `driver`, with no limit, for the harness and the stand-in.
#                           When the fleet file has more sessions than COPACK_REAL_AGENTS,
#                           the stand-in of the LLM server (benchmarks.fleet_llm_standin)
#                           answers the others. After the server's start its own memory
#                           goes to server_memory_<tag>_n<N>.txt. Before the fleet the
#                           page cache of the files that every VM reads is dropped; after
#                           the clean-up the free space of the drive is discarded (fstrim)
#   COPACK_SERVER_MAX_MB    memory.max of the group `server` in MiB, or max (default)
#   COPACK_REAL_AGENTS      the sessions that talk to the real server, default 48; 0: none, the
#                           stand-in answers every session (the 16-VM check)
#   COPACK_STANDIN_PORT     the stand-in's port, default 8001
#   COPACK_DROP_CACHE_FILES the files whose page cache is dropped, with ':' between them.
#                           Default: the guest image and the kernel of the firecracker runtime
#   COPACK_DISCARD          1 (default) discards the drive's free space after the cell, 0 not
#   COPACK_E1_GUEST_PAD     unique for the one cell whose guests pad their state uniquely for
#                           each agent; it reaches the harness's process. Unset in every
#                           other cell. No cell builds a guest image
#   COPACK_E1_BUILD_GUEST   1 in the first call of a run: before the server, the lane builds
#                           the guest image from this tree (scripts/build_agent_rootfs.sh) and
#                           writes guest_image_<tag>.txt: the tree's commit, the SHA-256 of the
#                           daemon and of the image, and the packages that the build took from
#                           the network. Every cell of the run reads that one image
# The switches after COPACK_E1 are read and checked only with COPACK_E1=1.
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
KV_GC="${COPACK_KV_GC:-}"
if [[ -n "$KV_GC" && "$KV_GC" != "on" && "$KV_GC" != "off" ]]; then
  echo "COPACK_KV_GC must be on or off, or unset, got '$KV_GC'" >&2
  exit 2
fi
if [[ -n "$KV_GC" && "$HARNESS_KIND" == "real" ]]; then
  echo "COPACK_KV_GC is for COPACK_HARNESS=replay: the real-agent harness has no such option" >&2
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
# The switches of a cell of E1.
E1="${COPACK_E1:-0}"
SERVER_MAX_MB="${COPACK_SERVER_MAX_MB:-max}"
REAL_AGENTS="${COPACK_REAL_AGENTS:-48}"
STANDIN_PORT="${COPACK_STANDIN_PORT:-8001}"
DISCARD="${COPACK_DISCARD:-1}"
DROP_FILES="${COPACK_DROP_CACHE_FILES-}"
GUEST_REPOS=/mnt/nvme/repos  # the repositories of scripts/build_agent_rootfs.sh
GUEST_ROOTFS=/mnt/nvme/coloc/assets/rootfs_agent.ext4  # the guest image that the harness uses
if [[ -z "${COPACK_DROP_CACHE_FILES+set}" && "$RUNTIME" == "firecracker" ]]; then
  DROP_FILES="/mnt/nvme/coloc/assets/rootfs_agent.ext4:/mnt/nvme/coloc/assets/vmlinux"
fi
BUILD_GUEST="${COPACK_E1_BUILD_GUEST:-0}"
if [[ "$E1" != "0" && "$E1" != "1" ]]; then
  echo "COPACK_E1 must be 0 or 1, got '$E1'" >&2
  exit 2
fi
SERVER_MAX_BYTES=max
# The other switches of an E1 cell are read and checked only in an E1 cell. A run without COPACK_E1
# does not look at them: it prints and does what it did before the E1 cells existed.
if [[ "$E1" == "1" ]]; then
  for pair in "COPACK_DISCARD $DISCARD" "COPACK_E1_BUILD_GUEST $BUILD_GUEST"; do
    if [[ "${pair#* }" != "0" && "${pair#* }" != "1" ]]; then
      echo "${pair%% *} must be 0 or 1, got '${pair#* }'" >&2
      exit 2
    fi
  done
  # 0 real sessions: the stand-in answers every session of the fleet file (the 16-VM check of E1).
  if [[ ! "$REAL_AGENTS" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "COPACK_REAL_AGENTS must be a whole number of 0 or more, got '$REAL_AGENTS'" >&2
    exit 2
  fi
  if [[ ! "$STANDIN_PORT" =~ ^[1-9][0-9]*$ ]]; then
    echo "COPACK_STANDIN_PORT must be a whole number of 1 or more, got '$STANDIN_PORT'" >&2
    exit 2
  fi
  # max: no limit yet. The 16-VM check measures the server's own memory, and the run script sets the limit from it.
  if [[ ! "$SERVER_MAX_MB" =~ ^([1-9][0-9]*|max)$ ]]; then
    echo "COPACK_SERVER_MAX_MB must be a whole number of 1 or more, or max, got '$SERVER_MAX_MB'" >&2
    exit 2
  fi
  if [[ "$SERVER_MAX_MB" != "max" ]]; then
    SERVER_MAX_BYTES=$((SERVER_MAX_MB * 1048576))
  fi
  if [[ -n "${COPACK_E1_GUEST_PAD:-}" && "$COPACK_E1_GUEST_PAD" != "unique" ]]; then
    echo "COPACK_E1_GUEST_PAD is unique or unset, got '$COPACK_E1_GUEST_PAD'" >&2
    exit 2
  fi
  if [[ "$HARNESS_KIND" != "replay" || "$SCHED" != "fcfs" ]]; then
    echo "COPACK_E1=1 needs COPACK_HARNESS=replay and COPACK_SCHED=fcfs (arrival order in the server's queue), got '$HARNESS_KIND' and '$SCHED'" >&2
    exit 2
  fi
fi
# The switches of a cell of test C (scripts/run_one_host.py --plan c8). Each needs COPACK_C=1, and
# COPACK_C=1 needs COPACK_E1=1. Without COPACK_C (or with 0) the lane reads none of them, and every
# command and every printed line is that of a lane with no C cell.
#   COPACK_C               1: one server for each entry of the lists below, in one cell, in place of the
#                          one server. Server i (from 0) runs in the group server/s<i>
#   COPACK_C_GPUS          the GPU of each server (CUDA_VISIBLE_DEVICES), as 0,1,2,3,4,5,6,7
#   COPACK_C_PORTS         the port of each server, as 8000,8001,...,8007
#   COPACK_C_RULES         the level of the policy plugin of each server (COPACK_POLICY_MODE). Every
#                          server loads the plugin, so the stock lru is refused: its level is lru_logged
#   COPACK_C_TIER_BYTES    the CPU KV tier of each server in bytes (cpu_bytes_to_use)
#   COPACK_C_FILE_TIER     1: the server's KV folder is its file tier. 0: the server has no file tier
#   COPACK_C_KV_DIRS       the KV folder of each server: <the KV folder>/s<i>
#   COPACK_C_PHASE_SHMS    the phase table of each server: /dev/shm/coloc_phase_table_s<i>.shm
#   COPACK_HOLD_RELOAD_S_PER_BLOCK  the constant of ttl_hold, given to every server
#   COPACK_C_OOM_SCORE_ADJ the oom_score_adj of every server, written before the server starts
#   COPACK_C_SERVERS_FILE  the run script's servers file. The harness gets it (--c8-servers), and the
#                          probe too. The lane does not read it
#   COPACK_C_PROBE         the probe's prompts file: the probe (benchmarks.c8_probe) runs after every
#                          server is ready. Unset: no probe
#   COPACK_C_PROBE_ONLY    1: the probe runs and the harness does not. 0 (default): both run
# A C cell also has exactly these values of other switches: COPACK_HARNESS=replay, COPACK_SCHED=fcfs,
# COPACK_MODE=delta, COPACK_IO_GATE=0, COPACK_KV_GC=off, COPACK_EVICT=per_server, COPACK_VERDICT=0, a
# COPACK_KV_CACHE_MEMORY, one fleet size, no COPACK_ACCESS_LOG, and no stand-in. COPACK_CPU_KV_BYTES is
# not read. The sandboxes' group has no memory limit. The host must have no swap (SwapTotal 0).
C8="${COPACK_C:-0}"
if [[ "$C8" != "0" && "$C8" != "1" ]]; then
  echo "COPACK_C must be 0 or 1, got '$C8'" >&2
  exit 2
fi
C8_GPUS=()
C8_PORTS=()
C8_RULES=()
C8_TIERS=()
C8_FILE_TIERS=()
C8_KV_DIRS=()
C8_SHMS=()
C8_PROBE=""
C8_PROBE_ONLY=0
C8_MEMINFO=/proc/meminfo  # read in part 1: a C cell runs with no swap
if [[ "$C8" == "1" ]]; then
  if [[ "$E1" != "1" ]]; then
    echo "COPACK_C=1 needs COPACK_E1=1: a cell of test C is an E1 cell too" >&2
    exit 2
  fi
  # The switches that exist, with the one value that a C cell has.
  for pair in "COPACK_MODE $MODE delta" "COPACK_IO_GATE $GATE_ON 0" "COPACK_KV_GC ${KV_GC:-unset} off" \
              "COPACK_EVICT $EVICT per_server" "COPACK_VERDICT $VERDICT 0"; do
    read -r name got want <<< "$pair"
    if [[ "$got" != "$want" ]]; then
      echo "COPACK_C=1 needs $name=$want, got '$got'" >&2
      exit 2
    fi
  done
  if [[ -z "$KV_MEM" ]]; then
    echo "COPACK_C=1 needs COPACK_KV_CACHE_MEMORY: every server of a C cell has the same GPU KV memory" >&2
    exit 2
  fi
  if [[ -n "${COPACK_ACCESS_LOG:-}" ]]; then
    echo "COPACK_C=1 runs with the access log off: COPACK_ACCESS_LOG must be unset" >&2
    exit 2
  fi
  if [[ ! "$N_LIST" =~ ^[1-9][0-9]*$ ]]; then
    echo "COPACK_C=1 runs one fleet size, got '$N_LIST'" >&2
    exit 2
  fi
  C8_PROBE="${COPACK_C_PROBE:-}"
  C8_PROBE_ONLY="${COPACK_C_PROBE_ONLY:-0}"
  if [[ "$C8_PROBE_ONLY" != "0" && "$C8_PROBE_ONLY" != "1" ]]; then
    echo "COPACK_C_PROBE_ONLY must be 0 or 1, got '$C8_PROBE_ONLY'" >&2
    exit 2
  fi
  if [[ "$C8_PROBE_ONLY" == "1" && -z "$C8_PROBE" ]]; then
    echo "COPACK_C_PROBE_ONLY=1 needs COPACK_C_PROBE, the probe's prompts file" >&2
    exit 2
  fi
  if [[ "$C8_PROBE_ONLY" == "0" && -z "$FLEET_FILE" ]]; then
    echo "COPACK_C=1 with the harness needs COPACK_FLEET_FILE" >&2
    exit 2
  fi
  # The rule of the stand-in below (USE_STANDIN), here before any step.
  if [[ -n "$FLEET_FILE" ]] && (( N_LIST > REAL_AGENTS )); then
    echo "A C cell starts no stand-in: COPACK_REAL_AGENTS ($REAL_AGENTS) must be at least the fleet size ($N_LIST)" >&2
    exit 2
  fi
  # The lists: one entry for each server, with ',' between entries and no space.
  C8_NUM='^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$'
  C8_POS='^[1-9][0-9]*(,[1-9][0-9]*)*$'
  C8_PATHS='^[A-Za-z0-9_./-]+(,[A-Za-z0-9_./-]+)*$'
  for pair in "COPACK_C_GPUS $C8_NUM" "COPACK_C_PORTS $C8_POS" "COPACK_C_RULES ^[a-z0-9_]+(,[a-z0-9_]+)*$" \
              "COPACK_C_TIER_BYTES $C8_POS" "COPACK_C_FILE_TIER ^[01](,[01])*$" "COPACK_C_KV_DIRS $C8_PATHS" \
              "COPACK_C_PHASE_SHMS $C8_PATHS"; do
    name="${pair%% *}"
    form="${pair#* }"
    got="${!name:-}"
    if [[ -z "$got" ]]; then
      echo "COPACK_C=1 needs $name, a list with one entry for each server" >&2
      exit 2
    fi
    if [[ ! "$got" =~ $form ]]; then
      echo "$name must be a list with ',' between entries ($form), got '$got'" >&2
      exit 2
    fi
  done
  IFS=',' read -r -a C8_GPUS <<< "$COPACK_C_GPUS"
  IFS=',' read -r -a C8_PORTS <<< "$COPACK_C_PORTS"
  IFS=',' read -r -a C8_RULES <<< "$COPACK_C_RULES"
  IFS=',' read -r -a C8_TIERS <<< "$COPACK_C_TIER_BYTES"
  IFS=',' read -r -a C8_FILE_TIERS <<< "$COPACK_C_FILE_TIER"
  IFS=',' read -r -a C8_KV_DIRS <<< "$COPACK_C_KV_DIRS"
  IFS=',' read -r -a C8_SHMS <<< "$COPACK_C_PHASE_SHMS"
  C8_K=${#C8_GPUS[@]}
  for pair in "COPACK_C_PORTS ${#C8_PORTS[@]}" "COPACK_C_RULES ${#C8_RULES[@]}" "COPACK_C_TIER_BYTES ${#C8_TIERS[@]}" \
              "COPACK_C_FILE_TIER ${#C8_FILE_TIERS[@]}" "COPACK_C_KV_DIRS ${#C8_KV_DIRS[@]}" \
              "COPACK_C_PHASE_SHMS ${#C8_SHMS[@]}"; do
    if [[ "${pair#* }" != "$C8_K" ]]; then
      echo "${pair%% *} has ${pair#* } entries and COPACK_C_GPUS has $C8_K: each list has one entry for each server" >&2
      exit 2
    fi
  done
  if (( C8_K > 8 )); then
    echo "A C cell has 1 to 8 servers, got $C8_K" >&2
    exit 2
  fi
  for ((i = 0; i < C8_K; i++)); do
    for ((j = 0; j < i; j++)); do
      if [[ "${C8_GPUS[$i]}" == "${C8_GPUS[$j]}" || "${C8_PORTS[$i]}" == "${C8_PORTS[$j]}" ]]; then
        echo "Servers s$j and s$i have the same GPU or the same port: each server has its own" >&2
        exit 2
      fi
    done
    # A value that cannot run would end the cell only after every server's start: the host has the
    # GPUs 0 to 7, a port below 1024 needs root, and the plugin stops a server at a level it does not have.
    if (( ${#C8_GPUS[$i]} > 1 || C8_GPUS[$i] > 7 )); then
      echo "The GPU ${C8_GPUS[$i]} of server s$i is above 7: the host of a C cell has the GPUs 0 to 7" >&2
      exit 2
    fi
    if (( ${#C8_PORTS[$i]} > 5 || C8_PORTS[$i] > 65535 )); then
      echo "The port ${C8_PORTS[$i]} of server s$i is above 65535" >&2
      exit 2
    fi
    if (( C8_PORTS[$i] < 1024 )); then
      echo "The port ${C8_PORTS[$i]} of server s$i is below 1024" >&2
      exit 2
    fi
    if [[ "${C8_RULES[$i]}" == "lru" ]]; then
      echo "Server s$i has the rule lru: every server of a C cell loads the plugin, and its LRU level is lru_logged" >&2
      exit 2
    fi
    case "${C8_RULES[$i]}" in
      phase_eta_v1|lru_logged|ttl_hold|think_as_acting) ;;
      *)
        echo "Server s$i has the rule ${C8_RULES[$i]}: a C cell runs phase_eta_v1, lru_logged, ttl_hold or think_as_acting" >&2
        exit 2
        ;;
    esac
    # The folder of server i is emptied before and after the cell, so it has the one name that the lane allows.
    if [[ "${C8_KV_DIRS[$i]}" != "/mnt/nvme/coloc/kvcache/s$i" ]]; then
      echo "The KV folder of server s$i must be /mnt/nvme/coloc/kvcache/s$i, got '${C8_KV_DIRS[$i]}'" >&2
      exit 2
    fi
    if [[ "${C8_SHMS[$i]}" != "/dev/shm/coloc_phase_table_s$i.shm" ]]; then
      echo "The phase table of server s$i must be /dev/shm/coloc_phase_table_s$i.shm, got '${C8_SHMS[$i]}'" >&2
      exit 2
    fi
  done
  C8_HOLD="${COPACK_HOLD_RELOAD_S_PER_BLOCK:-}"
  form='^(0|[1-9][0-9]*)([.][0-9]+)?$'
  if [[ ! "$C8_HOLD" =~ $form ]]; then
    echo "COPACK_C=1 needs COPACK_HOLD_RELOAD_S_PER_BLOCK, seconds as 0.0225, got '$C8_HOLD'" >&2
    exit 2
  fi
  C8_OOM="${COPACK_C_OOM_SCORE_ADJ:-}"
  form='^-?(0|[1-9][0-9]?[0-9]?[0-9]?)$'
  if [[ ! "$C8_OOM" =~ $form ]] || (( C8_OOM < -1000 || C8_OOM > 1000 )); then
    echo "COPACK_C=1 needs COPACK_C_OOM_SCORE_ADJ, a whole number from -1000 to 1000, got '$C8_OOM'" >&2
    exit 2
  fi
  C8_SERVERS_FILE="${COPACK_C_SERVERS_FILE:-}"
  for pair in "COPACK_C_SERVERS_FILE $C8_SERVERS_FILE" "COPACK_C_PROBE ${C8_PROBE:-none}"; do
    if [[ ! "${pair#* }" =~ ^[A-Za-z0-9_./][A-Za-z0-9_./-]*$ ]]; then
      echo "${pair%% *} must be a path of letters, digits, '_', '.', '/' and '-', got '${pair#* }'" >&2
      exit 2
    fi
  done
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

# The harness makes its own sandbox cgroup below SB_PARENT. The server runs in SERVER_CHILD. In an
# E1 cell the sandboxes have a child of their own, so that the parent also holds the driver.
SB_PARENT="$COPACK_PARENT_CGROUP"
SERVER_CHILD=llm
if [[ "$E1" == "1" ]]; then
  SB_PARENT="$COPACK_PARENT_CGROUP/sandboxes"
  SERVER_CHILD=server
fi

# sudo drops the environment, so every variable goes on the command line.
COPACK_ENV=(
  "PYTHONPATH=$(pwd)"
  "PYTHONHASHSEED=0"
  "COPACK_ENFORCE_EAGER=$COPACK_ENFORCE_EAGER"
  "COPACK_EXPERIMENT_ID=$COPACK_EXPERIMENT_ID"
  "COPACK_HOST_CLASS=$COPACK_HOST_CLASS"
  "COPACK_INSTANCE_TYPE=$COPACK_INSTANCE_TYPE"
  "COPACK_GPU_CLASS=$COPACK_GPU_CLASS"
  "COPACK_PARENT_CGROUP=$SB_PARENT"
  "COPACK_RAW_DIR=$COPACK_RAW_DIR"
)
# COPACK_COMMIT and COPACK_PATCH_SHA: a kit's tree has no .git, and its manifest gives the commit
# in these two. Without them the harness under sudo finds no commit and stops in its checks.
# COPACK_E1_GUEST_PAD: "unique" in the one E1 cell with padding that is unique for each agent; the
# sandbox runtime sends it to the guest. Every other cell leaves it unset.
for name in COPACK_PROVENANCE_FAKE COPACK_LEAK_PATTERNS_FILE COPACK_ACCESS_LOG COPACK_FC_CONFIG COPACK_BLOCK \
            COPACK_COMMIT COPACK_PATCH_SHA; do
  if [[ -n "${!name:-}" ]]; then
    COPACK_ENV+=("$name=${!name}")
  fi
done
if [[ "$E1" == "1" && -n "${COPACK_E1_GUEST_PAD:-}" ]]; then
  COPACK_ENV+=("COPACK_E1_GUEST_PAD=$COPACK_E1_GUEST_PAD")
fi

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
  if [[ -n "$KV_GC" ]]; then
    HARNESS+=(--kv-gc "$KV_GC")
  fi
fi
# A cell of test C: the run script's servers file makes the harness's run a C run. The lane does not read it.
if [[ "$C8" == "1" ]]; then
  HARNESS+=(--c8-servers "$C8_SERVERS_FILE")
fi
# An E1 cell: the stand-in answers every session after the first REAL_AGENTS of the fleet file
# (the harness's options --standin-url and --real-agents). With no more sessions than that, every one is real.
# With REAL_AGENTS 0 the stand-in answers every session; the real server still starts, and takes no request.
USE_STANDIN=0
if [[ "$E1" == "1" && -n "$FLEET_FILE" ]]; then
  IFS=',' read -r -a E1_SIZES <<< "$N_LIST"
  for n in "${E1_SIZES[@]}"; do
    if (( n > REAL_AGENTS )); then
      USE_STANDIN=1
    fi
  done
fi
if [[ "$USE_STANDIN" == "1" ]]; then
  HARNESS+=(--standin-url "http://127.0.0.1:$STANDIN_PORT" --real-agents "$REAL_AGENTS")
fi
# An E1 cell: the harness (and every VM, which inherits it) and the stand-in run with a limit of
# 65,536 open files, soft and hard, the paper's setting. Firecracker sizes its descriptor table from
# the limit, so a higher one raises the kernel memory of every VM: the limit is never higher.
E1_NOFILE=65536
NOFILE_WRAP=()
if [[ "$E1" == "1" ]]; then
  NOFILE_WRAP=(prlimit "--nofile=$E1_NOFILE:$E1_NOFILE" --)
  # The wrap goes after `sudo env <variables>`, so that it sets the limit of the harness itself.
  k=$((2 + ${#COPACK_ENV[@]}))
  HARNESS=("${HARNESS[@]:0:$k}" "${NOFILE_WRAP[@]}" "${HARNESS[@]:$k}")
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
# A C cell: first the swap, a refusal with exit 2. Then no server answers at a port of the cell.
if [[ "$C8" == "1" ]]; then
  C8_SWAP="$(awk '$1 == "SwapTotal:" {print $2}' "$C8_MEMINFO" 2>/dev/null || true)"
  if [[ ! "$C8_SWAP" =~ ^[0-9]+$ ]]; then
    echo "The line SwapTotal of $C8_MEMINFO cannot be read, and a C cell runs only with no swap. Stopping." >&2
    exit 2
  fi
  if (( C8_SWAP > 0 )); then
    echo "SwapTotal is $C8_SWAP kB in $C8_MEMINFO: a C cell runs with no swap. Turn the swap off. Stopping." >&2
    exit 2
  fi
  for port in "${C8_PORTS[@]}"; do
    if curl -sf --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      echo "A server already answers at http://127.0.0.1:$port/health, a port of this C cell. It is not this run's server. Stopping." >&2
      exit 1
    fi
  done
fi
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
# An E1 cell: the stand-in's port is free, the discard can run, and the files of the cache drop exist.
if [[ "$E1" == "1" ]]; then
  if [[ "$USE_STANDIN" == "1" ]] && curl -sf "http://127.0.0.1:$STANDIN_PORT/health" >/dev/null 2>&1; then
    echo "A server already answers at the stand-in's port $STANDIN_PORT. It is not this run's stand-in. Stopping." >&2
    exit 1
  fi
  if ! command -v prlimit >/dev/null 2>&1; then
    echo "prlimit is missing, and an E1 cell sets the open-files limit of the harness with it. Stopping." >&2
    exit 1
  fi
  if [[ "$DISCARD" == "1" ]] && ! command -v fstrim >/dev/null 2>&1; then
    echo "fstrim is missing, and an E1 cell discards the drive's free space after its clean-up (COPACK_DISCARD=0 turns it off). Stopping." >&2
    exit 1
  fi
  IFS=':' read -r -a DROP_LIST <<< "$DROP_FILES"
  for f in ${DROP_LIST[@]+"${DROP_LIST[@]}"}; do
    [[ -f "$f" ]] || { echo "The file $f of COPACK_DROP_CACHE_FILES is missing. Stopping." >&2; exit 1; }
  done
  # The first call of a run builds the guest image from this tree (COPACK_E1_BUILD_GUEST=1). No cell
  # builds one: every cell of the run reads the same image. The cell with unique padding only asks
  # for the padding, and the runtime stops the run at INIT if the image's daemon does not know it.
  if [[ "$BUILD_GUEST" == "1" && "$RUNTIME" == "firecracker" && ! -d "$GUEST_REPOS" ]]; then
    echo "The guest image is built in this call, and its repositories $GUEST_REPOS are missing. Stopping." >&2
    exit 1
  fi
fi
# The fleet harness of the replay has the same option: its labels, its results file, its
# fleet file, the VM runtime, the overlay and its sandbox mode. It makes nothing.
# A probe step of a C cell runs no harness, so it has no check of the harness.
if [[ "$C8_PROBE_ONLY" != "1" ]]; then
"${HARNESS[@]}" --n-list "$N_LIST" --preflight
fi
else
  echo "DRY RUN of the pathfinder: no check runs, and nothing is made, started or stopped."
  if [[ "$C8" == "1" ]]; then
    echo "DRY checks of a C cell, first: SwapTotal of $C8_MEMINFO is 0 (else exit 2); no server at the health URL of"
    echo "DRY   the ports ${C8_PORTS[*]}"
  fi
  echo "DRY checks of part 1, in order: /dev/kvm and the files of the firecracker runtime; the GPU; the vLLM"
  echo "DRY   version; the host check (cgroup v2, no firecracker process, no diff slot); no offload file; no"
  echo "DRY   file in the KV folder; no server at the health URL; no parent cgroup $COPACK_PARENT_CGROUP; then:"
  if [[ "$C8_PROBE_ONLY" != "1" ]]; then
  show "${HARNESS[@]}" --n-list "$N_LIST" --preflight
  fi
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

# --- The steps of an E1 cell (COPACK_E1=1). In a dry run each prints itself and does nothing. ---
# They stand before the clean-up's functions and before its trap, which call some of them.
STANDIN_PID=""
STANDIN_RC=""
# Drops the clean pages of one file from the page cache. The next reader inside a group pays for them.
DROP_PY='import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
os.close(fd)'
# After the guard has removed `sandboxes`: the driver's group, then the server's group and the parent,
# by the guard's own functions. Through its own groups only, as everything else this run removes.
E1_REMOVE_PY='import sys
from pathlib import Path
from benchmarks.fc_host_guard import CGROUP_ROOT, remove_cgroup, remove_parent
parent = sys.argv[1]
problems = [p for p in [remove_cgroup(Path(CGROUP_ROOT) / parent / "driver")] if p]
problems += remove_parent(parent, server_child="server")
for p in problems:
    print("CLEANUP: " + p, file=sys.stderr)
sys.exit(1 if problems else 0)'
GUARD_E1=(sudo env "${COPACK_ENV[@]}" "$PY" -c "$E1_REMOVE_PY")
e1_groups() {
  # The two children beside the server's: the sandboxes with the cell's limit, and the driver.
  # A C cell's sandboxes have no limit: max. The harness still gets the budget as --sandbox-ram-mb.
  local sb_max=$((SB_CAP_MB * 1048576))
  [[ "${C8:-0}" != "1" ]] || sb_max=max
  if [[ "$PRINT" == "1" ]]; then
    echo "DRY cgroup write: $SERVER_MAX_BYTES > $CG/$SERVER_CHILD/memory.max"
    show sudo mkdir "$CG/sandboxes"
    echo "DRY cgroup write: $sb_max > $CG/sandboxes/memory.max"
    echo "DRY cgroup write: +memory > $CG/sandboxes/cgroup.subtree_control"
    show sudo mkdir "$CG/driver"
    return 0
  fi
  echo "$SERVER_MAX_BYTES" | sudo tee "$CG/$SERVER_CHILD/memory.max" >/dev/null
  sudo mkdir "$CG/sandboxes"
  echo "$sb_max" | sudo tee "$CG/sandboxes/memory.max" >/dev/null
  echo "+memory" | sudo tee "$CG/sandboxes/cgroup.subtree_control" >/dev/null
  sudo mkdir "$CG/driver"
}
join_group() {
  # The calling process (a subshell) moves itself into the child $1 of the parent. Its id is taken
  # before the pipeline: inside a pipeline, $BASHPID is the id of the child that runs `echo`, which
  # ends at once, and then no process of the cell would be in its group.
  local pid="$BASHPID"
  echo "$pid" | sudo tee "$CG/$1/cgroup.procs" >/dev/null
}
run_in_driver() {
  # The process moves itself into the group `driver` and then becomes the command.
  join_group driver
  exec "$@"
}
e1_server_memory() {
  # The server's own memory at its start: memory.current and the shmem of its group (the CPU tier is shmem).
  local out="$RAW_DIR/server_memory_${STAMP}_n${N}.txt" cur shm
  if [[ "$PRINT" == "1" ]]; then
    echo "DRY read: memory.current and the line shmem of memory.stat of $CG/$SERVER_CHILD go to $out, in KiB"
    echo "DRY the server's process id goes to $RAW_DIR/server_pid_${STAMP}_n${N}.txt, for the run script's samplers"
    return 0
  fi
  # The run script samples read_bytes of the processes below this one.
  echo "$VLLM_PID" > "$RAW_DIR/server_pid_${STAMP}_n${N}.txt"
  cur="$(cat "$CG/$SERVER_CHILD/memory.current")"
  shm="$(awk '$1 == "shmem" {print $2}' "$CG/$SERVER_CHILD/memory.stat")"
  # In whole KiB: a size in bytes can have the 12 digits that the leak rule reads as an account number.
  echo "$((cur / 1024)) $((${shm:-0} / 1024))" > "$out"
  echo "The server's group at its start: memory.current $((cur / 1024)) KiB, shmem $((${shm:-0} / 1024)) KiB."
}
e1_drop_cache() {
  local f
  IFS=':' read -r -a DROP_LIST <<< "$DROP_FILES"
  for f in ${DROP_LIST[@]+"${DROP_LIST[@]}"}; do
    if [[ "$PRINT" == "1" ]]; then
      show sudo "$PY" -c "$DROP_PY" "$f"
    else
      sudo "$PY" -c "$DROP_PY" "$f"
    fi
  done
}
e1_start_standin() {
  # The stand-in answers the LLM calls of every session after the first $REAL_AGENTS, in the group `driver`.
  STANDIN_RC="$RAW_DIR/llm_standin_${STAMP}_n${N}.rc"
  local out="$RAW_DIR/llm_standin_${STAMP}_n${N}.out"
  local cmd=("${NOFILE_WRAP[@]}" "$PY" -m benchmarks.fleet_llm_standin --fleet-file "$FLEET_FILE" --port "$STANDIN_PORT"
    --model "$MODEL" --log-file "$RAW_DIR/llm_standin_${STAMP}_n${N}.jsonl")
  if [[ "$PRINT" == "1" ]]; then
    show "${cmd[@]}"
    echo "DRY   in the group $CG/driver; its output goes to $out; then up to 60 s for http://127.0.0.1:$STANDIN_PORT/health"
    return 0
  fi
  run_in_driver "${cmd[@]}" > "$out" 2>&1 &
  STANDIN_PID=$!
  local until=$((SECONDS + 60))
  while ! curl -sf "http://127.0.0.1:$STANDIN_PORT/health" >/dev/null 2>&1; do
    kill -0 "$STANDIN_PID" 2>/dev/null || { echo "The stand-in ended. Its output: $out" >&2; STANDIN_PID=""; exit 1; }
    if (( SECONDS >= until )); then
      echo "The stand-in did not answer within 60 s. Stopping. Its output: $out" >&2
      exit 1
    fi
    sleep 0.5
  done
  echo "The stand-in answers at port $STANDIN_PORT."
}
e1_stop_standin() {
  # TERM to this run's own stand-in, by its process id. Its exit code (0 clean, 3 not clean) goes to a file.
  [[ -n "$STANDIN_PID" ]] || return 0
  kill -TERM "$STANDIN_PID" 2>/dev/null || true
  local rc=0
  wait "$STANDIN_PID" || rc=$?
  echo "$rc" > "$STANDIN_RC"
  STANDIN_PID=""
}
guest_packages() {
  # What the build took from the network, read back from the image: the Alpine release, each apk
  # package with its version, and each pip package (the name of its dist-info folder).
  # An image that cannot be read (no debugfs, or no Alpine release in it) gives no line: packages=0.
  local img="$1" pydir release
  release="$(sudo debugfs -R 'cat /etc/alpine-release' "$img" 2>/dev/null | head -n 1 || true)"
  [[ -n "$release" ]] || return 0
  echo "alpine $release"
  sudo debugfs -R 'cat /lib/apk/db/installed' "$img" 2>/dev/null \
    | awk '/^P:/ {p = substr($0, 3)} /^V:/ {print "apk " p " " substr($0, 3)}'
  pydir="$(sudo debugfs -R 'ls -p /usr/lib' "$img" 2>/dev/null | awk -F/ '$6 ~ /^python3\./ {print $6}' | head -n 1)"
  if [[ -n "$pydir" ]]; then
    sudo debugfs -R "ls -p /usr/lib/$pydir/site-packages" "$img" 2>/dev/null \
      | awk -F/ '$6 ~ /\.dist-info$/ {sub(/\.dist-info$/, "", $6); print "pip " $6}'
  fi
}
e1_build_guest() {
  # The first call of a run (COPACK_E1_BUILD_GUEST=1): the guest image, from this tree, before the
  # server and any VM. Every cell of the run then reads this one image. The first line of the record
  # says which tree, daemon and image the run has, and the lines after it list the packages that the
  # build took from the network. The run script copies the first line into every row.
  local log="$RAW_DIR/guest_image_build_${STAMP}.log" rec="$RAW_DIR/guest_image_${STAMP}.txt"
  local commit="${COPACK_COMMIT:-}" daemon packages
  if [[ "$PRINT" == "1" ]]; then
    show sudo scripts/build_agent_rootfs.sh "$GUEST_REPOS" "$GUEST_ROOTFS"
    echo "DRY   its output goes to $log; the tree's commit, the daemon's sha256, the image's sha256 and the packages of the image go to $rec"
    return 0
  fi
  [[ -n "$commit" ]] || commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  daemon="$(sha256sum benchmarks/real_coding_sandbox_daemon.py | awk '{print $1}')"
  if [[ "$RUNTIME" != "firecracker" ]]; then
    echo "built=0 runtime=$RUNTIME commit=$commit daemon_sha256=$daemon image=none packages=0" > "$rec"
    echo "The guest image is not built: the $RUNTIME runtime has no guest image."
    return 0
  fi
  echo "Building the guest image from this tree, once for the run (log: $log)."
  sudo scripts/build_agent_rootfs.sh "$GUEST_REPOS" "$GUEST_ROOTFS" > "$log" 2>&1
  packages="$(guest_packages "$GUEST_ROOTFS")"
  {
    echo "built=1 runtime=$RUNTIME commit=$commit daemon_sha256=$daemon image_sha256=$(sudo sha256sum "$GUEST_ROOTFS" | awk '{print $1}') packages=$(printf '%s' "$packages" | grep -c . || true) packages_sha256=$(printf '%s\n' "$packages" | sha256sum | awk '{print $1}')"
    [[ -z "$packages" ]] || printf '%s\n' "$packages"
  } > "$rec"
}
e1_record_open_files() {
  # The limit that the cell asked for, and the soft limit that the harness's process and the stand-in
  # have, read from /proc a second after the harness's start. The run script copies the line into the row.
  local out="$RAW_DIR/open_files_${STAMP}_n${N}.txt" child harness_soft=none standin_soft=none
  if [[ "$PRINT" == "1" ]]; then
    echo "DRY read: the open-files limit of the harness's process and of the stand-in go to $out"
    return 0
  fi
  sleep 1
  # The harness itself, not sudo or a monitor process of sudo: the first process below this one
  # whose own name is a python. The harness's row has its own reading (nofile_soft, nofile_hard).
  local p="$HARNESS_PID" c
  child=""
  for _ in 1 2 3 4; do
    c="$(pgrep -P "$p" | head -n 1 || true)"
    [[ -n "$c" ]] || break
    p="$c"
    if tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q '^[^ ]*python'; then
      child="$p"
      break
    fi
  done
  if [[ -n "$child" ]]; then
    harness_soft="$(awk '/^Max open files/ {print $4}' "/proc/$child/limits" 2>/dev/null || echo none)"
  fi
  if [[ -n "$STANDIN_PID" ]]; then
    standin_soft="$(awk '/^Max open files/ {print $4}' "/proc/$STANDIN_PID/limits" 2>/dev/null || echo none)"
  fi
  echo "asked=$E1_NOFILE harness=$harness_soft standin=$standin_soft" > "$out"
}
e1_discard() {
  # After the cell's files are gone: the drive's free space, so that the next cell meets the same drive.
  [[ "$DISCARD" == "1" ]] || return 0
  if [[ "$PRINT" == "1" ]]; then
    show sudo fstrim /mnt/nvme
    return 0
  fi
  DISCARD_DUE=0  # one discard for each cell: the loop's, or the clean-up's when the cell ends there
  # No -v: its count of bytes has 12 digits for a trim of 93 to 931 GiB, which the leak rule refuses.
  # The file holds fstrim's own error text, if any, and its exit code.
  local rc=0
  sudo fstrim /mnt/nvme > "$RAW_DIR/discard_${STAMP}_n${N}.txt" 2>&1 || rc=$?
  echo "fstrim exit code $rc" >> "$RAW_DIR/discard_${STAMP}_n${N}.txt"
  return "$rc"
}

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
    if [[ "${E1:-0}" == "1" ]]; then
      # The guard removes what the record names below `sandboxes`, and `sandboxes`; then the rest.
      "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$SB_PARENT" --work-root "$WORK_DIR" || rc=1
      "${GUARD_E1[@]}" "$COPACK_PARENT_CGROUP" || rc=1
    else
      "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR" || rc=1
    fi
    PARENT_MADE=0
  fi
  # The server's own files of this lane.
  sudo rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
  rm -rf "${KV_DIR:?}"/* 2>/dev/null || true
  # A C cell: the phase table and the phase map of each server. Its KV folders are inside KV_DIR.
  if [[ "${C8:-0}" == "1" ]]; then
    local i
    for ((i = 0; i < C8_K; i++)); do
      sudo rm -f "${C8_SHMS[$i]}" "/dev/shm/coloc_agent_phases_s$i.json" 2>/dev/null || true
    done
  fi
  return "$rc"
}
cleanup() {
  [[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null || true
  # The gate's sampler ends when the fleet's stop file exists.
  if [[ -n "$GATE_PID" && -n "$FLEET_STOP" ]]; then
    touch "$FLEET_STOP" 2>/dev/null || true
  fi
  if [[ "${E1:-0}" == "1" ]]; then
    e1_stop_standin || true
  fi
  remove_this_size || echo "CLEANUP FAILED: see the lines above. Do not start the next run before it is clean." >&2
  # An E1 cell that ends here (a cut for time, a server that ended, a failed check after the
  # server's start) discards the drive too, so that the next cell meets the same drive.
  # A discard that fails ends the lane with exit code 1, so that the run script makes the cell void.
  if [[ "${E1:-0}" == "1" && "${DISCARD_DUE:-0}" == "1" ]] && ! e1_discard; then
    echo "The discard of the drive's free space failed in the clean-up (see $RAW_DIR/discard_${STAMP}_n${N}.txt). The cell is void." >&2
    exit 1
  fi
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

# The first call of an E1 run builds the guest image, before any server and any VM.
if [[ "$E1" == "1" && "$BUILD_GUEST" == "1" ]]; then
  e1_build_guest
fi

# --- 2c. A cell of test C (COPACK_C=1): one server for each list entry, all in one cell. ---
# This part takes the place of parts 2 and 3 and ends the lane. Its file names are those of an E1 cell
# with _s<i> for server i. Server i runs in the group server/s<i>; the group server holds no process.
# The clean start: part 1 has shown that no server answers at a port of the cell, that no offload file
# and no file in the KV folders exists, and that no firecracker process and no parent group is left.
# Before the servers the lane removes each server's phase table and makes its KV folder; after the
# fleet it stops every server, empties every KV folder, removes the groups, the offload files and the
# phase tables, and discards the drive. The times of the start and of the stop go to c8_times_<tag>_n<N>.json.
c8_secs() {
  # The seconds from $1 to $2 (two `date +%s.%N` readings), with 1 decimal place.
  awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", b - a }'
}
c8_server_cmd() {
  # The whole command of server $1, with its environment: C8_CMD. The dry print shows this same list.
  local i="$1" tiers="[]" cfg
  if [[ "${C8_FILE_TIERS[$i]}" == "1" ]]; then
    tiers="[{\"type\":\"fs\",\"root_dir\":\"${C8_KV_DIRS[$i]}\",\"n_read_threads\":16,\"n_write_threads\":16}]"
  fi
  cfg="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${C8_TIERS[$i]},\"block_size\":256,\"eviction_policy\":\"VLLMPhaseAwareCachePolicy\",\"cache_policy_module_path\":\"copack_agents.vllm_phase_policy\",\"secondary_tiers\":${tiers}}}"
  C8_CMD=(env -u COPACK_ACCESS_LOG -u COLOC_PHASE_MAP_PATH -u COLOC_PHASE_SHM_PATH -u COLOC_POLICY_MODE -u COLOC_POLICY_STATS_OUT
    "CUDA_VISIBLE_DEVICES=${C8_GPUS[$i]}" "COPACK_POLICY_MODE=${C8_RULES[$i]}" "COPACK_PHASE_SHM_PATH=${C8_SHMS[$i]}"
    "COPACK_PHASE_MAP_PATH=/dev/shm/coloc_agent_phases_s$i.json" "COPACK_POLICY_STATS_OUT=${C8_STATS[$i]}"
    "COPACK_KV_CHUNK_BYTES=$KV_CHUNK" "COPACK_HOLD_RELOAD_S_PER_BLOCK=$C8_HOLD"
    vllm serve "$MODEL" --host 127.0.0.1 --port "${C8_PORTS[$i]}" --max-model-len 28672 "--kv-cache-memory=$KV_MEM"
    --scheduling-policy fcfs --enable-prefix-caching --enable-prompt-tokens-details --kv-transfer-config "$cfg")
  if [[ -n "$EAGER_FLAG" ]]; then
    C8_CMD+=("$EAGER_FLAG")
  fi
}
c8_alive() {
  # Each server of this cell lives, by its own process id: another server can answer a health URL.
  local i
  for ((i = 0; i < C8_K; i++)); do
    if ! kill -0 "${C8_PIDS[$i]}" 2>/dev/null; then
      echo "This run's own server s$i (pid ${C8_PIDS[$i]}) is not alive $1. Stopping. Its log: ${C8_LOGS[$i]}" >&2
      exit 1
    fi
  done
}
c8_server_memory() {
  # The process id of server $1, for the run script's samplers, and the memory of its group at its
  # start, in KiB: one file each, as an E1 cell's two files with _s<i>.
  local i="$1" out="$RAW_DIR/server_memory_${STAMP}_n${N}_s$1.txt" cur shm
  if [[ "$PRINT" == "1" ]]; then
    echo "DRY read: memory.current and the line shmem of memory.stat of $CG/server/s$i go to $out, in KiB"
    echo "DRY the process id of server s$i goes to $RAW_DIR/server_pid_${STAMP}_n${N}_s$i.txt"
    return 0
  fi
  echo "${C8_PIDS[$i]}" > "$RAW_DIR/server_pid_${STAMP}_n${N}_s$i.txt"
  cur="$(cat "$CG/server/s$i/memory.current")"
  shm="$(awk '$1 == "shmem" {print $2}' "$CG/server/s$i/memory.stat")"
  echo "$((cur / 1024)) $((${shm:-0} / 1024))" > "$out"
  echo "The group of server s$i at its start: memory.current $((cur / 1024)) KiB, shmem $((${shm:-0} / 1024)) KiB."
}
c8_write_times() {
  # The times file of the cell, one JSON object, in seconds with 1 decimal place. start_s: from the
  # first server's launch to the last ready line. ready_s: each server's time from its launch to its
  # ready line. stop_s: from the stop signal to the end of the last server. empty_s: the time to empty
  # every KV folder and to discard. A value that is not measured yet is null.
  local i ready="" last="${C8_READY[0]}"
  for ((i = 0; i < C8_K; i++)); do
    ready+="${ready:+, }$(c8_secs "${C8_LAUNCH[$i]}" "${C8_READY[$i]}")"
    if awk -v a="${C8_READY[$i]}" -v b="$last" 'BEGIN { exit !(a > b) }'; then
      last="${C8_READY[$i]}"
    fi
  done
  printf '{"start_s": %s, "ready_s": [%s], "stop_s": %s, "empty_s": %s}\n' "$(c8_secs "${C8_LAUNCH[0]}" "$last")" \
    "$ready" "${C8_STOP_S:-null}" "${C8_EMPTY_S:-null}" > "$C8_TIMES"
}
c8_groups_empty() {
  local i
  for ((i = 0; i < C8_K; i++)); do
    [[ -z "$(cat "$CG/server/s$i/cgroup.procs" 2>/dev/null)" ]] || return 1
  done
}
c8_stop_servers() {
  # TERM to each server, by its process id. stop_s is the time until no process is left in any
  # group server/s<i>. After 120 s the group server ends by cgroup.kill, and after 30 s more the lane stops.
  local i t0 until
  t0="$(date +%s.%N)"
  for ((i = 0; i < C8_K; i++)); do
    kill -TERM "${C8_PIDS[$i]}" 2>/dev/null || true
  done
  until=$((SECONDS + 120))
  while ! c8_groups_empty; do
    if (( SECONDS >= until + 30 )); then
      echo "A server is still running 30 s after the cgroup.kill of $CG/server. Stopping." >&2
      exit 1
    fi
    if (( SECONDS >= until )) && [[ "${C8_KILLED:-0}" == "0" ]]; then
      echo "A server did not end within 120 s of its TERM: the group $CG/server ends by cgroup.kill." >&2
      echo 1 | sudo tee "$CG/server/cgroup.kill" >/dev/null || true
      C8_KILLED=1
    fi
    sleep 0.5
  done
  C8_STOP_S="$(c8_secs "$t0" "$(date +%s.%N)")"
}
if [[ "$C8" == "1" ]]; then
  N="$N_LIST"
  C8_TIMES="$RAW_DIR/c8_times_${STAMP}_n${N}.json"
  C8_PROBE_OUT="$RAW_DIR/c8_probe_${STAMP}_n${N}.csv"
  C8_LOGS=()
  C8_STATS=()
  for ((i = 0; i < C8_K; i++)); do
    C8_LOGS[$i]="$RAW_DIR/vllm_fc_pathfinder_${STAMP}_n${N}_s$i.log"
    C8_STATS[$i]="$RAW_DIR/stats_fc_pathfinder_${RUNTIME}_${STAMP}_s$i.json"
  done
  FLEET_START="$RAW_DIR/fleet_${STAMP}_n${N}.start"
  FLEET_STOP="$RAW_DIR/fleet_${STAMP}_n${N}.stop"
  GATE_OUT="$RAW_DIR/gate_${STAMP}_n${N}.json"
  C8_PHASE_FILES=()
  for ((i = 0; i < C8_K; i++)); do
    C8_PHASE_FILES+=("${C8_SHMS[$i]}" "/dev/shm/coloc_agent_phases_s$i.json")
  done
  C8_PROBE_CMD=("${NOFILE_WRAP[@]}" "$PY" -m benchmarks.c8_probe --servers "$C8_SERVERS_FILE" --prompts "$C8_PROBE"
    --out "$C8_PROBE_OUT")
  if [[ "$PRINT" == "1" ]]; then
    echo "DRY === C cell: $C8_K server(s), N=$N (runtime=$RUNTIME, seed=$SEED, mode=$MODE, evict=$EVICT, sched=$SCHED, sandbox budget $SB_CAP_MB MiB to the harness, no limit on the sandboxes' group) ==="
    show sudo rm -f "${C8_PHASE_FILES[@]}"
    show mkdir -p "${C8_KV_DIRS[@]}"
    echo "DRY cgroup write: +memory > /sys/fs/cgroup/cgroup.subtree_control"
    show sudo mkdir "${CG}"
    echo "DRY cgroup write: +memory > $CG/cgroup.subtree_control"
    show sudo mkdir "$CG/server"
    e1_groups
    echo "DRY cgroup write: +memory > $CG/server/cgroup.subtree_control"
    for ((i = 0; i < C8_K; i++)); do
      show sudo mkdir "$CG/server/s$i"
    done
    for ((i = 0; i < C8_K; i++)); do
      c8_server_cmd "$i"
      echo "DRY --- server s$i: GPU ${C8_GPUS[$i]}, port ${C8_PORTS[$i]}, rule ${C8_RULES[$i]}, CPU tier ${C8_TIERS[$i]} bytes, file tier ${C8_FILE_TIERS[$i]}, KV folder ${C8_KV_DIRS[$i]}, phase table ${C8_SHMS[$i]} ---"
      echo "DRY cgroup write: <pid of the shell of server s$i> > $CG/server/s$i/cgroup.procs"
      echo "DRY write: $C8_OOM > /proc/<pid of the shell of server s$i>/oom_score_adj"
      show "${C8_CMD[@]}"
      echo "DRY   the server's output goes to ${C8_LOGS[$i]}"
    done
    echo "DRY wait: up to 900 s for the last health URL (http://127.0.0.1:<port>/health), then each server of the cell must be alive"
    for ((i = 0; i < C8_K; i++)); do
      echo "DRY check: the log line 'Available KV cache memory' of server s$i must be $KV_MEM bytes within 1%; its GiB go to $RAW_DIR/kv_memory_${STAMP}_n${N}_s$i.txt"
      show "${GUARD[@]}" server-check --pid "<pid of server s$i>" --cgroup "$COPACK_PARENT_CGROUP/server/s$i"
      c8_server_memory "$i"
    done
    e1_drop_cache
    echo "DRY write: start_s and ready_s go to $C8_TIMES, with stop_s and empty_s null"
    show touch "$FLEET_START"
    show "${GATE_SAMPLER[@]}" --out "$GATE_OUT" --stop-file "$FLEET_STOP"
    echo "DRY command: one count of firecracker processes each second, to $VM_PROCS"
    SERVER_STARTED_UTC="<UTC time of the first server's start>"
    HARNESS=("${HARNESS_BASE[@]}" --server-started-utc "$SERVER_STARTED_UTC" --kv-cache-memory "$KV_MEM")
    if [[ "$C8_PROBE_ONLY" != "1" ]]; then
      echo "DRY the harness runs in the group $CG/driver:"
      show "${HARNESS[@]}" --n-list "$N_LIST"
      e1_record_open_files
    fi
    if [[ -n "$C8_PROBE" ]]; then
      echo "DRY the probe runs in the group $CG/driver, and its output goes to $RAW_DIR/c8_probe_${STAMP}_n${N}.out:"
      show "${C8_PROBE_CMD[@]}"
    fi
    show touch "$FLEET_STOP"
    echo "DRY check: each server of the cell must be alive after the fleet"
    echo "DRY stop: kill -TERM <pid of server s<i>> for each server; up to 120 s until no process is left in any group $CG/server/s<i>, then 1 > $CG/server/cgroup.kill and up to 30 s more"
    for ((i = 0; i < C8_K; i++)); do
      echo "DRY command: rm -rf ${C8_KV_DIRS[$i]}/*   (the KV files of server s$i)"
    done
    show "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$SB_PARENT" --work-root "$WORK_DIR"
    show "${GUARD_E1[@]}" "$COPACK_PARENT_CGROUP"
    echo "DRY command: sudo rm -f /dev/shm/vllm_offload_*.mmap*   (this run's own offload files)"
    echo "DRY command: rm -rf $KV_DIR/*   (this run's own KV folders)"
    show sudo rm -f "${C8_PHASE_FILES[@]}"
    e1_discard
    echo "DRY write: start_s, ready_s, stop_s and empty_s go to $C8_TIMES"
    echo "DRY RUN END of the pathfinder: nothing was made, started or stopped."
    exit 0
  fi
  # The clean start: no phase table of an earlier cell, and an empty KV folder for each server.
  # The KV folder itself was emptied above, with the phase files of the one-server cell.
  sudo rm -f "${C8_PHASE_FILES[@]}"
  mkdir -p "${C8_KV_DIRS[@]}"
  : > "$VM_PROCS"
  echo "+memory" | sudo tee /sys/fs/cgroup/cgroup.subtree_control >/dev/null || true
  sudo mkdir "${CG}"
  PARENT_MADE=1
  DISCARD_DUE=1
  echo "+memory" | sudo tee "$CG/cgroup.subtree_control" >/dev/null
  sudo mkdir "$CG/server"
  e1_groups
  echo "+memory" | sudo tee "$CG/server/cgroup.subtree_control" >/dev/null
  for ((i = 0; i < C8_K; i++)); do
    sudo mkdir "$CG/server/s$i"
  done
  echo "=== C cell: starting $C8_K LIVE vLLM servers inside $COPACK_PARENT_CGROUP/server/s<i> (runtime=$RUNTIME, seed=$SEED, N=$N) ==="
  SERVER_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  C8_PIDS=()
  C8_LAUNCH=()
  C8_READY=()
  for ((i = 0; i < C8_K; i++)); do
    c8_server_cmd "$i"
    C8_LAUNCH[$i]="$(date +%s.%N)"
    # The shell moves itself into the group of server i, sets its oom_score_adj, and then becomes the
    # server, so that every process of the server is in the group and has the value.
    (
      self="$BASHPID"
      join_group "server/s$i"
      echo "$C8_OOM" | sudo tee "/proc/$self/oom_score_adj" >/dev/null
      exec "${C8_CMD[@]}" > "${C8_LOGS[$i]}" 2>&1
    ) &
    C8_PIDS[$i]=$!
  done
  left="$C8_K"
  deadline=$((SECONDS + 900))
  while (( left > 0 )); do
    for ((i = 0; i < C8_K; i++)); do
      [[ -z "${C8_READY[$i]:-}" ]] || continue
      # At most 5 s for one answer: a port that takes the connection and does not answer must not
      # hold the loop past the 900 s.
      if curl -sf --max-time 5 "http://127.0.0.1:${C8_PORTS[$i]}/health" >/dev/null 2>&1; then
        C8_READY[$i]="$(date +%s.%N)"
        left=$((left - 1))
        echo "Server s$i is ready ($(c8_secs "${C8_LAUNCH[$i]}" "${C8_READY[$i]}") s)."
        continue
      fi
      if ! kill -0 "${C8_PIDS[$i]}" 2>/dev/null; then
        echo "Server s$i ended. Last lines of its log:" >&2
        tail -n 30 "${C8_LOGS[$i]}" >&2
        exit 1
      fi
    done
    (( left > 0 )) || break
    if (( SECONDS >= deadline )); then
      echo "$left of the $C8_K servers did not get ready within 900 s. Stopping. Their logs: $RAW_DIR/vllm_fc_pathfinder_${STAMP}_n${N}_s<i>.log" >&2
      exit 1
    fi
    sleep 1
  done
  c8_alive "after the ready lines"
  for ((i = 0; i < C8_K; i++)); do
    # The GPU KV memory of server i: its own log line against the flag.
    # vLLM 0.35.0 prints it in GiB with two decimals, with --kv-cache-memory as "reserved <n> GiB memory for KV
    # Cache as specified by kv_cache_memory_bytes" (vllm/v1/worker/gpu_worker.py:767-779), without the flag as
    # "Available KV cache memory: <n> GiB" (:866-868). The last of the two lines counts.
    gib="$(grep -o -E 'Available KV cache memory: [0-9.]+ GiB|reserved [0-9.]+ GiB memory for KV Cache as specified by kv_cache_memory_bytes' "${C8_LOGS[$i]}" | tail -n 1 | grep -o -E '[0-9.]+' | head -n 1)" || true
    if ! awk -v got="$gib" -v want="$KV_MEM" 'BEGIN { if (got == "") exit 1; d = got * 1073741824 - want; if (d < 0) d = -d; exit !(d <= want * 0.01) }'; then
      echo "The log line of server s$i gives ${gib:-<no such line>} GiB of KV cache memory, and the flag asked for $KV_MEM bytes. That is not within 1%. Stopping. The log: ${C8_LOGS[$i]}" >&2
      exit 1
    fi
    echo "$gib" > "$RAW_DIR/kv_memory_${STAMP}_n${N}_s$i.txt"
    "${GUARD[@]}" server-check --pid "${C8_PIDS[$i]}" --cgroup "$COPACK_PARENT_CGROUP/server/s$i"
    c8_server_memory "$i"
  done
  e1_drop_cache
  c8_write_times
  touch "$FLEET_START"
  "${GATE_SAMPLER[@]}" --out "$GATE_OUT" --stop-file "$FLEET_STOP" &
  GATE_PID=$!
  ( while true; do pgrep -c -x firecracker || true; sleep 1; done ) >> "$VM_PROCS" &
  SAMPLER_PID=$!
  HARNESS=("${HARNESS_BASE[@]}" --server-started-utc "$SERVER_STARTED_UTC" --kv-cache-memory "$KV_MEM")
  if [[ "$C8_PROBE_ONLY" != "1" ]]; then
    run_in_driver "${HARNESS[@]}" --n-list "$N_LIST" &
    HARNESS_PID=$!
    e1_record_open_files
  fi
  C8_PROBE_PID=""
  C8_PROBE_RC=0
  if [[ -n "$C8_PROBE" ]]; then
    run_in_driver "${C8_PROBE_CMD[@]}" > "$RAW_DIR/c8_probe_${STAMP}_n${N}.out" 2>&1 &
    C8_PROBE_PID=$!
  fi
  if [[ -n "$HARNESS_PID" ]]; then
    wait "$HARNESS_PID" || HARNESS_RC=$?
    HARNESS_PID=""
  fi
  if [[ -n "$C8_PROBE_PID" ]]; then
    wait "$C8_PROBE_PID" || C8_PROBE_RC=$?
  fi
  kill "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=""
  touch "$FLEET_STOP"
  wait "$GATE_PID" 2>/dev/null || echo "The gate's sampler ended with an error: the row has no gate numbers." >&2
  GATE_PID=""
  # A server that ended during the fleet means that the rows are not this run's proof.
  c8_alive "after the fleet"
  c8_stop_servers
  t0="$(date +%s.%N)"
  for ((i = 0; i < C8_K; i++)); do
    rm -rf "${C8_KV_DIRS[$i]:?}"/* 2>/dev/null || true
  done
  t1="$(date +%s.%N)"
  remove_this_size || { echo "The groups of the C cell cannot be removed, so the next cell would meet them. Stopping." >&2; exit 1; }
  t2="$(date +%s.%N)"
  if ! e1_discard; then
    echo "The discard of the drive's free space failed (see $RAW_DIR/discard_${STAMP}_n${N}.txt). The next cell would meet another drive. Stopping." >&2
    exit 1
  fi
  t3="$(date +%s.%N)"
  C8_EMPTY_S="$(awk -v a="$t0" -v b="$t1" -v c="$t2" -v d="$t3" 'BEGIN { printf "%.1f", (b - a) + (d - c) }')"
  c8_write_times
  echo "=== Rows: $OUT_CSV ==="
  if [[ "$C8_PROBE_RC" != "0" ]]; then
    echo "The probe ended with exit code $C8_PROBE_RC. Its output: $RAW_DIR/c8_probe_${STAMP}_n${N}.out" >&2
    exit 1
  fi
  echo "No verdict in a C cell. Exit code of the harness: $HARNESS_RC"
  exit "$HARNESS_RC"
fi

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
    show sudo mkdir "$CG/$SERVER_CHILD"
    if [[ "$E1" == "1" ]]; then
      e1_groups
    fi
    echo "DRY cgroup write: <pid of the server's shell> > $CG/$SERVER_CHILD/cgroup.procs"
    echo "DRY environment of the server: COLOC_PHASE_MAP_PATH=$PHASE_MAP COLOC_PHASE_SHM_PATH=$PHASE_SHM COLOC_POLICY_MODE=$EVICT COLOC_POLICY_STATS_OUT=$STATS_OUT COPACK_KV_CHUNK_BYTES=$KV_CHUNK${COPACK_ACCESS_LOG:+ COPACK_ACCESS_LOG=$COPACK_ACCESS_LOG}"
    show vllm serve "$MODEL" "${SERVER_ARGS[@]}" $EAGER_FLAG
    echo "DRY   the server's output goes to $SERVER_LOG"
    echo "DRY wait: up to 300 s for http://127.0.0.1:8000/health, then this run's own server must be alive"
    if [[ -n "$KV_MEM" ]]; then
      echo "DRY check: the server's log line 'Available KV cache memory' must be $KV_MEM bytes within 1%; its GiB go to $KV_MEM_OUT"
    fi
    show "${GUARD[@]}" server-check --pid "<pid of the server>" --cgroup "$COPACK_PARENT_CGROUP/$SERVER_CHILD"
    if [[ "$E1" == "1" ]]; then
      e1_server_memory
      e1_drop_cache
      if [[ "$USE_STANDIN" == "1" ]]; then
        e1_start_standin
      fi
    fi
    show touch "$FLEET_START"
    show "${GATE_SAMPLER[@]}" --out "$GATE_OUT" --stop-file "$FLEET_STOP"
    echo "DRY command: one count of firecracker processes each second, to $VM_PROCS"
    SERVER_STARTED_UTC="<UTC time of the server's start>"
    server_facts
    if [[ "$E1" == "1" ]]; then
      echo "DRY the harness runs in the group $CG/driver:"
    fi
    show "${HARNESS[@]}" --n-list "$N"
    if [[ "$E1" == "1" ]]; then
      e1_record_open_files
    fi
    if [[ "$USE_STANDIN" == "1" ]]; then
      echo "DRY command: kill -TERM <pid of this run's stand-in>; its exit code goes to $RAW_DIR/llm_standin_${STAMP}_n${N}.rc"
    fi
    show touch "$FLEET_STOP"
    if [[ "$E1" == "1" ]]; then
      show "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$SB_PARENT" --work-root "$WORK_DIR"
      show "${GUARD_E1[@]}" "$COPACK_PARENT_CGROUP"
    else
      show "${GUARD[@]}" cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR"
    fi
    echo "DRY command: sudo rm -f /dev/shm/vllm_offload_*.mmap*   (this run's own offload files)"
    echo "DRY command: rm -rf $KV_DIR/*   (this run's own KV files)"
    if [[ "$E1" == "1" ]]; then
      e1_discard
    fi
    echo "DRY rule: a larger fleet runs only if this row's end_cause is target_reached and the harness's exit code is 0"
    continue
  fi
  # The server in the child "llm", the sandboxes in a child that the harness makes.
  echo "+memory" | sudo tee /sys/fs/cgroup/cgroup.subtree_control >/dev/null || true
  sudo mkdir "$CG"
  PARENT_MADE=1
  DISCARD_DUE=1  # from here on, the end of this cell discards the drive, also an end through the clean-up
  echo "+memory" | sudo tee "$CG/cgroup.subtree_control" >/dev/null
  sudo mkdir "$CG/$SERVER_CHILD"
  if [[ "$E1" == "1" ]]; then
    e1_groups
  fi

  echo "=== N=$N: starting LIVE vLLM inside $COPACK_PARENT_CGROUP/$SERVER_CHILD (runtime=$RUNTIME, seed=$SEED, enforce_eager=$COPACK_ENFORCE_EAGER, mode=$MODE, evict=$EVICT, sandbox budget $SB_CAP_MB MiB, CPU tier $CPU_TIER bytes) ==="
  # The shell below moves itself into the server's cgroup and then becomes the
  # server. So the server is inside from its first process on.
  # $EAGER_FLAG is unquoted on purpose: an empty value adds no argument.
  # The time of the server's start, in whole seconds. The fleet harness reads the server's
  # side back only from lines and files that are not older than it.
  SERVER_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    self="$BASHPID"
    if [[ "$E1" == "1" ]]; then
      join_group "$SERVER_CHILD"
    else
      echo "$self" | sudo tee "$CG/llm/cgroup.procs" >/dev/null
    fi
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
    # vLLM 0.35.0 prints it in GiB with two decimals, with --kv-cache-memory as "reserved <n> GiB memory for KV
    # Cache as specified by kv_cache_memory_bytes" (vllm/v1/worker/gpu_worker.py:767-779), without the flag as
    # "Available KV cache memory: <n> GiB" (:866-868). The last of the two lines counts.
    KV_GIB="$(grep -o -E 'Available KV cache memory: [0-9.]+ GiB|reserved [0-9.]+ GiB memory for KV Cache as specified by kv_cache_memory_bytes' "$SERVER_LOG" | tail -n 1 | grep -o -E '[0-9.]+' | head -n 1)" || true
    if ! awk -v got="$KV_GIB" -v want="$KV_MEM" 'BEGIN { if (got == "") exit 1; d = got * 1073741824 - want; if (d < 0) d = -d; exit !(d <= want * 0.01) }'; then
      echo "The server's log line gives ${KV_GIB:-<no such line>} GiB of KV cache memory, and the flag asked for $KV_MEM bytes. That is not within 1%. Stopping. The log: $SERVER_LOG" >&2
      exit 1
    fi
    echo "KV memory of the server: $KV_GIB GiB in its log line, $KV_MEM bytes asked for: within 1%."
    echo "$KV_GIB" > "$KV_MEM_OUT"
  fi
  # End of the KV memory check.
  # Every process of the server must be inside its cgroup, or the rows count less than the server.
  "${GUARD[@]}" server-check --pid "$VLLM_PID" --cgroup "$COPACK_PARENT_CGROUP/$SERVER_CHILD"
  # An E1 cell: the server's own memory at its start, the cache drop, and the stand-in.
  if [[ "$E1" == "1" ]]; then
    e1_server_memory
    e1_drop_cache
    if [[ "$USE_STANDIN" == "1" ]]; then
      e1_start_standin
    fi
  fi

  # The fleet, with one count of firecracker processes each second as a second witness,
  # and read-only samples of the gate. The two fleet files are the fleet's time window.
  touch "$FLEET_START"
  "${GATE_SAMPLER[@]}" --out "$GATE_OUT" --stop-file "$FLEET_STOP" &
  GATE_PID=$!
  ( while true; do pgrep -c -x firecracker || true; sleep 1; done ) >> "$VM_PROCS" &
  SAMPLER_PID=$!
  server_facts
  if [[ "$E1" == "1" ]]; then
    run_in_driver "${HARNESS[@]}" --n-list "$N" &
  else
    "${HARNESS[@]}" --n-list "$N" &
  fi
  HARNESS_PID=$!
  if [[ "$E1" == "1" ]]; then
    e1_record_open_files
  fi
  wait "$HARNESS_PID" || HARNESS_RC=$?
  HARNESS_PID=""
  e1_stop_standin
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
  if [[ "$E1" == "1" ]] && ! e1_discard; then
    echo "The discard of the drive's free space failed (see $RAW_DIR/discard_${STAMP}_n${N}.txt). The next cell would meet another drive. Stopping." >&2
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
