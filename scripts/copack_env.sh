#!/usr/bin/env bash
# Shared checks of the environment for the run scripts. Source it, then call copack_env_init.
# No run script sources this file yet: each run script has its own copy of these checks.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/copack_env.sh"
#   copack_env_init                 # checks and exports; a bad setting ends the script with code 2
#   sudo env "${COPACK_ENV[@]}" python3 -m benchmarks....
#
# Sourcing the file defines functions and finds the repo folder. It writes and exports nothing.
# After copack_env_init:
#   SEED                   the run seed: COPACK_SEED, default 42
#   PYTHONHASHSEED         0, exported, so the server and the harness hash strings the same way
#   COPACK_EXPERIMENT_ID   DRY (the default), OLD, or E, two digits and an optional letter
#   COPACK_ENFORCE_EAGER   0 or 1, default 1
#   COPACK_PROVENANCE_FAKE 0 or 1, default 0
#   COPACK_RAW_DIR         the folder for raw logs, default raw. It is never inside a results folder.
#   RAW_DIR                <COPACK_RAW_DIR>/runs/<experiment id>, as an absolute path with every
#                          link followed. A value of COPACK_RAW_DIR that is not absolute is taken
#                          from the repo folder.
#   RESULTS_DIR            results/runs/<experiment id> of the repo folder, as an absolute path
#   COPACK_ENV             an array of NAME=value for `sudo env`, because sudo drops the environment
#
# A planned experiment id needs COPACK_LEAK_PATTERNS_FILE, the file of this site's extra leak
# patterns. An empty file is a valid answer. DRY and OLD go on without it, with one warning line.
# The Python side of the same rules is copack_agents/leak_check.py and copack_agents/provenance.py.

copack_die() {
  echo "ERROR: $*" >&2
  exit 2
}

# The repo folder is the one above this file. It is found here, when the file is sourced, so a
# script that changes its working folder before copack_env_init still gets the same folder.
_copack_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd -P)" || _copack_repo=""

# copack_switch NAME DEFAULT: an on-off variable holds 0 or 1. Unset or empty means the default.
copack_switch() {
  local name="$1" value="${!1:-}"
  [[ -n "$value" ]] || value="$2"
  case "$value" in
    0|1) ;;
    *) copack_die "$name must be 0 or 1" ;;
  esac
  export "$name=$value"
}

copack_check_seed() {
  SEED="${COPACK_SEED:-42}"
  [[ "$SEED" =~ ^[0-9]+$ ]] || copack_die "COPACK_SEED must be an integer of 0 or more"
}

copack_check_experiment_id() {
  # In the C locale [a-z] is the 26 ASCII letters. In another locale it can take more.
  local LC_ALL=C
  export COPACK_EXPERIMENT_ID="${COPACK_EXPERIMENT_ID:-DRY}"
  [[ "$COPACK_EXPERIMENT_ID" =~ ^(DRY|OLD|E[0-9][0-9][a-z]?)$ ]] \
    || copack_die "COPACK_EXPERIMENT_ID must be DRY, OLD, or E and two digits with an optional letter"
  [[ -n "$_copack_repo" ]] || copack_die "the repo folder cannot be found"
  # An absolute path, so the rows go to results/ of the repo from any working folder.
  RESULTS_DIR="$_copack_repo/results/runs/$COPACK_EXPERIMENT_ID"
}

copack_check_patterns_file() {
  if [[ -n "${COPACK_LEAK_PATTERNS_FILE:-}" ]]; then
    [[ -f "$COPACK_LEAK_PATTERNS_FILE" && -r "$COPACK_LEAK_PATTERNS_FILE" ]] \
      || copack_die "COPACK_LEAK_PATTERNS_FILE names a file that cannot be read"
    export COPACK_LEAK_PATTERNS_FILE
  elif [[ "$COPACK_EXPERIMENT_ID" != "DRY" && "$COPACK_EXPERIMENT_ID" != "OLD" ]]; then
    copack_die "a planned experiment needs COPACK_LEAK_PATTERNS_FILE; an empty file is a valid answer"
  else
    echo "warning: COPACK_LEAK_PATTERNS_FILE is not set; only the tracked leak patterns are checked" >&2
  fi
}

copack_check_block() {
  [[ -z "${COPACK_BLOCK:-}" ]] && return 0
  [[ "$COPACK_BLOCK" =~ ^[1-9][0-9]*$ ]] || copack_die "COPACK_BLOCK must be an integer of 1 or more"
  export COPACK_BLOCK
}

# Raw logs (a server log, console output, a row that was refused) are not checked against the
# leak patterns, so their folder is never inside a results folder. The same rule, with the same
# answer as text, is raw_dir in copack_agents/provenance.py.
copack_check_raw_dir() {
  export COPACK_RAW_DIR="${COPACK_RAW_DIR:-raw}"
  local repo="$_copack_repo" raw results here
  [[ -n "$repo" ]] || copack_die "the repo folder cannot be found"
  # A value that is not absolute is taken from the repo folder, not from the working folder.
  case "$COPACK_RAW_DIR" in
    /*) raw="$COPACK_RAW_DIR/runs/$COPACK_EXPERIMENT_ID" ;;
    *) raw="$repo/$COPACK_RAW_DIR/runs/$COPACK_EXPERIMENT_ID" ;;
  esac
  # `realpath -m` (a path that need not exist yet) is from GNU coreutils. The benchmark hosts
  # are Ubuntu, which has it. It follows every link on the path, also a link at <raw>/runs.
  raw="$(realpath -m -- "$raw")" || copack_die "COPACK_RAW_DIR cannot be resolved"
  results="$(realpath -m -- "$repo/results")"
  here="$(realpath -m -- "$PWD/results")"
  # Refused: a folder named results anywhere on the resolved path, results/ of the repo and
  # results/ of the working folder (each can be a link, so each is resolved too).
  if [[ "$raw/" == */results/* || "$raw" == "$results" || "$raw" == "$results"/* \
        || "$raw" == "$here" || "$raw" == "$here"/* ]]; then
    copack_die "COPACK_RAW_DIR must not be results/ or a folder in a results folder, also through a link; raw logs are not checked"
  fi
  RAW_DIR="$raw"
}

# copack_env_list [NAME ...]: fill COPACK_ENV with PYTHONHASHSEED=0 and every contract variable
# that is set, plus the extra names given.
copack_env_list() {
  local name
  COPACK_ENV=("PYTHONHASHSEED=0")
  for name in COPACK_SEED COPACK_ENFORCE_EAGER COPACK_EXPERIMENT_ID COPACK_HOST_CLASS \
              COPACK_INSTANCE_TYPE COPACK_GPU_CLASS COPACK_PROVENANCE_FAKE COPACK_ACCESS_LOG \
              COPACK_LEAK_PATTERNS_FILE COPACK_MODEL_ROOT COPACK_RAW_DIR COPACK_BLOCK \
              COPACK_COMMIT COPACK_PATCH_SHA "$@"; do
    if [[ -n "${!name+set}" ]]; then
      COPACK_ENV+=("$name=${!name}")
    fi
  done
}

copack_env_init() {
  export PYTHONHASHSEED=0
  copack_check_seed
  copack_switch COPACK_ENFORCE_EAGER 1
  copack_switch COPACK_PROVENANCE_FAKE 0
  copack_check_experiment_id
  copack_check_patterns_file
  copack_check_block
  copack_check_raw_dir
  copack_env_list "$@"
}
