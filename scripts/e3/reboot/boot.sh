#!/usr/bin/env bash
# E3: the script of the two boot units. After every boot of the experiment's machine it
# sets the node's shutdown timer again from the launch's fixed end time, and only then
# starts reboot_flow.py, which runs the host setup that a reboot drops, mounts the
# experiment's drive, checks the state and goes on with the plan.
#
#   boot.sh timer   steps 0 and 1 only (copack-e3-timer.service: early, with no network)
#   boot.sh         steps 0, 1 and 2  (copack-e3-boot.service: after the network)
#
# Order, and why:
#   0. A machine that the marker file does not name is left alone: nothing is done.
#   1. The shutdown timer. Before it, this script only reads. The end time is
#      E3_END_EPOCH, exactly 10 digits of seconds. A clock at or past it powers the machine
#      off now. Five minutes and no plan when: the settings cannot be read by the one
#      grammar, the end is not 10 digits, the end is more than 12 hours ahead, or the
#      clock cannot be read as 13 digits of ms. The timer counts from the later of the
#      clock and last-epoch-ms, and that time is written back at every boot.
#   2. reboot_flow.py boot.
# Powering off, in this order, each one when the one before it is missing or fails:
#   with a delay: shutdown -h +N (checked in the schedule file); systemd-run --on-active
#   with systemctl poweroff; then power off now.
#   now: shutdown -h now; systemctl poweroff; systemctl poweroff --force --force.
# Every system path is taken under E3_ROOT (not set on the machine), so a test gives a
# folder with stand-ins for shutdown, date and the rest.
set -u
export LC_ALL=C     # patterns and ranges below are bytes

ROOT="${E3_ROOT:-}"
ROOT="${ROOT%/}"
ETC="$ROOT/etc/copack-e3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHUTDOWN="$ROOT/usr/sbin/shutdown"
SYSTEMCTL="$ROOT/usr/bin/systemctl"
SYSTEMD_RUN="$ROOT/usr/bin/systemd-run"
SCHEDULED="$ROOT/run/systemd/shutdown/scheduled"
MAX_AHEAD_S=43200                         # as MAX_AHEAD_S in reboot_flow.py
END_FORM='^[1-9][0-9]{9}$'                # seconds since 1970, exactly 10 digits
MS_FORM='^[1-9][0-9]{12}$'                # ms since 1970, exactly 13 digits
ID_FORM='^[0-9A-Za-z-]{1,64}$'
BLANKS=$' \t\r'
LINE_FORM=$'^[ -~\t]*$'
PAIR=$'^([A-Za-z_][A-Za-z0-9_]*)=([ -~\t]*)$'

# pairs FILE: read a file of KEY=VALUE lines into PAIRS. One grammar, the same as
# read_pairs in reboot_flow.py: plain ASCII; a line is empty, or starts with '#', or is
# KEY=VALUE with the key at column 0 and no blank before '='; blanks at a line's end are
# dropped. A key that is there twice, any other line, a NUL byte and any byte outside
# printable ASCII and tab refuse the whole file (status 1, PAIRS empty). The file is read,
# never run.
declare -A PAIRS=()
pairs() {
  local line
  PAIRS=()
  [[ -f "$1" && -r "$1" ]] || return 1
  if IFS= read -r -d '' line < "$1"; then return 1; fi      # a NUL byte
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%"${line##*[!$BLANKS]}"}"
    # The line's bytes first, then the comment test: a comment hides no byte.
    if ! [[ "$line" =~ $LINE_FORM ]]; then
      PAIRS=()
      return 1
    fi
    [[ -z "$line" || "$line" == '#'* ]] && continue
    if ! [[ "$line" =~ $PAIR ]] || [[ -n "${PAIRS[${BASH_REMATCH[1]}]+x}" ]]; then
      PAIRS=()
      return 1
    fi
    PAIRS[${BASH_REMATCH[1]}]="${BASH_REMATCH[2]}"
  done < "$1"
  return 0
}

# machine_id FILE: the one line of the file. Status 1 when the file is anything else.
machine_id() {
  local line id="" n=0
  [[ -f "$1" && -r "$1" ]] || return 1
  if IFS= read -r -d '' line < "$1"; then return 1; fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%"${line##*[!$BLANKS]}"}"
    n=$(( n + 1 ))
    if (( n == 1 )); then id="$line"; elif [[ -n "$line" ]]; then return 1; fi
  done < "$1"
  [[ "$id" =~ $ID_FORM ]] || return 1
  printf '%s' "$id"
}

# 0. Only the experiment's machine: the marker must hold this machine's id.
MACHINE="$(machine_id "$ROOT/etc/machine-id")" || MACHINE=""
pairs "$ETC/host.marker" || true
if [[ -z "$MACHINE" || "${PAIRS[machine_id]-}" != "$MACHINE" ]]; then
  echo "e3 boot: no marker file names this machine as the experiment's: nothing was done" >&2
  exit 3
fi

# Stamps on disk are in ms (reboot_flow.py says why); the timer itself counts in seconds.
NOW_MS="$("$ROOT/usr/bin/date" -u +%s%3N 2>/dev/null)"
SETTINGS_OK=1
pairs "$ETC/reboot.env" || SETTINGS_OK=0
END="${PAIRS[E3_END_EPOCH]-}"
STATE_DIR="${PAIRS[E3_STATE_DIR]-}"
[[ "$STATE_DIR" == /* ]] || STATE_DIR="$ROOT/var/lib/copack-e3"
LAST_MS=""
[[ -f "$STATE_DIR/last-epoch-ms" && -r "$STATE_DIR/last-epoch-ms" ]] && IFS= read -r LAST_MS < "$STATE_DIR/last-epoch-ms"
[[ "$LAST_MS" =~ $MS_FORM ]] || LAST_MS=""

# Until the timer is set nothing is written: the lines for the log wait in NOTES.
NOTES=()
say() {
  echo "e3 boot: $1" >&2
  NOTES+=("$1")
}
write_notes() {
  local text at="unknown"
  [[ "$NOW_MS" =~ $MS_FORM ]] && at="$NOW_MS"
  mkdir -p "$STATE_DIR" || return 0
  for text in ${NOTES[@]+"${NOTES[@]}"}; do
    echo "boot.sh epoch_ms=$at $text" >> "$STATE_DIR/reboot.log"
  done
  NOTES=()
}

# Power off now: three ways in order, each when the one before is missing or fails.
power_off_now() {
  local how="no way to power off worked"
  if [[ -x "$SHUTDOWN" ]] && "$SHUTDOWN" -h now; then
    how="shutdown -h now"
  elif [[ -x "$SYSTEMCTL" ]] && "$SYSTEMCTL" poweroff; then
    how="systemctl poweroff"
  elif [[ -x "$SYSTEMCTL" ]] && "$SYSTEMCTL" poweroff --force --force; then
    how="systemctl poweroff --force --force"
  fi
  say "$1: power off now ($how)"
  write_notes
  exit 1
}

# timer_is MIN: the schedule file names a power-off at now + MIN minutes, give or take
# 2 minutes. An older schedule that shutdown did not replace does not pass.
timer_is() {
  local line usec="" mode="" want
  [[ -r "$SCHEDULED" ]] || return 1
  while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
      USEC=*) usec="${line#USEC=}" ;;
      MODE=*) mode="${line#MODE=}" ;;
    esac
  done < "$SCHEDULED"
  [[ "$mode" == poweroff ]] || return 1
  [[ "$NOW_MS" =~ $MS_FORM ]] || return 0       # no clock to compare with
  [[ "$usec" =~ ^[1-9][0-9]{15}$ ]] || return 1
  want=$(( NOW_MS / 1000 + $1 * 60 ))
  (( usec / 1000000 >= want - 120 && usec / 1000000 <= want + 120 ))
}

# set_timer MIN: shutdown, and when that sets nothing, a systemd timer.
set_timer() {
  if [[ -x "$SHUTDOWN" ]] && "$SHUTDOWN" -h "+$1" && timer_is "$1"; then
    return 0
  fi
  say "shutdown -h +$1 set no timer for that time: systemd-run instead"
  [[ -x "$SYSTEMD_RUN" && -x "$SYSTEMCTL" ]] || return 1
  "$SYSTEMD_RUN" --on-active="$(( $1 * 60 ))" "$SYSTEMCTL" poweroff
}

# 1. The shutdown timer, before anything of the plan.
WHY=""          # why there is no plan
CLOCK_MS=""
if [[ "$NOW_MS" =~ $MS_FORM ]]; then
  # The later of the clock and the last time that this machine wrote down: a clock that a
  # reboot set back must not move the timer out.
  CLOCK_MS="$NOW_MS"
  if [[ -n "$LAST_MS" ]] && (( LAST_MS > NOW_MS )); then
    CLOCK_MS="$LAST_MS"
    say "the clock is before last-epoch-ms: the timer counts from last-epoch-ms"
  fi
else
  WHY="the clock cannot be read as 13 digits of ms"
fi
if [[ -z "$WHY" ]] && (( SETTINGS_OK == 0 )); then
  WHY="the settings file cannot be read (KEY=VALUE lines, no key twice, plain ASCII)"
fi
if [[ -z "$WHY" ]] && ! [[ "$END" =~ $END_FORM ]]; then
  WHY="E3_END_EPOCH is not exactly 10 digits of seconds"
fi
if [[ -z "$WHY" ]]; then
  LEFT=$(( END - CLOCK_MS / 1000 ))
  if (( LEFT < 60 )); then
    power_off_now "the clock is at or past the launch's end"
  fi
  if (( LEFT > MAX_AHEAD_S )); then
    WHY="E3_END_EPOCH is more than 12 hours ahead"
  fi
fi
if [[ -n "$WHY" ]]; then
  MIN=5
else
  MIN=$(( LEFT / 60 ))
fi
set_timer "$MIN" || power_off_now "no shutdown timer could be set"
# The timer is set. Keep the time for the next boot (reboot_flow.py writes it again, synced).
if [[ -n "$CLOCK_MS" ]] && mkdir -p "$STATE_DIR" && printf '%s\n' "$CLOCK_MS" > "$STATE_DIR/last-epoch-ms.boot"; then
  mv -f "$STATE_DIR/last-epoch-ms.boot" "$STATE_DIR/last-epoch-ms"
fi
if [[ -n "$WHY" ]]; then
  say "$WHY: shutdown in 5 minutes, no plan"
  write_notes
  exit 1
fi
write_notes
if [[ "${1:-}" == timer ]]; then
  exit 0
fi
if (( $# > 0 )); then
  echo "e3 boot: unknown argument: the timer is set, no plan" >&2
  exit 2
fi

# 2. The rest of the flow.
export E3_TIMER_NOTE="+${MIN}min"
exec python3 "$HERE/reboot_flow.py" boot --boot-epoch-ms "$NOW_MS"
