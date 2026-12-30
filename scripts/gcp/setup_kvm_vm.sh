#!/usr/bin/env bash
# Setup script for GCP nested-KVM VM (n2-standard-32 / n2-standard-16 + Local NVMe SSDs)
# Configures RAID-0 XFS reflink=1 WITHOUT online -o discard, installs Firecracker & vmlinux,
# raises sysctls for 1,024+ VMs, and compiles all 4 C helpers with -Werror.
#
# Switches (all optional; with none set the script does what it always did):
#   SWAP_GB=<n>      size of the swap file in GiB (default 32; 0 = no swap file)
#   SWAP_RESIZE=1    replace an existing swap file whose size differs from SWAP_GB
#   SETUP_STEPS=...  space-separated steps to run: packages nvme limits swap tuned
#                    hugepages taps firecracker build fio tests (default "all"; "tuned",
#                    "hugepages" and "taps" run only when named)
#   TUNED_SWAP=1     in the "tuned" step save the host's zswap, shrinker and MGLRU
#                    settings and turn them on; 0 = put the saved settings back
#   TUNED_STATE_FILE where the tuned step saves them (default $MOUNT_DIR/coloc/tuned-swap.saved)
#   LOCAL_DRIVES     the local drives for $MOUNT_DIR (default: free disks whose model
#                    matches LOCAL_MODEL_RE); the nvme step stops when it finds none
#   ALLOW_ROOT_DISK=1  let the steps that write under $MOUNT_DIR go on when it is not a
#                    mounted file system (default: they stop)
#   DRY_RUN=1        print each command that changes the host, and run none of them
#   HUGEPAGES_2M=<n> in the "hugepages" step (only when named): the host's pool of 2 MiB
#                    huge pages, for the page-size cells; 0 gives the pool back
#   TAP_COUNT=<n>    in the "taps" step (only when named): make the tap devices
#                    ${TAP_PREFIX}0 .. ${TAP_PREFIX}<n-1> (TAP_PREFIX default fctap) for the
#                    network-device cell; TAP_REMOVE=1 removes them
#
# What the script changes on the host, and what it does not put back:
#   limits     six sysctls: fs.mount-max=500000, fs.file-max=2097152,
#              fs.inotify.max_user_instances=65536, vm.max_map_count=524288,
#              kernel.pid_max=4194304 and vm.unprivileged_userfaultfd=1. The last one
#              lets a process without privileges use userfaultfd, which is a security
#              setting. Not put back; a reboot clears the sysctls.
#   nvme       a RAID-0 array (two or more free local drives) and an XFS file system,
#              mounted at $MOUNT_DIR. Not put back.
#   swap       a swap file of SWAP_GB GiB at $MOUNT_DIR/swapfile, turned on. Not put back.
#   hugepages  the pool of 2 MiB huge pages (vm.nr_hugepages). The value that the host
#              had is not saved, so HUGEPAGES_2M=0 leaves the host with no pool.
#   tuned      zswap, its shrinker and MGLRU. Saved first; TUNED_SWAP=0 puts them back.
#   taps       tap devices. TAP_REMOVE=1 removes them.
#   packages, firecracker  installed packages, Firecracker and a kernel. Not removed.
set -euo pipefail

MOUNT_DIR="${MOUNT_DIR:-/mnt/nvme}"
FC_VERSION="${FC_VERSION:-v1.11.0}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
SWAP_GB="${SWAP_GB:-32}"
SWAP_RESIZE="${SWAP_RESIZE:-0}"
SETUP_STEPS="${SETUP_STEPS:-all}"
TUNED_SWAP="${TUNED_SWAP:-1}"
DRY_RUN="${DRY_RUN:-0}"
ALLOW_ROOT_DISK="${ALLOW_ROOT_DISK:-0}"
TAP_REMOVE="${TAP_REMOVE:-0}"

# An on-off switch takes 0 or 1 only. Any other value stops the script here,
# before any step: DRY_RUN=true must not run for real.
for switch in DRY_RUN SWAP_RESIZE ALLOW_ROOT_DISK TUNED_SWAP TAP_REMOVE; do
  case "${!switch}" in
    0|1) ;;
    *)
      echo "$switch must be 0 or 1, got '${!switch}'" >&2
      exit 2
      ;;
  esac
done

if ! [[ "$SWAP_GB" =~ ^[0-9]+$ ]]; then
  echo "SWAP_GB must be a whole number of GiB, got '$SWAP_GB'" >&2
  exit 2
fi

# run CMD...: run the command, or only print it in a dry run.
run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "+ $*"
  else
    "$@"
  fi
}

# want STEP: true when the step was asked for.
want() {
  if [[ " $SETUP_STEPS " == *" $1 "* ]]; then
    return 0
  fi
  # tuned, hugepages and taps change the host for one kind of cell: only when named.
  [[ " $SETUP_STEPS " == *" all "* && "$1" != "tuned" && "$1" != "hugepages" && "$1" != "taps" ]]
}

# write_sys VALUE PATH: write a kernel setting as root, or print it in a dry run.
write_sys() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "+ echo $1 | sudo tee $2"
  elif [[ -e "$2" ]]; then
    echo "$1" | sudo tee "$2" >/dev/null
  else
    echo "WARNING: $2 does not exist on this kernel" >&2
  fi
}

# find_local_drives: fill LOCAL_SSDS with free local drives, BUSY_SSDS with local
# drives that already hold something, and BUSY_WHERE with where those are mounted.
# Reads lsblk only. LSBLK_BIN lets a test give a recorded listing.
find_local_drives() {
  local lsblk="${LSBLK_BIN:-lsblk}" line root="" n p
  declare -gA PK=() TY=() MP=() MO=() SIG=()
  local NAME PKNAME TYPE MOUNTPOINT MODEL FSTYPE PTTYPE
  LOCAL_SSDS=()
  BUSY_SSDS=()
  BUSY_WHERE=""
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    NAME="" PKNAME="" TYPE="" MOUNTPOINT="" MODEL="" FSTYPE="" PTTYPE=""
    # KEY="value" pairs; lsblk writes a quote inside a value as \x22. Parsed, not eval'd.
    local rest="$line" key val
    while [[ "$rest" =~ ^[[:space:]]*([A-Z:]+)=\"([^\"]*)\"(.*)$ ]]; do
      key="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"; rest="${BASH_REMATCH[3]}"
      case "$key" in
        NAME) NAME="$val" ;; PKNAME) PKNAME="$val" ;; TYPE) TYPE="$val" ;;
        MOUNTPOINT) MOUNTPOINT="$val" ;; MODEL) MODEL="$val" ;;
        FSTYPE) FSTYPE="$val" ;; PTTYPE) PTTYPE="$val" ;;
      esac
    done
    [[ -n "$NAME" ]] || continue
    TY[$NAME]="$TYPE"
    MO[$NAME]="$MODEL"
    # A file system, swap, a RAID or LVM member signature (FSTYPE) or a partition table
    # (PTTYPE) on the device itself. A drive that holds one is in use, also with no mount.
    [[ -n "$FSTYPE$PTTYPE" ]] && SIG[$NAME]="${FSTYPE:-$PTTYPE}"
    [[ -n "$PKNAME" ]] && PK[$NAME]="${PK[$NAME]:-} $PKNAME"
    [[ -n "$MOUNTPOINT" ]] && MP[$NAME]="${MP[$NAME]:-} $MOUNTPOINT"
  done < <("$lsblk" -n -P -o NAME,PKNAME,TYPE,FSTYPE,PTTYPE,MOUNTPOINT,MODEL)
  # The disk that holds /: walk up from the device mounted at / to its disk.
  for n in "${!MP[@]}"; do
    if [[ " ${MP[$n]} " == *" / "* ]]; then root="$n"; fi
  done
  local -A root_disks=()
  local todo="$root"
  while [[ -n "$todo" ]]; do
    n="${todo%% *}"; todo="${todo#"$n"}"; todo="${todo# }"
    if [[ "${TY[$n]:-}" == "disk" ]]; then root_disks[$n]=1; fi
    for p in ${PK[$n]:-}; do todo="$todo $p"; done
    todo="${todo# }"
  done
  local model_re="${LOCAL_MODEL_RE:-Instance Storage|nvme_card|EphemeralDisk}"
  for n in $(printf '%s\n' "${!TY[@]}" | sort); do
    [[ "${TY[$n]}" == "disk" ]] || continue
    [[ -z "${root_disks[$n]:-}" ]] || continue
    if [[ -n "${LOCAL_DRIVES:-}" ]]; then
      [[ " $LOCAL_DRIVES " == *" /dev/$n "* || " $LOCAL_DRIVES " == *" $n "* ]] || continue
    else
      [[ "${MO[$n]}" =~ $model_re ]] || continue
    fi
    # In use: it has a mount, it holds a signature that lsblk knows, or something
    # (partition, volume, array) sits on it.
    local used="${MP[$n]:-}${SIG[$n]:+ holds ${SIG[$n]}}" c
    for c in "${!PK[@]}"; do
      if [[ " ${PK[$c]} " == *" $n "* ]]; then
        used="$used held"
        [[ -n "${MP[$c]:-}" ]] && BUSY_WHERE="$BUSY_WHERE${BUSY_WHERE:+, }$c at${MP[$c]}"
      fi
    done
    if [[ -n "$used" ]]; then BUSY_SSDS+=("/dev/$n"); else LOCAL_SSDS+=("/dev/$n"); fi
  done
}

# probe_local_drives: read each chosen drive itself, directly before the format.
# `wipefs --no-act` lists the signatures on a device and writes nothing. An empty answer
# with status 0 is the only one that lets the script go on: lsblk answers from a record
# that can be empty or old. A dry run prints the call and reads nothing.
probe_local_drives() {
  local dev out
  for dev in "${LOCAL_SSDS[@]}"; do
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "+ sudo wipefs --no-act $dev"
      continue
    fi
    if ! out="$(sudo wipefs --no-act "$dev")"; then
      echo "ERROR: wipefs cannot read $dev, so nothing is known about it. Nothing was changed." >&2
      exit 3
    fi
    if [[ -n "$out" ]]; then
      {
        echo "ERROR: $dev holds a signature that lsblk did not report. Nothing was changed."
        echo "$out"
      } >&2
      exit 3
    fi
  done
}

# check_mount: the steps that write under MOUNT_DIR stop when it is not a mounted
# file system, so nothing lands on the root disk unnoticed. ALLOW_ROOT_DISK=1 lets it
# go on with a warning; a dry run accepts the mount that the nvme step planned.
check_mount() {
  if mountpoint -q "$MOUNT_DIR"; then
    return 0
  fi
  if [[ "${MOUNT_PLANNED:-0}" == "1" && "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  if [[ "${ALLOW_ROOT_DISK:-0}" == "1" ]]; then
    echo "WARNING: $MOUNT_DIR is not a mounted file system; its files go to the disk that holds it (ALLOW_ROOT_DISK=1)" >&2
    return 0
  fi
  echo "ERROR: $MOUNT_DIR is not a mounted file system, so step '$1' would write to the root disk." >&2
  echo "  Run the nvme step first (SETUP_STEPS=nvme), or set ALLOW_ROOT_DISK=1 to go on anyway." >&2
  exit 3
}

make_swapfile() {
  run sudo fallocate -l "${SWAP_GB}G" "$MOUNT_DIR/swapfile"
  run sudo chmod 0600 "$MOUNT_DIR/swapfile"
  run sudo mkswap "$MOUNT_DIR/swapfile"
  run sudo swapon "$MOUNT_DIR/swapfile"
}

if want packages; then
echo "=== 1. Installing host packages ==="
run sudo apt-get update -qq
run sudo apt-get install -y -qq build-essential gcc make xfsprogs mdadm fio curl jq util-linux e2fsprogs python3 python3-pip
fi

if want nvme; then
echo "=== 2. Configuring NVMe RAID-0 XFS (reflink=1, -o noatime, NO discard!) ==="
if mountpoint -q "$MOUNT_DIR"; then
  echo "$MOUNT_DIR is already mounted: $(findmnt -n -o SOURCE,FSTYPE,TARGET "$MOUNT_DIR")"
else
  # Local drives are disks that hold no file system, partition, volume or array, are
  # not the disk that holds /, and either are named in LOCAL_DRIVES or have a model
  # that names local storage (LOCAL_MODEL_RE). No device name is assumed: on some
  # clouds the root volume is nvme0n1 and the local drives come after it.
  find_local_drives
  if [[ "${#LOCAL_SSDS[@]}" -eq 0 ]]; then
    echo "ERROR: no free local drive for $MOUNT_DIR." >&2
    if [[ "${#BUSY_SSDS[@]}" -gt 0 ]]; then
      echo "  Local drives in use: ${BUSY_SSDS[*]} (${BUSY_WHERE:-not mounted})." >&2
      echo "  Free them, or set MOUNT_DIR to a mounted file system on them." >&2
    else
      echo "  Name the drives in LOCAL_DRIVES, or mount one at $MOUNT_DIR first." >&2
    fi
    echo "  Nothing was made: $MOUNT_DIR stays off the root disk." >&2
    exit 3
  fi
  # A folder that holds files and is not a mount point: a drive mounted over it would hide them.
  if [[ -d "$MOUNT_DIR" && -n "$(ls -A "$MOUNT_DIR" 2>/dev/null)" ]]; then
    echo "ERROR: $MOUNT_DIR holds files and is not a mount point. Nothing was changed." >&2
    echo "  A drive mounted there would hide those files. Move them away and run this step again." >&2
    exit 3
  fi
  # The array is made with a fixed name. A name that exists can be an array that is in use.
  if [[ "${#LOCAL_SSDS[@]}" -ge 2 && -e /dev/md0 ]]; then
    echo "ERROR: /dev/md0 exists already, and ${#LOCAL_SSDS[@]} drives need an array of that name. Nothing was changed." >&2
    echo "  Name one drive in LOCAL_DRIVES, or remove the array, and run this step again." >&2
    exit 3
  fi
  probe_local_drives

  if [[ "${#LOCAL_SSDS[@]}" -ge 2 ]]; then
    echo "Creating RAID-0 /dev/md0 over ${#LOCAL_SSDS[@]} local drives: ${LOCAL_SSDS[*]}"
    run sudo mdadm --create --verbose /dev/md0 --level=0 --raid-devices="${#LOCAL_SSDS[@]}" "${LOCAL_SSDS[@]}" --force --run
    TARGET_DEV="/dev/md0"
  else
    TARGET_DEV="${LOCAL_SSDS[0]}"
  fi
  echo "Local drive for $MOUNT_DIR: $TARGET_DEV"
  run sudo mkfs.xfs -f -m reflink=1,crc=1 "$TARGET_DEV"
  run sudo mkdir -p "$MOUNT_DIR"
  # CRITICAL: mount with -o noatime and NO -o discard (avoids 4 KiB sync TRIM stalls!)
  run sudo mount -o noatime "$TARGET_DEV" "$MOUNT_DIR"
  MOUNT_PLANNED=1
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "$MOUNT_DIR would be mounted from $TARGET_DEV"
  else
    echo "$MOUNT_DIR is mounted: $(findmnt -n -o SOURCE,FSTYPE,TARGET "$MOUNT_DIR")"
  fi
fi

run sudo mkdir -p "$MOUNT_DIR/coloc/assets"
run sudo chmod 0755 "$MOUNT_DIR"
fi

if want limits; then
echo "=== 3. Raising host limits for 512-1024+ microVMs ==="
run sudo sysctl -w fs.mount-max=500000 || true
run sudo sysctl -w fs.file-max=2097152 || true
run sudo sysctl -w fs.inotify.max_user_instances=65536 || true
run sudo sysctl -w vm.max_map_count=524288 || true
run sudo sysctl -w kernel.pid_max=4194304 || true
run sudo sysctl -w vm.unprivileged_userfaultfd=1 || true
fi

if want swap; then
echo "=== 4. Preparing ${SWAP_GB} GiB swapfile (for unscheduled swap baselines only) ==="
[[ "$SWAP_GB" == "0" ]] || check_mount swap
if [[ "$SWAP_GB" == "0" ]]; then
  echo "SWAP_GB=0: no swap file is made"
elif [[ ! -f "$MOUNT_DIR/swapfile" ]]; then
  make_swapfile
else
  HAVE_GB=$(( $(stat -c %s "$MOUNT_DIR/swapfile") / 1073741824 ))
  if [[ "$HAVE_GB" -ne "$SWAP_GB" && "$SWAP_RESIZE" == "1" ]]; then
    echo "Replacing the ${HAVE_GB} GiB swap file with ${SWAP_GB} GiB"
    run sudo swapoff "$MOUNT_DIR/swapfile" || true
    run sudo rm -f "$MOUNT_DIR/swapfile"
    make_swapfile
  elif [[ "$HAVE_GB" -ne "$SWAP_GB" ]]; then
    echo "WARNING: the swap file is ${HAVE_GB} GiB, not ${SWAP_GB} GiB; set SWAP_RESIZE=1 to replace it"
  fi
fi
fi

if want tuned; then
echo "=== 4b. Tuned-swap switches (zswap, its shrinker, MGLRU): TUNED_SWAP=${TUNED_SWAP} ==="
# Turning the switches on first saves what the host had in TUNED_STATE_FILE.
# Turning them off puts those values back, the shrinker included. With no saved
# file there is nothing to put back, and the step stops without a change.
TUNED_STATE_FILE="${TUNED_STATE_FILE:-$MOUNT_DIR/coloc/tuned-swap.saved}"
TUNED_KNOBS=(
  /sys/module/zswap/parameters/enabled
  /sys/module/zswap/parameters/shrinker_enabled
  /sys/kernel/mm/lru_gen/enabled
)
if [[ "$TUNED_SWAP" == "1" ]]; then
  if [[ -f "$TUNED_STATE_FILE" ]]; then
    echo "Saved settings already in $TUNED_STATE_FILE (tuned twice?): kept as they are"
  elif [[ "$DRY_RUN" == "1" ]]; then
    echo "+ save ${TUNED_KNOBS[*]} to $TUNED_STATE_FILE"
  else
    sudo mkdir -p "$(dirname "$TUNED_STATE_FILE")"
    for k in "${TUNED_KNOBS[@]}"; do
      [[ -e "$k" ]] && echo "$k=$(cat "$k")"
    done | sudo tee "$TUNED_STATE_FILE" >/dev/null
  fi
  write_sys Y /sys/module/zswap/parameters/enabled
  write_sys Y /sys/module/zswap/parameters/shrinker_enabled
  write_sys y /sys/kernel/mm/lru_gen/enabled
else
  if [[ ! -f "$TUNED_STATE_FILE" ]]; then
    echo "ERROR: no saved settings in $TUNED_STATE_FILE: nothing was changed" >&2
    exit 3
  fi
  while IFS='=' read -r knob value; do
    [[ -n "$knob" ]] || continue
    case "$knob" in
      /sys/module/zswap/parameters/*|/sys/kernel/mm/lru_gen/enabled) ;;
      *) echo "WARNING: skipped an unknown line in $TUNED_STATE_FILE" >&2; continue ;;
    esac
    write_sys "$value" "$knob"
  done < "$TUNED_STATE_FILE"
  run sudo rm -f "$TUNED_STATE_FILE"
fi
fi

if want hugepages; then
echo "=== 4c. Pool of 2 MiB huge pages: HUGEPAGES_2M=${HUGEPAGES_2M:-} ==="
# Firecracker takes its huge pages from this pool with no reservation, and a VM
# that finds it empty gets SIGBUS. The density harness checks the pool before a
# run: guest MiB / 2 pages for each VM. 0 gives the pool back after the cells.
if ! [[ "${HUGEPAGES_2M:-}" =~ ^[0-9]+$ ]]; then
  echo "HUGEPAGES_2M must be a whole number of 2 MiB pages (0 gives the pool back), got '${HUGEPAGES_2M:-}'" >&2
  exit 2
fi
run sudo sysctl -w "vm.nr_hugepages=${HUGEPAGES_2M}"
if [[ "$DRY_RUN" != "1" ]]; then
  # The kernel gives fewer pages than asked when memory is fragmented: show what it gave.
  grep -E '^HugePages_(Total|Free):' /proc/meminfo
fi
fi

if want taps; then
TAP_PREFIX="${TAP_PREFIX:-fctap}"
echo "=== 4d. Tap devices ${TAP_PREFIX}0..: TAP_COUNT=${TAP_COUNT:-} TAP_REMOVE=${TAP_REMOVE} ==="
if ! [[ "${TAP_COUNT:-}" =~ ^[0-9]+$ ]] || [[ "${TAP_COUNT}" -gt 4095 ]]; then
  echo "TAP_COUNT must be a whole number of devices up to 4095, got '${TAP_COUNT:-}'" >&2
  exit 2
fi
if ! [[ "$TAP_PREFIX" =~ ^[a-z][a-z0-9]{0,9}$ ]]; then
  echo "TAP_PREFIX must be up to 10 lower-case letters and digits, got '$TAP_PREFIX'" >&2
  exit 2
fi
# A device is taken by its kind and not by its name alone: a tap has the file
# tun_flags with the tap bit (IFF_TAP, 0x2). A tun device has the file without
# that bit, and a bridge or a card has no such file. So another prefix can never
# remove a bridge or a card (docker0, eth0). This reads only, also in a dry run.
# SYS_NET_DIR lets a test give a folder.
SYS_NET_DIR="${SYS_NET_DIR:-/sys/class/net}"
is_tap() {
  local flags
  flags="$(cat "$SYS_NET_DIR/$1/tun_flags" 2>/dev/null)" || return 1
  [[ "$flags" =~ ^0x[0-9a-fA-F]+$ ]] && (( flags & 2 ))
}
for ((i = 0; i < TAP_COUNT; i++)); do
  dev="${TAP_PREFIX}${i}"
  if [[ "$TAP_REMOVE" == "1" ]]; then
    if is_tap "$dev"; then
      run sudo ip link delete "$dev"
    elif [[ -e "$SYS_NET_DIR/$dev" ]]; then
      echo "WARNING: $dev is not a tap device: left as it is" >&2
    fi
  else
    if [[ -e "$SYS_NET_DIR/$dev" ]] && ! is_tap "$dev"; then
      echo "ERROR: $dev exists and is not a tap device: choose another TAP_PREFIX" >&2
      exit 3
    fi
    run sudo ip tuntap add dev "$dev" mode tap
    run sudo ip link set "$dev" up
  fi
done
fi

if want firecracker; then
echo "=== 5. Installing Firecracker ${FC_VERSION} + vmlinux ==="
if [[ ! -x /usr/local/bin/firecracker ]]; then
  ARCH="$(uname -m)"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "+ curl -fsSL https://github.com/firecracker-microvm/firecracker/releases/download/${FC_VERSION}/firecracker-${FC_VERSION}-${ARCH}.tgz | tar -xz"
    echo "+ sudo cp release-${FC_VERSION}-${ARCH}/firecracker-${FC_VERSION}-${ARCH} /usr/local/bin/firecracker"
    echo "+ sudo chmod 0755 /usr/local/bin/firecracker"
  else
    TMP_FC="$(mktemp -d)"
    curl -fsSL "https://github.com/firecracker-microvm/firecracker/releases/download/${FC_VERSION}/firecracker-${FC_VERSION}-${ARCH}.tgz" -o "$TMP_FC/fc.tgz"
    tar -xzf "$TMP_FC/fc.tgz" -C "$TMP_FC"
    sudo cp "$TMP_FC/release-${FC_VERSION}-${ARCH}/firecracker-${FC_VERSION}-${ARCH}" /usr/local/bin/firecracker
    sudo chmod 0755 /usr/local/bin/firecracker
    rm -rf "$TMP_FC"
  fi
fi
run /usr/local/bin/firecracker --version

check_mount firecracker
if [[ ! -f "$MOUNT_DIR/coloc/assets/vmlinux" ]]; then
  ARCH="$(uname -m)"
  CI_VER="${FC_VERSION%.*}"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "+ sudo curl -fsSL https://s3.amazonaws.com/spec.ccfc.min/firecracker-ci/${CI_VER}/${ARCH}/vmlinux-6.1.<latest> -o $MOUNT_DIR/coloc/assets/vmlinux"
    echo "+ sudo chmod 0644 $MOUNT_DIR/coloc/assets/vmlinux"
  else
    # Fetch latest official Firecracker CI 6.1 kernel
    KEY="$(curl -fsSL "http://spec.ccfc.min.s3.amazonaws.com/?prefix=firecracker-ci/${CI_VER}/${ARCH}/vmlinux-6.1&list-type=2" \
      | grep -oE "firecracker-ci/${CI_VER}/${ARCH}/vmlinux-6\.1\.[0-9]+" | sort -V | tail -n1 || true)"
    if [[ -z "$KEY" ]]; then
      KEY="$(curl -fsSL "http://spec.ccfc.min.s3.amazonaws.com/?prefix=firecracker-ci/v1.11/${ARCH}/vmlinux-6.1&list-type=2" \
        | grep -oE "firecracker-ci/v1\.11/${ARCH}/vmlinux-6\.1\.[0-9]+" | sort -V | tail -n1)"
    fi
    echo "Downloading kernel: https://s3.amazonaws.com/spec.ccfc.min/${KEY}"
    sudo curl -fsSL "https://s3.amazonaws.com/spec.ccfc.min/${KEY}" -o "$MOUNT_DIR/coloc/assets/vmlinux"
    sudo chmod 0644 "$MOUNT_DIR/coloc/assets/vmlinux"
  fi
fi
fi

if want build; then
echo "=== 6. Compiling C helpers (-O2 -Wall -Wextra -Werror) & building rootfs ==="
check_mount build
cd "$REPO_DIR"
run make clean
run make build
run sudo bash scripts/gcp/build_c_rootfs.sh ./bin/memtouch_vsock "$MOUNT_DIR/coloc/assets/rootfs.ext4"
run sudo bash scripts/gcp/build_py_rootfs.sh ./scripts/gcp/guest_py_agent.py "$MOUNT_DIR/coloc/assets/rootfs_py.ext4"
fi

if want fio; then
echo "=== 7. Quick fio NVMe parity check ==="
check_mount fio
if [[ "$DRY_RUN" == "1" ]]; then
  echo "+ sudo fio --name=seqread --filename=$MOUNT_DIR/fio_test.bin --size=2G --bs=4M --rw=read --ioengine=libaio --direct=1 --numjobs=4 --group_reporting --minimal"
  echo "+ sudo rm -f $MOUNT_DIR/fio_test.bin"
else
  sudo fio --name=seqread --filename="$MOUNT_DIR/fio_test.bin" --size=2G --bs=4M --rw=read --ioengine=libaio --direct=1 --numjobs=4 --group_reporting --minimal | awk -F';' '{printf "NVMe Seq Read: %.1f MiB/s\n", $7/1024}'
  sudo rm -f "$MOUNT_DIR/fio_test.bin"
fi
fi

if want tests; then
echo "=== 8. Running unit tests & doctor ==="
run python3 -m unittest discover -s tests -v
run sudo PYTHONPATH=. python3 -m copack_agents.cli doctor --nvme-mount "$MOUNT_DIR" || true
fi
echo "=== KVM VM Setup Complete ==="
