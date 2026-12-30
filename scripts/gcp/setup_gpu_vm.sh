#!/usr/bin/env bash
# Setup script for a GPU host: local NVMe drive(s) for the vLLM KV tier, then vLLM in a venv.
#
# Environment:
#   MOUNT_DIR         where the local drive is mounted (default /mnt/nvme)
#   REPO_DIR          the repo checkout (default: the current folder)
#   LOCAL_DISKS       the local drive(s) to use, as device paths separated by spaces. Each must be
#                     a whole disk. A drive named twice is used once.
#                     Default: every unused NVMe disk that does not hold the root file system.
#   SKIP_DISK_MODELS  regular expression for disk models that are network volumes, not local
#                     drives. The default search leaves them out. An empty value means the
#                     default pattern, not "no filter". A value that is not a valid regular
#                     expression stops the script with exit 2.
#   ALLOW_ROOT_DISK   1: with no local drive, use a folder on the root disk. Default 0: stop.
#   VLLM_VERSION      the vLLM version to install (default 0.35.0, the version of the paper)
#
# `setup_gpu_vm.sh --print-disks` prints the drive(s) it would use, with the model of each, and
# changes nothing. It makes no sudo call.
#
# What the script formats. Only a whole disk that holds nothing: no file system, no partition
# table, no RAID or LVM member signature, no swap and no mount, on the disk or on any child of
# it. Never the disk under the root file system. The same rules hold for a drive named in
# LOCAL_DISKS. `lsblk` is asked first. Then, as the first sudo calls of a real run, `wipefs
# --no-act` reads each chosen drive itself, because lsblk answers from a record that can be
# empty or old. The script stops with exit 1 when either finds something, or cannot tell.
# For two or more drives it makes the array /dev/md0, and stops when that name exists already.
#
# Known limits, left as they are because the script stops safely:
#   - A root file system whose source lsblk cannot resolve (a btrfs subvolume, a ZFS dataset):
#     the default search stops. Name the drive(s) in LOCAL_DISKS.
#   - Only disks named nvme* are searched for. A local drive with another name is not found.
#     Name it in LOCAL_DISKS.
#   - lsblk must know the PTTYPE column. With an older lsblk every drive counts as in use.
set -euo pipefail

MOUNT_DIR="${MOUNT_DIR:-/mnt/nvme}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
SKIP_DISK_MODELS="${SKIP_DISK_MODELS:-Elastic Block Store|nvme_card-pd}"
ALLOW_ROOT_DISK="${ALLOW_ROOT_DISK:-0}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
ARRAY_DEV=/dev/md0

PRINT_ONLY=0
case "${1:-}" in
  "") ;;
  --print-disks) PRINT_ONLY=1 ;;
  *) echo "unknown argument: $1 (the only one is --print-disks)" >&2; exit 2 ;;
esac
case "$ALLOW_ROOT_DISK" in
  0|1) ;;
  *) echo "ALLOW_ROOT_DISK must be 0 or 1" >&2; exit 2 ;;
esac
# A pattern that is not a regular expression makes `=~` return 2, which an `if` reads as "no match".
pattern_status=0
[[ "" =~ $SKIP_DISK_MODELS ]] || pattern_status=$?
if [[ "$pattern_status" == 2 ]]; then
  echo "SKIP_DISK_MODELS is not a valid regular expression: $SKIP_DISK_MODELS" >&2
  exit 2
fi

# The disk(s) under the root file system. A partition, an LVM volume and a RAID resolve to their disks.
root_disks() {
  local src
  src="$(findmnt -n -o SOURCE / 2>/dev/null || true)"
  [[ -n "$src" ]] || return 0
  lsblk -s -nr -o NAME,TYPE "$src" 2>/dev/null | awk '$2 == "disk" {print $1}' || true
}

# Asks lsblk about one device. Sets DEV_NAME and DEV_TYPE to the kernel name and the type of
# the device itself. Status 0: the device holds nothing. Status 1: it, or a child of it, holds
# a file system, a partition table, a RAID or LVM member signature, swap or a mount.
# Status 2: lsblk cannot read it, so nothing is known.
inspect_dev() {
  local out
  DEV_NAME=""; DEV_TYPE=""
  out="$(lsblk -nr -o NAME,TYPE,FSTYPE,PTTYPE,MOUNTPOINT "$1" 2>/dev/null)" || return 2
  [[ -n "$out" ]] || return 2
  read -r DEV_NAME DEV_TYPE _ <<< "$out"
  [[ -n "$DEV_NAME" && -n "$DEV_TYPE" ]] || return 2
  # The first line is the device. A second line is a child. A third field is a value of
  # FSTYPE, PTTYPE or MOUNTPOINT: an empty value prints as nothing.
  awk 'NR > 1 || NF > 2 {used = 1} END {exit used}' <<< "$out"
}

# Puts one device into USE (with its model) or BUSY. A device that cannot be read counts as in use.
sort_dev() {
  local dev="$1" model="$2" status=0
  inspect_dev "$dev" || status=$?
  if [[ "$status" == 0 ]]; then
    USE+=("$dev"); USE_MODEL+=("$model")
  else
    BUSY+=("$dev")
  fi
}

# Fills USE (free local drives), BUSY (local drives in use) and SKIPPED (network volumes).
# No device name is assumed: clouds differ in how they number NVMe controllers and namespaces,
# and on some the root volume is an NVMe disk too.
find_local_disks() {
  local roots name model dev status seen=" " key
  local -A models=()
  local -a names=()
  USE=(); USE_MODEL=(); BUSY=(); SKIPPED=()
  roots=" $(root_disks | tr '\n' ' ')"
  while read -r name model; do
    names+=("$name"); models["$name"]="$model"
  done < <(lsblk -dn -o NAME,TYPE,MODEL | awk '$2 == "disk" {name = $1; $1 = ""; $2 = ""; sub(/^ +/, ""); print name, $0}')
  if [[ -n "${LOCAL_DISKS:-}" ]]; then
    for dev in $LOCAL_DISKS; do
      # --print-disks reads lsblk only, so it can run where the device files do not exist.
      if [[ ! -b "$dev" && "$PRINT_ONLY" == 0 ]]; then
        echo "LOCAL_DISKS: $dev is not a block device" >&2; exit 2
      fi
      status=0
      inspect_dev "$dev" || status=$?
      # The kernel name, so that two paths to one drive count as one drive.
      key="${DEV_NAME:-$dev}"
      [[ "$seen" == *" $key "* ]] && continue
      seen+="$key "
      if [[ "$status" == 2 ]]; then
        BUSY+=("$dev"); continue
      fi
      if [[ "$DEV_TYPE" != disk ]]; then
        echo "LOCAL_DISKS: $dev is not a whole disk (lsblk type: $DEV_TYPE). Name the disk itself." >&2; exit 2
      fi
      if [[ "$roots" == *" $DEV_NAME "* ]]; then
        echo "LOCAL_DISKS: $dev holds the root file system" >&2; exit 2
      fi
      if [[ "$status" == 0 ]]; then
        USE+=("$dev"); USE_MODEL+=("${models[$DEV_NAME]:-}")
      else
        BUSY+=("$dev")
      fi
    done
    return 0
  fi
  if [[ "$roots" == " " ]]; then
    echo "Cannot tell which disk holds the root file system, so no disk is chosen." >&2
    echo "Name the local drive(s) in LOCAL_DISKS." >&2
    exit 1
  fi
  [[ "${#names[@]}" -gt 0 ]] || return 0
  for name in "${names[@]}"; do
    [[ "$name" == nvme* ]] || continue
    [[ "$roots" == *" $name "* ]] && continue
    dev="/dev/$name"
    model="${models[$name]}"
    if [[ -n "$SKIP_DISK_MODELS" && "$model" =~ $SKIP_DISK_MODELS ]]; then
      SKIPPED+=("$dev")
    else
      sort_dev "$dev" "$model"
    fi
  done
}

report_disks() {
  local i
  echo "local drive(s) to use: ${USE[*]:-none}"
  # The model shows what was judged to be a local drive: the filter knows only some network volumes.
  for ((i = 0; i < ${#USE[@]}; i++)); do
    echo "  ${USE[i]}: model ${USE_MODEL[i]:-(lsblk gives none)}"
  done
  [[ "${#BUSY[@]}" -eq 0 ]] || echo "in use, not touched: ${BUSY[*]}"
  [[ "${#SKIPPED[@]}" -eq 0 ]] || echo "network volume(s), left out: ${SKIPPED[*]}"
}

# With no free local drive the script stops. It never puts the KV tier on the root disk by itself:
# a run on the root disk measures another device and can fill it.
no_local_drive() {
  if [[ "$ALLOW_ROOT_DISK" == 1 ]]; then
    echo "WARNING: no free local drive. $MOUNT_DIR will be a folder on the root disk (ALLOW_ROOT_DISK=1)." >&2
    return 0
  fi
  {
    echo "No free local drive, and $MOUNT_DIR is not a mount point. Nothing was changed."
    if [[ "${#BUSY[@]}" -gt 0 ]]; then
      echo "These local drives are in use, or lsblk cannot read them: ${BUSY[*]}"
      echo "A drive is in use when it or a child of it holds a file system, a partition table,"
      echo "a RAID or LVM member signature, swap or a mount. This script does not wipe a drive."
      echo "Some machine images join the local drives into a volume at boot. Unmount and remove"
      echo "that volume, or mount your own file system at $MOUNT_DIR, and run this script again."
    fi
    echo "To name the drive(s) yourself, set LOCAL_DISKS. To use the root disk, set ALLOW_ROOT_DISK=1."
  } >&2
  exit 1
}

# The array is made with a fixed name. A name that exists can be the array under the root file system.
array_name_is_free() {
  [[ ! -e "$ARRAY_DEV" ]] || return 1
  if lsblk -nr -o NAME "$ARRAY_DEV" > /dev/null 2>&1; then return 1; fi
  return 0
}

# Reads each chosen drive itself. `wipefs --no-act` lists the signatures on a device and writes
# nothing. An empty answer with status 0 is the only one that lets the script go on.
probe_drives() {
  local dev out
  for dev in "${USE[@]}"; do
    if ! out="$(sudo wipefs --no-act "$dev")"; then
      echo "wipefs cannot read $dev, so nothing is known about it. Nothing was changed." >&2
      exit 1
    fi
    if [[ -n "$out" ]]; then
      {
        echo "$dev holds a signature that lsblk did not report. Nothing was changed."
        echo "$out"
      } >&2
      exit 1
    fi
  done
}

# A second look at each chosen drive, directly before the format. The first look is before the
# package install, which takes minutes: a drive can get a file system or a mount in that time.
# lsblk is asked again, then the drive is read again. Any finding stops the script.
check_drives_again() {
  local dev status
  for dev in "${USE[@]}"; do
    status=0
    inspect_dev "$dev" || status=$?
    if [[ "$status" != 0 ]]; then
      echo "$dev was free at the start and is in use now, or lsblk cannot read it. It was not formatted." >&2
      exit 1
    fi
  done
  probe_drives
}

# A mount folder that holds files and is not a mount point: a new drive mounted over it would
# hide those files, and they would keep their space on the disk below.
mount_dir_is_free() {
  [[ -d "$MOUNT_DIR" ]] || return 0
  [[ -z "$(ls -A "$MOUNT_DIR" 2>/dev/null)" ]]
}

USE=(); USE_MODEL=(); BUSY=(); SKIPPED=()
NEED_DISK_SETUP=0
if mountpoint -q "$MOUNT_DIR"; then
  echo "$MOUNT_DIR is a mount point already: no drive is searched for or formatted."
  echo "Its owner stays as it is. Only coloc/, hf_cache/ and venv/ in it are made for this user."
else
  NEED_DISK_SETUP=1
  find_local_disks
  report_disks
  [[ "${#USE[@]}" -gt 0 ]] || no_local_drive
  if [[ "${#USE[@]}" -gt 0 ]] && ! mount_dir_is_free; then
    {
      echo "$MOUNT_DIR holds files and is not a mount point. Nothing was changed."
      echo "A drive mounted there would hide those files. Move them away, or empty the folder,"
      echo "and run this script again."
    } >&2
    exit 1
  fi
  if [[ "${#USE[@]}" -ge 2 ]] && ! array_name_is_free; then
    echo "$ARRAY_DEV exists already, and ${#USE[@]} drives need an array of that name. Nothing was changed." >&2
    echo "Name one drive in LOCAL_DISKS, or remove the array, and run this script again." >&2
    exit 1
  fi
fi
if [[ "$PRINT_ONLY" == 1 ]]; then
  exit 0
fi

MADE_FILE_SYSTEM=0
MADE_MOUNT_DIR=0
if [[ "${#USE[@]}" -gt 0 ]]; then
  probe_drives
fi

echo "=== 1. Configuring NVMe RAID-0 for vLLM KV Tier ==="
sudo apt-get update -qq
sudo apt-get install -y -qq mdadm fio curl jq python3-pip python3-venv

if [[ "$NEED_DISK_SETUP" == 1 ]]; then
  if [[ "${#USE[@]}" -gt 0 ]]; then
    check_drives_again
  fi
  if [[ "${#USE[@]}" -ge 2 ]]; then
    sudo mdadm --create --verbose "$ARRAY_DEV" --level=0 --raid-devices="${#USE[@]}" "${USE[@]}" --force --run
    sudo mkfs.ext4 -F "$ARRAY_DEV"
    sudo mkdir -p "$MOUNT_DIR"
    sudo mount -o noatime "$ARRAY_DEV" "$MOUNT_DIR"
  elif [[ "${#USE[@]}" -eq 1 ]]; then
    sudo mkfs.ext4 -F "${USE[0]}"
    sudo mkdir -p "$MOUNT_DIR"
    sudo mount -o noatime "${USE[0]}" "$MOUNT_DIR"
  else
    # Only with ALLOW_ROOT_DISK=1: no_local_drive stopped the script in every other case.
    [[ -e "$MOUNT_DIR" ]] || MADE_MOUNT_DIR=1
    sudo mkdir -p "$MOUNT_DIR"
  fi
  if [[ "${#USE[@]}" -gt 0 ]]; then
    if ! mountpoint -q "$MOUNT_DIR"; then
      echo "$MOUNT_DIR is not a mount point after the drive setup. Stopping." >&2
      exit 1
    fi
    MADE_FILE_SYSTEM=1
  fi
fi

sudo mkdir -p "$MOUNT_DIR/coloc/kvcache" "$MOUNT_DIR/hf_cache" "$MOUNT_DIR/venv"
if [[ "$MADE_FILE_SYSTEM" == 1 ]]; then
  sudo chown -R "$(id -un):$(id -gn)" "$MOUNT_DIR"
else
  # The file system was there before this run, and can hold the files of others. Only the
  # folders that this script makes change owner.
  OWN=("$MOUNT_DIR/coloc" "$MOUNT_DIR/coloc/kvcache" "$MOUNT_DIR/hf_cache" "$MOUNT_DIR/venv")
  [[ "$MADE_MOUNT_DIR" == 0 ]] || OWN=("$MOUNT_DIR" "${OWN[@]}")
  sudo chown "$(id -un):$(id -gn)" "${OWN[@]}"
fi
sudo chmod 0777 "$MOUNT_DIR/coloc/kvcache" "$MOUNT_DIR/hf_cache"

echo "=== 2. Installing vLLM $VLLM_VERSION inside venv ==="
python3 -m venv "$MOUNT_DIR/venv"
source "$MOUNT_DIR/venv/bin/activate"
pip install --upgrade pip -q
pip install "vllm==$VLLM_VERSION" -q
pip install -e "$REPO_DIR" --no-deps

nvidia-smi
python3 -c "import vllm; print('vLLM version:', vllm.__version__)"
echo "=== GPU VM Setup Complete ==="
