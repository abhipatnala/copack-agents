#!/usr/bin/env bash
# Setup script for GCP nested-KVM VM (n2-standard-32 / n2-standard-16 + Local NVMe SSDs)
# Configures RAID-0 XFS reflink=1 WITHOUT online -o discard, installs Firecracker & vmlinux,
# raises sysctls for 1,024+ VMs, and compiles all 4 C helpers with -Werror.
set -euo pipefail

MOUNT_DIR="${MOUNT_DIR:-/mnt/nvme}"
FC_VERSION="${FC_VERSION:-v1.11.0}"
REPO_DIR="${REPO_DIR:-$(pwd)}"

echo "=== 1. Installing host packages ==="
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential gcc make xfsprogs mdadm fio curl jq util-linux e2fsprogs python3 python3-pip

echo "=== 2. Configuring NVMe RAID-0 XFS (reflink=1, -o noatime, NO discard!) ==="
if ! mountpoint -q "$MOUNT_DIR"; then
  NVME_DEVS=($(ls /dev/nvme0n* 2>/dev/null | grep -E '/dev/nvme0n[0-9]+$' || true))
  # Exclude root boot disk if NVMe
  ROOT_DISK="$(lsblk -no pkname "$(findmnt -n -o SOURCE /)" 2>/dev/null || true)"
  LOCAL_SSDS=()
  for d in "${NVME_DEVS[@]}"; do
    base="$(basename "$d")"
    if [[ "$base" != "$ROOT_DISK" ]]; then
      LOCAL_SSDS+=("$d")
    fi
  done

  if [[ "${#LOCAL_SSDS[@]}" -ge 2 ]]; then
    echo "Creating RAID-0 /dev/md0 over ${#LOCAL_SSDS[@]} Local SSDs: ${LOCAL_SSDS[*]}"
    sudo mdadm --create --verbose /dev/md0 --level=0 --raid-devices="${#LOCAL_SSDS[@]}" "${LOCAL_SSDS[@]}" --force --run
    TARGET_DEV="/dev/md0"
  elif [[ "${#LOCAL_SSDS[@]}" -eq 1 ]]; then
    TARGET_DEV="${LOCAL_SSDS[0]}"
  else
    echo "WARNING: No Local SSDs detected; using $MOUNT_DIR on root disk"
    sudo mkdir -p "$MOUNT_DIR"
    TARGET_DEV=""
  fi

  if [[ -n "$TARGET_DEV" ]]; then
    sudo mkfs.xfs -f -m reflink=1,crc=1 "$TARGET_DEV"
    sudo mkdir -p "$MOUNT_DIR"
    # CRITICAL: mount with -o noatime and NO -o discard (avoids 4 KiB sync TRIM stalls!)
    sudo mount -o noatime "$TARGET_DEV" "$MOUNT_DIR"
  fi
fi

sudo mkdir -p "$MOUNT_DIR/coloc/assets"
sudo chmod 0755 "$MOUNT_DIR"

echo "=== 3. Raising host limits for 512-1024+ microVMs ==="
sudo sysctl -w fs.mount-max=500000 || true
sudo sysctl -w fs.file-max=2097152 || true
sudo sysctl -w fs.inotify.max_user_instances=65536 || true
sudo sysctl -w vm.max_map_count=524288 || true
sudo sysctl -w kernel.pid_max=4194304 || true
sudo sysctl -w vm.unprivileged_userfaultfd=1 || true

echo "=== 4. Preparing 32 GiB swapfile (for unscheduled swap baselines only) ==="
if [[ ! -f "$MOUNT_DIR/swapfile" ]]; then
  sudo fallocate -l 32G "$MOUNT_DIR/swapfile"
  sudo chmod 0600 "$MOUNT_DIR/swapfile"
  sudo mkswap "$MOUNT_DIR/swapfile"
  sudo swapon "$MOUNT_DIR/swapfile"
fi

echo "=== 5. Installing Firecracker ${FC_VERSION} + vmlinux ==="
if [[ ! -x /usr/local/bin/firecracker ]]; then
  ARCH="$(uname -m)"
  TMP_FC="$(mktemp -d)"
  curl -fsSL "https://github.com/firecracker-microvm/firecracker/releases/download/${FC_VERSION}/firecracker-${FC_VERSION}-${ARCH}.tgz" -o "$TMP_FC/fc.tgz"
  tar -xzf "$TMP_FC/fc.tgz" -C "$TMP_FC"
  sudo cp "$TMP_FC/release-${FC_VERSION}-${ARCH}/firecracker-${FC_VERSION}-${ARCH}" /usr/local/bin/firecracker
  sudo chmod 0755 /usr/local/bin/firecracker
  rm -rf "$TMP_FC"
fi
/usr/local/bin/firecracker --version

if [[ ! -f "$MOUNT_DIR/coloc/assets/vmlinux" ]]; then
  ARCH="$(uname -m)"
  CI_VER="${FC_VERSION%.*}"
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

echo "=== 6. Compiling C helpers (-O2 -Wall -Wextra -Werror) & building rootfs ==="
cd "$REPO_DIR"
make clean && make build
sudo bash scripts/build_c_rootfs.sh ./bin/memtouch_vsock "$MOUNT_DIR/coloc/assets/rootfs.ext4"
sudo bash scripts/build_py_rootfs.sh ./scripts/guest_py_agent.py "$MOUNT_DIR/coloc/assets/rootfs_py.ext4"

echo "=== 7. Quick fio NVMe parity check ==="
sudo fio --name=seqread --filename="$MOUNT_DIR/fio_test.bin" --size=2G --bs=4M --rw=read --ioengine=libaio --direct=1 --numjobs=4 --group_reporting --minimal | awk -F';' '{printf "NVMe Seq Read: %.1f MiB/s\n", $7/1024}'
sudo rm -f "$MOUNT_DIR/fio_test.bin"

echo "=== 8. Running unit tests & doctor ==="
python3 -m unittest discover -s tests -v
sudo PYTHONPATH=. python3 -m copack_agents.cli doctor --nvme-mount "$MOUNT_DIR" || true
echo "=== KVM VM Setup Complete ==="
