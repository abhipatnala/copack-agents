#!/usr/bin/env bash
# Setup script for GCP GPU VM (a2-highgpu-1g / g2-standard-12 + Local NVMe SSDs + vLLM)
set -euo pipefail

MOUNT_DIR="${MOUNT_DIR:-/mnt/nvme}"
REPO_DIR="${REPO_DIR:-$(pwd)}"

echo "=== 1. Configuring NVMe RAID-0 for vLLM KV Tier ==="
sudo apt-get update -qq
sudo apt-get install -y -qq mdadm fio curl jq python3-pip python3-venv

if ! mountpoint -q "$MOUNT_DIR"; then
  NVME_DEVS=($(ls /dev/nvme0n* 2>/dev/null | grep -E '/dev/nvme0n[0-9]+$' || true))
  ROOT_DISK="$(lsblk -no pkname "$(findmnt -n -o SOURCE /)" 2>/dev/null || true)"
  LOCAL_SSDS=()
  for d in "${NVME_DEVS[@]}"; do
    base="$(basename "$d")"
    if [[ "$base" != "$ROOT_DISK" ]]; then
      LOCAL_SSDS+=("$d")
    fi
  done
  if [[ "${#LOCAL_SSDS[@]}" -ge 2 ]]; then
    sudo mdadm --create --verbose /dev/md0 --level=0 --raid-devices="${#LOCAL_SSDS[@]}" "${LOCAL_SSDS[@]}" --force --run
    sudo mkfs.ext4 -F /dev/md0
    sudo mkdir -p "$MOUNT_DIR"
    sudo mount -o noatime /dev/md0 "$MOUNT_DIR"
  elif [[ "${#LOCAL_SSDS[@]}" -eq 1 ]]; then
    sudo mkfs.ext4 -F "${LOCAL_SSDS[0]}"
    sudo mkdir -p "$MOUNT_DIR"
    sudo mount -o noatime "${LOCAL_SSDS[0]}" "$MOUNT_DIR"
  else
    sudo mkdir -p "$MOUNT_DIR"
  fi
fi

sudo mkdir -p "$MOUNT_DIR/coloc/kvcache" "$MOUNT_DIR/hf_cache"
sudo chown -R "$(id -un):$(id -gn)" "$MOUNT_DIR"
sudo chmod 0777 "$MOUNT_DIR/coloc/kvcache" "$MOUNT_DIR/hf_cache"

echo "=== 2. Installing vLLM inside venv ==="
python3 -m venv "$MOUNT_DIR/venv"
source "$MOUNT_DIR/venv/bin/activate"
pip install --upgrade pip -q
pip install vllm -q
pip install -e "$REPO_DIR" --no-deps

nvidia-smi
python3 -c "import vllm; print('vLLM version:', vllm.__version__)"
echo "=== GPU VM Setup Complete ==="
