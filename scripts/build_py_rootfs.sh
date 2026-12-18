#!/usr/bin/env bash
# Build Alpine Linux + Python 3 microVM rootfs with guest_py_agent.py as /sbin/init
set -euo pipefail

AGENT_PY="${1:-./scripts/guest_py_agent.py}"
OUT_IMG="${2:-/mnt/nvme/coloc/assets/rootfs_py.ext4}"
ALPINE_VER="${ALPINE_VER:-3.21}"
ALPINE_MINIROOTFS_URL="https://dl-cdn.alpinelinux.org/alpine/v${ALPINE_VER}/releases/x86_64/alpine-minirootfs-${ALPINE_VER}.3-x86_64.tar.gz"

mkdir -p "$(dirname "$OUT_IMG")"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

ROOT_DIR="$WORK_DIR/rootfs"
mkdir -p "$ROOT_DIR"

echo "Downloading Alpine minirootfs..."
curl -fsSL "$ALPINE_MINIROOTFS_URL" -o "$WORK_DIR/alpine.tar.gz" || {
  # Fallback to latest edge/3.21 index scrape if point release bumped
  TAR_NAME="$(curl -fsSL "https://dl-cdn.alpinelinux.org/alpine/v${ALPINE_VER}/releases/x86_64/" | grep -oE 'alpine-minirootfs-[0-9.]+-x86_64\.tar\.gz' | sort -V | tail -n1)"
  curl -fsSL "https://dl-cdn.alpinelinux.org/alpine/v${ALPINE_VER}/releases/x86_64/${TAR_NAME}" -o "$WORK_DIR/alpine.tar.gz"
}

tar -xzf "$WORK_DIR/alpine.tar.gz" -C "$ROOT_DIR"
cp /etc/resolv.conf "$ROOT_DIR/etc/resolv.conf"

echo "Installing python3 inside Alpine rootfs..."
chroot "$ROOT_DIR" /sbin/apk add --no-cache python3

cp "$AGENT_PY" "$ROOT_DIR/usr/local/bin/guest_py_agent.py"
chmod 0755 "$ROOT_DIR/usr/local/bin/guest_py_agent.py"

# Replace /sbin/init symlink (avoid clobbering busybox!) with lightweight init wrapper
rm -f "$ROOT_DIR/sbin/init"
cat > "$ROOT_DIR/sbin/init" <<'EOF'
#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
exec /usr/bin/python3 -u /usr/local/bin/guest_py_agent.py
EOF
chmod 0755 "$ROOT_DIR/sbin/init"

PY_VER="$(chroot "$ROOT_DIR" /usr/bin/python3 --version)"
echo "Installed $PY_VER inside Alpine rootfs"

rm -f "$OUT_IMG"
truncate -s 256M "$OUT_IMG"
mke2fs -q -t ext4 -d "$ROOT_DIR" -F "$OUT_IMG"
chmod 0644 "$OUT_IMG"
echo "Built Python rootfs: $OUT_IMG ($(du -h "$OUT_IMG" | awk '{print $1}'))"
