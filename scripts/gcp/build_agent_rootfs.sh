#!/usr/bin/env bash
# Build the microVM root file system for sandbox_runtime=firecracker of the fleet harness.
#
# The image holds Alpine Linux, Python 3, pytest, git, the repositories of the
# fleet, and benchmarks/real_coding_sandbox_daemon.py as /sbin/init in its
# guest mode (--vsock). It is the guest side of benchmarks/fc_sandbox_runtime.py.
#
# Usage (as root, on the benchmark host, from the repository root):
#   sudo scripts/build_agent_rootfs.sh [REPOS_DIR] [OUT_IMG]
# Defaults: /mnt/nvme/repos and /mnt/nvme/coloc/assets/rootfs_agent.ext4, which is
# the path that the harness uses unless COPACK_FC_CONFIG sets paths.rootfs_path.
#
# No test of this repository runs this script: it needs root, a network and mke2fs.
set -euo pipefail

REPOS_DIR="${1:-/mnt/nvme/repos}"
OUT_IMG="${2:-/mnt/nvme/coloc/assets/rootfs_agent.ext4}"
DAEMON_PY="./benchmarks/vllm/real_coding_sandbox_daemon.py"
ALPINE_VER="${ALPINE_VER:-3.21}"
ALPINE_BASE="https://dl-cdn.alpinelinux.org/alpine/v${ALPINE_VER}/releases/x86_64"
IMG_SIZE="${IMG_SIZE:-1G}"
GUEST_REPOS_ROOT=/opt/copack/repos   # GUEST_REPOS_ROOT in benchmarks/fc_sandbox_runtime.py
GUEST_WORKSPACE=/run/copack_ws
VSOCK_PORT=5252                      # CoordinatorConfig.vsock_port

[[ -f "$DAEMON_PY" ]] || { echo "Run from the repository root: $DAEMON_PY is missing" >&2; exit 1; }
[[ -d "$REPOS_DIR" ]] || { echo "No repositories in $REPOS_DIR: run scripts/setup_real_agents_gpu.sh first" >&2; exit 1; }

mkdir -p "$(dirname "$OUT_IMG")"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
ROOT_DIR="$WORK_DIR/rootfs"
mkdir -p "$ROOT_DIR"

echo "Downloading the Alpine minirootfs..."
TAR_NAME="$(curl -fsSL "$ALPINE_BASE/" | grep -oE 'alpine-minirootfs-[0-9.]+-x86_64\.tar\.gz' | sort -V | tail -n1)"
curl -fsSL "$ALPINE_BASE/$TAR_NAME" -o "$WORK_DIR/alpine.tar.gz"
tar -xzf "$WORK_DIR/alpine.tar.gz" -C "$ROOT_DIR"
cp /etc/resolv.conf "$ROOT_DIR/etc/resolv.conf"

echo "Installing python3, pytest, git and the test dependencies of the repositories..."
chroot "$ROOT_DIR" /sbin/apk add --no-cache python3 py3-pip py3-pytest git
# The same packages that scripts/setup_real_agents_gpu.sh installs on the host
# for the OS-process sandboxes, so pytest finds the same imports in the guest.
chroot "$ROOT_DIR" /usr/bin/python3 -m pip install -q --break-system-packages \
  werkzeug jinja2 itsdangerous blinker idna certifi charset-normalizer urllib3 anyio httpcore h11 sniffio

mkdir -p "$ROOT_DIR$GUEST_REPOS_ROOT" "$ROOT_DIR/usr/local/bin"
for repo in "$REPOS_DIR"/*/; do
  cp -a "$repo" "$ROOT_DIR$GUEST_REPOS_ROOT/$(basename "$repo")"
done
cp "$DAEMON_PY" "$ROOT_DIR/usr/local/bin/real_coding_sandbox_daemon.py"
chmod 0755 "$ROOT_DIR/usr/local/bin/real_coding_sandbox_daemon.py"

# The root file system is mounted read-only and shared by every microVM. The
# workspace is a tmpfs, so the agent's files are guest RAM and travel with the snapshot.
rm -f "$ROOT_DIR/sbin/init"
cat > "$ROOT_DIR/sbin/init" <<EOF
#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mount -t tmpfs tmpfs /run
mount -t tmpfs tmpfs /tmp
mkdir -p $GUEST_WORKSPACE
export HOME=/run PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -u /usr/local/bin/real_coding_sandbox_daemon.py --vsock $VSOCK_PORT /usr/bin/pytest $GUEST_WORKSPACE
EOF
chmod 0755 "$ROOT_DIR/sbin/init"

echo "Installed $(chroot "$ROOT_DIR" /usr/bin/python3 --version), $(chroot "$ROOT_DIR" /usr/bin/pytest --version 2>&1 | head -n1)"
echo "Repositories in the image: $(ls "$ROOT_DIR$GUEST_REPOS_ROOT" | tr '\n' ' ')"

rm -f "$OUT_IMG"
truncate -s "$IMG_SIZE" "$OUT_IMG"
mke2fs -q -t ext4 -d "$ROOT_DIR" -F "$OUT_IMG"
chmod 0644 "$OUT_IMG"
echo "Built the agent rootfs: $OUT_IMG ($(du -h "$OUT_IMG" | awk '{print $1}'))"
