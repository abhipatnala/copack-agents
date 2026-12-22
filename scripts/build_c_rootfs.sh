#!/usr/bin/env bash
# Build minimal 8.0 MiB read-only ext4 rootfs containing static memtouch_vsock as /sbin/init
set -euo pipefail

BIN_PATH="${1:-./bin/memtouch_vsock}"
OUT_IMG="${2:-/mnt/nvme/coloc/assets/rootfs.ext4}"

if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: $BIN_PATH not built yet. Run 'make build' first." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_IMG")"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$TMP_DIR"/{sbin,proc,sys,dev,tmp,run}
cp "$BIN_PATH" "$TMP_DIR/sbin/init"
chmod 0755 "$TMP_DIR/sbin/init"

rm -f "$OUT_IMG"
truncate -s 8M "$OUT_IMG"
mke2fs -q -t ext4 -d "$TMP_DIR" -F "$OUT_IMG"
chmod 0644 "$OUT_IMG"
echo "Built minimal C rootfs: $OUT_IMG ($(du -h "$OUT_IMG" | awk '{print $1}'))"
