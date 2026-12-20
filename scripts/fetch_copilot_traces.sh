#!/usr/bin/env bash
# Fetch the public "GitHub Copilot Coding Agent Traces 2026" release.
#
#   scripts/fetch_copilot_traces.sh DEST_DIR [YYYY-MM-DD ...]
#
# Source:  https://github.com/Azure/AzurePublicDataset
#          release tag ghcp-coding-agent-2026 (one .tar.gz per UTC day)
# Licence: CC-BY 4.0. Cite the paper named in
#          benchmarks/trace_replay/ATTRIBUTION.md.
#
# The data never goes into this repository. DEST_DIR must be outside it.
# The whole release is 3,218,886,136 bytes. The default fetches two days
# (2026-06-01 and 2026-06-02, 1,215,824,868 bytes). The publisher files a
# session under the day of its last event, so a session that starts on
# 2026-06-01 and ends after midnight is in the archive of 2026-06-02. A
# request above the limit (2 GB) stops unless COPACK_TRACE_MAX_BYTES is
# raised. Each archive is checked against the size and the SHA-256 that
# the release API listed on 2026-12-18, before it is unpacked. A file
# that fails its check is removed, so no wrong file stays under a real name.
set -euo pipefail

RELEASE_URL="https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026"
# The licence file is pinned to the commit that last changed it.
LICENCE_URL="https://raw.githubusercontent.com/Azure/AzurePublicDataset/4f5396adc24c2f154a797b2de8aeab0964e2c181/LICENSE"
LICENCE_SHA256="9bbc1ea9fe5c96df01b311a2ac864d5b18fc87b9948bfd14770e4b44db755ee9"
MAX_BYTES="${COPACK_TRACE_MAX_BYTES:-2000000000}"
DEFAULT_DATES="2026-06-01 2026-06-02"

# date, bytes, sha256
ASSETS="
2026-06-01 594479134 cacad69f23d3c87ac54d788fec3f8e9c84df82c0cc9638d693340423c14e68e9
2026-06-02 621345734 95b0450041095dbe88181b88841c64b1e42f55a0127aa7abe91c1c9d3b424240
2026-06-03 618403924 622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0
2026-06-04 572771629 fd81d45e0149cae10aa193f2c2536ae709a5eba61b5aa886e534587e80473028
2026-06-05 548375182 ababba256966dc8bb005c98fbb4b72faea5301e17dcd949fd5b69e71b8239c50
2026-06-06 124247983 9546e3fd156d379e2420b8a0ada496ff507cf74aab32b9fc97bd1b6b353fa182
2026-06-07 139262550 8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c
"

die() { echo "fetch_copilot_traces: $*" >&2; exit 1; }

[ $# -ge 1 ] || die "usage: $0 DEST_DIR [YYYY-MM-DD ...]"
DEST="$1"; shift
[ $# -ge 1 ] || set -- $DEFAULT_DATES

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
DEST="$(realpath -m "$DEST")"
case "$DEST/" in
  "$REPO_ROOT"/*) die "DEST_DIR is inside the repository; the data stays outside it" ;;
esac
mkdir -p "$DEST"

asset_field() {  # asset_field DATE COLUMN
  echo "$ASSETS" | awk -v d="$1" -v c="$2" '$1 == d { print $c }'
}

# 1. Sizes first: the listed sizes, then what the server says.
total=0
for d in "$@"; do
  bytes="$(asset_field "$d" 2)"
  [ -n "$bytes" ] || die "no archive for date $d (the release covers 2026-06-01 to 2026-06-07)"
  total=$((total + bytes))
done
echo "requested: $# archive(s), $total bytes (limit $MAX_BYTES)"
[ "$total" -le "$MAX_BYTES" ] || die "request is over the limit; set COPACK_TRACE_MAX_BYTES to allow it"

for d in "$@"; do
  want="$(asset_field "$d" 2)"
  got="$(curl -sSIL --fail "$RELEASE_URL/date.$d.tar.gz" \
    | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')"
  [ "$got" = "$want" ] || die "date $d: the server reports $got bytes, the list says $want"
  echo "size ok: date.$d.tar.gz $got bytes"
done

# 2. Licence text.
licence="$DEST/LICENSE.CC-BY-4.0.txt"
curl -sSL --fail -o "$licence.part" "$LICENCE_URL" || { rm -f -- "$licence.part"; die "licence text: download failed"; }
if ! echo "$LICENCE_SHA256  $licence.part" | sha256sum -c --quiet - 2>/dev/null; then
  rm -f -- "$licence.part"
  die "licence text does not match its checksum"
fi
mv "$licence.part" "$licence"
echo "licence ok: LICENSE.CC-BY-4.0.txt"

# 3. Download, check, unpack.
for d in "$@"; do
  sha="$(asset_field "$d" 3)"
  tgz="$DEST/date.$d.tar.gz"
  if [ -f "$tgz" ] && echo "$sha  $tgz" | sha256sum -c --quiet - 2>/dev/null; then
    echo "already here: date.$d.tar.gz"
  else
    rm -f -- "$tgz"  # a file here that failed the check above is not the archive
    curl -sSL --fail -o "$tgz.part" "$RELEASE_URL/date.$d.tar.gz" || { rm -f -- "$tgz.part"; die "date $d: download failed"; }
    if ! echo "$sha  $tgz.part" | sha256sum -c --quiet - 2>/dev/null; then
      rm -f -- "$tgz.part"
      die "date $d: checksum mismatch"
    fi
    mv "$tgz.part" "$tgz"
  fi
  echo "sha256 ok: date.$d.tar.gz $sha"
  # Refuse members that would leave DEST or that are not under date=<d>/.
  if tar -tzf "$tgz" | grep -v -E "^(\./)?date=$d(/[A-Za-z0-9._-]+)?/?$" | grep -q .; then
    die "date $d: the archive has members outside date=$d/"
  fi
  tar -xzf "$tgz" -C "$DEST" --no-same-owner
  n="$(find "$DEST/date=$d" -name 'shard-*.jsonl.gz' | wc -l)"
  echo "unpacked: date=$d, $n shard(s)"
done

# 4. A record of what is here. No host value goes into it.
{
  echo "source: $RELEASE_URL"
  echo "licence: CC-BY 4.0 (LICENSE.CC-BY-4.0.txt)"
  for d in "$@"; do
    echo "archive: date.$d.tar.gz bytes=$(asset_field "$d" 2) sha256=$(asset_field "$d" 3)"
  done
} > "$DEST/FETCHED.txt"
echo "done: see FETCHED.txt in the destination"
