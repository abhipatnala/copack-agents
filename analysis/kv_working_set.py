"""The reuse working set of a block access log, and the CPU tier that a run script takes from it.

This file imports the standard library only, and nothing from this package,
so a run script can call it on a host that has no checkout on its path:

    python3 analysis/kv_working_set.py ACCESS_LOG --gpu-gib 20 --tier-gib 1.5 3 6 12 24

It prints one JSON object. Or load the file and call ``summary``.

What is counted (interface contract 3): the reference string of a log is
every ``insert``, every ``hit`` with ``tier`` = ``cpu`` and every ``reload``,
in file order. A reference to a block that was referenced before is a reuse.
Its stack distance is the size of the different blocks that were referenced
since the last reference to it, plus its own size. A tier that keeps the most
recently used blocks and holds S bytes serves a reuse when the stack distance
is at most S. So:

- the **reuse working set** is the largest stack distance: the smallest such
  tier that serves every reuse of the log;
- the **served share** of a tier size is the share of the reuses whose stack
  distance is at most that size.

Both are properties of the log and of the sizes. No rule here reads a result
of a cell to choose a value: the tier comes from the log of the reference
cell by a fixed formula (``cpu_tier_bytes``).

Limits: the stack distance is exact for blocks of one size, which is what the
server writes; with blocks of several sizes it is the usual approximation. A
start line begins a new segment (a new server), and the stack starts empty.
"""

import argparse
import json
import sys

GIB = 1024 ** 3
REFERENCE_EVENTS = ("insert", "reload")  # and a hit with tier = cpu
SCHEMA = "copack-access-log/1"
# The plan's rule for the CPU tier of the one-host cells: half of what the GPU does not hold,
# between these two sizes.
TIER_MIN_BYTES = 3 * GIB // 2
TIER_MAX_BYTES = 12 * GIB


class AccessLogError(ValueError):
    """The access log does not have the form of interface contract 3."""


def read_segments(lines):
    """The reference strings of a log: one list of (block, bytes) per segment.

    ``lines`` is an iterable of text lines or of parsed objects. A block
    whose line has ``bytes`` = 0 takes the ``block_bytes`` of its segment's
    start line. A reference with no size at all is an error.
    """
    segments = []
    block_bytes = 0
    for n, line in enumerate(lines, 1):
        if isinstance(line, str):
            if not line.strip():
                continue
            try:
                line = json.loads(line)
            except ValueError as exc:
                raise AccessLogError(f"line {n}: not a JSON object ({exc})") from None
        if not isinstance(line, dict) or "ev" not in line:
            raise AccessLogError(f"line {n}: an access-log line is an object with the key ev")
        ev = line["ev"]
        if ev == "start":
            if line.get("schema") != SCHEMA:
                raise AccessLogError(f"line {n}: the start line must have the schema {SCHEMA}")
            block_bytes = int(line.get("block_bytes") or 0)
            segments.append([])
            continue
        if not segments:
            raise AccessLogError(f"line {n}: the log must begin with a start line")
        if ev in REFERENCE_EVENTS or (ev == "hit" and line.get("tier") == "cpu"):
            size = int(line.get("bytes") or 0) or block_bytes
            if size <= 0:
                raise AccessLogError(f"line {n}: the reference has no size (bytes is 0 and the start line has no "
                                     "block_bytes)")
            block = line.get("block")
            if not isinstance(block, str) or not block:
                raise AccessLogError(f"line {n}: the reference has no block id")
            segments[-1].append((block, size))
    return segments


def stack_distances(refs):
    """The stack distance in bytes of every reuse of one reference string, in order.

    A first reference to a block has no distance and is left out. The work
    is one pass with a tree of partial sums, so a long log stays cheap.
    """
    n = len(refs)
    tree = [0] * (n + 1)  # a Fenwick tree over reference positions; a block's size sits at its last position

    def add(i, delta):
        i += 1
        while i <= n:
            tree[i] += delta
            i += i & -i

    def prefix(i):  # the sum of the sizes at positions 0 to i
        i += 1
        total = 0
        while i > 0:
            total += tree[i]
            i -= i & -i
        return total

    last = {}  # block -> (position, size)
    live = 0  # the size of every block seen so far
    out = []
    for pos, (block, size) in enumerate(refs):
        if block in last:
            old_pos, old_size = last[block]
            # blocks whose last reference is after this block's last reference, plus the block
            out.append(live - prefix(old_pos) + size)
            add(old_pos, -old_size)
            live -= old_size
        add(pos, size)
        live += size
        last[block] = (pos, size)
    return out


def working_set_bytes(distances):
    """The reuse working set: the smallest tier that serves every reuse. 0 for a log with no reuse."""
    return max(distances, default=0)


def served_share(distances, tier_bytes):
    """The share of the reuses that a tier of ``tier_bytes`` serves. None for a log with no reuse."""
    if not distances:
        return None
    return sum(1 for d in distances if d <= tier_bytes) / len(distances)


def cpu_tier_bytes(working_set, gpu_bytes, lo=TIER_MIN_BYTES, hi=TIER_MAX_BYTES):
    """The CPU tier for the cells that follow the reference cell: (tier, binds).

    The tier is half of the working set that the GPU does not hold, and not
    below ``lo`` or above ``hi``. ``binds`` says whether that tier is smaller
    than what the GPU does not hold. It is False when the lower limit lifted
    the tier to that size or above it: then the tier cannot bind, and the run
    script must say so and not go on as if it did.
    """
    if working_set < 0 or gpu_bytes < 0 or lo <= 0 or hi < lo:
        raise ValueError("sizes are 0 or more, and the limits are in order")
    rest = max(0, working_set - gpu_bytes)
    tier = min(hi, max(lo, rest // 2))
    return tier, tier < rest


def chunk_bytes_of_tier(tier_bytes, capacity_blocks, log_chunk_bytes):
    """The size of one chunk as the server made it, held against the chunk size that the log names.

    The plugin writes the run script's chunk size into the access log, and
    the server's own count of chunks (``capacity_blocks``). If the server
    puts k blocks into a chunk, every byte size of the log is k times too
    small, and counts in chunks stay right. Every chunk has one size, so
    the true size is the tier's size over ``capacity_blocks``.

    Returns (bytes of one chunk, their ratio to ``log_chunk_bytes``, True
    when the two differ). The server makes whole chunks, so a ratio from 1
    up to 1 + 1/capacity_blocks is the rounding of the tier, and no difference.
    """
    if capacity_blocks <= 0 or log_chunk_bytes <= 0 or tier_bytes <= 0:
        raise AccessLogError("the tier size, capacity_blocks and the chunk size must be above 0")
    true = tier_bytes / capacity_blocks
    ratio = true / log_chunk_bytes
    return true, ratio, not 1.0 <= ratio < 1.0 + 1.0 / capacity_blocks


def summary(lines, gpu_bytes=0, tier_sizes=(), kv_tier_bytes=0):
    """Everything a run script and a figure need from one log, as a dict of plain numbers.

    With more than one segment the distances of all segments are taken
    together, and the working set is the largest of them. With
    ``kv_tier_bytes`` (the size of the server's CPU KV tier) and a start
    line that gives ``capacity_blocks``, every reference takes the chunk
    size that the two give, in whole bytes, and not the size in the log.
    The result then also holds ``chunk_bytes``, ``chunk_ratio`` and
    ``chunk_differs`` (``chunk_bytes_of_tier``).
    """
    chunk = {}
    if not kv_tier_bytes:
        return _summary(lines, gpu_bytes, tier_sizes)

    def parsed(x):
        try:
            return json.loads(x) if isinstance(x, str) else x
        except ValueError:
            return x  # read_segments names the line

    lines = [parsed(x) for x in lines if not isinstance(x, str) or x.strip()]
    start = next((x for x in lines if isinstance(x, dict) and x.get("ev") == "start"), None)
    if start and int(start.get("capacity_blocks") or 0) > 0:
        logged = int(start.get("block_bytes") or 0)
        size = kv_tier_bytes // int(start["capacity_blocks"])
        true, ratio, differs = chunk_bytes_of_tier(kv_tier_bytes, int(start["capacity_blocks"]), logged or size)
        chunk = {"chunk_bytes": size, "chunk_ratio": ratio, "chunk_differs": differs}
        lines = [dict(x, block_bytes=size, **({"bytes": size} if "bytes" in x else {})) if isinstance(x, dict) else x
                 for x in lines]
    result = _summary(lines, gpu_bytes, tier_sizes)
    result.update(chunk)
    return result


def _summary(lines, gpu_bytes, tier_sizes):
    segments = read_segments(lines)
    distances = [d for refs in segments for d in stack_distances(refs)]
    working_set = working_set_bytes(distances)
    tier, binds = cpu_tier_bytes(working_set, gpu_bytes)
    return {
        "segments": len(segments),
        "references": sum(len(refs) for refs in segments),
        "reuses": len(distances),
        "working_set_bytes": working_set,
        "gpu_bytes": gpu_bytes,
        "cpu_tier_bytes": tier,
        "cpu_tier_binds": binds,
        "by_tier": [{"tier_bytes": int(s), "served_share": served_share(distances, int(s)),
                     "working_set_over_tier": working_set / int(s)} for s in tier_sizes],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reuse working set of a block access log, and the CPU tier from it.")
    ap.add_argument("access_log")
    ap.add_argument("--gpu-gib", type=float, default=0.0, help="what the GPU holds of the working set, in GiB")
    ap.add_argument("--tier-gib", type=float, nargs="*", default=[], help="tier sizes for the served share")
    args = ap.parse_args(argv)
    with open(args.access_log, encoding="utf-8") as f:
        result = summary(f, int(args.gpu_gib * GIB), [int(s * GIB) for s in args.tier_gib])
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
