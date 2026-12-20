"""Probe: which call reads swapped pages of another process back?

Run it on the benchmark host, as the user that runs the harness:

    python3 -m benchmarks.swap_readback_probe

It needs swap that the caller's cgroup may use, and nothing else: no root and
no host setting is changed. For a private file mapping and, as a control, for
an anonymous mapping, a child process dirties its pages and pages them out
with madvise(MADV_PAGEOUT). Then:

  step 1   MADV_WILLNEED on the swapped range (through process_madvise from
           the parent; from the child itself when the parent lacks
           CAP_SYS_NICE; the kernel runs the same code for both). The probe
           counts the pages the host swapped in during the call, and the major
           faults the child then takes when it touches the pages.
  step 2   after a second page-out, the read-back of benchmarks.agent_swap
           (pagemap, then process_vm_readv). The probe counts the pages still
           in swap afterwards.

The first line of output starts with HOST and holds the kernel release, the
id of this boot of the host (a run of the swap_agent modes asks for the
probe's output from the same boot), the number of swap areas, kernel.yama.ptrace_scope, vm.page-cluster and the
caller's user id. The last line starts with DECIDE and holds the answer.
Without swap the last line starts with NO_SWAP and the exit code is 2.

`--child` runs the child alone: a stand-in for a VM process, also used by the
tests. It maps `pages` pages, prints "READY <address> <bytes>", and then obeys
one command per line on stdin: dirty, pageout, drop, willneed, touch, unmap
<first page> <pages>, exit.
"""

from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from benchmarks import agent_swap

PAGE = agent_swap.PAGE
MADV_WILLNEED = 3
MADV_PAGEOUT = 21
SYS_PIDFD_OPEN = 434
SYS_PROCESS_MADVISE = 440


def _majflt() -> int:
    # Field 12 of /proc/self/stat; the command name (field 2) may hold spaces.
    text = Path("/proc/self/stat").read_text(encoding="utf-8")
    return int(text.rsplit(")", 1)[1].split()[9])


def child_main(path: str, pages: int, kind: str) -> int:
    length = pages * PAGE
    prot = mmap.PROT_READ | mmap.PROT_WRITE
    if kind == "file":
        fd = os.open(path, os.O_RDONLY)
        mem = mmap.mmap(fd, length, flags=mmap.MAP_PRIVATE, prot=prot)
    else:
        mem = mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=prot)
    hold = ctypes.c_char.from_buffer(mem)
    addr = ctypes.addressof(hold)
    libc = ctypes.CDLL(None, use_errno=True)
    print(f"READY {addr} {length}", flush=True)
    for line in sys.stdin:
        cmd = line.split()
        reply = "OK"
        try:
            if not cmd or cmd[0] == "exit":
                break
            if cmd[0] == "dirty":
                for i in range(pages):
                    mem[i * PAGE] = i % 251 + 1
            elif cmd[0] == "pageout":
                mem.madvise(MADV_PAGEOUT)
            elif cmd[0] == "drop":
                # The pages leave the page table (their content is lost): the
                # tests' stand-in for pages that the kernel moved to swap.
                mem.madvise(mmap.MADV_DONTNEED)
            elif cmd[0] == "willneed":
                mem.madvise(MADV_WILLNEED)
            elif cmd[0] == "touch":
                before = _majflt()
                total = sum(mem[i * PAGE] for i in range(pages))
                reply = f"OK {_majflt() - before} {total}"
            elif cmd[0] == "unmap":
                libc.munmap(ctypes.c_void_p(addr + int(cmd[1]) * PAGE), ctypes.c_size_t(int(cmd[2]) * PAGE))
            else:
                reply = "ERR unknown command"
        except OSError as exc:
            reply = f"ERR {exc}"
        print(reply, flush=True)
    return 0


class Child:
    """The child process and its mapping."""

    def __init__(self, path: str, pages: int, kind: str = "file") -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "benchmarks.swap_readback_probe", "--child", path, str(pages), kind],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert self.proc.stdout is not None
        words = self.proc.stdout.readline().split()
        if len(words) != 3 or words[0] != "READY":
            self.close()
            raise RuntimeError(f"the child did not start: {words}")
        self.pid = self.proc.pid
        self.addr, self.length = int(words[1]), int(words[2])

    def cmd(self, text: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().strip()

    def close(self) -> None:
        """End the child (it is this process's own) and wait for it."""
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe is not None:
                pipe.close()


def swapped_pages(child: Child) -> int:
    lo, hi = child.addr, child.addr + child.length
    return sum(min(b, hi) - max(a, lo) for a, b in agent_swap.flag_ranges(child.pid)
               if a < hi and b > lo) // PAGE


def host_swapins() -> int:
    """Pages the host has read from swap or from zswap since boot."""
    total = 0
    for line in Path("/proc/vmstat").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition(" ")
        if name in ("pswpin", "zswpin"):
            total += int(value)
    return total


def fs_type(folder: str, mounts_text: str | None = None) -> str:
    """File system type of the mount that holds `folder`, from /proc/mounts."""
    if mounts_text is None:
        mounts_text = Path("/proc/mounts").read_text(encoding="utf-8")
    real = os.path.realpath(folder)
    best, kind = "", ""
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        point = parts[1].rstrip("/")
        if (real == point or real.startswith(point + "/")) and len(point) >= len(best):
            best, kind = point, parts[2]
    return kind


def host_line(proc_root: str | Path = "/proc") -> str:
    """The host settings that decide whether the read-back may run: kernel
    release, swap areas, the Yama ptrace setting, swap readahead and the
    caller's user id. With ptrace_scope 1 a caller without CAP_SYS_PTRACE must
    be an ancestor of the VM process; with 3 every caller is refused."""
    proc = Path(proc_root)

    def text(rel: str) -> str:
        try:
            return (proc / rel).read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    return (f"HOST kernel={text('sys/kernel/osrelease') or 'unknown'} "
            f"boot_id={text('sys/kernel/random/boot_id') or 'unknown'} "
            f"swap_areas={len(text('swaps').splitlines()[1:])} "
            f"kernel.yama.ptrace_scope={text('sys/kernel/yama/ptrace_scope') or 'not_set'} "
            f"vm.page-cluster={text('sys/vm/page-cluster') or 'unknown'} uid={os.geteuid()}")


def remote_willneed(child: Child) -> str:
    """process_madvise(MADV_WILLNEED) on the child's mapping. Returns "" or the error."""
    libc = ctypes.CDLL(None, use_errno=True)
    pidfd = libc.syscall(SYS_PIDFD_OPEN, child.pid, 0)
    if pidfd < 0:
        return f"pidfd_open: {os.strerror(ctypes.get_errno())}"
    try:
        vec = agent_swap._IoVec(ctypes.c_void_p(child.addr), child.length)
        libc.syscall.restype = ctypes.c_long
        got = libc.syscall(SYS_PROCESS_MADVISE, pidfd, ctypes.byref(vec), ctypes.c_ulong(1),
                           MADV_WILLNEED, ctypes.c_uint(0))
        return "" if got >= 0 else f"process_madvise: {os.strerror(ctypes.get_errno())}"
    finally:
        os.close(pidfd)


def probe_kind(path: str, pages: int, kind: str, settle_s: float = 1.0) -> dict[str, object]:
    """Both steps for one kind of mapping. `settle_s` is the wait after each
    call that starts I/O without waiting for it."""
    child = Child(path, pages, kind)
    try:
        child.cmd("dirty")
        out: dict[str, object] = {"kind": kind, "pages": pages, "pageout": child.cmd("pageout")}
        time.sleep(settle_s)
        out["swapped"] = swapped = swapped_pages(child)
        ins0 = host_swapins()
        err = remote_willneed(child)
        out["willneed_by"] = "process_madvise"
        if err:
            out["willneed_by"] = f"the child's own madvise ({err})"
            child.cmd("willneed")
        time.sleep(settle_s)
        out["willneed_swapins"] = host_swapins() - ins0
        out["swapped_after_willneed"] = swapped_pages(child)
        out["touch_major_faults"] = int((child.cmd("touch").split() + ["-1", "-1"])[1])
        child.cmd("pageout")
        time.sleep(settle_s)
        out["swapped_2"] = swapped_pages(child)
        lo, hi = child.addr, child.addr + child.length
        ranges = [(max(a, lo), min(b, hi)) for a, b in agent_swap.flag_ranges(child.pid) if a < hi and b > lo]
        done, unread, code = agent_swap.read_ranges(child.pid, ranges)
        out.update(readv_pages=done // PAGE, readv_unread_pages=unread // PAGE, readv_errno=code,
                   swapped_after_readv=swapped_pages(child))
        # "yes" needs most of the swapped pages; a few swap-ins are other processes.
        out["willneed_reads_back"] = (
            "unknown" if swapped == 0 else "yes" if out["willneed_swapins"] >= swapped // 2 else "no")
        out["readv_reads_back"] = (
            "unknown" if out["swapped_2"] == 0 else
            "yes" if done > 0 and out["swapped_after_readv"] == 0 else "no")
        return out
    finally:
        child.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--child", nargs=3, metavar=("FILE", "PAGES", "KIND"))
    ap.add_argument("--pages", type=int, default=4096, help="pages in each mapping")
    ap.add_argument("--dir", default=".", help="folder on a disk for the mapped file (not tmpfs)")
    args = ap.parse_args(argv)
    if args.child:
        return child_main(args.child[0], int(args.child[1]), args.child[2])
    print(host_line())
    swaps = Path("/proc/swaps").read_text(encoding="utf-8").splitlines()[1:]
    if not swaps:
        print("NO_SWAP /proc/swaps lists no swap area: this host cannot decide the question")
        return 2
    fs = fs_type(args.dir)
    if fs in ("tmpfs", "ramfs", "devtmpfs", "hugetlbfs", ""):
        # A file in RAM is shmem to the kernel, which is the other case of the question.
        print(f"WRONG_DIR {args.dir!r} is on {fs or 'an unknown file system'}: give --dir a folder on a disk")
        return 2
    with tempfile.NamedTemporaryFile(prefix="swap_probe_", dir=args.dir) as backing:
        backing.truncate(args.pages * PAGE)
        res = {kind: probe_kind(backing.name, args.pages, kind) for kind in ("anon", "file")}
    for out in res.values():
        print(" ".join(f"{key}={str(value).replace(' ', '_')}" for key, value in out.items()))
    file_res, anon_res = res["file"], res["anon"]
    if file_res["swapped"] == 0 or file_res["swapped_2"] == 0:
        print("DECIDE nothing: the page-out moved no page of the file mapping to swap "
              "(swap full, or the caller's cgroup has memory.swap.max 0)")
        return 3
    print(f"DECIDE madvise_reads_back_private_file={file_res['willneed_reads_back']} "
          f"madvise_reads_back_anonymous={anon_res['willneed_reads_back']} "
          f"process_vm_readv_reads_back_private_file={file_res['readv_reads_back']} "
          f"process_vm_readv_reads_back_anonymous={anon_res['readv_reads_back']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
