"""tests/fake_firecracker.py with one change: a load with resume_vm false reads one guest page.

It stands in for a host whose load touches guest memory, for example KVM's write
of the wall clock into the guest when the clock MSR is restored. The read faults,
and the pager serves the page, so the paused VM then maps 4 KiB of guest memory.
"""
import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_firecracker as fake  # noqa: E402


class TouchingVm(fake.FakeVm):
    def load(self, body: dict) -> None:
        super().load(body)
        if body.get("resume_vm") is False and self.addr:
            buf = ctypes.create_string_buffer(fake.PAGE)
            fake.libc.memcpy(buf, self.addr + 5 * fake.PAGE, fake.PAGE)  # one fault


fake.FakeVm = TouchingVm

if __name__ == "__main__":
    raise SystemExit(fake.main())
