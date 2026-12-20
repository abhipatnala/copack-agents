# Fixture for tests/test_mem_harness_memstat.py

`cgroup/` and `proc/` hold one memory sample of a sandbox cgroup, in the form
of the kernel's own files. The values are those of a bare-metal pilot run
(Linux 7.0, Firecracker 1.11.0, 5,120 MiB cap, 32 GiB swap limit) at its first
OOM kill, with 463 VM processes in the cgroup.

That run inherited a file-descriptor limit of 1,048,576, so `vmalloc` is
about 8 MiB per VM. The numbers are a parser fixture, not a result.

`default-modes-rows.json` holds the header and the rows of a density run in the
mock runtime, for tests/test_mem_harness_seam.py. Its host fields are test
values (`test`, `test.none`, `0.0.0-test`). It is not a result.
