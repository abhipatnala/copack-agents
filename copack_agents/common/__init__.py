"""Shared zero-dependency utility primitives reused across `copack_agents`."""

from .compat import install_legacy_module_aliases, resolve_legacy_attr
from .http import DIRECT_OPENER, is_loopback_host, urlopen_direct_if_local
from .posix import (
    clamp_u32,
    clamp_u64,
    drop_file_page_cache,
    fadvise_dontneed_fd,
    memory_fence,
    pid_alive,
    read_total_ram_gb,
)

__all__ = [
    "DIRECT_OPENER",
    "clamp_u32",
    "clamp_u64",
    "drop_file_page_cache",
    "fadvise_dontneed_fd",
    "install_legacy_module_aliases",
    "is_loopback_host",
    "memory_fence",
    "pid_alive",
    "read_total_ram_gb",
    "resolve_legacy_attr",
    "urlopen_direct_if_local",
]
