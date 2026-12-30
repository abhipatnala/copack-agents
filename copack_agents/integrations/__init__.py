"""External agent framework integrations (OpenClaw host detection & plugin config generation)."""

from .openclaw import (
    detect_openclaw_environment,
    generate_openclaw_bundle,
    write_openclaw_bundle,
)

__all__ = [
    "detect_openclaw_environment",
    "generate_openclaw_bundle",
    "write_openclaw_bundle",
]
