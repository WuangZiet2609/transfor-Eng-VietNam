"""Shared cross-cutting utilities for logging, seeding, hardware detection, and safe I/O."""

from nmt.utils.device import collect_hardware_info, resolve_device_and_dtype
from nmt.utils.io import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    ensure_dir,
    read_json,
    read_jsonl,
    sha256_dir,
    sha256_file,
)
from nmt.utils.logging import configure_logging, get_logger
from nmt.utils.seed import set_global_seed

__all__ = [
    "append_jsonl",
    "atomic_write_json",
    "atomic_write_text",
    "collect_hardware_info",
    "configure_logging",
    "ensure_dir",
    "get_logger",
    "read_json",
    "read_jsonl",
    "resolve_device_and_dtype",
    "set_global_seed",
    "sha256_dir",
    "sha256_file",
]
