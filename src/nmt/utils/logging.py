"""Structured logging setup for CLI, training runs, and serving processes."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: str = "INFO",
    log_file: Path | str | None = None,
) -> logging.Logger:
    """Configure root `nmt` logger with console and optional file handlers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("nmt")
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Clear existing handlers to avoid duplicate output across repeated invocations
    logger.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `nmt` namespace."""
    if not name.startswith("nmt"):
        name = f"nmt.{name}"
    logger = logging.getLogger(name)
    root_nmt = logging.getLogger("nmt")
    if not root_nmt.handlers:
        configure_logging()
    return logger
