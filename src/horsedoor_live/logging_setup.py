"""Privacy-safe logging setup.

Logs only state changes, counts, versions, and errors.  Never writes audio,
screenshots, caption text, tokens, or passwords.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .constants import get_logs_dir


def configure_logging(
    logs_dir: Path | None = None,
    level: int = logging.INFO,
    enable_file: bool = True,
) -> logging.Logger:
    """Configure the package logger with rotating file and stream handlers."""
    logger = logging.getLogger("horsedoor_live")
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    if enable_file:
        target_dir = logs_dir if logs_dir is not None else get_logs_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_dir / "horsedoor-live.log",
            maxBytes=1_048_576,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger
