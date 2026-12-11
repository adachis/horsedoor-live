"""SHA-256 pinned downloader for runtime and model artifacts."""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path
from typing import Callable

from .constants import get_models_dir, get_runtime_dir

logger = logging.getLogger("horsedoor_live.downloader")

ProgressCallback = Callable[[int, int | None, str], None]


class HashMismatchError(ValueError):
    """Raised when a downloaded file's SHA-256 digest does not match expectations."""


def sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_pinned_file(
    url: str,
    dest_dir: Path,
    filename: str,
    expected_sha256: str,
    *,
    label: str = "component",
    on_progress: ProgressCallback | None = None,
    timeout: float = 30.0,
) -> Path:
    """Download a file into dest_dir, verify SHA-256, and report tooltip progress."""
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("expected_sha256 must be a 64-character hex string")

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename
    if dest_path.exists():
        if sha256_file(dest_path) == expected:
            if on_progress is not None:
                size = dest_path.stat().st_size
                on_progress(size, size, f"HorseDoor Live - {label} ready")
            return dest_path
        logger.warning("Existing %s failed SHA-256 check; re-downloading", filename)
        dest_path.unlink(missing_ok=True)

    part_path = dest_dir / f".{filename}.part"
    part_path.unlink(missing_ok=True)

    req = urllib.request.Request(url, headers={"User-Agent": "HorseDoorLive"})
    hasher = hashlib.sha256()
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_len = resp.headers.get("Content-Length")
            total = int(raw_len) if raw_len and raw_len.isdigit() else None
            with part_path.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        if total and total > 0:
                            pct = min(100, int(downloaded * 100 / total))
                            msg = f"HorseDoor Live - Downloading {label} ({pct}%)"
                        else:
                            mb = downloaded / (1024 * 1024)
                            msg = f"HorseDoor Live - Downloading {label} ({mb:.1f} MB)"
                        on_progress(downloaded, total, msg)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    actual = hasher.hexdigest()
    if actual != expected:
        part_path.unlink(missing_ok=True)
        raise HashMismatchError(f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}")

    os.replace(part_path, dest_path)
    if on_progress is not None:
        on_progress(downloaded, downloaded, f"HorseDoor Live - {label} ready")
    logger.info("Downloaded %s (%d bytes)", filename, downloaded)
    return dest_path


def download_runtime_artifact(
    url: str,
    filename: str,
    expected_sha256: str,
    *,
    base_dir: Path | None = None,
    subdir: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Download a SHA-256 pinned runtime archive into %LOCALAPPDATA%\\HorseDoorLive\\runtime."""
    dest_dir = get_runtime_dir(base_dir) / subdir if subdir else get_runtime_dir(base_dir)
    return download_pinned_file(
        url,
        dest_dir,
        filename,
        expected_sha256,
        label="speech runtime",
        on_progress=on_progress,
    )


def download_model_artifact(
    url: str,
    filename: str,
    expected_sha256: str,
    *,
    base_dir: Path | None = None,
    subdir: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Download a SHA-256 pinned speech model into %LOCALAPPDATA%\\HorseDoorLive\\models."""
    dest_dir = get_models_dir(base_dir) / subdir if subdir else get_models_dir(base_dir)
    return download_pinned_file(
        url,
        dest_dir,
        filename,
        expected_sha256,
        label="speech model",
        on_progress=on_progress,
    )
