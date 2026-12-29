"""Application constants and standard Windows storage paths."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "HorseDoorLive"
APP_DISPLAY_NAME = "HorseDoor Live"

DEFAULT_RELAY_URL = "wss://horsedoor.entropi.ca/live/ingest"
CAPTIONS_BASE_URL = "https://horsedoor.entropi.ca/live/captions"
DEFAULT_OBS_URL = "ws://127.0.0.1:4455"

GITHUB_REPO = "adachis/horsedoor-live"
GITHUB_LATEST_RELEASE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"

UPDATE_CHECK_INTERVAL_SECONDS = 6 * 60 * 60
STATUS_HEARTBEAT_SECONDS = 10.0
RELAY_PING_INTERVAL_SECONDS = 20.0
SCREENSHOT_INTERVAL_SECONDS = 6.0
BACKOFF_MIN_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 60.0
MIC_CLOSE_TIMEOUT_SECONDS = 2.0

PRISM_CHECK_SECONDS = 2.0
PRISM_OPEN_DELAY_SECONDS = 15.0
PRISM_CLOSED_CHECKS = 2
PRISM_FAILED_CHECKS = 30

CLOSING_WORDS_SECONDS = 3.0

MIC_STALL_SECONDS = 10.0
MIC_RETRY_MIN_SECONDS = 5.0
MIC_RETRY_MAX_SECONDS = 60.0

SCREENSHOT_WIDTH = 768
SCREENSHOT_HEIGHT = 432
SCREENSHOT_QUALITY = 70
FULL_SCREENSHOT_WIDTH = 1280
FULL_SCREENSHOT_HEIGHT = 720
FULL_SCREENSHOT_QUALITY = 85
TARGET_SAMPLE_RATE = 16000

KEYRING_SERVICE = "HorseDoorLive"
KEYRING_RELAY_TOKEN_KEY = "relay_token"
KEYRING_OBS_PASSWORD_KEY = "obs_password"

LOG_DIR_NAME = "logs"
SETTINGS_FILE_NAME = "settings.json"
SETTINGS_BACKUPS_DIR_NAME = "settings-backups"

SETTINGS_BACKUP_INITIAL_DELAY_SECONDS = 120.0
SETTINGS_BACKUP_INTERVAL_SECONDS = 30 * 60.0
SETTINGS_BACKUP_RETRY_DELAY_SECONDS = 10.0
SETTINGS_BACKUP_MAX_FILE_BYTES = 20 * 1024 * 1024
SETTINGS_BACKUP_RETENTION_DAYS = 183
SETTINGS_BACKUP_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024


def get_app_data_dir(base_override: Path | None = None) -> Path:
    """Return the per-user application data directory (%LOCALAPPDATA%\\HorseDoorLive)."""
    if base_override is not None:
        return Path(base_override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / APP_NAME
    return Path.home() / "AppData" / "Local" / APP_NAME


def get_settings_path(base_override: Path | None = None) -> Path:
    """Return the path to settings.json."""
    return get_app_data_dir(base_override) / SETTINGS_FILE_NAME


def get_logs_dir(base_override: Path | None = None) -> Path:
    """Return the directory for diagnostic log files."""
    return get_app_data_dir(base_override) / LOG_DIR_NAME


def get_settings_backups_dir(base_override: Path | None = None) -> Path:
    """Return the directory holding versioned streaming app settings backups."""
    return get_app_data_dir(base_override) / SETTINGS_BACKUPS_DIR_NAME


def get_app_versions_dir(base_override: Path | None = None) -> Path:
    """Return the directory holding versioned application installs."""
    return get_app_data_dir(base_override) / "app"


def get_runtime_dir(base_override: Path | None = None) -> Path:
    """Return the directory reserved for downloaded speech runtime files."""
    return get_app_data_dir(base_override) / "runtime"


def get_models_dir(base_override: Path | None = None) -> Path:
    """Return the directory reserved for downloaded speech models."""
    return get_app_data_dir(base_override) / "models"


def get_launcher_path(base_override: Path | None = None) -> Path:
    """Return the path to the stable HorseDoorLive.exe launcher."""
    return get_app_data_dir(base_override) / "HorseDoorLive.exe"
