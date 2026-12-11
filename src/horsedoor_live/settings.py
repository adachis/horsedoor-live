"""Settings persistence and Windows Credential Manager secret storage."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import keyring
from keyring.errors import PasswordDeleteError

from .constants import (
    DEFAULT_OBS_URL,
    DEFAULT_RELAY_URL,
    KEYRING_OBS_PASSWORD_KEY,
    KEYRING_RELAY_TOKEN_KEY,
    KEYRING_SERVICE,
    get_settings_path,
)

VALID_CAPTIONS_MODES = ("large", "small", "off")
DEFAULT_CAPTIONS_MODE = "large"


def normalize_captions_mode(value: object) -> str:
    """Normalize a captions mode setting to 'large', 'small', or 'off'."""
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in VALID_CAPTIONS_MODES:
            return cleaned
    return DEFAULT_CAPTIONS_MODE


class KeyringProtocol(Protocol):
    """Minimal keyring interface for dependency injection and testing."""

    def get_password(self, service_name: str, username: str) -> str | None: ...
    def set_password(self, service_name: str, username: str, password: str) -> None: ...
    def delete_password(self, service_name: str, username: str) -> None: ...


class SystemKeyring:
    """Adapter over the standard keyring library (WinVaultKeyring on Windows)."""

    def get_password(self, service_name: str, username: str) -> str | None:
        return keyring.get_password(service_name, username)

    def set_password(self, service_name: str, username: str, password: str) -> None:
        keyring.set_password(service_name, username, password)

    def delete_password(self, service_name: str, username: str) -> None:
        try:
            keyring.delete_password(service_name, username)
        except PasswordDeleteError:
            pass


class InMemoryKeyring:
    """Fake keyring backend for unit and integration tests."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._store.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self._store[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self._store.pop((service_name, username), None)


@dataclass
class Settings:
    """Non-secret user settings stored in %LOCALAPPDATA%\\HorseDoorLive\\settings.json."""

    mic_device: str | None = None
    start_with_windows: bool = False
    relay_url: str = DEFAULT_RELAY_URL
    obs_url: str = DEFAULT_OBS_URL
    first_run_completed: bool = False
    captions_mode: str = DEFAULT_CAPTIONS_MODE

    def effective_relay_url(self) -> str:
        """Return the configured relay URL or the production default."""
        val = (self.relay_url or "").strip()
        return val if val else DEFAULT_RELAY_URL

    def effective_obs_url(self) -> str:
        """Return the configured OBS WebSocket URL or the local default."""
        val = (self.obs_url or "").strip()
        return val if val else DEFAULT_OBS_URL


class SecretStore:
    """Reads and writes the relay token and OBS password via Credential Manager."""

    def __init__(self, backend: KeyringProtocol | None = None, service: str = KEYRING_SERVICE) -> None:
        self._backend: KeyringProtocol = backend if backend is not None else SystemKeyring()
        self._service = service

    def get_relay_token(self) -> str:
        return self._backend.get_password(self._service, KEYRING_RELAY_TOKEN_KEY) or ""

    def set_relay_token(self, token: str) -> None:
        cleaned = token.strip()
        if cleaned:
            self._backend.set_password(self._service, KEYRING_RELAY_TOKEN_KEY, cleaned)
        else:
            self._backend.delete_password(self._service, KEYRING_RELAY_TOKEN_KEY)

    def get_obs_password(self) -> str:
        return self._backend.get_password(self._service, KEYRING_OBS_PASSWORD_KEY) or ""

    def set_obs_password(self, password: str) -> None:
        if password:
            self._backend.set_password(self._service, KEYRING_OBS_PASSWORD_KEY, password)
        else:
            self._backend.delete_password(self._service, KEYRING_OBS_PASSWORD_KEY)


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from JSON, falling back to defaults if absent or invalid."""
    target = path if path is not None else get_settings_path()
    if not target.exists():
        return Settings()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return Settings()
    except (OSError, ValueError):
        return Settings()

    return Settings(
        mic_device=raw.get("mic_device") if isinstance(raw.get("mic_device"), str) else None,
        start_with_windows=bool(raw.get("start_with_windows", False)),
        relay_url=str(raw.get("relay_url") or DEFAULT_RELAY_URL),
        obs_url=str(raw.get("obs_url") or DEFAULT_OBS_URL),
        first_run_completed=bool(raw.get("first_run_completed", False)),
        captions_mode=normalize_captions_mode(raw.get("captions_mode")),
    )


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    """Atomically write non-secret settings to JSON."""
    target = path if path is not None else get_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(settings), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def needs_first_run_setup(settings: Settings, secrets: SecretStore) -> bool:
    """Return True when pairing has not been completed or no relay token is saved."""
    return (not settings.first_run_completed) or (not secrets.get_relay_token())
