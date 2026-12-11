"""Tests for settings persistence, fake keyring backend, and tray UI helpers."""

from __future__ import annotations

from horsedoor_live.constants import CAPTIONS_BASE_URL, DEFAULT_RELAY_URL
from horsedoor_live.privacy_gate import TrayState
from horsedoor_live.settings import (
    InMemoryKeyring,
    SecretStore,
    Settings,
    load_settings,
    needs_first_run_setup,
    save_settings,
)
from horsedoor_live.ui.icons import create_tray_icon
from horsedoor_live.ui.tray import build_captions_url


def test_settings_and_fake_keyring_roundtrip(tmp_path):
    settings_file = tmp_path / "HorseDoorLive" / "settings.json"
    fake_keyring = InMemoryKeyring()
    secrets = SecretStore(backend=fake_keyring)

    initial = load_settings(settings_file)
    assert initial.effective_relay_url() == DEFAULT_RELAY_URL
    assert needs_first_run_setup(initial, secrets) is True

    secrets.set_relay_token("tok-secret-123")
    secrets.set_obs_password("obs-pass-456")
    updated = Settings(
        mic_device="Shure SM7B",
        start_with_windows=True,
        relay_url="ws://127.0.0.1:9999/ingest",
        first_run_completed=True,
    )
    save_settings(updated, settings_file)

    raw_json = settings_file.read_text(encoding="utf-8")
    assert "tok-secret-123" not in raw_json
    assert "obs-pass-456" not in raw_json

    reloaded = load_settings(settings_file)
    assert reloaded == updated
    assert secrets.get_relay_token() == "tok-secret-123"
    assert secrets.get_obs_password() == "obs-pass-456"
    assert needs_first_run_setup(reloaded, secrets) is False


def test_tray_icons_and_captions_url():
    assert build_captions_url(None) is None
    assert build_captions_url("richard") == f"{CAPTIONS_BASE_URL}?room=richard"

    for state in TrayState:
        img = create_tray_icon(state, size=32)
        assert img.size == (32, 32)
        assert img.mode == "RGBA"
