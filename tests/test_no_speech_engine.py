from pathlib import Path

from horsedoor_live.app import HorseDoorApp
from horsedoor_live.settings import InMemoryKeyring, SecretStore, Settings, save_settings
from horsedoor_live.speech.none_engine import NoSpeechEngine
from horsedoor_live.speech.whisper_engine import WhisperEngine


def test_off_captions_setting_never_opens_mic(tmp_path: Path) -> None:
    save_settings(Settings(captions_mode="off"), tmp_path / "settings.json")
    app = HorseDoorApp(base_dir=tmp_path, secrets=SecretStore(backend=InMemoryKeyring()))
    assert isinstance(app._engine, NoSpeechEngine)

    app._gate.update_obs(connected=True, streaming=True)
    app._gate.update_relay(connected=True, twitch_live=True)
    assert app._gate.is_live
    assert not app._mic.is_open

    app._gate.update_relay(connected=True, twitch_live=False)
    assert not app._mic.is_open


def test_default_app_uses_whisper_engine(tmp_path: Path) -> None:
    app = HorseDoorApp(base_dir=tmp_path, secrets=SecretStore(backend=InMemoryKeyring()))
    assert isinstance(app._engine, WhisperEngine)
    assert app._settings.captions_mode == "large"
