from pathlib import Path

from horsedoor_live.app import HorseDoorApp
from horsedoor_live.settings import InMemoryKeyring, SecretStore
from horsedoor_live.speech.none_engine import NoSpeechEngine


def test_default_app_engine_never_opens_mic(tmp_path: Path) -> None:
    app = HorseDoorApp(base_dir=tmp_path, secrets=SecretStore(backend=InMemoryKeyring()))
    assert isinstance(app._engine, NoSpeechEngine)

    app._gate.update_obs(connected=True, streaming=True)
    app._gate.update_relay(connected=True, twitch_live=True)
    assert app._gate.is_live
    assert not app._mic.is_open

    app._gate.update_relay(connected=True, twitch_live=False)
    assert not app._mic.is_open
