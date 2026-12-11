"""Speech engine used until a real recognizer ships: never opens the microphone."""

from __future__ import annotations

from .base import SpeechEngine


class NoSpeechEngine(SpeechEngine):
    """Leaves the microphone closed and emits no captions."""

    def start(self, device_id: str | None = None) -> None:
        return None

    def stop(self) -> None:
        return None
