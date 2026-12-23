"""Speech engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

InterimCallback = Callable[[int, str], None]
FinalCallback = Callable[[int, str], None]


class SpeechEngine(ABC):
    """Plug-in interface for live speech-to-text engines."""

    def __init__(
        self,
        on_interim: InterimCallback | None = None,
        on_final: FinalCallback | None = None,
    ) -> None:
        self._on_interim = on_interim
        self._on_final = on_final

    def set_callbacks(
        self,
        on_interim: InterimCallback | None = None,
        on_final: FinalCallback | None = None,
    ) -> None:
        """Set or replace caption callbacks."""
        self._on_interim = on_interim
        self._on_final = on_final

    def interim(self, utterance_id: int, text: str) -> None:
        """Emit an interim caption for an open utterance."""
        if self._on_interim is not None:
            self._on_interim(utterance_id, text)

    def final(self, utterance_id: int, text: str) -> None:
        """Emit a final caption when an utterance closes."""
        if self._on_final is not None:
            self._on_final(utterance_id, text)

    @property
    def load_stats(self) -> tuple[float, float]:
        """Return queued audio seconds and the last decode's real-time factor."""
        return 0.0, 0.0

    @abstractmethod
    def start(self, device_id: str | None = None) -> None:
        """Start capturing and transcribing from the selected microphone."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing, release the microphone, and drop any buffered audio."""
