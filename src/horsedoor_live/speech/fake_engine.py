"""Fake speech engine for tests and end-to-end pipeline verification."""

from __future__ import annotations

import threading
import numpy as np

from .base import FinalCallback, InterimCallback, SpeechEngine
from .capture import MicCapture


class FakeSpeechEngine(SpeechEngine):
    """Turns microphone audio levels into numbered placeholder captions."""

    def __init__(
        self,
        mic_capture: MicCapture,
        on_interim: InterimCallback | None = None,
        on_final: FinalCallback | None = None,
        speech_threshold: float = 0.01,
        hangover_chunks: int = 4,
        max_utterance_chunks: int = 20,
    ) -> None:
        super().__init__(on_interim=on_interim, on_final=on_final)
        self._mic = mic_capture
        self._speech_threshold = speech_threshold
        self._hangover_chunks = hangover_chunks
        self._max_utterance_chunks = max_utterance_chunks

        self._lock = threading.RLock()
        self._active = False
        self._next_id = 0
        self._current_id: int | None = None
        self._utterance_chunks = 0
        self._silent_chunks = 0
        self._peak_rms = 0.0
        self._buffered_chunks: list[np.ndarray] = []

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._active

    @property
    def buffered_count(self) -> int:
        with self._lock:
            return len(self._buffered_chunks)

    def start(self, device_id: str | None = None) -> None:
        with self._lock:
            if self._active:
                self.stop()
            self._active = True
            self._current_id = None
            self._utterance_chunks = 0
            self._silent_chunks = 0
            self._peak_rms = 0.0
            self._buffered_chunks.clear()

        self._mic.open(device_id, self.process_audio_chunk)

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._current_id = None
            self._utterance_chunks = 0
            self._silent_chunks = 0
            self._peak_rms = 0.0
            self._buffered_chunks.clear()
        self._mic.close()

    def process_audio_chunk(self, chunk: np.ndarray) -> None:
        """Process a 16 kHz mono float32 chunk and emit placeholder captions."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return

        rms = float(np.sqrt(np.mean(np.square(arr))))
        to_emit: list[tuple[str, int, str]] = []

        with self._lock:
            if not self._active:
                return

            self._buffered_chunks.append(arr)
            if rms >= self._speech_threshold:
                if self._current_id is None:
                    self._next_id += 1
                    self._current_id = self._next_id
                    self._utterance_chunks = 0
                    self._peak_rms = rms
                else:
                    self._peak_rms = max(self._peak_rms, rms)

                self._utterance_chunks += 1
                self._silent_chunks = 0
                uid = self._current_id
                to_emit.append(
                    ("interim", uid, f"Caption {uid} level {rms:.2f} step {self._utterance_chunks}")
                )

                if self._utterance_chunks >= self._max_utterance_chunks:
                    to_emit.append(
                        ("final", uid, f"Caption {uid} peak level {self._peak_rms:.2f}.")
                    )
                    self._current_id = None
                    self._utterance_chunks = 0
                    self._peak_rms = 0.0
                    self._buffered_chunks.clear()
            elif self._current_id is not None:
                self._silent_chunks += 1
                if self._silent_chunks >= self._hangover_chunks:
                    uid = self._current_id
                    to_emit.append(
                        ("final", uid, f"Caption {uid} peak level {self._peak_rms:.2f}.")
                    )
                    self._current_id = None
                    self._utterance_chunks = 0
                    self._silent_chunks = 0
                    self._peak_rms = 0.0
                    self._buffered_chunks.clear()

        for kind, uid, text in to_emit:
            with self._lock:
                if not self._active:
                    return
            if kind == "interim":
                self.interim(uid, text)
            else:
                self.final(uid, text)
