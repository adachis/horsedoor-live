"""Live Whisper speech engine using faster-whisper and Silero VAD."""

from __future__ import annotations

import gc
import logging
import queue
import re
import threading
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from ..constants import TARGET_SAMPLE_RATE
from .assets import SpeechAssetManager, format_speech_ready_status
from .base import FinalCallback, InterimCallback, SpeechEngine
from .capture import MicCapture

logger = logging.getLogger("horsedoor_live.speech.whisper")

SILERO_WINDOW_SAMPLES = 512
SILERO_CONTEXT_SAMPLES = 64

# Decode limits.  Speech runs about 5 tokens a second, so these leave room for fast talkers while
# keeping a looping decode from running to Whisper's 448-token limit, which on a busy GPU once held
# one 1.6-second clip for 34 seconds.
MAX_TOKENS_BASE = 16
MAX_TOKENS_PER_SECOND = 7.0
MAX_TOKENS_CEILING = 220
# Whisper's own test for a decode stuck repeating itself.
LOOP_COMPRESSION_RATIO = 2.4
LOOP_MIN_CHARS = 40

_HALLUCINATION_EXACT: frozenset[str] = frozenset(
    {
        "you",
        "thank you",
        "thanks",
        "thank you for watching",
        "thanks for watching",
        "thank you very much",
        "thanks for listening",
        "bye",
        "bye bye",
        "goodbye",
        "see you next time",
        "see you later",
        "music",
        "silence",
        "applause",
        "laughter",
        "mm",
        "hmm",
        "uh",
        "um",
        "oh",
        "ah",
        "so",
        "the end",
    }
)

_HALLUCINATION_PREFIXES: tuple[str, ...] = (
    "subtitles by",
    "captioned by",
    "transcribed by",
    "translated by",
    "amara.org",
    "www.",
)

_EDGE_PUNCT_RE = re.compile(r"^[\s.,!?;:'\"()\[\]\-…]+|[\s.,!?;:'\"()\[\]\-…]+$")


# A single-beam decode takes well under this long when the GPU has room.  Slower than this means the
# game or the stream needs the GPU, so captions do less until decodes are quick again.
BUSY_GPU_DECODE_S = 0.4
# Rest this many times as long as the last decode took, so live updates use at most a fifth of the GPU.
LIVE_UPDATE_REST_RATIO = 4.0
MAX_LIVE_UPDATE_REST_S = 4.0
# Decodes have a token limit, so even one on a crowded GPU ends well inside this.
LINGERING_WORKER_TIMEOUT_S = 30.0


def max_new_tokens_for(duration_s: float) -> int:
    """Most tokens a clip of this length may decode to."""
    return min(MAX_TOKENS_CEILING, MAX_TOKENS_BASE + int(MAX_TOKENS_PER_SECOND * max(0.0, duration_s)))


def looks_like_decode_loop(text: str) -> bool:
    """True when the text compresses like a decode repeating itself."""
    raw = text.strip().encode("utf-8")
    if len(raw) < LOOP_MIN_CHARS:
        return False
    return len(raw) / len(zlib.compress(raw)) > LOOP_COMPRESSION_RATIO


class VadDetectorProtocol(Protocol):
    """Streaming 512-sample (32 ms at 16 kHz) voice-activity detector interface."""

    def reset(self) -> None: ...
    def speech_probability(self, frame_512: np.ndarray) -> float: ...


class WhisperModelProtocol(Protocol):
    """Minimal Whisper transcription + unload interface for dependency injection."""

    def transcribe_text(
        self,
        audio: np.ndarray,
        *,
        beam_size: int,
        hotwords: str | None,
        max_new_tokens: int,
    ) -> str: ...

    def unload(self) -> None: ...


def normalize_for_hallucination_check(text: str) -> str:
    """Normalize caption text for quiet hallucination matching."""
    collapsed = " ".join(text.strip().lower().split())
    return _EDGE_PUNCT_RE.sub("", collapsed).strip()


def is_quiet_hallucination(
    text: str,
    *,
    peak_rms: float,
    mean_rms: float,
    quiet_rms_threshold: float = 0.02,
) -> bool:
    """Return True if text matches a known Whisper hallucination on quiet audio."""
    if peak_rms >= quiet_rms_threshold and mean_rms >= quiet_rms_threshold * 0.5:
        return False
    normalized = normalize_for_hallucination_check(text)
    if not normalized:
        return True
    if normalized in _HALLUCINATION_EXACT:
        return True
    return any(normalized.startswith(prefix) for prefix in _HALLUCINATION_PREFIXES)


class SileroVadDetector:
    """Streaming frame-by-frame wrapper over faster-whisper's bundled Silero VAD v6 ONNX model."""

    def __init__(self, model_path: Path | None = None) -> None:
        import onnxruntime
        from faster_whisper.utils import get_assets_path

        onnx_path = model_path if model_path is not None else (Path(get_assets_path()) / "silero_vad_v6.onnx")
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4

        self._session = onnxruntime.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)

    def speech_probability(self, frame_512: np.ndarray) -> float:
        frame = np.asarray(frame_512, dtype=np.float32).reshape(1, SILERO_WINDOW_SAMPLES)
        inp = np.concatenate([self._context, frame], axis=1)
        output, self._h, self._c = self._session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        self._context = frame[:, -SILERO_CONTEXT_SAMPLES:].copy()
        return float(np.asarray(output).reshape(-1)[0])


class FasterWhisperAdapter:
    """Wraps faster_whisper.WhisperModel with deterministic decoding and explicit unload."""

    def __init__(self, model_dir: Path | str, *, device: str, compute_type: str) -> None:
        from faster_whisper import WhisperModel

        self._model: Any = WhisperModel(
            str(model_dir),
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )

    def transcribe_text(
        self,
        audio: np.ndarray,
        *,
        beam_size: int,
        hotwords: str | None,
        max_new_tokens: int,
    ) -> str:
        model = self._model
        if model is None:
            return ""
        # One pass at temperature 0: no fallback re-decodes at higher temperatures, which turned a
        # looping clip into six decodes of five candidates each.
        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=beam_size,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            condition_on_previous_text=False,
            hotwords=hotwords,
            vad_filter=False,
            without_timestamps=True,
        )
        parts = [seg.text.strip() for seg in segments if getattr(seg, "text", None)]
        return " ".join(p for p in parts if p).strip()

    def unload(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            inner = getattr(model, "model", None)
            if inner is not None and hasattr(inner, "unload_model"):
                try:
                    inner.unload_model()
                except Exception:
                    pass
            del model
        gc.collect()


def default_model_loader(model_dir: Path | str, device: str, compute_type: str) -> WhisperModelProtocol:
    """Default loader constructing a FasterWhisperAdapter from a local pinned model directory."""
    return FasterWhisperAdapter(model_dir, device=device, compute_type=compute_type)


class WhisperEngine(SpeechEngine):
    """Streaming Whisper speech engine with Silero VAD segmentation and CUDA-to-CPU fallback."""

    def __init__(
        self,
        mic_capture: MicCapture,
        *,
        asset_manager: SpeechAssetManager | None = None,
        captions_mode: str = "large",
        device: str = "auto",
        allow_cpu_small_fallback: bool = True,
        model_loader: Callable[[Path | str, str, str], WhisperModelProtocol] | None = None,
        vad_factory: Callable[[], VadDetectorProtocol] | None = None,
        on_interim: InterimCallback | None = None,
        on_final: FinalCallback | None = None,
        on_status: Callable[[str], None] | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
        vad_threshold: float = 0.5,
        vad_neg_threshold: float = 0.35,
        silence_close_ms: int = 600,
        max_utterance_s: float = 15.0,
        pre_roll_ms: int = 256,
        gpu_interim_interval_s: float = 0.8,
        cpu_interim_interval_s: float = 2.0,
        max_queue_chunks: int = 200,
        backpressure_lag_s: float = 1.5,
        quiet_rms_threshold: float = 0.02,
        hotwords: str = "HorseDoor",
    ) -> None:
        super().__init__(on_interim=on_interim, on_final=on_final)
        self._mic = mic_capture
        self._assets = asset_manager or SpeechAssetManager()
        self._captions_mode = (captions_mode or "large").strip().lower()
        self._requested_device = (device or "auto").strip().lower()
        self._allow_cpu_small_fallback = allow_cpu_small_fallback
        self._model_loader = model_loader or default_model_loader
        self._vad_factory = vad_factory or SileroVadDetector
        self._on_status = on_status

        self._sample_rate = sample_rate
        self._vad_threshold = vad_threshold
        self._vad_neg_threshold = vad_neg_threshold
        self._silence_close_samples = max(SILERO_WINDOW_SAMPLES, int(round(sample_rate * silence_close_ms / 1000.0)))
        self._max_utterance_samples = max(SILERO_WINDOW_SAMPLES, int(round(sample_rate * max_utterance_s)))
        self._pre_roll_frames = max(1, int(round(sample_rate * pre_roll_ms / 1000.0 / SILERO_WINDOW_SAMPLES)))
        self._gpu_interim_interval_s = gpu_interim_interval_s
        self._cpu_interim_interval_s = cpu_interim_interval_s
        self._max_queue_chunks = max(4, max_queue_chunks)
        self._backpressure_lag_s = backpressure_lag_s
        self._quiet_rms_threshold = quiet_rms_threshold
        self._hotwords = hotwords

        self._state_lock = threading.RLock()
        self._model_lock = threading.RLock()
        self._stop_event = threading.Event()
        # Held while the microphone is opened or closed, so a stop() that lands while the
        # model is still loading can never be followed by start() opening the microphone.
        self._mic_lock = threading.RLock()
        self._run_token: object | None = None
        self._worker_thread: threading.Thread | None = None
        # A worker that was still decoding when stop() gave up waiting for it.
        self._lingering_worker: threading.Thread | None = None
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self._max_queue_chunks)

        self._model: WhisperModelProtocol | None = None
        self._vad: VadDetectorProtocol | None = None
        self._active_device: str | None = None
        self._active_model_key: str | None = None

        self._next_id = 0
        self._open_uid: int | None = None
        self._utterance_began_at: float | None = None
        self._quiet_opening = 0.0
        self._utterance_frames: list[np.ndarray] = []
        self._utterance_samples = 0
        self._silent_samples = 0
        self._utterance_peak_rms = 0.0
        self._utterance_sq_sum = 0.0
        self._last_interim_text: str | None = None
        self._utterance_transcribed = False
        self._final_emitted = False

        self._backpressure_warned = False
        self._backpressure_active = False
        self._last_rtf = 0.0
        self._single_beam_s = 0.0
        self._cuda_fallback_logged = False
        self._interims_skipped = 0

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._worker_thread is not None and self._worker_thread.is_alive() and not self._stop_event.is_set()

    @property
    def utterance_age(self) -> float:
        with self._state_lock:
            return 0.0 if self._utterance_began_at is None else max(0.0, time.monotonic() - self._utterance_began_at)

    @property
    def quiet_opening(self) -> float:
        with self._state_lock:
            return self._quiet_opening

    @property
    def is_capturing(self) -> bool:
        return self.is_running and self._mic.is_receiving

    @property
    def active_device(self) -> str | None:
        with self._state_lock:
            return self._active_device

    @property
    def active_model_key(self) -> str | None:
        with self._state_lock:
            return self._active_model_key

    @property
    def model_loaded(self) -> bool:
        with self._model_lock:
            return self._model is not None

    @property
    def queued_chunks(self) -> int:
        return self._audio_queue.qsize()

    @property
    def load_stats(self) -> tuple[float, float]:
        queue = self._audio_queue
        with queue.mutex:
            chunks = list(queue.queue)
        samples = sum(chunk.size for chunk in chunks)
        return samples / self._sample_rate, self._last_rtf

    def set_captions_mode(self, mode: str) -> None:
        with self._state_lock:
            self._captions_mode = (mode or "large").strip().lower()

    def _emit_status(self, text: str) -> None:
        if self._on_status is not None:
            self._on_status(text)

    def _normalize_model_key(self, mode: str) -> str:
        if mode in ("small", "small.en"):
            return "small"
        return "large"

    def _load_model_with_fallback(self) -> tuple[WhisperModelProtocol, str, str]:
        requested_key = self._normalize_model_key(self._captions_mode)
        if self._requested_device == "cpu":
            model_dir = self._assets.ensure_model(requested_key)
            model = self._model_loader(model_dir, "cpu", "int8")
            return model, "cpu", requested_key

        try:
            cuda_dir = self._assets.ensure_cuda_runtime()
            if cuda_dir is None and self._requested_device == "auto":
                raise RuntimeError("No NVIDIA GPU detected")
            model_dir = self._assets.ensure_model(requested_key)
            model = self._model_loader(model_dir, "cuda", "int8_float16")
            return model, "cuda", requested_key
        except Exception as exc:
            if not self._cuda_fallback_logged:
                self._cuda_fallback_logged = True
                logger.warning(
                    "CUDA speech load failed (%s: %s); falling back to CPU small.en",
                    type(exc).__name__,
                    str(exc)[:120],
                )
            if not self._allow_cpu_small_fallback:
                raise
            fallback_dir = self._assets.ensure_model("small")
            model = self._model_loader(fallback_dir, "cpu", "int8")
            return model, "cpu", "small"

    def _unload_model(self) -> None:
        with self._model_lock:
            model = self._model
            self._model = None
        if model is not None:
            try:
                model.unload()
            except Exception as exc:
                logger.warning("Failed to unload speech model (%s)", type(exc).__name__)
            logger.info("Speech model unloaded")

    def _drain_queue(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _clear_utterance_buffers(self) -> None:
        with self._state_lock:
            self._open_uid = None
            self._utterance_frames.clear()
            self._utterance_samples = 0
            self._silent_samples = 0
            self._utterance_peak_rms = 0.0
            self._utterance_sq_sum = 0.0
            self._last_interim_text = None
            self._utterance_transcribed = False
            self._final_emitted = False

    def start(self, device_id: str | None = None) -> None:
        """Load the Whisper model, open the microphone, and start the worker thread."""
        self.stop()
        with self._state_lock:
            if self._captions_mode == "off":
                logger.info("Captions set to Off; microphone remains closed")
                return
            run_token = object()
            self._run_token = run_token
            lingering = self._lingering_worker

        if lingering is not None and lingering is not threading.current_thread():
            # Clearing the stop event now would bring the old worker back to life beside the new one.
            lingering.join(timeout=LINGERING_WORKER_TIMEOUT_S)

        with self._state_lock:
            if self._run_token is not run_token:
                logger.info("Stream ended before captions restarted; microphone left closed")
                return
            self._lingering_worker = None
            self._stop_event.clear()
            self._backpressure_warned = False
            self._backpressure_active = False
            self._last_rtf = 0.0
            self._single_beam_s = 0.0
            self._cuda_fallback_logged = False
            self._interims_skipped = 0
            self._clear_utterance_buffers()
            self._drain_queue()
            self._audio_queue = queue.Queue(maxsize=self._max_queue_chunks)

        model, active_device, active_key = self._load_model_with_fallback()
        vad = self._vad_factory()
        vad.reset()

        self._mic_lock.acquire()
        try:
            with self._state_lock:
                still_live = self._run_token is run_token and not self._stop_event.is_set()
            if not still_live:
                # The stream ended while the model loaded.  Drop it and leave the mic closed.
                del model
                gc.collect()
                logger.info("Stream ended while the speech model loaded; microphone left closed")
                return
            self._start_loaded(model, vad, active_device, active_key, device_id)
        finally:
            self._mic_lock.release()

    def _start_loaded(self, model, vad, active_device: str, active_key: str, device_id: str | None) -> None:
        with self._model_lock:
            self._model = model
        with self._state_lock:
            self._vad = vad
            self._active_device = active_device
            self._active_model_key = active_key

        self._emit_status(format_speech_ready_status(active_device, active_key))
        logger.info("Loaded Whisper model (%s, device=%s)", active_key, active_device)

        worker = threading.Thread(target=self._worker_loop, name="horsedoor-whisper", daemon=True)
        with self._state_lock:
            self._worker_thread = worker
        worker.start()

        try:
            self._mic.open(device_id, self._enqueue_chunk)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        """Close the mic, drop buffered audio, emit final only if already transcribed, and unload."""
        with self._mic_lock:
            with self._state_lock:
                self._run_token = None
            self._stop_event.set()
            self._mic.close()
        self._drain_queue()

        with self._state_lock:
            worker = self._worker_thread

        if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
            worker.join(timeout=1.5)

        final_to_emit: tuple[int, str] | None = None
        with self._state_lock:
            if (
                self._open_uid is not None
                and self._utterance_transcribed
                and self._last_interim_text
                and not self._final_emitted
            ):
                mean_rms = float(np.sqrt(self._utterance_sq_sum / max(1, self._utterance_samples)))
                if not is_quiet_hallucination(
                    self._last_interim_text,
                    peak_rms=self._utterance_peak_rms,
                    mean_rms=mean_rms,
                    quiet_rms_threshold=self._quiet_rms_threshold,
                ):
                    final_to_emit = (self._open_uid, self._last_interim_text)
                self._final_emitted = True
            self._clear_utterance_buffers()
            self._worker_thread = None
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                self._lingering_worker = worker
            self._active_device = None
            self._active_model_key = None

        if final_to_emit is not None:
            self.final(final_to_emit[0], final_to_emit[1])

        # A worker that is still decoding holds the model and unloads it when it exits.
        if not any(w is not None and w.is_alive() for w in (worker, self._lingering_worker)):
            self._unload_model()

    def _enqueue_chunk(self, chunk: np.ndarray) -> None:
        if self._stop_event.is_set():
            return
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        try:
            self._audio_queue.put_nowait(arr)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(arr)
            except queue.Full:
                pass
            self._note_backpressure("audio queue full")

    def _note_backpressure(self, reason: str) -> None:
        self._backpressure_active = True
        if not self._backpressure_warned:
            self._backpressure_warned = True
            logger.warning("Speech transcription falling behind real time (%s); skipping interims", reason)

    def _transcribe_locked(self, audio: np.ndarray, *, beam_size: int) -> tuple[str, float, float]:
        if self._stop_event.is_set():
            return "", 0.0, 0.0
        duration_s = max(0.05, float(audio.size) / float(self._sample_rate))
        t0 = time.monotonic()
        with self._model_lock:
            model = self._model
            if model is None or self._stop_event.is_set():
                return "", 0.0, 0.0
            text = model.transcribe_text(
                audio,
                beam_size=beam_size,
                hotwords=self._hotwords,
                max_new_tokens=max_new_tokens_for(duration_s),
            )
        elapsed = time.monotonic() - t0
        rtf = elapsed / duration_s
        self._last_rtf = rtf
        if beam_size == 1:
            self._single_beam_s = elapsed
        text = text.strip()
        if looks_like_decode_loop(text):
            logger.info("Dropped a repeating decode (dur=%.2fs, elapsed=%.3fs)", duration_s, elapsed)
            text = ""
        return text, elapsed, rtf

    def _final_beam_size(self) -> int:
        """Five beams normally; one while the GPU is busy or transcription is falling behind."""
        queued_s = self._audio_queue.qsize() * 0.1
        if self._last_rtf > 1.0 or queued_s > self._backpressure_lag_s:
            return 1
        if self._active_device == "cuda" and self._single_beam_s > BUSY_GPU_DECODE_S:
            return 1
        return 5

    def _live_update_interval(self, active_device: str | None) -> float:
        """How long to wait after one live update before the next, longer while the GPU is busy."""
        if active_device != "cuda":
            return self._cpu_interim_interval_s
        rest = min(LIVE_UPDATE_REST_RATIO * self._single_beam_s, MAX_LIVE_UPDATE_REST_S)
        return max(self._gpu_interim_interval_s, rest)

    def _emit_closed_utterance(self) -> None:
        with self._state_lock:
            if self._stop_event.is_set() or self._open_uid is None or not self._utterance_frames:
                self._clear_utterance_buffers()
                return
            uid = self._open_uid
            audio = np.concatenate(self._utterance_frames)
            peak_rms = self._utterance_peak_rms
            mean_rms = float(np.sqrt(self._utterance_sq_sum / max(1, self._utterance_samples)))

        text, elapsed, rtf = self._transcribe_locked(audio, beam_size=self._final_beam_size())
        if self._stop_event.is_set():
            self._clear_utterance_buffers()
            return

        if rtf > 1.0:
            self._note_backpressure(f"final rtf={rtf:.2f}")

        if text and is_quiet_hallucination(
            text,
            peak_rms=peak_rms,
            mean_rms=mean_rms,
            quiet_rms_threshold=self._quiet_rms_threshold,
        ):
            logger.info("Dropped quiet hallucinated final (uid=%d, dur=%.2fs)", uid, audio.size / self._sample_rate)
            text = ""

        with self._state_lock:
            self._final_emitted = True
            self._clear_utterance_buffers()

        if text and not self._stop_event.is_set():
            logger.info(
                "Final caption emitted (uid=%d, dur=%.2fs, elapsed=%.3fs, rtf=%.2f)",
                uid,
                audio.size / self._sample_rate,
                elapsed,
                rtf,
            )
            self.final(uid, text)

    def _maybe_emit_interim(self, last_interim_at: float) -> float:
        with self._state_lock:
            if self._stop_event.is_set() or self._open_uid is None or not self._utterance_frames:
                return last_interim_at
            uid = self._open_uid
            active_device = self._active_device

        now = time.monotonic()
        if now - last_interim_at < self._live_update_interval(active_device):
            return last_interim_at

        queued_s = self._audio_queue.qsize() * 0.1
        # GPU updates already rest after a slow decode, and only another decode can show the GPU is free.
        too_slow = active_device != "cuda" and self._last_rtf > 1.0
        if queued_s > self._backpressure_lag_s or too_slow:
            self._note_backpressure(f"lag={queued_s:.2f}s rtf={self._last_rtf:.2f}")
            self._interims_skipped += 1
            return last_interim_at

        with self._state_lock:
            if self._stop_event.is_set() or self._open_uid != uid or not self._utterance_frames:
                return last_interim_at
            audio = np.concatenate(self._utterance_frames)

        text, _elapsed, rtf = self._transcribe_locked(audio, beam_size=1)
        finished_at = time.monotonic()
        if rtf > 1.0:
            self._note_backpressure(f"interim rtf={rtf:.2f}")

        if self._stop_event.is_set():
            return finished_at

        if text:
            with self._state_lock:
                if self._open_uid == uid and not self._final_emitted:
                    self._utterance_transcribed = True
                    self._last_interim_text = text
            self.interim(uid, text)
        return finished_at

    def _worker_loop(self) -> None:
        vad = self._vad
        if vad is None:
            return
        pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        maybe_speech: deque[bool] = deque(maxlen=self._pre_roll_frames)
        remainder = np.zeros(0, dtype=np.float32)
        last_interim_at = time.monotonic()

        try:
            while not self._stop_event.is_set():
                try:
                    chunk = self._audio_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                if self._stop_event.is_set():
                    break

                if remainder.size > 0:
                    data = np.concatenate([remainder, chunk])
                else:
                    data = chunk

                offset = 0
                total = data.size
                while offset + SILERO_WINDOW_SAMPLES <= total and not self._stop_event.is_set():
                    frame = data[offset : offset + SILERO_WINDOW_SAMPLES]
                    offset += SILERO_WINDOW_SAMPLES

                    prob = vad.speech_probability(frame)
                    frame_sq = float(np.sum(np.square(frame, dtype=np.float64)))
                    frame_rms = float(np.sqrt(frame_sq / frame.size))

                    with self._state_lock:
                        in_utterance = self._open_uid is not None

                    if not in_utterance:
                        if prob >= self._vad_threshold:
                            with self._state_lock:
                                self._next_id += 1
                                self._open_uid = self._next_id
                                self._utterance_frames = list(pre_roll) + [frame]
                                self._utterance_samples = sum(f.size for f in self._utterance_frames)
                                self._utterance_began_at = (
                                    time.monotonic()
                                    # From this frame, not the quiet kept from before it.
                                    - (frame.size + total - offset) / self._sample_rate
                                    - self._audio_queue.qsize() * 0.1
                                )
                                self._quiet_opening = (
                                    (len(maybe_speech) - maybe_speech.index(True)) * frame.size / self._sample_rate
                                    if any(maybe_speech) else 0.0
                                )
                                self._silent_samples = 0
                                self._utterance_peak_rms = max(
                                    [frame_rms]
                                    + [float(np.sqrt(np.mean(np.square(f)))) for f in pre_roll]
                                )
                                self._utterance_sq_sum = frame_sq + sum(
                                    float(np.sum(np.square(f, dtype=np.float64))) for f in pre_roll
                                )
                                self._last_interim_text = None
                                self._utterance_transcribed = False
                                self._final_emitted = False
                            pre_roll.clear()
                            maybe_speech.clear()
                            last_interim_at = time.monotonic()
                        else:
                            pre_roll.append(frame)
                            maybe_speech.append(prob >= self._vad_neg_threshold)
                    else:
                        with self._state_lock:
                            self._utterance_frames.append(frame)
                            self._utterance_samples += frame.size
                            self._utterance_peak_rms = max(self._utterance_peak_rms, frame_rms)
                            self._utterance_sq_sum += frame_sq
                            if prob >= self._vad_threshold:
                                self._silent_samples = 0
                            elif prob < self._vad_neg_threshold:
                                self._silent_samples += frame.size

                            should_close = (
                                self._silent_samples >= self._silence_close_samples
                                or self._utterance_samples >= self._max_utterance_samples
                            )

                        if should_close:
                            self._emit_closed_utterance()
                            last_interim_at = time.monotonic()

                remainder = data[offset:].copy() if offset < total else np.zeros(0, dtype=np.float32)
                if not self._stop_event.is_set():
                    last_interim_at = self._maybe_emit_interim(last_interim_at)
        except Exception as exc:
            logger.warning("Speech worker error (%s: %s); keeping app running", type(exc).__name__, str(exc)[:400], exc_info=True)
        finally:
            if self._stop_event.is_set():
                self._unload_model()
