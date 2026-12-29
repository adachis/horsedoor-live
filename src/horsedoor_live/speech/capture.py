"""WASAPI microphone capture and 16 kHz mono resampling."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np
import sounddevice as sd

from ..constants import MIC_STALL_SECONDS, TARGET_SAMPLE_RATE

logger = logging.getLogger("horsedoor_live.mic")


class AudioStreamProtocol(Protocol):
    """Minimal audio stream interface satisfied by sounddevice.InputStream and test fakes."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata for a selectable microphone device."""

    name: str
    index: int
    sample_rate: int
    channels: int
    is_default: bool


def _find_wasapi_hostapi_index() -> int | None:
    try:
        hostapis = sd.query_hostapis()
    except Exception:
        return None
    for idx, api in enumerate(hostapis):
        name = str(api.get("name", ""))
        if "WASAPI" in name.upper():
            return idx
    return None


def _refresh_portaudio() -> None:
    """Re-read Windows' audio devices.

    PortAudio caches the device list when it starts.  If a device is
    re-registered later (Elgato's audio service does this), the cached entry
    goes stale and starting a stream fails with "element not found".
    """
    try:
        sd._terminate()
        sd._initialize()
    except Exception as exc:
        logger.warning("Could not refresh audio devices (%s)", exc)


_HOSTAPI_PREFERENCE = ("WASAPI", "MME", "DIRECTSOUND")


def _hostapi_rank(name: str) -> int | None:
    """Lower is better; None means never use (WDM-KS and anything unknown)."""
    upper = name.upper()
    for rank, key in enumerate(_HOSTAPI_PREFERENCE):
        if key in upper:
            return rank
    return None


def list_wasapi_input_devices() -> list[AudioDeviceInfo]:
    """Return input devices from the best Windows audio API, one entry per name.

    WASAPI is preferred, then MME, then DirectSound.  WDM-KS is never used:
    it talks to the driver directly and refuses devices another app holds.
    """
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception as exc:
        logger.warning("Failed to query audio devices (%s)", type(exc).__name__)
        return []

    ranks = {idx: _hostapi_rank(str(api.get("name", ""))) for idx, api in enumerate(hostapis)}
    usable = [r for r in ranks.values() if r is not None]
    if not usable:
        return []
    best_rank = min(usable)
    best_api = next(idx for idx, r in ranks.items() if r == best_rank)
    default_input_idx = hostapis[best_api].get("default_input_device")
    logger.info("Using %s for microphones", hostapis[best_api].get("name"))

    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0) or 0)
        if max_in <= 0 or dev.get("hostapi") != best_api:
            continue
        results.append(
            AudioDeviceInfo(
                name=str(dev.get("name", f"Device {idx}")),
                index=idx,
                sample_rate=int(round(float(dev.get("default_samplerate", TARGET_SAMPLE_RATE) or TARGET_SAMPLE_RATE))),
                channels=min(max_in, 2),
                is_default=(idx == default_input_idx),
            )
        )
    return results


def list_same_name_inputs(name: str) -> list[AudioDeviceInfo]:
    """Every usable copy of a named input across WASAPI, DirectSound, and MME, best first.

    MME truncates names to 31 characters, so a prefix match counts.
    """
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception:
        return []
    found: list[tuple[int, AudioDeviceInfo]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0) or 0) <= 0:
            continue
        api = hostapis[dev.get("hostapi", 0)] if 0 <= dev.get("hostapi", -1) < len(hostapis) else {}
        rank = _hostapi_rank(str(api.get("name", "")))
        dev_name = str(dev.get("name", ""))
        if rank is None or not (dev_name == name or (len(dev_name) >= 20 and name.startswith(dev_name))):
            continue
        found.append(
            (
                rank,
                AudioDeviceInfo(
                    name=f"{dev_name} [{api.get('name', '?')}]",
                    index=idx,
                    sample_rate=int(round(float(dev.get("default_samplerate", TARGET_SAMPLE_RATE) or TARGET_SAMPLE_RATE))),
                    channels=min(int(dev.get("max_input_channels", 1)), 2),
                    is_default=False,
                ),
            )
        )
    return [d for _r, d in sorted(found, key=lambda t: t[0])]


def resample_to_16k_mono(samples: np.ndarray, source_rate: int) -> np.ndarray:
    """Convert raw PCM frames to 16 kHz mono float32 in [-1.0, 1.0]."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim == 2:
        mono = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr, axis=1, dtype=np.float32)
    else:
        mono = arr.reshape(-1)

    if source_rate <= 0 or source_rate == TARGET_SAMPLE_RATE or mono.size < 2:
        return np.ascontiguousarray(mono, dtype=np.float32)

    target_len = max(1, int(round(mono.size * TARGET_SAMPLE_RATE / float(source_rate))))
    src_positions = np.linspace(0.0, float(mono.size - 1), num=mono.size, dtype=np.float64)
    dst_positions = np.linspace(0.0, float(mono.size - 1), num=target_len, dtype=np.float64)
    resampled = np.interp(dst_positions, src_positions, mono.astype(np.float64))
    return np.ascontiguousarray(resampled, dtype=np.float32)


class MicCapture:
    """Controls the physical microphone stream and feeds 16 kHz mono chunks."""

    def __init__(
        self,
        target_sample_rate: int = TARGET_SAMPLE_RATE,
        block_duration_ms: int = 100,
        stream_factory: Callable[..., AudioStreamProtocol] | None = None,
        device_lister: Callable[[], list[AudioDeviceInfo]] | None = None,
    ) -> None:
        self._target_sample_rate = target_sample_rate
        self._block_duration_ms = block_duration_ms
        self._stream_factory = stream_factory
        self._device_lister = device_lister or list_wasapi_input_devices

        self._lock = threading.RLock()
        self._stream: AudioStreamProtocol | None = None
        self._is_open = False
        self._source_rate = target_sample_rate
        self._buffer: deque[np.ndarray] = deque(maxlen=64)
        self._on_chunk: Callable[[np.ndarray], None] | None = None
        self._device_index: int | None = None
        self._last_block_at = 0.0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open and self._stream is not None

    @property
    def is_receiving(self) -> bool:
        """True while Windows keeps delivering sound.  A silent room still counts; an unplugged mic doesn't."""
        with self._lock:
            return self.is_open and time.monotonic() - self._last_block_at < MIC_STALL_SECONDS

    @property
    def buffered_chunks(self) -> int:
        with self._lock:
            return len(self._buffer)

    def _resolve_device(self, device_id: str | None) -> AudioDeviceInfo | None:
        devices = self._device_lister()
        if not devices:
            return None
        if device_id:
            for dev in devices:
                if dev.name == device_id or str(dev.index) == str(device_id):
                    return dev
        for dev in devices:
            if dev.is_default:
                return dev
        return devices[0]

    @staticmethod
    def _open_attempts(device_channels: int) -> list[tuple[int, dict[str, Any]]]:
        """Stream formats to try, most compatible first.

        Windows shared-mode capture refuses a channel count the device does not
        use natively (a stereo mic asked for mono), so try the device's own
        count first, with WASAPI auto-conversion when available.
        """
        wasapi: dict[str, Any] = {}
        try:
            wasapi = {"extra_settings": sd.WasapiSettings(auto_convert=True)}
        except Exception:
            wasapi = {}
        attempts: list[tuple[int, dict[str, Any]]] = []
        for ch in dict.fromkeys([device_channels, 1, 2]):
            if wasapi:
                attempts.append((ch, wasapi))
            attempts.append((ch, {}))
        return attempts

    def open(self, device_id: str | None, on_chunk: Callable[[np.ndarray], None]) -> None:
        """Open the WASAPI capture stream and begin forwarding 16 kHz mono chunks."""
        self.close()
        if self._stream_factory is None:
            _refresh_portaudio()
        with self._lock:
            resolved = self._resolve_device(device_id)
            source_rate = resolved.sample_rate if resolved is not None else self._target_sample_rate
            channels = 1
            device_index = resolved.index if resolved is not None else None
            blocksize = max(160, int(round(source_rate * self._block_duration_ms / 1000.0)))

            self._source_rate = source_rate
            self._device_index = device_index
            self._on_chunk = on_chunk
            self._buffer.clear()

            def _audio_callback(indata: np.ndarray, _frames: int, _time_info: Any, status: Any) -> None:
                if status:
                    logger.debug("Audio input status flags raised")
                with self._lock:
                    if not self._is_open:
                        return
                    self._last_block_at = time.monotonic()
                    chunk = resample_to_16k_mono(indata, self._source_rate)
                    if chunk.size == 0:
                        return
                    self._buffer.append(chunk)
                    cb = self._on_chunk
                if cb is not None:
                    # Pop immediately while still open so normal processing drains the buffer.
                    with self._lock:
                        if not self._is_open:
                            self._buffer.clear()
                            return
                        drained = self._buffer.popleft() if self._buffer else None
                    if drained is not None:
                        cb(drained)

            factory = self._stream_factory if self._stream_factory is not None else sd.InputStream
            candidates: list[AudioDeviceInfo | None] = [resolved]
            if resolved is not None and self._stream_factory is None:
                candidates += [d for d in list_same_name_inputs(resolved.name) if d.index != resolved.index]
            attempts = [
                (cand, ch, extra)
                for cand in candidates
                for ch, extra in self._open_attempts(max(1, cand.channels if cand is not None else 1))
            ]
            last_exc: Exception | None = None
            stream = None
            for cand, attempt_channels, extra in attempts:
                if cand is not None:
                    device_index = cand.index
                    source_rate = cand.sample_rate
                    blocksize = max(160, int(round(source_rate * self._block_duration_ms / 1000.0)))
                    self._source_rate = source_rate
                    self._device_index = device_index
                try:
                    stream = factory(
                        samplerate=source_rate,
                        blocksize=blocksize,
                        device=device_index,
                        channels=attempt_channels,
                        dtype="float32",
                        callback=_audio_callback,
                        **extra,
                    )
                    self._stream = stream
                    self._is_open = True
                    self._last_block_at = time.monotonic()
                    stream.start()
                    channels = attempt_channels
                    break
                except Exception as exc:
                    last_exc = exc
                    self._is_open = False
                    self._stream = None
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    stream = None
                    logger.info(
                        "Microphone open attempt failed (%s, channels=%d, auto_convert=%s): %s",
                        cand.name if cand is not None else "default",
                        attempt_channels,
                        "extra_settings" in extra,
                        str(exc)[:200],
                    )
            if stream is None:
                assert last_exc is not None
                raise last_exc
            logger.info("Microphone stream opened (rate=%d, channels=%d, device=%s)", source_rate, channels, device_index)

    def close(self) -> None:
        """Immediately stop and close the microphone stream and drop any buffered audio."""
        with self._lock:
            was_open = self._is_open or self._stream is not None
            self._is_open = False
            self._on_chunk = None
            self._buffer.clear()
            stream = self._stream
            self._stream = None

        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
            if was_open:
                logger.info("Microphone stream closed and buffered audio dropped")


def run_mic_probe(seconds: float = 1.5) -> int:
    """Print every input device and whether it can capture audio (no audio is kept)."""
    import time as _time

    hostapis = sd.query_hostapis()
    print("Default input:", sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device)
    for idx, dev in enumerate(sd.query_devices()):
        max_in = int(dev.get("max_input_channels", 0) or 0)
        if max_in <= 0:
            continue
        api = str(hostapis[dev["hostapi"]]["name"])
        rate = int(dev.get("default_samplerate", 48000))
        for ch in dict.fromkeys([max_in, 1, 2]):
            peaks: list[float] = []

            def cb(indata, _f, _t, _s, peaks=peaks):
                peaks.append(float(np.sqrt(np.mean(np.square(indata)))))

            try:
                with sd.InputStream(device=idx, channels=ch, samplerate=rate, dtype="float32", callback=cb):
                    _time.sleep(seconds)
                result = f"OK blocks={len(peaks)} rms={max(peaks) if peaks else 0:.4f}"
            except Exception as exc:
                result = f"FAIL {str(exc)[:120]}"
            print(f"[{idx}] {api} | {dev['name']} | max_in={max_in} rate={rate} ch={ch} -> {result}", flush=True)
    print("--- variants on the default and named devices ---", flush=True)
    named = [i for i, d in enumerate(sd.query_devices()) if "Wave:3" in str(d.get("name", "")) and "WASAPI" in str(hostapis[d["hostapi"]]["name"])]
    for idx in named:
        rate = int(sd.query_devices(idx).get("default_samplerate", 48000))
        variants = [
            ("plain", {}),
            ("blocksize", {"blocksize": int(rate * 0.03)}),
            ("auto_convert", {"extra_settings": sd.WasapiSettings(auto_convert=True)}),
            ("plain-after-auto", {}),
        ]
        for label, extra in variants:
            try:
                with sd.InputStream(device=idx, channels=1, samplerate=rate, dtype="float32", callback=lambda *a: None, **extra):
                    _time.sleep(0.5)
                res = "OK"
            except Exception as exc:
                res = f"FAIL {str(exc)[:100]}"
            print(f"[{idx}] {label} -> {res}", flush=True)
    return 0
