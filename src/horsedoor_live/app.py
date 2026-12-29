"""Main application wiring and self-test runner."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import time
import wave
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import __version__
from .constants import (
    BACKOFF_MAX_SECONDS,
    MIC_RETRY_MAX_SECONDS,
    MIC_RETRY_MIN_SECONDS,
    PRISM_CHECK_SECONDS,
    SETTINGS_BACKUP_INITIAL_DELAY_SECONDS,
    SETTINGS_BACKUP_INTERVAL_SECONDS,
    UPDATE_CHECK_INTERVAL_SECONDS,
    get_app_data_dir,
    get_app_versions_dir,
    get_launcher_path,
    get_logs_dir,
    get_settings_path,
)
from .logging_setup import configure_logging
from .obs_client import ObsClient
from .overload import ObsLoadStats, OverloadMonitor
from .priority import lower_gpu_priority, raise_to_normal_priority
from .privacy_gate import LiveGate
from .relay_client import RelayClient
from .screenshot_worker import ScreenshotWorker
from .settings import SecretStore, Settings, load_settings, needs_first_run_setup, save_settings
from .settings_backup import SettingsBackupManager
from .shortcuts import sync_startup_shortcut
from .speech.assets import SpeechAssetManager, format_speech_ready_status
from .speech.base import SpeechEngine
from .speech.capture import MicCapture, resample_to_16k_mono
from .speech.fake_engine import FakeSpeechEngine
from .speech.filter import CaptionPipeline
from .speech.none_engine import NoSpeechEngine
from .speech.whisper_engine import WhisperEngine
from .streaming_app import PrismWatcher
from .ui.backups_window import open_backups_window
from .ui.settings_window import open_settings_window
from .ui.tray import TrayController
from .launcher import AFTER_PID_ARG, spawn_detached
from .updater import Updater, install_self_from_bundle

logger = logging.getLogger("horsedoor_live.app")
LOAD_OBS_TIMEOUT_SECONDS = 2.0


def _is_windows() -> bool:
    return os.name == "nt"


class _SelfTestStream:
    """In-memory audio stream used by --self-test."""

    def __init__(self, *, callback, **_kwargs) -> None:
        self._callback = callback
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        self.closed = True

    def push(self, samples: np.ndarray) -> None:
        self._callback(samples, len(samples), None, None)


def run_self_test() -> int:
    """Headless self-test: check imports and run FakeSpeechEngine through CaptionPipeline."""
    import ctranslate2  # noqa: F401
    import faster_whisper  # noqa: F401
    import keyring  # noqa: F401
    import onnxruntime  # noqa: F401
    import PIL.Image  # noqa: F401
    import pystray  # noqa: F401
    import simpleobsws  # noqa: F401
    import sounddevice  # noqa: F401
    import tkinter  # noqa: F401
    import tokenizers  # noqa: F401
    import websockets  # noqa: F401

    emitted: list[tuple[str, int, str]] = []
    streams: list[_SelfTestStream] = []

    def _stream_factory(**kwargs):
        stream = _SelfTestStream(**kwargs)
        streams.append(stream)
        return stream

    gate = LiveGate()
    mic = MicCapture(stream_factory=_stream_factory, device_lister=lambda: [])
    pipeline = CaptionPipeline(
        gate=gate,
        emit_interim=lambda uid, txt: emitted.append(("interim", uid, txt)),
        emit_final=lambda uid, txt: emitted.append(("final", uid, txt)),
    )
    engine = FakeSpeechEngine(
        mic_capture=mic,
        on_interim=pipeline.handle_interim,
        on_final=pipeline.handle_final,
        hangover_chunks=2,
    )

    gate.set_callbacks(
        on_enter_live=lambda: engine.start(None),
        on_exit_live=engine.stop,
    )

    # Not live -> mic must stay closed.
    gate.update_obs(connected=True, streaming=True)
    if mic.is_open:
        return 2

    # Both true -> mic opens and processes audio through pipeline.
    gate.update_relay(connected=True, twitch_live=True)
    if not mic.is_open or not streams:
        return 3

    tone = np.full(1600, 0.25, dtype=np.float32)
    silence = np.zeros(1600, dtype=np.float32)
    streams[0].push(tone)
    streams[0].push(tone)
    streams[0].push(silence)
    streams[0].push(silence)

    if not any(kind == "interim" for kind, _, _ in emitted):
        return 4
    if not any(kind == "final" for kind, _, _ in emitted):
        return 5

    # Verify punctuation & loop filters drop bad finals.
    if pipeline.handle_final(99, "... !!!"):
        return 6
    if pipeline.handle_final(100, "please subscribe now please subscribe now please subscribe now"):
        return 7

    # Leaving live closes mic immediately.
    gate.update_relay(connected=True, twitch_live=False)
    if mic.is_open:
        return 8

    return 0


def read_wav_as_16k_mono(wav_path: Path) -> tuple[np.ndarray, float]:
    """Read a PCM WAV file and convert it to 16 kHz mono float32."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        data = data.reshape(-1, channels)

    audio_16k = resample_to_16k_mono(data, framerate)
    duration_s = float(audio_16k.size) / 16000.0
    return audio_16k, duration_s


def run_speech_self_test(
    wav_path: Path,
    *,
    base_dir: Path | None = None,
    model_override: str | None = None,
    device: str = "auto",
    allow_cpu_small_fallback: bool = True,
) -> int:
    """Load the configured Whisper model, transcribe a WAV via a fake mic, and print finals."""
    if not wav_path.is_file():
        print(f"Speech self-test WAV not found: {wav_path}", file=sys.stderr)
        return 2

    configure_logging(logs_dir=get_logs_dir(base_dir), enable_file=False)
    settings = load_settings(get_settings_path(base_dir))
    mode = model_override or settings.captions_mode
    if mode == "off":
        mode = "large"

    assets = SpeechAssetManager(
        base_dir=base_dir,
        on_status=lambda msg: print(f"[status] {msg}", flush=True),
    )
    if device == "cpu" and mode in ("large", "large-v3-turbo"):
        assets.ensure_model("large")
    else:
        assets.prepare_for_captions(mode)

    audio_16k, duration_s = read_wav_as_16k_mono(wav_path)
    if audio_16k.size == 0:
        print("Speech self-test WAV has no audio samples", file=sys.stderr)
        return 3

    streams: list[_SelfTestStream] = []

    def _stream_factory(**kwargs):
        stream = _SelfTestStream(**kwargs)
        streams.append(stream)
        return stream

    mic = MicCapture(stream_factory=_stream_factory, device_lister=lambda: [])
    interims: list[tuple[int, str]] = []
    finals: list[tuple[int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode=mode,
        device=device,
        allow_cpu_small_fallback=allow_cpu_small_fallback,
        on_interim=lambda uid, txt: interims.append((uid, txt)),
        on_final=lambda uid, txt: finals.append((uid, txt)),
    )

    t0 = time.monotonic()
    engine.start(None)
    if not mic.is_open or not streams:
        engine.stop()
        print("Fake mic failed to open during speech self-test", file=sys.stderr)
        return 4

    chunk_size = 1600  # 100 ms at 16 kHz
    for idx in range(0, audio_16k.size, chunk_size):
        streams[0].push(audio_16k[idx : idx + chunk_size])
        time.sleep(0.01)

    # Push 1.0 s of trailing silence so Silero VAD closes the final utterance.
    silence = np.zeros(chunk_size, dtype=np.float32)
    for _ in range(10):
        streams[0].push(silence)
        time.sleep(0.01)

    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if engine.queued_chunks == 0 and not engine._utterance_frames:
            break
        time.sleep(0.05)

    # Allow any in-flight final emission to finish before stopping.
    time.sleep(0.1)
    engine.stop()
    elapsed_s = time.monotonic() - t0
    rtf = elapsed_s / max(0.05, duration_s)

    print(
        f"Speech self-test complete: mode={mode} duration={duration_s:.2f}s "
        f"elapsed={elapsed_s:.2f}s rtf={rtf:.3f} finals={len(finals)} interims={len(interims)}"
    )
    for uid, txt in finals:
        print(f"FINAL [{uid}]: {txt}")
    return 0


class HorseDoorApp:
    """Coordinates background networking, privacy gate, speech engine, updater, and tray UI."""

    def __init__(
        self,
        *,
        base_dir: Path | None = None,
        secrets: SecretStore | None = None,
        speech_engine_factory: Callable[[MicCapture], SpeechEngine] | None = None,
        asset_manager: SpeechAssetManager | None = None,
        backup_manager: SettingsBackupManager | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._settings_path = (get_app_data_dir(base_dir) / "settings.json")
        self._logs_dir = get_logs_dir(base_dir)
        configure_logging(logs_dir=self._logs_dir)

        self._settings: Settings = load_settings(self._settings_path)
        self._secrets: SecretStore = secrets if secrets is not None else SecretStore()
        self._settings_lock = threading.Lock()
        self._speech_engine_factory = speech_engine_factory

        self._speech_status_lock = threading.Lock()
        self._speech_status_listeners: list[Callable[[str], None]] = []
        self._speech_status = "Speech off" if self._settings.captions_mode == "off" else "Speech initializing"

        self._assets = asset_manager if asset_manager is not None else SpeechAssetManager(
            base_dir=self._base_dir,
            on_status=self._on_speech_status,
        )
        if asset_manager is not None:
            self._assets.set_status_callback(self._on_speech_status)

        self._gate = LiveGate()
        self._mic = MicCapture()
        self._engine: SpeechEngine = (
            speech_engine_factory(self._mic)
            if speech_engine_factory is not None
            else self._build_speech_engine(self._settings.captions_mode)
        )

        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_thread: threading.Thread | None = None
        self._stop_requested = threading.Event()
        self._speech_wakeup: asyncio.Event | None = None
        self._pending_live_start = False
        self._prism_open = False
        self._prism_watcher = PrismWatcher(self._on_prism_change)
        self._follow_lock = threading.Lock()
        self._mic_retry_at = 0.0
        self._mic_retry_delay = MIC_RETRY_MIN_SECONDS
        self._backups_window_lock = threading.Lock()
        self._backups_window_open = False
        self._backup_manager = (
            backup_manager
            if backup_manager is not None
            else SettingsBackupManager(
                base_dir=self._base_dir,
                stop_event=self._stop_requested,
            )
        )

        self._relay = RelayClient(
            gate=self._gate,
            get_url=self._get_relay_url,
            get_token=self._secrets.get_relay_token,
            app_version=__version__,
            can_caption=self._can_caption,
        )
        self._obs = ObsClient(
            gate=self._gate,
            get_url=self._get_obs_url,
            get_password=self._secrets.get_obs_password,
        )
        self._overload = OverloadMonitor(
            self._logs_dir / "load",
            get_obs=self._get_load_obs,
            get_captions=lambda: self._engine.load_stats,
        )
        self._screenshots = ScreenshotWorker(
            gate=self._gate,
            capture_jpeg=self._obs.capture_program_jpeg,
            send_frame=self._relay.send_frame,
            send_not_live=self._relay.send_not_live_error,
        )
        self._pipeline = CaptionPipeline(
            gate=self._gate,
            emit_interim=self._emit_interim,
            emit_final=self._emit_final,
        )
        self._engine.set_callbacks(self._pipeline.handle_interim, self._pipeline.handle_final)

        self._tray = TrayController(
            on_open_settings=self.open_settings,
            on_check_updates=self.trigger_update_check,
            on_quit=self.shutdown,
            on_toggle_manual=lambda: self._gate.set_manual(not self._gate.manual),
            on_open_settings_backups=self.open_settings_backups,
            logs_dir=self._logs_dir,
        )
        self._refresh_initial_speech_status()
        self._tray.set_speech_status(self._get_speech_status())
        self._updater = Updater(
            gate=self._gate,
            current_version=__version__,
            base_dir=self._base_dir,
            on_tooltip=self._tray.set_tooltip_progress,
        )

        self._relay.set_snap_handler(self._screenshots.handle_snap)
        self._relay.set_room_handler(self._tray.set_room)
        self._gate.set_callbacks(
            on_enter_live=self._on_enter_live,
            on_exit_live=self._on_exit_live,
            on_state_change=self._on_gate_change,
        )

    def _build_speech_engine(self, captions_mode: str) -> SpeechEngine:
        if captions_mode == "off":
            return NoSpeechEngine()
        return WhisperEngine(
            mic_capture=self._mic,
            asset_manager=self._assets,
            captions_mode=captions_mode,
            on_status=self._on_speech_status,
        )

    def _are_speech_assets_ready(self, captions_mode: str) -> bool:
        if captions_mode == "off":
            return True
        if self._assets._gpu_detector():
            target_key = "small" if captions_mode == "small" else "large"
            return self._assets.is_cuda_runtime_ready() and self._assets.is_model_ready(target_key)
        return self._assets.is_model_ready("small")

    def _refresh_initial_speech_status(self) -> None:
        with self._settings_lock:
            mode = self._settings.captions_mode
        if mode == "off":
            self._on_speech_status("Speech off")
        elif self._are_speech_assets_ready(mode):
            gpu = self._assets._gpu_detector()
            dev = "cuda" if gpu else "cpu"
            key = "small" if (mode == "small" or not gpu) else "large"
            self._on_speech_status(format_speech_ready_status(dev, key))
        else:
            self._on_speech_status("Speech download pending")

    def _on_speech_status(self, text: str) -> None:
        with self._speech_status_lock:
            self._speech_status = text
            listeners = list(self._speech_status_listeners)
        if hasattr(self, "_tray"):
            self._tray.set_speech_status(text)
        for cb in listeners:
            try:
                cb(text)
            except Exception:
                pass

    def _get_speech_status(self) -> str:
        with self._speech_status_lock:
            return self._speech_status

    def _subscribe_speech_status(self, callback: Callable[[str], None]) -> Callable[[], None]:
        with self._speech_status_lock:
            self._speech_status_listeners.append(callback)

        def _unsub() -> None:
            with self._speech_status_lock:
                if callback in self._speech_status_listeners:
                    self._speech_status_listeners.remove(callback)

        return _unsub

    def _wake_speech_prepare(self) -> None:
        loop = self._loop
        ev = self._speech_wakeup
        if loop is not None and ev is not None and loop.is_running():
            loop.call_soon_threadsafe(ev.set)

    def _get_relay_url(self) -> str:
        with self._settings_lock:
            return self._settings.effective_relay_url()

    def _get_obs_url(self) -> str:
        with self._settings_lock:
            return self._settings.effective_obs_url()

    def _emit_interim(self, uid: int, text: str) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            spoken = self._when_spoken()
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self._relay.send_interim(uid, text, **spoken)))

    def _when_spoken(self) -> dict[str, Any]:
        age = self._engine.utterance_age
        return {"age": age, "on_stream": self._gate.on_stream(time.monotonic() - age, self._engine.quiet_opening)}

    def _emit_final(self, uid: int, text: str) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            spoken = self._when_spoken()
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self._relay.send_final(uid, text, **spoken)))

    def _on_enter_live(self) -> None:
        if self._gate.stream_live:
            self._overload.start()
        with self._settings_lock:
            captions_mode = self._settings.captions_mode

        if (
            self._speech_engine_factory is None
            and captions_mode != "off"
            and isinstance(self._engine, WhisperEngine)
            and not self._are_speech_assets_ready(captions_mode)
        ):
            self._pending_live_start = True
            self._wake_speech_prepare()
            logger.info("Speech assets still downloading; deferring caption engine start")
        else:
            self._start_engine()
        self._screenshots.wake()

    def _start_if_waiting_for(self, mode: str) -> None:
        """Start captions that waited for a download, unless Settings has moved on to another model."""
        with self._settings_lock:
            current = self._settings.captions_mode
        if self._pending_live_start and current == mode:
            self._pending_live_start = False
            self._start_engine()
            self._relay.notify_gate_change(self._gate.snapshot())

    def _start_engine(self) -> None:
        with self._settings_lock:
            mic_device = self._settings.mic_device
        try:
            self._engine.start(mic_device)
        except Exception as exc:
            logger.warning("Failed to start microphone capture (%s: %s)", type(exc).__name__, str(exc)[:200])

    def _on_exit_live(self) -> None:
        t0 = time.monotonic()
        self._overload.stop()
        self._pending_live_start = False
        try:
            self._engine.stop()
        except Exception as exc:
            logger.warning("Failed to stop speech engine (%s)", type(exc).__name__)
        self._screenshots.reset_dedup()
        self._screenshots.wake()
        elapsed = time.monotonic() - t0
        logger.info("Microphone closed in %.3fs", elapsed)

    def _on_gate_change(self, snapshot) -> None:
        # A stream can start or end while PRISM or manual captions keep the microphone open.
        if snapshot.manual or snapshot.app_open:
            if snapshot.stream_live:
                self._overload.start()
            else:
                self._overload.stop()
        self._relay.notify_gate_change(snapshot)
        self._tray.update_gate(snapshot)

    def _on_prism_change(self, is_open: bool) -> None:
        self._prism_open = is_open
        self._follow_prism()

    def _follow_prism(self) -> None:
        """Keep captions on while PRISM is open, unless Captions is set to Off."""
        # PRISM opening and a saved setting can arrive together; the later one must win.
        with self._follow_lock:
            with self._settings_lock:
                wanted = self._settings.captions_mode != "off"
            self._gate.set_app_open(self._prism_open and wanted)

    def _can_caption(self) -> bool:
        return not self._pending_live_start and self._mic_retry_at == 0.0

    def _keep_mic_working(self, now: float) -> None:
        """Restart captions that are on but hear nothing, such as after a microphone was unplugged."""
        if not self._gate.is_live or self._pending_live_start or self._engine.is_capturing:
            recovered = self._mic_retry_at != 0.0
            self._mic_retry_at = 0.0
            self._mic_retry_delay = MIC_RETRY_MIN_SECONDS
            if recovered:
                self._relay.notify_gate_change(self._gate.snapshot())
            return
        if self._mic_retry_at == 0.0:
            self._mic_retry_at = now + self._mic_retry_delay
            # Another PC with PRISM open may have a microphone that works, so say so now.
            self._relay.notify_gate_change(self._gate.snapshot())
        if now < self._mic_retry_at:
            return
        self._mic_retry_delay = min(MIC_RETRY_MAX_SECONDS, self._mic_retry_delay * 2)
        self._mic_retry_at = now + self._mic_retry_delay
        logger.warning("No sound from the microphone; restarting captions")
        self._gate.run_if_live(self._start_engine)
        if self._engine.is_capturing:
            self._mic_retry_at = 0.0
            self._relay.notify_gate_change(self._gate.snapshot())

    async def _prism_loop(self) -> None:
        while not self._stop_requested.is_set():
            try:
                await asyncio.to_thread(self._prism_watcher.poll)
                await asyncio.to_thread(self._keep_mic_working, time.monotonic())
            except Exception as exc:
                logger.warning("PRISM check failed (%s)", type(exc).__name__)
            await asyncio.sleep(PRISM_CHECK_SECONDS)

    def _get_load_obs(self) -> ObsLoadStats | None:
        loop = self._loop
        if loop is None or not loop.is_running():
            return None
        request = self._obs.get_load_stats()
        try:
            future = asyncio.run_coroutine_threadsafe(request, loop)
        except RuntimeError:
            request.close()
            return None
        try:
            return future.result(timeout=LOAD_OBS_TIMEOUT_SECONDS)
        except TimeoutError:
            future.cancel()
            return None
        except (CancelledError, Exception):
            return None

    def open_settings(self) -> None:
        """Open the tkinter Settings dialog and apply saved changes."""
        with self._settings_lock:
            current = self._settings
        old_token = self._secrets.get_relay_token()
        old_password = self._secrets.get_obs_password()

        def _apply(updated: Settings) -> None:
            save_settings(updated, self._settings_path)
            target_exe = get_launcher_path(self._base_dir)
            if target_exe.exists():
                sync_startup_shortcut(updated.start_with_windows, target_exe)

            # A start or a retry may be under way.  Let it finish, or it could open the microphone on
            # the engine that is being replaced here, or load a model that was just switched away from.
            with self._gate.exclusive():
                with self._settings_lock:
                    old = self._settings
                    self._settings = updated
                mode_changed = self._speech_engine_factory is None and updated.captions_mode != old.captions_mode
                if mode_changed:
                    try:
                        self._engine.stop()
                    except Exception:
                        pass
                    self._engine = self._build_speech_engine(updated.captions_mode)
                    self._engine.set_callbacks(self._pipeline.handle_interim, self._pipeline.handle_final)
                    self._pending_live_start = False
                    if updated.captions_mode == "off":
                        self._on_speech_status("Speech off")
                    elif self._gate.is_live:
                        if self._are_speech_assets_ready(updated.captions_mode):
                            self._start_engine()
                        else:
                            self._pending_live_start = True
            if mode_changed:
                self._wake_speech_prepare()

            self._follow_prism()
            # Reconnecting the relay restarts captions, which also picks up a new microphone.  Saving
            # without changing any of that leaves working captions alone.
            snapshot = self._gate.snapshot()
            if (
                not snapshot.relay_connected
                or (updated.relay_url, updated.mic_device) != (old.relay_url, old.mic_device)
                or self._secrets.get_relay_token() != old_token
            ):
                self._relay.request_reconnect()
            if (
                not snapshot.obs_connected
                or updated.obs_url != old.obs_url
                or self._secrets.get_obs_password() != old_password
            ):
                self._obs.request_reconnect()

        open_settings_window(
            current,
            self._secrets,
            on_save=_apply,
            speech_status_text=self._get_speech_status(),
            subscribe_speech_status=self._subscribe_speech_status,
        )

    def open_settings_backups(self) -> None:
        """Open the tkinter Settings Backups and rollback dialog."""
        with self._backups_window_lock:
            if self._backups_window_open:
                return
            self._backups_window_open = True
        try:
            open_backups_window(self._backup_manager)
        finally:
            with self._backups_window_lock:
                self._backups_window_open = False

    def trigger_update_check(self) -> None:
        """Run an out-of-band update check if not live."""
        if self._gate.is_live:
            return
        installed: str | None = None
        try:
            installed = self._updater.check_and_install()
        except Exception as exc:
            logger.warning("Update check failed (%s)", type(exc).__name__)
        finally:
            self._tray.set_tooltip_progress(None)
        if installed and not self._gate.is_live:
            self._restart_into_update(installed)

    def _restart_into_update(self, version: str) -> None:
        """Start the launcher, which waits for this process to exit, then quit, so the new version runs.

        The launcher is started directly, never through cmd.exe: Python quotes arguments for the
        C runtime (\\"), which cmd.exe doesn't understand, so the old `cmd /c ... start "" "..."`
        never started anything and the app stayed closed after every update.
        """
        launcher = get_launcher_path(self._base_dir)
        if not _is_windows() or not launcher.exists():
            return
        logger.info("Restarting into %s", version)
        try:
            spawn_detached([str(launcher), AFTER_PID_ARG, str(os.getpid())])
        except OSError as exc:
            logger.warning("Could not start the launcher to restart (%s)", exc)
            return
        self.shutdown()
        self._tray.stop()

    async def _update_loop(self) -> None:
        while not self._stop_requested.is_set():
            if not self._gate.is_live:
                try:
                    await asyncio.to_thread(self.trigger_update_check)
                except Exception:
                    pass
            for _ in range(int(UPDATE_CHECK_INTERVAL_SECONDS)):
                if self._stop_requested.is_set():
                    return
                await asyncio.sleep(1.0)

    async def _backup_loop(
        self,
        *,
        initial_delay_seconds: float = SETTINGS_BACKUP_INITIAL_DELAY_SECONDS,
        interval_seconds: float = SETTINGS_BACKUP_INTERVAL_SECONDS,
    ) -> None:
        remaining = float(initial_delay_seconds)
        while remaining > 0 and not self._stop_requested.is_set():
            step = min(1.0, remaining)
            await asyncio.sleep(step)
            remaining -= step

        while not self._stop_requested.is_set():
            try:
                await asyncio.to_thread(self._backup_manager.backup_all)
            except Exception as exc:
                logger.warning("Settings backup round failed (%s)", type(exc).__name__)
            remaining = float(interval_seconds)
            while remaining > 0 and not self._stop_requested.is_set():
                step = min(1.0, remaining)
                await asyncio.sleep(step)
                remaining -= step

    async def _speech_prepare_loop(self) -> None:
        retry_delay = 30.0
        assert self._speech_wakeup is not None
        while not self._stop_requested.is_set():
            self._speech_wakeup.clear()
            with self._settings_lock:
                mode = self._settings.captions_mode

            if mode == "off" or self._speech_engine_factory is not None:
                if mode == "off":
                    self._on_speech_status("Speech off")
                await self._speech_wakeup.wait()
                continue

            try:
                await asyncio.to_thread(self._assets.prepare_for_captions, mode)
                retry_delay = 30.0
                await asyncio.to_thread(self._gate.run_if_live, lambda: self._start_if_waiting_for(mode))
                await self._speech_wakeup.wait()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Speech asset preparation failed (%s); retrying in %.0fs",
                    type(exc).__name__,
                    retry_delay,
                )
                self._on_speech_status("Speech download failed; retrying")
                try:
                    await asyncio.wait_for(self._speech_wakeup.wait(), timeout=retry_delay)
                except asyncio.TimeoutError:
                    pass
                retry_delay = min(BACKOFF_MAX_SECONDS * 5.0, retry_delay * 2.0)

    async def _run_async(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._speech_wakeup = asyncio.Event()
        tasks = [
            asyncio.create_task(self._relay.run()),
            asyncio.create_task(self._obs.run()),
            asyncio.create_task(self._screenshots.run()),
            asyncio.create_task(self._update_loop()),
            asyncio.create_task(self._backup_loop()),
            asyncio.create_task(self._speech_prepare_loop()),
            asyncio.create_task(self._prism_loop()),
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def start_background(self) -> None:
        """Start the asyncio networking/worker loop in a background thread."""
        self._stop_requested.clear()

        def _runner() -> None:
            asyncio.run(self._run_async())

        self._async_thread = threading.Thread(target=_runner, name="horsedoor-async", daemon=True)
        self._async_thread.start()

    def shutdown(self) -> None:
        """Cleanly close mic, networking loops, and tray icon."""
        self._stop_requested.set()
        try:
            # Stop first, so a speech model that is still loading gives up.  Then close the gate, so
            # nothing already on its way can open the microphone again.
            self._engine.stop()
            self._gate.close()
            self._engine.stop()
        except Exception as exc:
            logger.warning("Failed to stop captions cleanly (%s)", type(exc).__name__)
        self._screenshots.stop()
        self._obs.stop()
        self._relay.stop()
        loop = self._loop
        if loop is not None and loop.is_running():
            def _cancel_all() -> None:
                for task in asyncio.all_tasks(loop):
                    task.cancel()

            loop.call_soon_threadsafe(_cancel_all)
        self._overload.close()

    def run(self) -> int:
        """Handle first-run install/pairing, start background loops, and enter tray loop."""
        logger.info("Starting HorseDoor Live %s", __version__)
        raised_from = raise_to_normal_priority()
        if raised_from is not None:
            logger.info("Raised process priority from %s to normal", raised_from)
        if lower_gpu_priority():
            logger.info("GPU work set to below-normal priority so streaming and games come first")

        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            versions_dir = get_app_versions_dir(self._base_dir).resolve()
            if versions_dir not in exe_dir.parents:
                install_self_from_bundle(
                    exe_dir,
                    __version__,
                    base_dir=self._base_dir,
                    start_with_windows=self._settings.start_with_windows,
                )

        if needs_first_run_setup(self._settings, self._secrets):
            self.open_settings()

        self.start_background()
        try:
            self._tray.run()
        finally:
            self.shutdown()
        return 0
