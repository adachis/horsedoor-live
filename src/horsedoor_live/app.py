"""Main application wiring and self-test runner."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .constants import UPDATE_CHECK_INTERVAL_SECONDS, get_app_data_dir, get_app_versions_dir, get_launcher_path, get_logs_dir
from .logging_setup import configure_logging
from .obs_client import ObsClient
from .privacy_gate import LiveGate
from .relay_client import RelayClient
from .screenshot_worker import ScreenshotWorker
from .settings import SecretStore, Settings, load_settings, needs_first_run_setup, save_settings
from .shortcuts import sync_startup_shortcut
from .speech.base import SpeechEngine
from .speech.capture import MicCapture
from .speech.fake_engine import FakeSpeechEngine
from .speech.none_engine import NoSpeechEngine
from .speech.filter import CaptionPipeline
from .ui.settings_window import open_settings_window
from .ui.tray import TrayController
from .updater import Updater, install_self_from_bundle

logger = logging.getLogger("horsedoor_live.app")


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
    import keyring  # noqa: F401
    import PIL.Image  # noqa: F401
    import pystray  # noqa: F401
    import simpleobsws  # noqa: F401
    import sounddevice  # noqa: F401
    import tkinter  # noqa: F401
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


class HorseDoorApp:
    """Coordinates background networking, privacy gate, speech engine, updater, and tray UI."""

    def __init__(
        self,
        *,
        base_dir: Path | None = None,
        secrets: SecretStore | None = None,
        speech_engine_factory: Callable[[MicCapture], SpeechEngine] | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._settings_path = (get_app_data_dir(base_dir) / "settings.json")
        self._logs_dir = get_logs_dir(base_dir)
        configure_logging(logs_dir=self._logs_dir)

        self._settings: Settings = load_settings(self._settings_path)
        self._secrets: SecretStore = secrets if secrets is not None else SecretStore()
        self._settings_lock = threading.Lock()

        self._gate = LiveGate()
        self._mic = MicCapture()
        self._engine: SpeechEngine = (
            speech_engine_factory(self._mic)
            if speech_engine_factory is not None
            else NoSpeechEngine()
        )

        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_thread: threading.Thread | None = None
        self._stop_requested = threading.Event()

        self._relay = RelayClient(
            gate=self._gate,
            get_url=self._get_relay_url,
            get_token=self._secrets.get_relay_token,
            app_version=__version__,
        )
        self._obs = ObsClient(
            gate=self._gate,
            get_url=self._get_obs_url,
            get_password=self._secrets.get_obs_password,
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
            logs_dir=self._logs_dir,
        )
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

    def _get_relay_url(self) -> str:
        with self._settings_lock:
            return self._settings.effective_relay_url()

    def _get_obs_url(self) -> str:
        with self._settings_lock:
            return self._settings.effective_obs_url()

    def _emit_interim(self, uid: int, text: str) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self._relay.send_interim(uid, text)))

    def _emit_final(self, uid: int, text: str) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self._relay.send_final(uid, text)))

    def _on_enter_live(self) -> None:
        with self._settings_lock:
            mic_device = self._settings.mic_device
        try:
            self._engine.start(mic_device)
        except Exception as exc:
            logger.warning("Failed to start microphone capture (%s)", type(exc).__name__)
        self._screenshots.wake()

    def _on_exit_live(self) -> None:
        t0 = time.monotonic()
        try:
            self._engine.stop()
        except Exception as exc:
            logger.warning("Failed to stop speech engine (%s)", type(exc).__name__)
        self._screenshots.reset_dedup()
        self._screenshots.wake()
        elapsed = time.monotonic() - t0
        logger.info("Microphone closed in %.3fs", elapsed)

    def _on_gate_change(self, snapshot) -> None:
        self._relay.notify_gate_change(snapshot)
        self._tray.update_gate(snapshot)

    def open_settings(self) -> None:
        """Open the tkinter Settings dialog and apply saved changes."""
        with self._settings_lock:
            current = self._settings

        def _apply(updated: Settings) -> None:
            with self._settings_lock:
                self._settings = updated
            save_settings(updated, self._settings_path)
            target_exe = get_launcher_path(self._base_dir)
            if target_exe.exists():
                sync_startup_shortcut(updated.start_with_windows, target_exe)
            self._relay.request_reconnect()
            self._obs.request_reconnect()

        open_settings_window(current, self._secrets, on_save=_apply)

    def trigger_update_check(self) -> None:
        """Run an out-of-band update check if not live."""
        if self._gate.is_live:
            return
        try:
            self._updater.check_and_install()
        except Exception as exc:
            logger.warning("Update check failed (%s)", type(exc).__name__)
        finally:
            self._tray.set_tooltip_progress(None)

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

    async def _run_async(self) -> None:
        self._loop = asyncio.get_running_loop()
        tasks = [
            asyncio.create_task(self._relay.run()),
            asyncio.create_task(self._obs.run()),
            asyncio.create_task(self._screenshots.run()),
            asyncio.create_task(self._update_loop()),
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
            self._engine.stop()
        except Exception:
            pass
        self._screenshots.stop()
        self._obs.stop()
        self._relay.stop()
        loop = self._loop
        if loop is not None and loop.is_running():
            def _cancel_all() -> None:
                for task in asyncio.all_tasks(loop):
                    task.cancel()

            loop.call_soon_threadsafe(_cancel_all)

    def run(self) -> int:
        """Handle first-run install/pairing, start background loops, and enter tray loop."""
        logger.info("Starting HorseDoor Live %s", __version__)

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
