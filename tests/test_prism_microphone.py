"""The microphone while PRISM opens and closes, settings are saved, the app quits, or the mic fails."""

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from horsedoor_live import app as app_module
from horsedoor_live import relay_client
from horsedoor_live.app import HorseDoorApp
from horsedoor_live.constants import MIC_STALL_SECONDS
from horsedoor_live.settings import InMemoryKeyring, SecretStore, Settings, save_settings
from horsedoor_live.speech import capture as capture_module
from horsedoor_live.speech.capture import MicCapture
from horsedoor_live.speech.none_engine import NoSpeechEngine
from horsedoor_live.speech.whisper_engine import SILERO_WINDOW_SAMPLES, WhisperEngine
from horsedoor_live.streaming_app import PRISM_EXE, PrismWatcher
from horsedoor_live.ui import settings_window
from test_relay_replacement import eventually, relay  # noqa: F401


class RecordingInput:
    is_open = False
    stalled = False

    @property
    def is_receiving(self):
        return self.is_open and not self.stalled

    def open(self, device_id, callback):
        self.is_open = True

    def close(self):
        self.is_open = False


def create_app(tmp_path, monkeypatch, *, mode="large"):
    mic = RecordingInput()
    save_settings(Settings(captions_mode=mode), tmp_path / "settings.json")
    app = HorseDoorApp(base_dir=tmp_path, secrets=SecretStore(backend=InMemoryKeyring()))
    app._mic = mic
    monkeypatch.setattr(app, "_are_speech_assets_ready", lambda _mode: True)

    def build(mode):
        engine = WhisperEngine(
            mic_capture=mic,
            asset_manager=app._assets,
            captions_mode=mode,
            vad_factory=lambda: SimpleNamespace(reset=lambda: None),
        )
        monkeypatch.setattr(engine, "_load_model_with_fallback", lambda: (SimpleNamespace(unload=lambda: None), "cpu", "small"))
        return engine

    original_build = app._build_speech_engine
    monkeypatch.setattr(app, "_build_speech_engine", lambda mode: original_build(mode) if mode == "off" else build(mode))
    app._engine = app._build_speech_engine(mode)
    app._gate.update_relay(connected=True)
    return app, mic


def test_opening_prism_and_saving_captions_on_keeps_the_new_setting(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch, mode="off")
    poll_sampled_off = threading.Event()
    publish_sample = threading.Event()
    original = app._gate.set_app_open

    def publish(wanted):
        if threading.current_thread() is poll and not wanted:
            poll_sampled_off.set()
            assert publish_sample.wait(3)
        return original(wanted)

    monkeypatch.setattr(app._gate, "set_app_open", publish)
    monkeypatch.setattr(
        app_module, "open_settings_window",
        lambda old, _secrets, on_save, **_opts: on_save(replace(old, captions_mode="small")),
    )
    poll = threading.Thread(target=app._on_prism_change, args=(True,))
    poll.start()
    try:
        assert poll_sampled_off.wait(3)
        # The save arrives while the watcher is still acting on the old setting, so it waits its turn.
        saving = threading.Thread(target=app.open_settings)
        saving.start()
        saving.join(0.1)
        publish_sample.set()
        poll.join(3)
        saving.join(3)
        assert not poll.is_alive() and not saving.is_alive()
        assert app._gate.snapshot().app_open and mic.is_open, (
            "the watcher's older Off sample undid the saved On setting"
        )
    finally:
        publish_sample.set()
        poll.join(3)
        app.shutdown()


@pytest.mark.asyncio
async def test_download_completion_cannot_start_mic_after_prism_closes(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    app._speech_wakeup = asyncio.Event()
    ready = threading.Event()
    worker_received_start = threading.Event()
    let_worker_start = threading.Event()
    mic_start_finished = threading.Event()
    original_start = app._engine.start

    def prepare(_mode):
        assert ready.wait(3)

    def start(device_id):
        worker_received_start.set()
        assert let_worker_start.wait(3)
        try:
            original_start(device_id)
        finally:
            mic_start_finished.set()

    monkeypatch.setattr(app, "_are_speech_assets_ready", lambda _mode: ready.is_set())
    monkeypatch.setattr(app._assets, "prepare_for_captions", prepare)
    monkeypatch.setattr(app._engine, "start", start)
    watch_names = {PRISM_EXE}
    watcher = PrismWatcher(app._on_prism_change, list_names=lambda: watch_names, open_delay=0)
    task = asyncio.create_task(app._speech_prepare_loop())
    try:
        watcher.poll()
        assert app._pending_live_start
        ready.set()
        assert await asyncio.to_thread(worker_received_start.wait, 3)
        watch_names.clear()
        # PRISM closes while captions are starting, so its close waits its turn and then wins.
        closing = asyncio.create_task(asyncio.to_thread(lambda: (watcher.poll(), watcher.poll())))
        await asyncio.sleep(0.05)
        let_worker_start.set()
        assert await asyncio.to_thread(mic_start_finished.wait, 3)
        await asyncio.wait_for(closing, 3)
        assert not app._gate.is_live
        assert not mic.is_open, "captions that were still starting left the mic open after PRISM closed"
    finally:
        let_worker_start.set()
        ready.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
async def test_a_queued_start_gives_up_once_prism_has_closed(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    app._speech_wakeup = asyncio.Event()
    ready = threading.Event()
    preparing = threading.Event()

    def prepare(_mode):
        preparing.set()
        assert ready.wait(3)
        app._gate._app_open = False  # PRISM closes in the instant before the start runs

    monkeypatch.setattr(app, "_are_speech_assets_ready", lambda _mode: ready.is_set())
    monkeypatch.setattr(app._assets, "prepare_for_captions", prepare)
    task = asyncio.create_task(app._speech_prepare_loop())
    try:
        app._on_prism_change(True)
        assert app._pending_live_start and await asyncio.to_thread(preparing.wait, 3)
        ready.set()
        await asyncio.sleep(0.2)
        assert not mic.is_open
    finally:
        ready.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        app.shutdown()


@pytest.mark.asyncio
async def test_an_inflight_prism_poll_cannot_open_the_mic_during_quit(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    snapshot_started = threading.Event()
    allow_snapshot = threading.Event()
    callback_finished = threading.Event()
    mic_open_on_quit = []

    def list_names():
        snapshot_started.set()
        assert allow_snapshot.wait(3)
        return {PRISM_EXE}

    def on_change(is_open):
        try:
            app._on_prism_change(is_open)
        finally:
            callback_finished.set()

    def finish_poll_after_quit_closed_mic():
        # shutdown has set its stop flag and stopped the engine by this point.
        assert app._stop_requested.is_set() and not mic.is_open
        allow_snapshot.set()
        assert callback_finished.wait(3)
        mic_open_on_quit.append(mic.is_open)

    monkeypatch.setattr(app_module, "PRISM_CHECK_SECONDS", 0)
    monkeypatch.setattr(app._screenshots, "stop", finish_poll_after_quit_closed_mic)
    app._prism_watcher = PrismWatcher(on_change, list_names=list_names, open_delay=0)
    task = asyncio.create_task(app._prism_loop())
    try:
        assert await asyncio.to_thread(snapshot_started.wait, 3)
        await asyncio.to_thread(app.shutdown)
        await asyncio.wait_for(task, 3)
        assert mic_open_on_quit == [False], "PRISM poll opened the mic after shutdown stopped it"
    finally:
        allow_snapshot.set()
        await asyncio.gather(task, return_exceptions=True)
        app._engine.stop()


def _mic_that_fails(app, mic, monkeypatch, failures):
    attempts = []
    open_input = mic.open

    def open_input_or_fail(device_id, callback):
        attempts.append(device_id)
        if len(attempts) <= failures:
            raise OSError("audio device temporarily unavailable")
        open_input(device_id, callback)

    monkeypatch.setattr(mic, "open", open_input_or_fail)
    return attempts


def test_a_microphone_that_fails_to_open_is_tried_again(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    attempts = _mic_that_fails(app, mic, monkeypatch, failures=1)
    try:
        app._on_prism_change(True)
        assert len(attempts) == 1 and not mic.is_open
        app._keep_mic_working(100.0)
        app._keep_mic_working(104.0)
        assert len(attempts) == 1
        app._keep_mic_working(105.0)
        assert len(attempts) == 2 and mic.is_open
        app._keep_mic_working(300.0)
        assert len(attempts) == 2, "a working microphone was restarted"
    finally:
        app.shutdown()


def test_retries_slow_down_and_end_with_prism(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    attempts = _mic_that_fails(app, mic, monkeypatch, failures=1000)
    try:
        app._on_prism_change(True)
        for now in range(0, 600, 2):
            app._keep_mic_working(float(now + 1))
        assert 8 <= len(attempts) <= 15
        app._on_prism_change(False)
        before = len(attempts)
        for now in range(600, 800, 2):
            app._keep_mic_working(float(now))
        assert len(attempts) == before
    finally:
        app.shutdown()


def test_a_microphone_that_goes_quiet_is_restarted(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    attempts = _mic_that_fails(app, mic, monkeypatch, failures=0)
    try:
        app._on_prism_change(True)
        assert mic.is_open and app._engine.is_capturing
        mic.stalled = True
        app._keep_mic_working(100.0)
        app._keep_mic_working(106.0)
        assert len(attempts) == 2
    finally:
        app.shutdown()


def test_captions_off_during_a_stream_never_opens_the_microphone(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch, mode="off")
    try:
        app._gate.update_obs(connected=True, streaming=True)
        app._gate.update_relay(twitch_live=True)
        assert app._gate.is_live
        for now in range(0, 60, 2):
            app._keep_mic_working(float(now + 1))
        assert not mic.is_open
    finally:
        app.shutdown()


def test_mic_capture_knows_when_sound_stops_arriving(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(capture_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    streams = []

    def factory(**kwargs):
        streams.append(kwargs["callback"])
        return SimpleNamespace(start=lambda: None, stop=lambda: None, close=lambda: None)

    mic = MicCapture(stream_factory=factory, device_lister=lambda: [])
    assert not mic.is_receiving
    mic.open(None, lambda _chunk: None)
    assert mic.is_receiving
    now[0] += MIC_STALL_SECONDS + 1
    assert mic.is_open and not mic.is_receiving
    streams[0](np.zeros((1600, 1), dtype=np.float32), 1600, None, None)  # a silent room is still a working mic
    assert mic.is_receiving
    mic.close()
    assert not mic.is_receiving


def test_repeated_failed_process_snapshots_do_not_leave_mic_open_forever(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    now = 0
    process_names = {PRISM_EXE}

    def list_names():
        if not process_names:
            raise OSError("Windows process snapshot unavailable")
        return process_names

    watcher = PrismWatcher(app._on_prism_change, list_names=list_names, open_delay=0, clock=lambda: now)
    try:
        watcher.poll()
        assert mic.is_open
        process_names.clear()
        for now in range(2, 122, 2):
            watcher.poll()
        assert not mic.is_open, "the microphone was still open after two minutes of failed process checks"
    finally:
        app.shutdown()


@pytest.mark.asyncio
async def test_saving_unchanged_settings_does_not_interrupt_prism_captions(tmp_path, monkeypatch):
    import websockets
    from horsedoor_live.relay_client import RelayClient

    app, mic = create_app(tmp_path, monkeypatch)
    app._gate.update_relay(connected=False)
    arrivals = []

    async def serve(connection):
        arrivals.append(connection)
        await connection.send('{"type":"hello","twitch_live":false}')
        await connection.wait_closed()

    async def wait_for(predicate):
        async with asyncio.timeout(3):
            while not predicate():
                await asyncio.sleep(0.01)

    async with websockets.serve(serve, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        app._relay = RelayClient(
            app._gate, get_url=lambda: f"ws://127.0.0.1:{port}", get_token=lambda: "local-fixture-only",
            backoff_min=0.05,
        )
        app._on_prism_change(True)
        task = asyncio.create_task(app._relay.run())
        try:
            await wait_for(lambda: mic.is_open and len(arrivals) == 1)
            original = arrivals[0]
            monkeypatch.setattr(
                app_module, "open_settings_window",
                lambda current, _secrets, on_save, **_opts: on_save(current),
            )
            await asyncio.to_thread(app.open_settings)
            await asyncio.sleep(0.4)
            assert original.close_code is None, (
                f"Save with unchanged settings closed the live relay socket (close code {original.close_code})"
            )
        finally:
            app.shutdown()
            await asyncio.wait_for(task, 3)


@pytest.mark.parametrize("change, relay, obs", [
    ({}, False, False),
    ({"mic_device": "Another mic"}, True, False),
    ({"relay_url": "ws://127.0.0.1:1"}, True, False),
    ({"obs_url": "ws://127.0.0.1:2"}, False, True),
])
def test_saving_reconnects_only_what_changed(tmp_path, monkeypatch, change, relay, obs):
    app, _mic = create_app(tmp_path, monkeypatch)
    app._gate.update_obs(connected=True)
    asked = []
    monkeypatch.setattr(app._relay, "request_reconnect", lambda: asked.append("relay"))
    monkeypatch.setattr(app._obs, "request_reconnect", lambda: asked.append("obs"))
    monkeypatch.setattr(
        app_module, "open_settings_window",
        lambda current, _secrets, on_save, **_opts: on_save(replace(current, **change)),
    )
    try:
        app.open_settings()
        assert asked == ["relay"] * relay + ["obs"] * obs
    finally:
        app.shutdown()


def save_mode(app, monkeypatch, mode):
    monkeypatch.setattr(
        app_module, "open_settings_window",
        lambda current, _secrets, on_save, **_opts: on_save(replace(current, captions_mode=mode)),
    )
    app.open_settings()


@pytest.mark.asyncio
async def test_off_saved_during_mic_retry_never_leaves_the_old_engine_recording(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    app._on_prism_change(True)
    previous = app._engine
    previous.stop()
    app._keep_mic_working(100)
    retry_has_old_engine = threading.Event()
    let_retry_start = threading.Event()
    real_start = previous.start

    def scheduled_start(device):
        retry_has_old_engine.set()
        if not let_retry_start.wait(3):
            raise TimeoutError("fixture did not release the retry")
        real_start(device)

    monkeypatch.setattr(previous, "start", scheduled_start)
    retry = asyncio.create_task(asyncio.to_thread(app._keep_mic_working, 106))
    saving = None
    try:
        assert await asyncio.to_thread(retry_has_old_engine.wait, 2)
        saving = asyncio.create_task(asyncio.to_thread(save_mode, app, monkeypatch, "off"))
        try:
            await eventually(lambda: isinstance(app._engine, NoSpeechEngine), timeout=0.5)
        except TimeoutError:
            # Save may correctly wait for the in-progress retry before replacing its engine.
            pass
        let_retry_start.set()
        await asyncio.wait_for(asyncio.gather(retry, saving), 3)
        assert not app._gate.is_live and app._settings.captions_mode == "off"
        assert not mic.is_open, "captions are off, but the engine they replaced still has the microphone open"
    finally:
        let_retry_start.set()
        await asyncio.gather(*[task for task in (retry, saving) if task is not None], return_exceptions=True)
        previous.stop()
        app.shutdown()


@pytest.mark.asyncio
async def test_finishing_old_download_does_not_start_unprepared_new_mode(tmp_path, monkeypatch):
    app, _mic = create_app(tmp_path, monkeypatch)
    app._speech_wakeup = asyncio.Event()
    app._loop = asyncio.get_running_loop()
    ready = set()
    large_preparing = threading.Event()
    complete_large = threading.Event()
    small_requested = threading.Event()
    complete_small = threading.Event()
    model_loaded_before_ready = []

    def prepare(mode):
        preparing, release = (large_preparing, complete_large) if mode == "large" else (small_requested, complete_small)
        preparing.set()
        if not release.wait(3):
            raise TimeoutError(f"fixture did not release {mode}")
        ready.add(mode)

    def load_small():
        model_loaded_before_ready.append("small" not in ready)
        return fixture_model()

    monkeypatch.setattr(app, "_are_speech_assets_ready", lambda mode: mode in ready)
    monkeypatch.setattr(app._assets, "prepare_for_captions", prepare)
    app._on_prism_change(True)
    assert app._pending_live_start
    task = asyncio.create_task(app._speech_prepare_loop())
    try:
        assert await asyncio.to_thread(large_preparing.wait, 2)
        save_mode(app, monkeypatch, "small")
        fixture_model = app._engine._load_model_with_fallback
        monkeypatch.setattr(app._engine, "_load_model_with_fallback", load_small)
        complete_large.set()
        assert await asyncio.to_thread(small_requested.wait, 2)
        assert model_loaded_before_ready == [], "download completion loaded Small before Small preparation ran"
    finally:
        complete_large.set()
        complete_small.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        app.shutdown()


def test_speech_status_from_another_thread_never_touches_the_settings_window(monkeypatch):
    """Saving waits for captions that are starting, and those report status.  If that called Tk, both would wait forever."""
    tk = MagicMock()
    monkeypatch.setattr(settings_window, "tk", tk)
    monkeypatch.setattr(settings_window, "ttk", MagicMock(), raising=False)
    listeners = []
    root = tk.Tk.return_value
    for size in (root.winfo_reqwidth, root.winfo_reqheight, root.winfo_screenwidth, root.winfo_screenheight):
        size.return_value = 100
    settings_window.open_settings_window(
        Settings(), SecretStore(backend=InMemoryKeyring()),
        speech_status_text="Loading",
        subscribe_speech_status=lambda listener: listeners.append(listener) or (lambda: None),
    )
    _delay, show_latest = next(call.args for call in root.after.call_args_list if call.args[0] == 200)
    before = len(tk.mock_calls)
    worker = threading.Thread(target=listeners[0], args=("Speech ready",))
    worker.start()
    worker.join(3)
    assert len(tk.mock_calls) == before
    show_latest()
    tk.StringVar.return_value.set.assert_called_with("Speech ready")


def test_prism_opening_during_a_save_never_loads_the_model_being_replaced(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    saved_mode_visible = threading.Event()
    finish_save = threading.Event()
    old_engine_loaded = []
    errors = []
    original_save = app_module.save_settings
    old_engine = app._engine

    def save(updated, filename):
        saved_mode_visible.set()
        if not finish_save.wait(3):
            raise TimeoutError("save fixture failed to release")
        return original_save(updated, filename)

    def ensure_model(key):
        old_engine_loaded.append(key)
        return tmp_path

    def save_small():
        try:
            app.open_settings()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(app_module, "save_settings", save)
    monkeypatch.setattr(app, "_are_speech_assets_ready", lambda mode: mode == "small")
    real_loader = WhisperEngine._load_model_with_fallback.__get__(old_engine)
    monkeypatch.setattr(old_engine, "_load_model_with_fallback", real_loader)
    monkeypatch.setattr(old_engine, "_model_loader", lambda *_args: SimpleNamespace(unload=lambda: None))
    monkeypatch.setattr(app._assets, "ensure_cuda_runtime", lambda: tmp_path)
    monkeypatch.setattr(app._assets, "ensure_model", ensure_model)
    monkeypatch.setattr(
        app_module, "open_settings_window",
        lambda old, _secrets, on_save, **_opts: on_save(replace(old, captions_mode="small")),
    )
    settings_thread = threading.Thread(target=save_small)
    settings_thread.start()
    try:
        assert saved_mode_visible.wait(2)
        app._on_prism_change(True)
    finally:
        finish_save.set()
        settings_thread.join(3)
    try:
        assert not settings_thread.is_alive() and not errors and mic.is_open
        assert not old_engine_loaded, (
            f"PRISM opened during Save, and the replaced engine tried to load {old_engine_loaded}"
        )
    finally:
        app.shutdown()


@pytest.mark.asyncio
async def test_retired_pc_with_no_working_input_does_not_hold_captions(tmp_path, relay, monkeypatch):
    monkeypatch.setattr(relay_client, "_ASK_MIN_SECONDS", 0.05)
    monkeypatch.setattr(relay_client, "_ASK_MAX_SECONDS", 0.1)
    main, main_mic = create_app(tmp_path / "main", monkeypatch)
    retired, retired_mic = create_app(tmp_path / "retired", monkeypatch)
    mic_attempts = []

    def unavailable(_device, _callback):
        mic_attempts.append("no working input")
        raise OSError("retired PC has no usable microphone")

    monkeypatch.setattr(retired_mic, "open", unavailable)
    tasks = []

    def connect(app, name):
        app._gate.update_relay(connected=False)
        app._loop = asyncio.get_running_loop()
        monkeypatch.setattr(app._relay, "_get_url", lambda: f"{relay.url}/{name}")
        monkeypatch.setattr(app._relay, "_get_token", lambda: "local-test-token")
        tasks.append(asyncio.create_task(app._relay.run()))

    try:
        main._on_prism_change(True)
        connect(main, "main")
        await eventually(lambda: main_mic.is_open)
        retired._on_prism_change(True)
        connect(retired, "retired")
        await eventually(lambda: bool(mic_attempts) and not main_mic.is_open)
        for now in (100, 106, 117):
            await asyncio.to_thread(retired._keep_mic_working, now)
        assert len(mic_attempts) >= 3 and not retired_mic.is_open
        await asyncio.sleep(0.45)
        assert main_mic.is_open, (
            f"retired PC failed {len(mic_attempts)} microphone opens but still "
            f"reports captions={relay.captions}; the only working mic stayed off; "
            f"relay connections={[path for path, _ in relay.arrivals]}"
        )
    finally:
        for app in (main, retired):
            app._relay.stop()
        await asyncio.wait_for(asyncio.gather(*tasks), 3)
        for app in (main, retired):
            app._loop = None
            app.shutdown()


@pytest.mark.asyncio
async def test_captions_tell_the_server_when_they_were_spoken(tmp_path, monkeypatch):
    app, _mic = create_app(tmp_path, monkeypatch)
    app._loop = asyncio.get_running_loop()
    sent = []

    async def capture(payload):
        sent.append(payload)
        return True

    monkeypatch.setattr(app._relay, "send_json", capture)
    engine = app._engine
    engine.set_callbacks(app._pipeline.handle_interim, app._pipeline.handle_final)
    engine._vad_factory = lambda: SimpleNamespace(
        reset=lambda: None, speech_probability=lambda frame: float(np.any(frame)),
    )
    engine._transcribe_locked = lambda *_args, **_kwargs: ("Welcome to the stream", 0, 0)
    try:
        app._gate.update_obs(connected=True, streaming=True)
        app._on_prism_change(True)
        for _ in range(12):  # quiet before the words, which isn't part of them
            engine._enqueue_chunk(np.zeros(SILERO_WINDOW_SAMPLES, dtype=np.float32))
        await asyncio.sleep(0.2)
        began = asyncio.get_running_loop().time()
        engine._enqueue_chunk(np.full(SILERO_WINDOW_SAMPLES, 0.1, dtype=np.float32))
        await asyncio.sleep(0.5)
        for _ in range(22):
            engine._enqueue_chunk(np.zeros(SILERO_WINDOW_SAMPLES, dtype=np.float32))
        await eventually(lambda: any(message["type"] == "final" for message in sent))
        elapsed = (asyncio.get_running_loop().time() - began) * 1000
        final = next(message for message in sent if message["type"] == "final")
        assert 450 <= final["age_ms"] <= elapsed + 50
        assert final["on_stream"] is True
    finally:
        app._loop = None
        app.shutdown()


def test_the_relay_hears_at_once_when_the_microphone_fails_and_recovers(tmp_path, monkeypatch):
    app, mic = create_app(tmp_path, monkeypatch)
    told = []
    monkeypatch.setattr(app._relay, "notify_gate_change", lambda _snapshot: told.append(app._can_caption()))
    try:
        app._on_prism_change(True)
        app._keep_mic_working(98.0)
        told.clear()
        mic.stalled = True
        app._keep_mic_working(100.0)
        app._keep_mic_working(102.0)
        mic.stalled = False
        app._keep_mic_working(104.0)
        app._keep_mic_working(106.0)
        assert told == [False, True]
        told.clear()
        mic.stalled = True
        app._keep_mic_working(200.0)
        start = app._engine.start

        def replug(device_id):
            mic.stalled = False
            start(device_id)

        monkeypatch.setattr(app._engine, "start", replug)
        app._keep_mic_working(206.0)
        assert told == [False, True], "reopened, but the relay still thinks it is failing"
    finally:
        app.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("starts_live", [False, True])
async def test_a_quiet_opening_across_the_edge_of_the_stream_stays_off_it(tmp_path, monkeypatch, starts_live):
    app, _mic = create_app(tmp_path, monkeypatch)
    app._loop = asyncio.get_running_loop()
    sent = []

    async def capture(payload):
        sent.append(payload)
        return True

    monkeypatch.setattr(app._relay, "send_json", capture)
    engine = app._engine
    engine.set_callbacks(app._pipeline.handle_interim, app._pipeline.handle_final)
    engine._vad_factory = lambda: SimpleNamespace(
        reset=lambda: None, speech_probability=lambda frame: 0.9 if frame[0] > 0.1 else 0.4 if frame[0] else 0.0,
    )
    engine._transcribe_locked = lambda *_args, **_kwargs: ("Is this thing on", 0, 0)

    def hear(level):
        engine._enqueue_chunk(np.full(SILERO_WINDOW_SAMPLES, level, dtype=np.float32))

    try:
        app._gate.update_obs(connected=True, streaming=starts_live)
        app._on_prism_change(True)
        for level in (0.0, 0.04, 0.04):
            hear(level)
            await asyncio.sleep(0.032)
        app._gate.update_obs(streaming=not starts_live)
        await asyncio.sleep(0.05)
        for _ in range(8):
            hear(0.2)
            await asyncio.sleep(0.032)
        for _ in range(22):
            hear(0.0)
        await eventually(lambda: any(message["type"] == "final" for message in sent))
        assert next(message for message in sent if message["type"] == "final")["on_stream"] is False
    finally:
        app._loop = None
        app.shutdown()
