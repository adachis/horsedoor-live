"""Captions follow PRISM Live Studio: on while it is open, off when it is closed."""

import asyncio
import logging
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import pytest_asyncio
import websockets

from horsedoor_live import privacy_gate, relay_client
from horsedoor_live.obs_client import ObsClient
from horsedoor_live.privacy_gate import LiveGate, TrayState
from horsedoor_live.streaming_app import PRISM_EXE, PrismWatcher, running_process_names
from test_relay_replacement import YIELD_STATUS, NewestWinsRelay, eventually


def _gate():
    events = []
    gate = LiveGate(on_enter_live=lambda: events.append("enter"), on_exit_live=lambda: events.append("exit"))
    return gate, events


def test_prism_open_turns_captions_on_without_obs_or_twitch():
    gate, events = _gate()
    gate.update_obs(connected=False, streaming=False, error="OBS unreachable")
    gate.update_relay(connected=True, twitch_live=False)
    snap = gate.set_app_open(True)
    assert gate.is_live and events == ["enter"]
    assert snap.app_open and snap.tray_state == TrayState.LIVE
    assert snap.status_text == "Captions on (PRISM is open; OBS unreachable)"
    assert not gate.stream_live, "screenshots still need a real stream"
    snap = gate.set_app_open(False)
    assert not gate.is_live and events == ["enter", "exit"]


def test_captions_stay_on_through_the_whole_stream_and_after_it():
    gate, events = _gate()
    gate.update_relay(connected=True)
    gate.set_app_open(True)
    assert gate.snapshot().status_text == "Captions on (PRISM is open)"
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(twitch_live=True)
    assert gate.snapshot().status_text == "Live: captions on"
    gate.update_relay(twitch_live=False)
    gate.update_obs(connected=False)
    assert gate.is_live and events == ["enter"]


def test_closing_prism_leaves_captions_that_were_turned_on_by_hand():
    gate, events = _gate()
    gate.update_relay(connected=True)
    gate.set_app_open(True)
    gate.set_manual(True)
    gate.set_app_open(False)
    assert gate.is_live and gate.snapshot().status_text == "Captions on (turned on by hand)"
    gate.set_manual(False)
    assert events == ["enter", "exit"]


class _World:
    def __init__(self):
        self.now = 0.0
        self.names = set()
        self.error = None
        self.changes = []
        self.watcher = PrismWatcher(
            self.changes.append, list_names=self._list, open_delay=15.0, clock=lambda: self.now
        )

    def _list(self):
        if self.error is not None:
            raise self.error
        return self.names

    def step(self, seconds=2.0, times=1):
        for _ in range(times):
            self.now += seconds
            self.watcher.poll()


def test_watcher_waits_for_prism_to_finish_loading_then_reports_once():
    w = _World()
    w.step(times=3)
    assert w.changes == []
    w.names = {"explorer.exe", PRISM_EXE}
    w.step(times=7)
    assert w.changes == [], "PRISM is still starting its cameras"
    w.step(times=5)
    assert w.changes == [True]


def test_watcher_ignores_one_missed_reading_but_notices_a_close():
    w = _World()
    w.names = {PRISM_EXE}
    w.step(times=12)
    w.names = set()
    w.step()
    w.names = {PRISM_EXE}
    w.step(times=3)
    assert w.changes == [True]
    w.names = set()
    w.step(times=5)
    assert w.changes == [True, False]


def test_prism_closed_while_still_loading_never_turns_captions_on():
    w = _World()
    w.names = {PRISM_EXE}
    w.step(times=4)
    w.names = set()
    w.step(times=3)
    w.names = {PRISM_EXE}
    w.step(times=6)
    assert w.changes == []
    w.step(times=3)
    assert w.changes == [True]


def test_a_failed_reading_changes_nothing(caplog):
    caplog.set_level(logging.WARNING, logger="horsedoor_live.streaming_app")
    w = _World()
    w.names = {PRISM_EXE}
    w.step(times=12)
    w.error = OSError("snapshot failed")
    w.step(times=10)
    assert w.changes == [True]
    assert len(caplog.messages) == 1, "one warning, not one every two seconds"
    w.error = None
    w.names = set()
    w.step(times=2)
    assert w.changes == [True, False]


@pytest.mark.skipif(os.name != "nt", reason="reads the Windows process list")
def test_real_process_list_finds_a_program_by_name(tmp_path):
    import shutil

    copy = tmp_path / "PRISMLiveStudio.exe"
    shutil.copy(os.path.join(os.environ["SystemRoot"], "System32", "ping.exe"), copy)
    assert PRISM_EXE not in running_process_names()
    proc = subprocess.Popen([str(copy), "-n", "30", "127.0.0.1"], stdout=subprocess.DEVNULL)
    try:
        names = running_process_names()
        assert PRISM_EXE in names and os.path.basename(sys.executable).lower() in names
    finally:
        proc.kill()
        proc.wait()
    assert PRISM_EXE not in running_process_names()


def test_a_minute_of_failed_readings_closes_captions_and_starts_the_wait_over():
    now, names, changes = [0.0], [{PRISM_EXE}], []

    def list_names():
        if names[0] is None:
            raise OSError("process list unavailable")
        return names[0]

    watcher = PrismWatcher(changes.append, list_names=list_names, clock=lambda: now[0])

    def look(until):
        while now[0] < until:
            now[0] += 2
            watcher.poll()

    watcher.poll()
    names[0] = None
    look(62)
    names[0] = {PRISM_EXE}
    look(70)
    assert changes == [], "PRISM may still be loading"
    look(82)
    assert changes == [True]
    names[0] = None
    look(130)
    assert changes == [True]
    look(150)
    assert changes == [True, False]


@pytest.mark.skipif(os.name == "nt", reason="other systems have no PRISM to watch")
def test_process_list_is_empty_off_windows():
    assert running_process_names() == set()


@pytest_asyncio.fixture
async def relay():
    server = NewestWinsRelay()
    async with websockets.serve(server.handle, "127.0.0.1", 0, process_request=server.answer) as socket:
        server.url = f"ws://127.0.0.1:{socket.sockets[0].getsockname()[1]}"
        yield server


@pytest.mark.asyncio
async def test_prism_pc_keeps_the_relay_when_an_idle_pc_starts_up(relay):
    """Turning on the old PC must not take captions away from the PC that is in use."""
    async with relay.start_client("prism", backoff_min=0.05) as (_, prism, _):
        await asyncio.to_thread(prism.set_app_open, True)
        async with relay.start_client("idle", backoff_min=0.05) as (_, idle, _):
            await eventually(lambda: prism.is_live and idle.snapshot().status_text == YIELD_STATUS)
            await asyncio.sleep(0.5)
            assert prism.is_live and not idle.is_live
            assert relay.arrivals[-1][0] == "/prism"


@pytest.mark.asyncio
async def test_two_pcs_with_prism_open_never_interrupt_each_other(relay, monkeypatch):
    monkeypatch.setattr(relay_client, "_ASK_MIN_SECONDS", 0.05)
    monkeypatch.setattr(relay_client, "_ASK_MAX_SECONDS", 0.1)
    async with relay.start_client("a", backoff_min=0.02) as (_, a, _):
        await asyncio.to_thread(a.set_app_open, True)
        async with relay.start_client("b", backoff_min=0.02) as (_, b, _):
            await asyncio.to_thread(b.set_app_open, True)
            await eventually(lambda: YIELD_STATUS in (a.snapshot().status_text, b.snapshot().status_text), timeout=5)
            await eventually(lambda: a.is_live != b.is_live)
            settled = len(relay.arrivals)
            winner, loser = (a, b) if a.is_live else (b, a)
            interruptions = []
            winner.set_callbacks(on_exit_live=lambda: interruptions.append("microphone stop"))
            await asyncio.to_thread(loser.update_obs, connected=False, error="OBS unreachable")
            await asyncio.sleep(0.8)
            assert len(relay.arrivals) == settled and interruptions == [] and winner.is_live
            # PRISM closes on the PC that was captioning, so the other one takes over by itself.
            await asyncio.to_thread(winner.set_app_open, False)
            await eventually(lambda: loser.is_live)


@pytest.mark.asyncio
async def test_opening_prism_wakes_a_pc_that_gave_way(relay):
    async with relay.start_client("idle", backoff_min=2.0) as (_, idle, _):
        await relay.current.close(4000, "replaced")
        await eventually(lambda: idle.snapshot().status_text == YIELD_STATUS)
        await asyncio.to_thread(idle.set_app_open, True)
        await eventually(lambda: idle.is_live, timeout=1)


def test_captions_count_as_on_stream_from_when_they_were_spoken(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(privacy_gate, "time", SimpleNamespace(monotonic=lambda: now[0]))
    gate = LiveGate()
    assert gate.on_stream(99) is None, "PRISM can't say"
    gate.update_obs(connected=True, streaming=False)
    assert gate.on_stream(99) is False
    now[0] = 200.0
    gate.update_obs(streaming=True)
    now[0] = 201.0
    assert gate.on_stream(199.7) is False, "begun before the stream"
    assert gate.on_stream(200.1) is True
    now[0] = 300.0
    gate.update_obs(streaming=False)
    now[0] = 301.0
    assert gate.on_stream(299.8) is True, "closing words"
    assert gate.on_stream(300.15) is False, "begun after the stream"
    assert gate.on_stream(150) is False, "begun before the stream that just ended"
    now[0] = 303.5
    assert gate.on_stream(299.8) is False, "still talking long after the stream"
    gate.update_obs(streaming=True)
    assert gate.on_stream(303.4) is False and gate.on_stream(303.5) is True
    gate.update_obs(connected=False)
    assert gate.on_stream(303.5) is None


def reconnecting_prism(status):
    """A PRISM connection that answers the stream status once, then closes."""

    async def closed():
        return None

    async def nothing(*_args, **_kwargs):
        return True

    async def call(_request):
        return SimpleNamespace(ok=lambda: True, responseData=status)

    def connect(*_args):
        return SimpleNamespace(
            register_event_callback=lambda *_args: None, connect=nothing, wait_until_identified=nothing,
            call=call, disconnect=nothing, recv_task=asyncio.ensure_future(closed()),
        )

    return connect


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, expected",
    [
        ({"outputActive": True, "outputDuration": 60_000}, True),
        ({"outputActive": True, "outputDuration": 500}, False),  # stopped and started again meanwhile
        ({"outputActive": True}, False),
        ({"outputActive": True, "outputDuration": "soon"}, False),
        ({"outputActive": False, "outputDuration": 0}, False),
    ],
)
async def test_reconnecting_to_prism_keeps_when_the_stream_began(status, expected):
    gate = LiveGate()
    gate.update_obs(connected=True, streaming=True)
    gate.update_obs(connected=False, streaming=False)
    client = ObsClient(
        gate, get_url=lambda: "ws://127.0.0.1:1", get_password=lambda: "", ws_factory=reconnecting_prism(status)
    )
    answers = []
    update = gate.update_obs

    def note(**changes):
        update(**changes)
        if changes.get("connected"):
            answers.append(gate.on_stream(time.monotonic() - 5))
            client.stop()

    gate.update_obs = note
    await asyncio.wait_for(client.run(), 5)
    assert answers == [expected]


@pytest.mark.asyncio
async def test_status_tells_the_server_whether_prism_can_answer(relay):
    from horsedoor_live.relay_client import RelayClient

    gate = LiveGate()
    client = RelayClient(gate, get_url=lambda: "", get_token=lambda: "")
    sent = []

    async def capture(payload):
        sent.append(payload)
        return True

    client.send_json = capture
    await client.send_status()
    gate.update_obs(connected=True, streaming=True)
    await client.send_status()
    assert [(p["obs_connected"], p["obs_streaming"]) for p in sent] == [(False, False), (True, True)]


class _Engine:
    def __init__(self):
        self.calls = []

    load_stats = (0.0, 0.0)

    def set_callbacks(self, *_):
        pass

    def start(self, device_id=None):
        self.calls.append(("start", device_id))

    def stop(self):
        self.calls.append(("stop",))


def _app(tmp_path, **settings):
    from horsedoor_live.app import HorseDoorApp
    from horsedoor_live.settings import InMemoryKeyring, SecretStore, Settings, save_settings

    save_settings(Settings(**settings), tmp_path / "settings.json")
    engine = _Engine()
    app = HorseDoorApp(
        base_dir=tmp_path,
        secrets=SecretStore(backend=InMemoryKeyring()),
        speech_engine_factory=lambda _mic: engine,
    )
    app._gate.update_relay(connected=True, twitch_live=False)
    return app, engine


def _save(app, monkeypatch, updated):
    """Press Save in Settings with these values."""
    from horsedoor_live import app as app_module

    monkeypatch.setattr(app_module, "sync_startup_shortcut", lambda *_: None)
    monkeypatch.setattr(app_module, "open_settings_window", lambda *_a, on_save, **_k: on_save(updated))
    app.open_settings()


def test_app_starts_and_stops_the_microphone_with_prism(tmp_path):
    app, engine = _app(tmp_path, mic_device="Mic In (Elgato Wave:3)")
    app._on_prism_change(True)
    assert engine.calls == [("start", "Mic In (Elgato Wave:3)")]
    app._gate.update_obs(connected=False, error="OBS unreachable")
    assert engine.calls[-1][0] == "start"
    app._on_prism_change(False)
    assert engine.calls[-1] == ("stop",) and not app._gate.is_live


def test_captions_off_in_settings_wins_over_prism(tmp_path, monkeypatch):
    from dataclasses import replace

    app, engine = _app(tmp_path, captions_mode="off")
    app._on_prism_change(True)
    assert engine.calls == [] and not app._gate.is_live
    _save(app, monkeypatch, replace(app._settings, captions_mode="large"))
    assert [c[0] for c in engine.calls].count("start") == 1 and app._gate.is_live
    _save(app, monkeypatch, replace(app._settings, captions_mode="off"))
    assert engine.calls[-1] == ("stop",) and not app._gate.is_live


@pytest.mark.asyncio
async def test_running_app_follows_prism(tmp_path, monkeypatch):
    from horsedoor_live import app as app_module

    monkeypatch.setattr(app_module, "PRISM_CHECK_SECONDS", 0.01)
    app, engine = _app(tmp_path)
    names = set()
    app._prism_watcher = PrismWatcher(app._on_prism_change, list_names=lambda: names, open_delay=0.05)
    task = asyncio.create_task(app._prism_loop())
    try:
        names.add(PRISM_EXE)
        await eventually(lambda: app._gate.is_live)
        names.clear()
        await eventually(lambda: not app._gate.is_live)
        assert [c[0] for c in engine.calls] == ["start", "stop"]
    finally:
        app._stop_requested.set()
        await asyncio.wait_for(task, 2)


def test_stream_recording_starts_and_ends_with_the_stream_while_prism_stays_open(tmp_path):
    from types import SimpleNamespace

    app, _ = _app(tmp_path)
    actions = []
    app._overload = SimpleNamespace(start=lambda: actions.append("start"), stop=lambda: actions.append("stop"))
    app._on_prism_change(True)
    assert "start" not in actions
    app._gate.update_obs(connected=True, streaming=True)
    app._gate.update_relay(twitch_live=True)
    assert actions[-1] == "start"
    app._gate.update_obs(streaming=False)
    assert actions[-1] == "stop" and app._gate.is_live


def test_updates_wait_until_prism_is_closed(tmp_path):
    from types import SimpleNamespace

    app, _ = _app(tmp_path)
    checks = []
    app._updater = SimpleNamespace(check_and_install=lambda: checks.append(1))
    app._on_prism_change(True)
    app.trigger_update_check()
    assert checks == []
    app._on_prism_change(False)
    app.trigger_update_check()
    assert checks == [1]


@pytest.mark.asyncio
async def test_yielded_pc_regains_captions_after_closing_and_reopening_prism():
    relay = NewestWinsRelay()
    async with websockets.serve(relay.handle, "127.0.0.1", 0, process_request=relay.answer) as listener:
        relay.url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        async with relay.start_client("a", backoff_min=0.02) as (_, a, _):
            await asyncio.to_thread(a.set_app_open, True)
            async with relay.start_client("b", backoff_min=0.02) as (_, b, _):
                await asyncio.to_thread(b.set_app_open, True)
                await eventually(lambda: YIELD_STATUS in (a.snapshot().status_text, b.snapshot().status_text))
                loser, winner = (a, b) if a.snapshot().status_text == YIELD_STATUS else (b, a)
                await eventually(lambda: winner.is_live)
                before = len(relay.arrivals)

                def reopen_prism():
                    loser.set_app_open(False)
                    loser.set_app_open(True)

                await asyncio.to_thread(reopen_prism)
                try:
                    await eventually(lambda: len(relay.arrivals) > before, timeout=0.6)
                except TimeoutError:
                    pytest.fail(f"PRISM reopened on the yielding PC, but arrivals stayed at {before}")


@pytest.mark.asyncio
async def test_repeated_idle_starts_do_not_take_captions_from_the_prism_pc(monkeypatch):
    monkeypatch.setattr(relay_client, "_ASK_MIN_SECONDS", 0.05)
    relay = NewestWinsRelay()
    async with websockets.serve(relay.handle, "127.0.0.1", 0, process_request=relay.answer) as listener:
        relay.url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        async with relay.start_client("prism", backoff_min=0.1) as (_, active, _):
            await asyncio.to_thread(active.set_app_open, True)
            for start in range(8):
                async with relay.start_client("idle", backoff_min=0.1) as (_, idle, _):
                    await eventually(
                        lambda: active.is_live and idle.snapshot().status_text == YIELD_STATUS,
                    )
                    assert active.is_live, (
                        f"idle startup {start + 1} left the PRISM PC yielding, "
                        f"while the idle PC stayed connected={idle.snapshot().relay_connected}"
                    )
                    await eventually(lambda: idle.snapshot().status_text == YIELD_STATUS)


@pytest.mark.asyncio
async def test_yielded_prism_pc_recovers_when_the_winning_app_quits(monkeypatch):
    monkeypatch.setattr(relay_client, "_ASK_MAX_SECONDS", 0.5)
    relay = NewestWinsRelay()
    async with websockets.serve(relay.handle, "127.0.0.1", 0, process_request=relay.answer) as listener:
        relay.url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        async with relay.start_client("a", backoff_min=0.02) as (client_a, a, task_a):
            await asyncio.to_thread(a.set_app_open, True)
            async with relay.start_client("b", backoff_min=0.02) as (client_b, b, task_b):
                await asyncio.to_thread(b.set_app_open, True)
                await eventually(lambda: YIELD_STATUS in (a.snapshot().status_text, b.snapshot().status_text))
                if a.snapshot().status_text == YIELD_STATUS:
                    loser, client, task = a, client_b, task_b
                else:
                    loser, client, task = b, client_a, task_a
                await eventually(lambda: relay.current is not None)
                client.stop()
                await asyncio.wait_for(task, 2)
                try:
                    await eventually(lambda: loser.is_live, timeout=6)
                except TimeoutError:
                    assert relay.current is not None, "the relay stayed empty while the PRISM PC yielded"
                    raise
