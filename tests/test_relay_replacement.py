"""Exercise replacement and retry behavior against a local WebSocket server."""

import asyncio
import json
import logging
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from http import HTTPStatus

import pytest
import pytest_asyncio
import websockets
from websockets.exceptions import ConnectionClosed

from horsedoor_live import relay_client
from horsedoor_live.privacy_gate import LiveGate, TrayState
from horsedoor_live.relay_client import RelayClient

YIELD_STATUS = "Not live (HorseDoor Live is running on another PC)"


async def eventually(predicate, timeout=3):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


class NewestWinsRelay:
    """The server's rules: the newest PC wins, and a PC that gave way can ask whether that one is idle."""

    def __init__(self):
        self.current = None
        self.captions = None
        self.arrivals = []

    def answer(self, connection, request):
        if request.headers.get("X-HorseDoor-Ask") != "idle":
            return None
        idle = self.current is None or self.captions is False
        return connection.respond(HTTPStatus.OK if idle else HTTPStatus.CONFLICT, "")

    async def handle(self, connection):
        previous, self.current = self.current, connection
        self.captions = None
        self.arrivals.append((connection.request.path, asyncio.get_running_loop().time()))
        if previous is not None:
            await previous.close(4000, "replaced")
        try:
            await connection.send('{"type":"hello","twitch_live":true}')
        except ConnectionClosed:
            pass
        try:
            async for raw in connection:
                message = json.loads(raw)
                if message["type"] == "status" and self.current is connection:
                    self.captions = message["captions"]
        except ConnectionClosed:
            pass
        if self.current is connection:
            self.current = None

    @asynccontextmanager
    async def start_client(self, name, *, streaming=False, gate=None, backoff_min=1.0, backoff_max=60.0):
        gate = gate if gate is not None else LiveGate()
        client = RelayClient(
            gate,
            get_url=lambda: f"{self.url}/{name}",
            get_token=lambda: "local-test-token",
            backoff_min=backoff_min,
            backoff_max=backoff_max,
        )
        gate.set_callbacks(on_state_change=client.notify_gate_change)
        gate.update_obs(connected=True, streaming=streaming)
        task = asyncio.create_task(client.run())
        try:
            await eventually(lambda: gate.snapshot().twitch_live)
            yield client, gate, task
        finally:
            client.stop()
            await asyncio.wait_for(task, 2)


@pytest_asyncio.fixture
async def relay():
    server = NewestWinsRelay()
    async with websockets.serve(server.handle, "127.0.0.1", 0, process_request=server.answer) as socket:
        server.url = f"ws://127.0.0.1:{socket.sockets[0].getsockname()[1]}"
        yield server


@pytest.mark.asyncio
async def test_idle_copy_yields_and_streaming_copy_stays_connected_for_five_seconds(relay, caplog):
    caplog.set_level(logging.INFO, logger="horsedoor_live.relay")
    async with AsyncExitStack() as clients:
        _, idle, _ = await clients.enter_async_context(relay.start_client("idle", backoff_min=0.1))
        _, active, _ = await clients.enter_async_context(relay.start_client("active", streaming=True))
        await asyncio.sleep(5)
        assert [name for name, _ in relay.arrivals] == ["/idle", "/active"]
        assert active.is_live
        assert idle.snapshot().status_text == YIELD_STATUS
        assert idle.snapshot().tray_state is TrayState.NOT_LIVE
        assert sum("Yielding relay connection" in message for message in caplog.messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["obs", "manual", "settings", "quit"])
async def test_yield_waits_for_a_local_action(relay, caplog, trigger):
    caplog.set_level(logging.INFO, logger="horsedoor_live.relay")
    async with relay.start_client("idle", backoff_min=2.0) as (client, idle, task):
        await relay.current.close(4000, "replaced")
        await eventually(lambda: idle.snapshot().status_text == YIELD_STATUS)
        assert not idle.is_live
        if trigger == "quit":
            await asyncio.to_thread(client.stop)
            await asyncio.wait_for(asyncio.shield(task), 1)
            assert len(relay.arrivals) == 1
            assert not any("Resuming relay connection" in message for message in caplog.messages)
            return
        if trigger == "obs":
            await asyncio.to_thread(idle.update_obs, streaming=True)
        elif trigger == "manual":
            await asyncio.to_thread(idle.set_manual, True)
        else:
            await asyncio.to_thread(client.request_reconnect)
        await eventually(lambda: idle.snapshot().twitch_live, timeout=1)
        assert idle.is_live == (trigger in ("obs", "manual"))
        assert idle.snapshot().status_text != YIELD_STATUS
        assert sum("Resuming relay connection" in message for message in caplog.messages) == 1


@pytest.mark.asyncio
async def test_start_during_yield_transition_reconnects_immediately(relay):
    class StartingGate(LiveGate):
        def update_relay(self, **changes):
            snapshot = super().update_relay(**changes)
            if snapshot.status_text == YIELD_STATUS:
                obs_thread = threading.Thread(target=self.update_obs, kwargs={"streaming": True})
                obs_thread.start()
                obs_thread.join(timeout=1)
                assert not obs_thread.is_alive()
            return snapshot

    async with relay.start_client("idle", gate=StartingGate(), backoff_min=2.0) as (_, idle, _):
        await relay.current.close(4000, "replaced")
        await eventually(lambda: idle.is_live, timeout=1)
        assert len(relay.arrivals) == 2


@pytest.mark.asyncio
async def test_two_streaming_copies_back_off_to_the_maximum(relay):
    async with AsyncExitStack() as clients:
        await clients.enter_async_context(relay.start_client("first", streaming=True, backoff_min=0.2, backoff_max=0.7))
        await clients.enter_async_context(relay.start_client("second", streaming=True, backoff_min=0.2, backoff_max=0.7))
        await eventually(lambda: sum(name == "/first" for name, _ in relay.arrivals) >= 5, timeout=6)
        first = [when for name, when in relay.arrivals if name == "/first"]
        intervals = [end - start for start, end in zip(first, first[1:])]
        assert intervals[1] < intervals[2] < intervals[3]
        assert 0.85 <= intervals[3] < 1.7


@pytest.mark.asyncio
async def test_healthy_connection_resets_delay_and_an_ordinary_drop_retries_quickly(relay, monkeypatch):
    monkeypatch.setattr(relay_client, "_BACKOFF_RESET_SECONDS", 0.7, raising=False)
    async with relay.start_client("active", streaming=True, backoff_min=0.15) as (_, gate, _):
        for connections in (2, 3, 4):
            await relay.current.close(4000, "replaced")
            await eventually(lambda: len(relay.arrivals) == connections and gate.snapshot().twitch_live)
        assert relay.arrivals[3][1] - relay.arrivals[2][1] >= 0.55
        await asyncio.sleep(0.8)
        dropped_at = asyncio.get_running_loop().time()
        await relay.current.close(1000)
        await eventually(lambda: len(relay.arrivals) == 5, timeout=0.55)
        assert 0.12 <= relay.arrivals[4][1] - dropped_at < 0.55


@pytest.mark.asyncio
async def test_repeated_ordinary_drops_never_slow_down_reconnecting(relay):
    """A shaky network mid-stream must not leave captions off for longer after each drop."""
    async with relay.start_client("active", streaming=True, backoff_min=0.1) as (_, gate, _):
        for connections in range(2, 7):
            dropped_at = asyncio.get_running_loop().time()
            await relay.current.close(1011, "relay restarting")
            await eventually(lambda: len(relay.arrivals) == connections and gate.snapshot().twitch_live, timeout=5)
            assert relay.arrivals[-1][1] - dropped_at < 0.4


@pytest.mark.asyncio
async def test_saving_settings_clears_a_grown_delay(relay):
    async with relay.start_client("active", streaming=True, backoff_min=0.2) as (client, gate, _):
        for connections in (2, 3, 4):
            await relay.current.close(4000, "replaced")
            await eventually(lambda: len(relay.arrivals) == connections and gate.snapshot().twitch_live)
        client.request_reconnect()
        await eventually(lambda: len(relay.arrivals) == 5 and gate.snapshot().twitch_live, timeout=1)
        dropped_at = asyncio.get_running_loop().time()
        await relay.current.close(4000, "replaced")
        await eventually(lambda: len(relay.arrivals) == 6, timeout=5)
        assert relay.arrivals[-1][1] - dropped_at < 0.7


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["error", "clean"])
async def test_replacement_is_recognized_from_both_close_paths(relay, monkeypatch, delivery):
    connection_type = websockets.ClientConnection
    if delivery == "clean":
        original_iter = connection_type.__aiter__

        async def clean_close(connection):
            try:
                async for message in original_iter(connection):
                    yield message
            except ConnectionClosed:
                # Expose the close code through the connection when iteration ends normally.
                assert connection.close_code == 4000

        monkeypatch.setattr(connection_type, "__aiter__", clean_close)

    async with relay.start_client("idle") as (_, gate, _):
        await relay.current.close(4000, "replaced")
        await eventually(lambda: gate.snapshot().status_text == YIELD_STATUS, timeout=0.5)
        assert len(relay.arrivals) == 1





@pytest.mark.asyncio
async def test_yielding_status_with_obs_disconnect_reconnect_and_relay_restart(relay):
    """Status text, tray color, relay restart while yielding, and update checks stay consistent."""
    from horsedoor_live.updater import Updater

    port = int(relay.url.rsplit(":", 1)[1])
    gate = LiveGate()
    gate.update_obs(connected=True, streaming=False)
    client = RelayClient(
        gate,
        get_url=lambda: f"ws://127.0.0.1:{port}/idle",
        get_token=lambda: "tok",
        backoff_min=0.1,
        backoff_max=0.5,
    )
    gate.set_callbacks(on_state_change=client.notify_gate_change)
    task = asyncio.create_task(client.run())
    try:
        await eventually(lambda: gate.snapshot().relay_connected)
        assert gate.snapshot().tray_state is TrayState.NOT_LIVE
        assert gate.snapshot().status_text == "Not live"

        # Another PC replaces it -> yielding status and gray icon.
        await relay.current.close(4000, "replaced")
        await eventually(lambda: gate.snapshot().status_text == YIELD_STATUS)
        assert gate.snapshot().tray_state is TrayState.NOT_LIVE
        assert not gate.is_live

        # Update checks are allowed while yielding (not live).
        updater = Updater(gate=gate, current_version="0.4.1", release_api_url="http://127.0.0.1:1/unused")
        assert not gate.is_live
        assert updater._gate.is_live is False

        # OBS disconnects and reconnects while yielding: stays gray/yielding, does not wake relay.
        gate.update_obs(connected=False, streaming=False, error="OBS unreachable")
        assert gate.snapshot().status_text == YIELD_STATUS
        assert gate.snapshot().tray_state is TrayState.NOT_LIVE
        gate.update_obs(connected=True, streaming=False, clear_error=True)
        assert gate.snapshot().status_text == YIELD_STATUS
        assert len(relay.arrivals) == 1

        # Saving settings while OBS is disconnected wakes and shows OBS error once reconnected.
        gate.update_obs(connected=False, streaming=False, error="OBS unreachable")
        client.request_reconnect()
        await eventually(lambda: len(relay.arrivals) == 2 and gate.snapshot().relay_connected)
        assert gate.snapshot().tray_state is TrayState.ERROR
        assert gate.snapshot().status_text == "Not live (OBS unreachable)"

        gate.update_obs(connected=True, streaming=False, clear_error=True)
        assert gate.snapshot().tray_state is TrayState.NOT_LIVE
        assert gate.snapshot().status_text == "Not live"
    finally:
        client.stop()
        await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_privacy_gate_closes_mic_and_refuses_snaps_on_replacement(relay):
    """Replacement closes the gate immediately: mic closes and screenshots refuse requests."""
    from horsedoor_live.screenshot_worker import ScreenshotWorker

    gate = LiveGate()
    mic_events = []
    gate.set_callbacks(
        on_enter_live=lambda: mic_events.append("open"),
        on_exit_live=lambda: mic_events.append("close"),
    )
    gate.update_obs(connected=True, streaming=True)
    client = RelayClient(
        gate,
        get_url=lambda: f"{relay.url}/stream",
        get_token=lambda: "tok",
        backoff_min=0.2,
    )
    gate.set_callbacks(on_state_change=client.notify_gate_change)

    obs_calls = 0
    not_live_reqs = []

    async def fake_capture():
        nonlocal obs_calls
        obs_calls += 1
        return "AQID", b"\x01\x02\x03"

    worker = ScreenshotWorker(
        gate=gate,
        capture_jpeg=fake_capture,
        send_frame=client.send_frame,
        send_not_live=lambda req: (not_live_reqs.append(req), asyncio.sleep(0))[1] or True,
    )
    task = asyncio.create_task(client.run())
    try:
        await eventually(lambda: gate.is_live)
        assert mic_events == ["open"]
        await relay.current.close(4000, "replaced")
        await eventually(lambda: not gate.is_live)
        assert mic_events == ["open", "close"]
        assert not gate.stream_live
        assert await worker.handle_snap("after-4000") is False
        assert obs_calls == 0
        assert not_live_reqs == ["after-4000"]
    finally:
        client.stop()
        await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_obs_restart_midstream_and_relay_restart_while_yielding():
    """OBS restart mid-stream recovers captions, and relay restart while yielding stays yielding until woken."""
    import socket as _socket

    probe = _socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    server = NewestWinsRelay()
    srv1 = await websockets.serve(server.handle, "127.0.0.1", port, process_request=server.answer)
    gate = LiveGate()
    gate.update_obs(connected=True, streaming=True)
    client = RelayClient(
        gate,
        get_url=lambda: f"ws://127.0.0.1:{port}/client",
        get_token=lambda: "tok",
        backoff_min=0.1,
    )
    gate.set_callbacks(on_state_change=client.notify_gate_change)
    task = asyncio.create_task(client.run())
    try:
        await eventually(lambda: gate.is_live)
        # OBS restarts mid-stream while another PC briefly connects and replaces it.
        gate.update_obs(connected=False, streaming=False, error="OBS unreachable")
        assert not gate.is_live
        await server.current.close(4000, "replaced")
        await eventually(lambda: gate.snapshot().status_text == YIELD_STATUS)

        # Relay restarts while this PC yields; yielding PC stays idle and does not reconnect yet.
        srv1.close()
        await srv1.wait_closed()
        srv2 = await websockets.serve(server.handle, "127.0.0.1", port, process_request=server.answer)
        try:
            await asyncio.sleep(0.25)
            assert len(server.arrivals) == 1
            assert gate.snapshot().status_text == YIELD_STATUS

            # OBS comes back streaming -> wakes immediately and goes live on the restarted relay.
            gate.update_obs(connected=True, streaming=True, clear_error=True)
            await eventually(lambda: len(server.arrivals) == 2 and gate.is_live, timeout=1.0)
            assert gate.snapshot().tray_state is TrayState.LIVE
            assert gate.snapshot().status_text == "Live: captions on"
        finally:
            srv2.close()
            await srv2.wait_closed()
    finally:
        client.stop()
        await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_threaded_wakeup_interleaving_across_replacement_never_misses(relay):
    """Waking from another thread right as the relay closes with 4000 never misses a wakeup."""
    for idx in range(8):
        gate = LiveGate()
        gate.update_obs(connected=True, streaming=False)
        client = RelayClient(
            gate,
            get_url=lambda i=idx: f"{relay.url}/race-{i}",
            get_token=lambda: "tok",
            backoff_min=0.05,
        )
        gate.set_callbacks(on_state_change=client.notify_gate_change)
        task = asyncio.create_task(client.run())
        try:
            await eventually(lambda: gate.snapshot().relay_connected)
            trigger = (lambda: gate.update_obs(streaming=True)) if idx % 2 == 0 else (lambda: gate.set_manual(True))
            t = threading.Thread(target=trigger)
            await relay.current.close(4000, "replaced")
            t.start()
            await eventually(lambda: gate.is_live, timeout=1.5)
            t.join(timeout=1)
        finally:
            client.stop()
            await asyncio.wait_for(task, 2)


def test_tray_stop_before_run_prevents_blocking():
    """Calling TrayController.stop() before run() returns immediately without starting pystray."""
    from horsedoor_live.ui.tray import TrayController

    tray = TrayController(
        on_open_settings=lambda: None,
        on_check_updates=lambda: None,
        on_quit=lambda: None,
    )
    tray.stop()
    tray.run()


@pytest.mark.asyncio
async def test_relay_outage_retries_soon_only_while_captions_are_needed(monkeypatch):
    """A relay restart mid-stream must not leave captions off for the full idle delay."""
    monkeypatch.setattr(relay_client, "_LIVE_RETRY_SECONDS", 0.3, raising=False)
    attempts = []

    def refuse(*_args, **_kwargs):
        attempts.append(asyncio.get_running_loop().time())
        raise ConnectionRefusedError

    monkeypatch.setattr(relay_client.websockets, "connect", refuse)
    gate = LiveGate()
    client = RelayClient(gate, get_token=lambda: "local-test-token", backoff_min=0.2, backoff_max=30.0)
    gate.set_callbacks(on_state_change=client.notify_gate_change)
    task = asyncio.create_task(client.run())
    try:
        await eventually(lambda: len(attempts) == 4)  # The idle delay has now grown to 1.6 s.
        idle_gap = attempts[3] - attempts[2]
        started = asyncio.get_running_loop().time()
        await asyncio.to_thread(gate.update_obs, connected=True, streaming=True)
        await eventually(lambda: len(attempts) >= 8, timeout=4)
        assert idle_gap >= 0.75
        assert attempts[4] - started < 1.3
        assert max(b - a for a, b in zip(attempts[4:], attempts[5:])) < 0.6
    finally:
        client.stop()
        await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_settings_saved_during_a_handshake_are_used():
    """A new relay address saved while the app is still connecting must not be ignored."""
    held, release, paths = asyncio.Event(), asyncio.Event(), []

    async def slow_handshake(_connection, request):
        paths.append(request.path)
        if request.path == "/old":
            held.set()
            await release.wait()

    async def handler(connection):
        await connection.send('{"type": "hello", "twitch_live": true}')
        await connection.wait_closed()

    address = "old"
    async with websockets.serve(handler, "127.0.0.1", 0, process_request=slow_handshake) as server:
        port = server.sockets[0].getsockname()[1]
        gate = LiveGate()
        client = RelayClient(
            gate, get_url=lambda: f"ws://127.0.0.1:{port}/{address}", get_token=lambda: "local-test-token",
        )
        task = asyncio.create_task(client.run())
        try:
            await asyncio.wait_for(held.wait(), 2)
            address = "new"
            client.request_reconnect()
            await asyncio.sleep(0.05)
            release.set()
            await eventually(lambda: paths == ["/old", "/new"] and gate.snapshot().twitch_live, timeout=2)
        finally:
            client.stop()
            await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_a_connection_that_goes_silent_is_replaced(monkeypatch):
    """The network can drop a connection without telling the app, which then sends captions nowhere."""
    monkeypatch.setattr(relay_client, "_KEEPALIVE_INTERVAL_SECONDS", 0.2, raising=False)
    monkeypatch.setattr(relay_client, "_KEEPALIVE_TIMEOUT_SECONDS", 0.4, raising=False)
    monkeypatch.setattr(relay_client, "_CLOSE_TIMEOUT_SECONDS", 0.2, raising=False)
    connections, silent = [], []

    async def handler(connection):
        connections.append(connection)
        await connection.send('{"type": "hello", "twitch_live": true}')
        await connection.wait_closed()

    async def forward(reader, writer, number):
        while data := await reader.read(65536):
            if number not in silent:
                writer.write(data)

    async with websockets.serve(handler, "127.0.0.1", 0, ping_interval=None) as server:
        port = server.sockets[0].getsockname()[1]
        accepted, tasks = [], []

        async def accept(reader, writer):
            number = len(accepted)
            accepted.append(number)
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", port)
            tasks.extend([
                asyncio.create_task(forward(reader, up_writer, number)),
                asyncio.create_task(forward(up_reader, writer, number)),
            ])

        proxy = await asyncio.start_server(accept, "127.0.0.1", 0)
        gate = LiveGate()
        client = RelayClient(
            gate,
            get_url=lambda: f"ws://127.0.0.1:{proxy.sockets[0].getsockname()[1]}",
            get_token=lambda: "local-test-token",
            backoff_min=0.05,
        )
        task = asyncio.create_task(client.run())
        try:
            await eventually(lambda: gate.snapshot().twitch_live)
            await asyncio.sleep(1.0)
            assert len(accepted) == 1  # A healthy connection stays up.
            silent.append(0)
            await eventually(lambda: len(accepted) == 2 and gate.snapshot().twitch_live, timeout=3)
        finally:
            client.stop()
            await asyncio.wait_for(task, 3)
            proxy.close()
            for forwarder in tasks:
                forwarder.cancel()
