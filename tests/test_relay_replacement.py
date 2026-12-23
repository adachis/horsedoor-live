"""Exercise replacement and retry behavior against a local WebSocket server."""

import asyncio
import logging
import threading
from contextlib import AsyncExitStack, asynccontextmanager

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
    def __init__(self):
        self.current = None
        self.arrivals = []

    async def handle(self, connection):
        previous, self.current = self.current, connection
        self.arrivals.append((connection.request.path, asyncio.get_running_loop().time()))
        if previous is not None:
            await previous.close(4000, "replaced")
        try:
            await connection.send('{"type":"hello","twitch_live":true}')
        except ConnectionClosed:
            pass
        await connection.wait_closed()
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
    async with websockets.serve(server.handle, "127.0.0.1", 0) as socket:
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
