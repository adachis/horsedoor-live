"""Relay WebSocket client for ingesting captions, status, and screenshots."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from typing import Any, Awaitable, Callable

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from . import __version__
from .constants import (
    BACKOFF_MAX_SECONDS,
    BACKOFF_MIN_SECONDS,
    DEFAULT_RELAY_URL,
    RELAY_PING_INTERVAL_SECONDS,
    STATUS_HEARTBEAT_SECONDS,
)
from .privacy_gate import GateSnapshot, LiveGate

logger = logging.getLogger("horsedoor_live.relay")

_REPLACED_CLOSE_CODE = 4000
_BACKOFF_RESET_SECONDS = 60.0
_LIVE_RETRY_SECONDS = 5.0
_ASK_MIN_SECONDS = 1.0
_ASK_MAX_SECONDS = 30.0
# A dropped network path can leave a connection that looks open, and captions sent into it are lost.
# The timeout leaves room for a PC that stalls for a few seconds while a game loads.
_KEEPALIVE_INTERVAL_SECONDS = 5.0
_KEEPALIVE_TIMEOUT_SECONDS = 10.0
_CLOSE_TIMEOUT_SECONDS = 2.0


class RelayClient:
    """Connects to the HorseDoor relay /ingest endpoint with exponential backoff."""

    def __init__(
        self,
        gate: LiveGate,
        get_url: Callable[[], str] | None = None,
        get_token: Callable[[], str] | None = None,
        app_version: str = __version__,
        on_snap: Callable[..., Awaitable[Any]] | None = None,
        on_room: Callable[[str], None] | None = None,
        can_caption: Callable[[], bool] | None = None,
        status_interval: float = STATUS_HEARTBEAT_SECONDS,
        ping_interval: float = RELAY_PING_INTERVAL_SECONDS,
        backoff_min: float = BACKOFF_MIN_SECONDS,
        backoff_max: float = BACKOFF_MAX_SECONDS,
    ) -> None:
        self._gate = gate
        self._get_url = get_url or (lambda: DEFAULT_RELAY_URL)
        self._get_token = get_token or (lambda: "")
        self._app_version = app_version
        self._on_snap = on_snap
        self._on_room = on_room
        self._can_caption = can_caption or (lambda: True)
        self._status_interval = status_interval
        self._ping_interval = ping_interval
        self._backoff_min = backoff_min
        self._backoff_max = backoff_max

        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._reconnect_event = asyncio.Event()
        self._yielding = False
        self._app_was_open = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._room: str | None = None

    @property
    def room(self) -> str | None:
        return self._room

    def set_snap_handler(self, handler: Callable[..., Awaitable[Any]]) -> None:
        self._on_snap = handler

    def set_room_handler(self, handler: Callable[[str], None]) -> None:
        self._on_room = handler

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            def _do_stop() -> None:
                self._stop_event.set()
                self._reconnect_event.set()
                ws = self._ws
                if ws is not None:
                    asyncio.create_task(ws.close())

            loop.call_soon_threadsafe(_do_stop)
        else:
            self._stop_event.set()
            self._reconnect_event.set()

    def request_reconnect(self) -> None:
        """Reconnect immediately (for example after the relay token or URL changes)."""
        loop = self._loop
        if loop is not None and loop.is_running():
            def _do_reconnect() -> None:
                self._reconnect_event.set()
                ws = self._ws
                if ws is not None:
                    asyncio.create_task(ws.close())

            loop.call_soon_threadsafe(_do_reconnect)
        else:
            self._reconnect_event.set()

    def notify_gate_change(self, snapshot: GateSnapshot) -> None:
        """Send an immediate status update or wake a connection that yielded."""
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._on_gate_change, snapshot)

    def _on_gate_change(self, snapshot: GateSnapshot) -> None:
        if self._yielding:
            if self._should_resume(snapshot):
                self._reconnect_event.set()
        elif self._ws is not None:
            asyncio.create_task(self.send_status())

    def _should_resume(self, snapshot: GateSnapshot) -> bool:
        """After giving way, take the relay back only for a stream, a click, or PRISM being opened."""
        opened = snapshot.app_open and not self._app_was_open
        self._app_was_open = snapshot.app_open
        return snapshot.obs_streaming or snapshot.manual or opened

    async def _wait_while_replaced(self, snapshot: GateSnapshot) -> None:
        self._app_was_open = snapshot.app_open
        self._yielding = True
        try:
            logger.info("Yielding relay connection to another PC")
            self._gate.update_relay(yielding=True)
            # Observe a local start that raced the disconnect, even if its callback ran earlier.
            if not self._should_resume(self._gate.snapshot()):
                await self._wait_for_a_reason_to_resume()
        finally:
            self._yielding = False
            self._gate.update_relay(yielding=False)
        if not self._stop_event.is_set():
            logger.info("Resuming relay connection after yielding")

    async def _wait_for_a_reason_to_resume(self) -> None:
        """Wait for something to happen here, or, with PRISM open, for the other PC to stop captioning."""
        delay = _ASK_MIN_SECONDS
        while True:
            try:
                await asyncio.wait_for(self._reconnect_event.wait(), timeout=delay)
                return
            except asyncio.TimeoutError:
                pass
            if not self._gate.snapshot().app_open:
                continue
            delay = min(_ASK_MAX_SECONDS, delay * 2)
            asking = asyncio.create_task(self._other_pc_is_idle())
            acting = asyncio.create_task(self._reconnect_event.wait())
            try:
                await asyncio.wait({asking, acting}, return_when=asyncio.FIRST_COMPLETED)
                if self._reconnect_event.is_set() or (asking.done() and asking.result()):
                    return
            finally:
                asking.cancel()
                acting.cancel()

    async def _other_pc_is_idle(self) -> bool:
        """Ask the relay whether the PC that took over is captioning.  This never disturbs that PC."""
        try:
            async with websockets.connect(
                self._get_url(),
                additional_headers={"Authorization": f"Bearer {self._get_token()}", "X-HorseDoor-Ask": "idle"},
                close_timeout=_CLOSE_TIMEOUT_SECONDS,
            ):
                return False
        except InvalidStatus as exc:
            return getattr(exc.response, "status_code", None) == 200
        except Exception:
            return False

    async def _wait_to_retry(self, delay: float, *, sooner_when_live: bool) -> bool:
        """Wait before reconnecting.  Returns True when something asked to reconnect now."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        while True:
            limit = delay
            if sooner_when_live:
                snapshot = self._gate.snapshot()
                if snapshot.wants_relay:
                    limit = min(delay, _LIVE_RETRY_SECONDS)
            remaining = limit - (loop.time() - started)
            if remaining <= 0:
                return False
            try:
                # Look again every second, because a stream can start during a long wait.
                await asyncio.wait_for(self._reconnect_event.wait(), timeout=min(remaining, 1.0))
                return True
            except asyncio.TimeoutError:
                pass

    async def send_json(self, payload: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None:
            return False
        encoded = json.dumps(payload, separators=(",", ":"))
        try:
            async with self._send_lock:
                if self._ws is not ws:
                    return False
                await ws.send(encoded)
            return True
        except Exception:
            return False

    async def send_status(self) -> bool:
        snap = self._gate.snapshot()
        return await self.send_json(
            {
                "type": "status",
                "obs_connected": snap.obs_connected,
                "obs_streaming": snap.obs_streaming,
                "twitch_live": snap.twitch_live,
                "captions": snap.wants_relay and self._can_caption(),
                "app_version": self._app_version,
            }
        )

    async def send_interim(
        self, utterance_id: int, text: str, *, age: float = 0.0, on_stream: bool | None = None
    ) -> bool:
        return await self._send_caption("interim", utterance_id, text, age, on_stream)

    async def send_final(
        self, utterance_id: int, text: str, *, age: float = 0.0, on_stream: bool | None = None
    ) -> bool:
        return await self._send_caption("final", utterance_id, text, age, on_stream)

    async def _send_caption(self, kind: str, utterance_id: int, text: str, age: float, on_stream: bool | None) -> bool:
        # When PRISM can't say whether the words were on stream, the server works it out from their age.
        return await self.send_json(
            {"type": kind, "id": utterance_id, "text": text, "age_ms": round(age * 1000), "on_stream": on_stream}
        )

    async def send_frame(self, jpeg_b64: str, taken_at: str, req: str | None = None) -> bool:
        payload: dict[str, Any] = {
            "type": "frame",
            "jpeg_b64": jpeg_b64,
            "taken_at": taken_at,
        }
        if req is not None:
            payload["req"] = req
        return await self.send_json(payload)

    async def send_not_live_error(self, req: str | None) -> bool:
        payload: dict[str, Any] = {"type": "error", "error": "not_live"}
        if req is not None:
            payload["req"] = req
        return await self.send_json(payload)

    async def _heartbeat_loop(self) -> None:
        last_ping = 0.0
        loop = asyncio.get_running_loop()
        while not self._stop_event.is_set() and self._ws is not None:
            await asyncio.sleep(self._status_interval)
            if self._ws is None:
                break
            await self.send_status()
            now = loop.time()
            if now - last_ping >= self._ping_interval:
                last_ping = now
                await self.send_json({"type": "ping"})

    async def _handle_message(self, raw: str | bytes) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return

        msg_type = msg.get("type")
        if msg_type == "hello":
            twitch_live = bool(msg.get("twitch_live", False))
            room = msg.get("room")
            if isinstance(room, str) and room:
                self._room = room
                if self._on_room is not None:
                    self._on_room(room)
            logger.info("Relay hello received (twitch_live=%s)", twitch_live)
            self._gate.update_relay(connected=True, twitch_live=twitch_live, clear_error=True)
        elif msg_type == "twitch":
            twitch_live = bool(msg.get("live", False))
            logger.info("Relay twitch state changed (live=%s)", twitch_live)
            self._gate.update_relay(connected=True, twitch_live=twitch_live, clear_error=True)
        elif msg_type == "snap":
            req = msg.get("req")
            req_id = req if isinstance(req, str) else None
            size = msg.get("size")
            size_val = size if isinstance(size, str) else None
            if self._on_snap is not None:
                params = inspect.signature(self._on_snap).parameters
                accepts_size = len(params) >= 2 or any(
                    p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    for p in params.values()
                )
                if accepts_size:
                    asyncio.create_task(self._on_snap(req_id, size_val))
                else:
                    asyncio.create_task(self._on_snap(req_id))
        elif msg_type == "pong":
            return
        elif msg_type == "error":
            err_code = msg.get("error", "unknown")
            logger.warning("Relay returned error=%s", err_code)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        delay = self._backoff_min

        while not self._stop_event.is_set():
            self._reconnect_event.clear()
            token = self._get_token()
            url = self._get_url()

            if not token:
                self._gate.update_relay(connected=False, twitch_live=False, error="Relay token missing")
                try:
                    await asyncio.wait_for(self._reconnect_event.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
                continue

            headers = {"Authorization": f"Bearer {token}"}
            heartbeat_task: asyncio.Task[None] | None = None
            connected_at: float | None = None
            replaced = False
            rejected = False

            try:
                async with websockets.connect(
                    url,
                    additional_headers=headers,
                    ping_interval=_KEEPALIVE_INTERVAL_SECONDS,
                    ping_timeout=_KEEPALIVE_TIMEOUT_SECONDS,
                    close_timeout=_CLOSE_TIMEOUT_SECONDS,
                ) as ws:
                    if self._reconnect_event.is_set():
                        # Settings were saved, or the app is quitting, while this was connecting.
                        delay = self._backoff_min
                        continue
                    connected_at = self._loop.time()
                    self._ws = ws
                    logger.info("Relay connected")
                    self._gate.update_relay(connected=True, clear_error=True)
                    await self.send_status()
                    heartbeat_task = asyncio.create_task(self._heartbeat_loop())

                    async for message in ws:
                        if self._stop_event.is_set():
                            break
                        await self._handle_message(message)
                    replaced = ws.close_code == _REPLACED_CLOSE_CODE
            except asyncio.CancelledError:
                raise
            except InvalidStatus as exc:
                status_code = getattr(exc.response, "status_code", None)
                if status_code == 401:
                    rejected = True
                    logger.warning("Relay rejected token with HTTP 401")
                    self._gate.update_relay(connected=False, twitch_live=False, error="Invalid relay token")
                else:
                    logger.warning("Relay HTTP error status=%s", status_code)
                    self._gate.update_relay(connected=False, twitch_live=False, error="Relay unavailable")
            except Exception as exc:
                replaced = (
                    isinstance(exc, ConnectionClosed)
                    and exc.rcvd is not None
                    and exc.rcvd.code == _REPLACED_CLOSE_CODE
                )
                if not replaced:
                    logger.warning("Relay disconnected (%s)", type(exc).__name__)
                    self._gate.update_relay(connected=False, twitch_live=False, error="Relay unreachable")
            finally:
                # Only a connection that keeps getting replaced slows down.  An ordinary drop retries
                # quickly every time, because captions are off until the relay is back.
                if connected_at is not None and (
                    not replaced or self._loop.time() - connected_at >= _BACKOFF_RESET_SECONDS
                ):
                    delay = self._backoff_min
                if heartbeat_task is not None:
                    heartbeat_task.cancel()
                    try:
                        await heartbeat_task
                    except asyncio.CancelledError:
                        pass
                self._ws = None
                self._gate.update_relay(connected=False, twitch_live=False)

            if self._stop_event.is_set():
                break
            if self._reconnect_event.is_set():
                delay = self._backoff_min
                continue

            if replaced:
                snapshot = self._gate.snapshot()
                if not (snapshot.obs_streaming or snapshot.manual):
                    await self._wait_while_replaced(snapshot)
                    delay = self._backoff_min
                    continue

            if await self._wait_to_retry(delay, sooner_when_live=not (replaced or rejected)):
                delay = self._backoff_min
            else:
                delay = min(self._backoff_max, delay * 2)
