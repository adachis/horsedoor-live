"""OBS WebSocket v5 client with reconnect backoff and program screenshot capture."""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import re
from typing import Callable

import simpleobsws

from .constants import (
    BACKOFF_MAX_SECONDS,
    BACKOFF_MIN_SECONDS,
    DEFAULT_OBS_URL,
    SCREENSHOT_HEIGHT,
    SCREENSHOT_QUALITY,
    SCREENSHOT_WIDTH,
)
from .overload import ObsLoadStats
from .privacy_gate import LiveGate

logger = logging.getLogger("horsedoor_live.obs")

_DATA_URI_PREFIX_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)


def strip_data_uri_prefix(data: str) -> str:
    """Remove any data:image/...;base64, prefix from a screenshot payload."""
    return _DATA_URI_PREFIX_RE.sub("", data.strip(), count=1)


class ObsClient:
    """Maintains an obs-websocket v5 session and updates LiveGate stream state."""

    def __init__(
        self,
        gate: LiveGate,
        get_url: Callable[[], str] | None = None,
        get_password: Callable[[], str] | None = None,
        ws_factory: Callable[[str, str, simpleobsws.IdentificationParameters], simpleobsws.WebSocketClient] | None = None,
        backoff_min: float = BACKOFF_MIN_SECONDS,
        backoff_max: float = BACKOFF_MAX_SECONDS,
    ) -> None:
        self._gate = gate
        self._get_url = get_url or (lambda: DEFAULT_OBS_URL)
        self._get_password = get_password or (lambda: "")
        self._ws_factory = ws_factory or self._default_ws_factory
        self._backoff_min = backoff_min
        self._backoff_max = backoff_max

        self._ws: simpleobsws.WebSocketClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event = asyncio.Event()
        self._reconnect_event = asyncio.Event()
        self._screenshot_lock = asyncio.Lock()
        self._load_tasks: set[asyncio.Task[object]] = set()

    @staticmethod
    def _default_ws_factory(
        url: str,
        password: str,
        params: simpleobsws.IdentificationParameters,
    ) -> simpleobsws.WebSocketClient:
        return simpleobsws.WebSocketClient(url=url, password=password, identification_parameters=params)

    def request_reconnect(self) -> None:
        """Trigger an immediate reconnect (for example after OBS password changes)."""
        loop = self._loop
        if loop is not None and loop.is_running():
            def _wake() -> None:
                self._reconnect_event.set()
                ws = self._ws
                if ws is not None and ws.ws is not None:
                    asyncio.create_task(self._safe_disconnect(ws))

            loop.call_soon_threadsafe(_wake)
        else:
            self._reconnect_event.set()

    def _cancel_load_tasks(self) -> None:
        for task in list(self._load_tasks):
            task.cancel()

    def stop(self) -> None:
        """Signal the connection loop to stop."""
        loop = self._loop
        if loop is not None and loop.is_running():
            def _do_stop() -> None:
                self._stop_event.set()
                self._reconnect_event.set()
                self._cancel_load_tasks()

            loop.call_soon_threadsafe(_do_stop)
        else:
            self._stop_event.set()
            self._reconnect_event.set()

    async def _safe_disconnect(self, ws: simpleobsws.WebSocketClient) -> None:
        self._cancel_load_tasks()
        try:
            await ws.disconnect()
        except Exception:
            pass

    async def _on_stream_state_changed(self, event_data: dict | None) -> None:
        if not isinstance(event_data, dict):
            return
        output_active = bool(event_data.get("outputActive", False))
        logger.info("OBS StreamStateChanged: outputActive=%s", output_active)
        self._gate.update_obs(connected=True, streaming=output_active, clear_error=True)

    async def run(self) -> None:
        """Connect to OBS and keep trying with exponential backoff until stopped."""
        self._loop = asyncio.get_running_loop()
        delay = self._backoff_min
        while not self._stop_event.is_set():
            self._reconnect_event.clear()
            url = self._get_url()
            password = self._get_password()
            params = simpleobsws.IdentificationParameters(ignoreNonFatalRequestChecks=False)
            ws = self._ws_factory(url, password, params)
            ws.register_event_callback(self._on_stream_state_changed, "StreamStateChanged")
            self._ws = ws

            try:
                await ws.connect()
                identified = await ws.wait_until_identified(timeout=10)
                if not identified:
                    logger.warning("OBS authentication or identify failed")
                    self._gate.update_obs(connected=False, streaming=False, error="OBS auth failed")
                else:
                    delay = self._backoff_min
                    resp = await ws.call(simpleobsws.Request("GetStreamStatus"))
                    status = resp.responseData if resp.ok() and resp.responseData else {}
                    output_active = bool(status.get("outputActive", False))
                    duration_ms = status.get("outputDuration")
                    if type(duration_ms) not in (int, float) or not duration_ms >= 0:
                        duration_ms = 0
                    logger.info("OBS connected (outputActive=%s)", output_active)
                    self._gate.update_obs(
                        connected=True, streaming=output_active, clear_error=True, streaming_for=duration_ms / 1000
                    )

                    if ws.recv_task is not None:
                        stop_wait = asyncio.create_task(self._stop_event.wait())
                        reconn_wait = asyncio.create_task(self._reconnect_event.wait())
                        done, pending = await asyncio.wait(
                            {ws.recv_task, stop_wait, reconn_wait},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        if ws.recv_task in done:
                            logger.info("OBS connection closed")
            except asyncio.CancelledError:
                await self._safe_disconnect(ws)
                raise
            except Exception as exc:
                logger.warning("OBS unreachable (%s)", type(exc).__name__)
                self._gate.update_obs(connected=False, streaming=False, error="OBS unreachable")
            finally:
                await self._safe_disconnect(ws)
                self._ws = None
                self._gate.update_obs(connected=False, streaming=False)

            if self._stop_event.is_set():
                break
            if self._reconnect_event.is_set():
                delay = self._backoff_min
                continue

            try:
                await asyncio.wait_for(self._reconnect_event.wait(), timeout=delay)
                delay = self._backoff_min
            except asyncio.TimeoutError:
                delay = min(self._backoff_max, delay * 2)

    async def get_load_stats(self) -> ObsLoadStats | None:
        """Read whichever load fields the connected OBS server exposes."""
        ws = self._ws
        if ws is None or not ws.is_identified():
            return None

        task = asyncio.current_task()
        if task is not None:
            self._load_tasks.add(task)
        try:
            async def read(name: str) -> dict:
                try:
                    response = await ws.call(simpleobsws.Request(name))
                    if response.ok() and isinstance(response.responseData, dict):
                        return response.responseData
                except Exception:
                    pass
                return {}

            def count(data: dict, field: str) -> int | None:
                value = data.get(field)
                if type(value) is int and value >= 0:
                    return value
                if type(value) is float and value >= 0 and value.is_integer():
                    return int(value)
                return None

            stats, stream = await asyncio.gather(read("GetStats"), read("GetStreamStatus"))
            if ws is not self._ws or not (stats or stream):
                return None
            congestion = stream.get("outputCongestion")
            if type(congestion) not in (int, float) or congestion < 0 or not math.isfinite(congestion):
                congestion = None
            reconnecting = stream.get("outputReconnecting")
            load = ObsLoadStats(
                render=(count(stats, "renderSkippedFrames"), count(stats, "renderTotalFrames")),
                encode=(count(stats, "outputSkippedFrames"), count(stats, "outputTotalFrames")),
                stream=(count(stream, "outputSkippedFrames"), count(stream, "outputTotalFrames")),
                congestion=congestion,
                reconnecting=reconnecting is True,
                duration_ms=count(stream, "outputDuration"),
            )
            fields = (*load.render, *load.encode, *load.stream, congestion, load.duration_ms)
            return load if any(value is not None for value in fields) or type(reconnecting) is bool else None
        finally:
            if task is not None:
                self._load_tasks.discard(task)

    async def capture_program_jpeg(
        self,
        *,
        width: int = SCREENSHOT_WIDTH,
        height: int = SCREENSHOT_HEIGHT,
        quality: int = SCREENSHOT_QUALITY,
    ) -> tuple[str, bytes]:
        """Take a JPEG screenshot of the current OBS program scene."""
        ws = self._ws
        if ws is None or not ws.is_identified():
            raise RuntimeError("OBS not connected")

        async with self._screenshot_lock:
            scene_resp = await ws.call(simpleobsws.Request("GetCurrentProgramScene"))
            if not scene_resp.ok() or not scene_resp.responseData:
                raise RuntimeError("GetCurrentProgramScene failed")

            scene_name = (
                scene_resp.responseData.get("currentProgramSceneName")
                or scene_resp.responseData.get("sceneName")
            )
            if not scene_name:
                raise RuntimeError("OBS returned empty program scene name")

            shot_resp = await ws.call(
                simpleobsws.Request(
                    "GetSourceScreenshot",
                    {
                        "sourceName": scene_name,
                        "imageFormat": "jpeg",
                        "imageWidth": width,
                        "imageHeight": height,
                        "imageCompressionQuality": quality,
                    },
                )
            )
            if not shot_resp.ok() or not shot_resp.responseData:
                raise RuntimeError("GetSourceScreenshot failed")

            image_data = shot_resp.responseData.get("imageData", "")
            if not isinstance(image_data, str) or not image_data:
                raise RuntimeError("OBS returned empty screenshot data")

            clean_b64 = strip_data_uri_prefix(image_data)
            raw_bytes = base64.b64decode(clean_b64, validate=True)
            return clean_b64, raw_bytes
