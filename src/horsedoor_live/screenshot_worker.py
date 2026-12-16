"""Periodic and on-demand OBS program screenshot worker gated by LiveGate."""

from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime, timezone
from typing import Awaitable, Callable

from .constants import (
    FULL_SCREENSHOT_HEIGHT,
    FULL_SCREENSHOT_QUALITY,
    FULL_SCREENSHOT_WIDTH,
    SCREENSHOT_INTERVAL_SECONDS,
)
from .privacy_gate import LiveGate

logger = logging.getLogger("horsedoor_live.screenshots")


def _accepts_size_kwargs(fn: Callable[..., Awaitable[tuple[str, bytes]]]) -> bool:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return {"width", "height", "quality"}.issubset(params.keys())


class ScreenshotWorker:
    """Captures OBS program screenshots every 6s while live and on snap requests."""

    def __init__(
        self,
        gate: LiveGate,
        capture_jpeg: Callable[..., Awaitable[tuple[str, bytes]]],
        send_frame: Callable[[str, str, str | None], Awaitable[bool]],
        send_not_live: Callable[[str | None], Awaitable[bool]],
        interval_seconds: float = SCREENSHOT_INTERVAL_SECONDS,
    ) -> None:
        self._gate = gate
        self._capture_jpeg = capture_jpeg
        self._capture_accepts_size = _accepts_size_kwargs(capture_jpeg)
        self._send_frame = send_frame
        self._send_not_live = send_not_live
        self._interval_seconds = interval_seconds

        self._last_frame_bytes: bytes | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._frames_sent = 0
        self._frames_skipped_dup = 0

    @property
    def frames_sent(self) -> int:
        return self._frames_sent

    @property
    def frames_skipped_dup(self) -> int:
        return self._frames_skipped_dup

    def reset_dedup(self) -> None:
        self._last_frame_bytes = None

    def wake(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._wake_event.set)
        else:
            self._wake_event.set()

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._stop_event.set)
            loop.call_soon_threadsafe(self._wake_event.set)
        else:
            self._stop_event.set()
            self._wake_event.set()

    async def handle_snap(self, req: str | None, size: str | None = None) -> bool:
        """Answer a relay snap request immediately if live, or return not_live."""
        if not self._gate.stream_live:
            logger.info("Refused snap request while not live")
            await self._send_not_live(req)
            return False

        is_full = size == "full"
        try:
            if is_full and self._capture_accepts_size:
                jpeg_b64, raw_bytes = await self._capture_jpeg(
                    width=FULL_SCREENSHOT_WIDTH,
                    height=FULL_SCREENSHOT_HEIGHT,
                    quality=FULL_SCREENSHOT_QUALITY,
                )
            else:
                jpeg_b64, raw_bytes = await self._capture_jpeg()
        except Exception as exc:
            logger.warning("Snap screenshot failed (%s)", type(exc).__name__)
            return False

        if not self._gate.stream_live:
            await self._send_not_live(req)
            return False

        if not is_full:
            self._last_frame_bytes = raw_bytes
        taken_at = datetime.now(timezone.utc).isoformat()
        ok = await self._send_frame(jpeg_b64, taken_at, req)
        if ok:
            self._frames_sent += 1
        return ok

    async def run_once(self) -> bool:
        """Capture one scheduled screenshot if live, skipping identical frames."""
        if not self._gate.stream_live:
            return False

        try:
            jpeg_b64, raw_bytes = await self._capture_jpeg()
        except Exception as exc:
            logger.warning("Scheduled screenshot failed (%s)", type(exc).__name__)
            return False

        if not self._gate.stream_live:
            return False

        if self._last_frame_bytes == raw_bytes:
            self._frames_skipped_dup += 1
            return False

        self._last_frame_bytes = raw_bytes
        taken_at = datetime.now(timezone.utc).isoformat()
        ok = await self._send_frame(jpeg_b64, taken_at, None)
        if ok:
            self._frames_sent += 1
        return ok

    async def run(self) -> None:
        """Run periodic screenshots every 6s whenever the gate is live."""
        self._loop = asyncio.get_running_loop()
        while not self._stop_event.is_set():
            self._wake_event.clear()
            if not self._gate.stream_live:
                self._last_frame_bytes = None
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue

            await self.run_once()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=self._interval_seconds)
            except asyncio.TimeoutError:
                pass
