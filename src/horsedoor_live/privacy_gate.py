"""Strict live-gate state machine and privacy enforcement.

Captions follow PRISM: while it is open and the relay is connected, the microphone
is open.  They don't wait for OBS or Twitch, because either one can be unreachable
in the middle of a stream.

Screenshots are stricter.  They need a real stream: BOTH OBS reporting active
streaming AND the relay confirming that Twitch is live.  A real stream also turns
captions on by itself, for anyone who streams without PRISM.

The streamer can also turn captions on by hand from the tray.  That opens the
microphone only, lasts until it is turned off or the app quits, and is never saved.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .constants import CLOSING_WORDS_SECONDS

logger = logging.getLogger("horsedoor_live.gate")


class TrayState(str, Enum):
    """Visual tray icon states."""

    NOT_LIVE = "gray"
    LIVE = "red"
    ERROR = "yellow"


@dataclass(frozen=True)
class GateSnapshot:
    """Point-in-time view of gate inputs, live state, and tray appearance."""

    obs_connected: bool
    obs_streaming: bool
    relay_connected: bool
    twitch_live: bool
    is_live: bool
    stream_live: bool
    manual: bool
    app_open: bool
    tray_state: TrayState
    status_text: str
    error_reason: str | None

    @property
    def wants_relay(self) -> bool:
        """True while something on this PC needs the relay connection."""
        return self.obs_streaming or self.manual or self.app_open


class LiveGate:
    """Coordinates OBS and Twitch state to gate microphone and screenshot access."""

    def __init__(
        self,
        on_enter_live: Callable[[], None] | None = None,
        on_exit_live: Callable[[], None] | None = None,
        on_state_change: Callable[[GateSnapshot], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._obs_connected = False
        self._obs_streaming = False
        self._obs_error: str | None = None
        self._relay_connected = False
        self._relay_error: str | None = None
        self._relay_yielding = False
        self._twitch_live = False
        self._manual = False
        self._app_open = False
        self._closed = False
        self._stream_began_at: float | None = None
        self._stream_ended_at: float | None = None
        self._was_live = False
        self._last_live_exit_monotonic: float | None = None
        self._on_enter_live = on_enter_live
        self._on_exit_live = on_exit_live
        self._on_state_change = on_state_change

    def set_callbacks(
        self,
        on_enter_live: Callable[[], None] | None = None,
        on_exit_live: Callable[[], None] | None = None,
        on_state_change: Callable[[GateSnapshot], None] | None = None,
    ) -> None:
        """Attach or replace lifecycle callbacks."""
        with self._lock:
            if on_enter_live is not None:
                self._on_enter_live = on_enter_live
            if on_exit_live is not None:
                self._on_exit_live = on_exit_live
            if on_state_change is not None:
                self._on_state_change = on_state_change

    @property
    def is_live(self) -> bool:
        with self._lock:
            return self._compute_is_live_locked()

    @property
    def stream_live(self) -> bool:
        """True only while OBS streams and Twitch is live.  Screenshots require this."""
        with self._lock:
            return self._compute_stream_live_locked()

    @property
    def manual(self) -> bool:
        with self._lock:
            return self._manual

    def set_manual(self, on: bool) -> GateSnapshot:
        """Turn manual captions on or off (microphone only, never screenshots)."""
        with self._lock:
            self._manual = bool(on)
            logger.info("Manual captions %s", "on" if self._manual else "off")
            return self._apply_transition_locked()

    def set_app_open(self, is_open: bool) -> GateSnapshot:
        """Captions follow PRISM: on while it is open (microphone only, never screenshots)."""
        with self._lock:
            self._app_open = bool(is_open)
            return self._apply_transition_locked()

    def on_stream(self, began_at: float, quiet_opening: float = 0.0) -> bool | None:
        """Whether words that began to be spoken then were on stream.  None when PRISM can't say.

        Words are transcribed after they're spoken, so ones begun before the stream stay off it, and
        closing words get a moment to arrive.  A quiet opening is sound just before them that may
        already have been speech.
        """
        with self._lock:
            if not self._obs_connected:
                return None
            if self._stream_began_at is None or began_at - quiet_opening < self._stream_began_at:
                return False
            if self._stream_ended_at is None:
                return True
            return (
                began_at < self._stream_ended_at
                and time.monotonic() - self._stream_ended_at < CLOSING_WORDS_SECONDS
            )

    def exclusive(self) -> threading.RLock:
        """Hold off every change that starts or stops captions, as in `with gate.exclusive():`."""
        return self._lock

    def run_if_live(self, action: Callable[[], None]) -> bool:
        """Run something that opens the microphone, unless captions have turned off in the meantime."""
        with self._lock:
            if not self._compute_is_live_locked():
                return False
            action()
            return True

    def close(self) -> None:
        """Turn everything off for good, because the app is quitting."""
        with self._lock:
            self._closed = True
            self._apply_transition_locked()

    @property
    def obs_streaming(self) -> bool:
        with self._lock:
            return self._obs_connected and self._obs_streaming

    @property
    def twitch_live(self) -> bool:
        with self._lock:
            return self._relay_connected and self._twitch_live

    def snapshot(self) -> GateSnapshot:
        with self._lock:
            return self._build_snapshot_locked()

    def update_obs(
        self,
        *,
        connected: bool | None = None,
        streaming: bool | None = None,
        error: str | None = None,
        clear_error: bool = False,
        streaming_for: float = 0.0,
    ) -> GateSnapshot:
        """Update OBS connection/streaming state and apply any live-gate transition.

        `streaming_for` is how many seconds a stream found already running has been on.
        """
        with self._lock:
            was_streaming = self._obs_connected and self._obs_streaming
            if connected is not None:
                self._obs_connected = connected
                if not connected:
                    self._obs_streaming = False
            if streaming is not None:
                self._obs_streaming = bool(streaming) and self._obs_connected
            is_streaming = self._obs_connected and self._obs_streaming
            if is_streaming and not was_streaming:
                self._stream_began_at, self._stream_ended_at = time.monotonic() - streaming_for, None
            elif was_streaming and not is_streaming:
                self._stream_ended_at = time.monotonic()
            if clear_error:
                self._obs_error = None
            elif error is not None:
                self._obs_error = error
            return self._apply_transition_locked()

    def update_relay(
        self,
        *,
        connected: bool | None = None,
        twitch_live: bool | None = None,
        error: str | None = None,
        clear_error: bool = False,
        yielding: bool | None = None,
    ) -> GateSnapshot:
        """Update the relay state and apply any live-gate transition."""
        with self._lock:
            if connected is not None:
                self._relay_connected = connected
                if not connected:
                    self._twitch_live = False
            if twitch_live is not None:
                self._twitch_live = bool(twitch_live) and self._relay_connected
            if yielding is not None:
                self._relay_yielding = yielding
            if clear_error:
                self._relay_error = None
            elif error is not None:
                self._relay_error = error
            return self._apply_transition_locked()

    def _compute_is_live_locked(self) -> bool:
        return self._compute_stream_live_locked() or (
            not self._closed and self._relay_connected and (self._manual or self._app_open)
        )

    def _compute_stream_live_locked(self) -> bool:
        return (
            not self._closed
            and self._obs_connected
            and self._obs_streaming
            and self._relay_connected
            and self._twitch_live
        )

    def _build_snapshot_locked(self) -> GateSnapshot:
        is_live = self._compute_is_live_locked()
        stream_live = self._compute_stream_live_locked()
        error_reason = self._relay_error or self._obs_error
        if stream_live:
            tray_state = TrayState.LIVE
            status_text = "Live: captions on"
        elif is_live:
            tray_state = TrayState.LIVE
            if self._manual:
                status_text = "Captions on (turned on by hand)"
            elif self._obs_error is not None:
                status_text = f"Captions on (PRISM is open; {self._obs_error})"
            else:
                status_text = "Captions on (PRISM is open)"
        elif self._relay_yielding:
            tray_state = TrayState.NOT_LIVE
            status_text = "Not live (HorseDoor Live is running on another PC)"
        elif error_reason is not None:
            tray_state = TrayState.ERROR
            status_text = f"Not live ({error_reason})"
        else:
            tray_state = TrayState.NOT_LIVE
            status_text = "Not live"

        return GateSnapshot(
            obs_connected=self._obs_connected,
            obs_streaming=self._obs_connected and self._obs_streaming,
            relay_connected=self._relay_connected,
            twitch_live=self._relay_connected and self._twitch_live,
            is_live=is_live,
            stream_live=stream_live,
            manual=self._manual,
            app_open=self._app_open,
            tray_state=tray_state,
            status_text=status_text,
            error_reason=error_reason,
        )

    def _apply_transition_locked(self) -> GateSnapshot:
        is_live = self._compute_is_live_locked()
        entered_live = is_live and not self._was_live
        exited_live = (not is_live) and self._was_live
        self._was_live = is_live
        snap = self._build_snapshot_locked()

        enter_cb = self._on_enter_live if entered_live else None
        exit_cb = self._on_exit_live if exited_live else None
        change_cb = self._on_state_change

        if entered_live:
            if snap.stream_live:
                reason = "OBS streaming and Twitch live"
            else:
                reason = "manual captions" if snap.manual else "PRISM is open"
            logger.info("Live gate opened (%s)", reason)
        elif exited_live:
            self._last_live_exit_monotonic = time.monotonic()
            logger.info(
                "Live gate closed (obs_connected=%s obs_streaming=%s relay_connected=%s twitch_live=%s)",
                snap.obs_connected,
                snap.obs_streaming,
                snap.relay_connected,
                snap.twitch_live,
            )

        # Invoke callbacks outside lock ordering hazards if callbacks re-read gate state.
        if exit_cb is not None:
            exit_cb()
        if enter_cb is not None:
            enter_cb()
        if change_cb is not None:
            change_cb(snap)
        return snap
