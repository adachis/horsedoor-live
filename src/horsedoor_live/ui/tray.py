"""System tray icon and menu controller."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from typing import Callable

import pystray

from ..constants import APP_DISPLAY_NAME, CAPTIONS_BASE_URL, get_logs_dir
from ..privacy_gate import GateSnapshot, TrayState
from .icons import create_tray_icon

logger = logging.getLogger("horsedoor_live.tray")


def build_captions_url(room: str | None) -> str | None:
    """Return the OBS browser-source captions URL once hello has provided a room."""
    if not room:
        return None
    return f"{CAPTIONS_BASE_URL}?room={room}"


def copy_to_clipboard(text: str) -> None:
    """Copy plain text to the Windows clipboard."""
    root = tk.Tk()
    root.withdraw()
    try:
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
    finally:
        root.destroy()


def open_folder_in_explorer(folder: Path) -> None:
    """Open a folder in Windows File Explorer."""
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(folder)])


class TrayController:
    """Manages the pystray icon, dynamic status line, tooltip, and menu actions."""

    def __init__(
        self,
        *,
        on_open_settings: Callable[[], None],
        on_check_updates: Callable[[], None],
        on_quit: Callable[[], None],
        on_toggle_manual: Callable[[], None] | None = None,
        on_open_settings_backups: Callable[[], None] | None = None,
        logs_dir: Path | None = None,
    ) -> None:
        self._on_open_settings = on_open_settings
        self._on_check_updates = on_check_updates
        self._on_quit = on_quit
        self._on_toggle_manual = on_toggle_manual
        self._on_open_settings_backups = on_open_settings_backups
        self._manual = False
        self._logs_dir = logs_dir

        self._lock = threading.RLock()
        self._status_text = "Not live"
        self._tray_state = TrayState.NOT_LIVE
        self._is_live = False
        self._room: str | None = None
        self._tooltip_override: str | None = None
        self._speech_status: str | None = None
        self._icons = {state: create_tray_icon(state) for state in TrayState}
        self._icon: pystray.Icon | None = None
        self._stopped = False

    def _current_title(self) -> str:
        with self._lock:
            if self._tooltip_override:
                return self._tooltip_override[:120]
            if self._speech_status:
                return f"{APP_DISPLAY_NAME} - {self._status_text} | {self._speech_status}"[:120]
            return f"{APP_DISPLAY_NAME} - {self._status_text}"[:120]

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem(lambda _item: self._get_status_label(), None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Keep captions on when PRISM is closed",
                self._handle_toggle_manual,
                checked=lambda _item: self._get_manual(),
                visible=self._on_toggle_manual is not None,
            ),
            pystray.MenuItem(
                "Copy captions URL",
                self._handle_copy_captions_url,
                enabled=lambda _item: self._get_captions_url() is not None,
            ),
            pystray.MenuItem("Settings", lambda _icon, _item: self._dispatch(self._on_open_settings)),
            pystray.MenuItem(
                "Check for updates",
                lambda _icon, _item: self._dispatch(self._on_check_updates),
                enabled=lambda _item: not self._get_is_live(),
            ),
            pystray.MenuItem(
                "Settings backups...",
                self._handle_open_settings_backups,
                visible=self._on_open_settings_backups is not None,
            ),
            pystray.MenuItem("Open log folder", self._handle_open_logs),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._handle_quit),
        )

    def _get_status_label(self) -> str:
        with self._lock:
            return self._status_text

    def _get_manual(self) -> bool:
        with self._lock:
            return self._manual

    def _handle_toggle_manual(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        if self._on_toggle_manual is not None:
            self._dispatch(self._on_toggle_manual)

    def _get_is_live(self) -> bool:
        with self._lock:
            return self._is_live

    def _get_captions_url(self) -> str | None:
        with self._lock:
            return build_captions_url(self._room)

    def _dispatch(self, fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, daemon=True).start()

    def _handle_copy_captions_url(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        url = self._get_captions_url()
        if url:
            try:
                copy_to_clipboard(url)
                logger.info("Copied captions URL to clipboard")
            except Exception as exc:
                logger.warning("Failed to copy captions URL (%s)", type(exc).__name__)

    def _handle_open_settings_backups(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        if self._on_open_settings_backups is not None:
            self._dispatch(self._on_open_settings_backups)

    def _handle_open_logs(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        target = self._logs_dir if self._logs_dir is not None else get_logs_dir()
        try:
            open_folder_in_explorer(target)
        except Exception as exc:
            logger.warning("Failed to open log folder (%s)", type(exc).__name__)

    def _handle_quit(self, icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        self._dispatch(self._on_quit)
        icon.stop()

    def update_gate(self, snapshot: GateSnapshot) -> None:
        """Update tray icon color, status text, and menu state from a GateSnapshot."""
        with self._lock:
            self._status_text = snapshot.status_text
            self._tray_state = snapshot.tray_state
            self._is_live = snapshot.is_live
            self._manual = snapshot.manual
            icon = self._icon
            new_img = self._icons[self._tray_state]
            new_title = self._current_title()

        if icon is not None:
            icon.icon = new_img
            icon.title = new_title
            icon.update_menu()

    def set_room(self, room: str) -> None:
        """Enable Copy captions URL once hello supplies a room."""
        with self._lock:
            self._room = room
            icon = self._icon
        if icon is not None:
            icon.update_menu()

    def set_tooltip_progress(self, text: str | None) -> None:
        """Set or clear a transient download progress tooltip."""
        with self._lock:
            self._tooltip_override = text
            icon = self._icon
            title = self._current_title()
        if icon is not None:
            icon.title = title

    def set_speech_status(self, text: str | None) -> None:
        """Update the speech runtime/model status shown in the tray tooltip."""
        with self._lock:
            self._speech_status = text
            icon = self._icon
            title = self._current_title()
        if icon is not None:
            icon.title = title

    def run(self) -> None:
        """Create and run the tray icon loop on the calling thread."""
        with self._lock:
            if self._stopped:
                return
            self._icon = pystray.Icon(
                name=APP_DISPLAY_NAME,
                icon=self._icons[self._tray_state],
                title=self._current_title(),
                menu=self._build_menu(),
            )
        self._icon.run()

    def stop(self) -> None:
        """Stop the tray icon loop."""
        with self._lock:
            self._stopped = True
            icon = self._icon
        if icon is not None:
            icon.stop()
