"""Guard normal startup with a Windows session mutex."""

from __future__ import annotations

import ctypes
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes

MUTEX_NAME = r"Local\HorseDoorLive-running"
_WAIT_OBJECT_0 = 0x00000000
_WAIT_ABANDONED = 0x00000080
_WAIT_TIMEOUT = 0x00000102
_MUTEX_TIMEOUT_MS = 5000
_MESSAGE_TIMEOUT_MS = 15000
_TITLE = "HorseDoor Live"
_MESSAGE = "HorseDoor Live is already running.  Look for its icon in the taskbar, near the clock."


def _show_already_running() -> None:
    user32 = ctypes.WinDLL("user32")
    message_args = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
    timeout_box = getattr(user32, "MessageBoxTimeoutW", None)
    if timeout_box is not None:
        timeout_box.argtypes = [*message_args, wintypes.WORD, wintypes.DWORD]
        timeout_box.restype = ctypes.c_int
        timeout_box(None, _MESSAGE, _TITLE, 0, 0, _MESSAGE_TIMEOUT_MS)
        return

    message_box = user32.MessageBoxW
    message_box.argtypes = message_args
    message_box.restype = ctypes.c_int
    thread = threading.Thread(target=message_box, args=(None, _MESSAGE, _TITLE, 0), daemon=True)
    thread.start()
    thread.join(_MESSAGE_TIMEOUT_MS / 1000)


@contextmanager
def allow_startup() -> Iterator[bool]:
    """Own the mutex until the app returns or raises.  Allow startup if the guard fails."""
    if os.name != "nt":
        yield True
        return

    try:
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
        kernel32.ReleaseMutex.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    except (AttributeError, OSError):
        handle = None

    if not handle:
        yield True
        return

    try:
        result = kernel32.WaitForSingleObject(handle, _MUTEX_TIMEOUT_MS)
        if result == _WAIT_TIMEOUT:
            _show_already_running()
            yield False
        else:
            try:
                yield True
            finally:
                if result in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                    kernel32.ReleaseMutex(handle)
    finally:
        kernel32.CloseHandle(handle)
