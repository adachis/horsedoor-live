"""Guard normal startup with a Windows session mutex."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes

MUTEX_NAME = r"Local\HorseDoorLive-running"
_WAIT_OBJECT_0 = 0x00000000
_WAIT_ABANDONED = 0x00000080
_WAIT_TIMEOUT = 0x00000102
_ERROR_FILE_NOT_FOUND = 2
_ERROR_ACCESS_DENIED = 5
_SYNCHRONIZE = 0x00100000
_MUTEX_TIMEOUT_MS = 5000
_MESSAGE_TIMEOUT_MS = 15000
_TITLE = "HorseDoor Live"
_MESSAGE = "HorseDoor Live is already running.  Look for its icon in the taskbar, near the clock."


def _show_already_running() -> None:
    try:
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
    except (AttributeError, OSError):
        return


def _acquire_mutex(kernel32, name: str, timeout_ms: int) -> tuple[int | None, int | None]:
    """Acquire or wait on the session mutex, falling back to SYNCHRONIZE when denied full access."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while True:
        handle = kernel32.CreateMutexW(None, False, name)
        if not handle:
            err = ctypes.get_last_error()
            if err != _ERROR_ACCESS_DENIED:
                return None, None
            # An elevated copy's default DACL omits DELETE/WRITE_DAC for the logon session, so
            # CreateMutexW (which requests MUTEX_ALL_ACCESS) fails with ERROR_ACCESS_DENIED.
            open_mutex = getattr(kernel32, "OpenMutexW", None)
            if open_mutex is not None:
                open_mutex.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
                open_mutex.restype = wintypes.HANDLE
                handle = open_mutex(_SYNCHRONIZE, False, name)
            if not handle:
                open_err = ctypes.get_last_error() if open_mutex is not None else _ERROR_ACCESS_DENIED
                remaining = deadline - time.monotonic()
                if open_err == _ERROR_FILE_NOT_FOUND and remaining > 0:
                    continue
                if open_err == _ERROR_ACCESS_DENIED:
                    if remaining <= 0:
                        return None, _WAIT_TIMEOUT
                    time.sleep(min(0.05, remaining))
                    continue
                return None, None

        remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
        result = kernel32.WaitForSingleObject(handle, remaining_ms)
        if result == _WAIT_TIMEOUT:
            kernel32.CloseHandle(handle)
            return None, _WAIT_TIMEOUT
        return handle, result


@contextmanager
def allow_startup() -> Iterator[bool]:
    """Own the mutex until the app returns or raises.  Allow startup if the guard fails."""
    if os.name != "nt":
        yield True
        return

    handle = None
    result = None
    try:
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        except TypeError:
            kernel32 = ctypes.WinDLL("kernel32")
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
        kernel32.ReleaseMutex.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle, result = _acquire_mutex(kernel32, MUTEX_NAME, _MUTEX_TIMEOUT_MS)
    except (AttributeError, OSError):
        handle = None
        result = None

    if result == _WAIT_TIMEOUT:
        _show_already_running()
        yield False
        return

    if not handle:
        yield True
        return

    try:
        yield True
    finally:
        try:
            if result in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                kernel32.ReleaseMutex(handle)
        finally:
            kernel32.CloseHandle(handle)
