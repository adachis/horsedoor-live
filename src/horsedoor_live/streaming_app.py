"""Notice when PRISM Live Studio opens and closes, so captions can follow it.

Only the names in the Windows process list are read.  No process is opened, and nothing is
logged except that PRISM opened or closed.
"""

from __future__ import annotations

import ctypes
import logging
import os
import time
from collections.abc import Callable, Collection

from .constants import PRISM_CLOSED_CHECKS, PRISM_FAILED_CHECKS, PRISM_OPEN_DELAY_SECONDS

logger = logging.getLogger("horsedoor_live.streaming_app")

PRISM_EXE = "prismlivestudio.exe"

_SNAPSHOT_PROCESSES = 0x2
_ERROR_NO_MORE_FILES = 18
_INVALID_HANDLE = ctypes.c_void_p(-1).value


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("_usage", ctypes.c_uint32), ("pid", ctypes.c_uint32),
        ("_heap", ctypes.c_size_t), ("_module", ctypes.c_uint32), ("_threads", ctypes.c_uint32),
        ("_parent", ctypes.c_uint32), ("_priority", ctypes.c_int32), ("_flags", ctypes.c_uint32),
        ("name", ctypes.c_wchar * 260),
    ]


def running_process_names() -> set[str]:
    """Return the lowercase exe name of every running process.  Raises OSError if Windows refuses."""
    if os.name != "nt":
        return set()
    kernel = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    for step in (kernel.Process32FirstW, kernel.Process32NextW):
        step.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry)]
        step.restype = ctypes.c_int
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]

    snapshot = kernel.CreateToolhelp32Snapshot(_SNAPSHOT_PROCESSES, 0)
    if snapshot in (None, _INVALID_HANDLE):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _ProcessEntry(size=ctypes.sizeof(_ProcessEntry))
        names: set[str] = set()
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            names.add(entry.name.lower())
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        # A list that stopped early could be missing PRISM, which would look like it closed.
        error = ctypes.get_last_error()
        if error != _ERROR_NO_MORE_FILES:
            raise ctypes.WinError(error)
        return names
    finally:
        kernel.CloseHandle(snapshot)


class PrismWatcher:
    """Turn repeated looks at the process list into one call when PRISM opens or closes."""

    def __init__(
        self,
        on_change: Callable[[bool], None],
        *,
        list_names: Callable[[], Collection[str]] = running_process_names,
        open_delay: float = PRISM_OPEN_DELAY_SECONDS,
        closed_checks: int = PRISM_CLOSED_CHECKS,
        failed_checks: int = PRISM_FAILED_CHECKS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._on_change = on_change
        self._list_names = list_names
        self._open_delay = open_delay
        self._closed_checks = closed_checks
        self._failed_checks = failed_checks
        self._clock = clock
        self._open = False
        self._first_seen: float | None = None
        self._missing = 0
        self._failed = 0

    def poll(self) -> None:
        """Look once.  A few looks that fail change nothing."""
        try:
            running = PRISM_EXE in self._list_names()
        except OSError as exc:
            self._failed += 1
            if self._failed == 1:
                logger.warning("Could not read the process list (%s)", exc)
            # Never hold the microphone open for long on an old answer.
            if self._failed >= self._failed_checks:
                self._first_seen = None
                if self._open:
                    self._set_open(False)
            return
        self._failed = 0

        if running:
            self._missing = 0
            if self._open:
                return
            now = self._clock()
            if self._first_seen is None:
                self._first_seen = now
            # PRISM starts every camera while it loads.  Opening the microphone and loading the
            # speech model at the same moment would add to that, so let it finish first.
            if now - self._first_seen >= self._open_delay:
                self._set_open(True)
            return

        self._first_seen = None
        if self._open:
            self._missing += 1
            if self._missing >= self._closed_checks:
                self._set_open(False)

    def _set_open(self, is_open: bool) -> None:
        self._open = is_open
        self._missing = 0
        self._first_seen = None
        logger.info("PRISM is %s", "open" if is_open else "closed")
        self._on_change(is_open)
