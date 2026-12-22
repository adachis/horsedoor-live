"""Keep HorseDoor Live at normal CPU priority, whatever started it."""

from __future__ import annotations

import os
from typing import Any

NORMAL_PRIORITY_CLASS = 0x00000020
_LOWER_PRIORITY_CLASSES = {
    0x00000040: "idle",
    0x00004000: "below normal",
}


def normal_priority_creationflags() -> int:
    """Creation flag that starts a child at normal priority instead of inheriting a lower one."""
    return NORMAL_PRIORITY_CLASS if os.name == "nt" else 0


def _load_kernel32() -> Any:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetPriorityClass.restype = wintypes.DWORD
    kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    return kernel32


def raise_to_normal_priority(kernel32: Any | None = None) -> str | None:
    """Move this process up to normal priority if it started lower.

    Windows hands idle and below-normal priority down to child processes, and Task Scheduler
    starts tasks below normal by default, so one scheduled start left captions starved for CPU
    while a game was running.  Returns the name of the class it raised from, or None when nothing
    changed.  A higher class is never lowered.
    """
    if kernel32 is None:
        if os.name != "nt":
            return None
        kernel32 = _load_kernel32()
    handle = kernel32.GetCurrentProcess()
    lower = _LOWER_PRIORITY_CLASSES.get(int(kernel32.GetPriorityClass(handle)))
    if lower is None:
        return None
    if not kernel32.SetPriorityClass(handle, NORMAL_PRIORITY_CLASS):
        return None
    return lower


GPU_PRIORITY_BELOW_NORMAL = 1  # D3DKMT_SCHEDULINGPRIORITYCLASS_BELOW_NORMAL


def _load_gdi32() -> Any:
    import ctypes
    from ctypes import wintypes

    gdi32 = ctypes.WinDLL("gdi32")
    gdi32.D3DKMTSetProcessSchedulingPriorityClass.restype = ctypes.c_long
    gdi32.D3DKMTSetProcessSchedulingPriorityClass.argtypes = [wintypes.HANDLE, ctypes.c_int]
    gdi32.D3DKMTGetProcessSchedulingPriorityClass.restype = ctypes.c_long
    gdi32.D3DKMTGetProcessSchedulingPriorityClass.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
    return gdi32


def lower_gpu_priority(gdi32: Any | None = None, kernel32: Any | None = None) -> bool:
    """Ask Windows to run this process's GPU work, the caption model, behind the game and PRISM.

    The CPU priority stays normal so captions keep running; only the GPU scheduling class drops, so
    a long caption decode yields the GPU to the frames being streamed.  Returns True on success.
    """
    if gdi32 is None or kernel32 is None:
        if os.name != "nt":
            return False
        gdi32 = gdi32 or _load_gdi32()
        kernel32 = kernel32 or _load_kernel32()
    status = gdi32.D3DKMTSetProcessSchedulingPriorityClass(kernel32.GetCurrentProcess(), GPU_PRIORITY_BELOW_NORMAL)
    return int(status) == 0
