"""Stable launcher entry point for %LOCALAPPDATA%\\HorseDoorLive\\HorseDoorLive.exe."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

from .constants import get_app_data_dir
from .priority import normal_priority_creationflags, raise_to_normal_priority
from .updater import select_launch_version, stage_current_version

AFTER_PID_ARG = "--after-pid"
# An old copy that is still closing holds the single-copy guard, so starting too early would leave
# nothing running.  The limit still lets a new copy start if the old one is stuck after letting go.
AFTER_PID_TIMEOUT_SECONDS = 300.0

_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def pop_after_pid(args: Sequence[str]) -> tuple[int | None, list[str]]:
    """Remove `--after-pid N` (or `--after-pid=N`) from args and return (pid, remaining args)."""
    remaining: list[str] = []
    pid: int | None = None
    items = list(args)
    i = 0
    while i < len(items):
        arg = items[i]
        value: str | None = None
        if arg == AFTER_PID_ARG:
            value = items[i + 1] if i + 1 < len(items) else None
            i += 2
        elif arg.startswith(AFTER_PID_ARG + "="):
            value = arg.split("=", 1)[1]
            i += 1
        else:
            remaining.append(arg)
            i += 1
            continue
        try:
            pid = int(value) if value is not None else None
        except ValueError:
            pid = None
    return pid, remaining


def wait_for_process_exit(pid: int, timeout: float = AFTER_PID_TIMEOUT_SECONDS) -> bool:
    """Wait until process `pid` has exited.  Returns True if it is gone, False on timeout."""
    if pid <= 0:
        return True
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return True
        try:
            return kernel32.WaitForSingleObject(handle, int(timeout * 1000)) != wait_timeout
        finally:
            kernel32.CloseHandle(handle)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        time.sleep(0.2)
    return False


def spawn_detached(cmd: Sequence[str], popen: Callable[..., object] = subprocess.Popen) -> object:
    """Start `cmd` so it outlives this process, with no console and no shell in between."""
    if os.name != "nt":
        return popen(list(cmd), close_fds=True, start_new_session=True)
    # Name the priority class, or a launcher started below normal hands that down to the app.
    flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP | normal_priority_creationflags()
    try:
        return popen(list(cmd), creationflags=flags | _CREATE_BREAKAWAY_FROM_JOB, close_fds=True)
    except OSError:
        # Breaking away fails when this process is in a job that forbids it; start it inside the job.
        return popen(list(cmd), creationflags=flags, close_fds=True)


def main(
    argv: list[str] | None = None,
    base_dir: Path | None = None,
    *,
    wait_for_exit: Callable[[int], bool] = wait_for_process_exit,
    popen: Callable[..., object] = subprocess.Popen,
) -> int:
    """Wait for an exiting copy if asked, pick the newest working version, and start it."""
    raise_to_normal_priority()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    after_pid, args = pop_after_pid(raw_args)
    if after_pid is not None:
        wait_for_exit(after_pid)

    app_data = get_app_data_dir(base_dir)
    # After an update the app starts this from app\current\, and Windows won't rename a folder that
    # is a running program's working folder.
    try:
        os.chdir(app_data)
    except OSError:
        pass
    exe_path = select_launch_version(base_dir=app_data)
    if exe_path is None or not exe_path.exists():
        return 1
    exe_path = stage_current_version(exe_path, base_dir=app_data)
    proc = popen([str(exe_path), *args], cwd=str(exe_path.parent), creationflags=normal_priority_creationflags())
    if "--wait" in args:
        return proc.wait()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
