"""Stable launcher entry point for %LOCALAPPDATA%\\HorseDoorLive\\HorseDoorLive.exe."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .constants import get_app_data_dir
from .updater import select_launch_version


def main(argv: list[str] | None = None, base_dir: Path | None = None) -> int:
    """Find the newest verified installed version, roll back if needed, and start it."""
    args = list(sys.argv[1:] if argv is None else argv)
    app_data = get_app_data_dir(base_dir)
    exe_path = select_launch_version(base_dir=app_data)
    if exe_path is None or not exe_path.exists():
        return 1
    proc = subprocess.Popen([str(exe_path), *args], cwd=str(exe_path.parent))
    if "--wait" in args:
        return proc.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
