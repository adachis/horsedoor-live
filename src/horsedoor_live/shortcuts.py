"""Windows Start Menu and Startup shortcut management."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from .constants import APP_DISPLAY_NAME

logger = logging.getLogger("horsedoor_live.shortcuts")


def get_start_menu_dir() -> Path:
    app_data = os.environ.get("APPDATA")
    base = Path(app_data) if app_data else (Path.home() / "AppData" / "Roaming")
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs"


def get_startup_dir() -> Path:
    app_data = os.environ.get("APPDATA")
    base = Path(app_data) if app_data else (Path.home() / "AppData" / "Roaming")
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_windows_shortcut(
    shortcut_path: Path,
    target_path: Path,
    working_dir: Path | None = None,
    description: str = APP_DISPLAY_NAME,
) -> Path:
    """Create a .lnk shortcut via Windows Script Host COM object."""
    shortcut_path.parent.mkdir(parents=True, exist_ok=True)
    workdir = working_dir if working_dir is not None else target_path.parent
    script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut({_ps_quote(str(shortcut_path))}); "
        f"$sc.TargetPath = {_ps_quote(str(target_path))}; "
        f"$sc.WorkingDirectory = {_ps_quote(str(workdir))}; "
        f"$sc.Description = {_ps_quote(description)}; "
        "$sc.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return shortcut_path


def ensure_start_menu_shortcut(
    target_exe: Path,
    start_menu_dir: Path | None = None,
    creator=create_windows_shortcut,
) -> Path:
    """Create or update the Start Menu shortcut pointing to target_exe."""
    folder = start_menu_dir if start_menu_dir is not None else get_start_menu_dir()
    lnk = folder / f"{APP_DISPLAY_NAME}.lnk"
    return creator(lnk, target_exe, target_exe.parent, APP_DISPLAY_NAME)


def sync_startup_shortcut(
    enabled: bool,
    target_exe: Path,
    startup_dir: Path | None = None,
    creator=create_windows_shortcut,
) -> Path | None:
    """Create the Windows Startup shortcut when enabled, or remove it when disabled."""
    folder = startup_dir if startup_dir is not None else get_startup_dir()
    lnk = folder / f"{APP_DISPLAY_NAME}.lnk"
    if enabled:
        return creator(lnk, target_exe, target_exe.parent, APP_DISPLAY_NAME)
    if lnk.exists():
        try:
            lnk.unlink()
        except OSError as exc:
            logger.warning("Failed to remove Startup shortcut (%s)", type(exc).__name__)
    return None
