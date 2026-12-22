"""Self-updater, version manager, SHA-256 verifier, and first-run installer."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import __version__
from .constants import (
    GITHUB_LATEST_RELEASE_URL,
    get_app_data_dir,
    get_app_versions_dir,
    get_launcher_path,
    get_models_dir,
    get_runtime_dir,
)
from .downloader import HashMismatchError, download_pinned_file
from .privacy_gate import LiveGate
from .shortcuts import ensure_start_menu_shortcut, sync_startup_shortcut

logger = logging.getLogger("horsedoor_live.updater")

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")
_ASSET_ZIP_RE = re.compile(r"^HorseDoorLive-v?(\d+\.\d+\.\d+)-win64\.zip$")
VERIFIED_MARKER = ".verified"
FAILED_MARKER = ".failed"
# The app runs from app\current\ so its exe keeps one path across updates.  Windows remembers
# whether a tray icon sits on the taskbar or in the overflow per exe path, so a new
# app\<version>\ folder on every update put the icon back into the overflow.
CURRENT_DIR_NAME = "current"
CURRENT_VERSION_FILE = ".version"
_CURRENT_STAGING_PREFIX = ".current-"


def _is_current_dir_name(name: str) -> bool:
    return name == CURRENT_DIR_NAME or name.startswith(_CURRENT_STAGING_PREFIX)


def parse_version(version_str: str) -> tuple[int, int, int]:
    """Parse a semantic version string such as 'v0.2.1' or '0.2.1' into a 3-tuple."""
    match = _SEMVER_RE.match(version_str.strip())
    if not match:
        raise ValueError(f"Invalid semantic version: {version_str!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def is_newer_version(candidate: str, current: str) -> bool:
    """Return True if candidate version is strictly newer than current."""
    return parse_version(candidate) > parse_version(current)


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse a standard SHA256SUMS.txt file into {filename: lowercase_hex_digest}."""
    sums: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", stripped)
        if match:
            digest = match.group(1).lower()
            filename = Path(match.group(2).strip()).name
            sums[filename] = digest
    return sums


@dataclass(frozen=True)
class ReleaseInfo:
    """Parsed metadata from a GitHub Release."""

    version: str
    zip_name: str
    zip_url: str
    sha256sums_url: str


def list_installed_versions(base_dir: Path | None = None, include_failed: bool = False) -> list[str]:
    """Return installed version folder names sorted from newest to oldest."""
    app_dir = get_app_versions_dir(base_dir)
    if not app_dir.exists():
        return []
    versions: list[tuple[tuple[int, int, int], str]] = []
    for entry in app_dir.iterdir():
        if not entry.is_dir():
            continue
        if not include_failed and (entry / FAILED_MARKER).exists():
            continue
        try:
            parsed = parse_version(entry.name)
        except ValueError:
            continue
        versions.append((parsed, entry.name))
    versions.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in versions]


def prune_old_versions(base_dir: Path | None = None, keep_count: int = 2) -> list[str]:
    """Keep the newest `keep_count` verified versions (plus any failed markers cleaned up) and delete older ones."""
    app_dir = get_app_versions_dir(base_dir)
    if not app_dir.exists():
        return []

    installed = list_installed_versions(base_dir, include_failed=False)
    verified = [v for v in installed if (app_dir / v / VERIFIED_MARKER).exists()]
    to_keep = set(verified[:keep_count])
    # Always keep any unverified newest version so an in-progress install is not deleted before self-test.
    for v in installed:
        if v not in verified:
            to_keep.add(v)
            break

    deleted: list[str] = []
    for entry in list(app_dir.iterdir()):
        if not entry.is_dir():
            continue
        if _is_current_dir_name(entry.name):
            continue
        if entry.name not in to_keep:
            shutil.rmtree(entry, ignore_errors=True)
            deleted.append(entry.name)
    return deleted


def default_self_test_runner(exe_path: Path) -> bool:
    """Run `<exe> --self-test` and return True on exit code 0."""
    try:
        proc = subprocess.run(
            [str(exe_path), "--self-test"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode == 0
    except Exception as exc:
        logger.warning("Self-test runner error (%s)", type(exc).__name__)
        return False


def select_launch_version(
    base_dir: Path | None = None,
    self_test_runner: Callable[[Path], bool] = default_self_test_runner,
) -> Path | None:
    """Select the newest working installed HorseDoorLive.exe, rolling back on self-test failure."""
    app_dir = get_app_versions_dir(base_dir)
    for version in list_installed_versions(base_dir, include_failed=False):
        version_dir = app_dir / version
        exe_path = version_dir / "HorseDoorLive.exe"
        if not exe_path.exists():
            continue

        verified_file = version_dir / VERIFIED_MARKER
        if not verified_file.exists():
            logger.info("Running first-start self-test for version %s", version)
            if self_test_runner(exe_path):
                verified_file.write_text("ok\n", encoding="utf-8")
                logger.info("Version %s passed self-test", version)
            else:
                logger.warning("Version %s failed self-test; rolling back", version)
                (version_dir / FAILED_MARKER).write_text("self-test-failed\n", encoding="utf-8")
                continue

        prune_old_versions(base_dir, keep_count=2)
        return exe_path
    return None


def stage_current_version(exe_path: Path, base_dir: Path | None = None) -> Path:
    """Copy the chosen app\\<version>\\ into app\\current\\ and return the exe there.

    Returns `exe_path` unchanged when the copy can't be made (for example, because another
    copy of the app is still running from app\\current\\), so the app always starts.
    """
    version_dir = exe_path.parent
    version = version_dir.name
    app_dir = get_app_versions_dir(base_dir)
    if version_dir.parent != app_dir:
        return exe_path
    current_dir = app_dir / CURRENT_DIR_NAME
    current_exe = current_dir / exe_path.name
    try:
        staged = (current_dir / CURRENT_VERSION_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        staged = ""
    if staged == version and current_exe.exists():
        return current_exe

    for leftover in app_dir.glob(_CURRENT_STAGING_PREFIX + "*"):
        shutil.rmtree(leftover, ignore_errors=True)

    staging_dir = app_dir / f"{_CURRENT_STAGING_PREFIX}new-{os.getpid()}"
    old_dir = app_dir / f"{_CURRENT_STAGING_PREFIX}old-{os.getpid()}"
    try:
        shutil.copytree(version_dir, staging_dir, ignore=shutil.ignore_patterns(VERIFIED_MARKER, FAILED_MARKER))
        (staging_dir / CURRENT_VERSION_FILE).write_text(version + "\n", encoding="utf-8")
        if current_dir.exists():
            # Fails while any file in it is in use, which leaves the running copy untouched.
            current_dir.rename(old_dir)
        staging_dir.rename(current_dir)
    except OSError as exc:
        logger.warning("Could not stage %s as the current version (%s); starting it in place", version, exc)
        if old_dir.exists() and not current_dir.exists():
            try:
                old_dir.rename(current_dir)
            except OSError:
                pass
        shutil.rmtree(staging_dir, ignore_errors=True)
        return exe_path
    shutil.rmtree(old_dir, ignore_errors=True)
    logger.info("Staged version %s as the current version", version)
    return current_exe


def install_self_from_bundle(
    source_dir: Path,
    version: str,
    *,
    base_dir: Path | None = None,
    start_with_windows: bool = False,
    start_menu_dir: Path | None = None,
    startup_dir: Path | None = None,
    shortcut_creator=None,
) -> Path:
    """Install an unzipped bundle into %LOCALAPPDATA%\\HorseDoorLive\\app\\<version>\\."""
    app_data = get_app_data_dir(base_dir)
    app_data.mkdir(parents=True, exist_ok=True)
    get_runtime_dir(base_dir).mkdir(parents=True, exist_ok=True)
    get_models_dir(base_dir).mkdir(parents=True, exist_ok=True)

    target_version_dir = get_app_versions_dir(base_dir) / version
    if target_version_dir.exists():
        shutil.rmtree(target_version_dir, ignore_errors=True)
    target_version_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, target_version_dir)
    (target_version_dir / VERIFIED_MARKER).write_text("ok\n", encoding="utf-8")

    launcher_path = get_launcher_path(base_dir)
    bundled_launcher = target_version_dir / "_internal" / "launcher" / "HorseDoorLive.exe"
    if not bundled_launcher.exists():
        bundled_launcher = target_version_dir / "HorseDoorLive-launcher.exe"
    if bundled_launcher.exists():
        shutil.copy2(bundled_launcher, launcher_path)
    else:
        launcher_target = target_version_dir / "HorseDoorLive.exe"
        if launcher_target.exists() and not launcher_path.exists():
            shutil.copy2(launcher_target, launcher_path)

    shortcut_target = launcher_path if launcher_path.exists() else (target_version_dir / "HorseDoorLive.exe")
    if shortcut_creator is not None:
        ensure_start_menu_shortcut(shortcut_target, start_menu_dir=start_menu_dir, creator=shortcut_creator)
        sync_startup_shortcut(
            start_with_windows,
            shortcut_target,
            startup_dir=startup_dir,
            creator=shortcut_creator,
        )
    else:
        ensure_start_menu_shortcut(shortcut_target, start_menu_dir=start_menu_dir)
        sync_startup_shortcut(start_with_windows, shortcut_target, startup_dir=startup_dir)

    prune_old_versions(base_dir, keep_count=2)
    logger.info("Installed HorseDoor Live %s to local app directory", version)
    return target_version_dir / "HorseDoorLive.exe"


class Updater:
    """Checks GitHub Releases, verifies SHA256SUMS, installs updates, and never runs while live."""

    def __init__(
        self,
        gate: LiveGate,
        current_version: str = __version__,
        base_dir: Path | None = None,
        release_api_url: str = GITHUB_LATEST_RELEASE_URL,
        on_tooltip: Callable[[str], None] | None = None,
        self_test_runner: Callable[[Path], bool] = default_self_test_runner,
    ) -> None:
        self._gate = gate
        self._current_version = current_version
        self._base_dir = base_dir
        self._release_api_url = release_api_url
        self._on_tooltip = on_tooltip
        self._self_test_runner = self_test_runner
        # One check at a time: the startup check and the tray's "Check for updates" used to
        # download and install the same release side by side.
        self._check_lock = threading.Lock()
        # The newest version installed by this process.  It stays the running version until
        # the app restarts, so later checks compare against this instead of reinstalling it.
        self._installed_version: str | None = None

    def _report_tooltip(self, text: str) -> None:
        if self._on_tooltip is not None:
            self._on_tooltip(text)

    def fetch_latest_release(self, timeout: float = 15.0) -> ReleaseInfo | None:
        """Query GitHub Releases API (unauthenticated) for the newest release."""
        if self._gate.is_live:
            logger.info("Skipping update check while live")
            return None

        req = urllib.request.Request(
            self._release_api_url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"HorseDoorLive/{self._current_version}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        tag = str(data.get("tag_name", "")).strip()
        if not tag:
            return None
        parsed_ver = parse_version(tag)
        version_str = f"{parsed_ver[0]}.{parsed_ver[1]}.{parsed_ver[2]}"

        zip_asset = None
        sums_asset = None
        for asset in data.get("assets", []):
            name = str(asset.get("name", ""))
            dl_url = str(asset.get("browser_download_url", ""))
            if not name or not dl_url:
                continue
            if name == "SHA256SUMS.txt":
                sums_asset = dl_url
            elif _ASSET_ZIP_RE.match(name):
                zip_asset = (name, dl_url)

        if not zip_asset or not sums_asset:
            return None
        return ReleaseInfo(
            version=version_str,
            zip_name=zip_asset[0],
            zip_url=zip_asset[1],
            sha256sums_url=sums_asset,
        )

    def check_and_install(self) -> str | None:
        """Check for an update, verify SHA-256, install to app/<version>/, and validate.

        Returns the newly installed version string, or None if no update was installed.
        Only one check runs at a time; a call made while another is running returns None.
        """
        if not self._check_lock.acquire(blocking=False):
            logger.info("Update check skipped because another check is running")
            return None
        try:
            installed = self._check_and_install()
        finally:
            self._check_lock.release()
        if installed is not None:
            self._installed_version = installed
        return installed

    def _check_and_install(self) -> str | None:
        if self._gate.is_live:
            logger.info("Update check skipped because stream is live")
            return None

        release = self.fetch_latest_release()
        if release is None:
            return None

        if not is_newer_version(release.version, self._current_version):
            logger.info("No update available (current=%s latest=%s)", self._current_version, release.version)
            return None
        if self._installed_version is not None and not is_newer_version(release.version, self._installed_version):
            logger.info("Update %s is already installed and waiting for a restart", self._installed_version)
            return None

        if self._gate.is_live:
            logger.info("Aborting update download because stream went live")
            return None

        sums_req = urllib.request.Request(
            release.sha256sums_url,
            headers={"User-Agent": f"HorseDoorLive/{self._current_version}"},
        )
        with urllib.request.urlopen(sums_req, timeout=15.0) as resp:
            sums_text = resp.read().decode("utf-8")
        sums = parse_sha256sums(sums_text)
        expected_hash = sums.get(release.zip_name)
        if not expected_hash:
            raise HashMismatchError(f"SHA256SUMS.txt does not contain {release.zip_name}")

        app_dir = get_app_versions_dir(self._base_dir)
        app_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=".update-", dir=str(app_dir)))

        try:
            def _progress(_done: int, _total: int | None, msg: str) -> None:
                self._report_tooltip(msg)

            zip_path = download_pinned_file(
                release.zip_url,
                staging_dir,
                release.zip_name,
                expected_hash,
                label=f"update {release.version}",
                on_progress=_progress,
            )

            if self._gate.is_live:
                logger.info("Aborting update swap because stream went live")
                return None

            extract_dir = staging_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

            # Support zip with either top-level HorseDoorLive.exe or a single wrapped directory.
            payload_dir = extract_dir
            if not (payload_dir / "HorseDoorLive.exe").exists():
                subdirs = [p for p in extract_dir.iterdir() if p.is_dir()]
                if len(subdirs) == 1 and (subdirs[0] / "HorseDoorLive.exe").exists():
                    payload_dir = subdirs[0]

            target_dir = app_dir / release.version
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            shutil.move(str(payload_dir), str(target_dir))

            # Refresh stable launcher if the new bundle includes an updated launcher binary.
            bundled_launcher = target_dir / "_internal" / "launcher" / "HorseDoorLive.exe"
            if bundled_launcher.exists():
                launcher_dst = get_launcher_path(self._base_dir)
                try:
                    shutil.copy2(bundled_launcher, launcher_dst)
                except OSError:
                    # Launcher is typically not running; ignore if locked.
                    pass

            prune_old_versions(self._base_dir, keep_count=2)
            logger.info("Update %s installed (pending first-start self-test)", release.version)
            return release.version
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
