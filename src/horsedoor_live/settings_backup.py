"""Versioned backup, retention, and safe rollback for PRISM Live Studio and OBS Studio settings."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Mapping, Sequence

from . import __version__
from .constants import (
    SETTINGS_BACKUP_MAX_FILE_BYTES,
    SETTINGS_BACKUP_MAX_TOTAL_BYTES,
    SETTINGS_BACKUP_RETENTION_DAYS,
    SETTINGS_BACKUP_RETRY_DELAY_SECONDS,
    get_settings_backups_dir,
)

logger = logging.getLogger("horsedoor_live.settings_backup")

ALLOWED_ROOT_FILES = frozenset({"global.ini", "streaming_state.json", "user.ini"})
ALLOWED_ROOT_DIRS = frozenset({"basic", "user", "laboratory", "remotecontrol", "plugin_config"})
EXCLUDED_PLUGIN_SUBDIRS = frozenset({"obs-browser"})

_VERSION_TIEBREAKER_RE = re.compile(r"^\d{8}-\d{6}(?:-(\d+))?$")


@dataclass(frozen=True)
class AppSpec:
    """Metadata describing a supported streaming application's settings folder."""

    key: str
    display_name: str
    folder_name: str


APP_SPECS: dict[str, AppSpec] = {
    "prism": AppSpec(key="prism", display_name="PRISM Live Studio", folder_name="PRISMLiveStudio"),
    "obs": AppSpec(key="obs", display_name="OBS Studio", folder_name="obs-studio"),
}
APP_ORDER: tuple[str, ...] = ("prism", "obs")


@dataclass(frozen=True)
class ProcessInfo:
    """Snapshot of a running process name and optional full executable path."""

    name: str
    executable_path: str | None = None


@dataclass(frozen=True)
class BackupFileEntry:
    """Metadata for a single backed-up settings file."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class BackupManifest:
    """Manifest stored as manifest.json inside each backup zip archive."""

    app: str
    app_display_name: str
    created_utc: str
    created_local: str
    source_folder: str
    files: tuple[BackupFileEntry, ...]
    content_hash: str
    app_version: str
    before_restore: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        return {
            "app": self.app,
            "app_display_name": self.app_display_name,
            "created_utc": self.created_utc,
            "created_local": self.created_local,
            "source_folder": self.source_folder,
            "files": [
                {"path": entry.path, "size": entry.size, "sha256": entry.sha256}
                for entry in self.files
            ],
            "content_hash": self.content_hash,
            "app_version": self.app_version,
            "before_restore": self.before_restore,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> BackupManifest:
        """Parse and validate a BackupManifest from a decoded JSON object."""
        app = str(data["app"])
        if app not in APP_SPECS:
            raise ValueError(f"Unsupported app key in manifest: {app!r}")
        raw_files = data.get("files")
        if not isinstance(raw_files, list):
            raise ValueError("Manifest 'files' must be a list")
        entries: list[BackupFileEntry] = []
        for item in raw_files:
            if not isinstance(item, Mapping):
                raise ValueError("Manifest file entry must be an object")
            entries.append(
                BackupFileEntry(
                    path=str(item["path"]),
                    size=int(item["size"]),
                    sha256=str(item["sha256"]).lower(),
                )
            )
        return cls(
            app=app,
            app_display_name=str(data.get("app_display_name") or APP_SPECS[app].display_name),
            created_utc=str(data["created_utc"]),
            created_local=str(data["created_local"]),
            source_folder=str(data.get("source_folder", "")),
            files=tuple(entries),
            content_hash=str(data["content_hash"]).lower(),
            app_version=str(data.get("app_version", "")),
            before_restore=bool(data.get("before_restore", False)),
        )


@dataclass(frozen=True)
class BackupVersion:
    """A stored settings backup archive and its parsed metadata."""

    app: str
    version_name: str
    zip_path: Path
    zip_size: int
    manifest: BackupManifest
    created_utc_dt: datetime
    created_local_dt: datetime
    changed_scenes: tuple[str, ...] | None = None


@dataclass(frozen=True)
class BackupOutcome:
    """Result of a single backup attempt for one application."""

    app: str
    status: str
    version: BackupVersion | None = None
    reason: str | None = None


class BackupRestoreError(RuntimeError):
    """Base error raised when restoring a settings backup fails."""


class AppRunningError(BackupRestoreError):
    """Raised when restore is refused because the target streaming app is running."""


class BackupVerificationError(BackupRestoreError):
    """Raised when a backup archive fails integrity or manifest verification."""


class _RetryableBackupError(Exception):
    """Internal error signaling a transient lock or JSON parse failure."""

    def __init__(self, status: str, reason: str, rel_path: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.rel_path = rel_path


def default_app_source_dirs(appdata_override: Path | None = None) -> dict[str, Path]:
    """Return the default %APPDATA% settings directories for PRISM and OBS."""
    if appdata_override is not None:
        base = Path(appdata_override)
    else:
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return {key: base / spec.folder_name for key, spec in APP_SPECS.items()}


def list_running_processes() -> list[ProcessInfo]:
    """List running processes with executable paths using Win32 toolhelp APIs."""
    if os.name != "nt":
        return []

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Declare HANDLE-sized types: ctypes defaults to a 32-bit int, which truncates handles on 64-bit Windows.
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    th32cs_snapprocess = 0x00000002
    process_query_limited_information = 0x00001000
    invalid_handle_value = ctypes.c_void_p(-1).value

    class _ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]

    snapshot = kernel32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
    if not snapshot or snapshot == invalid_handle_value:
        # An empty list would read as "nothing is running" and let a restore go ahead.
        raise OSError(ctypes.get_last_error(), "Could not list running processes")

    processes: list[ProcessInfo] = []
    try:
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
        ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            pid = entry.th32ProcessID
            name = str(entry.szExeFile)
            exe_path: str | None = None
            if pid:
                handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
                if handle:
                    try:
                        buf = ctypes.create_unicode_buffer(1024)
                        size = wintypes.DWORD(1024)
                        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                            exe_path = buf.value
                    finally:
                        kernel32.CloseHandle(handle)
            processes.append(ProcessInfo(name=name, executable_path=exe_path))
            ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return processes


def _process_exe_name(proc: ProcessInfo) -> str:
    if proc.executable_path:
        return PureWindowsPath(proc.executable_path).name.lower()
    return proc.name.lower()


def _is_inside_prism_install(executable_path: str | None) -> bool:
    if not executable_path:
        return False
    parts = PureWindowsPath(executable_path).parts
    return any(part.lower() == "prismlivestudio" for part in parts)


def is_streaming_app_running(
    app_key: str,
    *,
    processes: Sequence[ProcessInfo] | None = None,
    process_lister: Callable[[], Sequence[ProcessInfo]] = list_running_processes,
) -> bool:
    """Return True if the specified streaming application is currently running."""
    if app_key not in APP_SPECS:
        raise ValueError(f"Unknown app key: {app_key!r}")
    procs = list(processes) if processes is not None else list(process_lister())
    if app_key == "prism":
        return any(
            proc.name.lower() == "prismlivestudio.exe" or _process_exe_name(proc) == "prismlivestudio.exe"
            for proc in procs
        )
    # OBS Studio counts only when obs64.exe runs from outside PRISMLiveStudio.
    for proc in procs:
        if proc.name.lower() == "obs64.exe" or _process_exe_name(proc) == "obs64.exe":
            if not _is_inside_prism_install(proc.executable_path):
                return True
    return False


def running_app_error_message(app_key: str) -> str:
    """Return the user-facing refusal message when the target app is running."""
    spec = APP_SPECS[app_key]
    return f"Close {spec.display_name}, then try again."


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a relative archive path to POSIX form and reject unsafe paths."""
    raw = rel_path.replace("\\", "/").strip()
    if not raw or raw.startswith("/"):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    if len(raw) >= 2 and raw[1] == ":":
        raise ValueError(f"Drive-prefixed path is not allowed: {rel_path!r}")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    return posix.as_posix()


def is_allowlisted_rel_path(rel_path: str) -> bool:
    """Return True if the relative path falls inside the settings backup allowlist."""
    try:
        norm = normalize_rel_path(rel_path)
    except ValueError:
        return False
    parts_lower = [part.lower() for part in PurePosixPath(norm).parts]
    if len(parts_lower) == 1:
        return parts_lower[0] in ALLOWED_ROOT_FILES
    top = parts_lower[0]
    if top in {"basic", "user", "laboratory", "remotecontrol"}:
        return True
    if top == "plugin_config":
        return parts_lower[1] not in EXCLUDED_PLUGIN_SUBDIRS
    return False


def is_validated_json_rel_path(rel_path: str) -> bool:
    """Return True if the path is a JSON file under basic/scenes or basic/profiles."""
    parts_lower = [part.lower() for part in PurePosixPath(rel_path).parts]
    return (
        len(parts_lower) >= 3
        and parts_lower[0] == "basic"
        and parts_lower[1] in {"scenes", "profiles"}
        and parts_lower[-1].endswith(".json")
    )


def _scene_collection_name(rel_path: str) -> str | None:
    parts = PurePosixPath(rel_path).parts
    if (
        len(parts) >= 3
        and parts[0].lower() == "basic"
        and parts[1].lower() == "scenes"
        and parts[-1].lower().endswith(".json")
    ):
        return PurePosixPath(*parts[2:]).with_suffix("").as_posix()
    return None


def compute_changed_scenes(
    prev_manifest: BackupManifest | None,
    curr_manifest: BackupManifest,
) -> tuple[str, ...] | None:
    """Return sorted scene collection names that changed since the previous version."""
    if prev_manifest is None:
        return None
    prev_scenes = {
        name: entry.sha256
        for entry in prev_manifest.files
        if (name := _scene_collection_name(entry.path)) is not None
    }
    curr_scenes = {
        name: entry.sha256
        for entry in curr_manifest.files
        if (name := _scene_collection_name(entry.path)) is not None
    }
    changed = sorted(
        name
        for name in prev_scenes.keys() | curr_scenes.keys()
        if prev_scenes.get(name) != curr_scenes.get(name)
    )
    return tuple(changed)


def compute_content_hash(entries: Sequence[BackupFileEntry]) -> str:
    """Compute a deterministic combined SHA-256 hash across sorted file entries."""
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: item.path):
        digest.update(f"{entry.path}\0{entry.size}\0{entry.sha256}\n".encode("utf-8"))
    return digest.hexdigest()


def format_backup_datetime(dt: datetime) -> str:
    """Format a local datetime as 'Sat Dec 12, 3:04 PM' across platforms."""
    hour12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{dt:%a} {dt:%b} {dt.day}, {hour12}:{dt:%M} {ampm}"


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def collect_allowlisted_rel_paths(source_dir: Path) -> list[tuple[str, Path]]:
    """Collect (normalized_rel_path, full_path) for allowlisted files under source_dir."""
    if not source_dir.is_dir():
        return []

    collected: list[tuple[str, Path]] = []
    for top_entry in sorted(source_dir.iterdir(), key=lambda p: p.name.lower()):
        if top_entry.is_symlink():
            continue
        top_lower = top_entry.name.lower()
        if top_entry.is_file() and top_lower in ALLOWED_ROOT_FILES:
            collected.append((top_entry.name, top_entry))
        elif top_entry.is_dir() and top_lower in ALLOWED_ROOT_DIRS:
            for dirpath, dirnames, filenames in os.walk(
                top_entry,
                followlinks=False,
                onerror=_raise_walk_error,
            ):
                dir_path = Path(dirpath)
                pruned: list[str] = []
                for dname in sorted(dirnames, key=str.lower):
                    sub = dir_path / dname
                    if sub.is_symlink():
                        continue
                    if top_lower == "plugin_config" and dir_path == top_entry and dname.lower() in EXCLUDED_PLUGIN_SUBDIRS:
                        continue
                    pruned.append(dname)
                dirnames[:] = pruned

                for fname in sorted(filenames, key=str.lower):
                    full_path = dir_path / fname
                    if full_path.is_symlink():
                        continue
                    rel_posix = full_path.relative_to(source_dir).as_posix()
                    collected.append((rel_posix, full_path))

    collected.sort(key=lambda item: item[0])
    return collected


def _sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def _parse_iso_datetime(raw: str, fallback_dt: datetime) -> datetime:
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return fallback_dt


def _version_tiebreaker(stem: str) -> tuple[int, str]:
    match = _VERSION_TIEBREAKER_RE.match(stem)
    if match:
        suffix = int(match.group(1)) if match.group(1) is not None else 0
        return (suffix, stem)
    return (0, stem)


def _prune_empty_allowlisted_dirs(source_dir: Path) -> None:
    """Remove empty subdirectories inside allowlisted folders without touching other folders."""
    if not source_dir.is_dir():
        return
    for top_entry in list(source_dir.iterdir()):
        if top_entry.is_symlink() or not top_entry.is_dir():
            continue
        top_lower = top_entry.name.lower()
        if top_lower not in ALLOWED_ROOT_DIRS:
            continue
        for dirpath, dirnames, filenames in os.walk(top_entry, topdown=False, followlinks=False):
            cur = Path(dirpath)
            if top_lower == "plugin_config":
                rel_parts = [p.lower() for p in cur.relative_to(source_dir).parts]
                if len(rel_parts) >= 2 and rel_parts[1] in EXCLUDED_PLUGIN_SUBDIRS:
                    continue
            if not dirnames and not filenames and not any(cur.iterdir()):
                try:
                    cur.rmdir()
                except OSError:
                    pass


class SettingsBackupManager:
    """Manages versioned settings backups, retention pruning, and safe restore."""

    def __init__(
        self,
        *,
        base_dir: Path | None = None,
        backups_dir: Path | None = None,
        source_dirs: Mapping[str, Path] | None = None,
        clock: Callable[[], datetime] | None = None,
        process_lister: Callable[[], Sequence[ProcessInfo]] = list_running_processes,
        sleep_fn: Callable[[float], None] | None = None,
        stop_event: threading.Event | None = None,
        app_version: str = __version__,
        max_file_bytes: int = SETTINGS_BACKUP_MAX_FILE_BYTES,
        retention_days: int = SETTINGS_BACKUP_RETENTION_DAYS,
        max_total_bytes: int = SETTINGS_BACKUP_MAX_TOTAL_BYTES,
        retry_delay_seconds: float = SETTINGS_BACKUP_RETRY_DELAY_SECONDS,
        copy_file_fn: Callable[[Path, Path], object] = shutil.copy2,
    ) -> None:
        self._backups_dir = (
            Path(backups_dir) if backups_dir is not None else get_settings_backups_dir(base_dir)
        )
        self._source_dirs = (
            {k: Path(v) for k, v in source_dirs.items()}
            if source_dirs is not None
            else default_app_source_dirs()
        )
        self._clock = clock if clock is not None else (lambda: datetime.now().astimezone())
        self._process_lister = process_lister
        self._stop_event = stop_event
        if sleep_fn is not None:
            self._sleep_fn = sleep_fn
        elif stop_event is not None:
            self._sleep_fn = lambda secs: stop_event.wait(secs)
        else:
            self._sleep_fn = time.sleep
        self._app_version = app_version
        self._max_file_bytes = max_file_bytes
        self._retention_days = retention_days
        self._max_total_bytes = max_total_bytes
        self._retry_delay_seconds = retry_delay_seconds
        self._copy_file_fn = copy_file_fn
        self._lock = threading.RLock()

    @property
    def backups_dir(self) -> Path:
        """Return the root backup directory."""
        return self._backups_dir

    @property
    def process_lister(self) -> Callable[[], Sequence[ProcessInfo]]:
        """Return the configured process lister callable."""
        return self._process_lister

    def app_backups_dir(self, app_key: str) -> Path:
        """Return the backup directory for a single application."""
        if app_key not in APP_SPECS:
            raise ValueError(f"Unknown app key: {app_key!r}")
        return self._backups_dir / app_key

    def source_dir(self, app_key: str) -> Path | None:
        """Return the configured source settings directory for an application."""
        return self._source_dirs.get(app_key)

    def _now_local(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            return now.astimezone()
        return now

    def _read_manifest_from_zip(self, zip_path: Path) -> BackupManifest:
        with zipfile.ZipFile(zip_path, "r") as zf:
            raw = zf.read("manifest.json")
        data = json.loads(raw.decode("utf-8"))
        return BackupManifest.from_dict(data)

    def _load_raw_versions(self, app_key: str) -> list[BackupVersion]:
        app_dir = self.app_backups_dir(app_key)
        if not app_dir.is_dir():
            return []

        versions: list[BackupVersion] = []
        for zip_path in sorted(app_dir.glob("*.zip")):
            try:
                stat = zip_path.stat()
                manifest = self._read_manifest_from_zip(zip_path)
            except Exception as exc:
                logger.warning("Ignoring unreadable backup %s (%s)", zip_path.name, type(exc).__name__)
                continue
            if manifest.app != app_key:
                continue
            fallback_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            created_utc_dt = _parse_iso_datetime(manifest.created_utc, fallback_utc).astimezone(timezone.utc)
            created_local_dt = _parse_iso_datetime(manifest.created_local, created_utc_dt.astimezone())
            versions.append(
                BackupVersion(
                    app=app_key,
                    version_name=zip_path.stem,
                    zip_path=zip_path,
                    zip_size=stat.st_size,
                    manifest=manifest,
                    created_utc_dt=created_utc_dt,
                    created_local_dt=created_local_dt,
                )
            )

        versions.sort(
            key=lambda item: (
                item.created_utc_dt,
                _version_tiebreaker(item.version_name),
            )
        )
        return versions

    def list_versions(self, app_key: str) -> list[BackupVersion]:
        """List stored backup versions for an app, newest first, with scene diffs."""
        with self._lock:
            chronological = self._load_raw_versions(app_key)
        enriched: list[BackupVersion] = []
        prev_manifest: BackupManifest | None = None
        for ver in chronological:
            changed = compute_changed_scenes(prev_manifest, ver.manifest)
            enriched.append(
                BackupVersion(
                    app=ver.app,
                    version_name=ver.version_name,
                    zip_path=ver.zip_path,
                    zip_size=ver.zip_size,
                    manifest=ver.manifest,
                    created_utc_dt=ver.created_utc_dt,
                    created_local_dt=ver.created_local_dt,
                    changed_scenes=changed,
                )
            )
            prev_manifest = ver.manifest
        enriched.reverse()
        return enriched

    def list_apps_with_backups(self) -> list[str]:
        """Return app keys that currently have at least one valid backup version."""
        with self._lock:
            return [app_key for app_key in APP_ORDER if self._load_raw_versions(app_key)]

    def _stage_snapshot(
        self,
        app_key: str,
        source_dir: Path,
        stage_dir: Path,
        *,
        validate_json: bool,
    ) -> list[BackupFileEntry]:
        entries: list[BackupFileEntry] = []
        try:
            rel_paths = collect_allowlisted_rel_paths(source_dir)
        except PermissionError as exc:
            raise _RetryableBackupError("skipped_locked", "locked", str(exc.filename or source_dir)) from exc

        for rel_path, full_path in rel_paths:
            try:
                file_size = full_path.stat().st_size
            except PermissionError as exc:
                raise _RetryableBackupError("skipped_locked", "locked", rel_path) from exc
            except FileNotFoundError as exc:
                raise _RetryableBackupError("skipped_locked", "missing_during_scan", rel_path) from exc

            if file_size > self._max_file_bytes:
                logger.warning(
                    "Skipping oversized settings file: app=%s path=%s size=%d",
                    app_key,
                    rel_path,
                    file_size,
                )
                continue

            dest_path = stage_dir / rel_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            copied_size = 0
            needs_json_check = validate_json and is_validated_json_rel_path(rel_path)
            json_chunks: list[bytes] | None = [] if needs_json_check else None

            try:
                with full_path.open("rb") as src_f, dest_path.open("wb") as dst_f:
                    for chunk in iter(lambda: src_f.read(65536), b""):
                        copied_size += len(chunk)
                        digest.update(chunk)
                        dst_f.write(chunk)
                        if json_chunks is not None:
                            json_chunks.append(chunk)
            except PermissionError as exc:
                raise _RetryableBackupError("skipped_locked", "locked", rel_path) from exc
            except FileNotFoundError as exc:
                raise _RetryableBackupError("skipped_locked", "missing_during_scan", rel_path) from exc

            if copied_size > self._max_file_bytes:
                dest_path.unlink(missing_ok=True)
                logger.warning(
                    "Skipping oversized settings file: app=%s path=%s size=%d",
                    app_key,
                    rel_path,
                    copied_size,
                )
                continue

            if json_chunks is not None:
                raw_bytes = b"".join(json_chunks)
                try:
                    json.loads(raw_bytes.decode("utf-8-sig"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise _RetryableBackupError("skipped_invalid_json", "invalid_json", rel_path) from exc

            entries.append(BackupFileEntry(path=rel_path, size=copied_size, sha256=digest.hexdigest()))

        entries.sort(key=lambda item: item.path)
        return entries

    def _choose_zip_path(self, app_dir: Path, now_local: datetime) -> Path:
        base_name = now_local.strftime("%Y%m%d-%H%M%S")
        candidate = app_dir / f"{base_name}.zip"
        if not candidate.exists():
            return candidate
        counter = 2
        while True:
            candidate = app_dir / f"{base_name}-{counter}.zip"
            if not candidate.exists():
                return candidate
            counter += 1

    def backup_app(
        self,
        app_key: str,
        *,
        force: bool = False,
        before_restore: bool = False,
    ) -> BackupOutcome:
        """Back up one application's allowlisted settings if present and changed."""
        if app_key not in APP_SPECS:
            raise ValueError(f"Unknown app key: {app_key!r}")

        with self._lock:
            source_dir = self._source_dirs.get(app_key)
            if source_dir is None or not source_dir.is_dir():
                return BackupOutcome(app=app_key, status="skipped_missing", reason="settings folder missing")

            validate_json = not before_restore
            last_error: _RetryableBackupError | None = None

            with tempfile.TemporaryDirectory(prefix="hd-backup-stage-") as tmp_root:
                stage_dir: Path | None = None
                entries: list[BackupFileEntry] = []

                for attempt in range(2):
                    attempt_dir = Path(tmp_root) / f"attempt_{attempt}"
                    attempt_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        entries = self._stage_snapshot(
                            app_key,
                            source_dir,
                            attempt_dir,
                            validate_json=validate_json,
                        )
                        stage_dir = attempt_dir
                        last_error = None
                        break
                    except _RetryableBackupError as exc:
                        last_error = exc
                        if attempt == 0:
                            self._sleep_fn(self._retry_delay_seconds)
                            if self._stop_event is not None and self._stop_event.is_set():
                                logger.info(
                                    "Skipped settings backup: app=%s reason=shutdown",
                                    app_key,
                                )
                                return BackupOutcome(app=app_key, status="skipped_shutdown", reason="shutdown")

                if last_error is not None or stage_dir is None:
                    assert last_error is not None
                    logger.warning(
                        "Skipped settings backup: app=%s reason=%s path=%s",
                        app_key,
                        last_error.reason,
                        last_error.rel_path,
                    )
                    return BackupOutcome(app=app_key, status=last_error.status, reason=last_error.reason)

                if not entries and not before_restore:
                    logger.info("Skipped settings backup: app=%s reason=no_files", app_key)
                    return BackupOutcome(app=app_key, status="skipped_empty", reason="no allowlisted files")

                content_hash = compute_content_hash(entries)
                existing = self._load_raw_versions(app_key)
                newest = existing[-1] if existing else None
                if not force and newest is not None and newest.manifest.content_hash == content_hash:
                    logger.info("Skipped settings backup: app=%s reason=unchanged", app_key)
                    return BackupOutcome(app=app_key, status="skipped_unchanged", reason="unchanged")

                now_local = self._now_local()
                now_utc = now_local.astimezone(timezone.utc)
                manifest = BackupManifest(
                    app=app_key,
                    app_display_name=APP_SPECS[app_key].display_name,
                    created_utc=now_utc.isoformat(),
                    created_local=now_local.isoformat(),
                    source_folder=str(source_dir),
                    files=tuple(entries),
                    content_hash=content_hash,
                    app_version=self._app_version,
                    before_restore=before_restore,
                )

                app_dir = self.app_backups_dir(app_key)
                app_dir.mkdir(parents=True, exist_ok=True)
                zip_path = self._choose_zip_path(app_dir, now_local)
                tmp_zip = app_dir / f".{zip_path.name}.tmp"
                try:
                    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                        for entry in entries:
                            zf.write(stage_dir / entry.path, arcname=entry.path)
                        zf.writestr(
                            "manifest.json",
                            json.dumps(manifest.to_dict(), indent=2).encode("utf-8"),
                        )
                    os.replace(tmp_zip, zip_path)
                finally:
                    tmp_zip.unlink(missing_ok=True)

            zip_size = zip_path.stat().st_size
            logger.info(
                "Saved settings backup: app=%s version=%s files=%d size=%d",
                app_key,
                zip_path.stem,
                len(entries),
                zip_size,
            )

            self.enforce_retention()

            saved_version = next(
                (ver for ver in self.list_versions(app_key) if ver.zip_path == zip_path),
                BackupVersion(
                    app=app_key,
                    version_name=zip_path.stem,
                    zip_path=zip_path,
                    zip_size=zip_size,
                    manifest=manifest,
                    created_utc_dt=now_utc,
                    created_local_dt=now_local,
                    changed_scenes=None,
                ),
            )
            return BackupOutcome(app=app_key, status="saved", version=saved_version)

    def backup_all(self, *, force: bool = False) -> list[BackupOutcome]:
        """Back up all configured streaming applications whose settings folders exist."""
        outcomes: list[BackupOutcome] = []
        for app_key in APP_ORDER:
            source_dir = self._source_dirs.get(app_key)
            if source_dir is None or not source_dir.is_dir():
                continue
            outcomes.append(self.backup_app(app_key, force=force))
        return outcomes

    def enforce_retention(self) -> list[Path]:
        """Prune backups older than retention_days and trim oldest when over max_total_bytes."""
        deleted: list[Path] = []
        with self._lock:
            now_utc = self._now_local().astimezone(timezone.utc)
            cutoff = now_utc - timedelta(days=self._retention_days)

            remaining_by_app: dict[str, list[BackupVersion]] = {}
            for app_key in APP_ORDER:
                versions = self._load_raw_versions(app_key)
                if not versions:
                    remaining_by_app[app_key] = []
                    continue
                newest = versions[-1]
                kept: list[BackupVersion] = []
                for ver in versions[:-1]:
                    if ver.created_utc_dt < cutoff:
                        ver.zip_path.unlink(missing_ok=True)
                        deleted.append(ver.zip_path)
                        logger.info(
                            "Pruned expired backup: app=%s version=%s",
                            app_key,
                            ver.version_name,
                        )
                    else:
                        kept.append(ver)
                kept.append(newest)
                remaining_by_app[app_key] = kept

            # Enforce total size cap across settings-backups, never deleting the newest of each app.
            total_bytes = sum(
                ver.zip_size
                for versions in remaining_by_app.values()
                for ver in versions
            )
            if total_bytes > self._max_total_bytes:
                deletable: list[BackupVersion] = []
                for versions in remaining_by_app.values():
                    if len(versions) > 1:
                        deletable.extend(versions[:-1])
                deletable.sort(
                    key=lambda item: (
                        item.created_utc_dt,
                        _version_tiebreaker(item.version_name),
                    )
                )
                for ver in deletable:
                    if total_bytes <= self._max_total_bytes:
                        break
                    ver.zip_path.unlink(missing_ok=True)
                    deleted.append(ver.zip_path)
                    total_bytes -= ver.zip_size
                    logger.info(
                        "Pruned backup for size cap: app=%s version=%s",
                        ver.app,
                        ver.version_name,
                    )

        return deleted

    def _extract_and_verify_archive(self, app_key: str, zip_path: Path, dest_dir: Path) -> BackupManifest:
        if not zip_path.is_file():
            raise BackupVerificationError(f"Backup archive not found: {zip_path}")

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                try:
                    raw_manifest = zf.read("manifest.json")
                except KeyError as exc:
                    raise BackupVerificationError("Backup archive is missing manifest.json") from exc

                try:
                    manifest = BackupManifest.from_dict(json.loads(raw_manifest.decode("utf-8")))
                except Exception as exc:
                    raise BackupVerificationError(f"Invalid manifest.json: {exc}") from exc

                if manifest.app != app_key:
                    raise BackupVerificationError(
                        f"Backup belongs to {manifest.app!r}, expected {app_key!r}"
                    )

                expected_hash = compute_content_hash(manifest.files)
                if expected_hash != manifest.content_hash:
                    raise BackupVerificationError("Manifest content hash mismatch")

                for entry in manifest.files:
                    try:
                        norm_path = normalize_rel_path(entry.path)
                    except ValueError as exc:
                        raise BackupVerificationError(str(exc)) from exc
                    if not is_allowlisted_rel_path(norm_path):
                        raise BackupVerificationError(
                            f"Archive entry is outside the allowlist: {entry.path}"
                        )
                    try:
                        info = zf.getinfo(entry.path)
                    except KeyError as exc:
                        raise BackupVerificationError(
                            f"Missing archived file {entry.path}"
                        ) from exc
                    if info.is_dir():
                        raise BackupVerificationError(f"Expected file but found directory: {entry.path}")

                    target = dest_dir / norm_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)

                    actual_size, actual_sha = _sha256_file(target)
                    if actual_size != entry.size or actual_sha != entry.sha256:
                        raise BackupVerificationError(
                            f"SHA-256 verification failed for {entry.path}"
                        )
        except zipfile.BadZipFile as exc:
            raise BackupVerificationError(f"Corrupt zip archive: {zip_path.name}") from exc

        return manifest

    def _apply_verified_tree(
        self,
        source_dir: Path,
        extracted_dir: Path,
        manifest: BackupManifest,
    ) -> None:
        source_dir.mkdir(parents=True, exist_ok=True)
        desired_paths = {normalize_rel_path(entry.path) for entry in manifest.files}
        current_files = collect_allowlisted_rel_paths(source_dir)

        for rel_path, full_path in current_files:
            if rel_path not in desired_paths:
                full_path.unlink()

        _prune_empty_allowlisted_dirs(source_dir)

        for entry in manifest.files:
            norm_path = normalize_rel_path(entry.path)
            src = extracted_dir / norm_path
            dest = source_dir / norm_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._copy_file_fn(src, dest)

    def _rollback_from_safety(
        self,
        app_key: str,
        source_dir: Path,
        safety_version: BackupVersion | None,
    ) -> None:
        if safety_version is None:
            for _rel_path, full_path in collect_allowlisted_rel_paths(source_dir):
                full_path.unlink(missing_ok=True)
            _prune_empty_allowlisted_dirs(source_dir)
            return

        with tempfile.TemporaryDirectory(prefix="hd-backup-rollback-") as rollback_tmp:
            rollback_dir = Path(rollback_tmp)
            safety_manifest = self._extract_and_verify_archive(
                app_key,
                safety_version.zip_path,
                rollback_dir,
            )
            desired_paths = {normalize_rel_path(entry.path) for entry in safety_manifest.files}
            for rel_path, full_path in collect_allowlisted_rel_paths(source_dir):
                if rel_path not in desired_paths:
                    full_path.unlink(missing_ok=True)
            _prune_empty_allowlisted_dirs(source_dir)
            for entry in safety_manifest.files:
                norm_path = normalize_rel_path(entry.path)
                dest = source_dir / norm_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(rollback_dir / norm_path, dest)

    def restore_backup(self, app_key: str, zip_path: Path) -> BackupVersion | None:
        """Safely restore allowlisted settings from a verified backup archive."""
        if app_key not in APP_SPECS:
            raise ValueError(f"Unknown app key: {app_key!r}")

        with self._lock:
            try:
                running = is_streaming_app_running(app_key, process_lister=self._process_lister)
            except OSError as exc:
                logger.warning("Refused settings restore: app=%s reason=process_check_failed (%s)", app_key, exc)
                raise AppRunningError(
                    f"Couldn't check whether {APP_SPECS[app_key].display_name} is running, so nothing was restored.  "
                    "Close it and try again."
                ) from exc
            if running:
                msg = running_app_error_message(app_key)
                logger.warning("Refused settings restore: app=%s reason=app_running", app_key)
                raise AppRunningError(msg)

            source_dir = self._source_dirs.get(app_key)
            if source_dir is None:
                raise BackupRestoreError(f"No settings directory configured for {app_key}")

            with tempfile.TemporaryDirectory(prefix="hd-backup-restore-") as tmp_dir:
                extracted_dir = Path(tmp_dir)
                manifest = self._extract_and_verify_archive(app_key, zip_path, extracted_dir)

                safety_version: BackupVersion | None = None
                if source_dir.exists():
                    safety_outcome = self.backup_app(app_key, force=True, before_restore=True)
                    if safety_outcome.status != "saved":
                        raise BackupRestoreError(
                            f"Failed to create pre-restore safety backup ({safety_outcome.reason})"
                        )
                    safety_version = safety_outcome.version

                try:
                    self._apply_verified_tree(source_dir, extracted_dir, manifest)
                except Exception as exc:
                    logger.error(
                        "Restore failed partway for %s (%s); restoring safety backup",
                        app_key,
                        exc,
                    )
                    try:
                        self._rollback_from_safety(app_key, source_dir, safety_version)
                    except Exception as rollback_exc:
                        logger.error(
                            "Safety backup rollback also failed for %s (%s)",
                            app_key,
                            rollback_exc,
                        )
                        raise BackupRestoreError(
                            f"Restore failed ({exc}) and safety rollback failed ({rollback_exc})"
                        ) from exc
                    raise BackupRestoreError(
                        f"Restore failed ({exc}); previous settings were restored from safety backup."
                    ) from exc

            logger.info(
                "Restored settings backup: app=%s version=%s files=%d",
                app_key,
                zip_path.stem,
                len(manifest.files),
            )
            return safety_version
