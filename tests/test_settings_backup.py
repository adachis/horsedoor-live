"""Tests for versioned PRISM/OBS settings backups, retention, rollback, and UI."""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import threading
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from horsedoor_live.app import HorseDoorApp
from horsedoor_live.logging_setup import configure_logging
from horsedoor_live.settings import InMemoryKeyring, SecretStore
from horsedoor_live.settings_backup import (
    AppRunningError,
    BackupRestoreError,
    BackupVerificationError,
    ProcessInfo,
    SettingsBackupManager,
    format_backup_datetime,
    is_streaming_app_running,
    list_running_processes,
)
from horsedoor_live.ui.backups_window import (
    format_version_changes,
    open_backups_window,
    open_restore_confirm_dialog,
)
from horsedoor_live.ui.tray import TrayController


def _write_file(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _populate_sample_settings(root: Path, *, stream_key: str = "live_secret_key_999") -> None:
    _write_file(root / "global.ini", "[General]\nName=Streamer\n")
    _write_file(root / "streaming_state.json", json.dumps({"active": False}))
    _write_file(root / "user.ini", "[User]\nTheme=Dark\n")
    _write_file(root / "basic" / "scenes" / "Main.json", json.dumps({"name": "Main", "sources": ["Cam"]}))
    _write_file(root / "basic" / "scenes" / "Main.json.bak", "{old backup}")
    _write_file(root / "basic" / "scenes" / "sceneCollection.config", "Main")
    _write_file(root / "basic" / "profiles" / "Default" / "basic.ini", "[Output]\nBitrate=6000\n")
    _write_file(root / "basic" / "profiles" / "Default" / "service.json", json.dumps({"key": stream_key}))
    _write_file(root / "user" / "prefs.json", json.dumps({"tips": False}))
    _write_file(root / "laboratory" / "lab.ini", "flag=1")
    _write_file(root / "remotecontrol" / "rc.json", json.dumps({"port": 9000}))
    _write_file(root / "plugin_config" / "obs-websocket" / "config.json", json.dumps({"password": "ws-secret-pw"}))
    _write_file(root / "plugin_config" / "rtmp-services" / "services.json", json.dumps({"services": []}))
    _write_file(root / "plugin_config" / "win-capture" / "hook.ini", "mode=1")
    _write_file(root / "plugin_config" / "text-freetype2" / "font.ini", "size=24")

    # Non-allowlisted folders that must NEVER be backed up.
    _write_file(root / "plugin_config" / "obs-browser" / "Cache" / "blob.bin", b"browser-cache")
    _write_file(root / "resources" / "overlay.mp4", b"huge-asset")
    _write_file(root / "Cache" / "data.bin", b"cache")
    _write_file(root / "crashDump" / "dump.dmp", b"dmp")
    _write_file(root / "crashes" / "crash.txt", "crash")
    _write_file(root / "logs" / "app.log", "log")
    _write_file(root / "updates" / "patch.bin", b"upd")
    _write_file(root / "profiler_data" / "prof.json", "{}")
    _write_file(root / "blockDump" / "block.dmp", b"blk")
    _write_file(root / "drawpen" / "pen.dat", b"pen")
    _write_file(root / "naver_shopping" / "shop.dat", b"shop")
    _write_file(root / "prism_host_proc" / "host.dat", b"host")
    _write_file(root / "safe_mode", "0")
    _write_file(root / "brand_new_10gb_folder" / "big.dat", b"never-include")


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: int) -> datetime:
        self.now = self.now + timedelta(**kwargs)
        return self.now


def test_allowlist_and_manifest_excludes_cache_and_resources(tmp_path: Path):
    prism_dir = tmp_path / "appdata" / "PRISMLiveStudio"
    obs_dir = tmp_path / "appdata" / "obs-studio"
    _populate_sample_settings(prism_dir)
    _write_file(obs_dir / "global.ini", "[OBS]\n")
    _write_file(obs_dir / "basic" / "scenes" / "OBS_Main.json", json.dumps({"name": "OBS_Main"}))
    _write_file(obs_dir / "plugin_config" / "obs-browser" / "cache.dat", b"skip")
    _write_file(obs_dir / "logs" / "obs.log", "skip")

    tz = timezone(timedelta(hours=-8))
    clock = _FakeClock(datetime(2026, 12, 12, 15, 4, 5, tzinfo=tz))
    base_dir = tmp_path / "local" / "HorseDoorLive"

    manager = SettingsBackupManager(
        base_dir=base_dir,
        source_dirs={"prism": prism_dir, "obs": obs_dir},
        clock=clock,
        process_lister=lambda: [],
    )
    outcomes = manager.backup_all()
    assert [o.status for o in outcomes] == ["saved", "saved"]

    prism_zip = base_dir / "settings-backups" / "prism" / "20261212-150405.zip"
    obs_zip = base_dir / "settings-backups" / "obs" / "20261212-150405.zip"
    assert prism_zip.is_file()
    assert obs_zip.is_file()

    with zipfile.ZipFile(prism_zip, "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "global.ini" in names
        assert "streaming_state.json" in names
        assert "user.ini" in names
        assert "basic/scenes/Main.json" in names
        assert "basic/scenes/Main.json.bak" in names
        assert "basic/scenes/sceneCollection.config" in names
        assert "basic/profiles/Default/service.json" in names
        assert "user/prefs.json" in names
        assert "laboratory/lab.ini" in names
        assert "remotecontrol/rc.json" in names
        assert "plugin_config/obs-websocket/config.json" in names
        assert "plugin_config/rtmp-services/services.json" in names
        assert "plugin_config/win-capture/hook.ini" in names
        assert "plugin_config/text-freetype2/font.ini" in names

        for excluded_prefix in (
            "plugin_config/obs-browser/",
            "resources/",
            "Cache/",
            "crashDump/",
            "crashes/",
            "logs/",
            "updates/",
            "profiler_data/",
            "blockDump/",
            "drawpen/",
            "naver_shopping/",
            "prism_host_proc/",
            "safe_mode",
            "brand_new_10gb_folder/",
        ):
            assert not any(n.startswith(excluded_prefix) for n in names), f"Unexpected {excluded_prefix}"

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["app"] == "prism"
        assert manifest["created_utc"].endswith("+00:00")
        assert manifest["created_local"].endswith("-08:00")
        assert manifest["source_folder"] == str(prism_dir)
        assert manifest["app_version"]
        assert len(manifest["content_hash"]) == 64
        assert len(manifest["files"]) == 15
        for entry in manifest["files"]:
            assert {"path", "size", "sha256"} <= set(entry)


def test_skips_files_over_20_mb_and_logs_without_contents(tmp_path: Path):
    log_dir = tmp_path / "local" / "HorseDoorLive" / "logs"
    configure_logging(logs_dir=log_dir)

    prism_dir = tmp_path / "appdata" / "PRISMLiveStudio"
    _populate_sample_settings(prism_dir, stream_key="super_secret_stream_key_XYZ")
    oversized = prism_dir / "basic" / "scenes" / "huge_asset.bin"
    _write_file(oversized, b"x" * (20 * 1024 * 1024 + 1))

    manager = SettingsBackupManager(
        base_dir=tmp_path / "local" / "HorseDoorLive",
        source_dirs={"prism": prism_dir},
        clock=_FakeClock(datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)),
        process_lister=lambda: [],
    )
    outcome = manager.backup_app("prism")
    assert outcome.status == "saved"
    assert outcome.version is not None

    with zipfile.ZipFile(outcome.version.zip_path, "r") as zf:
        assert "basic/scenes/huge_asset.bin" not in zf.namelist()
        assert "basic/scenes/Main.json" in zf.namelist()

    for handler in list(logging.getLogger("horsedoor_live").handlers):
        handler.flush()
        handler.close()
        logging.getLogger("horsedoor_live").removeHandler(handler)

    log_text = (log_dir / "horsedoor-live.log").read_text(encoding="utf-8")
    assert "Skipping oversized settings file" in log_text
    assert "Saved settings backup" in log_text
    assert "super_secret_stream_key_XYZ" not in log_text
    assert "ws-secret-pw" not in log_text


def test_deduplication_saves_only_when_content_changes(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    _populate_sample_settings(prism_dir)
    clock = _FakeClock(datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc))

    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=clock,
        process_lister=lambda: [],
    )

    first = manager.backup_app("prism")
    assert first.status == "saved"

    clock.advance(minutes=30)
    unchanged = manager.backup_app("prism")
    assert unchanged.status == "skipped_unchanged"
    assert len(manager.list_versions("prism")) == 1

    # Change a non-allowlisted file -> still unchanged.
    _write_file(prism_dir / "resources" / "new_asset.bin", b"ignored")
    clock.advance(minutes=30)
    still_unchanged = manager.backup_app("prism")
    assert still_unchanged.status == "skipped_unchanged"
    assert len(manager.list_versions("prism")) == 1

    # Change an allowlisted file -> saves a new version.
    _write_file(prism_dir / "basic" / "scenes" / "Main.json", json.dumps({"name": "Main", "v": 2}))
    clock.advance(minutes=30)
    second = manager.backup_app("prism")
    assert second.status == "saved"
    versions = manager.list_versions("prism")
    assert len(versions) == 2
    assert versions[0].changed_scenes == ("Main",)
    assert versions[1].changed_scenes is None


def test_json_parse_retry_succeeds_and_persistent_broken_json_skips(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    scene_file = _write_file(prism_dir / "basic" / "scenes" / "Main.json", "{broken json")
    _write_file(prism_dir / "global.ini", "[General]\n")

    sleeps: list[float] = []

    def _fix_on_sleep(delay: float) -> None:
        sleeps.append(delay)
        scene_file.write_text(json.dumps({"fixed": True}), encoding="utf-8")

    clock = _FakeClock(datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc))
    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=clock,
        sleep_fn=_fix_on_sleep,
        process_lister=lambda: [],
    )
    res_retry_ok = manager.backup_app("prism")
    assert sleeps == [10.0]
    assert res_retry_ok.status == "saved"

    # Now break a profile JSON persistently across both attempts -> must skip.
    sleeps2: list[float] = []
    _write_file(prism_dir / "basic" / "profiles" / "Default" / "meta.json", "{still broken")
    clock.advance(minutes=30)
    manager2 = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=clock,
        sleep_fn=sleeps2.append,
        process_lister=lambda: [],
    )
    res_skip = manager2.backup_app("prism")
    assert sleeps2 == [10.0]
    assert res_skip.status == "skipped_invalid_json"
    assert len(manager2.list_versions("prism")) == 1


def test_locked_file_retries_and_skips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prism_dir = tmp_path / "PRISMLiveStudio"
    locked_target = _write_file(prism_dir / "basic" / "profiles" / "Default" / "service.json", '{"key":"k"}')
    _write_file(prism_dir / "global.ini", "[General]\n")

    orig_open = Path.open
    sleeps: list[float] = []

    def _always_locked(self: Path, *args, **kwargs):
        if self == locked_target:
            raise PermissionError("file in use")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _always_locked)

    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=_FakeClock(datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)),
        sleep_fn=sleeps.append,
        process_lister=lambda: [],
    )
    outcome = manager.backup_app("prism")
    assert sleeps == [10.0]
    assert outcome.status == "skipped_locked"
    assert manager.list_versions("prism") == []


def test_retention_by_age_newest_exception_and_size_cap(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    obs_dir = tmp_path / "obs-studio"
    _write_file(prism_dir / "global.ini", "v1")
    _write_file(obs_dir / "global.ini", "obs-v1")

    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    clock = _FakeClock(start)

    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir, "obs": obs_dir},
        clock=clock,
        process_lister=lambda: [],
        max_total_bytes=10_000_000,
    )

    # Create PRISM v1 (day 0) and v2 (day 10), and OBS v1 (day 0).
    assert manager.backup_app("prism").status == "saved"
    assert manager.backup_app("obs").status == "saved"
    clock.advance(days=10)
    _write_file(prism_dir / "global.ini", "v2")
    assert manager.backup_app("prism").status == "saved"

    # Jump 300 days later (> 183 days for all existing versions).
    # Enforce retention: PRISM v1 (>183d) must be deleted, PRISM v2 (newest) & OBS v1 (newest) kept!
    clock.advance(days=300)
    deleted = manager.enforce_retention()
    assert len(deleted) == 1
    assert [v.version_name for v in manager.list_versions("prism")] == ["20260111-120000"]
    assert [v.version_name for v in manager.list_versions("obs")] == ["20260101-120000"]

    # Now test size cap: add 3 recent incompressible versions so total exceeds a tight cap.
    _write_file(prism_dir / "user" / "blob.bin", os.urandom(4000))
    clock.advance(days=1)
    assert manager.backup_app("prism").status == "saved"
    _write_file(prism_dir / "user" / "blob.bin", os.urandom(4000))
    clock.advance(days=1)
    assert manager.backup_app("prism").status == "saved"
    _write_file(prism_dir / "user" / "blob.bin", os.urandom(4000))
    clock.advance(days=1)
    assert manager.backup_app("prism").status == "saved"

    versions_before = manager.list_versions("prism")
    assert len(versions_before) == 3
    newest_prism = versions_before[0]
    newest_obs = manager.list_versions("obs")[0]
    min_kept_bytes = newest_prism.zip_size + newest_obs.zip_size

    capped_manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir, "obs": obs_dir},
        clock=clock,
        process_lister=lambda: [],
        max_total_bytes=min_kept_bytes + 50,
    )
    deleted_cap = capped_manager.enforce_retention()
    assert len(deleted_cap) == 2
    assert [v.zip_path for v in capped_manager.list_versions("prism")] == [newest_prism.zip_path]
    assert [v.zip_path for v in capped_manager.list_versions("obs")] == [newest_obs.zip_path]


def test_running_process_detection_distinguishes_prism_obs64_from_obs_studio():
    prism_obs = [ProcessInfo("obs64.exe", r"C:\Users\alice\AppData\Local\PRISMLiveStudio\bin\64bit\obs64.exe")]
    assert is_streaming_app_running("obs", processes=prism_obs) is False
    assert is_streaming_app_running("prism", processes=prism_obs) is False

    real_obs = [ProcessInfo("obs64.exe", r"C:\Program Files\obs-studio\bin\64bit\obs64.exe")]
    assert is_streaming_app_running("obs", processes=real_obs) is True

    prism_proc = [ProcessInfo("PRISMLiveStudio.exe", r"C:\Users\alice\AppData\Local\PRISMLiveStudio\bin\64bit\PRISMLiveStudio.exe")]
    assert is_streaming_app_running("prism", processes=prism_proc) is True


@pytest.mark.skipif(os.name != "nt", reason="lists processes with Win32 APIs")
def test_list_running_processes_reads_executable_paths_on_windows():
    real_procs = list_running_processes()
    assert isinstance(real_procs, list)
    assert any(p.executable_path for p in real_procs)


def test_restore_refused_while_running_and_allows_prism_obs64_for_obs(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    obs_dir = tmp_path / "obs-studio"
    _write_file(prism_dir / "global.ini", "prism=1")
    _write_file(obs_dir / "global.ini", "obs=1")

    running_procs: list[ProcessInfo] = []
    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir, "obs": obs_dir},
        clock=_FakeClock(datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)),
        process_lister=lambda: running_procs,
    )
    prism_v1 = manager.backup_app("prism").version
    obs_v1 = manager.backup_app("obs").version
    assert prism_v1 is not None and obs_v1 is not None

    running_procs[:] = [
        ProcessInfo("PRISMLiveStudio.exe", r"C:\Users\alice\AppData\Local\PRISMLiveStudio\bin\64bit\PRISMLiveStudio.exe"),
        ProcessInfo("obs64.exe", r"C:\Users\alice\AppData\Local\PRISMLiveStudio\bin\64bit\obs64.exe"),
    ]
    with pytest.raises(AppRunningError, match=r"Close PRISM Live Studio, then try again\."):
        manager.restore_backup("prism", prism_v1.zip_path)

    # PRISM's obs64.exe must NOT block restoring OBS Studio.
    _write_file(obs_dir / "global.ini", "obs=changed")
    safety = manager.restore_backup("obs", obs_v1.zip_path)
    assert safety is not None
    assert (obs_dir / "global.ini").read_text(encoding="utf-8") == "obs=1"

    # Real OBS Studio obs64.exe MUST block restoring OBS Studio.
    running_procs[:] = [ProcessInfo("obs64.exe", r"C:\Program Files\obs-studio\bin\64bit\obs64.exe")]
    with pytest.raises(AppRunningError, match=r"Close OBS Studio, then try again\."):
        manager.restore_backup("obs", obs_v1.zip_path)


def test_exact_restore_safety_backup_and_untouched_non_allowlisted(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    _populate_sample_settings(prism_dir)
    clock = _FakeClock(datetime(2026, 12, 12, 13, 0, 0, tzinfo=timezone.utc))
    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=clock,
        process_lister=lambda: [],
    )
    v1 = manager.backup_app("prism").version
    assert v1 is not None

    # Mutate settings: modify scene, add extra allowlisted file, and keep non-allowlisted files.
    _write_file(prism_dir / "basic" / "scenes" / "Main.json", json.dumps({"name": "Main", "broken": True}))
    extra_allowlisted = _write_file(prism_dir / "basic" / "scenes" / "ExtraScene.json", json.dumps({"extra": 1}))
    untouched_browser = _write_file(prism_dir / "plugin_config" / "obs-browser" / "Cache" / "keep.bin", b"stay")
    untouched_resource = _write_file(prism_dir / "resources" / "keep_asset.mp4", b"asset-stay")

    clock.advance(minutes=5)
    safety = manager.restore_backup("prism", v1.zip_path)
    assert safety is not None
    assert safety.manifest.before_restore is True
    assert "[before restore]" in format_version_changes(safety)

    # Extra allowlisted file must be deleted, original scene restored, non-allowlisted untouched.
    assert not extra_allowlisted.exists()
    assert json.loads((prism_dir / "basic" / "scenes" / "Main.json").read_text(encoding="utf-8")) == {
        "name": "Main",
        "sources": ["Cam"],
    }
    assert untouched_browser.read_bytes() == b"stay"
    assert untouched_resource.read_bytes() == b"asset-stay"

    # Restoring when current state matches an existing backup still saves a "before restore" safety backup.
    clock.advance(minutes=5)
    safety2 = manager.restore_backup("prism", v1.zip_path)
    assert safety2 is not None
    assert safety2.manifest.before_restore is True


def test_restore_aborts_on_hash_mismatch_without_touching_settings(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    _write_file(prism_dir / "global.ini", "original=1")
    _write_file(prism_dir / "basic" / "scenes" / "Main.json", json.dumps({"name": "Main"}))

    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=_FakeClock(datetime(2026, 12, 12, 13, 0, 0, tzinfo=timezone.utc)),
        process_lister=lambda: [],
    )
    v1 = manager.backup_app("prism").version
    assert v1 is not None

    # Corrupt a file inside the zip while keeping manifest.json unchanged.
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(v1.zip_path, "r") as src_zf, zipfile.ZipFile(tampered, "w") as dst_zf:
        for item in src_zf.infolist():
            data = b"TAMPERED" if item.filename == "global.ini" else src_zf.read(item.filename)
            dst_zf.writestr(item.filename, data)

    _write_file(prism_dir / "global.ini", "current=2")
    with pytest.raises(BackupVerificationError, match="SHA-256"):
        manager.restore_backup("prism", tampered)

    assert (prism_dir / "global.ini").read_text(encoding="utf-8") == "current=2"


def test_restore_failure_partway_puts_safety_backup_back(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    _write_file(prism_dir / "global.ini", "v1_global")
    _write_file(prism_dir / "user.ini", "v1_user")

    clock = _FakeClock(datetime(2026, 12, 12, 13, 0, 0, tzinfo=timezone.utc))
    init_mgr = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=clock,
        process_lister=lambda: [],
    )
    v1 = init_mgr.backup_app("prism").version
    assert v1 is not None

    # Mutate current state: edit both files and add an extra allowlisted file.
    _write_file(prism_dir / "global.ini", "current_global")
    _write_file(prism_dir / "user.ini", "current_user")
    extra = _write_file(prism_dir / "basic" / "scenes" / "CurrentOnly.json", json.dumps({"curr": True}))

    copy_calls = [0]

    def _flaky_copy(src: Path, dst: Path) -> object:
        copy_calls[0] += 1
        if copy_calls[0] >= 2:
            raise OSError("Simulated disk write failure")
        return shutil.copy2(src, dst)

    clock.advance(minutes=5)
    failing_mgr = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=clock,
        process_lister=lambda: [],
        copy_file_fn=_flaky_copy,
    )
    with pytest.raises(BackupRestoreError, match="previous settings were restored"):
        failing_mgr.restore_backup("prism", v1.zip_path)

    # Both modified files and the deleted extra file must be back to pre-restore state!
    assert (prism_dir / "global.ini").read_text(encoding="utf-8") == "current_global"
    assert (prism_dir / "user.ini").read_text(encoding="utf-8") == "current_user"
    assert extra.exists()
    assert json.loads(extra.read_text(encoding="utf-8")) == {"curr": True}


def test_tray_menu_and_backups_window_ui(tmp_path: Path):
    # Verify TrayController includes "Settings backups..." near "Open log folder".
    tray = TrayController(
        on_open_settings=lambda: None,
        on_check_updates=lambda: None,
        on_quit=lambda: None,
        on_open_settings_backups=lambda: None,
    )
    menu_items = list(tray._build_menu().items)
    texts = [getattr(item, "text", None) for item in menu_items]
    assert "Settings backups..." in texts
    assert "Open log folder" in texts
    assert abs(texts.index("Settings backups...") - texts.index("Open log folder")) == 1

    prism_dir = tmp_path / "PRISMLiveStudio"
    _write_file(prism_dir / "global.ini", "g1")
    _write_file(prism_dir / "basic" / "scenes" / "Main.json", json.dumps({"v": 1}))

    clock = _FakeClock(datetime(2026, 12, 12, 15, 4, 0, tzinfo=timezone(timedelta(hours=-8))))
    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir, "obs": tmp_path / "missing-obs"},
        clock=clock,
        process_lister=lambda: [],
    )
    v1 = manager.backup_app("prism").version
    assert v1 is not None
    assert format_backup_datetime(v1.created_local_dt) == "Sat Dec 12, 3:04 PM"

    clock.advance(minutes=30)
    _write_file(prism_dir / "basic" / "scenes" / "Main.json", json.dumps({"v": 2}))
    v2 = manager.backup_app("prism").version
    assert v2 is not None

    # Modify settings on disk so we can verify selecting in UI does not restore.
    _write_file(prism_dir / "global.ini", "unsaved_live_change")

    observed: dict[str, object] = {}

    def _inspect_window(root) -> None:
        from tkinter import ttk

        combos = [w for w in root.winfo_children()[0].winfo_children() if isinstance(w, ttk.Combobox)]
        # Combobox is inside app_row frame.
        for child in root.winfo_children()[0].winfo_children():
            for sub in child.winfo_children():
                if isinstance(sub, ttk.Combobox):
                    combos.append(sub)
        observed["apps"] = list(combos[0]["values"])
        observed["selected_app"] = combos[0].get()

        trees = []
        for child in root.winfo_children()[0].winfo_children():
            for sub in child.winfo_children():
                if isinstance(sub, ttk.Treeview):
                    trees.append(sub)
        tree = trees[0]
        rows = [tree.item(iid, "values") for iid in tree.get_children()]
        observed["rows"] = rows
        # Select first item and verify no restore occurs.
        tree.selection_set(tree.get_children()[0])
        root.update()

        # Verify confirmation dialog focus & Enter behavior.
        confirm_obs: dict[str, object] = {}

        def _inspect_confirm(dialog, widgets) -> None:
            confirm_obs["text"] = widgets["message"].cget("text")
            focused = dialog.focus_get()
            confirm_obs["focus_not_restore"] = focused is not widgets["restore"]
            confirm_obs["cancel_default"] = widgets["cancel"].cget("default")
            confirm_obs["restore_default"] = widgets["restore"].cget("default")
            confirm_obs["restore_text"] = widgets["restore"].cget("text")
            confirm_obs["cancel_text"] = widgets["cancel"].cget("text")
            widgets["dialog"].event_generate("<Return>")
            widgets["dialog"].event_generate("<KP_Enter>")
            widgets["restore"].focus_set()
            widgets["restore"].event_generate("<Return>")
            dialog.update()
            confirm_obs["still_open_after_enter"] = bool(dialog.winfo_exists())
            widgets["cancel"].invoke()

        confirmed = open_restore_confirm_dialog(
            root,
            app_display_name="PRISM Live Studio",
            version_when="Sat Dec 12, 3:04 PM",
            on_ready=_inspect_confirm,
        )
        confirm_obs["confirmed"] = confirmed
        observed["confirm"] = confirm_obs

    open_backups_window(manager, on_ready=_inspect_window, auto_close_ms=3000)

    assert observed["apps"] == ["PRISM Live Studio"]
    assert observed["selected_app"] == "PRISM Live Studio"
    rows = observed["rows"]
    assert len(rows) == 2
    assert rows[0][0] == "Sat Dec 12, 3:34 PM"
    assert rows[0][1] == "2 files"
    assert rows[0][2] == "Main"
    assert rows[1][0] == "Sat Dec 12, 3:04 PM"
    assert rows[1][2] == "Initial backup"

    # Selecting a row never restored settings.
    assert (prism_dir / "global.ini").read_text(encoding="utf-8") == "unsaved_live_change"

    confirm = observed["confirm"]
    assert "PRISM Live Studio" in confirm["text"]
    assert "Sat Dec 12, 3:04 PM" in confirm["text"]
    assert "backed up first" in confirm["text"]
    assert confirm["restore_text"] == "Restore"
    assert confirm["cancel_text"] == "Cancel"
    assert confirm["cancel_default"] == "active"
    assert confirm["restore_default"] == "normal"
    assert confirm["focus_not_restore"] is True
    assert confirm["still_open_after_enter"] is True
    assert confirm["confirmed"] is False


@pytest.mark.asyncio
async def test_app_backup_loop_runs_on_background_and_stops(tmp_path: Path):
    import asyncio

    prism_dir = tmp_path / "PRISMLiveStudio"
    _write_file(prism_dir / "global.ini", "g=1")
    _write_file(prism_dir / "basic" / "scenes" / "Main.json", json.dumps({"ok": True}))

    mgr = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir},
        clock=_FakeClock(datetime(2026, 12, 12, 14, 0, 0, tzinfo=timezone.utc)),
        process_lister=lambda: [],
    )
    app = HorseDoorApp(
        base_dir=tmp_path / "local",
        secrets=SecretStore(backend=InMemoryKeyring()),
        backup_manager=mgr,
    )

    task = asyncio.create_task(app._backup_loop(initial_delay_seconds=0.05, interval_seconds=60.0))
    for _ in range(40):
        if mgr.list_versions("prism"):
            break
        await asyncio.sleep(0.05)

    assert len(mgr.list_versions("prism")) == 1
    app.shutdown()
    await asyncio.wait_for(task, timeout=2.0)


def test_restore_refused_when_process_check_fails(tmp_path: Path):
    prism_dir = tmp_path / "PRISMLiveStudio"
    _write_file(prism_dir / "global.ini", "prism=1")

    def failing_lister() -> list[ProcessInfo]:
        raise OSError(5, "Could not list running processes")

    manager = SettingsBackupManager(
        base_dir=tmp_path / "local",
        source_dirs={"prism": prism_dir, "obs": tmp_path / "obs-studio"},
        clock=_FakeClock(datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)),
        process_lister=failing_lister,
    )
    version = manager.backup_app("prism").version
    assert version is not None
    _write_file(prism_dir / "global.ini", "prism=changed")

    with pytest.raises(AppRunningError, match=r"Couldn't check whether PRISM Live Studio is running"):
        manager.restore_backup("prism", version.zip_path)
    assert (prism_dir / "global.ini").read_text(encoding="utf-8") == "prism=changed"
