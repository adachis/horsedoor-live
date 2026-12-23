"""Tests for restarting after an update and for running from the stable app\\current\\ folder."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from horsedoor_live import app as app_module
from horsedoor_live import launcher
from horsedoor_live.app import HorseDoorApp
from horsedoor_live.main import parse_args
from horsedoor_live.updater import (
    CURRENT_DIR_NAME,
    CURRENT_VERSION_FILE,
    VERIFIED_MARKER,
    list_installed_versions,
    prune_old_versions,
    stage_current_version,
)


def _make_version(base_dir: Path, version: str, *, verified: bool = True) -> Path:
    vdir = base_dir / "app" / version
    (vdir / "_internal").mkdir(parents=True)
    (vdir / "HorseDoorLive.exe").write_text(f"exe-{version}", encoding="utf-8")
    (vdir / "_internal" / "lib.dll").write_text(f"lib-{version}", encoding="utf-8")
    if verified:
        (vdir / VERIFIED_MARKER).write_text("ok\n", encoding="utf-8")
    return vdir / "HorseDoorLive.exe"


def test_pop_after_pid_strips_launcher_arguments():
    assert launcher.pop_after_pid(["--after-pid", "42", "--wait"]) == (42, ["--wait"])
    assert launcher.pop_after_pid(["--after-pid=7"]) == (7, [])
    assert launcher.pop_after_pid(["--wait"]) == (None, ["--wait"])
    assert launcher.pop_after_pid(["--after-pid", "nope"]) == (None, [])
    assert launcher.pop_after_pid(["--after-pid"]) == (None, [])


def test_app_ignores_launcher_only_arguments():
    args = parse_args(["--after-pid", "1234", "--wait"])
    assert not args.self_test
    assert parse_args(["--self-test", "--after-pid", "9"]).self_test


def test_stage_current_copies_the_version_and_keeps_one_exe_path(tmp_path):
    exe_040 = _make_version(tmp_path, "0.4.0")
    current_exe = stage_current_version(exe_040, base_dir=tmp_path)

    current = tmp_path / "app" / CURRENT_DIR_NAME
    assert current_exe == current / "HorseDoorLive.exe"
    assert current_exe.read_text(encoding="utf-8") == "exe-0.4.0"
    assert (current / "_internal" / "lib.dll").read_text(encoding="utf-8") == "lib-0.4.0"
    assert (current / CURRENT_VERSION_FILE).read_text(encoding="utf-8").strip() == "0.4.0"
    assert not (current / VERIFIED_MARKER).exists()

    # Same version again: no copy, same path.
    (current / "_internal" / "lib.dll").write_text("untouched", encoding="utf-8")
    assert stage_current_version(exe_040, base_dir=tmp_path) == current_exe
    assert (current / "_internal" / "lib.dll").read_text(encoding="utf-8") == "untouched"

    # A newer version replaces the contents but keeps the exe path.
    exe_041 = _make_version(tmp_path, "0.4.1")
    assert stage_current_version(exe_041, base_dir=tmp_path) == current_exe
    assert current_exe.read_text(encoding="utf-8") == "exe-0.4.1"
    assert (current / "_internal" / "lib.dll").read_text(encoding="utf-8") == "lib-0.4.1"
    assert sorted(p.name for p in (tmp_path / "app").iterdir()) == ["0.4.0", "0.4.1", CURRENT_DIR_NAME]


def test_stage_current_falls_back_to_the_version_folder_when_current_is_in_use(tmp_path, monkeypatch):
    exe_040 = _make_version(tmp_path, "0.4.0")
    current_exe = stage_current_version(exe_040, base_dir=tmp_path)
    exe_041 = _make_version(tmp_path, "0.4.1")

    real_rename = Path.rename

    def _rename(self, target):
        if self.name == CURRENT_DIR_NAME:
            raise PermissionError("in use")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", _rename)
    assert stage_current_version(exe_041, base_dir=tmp_path) == exe_041
    # The running copy is untouched and no staging folders are left behind.
    assert current_exe.read_text(encoding="utf-8") == "exe-0.4.0"
    assert sorted(p.name for p in (tmp_path / "app").iterdir()) == ["0.4.0", "0.4.1", CURRENT_DIR_NAME]


def test_stage_current_restores_current_if_the_swap_fails_halfway(tmp_path, monkeypatch):
    exe_040 = _make_version(tmp_path, "0.4.0")
    current_exe = stage_current_version(exe_040, base_dir=tmp_path)
    exe_041 = _make_version(tmp_path, "0.4.1")

    real_rename = Path.rename

    def _rename(self, target):
        if Path(target).name == CURRENT_DIR_NAME and self.name.startswith(".current-new-"):
            raise PermissionError("blocked")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", _rename)
    assert stage_current_version(exe_041, base_dir=tmp_path) == exe_041
    assert current_exe.read_text(encoding="utf-8") == "exe-0.4.0"
    assert sorted(p.name for p in (tmp_path / "app").iterdir()) == ["0.4.0", "0.4.1", CURRENT_DIR_NAME]


def test_prune_and_version_listing_ignore_the_current_folder(tmp_path):
    for ver in ("0.3.8", "0.3.9", "0.4.0"):
        _make_version(tmp_path, ver)
    stage_current_version(tmp_path / "app" / "0.4.0" / "HorseDoorLive.exe", base_dir=tmp_path)

    assert list_installed_versions(tmp_path) == ["0.4.0", "0.3.9", "0.3.8"]
    assert prune_old_versions(tmp_path, keep_count=2) == ["0.3.8"]
    assert (tmp_path / "app" / CURRENT_DIR_NAME / "HorseDoorLive.exe").exists()


def test_launcher_waits_for_the_old_process_and_starts_the_current_copy(tmp_path, monkeypatch):
    real_select = launcher.select_launch_version
    monkeypatch.setattr(
        launcher,
        "select_launch_version",
        lambda base_dir=None: real_select(base_dir, self_test_runner=lambda p: "0.4.1" not in str(p)),
    )
    _make_version(tmp_path, "0.4.0")
    _make_version(tmp_path, "0.4.1", verified=False)
    waited: list[int] = []
    started: list[tuple[list[str], str]] = []

    def _popen(cmd, cwd=None, **_kwargs):
        started.append((list(cmd), cwd))
        return SimpleNamespace(wait=lambda: 0)

    rc = launcher.main(
        ["--after-pid", "4242"],
        base_dir=tmp_path,
        wait_for_exit=waited.append,
        popen=_popen,
    )

    assert rc == 0
    assert waited == [4242]
    current = tmp_path / "app" / CURRENT_DIR_NAME
    # 0.4.1 fails its first-start self-test, so 0.4.0 runs, from the stable folder.
    assert started == [([str(current / "HorseDoorLive.exe")], str(current))]
    assert (current / CURRENT_VERSION_FILE).read_text(encoding="utf-8").strip() == "0.4.0"


def test_restart_into_update_starts_the_launcher_directly(tmp_path, monkeypatch):
    launcher_path = tmp_path / "HorseDoorLive.exe"
    launcher_path.write_text("launcher", encoding="utf-8")
    spawned: list[list[str]] = []
    calls: list[str] = []
    fake_app = SimpleNamespace(
        _base_dir=tmp_path,
        shutdown=lambda: calls.append("shutdown"),
        _tray=SimpleNamespace(stop=lambda: calls.append("tray.stop")),
    )
    monkeypatch.setattr(app_module, "_is_windows", lambda: True)
    monkeypatch.setattr(app_module, "spawn_detached", lambda cmd: spawned.append(list(cmd)))

    HorseDoorApp._restart_into_update(fake_app, "0.4.1")

    assert spawned == [[str(launcher_path), "--after-pid", str(os.getpid())]]
    assert calls == ["shutdown", "tray.stop"]


def test_restart_into_update_keeps_running_when_the_launcher_cannot_start(tmp_path, monkeypatch):
    (tmp_path / "HorseDoorLive.exe").write_text("launcher", encoding="utf-8")
    calls: list[str] = []
    fake_app = SimpleNamespace(
        _base_dir=tmp_path,
        shutdown=lambda: calls.append("shutdown"),
        _tray=SimpleNamespace(stop=lambda: calls.append("tray.stop")),
    )

    def _fail(_cmd):
        raise OSError("blocked")

    monkeypatch.setattr(app_module, "_is_windows", lambda: True)
    monkeypatch.setattr(app_module, "spawn_detached", _fail)
    HorseDoorApp._restart_into_update(fake_app, "0.4.1")
    assert calls == []


@pytest.mark.skipif(os.name != "nt", reason="exercises real Windows process creation")
def test_detached_launcher_starts_after_the_parent_exits(tmp_path):
    """End to end on Windows: a parent spawns the 'launcher' the way the app does, then exits."""
    marker = tmp_path / "started.txt"
    fake_launcher = tmp_path / "fake_launcher.py"
    fake_launcher.write_text(
        textwrap.dedent(
            f"""
            import sys, time
            from horsedoor_live.launcher import pop_after_pid, wait_for_process_exit
            pid, rest = pop_after_pid(sys.argv[1:])
            gone = wait_for_process_exit(pid, timeout=30)
            open({str(marker)!r}, "w").write(f"{{pid}} {{gone}} {{rest}}")
            """
        ),
        encoding="utf-8",
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        textwrap.dedent(
            f"""
            import os, sys, time
            from horsedoor_live.launcher import spawn_detached
            spawn_detached([sys.executable, {str(fake_launcher)!r}, "--after-pid", str(os.getpid())])
            time.sleep(1.5)
            print(os.getpid())
            """
        ),
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, str(parent)], capture_output=True, text=True, timeout=30, env=env)
    assert out.returncode == 0, out.stderr
    parent_pid = out.stdout.strip()

    deadline = time.monotonic() + 30
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert marker.exists(), "the detached launcher never ran"
    assert marker.read_text(encoding="utf-8") == f"{parent_pid} True []"


def test_launcher_gives_a_slow_exit_minutes_but_never_waits_forever(tmp_path, monkeypatch):
    """An old copy still closing holds the single-copy guard, so starting early would leave nothing running."""
    timeouts = []
    monkeypatch.setattr(
        launcher, "wait_for_process_exit",
        lambda pid, timeout=launcher.AFTER_PID_TIMEOUT_SECONDS: timeouts.append(timeout) or False,
    )
    _make_version(tmp_path, "0.4.2")
    started = []
    launcher.main(["--after-pid", "42"], base_dir=tmp_path, wait_for_exit=launcher.wait_for_process_exit,
                  popen=lambda cmd, **_kwargs: started.append(cmd))
    assert 300 <= timeouts[0] <= 600
    assert len(started) == 1


def test_an_update_replaces_current_when_the_app_started_the_launcher_from_there(tmp_path, monkeypatch):
    """The app runs in app\\current\\ and the launcher inherits that folder, which Windows then won't rename."""
    stage_current_version(_make_version(tmp_path, "0.4.1"), base_dir=tmp_path)
    _make_version(tmp_path, "0.4.2")
    current = tmp_path / "app" / CURRENT_DIR_NAME
    monkeypatch.chdir(current)

    started = []
    launcher.main([], base_dir=tmp_path, popen=lambda cmd, **kwargs: started.append((cmd, kwargs["cwd"])))

    assert started == [([str(current / "HorseDoorLive.exe")], str(current))]
    assert (current / "HorseDoorLive.exe").read_text(encoding="utf-8") == "exe-0.4.2"
    assert Path.cwd() == tmp_path.resolve()
