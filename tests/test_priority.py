"""HorseDoor Live must run at normal priority even when something starts it lower."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from horsedoor_live import launcher
from horsedoor_live.priority import (
    GPU_PRIORITY_BELOW_NORMAL,
    NORMAL_PRIORITY_CLASS,
    lower_gpu_priority,
    normal_priority_creationflags,
    raise_to_normal_priority,
)

IDLE = 0x00000040
BELOW_NORMAL = 0x00004000
ABOVE_NORMAL = 0x00008000
HIGH = 0x00000080
BELOW_NORMAL_PRIORITY_CLASS = BELOW_NORMAL


class FakeKernel32:
    def __init__(self, current: int, set_ok: bool = True) -> None:
        self.current = current
        self.set_ok = set_ok
        self.set_calls: list[int] = []

    def GetCurrentProcess(self) -> int:
        return -1

    def GetPriorityClass(self, _handle: int) -> int:
        return self.current

    def SetPriorityClass(self, _handle: int, value: int) -> bool:
        self.set_calls.append(value)
        if self.set_ok:
            self.current = value
        return self.set_ok


@pytest.mark.parametrize("start, name", [(BELOW_NORMAL, "below normal"), (IDLE, "idle")])
def test_a_lower_class_is_raised_to_normal(start, name):
    k = FakeKernel32(start)
    assert raise_to_normal_priority(k) == name
    assert k.set_calls == [NORMAL_PRIORITY_CLASS]


@pytest.mark.parametrize("start", [NORMAL_PRIORITY_CLASS, ABOVE_NORMAL, HIGH])
def test_normal_or_higher_is_left_alone(start):
    k = FakeKernel32(start)
    assert raise_to_normal_priority(k) is None
    assert k.set_calls == []


def test_a_refused_change_reports_nothing_raised():
    k = FakeKernel32(BELOW_NORMAL, set_ok=False)
    assert raise_to_normal_priority(k) is None


def test_spawn_detached_names_normal_priority_on_windows(monkeypatch):
    monkeypatch.setattr(launcher, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr("horsedoor_live.priority.os", SimpleNamespace(name="nt"))
    seen: list[int] = []

    def _popen(_cmd, creationflags=0, **_kwargs):
        seen.append(creationflags)
        return object()

    launcher.spawn_detached(["HorseDoorLive.exe"], popen=_popen)
    assert seen and seen[0] & NORMAL_PRIORITY_CLASS
    assert seen[0] & launcher._DETACHED_PROCESS


def test_launcher_starts_the_app_with_the_normal_priority_flag(tmp_path, monkeypatch):
    exe = tmp_path / "app" / "0.4.1" / "HorseDoorLive.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("app", encoding="utf-8")
    monkeypatch.setattr(launcher, "select_launch_version", lambda base_dir=None: exe)
    monkeypatch.setattr(launcher, "stage_current_version", lambda path, base_dir=None: path)
    seen: list[dict] = []

    def _popen(cmd, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(wait=lambda: 0)

    assert launcher.main([], base_dir=tmp_path, popen=_popen) == 0
    assert seen[0]["creationflags"] == normal_priority_creationflags()


@pytest.mark.skipif(os.name != "nt", reason="exercises real Windows priority classes")
def test_a_process_started_below_normal_raises_itself_and_its_children_run_normal(tmp_path):
    out = tmp_path / "classes.txt"
    child = tmp_path / "child.py"
    child.write_text(
        textwrap.dedent(
            f"""
            from horsedoor_live.priority import _load_kernel32
            k = _load_kernel32()
            open({str(out)!r}, "a").write("child %d\\n" % k.GetPriorityClass(k.GetCurrentProcess()))
            """
        ),
        encoding="utf-8",
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        textwrap.dedent(
            f"""
            import sys, time
            from horsedoor_live.priority import _load_kernel32, raise_to_normal_priority
            from horsedoor_live.launcher import spawn_detached
            k = _load_kernel32()
            before = k.GetPriorityClass(k.GetCurrentProcess())
            raised = raise_to_normal_priority()
            after = k.GetPriorityClass(k.GetCurrentProcess())
            open({str(out)!r}, "a").write("parent %d %s %d\\n" % (before, raised, after))
            # Drop back to below normal, as a scheduled task would leave it, before spawning.
            k.SetPriorityClass(k.GetCurrentProcess(), {BELOW_NORMAL_PRIORITY_CLASS})
            spawn_detached([sys.executable, {str(child)!r}])
            time.sleep(1.0)
            """
        ),
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run(
        [sys.executable, str(parent)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        creationflags=BELOW_NORMAL_PRIORITY_CLASS,
    )
    assert result.returncode == 0, result.stderr
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and "child" not in (out.read_text() if out.exists() else ""):
        time.sleep(0.2)
    lines = out.read_text().splitlines()
    assert lines[0] == f"parent {BELOW_NORMAL} below normal {NORMAL_PRIORITY_CLASS}"
    assert f"child {NORMAL_PRIORITY_CLASS}" in lines


def test_gpu_priority_is_lowered_through_the_scheduler_call():
    calls: list[tuple[int, int]] = []
    gdi = SimpleNamespace(D3DKMTSetProcessSchedulingPriorityClass=lambda h, c: calls.append((h, c)) or 0)
    assert lower_gpu_priority(gdi, FakeKernel32(NORMAL_PRIORITY_CLASS)) is True
    assert calls == [(-1, GPU_PRIORITY_BELOW_NORMAL)]
    failing = SimpleNamespace(D3DKMTSetProcessSchedulingPriorityClass=lambda h, c: -1073741811)
    assert lower_gpu_priority(failing, FakeKernel32(NORMAL_PRIORITY_CLASS)) is False


@pytest.mark.skipif(os.name != "nt", reason="exercises the real Windows GPU scheduler call")
def test_gpu_priority_really_drops_on_windows():
    import ctypes

    from horsedoor_live.priority import _load_gdi32, _load_kernel32

    gdi, k = _load_gdi32(), _load_kernel32()
    before = ctypes.c_int(-1)
    gdi.D3DKMTGetProcessSchedulingPriorityClass(k.GetCurrentProcess(), ctypes.byref(before))
    try:
        assert lower_gpu_priority() is True
        after = ctypes.c_int(-1)
        assert gdi.D3DKMTGetProcessSchedulingPriorityClass(k.GetCurrentProcess(), ctypes.byref(after)) == 0
        assert after.value == GPU_PRIORITY_BELOW_NORMAL
    finally:
        gdi.D3DKMTSetProcessSchedulingPriorityClass(k.GetCurrentProcess(), before.value)
