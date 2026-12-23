"""Exercise normal startup and restarts with a real Windows mutex."""

import ctypes
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="requires a Windows session mutex")

CHILD = r'''
import importlib.abc
import importlib.util
import sys
import types
from pathlib import Path

from horsedoor_live.main import main

folder = Path(sys.argv[1])
mode = sys.argv[2]

def mark(name, value=""):
    (folder / name).write_text(value, encoding="utf-8")

try:
    from horsedoor_live import single_instance
except ImportError:
    pass
else:
    assert single_instance.MUTEX_NAME == r"Local\HorseDoorLive-running"
    single_instance.MUTEX_NAME += "-" + sys.argv[3]
    single_instance._show_already_running = lambda: mark("message")
    import ctypes
    if mode == "unavailable":
        ctypes.WinDLL = lambda *args, **kwargs: types.SimpleNamespace(
            CreateMutexW=lambda *_: mark("mutex_failed"),
            WaitForSingleObject=lambda *_: None,
            ReleaseMutex=lambda *_: None,
            CloseHandle=lambda *_: None,
        )
    elif mode == "waiter":
        real_dll = ctypes.WinDLL

        def observed_dll(name):
            dll = real_dll(name)
            original_wait = dll.WaitForSingleObject
            original_wait.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD]
            original_wait.restype = ctypes.wintypes.DWORD

            def wait(*args):
                mark("waiting")
                return original_wait(*args)

            dll.WaitForSingleObject = wait
            return dll

        ctypes.WinDLL = observed_dll

class App:
    def __init__(self):
        mark("constructed")

    def run(self):
        mark("running")
        if mode in ("hold", "return", "raise"):
            sys.stdin.readline()
        if mode == "raise":
            raise ValueError("app failed")
        return 0

class StubApp(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "horsedoor_live.app":
            return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        mark("imported")
        module.HorseDoorApp = App
        module.run_self_test = lambda: 21
        module.run_speech_self_test = lambda path: 22

sys.meta_path.insert(0, StubApp())
for name, function, result in (
    ("overload", "run_load_probe", 23), ("speech.capture", "run_mic_probe", 24),
):
    module = types.ModuleType("horsedoor_live." + name)
    setattr(module, function, lambda *args, result=result: result)
    sys.modules[module.__name__] = module

try:
    result = main(sys.argv[4:])
except ValueError as exc:
    assert mode == "raise" and str(exc) == "app failed"
    result = 0
mark("returned")
if mode in ("return", "raise"):
    sys.stdin.readline()
sys.exit(result)
'''


@pytest.fixture
def launch(tmp_path):
    mutex_suffix = uuid4().hex

    @contextmanager
    def start(name, mode="normal", *args):
        folder = tmp_path / name
        folder.mkdir()
        with subprocess.Popen(
            [sys.executable, "-c", CHILD, str(folder), mode, mutex_suffix, *args],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                yield process, folder
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)

    return start


def wait_for_marker(process, folder, name):
    deadline = time.monotonic() + 10
    while not (folder / name).exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (folder / name).exists(), process.stderr.read() if process.poll() is not None else name


def finish_run(process):
    process.stdin.write("quit\n")
    process.stdin.flush()


def test_second_launch_waits_five_seconds_and_never_imports_app(launch):
    with launch("owner", "hold") as (owner, folder):
        wait_for_marker(owner, folder, "running")
        start = time.monotonic()
        with launch("duplicate") as (duplicate, other):
            assert duplicate.wait(timeout=10) == 0, duplicate.stderr.read()
            assert time.monotonic() - start >= 4.9
            assert {path.name for path in other.iterdir()} == {"message", "returned"}


@pytest.mark.parametrize("owner_exit", ["kill", "return", "raise"])
def test_waiting_launch_takes_over_when_mutex_is_released(launch, owner_exit):
    mode = "hold" if owner_exit == "kill" else owner_exit
    with launch("owner", mode) as (owner, folder):
        wait_for_marker(owner, folder, "running")
        with launch("successor", "waiter") as (successor, other):
            wait_for_marker(successor, other, "waiting")
            assert not (other / "imported").exists()
            if owner_exit == "kill":
                owner.kill()
                owner.wait(timeout=5)
            else:
                finish_run(owner)
                wait_for_marker(owner, folder, "returned")
                assert owner.poll() is None
            assert successor.wait(timeout=4) == 0, successor.stderr.read()
            assert {path.name for path in other.iterdir()} == {
                "waiting", "imported", "constructed", "running", "returned",
            }


@pytest.mark.parametrize(
    ("args", "result"),
    [(["--self-test"], 21), (["--speech-self-test", "probe.wav"], 22),
     (["--load-probe", "1"], 23), (["--mic-probe"], 24)],
)
def test_diagnostics_run_even_while_another_process_owns_the_mutex(launch, args, result):
    with launch("owner", "hold") as (owner, folder):
        wait_for_marker(owner, folder, "running")
        with launch("diagnostic", "normal", *args) as (diagnostic, other):
            assert diagnostic.wait(timeout=4) == result, diagnostic.stderr.read()
            assert not (other / "constructed").exists()
            assert not (other / "message").exists()


def test_mutex_creation_failure_allows_startup(launch):
    with launch("unavailable", "unavailable") as (process, folder):
        assert process.wait(timeout=4) == 0, process.stderr.read()
        assert (folder / "mutex_failed").exists()
        assert (folder / "running").exists()
        assert not (folder / "message").exists()


def test_duplicate_notice_uses_fifteen_second_native_timeout(monkeypatch):
    from horsedoor_live import single_instance

    calls = []

    def timeout_box(*args):
        calls.append(args)

    monkeypatch.setattr(ctypes, "WinDLL", lambda _: SimpleNamespace(MessageBoxTimeoutW=timeout_box))
    single_instance._show_already_running()
    assert calls == [(
        None,
        "HorseDoor Live is already running.  Look for its icon in the taskbar, near the clock.",
        "HorseDoor Live", 0, 0, 15000,
    )]


def test_duplicate_notice_fallback_does_not_wait_for_the_box(monkeypatch):
    from horsedoor_live import single_instance

    started = threading.Event()
    dismiss = threading.Event()

    def message_box(*_args):
        assert threading.current_thread().daemon
        started.set()
        dismiss.wait(timeout=4)

    monkeypatch.setattr(ctypes, "WinDLL", lambda _: SimpleNamespace(MessageBoxW=message_box))
    monkeypatch.setattr(single_instance, "_MESSAGE_TIMEOUT_MS", 50)
    start = time.monotonic()
    try:
        single_instance._show_already_running()
        assert started.wait(timeout=1)
        assert time.monotonic() - start < 1
    finally:
        dismiss.set()
