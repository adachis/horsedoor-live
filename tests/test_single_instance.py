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


def test_second_copy_under_restricted_non_admin_token_still_stops(tmp_path):
    """A normal copy in the same session still sees a mutex held by an elevated copy."""
    from horsedoor_live import single_instance

    if not ctypes.WinDLL("shell32").IsUserAnAdmin():
        pytest.skip("requires an elevated token to spawn a non-admin child")

    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    h_tok = wintypes.HANDLE()
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    assert advapi32.OpenProcessToken(k32.GetCurrentProcess(), 0xF01FF, ctypes.byref(h_tok))

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

    sid = ctypes.c_void_p()
    advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.ConvertStringSidToSidW.restype = wintypes.BOOL
    assert advapi32.ConvertStringSidToSidW("S-1-5-32-544", ctypes.byref(sid))

    sids = (SID_AND_ATTRIBUTES * 1)(SID_AND_ATTRIBUTES(sid.value, 0))
    h_restricted = wintypes.HANDLE()
    advapi32.CreateRestrictedToken.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(SID_AND_ATTRIBUTES),
        wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.CreateRestrictedToken.restype = wintypes.BOOL
    assert advapi32.CreateRestrictedToken(h_tok, 1, 1, sids, 0, None, 0, None, ctypes.byref(h_restricted))

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE),
        ]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD),
        ]

    advapi32.CreateProcessAsUserW.argtypes = [
        wintypes.HANDLE, wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
        wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
        ctypes.POINTER(STARTUPINFOW), ctypes.POINTER(PROCESS_INFORMATION),
    ]
    advapi32.CreateProcessAsUserW.restype = wintypes.BOOL
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    mutex_name = f"{single_instance.MUTEX_NAME}-{uuid4().hex}"
    child_code = (
        "import sys\n"
        "from horsedoor_live import single_instance\n"
        f"single_instance.MUTEX_NAME = {mutex_name!r}\n"
        "single_instance._MUTEX_TIMEOUT_MS = 150\n"
        "shown = []\n"
        "single_instance._show_already_running = lambda: shown.append(True)\n"
        "with single_instance.allow_startup() as ok:\n"
        "    sys.exit(20 if ok else (21 if shown else 22))\n"
    )

    orig_name = single_instance.MUTEX_NAME
    single_instance.MUTEX_NAME = mutex_name
    try:
        with single_instance.allow_startup() as admin_ok:
            assert admin_ok
            si = STARTUPINFOW(cb=ctypes.sizeof(STARTUPINFOW))
            pi = PROCESS_INFORMATION()
            cmd = ctypes.create_unicode_buffer(f'"{sys.executable}" -c "{child_code}"')
            assert advapi32.CreateProcessAsUserW(
                h_restricted, None, cmd, None, None, False, 0, None, None, ctypes.byref(si), ctypes.byref(pi)
            )
            try:
                assert k32.WaitForSingleObject(pi.hProcess, 5000) == 0
                ec = wintypes.DWORD()
                k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(ec))
                assert ec.value == 21
            finally:
                k32.CloseHandle(pi.hThread)
                k32.CloseHandle(pi.hProcess)
    finally:
        single_instance.MUTEX_NAME = orig_name
        k32.CloseHandle(h_restricted)
        k32.CloseHandle(h_tok)


def test_synchronize_only_mutex_blocks_second_copy_and_hands_off_on_exit(tmp_path):
    """If CreateMutexW gets ERROR_ACCESS_DENIED, OpenMutexW(SYNCHRONIZE) still coordinates copies."""
    from ctypes import wintypes
    from horsedoor_live import single_instance

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.ULONG),
    ]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.ReleaseMutex.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.LocalFree.argtypes = [ctypes.c_void_p]

    sd = ctypes.c_void_p()
    assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:(A;;0x100000;;;WD)", 1, ctypes.byref(sd), None
    )
    sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), sd.value, False)
    mutex_name = f"{single_instance.MUTEX_NAME}-{uuid4().hex}"
    owner_handle = k32.CreateMutexW(ctypes.byref(sa), True, mutex_name)
    assert owner_handle
    k32.LocalFree(sd)

    child_script = tmp_path / "sync_child.py"
    notice = tmp_path / "notice.txt"
    child_script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from horsedoor_live import single_instance\n"
        f"single_instance.MUTEX_NAME = {mutex_name!r}\n"
        "single_instance._MUTEX_TIMEOUT_MS = 150\n"
        f"single_instance._show_already_running = lambda: Path({str(notice)!r}).write_text('shown', encoding='utf-8')\n"
        "with single_instance.allow_startup() as ok:\n"
        "    sys.exit(20 if ok else 21)\n",
        encoding="utf-8",
    )
    try:
        blocked = subprocess.run([sys.executable, str(child_script)], capture_output=True, text=True, timeout=5)
        assert blocked.returncode == 21, blocked.stderr
        assert notice.read_text(encoding="utf-8") == "shown"
    finally:
        k32.ReleaseMutex(owner_handle)
        k32.CloseHandle(owner_handle)

    allowed = subprocess.run([sys.executable, str(child_script)], capture_output=True, text=True, timeout=5)
    assert allowed.returncode == 20, allowed.stderr


def test_windowed_second_copy_exits_zero_and_touches_nothing(tmp_path):
    """Under pythonw (stdout/stderr None), a second copy touches no files and exits 0 quickly."""
    from pathlib import Path
    from horsedoor_live import single_instance

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pytest.skip("pythonw.exe not available")

    mutex_name = f"{single_instance.MUTEX_NAME}-{uuid4().hex}"
    appdata = tmp_path / "localappdata"
    appdata.mkdir()
    marker = tmp_path / "windowed_result.txt"
    notice = tmp_path / "notice.txt"

    script = tmp_path / "windowed_child.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from horsedoor_live import main as hd_main, single_instance\n"
        "assert sys.stdout is None and sys.stderr is None\n"
        f"single_instance.MUTEX_NAME = {mutex_name!r}\n"
        "single_instance._MUTEX_TIMEOUT_MS = 120\n"
        f"single_instance._show_already_running = lambda: Path({str(notice)!r}).write_text('shown', encoding='utf-8')\n"
        "rc = hd_main.main([])\n"
        f"Path({str(marker)!r}).write_text(str(rc), encoding='utf-8')\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )

    env = dict(os.environ, LOCALAPPDATA=str(appdata))
    orig_name = single_instance.MUTEX_NAME
    single_instance.MUTEX_NAME = mutex_name
    try:
        with single_instance.allow_startup() as owner_ok:
            assert owner_ok
            t0 = time.monotonic()
            proc = subprocess.run([str(pythonw), str(script)], env=env, timeout=5)
            elapsed = time.monotonic() - t0
            assert proc.returncode == 0
            assert elapsed < 2.0
            assert marker.read_text(encoding="utf-8") == "0"
            assert notice.read_text(encoding="utf-8") == "shown"
            assert list(appdata.iterdir()) == []
    finally:
        single_instance.MUTEX_NAME = orig_name


def test_simultaneous_launches_allow_exactly_one_copy(launch):
    """Two copies launched at the exact same moment (e.g. Task Scheduler + sign-in) allow one."""
    with launch("copy_a", "hold") as (a, folder_a), launch("copy_b", "hold") as (b, folder_b):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (folder_a / "running").exists() and (folder_b / "message").exists():
                break
            if (folder_b / "running").exists() and (folder_a / "message").exists():
                break
            time.sleep(0.02)

        if (folder_a / "running").exists():
            winner_proc, winner_dir, loser_proc, loser_dir = a, folder_a, b, folder_b
        else:
            winner_proc, winner_dir, loser_proc, loser_dir = b, folder_b, a, folder_a

        assert (winner_dir / "running").exists()
        assert loser_proc.wait(timeout=5) == 0
        assert {p.name for p in loser_dir.iterdir()} == {"message", "returned"}
        finish_run(winner_proc)
        assert winner_proc.wait(timeout=5) == 0


def test_quit_and_reopen_immediately_starts_new_copy(launch):
    """Quitting the owner lets a copy launched at the same moment acquire the mutex and run."""
    with launch("owner", "hold") as (owner, folder):
        wait_for_marker(owner, folder, "running")
        with launch("reopened", "waiter") as (reopened, other):
            wait_for_marker(reopened, other, "waiting")
            finish_run(owner)
            assert owner.wait(timeout=5) == 0
            assert reopened.wait(timeout=5) == 0
            assert (other / "running").exists()
            assert not (other / "message").exists()


def test_hung_copy_blocks_second_copy_within_limits_and_releases_when_killed(launch):
    """A hung copy keeps a second copy from running within the timeout, then killing it unblocks."""
    with launch("hung", "hold") as (hung, folder):
        wait_for_marker(hung, folder, "running")
        with launch("second") as (second, other):
            assert second.wait(timeout=10) == 0
            assert (other / "message").exists()
            assert not (other / "running").exists()
        hung.kill()
        hung.wait(timeout=5)
        with launch("recovered") as (recovered, rec_dir):
            assert recovered.wait(timeout=5) == 0
            assert (rec_dir / "running").exists()
            assert not (rec_dir / "message").exists()


def test_first_run_install_from_unzipped_bundle_with_and_without_041_running(tmp_path):
    """First-run install works alone and while an older copy (0.4.1, no mutex) is running."""
    from horsedoor_live import updater

    for scenario in ("alone", "with_041"):
        root = tmp_path / scenario
        unzip_dir = root / "Downloads" / "HorseDoorLive"
        (unzip_dir / "_internal" / "launcher").mkdir(parents=True)
        (unzip_dir / "HorseDoorLive.exe").write_bytes(b"new-app")
        (unzip_dir / "_internal" / "launcher" / "HorseDoorLive.exe").write_bytes(b"new-launcher")

        base_dir = root / "local"
        if scenario == "with_041":
            old_current = base_dir / "app" / "current"
            old_current.mkdir(parents=True)
            (old_current / "HorseDoorLive.exe").write_bytes(b"0.4.1-running")
            old_ver = base_dir / "app" / "0.4.1"
            old_ver.mkdir(parents=True)
            (old_ver / "HorseDoorLive.exe").write_bytes(b"0.4.1")
            (old_ver / updater.VERIFIED_MARKER).write_text("ok\n", encoding="utf-8")

        installed = updater.install_self_from_bundle(
            unzip_dir,
            "0.4.2",
            base_dir=base_dir,
            start_with_windows=False,
            start_menu_dir=root / "StartMenu",
            startup_dir=root / "Startup",
            shortcut_creator=lambda sc, tgt, _wd, _desc: (sc.parent.mkdir(parents=True, exist_ok=True), sc.write_text(str(tgt)), sc)[2],
        )
        assert installed.exists()
        assert (base_dir / "HorseDoorLive.exe").read_bytes() == b"new-launcher"
        if scenario == "with_041":
            assert (base_dir / "app" / "current" / "HorseDoorLive.exe").read_bytes() == b"0.4.1-running"
