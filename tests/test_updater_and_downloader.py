"""Tests for updater, SHA-256 verification, rollback, pinned downloader, and shortcuts."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from horsedoor_live.downloader import HashMismatchError, download_model_artifact, download_runtime_artifact
from horsedoor_live.privacy_gate import LiveGate
from horsedoor_live.shortcuts import ensure_start_menu_shortcut, sync_startup_shortcut
from horsedoor_live.updater import (
    VERIFIED_MARKER,
    Updater,
    install_self_from_bundle,
    is_newer_version,
    list_installed_versions,
    parse_version,
    select_launch_version,
)


def _make_release_zip(version: str, marker_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("HorseDoorLive.exe", marker_text.encode("utf-8"))
        zf.writestr("_internal/version.txt", version.encode("utf-8"))
    return buf.getvalue()


class _FakeReleaseServer:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.requests: list[str] = []
        server_ref = self

        class Handler(SimpleHTTPRequestHandler):
            def do_GET(self):
                server_ref.requests.append(self.path)
                super().do_GET()

            def log_message(self, format, *args):
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_args):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


def test_version_comparison():
    assert parse_version("v0.2.1") == (0, 2, 1)
    assert is_newer_version("v0.2.0", "0.1.9") is True
    assert is_newer_version("0.10.0", "0.2.9") is True
    assert is_newer_version("0.1.0", "0.1.0") is False
    assert is_newer_version("0.1.0", "0.2.0") is False


def test_updater_no_activity_while_live(tmp_path):
    with _FakeReleaseServer(tmp_path) as srv:
        gate = LiveGate()
        gate.update_obs(connected=True, streaming=True)
        gate.update_relay(connected=True, twitch_live=True)
        assert gate.is_live

        updater = Updater(
            gate=gate,
            current_version="0.1.0",
            base_dir=tmp_path / "local",
            release_api_url=f"{srv.base_url}/latest.json",
        )
        assert updater.check_and_install() is None
        assert srv.requests == []


def test_updater_rejects_hash_mismatch(tmp_path):
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    zip_bytes = _make_release_zip("0.2.0", "binary-0.2.0")
    (serve_dir / "HorseDoorLive-0.2.0-win64.zip").write_bytes(zip_bytes)
    bad_hash = "0" * 64
    (serve_dir / "SHA256SUMS.txt").write_text(
        f"{bad_hash}  HorseDoorLive-0.2.0-win64.zip\n",
        encoding="utf-8",
    )

    with _FakeReleaseServer(serve_dir) as srv:
        (serve_dir / "latest.json").write_text(
            json.dumps(
                {
                    "tag_name": "v0.2.0",
                    "assets": [
                        {
                            "name": "HorseDoorLive-0.2.0-win64.zip",
                            "browser_download_url": f"{srv.base_url}/HorseDoorLive-0.2.0-win64.zip",
                        },
                        {
                            "name": "SHA256SUMS.txt",
                            "browser_download_url": f"{srv.base_url}/SHA256SUMS.txt",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        gate = LiveGate()
        base_dir = tmp_path / "local"
        updater = Updater(
            gate=gate,
            current_version="0.1.0",
            base_dir=base_dir,
            release_api_url=f"{srv.base_url}/latest.json",
        )
        with pytest.raises(HashMismatchError):
            updater.check_and_install()
        assert not (base_dir / "app" / "0.2.0").exists()


def test_updater_install_swap_prune_and_rollback(tmp_path):
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    base_dir = tmp_path / "local"

    # Seed existing versions 0.0.9 and 0.1.0 (both verified).
    for ver in ("0.0.9", "0.1.0"):
        vdir = base_dir / "app" / ver
        vdir.mkdir(parents=True)
        (vdir / "HorseDoorLive.exe").write_text(f"exe-{ver}", encoding="utf-8")
        (vdir / VERIFIED_MARKER).write_text("ok\n", encoding="utf-8")

    # Serve 0.2.0 with valid hash
    zip_020 = _make_release_zip("0.2.0", "exe-0.2.0")
    hash_020 = hashlib.sha256(zip_020).hexdigest()
    (serve_dir / "HorseDoorLive-0.2.0-win64.zip").write_bytes(zip_020)
    (serve_dir / "SHA256SUMS.txt").write_text(
        f"{hash_020}  HorseDoorLive-0.2.0-win64.zip\n",
        encoding="utf-8",
    )

    with _FakeReleaseServer(serve_dir) as srv:
        (serve_dir / "latest.json").write_text(
            json.dumps(
                {
                    "tag_name": "v0.2.0",
                    "assets": [
                        {
                            "name": "HorseDoorLive-0.2.0-win64.zip",
                            "browser_download_url": f"{srv.base_url}/HorseDoorLive-0.2.0-win64.zip",
                        },
                        {
                            "name": "SHA256SUMS.txt",
                            "browser_download_url": f"{srv.base_url}/SHA256SUMS.txt",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        gate = LiveGate()
        tooltips: list[str] = []
        updater = Updater(
            gate=gate,
            current_version="0.1.0",
            base_dir=base_dir,
            release_api_url=f"{srv.base_url}/latest.json",
            on_tooltip=tooltips.append,
        )

        installed = updater.check_and_install()
        assert installed == "0.2.0"
        assert tooltips
        assert "0.2.0" in list_installed_versions(base_dir)

        # Scenario A: 0.2.0 fails self-test on first start -> launcher rolls back to 0.1.0!
        chosen = select_launch_version(base_dir, self_test_runner=lambda p: "0.2.0" not in str(p))
        assert chosen == base_dir / "app" / "0.1.0" / "HorseDoorLive.exe"

        # Now install 0.3.0 which passes self-test -> becomes active, keeps 0.1.0, deletes older/failed.
        zip_030 = _make_release_zip("0.3.0", "exe-0.3.0")
        hash_030 = hashlib.sha256(zip_030).hexdigest()
        (serve_dir / "HorseDoorLive-0.3.0-win64.zip").write_bytes(zip_030)
        (serve_dir / "SHA256SUMS.txt").write_text(
            f"{hash_030}  HorseDoorLive-0.3.0-win64.zip\n",
            encoding="utf-8",
        )
        (serve_dir / "latest.json").write_text(
            json.dumps(
                {
                    "tag_name": "v0.3.0",
                    "assets": [
                        {
                            "name": "HorseDoorLive-0.3.0-win64.zip",
                            "browser_download_url": f"{srv.base_url}/HorseDoorLive-0.3.0-win64.zip",
                        },
                        {
                            "name": "SHA256SUMS.txt",
                            "browser_download_url": f"{srv.base_url}/SHA256SUMS.txt",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        assert updater.check_and_install() == "0.3.0"
        chosen_030 = select_launch_version(base_dir, self_test_runner=lambda _p: True)
        assert chosen_030 == base_dir / "app" / "0.3.0" / "HorseDoorLive.exe"
        assert (base_dir / "app" / "0.3.0" / VERIFIED_MARKER).exists()
        assert list_installed_versions(base_dir, include_failed=True) == ["0.3.0", "0.1.0"]


def test_pinned_downloader_runtime_and_models_with_progress(tmp_path):
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    payload = b"fake-onnx-model-weights-" * 2048
    expected_sha = hashlib.sha256(payload).hexdigest()
    (serve_dir / "whisper-tiny.bin").write_bytes(payload)

    base_dir = tmp_path / "local"
    progress_msgs: list[str] = []

    with _FakeReleaseServer(serve_dir) as srv:
        model_path = download_model_artifact(
            f"{srv.base_url}/whisper-tiny.bin",
            "whisper-tiny.bin",
            expected_sha,
            base_dir=base_dir,
            on_progress=lambda _d, _t, msg: progress_msgs.append(msg),
        )
        assert model_path == base_dir / "models" / "whisper-tiny.bin"
        assert model_path.read_bytes() == payload
        assert any("Downloading speech model" in m for m in progress_msgs)
        assert progress_msgs[-1].endswith("ready")

        with pytest.raises(HashMismatchError):
            download_runtime_artifact(
                f"{srv.base_url}/whisper-tiny.bin",
                "runtime.zip",
                "a" * 64,
                base_dir=base_dir,
            )
        assert not (base_dir / "runtime" / "runtime.zip").exists()


def test_first_install_and_shortcuts(tmp_path):
    unzip_dir = tmp_path / "Downloads" / "HorseDoorLive"
    (unzip_dir / "_internal" / "launcher").mkdir(parents=True)
    (unzip_dir / "HorseDoorLive.exe").write_bytes(b"app-bin")
    (unzip_dir / "_internal" / "launcher" / "HorseDoorLive.exe").write_bytes(b"launcher-bin")

    base_dir = tmp_path / "local"
    start_menu = tmp_path / "StartMenu"
    startup = tmp_path / "Startup"
    created_links: list[tuple[Path, Path]] = []

    def fake_shortcut_creator(shortcut_path: Path, target_path: Path, _workdir: Path, _desc: str) -> Path:
        shortcut_path.parent.mkdir(parents=True, exist_ok=True)
        shortcut_path.write_text(str(target_path), encoding="utf-8")
        created_links.append((shortcut_path, target_path))
        return shortcut_path

    install_self_from_bundle(
        unzip_dir,
        "0.1.0",
        base_dir=base_dir,
        start_with_windows=True,
        start_menu_dir=start_menu,
        startup_dir=startup,
        shortcut_creator=fake_shortcut_creator,
    )

    launcher_exe = base_dir / "HorseDoorLive.exe"
    assert launcher_exe.read_bytes() == b"launcher-bin"
    assert (base_dir / "app" / "0.1.0" / "HorseDoorLive.exe").exists()
    assert (start_menu / "HorseDoor Live.lnk").exists()
    assert (startup / "HorseDoor Live.lnk").exists()

    # Toggling start_with_windows off removes startup shortcut
    sync_startup_shortcut(False, launcher_exe, startup_dir=startup, creator=fake_shortcut_creator)
    assert not (startup / "HorseDoor Live.lnk").exists()
    ensure_start_menu_shortcut(launcher_exe, start_menu_dir=start_menu, creator=fake_shortcut_creator)
    assert (start_menu / "HorseDoor Live.lnk").exists()


def _serve_release(serve_dir: Path, srv: _FakeReleaseServer, version: str) -> None:
    zip_name = f"HorseDoorLive-{version}-win64.zip"
    data = _make_release_zip(version, f"exe-{version}")
    (serve_dir / zip_name).write_bytes(data)
    (serve_dir / "SHA256SUMS.txt").write_text(f"{hashlib.sha256(data).hexdigest()}  {zip_name}\n", encoding="utf-8")
    (serve_dir / "latest.json").write_text(
        json.dumps(
            {
                "tag_name": f"v{version}",
                "assets": [
                    {"name": zip_name, "browser_download_url": f"{srv.base_url}/{zip_name}"},
                    {"name": "SHA256SUMS.txt", "browser_download_url": f"{srv.base_url}/SHA256SUMS.txt"},
                ],
            }
        ),
        encoding="utf-8",
    )


def test_update_check_while_another_runs_downloads_nothing(tmp_path):
    """The startup check and a tray click at the same time install the release once."""
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    with _FakeReleaseServer(serve_dir) as srv:
        _serve_release(serve_dir, srv, "0.2.0")
        entered, proceed = threading.Event(), threading.Event()

        class HeldUpdater(Updater):
            def fetch_latest_release(self, timeout: float = 15.0):
                if not entered.is_set():
                    entered.set()
                    assert proceed.wait(5)
                return super().fetch_latest_release(timeout)

        updater = HeldUpdater(
            gate=LiveGate(),
            current_version="0.1.0",
            base_dir=tmp_path / "local",
            release_api_url=f"{srv.base_url}/latest.json",
        )
        results: list[str | None] = []
        first = threading.Thread(target=lambda: results.append(updater.check_and_install()))
        first.start()
        assert entered.wait(5)
        assert updater.check_and_install() is None
        proceed.set()
        first.join(10)
        assert results == ["0.2.0"]
        assert [r for r in srv.requests if r.endswith(".zip")] == ["/HorseDoorLive-0.2.0-win64.zip"]


def test_update_already_installed_is_not_downloaded_again(tmp_path):
    """Before the app restarts, a second check doesn't reinstall the same release."""
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    with _FakeReleaseServer(serve_dir) as srv:
        _serve_release(serve_dir, srv, "0.2.0")
        updater = Updater(
            gate=LiveGate(),
            current_version="0.1.0",
            base_dir=tmp_path / "local",
            release_api_url=f"{srv.base_url}/latest.json",
        )
        assert updater.check_and_install() == "0.2.0"
        assert updater.check_and_install() is None
        assert len([r for r in srv.requests if r.endswith(".zip")]) == 1

        _serve_release(serve_dir, srv, "0.2.1")
        assert updater.check_and_install() == "0.2.1"
