"""Build the PyInstaller onedir release bundle, zip archive, and SHA256SUMS.txt."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from horsedoor_live import __version__


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    version = os.environ.get("RELEASE_VERSION", __version__).lstrip("v")
    dist_dir = root / "dist"
    build_dir = root / "build"
    launcher_dist = build_dir / "launcher_dist"

    shutil.rmtree(dist_dir, ignore_errors=True)
    shutil.rmtree(build_dir, ignore_errors=True)
    launcher_dist.mkdir(parents=True, exist_ok=True)

    # 1. Build the small stable launcher (onefile) to bundle inside _internal/launcher/.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onefile",
            "--noconsole",
            "--paths",
            str(root / "src"),
            "--name",
            "HorseDoorLive",
            "--distpath",
            str(launcher_dist),
            "--workpath",
            str(build_dir / "launcher_work"),
            "--specpath",
            str(build_dir),
            str(root / "scripts" / "entry_launcher.py"),
        ],
        check=True,
        cwd=str(root),
    )

    launcher_exe = launcher_dist / "HorseDoorLive.exe"
    if not launcher_exe.exists():
        raise FileNotFoundError(f"Expected launcher exe at {launcher_exe}")

    # 2. Build the main application in PyInstaller onedir mode.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onedir",
            "--noconsole",
            "--paths",
            str(root / "src"),
            "--name",
            "HorseDoorLive",
            "--collect-all",
            "faster_whisper",
            "--collect-all",
            "ctranslate2",
            "--collect-all",
            "tokenizers",
            "--collect-all",
            "onnxruntime",
            "--add-binary",
            f"{launcher_exe};launcher",
            "--distpath",
            str(dist_dir),
            "--workpath",
            str(build_dir / "app_work"),
            "--specpath",
            str(build_dir),
            str(root / "scripts" / "entry_app.py"),
        ],
        check=True,
        cwd=str(root),
    )

    app_bundle = dist_dir / "HorseDoorLive"
    exe_path = app_bundle / "HorseDoorLive.exe"
    if not exe_path.exists():
        raise FileNotFoundError(f"Expected app exe at {exe_path}")

    # 3. Verify --self-test on the built binary.
    proc = subprocess.run([str(exe_path), "--self-test"], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Built executable --self-test failed with code {proc.returncode}")

    # 4. Package release zip and SHA256SUMS.txt.
    zip_name = f"HorseDoorLive-{version}-win64.zip"
    zip_path = dist_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(app_bundle.rglob("*")):
            if item.is_file():
                zf.write(item, item.relative_to(app_bundle))

    sums_path = dist_dir / "SHA256SUMS.txt"
    sums_path.write_text(f"{sha256_file(zip_path)}  {zip_name}\n", encoding="utf-8")

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Built {zip_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
