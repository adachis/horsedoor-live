"""Pinned CUDA runtime and Whisper model asset management."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from ..constants import get_models_dir, get_runtime_dir
from ..downloader import download_model_artifact, download_runtime_artifact

logger = logging.getLogger("horsedoor_live.speech.assets")

_DLL_DIR_HANDLES: list[object] = []
_MANAGED_MARKER = ".horsedoor-managed"
_READY_MARKER = ".ready"

CTRANSLATE2_PINNED_VERSION = "4.9.2"
FASTER_WHISPER_PINNED_VERSION = "1.2.1"
CUBLAS_PINNED_VERSION = "12.9.2.10"
CUDNN_PINNED_VERSION = "9.29.0.40"
CUDA_RUNTIME_VERSION_DIR = f"cuda-cublas{CUBLAS_PINNED_VERSION}-cudnn{CUDNN_PINNED_VERSION}"


@dataclass(frozen=True)
class PinnedFile:
    """A single SHA-256 pinned downloadable file."""

    filename: str
    url: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class PinnedWheel:
    """A pinned PyPI wheel archive and the DLLs to extract from it."""

    package: str
    version: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    dll_prefixes: tuple[str, ...]
    needed_dlls: tuple[str, ...]


@dataclass(frozen=True)
class PinnedModelSpec:
    """A Hugging Face CTranslate2 Whisper model pinned by commit hash and per-file SHA-256."""

    key: str
    model_id: str
    repo_id: str
    revision: str
    files: tuple[PinnedFile, ...]

    @property
    def folder_name(self) -> str:
        return f"{self.model_id}-{self.revision[:12]}"

    @property
    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


CUBLAS_WHEEL = PinnedWheel(
    package="nvidia-cublas-cu12",
    version=CUBLAS_PINNED_VERSION,
    filename="nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
    url=(
        "https://files.pythonhosted.org/packages/20/e2/"
        "fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
        "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl"
    ),
    sha256="623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
    size_bytes=553162896,
    dll_prefixes=("nvidia/cublas/bin/",),
    needed_dlls=("cublas64_12.dll", "cublasLt64_12.dll"),
)

CUDNN_WHEEL = PinnedWheel(
    package="nvidia-cudnn-cu12",
    version=CUDNN_PINNED_VERSION,
    filename="nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
    url=(
        "https://files.pythonhosted.org/packages/3e/fe/"
        "ed733d2337cdde5af83f6520778c90d5fe6bd5e5cbca16e368e8392ae5f8/"
        "nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl"
    ),
    sha256="69e3b98a4307d9981cdb9503e252a9c7d1d760ded838b5728db98b714ba97088",
    size_bytes=698319054,
    dll_prefixes=("nvidia/cudnn/bin/",),
    needed_dlls=(
        "cudnn64_9.dll",
        "cudnn_ops64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_adv64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_heuristic64_9.dll",
        "cudnn_engines_precompiled64_9.dll",
        "cudnn_engines_runtime_compiled64_9.dll",
        "cudnn_engines_tensor_ir64_9.dll",
        "cudnn_ext64_9.dll",
    ),
)

DEFAULT_CUDA_WHEELS: tuple[PinnedWheel, ...] = (CUBLAS_WHEEL, CUDNN_WHEEL)


def _hf_resolve_url(repo_id: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


TURBO_MODEL_SPEC = PinnedModelSpec(
    key="large",
    model_id="large-v3-turbo",
    repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    revision="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
    files=(
        PinnedFile(
            filename="config.json",
            url=_hf_resolve_url(
                "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "config.json",
            ),
            sha256="b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
            size_bytes=2263,
        ),
        PinnedFile(
            filename="preprocessor_config.json",
            url=_hf_resolve_url(
                "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "preprocessor_config.json",
            ),
            sha256="7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
            size_bytes=340,
        ),
        PinnedFile(
            filename="tokenizer.json",
            url=_hf_resolve_url(
                "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "tokenizer.json",
            ),
            sha256="297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
            size_bytes=2710337,
        ),
        PinnedFile(
            filename="vocabulary.json",
            url=_hf_resolve_url(
                "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "vocabulary.json",
            ),
            sha256="c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
            size_bytes=1068114,
        ),
        PinnedFile(
            filename="model.bin",
            url=_hf_resolve_url(
                "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "model.bin",
            ),
            sha256="e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
            size_bytes=1617884929,
        ),
    ),
)

SMALL_EN_MODEL_SPEC = PinnedModelSpec(
    key="small",
    model_id="small.en",
    repo_id="Systran/faster-whisper-small.en",
    revision="d1d751a5f8271d482d14ca55d9e2deeebbae577f",
    files=(
        PinnedFile(
            filename="config.json",
            url=_hf_resolve_url(
                "Systran/faster-whisper-small.en",
                "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
                "config.json",
            ),
            sha256="666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae",
            size_bytes=2657,
        ),
        PinnedFile(
            filename="tokenizer.json",
            url=_hf_resolve_url(
                "Systran/faster-whisper-small.en",
                "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
                "tokenizer.json",
            ),
            sha256="929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
            size_bytes=2128466,
        ),
        PinnedFile(
            filename="vocabulary.txt",
            url=_hf_resolve_url(
                "Systran/faster-whisper-small.en",
                "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
                "vocabulary.txt",
            ),
            sha256="ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
            size_bytes=422309,
        ),
        PinnedFile(
            filename="model.bin",
            url=_hf_resolve_url(
                "Systran/faster-whisper-small.en",
                "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
                "model.bin",
            ),
            sha256="62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a",
            size_bytes=483545366,
        ),
    ),
)

DEFAULT_MODEL_SPECS: dict[str, PinnedModelSpec] = {
    "large": TURBO_MODEL_SPEC,
    "small": SMALL_EN_MODEL_SPEC,
    "large-v3-turbo": TURBO_MODEL_SPEC,
    "small.en": SMALL_EN_MODEL_SPEC,
}


def detect_nvidia_gpu() -> bool:
    """Return True if CTranslate2 sees at least one usable CUDA device."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass
    return False


# Load order matters: each DLL's own dependencies must already be in memory.
_CUDA_PRELOAD_ORDER = (
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cudnn_graph64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn64_9.dll",
)
_PRELOADED_DLLS: list[object] = []


def register_dll_directory(dll_dir: Path) -> None:
    """Make the downloaded CUDA DLLs loadable before any CUDA model runs.

    CTranslate2 loads cuBLAS lazily with a plain LoadLibrary call, which does
    not search directories added with os.add_dll_directory.  So the folder also
    goes on PATH, and the DLLs are loaded up front by full path: once a DLL is
    in memory, a later LoadLibrary of the same name finds it.
    """
    if not dll_dir.is_dir():
        return
    if hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(str(dll_dir))
            _DLL_DIR_HANDLES.append(handle)
        except OSError as exc:
            logger.warning("Failed to add DLL directory (%s)", type(exc).__name__)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if str(dll_dir) not in path_entries:
        os.environ["PATH"] = os.pathsep.join([str(dll_dir), *path_entries])
    if os.name != "nt":
        return
    import ctypes

    for name in _CUDA_PRELOAD_ORDER:
        dll_path = dll_dir / name
        if not dll_path.is_file():
            continue
        try:
            _PRELOADED_DLLS.append(ctypes.WinDLL(str(dll_path)))
        except OSError as exc:
            logger.warning("Failed to preload %s (%s)", name, exc)


def _prune_old_managed_dirs(parent: Path, prefix: str, keep_name: str) -> None:
    if not parent.is_dir():
        return
    for entry in list(parent.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name == keep_name or not entry.name.startswith(prefix):
            continue
        if (entry / _MANAGED_MARKER).exists():
            shutil.rmtree(entry, ignore_errors=True)
            logger.info("Removed superseded speech asset directory %s", entry.name)


def format_speech_ready_status(device: str, model_key: str) -> str:
    """Return the user-facing ready status label, e.g. 'Speech ready (GPU, large)'."""
    dev_label = "GPU" if device == "cuda" else "CPU"
    size_label = "large" if model_key in ("large", "large-v3-turbo") else "small"
    return f"Speech ready ({dev_label}, {size_label})"


class SpeechAssetManager:
    """Downloads, verifies, and registers pinned CUDA DLLs and Whisper models."""

    def __init__(
        self,
        *,
        base_dir: Path | None = None,
        cuda_wheels: Iterable[PinnedWheel] = DEFAULT_CUDA_WHEELS,
        model_specs: dict[str, PinnedModelSpec] | None = None,
        runtime_version_dir: str = CUDA_RUNTIME_VERSION_DIR,
        gpu_detector: Callable[[], bool] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._cuda_wheels = tuple(cuda_wheels)
        self._model_specs = dict(model_specs) if model_specs is not None else dict(DEFAULT_MODEL_SPECS)
        self._runtime_version_dir = runtime_version_dir
        self._gpu_detector = gpu_detector or detect_nvidia_gpu
        self._on_status = on_status

        self._lock = threading.RLock()
        self._status = "Speech idle"

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def set_status_callback(self, callback: Callable[[str], None] | None) -> None:
        with self._lock:
            self._on_status = callback

    def _emit_status(self, text: str) -> None:
        with self._lock:
            self._status = text
            cb = self._on_status
        if cb is not None:
            cb(text)

    def get_model_spec(self, model_key: str) -> PinnedModelSpec:
        if model_key not in self._model_specs:
            raise ValueError(f"Unknown speech model key: {model_key!r}")
        return self._model_specs[model_key]

    def runtime_dir_path(self) -> Path:
        return get_runtime_dir(self._base_dir) / self._runtime_version_dir

    def is_cuda_runtime_ready(self) -> bool:
        target = self.runtime_dir_path()
        if not (target / _READY_MARKER).exists():
            return False
        for wheel in self._cuda_wheels:
            for dll_name in wheel.needed_dlls:
                if not (target / dll_name).is_file():
                    return False
        return True

    def ensure_cuda_runtime(self) -> Path | None:
        """Download and extract cuBLAS 12 and cuDNN 9 DLLs if an NVIDIA GPU is present."""
        if not self._gpu_detector():
            logger.info("No usable NVIDIA GPU detected; skipping CUDA runtime download")
            return None

        target_dir = self.runtime_dir_path()
        if self.is_cuda_runtime_ready():
            register_dll_directory(target_dir)
            return target_dir

        runtime_root = get_runtime_dir(self._base_dir)
        runtime_root.mkdir(parents=True, exist_ok=True)
        staging_dir = runtime_root / f".{self._runtime_version_dir}.staging"
        shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        total_bytes = sum(w.size_bytes for w in self._cuda_wheels)
        completed_bytes = 0
        downloaded_wheels: list[Path] = []
        last_pct = -1

        try:
            for wheel in self._cuda_wheels:
                def _on_progress(done: int, _total: int | None, _msg: str, base: int = completed_bytes) -> None:
                    nonlocal last_pct
                    if total_bytes > 0:
                        pct = min(100, int((base + done) * 100 / total_bytes))
                        if pct != last_pct:
                            last_pct = pct
                            self._emit_status(f"Downloading speech runtime, {pct}%")

                wheel_path = download_runtime_artifact(
                    wheel.url,
                    wheel.filename,
                    wheel.sha256,
                    base_dir=self._base_dir,
                    on_progress=_on_progress,
                )
                downloaded_wheels.append(wheel_path)
                completed_bytes += wheel.size_bytes

                needed_set = set(wheel.needed_dlls)
                found: set[str] = set()
                with zipfile.ZipFile(wheel_path, "r") as zf:
                    for member in zf.namelist():
                        if not any(member.startswith(prefix) for prefix in wheel.dll_prefixes):
                            continue
                        dll_name = Path(member).name
                        if dll_name not in needed_set:
                            continue
                        dest_dll = staging_dir / dll_name
                        with zf.open(member, "r") as src, dest_dll.open("wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)
                        found.add(dll_name)

                missing = needed_set - found
                if missing:
                    raise FileNotFoundError(
                        f"Wheel {wheel.filename} missing expected DLLs: {sorted(missing)}"
                    )

            (staging_dir / _MANAGED_MARKER).write_text("horsedoor-live\n", encoding="utf-8")
            (staging_dir / _READY_MARKER).write_text("ok\n", encoding="utf-8")

            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            os.replace(staging_dir, target_dir)
            _prune_old_managed_dirs(runtime_root, "cuda-", self._runtime_version_dir)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            for wheel_path in downloaded_wheels:
                if (target_dir / _READY_MARKER).exists():
                    wheel_path.unlink(missing_ok=True)

        register_dll_directory(target_dir)
        logger.info("CUDA speech runtime ready (%s)", self._runtime_version_dir)
        return target_dir

    def model_dir_path(self, model_key: str) -> Path:
        spec = self.get_model_spec(model_key)
        return get_models_dir(self._base_dir) / spec.folder_name

    def is_model_ready(self, model_key: str) -> bool:
        spec = self.get_model_spec(model_key)
        model_dir = self.model_dir_path(model_key)
        if not (model_dir / _READY_MARKER).exists():
            return False
        return all((model_dir / f.filename).is_file() for f in spec.files)

    def ensure_model(self, model_key: str) -> Path:
        """Download and verify all pinned files for the requested Whisper model."""
        spec = self.get_model_spec(model_key)
        model_dir = self.model_dir_path(model_key)
        if self.is_model_ready(model_key):
            return model_dir

        models_root = get_models_dir(self._base_dir)
        models_root.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / _MANAGED_MARKER).write_text(f"{spec.repo_id}@{spec.revision}\n", encoding="utf-8")

        total_bytes = spec.total_bytes
        completed_bytes = 0
        last_pct = -1

        for pinned in spec.files:
            def _on_progress(done: int, _total: int | None, _msg: str, base: int = completed_bytes) -> None:
                nonlocal last_pct
                if total_bytes > 0:
                    pct = min(100, int((base + done) * 100 / total_bytes))
                    if pct != last_pct:
                        last_pct = pct
                        self._emit_status(f"Downloading speech model, {pct}%")

            download_model_artifact(
                pinned.url,
                pinned.filename,
                pinned.sha256,
                base_dir=self._base_dir,
                subdir=spec.folder_name,
                on_progress=_on_progress,
            )
            completed_bytes += pinned.size_bytes

        (model_dir / _READY_MARKER).write_text("ok\n", encoding="utf-8")
        _prune_old_managed_dirs(models_root, f"{spec.model_id}-", spec.folder_name)
        logger.info("Whisper model ready (%s @ %s)", spec.model_id, spec.revision[:12])
        return model_dir

    def prepare_for_captions(self, captions_mode: str) -> tuple[str, str, Path] | None:
        """Prepare runtime + model for the configured captions mode ('large', 'small', 'off').

        Returns (device, model_id, model_dir) or None when captions are off.
        """
        mode = (captions_mode or "large").strip().lower()
        if mode == "off":
            self._emit_status("Speech off")
            return None

        gpu_available = self._gpu_detector()
        if gpu_available:
            self.ensure_cuda_runtime()
            target_key = "small" if mode == "small" else "large"
            model_dir = self.ensure_model(target_key)
            device = "cuda"
        else:
            # No usable NVIDIA GPU: skip CUDA runtime and prepare small.en for CPU fallback.
            target_key = "small"
            model_dir = self.ensure_model(target_key)
            device = "cpu"

        status = format_speech_ready_status(device, target_key)
        self._emit_status(status)
        spec = self.get_model_spec(target_key)
        return device, spec.model_id, model_dir
