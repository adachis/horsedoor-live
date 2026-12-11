"""Speech capture, filtering, asset management, and pluggable recognition engines."""

from .assets import (
    CUBLAS_WHEEL,
    CUDNN_WHEEL,
    SMALL_EN_MODEL_SPEC,
    TURBO_MODEL_SPEC,
    PinnedFile,
    PinnedModelSpec,
    PinnedWheel,
    SpeechAssetManager,
    detect_nvidia_gpu,
    format_speech_ready_status,
)
from .base import SpeechEngine
from .capture import AudioDeviceInfo, MicCapture, list_wasapi_input_devices, resample_to_16k_mono
from .fake_engine import FakeSpeechEngine
from .filter import CaptionFilter, CaptionPipeline
from .none_engine import NoSpeechEngine
from .whisper_engine import (
    FasterWhisperAdapter,
    SileroVadDetector,
    WhisperEngine,
    is_quiet_hallucination,
)

__all__ = [
    "AudioDeviceInfo",
    "CUBLAS_WHEEL",
    "CUDNN_WHEEL",
    "CaptionFilter",
    "CaptionPipeline",
    "FakeSpeechEngine",
    "FasterWhisperAdapter",
    "MicCapture",
    "NoSpeechEngine",
    "PinnedFile",
    "PinnedModelSpec",
    "PinnedWheel",
    "SMALL_EN_MODEL_SPEC",
    "SileroVadDetector",
    "SpeechAssetManager",
    "SpeechEngine",
    "TURBO_MODEL_SPEC",
    "WhisperEngine",
    "detect_nvidia_gpu",
    "format_speech_ready_status",
    "is_quiet_hallucination",
    "list_wasapi_input_devices",
    "resample_to_16k_mono",
]
