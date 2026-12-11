"""Speech capture, filtering, and pluggable recognition engines."""

from .base import SpeechEngine
from .capture import AudioDeviceInfo, MicCapture, list_wasapi_input_devices, resample_to_16k_mono
from .fake_engine import FakeSpeechEngine
from .filter import CaptionFilter, CaptionPipeline
from .none_engine import NoSpeechEngine

__all__ = [
    "AudioDeviceInfo",
    "CaptionFilter",
    "CaptionPipeline",
    "FakeSpeechEngine",
    "MicCapture",
    "NoSpeechEngine",
    "SpeechEngine",
    "list_wasapi_input_devices",
    "resample_to_16k_mono",
]
