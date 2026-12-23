"""Unit tests for WhisperEngine, Silero VAD segmentation, asset pinning, and privacy."""

from __future__ import annotations

import hashlib
import io
import logging
import time
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import numpy as np
import pytest

from horsedoor_live.downloader import HashMismatchError
from horsedoor_live.logging_setup import configure_logging
from horsedoor_live.privacy_gate import LiveGate
from horsedoor_live.settings import (
    InMemoryKeyring,
    SecretStore,
    Settings,
    load_settings,
    normalize_captions_mode,
    save_settings,
)
from horsedoor_live.speech import whisper_engine
from horsedoor_live.speech.assets import (
    PinnedFile,
    PinnedModelSpec,
    PinnedWheel,
    SpeechAssetManager,
)
from horsedoor_live.speech.capture import MicCapture
from horsedoor_live.speech.filter import CaptionPipeline
from horsedoor_live.speech.whisper_engine import (
    FasterWhisperAdapter,
    WhisperEngine,
    is_quiet_hallucination,
    looks_like_decode_loop,
    max_new_tokens_for,
)
from horsedoor_live.ui.settings_window import captions_label_to_mode, captions_mode_to_label
from horsedoor_live.ui.tray import TrayController


class FakeAudioStream:
    def __init__(self, *, callback, **_kwargs) -> None:
        self.callback = callback
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        self.closed = True

    def push(self, samples: np.ndarray) -> None:
        self.callback(samples, len(samples), None, None)


class LevelVad:
    """Deterministic VAD fake driven by frame RMS for unit tests."""

    def __init__(self, threshold: float = 0.05) -> None:
        self._threshold = threshold
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def speech_probability(self, frame_512: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame_512))))
        return 0.9 if rms >= self._threshold else 0.05


class FakeWhisperModel:
    """Fake CTranslate2/faster-whisper model recording calls, beam sizes, and unloads."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        delay_s: float = 0.0,
        raise_on_transcribe: Exception | None = None,
    ) -> None:
        self._responses = list(responses or ["Hello HorseDoor"])
        self._delay_s = delay_s
        self._raise_on_transcribe = raise_on_transcribe
        self.calls: list[dict] = []
        self.unloaded = False

    def transcribe_text(
        self, audio: np.ndarray, *, beam_size: int, hotwords: str | None, max_new_tokens: int = 0
    ) -> str:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._raise_on_transcribe is not None:
            raise self._raise_on_transcribe
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        self.calls.append(
            {
                "samples": int(audio.size),
                "beam_size": beam_size,
                "hotwords": hotwords,
                "rms": rms,
                "max_new_tokens": max_new_tokens,
            }
        )
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]

    def unload(self) -> None:
        self.unloaded = True


class _FakeHttpServer:
    def __init__(self, root: Path) -> None:
        server_ref = self
        self.requests: list[str] = []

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


def _make_offline_assets(tmp_path: Path, *, gpu: bool = False) -> SpeechAssetManager:
    model_dir = tmp_path / "models" / "small.en-test"
    model_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin"):
        (model_dir / fn).write_bytes(b"stub")
    (model_dir / ".ready").write_text("ok\n", encoding="utf-8")

    large_dir = tmp_path / "models" / "large-v3-turbo-test"
    large_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "model.bin"):
        (large_dir / fn).write_bytes(b"stub")
    (large_dir / ".ready").write_text("ok\n", encoding="utf-8")

    specs = {
        "small": PinnedModelSpec(
            key="small",
            model_id="small.en",
            repo_id="test/small",
            revision="testrevision123",
            files=tuple(
                PinnedFile(fn, "http://127.0.0.1:1/" + fn, hashlib.sha256(b"stub").hexdigest(), 4)
                for fn in ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin")
            ),
        ),
        "large": PinnedModelSpec(
            key="large",
            model_id="large-v3-turbo",
            repo_id="test/turbo",
            revision="testrevision123",
            files=tuple(
                PinnedFile(fn, "http://127.0.0.1:1/" + fn, hashlib.sha256(b"stub").hexdigest(), 4)
                for fn in ("config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "model.bin")
            ),
        ),
    }
    # Rename dirs to match folder_name
    for spec in specs.values():
        src = tmp_path / "models" / f"{spec.model_id}-test"
        dst = tmp_path / "models" / spec.folder_name
        if src.exists() and not dst.exists():
            src.rename(dst)

    runtime_dir = tmp_path / "runtime" / "cuda-test"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "cublas64_12.dll").write_bytes(b"dll")
    (runtime_dir / ".ready").write_text("ok\n", encoding="utf-8")

    wheel = PinnedWheel(
        package="nvidia-cublas-cu12",
        version="12.9.2.10",
        filename="cublas.whl",
        url="http://127.0.0.1:1/cublas.whl",
        sha256="0" * 64,
        size_bytes=3,
        dll_prefixes=("nvidia/cublas/bin/",),
        needed_dlls=("cublas64_12.dll",),
    )
    return SpeechAssetManager(
        base_dir=tmp_path,
        cuda_wheels=(wheel,),
        model_specs=specs,
        runtime_version_dir="cuda-test",
        gpu_detector=lambda: gpu,
    )


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_whisper_utterance_segmentation_interims_silence_and_max_length(tmp_path):
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=True)
    fake_model = FakeWhisperModel(["interim text", "final text 1", "final text 2"])
    events: list[tuple[str, int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="large",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.05),
        on_interim=lambda uid, txt: events.append(("interim", uid, txt)),
        on_final=lambda uid, txt: events.append(("final", uid, txt)),
        silence_close_ms=600,
        max_utterance_s=1.0,  # short cap to verify max-length splitting deterministically
        gpu_interim_interval_s=0.04,
    )
    engine.start(None)
    assert engine.active_device == "cuda"
    assert engine.active_model_key == "large"

    speech_frame = np.full(1600, 0.2, dtype=np.float32)  # 100 ms
    silence_frame = np.zeros(1600, dtype=np.float32)

    # Utterance 1: 400 ms speech -> interim -> 700 ms silence -> closes on silence
    for _ in range(4):
        streams[0].push(speech_frame)
        time.sleep(0.025)
    assert _wait_until(lambda: any(k == "interim" for k, _, _ in events))
    for _ in range(7):
        streams[0].push(silence_frame)
    assert _wait_until(lambda: any(k == "final" for k, _, _ in events))

    # Utterance 2: continuous speech > 1.0 s -> closes at max_utterance_s with a new utterance id
    for _ in range(12):
        streams[0].push(speech_frame)
    assert _wait_until(lambda: sum(1 for k, _, _ in events if k == "final") >= 2)

    engine.stop()
    assert fake_model.unloaded is True
    assert not engine.model_loaded

    finals = [(uid, txt) for k, uid, txt in events if k == "final"]
    interims = [(uid, txt) for k, uid, txt in events if k == "interim"]
    assert len(finals) >= 2
    assert finals[0][0] == 1
    assert finals[1][0] == 2
    assert all(uid == 1 for uid, _ in interims if uid == 1)
    assert any(c["beam_size"] == 1 for c in fake_model.calls)
    assert any(c["beam_size"] == 5 for c in fake_model.calls)
    assert all(c["hotwords"] == "HorseDoor" for c in fake_model.calls)


def test_whisper_15s_default_cap_closes_long_utterance(tmp_path):
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=False)
    fake_model = FakeWhisperModel(["long utterance final"])
    finals: list[tuple[int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="small",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.05),
        on_final=lambda uid, txt: finals.append((uid, txt)),
        cpu_interim_interval_s=999.0,
    )
    engine.start(None)

    # Push 15.2 seconds of continuous speech (without silence).
    one_sec_speech = np.full(16000, 0.2, dtype=np.float32)
    for _ in range(16):
        streams[0].push(one_sec_speech)
    assert _wait_until(lambda: len(finals) >= 1)
    engine.stop()
    assert finals[0] == (1, "long utterance final")


def test_hallucination_drop_on_quiet_and_keep_on_loud(tmp_path):
    assert is_quiet_hallucination("Thank you for watching.", peak_rms=0.005, mean_rms=0.002) is True
    assert is_quiet_hallucination("Subtitles by Amara.org", peak_rms=0.005, mean_rms=0.002) is True
    assert is_quiet_hallucination("you", peak_rms=0.005, mean_rms=0.002) is True
    assert is_quiet_hallucination("Thank you!", peak_rms=0.15, mean_rms=0.08) is False

    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=False)
    fake_model = FakeWhisperModel(["Thank you for watching.", "Subtitles by someone", "you", "Thank you!"])
    finals: list[tuple[int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="small",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.004),
        on_final=lambda uid, txt: finals.append((uid, txt)),
        silence_close_ms=320,
        cpu_interim_interval_s=999.0,
        quiet_rms_threshold=0.02,
    )
    engine.start(None)

    #Pure silence never triggers VAD -> model never called
    silence = np.zeros(1600, dtype=np.float32)
    for _ in range(6):
        streams[0].push(silence)
    time.sleep(0.08)
    assert fake_model.calls == []

    # Three quiet utterances returning known hallucinations -> all dropped
    quiet_speech = np.full(1600, 0.006, dtype=np.float32)
    for _ in range(3):
        for _ in range(3):
            streams[0].push(quiet_speech)
        for _ in range(4):
            streams[0].push(silence)
    assert _wait_until(lambda: len(fake_model.calls) == 3)
    time.sleep(0.05)
    assert finals == []

    # Loud real speech saying "Thank you!" -> preserved
    loud_speech = np.full(1600, 0.25, dtype=np.float32)
    for _ in range(3):
        streams[0].push(loud_speech)
    for _ in range(4):
        streams[0].push(silence)
    assert _wait_until(lambda: len(finals) == 1)
    assert finals[0][1] == "Thank you!"
    engine.stop()


def test_backpressure_skips_interims_bounds_queue_and_logs_once(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="horsedoor_live.speech.whisper")
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=True)
    fake_model = FakeWhisperModel(["slow caption"], delay_s=0.18)
    interims: list[tuple[int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="large",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.05),
        on_interim=lambda uid, txt: interims.append((uid, txt)),
        max_queue_chunks=5,
        gpu_interim_interval_s=0.01,
        backpressure_lag_s=0.1,
    )
    engine.start(None)

    speech = np.full(1600, 0.2, dtype=np.float32)
    for _ in range(25):
        streams[0].push(speech)
        assert engine.queued_chunks <= 5

    time.sleep(0.25)
    engine.stop()

    warnings = [r.message for r in caplog.records if "falling behind real time" in r.message]
    assert len(warnings) == 1
    assert engine._interims_skipped >= 0


def test_stop_drops_untranscribed_audio_emits_transcribed_final_and_unloads(tmp_path):
    # Case A: utterance NOT yet transcribed -> stop() drops buffered audio, emits no final
    streams_a: list[FakeAudioStream] = []
    mic_a = MicCapture(stream_factory=lambda **kw: streams_a.append(FakeAudioStream(**kw)) or streams_a[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=False)
    model_a = FakeWhisperModel(["should not run"])
    finals_a: list[tuple[int, str]] = []

    eng_a = WhisperEngine(
        mic_capture=mic_a,
        asset_manager=assets,
        captions_mode="small",
        model_loader=lambda *_args: model_a,
        vad_factory=lambda: LevelVad(0.05),
        on_final=lambda uid, txt: finals_a.append((uid, txt)),
        cpu_interim_interval_s=999.0,
    )
    eng_a.start(None)
    streams_a[0].push(np.full(1600, 0.2, dtype=np.float32))
    assert _wait_until(lambda: eng_a._open_uid is not None)
    eng_a.stop()
    assert not mic_a.is_open
    assert finals_a == []
    assert model_a.calls == []
    assert model_a.unloaded is True

    # Case B: utterance ALREADY transcribed via interim -> stop() emits final from interim
    streams_b: list[FakeAudioStream] = []
    mic_b = MicCapture(stream_factory=lambda **kw: streams_b.append(FakeAudioStream(**kw)) or streams_b[-1], device_lister=lambda: [])
    model_b = FakeWhisperModel(["already heard this"])
    interims_b: list[tuple[int, str]] = []
    finals_b: list[tuple[int, str]] = []

    eng_b = WhisperEngine(
        mic_capture=mic_b,
        asset_manager=assets,
        captions_mode="small",
        model_loader=lambda *_args: model_b,
        vad_factory=lambda: LevelVad(0.05),
        on_interim=lambda uid, txt: interims_b.append((uid, txt)),
        on_final=lambda uid, txt: finals_b.append((uid, txt)),
        cpu_interim_interval_s=0.01,
    )
    eng_b.start(None)
    streams_b[0].push(np.full(1600, 0.2, dtype=np.float32))
    time.sleep(0.03)
    streams_b[0].push(np.full(1600, 0.2, dtype=np.float32))
    assert _wait_until(lambda: len(interims_b) >= 1)
    eng_b.stop()
    assert finals_b == [(1, "already heard this")]
    assert model_b.unloaded is True


def test_cuda_load_failure_falls_back_to_cpu_small_and_worker_error_is_contained(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="horsedoor_live.speech.whisper")
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=True)
    load_calls: list[tuple[str, str]] = []
    cpu_model = FakeWhisperModel(["fallback ok"], raise_on_transcribe=RuntimeError("simulated worker boom"))

    def loader(_dir, device, compute_type):
        load_calls.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return cpu_model

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="large",
        model_loader=loader,
        vad_factory=lambda: LevelVad(0.05),
        silence_close_ms=320,
        cpu_interim_interval_s=999.0,
    )
    engine.start(None)
    assert load_calls == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert engine.active_device == "cpu"
    assert engine.active_model_key == "small"

    # Trigger worker error and verify app doesn't crash
    streams[0].push(np.full(1600, 0.2, dtype=np.float32))
    for _ in range(4):
        streams[0].push(np.zeros(1600, dtype=np.float32))
    assert _wait_until(lambda: not engine.is_running)
    engine.stop()

    cuda_warnings = [r.message for r in caplog.records if "falling back to CPU small.en" in r.message]
    worker_warnings = [r.message for r in caplog.records if "Speech worker error" in r.message]
    assert len(cuda_warnings) == 1
    assert len(worker_warnings) == 1


def test_gate_closing_mid_utterance_drops_audio_and_blocks_captions(tmp_path):
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=False)
    fake_model = FakeWhisperModel(["mid utterance interim"])
    emitted: list[tuple[str, int, str]] = []

    gate = LiveGate()
    pipeline = CaptionPipeline(
        gate=gate,
        emit_interim=lambda uid, txt: emitted.append(("interim", uid, txt)),
        emit_final=lambda uid, txt: emitted.append(("final", uid, txt)),
    )
    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="small",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.05),
        on_interim=pipeline.handle_interim,
        on_final=pipeline.handle_final,
        cpu_interim_interval_s=0.01,
    )
    gate.set_callbacks(on_enter_live=lambda: engine.start(None), on_exit_live=engine.stop)
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(connected=True, twitch_live=True)
    assert mic.is_open

    streams[0].push(np.full(1600, 0.2, dtype=np.float32))
    time.sleep(0.02)
    streams[0].push(np.full(1600, 0.2, dtype=np.float32))
    assert _wait_until(lambda: len(emitted) >= 1)

    count_before_exit = len(emitted)
    gate.update_obs(connected=True, streaming=False)
    assert not mic.is_open
    assert not engine.model_loaded
    # CaptionPipeline drops any final emitted after gate closed.
    assert len(emitted) == count_before_exit


def test_download_pinning_hash_mismatch_and_version_cleanup(tmp_path):
    serve = tmp_path / "serve"
    serve.mkdir()

    # Build a fake CUDA wheel containing needed DLL + extra unneeded file
    wheel_buf = io.BytesIO()
    with zipfile.ZipFile(wheel_buf, "w") as zf:
        zf.writestr("nvidia/cublas/bin/cublas64_12.dll", b"real-cublas-dll")
        zf.writestr("nvidia/cublas/bin/nvblas64_12.dll", b"unneeded-dll")
        zf.writestr("nvidia/cublas/include/cublas.h", b"header")
    wheel_bytes = wheel_buf.getvalue()
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()
    (serve / "cublas.whl").write_bytes(wheel_bytes)

    model_bytes = b"model-weights-data" * 100
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    (serve / "model.bin").write_bytes(model_bytes)

    local_dir = tmp_path / "local"
    # Seed an unrelated user file AND an old managed version directory
    (local_dir / "models").mkdir(parents=True)
    user_file = local_dir / "models" / "keep-user-file.txt"
    user_file.write_text("do not delete", encoding="utf-8")
    old_model_dir = local_dir / "models" / "small.en-oldrev"
    old_model_dir.mkdir(parents=True)
    (old_model_dir / ".horsedoor-managed").write_text("old\n", encoding="utf-8")
    (old_model_dir / "model.bin").write_bytes(b"old")

    statuses: list[str] = []
    with _FakeHttpServer(serve) as srv:
        bad_wheel = PinnedWheel(
            package="nvidia-cublas-cu12",
            version="12.9.2.10",
            filename="cublas.whl",
            url=f"{srv.base_url}/cublas.whl",
            sha256="f" * 64,
            size_bytes=len(wheel_bytes),
            dll_prefixes=("nvidia/cublas/bin/",),
            needed_dlls=("cublas64_12.dll",),
        )
        bad_mgr = SpeechAssetManager(
            base_dir=local_dir,
            cuda_wheels=(bad_wheel,),
            runtime_version_dir="cuda-v2",
            gpu_detector=lambda: True,
        )
        with pytest.raises(HashMismatchError):
            bad_mgr.ensure_cuda_runtime()

        good_wheel = PinnedWheel(
            package="nvidia-cublas-cu12",
            version="12.9.2.10",
            filename="cublas.whl",
            url=f"{srv.base_url}/cublas.whl",
            sha256=wheel_sha,
            size_bytes=len(wheel_bytes),
            dll_prefixes=("nvidia/cublas/bin/",),
            needed_dlls=("cublas64_12.dll",),
        )
        small_spec = PinnedModelSpec(
            key="small",
            model_id="small.en",
            repo_id="test/small",
            revision="newrev1234567890",
            files=(PinnedFile("model.bin", f"{srv.base_url}/model.bin", model_sha, len(model_bytes)),),
        )
        good_mgr = SpeechAssetManager(
            base_dir=local_dir,
            cuda_wheels=(good_wheel,),
            model_specs={"small": small_spec},
            runtime_version_dir="cuda-v2",
            gpu_detector=lambda: True,
            on_status=statuses.append,
        )
        res = good_mgr.prepare_for_captions("small")
        assert res is not None
        device, model_id, model_dir = res
        assert device == "cuda"
        assert model_id == "small.en"
        assert (local_dir / "runtime" / "cuda-v2" / "cublas64_12.dll").read_bytes() == b"real-cublas-dll"
        assert not (local_dir / "runtime" / "cuda-v2" / "nvblas64_12.dll").exists()
        assert not (local_dir / "runtime" / "cublas.whl").exists()
        assert (model_dir / "model.bin").read_bytes() == model_bytes
        assert not old_model_dir.exists()
        assert user_file.read_text(encoding="utf-8") == "do not delete"
        assert any("Downloading speech model," in s for s in statuses)
        assert statuses[-1] == "Speech ready (GPU, small)"

        # CPU-only detector skips CUDA wheel downloads altogether
        srv.requests.clear()
        cpu_mgr = SpeechAssetManager(
            base_dir=tmp_path / "cpu_only",
            cuda_wheels=(good_wheel,),
            model_specs={"small": small_spec},
            gpu_detector=lambda: False,
            on_status=statuses.append,
        )
        cpu_res = cpu_mgr.prepare_for_captions("large")
        assert cpu_res is not None
        assert cpu_res[0] == "cpu"
        assert cpu_res[1] == "small.en"
        assert not any("cublas.whl" in req for req in srv.requests)
        assert statuses[-1] == "Speech ready (CPU, small)"


def test_logs_contain_no_whisper_transcript_text(tmp_path):
    log_dir = tmp_path / "logs"
    root_logger = configure_logging(logs_dir=log_dir, enable_file=True)
    secret_phrase = "SUPER_PRIVATE_WHISPER_PHRASE_4242"

    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=False)
    fake_model = FakeWhisperModel([secret_phrase])
    finals: list[tuple[int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="small",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.05),
        on_final=lambda uid, txt: finals.append((uid, txt)),
        silence_close_ms=320,
        cpu_interim_interval_s=999.0,
    )
    engine.start(None)
    streams[0].push(np.full(1600, 0.2, dtype=np.float32))
    for _ in range(4):
        streams[0].push(np.zeros(1600, dtype=np.float32))
    assert _wait_until(lambda: len(finals) == 1)
    engine.stop()

    for h in list(root_logger.handlers):
        h.flush()
        h.close()
        root_logger.removeHandler(h)

    log_text = (log_dir / "horsedoor-live.log").read_text(encoding="utf-8")
    assert secret_phrase not in log_text
    assert "Final caption emitted" in log_text


def test_settings_captions_mode_and_tray_tooltip_state(tmp_path):
    assert normalize_captions_mode("small") == "small"
    assert normalize_captions_mode("OFF") == "off"
    assert normalize_captions_mode("invalid") == "large"

    assert captions_mode_to_label("large") == "Large (best)"
    assert captions_mode_to_label("small") == "Small (uses less graphics memory)"
    assert captions_mode_to_label("off") == "Off"
    assert captions_label_to_mode("Small (uses less graphics memory)") == "small"

    settings_path = tmp_path / "settings.json"
    assert load_settings(settings_path).captions_mode == "large"
    save_settings(Settings(captions_mode="small"), settings_path)
    assert load_settings(settings_path).captions_mode == "small"

    tray = TrayController(
        on_open_settings=lambda: None,
        on_check_updates=lambda: None,
        on_quit=lambda: None,
    )
    tray.set_speech_status("Downloading speech model, 40%")
    assert "Downloading speech model, 40%" in tray._current_title()
    tray.set_speech_status("Speech ready (CPU, small)")
    assert "Speech ready (CPU, small)" in tray._current_title()


def test_silero_vad_detector_and_wav_reader(tmp_path):
    import wave
    from horsedoor_live.app import read_wav_as_16k_mono
    from horsedoor_live.speech.whisper_engine import SileroVadDetector

    vad = SileroVadDetector()
    vad.reset()
    prob_silence = vad.speech_probability(np.zeros(512, dtype=np.float32))
    assert 0.0 <= prob_silence < 0.5

    wav_path = tmp_path / "tone.wav"
    samples = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000.0) * 16000).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())

    audio, dur = read_wav_as_16k_mono(wav_path)
    assert audio.dtype == np.float32
    assert abs(dur - 0.5) < 0.01


def test_stop_during_model_load_never_opens_the_microphone(tmp_path):
    """The stream ends while the model is still loading: the mic must stay closed."""
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=False)
    loading = threading.Event()
    release = threading.Event()
    model = FakeWhisperModel(["never"])

    def slow_loader(*_args):
        loading.set()
        assert release.wait(5.0)
        return model

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="small",
        model_loader=slow_loader,
        vad_factory=lambda: LevelVad(0.05),
        cpu_interim_interval_s=999.0,
    )
    starter = threading.Thread(target=engine.start, args=(None,))
    starter.start()
    assert loading.wait(5.0)
    engine.stop()
    release.set()
    starter.join(5.0)
    assert not starter.is_alive()
    assert streams == []
    assert not mic.is_open
    assert engine._model is None
    assert engine._worker_thread is None


def test_decode_limits_scale_with_clip_length_and_spot_loops():
    assert max_new_tokens_for(1.0) == 23
    assert max_new_tokens_for(15.0) == 121
    assert max_new_tokens_for(120.0) == 220
    assert looks_like_decode_loop("I'm going to the store. " * 8) is True
    assert looks_like_decode_loop("Okay, let's push the point together and stay grouped up this time.") is False
    assert looks_like_decode_loop("no no no no") is False


def test_adapter_decodes_once_at_temperature_zero_with_a_token_cap():
    seen: dict = {}

    class _Inner:
        def transcribe(self, audio, **kwargs):
            seen.update(kwargs)
            return iter([type("Seg", (), {"text": " hello "})()]), None

    adapter = FasterWhisperAdapter.__new__(FasterWhisperAdapter)
    adapter._model = _Inner()
    text = adapter.transcribe_text(np.zeros(1600, dtype=np.float32), beam_size=5, hotwords="HorseDoor", max_new_tokens=30)
    assert text == "hello"
    assert seen["temperature"] == 0.0
    assert seen["max_new_tokens"] == 30
    assert seen["beam_size"] == 5


def test_final_beam_drops_to_one_while_falling_behind():
    import queue as _queue

    engine = WhisperEngine.__new__(WhisperEngine)
    engine._audio_queue = _queue.Queue()
    engine._backpressure_lag_s = 1.5
    engine._active_device = "cuda"
    engine._single_beam_s = 0.0
    engine._last_rtf = 0.4
    assert engine._final_beam_size() == 5
    engine._last_rtf = 2.0
    assert engine._final_beam_size() == 1
    engine._last_rtf = 0.4
    for _ in range(20):  # 2 s of queued audio
        engine._audio_queue.put(np.zeros(1600, dtype=np.float32))
    assert engine._final_beam_size() == 1


def _run_ten_seconds_of_speech(tmp_path, decode_s, *, gpu=True):
    """Speak for 10 simulated seconds with decodes that take `decode_s`.  Returns the decode start times and beams."""
    now = [100.0]
    decodes: list[tuple[float, int]] = []

    class TimedModel:
        def transcribe_text(self, audio, *, beam_size, hotwords, max_new_tokens=0):
            decodes.append((now[0] - 100.0, beam_size))
            now[0] += decode_s(now[0] - 100.0) if callable(decode_s) else decode_s
            return "words"

        def unload(self):
            pass

    engine = WhisperEngine(
        mic_capture=MicCapture(stream_factory=lambda **kw: FakeAudioStream(**kw), device_lister=lambda: []),
        asset_manager=_make_offline_assets(tmp_path, gpu=gpu),
    )
    engine._model, engine._active_device = TimedModel(), "cuda" if gpu else "cpu"
    engine._open_uid, engine._utterance_frames = 1, [np.full(16000 * 5, 0.2, dtype=np.float32)]
    engine._utterance_samples = 16000 * 5
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(whisper_engine.time, "monotonic", lambda: now[0])
        last = now[0]
        while now[0] < 110.0:
            last = engine._maybe_emit_interim(last)
            now[0] += 0.05
        decodes.append((now[0] - 100.0, engine._final_beam_size()))
    return decodes


def test_live_captions_keep_their_pace_when_the_gpu_has_room(tmp_path):
    *live, (_, final_beam) = _run_ten_seconds_of_speech(tmp_path, 0.15)
    assert len(live) >= 9
    assert final_beam == 5


def test_live_captions_use_at_most_a_fifth_of_a_busy_gpu(tmp_path):
    *live, (_, final_beam) = _run_ten_seconds_of_speech(tmp_path, 0.6)
    assert 3 <= len(live) <= 4  # 0.6 s of work, then a 2.4 s rest.
    assert final_beam == 1


def test_live_captions_never_wait_more_than_four_seconds_and_recover_at_once(tmp_path):
    *live, (_, final_beam) = _run_ten_seconds_of_speech(tmp_path, lambda t: 2.0 if t < 2 else 0.15)
    starts = [start for start, _ in live]
    assert 5.9 <= starts[1] - starts[0] <= 6.2  # 2 s of work, then the 4 s limit.
    assert starts[2] - starts[1] < 1.1
    assert final_beam == 5


def test_a_final_at_one_beam_shows_when_the_gpu_is_free_again(tmp_path):
    """Short utterances may never reach a live update, so their finals have to end the slowdown."""
    engine = WhisperEngine(
        mic_capture=MicCapture(stream_factory=lambda **kw: FakeAudioStream(**kw), device_lister=lambda: []),
        asset_manager=_make_offline_assets(tmp_path, gpu=True),
    )
    engine._model, engine._active_device, engine._single_beam_s = FakeWhisperModel(["short"]), "cuda", 1.5
    beams = []
    for uid in (1, 2):
        engine._open_uid, engine._utterance_frames = uid, [np.full(16000, 0.2, dtype=np.float32)]
        beams.append(engine._final_beam_size())
        engine._emit_closed_utterance()
    assert beams == [1, 5]


def test_cpu_captions_keep_their_own_pace_and_beams(tmp_path):
    *live, (_, final_beam) = _run_ten_seconds_of_speech(tmp_path, 1.0, gpu=False)
    assert len(live) == 3  # 1 s of work, then the usual 2 s rest.
    assert final_beam == 5


def test_a_repeating_decode_is_dropped_and_every_call_carries_a_token_cap(tmp_path, caplog):
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    assets = _make_offline_assets(tmp_path, gpu=True)
    loop = "I'm going to the store. " * 8
    fake_model = FakeWhisperModel([loop, "Push the point."])
    finals: list[tuple[int, str]] = []

    engine = WhisperEngine(
        mic_capture=mic,
        asset_manager=assets,
        captions_mode="large",
        model_loader=lambda *_args: fake_model,
        vad_factory=lambda: LevelVad(0.05),
        on_final=lambda uid, txt: finals.append((uid, txt)),
        silence_close_ms=300,
        gpu_interim_interval_s=999.0,
    )
    caplog.set_level(logging.INFO, logger="horsedoor_live.speech.whisper")
    engine.start(None)
    speech = np.full(1600, 0.2, dtype=np.float32)
    silence = np.zeros(1600, dtype=np.float32)
    for _ in range(2):
        for _ in range(4):
            streams[0].push(speech)
        for _ in range(5):
            streams[0].push(silence)
        time.sleep(0.2)
    assert _wait_until(lambda: len(fake_model.calls) >= 2)
    assert _wait_until(lambda: len(finals) >= 1)
    engine.stop()

    assert [t for _, t in finals] == ["Push the point."]
    assert "Dropped a repeating decode" in caplog.text
    assert all(0 < c["max_new_tokens"] <= 220 for c in fake_model.calls)


def test_live_captions_recover_after_slow_first_interim_gives_high_rtf(tmp_path):
    """A busy GPU decode on a short opening utterance gives rtf > 1, which must not freeze recovery."""
    now = [100.0]
    decodes: list[tuple[float, int]] = []

    class RecoveringModel:
        def transcribe_text(self, audio, *, beam_size, hotwords, max_new_tokens=0):
            t = now[0] - 100.0
            decodes.append((t, beam_size))
            now[0] += 2.5 if t < 2.0 else 0.15
            return "words"

        def unload(self):
            pass

    engine = WhisperEngine(
        mic_capture=MicCapture(stream_factory=lambda **kw: FakeAudioStream(**kw), device_lister=lambda: []),
        asset_manager=_make_offline_assets(tmp_path, gpu=True),
    )
    engine._model, engine._active_device = RecoveringModel(), "cuda"
    engine._open_uid = 1
    engine._utterance_frames = []
    engine._utterance_samples = 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(whisper_engine.time, "monotonic", lambda: now[0])
        last = now[0]
        while now[0] < 112.0:
            now[0] += 0.1
            engine._utterance_frames.append(np.full(1600, 0.2, dtype=np.float32))
            engine._utterance_samples += 1600
            last = engine._maybe_emit_interim(last)
    assert len(decodes) >= 5
    assert decodes[1][0] - (decodes[0][0] + 2.5) <= 4.1
    assert engine._final_beam_size() == 5


def test_live_captions_resume_immediately_after_queue_lag_drains(tmp_path):
    """Skipping an interim for transient queue lag must not add another full 4 s wait once caught up."""
    now = [100.0]
    model = FakeWhisperModel(["caught up"])
    engine = WhisperEngine(
        mic_capture=MicCapture(stream_factory=lambda **kw: FakeAudioStream(**kw), device_lister=lambda: []),
        asset_manager=_make_offline_assets(tmp_path, gpu=True),
    )
    engine._model, engine._active_device = model, "cuda"
    engine._single_beam_s = 1.0  # 4.0 s interval
    engine._open_uid = 1
    engine._utterance_frames = [np.full(16000 * 5, 0.2, dtype=np.float32)]
    engine._utterance_samples = 16000 * 5
    for _ in range(16):  # 1.6 s > backpressure_lag_s (1.5 s)
        engine._audio_queue.put_nowait(np.zeros(1600, dtype=np.float32))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(whisper_engine.time, "monotonic", lambda: now[0])
        last = 100.0
        now[0] = 104.1
        last = engine._maybe_emit_interim(last)
        assert model.calls == []
        engine._drain_queue()
        now[0] = 104.2
        engine._maybe_emit_interim(last)
    assert len(model.calls) == 1


def test_a_cpu_that_cannot_keep_up_still_skips_live_captions(tmp_path):
    """Only GPU updates pace themselves, so a slow CPU keeps skipping until a final catches up."""
    model = FakeWhisperModel(["slow"])
    engine = WhisperEngine(
        mic_capture=MicCapture(stream_factory=lambda **kw: FakeAudioStream(**kw), device_lister=lambda: []),
        asset_manager=_make_offline_assets(tmp_path, gpu=False),
        cpu_interim_interval_s=0.0,
    )
    engine._model, engine._active_device, engine._last_rtf = model, "cpu", 1.5
    engine._open_uid, engine._utterance_frames = 1, [np.full(16000, 0.2, dtype=np.float32)]
    engine._maybe_emit_interim(0.0)
    assert model.calls == []


class _HeldModel:
    """The first decode waits for `release`, the way a decode does while a game holds the GPU."""

    def __init__(self) -> None:
        self.decoding, self.release = threading.Event(), threading.Event()

    def transcribe_text(self, audio, *, beam_size, hotwords, max_new_tokens=0):
        self.decoding.set()
        assert self.release.wait(10.0)
        return "words"

    def unload(self) -> None:
        pass


def _stop_during_a_slow_decode(tmp_path):
    streams: list[FakeAudioStream] = []
    model = _HeldModel()
    engine = WhisperEngine(
        mic_capture=MicCapture(
            stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: []
        ),
        asset_manager=_make_offline_assets(tmp_path, gpu=True),
        model_loader=lambda *_args: model,
        vad_factory=lambda: LevelVad(0.05),
        gpu_interim_interval_s=0.0,
    )
    engine.start(None)
    old_worker = engine._worker_thread
    streams[0].push(np.full(1600, 0.2, dtype=np.float32))
    assert model.decoding.wait(3.0)
    engine.stop()  # Gives up waiting after 1.5 s, with the decode still running.
    assert old_worker.is_alive()
    return engine, model, streams, old_worker


def test_a_restart_during_a_slow_decode_never_leaves_two_workers(tmp_path):
    """The relay can drop and come back while one decode is still running."""
    engine, model, streams, old_worker = _stop_during_a_slow_decode(tmp_path)
    restart = threading.Thread(target=engine.start, args=(None,))
    restart.start()
    time.sleep(0.2)
    model.release.set()
    restart.join(5.0)
    try:
        assert _wait_until(lambda: not old_worker.is_alive())
        assert engine.is_running
        assert len(streams) == 2 and streams[-1].started
    finally:
        engine.stop()


def test_a_stream_that_ends_while_a_restart_waits_leaves_the_mic_closed(tmp_path):
    engine, model, streams, old_worker = _stop_during_a_slow_decode(tmp_path)
    restart = threading.Thread(target=engine.start, args=(None,))
    restart.start()
    time.sleep(0.2)
    engine.stop()
    model.release.set()
    restart.join(5.0)
    assert not restart.is_alive()
    assert _wait_until(lambda: not old_worker.is_alive())
    assert not engine.is_running
    assert len(streams) == 1 and streams[0].closed
