"""Tests for the live-gate state machine, mic capture, fake engine, and caption filter."""

from __future__ import annotations

import logging
import time

import numpy as np

from horsedoor_live.logging_setup import configure_logging
from horsedoor_live.privacy_gate import LiveGate, TrayState
from horsedoor_live.speech.capture import AudioDeviceInfo, MicCapture, resample_to_16k_mono
from horsedoor_live.speech.fake_engine import FakeSpeechEngine
from horsedoor_live.speech.filter import CaptionFilter, CaptionPipeline


class FakeAudioStream:
    def __init__(self, *, samplerate, blocksize, device, channels, dtype, callback) -> None:
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.device = device
        self.channels = channels
        self.dtype = dtype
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


def test_live_gate_opens_mic_iff_both_conditions_hold_and_closes_fast():
    streams: list[FakeAudioStream] = []

    def make_stream(**kwargs):
        s = FakeAudioStream(**kwargs)
        streams.append(s)
        return s

    devices = [AudioDeviceInfo(name="USB Mic", index=3, sample_rate=48000, channels=2, is_default=True)]
    mic = MicCapture(stream_factory=make_stream, device_lister=lambda: devices)
    emitted: list[tuple[str, int, str]] = []
    gate = LiveGate()
    pipeline = CaptionPipeline(
        gate=gate,
        emit_interim=lambda uid, txt: emitted.append(("interim", uid, txt)),
        emit_final=lambda uid, txt: emitted.append(("final", uid, txt)),
    )
    engine = FakeSpeechEngine(
        mic_capture=mic,
        on_interim=pipeline.handle_interim,
        on_final=pipeline.handle_final,
        hangover_chunks=3,
    )
    gate.set_callbacks(
        on_enter_live=lambda: engine.start(None),
        on_exit_live=engine.stop,
    )

    # Initial: not live, mic closed.
    assert not gate.is_live
    assert not mic.is_open
    assert gate.snapshot().tray_state == TrayState.NOT_LIVE

    # Only OBS streaming -> still not live, mic closed.
    gate.update_obs(connected=True, streaming=True)
    assert not gate.is_live
    assert not mic.is_open

    # Only Twitch live -> still not live, mic closed.
    gate.update_obs(connected=True, streaming=False)
    gate.update_relay(connected=True, twitch_live=True)
    assert not gate.is_live
    assert not mic.is_open

    # Both OBS streaming AND Twitch live -> mic opens!
    gate.update_obs(connected=True, streaming=True)
    assert gate.is_live
    assert mic.is_open
    assert len(streams) == 1
    assert streams[0].started is True
    assert gate.snapshot().tray_state == TrayState.LIVE

    # Feed speech audio while live -> interim emitted, utterance buffered open.
    tone_48k_stereo = np.full((4800, 2), 0.25, dtype=np.float32)
    streams[0].push(tone_48k_stereo)
    assert any(kind == "interim" for kind, _, _ in emitted)
    assert engine.buffered_count > 0
    count_before_exit = len(emitted)

    # End live (OBS stops) -> mic closes within 2 s and buffered audio dropped unsent!
    t0 = time.monotonic()
    gate.update_obs(connected=True, streaming=False)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert not gate.is_live
    assert not mic.is_open
    assert streams[0].closed is True
    assert mic.buffered_chunks == 0
    assert engine.buffered_count == 0
    # No final caption was flushed from the dropped audio buffer.
    assert len(emitted) == count_before_exit

    # Re-open live and test relay disconnect also closes mic immediately.
    gate.update_obs(connected=True, streaming=True)
    assert mic.is_open
    assert len(streams) == 2

    gate.update_relay(connected=False)
    assert not gate.is_live
    assert not mic.is_open
    assert streams[1].closed is True


def test_fake_engine_interims_before_final_with_matching_ids():
    streams: list[FakeAudioStream] = []
    mic = MicCapture(stream_factory=lambda **kw: streams.append(FakeAudioStream(**kw)) or streams[-1], device_lister=lambda: [])
    emitted: list[tuple[str, int, str]] = []
    gate = LiveGate()
    pipeline = CaptionPipeline(
        gate=gate,
        emit_interim=lambda uid, txt: emitted.append(("interim", uid, txt)),
        emit_final=lambda uid, txt: emitted.append(("final", uid, txt)),
    )
    engine = FakeSpeechEngine(
        mic_capture=mic,
        on_interim=pipeline.handle_interim,
        on_final=pipeline.handle_final,
        hangover_chunks=2,
    )
    gate.set_callbacks(on_enter_live=lambda: engine.start(None), on_exit_live=engine.stop)
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(connected=True, twitch_live=True)

    tone = np.full(1600, 0.3, dtype=np.float32)
    silence = np.zeros(1600, dtype=np.float32)

    # Utterance 1
    streams[0].push(tone)
    streams[0].push(tone)
    streams[0].push(silence)
    streams[0].push(silence)

    # Utterance 2
    streams[0].push(tone)
    streams[0].push(silence)
    streams[0].push(silence)

    assert emitted == [
        ("interim", 1, emitted[0][2]),
        ("interim", 1, emitted[1][2]),
        ("final", 1, emitted[2][2]),
        ("interim", 2, emitted[3][2]),
        ("final", 2, emitted[4][2]),
    ]
    assert emitted[0][1] == emitted[1][1] == emitted[2][1] == 1
    assert emitted[3][1] == emitted[4][1] == 2


def test_resample_to_16k_mono():
    stereo_48k = np.full((4800, 2), 0.5, dtype=np.float32)
    out = resample_to_16k_mono(stereo_48k, 48000)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert len(out) == 1600
    assert np.allclose(out, 0.5, atol=1e-5)


def test_caption_filter_drops_punctuation_and_repeated_loops():
    flt = CaptionFilter()

    # Punctuation-only dropped
    assert flt.filter_final("") is None
    assert flt.filter_final("   ... ! ? - ") is None
    assert flt.filter_final("...") is None

    # 3+ word phrase repeated 3+ times dropped (consecutive and separated)
    assert flt.filter_final("thank you so much thank you so much thank you so much") is None
    assert flt.filter_final("subscribe to the channel, subscribe to the channel, subscribe to the channel") is None
    assert flt.filter_final("Wait what did he say, wait what did he say, wait what did he say") is None

    # Legitimate captions pass
    assert flt.filter_final("Hello chat!") == "Hello chat!"
    assert flt.filter_final("yes yes yes") == "yes yes yes"  # 1-word phrase allowed
    assert flt.filter_final("thank you so thank you so") == "thank you so thank you so"  # only 2 repeats


def test_logs_contain_no_caption_text_or_secrets(tmp_path):
    logger = configure_logging(logs_dir=tmp_path, enable_file=True)
    gate = LiveGate()
    emitted = []
    pipeline = CaptionPipeline(
        gate=gate,
        emit_interim=lambda uid, txt: emitted.append(("interim", uid, txt)),
        emit_final=lambda uid, txt: emitted.append(("final", uid, txt)),
    )
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(connected=True, twitch_live=True)
    secret_spoken = "SUPER_SECRET_SPOKEN_CAPTION_TEXT_12345"
    pipeline.handle_interim(1, secret_spoken)
    pipeline.handle_final(1, secret_spoken)
    pipeline.handle_final(2, "...")

    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    log_text = (tmp_path / "horsedoor-live.log").read_text(encoding="utf-8")
    assert secret_spoken not in log_text
    assert "Live gate opened" in log_text
    assert "Dropped filtered final caption" in log_text
