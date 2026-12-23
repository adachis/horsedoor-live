"""Overload detection, capture lifecycle, and native sampler tests."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from horsedoor_live import overload
from horsedoor_live.obs_client import ObsClient
from horsedoor_live.privacy_gate import LiveGate
from horsedoor_live.speech.none_engine import NoSpeechEngine


@pytest.mark.parametrize(
    ("condition", "high", "clear"),
    [
        ("cpu", {"cpu": 90}, {"cpu": 79.9}),
        ("memory", {"ram_free_gb": 1.49}, {"ram_free_gb": 1.5}),
        ("memory", {"commit_free_gb": 1.49}, {"commit_free_gb": 1.5}),
        ("vram", {"vram_used_gb": 9.7, "vram_total_gb": 10}, {}),
        *[("gpu_throttle", {"throttle_reasons": bit}, {}) for bit in (8, 32, 64)],
        ("stream_render", {"render_skip_pct": 5}, {}),
        ("stream_encode", {"encode_skip_pct": 5}, {}),
        ("stream_network", {"congestion": 0.5}, {}),
        ("stream_network", {"reconnecting": True}, {}),
        ("captions", {"audio_waiting_s": 3}, {}),
        ("captions", {"audio_waiting_s": 1, "last_rtf": 1.01}, {}),
    ],
)
def test_each_condition_starts_holds_and_clears(condition, high, clear):
    detector = overload.OverloadDetector()
    hot = overload.LoadSample(**high)
    cool = overload.LoadSample(**clear)
    assert detector.update(hot, 0) == (None, {condition})
    assert detector.update(hot, 9) == (None, {condition})
    assert detector.update(hot, 10) == ("episode_start", {condition})
    assert detector.update(hot, 20) == (None, {condition})
    assert detector.update(cool, 21) == (None, set())
    assert detector.update(cool, 40) == (None, set())
    assert detector.update(cool, 41) == ("episode_end", set())


@pytest.mark.parametrize("high", [
    {"render_skip_pct": 15}, {"encode_skip_pct": 15}, {"audio_waiting_s": 9},
    {"audio_waiting_s": 3, "last_rtf": 1.01},
])
def test_severe_readings_trigger_immediately(high):
    assert overload.OverloadDetector().update(overload.LoadSample(**high), 0)[0] == "episode_start"


def test_cpu_hysteresis_short_spike_and_ordinary_gpu_load():
    detector = overload.OverloadDetector()
    ordinary = overload.LoadSample(cpu=85, gpu=99, throttle_reasons=1 | 2 | 4 | 16)
    assert detector.update(ordinary, 0) == (None, set())
    assert detector.update(replace(ordinary, cpu=94), 1) == (None, {"cpu"})
    assert detector.update(replace(ordinary, cpu=80), 9) == (None, {"cpu"})
    assert detector.update(replace(ordinary, cpu=79), 10) == (None, set())
    assert detector.update(ordinary, 60) == (None, set())


def test_conditions_do_not_share_a_hold_timer():
    detector = overload.OverloadDetector()
    assert detector.update(overload.LoadSample(cpu=94), 0)[0] is None
    assert detector.update(overload.LoadSample(ram_free_gb=1), 9)[0] is None
    assert detector.update(overload.LoadSample(ram_free_gb=1), 10)[0] is None
    assert detector.update(overload.LoadSample(ram_free_gb=1), 19)[0] == "episode_start"


def test_counter_deltas_reset_and_missing_fields():
    assert overload.frame_delta((100, 1000), (105, 1100)) == (5, 100)
    assert overload.frame_delta((100, 1000), (2, 5)) is None
    assert overload.frame_delta((100, 1000), (99, 1100)) is None
    assert overload.frame_delta((100, 1000), (150, 1001)) is None
    assert overload.frame_delta((100, 1000), (100, 1000)) is None
    assert overload.frame_delta((None, 1000), (100, 2000)) is None


def test_shader_compile_episode_and_private_output(tmp_path, caplog):
    path = tmp_path / "load"
    with overload.LoadLog(path) as output, caplog.at_level("INFO", logger=overload.__name__):
        session = overload._Recording(output)
        for second in range(0, 1103, 2):
            hot = 62 <= second < 1082
            sample = overload.LoadSample(
                cpu=94 if hot else 20,
                gpu=100 if 400 <= second <= 434 else 99,
                audio_waiting_s=14 if second == 420 else 0,
                top_cpu={r"C:\Users\private-user\Marvel-Win64-Shipping.exe": 66} if hot else {},
                top_gpu={r"C:\Users\private-user\HorseDoorLive.exe": {"Compute": 100}},
                stream_drop_frames=(2, 100),
            )
            session.add(sample, second)
    raw = next(path.glob("*.jsonl")).read_text(encoding="utf-8")
    assert "private-user" not in raw + caplog.text
    records = [json.loads(line) for line in raw.splitlines()]
    starts = [entry for entry in records if entry["kind"] == "episode_start"]
    ends = [entry for entry in records if entry["kind"] == "episode_end"]
    assert len(starts) == len(ends) == 1
    assert sum(entry["kind"] == "before" for entry in records) == 30
    assert [entry["kind"] for entry in records].count("baseline") == 19
    assert ends[0]["conditions"] == ["captions", "cpu"]
    assert ends[0]["peaks"]["audio_waiting_s"] == 14
    assert ends[0]["peaks"]["gpu"] == 100
    assert ends[0]["avg_top_cpu"]["Marvel-Win64-Shipping.exe"] > 60
    assert ends[0]["stream_drop_pct"] == 2
    assert "Marvel-Win64-Shipping.exe" in caplog.text
    assert "GPU peaked at 100%" in caplog.text


def test_log_pruning_and_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(overload, "MAX_FILES", 3)
    monkeypatch.setattr(overload, "MAX_TOTAL_BYTES", 420)
    monkeypatch.setattr(overload, "MAX_FILE_BYTES", 300)
    monkeypatch.setattr(overload, "EVENT_RESERVE_BYTES", 100)
    for day in range(1, 5):
        (tmp_path / f"load-2025010{day}-000000.jsonl").write_bytes(b"x" * 100)
    unrelated = tmp_path / "load-not-a-session.jsonl"
    unrelated.write_bytes(b"x" * 400)
    with overload.LoadLog(tmp_path) as log:
        assert len(list(tmp_path.glob("load-2025*.jsonl"))) == 2
        for _ in range(100):
            log.write("sample", detail="x" * 20)
        log.write("episode_start")
        log.write("episode_end")
        log.write("sample", detail="x")
        records = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert 0 < sum(entry["kind"] == "sample" for entry in records) < 100
    assert [entry["kind"] for entry in records[-2:]] == ["episode_start", "episode_end"]
    assert log.path.stat().st_size <= 300
    assert sum(p.stat().st_size for p in tmp_path.glob("load-2*.jsonl")) <= 420
    assert unrelated.stat().st_size == 400


def test_pruning_keeps_the_newest_contiguous_set(tmp_path, monkeypatch):
    monkeypatch.setattr(overload, "MAX_TOTAL_BYTES", 100)
    for day, size in enumerate((10, 70, 60), 1):
        old = tmp_path / f"load-2025010{day}-000000.jsonl"
        old.write_bytes(b"x" * size)
        os.utime(old, (day, day))
    with overload.LoadLog(tmp_path):
        assert [p.name for p in tmp_path.glob("load-2025*.jsonl")] == ["load-20250103-000000.jsonl"]


def test_windows_own_processes_are_named():
    """Driver, disk, and memory compression work runs in processes that have no .exe suffix."""
    for name in ("System", "Memory Compression", "Registry", "vmmem"):
        assert overload._exe_name(name) == name
    data = overload._sample_data(overload.LoadSample(top_cpu={"system": 40.0, "Secret Plan": 20.0}))
    assert data["top_cpu"] == {"system": 40.0}


def test_pid_identity_disk_and_exe_grouping():
    process = overload._Process
    previous = {
        0: process("", 0, 100_000_000, 0),
        1: process("game.exe", 1, 60_000_000, 10 << 20),
        2: process("game.exe", 1, 10_000_000, 4 << 20),
        3: process("other.exe", 2, 10_000, 0),
    }
    current = {
        0: process("", 0, 120_000_000, 0),
        1: process("GAME.EXE", 3, 350_000_000, 400 << 20),
        2: process("game.exe", 1, 15_000_000, 6 << 20),
        3: process("game.exe", 2, 5_010_000, 2 << 20),
    }
    total, cpu, disk = overload._process_rates(previous, current, 1, 4)
    assert total == 50
    assert cpu == {"game.exe": 25}
    assert disk == {"game.exe": 4}


def test_gpu_instances_group_by_process_and_engine():
    processes = {
        1: overload._Process("Game.exe", 1, 0, 0),
        2: overload._Process("game.exe", 1, 0, 0),
    }
    prefix = "pid_{}_luid_0x00000000_0x0000abcd_phys_0"
    engines = {
        prefix.format(1) + "_eng_0_engtype_3D": 50,
        prefix.format(2) + "_eng_0_engtype_3D": 20,
        prefix.format(2) + "_eng_1_engtype_Video Decode 1": 10,
        prefix.format(3) + "_eng_0_engtype_3D": 15,
        prefix.format(3) + "_eng_3_engtype_private-user": 99,
        prefix.format(3) + "_eng_4_engtype_Compute 0": 0,
        prefix.format(1) + "_eng_5_engtype_3D": 10,
    }
    vram = {prefix.format(i): i * 1048576 for i in range(1, 4)}
    top_gpu, engine_load, top_vram = overload._gpu_processes(processes, engines, vram)
    assert top_gpu == {"game.exe": {"3D": 80, "VideoDecode": 10}}
    assert engine_load == {"3D": 85, "VideoDecode": 10, "Other": 99, "Compute": 0}
    assert top_vram == {"game.exe": 3}


@pytest.mark.skipif(os.name != "nt", reason="requires Windows")
def test_sampler_with_optional_libraries_missing(monkeypatch):
    win_dll = overload.ctypes.WinDLL
    c_dll = overload.ctypes.CDLL

    def load_win(name, *args, **kwargs):
        if name.lower() == "pdh.dll":
            raise OSError("not installed")
        return win_dll(name, *args, **kwargs)

    def load_c(name, *args, **kwargs):
        if name.lower().endswith("nvml.dll"):
            raise OSError("not installed")
        return c_dll(name, *args, **kwargs)

    monkeypatch.setattr(overload.ctypes, "WinDLL", load_win)
    monkeypatch.setattr(overload.ctypes, "CDLL", load_c)
    with overload.WindowsLoadSampler() as sampler:
        sampler.sample()
        time.sleep(0.1)
        result = sampler.sample()
    assert result.ram_free_gb > 0
    assert 0 <= result.cpu <= 100
    assert result.gpu is result.dpc_pct is None
    assert result.top_gpu == result.top_vram == {}


@pytest.mark.asyncio
async def test_obs_stats_survive_missing_fields_and_screenshot_lock():
    client = ObsClient(gate=LiveGate(), get_url=lambda: "", get_password=lambda: "")
    assert await client.get_load_stats() is None
    replies = {
        "GetStats": {"renderTotalFrames": 200, "outputSkippedFrames": 4, "outputTotalFrames": 100},
        "GetStreamStatus": {"outputSkippedFrames": 98, "outputCongestion": 0.5, "secret": "private"},
    }

    async def call(request):
        data = replies.get(request.requestType)
        return SimpleNamespace(ok=lambda: data is not None, responseData=data)

    client._ws = SimpleNamespace(is_identified=lambda: True, call=call)
    async with client._screenshot_lock:
        stats = await asyncio.wait_for(client.get_load_stats(), 0.5)
    assert stats.render == (None, 200)
    assert stats.encode == (4, 100)
    assert stats.stream == (98, None)
    assert stats.congestion == 0.5
    del replies["GetStreamStatus"]
    assert (await client.get_load_stats()).encode == (4, 100)
    replies.clear()
    assert await client.get_load_stats() is None
    replies["GetStreamStatus"] = {"outputCongestion": 1.2}
    assert (await client.get_load_stats()).congestion == 1.2
    replies["GetStreamStatus"] = {"outputCongestion": float("nan"), "unknown": "private"}
    assert await client.get_load_stats() is None


def test_memory_only_episode_names_the_pressure(tmp_path, caplog):
    with overload.LoadLog(tmp_path) as output, caplog.at_level("INFO", logger=overload.__name__):
        recording = overload._Recording(output)
        for now in (0, 5, 10):
            recording.add(overload.LoadSample(cpu=15, ram_free_gb=1.25, commit_free_gb=4), now)
        recording.finish()
    assert "free RAM 1.25 GB" in caplog.messages[0]
    assert "free RAM fell to 1.25 GB" in caplog.messages[1]


def test_obs_intervals_use_separate_counters_and_reset_baselines():
    recording = overload._Recording(None)
    sample = overload.LoadSample()
    first = overload.ObsLoadStats((1, 100), (10, 100), (30, 100), duration_ms=1000)
    second = overload.ObsLoadStats((6, 200), (11, 200), (80, 200), duration_ms=2000)
    assert recording.with_obs(sample, first).encode_skip_pct is None
    measured = recording.with_obs(sample, second)
    assert measured.render_skip_pct == 5
    assert measured.encode_skip_pct == 1
    assert measured.stream_drop_frames == (50, 100)
    reset = replace(second, stream=(1, 4), duration_ms=50)
    assert recording.with_obs(sample, reset).stream_drop_frames is None
    recording.with_obs(sample, None)
    assert recording.with_obs(sample, second).render_skip_pct is None


class _Sampler:
    def __init__(self, sample):
        self.sample = sample

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass


def _wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_rapid_toggle_and_stop_during_slow_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(overload, "SAMPLE_SECONDS", 0.01)
    entered, release, resumed = threading.Event(), threading.Event(), threading.Event()
    workers = []

    def first():
        entered.set()
        assert release.wait(5)
        return overload.LoadSample(cpu=99)

    def factory():
        workers.append(threading.current_thread())
        if len(workers) == 1:
            return _Sampler(first)
        return _Sampler(lambda: (resumed.set(), overload.LoadSample(cpu=20))[1])

    monitor = overload.OverloadMonitor(tmp_path, sampler_factory=factory)
    monitor.start()
    try:
        assert entered.wait(2)
        start = time.monotonic()
        for _ in range(30):
            monitor.stop()
            monitor.start()
        assert time.monotonic() - start < 1
        assert len(workers) == 1
        release.set()
        assert resumed.wait(2)
        assert workers[0] is workers[1]
        assert len(list(tmp_path.glob("*.jsonl"))) == 2
    finally:
        monitor.stop()
        release.set()
    workers[0].join(2)
    assert not workers[0].is_alive()
    for path in tmp_path.glob("*.jsonl"):
        assert '"cpu":99' not in path.read_text()


def test_close_flushes_episode_while_sampler_is_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(overload, "EPISODE_SAMPLE_SECONDS", 0.01)
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    first = True

    def sample():
        nonlocal first
        if first:
            first = False
            return overload.LoadSample(render_skip_pct=20)
        entered.set()
        assert release.wait(3)
        return overload.LoadSample()

    monitor = overload.OverloadMonitor(tmp_path, sampler_factory=lambda: _Sampler(sample))

    def close():
        monitor.close()
        closed.set()

    monitor.start()
    closer = threading.Thread(target=close)
    try:
        assert entered.wait(2)
        path, = tmp_path.glob("*.jsonl")
        assert '"kind":"episode_start"' in path.read_text()
        closer.start()
        assert not closed.wait(0.1)
        release.set()
        assert closed.wait(2)
        assert '"kind":"episode_end"' in path.read_text()
    finally:
        release.set()
        monitor.close()
        if closer.ident is not None:
            closer.join(2)


@pytest.mark.parametrize("error_at", ["folder", "write", "sample"])
def test_five_failures_warn_and_wait_for_next_live(tmp_path, monkeypatch, caplog, error_at):
    monkeypatch.setattr(overload, "SAMPLE_SECONDS", 0.01)
    folder = tmp_path / "load"
    attempts = []
    real_write = overload.LoadLog.write
    broken = True

    def sample():
        attempts.append(1)
        if broken and error_at == "sample":
            raise RuntimeError("private sampler details")
        return overload.LoadSample()

    def write(log, *args, **kwargs):
        if broken and error_at == "write":
            raise OSError("private disk full details")
        return real_write(log, *args, **kwargs)

    if error_at == "folder":
        folder.touch()
    monkeypatch.setattr(overload.LoadLog, "write", write)
    monitor = overload.OverloadMonitor(folder, sampler_factory=lambda: _Sampler(sample))
    try:
        monitor.start()
        _wait_for(lambda: "Overload capture stopped" in caplog.text)
        monitor.start()
        time.sleep(0.05)
        assert caplog.text.count("Overload capture stopped") == 1
        assert "private" not in caplog.text
        if error_at != "folder":
            assert len(attempts) == 5
        else:
            folder.unlink()
        broken = False
        monitor.stop()
        monitor.start()
        _wait_for(lambda: any(path.stat().st_size for path in folder.glob("*.jsonl")))
    finally:
        monitor.close()


def test_caption_load_properties():
    import numpy as np

    from horsedoor_live.speech.capture import MicCapture
    from horsedoor_live.speech.whisper_engine import WhisperEngine

    assert NoSpeechEngine().load_stats == (0.0, 0.0)
    engine = WhisperEngine(mic_capture=MicCapture(), sample_rate=8000)
    engine._audio_queue.put_nowait(np.zeros(800))
    engine._audio_queue.put_nowait(np.zeros(1600))
    engine._last_rtf = 1.4
    assert engine.load_stats == pytest.approx((0.3, 1.4))


@pytest.mark.skipif(os.name != "nt", reason="requires Windows")
def test_native_pdh_engine_instances_when_available():
    with overload.WindowsLoadSampler() as sampler:
        sampler.sample()
        time.sleep(0.15)
        result = sampler.sample()
        if sampler._pdh and sampler._pdh._array("utilization"):
            assert result.gpu_engines
            assert 0 <= result.gpu <= 100


@pytest.mark.skipif(os.name != "nt", reason="requires Windows")
def test_native_process_snapshot_grows_the_buffer():
    with overload.WindowsLoadSampler() as sampler:
        sampler._buffer = overload.ctypes.create_string_buffer(256)
        assert 0 in sampler._processes()
        assert len(sampler._buffer) > 256


def test_load_probe_cli_bypasses_live_app(monkeypatch):
    from horsedoor_live.main import main

    monkeypatch.setattr(overload, "run_load_probe", lambda seconds: seconds)
    assert main(["--load-probe", "15"]) == 15


def test_app_tracks_stream_while_manual_captions_stay_open():
    from horsedoor_live.app import HorseDoorApp

    actions = []
    app = HorseDoorApp.__new__(HorseDoorApp)
    app._gate = LiveGate(on_state_change=app._on_gate_change)
    app._relay = SimpleNamespace(notify_gate_change=lambda _: None)
    app._tray = SimpleNamespace(update_gate=lambda _: None)
    app._overload = SimpleNamespace(
        start=lambda: actions.append("start"), stop=lambda: actions.append("stop"),
    )
    app._gate.update_relay(connected=True, twitch_live=True)
    app._gate.set_manual(True)
    assert "start" not in actions
    app._gate.update_obs(connected=True, streaming=True)
    assert actions[-1] == "start"
    app._gate.update_obs(streaming=False)
    assert actions[-1] == "stop"
    assert app._gate.is_live


@pytest.mark.asyncio
async def test_app_cancels_timed_out_obs_stats(monkeypatch):
    from horsedoor_live import app as app_module

    monkeypatch.setattr(app_module, "LOAD_OBS_TIMEOUT_SECONDS", 0.05, raising=False)
    app = app_module.HorseDoorApp.__new__(app_module.HorseDoorApp)
    app._loop = asyncio.get_running_loop()
    canceled = asyncio.Event()

    async def stalled():
        try:
            await asyncio.Future()
        finally:
            canceled.set()

    app._obs = SimpleNamespace(get_load_stats=stalled)
    assert await asyncio.to_thread(app._get_load_obs) is None
    await asyncio.wait_for(canceled.wait(), 0.5)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows")
def test_native_sampler_busy_loop(tmp_path):
    # Use the real interpreter with a distinct exe name so the child is identifiable.
    exe = tmp_path / "load-busy-test.exe"
    shutil.copyfile(Path(sys._base_executable), exe)
    env = dict(os.environ, PYTHONHOME=sys.base_prefix)
    loop = "from time import monotonic; end = monotonic() + 4\nwhile monotonic() < end: pass"
    with overload.WindowsLoadSampler() as sampler:
        with subprocess.Popen([str(exe), "-S", "-c", loop], env=env) as child:
            try:
                time.sleep(0.3)
                sampler.sample()
                time.sleep(1.7)
                result = sampler.sample()
                assert child.poll() is None
                assert result.top_cpu[exe.name] == pytest.approx(
                    100 / sampler.processor_count, rel=0.55
                )
            finally:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=3)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows")
def test_native_sampler_cost():
    cpu_start = time.process_time()
    wall_start = time.monotonic()
    with overload.WindowsLoadSampler() as sampler:
        sampler.sample()
        for i in range(1, 5):
            time.sleep(max(0, wall_start + i * 5 - time.monotonic()))
            assert sampler.sample().cpu is not None
    cpu = time.process_time() - cpu_start
    elapsed = time.monotonic() - wall_start
    print(f"Sampler cost {cpu:.6f} CPU s / {elapsed:.3f} wall s ({100 * cpu / elapsed:.3f}% of one core)")
    assert cpu / elapsed < 0.02


def test_monitor_start_does_not_block_stop_while_retiring_and_recovers_from_runtime_error(
    tmp_path, monkeypatch
):
    monitor = overload.OverloadMonitor(tmp_path)
    entered_join = threading.Event()
    release_join = threading.Event()

    class RetiringThread:
        def join(self, timeout=None):
            entered_join.set()
            assert release_join.wait(timeout=2)

    monitor._retiring = True
    monitor._thread = RetiringThread()
    starter = threading.Thread(target=monitor.start, daemon=True)
    starter.start()
    try:
        # If start() does not join at all or does not hold _lock during join, stop() finishes fast.
        stop_done = threading.Event()
        stopper = threading.Thread(target=lambda: (monitor.stop(), stop_done.set()), daemon=True)
        stopper.start()
        assert stop_done.wait(timeout=0.3)
        stopper.join(timeout=2)
    finally:
        release_join.set()
        starter.join(timeout=2)
        monitor.close()

    monitor2 = overload.OverloadMonitor(tmp_path, sampler_factory=lambda: _Sampler(lambda: overload.LoadSample()))
    real_thread = overload.threading.Thread
    attempts = 0

    class FailOnceThread(real_thread):
        def start(self):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("thread limit")
            return super().start()

    monkeypatch.setattr(overload.threading, "Thread", FailOnceThread)
    try:
        monitor2.start()
        monitor2.start()
        _wait_for(lambda: any(tmp_path.glob("*.jsonl")))
        assert attempts == 2
    finally:
        monitor2.close()


def test_episode_averages_weight_intervals_across_long_gap(tmp_path):
    with overload.LoadLog(tmp_path) as output:
        recording = overload._Recording(output)
        samples = [
            (0, 95.0, {"hog.exe": 95.0}),
            (10, 95.0, {"hog.exe": 95.0}),
            (12, 95.0, {"hog.exe": 95.0}),
            (14, 95.0, {"hog.exe": 95.0}),
            (74, 20.0, {"idle.exe": 20.0}),
            (94, 20.0, {"idle.exe": 20.0}),
        ]
        for now, cpu, top in samples:
            recording.add(overload.LoadSample(cpu=cpu, top_cpu=top), now)
    records = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    end = [entry for entry in records if entry["kind"] == "episode_end"][0]
    assert end["avg_cpu"] == pytest.approx((2 * 95 + 2 * 95 + 2 * 95 + 60 * 20 + 20 * 20) / 86, rel=0.05)
    assert end["avg_top_cpu"]["idle.exe"] > end["avg_top_cpu"]["hog.exe"]


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to delete an open file")
def test_load_log_survives_locked_file_during_pruning_and_enforces_total_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(overload, "MAX_FILES", 2)
    monkeypatch.setattr(overload, "MAX_TOTAL_BYTES", 200)
    old = tmp_path / "load-20250101-000000.jsonl"
    old.write_bytes(b"x" * 180)
    with old.open("rb"):
        with overload.LoadLog(tmp_path) as log:
            log.write("baseline", cpu=10)
            assert log.path.stat().st_size == 0
            assert sum(p.stat().st_size for p in tmp_path.glob("load-*.jsonl")) <= 200


@pytest.mark.skipif(os.name != "nt", reason="Windows strings are UTF-16")
def test_pdh_array_ignores_null_instance_names_and_grows_past_three_retries():
    import ctypes

    pdh = overload._Pdh.__new__(overload._Pdh)
    pdh._counters = {"utilization": 1}
    pdh._buffers = {}
    calls = 0

    def fake_array_values(handle, fmt, size_ptr, count_ptr, buffer_ptr):
        nonlocal calls
        calls += 1
        item_size = ctypes.sizeof(overload._PdhItem)
        if calls <= 4:
            ctypes.cast(size_ptr, ctypes.POINTER(overload._U32))[0] = item_size * 2 + 128
            return pdh._MORE_DATA
        buf = pdh._buffers["utilization"]
        items = (overload._PdhItem * 2).from_buffer(buf)
        items[0].name = None
        items[0].counter.status = 0
        items[0].counter.value = 5.0
        name_offset = item_size * 2
        name_bytes = "pid_1_luid_0x0_0x1_phys_0_eng_0_engtype_3D\0".encode("utf-16-le")
        buf[name_offset : name_offset + len(name_bytes)] = name_bytes
        items[1].name = ctypes.addressof(buf) + name_offset
        items[1].counter.status = 0
        items[1].counter.value = 12.5
        ctypes.cast(count_ptr, ctypes.POINTER(overload._U32))[0] = 2
        return 0

    pdh._array_values = fake_array_values
    result = pdh._array("utilization")
    assert result == {"pid_1_luid_0x0_0x1_phys_0_eng_0_engtype_3D": 12.5}


@pytest.mark.asyncio
async def test_obs_concurrent_screenshots_load_stats_and_quit_mid_call():
    import base64
    import msgpack
    import websockets

    from horsedoor_live.app import HorseDoorApp

    stall_stats = asyncio.Event()
    release_stats = asyncio.Event()
    stall_next = False

    async def handler(ws):
        await ws.send(msgpack.packb({"op": 0, "d": {"obsWebSocketVersion": "5.3.0", "rpcVersion": 1}}))
        try:
            async for raw in ws:
                msg = msgpack.unpackb(raw)
                if msg["op"] == 1:
                    await ws.send(msgpack.packb({"op": 2, "d": {"negotiatedRpcVersion": 1}}))
                elif msg["op"] == 6:
                    rtype = msg["d"]["requestType"]
                    rid = msg["d"]["requestId"]
                    if rtype == "GetStreamStatus":
                        resp = {"outputActive": True, "outputDuration": 5000, "outputSkippedFrames": 1, "outputTotalFrames": 300, "outputCongestion": 0.1, "outputReconnecting": False}
                    elif rtype == "GetStats":
                        if stall_next:
                            stall_stats.set()
                            await release_stats.wait()
                        resp = {"renderSkippedFrames": 1, "renderTotalFrames": 300, "outputSkippedFrames": 1, "outputTotalFrames": 300}
                    elif rtype == "GetCurrentProgramScene":
                        resp = {"currentProgramSceneName": "Main"}
                    elif rtype == "GetSourceScreenshot":
                        await asyncio.sleep(0.01)
                        resp = {"imageData": "data:image/jpeg;base64," + base64.b64encode(b"jpegbytes").decode()}
                    else:
                        resp = {}
                    await ws.send(msgpack.packb({
                        "op": 7,
                        "d": {"requestType": rtype, "requestId": rid, "requestStatus": {"result": True, "code": 100}, "responseData": resp},
                    }))
        except websockets.exceptions.ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0, subprotocols=["obswebsocket.msgpack"]) as server:
        port = server.sockets[0].getsockname()[1]
        gate = LiveGate()
        gate.update_relay(connected=True, twitch_live=True)
        client = ObsClient(gate=gate, get_url=lambda: f"ws://127.0.0.1:{port}", get_password=lambda: "")
        obs_task = asyncio.create_task(client.run())
        try:
            for _ in range(100):
                if gate.stream_live:
                    break
                await asyncio.sleep(0.02)
            assert gate.stream_live

            async def shots():
                for _ in range(10):
                    _, raw = await client.capture_program_jpeg()
                    assert raw == b"jpegbytes"

            async def stats():
                for _ in range(10):
                    loaded = await client.get_load_stats()
                    assert loaded is not None and loaded.duration_ms == 5000

            await asyncio.gather(shots(), stats())

            stall_next = True
            app = HorseDoorApp.__new__(HorseDoorApp)
            app._loop = asyncio.get_running_loop()
            app._obs = client
            call_task = asyncio.create_task(asyncio.to_thread(app._get_load_obs))
            await asyncio.wait_for(stall_stats.wait(), timeout=2.0)
            t0 = time.monotonic()
            client.stop()
            result = await asyncio.wait_for(call_task, timeout=0.5)
            assert result is None
            assert time.monotonic() - t0 < 0.5
        finally:
            release_stats.set()
            obs_task.cancel()
            await asyncio.gather(obs_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_app_get_load_obs_survives_unexpected_exception():
    from horsedoor_live.app import HorseDoorApp

    app = HorseDoorApp.__new__(HorseDoorApp)
    app._loop = asyncio.get_running_loop()

    async def boom():
        raise RuntimeError("obs exploded")

    app._obs = SimpleNamespace(get_load_stats=boom)
    assert await asyncio.to_thread(app._get_load_obs) is None


def test_episode_handles_missing_process_obs_restart_and_stream_restart(tmp_path):
    with overload.LoadLog(tmp_path) as output:
        rec = overload._Recording(output)
        s1 = overload.ObsLoadStats((1, 100), (1, 100), (10, 100), duration_ms=5000)
        s2 = overload.ObsLoadStats((11, 200), (11, 200), (20, 200), duration_ms=10000)
        s_obs_restart = overload.ObsLoadStats((0, 50), (0, 50), (0, 50), duration_ms=1000)
        s_stream_restart = overload.ObsLoadStats((5, 150), (5, 150), (1, 60), duration_ms=500)

        rec.add(rec.with_obs(overload.LoadSample(cpu=92, top_cpu={"a.exe": 80}), s1), 0)
        rec.add(rec.with_obs(overload.LoadSample(cpu=92, top_cpu={"a.exe": 80}), s2), 10)
        rec.add(rec.with_obs(overload.LoadSample(cpu=92, top_cpu={}), s_obs_restart), 12)
        rec.add(rec.with_obs(overload.LoadSample(cpu=92, top_cpu={"a.exe": 40}), s_stream_restart), 14)
        rec.finish()
    records = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    end = [entry for entry in records if entry["kind"] == "episode_end"][0]
    assert end["stream_drop_pct"] == pytest.approx(10.0)
    assert end["avg_top_cpu"]["a.exe"] == pytest.approx((2 * 80 + 2 * 0 + 2 * 40) / 6, rel=0.05)


def test_load_log_truncates_partial_write_on_disk_full(tmp_path):
    with overload.LoadLog(tmp_path) as log:
        log.write("baseline", cpu=10)
        good_size = log.path.stat().st_size

        class PartialWriter:
            def __init__(self, inner):
                self._inner = inner

            def write(self, data):
                self._inner.write(data[:10])
                raise OSError("No space left on device")

            def __getattr__(self, name):
                return getattr(self._inner, name)

        real_file = log._file
        log._file = PartialWriter(real_file)
        with pytest.raises(OSError):
            log.write("sample", cpu=99)
        log._file = real_file
        assert log.path.stat().st_size == good_size
        log.write("baseline", cpu=20)
        records = [json.loads(line) for line in log.path.read_text().splitlines()]
        assert [r["cpu"] for r in records] == [10, 20]


def test_whisper_load_stats_concurrent_with_enqueue_and_drain():
    import numpy as np

    from horsedoor_live.speech.capture import MicCapture
    from horsedoor_live.speech.whisper_engine import WhisperEngine

    engine = WhisperEngine(mic_capture=MicCapture(), sample_rate=16000, max_queue_chunks=200)
    stop = threading.Event()
    errors = []
    chunk = np.zeros(1600, dtype=np.float32)

    def producer():
        while not stop.is_set():
            engine._enqueue_chunk(chunk)
            time.sleep(0.001)

    def consumer():
        while not stop.is_set():
            engine._drain_queue()
            time.sleep(0.002)

    def reader():
        try:
            while not stop.is_set():
                waiting, _rtf = engine.load_stats
                assert waiting >= 0.0
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=fn) for fn in (producer, consumer, reader)]
    for t in threads:
        t.start()
    time.sleep(0.25)
    stop.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors

