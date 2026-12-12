"""Manual captions: microphone on by hand while not streaming, never screenshots."""

from horsedoor_live.privacy_gate import LiveGate, TrayState


def _gate():
    events = []
    gate = LiveGate(on_enter_live=lambda: events.append("enter"), on_exit_live=lambda: events.append("exit"))
    return gate, events


def test_manual_opens_mic_but_not_screenshots():
    gate, events = _gate()
    gate.update_relay(connected=True, twitch_live=False)
    snap = gate.set_manual(True)
    assert gate.is_live and not gate.stream_live
    assert snap.manual and snap.tray_state == TrayState.LIVE
    assert snap.status_text == "Captions on (turned on by hand)"
    assert events == ["enter"]
    gate.set_manual(False)
    assert not gate.is_live and events == ["enter", "exit"]


def test_manual_needs_the_relay():
    gate, events = _gate()
    gate.set_manual(True)
    assert not gate.is_live and events == []
    gate.update_relay(connected=True)
    assert gate.is_live and events == ["enter"]
    gate.update_relay(connected=False)
    assert not gate.is_live and events == ["enter", "exit"]


def test_stream_start_and_end_with_manual_on_keeps_mic_open():
    gate, events = _gate()
    gate.update_relay(connected=True)
    gate.set_manual(True)
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(twitch_live=True)
    assert gate.stream_live and gate.snapshot().status_text == "Live: captions on"
    gate.update_obs(streaming=False)
    assert gate.is_live and not gate.stream_live
    assert events == ["enter"]


def test_mic_open_falls_back_when_windows_refuses_the_format():
    from horsedoor_live.speech.capture import AudioDeviceInfo, MicCapture

    tried = []

    class Stream:
        def __init__(self, **kw):
            self.kw = kw
            tried.append((kw["channels"], "extra_settings" in kw))

        def start(self):
            if self.kw["channels"] == 1 or "extra_settings" in self.kw:
                raise RuntimeError("Invalid number of channels [PaErrorCode -9998]")

        def stop(self):
            pass

        def close(self):
            pass

    dev = AudioDeviceInfo(index=3, name="Wave 3", sample_rate=48000, channels=2, is_default=True)
    mic = MicCapture(stream_factory=Stream, device_lister=lambda: [dev])
    mic.open(None, lambda _c: None)
    assert tried[-1] == (2, False)
    mic.close()


def test_device_list_never_uses_wdm_ks(monkeypatch):
    from horsedoor_live.speech import capture

    apis = [{"name": "Windows WDM-KS", "default_input_device": 0}, {"name": "MME", "default_input_device": 1}]
    devs = [
        {"name": "Microphone (Elgato Wave:3)", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000},
        {"name": "Microphone (Elgato Wave:3)", "hostapi": 1, "max_input_channels": 2, "default_samplerate": 48000},
    ]
    monkeypatch.setattr(capture.sd, "query_hostapis", lambda: apis)
    monkeypatch.setattr(capture.sd, "query_devices", lambda: devs)
    out = capture.list_wasapi_input_devices()
    assert [d.index for d in out] == [1] and out[0].is_default
