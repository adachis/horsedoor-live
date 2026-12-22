"""Tests for screenshot scheduling, duplicate skipping, not_live snap refusal, and OBS client."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json

import pytest
import simpleobsws
import websockets

from horsedoor_live import __version__
from horsedoor_live.obs_client import ObsClient, strip_data_uri_prefix
from horsedoor_live.privacy_gate import LiveGate
from horsedoor_live.relay_client import RelayClient
from horsedoor_live.screenshot_worker import ScreenshotWorker


@pytest.mark.asyncio
async def test_snap_while_not_live_returns_not_live_and_never_calls_obs():
    gate = LiveGate()
    obs_calls = 0
    sent_frames = []
    sent_errors = []

    async def fake_capture():
        nonlocal obs_calls
        obs_calls += 1
        return "AQID", b"\x01\x02\x03"

    async def fake_send_frame(b64, taken_at, req):
        sent_frames.append((b64, taken_at, req))
        return True

    async def fake_send_not_live(req):
        sent_errors.append({"type": "error", "error": "not_live", "req": req})
        return True

    worker = ScreenshotWorker(
        gate=gate,
        capture_jpeg=fake_capture,
        send_frame=fake_send_frame,
        send_not_live=fake_send_not_live,
    )

    # Neither OBS nor Twitch live
    ok = await worker.handle_snap("req-1")
    assert ok is False
    assert obs_calls == 0
    assert sent_frames == []
    assert sent_errors == [{"type": "error", "error": "not_live", "req": "req-1"}]

    # Only OBS live -> still not live, still no OBS screenshot call
    gate.update_obs(connected=True, streaming=True)
    ok = await worker.handle_snap("req-2")
    assert ok is False
    assert obs_calls == 0
    assert len(sent_errors) == 2


@pytest.mark.asyncio
async def test_screenshot_schedule_and_duplicate_skipping():
    gate = LiveGate()
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(connected=True, twitch_live=True)

    frames_seq = [b"frame-A", b"frame-A", b"frame-B", b"frame-B"]
    sent_frames = []

    async def fake_capture():
        raw = frames_seq.pop(0)
        return base64.b64encode(raw).decode("ascii"), raw

    async def fake_send_frame(b64, taken_at, req):
        sent_frames.append((b64, taken_at, req))
        return True

    async def fake_send_not_live(_req):
        return True

    worker = ScreenshotWorker(
        gate=gate,
        capture_jpeg=fake_capture,
        send_frame=fake_send_frame,
        send_not_live=fake_send_not_live,
        interval_seconds=0.05,
    )

    # First run_once sends frame-A, second skips duplicate frame-A, third sends frame-B.
    assert await worker.run_once() is True
    assert await worker.run_once() is False
    assert await worker.run_once() is True
    assert worker.frames_sent == 2
    assert worker.frames_skipped_dup == 1

    # Explicit snap with matching bytes MUST still send with req.
    assert await worker.handle_snap("req-dup-ok") is True
    assert sent_frames[-1][2] == "req-dup-ok"

    # Also test scheduled run() loop while live, then exiting live stops captures.
    frames_seq.extend([b"frame-C", b"frame-D", b"frame-E"])
    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.14)
    gate.update_obs(connected=True, streaming=False)
    count_after_stop = worker.frames_sent
    await asyncio.sleep(0.12)
    worker.stop()
    await task
    assert worker.frames_sent == count_after_stop


def test_strip_data_uri_prefix():
    raw = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="
    assert strip_data_uri_prefix(raw) == "/9j/4AAQSkZJRg=="
    assert strip_data_uri_prefix("/9j/4AAQSkZJRg==") == "/9j/4AAQSkZJRg=="


@pytest.mark.asyncio
async def test_obs_client_against_fake_obs_v5_server():
    import msgpack

    password = "obs-secret-password"
    salt = "testsalt"
    challenge = "testchallenge"
    expected_secret = base64.b64encode(hashlib.sha256((password + salt).encode("utf-8")).digest())
    expected_auth = base64.b64encode(hashlib.sha256(expected_secret + challenge.encode("utf-8")).digest()).decode("utf-8")

    observed_requests = []
    server_ws_holder = []

    async def obs_handler(ws):
        server_ws_holder.append(ws)
        await ws.send(
            msgpack.packb(
                {
                    "op": 0,
                    "d": {
                        "obsWebSocketVersion": "5.4.2",
                        "rpcVersion": 1,
                        "authentication": {"challenge": challenge, "salt": salt},
                    },
                }
            )
        )
        ident = msgpack.unpackb(await ws.recv())
        assert ident["op"] == 1
        assert ident["d"]["authentication"] == expected_auth
        await ws.send(msgpack.packb({"op": 2, "d": {"negotiatedRpcVersion": 1}}))

        async for raw in ws:
            msg = msgpack.unpackb(raw)
            if msg["op"] == 6:
                req_type = msg["d"]["requestType"]
                req_id = msg["d"]["requestId"]
                req_data = msg["d"].get("requestData")
                observed_requests.append((req_type, req_data))

                if req_type == "GetStreamStatus":
                    resp_data = {"outputActive": False}
                elif req_type == "GetCurrentProgramScene":
                    resp_data = {"currentProgramSceneName": "Main Gameplay"}
                elif req_type == "GetSourceScreenshot":
                    jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode("ascii")
                    resp_data = {"imageData": f"data:image/jpeg;base64,{jpeg_b64}"}
                else:
                    resp_data = {}

                await ws.send(
                    msgpack.packb(
                        {
                            "op": 7,
                            "d": {
                                "requestType": req_type,
                                "requestId": req_id,
                                "requestStatus": {"result": True, "code": 100},
                                "responseData": resp_data,
                            },
                        }
                    )
                )

    server = await websockets.serve(obs_handler, "127.0.0.1", 0, subprotocols=["obswebsocket.msgpack"])
    port = server.sockets[0].getsockname()[1]

    gate = LiveGate()
    obs = ObsClient(
        gate=gate,
        get_url=lambda: f"ws://127.0.0.1:{port}",
        get_password=lambda: password,
        backoff_min=0.05,
        backoff_max=0.2,
    )
    task = asyncio.create_task(obs.run())

    try:
        for _ in range(50):
            if gate.snapshot().obs_connected:
                break
            await asyncio.sleep(0.02)
        assert gate.snapshot().obs_connected is True
        assert gate.obs_streaming is False

        # Emit StreamStateChanged event -> outputActive=True
        await server_ws_holder[0].send(
            msgpack.packb(
                {
                    "op": 5,
                    "d": {
                        "eventType": "StreamStateChanged",
                        "eventIntent": 64,
                        "eventData": {"outputActive": True, "outputState": "OBS_WEBSOCKET_OUTPUT_STARTED"},
                    },
                }
            )
        )
        for _ in range(50):
            if gate.obs_streaming:
                break
            await asyncio.sleep(0.02)
        assert gate.obs_streaming is True

        # Take screenshot (default 768x432 q70) and full-size screenshot (1280x720 q85)
        b64_str, raw_bytes = await obs.capture_program_jpeg()
        assert raw_bytes == b"\xff\xd8\xff\xe0fakejpeg"
        assert not b64_str.startswith("data:")

        await obs.capture_program_jpeg(width=1280, height=720, quality=85)

        shot_reqs = [data for rtype, data in observed_requests if rtype == "GetSourceScreenshot"]
        assert shot_reqs == [
            {
                "sourceName": "Main Gameplay",
                "imageFormat": "jpeg",
                "imageWidth": 768,
                "imageHeight": 432,
                "imageCompressionQuality": 70,
            },
            {
                "sourceName": "Main Gameplay",
                "imageFormat": "jpeg",
                "imageWidth": 1280,
                "imageHeight": 720,
                "imageCompressionQuality": 85,
            },
        ]
    finally:
        obs.stop()
        await asyncio.wait_for(task, timeout=3.0)
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_snap_size_full_and_relay_client_dispatch():
    # Full-size snaps arrived in 0.4.0; any later version must keep them.
    assert tuple(int(x) for x in __version__.split(".")[:3]) >= (0, 4, 0)

    gate = LiveGate()
    gate.update_obs(connected=True, streaming=True)
    gate.update_relay(connected=True, twitch_live=True)

    capture_calls = []
    sent_frames = []

    async def fake_capture(width=768, height=432, quality=70):
        capture_calls.append((width, height, quality))
        raw = f"frame-{width}x{height}q{quality}".encode("ascii")
        return base64.b64encode(raw).decode("ascii"), raw

    async def fake_send_frame(b64, taken_at, req):
        sent_frames.append((b64, taken_at, req))
        return True

    async def fake_send_not_live(_req):
        return True

    worker = ScreenshotWorker(
        gate=gate,
        capture_jpeg=fake_capture,
        send_frame=fake_send_frame,
        send_not_live=fake_send_not_live,
    )

    # Periodic run stores small frame bytes for dedup
    assert await worker.run_once() is True
    # Full-size snap captures at 1280x720 q85 without overwriting periodic dedup
    assert await worker.handle_snap("req-full", "full") is True
    # Next periodic run with identical small frame still deduplicates
    assert await worker.run_once() is False
    # Snap without size or with non-full size keeps 768x432 q70
    assert await worker.handle_snap("req-default") is True
    assert await worker.handle_snap("req-other", "small") is True

    assert capture_calls == [
        (768, 432, 70),
        (1280, 720, 85),
        (768, 432, 70),
        (768, 432, 70),
        (768, 432, 70),
    ]
    assert [req for _, _, req in sent_frames] == [None, "req-full", "req-default", "req-other"]

    # RelayClient passes size to 2-arg handlers and stays compatible with 1-arg handlers
    two_arg_calls = []

    async def two_arg_handler(req, size=None):
        two_arg_calls.append((req, size))

    client = RelayClient(gate=gate, on_snap=two_arg_handler)
    await client._handle_message(json.dumps({"type": "snap", "req": "r1", "size": "full"}))
    await client._handle_message(json.dumps({"type": "snap", "req": "r2"}))
    await asyncio.sleep(0)
    assert two_arg_calls == [("r1", "full"), ("r2", None)]

    one_arg_calls = []

    async def one_arg_handler(req):
        one_arg_calls.append(req)

    client.set_snap_handler(one_arg_handler)
    await client._handle_message(json.dumps({"type": "snap", "req": "r3", "size": "full"}))
    await asyncio.sleep(0)
    assert one_arg_calls == ["r3"]
