"""Integration tests for RelayClient against the real relay.js started with Node.

Set HORSEDOOR_RELAY_DIR to a folder holding relay.js and its node_modules to run them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
import websockets

from horsedoor_live.privacy_gate import LiveGate, TrayState
from horsedoor_live.relay_client import RelayClient
from horsedoor_live.screenshot_worker import ScreenshotWorker
from horsedoor_live.speech.capture import MicCapture
from horsedoor_live.speech.fake_engine import FakeSpeechEngine
from horsedoor_live.speech.filter import CaptionPipeline

RELAY_DIR = Path(os.environ.get("HORSEDOOR_RELAY_DIR", "")).resolve()

pytestmark = pytest.mark.skipif(
    not (RELAY_DIR / "relay.js").is_file() or not (RELAY_DIR / "node_modules" / "ws").is_dir(),
    reason="HORSEDOOR_RELAY_DIR does not point at a relay checkout with node_modules",
)

_NODE_HARNESS = r"""
const http = require('node:http');
const crypto = require('node:crypto');
const readline = require('node:readline');
const { createRelay, parseTokenHashes } = require('./relay.js');

const TOKEN = 'integration-secret-token';
const ROOM = 'richard-room';
const HASH = crypto.createHash('sha256').update(TOKEN).digest('hex');

let twitchLive = false;

const fakeTwitch = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    if (req.method === 'POST' && url.pathname === '/oauth2/token') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ access_token: 'tok-1', expires_in: 3600, token_type: 'bearer' }));
        return;
    }
    if (req.method === 'GET' && url.pathname === '/helix/streams') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data: twitchLive ? [{ id: '1', type: 'live' }] : [] }));
        return;
    }
    res.writeHead(404);
    res.end();
});

(async () => {
    await new Promise((r) => fakeTwitch.listen(0, '127.0.0.1', r));
    const tAddr = fakeTwitch.address();
    const twitchUrl = `http://127.0.0.1:${tAddr.port}`;

    const relay = createRelay({
        host: '127.0.0.1',
        port: 0,
        room: ROOM,
        tokenHashes: parseTokenHashes(HASH),
        twitchClientId: 'cid',
        twitchClientSecret: 'csec',
        twitchUserLogin: 'richard',
        twitchAuthBaseUrl: twitchUrl,
        twitchApiBaseUrl: twitchUrl,
        twitchPollIntervalMs: 60000,
        silent: true,
    });
    const addr = await relay.start();
    process.stdout.write(JSON.stringify({ port: addr.port, token: TOKEN, room: ROOM }) + '\n');

    const rl = readline.createInterface({ input: process.stdin });
    rl.on('line', async (line) => {
        try {
            const cmd = JSON.parse(line);
            if (cmd.cmd === 'set_twitch') {
                twitchLive = Boolean(cmd.live);
                await relay.pollTwitch();
                process.stdout.write(JSON.stringify({ ok: true, twitchLive }) + '\n');
            } else if (cmd.cmd === 'stop') {
                await relay.stop();
                fakeTwitch.close();
                process.exit(0);
            }
        } catch (e) {}
    });
})();
"""


@pytest.mark.asyncio
async def test_relay_client_against_real_node_relay():
    proc = subprocess.Popen(
        ["node", "-e", _NODE_HARNESS],
        cwd=str(RELAY_DIR),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready_line = await asyncio.wait_for(asyncio.to_thread(proc.stdout.readline), timeout=5.0)
        info = json.loads(ready_line)
        port = info["port"]
        token = info["token"]
        room = info["room"]

        ws_ingest = f"ws://127.0.0.1:{port}/ingest"
        ws_reader = f"ws://127.0.0.1:{port}/ws"
        http_base = f"http://127.0.0.1:{port}"

        # 1. Bad token rejected with 401 before upgrade -> yellow error state.
        bad_gate = LiveGate()
        bad_client = RelayClient(
            gate=bad_gate,
            get_url=lambda: ws_ingest,
            get_token=lambda: "wrong-token",
            backoff_min=0.05,
            backoff_max=0.1,
        )
        bad_task = asyncio.create_task(bad_client.run())
        for _ in range(50):
            if bad_gate.snapshot().tray_state == TrayState.ERROR:
                break
            await asyncio.sleep(0.02)
        assert bad_gate.snapshot().error_reason == "Invalid relay token"
        assert bad_gate.snapshot().tray_state == TrayState.ERROR
        bad_client.stop()
        await asyncio.wait_for(bad_task, timeout=3.0)

        # 2. Valid token -> receives hello, handles twitch changes, delivers captions & frames!
        gate = LiveGate()
        rooms_seen: list[str] = []
        client = RelayClient(
            gate=gate,
            get_url=lambda: ws_ingest,
            get_token=lambda: token,
            on_room=rooms_seen.append,
            status_interval=0.5,
            backoff_min=0.05,
            backoff_max=0.2,
        )
        obs_snap_calls = 0

        async def fake_capture():
            nonlocal obs_snap_calls
            obs_snap_calls += 1
            raw = b"\xff\xd8\xff\xe0testframe"
            import base64

            return base64.b64encode(raw).decode("ascii"), raw

        screenshots = ScreenshotWorker(
            gate=gate,
            capture_jpeg=fake_capture,
            send_frame=client.send_frame,
            send_not_live=client.send_not_live_error,
        )
        client.set_snap_handler(screenshots.handle_snap)
        gate.set_callbacks(on_state_change=client.notify_gate_change)

        loop = asyncio.get_running_loop()
        pipeline = CaptionPipeline(
            gate=gate,
            emit_interim=lambda uid, txt: loop.create_task(client.send_interim(uid, txt)),
            emit_final=lambda uid, txt: loop.create_task(client.send_final(uid, txt)),
        )

        # Connect a caption reader to verify captions end-to-end through relay.js
        async with websockets.connect(ws_reader) as reader_ws:
            await reader_ws.send(json.dumps({"join": room}))
            client_task = asyncio.create_task(client.run())

            try:
                for _ in range(50):
                    if gate.snapshot().relay_connected and rooms_seen:
                        break
                    await asyncio.sleep(0.02)
                assert rooms_seen == [room]
                assert gate.twitch_live is False

                # Flip Twitch to live via Node harness
                proc.stdin.write(json.dumps({"cmd": "set_twitch", "live": True}) + "\n")
                proc.stdin.flush()
                ack_line = await asyncio.wait_for(asyncio.to_thread(proc.stdout.readline), timeout=5.0)
                assert json.loads(ack_line)["twitchLive"] is True

                for _ in range(50):
                    if gate.twitch_live:
                        break
                    await asyncio.sleep(0.02)
                assert gate.twitch_live is True

                # Flip OBS streaming on -> gate is now LIVE
                gate.update_obs(connected=True, streaming=True)
                assert gate.is_live is True
                await asyncio.sleep(0.05)

                # Send interim + final captions and verify reader receives them in caption.ninja format
                assert pipeline.handle_interim(1, "hello chat") is True
                msg1 = json.loads(await asyncio.wait_for(reader_ws.recv(), timeout=3.0))
                assert msg1 == {"msg": True, "interm": "hello chat", "id": 1, "ln": "en-US"}

                assert pipeline.handle_final(1, "hello chat, stream is live") is True
                msg2 = json.loads(await asyncio.wait_for(reader_ws.recv(), timeout=3.0))
                assert msg2 == {"msg": True, "final": "hello chat, stream is live", "id": 1, "ln": "en-US"}

                # Verify /frame?fresh=1 triggers snap -> app sends frame -> relay returns JPEG!
                import urllib.request

                def _fetch_fresh():
                    with urllib.request.urlopen(f"{http_base}/frame?fresh=1", timeout=5.0) as resp:
                        return resp.status, resp.read()

                status_code, body = await asyncio.to_thread(_fetch_fresh)
                assert status_code == 200
                assert body == b"\xff\xd8\xff\xe0testframe"
                assert obs_snap_calls == 1
            finally:
                client.stop()
                await asyncio.wait_for(client_task, timeout=3.0)
    finally:
        if proc.stdin:
            try:
                proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
        proc.terminate()
        proc.wait(timeout=5)
