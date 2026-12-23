# HorseDoor Live

HorseDoor Live is a small Windows system tray app for your streaming PC.  While your Twitch stream is live, it captions your microphone locally with Whisper (`faster-whisper`) and sends periodic OBS program screenshots to the HorseDoor relay.

## What it records and when

Privacy is enforced by a strict two-part live gate:

- **Both must be true to be "Live":**
  1. OBS reports that you are actively streaming (`obs-websocket` `GetStreamStatus.outputActive` / `StreamStateChanged`).
  2. The HorseDoor relay confirms that your Twitch channel is live.
- **When not live (gray or yellow tray icon):**
  - The microphone capture stream is completely closed (not just muted).
  - No OBS screenshots are taken.  Any screenshot request received while not live is refused with `not_live`.
  - The app only stays connected to the relay to learn Twitch status, watches OBS status, and checks for updates.
- **When a stream ends:**
  - The microphone stream closes within 2 seconds and any buffered audio is dropped unsent.
- **During a stream:**
  - The app records program names (exe names) and load numbers to help explain overload.  These files stay on this PC in `%LOCALAPPDATA%\HorseDoorLive\logs\load\`.  They contain no window titles, paths, command lines, user names, or caption text.
- **No media on disk or in logs:**
  - Audio, screenshots, and caption text are never written to disk or to log files.
  - Logs (`%LOCALAPPDATA%\HorseDoorLive\logs\`) only contain state changes, counts, versions, and errors.

## Install

1. Download the latest `HorseDoorLive-<version>-win64.zip` from GitHub Releases.
2. Unzip it anywhere (for example, your `Downloads` folder) and run `HorseDoorLive.exe`.
3. On first launch, the app installs itself into `%LOCALAPPDATA%\HorseDoorLive\`, adds a Start Menu shortcut, and opens the Settings window.

Updates are checked automatically at startup and every 6 hours while you are not live.  You can also check manually from the tray menu.

Only one copy runs in each Windows session, so look for the tray icon near the clock if HorseDoor Live is already running.

## Turn on the OBS WebSocket server

HorseDoor Live connects to OBS locally at `ws://127.0.0.1:4455` using OBS Studio's built-in WebSocket server (OBS 28 or newer):

1. Open **OBS Studio**.
2. In the top menu, click **Tools -> WebSocket Server Settings**.
3. Check **Enable WebSocket server**.
4. Leave **Server Port** set to `4455`.
5. Check **Enable Authentication** and set a password (or copy the generated password from **Show Connect Info**).
6. Click **Apply** and **OK**.

## Pair with the relay and OBS

When the Settings window opens on first run (or anytime from the tray menu -> **Settings**):

1. **Relay Token:** Paste the relay token you were given.  This is stored in Windows Credential Manager, never in a plain file.
2. **OBS Password:** Enter the WebSocket password from OBS **WebSocket Server Settings**.  This is also stored in Windows Credential Manager.
3. **Microphone:** Pick your streaming microphone (defaults to the Windows default WASAPI input device).
4. **Captions:** Choose how captions run while live:
   - **Large (best):** Uses Whisper `large-v3-turbo` on your NVIDIA GPU (`int8_float16`, about 1.6 GB of VRAM while live, 0 GB when not live).  If CUDA is unavailable or runs out of graphics memory, it falls back automatically to `small.en` on CPU.
   - **Small (uses less graphics memory):** Uses `small.en` (about 1 GB of VRAM on GPU, or `int8` on CPU) when a game needs the graphics memory.
   - **Off:** Disables speech recognition; the microphone never opens.
5. **Start with Windows:** Check this box if you want HorseDoor Live to launch automatically when you sign in to Windows.
6. Click **Save**.

## Live captions and first-run downloads

- **Voice-activity segmentation:** Silero VAD opens an utterance when speech begins, emits interim captions roughly every 0.8 seconds on GPU (2.0 seconds on CPU when keeping up), and emits a final caption after about 600 ms of silence or 15 seconds of continuous speech.
- **Busy graphics card:** When a game keeps the GPU busy, live captions update less often and finished captions use a lighter decode, so the game and stream get more of it.  Captions speed up again as soon as the GPU has room.
- **Model unloading:** Whisper loads when both OBS and Twitch are live and unloads as soon as the stream ends, freeing all VRAM.
- **First-run downloads:** Speech models and NVIDIA CUDA runtime DLLs are downloaded in the background into `%LOCALAPPDATA%\HorseDoorLive\` with pinned SHA-256 verification (about 2.7 GB total for GPU Large including cuBLAS 12 and cuDNN 9 DLLs, or about 464 MB for CPU Small).

## Tray icon states

- **Gray:** Not live.  Microphone closed, no screenshots, model unloaded.
- **Red:** Live.  Microphone open (unless Captions is Off) and OBS program screenshot sent every 6 seconds when the frame changes.
- **Yellow:** Attention needed (for example, OBS is unreachable, the OBS password is wrong, or the relay token was rejected).

**Captions on now (not streaming)** in the tray menu turns captions on by hand while you are not streaming, for testing the overlay or captioning off-stream.  It opens the microphone only, never takes screenshots, shows a red icon with "Captions on (turned on by hand)", and stays on until you uncheck it or quit the app.

If another PC takes over the relay connection while this PC is idle, the tray shows "Not live (HorseDoor Live is running on another PC)" and reconnects when you start streaming in OBS, turn on captions by hand, or save Settings.

Right-click the tray icon to copy the captions overlay URL for OBS, open Settings, check for updates, open the log folder, or quit.

Run `HorseDoorLive.exe --load-probe 15` from a terminal to sample local load for 15 seconds.  When started without a console or redirected output, diagnostic commands write to `%LOCALAPPDATA%\HorseDoorLive\logs\diagnostics-*.log`.

## Development

```powershell
uv sync
uv run pytest -q
```
