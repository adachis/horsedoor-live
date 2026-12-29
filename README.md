# HorseDoor Live

HorseDoor Live is a small Windows system tray app for your streaming PC.  While PRISM Live Studio is open, it captions your microphone locally with Whisper (`faster-whisper`).  While your Twitch stream is live, it also sends periodic OBS program screenshots to the HorseDoor relay.

## What it records and when

- **Captions follow PRISM.  While PRISM Live Studio is open, your microphone is open and what you say is captioned, whether or not you are streaming.**
  - The microphone opens about 15 seconds after PRISM does, so it doesn't compete with PRISM's cameras starting.  It closes within about 6 seconds of closing PRISM, and any buffered audio is dropped unsent.
  - To turn captions off, close PRISM, or set **Captions** to **Off** in Settings.
  - Caption text goes to the HorseDoor relay so your overlay can show it.  While the relay can't be reached, the microphone stays closed.
  - The app looks for `PRISMLiveStudio.exe` in the Windows process list every 2 seconds.  It reads program names only.
- **Screenshots need a real stream.  Both must be true:**
  1. OBS reports that you are actively streaming (`obs-websocket` `GetStreamStatus.outputActive` / `StreamStateChanged`).
  2. The HorseDoor relay confirms that your Twitch channel is live.
  - Any screenshot request received at another time is refused with `not_live`.
- **If you stream without PRISM,** captions turn on when both of those are true and off when the stream ends.
- **With PRISM closed and no stream (gray or yellow tray icon):**
  - The microphone capture stream is completely closed (not just muted).
  - The app only stays connected to the relay to learn Twitch status, watches for OBS and PRISM, and checks for updates.
- **During a stream:**
  - The app records program names (exe names) and load numbers to help explain overload.  These files stay on this PC in `%LOCALAPPDATA%\HorseDoorLive\logs\load\`.  They contain no window titles, paths, command lines, user names, or caption text.
- **No media on disk or in logs:**
  - Audio, screenshots, and caption text are never written to disk or to log files.
  - Logs (`%LOCALAPPDATA%\HorseDoorLive\logs\`) only contain state changes, counts, versions, and errors.

## Install

1. Download the latest `HorseDoorLive-<version>-win64.zip` from GitHub Releases.
2. Unzip it anywhere (for example, your `Downloads` folder) and run `HorseDoorLive.exe`.
3. On first launch, the app installs itself into `%LOCALAPPDATA%\HorseDoorLive\`, adds a Start Menu shortcut, and opens the Settings window.

Updates are checked automatically at startup and every 6 hours while captions are off.  You can also check manually from the tray menu.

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
4. **Captions:** Choose how captions run:
   - **Large (best):** Uses Whisper `large-v3-turbo` on your NVIDIA GPU (`int8_float16`, about 1.6 GB of VRAM while captions are on, 0 GB when they are off).  If CUDA is unavailable or runs out of graphics memory, it falls back automatically to `small.en` on CPU.
   - **Small (uses less graphics memory):** Uses `small.en` (about 1 GB of VRAM on GPU, or `int8` on CPU) when a game needs the graphics memory.
   - **Off:** Disables speech recognition; the microphone never opens.
5. **Start with Windows:** Check this box if you want HorseDoor Live to launch automatically when you sign in to Windows.
6. Click **Save**.

## Live captions and first-run downloads

- **Voice-activity segmentation:** Silero VAD opens an utterance when speech begins, emits interim captions roughly every 0.8 seconds on GPU (2.0 seconds on CPU when keeping up), and emits a final caption after about 600 ms of silence or 15 seconds of continuous speech.
- **Busy graphics card:** When a game keeps the GPU busy, live captions update less often and finished captions use a lighter decode, so the game and stream get more of it.  Captions speed up again as soon as the GPU has room.
- **Microphone trouble:** If the microphone fails to open or stops delivering sound, the app restarts captions by itself, first after 5 seconds and then less often, up to once a minute.
- **Model unloading:** Whisper loads when captions turn on and unloads when they turn off, freeing all VRAM.
- **First-run downloads:** Speech models and NVIDIA CUDA runtime DLLs are downloaded in the background into `%LOCALAPPDATA%\HorseDoorLive\` with pinned SHA-256 verification (about 2.7 GB total for GPU Large including cuBLAS 12 and cuDNN 9 DLLs, or about 464 MB for CPU Small).

## Tray icon states

- **Gray:** Not live.  Microphone closed, no screenshots, model unloaded.
- **Red:** Captions on.  The microphone is open, except while speech models download, while the app retries a microphone that failed, or when **Captions** is **Off** during a stream.  During a stream, an OBS program screenshot is also sent every 6 seconds when the frame changes.
- **Yellow:** Attention needed (for example, OBS is unreachable, the OBS password is wrong, or the relay token was rejected).

**Keep captions on when PRISM is closed** in the tray menu turns captions on by hand, for testing the overlay or streaming with another app.  It opens the microphone only, never takes screenshots, shows a red icon with "Captions on (turned on by hand)", and stays on until you uncheck it or quit the app.

If another PC takes over the relay connection while this PC is idle, the tray shows "Not live (HorseDoor Live is running on another PC)" and reconnects when you open PRISM, start streaming in OBS, turn on captions by hand, or save Settings.  If PRISM is open on both PCs, only one captions: the one that is streaming if HorseDoor can tell from PRISM's connection, and otherwise the one where captions came on last.  Captions can pause for a second or two while that's settled.  The other keeps checking, at least every 30 seconds, and takes over when they stop or that PC's microphone fails.

Right-click the tray icon to copy the captions overlay URL for OBS, open Settings, check for updates, open the log folder, or quit.

Run `HorseDoorLive.exe --load-probe 15` from a terminal to sample local load for 15 seconds.  When started without a console or redirected output, diagnostic commands write to `%LOCALAPPDATA%\HorseDoorLive\logs\diagnostics-*.log`.

## Development

```powershell
uv sync
uv run pytest -q
```
