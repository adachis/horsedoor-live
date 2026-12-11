# HorseDoor Live

HorseDoor Live is a small Windows system tray app for your streaming PC.  While your Twitch stream is live, it sends periodic OBS program screenshots to the HorseDoor relay.  Live microphone captions come in a later version; until then the app never opens the microphone.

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
- **No media on disk or in logs:**
  - Audio, screenshots, and caption text are never written to disk or to log files.
  - Logs (`%LOCALAPPDATA%\HorseDoorLive\logs\`) only contain state changes, counts, versions, and errors.

## Install

1. Download the latest `HorseDoorLive-<version>-win64.zip` from GitHub Releases.
2. Unzip it anywhere (for example, your `Downloads` folder) and run `HorseDoorLive.exe`.
3. On first launch, the app installs itself into `%LOCALAPPDATA%\HorseDoorLive\`, adds a Start Menu shortcut, and opens the Settings window.

Updates are checked automatically at startup and every 6 hours while you are not live.  You can also check manually from the tray menu.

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
4. **Start with Windows:** Check this box if you want HorseDoor Live to launch automatically when you sign in to Windows.
5. Click **Save**.

## Tray icon states

- **Gray:** Not live.  Microphone closed, no screenshots.
- **Red:** Live.  OBS program screenshot sent every 6 seconds (when the frame changes).  Once captions ship, the microphone is open only in this state.
- **Yellow:** Attention needed (for example, OBS is unreachable, the OBS password is wrong, or the relay token was rejected).

Right-click the tray icon to copy the captions overlay URL for OBS, open Settings, check for updates, open the log folder, or quit.

## Development

```powershell
uv sync
uv run pytest -q
```
