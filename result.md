# PRISM and OBS Settings Backups with Rollback

## Files Changed

- `C:\Users\adachis\work\hd-settings-backup\src\horsedoor_live\constants.py` — Added `SETTINGS_BACKUPS_DIR_NAME`, backup timing and retention constants, and `get_settings_backups_dir()`.
- `C:\Users\adachis\work\hd-settings-backup\src\horsedoor_live\settings_backup.py` — Added allowlist-based backup collection, 20 MB file limit, JSON consistency check with 10-second retry, content-hash deduplication, 183-day and 2 GB retention pruning, Win32 process detection distinguishing PRISM's `obs64.exe` from OBS Studio, and atomic-verified restore with automatic pre-restore safety backup and rollback-on-failure.
- `C:\Users\adachis\work\hd-settings-backup\src\horsedoor_live\ui\backups_window.py` — Added the Settings Backups tkinter window and modal restore confirmation dialog (Cancel focused by default, Enter blocked from confirming).
- `C:\Users\adachis\work\hd-settings-backup\src\horsedoor_live\ui\tray.py` — Added the `Settings backups...` menu item next to `Open log folder`.
- `C:\Users\adachis\work\hd-settings-backup\src\horsedoor_live\app.py` — Wired `SettingsBackupManager`, `open_settings_backups()`, and the background `_backup_loop()` (2-minute startup delay, 30-minute interval).
- `C:\Users\adachis\work\hd-settings-backup\tests\test_settings_backup.py` — Added 13 unit and UI tests covering allowlisting, 20 MB skip, deduplication, JSON/lock retry and skip, retention by age and size cap, running-process refusal, exact restore, hash-mismatch abort, partial-failure rollback, tray menu, rollback UI, and background loop.

## How to Use

1. **Automatic backups:**  About two minutes after HorseDoor Live starts, and every 30 minutes afterward, it checks `%APPDATA%\PRISMLiveStudio` and `%APPDATA%\obs-studio`.  When allowlisted settings change, a timestamped archive is saved under `%LOCALAPPDATA%\HorseDoorLive\settings-backups\<prism|obs>\<YYYYMMDD-HHMMSS>.zip`.
2. **Browse and back up manually:**  Right-click the HorseDoor Live tray icon and choose **Settings backups...**.  Select the streaming app (only apps with backups appear) to view versions newest first with local timestamps, file counts, and changed scene collections.  Click **Back up now** to trigger an immediate check, or **Open backup folder** to open the backup directory in File Explorer.
3. **Restore a previous version:**  Close PRISM Live Studio or OBS Studio first.  Select a version in the list and click **Restore...**, then review and click **Restore** in the confirmation dialog (Enter does not confirm, and Cancel has initial focus).  Current allowlisted settings are saved first as a `[before restore]` backup before restoring the selected version.

## Test Results

- `uv run --frozen pytest -q`: 51 passed, 1 skipped (38 existing tests passed, 1 existing relay integration test skipped because `HORSEDOOR_RELAY_DIR` is not set to a relay checkout with `node_modules`, and 13 new tests in `C:\Users\adachis\work\hd-settings-backup\tests\test_settings_backup.py` passed).
- `uv run --frozen horsedoor-live --self-test`: exited with code `0`.
- Verified one real backup pass against a temporary fake settings tree inside `C:\Users\adachis\work\hd-settings-backup\_verify_tmp`: confirmed `20261212-131610.zip` contained `manifest.json` and the 4 allowlisted files while excluding `obs-browser` and `resources`, then removed `_verify_tmp`.

## Notes and Limitations

- In this non-interactive session without a foreground desktop window, Win32 `focus_get()` does not assign OS keyboard focus to newly created windows; the confirmation dialog sets `default="active"` on Cancel, calls `focus_set()` on Cancel, and binds `<Return>` and `<KP_Enter>` to `"break"` so Enter never confirms.  Interactive desktop focus behavior was not tested visually on a live desktop.
- Did not test against a real `%APPDATA%\PRISMLiveStudio` or `%APPDATA%\obs-studio` folder, per instructions.
