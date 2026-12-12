"""Tkinter window for browsing, creating, and restoring streaming settings backups."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

from ..settings_backup import (
    APP_SPECS,
    AppRunningError,
    BackupRestoreError,
    BackupVersion,
    SettingsBackupManager,
    format_backup_datetime,
    is_streaming_app_running,
    running_app_error_message,
)
from .tray import open_folder_in_explorer

_NO_BACKUPS_LABEL = "No backups available"


def format_version_changes(version: BackupVersion) -> str:
    """Format changed scene collections and before-restore tag for display."""
    if version.changed_scenes is None:
        base = "Initial backup"
    elif version.changed_scenes:
        base = ", ".join(version.changed_scenes)
    else:
        base = "No scene changes"
    if version.manifest.before_restore:
        return f"{base} [before restore]"
    return base


def open_restore_confirm_dialog(
    parent: tk.Misc,
    *,
    app_display_name: str,
    version_when: str,
    on_ready: Callable[[tk.Toplevel, dict[str, tk.Widget]], None] | None = None,
) -> bool:
    """Show a modal restore confirmation dialog where Cancel has focus and Enter never confirms."""
    confirmed = [False]

    dialog = tk.Toplevel(parent)
    dialog.title("Confirm Restore")
    dialog.resizable(False, False)
    dialog.configure(bg="#F5F6F8")
    dialog.transient(parent)

    font_label = ("Segoe UI", 9, "bold")
    font_body = ("Segoe UI", 9)

    frame = tk.Frame(dialog, bg="#F5F6F8", padx=20, pady=20)
    frame.pack(fill="both", expand=True)

    message = (
        f"Restore {app_display_name} settings to the backup from {version_when}?\n\n"
        "Your current settings will be backed up first before restoring."
    )
    msg_label = tk.Label(
        frame,
        text=message,
        font=font_body,
        fg="#1F2328",
        bg="#F5F6F8",
        justify="left",
        anchor="w",
        wraplength=380,
    )
    msg_label.pack(fill="x", pady=(0, 18))

    btn_row = tk.Frame(frame, bg="#F5F6F8")
    btn_row.pack(fill="x")

    def _on_cancel() -> None:
        confirmed[0] = False
        if dialog.winfo_exists():
            dialog.destroy()

    def _on_confirm() -> None:
        confirmed[0] = True
        if dialog.winfo_exists():
            dialog.destroy()

    def _block_enter(_event: object) -> str:
        return "break"

    restore_btn = tk.Button(
        btn_row,
        text="Restore",
        font=font_label,
        command=_on_confirm,
        default="normal",
        padx=16,
        pady=6,
        bg="#0969DA",
        fg="#FFFFFF",
        activebackground="#0550AE",
        activeforeground="#FFFFFF",
        relief="flat",
    )
    restore_btn.pack(side="right")

    cancel_btn = tk.Button(
        btn_row,
        text="Cancel",
        font=font_body,
        command=_on_cancel,
        default="active",
        padx=14,
        pady=6,
        bg="#FFFFFF",
        fg="#1F2328",
        relief="groove",
    )
    cancel_btn.pack(side="right", padx=(0, 10))

    dialog.protocol("WM_DELETE_WINDOW", _on_cancel)
    dialog.bind("<Return>", _block_enter)
    dialog.bind("<KP_Enter>", _block_enter)
    restore_btn.bind("<Return>", _block_enter)
    restore_btn.bind("<KP_Enter>", _block_enter)
    cancel_btn.bind("<Return>", _block_enter)
    cancel_btn.bind("<KP_Enter>", _block_enter)
    dialog.bind("<Escape>", lambda _event: _on_cancel())

    dialog.update_idletasks()
    width = dialog.winfo_reqwidth()
    height = dialog.winfo_reqheight()
    x = max(0, (dialog.winfo_screenwidth() - width) // 2)
    y = max(0, (dialog.winfo_screenheight() - height) // 2)
    dialog.geometry(f"{width}x{height}+{x}+{y}")
    dialog.grab_set()
    dialog.lift()
    cancel_btn.focus_set()
    dialog.after_idle(cancel_btn.focus_set)

    if on_ready is not None:
        widgets: dict[str, tk.Widget] = {
            "dialog": dialog,
            "message": msg_label,
            "restore": restore_btn,
            "cancel": cancel_btn,
        }

        def _ready() -> None:
            dialog.update()
            cancel_btn.focus_set()
            dialog.update()
            on_ready(dialog, widgets)

        dialog.after(50, _ready)

    parent.wait_window(dialog)
    return confirmed[0]


def open_backups_window(
    manager: SettingsBackupManager,
    *,
    on_ready: Callable[[tk.Tk], None] | None = None,
    auto_close_ms: int | None = None,
) -> None:
    """Open the Settings Backups and rollback dialog."""
    root = tk.Tk()
    root.title("HorseDoor Live Settings Backups")
    root.minsize(640, 420)
    root.configure(bg="#F5F6F8")

    style = ttk.Style(root)
    try:
        style.theme_use("vista")
    except tk.TclError:
        pass
    style.configure("TCombobox", padding=(8, 5))

    try:
        from PIL import ImageTk

        from ..privacy_gate import TrayState
        from .icons import create_tray_icon

        window_icon = ImageTk.PhotoImage(create_tray_icon(TrayState.LIVE).resize((32, 32)))
        root.iconphoto(True, window_icon)
    except Exception:
        window_icon = None

    font_title = ("Segoe UI", 13, "bold")
    font_label = ("Segoe UI", 9, "bold")
    font_body = ("Segoe UI", 9)

    container = tk.Frame(root, bg="#F5F6F8", padx=20, pady=20)
    container.pack(fill="both", expand=True)

    tk.Label(
        container,
        text="Settings Backups",
        font=font_title,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    ).pack(fill="x", pady=(0, 14))

    app_row = tk.Frame(container, bg="#F5F6F8")
    app_row.pack(fill="x", pady=(0, 12))

    tk.Label(
        app_row,
        text="Application",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    ).pack(side="left", padx=(0, 10))

    app_var = tk.StringVar()
    app_combo = ttk.Combobox(
        app_row,
        textvariable=app_var,
        state="readonly",
        font=font_body,
        width=28,
    )
    app_combo.pack(side="left")

    tk.Label(
        container,
        text="Saved versions (newest first)",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    ).pack(fill="x", pady=(0, 6))

    tree_frame = tk.Frame(
        container,
        bg="#FFFFFF",
        highlightthickness=1,
        highlightbackground="#8C959F",
    )
    tree_frame.pack(fill="both", expand=True, pady=(0, 12))

    columns = ("when", "files", "scenes")
    tree = ttk.Treeview(tree_frame, columns=columns, show="headings", selectmode="browse", height=10)
    tree.heading("when", text="Date & Time", anchor="w")
    tree.heading("files", text="Files", anchor="w")
    tree.heading("scenes", text="Changed Scene Collections", anchor="w")
    tree.column("when", width=180, minwidth=150, stretch=False)
    tree.column("files", width=80, minwidth=65, stretch=False)
    tree.column("scenes", width=320, minwidth=180, stretch=True)

    scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    tree.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    status_var = tk.StringVar(value="Select a version to restore.")
    tk.Label(
        container,
        textvariable=status_var,
        font=font_body,
        fg="#57606A",
        bg="#F5F6F8",
        anchor="w",
    ).pack(fill="x", pady=(0, 14))

    btn_row = tk.Frame(container, bg="#F5F6F8")
    btn_row.pack(fill="x")

    displayed_versions: dict[str, BackupVersion] = {}
    label_to_app_key: dict[str, str] = {}

    def _current_app_key() -> str | None:
        return label_to_app_key.get(app_var.get())

    def _selected_version() -> BackupVersion | None:
        sel = tree.selection()
        if not sel:
            return None
        return displayed_versions.get(sel[0])

    def _update_restore_state() -> None:
        has_selection = _selected_version() is not None
        restore_btn.configure(state="normal" if has_selection else "disabled")

    def _populate_versions(*_args: object) -> None:
        for item_id in tree.get_children():
            tree.delete(item_id)
        displayed_versions.clear()

        app_key = _current_app_key()
        if app_key is None:
            _update_restore_state()
            return

        versions = manager.list_versions(app_key)
        for idx, ver in enumerate(versions):
            iid = f"v_{idx}"
            displayed_versions[iid] = ver
            when_str = format_backup_datetime(ver.created_local_dt)
            file_count = len(ver.manifest.files)
            files_str = "1 file" if file_count == 1 else f"{file_count} files"
            changes_str = format_version_changes(ver)
            tree.insert("", "end", iid=iid, values=(when_str, files_str, changes_str))

        _update_restore_state()

    def _refresh_apps(*, prefer_app: str | None = None) -> None:
        prev_key = prefer_app or _current_app_key()
        apps_with_backups = manager.list_apps_with_backups()
        label_to_app_key.clear()

        if not apps_with_backups:
            app_combo.configure(values=[_NO_BACKUPS_LABEL], state="disabled")
            app_var.set(_NO_BACKUPS_LABEL)
            status_var.set("No backups found yet. Click Back up now to create one.")
            _populate_versions()
            return

        labels: list[str] = []
        for app_key in apps_with_backups:
            label = APP_SPECS[app_key].display_name
            label_to_app_key[label] = app_key
            labels.append(label)

        app_combo.configure(values=labels, state="readonly")
        if prev_key and prev_key in apps_with_backups:
            app_var.set(APP_SPECS[prev_key].display_name)
        else:
            app_var.set(labels[0])
        _populate_versions()

    def _on_backup_now() -> None:
        backup_btn.configure(state="disabled")
        status_var.set("Backing up settings...")

        def _worker() -> None:
            try:
                outcomes = manager.backup_all()
            except Exception as exc:
                msg = f"Backup failed: {exc}"
                preferred = None
            else:
                saved = [o for o in outcomes if o.status == "saved"]
                skipped = [o for o in outcomes if o.status in ("skipped_invalid_json", "skipped_locked")]
                if saved:
                    parts = [
                        f"{APP_SPECS[o.app].display_name} ({len(o.version.manifest.files)} files)"
                        for o in saved
                        if o.version is not None
                    ]
                    msg = f"Saved backup: {', '.join(parts)}."
                    preferred = saved[0].app
                elif skipped:
                    reasons = [f"{APP_SPECS[o.app].display_name}: {o.reason}" for o in skipped]
                    msg = f"Backup skipped ({'; '.join(reasons)})."
                    preferred = None
                elif outcomes:
                    msg = "No settings changes since the latest backup."
                    preferred = None
                else:
                    msg = "Neither PRISM Live Studio nor OBS Studio settings folder was found."
                    preferred = None

            def _finish() -> None:
                if not root.winfo_exists():
                    return
                backup_btn.configure(state="normal")
                _refresh_apps(prefer_app=preferred)
                status_var.set(msg)

            try:
                if root.winfo_exists():
                    root.after(0, _finish)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_open_folder() -> None:
        app_key = _current_app_key()
        target = manager.app_backups_dir(app_key) if app_key else manager.backups_dir
        try:
            open_folder_in_explorer(target)
        except Exception as exc:
            messagebox.showerror("Open Folder Failed", f"Could not open backup folder: {exc}", parent=root)

    def _on_restore() -> None:
        app_key = _current_app_key()
        version = _selected_version()
        if app_key is None or version is None:
            return

        if is_streaming_app_running(app_key, process_lister=manager.process_lister):
            messagebox.showerror("Cannot Restore", running_app_error_message(app_key), parent=root)
            return

        display_name = APP_SPECS[app_key].display_name
        when_str = format_backup_datetime(version.created_local_dt)
        confirmed = open_restore_confirm_dialog(
            root,
            app_display_name=display_name,
            version_when=when_str,
        )
        if not confirmed:
            return

        try:
            manager.restore_backup(app_key, version.zip_path)
        except AppRunningError as exc:
            messagebox.showerror("Cannot Restore", str(exc), parent=root)
            return
        except BackupRestoreError as exc:
            messagebox.showerror("Restore Failed", str(exc), parent=root)
            status_var.set(f"Restore failed: {exc}")
            _refresh_apps(prefer_app=app_key)
            return

        _refresh_apps(prefer_app=app_key)
        status_var.set(f"Restored {display_name} settings from {when_str}.")
        messagebox.showinfo(
            "Restore Complete",
            f"Restored {display_name} settings from {when_str}.\n\n"
            "Your previous settings were saved as a 'before restore' backup.",
            parent=root,
        )

    backup_btn = tk.Button(
        btn_row,
        text="Back up now",
        font=font_body,
        command=_on_backup_now,
        padx=12,
        pady=6,
        bg="#FFFFFF",
        fg="#1F2328",
        relief="groove",
    )
    backup_btn.pack(side="left")

    open_folder_btn = tk.Button(
        btn_row,
        text="Open backup folder",
        font=font_body,
        command=_on_open_folder,
        padx=12,
        pady=6,
        bg="#FFFFFF",
        fg="#1F2328",
        relief="groove",
    )
    open_folder_btn.pack(side="left", padx=(8, 0))

    close_btn = tk.Button(
        btn_row,
        text="Close",
        font=font_body,
        command=root.destroy,
        padx=14,
        pady=6,
        bg="#FFFFFF",
        fg="#1F2328",
        relief="groove",
    )
    close_btn.pack(side="right")

    restore_btn = tk.Button(
        btn_row,
        text="Restore...",
        font=font_label,
        command=_on_restore,
        state="disabled",
        padx=16,
        pady=6,
        bg="#0969DA",
        fg="#FFFFFF",
        activebackground="#0550AE",
        activeforeground="#FFFFFF",
        relief="flat",
    )
    restore_btn.pack(side="right", padx=(0, 10))

    app_combo.bind("<<ComboboxSelected>>", _populate_versions)
    tree.bind("<<TreeviewSelect>>", lambda _event: _update_restore_state())

    _refresh_apps()

    root.update_idletasks()
    width = max(680, root.winfo_reqwidth())
    height = max(440, root.winfo_reqheight())
    x = max(0, (root.winfo_screenwidth() - width) // 2)
    y = max(0, (root.winfo_screenheight() - height) // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.lift()

    if auto_close_ms is not None:
        root.after(auto_close_ms, root.destroy)

    if on_ready is not None:
        def _ready() -> None:
            try:
                root.update()
                on_ready(root)
            finally:
                if auto_close_ms is not None and root.winfo_exists():
                    root.destroy()

        root.after(150, _ready)

    root.mainloop()
