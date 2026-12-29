"""Tkinter settings and first-run pairing window."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from ..constants import DEFAULT_RELAY_URL
from ..settings import SecretStore, Settings, normalize_captions_mode
from ..speech.capture import AudioDeviceInfo, list_wasapi_input_devices

SYSTEM_DEFAULT_LABEL = "System default"

CAPTIONS_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("large", "Large (best)"),
    ("small", "Small (uses less graphics memory)"),
    ("off", "Off"),
)
_CAPTIONS_MODE_TO_LABEL: dict[str, str] = dict(CAPTIONS_MODE_CHOICES)
_CAPTIONS_LABEL_TO_MODE: dict[str, str] = {label: mode for mode, label in CAPTIONS_MODE_CHOICES}


def captions_mode_to_label(mode: str) -> str:
    """Return the display label for a stored captions_mode value."""
    normalized = normalize_captions_mode(mode)
    return _CAPTIONS_MODE_TO_LABEL[normalized]


def captions_label_to_mode(label: str) -> str:
    """Return the stored captions_mode value for a display label."""
    return _CAPTIONS_LABEL_TO_MODE.get(label, "large")


def _entry_box(parent: tk.Widget) -> tk.Frame:
    """White bordered box that gives an Entry inner padding."""
    return tk.Frame(
        parent,
        bg="#FFFFFF",
        highlightthickness=1,
        highlightbackground="#8C959F",
        highlightcolor="#0969DA",
    )


def _add_tooltip(widget: tk.Widget, text: str, font: tuple) -> None:
    """Show a small tooltip below the widget while the pointer is over it."""
    tip: list[tk.Toplevel | None] = [None]

    def _show(_event: object) -> None:
        if tip[0] is not None:
            return
        win = tk.Toplevel(widget)
        win.wm_overrideredirect(True)
        win.wm_geometry(f"+{widget.winfo_rootx()}+{widget.winfo_rooty() + widget.winfo_height() + 4}")
        tk.Label(win, text=text, font=font, bg="#FFFFFF", fg="#1F2328", relief="solid", bd=1, padx=8, pady=4).pack()
        tip[0] = win

    def _hide(_event: object) -> None:
        if tip[0] is not None:
            tip[0].destroy()
            tip[0] = None

    widget.bind("<Enter>", _show)
    widget.bind("<Leave>", _hide)


def open_settings_window(
    settings: Settings,
    secrets: SecretStore,
    on_save: Callable[[Settings], None] | None = None,
    device_lister: Callable[[], list[AudioDeviceInfo]] = list_wasapi_input_devices,
    *,
    speech_status_text: str | None = None,
    subscribe_speech_status: Callable[[Callable[[str], None]], Callable[[], None]] | None = None,
    on_ready: Callable[[tk.Tk], None] | None = None,
    auto_close_ms: int | None = None,
) -> Settings | None:
    """Open the Settings dialog and return updated Settings if saved, else None."""
    result: list[Settings | None] = [None]

    root = tk.Tk()
    root.title("HorseDoor Live Settings")
    root.resizable(False, False)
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
    font_hint = ("Segoe UI", 9)

    container = tk.Frame(root, bg="#F5F6F8", padx=20, pady=20)
    container.pack(fill="both", expand=True)

    heading = tk.Label(
        container,
        text="HorseDoor Live Settings",
        font=font_title,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    )
    heading.pack(fill="x", pady=(0, 16))

    # Relay token
    tk.Label(
        container,
        text="Relay token",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    ).pack(fill="x", pady=(0, 8))

    token_row = tk.Frame(container, bg="#F5F6F8")
    token_row.pack(fill="x", pady=(0, 16))

    token_var = tk.StringVar(value=secrets.get_relay_token())
    token_entry_box = _entry_box(token_row)
    token_entry = tk.Entry(
        token_entry_box,
        textvariable=token_var,
        show="*",
        font=font_body,
        width=36,
        relief="flat",
        bd=0,
        bg="#FFFFFF",
        fg="#1F2328",
    )

    token_visible = [False]

    def _toggle_token() -> None:
        token_visible[0] = not token_visible[0]
        token_entry.configure(show="" if token_visible[0] else "*")
        token_btn.configure(text="Hide" if token_visible[0] else "Show")

    token_btn = tk.Button(
        token_row,
        text="Show",
        font=font_body,
        command=_toggle_token,
        padx=12,
        pady=4,
        relief="groove",
        bg="#FFFFFF",
        fg="#1F2328",
    )
    token_btn.pack(side="right", padx=(8, 0))
    token_entry.pack(fill="x", expand=True, padx=8, pady=6)
    token_entry_box.pack(side="left", fill="x", expand=True)

    # OBS password
    obs_label = tk.Label(
        container,
        text="OBS WebSocket password",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    )
    obs_label.pack(fill="x", pady=(0, 8))
    _add_tooltip(obs_label, "In OBS: Tools > WebSocket Server Settings", font_hint)

    obs_row = tk.Frame(container, bg="#F5F6F8")
    obs_row.pack(fill="x", pady=(0, 16))

    obs_var = tk.StringVar(value=secrets.get_obs_password())
    obs_entry_box = _entry_box(obs_row)
    obs_entry = tk.Entry(
        obs_entry_box,
        textvariable=obs_var,
        show="*",
        font=font_body,
        width=36,
        relief="flat",
        bd=0,
        bg="#FFFFFF",
        fg="#1F2328",
    )

    obs_visible = [False]

    def _toggle_obs() -> None:
        obs_visible[0] = not obs_visible[0]
        obs_entry.configure(show="" if obs_visible[0] else "*")
        obs_btn.configure(text="Hide" if obs_visible[0] else "Show")

    obs_btn = tk.Button(
        obs_row,
        text="Show",
        font=font_body,
        command=_toggle_obs,
        padx=12,
        pady=4,
        relief="groove",
        bg="#FFFFFF",
        fg="#1F2328",
    )
    obs_btn.pack(side="right", padx=(8, 0))
    obs_entry.pack(fill="x", expand=True, padx=8, pady=6)
    obs_entry_box.pack(side="left", fill="x", expand=True)

    # Microphone picker
    tk.Label(
        container,
        text="Microphone",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    ).pack(fill="x", pady=(0, 8))

    devices = device_lister()
    mic_choices = [SYSTEM_DEFAULT_LABEL] + [d.name for d in devices]
    current_mic = settings.mic_device if settings.mic_device in mic_choices else SYSTEM_DEFAULT_LABEL
    mic_var = tk.StringVar(value=current_mic)
    mic_combo = ttk.Combobox(
        container,
        textvariable=mic_var,
        values=mic_choices,
        state="readonly",
        font=font_body,
        width=46,
    )
    mic_combo.pack(fill="x", ipady=4, pady=(0, 16))

    # Captions setting
    captions_label = tk.Label(
        container,
        text="Captions",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    )
    captions_label.pack(fill="x", pady=(0, 8))
    _add_tooltip(
        captions_label,
        "Large uses about 1.6 GB graphics memory; Small uses about 1 GB; Off never opens the microphone.",
        font_hint,
    )

    captions_var = tk.StringVar(value=captions_mode_to_label(settings.captions_mode))
    captions_combo = ttk.Combobox(
        container,
        textvariable=captions_var,
        values=[label for _, label in CAPTIONS_MODE_CHOICES],
        state="readonly",
        font=font_body,
        width=46,
    )
    captions_combo.pack(fill="x", ipady=4, pady=(0, 8))

    speech_status_var = tk.StringVar(value=speech_status_text or "Speech status unavailable")
    speech_status_label = tk.Label(
        container,
        textvariable=speech_status_var,
        font=font_body,
        fg="#57606A",
        bg="#F5F6F8",
        anchor="w",
    )
    speech_status_label.pack(fill="x", pady=(0, 16))

    unsubscribe_status: list[Callable[[], None] | None] = [None]
    status_timer: list[str | None] = [None]
    if subscribe_speech_status is not None:
        # Status arrives from other threads.  Calling Tk from one of those waits for this window,
        # which may itself be waiting for that thread while it saves, so only leave a note here.
        latest_status: list[str | None] = [None]

        def _on_status_update(new_text: str) -> None:
            latest_status[0] = new_text

        def _show_latest_status() -> None:
            if latest_status[0] is not None:
                speech_status_var.set(latest_status[0])
            status_timer[0] = root.after(200, _show_latest_status)

        unsubscribe_status[0] = subscribe_speech_status(_on_status_update)
        status_timer[0] = root.after(200, _show_latest_status)

    # Relay URL
    tk.Label(
        container,
        text="Relay URL",
        font=font_label,
        fg="#1F2328",
        bg="#F5F6F8",
        anchor="w",
    ).pack(fill="x", pady=(0, 8))

    relay_url_var = tk.StringVar(value=settings.effective_relay_url())
    relay_entry_box = _entry_box(container)
    relay_entry = tk.Entry(
        relay_entry_box,
        textvariable=relay_url_var,
        font=font_body,
        width=48,
        relief="flat",
        bd=0,
        bg="#FFFFFF",
        fg="#1F2328",
    )
    relay_entry.pack(fill="x", expand=True, padx=8, pady=6)
    relay_entry_box.pack(fill="x", pady=(0, 16))

    # Start with Windows
    startup_var = tk.BooleanVar(value=settings.start_with_windows)
    startup_chk = tk.Checkbutton(
        container,
        text="Start with Windows",
        variable=startup_var,
        font=font_body,
        bg="#F5F6F8",
        fg="#1F2328",
        activebackground="#F5F6F8",
        anchor="w",
    )
    startup_chk.pack(fill="x", pady=(0, 16))

    # Buttons
    btn_row = tk.Frame(container, bg="#F5F6F8")
    btn_row.pack(fill="x")

    def _cleanup_and_destroy() -> None:
        if unsubscribe_status[0] is not None:
            try:
                unsubscribe_status[0]()
            except Exception:
                pass
            unsubscribe_status[0] = None
        if status_timer[0] is not None:
            root.after_cancel(status_timer[0])
            status_timer[0] = None
        if root.winfo_exists():
            root.destroy()

    def _on_cancel() -> None:
        result[0] = None
        _cleanup_and_destroy()

    def _on_save() -> None:
        secrets.set_relay_token(token_var.get())
        secrets.set_obs_password(obs_var.get())
        chosen_mic = mic_var.get()
        updated = Settings(
            mic_device=None if chosen_mic == SYSTEM_DEFAULT_LABEL else chosen_mic,
            start_with_windows=bool(startup_var.get()),
            relay_url=relay_url_var.get().strip() or DEFAULT_RELAY_URL,
            obs_url=settings.effective_obs_url(),
            first_run_completed=True,
            captions_mode=captions_label_to_mode(captions_var.get()),
        )
        result[0] = updated
        if on_save is not None:
            on_save(updated)
        _cleanup_and_destroy()

    root.protocol("WM_DELETE_WINDOW", _on_cancel)

    save_btn = tk.Button(
        btn_row,
        text="Save",
        font=font_label,
        command=_on_save,
        padx=18,
        pady=6,
        bg="#0969DA",
        fg="#FFFFFF",
        activebackground="#0550AE",
        activeforeground="#FFFFFF",
        relief="flat",
    )
    save_btn.pack(side="right")

    cancel_btn = tk.Button(
        btn_row,
        text="Cancel",
        font=font_body,
        command=_on_cancel,
        padx=14,
        pady=6,
        bg="#FFFFFF",
        fg="#1F2328",
        relief="groove",
    )
    cancel_btn.pack(side="right", padx=(0, 10))

    root.update_idletasks()
    width = root.winfo_reqwidth()
    height = root.winfo_reqheight()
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
    return result[0]
