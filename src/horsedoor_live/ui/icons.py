"""Programmatic tray icon generation for gray, red, and yellow states."""

from __future__ import annotations

from PIL import Image, ImageDraw

from ..privacy_gate import TrayState

_COLORS: dict[TrayState, tuple[str, str]] = {
    TrayState.NOT_LIVE: ("#7A828C", "#4A5058"),
    TrayState.LIVE: ("#D9383A", "#8F1F21"),
    TrayState.ERROR: ("#E5A91A", "#946A08"),
}


def create_tray_icon(state: TrayState, size: int = 64) -> Image.Image:
    """Create a crisp circular tray icon for the given state."""
    fill, border = _COLORS.get(state, _COLORS[TrayState.NOT_LIVE])
    scale = 4
    canvas_size = size * scale
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = max(2, round(canvas_size * 0.08))
    stroke = max(2, round(canvas_size * 0.06))
    draw.ellipse(
        (pad, pad, canvas_size - pad, canvas_size - pad),
        fill=fill,
        outline=border,
        width=stroke,
    )

    # Small inner center dot for high contrast at 16x16.
    inner_r = max(2, round(canvas_size * 0.13))
    cx = canvas_size // 2
    cy = canvas_size // 2
    draw.ellipse(
        (cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r),
        fill="#FFFFFF",
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)
