"""Pure-Python video export option constants shared with the lightweight CLI parser."""
from __future__ import annotations

QUALITY_PRESETS: tuple[str, ...] = ("high", "balanced", "compact")
PLAYBACK_MODES: tuple[str, ...] = ("forward", "ping_pong", "reverse")
RESOLUTION_ORDER: tuple[str, ...] = ("original", "4k", "1080p", "720p")
VIDEO_FORMAT_ORDER: tuple[str, ...] = ("mp4", "mov", "mkv", "avi", "webm")

__all__ = (
    "PLAYBACK_MODES",
    "QUALITY_PRESETS",
    "RESOLUTION_ORDER",
    "VIDEO_FORMAT_ORDER",
)
