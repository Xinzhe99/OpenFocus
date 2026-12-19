"""Cross-platform non-blocking completion sound notifications for OpenFocus."""
from __future__ import annotations

import os
import sys

from utils.logging_setup import get_logger

_logger = get_logger(__name__)


def is_headless_environment() -> bool:
    """True when running under offscreen/headless Qt or automated tests."""
    qpa = (os.environ.get("QT_QPA_PLATFORM") or "").strip().lower()
    silent = (os.environ.get("OPENFOCUS_SILENT") or "").strip().lower()
    return (qpa in ("offscreen", "minimal", "minimalegl", "vnc")
            or bool(os.environ.get("PYTEST_CURRENT_TEST"))
            or silent in ("1", "true", "yes", "on"))


def _qt_beep() -> bool:
    try:
        from PyQt6.QtWidgets import QApplication
        if QApplication.instance() is not None:
            QApplication.beep()
            return True
    except Exception:
        _logger.debug("Qt completion beep unavailable", exc_info=True)
    return False


def play_completion_sound(enabled: bool = True, *, force: bool = False) -> bool:
    """Play a brief, non-blocking completion chime when enabled."""
    if not enabled or (not force and is_headless_environment()):
        return False
    if sys.platform == "win32":
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_OK)
            return True
        except Exception:
            _logger.debug("winsound completion beep failed", exc_info=True)
            return _qt_beep()
    return _qt_beep()
