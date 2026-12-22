"""Register optional desktop Qt adapters with headless core/utils/locales modules.

Kept strictly lightweight (no numpy/cv2/PIL imports) so calling ``install_qt_bridges()``
at desktop startup or in test fixtures preserves OpenFocus's lazy startup budget.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

_INSTALLED = False


def _create_qt_settings(mode: str, target: str, organization: str, application: str):
    from PyQt6.QtCore import QSettings

    if mode in ("data_dir", "portable"):
        return QSettings(target, QSettings.Format.IniFormat)
    return QSettings(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, organization, application,
    )


def _qt_standard_location(name: str) -> Optional[Path]:
    try:
        from PyQt6.QtCore import QStandardPaths
        loc_enum = getattr(QStandardPaths.StandardLocation, name, None)
        raw = QStandardPaths.writableLocation(loc_enum) if loc_enum is not None else ""
        if raw and str(raw).strip():
            return Path(str(raw).strip()).expanduser()
    except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError):
        return None
    return None


def _qt_beep() -> bool:
    from PyQt6.QtWidgets import QApplication
    if QApplication.instance() is not None:
        QApplication.beep()
        return True
    return False


def _qt_system_locale() -> str:
    from PyQt6.QtCore import QLocale
    return QLocale.system().name() or ""


def _qt_slot_alive(slot) -> bool:
    from PyQt6 import sip
    from PyQt6.QtCore import QObject
    owner = getattr(slot, "__self__", None)
    return not (isinstance(owner, QObject) and sip.isdeleted(owner))


def _register_qt_frame_codecs() -> None:
    from PyQt6.QtCore import QRect, QRectF
    from core._runtime_hooks import register_value_codec

    register_value_codec(
        "rect",
        QRect,
        lambda v: (v.x(), v.y(), v.width(), v.height()),
        lambda data: QRect(*data),
    )
    register_value_codec(
        "rectf",
        QRectF,
        lambda v: (v.x(), v.y(), v.width(), v.height()),
        lambda data: QRectF(*data),
    )


def _lazy_color_available() -> bool:
    import sys
    qt = sys.modules.get("PyQt6.QtCore")
    return (sys.byteorder == "little" and "PyQt6.QtGui" in sys.modules
            and qt is not None and qt.QT_VERSION >= 0x060800)


def _lazy_make_color_transform(source: bytes, target: bytes):
    from ui.qt_color_management import _make_qt_display_transform
    return _make_qt_display_transform(source, target)


def _lazy_apply_color_transform(image, transform):
    from ui.qt_color_management import _apply_qt_display_transform
    return _apply_qt_display_transform(image, transform)


def _lazy_run_pixel_worker(*args, **kwargs):
    from ui.frame_pixels import run_pixel_worker
    return run_pixel_worker(*args, **kwargs)


def install_qt_bridges() -> None:
    """Wire all desktop Qt adapters into headless modules once (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    import locales
    from core import _runtime_hooks, gallery_cache
    from utils import frame_pixels, settings_store, sound_notify

    settings_store.register_settings_backend(_create_qt_settings)
    gallery_cache.register_standard_location_resolver(_qt_standard_location)
    sound_notify.register_beep_handler(_qt_beep)
    locales.register_qt_hooks(locale_detector=_qt_system_locale, slot_alive_check=_qt_slot_alive)
    frame_pixels.register_pixel_worker_runner(_lazy_run_pixel_worker)
    _runtime_hooks.register_display_color_backend(
        _lazy_color_available, _lazy_make_color_transform, _lazy_apply_color_transform,
    )
    _register_qt_frame_codecs()
