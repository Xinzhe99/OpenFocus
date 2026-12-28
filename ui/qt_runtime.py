"""Register optional desktop Qt adapters with headless core/utils/locales modules.

Kept strictly lightweight (no numpy/cv2/PIL imports) so calling ``install_qt_bridges()``
at desktop startup or in test fixtures preserves OpenFocus's lazy startup budget.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from typing import Optional

_INSTALLED = False
_PLATFORM_THEME = "QT_QPA_PLATFORMTHEME"
_PORTAL_THEME = "xdgdesktopportal"
# Desktops on which Qt picks its GTK theme, and so a native picker, by itself.
_GTK_DESKTOPS = {"gnome", "x-cinnamon", "unity", "mate", "xfce", "lxde", "pantheon"}


def _has_platform_theme(name: str) -> bool:
    """Whether the Qt libraries in use have a plugin for the theme ``name``.

    PyQt does not expose plugin metadata, and file names need not match the
    theme name, so look for the key that Qt embeds in the plugin.
    """
    from PyQt6.QtCore import QCoreApplication

    key = name.encode()
    for root in QCoreApplication.libraryPaths():
        for plugin in Path(root, "platformthemes").glob("*.so"):
            try:
                if key in plugin.read_bytes().lower():
                    return True
            except OSError:
                continue
    return False


def _needs_portal_theme() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] in ("offscreen", "minimal"):
        return False
    requested = os.environ.get(_PLATFORM_THEME, "").strip().lower()
    desktops = os.environ.get("XDG_CURRENT_DESKTOP", "").lower().split(":")
    if not requested and _GTK_DESKTOPS.intersection(desktops):
        return False
    if requested and _has_platform_theme(requested):
        return False
    return _has_platform_theme(_PORTAL_THEME)


@contextmanager
def native_picker_theme():
    """Construct the application with a platform theme that has file pickers.

    A desktop may request a theme that only the system Qt has a plugin for.
    Bundled Qt then loads none, and has no native file dialog. The variable is
    restored so that programs started from OpenFocus keep the desktop's theme.
    """
    if not _needs_portal_theme():
        yield
        return
    previous = os.environ.get(_PLATFORM_THEME)
    os.environ[_PLATFORM_THEME] = _PORTAL_THEME
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_PLATFORM_THEME, None)
        else:
            os.environ[_PLATFORM_THEME] = previous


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
