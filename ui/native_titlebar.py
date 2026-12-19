"""Cross-platform native OS title-bar dark/light synchronization (Win32 DWM & macOS Cocoa)."""
from __future__ import annotations

import sys

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication, QWidget

from utils.logging_setup import get_logger

_logger = get_logger(__name__)


def _has_native_titlebar(widget) -> bool:
    if not isinstance(widget, QWidget) or not widget.isWindow():
        return False
    flags = widget.windowFlags()
    wtype = flags & Qt.WindowType.WindowType_Mask
    if wtype in (
        Qt.WindowType.Popup,
        Qt.WindowType.ToolTip,
        Qt.WindowType.SplashScreen,
        Qt.WindowType.SubWindow,
    ):
        return False
    return not bool(flags & Qt.WindowType.FramelessWindowHint)


def _apply_win32_titlebar_theme(hwnd: int, dark: bool) -> bool:
    import ctypes

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    dwmapi = windll.dwmapi
    value = ctypes.c_int(1 if dark else 0)
    for attribute in (20, 19):
        if dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value)) == 0:
            return True
    return False


def _apply_macos_titlebar_theme(view_ptr: int, dark: bool) -> bool:
    import ctypes
    import ctypes.util

    lib_path = ctypes.util.find_library("objc") or "/usr/lib/libobjc.A.dylib"
    objc = ctypes.cdll.LoadLibrary(lib_path)
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p

    # Distinct CFUNCTYPE wrappers keep objc_msgSend ABI-exact on both arm64 and x86_64.
    msg_0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_str = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(("objc_msgSend", objc))
    msg_1 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_void_1 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))

    ns_window = msg_0(ctypes.c_void_p(view_ptr), objc.sel_registerName(b"window"))
    if not ns_window:
        return False
    ns_string_cls = objc.objc_getClass(b"NSString")
    ns_appearance_cls = objc.objc_getClass(b"NSAppearance")
    if not ns_string_cls or not ns_appearance_cls:
        return False
    name = b"NSAppearanceNameDarkAqua" if dark else b"NSAppearanceNameAqua"
    ns_name = msg_str(ns_string_cls, objc.sel_registerName(b"stringWithUTF8String:"), name)
    appearance = msg_1(ns_appearance_cls, objc.sel_registerName(b"appearanceNamed:"), ns_name)
    if not appearance:
        return False
    msg_void_1(ns_window, objc.sel_registerName(b"setAppearance:"), appearance)
    return True


def apply_native_titlebar_theme(widget, dark: bool = True) -> bool:
    """Sync a titled top-level window/dialog's native OS title bar (Win32 DWM / macOS NSWindow)."""
    if not _has_native_titlebar(widget):
        return False
    platform_name = QGuiApplication.platformName()
    if sys.platform == "win32":
        if platform_name != "windows":
            return False
    elif sys.platform == "darwin":
        if platform_name != "cocoa":
            return False
    else:
        return False
    handle = widget.windowHandle()
    if handle is None:
        return False
    try:
        wid = int(handle.winId())
        if not wid:
            return False
        if sys.platform == "win32":
            return _apply_win32_titlebar_theme(wid, bool(dark))
        return _apply_macos_titlebar_theme(wid, bool(dark))
    except Exception:
        _logger.debug("Native title bar theme update skipped", exc_info=True)
        return False


class _NativeTitleBarThemeSync(QObject):
    """App-level filter keeping all top-level windows and dialogs synced with the active theme."""

    def __init__(self, app: QApplication, dark: bool):
        super().__init__(app)
        self.dark = bool(dark)

    def sync_all(self) -> None:
        for widget in QApplication.topLevelWidgets():
            if _has_native_titlebar(widget) and widget.windowHandle() is not None:
                apply_native_titlebar_theme(widget, dark=self.dark)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Show, QEvent.Type.WinIdChange) and _has_native_titlebar(obj):
            apply_native_titlebar_theme(obj, dark=self.dark)
        return False


def sync_app_native_titlebars(dark: bool = True) -> bool:
    """Install the app-wide native title-bar filter once and sync all open top-level windows."""
    app = QApplication.instance()
    if app is None:
        return False
    sync = getattr(app, "_native_titlebar_theme_sync", None)
    if sync is None or sip.isdeleted(sync):
        sync = _NativeTitleBarThemeSync(app, dark=dark)
        app._native_titlebar_theme_sync = sync
        app.installEventFilter(sync)
    else:
        sync.dark = bool(dark)
    sync.sync_all()
    return True
