"""Cached ICC destinations for Qt's raster windows. An empty profile means sRGB."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os
import sys

_MAX_PROFILE_BYTES = 16 << 20
_MAX_CACHED_SCREENS = 16
_PROFILE_REFRESH_MS = 3000
_profiles = {}
_observer = None


def _window_handle(widget):
    if widget is None:
        return None
    if hasattr(widget, 'windowHandle'):
        return widget.window().windowHandle()
    return widget


def _screen_for(widget):
    window = _window_handle(widget)
    if window is not None and hasattr(window, 'screen'):
        return window.screen()
    return widget.screen() if hasattr(widget, 'screen') else None


def _read_screen_profile(screen):
    from PyQt6.QtGui import QGuiApplication

    platform = QGuiApplication.platformName()
    try:
        if sys.platform == 'win32' and platform == 'windows':
            profile = _windows_profile(screen)
        elif sys.platform == 'darwin' and platform == 'cocoa':
            profile = _mac_profile(screen)
        elif platform == 'xcb' and os.environ.get('XDG_SESSION_TYPE') != 'wayland':
            profile = _x11_profile(screen)
        else:
            return b''
    except (OSError, ValueError, AttributeError):
        return b''
    if 128 <= len(profile) <= _MAX_PROFILE_BYTES and profile[16:20] == b'RGB ' and profile[36:40] == b'acsp':
        return profile
    return b''


def _cache_profile(screen, profile):
    _profiles[screen] = profile
    if len(_profiles) > _MAX_CACHED_SCREENS:
        del _profiles[next(iter(_profiles))]


def display_profile_for(widget) -> bytes:
    """Return the active QScreen's ICC bytes. Call from the Qt GUI thread."""
    screen = _screen_for(widget)
    if screen is None:
        return b''
    if screen not in _profiles:
        _cache_profile(screen, _read_screen_profile(screen))
    return _profiles[screen]


def invalidate_display_profiles(*_):
    """Recheck current monitor profiles on the next lookup or watcher update."""
    _profiles.clear()
    _read_profile_file.cache_clear()
    if _observer is not None:
        _observer.schedule_refresh()


def watch_display_profile(widget, on_changed):
    """Call ``on_changed()`` when the window's effective monitor profile changes.

    Register after the top-level QWindow exists. Re-registering replaces the
    callback for that window. Callbacks run on the GUI thread.
    """
    global _observer
    window = _window_handle(widget)
    if window is None:
        return
    from PyQt6.QtGui import QGuiApplication

    app = QGuiApplication.instance()
    if app is None:
        return
    if _observer is None:
        _observer = _create_observer(app)
    _observer.watch(window, on_changed)


def _create_observer(app):
    from PyQt6.QtCore import QObject, QTimer, Qt

    class Observer(QObject):
        def __init__(self):
            super().__init__(app)
            self.windows = {}
            self.screens = set()
            self.refresh = QTimer(self, singleShot=True)
            self.refresh.timeout.connect(self.check_windows)
            self.poll = QTimer(self, interval=_PROFILE_REFRESH_MS)
            self.poll.timeout.connect(self.poll_profiles)
            app.screenAdded.connect(self.screen_added)
            app.screenRemoved.connect(self.screen_removed)
            app.primaryScreenChanged.connect(invalidate_display_profiles)
            app.applicationStateChanged.connect(self.app_state_changed)
            for screen in app.screens():
                self.screen_added(screen)

        def screen_added(self, screen):
            if screen in self.screens:
                return
            self.screens.add(screen)
            screen.geometryChanged.connect(invalidate_display_profiles)
            screen.logicalDotsPerInchChanged.connect(invalidate_display_profiles)
            invalidate_display_profiles()

        def screen_removed(self, screen):
            self.screens.discard(screen)
            invalidate_display_profiles()

        def app_state_changed(self, state):
            if state == Qt.ApplicationState.ApplicationActive:
                self.poll_profiles()
                if self.windows and not self.poll.isActive():
                    self.poll.start()
            else:
                self.poll.stop()

        def watch(self, window, callback):
            if window not in self.windows:
                window.screenChanged.connect(self.schedule_refresh)
                window.destroyed.connect(lambda: self.unwatch(window))
                self.windows[window] = (display_profile_for(window), callback)
            else:
                previous, _ = self.windows[window]
                self.windows[window] = (previous, callback)
                self.schedule_refresh()
            if (app.applicationState() == Qt.ApplicationState.ApplicationActive
                    and not self.poll.isActive()):
                self.poll.start()

        def unwatch(self, window):
            self.windows.pop(window, None)
            if not self.windows:
                self.poll.stop()

        def schedule_refresh(self, *_):
            self.refresh.start(0)

        def check_windows(self):
            for window, (previous, callback) in tuple(self.windows.items()):
                if window not in self.windows:
                    continue
                profile = display_profile_for(window)
                if profile != previous:
                    self.windows[window] = (profile, callback)
                    callback()

        def poll_profiles(self):
            # Profile assignment can change without any public QScreen signal.
            # Check each displayed screen once here, outside the paint path.
            screens = {window.screen() for window in self.windows if window.isVisible()}
            for screen in screens - {None}:
                profile = _read_screen_profile(screen)
                if profile != _profiles.get(screen):
                    _cache_profile(screen, profile)
            self.check_windows()

    return Observer()


@lru_cache(maxsize=16)
def _read_profile_file(path, size, modified_ns, changed_ns):
    if not 128 <= size <= _MAX_PROFILE_BYTES:
        return b''
    with path.open('rb') as stream:
        return stream.read(_MAX_PROFILE_BYTES + 1)


@lru_cache(maxsize=1)
def _windows_functions():
    import ctypes as ct
    from ctypes import wintypes as wt

    class MonitorInfo(ct.Structure):
        _fields_ = [('size', wt.DWORD), ('monitor', wt.RECT), ('work', wt.RECT),
                    ('flags', wt.DWORD), ('device', wt.WCHAR * 32)]

    user = ct.WinDLL('user32')
    gdi = ct.WinDLL('gdi32')
    user.MonitorFromPoint.argtypes = (wt.POINT, wt.DWORD)
    user.MonitorFromPoint.restype = wt.HMONITOR
    user.GetMonitorInfoW.argtypes = (wt.HMONITOR, ct.POINTER(MonitorInfo))
    user.GetMonitorInfoW.restype = wt.BOOL
    gdi.CreateDCW.argtypes = (wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ct.c_void_p)
    gdi.CreateDCW.restype = wt.HDC
    gdi.GetICMProfileW.argtypes = (wt.HDC, ct.POINTER(wt.DWORD), wt.LPWSTR)
    gdi.GetICMProfileW.restype = wt.BOOL
    gdi.DeleteDC.argtypes = (wt.HDC,)
    gdi.DeleteDC.restype = wt.BOOL
    return user, gdi, MonitorInfo


def _windows_profile(screen):
    import ctypes as ct
    from ctypes import wintypes as wt

    user, gdi, monitor_info = _windows_functions()
    # QScreen names can be friendly model names. Qt preserves native screen
    # origins across mixed DPI, so use the origin instead of the scaled center.
    origin = screen.geometry().topLeft()
    monitor = user.MonitorFromPoint(wt.POINT(origin.x(), origin.y()), 0)
    info = monitor_info()
    info.size = ct.sizeof(info)
    if not monitor or not user.GetMonitorInfoW(monitor, ct.byref(info)):
        return b''
    dc = gdi.CreateDCW(info.device, None, None, None)
    if not dc:
        return b''
    try:
        length = wt.DWORD(260)
        buf = ct.create_unicode_buffer(length.value)
        if not gdi.GetICMProfileW(dc, ct.byref(length), buf):
            if not 260 < length.value <= 32768:
                return b''
            buf = ct.create_unicode_buffer(length.value)
            if not gdi.GetICMProfileW(dc, ct.byref(length), buf):
                return b''
    finally:
        gdi.DeleteDC(dc)
    path = Path(buf.value)
    st = path.stat()
    return _read_profile_file(path, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@lru_cache(maxsize=1)
def _mac_functions():
    import ctypes as ct

    class Rect(ct.Structure):
        _fields_ = [(field, ct.c_double) for field in ('x', 'y', 'width', 'height')]

    graphics = ct.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
    foundation = ct.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
    color = ct.c_void_p
    integer = ct.c_uint32
    graphics.CGGetDisplaysWithRect.argtypes = (Rect, integer, ct.POINTER(integer), ct.POINTER(integer))
    graphics.CGGetDisplaysWithRect.restype = ct.c_int32
    graphics.CGDisplayCopyColorSpace.argtypes = (integer,)
    graphics.CGDisplayCopyColorSpace.restype = color
    graphics.CGColorSpaceCopyICCData.argtypes = (color,)
    graphics.CGColorSpaceCopyICCData.restype = color
    foundation.CFDataGetLength.argtypes = (color,)
    foundation.CFDataGetLength.restype = ct.c_long
    foundation.CFDataGetBytePtr.argtypes = (color,)
    foundation.CFDataGetBytePtr.restype = color
    foundation.CFRelease.argtypes = (color,)
    foundation.CFRelease.restype = None
    return graphics, foundation, Rect


def _mac_profile(screen):
    import ctypes as ct

    graphics, foundation, rect_type = _mac_functions()
    point = screen.geometry().center()
    rect = rect_type(point.x(), point.y(), 1, 1)
    display = ct.c_uint32()
    count = ct.c_uint32()
    if graphics.CGGetDisplaysWithRect(rect, 1, ct.byref(display), ct.byref(count)) or count.value != 1:
        return b''
    space = graphics.CGDisplayCopyColorSpace(display)
    if not space:
        return b''
    try:
        data = graphics.CGColorSpaceCopyICCData(space)
        if not data:
            return b''
        try:
            length = foundation.CFDataGetLength(data)
            if not 128 <= length <= _MAX_PROFILE_BYTES:
                return b''
            return ct.string_at(foundation.CFDataGetBytePtr(data), length)
        finally:
            foundation.CFRelease(data)
    finally:
        foundation.CFRelease(space)


@lru_cache(maxsize=1)
def _x11_functions():
    import ctypes as ct

    xlib = ct.CDLL('libX11.so.6')
    display = ct.c_void_p
    xid = ct.c_ulong
    xlib.XOpenDisplay.argtypes = (ct.c_char_p,)
    xlib.XOpenDisplay.restype = display
    xlib.XCloseDisplay.argtypes = (display,)
    xlib.XCloseDisplay.restype = ct.c_int
    xlib.XDefaultRootWindow.argtypes = (display,)
    xlib.XDefaultRootWindow.restype = xid
    xlib.XInternAtom.argtypes = (display, ct.c_char_p, ct.c_int)
    xlib.XInternAtom.restype = xid
    xlib.XGetWindowProperty.argtypes = (
        display, xid, xid, ct.c_long, ct.c_long, ct.c_int, xid,
        ct.POINTER(xid), ct.POINTER(ct.c_int), ct.POINTER(ct.c_ulong),
        ct.POINTER(ct.c_ulong), ct.POINTER(ct.c_void_p),
    )
    xlib.XGetWindowProperty.restype = ct.c_int
    xlib.XFree.argtypes = (ct.c_void_p,)
    xlib.XFree.restype = ct.c_int

    class XineramaScreen(ct.Structure):
        _fields_ = [('number', ct.c_int), ('x', ct.c_short), ('y', ct.c_short),
                    ('width', ct.c_short), ('height', ct.c_short)]

    try:
        xinerama = ct.CDLL('libXinerama.so.1')
    except OSError:
        xinerama = None
    else:
        xinerama.XineramaQueryScreens.argtypes = (display, ct.POINTER(ct.c_int))
        xinerama.XineramaQueryScreens.restype = ct.POINTER(XineramaScreen)
    return xlib, xinerama


def _x11_profile(screen):
    import ctypes as ct
    from PyQt6.QtGui import QGuiApplication

    xlib, xinerama = _x11_functions()
    display = xlib.XOpenDisplay(None)
    if not display:
        return b''
    try:
        name = b'_ICC_PROFILE'
        if len(QGuiApplication.screens()) > 1:
            if xinerama is None:
                return b''
            count = ct.c_int()
            monitors = xinerama.XineramaQueryScreens(display, ct.byref(count))
            if not monitors:
                return b''
            try:
                origin = screen.geometry().topLeft()
                matching = [monitor.number for monitor in monitors[:count.value]
                            if (monitor.x, monitor.y) == (origin.x(), origin.y())]
            finally:
                xlib.XFree(monitors)
            if len(matching) != 1:
                return b''
            if matching[0]:
                name += b'_' + str(matching[0]).encode('ascii')
        atom = xlib.XInternAtom(display, name, 1)
        if not atom:
            return b''
        actual = ct.c_ulong()
        fmt = ct.c_int()
        count = ct.c_ulong()
        remaining = ct.c_ulong()
        data = ct.c_void_p()
        try:
            status = xlib.XGetWindowProperty(
                display, xlib.XDefaultRootWindow(display), atom, 0, _MAX_PROFILE_BYTES // 4,
                0, 6, ct.byref(actual), ct.byref(fmt), ct.byref(count), ct.byref(remaining), ct.byref(data),
            )
            if status == 0 and actual.value == 6 and fmt.value == 8 and not remaining.value and data:
                return ct.string_at(data, count.value)
            return b''
        finally:
            if data:
                xlib.XFree(data)
    finally:
        xlib.XCloseDisplay(display)
