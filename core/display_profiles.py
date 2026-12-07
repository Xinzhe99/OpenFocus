"""Cached ICC destinations for Qt's raster windows. An empty profile means sRGB."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys

_MAX_PROFILE_BYTES = 16 << 20
_MAX_CACHED_SCREENS = 16
_PROFILE_REFRESH_MS = 3000
_profiles = {}
_observer = None

def _bind_ctype(lib, specs):
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = argtypes, restype

def _window_handle(widget):
    if widget is None:
        return None
    return widget.window().windowHandle() if hasattr(widget, 'windowHandle') else widget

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
    if (screen := _screen_for(widget)) is None:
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
    """Call ``on_changed()`` when the window's effective monitor profile changes."""
    global _observer
    window = _window_handle(widget)
    if window is None:
        return
    from PyQt6.QtGui import QGuiApplication
    if (app := QGuiApplication.instance()) is None:
        return
    if _observer is None:
        _observer = _create_observer(app)
    _observer.watch(window, on_changed)

def _create_observer(app):
    from PyQt6.QtCore import QObject, QTimer, Qt

    class Observer(QObject):
        def __init__(self):
            super().__init__(app)
            self.windows, self.screens = {}, set()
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
                self.windows[window] = (self.windows[window][0], callback)
                self.schedule_refresh()
            if app.applicationState() == Qt.ApplicationState.ApplicationActive and not self.poll.isActive():
                self.poll.start()

        def unwatch(self, window):
            self.windows.pop(window, None)
            if not self.windows:
                self.poll.stop()

        def schedule_refresh(self, *_):
            self.refresh.start(0)

        def check_windows(self):
            for window, (previous, callback) in tuple(self.windows.items()):
                if window in self.windows and (profile := display_profile_for(window)) != previous:
                    self.windows[window] = (profile, callback)
                    callback()

        def poll_profiles(self):
            screens = {window.screen() for window in self.windows if window.isVisible()}
            for screen in screens - {None}:
                if (profile := _read_screen_profile(screen)) != _profiles.get(screen):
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

    user, gdi = ct.WinDLL('user32'), ct.WinDLL('gdi32')
    _bind_ctype(user, (
        ('MonitorFromPoint', (wt.POINT, wt.DWORD), wt.HMONITOR),
        ('GetMonitorInfoW', (wt.HMONITOR, ct.POINTER(MonitorInfo)), wt.BOOL),
    ))
    _bind_ctype(gdi, (
        ('CreateDCW', (wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ct.c_void_p), wt.HDC),
        ('GetICMProfileW', (wt.HDC, ct.POINTER(wt.DWORD), wt.LPWSTR), wt.BOOL),
        ('DeleteDC', (wt.HDC,), wt.BOOL),
    ))
    return user, gdi, MonitorInfo

def _windows_profile(screen):
    import ctypes as ct
    from ctypes import wintypes as wt
    user, gdi, monitor_info = _windows_functions()
    origin = screen.geometry().topLeft()
    monitor = user.MonitorFromPoint(wt.POINT(origin.x(), origin.y()), 0)
    info = monitor_info()
    info.size = ct.sizeof(info)
    if not monitor or not user.GetMonitorInfoW(monitor, ct.byref(info)):
        return b''
    if not (dc := gdi.CreateDCW(info.device, None, None, None)):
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
    color, integer = ct.c_void_p, ct.c_uint32
    _bind_ctype(graphics, (
        ('CGGetDisplaysWithRect', (Rect, integer, ct.POINTER(integer), ct.POINTER(integer)), ct.c_int32),
        ('CGDisplayCopyColorSpace', (integer,), color),
        ('CGColorSpaceCopyICCData', (color,), color),
    ))
    _bind_ctype(foundation, (
        ('CFDataGetLength', (color,), ct.c_long),
        ('CFDataGetBytePtr', (color,), color),
        ('CFRelease', (color,), None),
    ))
    return graphics, foundation, Rect

def _mac_profile(screen):
    import ctypes as ct
    graphics, foundation, rect_type = _mac_functions()
    point = screen.geometry().center()
    display, count = ct.c_uint32(), ct.c_uint32()
    if (graphics.CGGetDisplaysWithRect(rect_type(point.x(), point.y(), 1, 1), 1,
                                       ct.byref(display), ct.byref(count)) or count.value != 1):
        return b''
    if not (space := graphics.CGDisplayCopyColorSpace(display)):
        return b''
    try:
        if not (data := graphics.CGColorSpaceCopyICCData(space)):
            return b''
        try:
            length = foundation.CFDataGetLength(data)
            return ct.string_at(foundation.CFDataGetBytePtr(data), length) if 128 <= length <= _MAX_PROFILE_BYTES else b''
        finally:
            foundation.CFRelease(data)
    finally:
        foundation.CFRelease(space)

@lru_cache(maxsize=1)
def _x11_functions():
    import ctypes as ct

    class XineramaScreen(ct.Structure):
        _fields_ = [('number', ct.c_int), ('x', ct.c_short), ('y', ct.c_short),
                    ('width', ct.c_short), ('height', ct.c_short)]

    xlib = ct.CDLL('libX11.so.6')
    display, xid = ct.c_void_p, ct.c_ulong
    _bind_ctype(xlib, (
        ('XOpenDisplay', (ct.c_char_p,), display),
        ('XCloseDisplay', (display,), ct.c_int),
        ('XDefaultRootWindow', (display,), xid),
        ('XInternAtom', (display, ct.c_char_p, ct.c_int), xid),
        ('XGetWindowProperty', (display, xid, xid, ct.c_long, ct.c_long, ct.c_int, xid,
                                ct.POINTER(xid), ct.POINTER(ct.c_int), ct.POINTER(ct.c_ulong),
                                ct.POINTER(ct.c_ulong), ct.POINTER(ct.c_void_p)), ct.c_int),
        ('XFree', (ct.c_void_p,), ct.c_int),
    ))
    try:
        xinerama = ct.CDLL('libXinerama.so.1')
    except OSError:
        xinerama = None
    else:
        _bind_ctype(xinerama, (('XineramaQueryScreens', (display, ct.POINTER(ct.c_int)),
                                ct.POINTER(XineramaScreen)),))
    return xlib, xinerama

def _x11_profile(screen):
    import ctypes as ct
    from PyQt6.QtGui import QGuiApplication
    xlib, xinerama = _x11_functions()
    if not (display := xlib.XOpenDisplay(None)):
        return b''
    try:
        name = b'_ICC_PROFILE'
        if len(QGuiApplication.screens()) > 1:
            if xinerama is None:
                return b''
            count = ct.c_int()
            if not (monitors := xinerama.XineramaQueryScreens(display, ct.byref(count))):
                return b''
            try:
                origin = screen.geometry().topLeft()
                matching = [m.number for m in monitors[:count.value] if (m.x, m.y) == (origin.x(), origin.y())]
            finally:
                xlib.XFree(monitors)
            if len(matching) != 1:
                return b''
            if matching[0]:
                name += b'_' + str(matching[0]).encode('ascii')
        if not (atom := xlib.XInternAtom(display, name, 1)):
            return b''
        actual, fmt, count, remaining, data = (
            ct.c_ulong(), ct.c_int(), ct.c_ulong(), ct.c_ulong(), ct.c_void_p())
        try:
            status = xlib.XGetWindowProperty(
                display, xlib.XDefaultRootWindow(display), atom, 0, _MAX_PROFILE_BYTES // 4,
                0, 6, ct.byref(actual), ct.byref(fmt), ct.byref(count), ct.byref(remaining), ct.byref(data))
            if status == 0 and actual.value == 6 and fmt.value == 8 and not remaining.value and data:
                return ct.string_at(data, count.value)
            return b''
        finally:
            if data:
                xlib.XFree(data)
    finally:
        xlib.XCloseDisplay(display)
