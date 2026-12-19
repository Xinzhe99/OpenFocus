"""Tests for cross-platform native title-bar dark/light synchronization."""
from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QWidget

from ui import native_titlebar


def test_has_native_titlebar_filters_non_titled_widgets(qapp):
    dlg = QDialog()
    box = QMessageBox()
    frameless = QDialog()
    frameless.setWindowFlags(frameless.windowFlags() | Qt.WindowType.FramelessWindowHint)
    popup = QWidget(None, Qt.WindowType.Popup)
    child = QLabel("child", dlg)
    try:
        assert native_titlebar._has_native_titlebar(dlg) is True
        assert native_titlebar._has_native_titlebar(box) is True
        assert native_titlebar._has_native_titlebar(frameless) is False
        assert native_titlebar._has_native_titlebar(popup) is False
        assert native_titlebar._has_native_titlebar(child) is False
        assert native_titlebar._has_native_titlebar(None) is False
    finally:
        for w in (popup, frameless, box, dlg):
            w.close()
            w.deleteLater()
        QApplication.processEvents()


def test_apply_native_titlebar_theme_skips_offscreen_platform(qapp, monkeypatch):
    dlg = QDialog()
    called = []
    try:
        dlg.show()
        QApplication.processEvents()
        monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "offscreen"))
        monkeypatch.setattr(native_titlebar, "_apply_win32_titlebar_theme", lambda *a: called.append(a) or True)
        monkeypatch.setattr(native_titlebar, "_apply_macos_titlebar_theme", lambda *a: called.append(a) or True)
        assert native_titlebar.apply_native_titlebar_theme(dlg, dark=True) is False
        assert called == []
    finally:
        dlg.close()
        dlg.deleteLater()
        QApplication.processEvents()


def test_apply_native_titlebar_theme_dispatches_win32_and_macos(qapp, monkeypatch):
    dlg = QDialog()
    try:
        dlg.show()
        QApplication.processEvents()
        fake_handle = SimpleNamespace(winId=lambda: 0x12345)
        monkeypatch.setattr(dlg, "windowHandle", lambda: fake_handle)

        win_calls = []
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "windows"))
        monkeypatch.setattr(native_titlebar, "_apply_win32_titlebar_theme", lambda wid, dark: win_calls.append((wid, dark)) or True)
        assert native_titlebar.apply_native_titlebar_theme(dlg, dark=True) is True
        assert native_titlebar.apply_native_titlebar_theme(dlg, dark=False) is True
        assert win_calls == [(0x12345, True), (0x12345, False)]

        mac_calls = []
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "cocoa"))
        monkeypatch.setattr(native_titlebar, "_apply_macos_titlebar_theme", lambda wid, dark: mac_calls.append((wid, dark)) or True)
        assert native_titlebar.apply_native_titlebar_theme(dlg, dark=True) is True
        assert native_titlebar.apply_native_titlebar_theme(dlg, dark=False) is True
        assert mac_calls == [(0x12345, True), (0x12345, False)]
    finally:
        dlg.close()
        dlg.deleteLater()
        QApplication.processEvents()


def test_win32_titlebar_falls_back_from_attr_20_to_19(monkeypatch):
    seen = []

    class _FakeDwmapi:
        def DwmSetWindowAttribute(self, hwnd, attr, val_ptr, size):
            val = ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_int)).contents.value
            seen.append((hwnd, attr, val, size))
            return 0 if attr == 19 else 1

    fake_windll = SimpleNamespace(dwmapi=_FakeDwmapi())
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    assert native_titlebar._apply_win32_titlebar_theme(999, dark=True) is True
    assert seen == [(999, 20, 1, 4), (999, 19, 1, 4)]


def test_sync_app_native_titlebars_updates_open_and_new_dialogs(qapp, monkeypatch):
    recorded = []
    monkeypatch.setattr(
        native_titlebar, "apply_native_titlebar_theme",
        lambda w, dark=True: recorded.append((w, dark)) or True,
    )
    existing = QDialog()
    later = QDialog()
    try:
        existing.show()
        QApplication.processEvents()
        recorded.clear()

        assert native_titlebar.sync_app_native_titlebars(dark=True) is True
        assert (existing, True) in recorded

        # Switching theme re-syncs open dialogs immediately.
        recorded.clear()
        assert native_titlebar.sync_app_native_titlebars(dark=False) is True
        assert (existing, False) in recorded

        # Newly shown dialogs automatically inherit the active theme without per-dialog glue.
        recorded.clear()
        later.show()
        QApplication.processEvents()
        assert (later, False) in recorded
    finally:
        for w in (later, existing):
            w.close()
            w.deleteLater()
        QApplication.processEvents()
