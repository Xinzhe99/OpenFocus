"""Pointer input shared by the desktop image canvases."""
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QGuiApplication, QInputDevice, QWheelEvent

ANGLE_UNITS_PER_PIXEL = 2.0


def is_touchpad_scroll(event: QWheelEvent) -> bool:
    if event.phase() != Qt.ScrollPhase.NoScrollPhase:
        return True
    device = event.pointingDevice()
    return device is not None and device.type() == QInputDevice.DeviceType.TouchPad


def _platform_name() -> str:
    return QGuiApplication.platformName()


def touchpad_pan_delta(event: QWheelEvent) -> QPointF | None:
    if event.modifiers() & Qt.KeyboardModifier.ControlModifier or not is_touchpad_scroll(event):
        return None
    pixels = event.pixelDelta()
    if not pixels.isNull() and _platform_name() != "xcb":
        return QPointF(pixels)
    return QPointF(event.angleDelta()) / ANGLE_UNITS_PER_PIXEL


def wheel_zoom_steps(event: QWheelEvent) -> float:
    delta = event.angleDelta().y()
    if not delta and event.modifiers() & Qt.KeyboardModifier.ControlModifier and _platform_name() != "xcb":
        delta = event.pixelDelta().y() * ANGLE_UNITS_PER_PIXEL
    return max(-4.0, min(delta / 120.0, 4.0))
