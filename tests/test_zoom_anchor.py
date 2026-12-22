"""Zoom must keep the image point under the cursor fixed.

Regression: after a right-drag pan the wheel zoom anchored somewhere else.
Scaling the pan offset alone is not enough — the drawn image is also centred
by (widget - scaled)/2, which changes with the zoom, and the pan clamp could
silently move the anchor. Measured drift before the fix: 378 px on a
4000x3000 image in a 400x300 view.
"""
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QPixmap, QWheelEvent


def _send_mouse(widget, kind, pos, button, buttons):
    from PyQt6.QtWidgets import QApplication
    event = QMouseEvent(kind, QPointF(pos), QPointF(pos), button, buttons,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)
    QApplication.processEvents()


def _touchpad():
    from PyQt6.QtGui import QInputDevice, QPointingDevice
    return QPointingDevice("test touchpad", 4242, QInputDevice.DeviceType.TouchPad,
                           QPointingDevice.PointerType.Finger,
                           QInputDevice.Capability.Position | QInputDevice.Capability.Scroll,
                           2, 0)


def _send_wheel(widget, pos, delta, *, pixels=QPoint(0, 0), control=False,
                phase=Qt.ScrollPhase.NoScrollPhase, device=None, angle_x=0):
    from PyQt6.QtWidgets import QApplication
    args = (QPointF(pos), QPointF(pos), pixels,
            QPoint(angle_x, delta), Qt.MouseButton.NoButton,
            (Qt.KeyboardModifier.ControlModifier if control
             else Qt.KeyboardModifier.NoModifier),
            phase, False)
    if device is not None:
        args += (Qt.MouseEventSource.MouseEventNotSynthesized, device)
    event = QWheelEvent(*args)
    QApplication.sendEvent(widget, event)
    QApplication.processEvents()


def _pan(widget, dx, dy, view=(400, 300)):
    _send_mouse(widget, QEvent.Type.MouseButtonPress,
                QPointF(view[0] / 2, view[1] / 2),
                Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
    for i in range(1, 13):
        _send_mouse(widget, QEvent.Type.MouseMove,
                    QPointF(view[0] / 2 + dx * i / 12,
                            view[1] / 2 + dy * i / 12),
                    Qt.MouseButton.NoButton, Qt.MouseButton.RightButton)
    _send_mouse(widget, QEvent.Type.MouseButtonRelease,
                QPointF(view[0] / 2 + dx, view[1] / 2 + dy),
                Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)


class TestMagnifierZoomAnchor:
    def _label(self, qapp, image=(4000, 3000), view=(400, 300)):
        from widgets.magnifier_label import MagnifierLabel
        label = MagnifierLabel()
        label.resize(*view)
        pixmap = QPixmap(*image)
        pixmap.fill(0)
        label.set_display_pixmap(pixmap)
        label.show()
        qapp.processEvents()
        return label


    def test_button_zoom_centres_and_respects_limits(self, qapp):
        label = self._label(qapp)
        try:
            label.zoom_view(True)
            _pan(label, 30, 20)
            centre = QPointF(label.width() / 2, label.height() / 2)
            before = label._map_to_base(centre)
            label.zoom_view(True)
            after = label._map_to_base(centre)
            assert after.x() == pytest.approx(before.x())
            assert after.y() == pytest.approx(before.y())

            label._zoom_factor = label._view_max_zoom()
            label.zoom_view(True)
            assert label._zoom_factor == label._view_max_zoom()
            label._zoom_factor = label._min_zoom
            label.zoom_view(False)
            assert label._zoom_factor == label._min_zoom
            label.reset_view()
            assert label.view_zoom_state()[0] == 1.0
            label.clear()
            assert not label.view_zoom_state()[3]
            label.zoom_view(True)
            assert label.view_zoom_state()[0] == 1.0
        finally:
            label.close()

    def test_repeated_zoom_steps_stay_anchored(self, qapp):
        label = self._label(qapp)
        try:
            _pan(label, 200, 150)
            point = QPointF(300, 220)
            before = label._map_to_base(point)
            for _ in range(5):
                _send_wheel(label, point, 120)
            after = label._map_to_base(point)
            drift = ((after.x() - before.x()) ** 2
                     + (after.y() - before.y()) ** 2) ** 0.5
            assert drift < 2.0, drift
        finally:
            label.close()

    def test_cursor_over_canvas_anchors_on_the_image(self, qapp):
        """With the cursor over empty canvas there is no image point to keep
        fixed; the image centre must keep its current display position
        instead of being dragged to the pointer or window centre."""
        label = self._label(qapp)
        try:
            _pan(label, 360, 260)
            point = QPointF(20, 20)
            before = label._map_to_base(point)
            pix = label._base_pixmap
            assert not (0 <= before.x() <= pix.width()), (
                "test setup: cursor should be outside the image")
            centre = QPointF(pix.width() / 2, pix.height() / 2)
            before_centre = label._map_from_base(centre)
            window_centre = QPointF(label.width() / 2, label.height() / 2)
            assert before_centre != point
            assert before_centre != window_centre
            _send_wheel(label, point, 120)
            after_centre = label._map_from_base(centre)
            drift = ((after_centre.x() - before_centre.x()) ** 2
                     + (after_centre.y() - before_centre.y()) ** 2) ** 0.5
            assert drift < 2.0, drift
            assert label._pan_offset != QPointF(0, 0)
        finally:
            label.close()

    @pytest.mark.parametrize("kind", ["mouse", "ctrl_touchpad"])
    def test_zoom_out_past_fit_keeps_cursor_anchor(self, qapp, kind):
        label = self._label(qapp)
        try:
            label.set_view_zoom(2.0)
            _pan(label, 175, 110)
            point = QPointF(200, 150)
            before = label._map_to_base(point)

            def zoom_out():
                if kind == "mouse":
                    _send_wheel(label, point, -120)
                else:
                    _send_wheel(label, point, -18, pixels=QPoint(0, -12), control=True,
                                phase=Qt.ScrollPhase.ScrollUpdate)

            for _ in range(80):
                zoom_out()
                scaled_w, scaled_h = label._display_size()
                if scaled_w <= label.width() and scaled_h <= label.height():
                    break
            scaled_w, scaled_h = label._display_size()
            assert scaled_w <= label.width() and scaled_h <= label.height()
            after = label._map_to_base(point)
            drift = ((after.x() - before.x()) ** 2
                     + (after.y() - before.y()) ** 2) ** 0.5
            assert drift < 2.0, drift
            assert label._pan_offset != QPointF(0, 0)
            # Already smaller than the viewport: further zoom-out stays anchored.
            zoom_out()
            zoom_out()
            after = label._map_to_base(point)
            drift = ((after.x() - before.x()) ** 2
                     + (after.y() - before.y()) ** 2) ** 0.5
            assert drift < 2.0, drift
            assert label._pan_offset != QPointF(0, 0)
        finally:
            label.close()

    def test_view_zoom_out_past_fit_keeps_centre_anchor(self, qapp):
        label = self._label(qapp)
        try:
            label.set_view_zoom(2.0)
            _pan(label, 175, 110)
            centre = QPointF(label.width() / 2, label.height() / 2)
            before = label._map_to_base(centre)
            for _ in range(12):
                label.zoom_view(False)
                scaled_w, scaled_h = label._display_size()
                if scaled_w <= label.width() and scaled_h <= label.height():
                    break
            after = label._map_to_base(centre)
            drift = ((after.x() - before.x()) ** 2
                     + (after.y() - before.y()) ** 2) ** 0.5
            assert drift < 2.0, drift
            assert label._pan_offset != QPointF(0, 0)
        finally:
            label.close()

    def test_zoom_out_when_one_dimension_fits_first_keeps_anchor(self, qapp):
        label = self._label(qapp, image=(4000, 1000))
        try:
            label.set_view_zoom(2.0)
            _pan(label, 175, 40)
            point = QPointF(200, 150)
            before = label._map_to_base(point)
            for _ in range(4):
                _send_wheel(label, point, -120)
            scaled_w, scaled_h = label._display_size()
            assert scaled_h <= label.height() and label.width() < scaled_w
            after = label._map_to_base(point)
            drift = ((after.x() - before.x()) ** 2
                     + (after.y() - before.y()) ** 2) ** 0.5
            assert drift < 2.0, drift
            assert label._pan_offset != QPointF(0, 0)
        finally:
            label.close()

    def test_touchpad_two_finger_scroll_pans_without_zooming(self, qapp, monkeypatch):
        import widgets.canvas_input as canvas_input
        monkeypatch.setattr(canvas_input, "_platform_name", lambda: "windows")
        label = self._label(qapp)
        try:
            label._zoom_factor = 2.0
            label.refresh_display()
            before_zoom = label._zoom_factor
            before_pan = QPointF(label._pan_offset)
            _send_wheel(label, QPointF(200, 150), 18, pixels=QPoint(34, -27),
                        phase=Qt.ScrollPhase.ScrollUpdate)
            assert label._zoom_factor == before_zoom
            assert label._pan_offset == before_pan + QPointF(34, -27)
        finally:
            label.close()

    def test_x11_touchpad_scroll_without_pixel_deltas_pans(self, qapp):
        # X11 reports touchpad scrolling as angle deltas from a TouchPad
        # device, with no pixel deltas and no scroll phase.
        label = self._label(qapp)
        device = _touchpad()
        try:
            label._zoom_factor = 2.0
            label.refresh_display()
            before_zoom = label._zoom_factor
            before_pan = QPointF(label._pan_offset)
            _send_wheel(label, QPointF(200, 150), -48, angle_x=36, device=device)
            assert label._zoom_factor == before_zoom
            assert label._pan_offset == before_pan + QPointF(18, -24)
            # Ctrl still zooms from the same device.
            _send_wheel(label, QPointF(200, 150), 24, control=True, device=device)
            assert label._zoom_factor > before_zoom
        finally:
            label.close()

    def test_x11_touchpad_pan_ignores_unreliable_pixel_deltas(self, qapp, monkeypatch):
        # On xcb Qt's pixel deltas are driver-specific; angle deltas are used.
        import widgets.canvas_input as canvas_input
        monkeypatch.setattr(canvas_input, "_platform_name", lambda: "xcb")
        label = self._label(qapp)
        try:
            label._zoom_factor = 2.0
            label.refresh_display()
            before_pan = QPointF(label._pan_offset)
            _send_wheel(label, QPointF(200, 150), -48, pixels=QPoint(300, -200), angle_x=36,
                        phase=Qt.ScrollPhase.ScrollUpdate)
            assert label._pan_offset == before_pan + QPointF(18, -24)
        finally:
            label.close()

    def test_control_touchpad_scroll_still_zooms(self, qapp):
        label = self._label(qapp)
        try:
            before = label._zoom_factor
            _send_wheel(label, QPointF(200, 150), 18, pixels=QPoint(0, 12),
                        control=True, phase=Qt.ScrollPhase.ScrollUpdate)
            assert label._zoom_factor > before
        finally:
            label.close()

    def test_high_resolution_mouse_wheel_still_zooms(self, qapp):
        # macOS and some Wayland wheels report pixel deltas without a phase.
        label = self._label(qapp)
        try:
            before = label._zoom_factor
            _send_wheel(label, QPointF(200, 150), 120, pixels=QPoint(0, 40))
            assert label._zoom_factor > before
        finally:
            label.close()


@pytest.mark.parametrize("canvas", ["source", "wipe", "method-reference", "method-result"])
def test_pixel_only_touchpad_pan_and_ctrl_zoom(qapp, monkeypatch, canvas):
    from widgets import canvas_input
    from widgets.compare_canvas import SourceCanvas
    from widgets.magnifier_label import MagnifierLabel
    from widgets.wipe_compare import WipeCompareWidget

    monkeypatch.setattr(canvas_input, "_platform_name", lambda: "windows")
    pixmap = QPixmap(800, 600)
    pixmap.fill()
    if canvas == "source":
        widget = MagnifierLabel()
        widget.set_display_pixmap(pixmap)
        map_point = widget._map_from_base
        selection = widget.get_roi_rect
    elif canvas == "wipe":
        widget = WipeCompareWidget()
        widget.set_images(pixmap, pixmap)

        def map_point(pt):
            target = widget._target_rect()
            return target.topLeft() + pt * (target.width() / 800)

        def selection():
            return widget._divider_ratio
    else:
        widget = SourceCanvas("Comparison")
        widget.set_region_enabled(canvas == "method-reference")
        widget.set_pixmap(pixmap)
        map_point = widget.image_to_widget
        selection = widget.region
    widget.resize(400, 300)
    widget.show()
    qapp.processEvents()
    try:
        origin = QPointF(0, 0)
        x_edge = QPointF(800, 0)
        before = map_point(origin)
        original_width = map_point(x_edge).x() - before.x()
        original_selection = selection()
        pos = QPointF(200, 150)
        _send_wheel(widget, pos, 0, pixels=QPoint(24, -18), phase=Qt.ScrollPhase.ScrollUpdate)
        after_pan = map_point(origin)
        assert after_pan == before + QPointF(24, -18)
        assert map_point(x_edge).x() - after_pan.x() == pytest.approx(original_width)
        assert selection() == original_selection

        _send_wheel(widget, pos, 0, pixels=QPoint(0, 18), control=True, phase=Qt.ScrollPhase.ScrollUpdate)
        assert map_point(x_edge).x() - map_point(origin).x() > original_width
        assert selection() == original_selection
    finally:
        widget.close()


class TestWipeZoomAnchor:
    def test_cursor_point_stays_fixed(self, qapp):
        from widgets.wipe_compare import WipeCompareWidget
        widget = WipeCompareWidget()
        widget.resize(900, 600)
        pixmap = QPixmap(1600, 1200)
        pixmap.fill(0)
        widget.set_images(pixmap, pixmap)
        widget.show()
        qapp.processEvents()

        def fraction(point):
            rect = widget._target_rect()
            return QPointF((point.x() - rect.x()) / rect.width(),
                           (point.y() - rect.y()) / rect.height())

        try:
            for pan in ((0, 0), (100, 70), (-150, -120)):
                for cursor in ((30, 30), (450, 300), (870, 570)):
                    widget.reset_view()
                    widget._pan = QPointF(*pan)
                    widget._zoom = 1.0
                    widget.update()
                    qapp.processEvents()
                    point = QPointF(*cursor)
                    start = fraction(point)
                    if not (0 <= start.x() <= 1 and 0 <= start.y() <= 1):
                        continue
                    for delta in (120, -120):
                        before = fraction(point)
                        _send_wheel(widget, point, delta)
                        after = fraction(point)
                        drift = ((after.x() - before.x()) ** 2
                                 + (after.y() - before.y()) ** 2) ** 0.5
                        assert drift < 0.005, (
                            f"wipe anchor drifted {drift:.3%} of the image")
        finally:
            widget.close()


def test_result_controls_survive_shutdown_in_either_qobject_order():
    """Deleting result panels or clearing translator signals must never crash during shutdown."""
    import os
    import subprocess
    import sys

    script = '''
from PyQt6 import sip
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QApplication
from locales import trans
from ui.image_panels import create_result_panel
from ui.qt_runtime import install_qt_bridges
app = QApplication([])
install_qt_bridges()
assert not isinstance(trans, QObject)
first = create_result_panel()
sip.delete(first.widget)
trans.set_language("zh")
assert all(not (isinstance(getattr(s, "__self__", None), QObject) and sip.isdeleted(s.__self__))
           for s in trans.languageChanged._slots)
second = create_result_panel()
trans.languageChanged.disconnect()
sip.delete(second.widget)
trans.set_language("en")
'''
    environment = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    result = subprocess.run([sys.executable, '-c', script], env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


class TestCanvasZoomBar:
    @pytest.mark.parametrize("panel_name", ["source", "result"])
    @pytest.mark.parametrize("dpr", [1.0, 2.0])
    def test_readout_uses_actual_source_pixels(self, qapp, monkeypatch, dpr, panel_name):
        from locales import trans
        from ui.image_panels import _ResultZoomBar, create_result_panel, create_source_panel

        panel = (create_source_panel if panel_name == "source" else create_result_panel)()
        label = panel.image_label
        bar = panel.widget.findChild(_ResultZoomBar)
        readout = bar._zoom_level
        for direction, button in (("in", bar._zoom_in), ("out", bar._zoom_out)):
            key = f"{panel_name}_zoom_{direction}"
            expected = trans.t(key)
            assert expected != key
            assert button.toolTip() == button.accessibleName() == expected
        monkeypatch.setattr(label, "devicePixelRatioF", lambda: dpr)

        def assert_readout(expected):
            assert readout.text() == expected
            assert readout.toolTip() == trans.t(f"{panel_name}_zoom_level").format(zoom=expected)
            assert readout.accessibleName() == readout.toolTip()

        try:
            panel.widget.resize(640, 480)
            panel.widget.show()
            qapp.processEvents()

            preview = QPixmap(800, 600)
            preview.fill(Qt.GlobalColor.black)
            label.set_display_pixmap(preview, source_size=(3200, 2400))
            qapp.processEvents()
            fit_scale = min(label.width() / 3200, label.height() / 2400)
            fit_percent = f"{fit_scale * dpr * 100:.0f}%"
            assert bar._zoom_fit.isChecked()
            assert_readout(fit_percent)

            readout.click()
            assert bar._zoom_100.isChecked()
            assert_readout("100%")

            readout.click()
            assert bar._zoom_fit.isChecked()
            assert_readout(fit_percent)

            label.clear()
            assert not readout.isEnabled()
            assert readout.text() == "—"
            assert readout.toolTip() == trans.t(f"{panel_name}_zoom_empty")
            assert readout.accessibleName() == readout.toolTip()
        finally:
            panel.widget.close()

    def test_100_percent_fit_slider_and_theme(self, qapp):
        from ui.image_panels import _ResultZoomBar, apply_panel_theme, create_result_panel

        panel = create_result_panel()
        label = panel.image_label
        bar = panel.widget.findChild(_ResultZoomBar)
        assert bar is not None
        try:
            # Empty state disables all controls cleanly
            assert not bar._zoom_100.isEnabled()
            assert not bar._zoom_fit.isEnabled()
            assert not bar._zoom_slider.isEnabled()
            assert bar._zoom_level.text() == "—"

            panel.widget.resize(800, 600)
            label.resize(780, 500)
            pixmap = QPixmap(1600, 1200)
            pixmap.fill(0)
            label.set_display_pixmap(pixmap)
            panel.widget.show()
            qapp.processEvents()

            # Loaded initially at Fit
            assert bar._zoom_100.isEnabled()
            assert bar._zoom_fit.isEnabled()
            assert bar._zoom_slider.isEnabled()
            assert bar._zoom_fit.isChecked()
            assert not bar._zoom_100.isChecked()

            # Click 1:1 -> jumps to 100% actual pixels
            bar._zoom_100.click()
            qapp.processEvents()
            assert label.actual_zoom_percent() == pytest.approx(100.0, abs=1.5)
            assert bar._zoom_100.isChecked()
            assert not bar._zoom_fit.isChecked()
            assert bar._zoom_level.text().endswith("%")

            # Drag slider interactively -> updates zoom + _interactive_transform, release refines
            bar._apply_slider_value(850, interactive=True)
            assert label._interactive_transform is True
            zoom_dragged = label.view_zoom_state()[0]
            assert zoom_dragged > 1.0
            bar._apply_slider_value(850, interactive=False)
            assert label._interactive_transform is False
            assert abs(bar._zoom_slider.value() - 850) <= 2

            # Click percentage readout -> jumps to 1:1 when away from 100%, then toggles back to Fit
            bar._zoom_level.click()  # jumps to 1:1 first (since at slider=850)
            qapp.processEvents()
            assert bar._zoom_100.isChecked()
            bar._zoom_level.click()  # now at 1:1 -> toggles to Fit
            qapp.processEvents()
            assert label.view_zoom_state()[0] == pytest.approx(1.0)
            assert bar._zoom_fit.isChecked()

            # Theme switches keep monochrome Fit icon populated and valid across themes
            for theme in ("light", "dark", "gray"):
                apply_panel_theme(panel.widget, theme)
                assert not bar._zoom_fit.icon().isNull()
        finally:
            panel.widget.close()


def test_actual_pixels_shortcut_follows_workspace_focus(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QRectF
    from PyQt6.QtGui import QAction, QKeySequence, QShortcut
    from PyQt6.QtTest import QSignalSpy, QTest
    from PyQt6.QtWidgets import QLineEdit
    from main import OpenFocus
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    monkeypatch.setattr(OpenFocus, "_probe_stackmff_availability_async", lambda self: None)
    monkeypatch.setattr(OpenFocus, "_probe_device_kind_async", lambda self: None)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    source, result = window.lbl_source_img, window.lbl_result_img
    key = Qt.Key.Key_1
    ctrl = Qt.KeyboardModifier.ControlModifier
    sequence = QKeySequence("Ctrl+1")
    try:
        assert all(sequence not in action.shortcuts()
                   for action in window.findChildren(QAction)
                   if action.shortcutContext() != Qt.ShortcutContext.WidgetShortcut)
        assert all(sequence not in shortcut.keys()
                   for shortcut in window.findChildren(QShortcut)
                   if shortcut.context() != Qt.ShortcutContext.WidgetShortcut)

        def press_key(target, pressed_key=key, modifiers=ctrl):
            target.setFocus()
            assert qapp.focusWidget() is target
            QTest.keyClick(window.windowHandle(), pressed_key, modifiers)
            qapp.processEvents()

        window.activateWindow()
        qapp.processEvents()
        preview = QPixmap(800, 600)
        preview.fill(Qt.GlobalColor.darkGray)
        for canvas in (source, result):
            canvas.set_display_pixmap(preview, source_size=(3200, 2400))
        qapp.processEvents()

        QTest.mouseClick(source, Qt.MouseButton.LeftButton, pos=source.rect().center())
        assert qapp.focusWidget() is source
        QTest.keyClick(window.windowHandle(), key, ctrl)
        assert source.actual_zoom_percent() == pytest.approx(100.0)
        assert result.view_zoom_state()[0] == pytest.approx(1.0)

        source.zoom_to_fit()
        press_key(result)
        assert result.actual_zoom_percent() == pytest.approx(100.0)
        assert source.view_zoom_state()[0] == pytest.approx(1.0)
        result.zoom_to_fit()

        editor = QLineEdit(window)
        window.statusBar().addPermanentWidget(editor)
        press_key(editor, modifiers=Qt.KeyboardModifier.NoModifier)
        press_key(editor)
        assert editor.text() == "1"
        assert source.view_zoom_state()[0] == result.view_zoom_state()[0] == 1.0

        source.roi_mode = True
        roi = QRectF(1400, 1000, 400, 400)
        source.set_roi_rect(roi)
        press_key(source)
        assert source.actual_zoom_percent() == pytest.approx(100.0)
        assert source.get_roi_rect() == roi
        press_key(source, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        assert source.get_roi_rect() is None
        source.roi_mode = False
        source.zoom_to_fit()

        window.view_stack.setCurrentIndex(1)
        wipe = window.wipe_widget
        wipe.set_images(preview, preview)
        divider_moved = QSignalSpy(wipe.dividerRatioChanged)
        press_key(wipe)
        assert not divider_moved
        assert source.view_zoom_state()[0] == result.view_zoom_state()[0] == 1.0
        press_key(source)
        assert source.actual_zoom_percent() == pytest.approx(100.0)
        assert result.view_zoom_state()[0] == 1.0
        assert not divider_moved
        press_key(wipe, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
        assert len(divider_moved) == 1
    finally:
        _destroy_main_window(qapp, window)
