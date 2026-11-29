"""Source mask brush, overlay, and contextual controls."""

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QImage, QMouseEvent, QPainter, QPixmap, QWheelEvent
from PyQt6.QtWidgets import QApplication, QPushButton, QSpinBox

from locales import trans
from ui.fusion_mask_editor import FusionMaskEditor
from widgets.magnifier_label import MagnifierLabel


@pytest.fixture
def source(qapp):
    canvas = MagnifierLabel()
    canvas.resize(400, 300)
    pixmap = QPixmap(200, 100)
    pixmap.fill(Qt.GlobalColor.gray)
    canvas.set_display_pixmap(pixmap)
    editor = FusionMaskEditor(canvas, canvas)
    editor.set_frame("first", (100, 200), ())
    editor.set_active(True)
    changes = []
    editor.strokesChanged.connect(lambda frame, strokes: changes.append((frame, strokes)))
    canvas.show()
    qapp.processEvents()
    yield canvas, editor, changes
    canvas.close()


def _control(editor, action, widget=QPushButton):
    return next(child for child in editor.findChildren(widget)
                if child.property("controlId") == f"fusion_mask_{action}")


def _mouse(canvas, event_type, x, y, *, button=Qt.MouseButton.LeftButton):
    position = QPointF(x, y)
    move = event_type == QEvent.Type.MouseMove
    pressed = event_type != QEvent.Type.MouseButtonRelease
    event = QMouseEvent(event_type, position, canvas.mapToGlobal(position),
                        Qt.MouseButton.NoButton if move else button,
                        button if pressed else Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(canvas, event)


def _click(canvas, x, y):
    _mouse(canvas, QEvent.Type.MouseButtonPress, x, y)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, x, y)


def _wheel(canvas, delta=120, *, control=False):
    position = QPointF(200, 150)
    event = QWheelEvent(position, canvas.mapToGlobal(position), QPoint(), QPoint(0, delta),
                        Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.ControlModifier if control else Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(canvas, event)


def _overlay(canvas, editor):
    image = QImage(canvas.size(), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    editor.paint_overlay(painter)
    painter.end()
    return image


def test_navigation_and_clear_apply_to_selected_frame(source):
    canvas, editor, changes = source
    _click(canvas, 100, 100)
    first = changes[-1][1]
    assert changes[-1][0] == "first"
    erase, radius_x, radius_y, points = first[0]
    assert erase is False
    assert (radius_x, radius_y) == pytest.approx((0.05, 0.1))
    assert points == ((0.25, 0.25),)

    editor.set_frame("second", (100, 200), ())
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() == 0
    _click(canvas, 300, 200)
    second = changes[-1][1]
    assert changes[-1][0] == "second"
    assert len(second) == 1 and second[0][3] == ((0.75, 0.75),)

    editor.set_frame("first", (100, 200), first)
    overlay = _overlay(canvas, editor)
    assert overlay.pixelColor(100, 100).alpha() > 0
    assert overlay.pixelColor(300, 200).alpha() == 0
    _control(editor, "clear").click()
    assert changes[-1] == ("first", ())
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() == 0
    editor.set_frame("second", (100, 200), second)
    assert _overlay(canvas, editor).pixelColor(300, 200).alpha() > 0


def test_live_round_stroke_and_eraser_update_overlay_before_commit(source):
    canvas, editor, changes = source
    _mouse(canvas, QEvent.Type.MouseButtonPress, 100, 150)
    first = _overlay(canvas, editor)
    assert first.pixelColor(100, 150).alpha() > 0
    assert first.pixelColor(240, 150).alpha() == 0
    _mouse(canvas, QEvent.Type.MouseMove, 300, 150)
    live = _overlay(canvas, editor)
    assert changes == []
    painted = live.pixelColor(240, 150)
    assert 0 < painted.alpha() < 255 and painted.blue() > painted.red()
    assert live.pixelColor(90, 160).alpha() > 0
    assert live.pixelColor(86, 166).alpha() == 0
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 300, 150)
    assert changes[-1][1][0][3] == ((0.25, 0.5), (0.75, 0.5))

    _control(editor, "erase").click()
    _mouse(canvas, QEvent.Type.MouseButtonPress, 200, 150)
    erasing = _overlay(canvas, editor)
    assert erasing.pixelColor(200, 150).alpha() == 0
    assert erasing.pixelColor(240, 150) == painted
    assert len(changes) == 1
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 200, 150)
    assert len(changes[-1][1]) == 2
    assert changes[-1][1][1][0] is True


def test_overlay_remaps_original_points_when_view_changes(source):
    canvas, editor, changes = source
    _click(canvas, 100, 100)
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() > 0
    canvas.set_view_zoom(1.5)
    point = canvas._map_from_base(QPointF(50, 25)).toPoint()
    image = _overlay(canvas, editor)
    assert image.pixelColor(point).alpha() > 0
    assert image.pixelColor(100, 100).alpha() == 0
    assert len(changes) == 1


def test_outside_points_do_not_paint_or_link_disconnected_runs(source):
    canvas, editor, changes = source
    _click(canvas, 100, 30)
    assert changes == []
    _mouse(canvas, QEvent.Type.MouseButtonPress, 55, 65)
    _mouse(canvas, QEvent.Type.MouseMove, 55, 35)
    _mouse(canvas, QEvent.Type.MouseMove, 335, 35)
    _mouse(canvas, QEvent.Type.MouseMove, 335, 65)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 335, 65)
    assert len(changes) == 1
    assert len(changes[0][1]) == 2
    assert all(0 <= x < 1 and 0 <= y < 1 for stroke in changes[0][1] for x, y in stroke[3])
    overlay = _overlay(canvas, editor)
    assert overlay.pixelColor(55, 65).alpha() > 0
    assert overlay.pixelColor(55, 48).alpha() == 0
    assert overlay.pixelColor(200, 65).alpha() == 0
    assert overlay.pixelColor(335, 65).alpha() > 0


def test_wheel_resizes_brush_and_keeps_canvas_zoom_and_pan(source):
    canvas, editor, changes = source
    brush = _control(editor, "brush_size", QSpinBox)
    before = brush.value()
    zoom = canvas.view_zoom_state()[0]
    _wheel(canvas, 60)
    _wheel(canvas, 60)
    assert brush.value() > before
    assert canvas.view_zoom_state()[0] == zoom
    larger = brush.value()
    _wheel(canvas, control=True)
    assert brush.value() == larger
    assert canvas.view_zoom_state()[0] > zoom

    for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
        canvas.set_space_pressed(button == Qt.MouseButton.LeftButton)
        position = canvas._map_from_base(QPointF(100, 50))
        _mouse(canvas, QEvent.Type.MouseButtonPress, 200, 150, button=button)
        _mouse(canvas, QEvent.Type.MouseMove, 217, 150, button=button)
        _mouse(canvas, QEvent.Type.MouseButtonRelease, 217, 150, button=button)
        assert canvas._map_from_base(QPointF(100, 50)).x() > position.x()
    assert changes == []

    canvas.reset_view()
    _click(canvas, 200, 150)
    assert changes[-1][1][0][1] == pytest.approx(larger / 800.0)


def test_undo_redo_refresh_and_disabled_input(source):
    canvas, editor, changes = source
    undo = _control(editor, "undo")
    redo = _control(editor, "redo")
    assert not undo.isEnabled() and not redo.isEnabled()
    _click(canvas, 100, 100)
    painted = changes[-1][1]
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() > 0

    requests = []

    def apply_undo():
        requests.append("undo")
        editor.set_frame("first", (100, 200), ())
        editor.set_undo_state(False, True)

    def apply_redo():
        requests.append("redo")
        editor.set_frame("first", (100, 200), painted)
        editor.set_undo_state(True, False)

    editor.undoRequested.connect(apply_undo)
    editor.redoRequested.connect(apply_redo)
    editor.set_undo_state(True, False)
    undo.click()
    assert not undo.isEnabled() and redo.isEnabled()
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() == 0
    redo.click()
    assert undo.isEnabled() and not redo.isEnabled()
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() > 0
    assert requests == ["undo", "redo"]

    canvas.clear()
    assert not editor.isEnabled()
    _click(canvas, 100, 100)
    assert len(changes) == 1

    pixmap = QPixmap(200, 100)
    pixmap.fill(Qt.GlobalColor.gray)
    editor.set_frame(None, None, ())
    canvas.set_display_pixmap(pixmap)
    assert not editor.isEnabled()
    _click(canvas, 100, 100)
    assert len(changes) == 1


def test_control_labels_and_hints_retranslate(source):
    _, editor, _ = source
    paint = _control(editor, "paint")
    brush = _control(editor, "brush_size", QSpinBox)
    previous = trans.current_lang
    try:
        trans.set_language("en")
        editor.retranslate()
        assert paint.accessibleName() == "Paint"
        assert brush.accessibleName() == "Brush size"
        trans.set_language("zh")
        editor.retranslate()
        assert paint.text() == paint.accessibleName() == "涂绘"
        assert brush.accessibleName() == "笔刷大小"
        assert brush.toolTip() == brush.accessibleDescription()
    finally:
        trans.set_language(previous)
