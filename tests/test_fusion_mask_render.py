"""Verify source mask editor interactions, exclusions in real renders, and reopened desktop projects."""
import cv2
import numpy as np
import pytest

pytest.importorskip('PyQt6')
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QImage, QMouseEvent, QPainter, QPixmap, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QSpinBox

from core.compare_worker import PreviewWorker
from core.fusion_masks import mask_regions
from core.source_frames import resolve_frame
from core.workers import RenderWorker
from locales import trans
from tests._support import wait_until
from tests.test_control_channel import _destroy_main_window, _new_main_window
from tests.test_render_alignment_timing import _textured_stack
from ui.fusion_mask_editor import FusionMaskEditor
from utils.project_file import save_project
from widgets.magnifier_label import MagnifierLabel


def _render(sources, method, **options):
    worker = RenderWorker(sources, algorithm=method, thread_count=1, use_gpu=False,
                          exposure_match=False, **options)
    results, errors = [], []
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.error_signal.connect(errors.append)
    worker.run()
    assert not errors, errors
    assert len(results) == 1
    return worker, results[0]


def _paint(x, y, radius=.11):
    return ((False, radius, radius, ((x, y),)),)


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


# ---------------------------------------------------------------------------
# Render / Compare / Desktop project mask tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('method,dtype', [('openfocus_a', np.uint8), ('openfocus_b', np.uint16)])
def test_fusion_mask_composes_only_eligible_source_pixels(method, dtype):
    rng = np.random.default_rng(412)
    high = np.iinfo(dtype).max
    a = rng.integers(0, high, (96, 128, 3), dtype=dtype)
    b = np.full_like(a, high // 3 + 11)
    sources = [a, b]
    _, (_, baseline, *_) = _render(sources, method, sort_mode='desc')
    masks = {0: _paint(.30, .30), 1: _paint(.70, .65)}
    worker, (_, output, *_) = _render(sources, method, sort_mode='desc', fusion_masks=masks)
    untouched = np.ones(a.shape[:2], dtype=bool)
    for region in mask_regions(sources, masks):
        x, y, w, h = region.rect
        target = np.s_[y:y + h, x:x + w]
        excluded, = region.excluded
        np.testing.assert_array_equal(output[target][region.pixels], sources[1 - excluded][target][region.pixels])
        untouched[target][region.pixels] = False
        if method == 'openfocus_b':
            assert np.all(worker.rendered_depth['index'][target][region.pixels] == excluded)
    np.testing.assert_array_equal(output[untouched], baseline[untouched])
    assert output.dtype == dtype


def test_fusion_mask_tracks_ecc_warp_into_roi_crop(tmp_path):
    sources, _ = _textured_stack(tmp_path, count=2)
    roi = QRectF(26, 21, 61, 48)
    masks = {0: _paint(.37, .37)}
    worker, (aligned, output, registered, *_) = _render(
        sources, 'openfocus_a', alignment='ecc', fusion_masks=masks, roi_rect=roi)
    assert registered
    x, y, w, h = worker._normalize_roi_rect(aligned[0].shape)
    expected = resolve_frame(aligned[1])[y:y + h, x:x + w]
    selected = mask_regions(aligned, masks)
    assert len(selected) == 1
    mask = np.zeros(aligned[0].shape[:2], dtype=bool)
    rx, ry, rw, rh = selected[0].rect
    mask[ry:ry + rh, rx:rx + rw] = selected[0].pixels
    mask = mask[y:y + h, x:x + w]
    assert mask.any() and not mask.all()
    np.testing.assert_array_equal(output[mask], expected[mask])


def test_fusion_mask_reports_when_no_source_covers_the_same_pixels():
    sources = [np.full((48, 64, 3), value, np.uint8) for value in (21, 160)]
    worker = RenderWorker(sources, algorithm='openfocus_a', use_gpu=False, thread_count=1,
                          fusion_masks={0: _paint(.5, .5), 1: _paint(.5, .5)})
    results, errors = [], []
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.error_signal.connect(errors.append)
    worker.run()
    assert errors == [trans.t('fusion_mask_all_excluded')]
    assert not results


def test_overlapping_masks_use_only_the_remaining_candidate_subset():
    rng = np.random.default_rng(944)
    shape = (160, 192, 3)
    sources = [np.full(shape, value, np.uint8) for value in (31, 63, 105, 190)]
    sources[0][:] = rng.integers(15, 235, shape, dtype=np.uint8)
    masks = {0: _paint(.50, .46), 1: _paint(.50, .54)}
    _, (_, expected, *_) = _render(sources[2:], 'openfocus_a')
    _, (_, actual, *_) = _render(sources, 'openfocus_a', fusion_masks=masks)
    np.testing.assert_array_equal(actual[80, 96], expected[80, 96])
    _, (_, unmasked, *_) = _render(sources, 'openfocus_a')
    assert np.any(unmasked[80, 96] != actual[80, 96])


def test_method_comparison_applies_same_mask_to_the_candidate():
    frames = [np.full((72, 96, 3), value, np.uint8) for value in (45, 185)]
    worker = PreviewWorker(frames, ['openfocus_a'], {}, {
        'use_gpu': False, 'thread_count': 1, 'exposure_match': False,
        'fusion_masks': {0: _paint(.5, .5)},
    }, None, roi_only=False)
    results, errors = [], []
    worker.result_ready.connect(lambda *args: results.append(args))
    worker.method_failed.connect(lambda *args: errors.append(args))
    worker.run()
    assert not errors, errors
    method, output, _bounds = results[0]
    np.testing.assert_array_equal(output[36, 48], frames[1][36, 48])
    assert dict(worker.fusion_details[method].options)['fusion_mask_frames'] == 1


def test_desktop_mask_paint_undo_and_reopen_project(qapp, tmp_path, monkeypatch):
    folder = tmp_path / 'sources'
    folder.mkdir()
    for index, value in enumerate((60, 150)):
        ok, encoded = cv2.imencode('.png', np.full((96, 128, 3), value, np.uint8))
        assert ok
        (folder / f'frame-{index}.png').write_bytes(encoded.tobytes())
    project = tmp_path / 'masks.ofproj'
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.source_manager._start_load_worker(folder=str(folder), non_interactive=True)
        canvas = window.lbl_source_img
        assert wait_until(lambda: not canvas.visible_image_rect().isEmpty() and len(window.raw_images) == 2,
                          timeout=15, qapp=qapp)
        QTest.mouseClick(window.btn_fusion_mask, Qt.MouseButton.LeftButton)
        rect = canvas.visible_image_rect()
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         pos=rect.topLeft() + QPoint(rect.width() // 3, rect.height() // 3))
        first = window.fusion_masks[0]
        window.stack_slider.setValue(1)
        assert wait_until(lambda: window.current_display_index == 1
                          and not canvas.visible_image_rect().isEmpty(), qapp=qapp)
        assert 1 not in window.fusion_masks
        rect = canvas.visible_image_rect()
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         pos=rect.topLeft() + QPoint(rect.width() * 2 // 3, rect.height() * 2 // 3))
        second = window.fusion_masks[1]
        window.undo()
        assert window.fusion_masks == {0: first}
        window.redo()
        assert window.fusion_masks == {0: first, 1: second}
        window.set_alignment_method('none')
        window.set_fusion_method('openfocus_a')
        window.set_brightness_option('exposure_match', 'openfocus_a', False)
        window.set_brightness_option('base_correct', 'openfocus_a', False)
        assert save_project(window, str(project))[0]
    finally:
        _destroy_main_window(qapp, window)

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.open_project_path(str(project))
        assert wait_until(lambda: getattr(window, 'project_path', None) == str(project),
                          timeout=15, qapp=qapp)
        assert window.fusion_masks == {0: first, 1: second}
        manager = window.render_manager
        assert manager.start_render(interactive=False, confirmed=True) in ('started', 'preflight')
        assert wait_until(lambda: manager.last_state in ('done', 'error', 'discarded', 'cancelled'),
                          timeout=35, qapp=qapp)
        assert manager.last_state == 'done', manager.last_error
        for original, sample in ((0, first), (1, second)):
            _, _, _, ((x, y),) = sample[0]
            np.testing.assert_array_equal(window.fusion_result[int(y * 96), int(x * 128)],
                                          150 if original == 0 else 60)
    finally:
        _destroy_main_window(qapp, window)


# ---------------------------------------------------------------------------
# FusionMaskEditor brush, overlay, and contextual controls
# ---------------------------------------------------------------------------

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
    assert overlay.pixelColor(100, 100).alpha() > 0 and overlay.pixelColor(300, 200).alpha() == 0
    _control(editor, "clear").click()
    assert changes[-1] == ("first", ())
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() == 0
    editor.set_frame("second", (100, 200), second)
    assert _overlay(canvas, editor).pixelColor(300, 200).alpha() > 0


def test_live_round_stroke_and_eraser_update_overlay_before_commit(source):
    canvas, editor, changes = source
    _mouse(canvas, QEvent.Type.MouseButtonPress, 100, 150)
    first = _overlay(canvas, editor)
    assert first.pixelColor(100, 150).alpha() > 0 and first.pixelColor(240, 150).alpha() == 0
    _mouse(canvas, QEvent.Type.MouseMove, 300, 150)
    live = _overlay(canvas, editor)
    assert changes == []
    painted = live.pixelColor(240, 150)
    assert 0 < painted.alpha() < 255 and painted.blue() > painted.red()
    assert live.pixelColor(90, 160).alpha() > 0 and live.pixelColor(86, 166).alpha() == 0
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 300, 150)
    assert changes[-1][1][0][3] == ((0.25, 0.5), (0.75, 0.5))

    _control(editor, "erase").click()
    _mouse(canvas, QEvent.Type.MouseButtonPress, 200, 150)
    erasing = _overlay(canvas, editor)
    assert erasing.pixelColor(200, 150).alpha() == 0 and erasing.pixelColor(240, 150) == painted
    assert len(changes) == 1
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 200, 150)
    assert len(changes[-1][1]) == 2 and changes[-1][1][1][0] is True


def test_overlay_remaps_original_points_when_view_changes(source):
    canvas, editor, changes = source
    _click(canvas, 100, 100)
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() > 0
    canvas.set_view_zoom(1.5)
    point = canvas._map_from_base(QPointF(50, 25)).toPoint()
    image = _overlay(canvas, editor)
    assert image.pixelColor(point).alpha() > 0 and image.pixelColor(100, 100).alpha() == 0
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
    assert len(changes) == 1 and len(changes[0][1]) == 2
    assert all(0 <= x < 1 and 0 <= y < 1 for stroke in changes[0][1] for x, y in stroke[3])
    overlay = _overlay(canvas, editor)
    assert overlay.pixelColor(55, 65).alpha() > 0 and overlay.pixelColor(335, 65).alpha() > 0
    assert overlay.pixelColor(55, 48).alpha() == 0 and overlay.pixelColor(200, 65).alpha() == 0


def test_wheel_resizes_brush_and_keeps_canvas_zoom_and_pan(source):
    canvas, editor, changes = source
    brush = _control(editor, "brush_size", QSpinBox)
    before = brush.value()
    zoom = canvas.view_zoom_state()[0]
    _wheel(canvas, 60)
    _wheel(canvas, 60)
    assert brush.value() > before and canvas.view_zoom_state()[0] == zoom
    larger = brush.value()
    _wheel(canvas, control=True)
    assert brush.value() == larger and canvas.view_zoom_state()[0] > zoom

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
    undo, redo = _control(editor, "undo"), _control(editor, "redo")
    assert not undo.isEnabled() and not redo.isEnabled()
    _click(canvas, 100, 100)
    painted = changes[-1][1]
    assert _overlay(canvas, editor).pixelColor(100, 100).alpha() > 0

    requests = []
    editor.undoRequested.connect(
        lambda: (requests.append("undo"), editor.set_frame("first", (100, 200), ()), editor.set_undo_state(False, True)))
    editor.redoRequested.connect(
        lambda: (requests.append("redo"), editor.set_frame("first", (100, 200), painted), editor.set_undo_state(True, False)))
    editor.set_undo_state(True, False)
    undo.click()
    assert not undo.isEnabled() and redo.isEnabled() and _overlay(canvas, editor).pixelColor(100, 100).alpha() == 0
    redo.click()
    assert undo.isEnabled() and not redo.isEnabled() and _overlay(canvas, editor).pixelColor(100, 100).alpha() > 0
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
        assert paint.accessibleName() == "Paint" and brush.accessibleName() == "Brush size"
        trans.set_language("zh")
        editor.retranslate()
        assert paint.text() == paint.accessibleName() == "涂绘"
        assert brush.accessibleName() == "笔刷大小"
        assert brush.toolTip() == brush.accessibleDescription()
    finally:
        trans.set_language(previous)
