"""Regression coverage for the sharpness curve and source previews."""
import csv

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import (QMimeData, QModelIndex, QObject, QPoint, QPointF,
                          QSignalBlocker, Qt, QTimer, pyqtSignal)
from PyQt6.QtGui import QContextMenuEvent, QDropEvent, QIcon, QMouseEvent, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QInputDialog, QListWidget, QMenu

from controllers.transform_manager import TransformManager
from core.frame_storage import scratch_directory
from core.source_frames import SourceFrame, store_preview
from tests.test_control_channel import control_window as control_window
from tests.test_stack_review_gui import _window
from ui.file_dialogs import FileDialog
from widgets.sharpness_curve import SharpnessCurveWidget


@pytest.fixture
def preview_workers(monkeypatch):
    import core.source_previews

    workers = []

    class Worker(QObject):
        ready = pyqtSignal(object, int, object, object)
        failed = pyqtSignal(object, str)
        finished = pyqtSignal()

        def __init__(self, frames, request, indices, **kwargs):
            super().__init__()
            self.frames = tuple(frames)
            self.request = request
            self.indices = tuple(indices)
            self.cancelled = False
            workers.append(self)

        def start(self):
            pass

        def request_cancel(self):
            self.cancelled = True

        def isRunning(self):
            return False

    import ui.source_preview_workers
    monkeypatch.setattr(ui.source_preview_workers, "SourcePreviewWorker", Worker)
    return workers


def test_curve_tracks_completed_previews_and_ignores_replaced_stack(qapp, preview_workers):
    from main import OpenFocus

    workers = preview_workers
    window, manager, panel = _window()
    window.sharpness_curve = SharpnessCurveWidget()
    window.current_display_index = -1
    window.update_source_view = lambda index: None
    window._start_source_previews = lambda selected_index=None: OpenFocus._start_source_previews(
        window, selected_index)

    def install_stack(revision):
        window.source_revision = revision
        window.raw_images = [SourceFrame(str(i), 0, (16, 16, 3), np.dtype('uint8'), None, ())
                             for i in range(6)]
        window.stack_images = [None] * 6
        manager.update_file_list([str(i) for i in range(6)], [QPixmap() for _ in range(6)])
        TransformManager._update_sharpness_curve(window)
        assert window.sharpness_curve.isHidden()
        window._start_source_previews()

    def complete(worker, count):
        for index in range(count):
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            image[::2, ::2] = 20 * (index + 1)
            object.__setattr__(worker.frames[index], 'preview', image)
            worker.ready.emit(worker.request, index, id(worker.frames[index]), image)

    try:
        install_stack(1)
        old = workers[-1]
        complete(old, 3)
        assert window.sharpness_curve.isHidden()

        install_stack(2)
        assert old.cancelled
        complete(old, 6)
        old.finished.emit()
        assert window.sharpness_curve.isHidden()
        current = workers[-1]
        assert current is not old
        complete(current, 5)
        current.finished.emit()
        assert window.sharpness_curve.isHidden()

        # Retry the missing frame, as happens after an interrupted preview batch.
        window.file_list.item(5).setIcon(QIcon())
        window._start_source_previews()
        retry = workers[-1]
        image = np.full((16, 16, 3), 50, dtype=np.uint8)
        object.__setattr__(retry.frames[5], 'preview', image)
        retry.ready.emit(retry.request, 5, id(retry.frames[5]), image)
        window.current_display_index = 4
        retry.finished.emit()
        assert not window.sharpness_curve.isHidden()
        assert len(window.sharpness_curve._values) == 6
        assert window.sharpness_curve._values[0] > 0
        assert window.sharpness_curve._current == 4

        window.raw_images = []
        TransformManager._update_sharpness_curve(window)
        assert window.sharpness_curve.isHidden()
    finally:
        window.sharpness_curve.close()
        panel.widget.close()


@pytest.mark.parametrize("selected,completed_before_change", [
    (None, False), (0, False), (None, True),
])
def test_inclusion_change_keeps_pending_sharpness_previews(
        qapp, preview_workers, selected, completed_before_change):
    from main import OpenFocus

    workers = preview_workers
    window, manager, panel = _window()
    window.sharpness_curve = SharpnessCurveWidget()
    window.source_revision = 1
    window.current_display_index = -1
    window.update_source_view = lambda index: None
    window._start_source_previews = lambda selected_index=None: OpenFocus._start_source_previews(
        window, selected_index)
    window.raw_images = [SourceFrame(str(i), 0, (16, 16, 3), np.dtype('uint8'), None, ())
                         for i in range(3)]
    window.stack_images = [None] * 3
    manager.update_file_list([str(i) for i in range(3)], [QPixmap() for _ in range(3)])

    def complete(worker):
        for index in worker.indices:
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            image[::2, ::2] = 20 * (index + 1)
            object.__setattr__(worker.frames[index], 'preview', image)
            worker.ready.emit(worker.request, index, id(worker.frames[index]), image)

    try:
        TransformManager._update_sharpness_curve(window)
        window._start_source_previews(selected)
        old = workers[-1]
        if completed_before_change:
            complete(old)
        item = window.file_list.item(2)
        item.setCheckState(Qt.CheckState.Unchecked)
        assert window.sharpness_curve.isHidden() is not completed_before_change
        assert len(window.sharpness_curve._values) == (2 if completed_before_change else 0)
        assert old.cancelled
        old.finished.emit()

        if completed_before_change:
            assert len(window.sharpness_curve._values) == 2
            assert len(workers) == 1
        else:
            current = workers[-1]
            assert current is not old
            assert current.request[:2] == (window.source_revision, id(window.raw_images))
            assert current.indices == (0, 1)
            complete(current)
            current.finished.emit()
            assert len(window.sharpness_curve._values) == 2
        item.setCheckState(Qt.CheckState.Checked)
        if not completed_before_change:
            retry = workers[-1]
            assert retry.indices == (2,)
            complete(retry)
            retry.finished.emit()
        assert not window.sharpness_curve.isHidden()
        assert len(window.sharpness_curve._values) == 3
        assert all(value > 0 for value in window.sharpness_curve._values)
    finally:
        window.sharpness_curve.close()
        panel.widget.close()


def test_source_drop_remaps_navigation_and_in_flight_previews(
        control_window, monkeypatch, preview_workers, tmp_path):
    window = control_window
    view = window.file_list
    curve = window.sharpness_curve
    names = ['one.nef', 'two.nef', 'three.nef', 'four.nef']

    def pattern(value):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        image[::2, ::2] = value
        return image

    frames = [SourceFrame(name, 0, (16, 16, 3), np.dtype('uint8'), preview, ())
              for name, preview in zip(names, [pattern(10), pattern(20), pattern(30), None])]
    window.raw_images = list(frames)
    window.image_filenames = list(names)
    window.image_source_exifs = [b'a', b'b', b'c', b'd']
    window.excluded_frames = {2}
    assert window.transform_manager.reload_image_stack(initial_index=1)
    old = preview_workers[-1]
    assert old.indices == (3,)
    view.item(3).setSelected(True)

    class InternalDrop(QDropEvent):
        def source(self):
            return view

    def native_drop(widget, event):
        # Exercise the QListWidget model's native rowsMoved path. The OS
        # drag session that stamps QDropEvent.source() is outside this test.
        model = widget.model()
        root = QModelIndex()
        assert model.moveRows(root, 1, 1, root, 4)
        assert model.moveRows(root, 2, 1, root, 0)
        event.accept()

    monkeypatch.setattr(QListWidget, 'dropEvent', native_drop)
    mime = QMimeData()
    event = InternalDrop(QPointF(1, 1), Qt.DropAction.MoveAction, mime,
                         Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    view._internal_reordering = True
    try:
        view.dropEvent(event)
    finally:
        view._internal_reordering = False
    assert old.cancelled
    assert window.image_filenames == [names[3], names[0], names[2], names[1]]
    assert window.image_source_exifs == [b'd', b'a', b'c', b'b']
    assert window.excluded_frames == {2}
    assert {view.row(item) for item in view.selectedItems()} == {0, 3}
    assert window.stack_slider.value() == 2
    assert view.currentRow() == window.current_display_index == 3
    assert window.lbl_source_img._source_key[1] == id(frames[1])
    assert curve.isHidden()

    window.stack_slider.setValue(0)
    assert view.currentRow() == window.current_display_index == 0
    assert window.lbl_stack_info.text() == '1 / 3'
    # The previous frame stays up, without a loading message, until this one is ready.
    assert window.lbl_source_img.source_key()[1] == id(frames[1])
    assert window.lbl_source_img.text() == ''

    # The obsolete index is still in range and now belongs to a different frame.
    previous_icon = view.item(3).icon().cacheKey()
    old.ready.emit(old.request, 3, id(frames[3]), pattern(99))
    assert view.item(3).icon().cacheKey() == previous_icon
    old.finished.emit()
    current = preview_workers[-1]
    assert current is not old and current.indices == (0,)
    pixels = pattern(40)
    with scratch_directory(explicit_directory=tmp_path):
        object.__setattr__(frames[3], 'preview', store_preview(pixels))
    current.ready.emit(current.request, 0, id(frames[3]), pixels)
    current.finished.emit()
    assert window.lbl_source_img._base_pixmap.toImage().pixelColor(0, 0).red() == 40
    assert not curve.isHidden()
    assert sorted(range(3), key=curve._values.__getitem__) == [1, 2, 0]

    QTest.mouseClick(curve, Qt.MouseButton.LeftButton, pos=QPoint(curve.width() - 2, 10))
    assert window.stack_slider.value() == curve._current == 2
    assert view.currentRow() == 3
    assert view.currentItem().text() == names[1]
    assert window.lbl_source_img._source_key[1] == id(frames[1])


def test_stack_refresh_reuses_scores_until_preview_pixels_change(
        control_window, monkeypatch, tmp_path):
    window = control_window
    view = window.file_list
    curve = window.sharpness_curve
    manager = window.source_manager
    names = ['one.jpg', 'two.jpg', 'three.jpg']

    def pattern(value):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        image[::2, ::2] = value
        return image

    calls = []
    laplacian = cv2.Laplacian

    def count_score(gray, *args, **kwargs):
        calls.append(int(gray[0, 0]))
        return laplacian(gray, *args, **kwargs)

    monkeypatch.setattr(cv2, 'Laplacian', count_score)
    with scratch_directory(explicit_directory=tmp_path):
        frames = [SourceFrame(name, 0, (16, 16, 3), np.dtype('uint8'),
                              store_preview(pattern(value)), ())
                  for name, value in zip(names, (10, 20, 30))]
        replacement = store_preview(pattern(40))
    assert calls == []
    window.raw_images = list(frames)
    window.image_filenames = names.copy()
    window.excluded_frames = {1}
    window.exposure_reference_index = 2
    manager._review_frames = tuple(frames)
    manager._review_results = [{'index': 2, 'reference_index': 0, 'difference': 0.0}]
    manager._review_status_key = 'stack_review_found'

    assert window.transform_manager.reload_image_stack(initial_index=1)
    original = list(curve._values)
    assert calls == [10, 30]
    calls.clear()
    assert view.item(2).toolTip()
    assert view.item(1).checkState() == Qt.CheckState.Unchecked

    view.item(2).setSelected(True)
    with QSignalBlocker(view):
        assert view.model().moveRows(QModelIndex(), 1, 1, QModelIndex(), 3)
    manager.apply_list_order()
    assert [view.item(i).text() for i in range(3)] == [names[0], names[2], names[1]]
    assert not any(view.item(i).toolTip() for i in range(3))
    assert view.item(2).checkState() == Qt.CheckState.Unchecked
    assert window.exposure_reference_index == 1
    assert {view.row(item) for item in view.selectedItems()} == {1}
    assert window.stack_slider.value() == view.currentRow() == curve._current == 1
    assert curve._values == original

    manager.delete_source_image(view.item(0))
    assert curve._values == [original[1]]
    assert window.stack_slider.value() == view.currentRow() == curve._current == 0
    assert view.item(1).checkState() == Qt.CheckState.Unchecked
    assert window.exposure_reference_index == 0
    assert calls == []

    # Selected RAW decoding can replace a preview on the same descriptor.
    object.__setattr__(frames[1], 'preview', replacement)
    assert window.transform_manager.reload_image_stack(initial_index=1)
    assert calls == []
    assert curve._values == [original[1]]
    view.item(1).setCheckState(Qt.CheckState.Checked)
    assert calls == [40]
    assert curve._values[1] > original[1]


def test_source_checkbox_navigation_preserves_rows_and_selection(control_window, qapp, monkeypatch):
    from ui.control._helpers import _view_state

    window = control_window
    view = window.file_list
    canvas = window.lbl_source_img
    slider = window.stack_slider
    curve = window.sharpness_curve
    frames = [np.full((24, 24, 3), value, dtype=np.uint8) for value in (20, 40, 60, 80)]
    window.raw_images = frames
    window.image_filenames = [f'{row}.png' for row in range(4)]
    assert window.transform_manager.reload_image_stack(initial_index=1)
    qapp.processEvents()
    laplacian = cv2.Laplacian
    measured = []

    def measure(gray, *args, **kwargs):
        measured.append(int(gray[0, 0]))
        return laplacian(gray, *args, **kwargs)

    monkeypatch.setattr(cv2, 'Laplacian', measure)

    def click_checkbox(row):
        item = view.item(row)
        view.scrollToItem(item)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         pos=view.checkbox_rect(item).center())

    def assert_preview(row, position, count):
        assert _view_state(window)['source_index'] == window.current_display_index == row
        assert slider.value() == curve._current == position
        assert slider.maximum() == count - 1
        assert len(curve._values) == count
        assert window.lbl_stack_info.text() == f'{position + 1} / {count}'
        assert canvas._base_pixmap.toImage().pixelColor(0, 0).red() == (row + 1) * 20

    view.item(3).setSelected(True)
    click_checkbox(1)
    assert window.excluded_frames == {1, 3}
    assert {view.row(item) for item in view.selectedItems()} == {1, 3}
    assert measured == [20, 60]
    assert_preview(2, 1, 2)

    view.setCurrentRow(3)
    window.update_source_view(3)
    assert_preview(2, 1, 2)
    QTest.keyClick(slider, Qt.Key.Key_Left)
    assert view.currentRow() == 0
    assert_preview(0, 0, 2)
    QTest.mouseClick(curve, Qt.MouseButton.LeftButton, pos=QPoint(curve.width() - 2, 10))
    assert view.currentRow() == 2
    assert_preview(2, 1, 2)

    click_checkbox(2)
    assert_preview(0, 0, 1)
    click_checkbox(0)
    assert _view_state(window)['source_index'] is None
    assert not slider.isEnabled() and canvas._base_pixmap is None and canvas.text() == ''
    assert curve.isHidden() and curve._values == []
    assert view.count() == len(window.raw_images) == 4

    click_checkbox(3)
    assert_preview(3, 0, 1)
    assert slider.isEnabled() and window.raw_images[3] is frames[3]
    window.undo()
    assert canvas._base_pixmap is None and not slider.isEnabled()
    window.redo()
    assert_preview(3, 0, 1)


@pytest.mark.parametrize('exclude', [False, True])
def test_late_selected_preview_cannot_repaint_a_stale_selection(
        control_window, preview_workers, exclude):
    window = control_window
    pixels = np.full((16, 16, 3), 90, dtype=np.uint8)
    pending_frame = SourceFrame('pending.jpg', 0, pixels.shape, pixels.dtype, None, ())
    window.raw_images = [pending_frame, np.zeros_like(pixels)]
    window.image_filenames = ['pending.jpg', 'ready.jpg']
    assert window.transform_manager.reload_image_stack()
    first = preview_workers[-1]

    if exclude:
        window.source_manager.set_rows_checked({0, 1}, False)
    else:
        window.file_list.setCurrentRow(1)
        window.file_list.setCurrentRow(0)
    newest_key = window._source_display_key
    held = window.lbl_source_img.source_key()
    assert (held is None if exclude else held[1] == id(window.raw_images[1])) and first.cancelled
    object.__setattr__(pending_frame, 'preview', pixels)
    first.ready.emit(first.request, 0, id(pending_frame), pixels)
    assert window._source_display_key == newest_key and window.lbl_source_img.source_key() == held
    first.finished.emit()
    if exclude:
        assert window.current_display_index == -1
        assert window.sharpness_curve.isHidden()
        assert window.lbl_source_img.text() == ''
        assert preview_workers[-1] is first
        window.file_list.item(0).setCheckState(Qt.CheckState.Checked)
        assert window.lbl_source_img._base_pixmap.toImage().pixelColor(0, 0).red() == 90
        preview_workers[-1].finished.emit()
        return

    latest = preview_workers[-1]
    assert latest is not first
    latest.ready.emit(latest.request, 0, id(pending_frame), pixels)
    latest.finished.emit()
    assert window.lbl_source_img._base_pixmap.toImage().pixelColor(0, 0).red() == 90


def test_stack_refresh_recomputes_scores_for_mutable_pixels(control_window):
    window = control_window
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    window.raw_images = [image]
    window.image_filenames = ['image.tif']
    assert window.transform_manager.reload_image_stack()
    assert window.sharpness_curve._values == [0.0]

    image[::2, ::2] = 90
    assert window.transform_manager.reload_image_stack()
    assert window.sharpness_curve._values[0] > 0


def test_curve_click_uses_the_plotted_x_coordinates(qapp):
    curve = SharpnessCurveWidget()
    curve.resize(200, 40)
    curve.set_data([1.0] * 211)
    clicked = []
    curve.frame_clicked.connect(clicked.append)
    QTest.mouseClick(curve, Qt.MouseButton.LeftButton, pos=QPoint(197, 10))
    assert clicked == [208]
    curve.close()


def _hover_curve(curve, x):
    event = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(x, 10), QPointF(x, 10),
                        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(curve, event)
    return curve.toolTip()


def _choose_curve_action(curve, action_text, after_choice=None):
    chosen = []

    def choose():
        menu = curve.findChild(QMenu)
        action = next((a for a in menu.actions() if a.text() == action_text), None)
        if action is None:
            menu.close()
            return
        chosen.append(action_text)
        if after_choice is not None:
            QTimer.singleShot(0, after_choice)
        menu.setActiveAction(action)
        QTest.keyClick(menu, Qt.Key.Key_Return)

    point = QPoint(10, 10)
    QTimer.singleShot(0, choose)
    QApplication.sendEvent(curve, QContextMenuEvent(
        QContextMenuEvent.Reason.Mouse, point, curve.mapToGlobal(point),
    ))
    assert chosen == [action_text]


def test_curve_inspects_and_exports_included_source_rows(control_window, monkeypatch, tmp_path):
    from locales import trans

    window = control_window
    curve = window.sharpness_curve
    names = ['dim.tif', 'excluded.tif', 'étape, 3.tif', 'peak.tif', 'near.tif']
    window.image_filenames = names
    window.image_source_paths = [str(tmp_path / name) for name in names]
    window.raw_images = [np.tile(np.array([[0, value], [value, 0]], dtype=np.uint8), (10, 10))
                         for value in (20, 150, 60, 100, 90)]
    window.excluded_frames = {1}
    assert window.transform_manager.reload_image_stack()
    scores = [6400.0, 57600.0, 160000.0, 129600.0]
    assert curve._values == scores
    assert curve._rows == [0, 2, 3, 4]

    def unexpected_pixel_analysis(*args, **kwargs):
        pytest.fail('Inspecting a plotted curve must reuse computed scores')

    monkeypatch.setattr(cv2, 'Laplacian', unexpected_pixel_analysis)
    second_point = 1 + (curve.width() - 2) / 3
    marker_label = trans.t('sharpness_below_threshold')
    tooltip = _hover_curve(curve, second_point)
    assert trans.t('sharpness_point').format(row=3, score='57600') in tooltip
    assert names[2] in tooltip
    assert marker_label in _hover_curve(curve, 1)
    assert marker_label not in tooltip
    initial_plot = curve.grab().toImage()

    previous = []

    def change_threshold():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QInputDialog):
            previous.append(dialog.intValue())
            dialog.setIntValue(60)
            dialog.accept()

    _choose_curve_action(curve, trans.t('sharpness_threshold_action'), change_threshold)
    assert previous == [35]
    assert marker_label in _hover_curve(curve, second_point)
    assert curve.grab().toImage() != initial_plot

    path = tmp_path / 'curve.csv'
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *args: (str(path), ''))
    _choose_curve_action(curve, trans.t('sharpness_export_csv'))
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['source_row']) for row in rows] == [1, 3, 4, 5]
    assert [row['source_filename'] for row in rows] == [names[i] for i in (0, 2, 3, 4)]
    ids = window.label_manager.frame_ids('input')
    assert [row['source_frame_id'] for row in rows] == [ids[i] for i in (0, 2, 3, 4)]
    assert [float(row['sharpness_score']) for row in rows] == scores
    assert [int(row['threshold_percent']) for row in rows] == [60] * 4
    assert [int(row['marked_below_threshold']) for row in rows] == [1, 1, 0, 0]


def test_deep_curve_hover_uses_indexing_and_export_streams_rows(qapp, monkeypatch, tmp_path):
    class HoverScores(list):
        def __iter__(self):
            pytest.fail('Hover scanned the entire stack')

    count = 20_000
    curve = SharpnessCurveWidget()
    curve.resize(600, 40)
    scores = [index + 0.123456789123 for index in range(count)]
    sources = [(f'{index}.tif', f'stack.tif::page-{index}') for index in range(count)]
    curve.set_data(scores, rows=list(range(0, count * 2, 2)), sources=sources)
    curve._values = HoverScores(scores)
    for x, name in [(1, sources[0][0]), (599, sources[-1][0])]:
        assert f'<br>{name}' in _hover_curve(curve, x)
    curve._values = scores

    path = tmp_path / 'deep.csv'
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *args: (str(path), ''))
    remembered = []
    reported = []
    monkeypatch.setattr('widgets.sharpness_curve.set_last_dialog_dir', lambda p: remembered.append(p))
    monkeypatch.setattr('widgets.sharpness_curve.report_export_saved', lambda *a, **k: reported.append((a, k)))
    curve._export_csv()
    assert remembered == [str(path)]
    assert len(reported) == 1 and reported[0][0][1] == (str(path),)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        for index, row in enumerate(reader):
            assert int(row['source_row']) == index * 2 + 1
            assert float(row['sharpness_score']) == scores[index]
            assert row['source_frame_id'] == sources[index][1]
        assert index == count - 1
    curve.close()


@pytest.mark.parametrize('failure', ['encode', 'replace'])
def test_failed_curve_export_preserves_previous_csv_and_removes_stage(qapp, monkeypatch, tmp_path, failure):
    from widgets import sharpness_curve

    path = tmp_path / 'curve.csv'
    original = b'previous export\n'
    path.write_bytes(original)
    name = 'input\udcff.tif' if failure == 'encode' else 'input.tif'
    curve = SharpnessCurveWidget()
    curve.set_data([1.0, 2.0], sources=[(name, 'first'), ('next.tif', 'second')])
    errors = []
    reports = []
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *_: (str(path), ''))
    monkeypatch.setattr(sharpness_curve, 'show_error_box', lambda *args: errors.append(args[-1]))
    monkeypatch.setattr(sharpness_curve, 'report_export_saved', lambda *args, **kwargs: reports.append(args))
    if failure == 'replace':
        replace = sharpness_curve.os.replace

        def fail_replace(source, destination):
            if destination == str(path):
                raise PermissionError('Destination is locked')
            return replace(source, destination)

        monkeypatch.setattr(sharpness_curve.os, 'replace', fail_replace)
    try:
        curve._export_csv()
        assert errors and not reports
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
    finally:
        curve.close()


def test_sharpness_curve_evicted_previews_never_collide_on_reused_array_ids(qapp, monkeypatch, tmp_path):
    """Evicting PreviewPixels during scoring must not reuse stale scores via freed id(img)."""
    from types import SimpleNamespace
    import cv2
    from core.source_frames import PREVIEW_CACHE, SourceFrame, store_preview
    from core.frame_storage import scratch_directory
    from controllers.transform_manager import TransformManager

    recorded = {}

    class SpyCurve:
        def clear(self):
            recorded.clear()

        def set_data(self, values, rows=None, sources=None):
            recorded['values'] = list(values)

        def set_current(self, index):
            recorded['current'] = index

    expected = []
    frames = []
    with scratch_directory(explicit_directory=tmp_path):
        for i in range(12):
            img = np.zeros((32, 32, 3), dtype=np.uint8)
            img[::2, ::2] = min(255, 10 + i * 20)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            dev = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_64F))[1].item()
            expected.append(dev * dev)
            preview = store_preview(img)
            # Force _update_sharpness_curve through preview.get() instead of PreviewPixels.sharpness.
            preview._sharpness = None
            frames.append(SourceFrame(f'f_{i}.png', 0, img.shape, img.dtype, preview, ()))

        PREVIEW_CACHE.clear()
        monkeypatch.setattr(PREVIEW_CACHE, 'max_bytes', frames[0].preview.nbytes * 2)
        window = SimpleNamespace(
            sharpness_curve=SpyCurve(),
            raw_images=frames,
            image_filenames=[f'f_{i}.png' for i in range(len(frames))],
            current_display_index=0,
            included_indices=lambda: list(range(len(frames))),
        )
        TransformManager._update_sharpness_curve(window)

    assert len(recorded.get('values', ())) == len(expected)
    for got, want in zip(recorded['values'], expected):
        assert got == pytest.approx(want)
