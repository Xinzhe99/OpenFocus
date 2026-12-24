"""Tests for SourceListWidget swipe multi-select, batch checkbox toggle, and Ctrl+Drag reorder."""
from __future__ import annotations

import os
import time
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_control_channel import control_window as control_window

QtCore = pytest.importorskip("PyQt6.QtCore")
QtGui = pytest.importorskip("PyQt6.QtGui")
QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
QtTest = pytest.importorskip("PyQt6.QtTest")

QEvent = QtCore.QEvent
QPoint = QtCore.QPoint
QPointF = QtCore.QPointF
QRectF = QtCore.QRectF
QSize = QtCore.QSize
Qt = QtCore.Qt
QKeyEvent = QtGui.QKeyEvent
QMouseEvent = QtGui.QMouseEvent
QPixmap = QtGui.QPixmap
QAbstractItemView = QtWidgets.QAbstractItemView
QApplication = QtWidgets.QApplication
QLabel = QtWidgets.QLabel
QListWidgetItem = QtWidgets.QListWidgetItem
QMessageBox = QtWidgets.QMessageBox
QTest = QtTest.QTest


def _mouse_event(
    event_type: QEvent.Type,
    pos: QPoint,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> QMouseEvent:
    pt = QPointF(float(pos.x()), float(pos.y()))
    return QMouseEvent(event_type, pt, pt, button, buttons, modifiers)


def _item_body_pos(view, row: int) -> QPoint:
    """Return a viewport point on *row* strictly outside its checkbox indicator."""
    item = view.item(row)
    rect = view.visualItemRect(item)
    cb_rect = view.checkbox_rect(item)
    x = max(cb_rect.right() + 12, rect.center().x())
    x = min(x, rect.right() - 4)
    return QPoint(x, rect.center().y())


def _item_checkbox_pos(view, row: int) -> QPoint:
    """Return the center point of *row*'s checkbox indicator."""
    rect = view.checkbox_rect(view.item(row))
    assert rect.isValid() and not rect.isEmpty()
    return rect.center()


def _make_source_setup(count: int = 10, *, with_icons: bool = False):
    from controllers.source_manager import SourceManager
    from widgets.source_list import SourceListWidget

    view = SourceListWidget()
    view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    view.setUniformItemSizes(True)
    view.setIconSize(QSize(24, 24))
    view.resize(260, 260)

    undo_calls: list[int] = []
    reload_calls: list[int] = []
    dirty_calls: list[int] = []

    class DummySlider:
        def __init__(self) -> None:
            self.value = 0

        def setValue(self, v: int) -> None:
            self.value = v

        def setEnabled(self, _enabled: bool) -> None:
            pass

        def setRange(self, _lo: int, _hi: int) -> None:
            pass

    names = [f"frame_{i:04d}.png" for i in range(count)]
    frames = [np.full((4, 4, 3), i % 256, dtype=np.uint8) for i in range(count)]

    class DummyWindow(QtWidgets.QWidget):
        pass

    window = DummyWindow()
    window.file_list = view
    window.source_images_label = QLabel()
    window.stack_slider = DummySlider()
    window.raw_images = frames
    window.base_images = list(frames)
    window.stack_images = list(frames)
    window.image_filenames = list(names)
    window.image_source_paths = [f"/stack/{n}" for n in names]
    window.image_source_exifs = [f"exif-{i}".encode() for i in range(count)]
    window.image_icc_profiles = [f"icc-{i}".encode() for i in range(count)]
    window.excluded_frames = set()
    window.fusion_masks = {}
    window.exposure_reference_index = None
    window.exposure_match = False
    window.stack_reverse_order = False
    window.current_display_index = 0
    window.source_revision = 0
    window.aligned_images = []
    window.is_images_aligned = False
    window.last_alignment_options = None
    window.alignment_request_key = None
    window.alignment_defect_repair = None
    window.push_undo = lambda: undo_calls.append(1)
    window.included_indices = lambda: [
        i for i in range(len(window.raw_images)) if i not in window.excluded_frames
    ]
    window.current_fusion_method = lambda: "openfocus_b"
    window._mark_project_dirty = lambda: dirty_calls.append(1)
    window._undo_calls = undo_calls
    window._reload_calls = reload_calls
    window._dirty_calls = dirty_calls

    def _reload(initial_index=0):
        reload_calls.append(initial_index)
        thumbs = [QPixmap()] * len(window.image_filenames)
        manager.update_file_list(window.image_filenames, thumbs)
        if initial_index is not None and 0 <= initial_index < view.count():
            view.setCurrentRow(initial_index)
        return True

    window.transform_manager = SimpleNamespace(
        reset_roi_selection=lambda: None,
        invalidate_processing_results=lambda **_kw: None,
        reload_image_stack=_reload,
    )

    manager = SourceManager(window)
    window.source_manager = manager

    view.itemChanged.connect(manager.on_item_changed)
    view.batchCheckRequested.connect(manager.on_batch_check_requested)
    view.order_changed.connect(manager.apply_list_order)
    view.currentRowChanged.connect(manager.sync_slider_from_list)

    if with_icons:
        pm = QPixmap(24, 24)
        pm.fill(Qt.GlobalColor.darkGray)
        thumbs = [pm] * count
    else:
        thumbs = [QPixmap()] * count

    manager.update_file_list(names, thumbs)
    view.show()
    QApplication.processEvents()
    return window, manager, view


def test_plain_drag_downward_and_upward_selects_contiguous_range_without_reorder(qapp, monkeypatch):
    window, _sm, view = _make_source_setup(10)
    drag_calls = []
    monkeypatch.setattr(view, "startDrag", lambda *args: drag_calls.append(args))

    # Downward swipe from row 1 -> row 3 -> row 5: currentRowChanged and left preview
    # must follow the latest hovered row live during drag without duplicate emit on release.
    row_changes: list[int] = []
    view.currentRowChanged.connect(row_changes.append)
    p1 = _item_body_pos(view, 1)
    p3 = _item_body_pos(view, 3)
    p5 = _item_body_pos(view, 5)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, p1))
    assert row_changes == [1]
    assert window.stack_slider.value == 1
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p3))
    assert row_changes == [1, 3]
    assert window.stack_slider.value == 3
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p5))
    assert row_changes == [1, 3, 5]
    assert window.stack_slider.value == 5
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5]
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, p5, buttons=Qt.MouseButton.NoButton)
    )

    assert row_changes == [1, 3, 5]
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5]
    assert view.currentRow() == 5
    assert window.stack_slider.value == 5
    assert drag_calls == []

    # Upward swipe from row 6 -> row 2 also tracks hovered row live.
    p6 = _item_body_pos(view, 6)
    p2 = _item_body_pos(view, 2)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, p6))
    assert window.stack_slider.value == 6
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p2))
    assert view.currentRow() == 2
    assert window.stack_slider.value == 2
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, p2, buttons=Qt.MouseButton.NoButton)
    )

    assert sorted(view.row(i) for i in view.selectedItems()) == [2, 3, 4, 5, 6]
    assert view.currentRow() == 2
    assert drag_calls == []
    view.close()


def test_drag_from_empty_space_upward_selects_items(qapp):
    _window, _sm, view = _make_source_setup(4)
    view.resize(260, 400)
    QApplication.processEvents()

    empty_pos = QPoint(view.viewport().width() // 2, view.viewport().height() - 10)
    assert view.itemAt(empty_pos) is None

    # Click empty space clears selection; dragging upward into row 3 then row 1 selects [1, 2, 3].
    view.setCurrentRow(0)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, empty_pos))
    assert view.selectedItems() == []

    p3 = _item_body_pos(view, 3)
    p1 = _item_body_pos(view, 1)
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p3))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p1))
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, p1, buttons=Qt.MouseButton.NoButton)
    )

    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3]
    view.close()


def test_auto_scroll_timer_activates_outside_viewport_and_stops_on_release(qapp):
    _window, _sm, view = _make_source_setup(60)
    view.resize(260, 140)
    QApplication.processEvents()

    vbar = view.verticalScrollBar()
    assert vbar.maximum() > 0
    assert vbar.value() == 0

    p1 = _item_body_pos(view, 1)
    below = QPoint(p1.x(), view.viewport().rect().bottom() + 45)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, p1))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, below))

    assert view._auto_scroll_timer.isActive()
    # Drive two auto-scroll ticks directly for deterministic offscreen testing.
    view._on_auto_scroll()
    view._on_auto_scroll()
    assert vbar.value() > 0
    selected_after_down = sorted(view.row(i) for i in view.selectedItems())
    assert selected_after_down[0] == 1
    assert selected_after_down[-1] > 1

    # Dragging above top also keeps timer active and scrolls back up.
    before_up = vbar.value()
    above = QPoint(p1.x(), view.viewport().rect().top() - 45)
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, above))
    assert view._auto_scroll_timer.isActive()
    view._on_auto_scroll()
    assert vbar.value() < before_up

    # Release stops timer cleanly.
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, above, buttons=Qt.MouseButton.NoButton)
    )
    assert not view._auto_scroll_timer.isActive()
    assert not view._swipe_active
    view.close()


def test_standard_single_shift_ctrl_click_and_delete_shortcut(qapp, monkeypatch):
    window, manager, view = _make_source_setup(8)
    manager.bind_source_actions(view)
    QApplication.setActiveWindow(view)
    view.setFocus()
    qapp.processEvents()

    # Single click row 1.
    p1 = _item_body_pos(view, 1)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, p1))
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, p1, buttons=Qt.MouseButton.NoButton)
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [1]

    # Shift+Click row 4 -> contiguous range [1, 2, 3, 4].
    p4 = _item_body_pos(view, 4)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, p4)
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4]

    # Ctrl+Click row 2 without dragging -> toggles row 2 off, leaving [1, 3, 4].
    p2 = _item_body_pos(view, 2)
    view.mousePressEvent(
        _mouse_event(QEvent.Type.MouseButtonPress, p2, modifiers=Qt.KeyboardModifier.ControlModifier)
    )
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            p2,
            buttons=Qt.MouseButton.NoButton,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 3, 4]

    # Ctrl+Click row 6 without dragging -> toggles row 6 on -> [1, 3, 4, 6].
    p6 = _item_body_pos(view, 6)
    view.mousePressEvent(
        _mouse_event(QEvent.Type.MouseButtonPress, p6, modifiers=Qt.KeyboardModifier.ControlModifier)
    )
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            p6,
            buttons=Qt.MouseButton.NoButton,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 3, 4, 6]

    current_row = view.currentRow()
    ctrl = Qt.KeyboardModifier.ControlModifier
    QTest.keyClick(view, Qt.Key.Key_I, ctrl)
    assert manager._selected_source_rows() == {0, 2, 5, 7}
    assert view.currentRow() == current_row
    assert window.excluded_frames == set() and window._undo_calls == []

    QTest.keyClick(view, Qt.Key.Key_A, ctrl)
    assert sorted(view.row(i) for i in view.selectedItems()) == list(range(8))
    QTest.keyClick(view, Qt.Key.Key_I, ctrl)
    assert not view.selectedItems()
    QTest.keyClick(view, Qt.Key.Key_I, ctrl)
    assert manager._selected_source_rows() == set(range(8))

    # Right-click preserves multi-selection and triggers context menu policy.
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, _item_body_pos(view, 2)))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, _item_body_pos(view, 4)))
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            _item_body_pos(view, 4),
            buttons=Qt.MouseButton.NoButton,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [2, 3, 4]
    right_pos = _item_body_pos(view, 3)
    view.mousePressEvent(
        _mouse_event(
            QEvent.Type.MouseButtonPress,
            right_pos,
            button=Qt.MouseButton.RightButton,
            buttons=Qt.MouseButton.RightButton,
        )
    )
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            right_pos,
            button=Qt.MouseButton.RightButton,
            buttons=Qt.MouseButton.NoButton,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [2, 3, 4]

    # Drag-select [2, 3, 4] and trigger Delete shortcut (auto-confirm dialog).
    p2 = _item_body_pos(view, 2)
    p4 = _item_body_pos(view, 4)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, p2))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p4))
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, p4, buttons=Qt.MouseButton.NoButton)
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [2, 3, 4]

    monkeypatch.setattr(QMessageBox, 'exec', lambda _self: QMessageBox.StandardButton.Cancel)
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert len(window.raw_images) == 8 and window._undo_calls == []
    monkeypatch.setattr(QMessageBox, "exec", lambda _self: QMessageBox.StandardButton.Yes)
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert len(window.raw_images) == 5
    assert [os.path.basename(n) for n in window.image_filenames] == [
        "frame_0000.png",
        "frame_0001.png",
        "frame_0005.png",
        "frame_0006.png",
        "frame_0007.png",
    ]
    view.close()


def test_batch_checkbox_toggle_unselected_click_and_space_key(qapp):
    window, manager, view = _make_source_setup(8)
    emitted: list[tuple[list[int], Qt.CheckState]] = []
    view.batchCheckRequested.connect(lambda rows, state: emitted.append((rows, state)))

    # Swipe-select rows 1..5 (5 items).
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, _item_body_pos(view, 1)))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, _item_body_pos(view, 5)))
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            _item_body_pos(view, 5),
            buttons=Qt.MouseButton.NoButton,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5]

    # Click checkbox of row 3 (inside the 5-item selection) -> unchecks ALL 5 in 1 undo step.
    cb3 = _item_checkbox_pos(view, 3)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, cb3))
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, cb3, buttons=Qt.MouseButton.NoButton)
    )

    assert emitted[-1] == ([1, 2, 3, 4, 5], Qt.CheckState.Unchecked)
    assert window.excluded_frames == {1, 2, 3, 4, 5}
    assert len(window._undo_calls) == 1
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5]
    for r in range(8):
        expected = Qt.CheckState.Unchecked if r in {1, 2, 3, 4, 5} else Qt.CheckState.Checked
        assert view.item(r).checkState() == expected
        assert view.item(r).font().strikeOut() == (r in {1, 2, 3, 4, 5})

    # Click checkbox of row 3 again -> re-checks ALL 5 in 1 undo step, keeps selection.
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, cb3))
    view.mouseReleaseEvent(
        _mouse_event(QEvent.Type.MouseButtonRelease, cb3, buttons=Qt.MouseButton.NoButton)
    )
    assert emitted[-1] == ([1, 2, 3, 4, 5], Qt.CheckState.Checked)
    assert window.excluded_frames == set()
    assert len(window._undo_calls) == 2
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5]

    # Press Space with 5 items selected -> unchecks ALL 5 and preserves selection.
    view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    assert emitted[-1] == ([1, 2, 3, 4, 5], Qt.CheckState.Unchecked)
    assert window.excluded_frames == {1, 2, 3, 4, 5}
    assert len(window._undo_calls) == 3
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5]

    # No-op set_rows_checked skips push_undo.
    manager.set_rows_checked([1, 2, 3, 4, 5], False)
    assert len(window._undo_calls) == 3

    # Click checkbox of UNSELECTED row 7 -> toggles ONLY row 7.
    cb7 = _item_checkbox_pos(view, 7)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cb7)
    assert window.excluded_frames == {1, 2, 3, 4, 5, 7}
    assert len(window._undo_calls) == 4
    view.close()


def test_checkbox_release_outside_cancels_batch_edit_and_double_click_toggles_cleanly(qapp):
    window, manager, view = _make_source_setup(8, with_icons=True)
    try:
        view.scrollToTop()
        QTest.mouseClick(
            view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            _item_body_pos(view, 1),
        )
        QTest.mouseClick(
            view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
            _item_body_pos(view, 3),
        )
        assert manager._selected_source_rows() == {1, 2, 3}

        # Pressing a multi-selected checkbox then releasing outside cancels silently.
        cb2 = _item_checkbox_pos(view, 2)
        away = QPoint(cb2.x() + 70, cb2.y())
        undo_before = len(window._undo_calls)
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cb2)
        QTest.mouseMove(view.viewport(), away)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, away)
        assert window.excluded_frames == set()
        assert len(window._undo_calls) == undo_before
        assert manager._selected_source_rows() == {1, 2, 3}

        # Rapid double-click (Press -> Release -> DblClick -> Release) toggles all 3 off then back on.
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cb2)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cb2)
        assert window.excluded_frames == {1, 2, 3}
        assert len(window._undo_calls) == undo_before + 1
        assert manager._selected_source_rows() == {1, 2, 3}

        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cb2)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, cb2)
        assert window.excluded_frames == set()
        assert len(window._undo_calls) == undo_before + 2
        assert manager._selected_source_rows() == {1, 2, 3}
    finally:
        view.close()
        window.close()


def test_checkbox_press_cancelled_when_stack_replaced_by_undo(control_window):
    window = control_window
    view = window.file_list
    manager = window.source_manager
    view.setMinimumHeight(230)
    QApplication.setActiveWindow(window)

    def replace_stack(prefix: str) -> list[str]:
        names = [f"{prefix}-{row}.png" for row in range(6)]
        frames = [np.full((16, 16, 3), row, dtype=np.uint8) for row in range(6)]
        window.raw_images = frames
        window.base_images = list(frames)
        window.image_filenames = names
        window.image_source_paths = [""] * len(names)
        window.image_source_exifs = [b""] * len(names)
        window.image_icc_profiles = [b""] * len(names)
        window.excluded_frames = set()
        assert window.transform_manager.reload_image_stack(initial_index=0)
        QApplication.processEvents()
        view.scrollToTop()
        return names

    restored = replace_stack("restored")
    window.push_undo()
    replace_stack("current")

    viewport = view.viewport()
    left = Qt.MouseButton.LeftButton
    no_mod = Qt.KeyboardModifier.NoModifier
    QTest.mouseClick(viewport, left, no_mod, _item_body_pos(view, 1))
    QTest.mouseClick(viewport, left, Qt.KeyboardModifier.ShiftModifier, _item_body_pos(view, 3))
    assert manager._selected_source_rows() == {1, 2, 3}

    press = _item_checkbox_pos(view, 2)
    QTest.mousePress(viewport, left, no_mod, press)
    assert window.excluded_frames == set()

    # Trigger Ctrl+Z undo while checkbox is still held -> swaps stack & clears pending gesture.
    QTest.keyClick(view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.image_filenames == restored
    assert window.excluded_frames == set()
    assert window._undo_stack == []

    # Releasing at the exact same coordinates must NOT exclude rows in the restored stack.
    QTest.mouseRelease(viewport, left, no_mod, press)
    assert window.excluded_frames == set()
    assert window._undo_stack == []


def test_ctrl_drag_initiates_internal_reorder_and_restores_drag_disabled_state(qapp, monkeypatch):
    window, manager, view = _make_source_setup(6)

    # Pre-select rows [1, 2] to ensure Ctrl+Drag on row 2 preserves multi-row selection.
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, _item_body_pos(view, 1)))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, _item_body_pos(view, 2)))
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            _item_body_pos(view, 2),
            buttons=Qt.MouseButton.NoButton,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2]

    observed_during_drag: list[tuple] = []

    def fake_start_drag(actions):
        observed_during_drag.append(
            (
                actions,
                view.dragDropMode(),
                view.dragEnabled(),
                view.acceptDrops(),
                sorted(view.row(i) for i in view.selectedItems()),
            )
        )

    monkeypatch.setattr(view, "startDrag", fake_start_drag)

    p2 = _item_body_pos(view, 2)
    moved = QPoint(p2.x(), p2.y() + max(QApplication.startDragDistance() + 8, 20))
    view.mousePressEvent(
        _mouse_event(QEvent.Type.MouseButtonPress, p2, modifiers=Qt.KeyboardModifier.ControlModifier)
    )
    view.mouseMoveEvent(
        _mouse_event(QEvent.Type.MouseMove, moved, modifiers=Qt.KeyboardModifier.ControlModifier)
    )
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            moved,
            buttons=Qt.MouseButton.NoButton,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
    )

    assert len(observed_during_drag) == 1
    actions, mode, drag_en, accept_drops, sel = observed_during_drag[0]
    assert actions == Qt.DropAction.MoveAction
    assert mode == QAbstractItemView.DragDropMode.InternalMove
    assert drag_en is True
    assert accept_drops is True
    assert sel == [1, 2]

    # Cleanly restored after drag finishes!
    assert view.dragDropMode() == QAbstractItemView.DragDropMode.NoDragDrop
    assert view.dragEnabled() is False
    assert view.acceptDrops() is False

    # Even if startDrag raises, finally restores drag-disabled state cleanly.
    monkeypatch.setattr(view, "startDrag", lambda _actions: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        view.mousePressEvent(
            _mouse_event(QEvent.Type.MouseButtonPress, p2, modifiers=Qt.KeyboardModifier.ControlModifier)
        )
        view.mouseMoveEvent(
            _mouse_event(QEvent.Type.MouseMove, moved, modifiers=Qt.KeyboardModifier.ControlModifier)
        )
    assert view.dragDropMode() == QAbstractItemView.DragDropMode.NoDragDrop
    assert view.dragEnabled() is False
    assert view.acceptDrops() is False
    assert view._internal_reordering is False

    # Subsequent plain drag still swipe-selects without invoking startDrag.
    monkeypatch.setattr(view, "startDrag", lambda _actions: (_ for _ in ()).throw(AssertionError("unexpected drag")))
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, _item_body_pos(view, 0)))
    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, _item_body_pos(view, 3)))
    view.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            _item_body_pos(view, 3),
            buttons=Qt.MouseButton.NoButton,
        )
    )
    assert sorted(view.row(i) for i in view.selectedItems()) == [0, 1, 2, 3]

    # Verify apply_list_order remaps all per-frame arrays including image_source_exifs.
    window.excluded_frames = {1}
    window.exposure_reference_index = 4
    moved_item = view.takeItem(4)
    view.insertItem(0, moved_item)  # New order: [4, 0, 1, 2, 3, 5]
    view.order_changed.emit()

    assert window.image_filenames == [
        "frame_0004.png",
        "frame_0000.png",
        "frame_0001.png",
        "frame_0002.png",
        "frame_0003.png",
        "frame_0005.png",
    ]
    assert window.image_source_paths[0] == "/stack/frame_0004.png"
    assert window.image_source_exifs[0] == b"exif-4"
    assert window.image_icc_profiles[0] == b"icc-4"
    assert int(window.raw_images[0][0, 0, 0]) == 4
    assert window.excluded_frames == {2}  # old row 1 shifted to row 2
    assert window.exposure_reference_index == 0  # old row 4 moved to row 0
    view.close()


def test_right_panel_wires_source_list_and_all_12_locale_hints(qapp):
    from locales import trans
    from locales.context_help_i18n import CONTEXT_HELP_TRANSLATIONS
    from ui.right_panel import create_right_panel
    from widgets.source_list import SourceListWidget

    all_langs = ("en", "zh", "ja", "ko", "de", "fr", "es", "it", "nl", "pl", "pt", "ru")
    prev_lang = trans.current_lang
    try:
        for lang in all_langs:
            trans.set_language(lang)
            hint = trans.t("source_list_interaction_hint")
            assert hint and hint != "source_list_interaction_hint", f"Missing hint for {lang}"
        for lang in ("en", "zh"):
            pack = CONTEXT_HELP_TRANSLATIONS[lang]
            combined = " ".join(
                value for key, value in pack.items() if "source_list" in key
            )
            assert "Ctrl" in combined
        trans.set_language("en")
        parts = create_right_panel()
        assert isinstance(parts.file_list, SourceListWidget)
        assert parts.file_list.dragDropMode() == QAbstractItemView.DragDropMode.NoDragDrop
        assert parts.file_list.toolTip() == trans.t("source_list_interaction_hint")
        assert parts.source_images_label.toolTip() == trans.t("source_list_interaction_hint")
        parts.widget.close()
    finally:
        trans.set_language(prev_lang)


def test_combined_source_tooltip_survives_stack_load_and_language_switch(control_window):
    from locales import trans

    window = control_window
    prev_lang = trans.current_lang
    try:
        names = ["a.png", "b.png", "c.png"]
        window.raw_images = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in names]
        window.base_images = list(window.raw_images)
        window.image_filenames = list(names)
        window.excluded_frames = set()
        window.source_manager.update_file_list(names, [QPixmap()] * len(names))

        for lang in ("en", "zh", "de"):
            trans.set_language(lang)
            window.update_ui_text()
            expected_hint = trans.t("source_list_interaction_hint")
            expected_include = trans.t("source_include_all")
            expected_exclude = trans.t("source_exclude_all")
            expected_review = trans.t("stack_review_action")
            for text in (
                window.file_list.toolTip(),
                window.source_images_label.toolTip(),
                window.file_list.accessibleDescription(),
            ):
                assert expected_hint in text
                assert expected_include in text
                assert expected_exclude in text
                assert expected_review in text
                assert trans.t('source_invert_selection') in text
                assert trans.t('source_remove_selected') in text
            # Re-running refresh_review_text (triggered on stack load / check changes)
            # must preserve both the interaction hint and shortcut lines.
            window.source_manager.refresh_review_text()
            assert expected_hint in window.file_list.toolTip()
            assert expected_include in window.file_list.toolTip()
    finally:
        trans.set_language(prev_lang)
        window.update_ui_text()


def test_source_stepping_follows_checked_visible_rows(qapp, control_window):
    import numpy as np
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtWidgets import QLineEdit
    from controllers.source_manager import LoadOptions

    window = control_window
    frames = [np.full((160, 240, 3), row * 30, np.uint8) for row in range(7)]
    names = [f"frame{row}.tif" for row in range(len(frames))]
    window.image_loader.image_paths = names
    window.source_manager._apply_load_options(LoadOptions(1.0, names, frames, frames))
    view, slider, canvas = window.file_list, window.stack_slider, window.lbl_source_img
    for row in (1, 4):
        view.item(row).setCheckState(Qt.CheckState.Unchecked)
    view.item(3).setHidden(True)
    window.activateWindow()

    def focus(widget):
        widget.setFocus()
        qapp.processEvents()
        assert widget.hasFocus()

    def wheel(widget, delta):
        pos = widget.rect().center()
        qapp.sendEvent(widget, QWheelEvent(
            QPointF(pos), QPointF(widget.mapToGlobal(pos)), QPoint(), QPoint(0, delta),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False))

    def at(row, position):
        assert window.current_display_index == view.currentRow() == row
        assert slider.value() == position

    focus(view)
    QTest.keyClick(view, Qt.Key.Key_Down)
    at(2, 1)
    QTest.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert window.current_display_index == 2
    wheel(view.viewport(), -60)
    at(2, 1)
    wheel(view.viewport(), -60)
    at(5, 3)
    wheel(view.viewport(), -480)
    at(6, 4)
    focus(slider)
    for _ in range(8):
        QTest.keyClick(slider, Qt.Key.Key_Left)
    at(0, 0)
    for _ in range(8):
        wheel(slider, -120)
    at(6, 4)
    for _ in range(8):
        wheel(slider, 120)
    at(0, 0)

    zoom_before = canvas.view_zoom_state()[0]
    wheel(canvas, 120)
    assert canvas.view_zoom_state()[0] > zoom_before
    at(0, 0)

    editor = QLineEdit(window)
    editor.show()
    focus(editor)
    editor.setText("abc")
    QTest.keyClick(editor, Qt.Key.Key_Left)
    assert editor.cursorPosition() == 2
    wheel(slider, -120)
    wheel(view.viewport(), -120)
    at(0, 0)
    editor.hide()

    focus(view)
    QTest.keyClick(view, Qt.Key.Key_Space)
    assert view.item(0).checkState() == Qt.CheckState.Unchecked
    for row in (2, 3, 5, 6):
        view.item(row).setCheckState(Qt.CheckState.Unchecked)
    assert not slider.isEnabled()
    QTest.keyClick(view, Qt.Key.Key_Down)
    wheel(view.viewport(), -120)
    assert window.current_display_index == -1

    view.item(0).setCheckState(Qt.CheckState.Checked)
    view.item(5).setCheckState(Qt.CheckState.Checked)
    view.insertItem(0, view.takeItem(5))
    window.source_manager.apply_list_order()
    focus(view)
    QTest.keyClick(view, Qt.Key.Key_Up)
    at(0, 0)
    assert window.image_filenames[window.current_display_index] == names[5]
    QTest.keyClick(view, Qt.Key.Key_Down)
    at(1, 1)
    assert window.image_filenames[window.current_display_index] == names[0]


def test_delete_respects_source_list_focus_with_canvas_roi(qapp, control_window, monkeypatch):
    window = control_window
    view = window.file_list
    canvas = window.lbl_source_img
    names = ['a.png', 'b.png', 'c.png']
    window.raw_images = [np.full((64, 96, 3), i, dtype=np.uint8) for i in range(len(names))]
    window.base_images = list(window.raw_images)
    window.image_filenames = names
    window.image_source_paths = [''] * len(names)
    assert window.transform_manager.reload_image_stack(initial_index=0)
    canvas.roi_mode = True
    roi = QRectF(8, 8, 32, 24)
    canvas.set_roi_rect(roi)
    confirmations = []

    def cancel_delete(box):
        confirmations.append(box.text())
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, 'exec', cancel_delete)
    QApplication.setActiveWindow(window)
    view.setFocus()
    qapp.processEvents()
    QTest.mouseMove(canvas, canvas.rect().center())
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert len(confirmations) == 1 and canvas.get_roi_rect() == roi

    canvas.setFocus()
    qapp.processEvents()
    QTest.keyClick(canvas, Qt.Key.Key_Delete)
    assert len(confirmations) == 1 and canvas.get_roi_rect() is None
    assert window.image_filenames == names


def test_real_window_1000_frames_swipe_select_and_batch_check_performance(control_window):
    """Benchmark swipe-selecting 500 rows and batch-toggling 500 rows in a real OpenFocus window."""
    window = control_window
    view = window.file_list
    manager = window.source_manager

    count = 1000
    names = [f"frame_{i:04d}.png" for i in range(count)]
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    window.raw_images = [frame] * count
    window.base_images = [frame] * count
    window.stack_images = [None] * count
    window.image_filenames = list(names)
    window.image_source_paths = [f"/stack/{n}" for n in names]
    window.image_source_exifs = [b""] * count
    window.image_icc_profiles = [b""] * count
    window.excluded_frames = set()
    window.current_display_index = 0
    thumbnail = QPixmap(16, 16)
    thumbnail.fill(Qt.GlobalColor.darkGray)
    manager.update_file_list(names, [thumbnail] * count)
    # Mirror a real loaded stack: startup now defers heavy codec/scalebar imports
    # off GUI init, so warm the modules a real stack load imports before timing
    # the 500-row batch toggle itself.
    import controllers.transform_manager  # noqa: F401
    import core.color_management  # noqa: F401
    import core.image_loader  # noqa: F401
    import core.source_frames  # noqa: F401
    import ui.qt_image_utils  # noqa: F401
    import ui.source_preview_workers  # noqa: F401
    import utils.image_utils  # noqa: F401
    import utils.scalebar  # noqa: F401
    QApplication.processEvents()

    row_changes: list[int] = []
    view.currentRowChanged.connect(row_changes.append)
    try:
        # 1. Swipe-select 500 contiguous rows [100..599] (499 incremental moves + release).
        tracemalloc.start()
        t0 = time.perf_counter()
        view._swipe_active = True
        view._swipe_anchor = 100
        view._swipe_last_row = 100
        view._select_single_row(100)
        for row in range(101, 600):
            view._swipe_last_row = row
            view._select_contiguous_range(100, row)
        view.mouseReleaseEvent(
            _mouse_event(
                QEvent.Type.MouseButtonRelease,
                QPoint(10, 10),
                buttons=Qt.MouseButton.NoButton,
            )
        )
        swipe_ms = (time.perf_counter() - t0) * 1000.0
        _, swipe_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    finally:
        view.currentRowChanged.disconnect(row_changes.append)

    selected = manager._selected_source_rows()
    assert len(selected) == 500
    assert min(selected) == 100 and max(selected) == 599
    # Only anchor press (100) and final release (599) trigger currentRowChanged.
    assert row_changes == [100, 599]
    assert view.currentRow() == 599
    assert swipe_ms < 500.0

    # 2. Batch-uncheck all 500 selected rows in a single undo step.
    undo_before = len(window._undo_stack)
    tracemalloc.start()
    t1 = time.perf_counter()
    view._trigger_batch_check(sorted(selected), Qt.CheckState.Unchecked)
    batch_ms = (time.perf_counter() - t1) * 1000.0
    _, batch_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(window.excluded_frames) == 500
    assert len(window._undo_stack) == undo_before + 1
    assert manager._selected_source_rows() == selected
    assert batch_ms < 250.0

    print(
        f"[REAL WINDOW BENCH 1000 frames / 500 selected] "
        f"swipe_500={swipe_ms:.2f}ms ({swipe_ms / 499:.3f}ms/step, peak={swipe_peak / 1024:.1f}KiB), "
        f"batch_toggle_500={batch_ms:.2f}ms (peak={batch_peak / 1024:.1f}KiB)"
    )


def test_ctrl_wheel_resizes_source_list_thumbnails_and_persists(qapp, tmp_path, monkeypatch, control_window):
    from PyQt6.QtCore import QPointF, QSettings
    from PyQt6.QtGui import QWheelEvent
    from ui.right_panel import create_right_panel
    from utils import settings_store
    from widgets.source_list import SourceListWidget

    ini_path = str(tmp_path / "thumb_size.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)

    window = control_window
    view = window.file_list
    assert isinstance(view, SourceListWidget)

    # Distinctly striped frames so upgraded high-res thumbnails show crisp detail
    frames = []
    for i in range(40):
        img = np.full((192, 192, 3), 20, dtype=np.uint8)
        img[:, 0::6] = (20, 40, min(255, 60 + i * 5))
        frames.append(img)
    window.raw_images = frames
    window.base_images = list(frames)
    window.image_filenames = [f"f_{i:03d}.png" for i in range(len(frames))]
    window.excluded_frames = set()
    assert window.transform_manager.reload_image_stack()
    view.resize(260, 220)
    view.set_thumbnail_size(40)
    QApplication.processEvents()

    vp = view.viewport()
    center = vp.rect().center()

    def send_wheel(delta_y: int, modifiers: Qt.KeyboardModifier):
        ev = QWheelEvent(
            QPointF(center), QPointF(vp.mapToGlobal(center)),
            QPoint(), QPoint(0, delta_y),
            Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False,
        )
        view.wheelEvent(ev)
        QApplication.processEvents()

    # Plain wheel does NOT resize thumbnails
    send_wheel(120, Qt.KeyboardModifier.NoModifier)
    assert view.iconSize() == QSize(40, 40)

    # Ctrl + Wheel Up enlarges thumbnails step by step up to max (160)
    send_wheel(120, Qt.KeyboardModifier.ControlModifier)
    assert view.iconSize() == QSize(48, 48)
    send_wheel(600, Qt.KeyboardModifier.ControlModifier)
    assert view.iconSize() == QSize(88, 88)
    assert settings_store.get_source_list_thumb_size() == 88

    # Visible icons upgrade crisply to >= 88px while far offscreen items are skipped
    window._refresh_visible_source_thumbnails()
    upgraded_pm = view.item(0).icon().pixmap(QSize(88, 88))
    assert upgraded_pm.width() >= 88
    assert 0 in window._source_icon_resolutions
    assert 39 not in window._source_icon_resolutions

    # Clamp at max (160) and min (24) via Ctrl+Wheel Up / Down
    send_wheel(2400, Qt.KeyboardModifier.ControlModifier)
    assert view.iconSize() == QSize(SourceListWidget.THUMB_SIZE_MAX, SourceListWidget.THUMB_SIZE_MAX)
    send_wheel(-3600, Qt.KeyboardModifier.ControlModifier)
    assert view.iconSize() == QSize(SourceListWidget.THUMB_SIZE_MIN, SourceListWidget.THUMB_SIZE_MIN)

    # Persist custom size (72) and verify new panel restores it
    view.set_thumbnail_size(72)
    assert settings_store.get_source_list_thumb_size() == 72
    reopened = create_right_panel()
    try:
        assert reopened.file_list.iconSize() == QSize(72, 72)
    finally:
        reopened.widget.close()
        reopened.widget.deleteLater()
        if (timer := getattr(window, "_source_thumb_refresh_timer", None)) is not None:
            timer.stop()
        QApplication.processEvents()


def test_swipe_multi_select_updates_left_source_canvas_live(qapp, control_window):
    window = control_window
    view = window.file_list
    frames = [np.full((48, 64, 3), (0, 0, min(255, 25 + i * 25)), dtype=np.uint8) for i in range(8)]
    window.raw_images = frames
    window.base_images = list(frames)
    window.image_filenames = [f"live_{i:02d}.png" for i in range(len(frames))]
    window.excluded_frames = set()
    assert window.transform_manager.reload_image_stack()
    view.set_thumbnail_size(32)
    view.resize(260, 320)
    window.show()
    QApplication.processEvents()

    p1 = _item_body_pos(view, 1)
    p4 = _item_body_pos(view, 4)
    p6 = _item_body_pos(view, 6)
    view.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, p1))
    QApplication.processEvents()
    assert window.current_display_index == 1
    assert abs(window.lbl_source_img._base_pixmap.toImage().pixelColor(10, 10).red() - 50) <= 2

    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p4))
    QApplication.processEvents()
    assert window.current_display_index == 4
    assert abs(window.lbl_source_img._base_pixmap.toImage().pixelColor(10, 10).red() - 125) <= 2
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4]

    view.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, p6))
    QApplication.processEvents()
    assert window.current_display_index == 6
    assert abs(window.lbl_source_img._base_pixmap.toImage().pixelColor(10, 10).red() - 175) <= 2
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5, 6]

    view.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, p6, buttons=Qt.MouseButton.NoButton))
    QApplication.processEvents()
    assert window.current_display_index == 6
    assert sorted(view.row(i) for i in view.selectedItems()) == [1, 2, 3, 4, 5, 6]
