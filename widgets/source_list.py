"""Source stack list widget with swipe multi-selection, batch checkbox toggle, and Ctrl+Drag reorder."""
from __future__ import annotations

from PyQt6.QtCore import (
    QItemSelection,
    QItemSelectionModel,
    QPersistentModelIndex,
    QPoint,
    QRect,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QFocusEvent, QHideEvent, QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyleOptionViewItem,
    QWidget,
)


class SourceListWidget(QListWidget):
    """QListWidget tailored for high-frequency source-frame triage.

    Interaction model:
    - Plain left-button drag (no modifier): contiguous swipe multi-selection
      with smooth edge auto-scrolling. Does not trigger drag-drop reorder.
    - Clicking the checkbox indicator of an item inside a multi-selection
      (or pressing ``Space`` with multiple rows selected): batch-toggles all
      selected rows together while preserving the multi-selection.
    - ``Ctrl`` + left-button click (or ``Cmd`` on macOS, i.e. Qt's
      ``ControlModifier``): individual toggle when released before the drag
      threshold; internal row reorder (``InternalMove``) once moved past
      ``QApplication.startDragDistance()``.
    """

    order_changed = pyqtSignal()
    batchCheckRequested = pyqtSignal(list, Qt.CheckState)

    _AUTO_SCROLL_INTERVAL_MS = 35

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)

        self._swipe_active = False
        self._swipe_anchor: int | None = None
        self._swipe_last_row = -1
        self._swipe_last_pos: QPoint | None = None

        self._auto_scroll_timer = QTimer(self)
        self._auto_scroll_timer.setInterval(self._AUTO_SCROLL_INTERVAL_MS)
        self._auto_scroll_timer.timeout.connect(self._on_auto_scroll)

        self._pending_batch_check: (
            tuple[QPersistentModelIndex, list[QPersistentModelIndex], Qt.CheckState] | None
        ) = None

        self._ctrl_press_pos: QPoint | None = None
        self._ctrl_press_row = -1
        self._ctrl_drag_started = False
        self._internal_reordering = False

        model = self.model()
        if model is not None:
            model.modelReset.connect(self._cancel_pending_gestures)
            model.rowsRemoved.connect(self._cancel_pending_gestures)
            model.rowsInserted.connect(self._cancel_pending_gestures)

    def _cancel_pending_gestures(self, *_args: object) -> None:
        if self._internal_reordering:
            return
        self._stop_swipe()
        self._pending_batch_check = None
        self._clear_ctrl_press()

    def clear(self) -> None:
        self._cancel_pending_gestures()
        super().clear()

    # ------------------------------------------------------------------
    # Hit-testing & selection helpers
    # ------------------------------------------------------------------
    def _selected_rows(self) -> list[int]:
        sel_model = self.selectionModel()
        if sel_model is None:
            return []
        return sorted({idx.row() for idx in sel_model.selectedIndexes() if idx.isValid()})

    def checkbox_rect(self, item: QListWidgetItem | None) -> QRect:
        """Return the viewport-coordinate rectangle of *item*'s checkbox indicator."""
        if item is None or not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
            return QRect()
        item_rect = self.visualItemRect(item)
        if not item_rect.isValid():
            return QRect()
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        option.rect = item_rect
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        option.checkState = item.checkState()
        if not item.icon().isNull():
            option.features |= QStyleOptionViewItem.ViewItemFeature.HasDecoration
            option.icon = item.icon()
            option.decorationSize = self.iconSize()
        text = item.text()
        if text:
            option.features |= QStyleOptionViewItem.ViewItemFeature.HasDisplay
            option.text = text
        style = self.style()
        if style is None:
            return QRect()
        return style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self
        )

    def _is_on_checkbox(self, item: QListWidgetItem | None, pos: QPoint) -> bool:
        rect = self.checkbox_rect(item)
        return rect.isValid() and rect.contains(pos)

    def _trigger_batch_check(self, rows: list[int], target_state: Qt.CheckState) -> None:
        if not rows:
            return
        pause_updates = self.updatesEnabled()
        if pause_updates:
            self.setUpdatesEnabled(False)
        model = self.model()
        blocked = self.blockSignals(True)
        model_blocked = model.blockSignals(True) if model is not None else False
        first_changed = -1
        last_changed = -1
        try:
            for row in rows:
                item = self.item(row)
                if item is not None and item.checkState() != target_state:
                    item.setCheckState(target_state)
                    if first_changed < 0:
                        first_changed = row
                    last_changed = row
        finally:
            if model is not None:
                model.blockSignals(model_blocked)
                if first_changed >= 0:
                    top_idx = model.index(first_changed, 0)
                    bot_idx = model.index(last_changed, 0)
                    if top_idx.isValid() and bot_idx.isValid():
                        model.dataChanged.emit(
                            top_idx,
                            bot_idx,
                            [int(Qt.ItemDataRole.CheckStateRole)],
                        )
            self.blockSignals(blocked)
            if pause_updates:
                self.setUpdatesEnabled(True)
        self.batchCheckRequested.emit(list(rows), target_state)

    def _select_single_row(self, row: int) -> None:
        model = self.model()
        sel_model = self.selectionModel()
        if model is None or sel_model is None:
            return
        index = model.index(row, 0)
        if not index.isValid():
            return
        sel_model.setCurrentIndex(
            index,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )

    def _select_contiguous_range(self, anchor: int, target: int) -> None:
        model = self.model()
        sel_model = self.selectionModel()
        if model is None or sel_model is None:
            return
        lo, hi = (anchor, target) if anchor <= target else (target, anchor)
        top_idx = model.index(lo, 0)
        bot_idx = model.index(hi, 0)
        if not top_idx.isValid() or not bot_idx.isValid():
            return
        # Update only the selection range during swipe; defer moving the current
        # row until mouse release so expensive frame preview/slider updates run once.
        selection = QItemSelection(top_idx, bot_idx)
        sel_model.select(
            selection,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )

    def _row_at_y(self, y: int) -> int:
        count = self.count()
        if count <= 0:
            return -1
        vp = self.viewport()
        if vp is None:
            return -1
        vp_rect = vp.rect()
        if vp_rect.isEmpty():
            return -1
        x = max(vp_rect.left() + 1, min(vp_rect.right() - 1, vp_rect.center().x()))
        if y < vp_rect.top():
            item = self.itemAt(QPoint(x, vp_rect.top() + 1))
            return self.row(item) if item is not None else 0
        if y > vp_rect.bottom():
            item = self.itemAt(QPoint(x, vp_rect.bottom() - 1))
            return self.row(item) if item is not None else count - 1
        item = self.itemAt(QPoint(x, y))
        if item is not None:
            return self.row(item)
        # Pointer moved into trailing empty space below the last item while swiping.
        if self._swipe_anchor is not None:
            return count - 1
        return -1

    def _update_swipe_selection(self, pos: QPoint) -> None:
        hovered_row = self._row_at_y(pos.y())
        if hovered_row < 0:
            return
        if self._swipe_anchor is None:
            self._swipe_anchor = hovered_row
        if hovered_row != self._swipe_last_row:
            self._swipe_last_row = hovered_row
            self._select_contiguous_range(self._swipe_anchor, hovered_row)

    def _update_auto_scroll_state(self, pos: QPoint) -> None:
        vp = self.viewport()
        if vp is None:
            return
        vp_rect = vp.rect()
        outside = pos.y() < vp_rect.top() or pos.y() > vp_rect.bottom()
        if outside:
            if not self._auto_scroll_timer.isActive():
                self._auto_scroll_timer.start()
        elif self._auto_scroll_timer.isActive():
            self._auto_scroll_timer.stop()

    def _on_auto_scroll(self) -> None:
        if not self._swipe_active or self._swipe_last_pos is None:
            self._auto_scroll_timer.stop()
            return
        vp = self.viewport()
        vbar = self.verticalScrollBar()
        if vp is None or vbar is None:
            self._auto_scroll_timer.stop()
            return
        vp_rect = vp.rect()
        y = self._swipe_last_pos.y()
        step_base = max(1, vbar.singleStep())
        if y < vp_rect.top():
            dist = vp_rect.top() - y
            delta = step_base * max(1, min(5, 1 + dist // 30))
            vbar.setValue(max(vbar.minimum(), vbar.value() - delta))
        elif y > vp_rect.bottom():
            dist = y - vp_rect.bottom()
            delta = step_base * max(1, min(5, 1 + dist // 30))
            vbar.setValue(min(vbar.maximum(), vbar.value() + delta))
        else:
            self._auto_scroll_timer.stop()
            return
        self._update_swipe_selection(self._swipe_last_pos)

    def _stop_swipe(self) -> None:
        self._swipe_active = False
        self._swipe_anchor = None
        self._swipe_last_row = -1
        self._swipe_last_pos = None
        if self._auto_scroll_timer.isActive():
            self._auto_scroll_timer.stop()

    def _clear_ctrl_press(self) -> None:
        self._ctrl_press_pos = None
        self._ctrl_press_row = -1
        self._ctrl_drag_started = False

    def _run_internal_reorder_drag(self) -> None:
        prev_mode = self.dragDropMode()
        prev_drag = self.dragEnabled()
        prev_drop = self.acceptDrops()
        prev_indicator = self.showDropIndicator()
        self._internal_reordering = True
        try:
            self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
            self.setDragEnabled(True)
            self.setAcceptDrops(True)
            self.setDropIndicatorShown(True)
            self.setDefaultDropAction(Qt.DropAction.MoveAction)
            self.startDrag(Qt.DropAction.MoveAction)
        finally:
            self._internal_reordering = False
            self.setDragEnabled(prev_drag)
            self.setAcceptDrops(prev_drop)
            self.setDropIndicatorShown(prev_indicator)
            self.setDragDropMode(prev_mode)
            self._clear_ctrl_press()

    # ------------------------------------------------------------------
    # Input & drag-drop event overrides
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if event is None or event.button() != Qt.MouseButton.LeftButton:
            self._pending_batch_check = None
            super().mousePressEvent(event)
            return

        pos = event.position().toPoint()
        mods = event.modifiers()
        item = self.itemAt(pos)
        has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        # Shift+Click / Ctrl+Shift+Click: delegate to Qt's native ExtendedSelection.
        if has_shift:
            self._stop_swipe()
            self._clear_ctrl_press()
            self._pending_batch_check = None
            super().mousePressEvent(event)
            return

        # Ctrl+Click / Ctrl+Drag (Cmd on macOS): defer selection toggle until
        # release so dragging past startDragDistance reorders the selection.
        if has_ctrl:
            self._stop_swipe()
            self._pending_batch_check = None
            if item is None or self._is_on_checkbox(item, pos):
                self._clear_ctrl_press()
                super().mousePressEvent(event)
                return
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._ctrl_press_pos = pos
            self._ctrl_press_row = self.row(item)
            self._ctrl_drag_started = False
            event.accept()
            return

        self._clear_ctrl_press()

        # Plain LeftButton click on a checkbox indicator: defer multi-selection
        # batch toggle until release over the same row's checkbox indicator.
        if item is not None and self._is_on_checkbox(item, pos):
            self._stop_swipe()
            selected_rows = self._selected_rows()
            if item.isSelected() and len(selected_rows) > 1:
                target_state = (
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
                model = self.model()
                anchor_idx = self.indexFromItem(item)
                if model is not None and anchor_idx.isValid():
                    anchor_pidx = QPersistentModelIndex(anchor_idx)
                    selected_pidxs = [
                        QPersistentModelIndex(model.index(r, 0)) for r in selected_rows
                    ]
                    if anchor_pidx.isValid() and all(p.isValid() for p in selected_pidxs):
                        self._pending_batch_check = (anchor_pidx, selected_pidxs, target_state)
                        self.setFocus(Qt.FocusReason.MouseFocusReason)
                        event.accept()
                        return
                self._pending_batch_check = None
                event.accept()
                return
            self._pending_batch_check = None
            super().mousePressEvent(event)
            return

        # Plain LeftButton on an item body or empty space: start swipe multi-select.
        self._pending_batch_check = None
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self.count() == 0:
            super().mousePressEvent(event)
            return

        if item is not None:
            row = self.row(item)
            self._swipe_active = True
            self._swipe_anchor = row
            self._swipe_last_row = row
            self._swipe_last_pos = pos
            self._select_single_row(row)
        else:
            sel_model = self.selectionModel()
            if sel_model is not None:
                sel_model.clearSelection()
            self._swipe_active = True
            self._swipe_anchor = None
            self._swipe_last_row = -1
            self._swipe_last_pos = pos
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if (
            event is not None
            and event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            pos = event.position().toPoint()
            item = self.itemAt(pos)
            if (
                item is not None
                and self._is_on_checkbox(item, pos)
                and item.isSelected()
                and len(self._selected_rows()) > 1
            ):
                self.mousePressEvent(event)
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if event is None:
            super().mouseMoveEvent(event)
            return

        if self._pending_batch_check is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._pending_batch_check = None
            event.accept()
            return

        pos = event.position().toPoint()

        if self._ctrl_press_pos is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._clear_ctrl_press()
                event.accept()
                return
            if (
                not self._ctrl_drag_started
                and (pos - self._ctrl_press_pos).manhattanLength()
                >= QApplication.startDragDistance()
            ):
                self._ctrl_drag_started = True
                row = self._ctrl_press_row
                pressed_item = self.item(row) if row >= 0 else None
                if pressed_item is not None:
                    if not pressed_item.isSelected():
                        self._select_single_row(row)
                    else:
                        model = self.model()
                        sel_model = self.selectionModel()
                        if model is not None and sel_model is not None:
                            idx = model.index(row, 0)
                            if idx.isValid():
                                sel_model.setCurrentIndex(
                                    idx, QItemSelectionModel.SelectionFlag.NoUpdate
                                )
                self._run_internal_reorder_drag()
            event.accept()
            return

        if self._swipe_active:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._stop_swipe()
                event.accept()
                return
            self._swipe_last_pos = pos
            self._update_auto_scroll_state(pos)
            self._update_swipe_selection(pos)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if event is None:
            super().mouseReleaseEvent(event)
            return

        if self._pending_batch_check is not None and event.button() == Qt.MouseButton.LeftButton:
            anchor_pidx, selected_pidxs, target_state = self._pending_batch_check
            self._pending_batch_check = None
            pos = event.position().toPoint()
            if (
                anchor_pidx.isValid()
                and self.indexAt(pos) == anchor_pidx
                and all(p.isValid() for p in selected_pidxs)
            ):
                released_item = self.item(anchor_pidx.row())
                if released_item is not None and self._is_on_checkbox(released_item, pos):
                    rows = sorted({p.row() for p in selected_pidxs})
                    if rows:
                        self._trigger_batch_check(rows, target_state)
            event.accept()
            return

        if self._ctrl_press_pos is not None and event.button() == Qt.MouseButton.LeftButton:
            row = self._ctrl_press_row
            dragged = self._ctrl_drag_started
            self._clear_ctrl_press()
            if not dragged and 0 <= row < self.count():
                model = self.model()
                sel_model = self.selectionModel()
                if model is not None and sel_model is not None:
                    idx = model.index(row, 0)
                    if idx.isValid():
                        sel_model.select(
                            idx,
                            QItemSelectionModel.SelectionFlag.Toggle
                            | QItemSelectionModel.SelectionFlag.Rows,
                        )
                        sel_model.setCurrentIndex(
                            idx, QItemSelectionModel.SelectionFlag.NoUpdate
                        )
            event.accept()
            return

        if self._swipe_active and event.button() == Qt.MouseButton.LeftButton:
            final_row = self._swipe_last_row
            self._stop_swipe()
            if 0 <= final_row < self.count() and final_row != self.currentRow():
                model = self.model()
                sel_model = self.selectionModel()
                if model is not None and sel_model is not None:
                    idx = model.index(final_row, 0)
                    if idx.isValid():
                        sel_model.setCurrentIndex(
                            idx, QItemSelectionModel.SelectionFlag.NoUpdate
                        )
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:  # noqa: N802
        if (
            event is not None
            and event.key() == Qt.Key.Key_Space
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            selected_rows = self._selected_rows()
            if len(selected_rows) > 1:
                current = self.currentItem()
                if current is None or not current.isSelected():
                    current = self.item(selected_rows[0])
                target_state = (
                    Qt.CheckState.Unchecked
                    if current is not None and current.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
                self._trigger_batch_check(selected_rows, target_state)
                event.accept()
                return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent | None) -> None:  # noqa: N802
        if event is None or not self._internal_reordering or event.source() is not self:
            if event is not None:
                event.ignore()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent | None) -> None:  # noqa: N802
        if event is None or not self._internal_reordering or event.source() is not self:
            if event is not None:
                event.ignore()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent | None) -> None:  # noqa: N802
        if event is None or not self._internal_reordering or event.source() is not self:
            if event is not None:
                event.ignore()
            return
        # Qt may change the current row before the final permutation exists.
        blocked = self.blockSignals(True)
        try:
            super().dropEvent(event)
        finally:
            self.blockSignals(blocked)
        self.order_changed.emit()

    def hideEvent(self, event: QHideEvent | None) -> None:  # noqa: N802
        self._stop_swipe()
        self._pending_batch_check = None
        if not self._internal_reordering:
            self._clear_ctrl_press()
        super().hideEvent(event)

    def focusOutEvent(self, event: QFocusEvent | None) -> None:  # noqa: N802
        self._stop_swipe()
        self._pending_batch_check = None
        if not self._internal_reordering:
            self._clear_ctrl_press()
        super().focusOutEvent(event)
