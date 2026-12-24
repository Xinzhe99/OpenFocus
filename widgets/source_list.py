"""Source stack list widget with swipe multi-selection, batch check, and Ctrl+Drag reorder."""
from __future__ import annotations

from PyQt6.QtCore import (
    QItemSelection, QItemSelectionModel, QPersistentModelIndex, QPoint, QRect, QSize, Qt, QTimer, pyqtSignal,
)
from PyQt6.QtGui import (
    QDragEnterEvent, QDragMoveEvent, QDropEvent, QFocusEvent, QHideEvent, QKeyEvent, QMouseEvent, QWheelEvent,
)
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QListWidget, QListWidgetItem, QStyle, QStyleOptionViewItem, QWidget,
)

from ui.frame_pixels import block_signals


class SourceListWidget(QListWidget):
    """QListWidget tailored for high-frequency source-frame triage."""

    order_changed = pyqtSignal()
    batchCheckRequested = pyqtSignal(list, Qt.CheckState)
    iconSizeChanged = pyqtSignal(int)
    swipeFinished = pyqtSignal()
    THUMB_SIZE_MIN = 24
    THUMB_SIZE_MAX = 160
    THUMB_SIZE_DEFAULT = 40
    THUMB_SIZE_STEP = 8
    _AUTO_SCROLL_INTERVAL_MS = 35

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self._swipe_active = self._ctrl_drag_started = self._internal_reordering = False
        self._swipe_anchor: int | None = None
        self._swipe_last_row = self._ctrl_press_row = -1
        self._swipe_last_pos: QPoint | None = None
        self._ctrl_press_pos: QPoint | None = None
        self._wheel_angle_remainder = 0.0
        self._pending_batch_check: tuple[QPersistentModelIndex, list[QPersistentModelIndex], Qt.CheckState] | None = None
        self._auto_scroll_timer = QTimer(self, interval=self._AUTO_SCROLL_INTERVAL_MS)
        self._auto_scroll_timer.timeout.connect(self._on_auto_scroll)
        if (model := self.model()) is not None:
            for sig in (model.modelReset, model.rowsRemoved, model.rowsInserted):
                sig.connect(self._cancel_pending_gestures)

    def set_thumbnail_size(self, size: int | None = None) -> int:
        """Clamp and apply square thumbnail icon size, preserving scroll anchor."""
        target = self.THUMB_SIZE_DEFAULT if size is None else int(round(size))
        clamped = max(self.THUMB_SIZE_MIN, min(self.THUMB_SIZE_MAX, target))
        current = self.iconSize()
        if current.width() == clamped and current.height() == clamped:
            return clamped
        anchor_row = -1
        if self.count() > 0:
            if (vp := self.viewport()) is not None and not vp.rect().isEmpty():
                anchor_item = self.itemAt(QPoint(min(8, max(0, vp.rect().center().x())), 4))
                anchor_row = self.row(anchor_item) if anchor_item is not None else self.currentRow()
            else:
                anchor_row = self.currentRow()
        self.setIconSize(QSize(clamped, clamped))
        self.scheduleDelayedItemsLayout()
        if 0 <= anchor_row < self.count() and (anchor := self.item(anchor_row)) is not None:
            self.scrollToItem(anchor, QAbstractItemView.ScrollHint.PositionAtTop)
        self.iconSizeChanged.emit(clamped)
        return clamped

    def wheelEvent(self, event: QWheelEvent | None) -> None:  # noqa: N802
        if event is not None and (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)):
            angle = event.angleDelta().y() or event.angleDelta().x()
            if angle:
                self._wheel_angle_remainder += float(angle)
                steps = int(self._wheel_angle_remainder / 120.0)
                if steps:
                    self._wheel_angle_remainder -= steps * 120.0
            else:
                pixel = event.pixelDelta().y() or event.pixelDelta().x()
                self._wheel_angle_remainder += float(pixel) * 8.0
                steps = int(self._wheel_angle_remainder / 120.0)
                if steps:
                    self._wheel_angle_remainder -= steps * 120.0
            if steps:
                base = self.iconSize().width() or self.THUMB_SIZE_DEFAULT
                self.set_thumbnail_size(base + steps * self.THUMB_SIZE_STEP)
            event.accept()
            return
        self._wheel_angle_remainder = 0.0
        super().wheelEvent(event)

    def _cancel_pending_gestures(self, *_args: object) -> None:
        if not self._internal_reordering:
            self._stop_swipe()
            self._pending_batch_check = None
            self._clear_ctrl_press()

    def clear(self) -> None:
        self._cancel_pending_gestures()
        super().clear()

    def _selected_rows(self) -> list[int]:
        sel_model = self.selectionModel()
        return sorted({idx.row() for idx in sel_model.selectedIndexes() if idx.isValid()}) if sel_model else []

    def checkbox_rect(self, item: QListWidgetItem | None) -> QRect:
        if item is None or not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
            return QRect()
        item_rect, style = self.visualItemRect(item), self.style()
        if not item_rect.isValid() or style is None:
            return QRect()
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        option.rect, option.checkState = item_rect, item.checkState()
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        if not item.icon().isNull():
            option.features |= QStyleOptionViewItem.ViewItemFeature.HasDecoration
            option.icon, option.decorationSize = item.icon(), self.iconSize()
        if item.text():
            option.features |= QStyleOptionViewItem.ViewItemFeature.HasDisplay
            option.text = item.text()
        return style.subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self)

    def _is_on_checkbox(self, item: QListWidgetItem | None, pos: QPoint) -> bool:
        rect = self.checkbox_rect(item)
        return rect.isValid() and rect.contains(pos)

    @staticmethod
    def _toggled_state(item: QListWidgetItem | None) -> Qt.CheckState:
        checked = item is not None and item.checkState() == Qt.CheckState.Checked
        return Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked

    def _trigger_batch_check(self, rows: list[int], target_state: Qt.CheckState) -> None:
        if not rows:
            return
        pause = self.updatesEnabled()
        if pause:
            self.setUpdatesEnabled(False)
        model, first, last = self.model(), -1, -1
        try:
            with block_signals(self):
                with block_signals(model):
                    for row in rows:
                        if (item := self.item(row)) is not None and item.checkState() != target_state:
                            item.setCheckState(target_state)
                            first, last = (row if first < 0 else first), row
                if model is not None and first >= 0:
                    top, bot = model.index(first, 0), model.index(last, 0)
                    if top.isValid() and bot.isValid():
                        model.dataChanged.emit(top, bot, [int(Qt.ItemDataRole.CheckStateRole)])
        finally:
            if pause:
                self.setUpdatesEnabled(True)
        self.batchCheckRequested.emit(list(rows), target_state)

    def _update_row_selection(self, row: int, mode: QItemSelectionModel.SelectionFlag) -> None:
        model, sel_model = self.model(), self.selectionModel()
        if model is None or sel_model is None or not (idx := model.index(row, 0)).isValid():
            return
        if mode != QItemSelectionModel.SelectionFlag.NoUpdate:
            sel_model.select(idx, mode)
        sel_model.setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.NoUpdate)

    def _select_single_row(self, row: int) -> None:
        model, sel_model = self.model(), self.selectionModel()
        if model is not None and sel_model is not None and (idx := model.index(row, 0)).isValid():
            flags = QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows
            sel_model.setCurrentIndex(idx, flags)

    def _select_contiguous_range(self, anchor: int, target: int) -> None:
        model, sel_model = self.model(), self.selectionModel()
        if model is None or sel_model is None:
            return
        top_idx, bot_idx = model.index(min(anchor, target), 0), model.index(max(anchor, target), 0)
        if top_idx.isValid() and bot_idx.isValid():
            flags = QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows
            sel_model.select(QItemSelection(top_idx, bot_idx), flags)

    def _row_at_y(self, y: int) -> int:
        count, vp = self.count(), self.viewport()
        if count <= 0 or vp is None or vp.rect().isEmpty():
            return -1
        vp_rect = vp.rect()
        x = max(vp_rect.left() + 1, min(vp_rect.right() - 1, vp_rect.center().x()))
        if y < vp_rect.top():
            return self.row(item) if (item := self.itemAt(QPoint(x, vp_rect.top() + 1))) is not None else 0
        if y > vp_rect.bottom():
            return self.row(item) if (item := self.itemAt(QPoint(x, vp_rect.bottom() - 1))) is not None else count - 1
        if (item := self.itemAt(QPoint(x, y))) is not None:
            return self.row(item)
        return count - 1 if self._swipe_anchor is not None else -1

    def _update_swipe_selection(self, pos: QPoint) -> None:
        if (hovered_row := self._row_at_y(pos.y())) < 0:
            return
        if self._swipe_anchor is None:
            self._swipe_anchor = hovered_row
        if hovered_row != self._swipe_last_row:
            self._swipe_last_row = hovered_row
            self._select_contiguous_range(self._swipe_anchor, hovered_row)
            self._update_row_selection(hovered_row, QItemSelectionModel.SelectionFlag.NoUpdate)

    def _update_auto_scroll_state(self, pos: QPoint) -> None:
        if (vp := self.viewport()) is None:
            return
        outside = pos.y() < vp.rect().top() or pos.y() > vp.rect().bottom()
        if outside and not self._auto_scroll_timer.isActive():
            self._auto_scroll_timer.start()
        elif not outside:
            self._auto_scroll_timer.stop()

    def _on_auto_scroll(self) -> None:
        vp, vbar = self.viewport(), self.verticalScrollBar()
        if not self._swipe_active or self._swipe_last_pos is None or vp is None or vbar is None:
            return self._auto_scroll_timer.stop()
        vp_rect, y, step_base = vp.rect(), self._swipe_last_pos.y(), max(1, vbar.singleStep())
        if y < vp_rect.top():
            sign, dist = -1, vp_rect.top() - y
        elif y > vp_rect.bottom():
            sign, dist = 1, y - vp_rect.bottom()
        else:
            return self._auto_scroll_timer.stop()
        delta = step_base * max(1, min(5, 1 + dist // 30))
        vbar.setValue(max(vbar.minimum(), min(vbar.maximum(), vbar.value() + sign * delta)))
        self._update_swipe_selection(self._swipe_last_pos)

    def _stop_swipe(self) -> None:
        self._swipe_active, self._swipe_anchor = False, None
        self._swipe_last_row, self._swipe_last_pos = -1, None
        self._auto_scroll_timer.stop()

    def _clear_ctrl_press(self) -> None:
        self._ctrl_press_pos, self._ctrl_press_row, self._ctrl_drag_started = None, -1, False

    def _run_internal_reorder_drag(self) -> None:
        prev = (self.dragDropMode(), self.dragEnabled(), self.acceptDrops(), self.showDropIndicator())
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
            self.setDragEnabled(prev[1])
            self.setAcceptDrops(prev[2])
            self.setDropIndicatorShown(prev[3])
            self.setDragDropMode(prev[0])
            self._clear_ctrl_press()

    def mousePressEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        self._pending_batch_check = None
        if event is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        pos, mods = event.position().toPoint(), event.modifiers()
        item = self.itemAt(pos)
        if mods & Qt.KeyboardModifier.ShiftModifier:
            self._stop_swipe()
            self._clear_ctrl_press()
            return super().mousePressEvent(event)
        if mods & Qt.KeyboardModifier.ControlModifier:
            self._stop_swipe()
            if item is None or self._is_on_checkbox(item, pos):
                self._clear_ctrl_press()
                return super().mousePressEvent(event)
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._ctrl_press_pos, self._ctrl_press_row, self._ctrl_drag_started = pos, self.row(item), False
            return event.accept()
        self._clear_ctrl_press()
        if item is not None and self._is_on_checkbox(item, pos):
            self._stop_swipe()
            if item.isSelected() and len(selected_rows := self._selected_rows()) > 1:
                model, anchor_idx = self.model(), self.indexFromItem(item)
                if model is not None and anchor_idx.isValid():
                    anchor_pidx = QPersistentModelIndex(anchor_idx)
                    selected_pidxs = [QPersistentModelIndex(model.index(r, 0)) for r in selected_rows]
                    if anchor_pidx.isValid() and all(p.isValid() for p in selected_pidxs):
                        self._pending_batch_check = (anchor_pidx, selected_pidxs, self._toggled_state(item))
                        self.setFocus(Qt.FocusReason.MouseFocusReason)
                return event.accept()
            return super().mousePressEvent(event)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self.count() == 0:
            return super().mousePressEvent(event)
        self._swipe_active, self._swipe_last_pos = True, pos
        if item is not None:
            row = self.row(item)
            self._swipe_anchor = self._swipe_last_row = row
            self._select_single_row(row)
        else:
            if (sel_model := self.selectionModel()) is not None:
                sel_model.clearSelection()
            self._swipe_anchor, self._swipe_last_row = None, -1
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if event is not None and event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            pos = event.position().toPoint()
            item = self.itemAt(pos)
            if item is not None and self._is_on_checkbox(item, pos) and item.isSelected() and len(self._selected_rows()) > 1:
                return self.mousePressEvent(event)
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if event is None:
            return super().mouseMoveEvent(event)
        left_down = bool(event.buttons() & Qt.MouseButton.LeftButton)
        if self._pending_batch_check is not None:
            if not left_down:
                self._pending_batch_check = None
            return event.accept()
        pos = event.position().toPoint()
        if self._ctrl_press_pos is not None:
            if not left_down:
                self._clear_ctrl_press()
            elif not self._ctrl_drag_started and (pos - self._ctrl_press_pos).manhattanLength() >= QApplication.startDragDistance():
                self._ctrl_drag_started = True
                row = self._ctrl_press_row
                if (pressed := self.item(row) if row >= 0 else None) is not None:
                    self._select_single_row(row) if not pressed.isSelected() else self._update_row_selection(row, QItemSelectionModel.SelectionFlag.NoUpdate)
                self._run_internal_reorder_drag()
            return event.accept()
        if self._swipe_active:
            if not left_down:
                self._stop_swipe()
            else:
                self._swipe_last_pos = pos
                self._update_auto_scroll_state(pos)
                self._update_swipe_selection(pos)
            return event.accept()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:  # noqa: N802
        if event is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        if self._pending_batch_check is not None:
            anchor_pidx, selected_pidxs, target_state = self._pending_batch_check
            self._pending_batch_check = None
            pos = event.position().toPoint()
            if anchor_pidx.isValid() and self.indexAt(pos) == anchor_pidx and all(p.isValid() for p in selected_pidxs):
                if (released := self.item(anchor_pidx.row())) is not None and self._is_on_checkbox(released, pos):
                    if rows := sorted({p.row() for p in selected_pidxs}):
                        self._trigger_batch_check(rows, target_state)
            return event.accept()
        if self._ctrl_press_pos is not None:
            row, dragged = self._ctrl_press_row, self._ctrl_drag_started
            self._clear_ctrl_press()
            if not dragged and 0 <= row < self.count():
                self._update_row_selection(row, QItemSelectionModel.SelectionFlag.Toggle | QItemSelectionModel.SelectionFlag.Rows)
            return event.accept()
        if self._swipe_active:
            final_row = self._swipe_last_row
            self._stop_swipe()
            if 0 <= final_row < self.count() and final_row != self.currentRow():
                self._update_row_selection(final_row, QItemSelectionModel.SelectionFlag.NoUpdate)
            self.swipeFinished.emit()
            return event.accept()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:  # noqa: N802
        if event is not None and event.key() == Qt.Key.Key_Space and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if len(selected_rows := self._selected_rows()) > 1:
                current = self.currentItem()
                if current is None or not current.isSelected():
                    current = self.item(selected_rows[0])
                self._trigger_batch_check(selected_rows, self._toggled_state(current))
                return event.accept()
        super().keyPressEvent(event)

    def _forward_internal_drag(self, event, super_fn) -> bool:
        if event is None or not self._internal_reordering or event.source() is not self:
            if event is not None:
                event.ignore()
            return False
        super_fn(event)
        return True

    def dragEnterEvent(self, event: QDragEnterEvent | None) -> None:  # noqa: N802
        self._forward_internal_drag(event, super().dragEnterEvent)

    def dragMoveEvent(self, event: QDragMoveEvent | None) -> None:  # noqa: N802
        self._forward_internal_drag(event, super().dragMoveEvent)

    def dropEvent(self, event: QDropEvent | None) -> None:  # noqa: N802
        if event is None or not self._internal_reordering or event.source() is not self:
            return event.ignore() if event is not None else None
        with block_signals(self):
            super().dropEvent(event)
        self.order_changed.emit()

    def _reset_gestures_on_blur(self) -> None:
        self._stop_swipe()
        self._pending_batch_check = None
        if not self._internal_reordering:
            self._clear_ctrl_press()

    def hideEvent(self, event: QHideEvent | None) -> None:  # noqa: N802
        self._reset_gestures_on_blur()
        super().hideEvent(event)

    def focusOutEvent(self, event: QFocusEvent | None) -> None:  # noqa: N802
        self._reset_gestures_on_blur()
        super().focusOutEvent(event)
