"""Unified bottom filmstrip combining sharpness profile, quick frame step, ROI toggle and wheel-scrollable thumbnails."""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEasingCurve, QEvent, QSize, Qt, QTimer, QVariantAnimation
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QToolButton,
    QWidget,
)

from locales import trans
from ui._qt_builders import make_hbox, make_vbox
from ui.studio_widgets import make_studio_icon, safe_theme
from utils.design_tokens import palette


def _is_deleted(obj) -> bool:
    return isinstance(obj, sip.simplewrapper) and sip.isdeleted(obj)


class _WheelHorizontalList(QListWidget):
    """Filmstrip list where vertical mouse wheel scrolls smoothly horizontally without a clunky scrollbar."""

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta != 0:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - int(delta * 0.75))
            event.accept()
            return
        super().wheelEvent(event)


class StudioFilmstrip(QFrame):
    """Collapsible unified filmstrip dock synced bidirectionally with window.file_list."""

    _OPEN_HEIGHT = 128

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("studioFilmstrip")
        self._file_list = None
        self._roi_source_btn: QPushButton | None = None
        self._suppressed_ctrl_bar: QWidget | None = None
        self._attached_curve: QWidget | None = None
        self._theme = "light"
        self._syncing = False
        self._expanded = False

        layout = make_vbox(self, margins=(12, 6, 12, 8), spacing=4)

        top = make_hbox(margins=(2, 0, 2, 0), spacing=6)
        self.lbl_count = QLabel("", self)
        self.lbl_count.setObjectName("filmstripCount")
        self.btn_prev = QToolButton(self)
        self.btn_prev.setObjectName("filmstripStepBtn")
        self.btn_prev.setFixedSize(22, 22)
        self.btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_prev.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_prev.clicked.connect(lambda: self._step(-1))

        self.btn_next = QToolButton(self)
        self.btn_next.setObjectName("filmstripStepBtn")
        self.btn_next.setFixedSize(22, 22)
        self.btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_next.clicked.connect(lambda: self._step(1))

        self.lbl_active = QLabel("", self)
        self.lbl_active.setObjectName("filmstripActiveName")

        self._scrub_host = QWidget(self)
        self._scrub_layout = make_hbox(self._scrub_host, margins=(4, 0, 4, 0), spacing=0)
        self._scrub_host.setFixedHeight(22)
        self._scrub_host.setMinimumWidth(96)
        self._scrub_host.setMaximumWidth(220)
        self._scrub_host.hide()

        self.btn_roi = QPushButton(trans.t("btn_roi"), self)
        self.btn_roi.setObjectName("panelToggle")
        self.btn_roi.setCheckable(True)
        self.btn_roi.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_roi.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_roi.setToolTip(trans.t("btn_roi_hint"))
        self.btn_roi.toggled.connect(self._on_roi_toggled)

        top.addWidget(self.lbl_count)
        top.addWidget(self.btn_prev)
        top.addWidget(self.btn_next)
        top.addWidget(self._scrub_host, 1)
        top.addWidget(self.lbl_active, 1)
        top.addWidget(self.btn_roi)
        layout.addLayout(top)

        self._curve_host = QWidget(self)
        self._curve_layout = make_vbox(self._curve_host, margins=(2, 0, 2, 0), spacing=0)
        self._curve_host.setFixedHeight(20)
        self._curve_host.hide()
        layout.addWidget(self._curve_host)

        self.strip = _WheelHorizontalList(self)
        self.strip.setObjectName("filmstripList")
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setMovement(QListView.Movement.Static)
        self.strip.setResizeMode(QListView.ResizeMode.Adjust)
        self.strip.setIconSize(QSize(64, 38))
        self.strip.setGridSize(QSize(78, 66))
        self.strip.setSpacing(6)
        self.strip.setFixedHeight(72)
        self.strip.setFrameShape(QFrame.Shape.NoFrame)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.strip.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.strip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.strip.currentRowChanged.connect(self._on_strip_row_changed)
        layout.addWidget(self.strip)

        self._height_anim = QVariantAnimation(self)
        self._height_anim.setDuration(200)
        self._height_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._height_anim.valueChanged.connect(self._apply_animated_height)
        self._height_anim.finished.connect(self._on_height_anim_finished)

        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(24)
        self._rebuild_timer.timeout.connect(self.rebuild_from_source)

        self.apply_theme("light")
        self.setMaximumHeight(0)
        self.hide()

    def apply_theme(self, theme: str) -> None:
        self._theme = safe_theme(theme)
        t = palette(self._theme)
        self.btn_prev.setIcon(make_studio_icon("chevron_left", t["textMuted"], 14))
        self.btn_next.setIcon(make_studio_icon("chevron_right", t["textMuted"], 14))

    def retranslate(self) -> None:
        self.btn_roi.setText(trans.t("btn_roi"))
        self.btn_roi.setToolTip(trans.t("btn_roi_hint"))

    def attach_workspace_controls(self, window) -> None:
        """Merge sharpness curve and ROI toggle into this unified filmstrip and hide redundant legacy slider bar."""
        if window is None or _is_deleted(window):
            return
        curve = getattr(window, "sharpness_curve", None)
        if curve is not None and not _is_deleted(curve) and curve.parentWidget() is not self._curve_host:
            curve.setParent(self._curve_host)
            curve.setFixedHeight(18)
            self._curve_layout.addWidget(curve)
            self._attached_curve = curve
            curve.installEventFilter(self)
            self._curve_host.setVisible(not curve.isHidden())

        slider = getattr(window, "stack_slider", None)
        if slider is not None and not _is_deleted(slider) and slider.parentWidget() is not self._scrub_host:
            slider.setParent(self._scrub_host)
            slider.setFixedHeight(20)
            self._scrub_layout.addWidget(slider, 1)
            slider.show()
            self._scrub_host.show()

        roi_btn = getattr(window, "btn_preview_roi", None)
        if roi_btn is not None and not _is_deleted(roi_btn):
            self._roi_source_btn = roi_btn
            self.btn_roi.setChecked(roi_btn.isChecked())
            roi_btn.toggled.connect(self._sync_roi_from_source)

        ctrl_bar = getattr(window, "source_control_bar", None)
        if ctrl_bar is not None and not _is_deleted(ctrl_bar):
            self._suppressed_ctrl_bar = ctrl_bar
            ctrl_bar.setFixedHeight(0)
            ctrl_bar.hide()
            ctrl_bar.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        etype = event.type()
        suppressed = getattr(self, "_suppressed_ctrl_bar", None)
        if suppressed is not None and watched is suppressed and etype in (QEvent.Type.Show, QEvent.Type.ShowToParent):
            if not _is_deleted(watched):
                watched.setFixedHeight(0)
                watched.hide()
            return True
        attached_curve = getattr(self, "_attached_curve", None)
        if attached_curve is not None and watched is attached_curve and etype in (QEvent.Type.Show, QEvent.Type.Hide):
            visible = etype == QEvent.Type.Show
            self._curve_host.setVisible(visible)
            if self._expanded:
                target_h = self._OPEN_HEIGHT if visible else 108
                self._height_anim.stop()
                self.setMaximumHeight(target_h)
        return False

    def _on_roi_toggled(self, checked: bool) -> None:
        if self._roi_source_btn is not None and not _is_deleted(self._roi_source_btn):
            if self._roi_source_btn.isChecked() != checked:
                self._roi_source_btn.setChecked(checked)

    def _sync_roi_from_source(self, checked: bool) -> None:
        if self.btn_roi.isChecked() != checked:
            self.btn_roi.blockSignals(True)
            self.btn_roi.setChecked(checked)
            self.btn_roi.blockSignals(False)

    def _step(self, delta: int) -> None:
        if self._file_list is None or _is_deleted(self._file_list) or self._file_list.count() <= 0:
            return
        cur = self._file_list.currentRow()
        nxt = max(0, min(self._file_list.count() - 1, cur + delta))
        if nxt != cur:
            self._file_list.setCurrentRow(nxt)

    def _apply_animated_height(self, value) -> None:
        self.setMaximumHeight(int(value))

    def hideEvent(self, event) -> None:  # noqa: N802
        self._height_anim.stop()
        self._rebuild_timer.stop()
        super().hideEvent(event)

    def _on_height_anim_finished(self) -> None:
        if not self._expanded:
            self.hide()

    def set_expanded(self, expanded: bool, *, animate: bool = True) -> None:
        flag = bool(expanded)
        target_h = self._OPEN_HEIGHT if self._curve_host.isVisible() else 108
        end_h = target_h if flag else 0
        if flag == self._expanded and self.isVisible() == flag and (animate or self.maximumHeight() == end_h):
            return
        self._expanded = flag
        if flag:
            self.show()
        if not animate or not self.isVisible():
            self._height_anim.stop()
            self.setMaximumHeight(end_h)
            self.setVisible(flag)
            return
        self._height_anim.stop()
        self._height_anim.setStartValue(self.maximumHeight())
        self._height_anim.setEndValue(end_h)
        self._height_anim.start()

    def bind_source_list(self, file_list: QListWidget) -> None:
        if file_list is None or _is_deleted(file_list):
            return
        self._file_list = file_list
        model = file_list.model()
        schedule = lambda *_args: self._rebuild_timer.start()
        for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.dataChanged, model.layoutChanged):
            sig.connect(schedule)
        file_list.currentRowChanged.connect(self._on_source_row_changed)
        self.rebuild_from_source()

    def _on_strip_row_changed(self, row: int) -> None:
        if self._syncing or self._file_list is None or _is_deleted(self._file_list):
            return
        if 0 <= row < self._file_list.count() and self._file_list.currentRow() != row:
            self._syncing = True
            try:
                self._file_list.setCurrentRow(row)
                self._update_header(row)
            finally:
                self._syncing = False

    def _on_source_row_changed(self, row: int) -> None:
        if self._syncing or _is_deleted(self):
            return
        self._syncing = True
        was_blocked = self.strip.blockSignals(True)
        try:
            if 0 <= row < self.strip.count():
                self.strip.setCurrentRow(row)
                if (item := self.strip.item(row)) is not None:
                    self.strip.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
            self._update_header(row)
        finally:
            self.strip.blockSignals(was_blocked)
            self._syncing = False

    def _update_header(self, row: int) -> None:
        total = self._file_list.count() if self._file_list is not None and not _is_deleted(self._file_list) else 0
        if total <= 0:
            self.lbl_count.setText("")
            self.lbl_active.setText("")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return
        idx = max(0, min(row, total - 1))
        self.lbl_count.setText(f"{idx + 1} / {total}")
        self.btn_prev.setEnabled(idx > 0)
        self.btn_next.setEnabled(idx < total - 1)
        src_item = self._file_list.item(idx)
        self.lbl_active.setText(src_item.text() if src_item is not None else "")

    def rebuild_from_source(self) -> None:
        if _is_deleted(self) or self._file_list is None or _is_deleted(self._file_list):
            return
        total = self._file_list.count()
        self._syncing = True
        was_blocked = self.strip.blockSignals(True)
        try:
            self.strip.setUpdatesEnabled(False)
            self.strip.clear()
            for i in range(total):
                src = self._file_list.item(i)
                if src is None:
                    continue
                item = QListWidgetItem(src.icon(), f"{i + 1}")
                item.setSizeHint(QSize(74, 62))
                item.setToolTip(src.text())
                item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
                if src.checkState() == Qt.CheckState.Unchecked:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                self.strip.addItem(item)
            cur = self._file_list.currentRow()
            if 0 <= cur < total:
                self.strip.setCurrentRow(cur)
            elif total > 0:
                self.strip.setCurrentRow(0)
            self._update_header(cur if cur >= 0 else 0)
        finally:
            self.strip.blockSignals(was_blocked)
            self.strip.setUpdatesEnabled(True)
            self._syncing = False
        self.set_expanded(total > 0, animate=self.isVisible())
