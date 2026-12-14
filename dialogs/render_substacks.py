"""Lightweight dialog to configure single-stack substack rendering."""
from __future__ import annotations

from typing import Sequence

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QDialog, QFrame, QGridLayout,
    QLabel, QListWidget, QListWidgetItem, QRadioButton, QSpinBox,
)

from core.algorithms import get_fusion, get_registration
from core.substack_utils import (
    MIN_SUBSTACK_SIZE, SubstackRange, default_chunk_size, default_substack_count,
    max_overlap_for_chunk, max_overlap_for_count, max_substack_count, partition_substacks,
)
from locales import trans
from ui import styles as ui_styles
from ui._qt_builders import button_bar, make_group, make_vbox
from ui.context_help import register_help_target
from constants import ALIGN_DEFAULT
from utils.design_tokens import FONT, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes


def _make_spin(control_id: str, lo: int, hi: int, val: int) -> QSpinBox:
    spin = QSpinBox(minimum=lo, maximum=hi, value=val, minimumWidth=96)
    spin.setProperty("controlId", control_id)
    return spin


class RenderSubstacksDialog(QDialog):
    """Configure how an active source stack is split into overlapping substacks."""

    Enqueue = 2

    def __init__(
        self, parent=None, *, frame_count: int = 0, included_indices: Sequence[int] | None = None,
        fusion_method: str | None = None, alignment_method: str | None = None,
        theme: str | None = None, settings: dict | None = None, pipeline_busy=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("renderSubstacksDialog")
        self.setProperty("controlId", "render_substacks_dialog")

        if frame_count <= 0 and parent is not None and hasattr(parent, "effective_stack"):
            frames, _names, inc = parent.effective_stack()
            frame_count = len(frames)
            if included_indices is None:
                included_indices = inc

        self._frame_count = max(MIN_SUBSTACK_SIZE, int(frame_count))
        if included_indices is None:
            self._included_indices = tuple(range(self._frame_count))
        elif len(included_indices) == self._frame_count:
            self._included_indices = tuple(int(i) for i in included_indices)
        else:
            effective = parent.effective_stack()[2] if (parent is not None
                    and callable(getattr(parent, 'effective_stack', None))) else None
            if effective is not None and len(effective) == self._frame_count:
                self._included_indices = tuple(int(i) for i in effective)
            else:
                raise ValueError(
                    f'included_indices length {len(included_indices)} does not match '
                    f'frame_count {self._frame_count} and cannot be resynced from the effective stack'
                )
        self._fusion_method = fusion_method or (
            parent.current_fusion_method()
            if parent is not None and callable(getattr(parent, "current_fusion_method", None)) else "openfocus_b"
        )
        self._alignment_method = alignment_method or (
            parent.current_alignment_method()
            if parent is not None and callable(getattr(parent, "current_alignment_method", None)) else ALIGN_DEFAULT
        )
        self._theme = theme or getattr(parent, "ui_theme", None) or ui_styles.CURRENT_THEME
        self._ranges: list[SubstackRange] = []
        self._pipeline_busy = pipeline_busy

        self._build_ui()
        if settings is not None:
            with (QSignalBlocker(self.radio_chunk_size), QSignalBlocker(self.spin_chunk_size),
                  QSignalBlocker(self.spin_count), QSignalBlocker(self.spin_overlap)):
                self.radio_count.setChecked(settings["mode"] == "count")
                self.spin_chunk_size.setValue(settings["chunk_size"])
                self.spin_count.setValue(settings["substack_count"])
                self.spin_overlap.setMaximum(self._current_max_overlap())
                self.spin_overlap.setValue(settings["overlap"])
            self._sync_spin_enabled()
            self.chk_auto_restack.setChecked(settings["auto_restack"])
        self.retranslate()
        self.apply_theme(self._theme)
        if pipeline_busy is not None:
            timer = QTimer(self, interval=100)
            timer.timeout.connect(self._sync_actions)
            self.finished.connect(timer.stop)
            timer.start()
        self.adjustSize()

    def _build_ui(self) -> None:
        root = make_vbox(self, margins=SPACE["lg"], spacing=SPACE["md"])
        self._title_label = QLabel(objectName="substackDialogTitle")
        root.addWidget(self._title_label)

        self._split_group, split_grid = make_group("", QGridLayout, margins=SPACE["md"], spacing=SPACE["md"])
        self._mode_group = QButtonGroup(self)
        self.radio_chunk_size = QRadioButton(checked=True)
        self.radio_chunk_size.setProperty("controlId", "substack_radio_chunk_size")
        self.radio_count = QRadioButton()
        self.radio_count.setProperty("controlId", "substack_radio_count")
        for rb in (self.radio_chunk_size, self.radio_count):
            self._mode_group.addButton(rb)

        self.spin_chunk_size = _make_spin(
            "substack_spin_chunk_size", MIN_SUBSTACK_SIZE, self._frame_count, default_chunk_size(self._frame_count),
        )
        max_count = max(2, max_substack_count(self._frame_count))
        self.spin_count = _make_spin(
            "substack_spin_count", 2, max_count, max(2, default_substack_count(self._frame_count)),
        )
        self._overlap_label = QLabel()
        max_ov = max_overlap_for_chunk(self.spin_chunk_size.value())
        self.spin_overlap = _make_spin("substack_spin_overlap", 0, max_ov, min(1, max_ov))
        self._overlap_label.setBuddy(self.spin_overlap)

        split_grid.addWidget(self.radio_chunk_size, 0, 0)
        split_grid.addWidget(self.spin_chunk_size, 0, 1, Qt.AlignmentFlag.AlignRight)
        split_grid.addWidget(self.radio_count, 1, 0)
        split_grid.addWidget(self.spin_count, 1, 1, Qt.AlignmentFlag.AlignRight)
        sep = QFrame(frameShape=QFrame.Shape.HLine, objectName="substackDivider")
        split_grid.addWidget(sep, 2, 0, 1, 2)
        split_grid.addWidget(self._overlap_label, 3, 0)
        split_grid.addWidget(self.spin_overlap, 3, 1, Qt.AlignmentFlag.AlignRight)
        split_grid.setColumnStretch(0, 1)
        root.addWidget(self._split_group)

        self._preview_group, preview_layout = make_group("", margins=SPACE["md"], spacing=SPACE["sm"])
        self.preview_summary_label = QLabel(wordWrap=True, objectName="substackSummaryPill")
        preview_layout.addWidget(self.preview_summary_label)

        self.preview_list = QListWidget(
            objectName="substackPreviewList", selectionMode=QAbstractItemView.SelectionMode.NoSelection,
            focusPolicy=Qt.FocusPolicy.NoFocus, minimumHeight=120, maximumHeight=190,
        )
        self.preview_list.setProperty("controlId", "substack_preview_list")
        preview_layout.addWidget(self.preview_list, 1)
        root.addWidget(self._preview_group, 1)

        self.chk_auto_restack = QCheckBox()
        self.chk_auto_restack.setProperty("controlId", "substack_chk_auto_restack")
        root.addWidget(self.chk_auto_restack)

        self._busy_hint = QLabel(wordWrap=True, objectName="mutedLabel")
        root.addWidget(self._busy_hint)

        btn_row, (self.btn_cancel, self.btn_enqueue, self.btn_render) = button_bar((
            ("", self.reject, {"object_name": "secondaryButton", "auto_default": False}),
            ("", lambda: self.done(self.Enqueue), {"object_name": "secondaryButton", "control_id": "substack_btn_enqueue", "auto_default": False}),
            ("", self._render_now, {"object_name": "primaryButton", "control_id": "substack_btn_render"}),
        ), spacing=SPACE["sm"])
        self.btn_render.setDefault(True)
        self.btn_enqueue.setVisible(self._pipeline_busy is not None)
        root.addLayout(btn_row)

        self.radio_chunk_size.toggled.connect(self._on_mode_changed)
        self.spin_chunk_size.valueChanged.connect(self._on_split_changed)
        self.spin_count.valueChanged.connect(self._on_split_changed)
        self.spin_overlap.valueChanged.connect(self._update_preview)
        self._sync_spin_enabled()
        for widget in (self._split_group, self._preview_group, self.chk_auto_restack, self.btn_render):
            register_help_target(widget, "substacks")
        register_help_target(self.btn_enqueue, "render_queue")

    def _method_display(self) -> tuple[str, str]:
        try:
            fusion_name = (trans.t("radio_no_fusion") if self._fusion_method == "none"
                           else trans.t(get_fusion(self._fusion_method).label_key))
        except ValueError:
            fusion_name = str(self._fusion_method)
        try:
            align_name = trans.t(get_registration(self._alignment_method).label_key)
        except ValueError:
            align_name = str(self._alignment_method)
        return fusion_name, align_name

    def _current_max_overlap(self) -> int:
        if self.selected_mode() == "chunk_size":
            return max_overlap_for_chunk(self.spin_chunk_size.value())
        return max_overlap_for_count(self._frame_count, self.spin_count.value())

    def _sync_spin_enabled(self) -> None:
        by_chunk = self.radio_chunk_size.isChecked()
        self.spin_chunk_size.setEnabled(by_chunk)
        self.spin_count.setEnabled(not by_chunk)

    def _on_mode_changed(self) -> None:
        self._sync_spin_enabled()
        self._on_split_changed()

    def _on_split_changed(self) -> None:
        max_ov = self._current_max_overlap()
        with QSignalBlocker(self.spin_overlap):
            self.spin_overlap.setMaximum(max_ov)
            if self.spin_overlap.value() > max_ov:
                self.spin_overlap.setValue(max_ov)
        self._update_preview()

    def _update_preview(self) -> None:
        max_ov = self._current_max_overlap()
        tip = trans.t("substack_overlap_hint").format(max_overlap=max_ov)
        self._overlap_label.setToolTip(tip)
        self.spin_overlap.setToolTip(tip)
        self._ranges = partition_substacks(
            self._frame_count, mode=self.selected_mode(),
            chunk_size=self.spin_chunk_size.value(), substack_count=self.spin_count.value(),
            overlap=self.spin_overlap.value(), included_indices=self._included_indices,
        )
        self.preview_summary_label.setText(trans.t("substack_preview_summary").format(
            substacks=len(self._ranges), frames=self._frame_count, overlap=self.spin_overlap.value(),
        ))
        self.preview_list.clear()
        for sr in self._ranges:
            self.preview_list.addItem(QListWidgetItem(trans.t("substack_preview_item").format(
                index=sr.index, start=sr.display_start, end=sr.display_end, count=sr.count,
            )))
        self._sync_actions()

    def _sync_actions(self) -> None:
        busy = self._pipeline_busy is not None and self._pipeline_busy()
        can_render = bool(self._ranges) and not busy
        self.btn_render.setEnabled(can_render)
        self.btn_render.setDefault(can_render)
        self.btn_render.setToolTip(trans.t("substack_busy") if busy else "")
        self.btn_enqueue.setEnabled(bool(self._ranges))
        self._busy_hint.setVisible(busy)

    def _render_now(self) -> None:
        self._sync_actions()
        if self.btn_render.isEnabled():
            self.accept()

    def retranslate(self) -> None:
        fusion_name, align_name = self._method_display()
        self.setWindowTitle(trans.t("substack_dialog_title"))
        self._title_label.setText(trans.t("substack_dialog_title"))
        self._split_group.setToolTip(trans.t("substack_dialog_subtitle").format(
            frames=self._frame_count, method=fusion_name, alignment=align_name,
        ))
        self._split_group.setTitle(trans.t("substack_group_split"))
        self.radio_chunk_size.setText(trans.t("substack_mode_chunk_size"))
        self.radio_count.setText(trans.t("substack_mode_count"))
        self._overlap_label.setText(trans.t("substack_overlap_label"))
        self._preview_group.setTitle(trans.t("substack_group_preview"))
        self.chk_auto_restack.setText(trans.t("substack_auto_restack"))
        self.chk_auto_restack.setToolTip(trans.t("substack_auto_restack_hint"))
        self.btn_cancel.setText(trans.t("btn_cancel_generic"))
        self.btn_render.setText(trans.t("substack_btn_render"))
        self.btn_enqueue.setText(trans.t("btn_enqueue"))
        self._busy_hint.setText(trans.t("substack_busy"))
        self._update_preview()

    def apply_theme(self, theme: str = "light") -> None:
        """Apply Light / Dark / Gray tokens from ``utils.design_tokens``."""
        self._theme = theme if theme in ("light", "dark", "gray") else "light"
        t, f = palette(self._theme), ui_font_sizes(ui_styles.CURRENT_FONT_SIZE)
        self.setStyleSheet(f"""
            QDialog#renderSubstacksDialog {{ background-color: {t["bg"]}; color: {t["text"]}; }}
            QLabel#substackDialogTitle {{ color: {t["text"]}; font-size: {f['title']}pt; font-weight: {WEIGHT["semibold"]}; }}
            QFrame#substackDivider {{ color: {t["border"]}; background-color: {t["border"]}; max-height: 1px; margin: {SPACE["xs"]}px 0; }}
            QLabel#substackSummaryPill {{ background-color: {t["accentSoft"]}; color: {t["accentSoftText"]};
                border: 1px solid {t["border"]}; border-radius: {RADIUS["sm"]}px; padding: {SPACE["xs"]}px {SPACE["sm"]}px; font-weight: {WEIGHT["medium"]}; }}
            QListWidget#substackPreviewList {{ background-color: {t["surfaceSunken"]}; color: {t["text"]};
                border: 1px solid {t["border"]}; border-radius: {RADIUS["sm"]}px; padding: {SPACE["xs"]}px; }}
            QListWidget#substackPreviewList::item {{ padding: {SPACE["xs"]}px {SPACE["sm"]}px; border-bottom: 1px solid {t["border"]}; }}
        """)
        min_w = 460
        if f['body'] > FONT['body']:
            m = self.layout().contentsMargins()
            min_w = max(min_w, self.chk_auto_restack.sizeHint().width() + m.left() + m.right())
        self.setMinimumWidth(min_w)

    def selected_mode(self) -> str:
        return "chunk_size" if self.radio_chunk_size.isChecked() else "count"

    def chunk_size(self) -> int:
        return int(self.spin_chunk_size.value())

    def substack_count(self) -> int:
        return int(self.spin_count.value())

    def overlap(self) -> int:
        return int(self.spin_overlap.value())

    def auto_restack(self) -> bool:
        return bool(self.chk_auto_restack.isChecked())

    def substack_ranges(self) -> list[SubstackRange]:
        return list(self._ranges)

    def plan_settings(self) -> dict:
        return {
            "mode": self.selected_mode(), "chunk_size": self.chunk_size(),
            "substack_count": self.substack_count(), "overlap": self.overlap(),
            "auto_restack": self.auto_restack(),
        }

    def plan(self) -> dict:
        return {**self.plan_settings(), "ranges": self.substack_ranges()}
