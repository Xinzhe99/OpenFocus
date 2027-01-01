"""Scale bar settings dialog with a live preview thumbnail."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PyQt6.QtCore import QSignalBlocker, QTimer, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFontComboBox, QGroupBox, QLabel,
    QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QWidget,
)

from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils import scalebar
from utils.design_tokens import SPACE
from ui.frame_pixels import BoundedPreviewWorker
from ui.qt_image_utils import cv2_to_pixmap
from utils.logging_setup import get_logger
from widgets.annotation_editor import apply_buttons, editor_form, editor_page, InteractiveAnnotationPreview
from widgets.preview_frame_slider import PreviewFrameSlider
from widgets.stepper import StepperSpinBox, hide_spin_buttons
from widgets.workspace import WorkspaceSplitter

logger = get_logger(__name__)

CALIBRATION_METADATA, CALIBRATION_MANUAL = "metadata", "manual"
_POSITION_OPTIONS = (
    ("bottom-right", "scalebar_pos_br"), ("bottom-left", "scalebar_pos_bl"),
    ("top-right", "scalebar_pos_tr"), ("top-left", "scalebar_pos_tl"), ("custom", "scalebar_pos_custom"),
)
_COLOR_OPTIONS = (("auto", "scalebar_color_auto"), ("white", "scalebar_color_white"), ("black", "scalebar_color_black"))
_ALIGN_OPTIONS = (
    ("auto", "scalebar_align_auto"), ("left", "scalebar_align_left"),
    ("center", "scalebar_align_center"), ("right", "scalebar_align_right"),
)
_TARGET_OPTIONS = (
    ("all", "scalebar_target_all"), ("source", "scalebar_target_source"),
    ("output", "scalebar_target_output"), ("registered", "label_target_registered"),
)


def _set_combo_data(combo: QComboBox, value, *, default: int = 0) -> None:
    idx = combo.findData(value)
    combo.setCurrentIndex(idx if idx >= 0 else default)


class ScaleBarDialog(QDialog):
    """Draft editor for calibration, placement, style and target."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("dialog_scalebar_title"))
        window = parent
        self._detected = getattr(window, "source_px_um", None)
        self._work_scale = float(getattr(window, "current_scale_factor", 1.0) or 1.0)
        stored_manual = float(getattr(window, "scale_um_per_px_manual", 0.0) or 0.0)
        self._pixel_worker = self._pixel_key = self._preview_cache = None
        self._region_worker = self._displayed_record = self._registered_record = self._enable_owner = None
        self._region_pending, self._enable_drafts = {}, {}
        self._preview_revision = 0
        self._overlay_bar_offset = (0.0, 0.0)
        self._overlay_bar_size = (0.0, 0.0)
        self._overlay_canvas_size = (0, 0)
        self._actual_view = self._closing = self._accept_pending = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(30)
        self._preview_timer.timeout.connect(self._refresh_preview)

        root = make_vbox(self, margins=(SPACE["md"], SPACE["md"], SPACE["md"], SPACE["sm"]), spacing=SPACE["sm"])
        workspace = WorkspaceSplitter()
        tabs = QTabWidget()
        form_col = editor_page(tabs, "scalebar_section_calibration")
        style_col = editor_page(tabs, "label_group_look")
        workspace.addWidget(tabs)
        root.addWidget(workspace, 1)
        register_help_target(self, "scalebar")

        self._target_form = editor_form(form_col, "scalebar_target")
        self._calibration_form = form = editor_form(form_col, "scalebar_section_calibration")
        self.mode_combo = self._combo(
            ((CALIBRATION_METADATA, "scalebar_mode_metadata"), (CALIBRATION_MANUAL, "scalebar_mode_manual")),
            CALIBRATION_MANUAL if stored_manual > 0 else CALIBRATION_METADATA, form=form, label_key="scalebar_calibration_mode",
        )
        self.px_spin = StepperSpinBox(minimum=0.0, maximum=1000.0, decimals=4, step=0.01)
        self._adapt_px_decimals(stored_manual)
        self.px_spin.setValue(stored_manual)
        self.px_spin.setToolTip(trans.t("scalebar_manual_hint"))
        self.px_spin.valueChanged.connect(self._adapt_px_decimals)
        form.addRow(trans.t("scalebar_px_um"), self.px_spin)
        self.detect_lbl = self._muted_label(
            trans.t("scalebar_detected").format(value=f"{self._detected:g}")
            if self._detected else trans.t("scalebar_no_metadata"), form=form,
        )
        self.effective_lbl = self._muted_label("", form=form)

        self._place_form = place_form = editor_form(style_col, "scalebar_section_place")
        self.pos_combo = self._combo(
            _POSITION_OPTIONS, getattr(window, "scale_bar_position", "bottom-right"), form=place_form, label_key="scalebar_position",
        )
        self.custom_row = QWidget()
        custom_lay = make_vbox(self.custom_row, margins=0, spacing=4)
        self.custom_x, self._custom_x_spin = self._percent_row(custom_lay, "X", float(getattr(window, "scale_bar_custom_x", 0.95) or 0.0))
        self.custom_y, self._custom_y_spin = self._percent_row(custom_lay, "Y", float(getattr(window, "scale_bar_custom_y", 0.95) or 0.0))
        place_form.addRow(self.custom_row)

        text_form = editor_form(style_col, "scalebar_section_text")
        self.color_combo = self._combo(_COLOR_OPTIONS, getattr(window, "scale_bar_color", "auto"), form=text_form, label_key="scalebar_color")
        self.font_combo = QFontComboBox()
        self.font_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.font_combo.setMinimumContentsLength(14)
        self.font_combo.setCurrentFont(QFont((getattr(window, "scale_bar_font_family", "") or "") or self.font().family()))
        self.font_combo.setMinimumWidth(self.font_combo.minimumSizeHint().width())
        text_form.addRow(trans.t("scalebar_font"), self.font_combo)
        self.size_spin = StepperSpinBox(minimum=0, maximum=400, decimals=0, step=2)
        self.size_spin.setValue(float(getattr(window, "scale_bar_font_size", 0.0) or 0.0))
        self.size_spin.setSpecialValueText(trans.t("scalebar_align_auto"))
        self.size_spin.setMinimumWidth(96)
        self.size_spin.setToolTip(trans.t("scalebar_font_auto"))
        text_form.addRow(trans.t("scalebar_font_size"), self.size_spin)
        self.bold_chk = QCheckBox(trans.t("scalebar_bold"))
        self.bold_chk.setChecked(bool(getattr(window, "scale_bar_font_bold", False)))
        text_form.addRow(self.bold_chk)
        self.align_combo = self._combo(_ALIGN_OPTIONS, getattr(window, "scale_bar_text_align", "auto"), form=text_form, label_key="scalebar_text_align")

        self.target_combo = self._combo(_TARGET_OPTIONS, "all")
        self.target_combo.setAccessibleName(trans.t("scalebar_target"))
        self.output_combo = QComboBox()
        self.output_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.output_combo.setMinimumContentsLength(14)
        self._populate_outputs(window)
        self._init_target_selection(window)
        self.enable_chk = QCheckBox(trans.t("scalebar_show_on_target"))
        self._target_form.addRow(self.target_combo)
        self._target_form.addRow(trans.t("label_target_output"), self.output_combo)
        self._target_form.addRow(self.enable_chk)

        preview_scroll = QScrollArea()
        preview_scroll.setWidgetResizable(True)
        preview_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        preview_box = QGroupBox(trans.t("label_preview"))
        preview_col = make_vbox(preview_box, spacing=SPACE["xs"])
        preview_scroll.setWidget(preview_box)
        workspace.addWidget(preview_scroll)

        navigation = make_hbox(margins=0)
        self.frame_index = QSpinBox()
        hide_spin_buttons(self.frame_index)
        self.frame_index.setAccessibleName(trans.t("dust_preview_frame").rstrip(":"))
        self.frame_index.setRange(1, 1)
        self.prev_button = make_button("‹", lambda: self.frame_index.stepBy(-1), tooltip=trans.t("label_preview_prev"), auto_default=False)
        self.prev_button.setAccessibleName(self.prev_button.toolTip())
        self.next_button = make_button("›", lambda: self.frame_index.stepBy(1), tooltip=trans.t("label_preview_next"), auto_default=False)
        self.next_button.setAccessibleName(self.next_button.toolTip())
        fit = make_button(trans.t("retouch_fit_short").replace(" (F)", "").replace("（F）", ""), self._fit_size, auto_default=False)
        actual = make_button(trans.t("retouch_zoom_100"), self._actual_size, auto_default=False)
        for widget in (self.prev_button, self.frame_index, self.next_button):
            navigation.addWidget(widget)
        navigation.addStretch()
        navigation.addWidget(fit)
        navigation.addWidget(actual)
        self.preview_lbl = InteractiveAnnotationPreview(parent=self)
        self.preview_lbl.setMinimumSize(200, 144)
        self.preview_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview_lbl.setObjectName("labelPreview")
        preview_col.addWidget(self.preview_lbl, 1)
        self.frame_slider = PreviewFrameSlider(self.frame_index, self.prev_button, self.next_button)
        preview_col.addWidget(self.frame_slider)
        preview_col.addLayout(navigation)
        self.header = self._muted_label(self._header_text())
        self.preview_meta = self._muted_label("")
        self.font_note = self._muted_label("")
        for lbl in (self.header, self.preview_meta, self.font_note):
            preview_col.addWidget(lbl)

        self._error = QLabel("")
        self._error.setWordWrap(True)
        self._error.setObjectName("errorLabel")
        root.addWidget(self._error)

        self._ok_button = apply_buttons(root, self._save_and_accept, self.reject)

        self._wire_signals()
        self._drafts, self._draft_owner = {"stack": self._draft_values()}, None
        self._target_changed()
        if self.calibration_mode() == CALIBRATION_METADATA and self.effective_px_um() is None:
            _set_combo_data(self.mode_combo, CALIBRATION_MANUAL)
            self._refresh_preview()
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        workspace.fit_dialog(920, 660)

    def _combo(self, items, current, *, form=None, label_key: str | None = None) -> QComboBox:
        combo = QComboBox()
        for code, key in items:
            combo.addItem(trans.t(key), code)
        _set_combo_data(combo, current)
        if form is not None:
            form.addRow(trans.t(label_key), combo) if label_key else form.addRow(combo)
        return combo

    @staticmethod
    def _muted_label(text: str, *, form=None) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("mutedLabel")
        lbl.setWordWrap(True)
        if form is not None:
            form.addRow(lbl)
        return lbl

    def _populate_outputs(self, window) -> None:
        manager, outputs = getattr(window, "output_manager", None), getattr(window, "output_list", None)
        if manager is None or outputs is None:
            return
        for index in range(outputs.count()):
            record = manager.record_for_row(index)
            if (record is None or record.kind == "aligned" or (
                    getattr(record, "image", None) is None
                    and not getattr(record, "scale_bar_initialized", False)
                    and not getattr(record, "scale_bar_config", None))):
                continue
            suffix = " · " + trans.t("scalebar_baked_marker") if getattr(record, "annotations_baked", False) else ""
            self.output_combo.addItem(record.label + suffix, record)
        current = manager.record_for_item(outputs.currentItem())
        if getattr(current, "kind", None) == "aligned":
            self._registered_record = current
            self.output_combo.setCurrentIndex(-1)
            return
        for index in range(self.output_combo.count()):
            if self.output_combo.itemData(index) is current:
                self.output_combo.setCurrentIndex(index)
                break

    def _init_target_selection(self, window) -> None:
        stored = getattr(window, "scale_bar_target", "all") or "all"
        if "," in stored:
            labels = {"source": trans.t("label_target_input"), "registered": trans.t("label_target_registered"),
                      "output": trans.t("label_target_output")}
            scopes = stored.split(",")
            if all(scope in labels for scope in scopes):
                self.target_combo.addItem(" + ".join(labels[scope] for scope in scopes), stored)
        registration = getattr(window, "registration_results", None) or []
        reg_removable = self._live_applies_to("registered") or bool(getattr(self._registered_record, "scale_bar_config", None))
        for code, missing in (("registered", not registration and not reg_removable),
                              ("output", self.output_combo.count() == 0 and not self._live_applies_to("output"))):
            if missing:
                item = self.target_combo.model().item(self.target_combo.findData(code))
                item.setEnabled(False)
                item.setToolTip(trans.t("label_preview_no_target"))

        def available(code: str) -> bool:
            idx = self.target_combo.findData(code)
            return idx >= 0 and self.target_combo.model().item(idx).isEnabled()

        if not available(stored):
            order = ("source", "registered", "output", "all") if (getattr(window, "raw_images", None) or []) else ("registered", "output", "all", "source")
            stored = next((code for code in order if available(code)), "all")
        _set_combo_data(self.target_combo, stored)

    def _wire_signals(self) -> None:
        self.setTabOrder(self.target_combo, self.output_combo)
        self.setTabOrder(self.output_combo, self.enable_chk)
        self.setTabOrder(self.enable_chk, self.mode_combo)
        self.target_combo.setFocus()
        self.mode_combo.currentIndexChanged.connect(self._sync_conditional_fields)
        self.pos_combo.currentIndexChanged.connect(self._sync_conditional_fields)
        for signal in (
            self.px_spin.valueChanged, self.mode_combo.currentIndexChanged, self.pos_combo.currentIndexChanged,
            self.color_combo.currentIndexChanged, self.font_combo.currentFontChanged, self.size_spin.valueChanged,
            self.bold_chk.toggled, self.align_combo.currentIndexChanged, self.enable_chk.toggled,
            self.custom_x.valueChanged, self.custom_y.valueChanged,
        ):
            signal.connect(self._schedule_preview)
        self.frame_slider.frame_edited.connect(self._schedule_preview)
        self.frame_slider.frame_scrubbed.connect(self._schedule_preview_scrub)
        self.preview_lbl.sourceRegionRequested.connect(self._request_region)
        self.preview_lbl.sourceRegionsReleased.connect(self._release_regions)
        self.preview_lbl.overlayDragged.connect(self._on_preview_dragged)
        self.target_combo.currentIndexChanged.connect(self._target_changed)
        self.output_combo.currentIndexChanged.connect(self._target_changed)

    def _header_text(self) -> str:
        window = self.parent()
        images = getattr(window, "raw_images", None) or []
        if not images:
            return trans.t("scalebar_header_empty")
        outputs = len(getattr(window, "fusion_results", None) or [])
        height, width = images[0].shape[:2]
        return trans.t("scalebar_header").format(
            frames=len(images), outputs=outputs, width=width, height=height,
            depth=images[0].dtype.itemsize * 8, scale=f"{self._work_scale * 100:.0f}",
        )

    def _percent_row(self, parent_layout, caption: str, value: float):
        row = make_hbox(margins=0, spacing=6)
        row.addWidget(QLabel(caption))
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setAccessibleName(caption)
        slider.setRange(0, 100)
        slider.setValue(int(round(value * 100)))
        spin = StepperSpinBox(minimum=0, maximum=100, decimals=0, step=1)
        spin.setAccessibleName(caption)
        spin.setSuffix("%")
        spin.setValue(slider.value())
        spin.setMinimumWidth(max(96, spin.sizeHint().width()))
        slider.valueChanged.connect(lambda v: spin.setValue(v) if spin.value() != v else None)
        spin.valueChanged.connect(lambda v: slider.setValue(int(v)) if slider.value() != int(v) else None)
        row.addWidget(slider, 1)
        row.addWidget(spin)
        parent_layout.addLayout(row)
        return slider, spin

    def _sync_conditional_fields(self) -> None:
        manual = self.calibration_mode() == CALIBRATION_MANUAL
        self.px_spin.setEnabled(manual)
        self._calibration_form.setRowVisible(self.px_spin, manual)
        self._place_form.setRowVisible(self.custom_row, self.pos_combo.currentData() == "custom")
        self.effective_lbl.setText(self._effective_text())

    def _adapt_px_decimals(self, value: float) -> None:
        value = abs(float(value or 0.0))
        decimals, step = ((2, 0.1) if value == 0.0 or value >= 10 else
                          (3, 0.01) if value >= 1 else (4, 0.001) if value >= 0.01 else (6, 0.0001))
        self.px_spin.setDecimals(decimals)
        self.px_spin.setSingleStep(step)

    def calibration_mode(self) -> str:
        return self.mode_combo.currentData() or CALIBRATION_METADATA

    def manual_value(self) -> float:
        return float(self.px_spin.value() or 0.0)

    def effective_px_um(self) -> Optional[float]:
        if self.calibration_mode() == CALIBRATION_MANUAL:
            manual = self.manual_value()
            return manual / (self._work_scale if self._work_scale > 0 else 1.0) if math.isfinite(manual) and manual > 0 else None
        detected = self._detected
        return float(detected) if detected and math.isfinite(detected) and detected > 0 else None

    def _effective_text(self) -> str:
        if (effective := self.effective_px_um()) is None:
            return trans.t("scalebar_not_calibrated")
        parts = [trans.t("scalebar_effective").format(value=f"{effective:g}")]
        if self.calibration_mode() == CALIBRATION_MANUAL and abs(self._work_scale - 1.0) > 1e-6:
            parts.append(trans.t("scalebar_original_value").format(value=f"{self.manual_value():g}", scale=f"{self._work_scale * 100:.0f}"))
        return " · ".join(parts)

    def _font_family(self) -> str:
        family = self.font_combo.currentFont().family()
        return "" if family == self.font().family() else family

    def _target_record(self):
        return self.output_combo.currentData() if scalebar.applies_to(self.target_combo.currentData(), "output") else None

    def _stack_target(self) -> str:
        target = self.target_combo.currentData()
        return "registered" if scalebar.applies_to(target, "registered") and not scalebar.applies_to(target, "source") else "source"

    def _live_applies_to(self, target) -> bool:
        window = self.parent()
        return bool(getattr(window, "scale_bar_enabled", False)
                    and scalebar.applies_to(getattr(window, "scale_bar_target", "all") or "all", target))

    def _initial_enabled(self, target, record) -> bool:
        active = getattr(self.parent(), "scale_bar_enabled", False)
        stack_active = any(scalebar.applies_to(target, c) and self._live_applies_to(c) for c in ("source", "registered"))
        registered = self._registered_record if scalebar.applies_to(target, "registered") else None
        if stack_active or any(getattr(item, "scale_bar_config", None) for item in (record, registered)):
            return True
        if target == "output" and getattr(record, "scale_bar_initialized", False):
            return False
        return not active or target == "output"

    def _can_remove(self) -> bool:
        if self.enable_chk.isChecked():
            return False
        if self.target_combo.currentData() != "output":
            return True
        record = self._target_record()
        return self._live_applies_to("output") if record is None else not getattr(record, "annotations_baked", False)

    def _preview_look(self, frame):
        from ui.frame_pixels import window_look
        registered = self._target_record() is None and self._stack_target() == "registered"
        return window_look(self.parent(), frame, self._target_record(), self.frame_index.value() - 1, registered=registered)

    def _preview_metadata(self, frame):
        record = self._target_record()
        if record is not None:
            if getattr(record, "annotations_baked", False):
                return None
            meta = getattr(record, "linear_dng_metadata", None)
            return meta if meta is not None else getattr(getattr(record, "context", None), "linear_dng_metadata", None)
        if self.target_combo.currentData() == "output":
            return None
        meta = getattr(frame, "linear_metadata", None)
        return meta if meta is not None else getattr(self.parent(), "linear_dng_metadata", None)

    def _draft_values(self):
        return {**self._draw_config(), "mode": self.calibration_mode(), "manual": self.manual_value(),
                "detected": self._detected, "work_scale": self._work_scale}

    def _target_changed(self, *_args):
        if self._closing:
            return
        self._preview_timer.stop()
        self._invalidate_regions()
        if self._draft_owner is not None:
            self._drafts[self._draft_owner] = self._draft_values()
        record, target = self._target_record(), self.target_combo.currentData()
        owner = ("output", record.output_id) if record is not None else "stack"
        if self._enable_owner is not None:
            self._enable_drafts[self._enable_owner] = self.enable_chk.isChecked()
        self._enable_owner = (target, owner)
        self._enable_drafts.setdefault(self._enable_owner, self._initial_enabled(target, record))
        with QSignalBlocker(self.enable_chk):
            self.enable_chk.setChecked(self._enable_drafts[self._enable_owner])
        self.enable_chk.setEnabled(target != "output" or not getattr(record, "annotations_baked", False))
        if owner not in self._drafts:
            context = getattr(record, "context", None)
            work_scale = getattr(context, "source_scale_factor", 1.0) or 1.0
            cfg = dict(getattr(record, "scale_bar_config", None) or {})
            manual = cfg.get("manual", (cfg.get("px_um") or 0.0) * work_scale)
            self._drafts[owner] = {
                **self._drafts["stack"], **cfg, "detected": getattr(context, "source_px_um", None),
                "work_scale": work_scale, "manual": manual,
                "mode": cfg.get("mode", CALIBRATION_MANUAL if manual else CALIBRATION_METADATA),
            }
        self._draft_owner = owner
        cfg = self._drafts[owner]
        self._detected, self._work_scale = cfg["detected"], cfg["work_scale"]
        controls = (self.mode_combo, self.px_spin, self.pos_combo, self.color_combo, self.font_combo,
                    self.size_spin, self.bold_chk, self.align_combo, self.custom_x, self.custom_y)
        blockers = [QSignalBlocker(c) for c in controls]
        for combo, key, default in ((self.mode_combo, "mode", None), (self.pos_combo, "position", None),
                                    (self.color_combo, "color", None), (self.align_combo, "text_align", "auto")):
            _set_combo_data(combo, cfg.get(key, default))
        self._adapt_px_decimals(cfg["manual"])
        self.px_spin.setValue(cfg["manual"])
        self.font_combo.setCurrentFont(QFont(cfg.get("font_family") or self.font().family()))
        self.size_spin.setValue(cfg.get("font_size", 0.0))
        self.bold_chk.setChecked(cfg.get("font_bold", False))
        x_pct = round((0.95 if cfg.get("custom_x") is None else cfg["custom_x"]) * 100)
        y_pct = round((0.95 if cfg.get("custom_y") is None else cfg["custom_y"]) * 100)
        self.custom_x.setValue(x_pct)
        self.custom_y.setValue(y_pct)
        self._custom_x_spin.setValue(x_pct)
        self._custom_y_spin.setValue(y_pct)
        del blockers
        self._sync_conditional_fields()
        self._target_form.setRowVisible(self.output_combo, self.output_combo.count() > 0 and scalebar.applies_to(target, "output"))
        self.detect_lbl.setText(trans.t("scalebar_detected").format(value=f"{self._detected:g}")
                                if self._detected else trans.t("scalebar_no_metadata"))
        self._fit_size()
        self._refresh_preview(reset_navigation=True)

    def _preview_image(self, target, record, *, reset_navigation=False):
        frames = ()
        selected = None
        if record is None and target != "output":
            registered = self._stack_target() == "registered"
            attr = "registration_results" if registered else "raw_images"
            frames = getattr(self.parent(), attr, ()) or ()
            if reset_navigation and frames:
                selected = int(getattr(self.parent(), "current_result_index" if registered else "current_display_index", 0) or 0) + 1
        self.frame_slider.set_frame_count(len(frames), selected)
        for control in (self.frame_slider, self.frame_index, self.prev_button, self.next_button):
            control.setVisible(bool(frames))
        if record is not None:
            return record.image
        return frames[self.frame_index.value() - 1] if frames else None

    def _draw_config(self):
        return dict(
            px_um=self.effective_px_um(), position=self.pos_combo.currentData(),
            color=self.color_combo.currentData(), font_family=self._font_family(),
            font_size=float(self.size_spin.value()), font_bold=self.bold_chk.isChecked(),
            text_align=self.align_combo.currentData(),
            custom_x=self.custom_x.value() / 100.0, custom_y=self.custom_y.value() / 100.0,
        )

    def _stack_draft_error(self) -> str:
        attr = "registration_results" if self._stack_target() == "registered" else "raw_images"
        frames = getattr(self.parent(), attr, ()) or ()
        if not frames:
            return trans.t("label_preview_no_target")
        draft, stack = self._draft_values(), self._drafts["stack"]
        px_um = draft["manual"] / (stack["work_scale"] or 1.0) if draft["mode"] == CALIBRATION_MANUAL else stack["detected"]
        if not px_um or not math.isfinite(px_um) or px_um <= 0:
            return trans.t("scalebar_not_calibrated")
        h, w = frames[0].shape[:2]
        _, info = scalebar.draw_scale_bar_ex(
            np.zeros((1, 1, 3), dtype=np.uint8), **{**self._draw_config(), "px_um": px_um},
            canvas_size=(w, h), region_mean=lambda _rect: 128.0,
        )
        return "" if not info["too_small"] and info["bar_px"] is not None else trans.t("scalebar_too_small")

    def _schedule_preview(self, *_args) -> None:
        if self._closing:
            return
        self._invalidate_regions()
        self._ok_button.setEnabled(self._can_remove())
        self._preview_timer.start()

    def _schedule_preview_scrub(self) -> None:
        if not self._preview_timer.isActive():
            self._schedule_preview()

    def _invalidate_regions(self) -> None:
        self._preview_revision += 1
        if self._region_worker is not None:
            self._region_worker.request_cancel()
        self._region_pending.clear()

    def _start_pixels(self, image, metadata, key) -> None:
        self._pixel_key = key
        if self._pixel_worker is not None:
            if self._pixel_worker.key != key:
                self._pixel_worker.requestInterruption()
            return
        worker = self._pixel_worker = BoundedPreviewWorker(image, metadata, key, icc_profile=self._preview_look(image))

        def finished():
            self._pixel_worker = None
            if not self._closing and worker.key == self._pixel_key:
                if worker.error:
                    self._preview_cache = (worker.key, None, worker.error)
                elif worker.pixels is not None:
                    self._preview_cache = (worker.key, worker.pixels, None)
            worker.deleteLater()
            if self._closing:
                self._finish_close()
            elif not self._preview_timer.isActive():
                self._refresh_preview()

        worker.finished.connect(finished)
        worker.start()

    def _release_regions(self, key) -> None:
        if self._region_worker is not None and self._region_worker.key == key:
            self._region_worker.request_cancel()
        self._region_pending.clear()

    def _request_region(self, key, request) -> None:
        if self._closing or key != self.preview_lbl._source_key or key[2] != self._preview_revision:
            return
        if request[0] == "view" and self.preview_lbl._zoom_factor == 1 and not self._actual_view:
            return
        if (worker := self._region_worker) is not None:
            worker.submit(request) if worker.key == key and not worker.cancelled else self._region_pending.__setitem__(request[0], (key, request))
            return
        record = self._target_record()
        image = self._preview_image(self.target_combo.currentData(), record)
        if image is None or id(image) != key[1]:
            return
        from ui.source_preview_workers import SourceRegionWorker
        baked = bool(record is not None and getattr(record, "annotations_baked", False))
        cfg = self._draw_config() if self.enable_chk.isChecked() and not baked else None
        worker = self._region_worker = SourceRegionWorker(image, key, scale_cfg=cfg, metadata=self._preview_metadata(image), develop=not baked,
                                                          icc_profile=self._preview_look(image))

        def ready(source_key, completed, pixels, rect):
            if not self._closing and pixels is not None and source_key[2] == self._preview_revision:
                self.preview_lbl.set_source_region(cv2_to_pixmap(pixels), rect, source_key=source_key, request=completed)

        def failed(source_key, message):
            if not self._closing and source_key == self.preview_lbl._source_key and source_key[2] == self._preview_revision:
                self._error.setText(message)

        def finished():
            self._region_worker = None
            worker.deleteLater()
            if self._closing:
                self._finish_close()
            else:
                pending = list(self._region_pending.values())
                self._region_pending.clear()
                for source_key, item in pending:
                    self._request_region(source_key, item)

        worker.ready.connect(ready)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.submit(request)
        worker.start()

    def shutdown_running(self) -> bool:
        self._closing = True
        self._preview_timer.stop()
        self._pixel_key = None
        self._region_pending.clear()
        if self._pixel_worker is not None:
            self._pixel_worker.requestInterruption()
        if self._region_worker is not None:
            self._region_worker.request_cancel()
        return self._pixel_worker is not None or self._region_worker is not None

    def _finish_close(self) -> None:
        if self._closing and self._pixel_worker is None and self._region_worker is None:
            (super().accept if self._accept_pending else super().reject)()

    def reject(self) -> None:
        if not self.shutdown_running():
            super().reject()

    def accept(self) -> None:
        self._accept_pending = True
        if not self.shutdown_running():
            super().accept()

    def closeEvent(self, event) -> None:
        event.ignore() if self.shutdown_running() else super().closeEvent(event)

    def _set_preview_pixmap(self, drawn, width: int, height: int, native_image, *, fallback_enable: bool) -> bool:
        pixmap = cv2_to_pixmap(drawn)
        if pixmap.isNull():
            if fallback_enable:
                self._ok_button.setEnabled(self._can_remove())
            self._error.setText(trans.t("msg_save_failed_text"))
            return False
        self.preview_lbl.set_display_pixmap(
            pixmap, source_size=(width, height),
            source_key=(self.target_combo.currentData(), id(native_image), self._preview_revision),
        )
        return True

    def _refresh_preview(self, *_args, reset_navigation=False) -> None:
        if self._closing:
            return
        self._preview_timer.stop()
        # Disarm the drag overlay on every refresh; an in-flight repositioning drag
        # keeps its own anchor because set_overlay_interaction(None) would drop it.
        if self.preview_lbl._overlay_drag is None:
            self.preview_lbl.set_overlay_interaction(None)
        enabled, target, record = self.enable_chk.isChecked(), self.target_combo.currentData(), self._target_record()
        baked = bool(record is not None and getattr(record, "annotations_baked", False))
        check_stack = target == "all" or (target != "output" and record is not None)
        image = self._preview_image(target, record, reset_navigation=reset_navigation)
        self.effective_lbl.setText(self._effective_text())
        self.font_note.clear()
        self.preview_meta.clear()
        auto_text = trans.t("scalebar_align_auto")
        self.size_spin.setSpecialValueText(auto_text)
        self._ok_button.setEnabled(self._can_remove())
        if image is None:
            self._pixel_key = None
            if self._pixel_worker is not None:
                self._pixel_worker.requestInterruption()
            self.preview_lbl.set_display_pixmap(None)
            self._error.setText(trans.t("scalebar_baked_notice") if baked else trans.t("label_preview_no_target"))
            return
        self._error.clear()
        height, width = image.shape[:2]
        metadata = self._preview_metadata(image)
        key = (target, id(image), getattr(record, "output_id", None), id(metadata))
        if self._preview_cache is None or self._preview_cache[0] != key:
            held = self.preview_lbl._magnifier_active
            self.preview_lbl.set_display_pixmap(None)
            self.preview_lbl._magnifier_active = held
            self.preview_lbl.setText(trans.t("native_detail_loading"))
            self._start_pixels(image, metadata, key)
            return
        _, display, error = self._preview_cache
        if error is not None or (len(image.shape) == 3 and image.shape[2] == 4):
            self.preview_lbl.set_display_pixmap(None)
            self._error.setText(error if error is not None else trans.t("transparent_desktop_unsupported").format(path=""))
            return
        native_image, image = image, display
        name = record.label if record is not None else self.target_combo.currentText()
        self.header.setText(name + " · " + trans.t("scalebar_header").format(
            frames=len(getattr(self.parent(), "raw_images", ()) or ()), outputs=self.output_combo.count(),
            width=width, height=height, depth=native_image.dtype.itemsize * 8, scale=f"{self._work_scale * 100:g}",
        ))
        self._displayed_record = (record, baked)
        if baked:
            if self._set_preview_pixmap(image, width, height, native_image, fallback_enable=False):
                self._error.setText(trans.t("scalebar_baked_notice"))
                if enabled and check_stack:
                    try:
                        stack_err = self._stack_draft_error()
                        self._ok_button.setEnabled(not stack_err)
                        if stack_err:
                            self._error.setText(stack_err)
                    except Exception as exc:
                        self._error.setText(str(exc))
            return
        drawn, px_um = image, self.effective_px_um() if enabled else None
        if enabled and px_um is None:
            self._error.setText(trans.t("scalebar_not_calibrated"))
        elif enabled:
            scale = image.shape[1] / width
            try:
                drawn, info = scalebar.draw_scale_bar_ex(
                    image, **self._draw_config(), canvas_size=(width, height), render_scale=scale,
                    region_mean=lambda r: scalebar._region_mean(
                        image, round(r[0] * scale), round(r[1] * scale),
                        round((r[0] + r[2]) * scale), round((r[1] + r[3]) * scale),
                    ),
                )
                error = "" if not info["too_small"] and info["bar_px"] is not None else trans.t("scalebar_too_small")
                if not error and check_stack:
                    error = self._stack_draft_error()
            except Exception as exc:
                self._error.setText(str(exc))
                return
            valid = not error
            self._ok_button.setEnabled(valid)
            self._error.setText(error)
            if self.size_spin.value() == 0 and info["font_size_px"] is not None:
                self.size_spin.setSpecialValueText(f"{auto_text} ({info['font_size_px']} px)")
            if info["substituted_font"]:
                self.font_note.setText(trans.t("label_font_substituted").format(name=info["substituted_font"]))
            if valid:
                self.preview_meta.setText(trans.t("scalebar_preview_meta").format(
                    length=scalebar.format_length(info["bar_um"]), px=info["bar_px"],
                ))
                bounds, bar_rect = info.get("bounds"), info.get("bar_rect")
                if bounds is not None and bar_rect is not None:
                    bx1, by1, bx2, by2 = bounds
                    rx1, ry1, rpx, rth = bar_rect
                    # ``_scale_bar_layout`` reports geometry in native canvas pixels
                    # (the draw call passes ``canvas_size=(width, height)``), exactly
                    # the preview label's source space, so the bounded display
                    # raster's downscale cancels and boxes map through unchanged.
                    self._overlay_bar_offset = (float(rx1 - bx1), float(ry1 - by1))
                    self._overlay_bar_size = (float(rpx), float(rth))
                    self._overlay_canvas_size = (width, height)
                    self.preview_lbl.set_overlay_interaction(
                        (float(bx1), float(by1), float(bx2 - bx1), float(by2 - by1)),
                        draggable=True, wheel_resize=False, show_box=True)
        self._set_preview_pixmap(drawn, width, height, native_image, fallback_enable=True)

    def _on_preview_dragged(self, box_left: float, box_top: float) -> None:
        w, h = self._overlay_canvas_size
        if w <= 0 or h <= 0:
            return
        off_x, off_y = self._overlay_bar_offset
        bar_w, bar_h = self._overlay_bar_size
        new_bar_x1 = box_left + off_x
        new_bar_y1 = box_top + off_y
        cx = max(0.0, min(1.0, new_bar_x1 / max(1.0, float(w) - bar_w)))
        cy = max(0.0, min(1.0, new_bar_y1 / max(1.0, float(h) - bar_h)))
        blockers = [QSignalBlocker(c) for c in (self.pos_combo, self.custom_x, self._custom_x_spin,
                                                self.custom_y, self._custom_y_spin)]
        if self.pos_combo.currentData() != "custom":
            _set_combo_data(self.pos_combo, "custom")
        self._sync_conditional_fields()
        x_pct, y_pct = int(round(cx * 100)), int(round(cy * 100))
        self.custom_x.setValue(x_pct)
        self._custom_x_spin.setValue(x_pct)
        self.custom_y.setValue(y_pct)
        self._custom_y_spin.setValue(y_pct)
        del blockers
        self._refresh_preview()

    def _fit_size(self) -> None:
        self._actual_view = False
        self.preview_lbl.reset_view()

    def _actual_size(self) -> None:
        label = self.preview_lbl
        if not label._source_size.isEmpty():
            self._actual_view = True
            label._region_requests.pop("view", None)
            label._zoom_factor = 1.0 / (label._fit_scale() * label.devicePixelRatioF())
            label.refresh_display()

    def _aligned_targets_for_save(self, records, target: str, enabled: bool) -> list:
        """Non-baked aligned records whose scale bar snapshot should update with this commit."""
        if not scalebar.applies_to(target, "registered"):
            return []
        parent = self.parent()
        reg_frames = tuple(getattr(parent, "registration_results", ()) or ())
        reg_ids = {id(frame) for frame in reg_frames} if reg_frames else set()
        from utils import watermark
        chosen = []
        seen = set()

        def _add(item) -> None:
            if item is not None and not getattr(item, "annotations_baked", False) and id(item) not in seen:
                if any(r is item for r in records):
                    seen.add(id(item))
                    chosen.append(item)

        _add(self._registered_record)
        if enabled or self._registered_record is None:
            for item in records:
                if getattr(item, "kind", None) != "aligned" or getattr(item, "annotations_baked", False):
                    continue
                frames = tuple(getattr(item, "aligned_frames", ()) or ())
                same_frames = bool(reg_ids and frames and len(frames) == len(reg_frames) and all(id(f) in reg_ids for f in frames))
                if same_frames or (enabled and watermark.record_belongs_to_current_stack(parent, item)):
                    _add(item)
        return chosen

    def _save_and_accept(self) -> None:
        if (parent := self.parent()) is None:
            self.accept()
            return
        target, record, enabled = self.target_combo.currentData(), self._target_record(), self.enable_chk.isChecked()
        baked = bool(record is not None and getattr(record, "annotations_baked", False))
        if (enabled and baked and self._displayed_record is not None
                and record is self._displayed_record[0] and not self._displayed_record[1]):
            self._error.setText(trans.t("scalebar_baked_notice"))
            return
        if enabled:
            self._refresh_preview()
            if not self._ok_button.isEnabled():
                return
        if target == "output" and (baked or (record is None and not self._can_remove())):
            self._error.setText(trans.t("scalebar_baked_notice") if baked else trans.t("label_preview_no_target"))
            return
        manager, outputs = getattr(parent, "output_manager", None), getattr(parent, "output_list", None)
        records = (tuple(manager.record_for_row(row) for row in range(outputs.count()))
                   if manager is not None and outputs is not None else ())
        if record is not None and not any(item is record for item in records):
            self._error.setText(trans.t("label_preview_no_target"))
            return
        aligned_targets = self._aligned_targets_for_save(records, target, enabled)
        self._drafts[self._draft_owner] = self._draft_values()
        stack = self._drafts["stack"]
        published, history, dirty, previous = False, {}, None, {}
        try:
            previous = scalebar.capture_state(parent)
            candidate = {**previous, **({"outputs": dict(previous["outputs"])} if "outputs" in previous else {})}
            if enabled and target != "output":
                cal = self._draft_values() if (target == "all" or record is not None) else stack
                candidate.update(
                    enabled=True, manual=cal["manual"] if cal["mode"] == CALIBRATION_MANUAL else 0.0,
                    target=target, position=self.pos_combo.currentData(), color=self.color_combo.currentData(),
                    font_family=self._font_family(), font_size=float(self.size_spin.value()),
                    font_bold=self.bold_chk.isChecked(), text_align=self.align_combo.currentData(),
                    custom_x=self.custom_x.value() / 100.0, custom_y=self.custom_y.value() / 100.0,
                )
            elif not enabled and (target != "output" or record is None):
                scalebar.remove_live_target(candidate, target)
            if record is not None and not baked:
                cfg = {**self._draw_config(), "mode": self.calibration_mode(), "manual": self.manual_value()} if enabled else None
                candidate["outputs"][record.output_id] = {"config": cfg, "initialized": True}
            if aligned_targets:
                if enabled:
                    cal = self._draft_values() if (target == "all" or record is not None) else stack
                    ws = float(stack.get("work_scale") or 1.0)
                    reg_px = (cal["manual"] / ws if cal["mode"] == CALIBRATION_MANUAL and cal["manual"] > 0 else stack.get("detected"))
                    reg_px = reg_px if (reg_px and reg_px > 0) else self._draw_config()["px_um"]
                    reg_cfg = {**self._draw_config(), "px_um": reg_px, "mode": cal["mode"], "manual": cal["manual"]}
                else:
                    reg_cfg = None
                for item in aligned_targets:
                    candidate["outputs"][item.output_id] = {"config": dict(reg_cfg) if reg_cfg is not None else None, "initialized": True}
            if candidate == previous:
                self.accept()
                return
            has_prepare = hasattr(parent, "prepare_scalebar_undo")
            prepared = parent.prepare_scalebar_undo(previous) if has_prepare else None
            history = {n: list(getattr(parent, n)) for n in ("_undo_stack", "_redo_stack") if hasattr(parent, n)}
            dirty = getattr(parent, "_project_dirty", None)
            published = True
            scalebar.restore_state(parent, candidate)
            if hasattr(parent, "persist_settings"):
                parent.persist_settings()
            if hasattr(parent, "push_scalebar_undo"):
                parent.push_scalebar_undo(previous, prepared=prepared) if has_prepare else parent.push_scalebar_undo(previous)
            elif hasattr(parent, "_mark_project_dirty"):
                parent._mark_project_dirty()
        except Exception as exc:
            if published:
                scalebar.restore_state(parent, previous)
            for name, values in history.items():
                getattr(parent, name)[:] = values
            if dirty is not None:
                parent._project_dirty = dirty
            if hasattr(parent, "_update_project_title"):
                parent._update_project_title()
            try:
                if published and hasattr(parent, "persist_settings"):
                    parent.persist_settings()
            except Exception as restore_exc:
                self._error.setText(f"{trans.t('msg_save_failed_text')} {exc}; {restore_exc}")
                return
            self._error.setText(f"{trans.t('msg_save_failed_text')} {exc}")
            return
        try:
            from utils import recovery
            recovery.write_snapshot(parent)
        except Exception:
            logger.debug("ScaleBar snapshot write failed", exc_info=True)
        if hasattr(parent, "refresh_annotation_views"):
            parent.refresh_annotation_views()
        elif getattr(parent, "current_display_index", None) is not None:
            parent.update_source_view(parent.current_display_index)
        from utils.feature_telemetry import record_feature_event
        record_feature_event(feature="scale_bar", outcome="success", source="gui")
        self.accept()
