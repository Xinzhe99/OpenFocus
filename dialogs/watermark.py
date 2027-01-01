"""Watermark editor: a local draft with a live, real-target preview.

Edits commit only on Apply (Cancel/Esc/window close leave every committed
configuration untouched).  The preview is a bounded display copy; exports
always render the watermark at the image's own size and bit depth.
"""
from __future__ import annotations

import numpy as np

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QFont, QFontMetrics
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFontComboBox, QFormLayout, QLabel,
    QLineEdit, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QWidget,
)

from locales import trans
from ui._qt_builders import make_button, make_group, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils import watermark
from utils.design_tokens import SPACE
from ui.frame_pixels import BoundedPreviewWorker, PREVIEW_MAX_SIDE
from utils.image_utils import to_display_uint8
from ui.qt_image_utils import cv2_to_pixmap
from utils.logging_setup import get_logger
from widgets.annotation_editor import InteractiveAnnotationPreview, apply_buttons, editor_form, editor_page
from widgets.preview_frame_slider import PreviewFrameSlider
from widgets.stepper import StepperSpinBox, hide_spin_buttons
from widgets.workspace import WorkspaceSplitter

PREVIEW_DEBOUNCE_MS = 25
_LOG = get_logger(__name__)
_TARGET_SPECS = (
    ("source", "watermark_target_source"),
    ("registered", "watermark_target_registered"),
    ("output", "watermark_target_output"),
)


class WatermarkDialog(QDialog):
    """Draft editor for the tiled or single-signature text watermark."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("dialog_watermark_title"))
        self._window = parent
        self._preview_cache = self._pixel_worker = self._pixel_key = None
        self._preview_scope_sizes = None
        self._region_worker = self._region_source = self._apply_record = None
        self._region_pending = {}
        self._preview_revision = 0
        self._actual_view = self._closing = False
        self._custom_x = watermark.DEFAULT_CUSTOM_X
        self._custom_y = watermark.DEFAULT_CUSTOM_Y
        self._mode_angles = {"tiled": watermark.DEFAULT_ANGLE, "single": 0.0}
        self._active_mode = watermark.DEFAULT_MODE
        self._overlay_layout_dims = None
        self._close_result = QDialog.DialogCode.Rejected
        self._initializing = True
        self._preview_timer = QTimer(self, singleShot=True, interval=PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._refresh_preview)

        root = make_vbox(self, margins=(SPACE["md"], SPACE["md"], SPACE["md"], SPACE["sm"]), spacing=SPACE["sm"])
        workspace = WorkspaceSplitter()
        self.editor_tabs = QTabWidget()
        form_col = editor_page(self.editor_tabs, "label_group_text")
        style_col = editor_page(self.editor_tabs, "label_group_look")
        workspace.addWidget(self.editor_tabs)
        root.addWidget(workspace, 1)
        register_help_target(self, "watermark")

        self._text_form = text_form = editor_form(form_col, "watermark_section_text")
        self.text_edit = QLineEdit(
            maxLength=watermark.MAX_TEXT_CHARS * 2,
            placeholderText=trans.t("watermark_text_placeholder"),
            clearButtonEnabled=True,
        )
        self.text_edit.setAccessibleName(trans.t("watermark_text"))
        self.text_edit.setToolTip(trans.t("watermark_text_hint"))
        text_form.addRow(self.text_edit)

        from widgets.exif_macro_bar import ExifMacroChipBar, create_macro_preview_label

        self.macro_bar = ExifMacroChipBar(self.text_edit, parent=self)
        self.macro_preview_label = create_macro_preview_label(self)

        self.copyright_check = QCheckBox(trans.t("watermark_copyright"))
        self.copyright_check.setAccessibleName(trans.t("watermark_copyright"))
        self.copyright_check.setToolTip(trans.t("watermark_copyright_hint"))
        text_form.addRow(self.copyright_check)

        self.copyright_position_combo = self._make_combo(
            (("prefix", "watermark_copyright_prefix"), ("suffix", "watermark_copyright_suffix")),
            "watermark_copyright_position", "watermark_copyright_position_hint",
        )
        text_form.addRow(trans.t("watermark_copyright_position"), self.copyright_position_combo)

        text_form.addRow(self.macro_bar)
        text_form.addRow(self.macro_preview_label)
        scope_col = editor_page(self.editor_tabs, "watermark_section_targets")
        targets = editor_form(scope_col, "watermark_section_targets")
        targets_tip = "\n".join(trans.t(k) for k in (
            "watermark_target_hint", "watermark_export_hint", "watermark_derived_exports_hint",
        ))
        if (targets_box := targets.parentWidget()) is not None:
            targets_box.setToolTip(targets_tip)
            register_help_target(targets_box, "watermark")
        self.target_checks = {}
        for target, key in _TARGET_SPECS:
            check = QCheckBox(trans.t(key))
            check.setAccessibleName(trans.t(key))
            check.setToolTip(targets_tip)
            check.toggled.connect(self._schedule_preview)
            self.target_checks[target] = check
            targets.addRow(check)

        scope_hint = QLabel(trans.t("watermark_target_hint"), wordWrap=True, objectName="mutedLabel")
        targets.addRow(scope_hint)

        self._appearance_form = appearance = editor_form(style_col, "watermark_section_appearance")
        for prefix, mn, mx, default, scale, dec, suffix, nkey, tkey, tip_only in (
            ("size", watermark.MIN_SIZE_PERCENT, watermark.MAX_SIZE_PERCENT,
             watermark.DEFAULT_SIZE_PERCENT, 10, 1, "%", "watermark_size", None, False),
            ("opacity", int(watermark.MIN_OPACITY * 100), int(watermark.MAX_OPACITY * 100),
             int(round(watermark.DEFAULT_OPACITY * 100)), 1, 0, "%", "watermark_opacity",
             "watermark_opacity_hint", False),
            ("angle", int(watermark.MIN_ANGLE), int(watermark.MAX_ANGLE),
             int(watermark.DEFAULT_ANGLE), 1, 0, "°", "watermark_angle",
             "watermark_angle_hint", True),
        ):
            row, slider, spin = self._slider_row(
                mn, mx, default, scale=scale, decimals=dec, suffix=suffix,
                name_key=nkey, tip_key=tkey, spin_tip_only=tip_only,
            )
            setattr(self, f"{prefix}_row", row)
            setattr(self, f"{prefix}_slider", slider)
            setattr(self, f"{prefix}_spin", spin)
            appearance.addRow(trans.t(nkey), row)

        self.color_combo = self._make_combo(
            (("white", "watermark_color_white"), ("black", "watermark_color_black")), "watermark_color",
        )
        appearance.insertRow(2, trans.t("watermark_color"), self.color_combo)

        self.font_combo = QFontComboBox(minimumContentsLength=14)
        self.font_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.font_combo.setAccessibleName(trans.t("watermark_font"))
        self.font_combo.setToolTip(trans.t("watermark_font_hint"))
        appearance.insertRow(3, trans.t("watermark_font"), self.font_combo)

        self.density_combo = self._make_combo(
            (("sparse", "watermark_density_sparse"), ("standard", "watermark_density_standard"),
             ("dense", "watermark_density_dense")),
            "watermark_density", "watermark_density_hint",
        )
        appearance.addRow(trans.t("watermark_density"), self.density_combo)

        self.position_combo = self._make_combo(
            (("bottom_right", "scalebar_pos_br"), ("bottom_left", "scalebar_pos_bl"),
             ("top_right", "scalebar_pos_tr"), ("top_left", "scalebar_pos_tl"),
             ("center", "watermark_pos_center"), ("custom", "scalebar_pos_custom")),
            "watermark_position",
        )
        appearance.addRow(trans.t("watermark_position"), self.position_combo)

        self.mode_combo = self._make_combo(
            (("tiled", "watermark_mode_tiled"), ("single", "watermark_mode_single")),
            "watermark_layout_mode",
        )
        appearance.insertRow(0, trans.t("watermark_layout_mode"), self.mode_combo)

        self.reset_button = make_button(trans.t("watermark_reset_defaults"), self._reset_defaults, auto_default=False)
        style_col.addWidget(self.reset_button, 0, Qt.AlignmentFlag.AlignLeft)

        preview_scroll = QScrollArea(widgetResizable=True)
        preview_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        preview_box, preview_col = make_group(trans.t("watermark_preview"), spacing=SPACE["xs"])
        preview_scroll.setWidget(preview_box)
        workspace.addWidget(preview_scroll)

        picker = QFormLayout()
        picker.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        picker.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        preview_col.addLayout(picker)
        self.preview_target_combo = self._make_combo(_TARGET_SPECS, "watermark_preview_target")
        picker.addRow(trans.t("watermark_preview_target"), self.preview_target_combo)
        self.scope_summary = QLabel(wordWrap=True, objectName="mutedLabel")
        picker.addRow(trans.t("watermark_section_targets"), self.scope_summary)

        self.output_combo = QComboBox(minimumContentsLength=14)
        self.output_combo.setAccessibleName(trans.t("watermark_target_output"))
        self.output_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        picker.addRow(self.output_combo)

        navigation = make_hbox()
        self.frame_index = QSpinBox(minimum=1, maximum=1)
        hide_spin_buttons(self.frame_index)
        self.frame_index.setAccessibleName(trans.t("dust_preview_frame").rstrip(":"))
        self.prev_button = make_button(
            "‹", lambda: self.frame_index.stepBy(-1), tooltip=trans.t("label_preview_prev"), auto_default=False,
        )
        self.prev_button.setAccessibleName(self.prev_button.toolTip())
        self.next_button = make_button(
            "›", lambda: self.frame_index.stepBy(1), tooltip=trans.t("label_preview_next"), auto_default=False,
        )
        self.next_button.setAccessibleName(self.next_button.toolTip())
        fit = make_button(
            trans.t("retouch_fit_short").replace(" (F)", "").replace("（F）", ""),
            self._fit_size, auto_default=False,
        )
        actual = make_button(trans.t("retouch_zoom_100"), self._actual_size, auto_default=False)
        for w in (self.prev_button, self.frame_index, self.next_button):
            navigation.addWidget(w)
        navigation.addStretch()
        navigation.addWidget(fit)
        navigation.addWidget(actual)
        self.preview_lbl = InteractiveAnnotationPreview(parent=self)
        self.preview_lbl.sourceRegionRequested.connect(self._request_region)
        self.preview_lbl.sourceRegionsReleased.connect(self._release_regions)
        self.preview_lbl.overlayWheelResized.connect(self._on_preview_wheel_resize)
        self.preview_lbl.overlayDragged.connect(self._on_preview_dragged)
        self.preview_lbl.setMinimumSize(200, 144)
        self.preview_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview_lbl.setObjectName("labelPreview")
        preview_col.addWidget(self.preview_lbl, 1)
        self.frame_slider = PreviewFrameSlider(self.frame_index, self.prev_button, self.next_button)
        preview_col.addWidget(self.frame_slider)
        preview_col.addLayout(navigation)

        self.header, self.preview_meta, self.font_note, self.baked_note = [
            self._muted_label(preview_col, txt) for txt in (self._header_text(), "", "", "")
        ]
        self._error = QLabel("", wordWrap=True, objectName="errorLabel")
        root.addWidget(self._error)

        self._ok_button = apply_buttons(root, self._save_and_accept, self.reject)

        self._rebuild_output_combo()
        self._apply_record = record = self._selected_record()
        self._record_target = ("registered" if record.kind == "aligned" else "output") if record is not None else None
        self._historical_output = (
            self._record_target == "output" and not watermark.record_belongs_to_current_stack(parent, record)
        )
        self._populate_from_window()
        self._setup_preview_targets()

        self.copyright_check.toggled.connect(self._sync_copyright_position)
        for signal in (
            self.size_spin.valueChanged, self.opacity_spin.valueChanged, self.angle_spin.valueChanged,
            self.size_slider.valueChanged, self.opacity_slider.valueChanged, self.angle_slider.valueChanged,
            self.text_edit.textChanged, self.copyright_check.toggled,
            self.copyright_position_combo.currentIndexChanged, self.font_combo.currentFontChanged,
            self.color_combo.currentIndexChanged, self.density_combo.currentIndexChanged,
            self.position_combo.currentIndexChanged,
        ):
            signal.connect(self._schedule_preview)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.frame_slider.frame_edited.connect(self._schedule_frame_preview)
        self.frame_slider.frame_scrubbed.connect(self._schedule_frame_preview)
        self.preview_target_combo.currentIndexChanged.connect(self._preview_target_changed)
        self.output_combo.currentIndexChanged.connect(self._preview_target_changed)

        self.text_edit.setFocus()
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        workspace.fit_dialog(880, 670)
        self._initializing = False
        self._preview_target_changed()

    @staticmethod
    def _make_combo(items, name_key, tip_key=None):
        combo = QComboBox()
        for code, key in items:
            combo.addItem(trans.t(key), code)
        combo.setAccessibleName(trans.t(name_key))
        if tip_key:
            combo.setToolTip(trans.t(tip_key))
        return combo

    @staticmethod
    def _muted_label(layout, text=""):
        label = QLabel(text, wordWrap=True, objectName="mutedLabel")
        layout.addWidget(label)
        return label

    def _selected_record(self):
        manager = getattr(self._window, "output_manager", None)
        items = getattr(self._window, "output_list", None)
        return manager.record_for_item(items.currentItem()) if manager is not None and items is not None and items.currentItem() else None

    def _sync_copyright_position(self, checked):
        self.copyright_position_combo.setEnabled(checked)
        self._text_form.setRowVisible(self.copyright_position_combo, checked)

    def _sync_mode_fields(self) -> None:
        single = self.mode_combo.currentData() == "single"
        self._appearance_form.setRowVisible(self.position_combo, single)
        self._appearance_form.setRowVisible(self.density_combo, not single)

    def _on_mode_changed(self, *_args) -> None:
        new_mode = self.mode_combo.currentData()
        self._mode_angles[self._active_mode] = float(self.angle_spin.value())
        self._active_mode = new_mode
        target = self._mode_angles.get(new_mode, 0.0 if new_mode == "single" else watermark.DEFAULT_ANGLE)
        with QSignalBlocker(self.angle_slider), QSignalBlocker(self.angle_spin):
            self.angle_slider.setValue(int(round(target)))
            self.angle_spin.setValue(target)
        self._sync_mode_fields()
        self._schedule_preview()

    def _slider_row(self, minimum, maximum, value, *, scale, decimals, suffix, name_key,
                    tip_key=None, spin_tip_only=False):
        row = QWidget()
        layout = make_hbox(row, margins=0, spacing=8)
        slider = QSlider(Qt.Orientation.Horizontal, minimum=int(minimum * scale), maximum=int(maximum * scale))
        spin = StepperSpinBox(minimum=float(minimum), maximum=float(maximum), decimals=decimals, step=1.0 / scale)
        spin.setSuffix(suffix)
        metrics = QFontMetrics(spin.font())
        widest = max(metrics.horizontalAdvance(f"{v:.{decimals}f}{suffix}") for v in (minimum, maximum))
        spin.setMinimumWidth(max(112, widest + 72, spin.sizeHint().width()))
        slider.setValue(int(round(float(value) * scale)))
        spin.setValue(float(value))
        slider.valueChanged.connect(lambda raw: spin.setValue(raw / scale) if abs(spin.value() - raw / scale) > 1e-9 else None)
        spin.valueChanged.connect(
            lambda num: slider.setValue(int(round(float(num) * scale)))
            if slider.value() != int(round(float(num) * scale)) else None
        )
        slider.setAccessibleName(trans.t(name_key))
        if not spin_tip_only:
            spin.setAccessibleName(trans.t(name_key))
        if tip_key:
            spin.setToolTip(trans.t(tip_key))
        layout.addWidget(slider, 1)
        layout.addWidget(spin)
        return row, slider, spin

    def _header_text(self) -> str:
        frames = len(getattr(self._window, "raw_images", ()) or ())
        outputs = len(getattr(self._window, "fusion_results", ()) or ())
        if not frames and not outputs:
            return trans.t("watermark_header_empty")
        return trans.t("watermark_header").format(frames=frames, outputs=outputs)

    def _rebuild_output_combo(self) -> None:
        with QSignalBlocker(self.output_combo):
            self.output_combo.clear()
            manager, items = getattr(self._window, "output_manager", None), getattr(self._window, "output_list", None)
            selected = self._selected_record()
            if manager is not None and items is not None:
                for index in range(items.count()):
                    record = manager.record_for_row(index)
                    if record is not None and record.kind != "aligned" and getattr(record, "image", None) is not None:
                        suffix = f" · {trans.t('watermark_baked_marker')}" if record.watermark_baked else ""
                        self.output_combo.addItem(record.label + suffix, record)
            self.output_combo.setCurrentIndex(next(
                (i for i in range(self.output_combo.count()) if self.output_combo.itemData(i) is selected), -1,
            ))

    def _apply_style_values(self, size_pct, opacity, angle, color, density, font_family):
        self.font_combo.setCurrentFont(QFont(font_family or self.font().family()))
        for slider, spin, sval, fval in (
            (self.size_slider, self.size_spin, int(round(size_pct * 10)), size_pct),
            (self.opacity_slider, self.opacity_spin, int(round(opacity * 100)), int(round(opacity * 100))),
            (self.angle_slider, self.angle_spin, int(round(angle)), angle),
        ):
            slider.setValue(sval)
            spin.setValue(fval)
        for combo, value in ((self.color_combo, color), (self.density_combo, density)):
            combo.setCurrentIndex(max(0, combo.findData(value)))

    def _load_style(self, cfg: watermark.WatermarkConfig) -> None:
        """Populate the style controls from a committed configuration."""
        blockers = [QSignalBlocker(w) for w in (
            self.text_edit, self.copyright_check, self.copyright_position_combo, self.font_combo,
            self.size_slider, self.size_spin, self.opacity_slider, self.opacity_spin,
            self.color_combo, self.angle_slider, self.angle_spin, self.density_combo,
            self.mode_combo, self.position_combo,
        )]
        self.text_edit.setText(cfg.text)
        self.copyright_check.setChecked(cfg.copyright_enabled)
        self.copyright_position_combo.setCurrentIndex(max(0, self.copyright_position_combo.findData(cfg.copyright_position)))
        self._sync_copyright_position(cfg.copyright_enabled)
        self._apply_style_values(cfg.size_percent, cfg.opacity, cfg.angle, cfg.color, cfg.density, cfg.font_family)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(cfg.mode)))
        self.position_combo.setCurrentIndex(max(0, self.position_combo.findData(cfg.position)))
        self._custom_x = cfg.custom_x
        self._custom_y = cfg.custom_y
        self._active_mode = cfg.mode
        self._sync_mode_fields()
        del blockers

    def _populate_from_window(self) -> None:
        window = self._window
        self._committed_targets = set(watermark.active_targets(window))
        if self._historical_output:
            self._committed_targets.discard("output")
        if (record_cfg := watermark.safe_config(watermark.record_export_cfg(self._apply_record))) is not None:
            self._committed_targets.add(self._record_target)
        cfg = watermark.config_for_target(window, "source") or record_cfg or watermark.config_from_window(window)
        targets = self._committed_targets or (("output",) if cfg is None else set())
        self._load_style(cfg or watermark.WatermarkConfig(text="", copyright_enabled=True))
        for target, check in self.target_checks.items():
            check.setChecked(target in targets)
        self._sync_target_availability()

    def _setup_preview_targets(self) -> None:
        window = self._window
        available = {
            "source": bool(getattr(window, "raw_images", ())),
            "registered": bool(getattr(window, "registration_results", ()) or ()),
            "output": bool(self.output_combo.count()),
        }
        model = self.preview_target_combo.model()
        for code, ok in available.items():
            idx = self.preview_target_combo.findData(code)
            if idx >= 0 and model is not None and (item := model.item(idx)) is not None:
                item.setEnabled(ok)
                if not ok:
                    item.setToolTip(trans.t("watermark_preview_no_target"))
        chosen = next((code for code in ("source", "output", "registered") if available[code]), "source")
        self.preview_target_combo.setCurrentIndex(max(0, self.preview_target_combo.findData(chosen)))
        if chosen == "output" and self.output_combo.currentIndex() < 0:
            self.output_combo.setCurrentIndex(0)

    def _sync_preview_navigation(self, reset: bool = False) -> None:
        code = self.preview_target_combo.currentData()
        registered = code == "registered"
        frames = ()
        if code in ("source", "registered"):
            frames = getattr(self._window, "registration_results" if registered else "raw_images", ()) or ()
        for widget in (self.frame_slider, self.frame_index, self.prev_button, self.next_button):
            widget.setVisible(bool(frames))
        if self.frame_slider.maximum() != max(1, len(frames)):
            self._preview_scope_sizes = None
        selected = None
        if reset and frames:
            selected = int(getattr(self._window, "current_result_index" if registered else "current_display_index", 0) or 0) + 1
        self.frame_slider.set_frame_count(len(frames), selected)
        self.output_combo.setVisible(code == "output")

    def _sync_target_availability(self) -> None:
        window = self._window
        record = self._preview_record() if self.preview_target_combo.currentData() == "output" else None
        baked = bool(
            (record is not None and getattr(record, "watermark_baked", False))
            or (self.target_checks["output"].isChecked() and self._apply_record is not None
                and getattr(self._apply_record, "watermark_baked", False))
        )
        self.target_checks["source"].setEnabled(
            bool(getattr(window, "raw_images", ())) or "source" in self._committed_targets
        )
        self.target_checks["registered"].setEnabled(
            bool(getattr(window, "registration_results", ()))
            or self._record_target == "registered" or "registered" in self._committed_targets
        )
        self.baked_note.setText(trans.t("watermark_baked_notice") if baked else "")
        self.baked_note.setVisible(baked)

    def _schedule_preview(self, *_args) -> None:
        if not self._initializing and not self._closing:
            self._preview_scope_sizes = None
            self._invalidate_regions()
            self._preview_timer.start()

    def _schedule_frame_preview(self) -> None:
        if not self._closing and not self._preview_timer.isActive():
            self._invalidate_regions()
            self._preview_timer.start()

    def _preview_target_changed(self, *_args) -> None:
        if self._closing:
            return
        self._preview_timer.stop()
        self._preview_scope_sizes = None
        self._invalidate_regions()
        self._preview_cache = None
        if self.preview_target_combo.currentData() == "output":
            if self.output_combo.currentIndex() < 0 and self.output_combo.count():
                with QSignalBlocker(self.output_combo):
                    self.output_combo.setCurrentIndex(0)
            record = self.output_combo.currentData()
            record_cfg = watermark.safe_config(getattr(record, "watermark_config", None))
            if record is not None and getattr(record, "watermark_initialized", False) and record_cfg:
                self._load_style(record_cfg)
        self._refresh_preview(reset_navigation=True)

    def _preview_record(self):
        return self.output_combo.currentData() if self.preview_target_combo.currentData() == "output" else None

    def _preview_target(self):
        code = self.preview_target_combo.currentData()
        if code == "output":
            record = self._preview_record()
            if (image := getattr(record, "image", None)) is None:
                return None
            metadata = getattr(record, "linear_dng_metadata", None)
            return (code, record.output_id, id(image), id(metadata)), image, metadata, record.label, ""
        frames = getattr(self._window, "registration_results" if code == "registered" else "raw_images", ()) or ()
        index = self.frame_index.value() - 1
        if not 0 <= index < len(frames):
            return None
        image = frames[index]
        metadata = getattr(image, "linear_metadata", None) or getattr(self._window, "linear_dng_metadata", None)
        name = trans.t("watermark_target_registered" if code == "registered" else "watermark_target_source")
        return (
            (code, index, id(image), id(metadata)), image, metadata, name,
            trans.t("watermark_frame_label").format(index=index + 1, total=len(frames)),
        )

    def _preview_look(self, key, image):
        from ui.frame_pixels import window_look
        if key[0] == "output":
            return window_look(self._window, image, self._preview_record())
        return window_look(self._window, image, index=key[1], registered=key[0] == "registered")

    def _fit_pixels(self, key, image, metadata):
        self._pixel_key = key
        if self._pixel_worker is not None and self._pixel_worker.key != key:
            self._pixel_worker.requestInterruption()
        if self._preview_cache is not None and self._preview_cache[0] == key:
            if self._preview_cache[2]:
                self._error.setText(self._preview_cache[2])
            return self._preview_cache[1]
        if isinstance(image, np.ndarray) and max(image.shape[:2]) <= PREVIEW_MAX_SIDE:
            if metadata is not None:
                from utils.linear_dng import develop_linear
                image = develop_linear(image, metadata)
            else:
                from core.raw_look import finish_raw_look
                image = finish_raw_look(image, self._preview_look(key, image))
            pixels = to_display_uint8(image)
            self._preview_cache = (key, pixels, None)
            return pixels
        if self._pixel_worker is None:
            self._pixel_worker = worker = BoundedPreviewWorker(
                image, metadata, key, preserve_alpha=True, icc_profile=self._preview_look(key, image))
            worker.finished.connect(self._fit_finished)
            worker.start()
        return None

    def _fit_finished(self):
        worker, self._pixel_worker = self._pixel_worker, None
        if not self._closing and worker.key == self._pixel_key and (worker.error or worker.pixels is not None):
            self._preview_cache = (worker.key, worker.pixels, worker.error)
        worker.deleteLater()
        if self._closing:
            self._finish_close()
        elif not self._preview_timer.isActive():
            self._refresh_preview()

    def _invalidate_regions(self):
        self._preview_revision += 1
        self._region_source = None
        self._region_pending.clear()
        if self._region_worker is not None:
            self._region_worker.request_cancel()

    def _release_regions(self, key):
        if self._region_worker is not None and self._region_worker.key == key:
            self._region_worker.request_cancel()

    def _request_region(self, key, request):
        if self._closing or self._region_source is None or key != self._region_source[0]:
            return
        if request[0] == "view" and self.preview_lbl._zoom_factor == 1 and not self._actual_view:
            return
        if self._region_worker is not None:
            if self._region_worker.key == key and not self._region_worker.cancelled:
                self._region_worker.submit(request)
            else:
                self._region_pending[request[0]] = (key, request)
            return
        from ui.source_preview_workers import SourceRegionWorker

        _, image, metadata, cfg = self._region_source
        self._region_worker = worker = SourceRegionWorker(
            image, key, metadata=metadata, watermark_cfg=cfg, icc_profile=self._preview_look(key, image))
        worker.ready.connect(self._region_ready)
        worker.failed.connect(self._region_failed)
        worker.finished.connect(self._region_finished)
        worker.submit(request)
        worker.start()

    def _region_ready(self, key, request, pixels, rect):
        if (
            self._region_source is not None and key == self._region_source[0]
            and self.preview_lbl._region_requests.get(request[0]) == request and pixels is not None
        ):
            self.preview_lbl.set_source_region(cv2_to_pixmap(pixels), rect, source_key=key, request=request)

    def _region_failed(self, key, message):
        if self._region_source is not None and key == self._region_source[0]:
            self._error.setText(message)

    def _region_finished(self):
        worker, self._region_worker = self._region_worker, None
        worker.deleteLater()
        if self._closing:
            self._finish_close()
            return
        pending, self._region_pending = self._region_pending, {}
        for key, request in pending.values():
            self._request_region(key, request)

    def shutdown_running(self):
        self._closing = True
        self._preview_timer.stop()
        self._invalidate_regions()
        if self._pixel_worker is not None:
            self._pixel_worker.requestInterruption()
        return self._region_worker is not None or self._pixel_worker is not None

    def _finish_close(self):
        if self._region_worker is None and self._pixel_worker is None:
            self._preview_cache = self._apply_record = None
            with QSignalBlocker(self.output_combo):
                self.output_combo.clear()
            self.preview_lbl.set_display_pixmap(None)
            super().done(self._close_result)

    def done(self, result):
        self._close_result = result
        if not self.shutdown_running():
            self._finish_close()

    def closeEvent(self, event):
        event.ignore() if self.shutdown_running() else super().closeEvent(event)

    def _draft_config(self) -> watermark.WatermarkConfig:
        family = self.font_combo.currentFont().family()
        return watermark.normalize_config({
            "text": self.text_edit.text(),
            "copyright_enabled": self.copyright_check.isChecked(),
            "copyright_position": self.copyright_position_combo.currentData(),
            "font_family": "" if family == self.font().family() else family,
            "size_percent": float(self.size_spin.value()),
            "opacity": float(self.opacity_spin.value()) / 100.0,
            "color": self.color_combo.currentData(),
            "angle": float(self.angle_spin.value()),
            "density": self.density_combo.currentData(),
            "mode": self.mode_combo.currentData(),
            "position": self.position_combo.currentData(),
            "custom_x": self._custom_x,
            "custom_y": self._custom_y,
        })

    def _scope_sizes(self):
        """Working (height, width) of every selected target, without loading pixels."""
        for target, attr in (("source", "raw_images"), ("registered", "registration_results")):
            if self.target_checks[target].isChecked():
                yield from (tuple(f.shape[:2]) for f in (getattr(self._window, attr, ()) or ()))
        if self.target_checks["output"].isChecked():
            record = self._apply_record
            if record is not None and not getattr(record, "watermark_baked", False) and getattr(record, "image", None) is not None:
                yield tuple(record.image.shape[:2])
            manager = getattr(self._window, "output_manager", None)
            items = getattr(self._window, "output_list", None)
            if manager is not None and items is not None:
                for row in range(items.count()):
                    other = manager.record_for_row(row)
                    if (
                        other is not None and not other.watermark_baked and getattr(other, "image", None) is not None
                        and other is not record and watermark.record_belongs_to_current_stack(self._window, other)
                    ):
                        yield tuple(other.image.shape[:2])

    def _checked_targets(self):
        return tuple(target for target, check in self.target_checks.items() if check.isChecked())

    def _active_frame_val(self) -> int:
        return int(self.frame_index.value()) if self.preview_target_combo.currentData() in ("source", "registered") else 1

    def _preview_exif_meta(self) -> dict[str, str]:
        code = self.preview_target_combo.currentData() or "output"
        record = self._preview_record() if code == "output" else self._apply_record
        idx = max(0, int(self.frame_index.value()) - 1) if code in ("source", "registered") else 0
        return watermark.context_exif_meta(self._window, target=code, record=record, frame_index=idx)

    def _validated_draft(self, *, preview=False):
        cfg, exif_meta = self._draft_config(), self._preview_exif_meta()
        if preview:
            if self._preview_scope_sizes is None:
                self._preview_scope_sizes = dict.fromkeys(self._scope_sizes())
            sizes = self._preview_scope_sizes
        else:
            sizes = dict.fromkeys(self._scope_sizes())
        for height, width in sizes:
            if not (info := watermark.analyze(cfg, int(width), int(height), exif_meta=exif_meta, value=1))["ok"]:
                raise watermark.WatermarkError(info["reason"])
        return cfg

    def _refresh_preview(self, *_args, reset_navigation=False) -> None:
        if self._closing:
            return
        self._preview_timer.stop()
        self._sync_target_availability()
        self._sync_preview_navigation(reset=reset_navigation)
        self.font_note.clear()
        self._error.clear()
        targets = self._checked_targets()
        if not targets and not self._committed_targets and self.editor_tabs.currentIndex() != 2:
            self.editor_tabs.setCurrentIndex(2)
        exif_meta = self._preview_exif_meta()
        if hasattr(self, "macro_bar"):
            self.macro_bar.update_sample_meta(exif_meta)
        raw_text = self.text_edit.text()
        from core.exif_macros import has_exif_macros
        if hasattr(self, "macro_preview_label"):
            if has_exif_macros(raw_text):
                resolved = watermark.expand_exif_macros(raw_text, exif_meta, value=self._active_frame_val()).strip()
                self.macro_preview_label.setText(trans.t("exif_macro_preview_label").format(text=resolved or "—"))
                self.macro_preview_label.show()
            else:
                self.macro_preview_label.hide()

        targets = self._checked_targets()
        self.scope_summary.setText(", ".join(self.target_checks[name].text() for name in targets) or "—")
        removing = not targets and bool(self._committed_targets)
        self._ok_button.setText(trans.t("menu_watermark_remove" if removing else "label_apply_close"))
        self._ok_button.setEnabled(removing)
        if not targets and not removing:
            self._error.setText(trans.t("watermark_choose_target"))
        elif targets and raw_text and not raw_text.strip():
            self._error.setText(trans.t("watermark_text_empty"))
        cfg = None
        if targets and raw_text.strip():
            try:
                cfg = self._validated_draft(preview=True)
            except watermark.WatermarkError as exc:
                self._error.setText(trans.t(exc.message_key))
            else:
                self._ok_button.setEnabled(True)

        if (target := self._preview_target()) is None:
            self._pixel_key = None
            if self._pixel_worker is not None:
                self._pixel_worker.requestInterruption()
            self.preview_lbl.set_display_pixmap(None)
            self.preview_lbl.set_overlay_interaction(None)
            self._error.setText(trans.t("watermark_preview_no_target"))
            return
        key, image, metadata, name, frame_label = target
        if (display := self._fit_pixels(key, image, metadata)) is None:
            label = self.preview_lbl
            held = label._magnifier_active
            label.set_display_pixmap(None)
            if self._pixel_worker is not None:
                label._magnifier_active = held
                label.setText(trans.t("native_detail_loading"))
            return

        canvas_h, canvas_w = image.shape[:2]
        self.header.setText(" · ".join(p for p in (
            name, frame_label,
            trans.t("watermark_preview_meta").format(width=canvas_w, height=canvas_h, depth=image.dtype.itemsize * 8),
        ) if p))
        self.preview_meta.clear()
        if cfg is None:
            self._show_preview(key, image, metadata, display, None)
            self.preview_lbl.set_overlay_interaction(None)
            return
        frame_val = self._active_frame_val()
        info = watermark.analyze(cfg, canvas_w, canvas_h, exif_meta=exif_meta, value=frame_val)
        if not info["ok"]:
            self._show_preview(key, image, metadata, display, None)
            self.preview_lbl.set_overlay_interaction(None)
            self._error.setText(trans.t(info["message_key"]))
            return
        preview_record = self._preview_record()
        effective_cfg = None if (preview_record is not None and preview_record.watermark_baked) else cfg
        self._show_preview(key, image, metadata, display, effective_cfg, exif_meta=exif_meta, value=frame_val)
        layout = info["layout"]
        self._overlay_layout_dims = (layout.width, layout.height, layout.stamp_width, layout.stamp_height)
        if cfg.mode == "single" and layout.cells:
            cx, cy = layout.cells[0]
            box = (cx - layout.stamp_width / 2.0, cy - layout.stamp_height / 2.0,
                   float(layout.stamp_width), float(layout.stamp_height))
            self.preview_lbl.set_overlay_interaction(box, draggable=True, wheel_resize=True, show_box=True)
        else:
            sw, sh = float(layout.stamp_width), float(layout.stamp_height)
            boxes = [(cx - sw / 2.0, cy - sh / 2.0, sw, sh) for cx, cy in layout.cells
                     if -sw < cx < layout.width + sw and -sh < cy < layout.height + sh]
            self.preview_lbl.set_overlay_interaction(boxes, draggable=False, wheel_resize=True, show_box=False)
        self.preview_meta.setText(trans.t("watermark_preview_layout").format(font=layout.font_px, cells=len(layout.cells)))
        if info.get("substituted"):
            self.font_note.setText(trans.t("label_font_substituted").format(
                name=f"{info['substituted']} → {info['actual_family']}"
            ))

    def _show_preview(self, key, image, metadata, display, cfg, *, exif_meta=None, value=1):
        height, width = image.shape[:2]
        pixmap = cv2_to_pixmap(watermark.burn(display, cfg, canvas_size=(width, height), exif_meta=exif_meta, value=value))
        source_key = (key, self._preview_revision, cfg)
        self._region_source = (source_key, image, metadata, cfg)
        label = self.preview_lbl
        if self._actual_view and (label._source_size.width(), label._source_size.height()) != (width, height):
            fit = min(max(1, label.width()) / width, max(1, label.height()) / height)
            label._zoom_factor = 1.0 / (fit * label.devicePixelRatioF())
        full_display = isinstance(image, np.ndarray) and display.shape[:2] == (height, width)
        label.set_display_pixmap(
            pixmap, source_size=(width, height), source_key=source_key,
            source_pixmap=pixmap if full_display else None,
        )

    def _fit_size(self):
        self._actual_view = False
        self.preview_lbl.reset_view()

    def _actual_size(self):
        label = self.preview_lbl
        self._actual_view = True
        if not label._source_size.isEmpty():
            label._region_requests.pop("view", None)
            label._zoom_factor = 1.0 / (label._fit_scale() * label.devicePixelRatioF())
            label.refresh_display()

    def _on_preview_wheel_resize(self, direction: int) -> None:
        size = float(self.size_spin.value()) + direction * 0.5
        size = max(watermark.MIN_SIZE_PERCENT, min(watermark.MAX_SIZE_PERCENT, size))
        self.size_spin.setValue(round(size, 1))

    def _on_preview_dragged(self, left: float, top: float) -> None:
        if self._active_mode != "single" or not self._overlay_layout_dims:
            return
        canvas_w, canvas_h, stamp_w, stamp_h = self._overlay_layout_dims
        self._custom_x = max(0.0, min(1.0, left / max(1.0, float(canvas_w - stamp_w))))
        self._custom_y = max(0.0, min(1.0, top / max(1.0, float(canvas_h - stamp_h))))
        with QSignalBlocker(self.position_combo):
            self.position_combo.setCurrentIndex(max(0, self.position_combo.findData("custom")))
        self._refresh_preview()

    def _reset_defaults(self) -> None:
        blockers = [QSignalBlocker(w) for w in (
            self.size_slider, self.size_spin, self.opacity_slider, self.opacity_spin,
            self.angle_slider, self.angle_spin, self.color_combo, self.density_combo, self.font_combo,
            self.mode_combo, self.position_combo,
        )]
        self._apply_style_values(
            watermark.DEFAULT_SIZE_PERCENT, watermark.DEFAULT_OPACITY,
            watermark.DEFAULT_ANGLE, watermark.DEFAULT_COLOR, watermark.DEFAULT_DENSITY, "",
        )
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(watermark.DEFAULT_MODE)))
        self.position_combo.setCurrentIndex(max(0, self.position_combo.findData(watermark.DEFAULT_POSITION)))
        self._custom_x = watermark.DEFAULT_CUSTOM_X
        self._custom_y = watermark.DEFAULT_CUSTOM_Y
        self._mode_angles = {"tiled": watermark.DEFAULT_ANGLE, "single": 0.0}
        self._active_mode = watermark.DEFAULT_MODE
        self._sync_mode_fields()
        del blockers
        self._schedule_preview()

    def _save_and_accept(self) -> None:
        parent = self._window
        if parent is None:
            self.accept()
            return
        targets, clear_targets = self._checked_targets(), self._committed_targets.difference(self._checked_targets())
        if not targets and not clear_targets:
            return
        try:
            cfg = self._validated_draft() if targets else None
        except watermark.WatermarkError as exc:
            self._error.setText(trans.t(exc.message_key))
            return
        previous = watermark.capture_state(parent)
        for target in self.target_checks:
            tcfg = watermark.config_for_target(parent, target) if (target == "output" and self._historical_output) else (cfg if target in targets else None)
            watermark.set_target_config(parent, target, tcfg)
        if cfg is not None:
            for key, value in cfg.to_dict().items():
                setattr(parent, watermark.ATTRS[key][0], value)
        selected = self._apply_record
        if self._historical_output:
            if not selected.watermark_baked and ("output" in targets or "output" in clear_targets):
                watermark.set_record_config(selected, cfg if "output" in targets else None)
            targets = tuple(t for t in targets if t != "output")
            clear_targets.discard("output")
            selected = None
        watermark.apply_to_records(parent, cfg, targets, selected, clear_targets=clear_targets)
        if watermark.capture_state(parent) == previous:
            self.accept()
            return
        try:
            if hasattr(parent, "persist_settings"):
                parent.persist_settings()
            if hasattr(parent, "push_watermark_undo"):
                parent.push_watermark_undo(previous)
            elif hasattr(parent, "_mark_project_dirty"):
                parent._mark_project_dirty()
        except Exception:
            watermark.restore_state(parent, previous)
            self._error.setText(trans.t("msg_save_failed_text"))
            return
        try:
            from utils import recovery
            recovery.write_snapshot(parent)
        except Exception as exc:
            _LOG.debug("Recovery snapshot failed after watermark apply: %s", exc, exc_info=True)
        if hasattr(parent, "refresh_annotation_views"):
            parent.refresh_annotation_views()
        elif getattr(parent, "current_display_index", None) is not None:
            parent.update_source_view(parent.current_display_index)
        from utils.feature_telemetry import record_feature_event
        record_feature_event(feature="watermark", outcome="success", source="gui")
        self.accept()
