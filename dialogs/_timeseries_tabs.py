"""UI layout builders and preference persistence for TimeseriesCompareDialog."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QLabel, QLineEdit,
    QProgressBar, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget, QToolButton,
    QWidget,
)

from core import _timeseries_anomaly as anomaly_mod
from core import stack_motion as motion_mod
from core import stack_video_export as sve
from core import timeseries_compare as tc
from dialogs._timeseries_quality import TimeseriesQualityPanel, _TimelineDistributionStrip
from dialogs._timeseries_widgets import (
    _ALIGN_KEYS, _CORNER_KEYS, _ComparisonCanvas, _FolderChipsBar, _FolderDropLine, _LAYER_MODE_KEYS,
    _LAYOUT_KEYS, _QUALITY_KEYS, _RES_KEYS, _SETTINGS_PREFIX, _TS_SOURCE_KEYS,
    _WIPE_MOTION_KEYS,
)
from locales import trans
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox
from utils import scalebar as scalebar_mod
from utils import watermark as watermark_mod
from utils.logging_setup import get_logger

logger = get_logger(__name__)


class _TimeseriesTabsMixin:
    """Builds the dialog controls/tabs and loads/saves user preferences."""

    # -- UI construction --

    def _build_ui(self) -> None:
        root = make_vbox(self, margins=(14, 12, 14, 12), spacing=10)

        # 1. Input folders card
        paths_card, paths_lay = make_card("tsPathsCard", margins=(12, 10, 12, 10), spacing=6)
        self._add_folder_selector(
            paths_card, paths_lay, "raw",
            "ts_raw_folder_label", "ts_raw_folder_placeholder", "ts_raw_folder_hint", "ts_add_raw_folder_hint",
        )
        self._add_folder_selector(
            paths_card, paths_lay, "fused",
            "ts_fused_folder_label", "ts_fused_folder_placeholder", "ts_fused_folder_hint", "ts_add_fused_folder_hint",
        )

        status_row = make_hbox(margins=0, spacing=8)
        self.match_status_label = QLabel(trans.t("ts_status_select_folders"), paths_card)
        self.match_status_label.setObjectName("mutedLabel")
        self.match_status_label.setWordWrap(True)
        self.mismatch_btn = make_button(trans.t("ts_view_mismatches_btn"), self._show_mismatches, object_name="secondaryButton", enabled=False, parent=paths_card)
        self.swap_paths_btn = make_button(trans.t("ts_swap_paths_btn"), self._swap_paths, object_name="secondaryButton", tooltip=trans.t("ts_swap_paths_hint"), parent=paths_card)
        self.rescan_btn = make_button(trans.t("ts_rescan_btn"), self._start_scan, object_name="secondaryButton", tooltip=trans.t("ts_rescan_hint"), parent=paths_card)
        self.fullscreen_btn = make_button(trans.t("compare_fullscreen"), lambda: None, object_name="secondaryButton", auto_default=False, parent=paths_card)
        status_row.addWidget(self.match_status_label, 1)
        status_row.addWidget(self.mismatch_btn)
        status_row.addWidget(self.swap_paths_btn)
        status_row.addWidget(self.rescan_btn)
        status_row.addWidget(self.fullscreen_btn)

        paths_lay.addLayout(status_row)
        root.addWidget(paths_card)

        # 2. Main workspace splitter: preview left, settings tabs right
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)

        preview_pane = QWidget(splitter)
        preview_lay = make_vbox(preview_pane, margins=0, spacing=8)
        self.canvas = _ComparisonCanvas(preview_pane)
        preview_lay.addWidget(self.canvas, 1)

        # Playback + Timepoint scrubber bar (with pixel-aligned distribution timeline strip)
        tp_card, tp_lay = make_card("tsControlCard", margins=(10, 8, 10, 8), spacing=6)
        tp_row = make_hbox(margins=0, spacing=6)
        self.prev_tp_btn = make_button("‹", lambda: self._step_timepoint(-1), object_name="secondaryButton", tooltip=trans.t("ts_prev_tp_hint"), auto_default=False, parent=tp_card)
        self.play_btn = make_button("▶", self._toggle_playback, object_name="secondaryButton", tooltip=trans.t("ts_play_hint"), auto_default=False, parent=tp_card)
        self.next_tp_btn = make_button("›", lambda: self._step_timepoint(1), object_name="secondaryButton", tooltip=trans.t("ts_next_tp_hint"), auto_default=False, parent=tp_card)
        slider_col = make_vbox(margins=0, spacing=2)
        self.tp_slider = QSlider(Qt.Orientation.Horizontal, tp_card)
        self.tp_slider.setRange(1, 1)
        self.tp_slider.setMinimumWidth(180)
        self.timeline_strip = _TimelineDistributionStrip(tp_card)
        slider_col.addWidget(self.tp_slider)
        slider_col.addWidget(self.timeline_strip)
        self.tp_spin = QSpinBox(tp_card)
        self.tp_spin.setRange(1, 1)
        for w in (self.prev_tp_btn, self.play_btn, self.next_tp_btn):
            w.setFixedWidth(32)
            tp_row.addWidget(w)
        tp_row.addLayout(slider_col, 1)
        tp_row.addWidget(self.tp_spin)

        # Frame range & exclusion curation bar (keeps tp_slider full width)
        curation_row = make_hbox(margins=0, spacing=6)
        self.set_in_btn = make_button(trans.t("ts_set_in_btn"), self._set_current_as_start, object_name="secondaryButton", tooltip=trans.t("ts_set_in_hint"), auto_default=False, parent=tp_card)
        self.set_out_btn = make_button(trans.t("ts_set_out_btn"), self._set_current_as_end, object_name="secondaryButton", tooltip=trans.t("ts_set_out_hint"), auto_default=False, parent=tp_card)
        self.exclude_tp_btn = make_button(trans.t("ts_exclude_frame_btn"), self._toggle_exclude_current, object_name="secondaryButton", checkable=True, tooltip=trans.t("ts_exclude_frame_hint"), auto_default=False, parent=tp_card)
        self.manage_excluded_btn = make_button(trans.t("ts_manage_excluded_btn"), self._open_manage_excluded, object_name="secondaryButton", tooltip=trans.t("ts_manage_excluded_hint"), auto_default=False, parent=tp_card)
        self.selection_status_label = QLabel("", tp_card)
        self.selection_status_label.setObjectName("mutedLabel")
        self.selection_status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.reset_selection_btn = make_button(trans.t("ts_reset_selection_btn"), self._reset_selection, object_name="secondaryButton", tooltip=trans.t("ts_reset_selection_hint"), auto_default=False, parent=tp_card)
        curation_row.addWidget(self.set_in_btn)
        curation_row.addWidget(self.set_out_btn)
        curation_row.addWidget(self.exclude_tp_btn)
        curation_row.addWidget(self.manage_excluded_btn)
        curation_row.addWidget(self.selection_status_label, 1)
        curation_row.addWidget(self.reset_selection_btn)

        # Current timepoint readout + zoom + snapshot bar
        meta_row = make_hbox(margins=0, spacing=6)
        self.tp_info_label = QLabel("", tp_card)
        self.tp_info_label.setObjectName("mutedLabel")
        self.tp_info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fit_label = trans.t("retouch_fit_short").replace(" (F)", "").replace("（F）", "")
        self.zoom_out_btn = make_button("−", lambda: self.canvas.zoom_by(1.0 / 1.25), object_name="secondaryButton", auto_default=False, parent=tp_card)
        self.zoom_out_btn.setFixedWidth(28)
        self.fit_btn = make_button(fit_label, self._fit_zoom, object_name="secondaryButton", auto_default=False, parent=tp_card)
        self.zoom_btn = make_button(trans.t("retouch_zoom_100"), self._toggle_zoom, object_name="secondaryButton", checkable=True, tooltip=trans.t("ts_zoom_hint"), auto_default=False, parent=tp_card)
        self.zoom_in_btn = make_button("+", lambda: self.canvas.zoom_by(1.25), object_name="secondaryButton", auto_default=False, parent=tp_card)
        self.zoom_in_btn.setFixedWidth(28)
        self.zoom_readout_label = QLabel("", tp_card)
        self.zoom_readout_label.setObjectName("mutedLabel")
        self.save_frame_btn = make_button(trans.t("ts_save_frame_btn"), self._save_current_frame, object_name="secondaryButton", tooltip=trans.t("ts_save_frame_hint"), enabled=False, auto_default=False, parent=tp_card)
        meta_row.addWidget(self.tp_info_label, 1)
        meta_row.addWidget(self.zoom_out_btn)
        meta_row.addWidget(self.fit_btn)
        meta_row.addWidget(self.zoom_btn)
        meta_row.addWidget(self.zoom_in_btn)
        meta_row.addWidget(self.zoom_readout_label)
        meta_row.addWidget(self.save_frame_btn)

        # Layer selection bar
        layer_row = make_hbox(margins=0, spacing=6)
        layer_row.addWidget(QLabel(trans.t("ts_layer_label"), tp_card))
        self.layer_mode_combo = self._make_combo(_LAYER_MODE_KEYS, tip="ts_layer_mode_hint")
        self.layer_slider = QSlider(Qt.Orientation.Horizontal, tp_card)
        self.layer_slider.setRange(1, 1)
        self.layer_slider.setMinimumWidth(140)
        self.layer_index_spin = QSpinBox(tp_card)
        self.layer_index_spin.setRange(1, 9999)
        self.layer_index_spin.setToolTip(trans.t("ts_layer_index_hint"))
        self.layer_percent_spin = QDoubleSpinBox(tp_card)
        self.layer_percent_spin.setRange(0.0, 100.0)
        self.layer_percent_spin.setDecimals(1)
        self.layer_percent_spin.setSuffix("%")
        self.layer_percent_spin.setValue(50.0)
        self.layer_percent_spin.setToolTip(trans.t("ts_layer_percent_hint"))
        self.layer_readout = QLabel("", tp_card)
        self.layer_readout.setObjectName("mutedLabel")
        layer_row.addWidget(self.layer_mode_combo)
        layer_row.addWidget(self.layer_slider, 1)
        layer_row.addWidget(self.layer_index_spin)
        layer_row.addWidget(self.layer_percent_spin)
        layer_row.addWidget(self.layer_readout)

        tp_lay.addLayout(tp_row)
        tp_lay.addLayout(curation_row)
        tp_lay.addLayout(meta_row)
        tp_lay.addLayout(layer_row)
        preview_lay.addWidget(tp_card)
        splitter.addWidget(preview_pane)

        # Right settings tabs (fixed preferred width so maximize/fullscreen expands preview)
        self.tabs = QTabWidget(splitter)
        self.tabs.setMinimumWidth(340)
        self.tabs.setMaximumWidth(540)
        self._build_layout_tab()
        self._build_annotations_tab()
        self._build_quality_tab()
        self._build_export_tab()
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([860, 380])
        self._main_splitter = splitter
        root.addWidget(splitter, 1)

        # 3. Footer: progress + summary + action buttons
        footer_row = make_hbox(margins=0, spacing=8)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(180)
        self.export_summary_label = QLabel("", self)
        self.export_summary_label.setObjectName("mutedLabel")
        self.export_summary_label.setWordWrap(True)
        self.open_output_btn = make_button(trans.t("ts_open_output_btn"), self._open_output_folder, object_name="secondaryButton", parent=self)
        self.open_output_btn.setVisible(False)
        self.cancel_btn = make_button(trans.t("btn_close"), self._on_cancel_or_close, object_name="secondaryButton", parent=self)
        self.export_btn = make_button(trans.t("ts_export_btn"), self._start_export, object_name="primaryButton", enabled=False, parent=self)
        self.export_btn.setDefault(True)

        footer_row.addWidget(self.progress_bar)
        footer_row.addWidget(self.export_summary_label, 1)
        footer_row.addWidget(self.open_output_btn)
        footer_row.addWidget(self.cancel_btn)
        footer_row.addWidget(self.export_btn)
        root.addLayout(footer_row)

    def _add_folder_selector(
        self, card: QWidget, layout, kind: str,
        label_key: str, placeholder_key: str, hint_key: str, add_hint_key: str,
    ) -> None:
        row = make_hbox(margins=0, spacing=6)
        edit = _FolderDropLine(trans.t(placeholder_key), card)
        edit.setToolTip(trans.t(hint_key))
        browse_btn = make_button(
            trans.t("ts_browse_btn"), lambda _c=False, k=kind: self._pick_folder(k, append=False),
            object_name="secondaryButton", parent=card,
        )
        add_btn = make_button(
            trans.t("ts_add_folder_btn"), lambda _c=False, k=kind: self._pick_folder(k, append=True),
            object_name="secondaryButton", tooltip=trans.t(add_hint_key), parent=card,
        )
        chips = _FolderChipsBar(card)
        row.addWidget(QLabel(trans.t(label_key), card))
        row.addWidget(edit, 1)
        row.addWidget(browse_btn)
        row.addWidget(add_btn)
        layout.addLayout(row)
        layout.addWidget(chips)
        setattr(self, f"{kind}_path_edit", edit)
        setattr(self, f"{kind}_browse_btn", browse_btn)
        setattr(self, f"{kind}_add_btn", add_btn)
        setattr(self, f"{kind}_chips_bar", chips)

    def _make_combo(self, items, *, tip: str = "") -> QComboBox:
        combo = QComboBox(self)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(12)
        for code, key in items:
            combo.addItem(trans.t(key), code)
        if tip:
            combo.setToolTip(trans.t(tip))
        return combo

    def _scroll_tab(self, title_key: str) -> QFormLayout:
        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        form = QFormLayout(body)
        form.setContentsMargins(10, 10, 10, 10)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(body)
        self.tabs.addTab(scroll, trans.t(title_key))
        return form

    def _build_layout_tab(self) -> None:
        self._layout_form = form = self._scroll_tab("ts_tab_layout")
        self.layout_combo = self._make_combo(_LAYOUT_KEYS, tip="ts_layout_hint")
        form.addRow(trans.t("ts_layout_label"), self.layout_combo)

        self.swap_sides_chk = QCheckBox(trans.t("ts_swap_sides_label"), self)
        self.swap_sides_chk.setToolTip(trans.t("ts_swap_sides_hint"))
        form.addRow(self.swap_sides_chk)

        self.align_combo = self._make_combo(_ALIGN_KEYS, tip="ts_align_hint")
        form.addRow(trans.t("ts_align_label"), self.align_combo)

        self.exclude_outliers_chk = QCheckBox(trans.t("ts_exclude_outliers_label"), self)
        self.exclude_outliers_chk.setChecked(True)
        self.exclude_outliers_chk.setToolTip(trans.t("ts_exclude_outliers_hint"))
        form.addRow(self.exclude_outliers_chk)

        self.wipe_motion_combo = self._make_combo(_WIPE_MOTION_KEYS, tip="ts_wipe_motion_hint")
        form.addRow(trans.t("ts_wipe_motion_label"), self.wipe_motion_combo)

        self.wipe_period_spin = QDoubleSpinBox(self)
        self.wipe_period_spin.setRange(tc.WIPE_PERIOD_MIN, tc.WIPE_PERIOD_MAX)
        self.wipe_period_spin.setDecimals(1)
        self.wipe_period_spin.setValue(4.0)
        self.wipe_period_spin.setSuffix(trans.t("video_export_seconds_suffix"))
        self.wipe_period_spin.setToolTip(trans.t("ts_wipe_period_hint"))
        form.addRow(trans.t("ts_wipe_period_label"), self.wipe_period_spin)

        self.wipe_split_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.wipe_split_slider.setRange(0, 100)
        self.wipe_split_slider.setValue(50)
        self.wipe_split_slider.setToolTip(trans.t("ts_wipe_split_hint"))
        form.addRow(trans.t("ts_wipe_split_label"), self.wipe_split_slider)

    def _build_annotations_tab(self) -> None:
        form = self._scroll_tab("ts_tab_annotations")

        # Native Scale Bar
        sb_row = make_hbox(margins=0, spacing=6)
        self.scale_bar_chk = QCheckBox(trans.t("ts_scalebar_enable"), self)
        self.scale_bar_chk.setChecked(bool(self._window is not None and getattr(self._window, "scale_bar_enabled", False)))
        self.scale_bar_chk.setToolTip(trans.t("ts_scalebar_hint"))
        self.scale_bar_cfg_btn = make_button(trans.t("ts_configure_btn"), self._configure_scale_bar, object_name="secondaryButton", parent=self)
        sb_row.addWidget(self.scale_bar_chk, 1)
        sb_row.addWidget(self.scale_bar_cfg_btn)
        form.addRow(sb_row)
        self.scale_bar_state_lbl = QLabel("", self)
        self.scale_bar_state_lbl.setObjectName("mutedLabel")
        form.addRow(self.scale_bar_state_lbl)

        # Native Watermark
        wm_row = make_hbox(margins=0, spacing=6)
        self.watermark_chk = QCheckBox(trans.t("ts_watermark_enable"), self)
        self.watermark_chk.setChecked(self._watermark_cfg is not None)
        self.watermark_chk.setToolTip(trans.t("ts_watermark_hint"))
        self.watermark_cfg_btn = make_button(trans.t("ts_configure_btn"), self._configure_watermark, object_name="secondaryButton", parent=self)
        wm_row.addWidget(self.watermark_chk, 1)
        wm_row.addWidget(self.watermark_cfg_btn)
        form.addRow(wm_row)

        # Synchronized Label
        self.label_chk = QCheckBox(trans.t("ts_label_enable"), self)
        self.label_chk.setChecked(True)
        self.label_chk.setToolTip(trans.t("ts_label_hint"))
        form.addRow(self.label_chk)

        self.label_text_edit = QLineEdit(tc.DEFAULT_LABEL_TEXT, self)
        self.label_text_edit.setToolTip(trans.t("ts_label_template_hint"))
        form.addRow(trans.t("ts_label_template_label"), self.label_text_edit)

        self.ts_source_combo = self._make_combo(_TS_SOURCE_KEYS, tip="ts_ts_source_hint")
        form.addRow(trans.t("ts_ts_source_label"), self.ts_source_combo)

        self.label_pos_combo = self._make_combo(_CORNER_KEYS, tip="ts_label_pos_hint")
        form.addRow(trans.t("ts_label_pos_label"), self.label_pos_combo)

        self.label_size_spin = QDoubleSpinBox(self)
        self.label_size_spin.setRange(1.5, 10.0)
        self.label_size_spin.setSingleStep(0.5)
        self.label_size_spin.setDecimals(1)
        self.label_size_spin.setSuffix("%")
        self.label_size_spin.setValue(4.0)
        form.addRow(trans.t("ts_label_size_label"), self.label_size_spin)

        self.label_bg_chk = QCheckBox(trans.t("ts_label_bg_label"), self)
        self.label_bg_chk.setChecked(False)
        form.addRow(self.label_bg_chk)

        # Panel Corner Badges
        self.badges_chk = QCheckBox(trans.t("ts_badges_enable"), self)
        self.badges_chk.setChecked(True)
        self.badges_chk.setToolTip(trans.t("ts_badges_hint"))
        form.addRow(self.badges_chk)

        self.raw_badge_edit = QLineEdit(trans.t("ts_badge_raw_default"), self)
        self.raw_badge_edit.setToolTip(trans.t("ts_badge_raw_hint"))
        form.addRow(trans.t("ts_badge_raw_label"), self.raw_badge_edit)

        self.fused_badge_edit = QLineEdit(trans.t("ts_badge_fused_default"), self)
        self.fused_badge_edit.setToolTip(trans.t("ts_badge_fused_hint"))
        form.addRow(trans.t("ts_badge_fused_label"), self.fused_badge_edit)

        self.badge_pos_combo = self._make_combo((("auto", "ts_badge_pos_auto"), *_CORNER_KEYS), tip="ts_badge_pos_hint")
        form.addRow(trans.t("ts_badge_pos_label"), self.badge_pos_combo)

    def _build_quality_tab(self) -> None:
        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.quality_panel = TimeseriesQualityPanel(scroll)
        scroll.setWidget(self.quality_panel)
        self.tabs.addTab(scroll, trans.t("ts_tab_quality"))

    def _build_export_tab(self) -> None:
        form = self._scroll_tab("ts_tab_export")

        range_row = make_hbox(margins=0, spacing=6)
        self.start_tp_spin = QSpinBox(self)
        self.start_tp_spin.setRange(1, 1)
        self.end_tp_spin = QSpinBox(self)
        self.end_tp_spin.setRange(1, 1)
        range_row.addWidget(self.start_tp_spin, 1)
        range_row.addWidget(QLabel("–", self))
        range_row.addWidget(self.end_tp_spin, 1)
        form.addRow(trans.t("ts_range_label"), range_row)

        stride_row = make_hbox(margins=0, spacing=6)
        self.stride_spin = QSpinBox(self)
        self.stride_spin.setRange(1, 1000)
        self.stride_spin.setValue(1)
        self.stride_spin.setToolTip(trans.t("video_export_stride_hint"))
        self.hold_spin = QSpinBox(self)
        self.hold_spin.setRange(1, tc.HOLD_FRAMES_MAX)
        self.hold_spin.setValue(1)
        self.hold_spin.setToolTip(trans.t("ts_hold_frames_hint"))
        stride_row.addWidget(self.stride_spin, 1)
        stride_row.addWidget(QLabel(trans.t("ts_hold_frames_label"), self))
        stride_row.addWidget(self.hold_spin, 1)
        form.addRow(trans.t("video_export_stride"), stride_row)

        fps_col = make_vbox(margins=0, spacing=4)
        self.fps_spin = QDoubleSpinBox(self)
        self.fps_spin.setRange(sve.FPS_MIN, sve.FPS_MAX)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSuffix(" FPS")
        self.fps_spin.setValue(sve.DEFAULT_FPS)
        fps_col.addWidget(self.fps_spin)
        preset_row = make_hbox(margins=0, spacing=4)
        for fps_val in sve.FPS_PRESETS:
            btn = QToolButton(self, text=str(fps_val), objectName="paramDisclosureButton")
            btn.clicked.connect(lambda _c=False, v=fps_val: self.fps_spin.setValue(float(v)))
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        fps_col.addLayout(preset_row)
        form.addRow(trans.t("video_export_fps_label"), fps_col)

        self.format_combo = QComboBox(self)
        for cid in sve.VIDEO_FORMAT_ORDER:
            self.format_combo.addItem(cid.upper(), cid)
        form.addRow(trans.t("video_export_format_label"), self.format_combo)

        self.quality_combo = self._make_combo(_QUALITY_KEYS, tip="video_export_quality_hint")
        self.quality_combo.setCurrentIndex(1)
        form.addRow(trans.t("video_export_quality_label"), self.quality_combo)

        self.resolution_combo = self._make_combo(_RES_KEYS, tip="video_export_resolution_hint")
        form.addRow(trans.t("video_export_resolution_label"), self.resolution_combo)

        self.save_frames_chk = QCheckBox(trans.t("ts_save_frames_label"), self)
        self.save_frames_chk.setChecked(False)
        self.save_frames_chk.setToolTip(trans.t("ts_save_frames_hint"))
        form.addRow(self.save_frames_chk)

        self.frame_format_combo = QComboBox(self)
        self.frame_format_combo.addItem(trans.t("ts_frame_fmt_png"), "png")
        self.frame_format_combo.addItem(trans.t("ts_frame_fmt_tif"), "tif")
        self.frame_format_combo.addItem(trans.t("ts_frame_fmt_jpg"), "jpg")
        self.frame_format_combo.setToolTip(trans.t("ts_frame_fmt_hint"))
        self.frame_format_combo.setEnabled(False)
        form.addRow(trans.t("ts_frame_fmt_label"), self.frame_format_combo)


    def _load_preferences(self) -> None:
        st = self._get_settings()
        def _sel(combo: QComboBox, key: str, default: str) -> None:
            val = str(st.value(_SETTINGS_PREFIX + key, default) or default)
            idx = combo.findData(val)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        _sel(self.layout_combo, "layout", "side_by_side")
        _sel(self.align_combo, "align_mode", "center_crop")
        _sel(self.layer_mode_combo, "layer_mode", "index")
        _sel(self.wipe_motion_combo, "wipe_motion", "ping_pong")
        _sel(self.ts_source_combo, "timestamp_source", "auto")
        _sel(self.label_pos_combo, "label_position", "top-left")
        _sel(self.badge_pos_combo, "badge_position", "auto")
        _sel(self.format_combo, "container", "mp4")
        _sel(self.quality_combo, "quality", "balanced")
        _sel(self.resolution_combo, "resolution", "1080p")
        try:
            self.fps_spin.setValue(float(st.value(_SETTINGS_PREFIX + "fps", sve.DEFAULT_FPS)))
            self.wipe_period_spin.setValue(float(st.value(_SETTINGS_PREFIX + "wipe_period", 4.0)))
            self.label_size_spin.setValue(float(st.value(_SETTINGS_PREFIX + "label_size", 4.0)))
            self.hold_spin.setValue(int(st.value(_SETTINGS_PREFIX + "hold_frames", 1)))
            self.stride_spin.setValue(int(st.value(_SETTINGS_PREFIX + "stride", 1)))
        except (TypeError, ValueError):
            logger.debug("Using default numeric preferences for time-series dialog")
        self.swap_sides_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "swap_sides", False)).lower() in ("true", "1"))
        self.exclude_outliers_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "exclude_size_outliers", True)).lower() not in ("false", "0"))
        self.label_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "label_enabled", True)).lower() not in ("false", "0"))
        self.label_bg_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "label_bg", False)).lower() in ("true", "1"))
        self.badges_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "badges_enabled", True)).lower() not in ("false", "0"))
        self.save_frames_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "save_frames", False)).lower() in ("true", "1"))
        _sel(self.frame_format_combo, "frame_format", "png")
        self.frame_format_combo.setEnabled(self.save_frames_chk.isChecked())
        if txt := str(st.value(_SETTINGS_PREFIX + "label_text", "") or ""):
            self.label_text_edit.setText(txt)
        try:
            self.quality_panel.set_intra_threshold(int(st.value(_SETTINGS_PREFIX + "intra_max_motion", motion_mod.DEFAULT_MAX_MOTION)))
            self.quality_panel.set_inter_threshold(int(st.value(_SETTINGS_PREFIX + "inter_max_anomaly", anomaly_mod.DEFAULT_MAX_ANOMALY)))
        except (TypeError, ValueError):
            logger.debug("Using default quality filter thresholds for time-series dialog")
        self.quality_panel.intra_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "intra_filter_enabled", False)).lower() in ("true", "1"))
        self.quality_panel.inter_chk.setChecked(str(st.value(_SETTINGS_PREFIX + "inter_filter_enabled", False)).lower() in ("true", "1"))

    def save_preferences(self) -> None:
        st = self._get_settings()
        pairs = (
            ("layout", self.layout_combo.currentData()),
            ("align_mode", self.align_combo.currentData()),
            ("layer_mode", self.layer_mode_combo.currentData()),
            ("wipe_motion", self.wipe_motion_combo.currentData()),
            ("wipe_period", self.wipe_period_spin.value()),
            ("timestamp_source", self.ts_source_combo.currentData()),
            ("label_position", self.label_pos_combo.currentData()),
            ("label_size", self.label_size_spin.value()),
            ("label_enabled", self.label_chk.isChecked()),
            ("label_bg", self.label_bg_chk.isChecked()),
            ("label_text", self.label_text_edit.text()),
            ("badges_enabled", self.badges_chk.isChecked()),
            ("badge_position", self.badge_pos_combo.currentData()),
            ("swap_sides", self.swap_sides_chk.isChecked()),
            ("exclude_size_outliers", self.exclude_outliers_chk.isChecked()),
            ("container", self.format_combo.currentData()),
            ("quality", self.quality_combo.currentData()),
            ("resolution", self.resolution_combo.currentData()),
            ("save_frames", self.save_frames_chk.isChecked()),
            ("frame_format", self.frame_format_combo.currentData()),
            ("intra_filter_enabled", self.quality_panel.intra_chk.isChecked()),
            ("intra_max_motion", self.quality_panel.intra_spin.value()),
            ("inter_filter_enabled", self.quality_panel.inter_chk.isChecked()),
            ("inter_max_anomaly", self.quality_panel.inter_spin.value()),
            ("fps", self.fps_spin.value()),
            ("hold_frames", self.hold_spin.value()),
            ("stride", self.stride_spin.value()),
        )
        for key, value in pairs:
            st.setValue(_SETTINGS_PREFIX + key, value)
        st.sync()


    def _wire_signals(self) -> None:
        self.raw_path_edit.foldersDropped.connect(lambda ps: self._add_folders("raw", ps))
        self.fused_path_edit.foldersDropped.connect(lambda ps: self._add_folders("fused", ps))
        self.raw_path_edit.editingFinished.connect(self._on_path_edited)
        self.fused_path_edit.editingFinished.connect(self._on_path_edited)
        self.raw_path_edit.textChanged.connect(lambda _t: self._sync_chips_from_text("raw"))
        self.fused_path_edit.textChanged.connect(lambda _t: self._sync_chips_from_text("fused"))
        self.raw_chips_bar.removeRequested.connect(lambda p: self._remove_folder("raw", p))
        self.fused_chips_bar.removeRequested.connect(lambda p: self._remove_folder("fused", p))
        self.canvas.rawFoldersDropped.connect(lambda ps: self._add_folders("raw", ps))
        self.canvas.fusedFoldersDropped.connect(lambda ps: self._add_folders("fused", ps))
        self.canvas.wipeSplitChanged.connect(self._on_canvas_wipe_drag)
        self.canvas.zoomChanged.connect(self._on_canvas_zoom_changed)

        self.tp_slider.sliderPressed.connect(self._stop_playback)
        self.tp_slider.valueChanged.connect(self._on_tp_slider_changed)
        self.tp_spin.valueChanged.connect(self._on_tp_spin_changed)
        self.timeline_strip.timepointSelected.connect(self._on_timeline_selected)
        self.quality_panel.intraToggled.connect(self._on_intra_toggled)
        self.quality_panel.intraThresholdChanged.connect(self._on_quality_threshold_changed)
        self.quality_panel.intraRescanRequested.connect(lambda: self._start_intra_scan(force=True))
        self.quality_panel.intraStopRequested.connect(self._on_intra_stop_clicked)
        self.quality_panel.interToggled.connect(self._on_inter_toggled)
        self.quality_panel.interThresholdChanged.connect(self._on_quality_threshold_changed)
        self.quality_panel.interRescanRequested.connect(lambda: self._start_inter_scan(force=True))
        self.quality_panel.interStopRequested.connect(self._on_inter_stop_clicked)
        self.quality_panel.prevFlaggedRequested.connect(lambda: self._jump_flagged(-1))
        self.quality_panel.nextFlaggedRequested.connect(lambda: self._jump_flagged(1))
        self.save_frames_chk.toggled.connect(self.frame_format_combo.setEnabled)
        self.layer_mode_combo.currentIndexChanged.connect(self._on_layer_mode_changed)
        self.layer_slider.valueChanged.connect(self._on_layer_slider_changed)
        self.layer_index_spin.valueChanged.connect(self._on_layer_index_changed)
        self.layer_percent_spin.valueChanged.connect(self._on_layer_percent_changed)

        self.exclude_outliers_chk.toggled.connect(self._on_exclude_outliers_toggled)

        for sig in (
            self.layout_combo.currentIndexChanged, self.swap_sides_chk.toggled, self.align_combo.currentIndexChanged,
            self.wipe_motion_combo.currentIndexChanged, self.wipe_period_spin.valueChanged,
            self.wipe_split_slider.valueChanged, self.scale_bar_chk.toggled, self.watermark_chk.toggled,
            self.label_chk.toggled, self.label_text_edit.textChanged, self.ts_source_combo.currentIndexChanged,
            self.label_pos_combo.currentIndexChanged, self.label_size_spin.valueChanged, self.label_bg_chk.toggled,
            self.badges_chk.toggled, self.raw_badge_edit.textChanged, self.fused_badge_edit.textChanged,
            self.badge_pos_combo.currentIndexChanged,
        ):
            sig.connect(self._on_visual_option_changed)

        for sig in (self.start_tp_spin.valueChanged, self.end_tp_spin.valueChanged):
            sig.connect(self._on_range_changed)
        for sig in (
            self.stride_spin.valueChanged, self.hold_spin.valueChanged, self.fps_spin.valueChanged,
            self.format_combo.currentIndexChanged, self.quality_combo.currentIndexChanged,
            self.resolution_combo.currentIndexChanged,
        ):
            sig.connect(self._update_export_summary)


    # -- initialization from main window --

    def _init_scale_bar_from_window(self) -> dict:
        win = self._window
        cfg = scalebar_mod.export_cfg(win, "output") if win is not None else None
        if cfg:
            return dict(cfg)
        px = scalebar_mod.effective_px_um(win) if win is not None else None
        return {
            "px_um": float(px) if px else 1.0,
            "position": getattr(win, "scale_bar_position", "bottom-right") if win is not None else "bottom-right",
            "color": getattr(win, "scale_bar_color", "auto") if win is not None else "auto",
            "font_family": (getattr(win, "scale_bar_font_family", "") or None) if win is not None else None,
            "font_size": float(getattr(win, "scale_bar_font_size", 0.0) or 0.0) if win is not None else 0.0,
            "font_bold": bool(getattr(win, "scale_bar_font_bold", False)) if win is not None else False,
            "text_align": getattr(win, "scale_bar_text_align", "auto") if win is not None else "auto",
            "custom_x": getattr(win, "scale_bar_custom_x", 0.95) if win is not None else 0.95,
            "custom_y": getattr(win, "scale_bar_custom_y", 0.95) if win is not None else 0.95,
        }

    def _init_watermark_from_window(self) -> Optional[dict]:
        win = self._window
        if win is None:
            return None
        cfg = watermark_mod.config_from_window(win)
        return cfg.to_dict() if cfg is not None else None
