"""Options dialog for exporting an image stack as a video file."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from core.stack_video_export import (
    DEFAULT_FPS,
    FPS_MAX,
    FPS_MIN,
    FPS_PRESETS,
    PLAYBACK_MODES,
    QUALITY_PRESETS,
    RESOLUTION_ORDER,
    VIDEO_FORMAT_ORDER,
    VideoExportOptions,
    compute_duration_seconds,
    compute_output_dimensions,
    effective_frame_count,
    format_label_key,
    has_ffmpeg_backend,
    smart_default_resolution,
)
from locales import trans
from ui.context_help import register_help_target

SETTINGS_VIDEO_FPS_KEY = "export/video_fps"
SETTINGS_VIDEO_CONTAINER_KEY = "export/video_container"
SETTINGS_VIDEO_QUALITY_KEY = "export/video_quality"
SETTINGS_VIDEO_RESOLUTION_KEY = "export/video_resolution"
SETTINGS_VIDEO_PLAYBACK_KEY = "export/video_playback_mode"

_QUALITY_KEYS = {
    "high": "video_quality_high",
    "balanced": "video_quality_balanced",
    "compact": "video_quality_compact",
}

_RESOLUTION_KEYS = {
    "original": "video_res_original",
    "4k": "video_res_4k",
    "1080p": "video_res_1080p",
    "720p": "video_res_720p",
}

_PLAYBACK_KEYS = {
    "forward": "video_playback_forward",
    "ping_pong": "video_playback_ping_pong",
    "reverse": "video_playback_reverse",
}


class StackVideoExportDialog(QDialog):
    """Configure FPS, format, quality, resolution, and playback mode for stack video export."""

    def __init__(
        self,
        parent=None,
        *,
        target_type: str = "registered",
        frame_count: int = 0,
        source_size: Optional[tuple[int, int]] = None,
        settings=None,
        has_ffmpeg: Optional[bool] = None,
    ):
        super().__init__(parent)
        self._target_type = "input" if str(target_type).lower() == "input" else "registered"
        self._frame_count = max(0, int(frame_count))
        if source_size is not None and len(source_size) >= 2:
            self._source_size: Optional[tuple[int, int]] = (
                max(1, int(source_size[0])),
                max(1, int(source_size[1])),
            )
        else:
            self._source_size = None
        self._settings = settings
        self._has_ffmpeg = has_ffmpeg_backend() if has_ffmpeg is None else bool(has_ffmpeg)

        self.setWindowTitle(trans.t("video_export_dialog_title"))
        self.setMinimumWidth(460)
        self.setToolTip(trans.t("video_export_dialog_hint"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        # Live dynamic stack & output summary card (uses shared QFrame#card style).
        self.summary_card = QFrame(self)
        self.summary_card.setObjectName("card")
        card_layout = QVBoxLayout(self.summary_card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(4)

        self.stack_summary_label = QLabel(self.summary_card)
        self.stack_summary_label.setWordWrap(True)
        card_layout.addWidget(self.stack_summary_label)

        self.output_summary_label = QLabel(self.summary_card)
        self.output_summary_label.setObjectName("mutedLabel")
        self.output_summary_label.setWordWrap(True)
        card_layout.addWidget(self.output_summary_label)

        self.fallback_notice_label = QLabel(self.summary_card)
        self.fallback_notice_label.setObjectName("mutedLabel")
        self.fallback_notice_label.setWordWrap(True)
        self.fallback_notice_label.setText(trans.t("video_export_opencv_quality_note"))
        self.fallback_notice_label.setVisible(not self._has_ffmpeg)
        card_layout.addWidget(self.fallback_notice_label)

        layout.addWidget(self.summary_card)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)

        # Custom FPS spinbox + neutral preset toggle buttons
        fps_container = QVBoxLayout()
        fps_container.setContentsMargins(0, 0, 0, 0)
        fps_container.setSpacing(6)

        self.fps_spin = QDoubleSpinBox(self)
        self.fps_spin.setRange(FPS_MIN, FPS_MAX)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSingleStep(1.0)
        self.fps_spin.setSuffix(" FPS")
        self.fps_spin.setToolTip(trans.t("video_export_fps_hint"))
        fps_container.addWidget(self.fps_spin)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(4)
        self.fps_preset_buttons: dict[int, QToolButton] = {}
        for preset in FPS_PRESETS:
            btn = QToolButton(self)
            btn.setObjectName("paramDisclosureButton")
            btn.setCheckable(True)
            btn.setText(str(preset))
            btn.setToolTip(trans.t("video_export_fps_preset_hint").format(fps=preset))
            btn.clicked.connect(lambda _checked=False, value=preset: self._apply_fps_preset(value))
            preset_row.addWidget(btn)
            self.fps_preset_buttons[preset] = btn
        preset_row.addStretch(1)
        fps_container.addLayout(preset_row)
        form.addRow(trans.t("video_export_fps_label"), fps_container)

        # Container / Format
        self.format_combo = QComboBox(self)
        for fmt_id in VIDEO_FORMAT_ORDER:
            label_key = format_label_key(fmt_id, has_ffmpeg=self._has_ffmpeg)
            self.format_combo.addItem(trans.t(label_key), fmt_id)
        self.format_combo.setToolTip(trans.t("video_export_format_hint"))
        form.addRow(trans.t("video_export_format_label"), self.format_combo)

        # Quality
        self.quality_combo = QComboBox(self)
        for quality_id in QUALITY_PRESETS:
            self.quality_combo.addItem(trans.t(_QUALITY_KEYS[quality_id]), quality_id)
        if self._has_ffmpeg:
            self.quality_combo.setToolTip(trans.t("video_export_quality_hint"))
        else:
            self.quality_combo.setEnabled(False)
            self.quality_combo.setToolTip(trans.t("video_export_opencv_quality_note"))
        form.addRow(trans.t("video_export_quality_label"), self.quality_combo)

        # Resolution
        self.resolution_combo = QComboBox(self)
        for res_id in RESOLUTION_ORDER:
            self.resolution_combo.addItem(trans.t(_RESOLUTION_KEYS[res_id]), res_id)
        self.resolution_combo.setToolTip(trans.t("video_export_resolution_hint"))
        form.addRow(trans.t("video_export_resolution_label"), self.resolution_combo)

        # Playback Mode
        self.playback_combo = QComboBox(self)
        for mode_id in PLAYBACK_MODES:
            self.playback_combo.addItem(trans.t(_PLAYBACK_KEYS[mode_id]), mode_id)
        self.playback_combo.setToolTip(trans.t("video_export_playback_hint"))
        form.addRow(trans.t("video_export_playback_label"), self.playback_combo)

        layout.addLayout(form)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton(trans.t("btn_cancel"), self)
        self.cancel_btn.setObjectName("secondaryButton")
        self.cancel_btn.clicked.connect(self.reject)

        self.export_btn = QPushButton(trans.t("video_export_btn"), self)
        self.export_btn.setObjectName("primaryButton")
        self.export_btn.setDefault(True)
        self.export_btn.clicked.connect(self.accept)

        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.export_btn)
        layout.addLayout(btn_row)

        self._load_preferences()

        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        self.format_combo.currentIndexChanged.connect(self._update_summary)
        self.quality_combo.currentIndexChanged.connect(self._update_summary)
        self.resolution_combo.currentIndexChanged.connect(self._update_summary)
        self.playback_combo.currentIndexChanged.connect(self._update_summary)

        self._sync_fps_preset_buttons()
        self._update_summary()
        register_help_target(self, "stack_video_export")

    def _get_settings(self):
        if self._settings is not None:
            return self._settings
        from utils.settings_store import get_settings

        return get_settings()

    def _select_combo_data(self, combo: QComboBox, value: str, fallback: str) -> None:
        idx = combo.findData(value)
        if idx < 0:
            idx = combo.findData(fallback)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _load_preferences(self) -> None:
        settings = self._get_settings()

        raw_fps = settings.value(SETTINGS_VIDEO_FPS_KEY, DEFAULT_FPS)
        try:
            fps = float(raw_fps)
        except (TypeError, ValueError):
            fps = DEFAULT_FPS
        self.fps_spin.setValue(max(FPS_MIN, min(FPS_MAX, fps)))

        container = str(settings.value(SETTINGS_VIDEO_CONTAINER_KEY, "mp4") or "mp4").lower()
        self._select_combo_data(self.format_combo, container, "mp4")

        quality = str(settings.value(SETTINGS_VIDEO_QUALITY_KEY, "balanced") or "balanced").lower()
        self._select_combo_data(self.quality_combo, quality, "balanced")

        default_res = (
            smart_default_resolution(self._source_size[0], self._source_size[1])
            if self._source_size is not None
            else "original"
        )
        saved_res = settings.value(SETTINGS_VIDEO_RESOLUTION_KEY, None)
        res_choice = str(saved_res).lower() if saved_res is not None and str(saved_res).strip() else default_res
        self._select_combo_data(self.resolution_combo, res_choice, default_res)

        playback = str(settings.value(SETTINGS_VIDEO_PLAYBACK_KEY, "forward") or "forward").lower()
        self._select_combo_data(self.playback_combo, playback, "forward")

    def save_preferences(self) -> None:
        opts = self.options()
        settings = self._get_settings()
        settings.setValue(SETTINGS_VIDEO_FPS_KEY, opts.fps)
        settings.setValue(SETTINGS_VIDEO_CONTAINER_KEY, opts.container)
        settings.setValue(SETTINGS_VIDEO_QUALITY_KEY, opts.quality)
        settings.setValue(SETTINGS_VIDEO_RESOLUTION_KEY, opts.resolution)
        settings.setValue(SETTINGS_VIDEO_PLAYBACK_KEY, opts.playback_mode)
        settings.sync()

    def accept(self) -> None:
        self.save_preferences()
        super().accept()

    def _apply_fps_preset(self, preset: int) -> None:
        self.fps_spin.setValue(float(preset))
        self._sync_fps_preset_buttons()

    def _on_fps_changed(self, _value: float) -> None:
        self._sync_fps_preset_buttons()
        self._update_summary()

    def _sync_fps_preset_buttons(self) -> None:
        current = float(self.fps_spin.value())
        for preset, btn in self.fps_preset_buttons.items():
            matched = abs(current - float(preset)) < 1e-6
            btn.setChecked(matched)

    def output_dimensions(self) -> Optional[tuple[int, int, bool]]:
        if self._source_size is None:
            return None
        res_id = str(self.resolution_combo.currentData() or "original")
        return compute_output_dimensions(self._source_size[0], self._source_size[1], res_id)

    def effective_frames(self) -> int:
        mode = str(self.playback_combo.currentData() or "forward")
        return effective_frame_count(self._frame_count, mode)

    def duration_seconds(self) -> float:
        mode = str(self.playback_combo.currentData() or "forward")
        return compute_duration_seconds(self._frame_count, float(self.fps_spin.value()), mode)

    def _update_summary(self) -> None:
        stack_name = trans.t(
            "menu_input_stack" if self._target_type == "input" else "menu_registered_stack"
        )
        if self._source_size is not None:
            src_w, src_h = self._source_size
            self.stack_summary_label.setText(
                trans.t("video_export_summary_stack").format(
                    stack=stack_name,
                    count=self._frame_count,
                    width=src_w,
                    height=src_h,
                )
            )
        else:
            self.stack_summary_label.setText(
                trans.t("video_export_summary_stack_nosize").format(
                    stack=stack_name,
                    count=self._frame_count,
                )
            )

        eff_frames = self.effective_frames()
        duration = self.duration_seconds()
        fps_val = float(self.fps_spin.value())
        dims = self.output_dimensions()
        if dims is not None:
            out_w, out_h, even_adjusted = dims
            even_note = f" ({trans.t('video_export_even_aligned')})" if even_adjusted else ""
            self.output_summary_label.setText(
                trans.t("video_export_summary_output").format(
                    width=out_w,
                    height=out_h,
                    even_note=even_note,
                    frames=eff_frames,
                    duration=f"{duration:.1f}",
                    fps=f"{fps_val:.1f}",
                )
            )
        else:
            self.output_summary_label.setText(
                trans.t("video_export_summary_output_nosize").format(
                    frames=eff_frames,
                    duration=f"{duration:.1f}",
                    fps=f"{fps_val:.1f}",
                )
            )

    def options(self) -> VideoExportOptions:
        return VideoExportOptions(
            fps=float(self.fps_spin.value()),
            container=str(self.format_combo.currentData() or "mp4"),
            quality=str(self.quality_combo.currentData() or "balanced"),
            resolution=str(self.resolution_combo.currentData() or "original"),
            playback_mode=str(self.playback_combo.currentData() or "forward"),
        ).normalized()
