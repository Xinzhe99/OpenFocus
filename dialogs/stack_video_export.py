"""Options dialog for exporting an image stack as a video file."""
from __future__ import annotations

from concurrent.futures import Future
from typing import Optional

from PyQt6 import sip
from PyQt6.QtCore import QLocale, QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import stack_video_export
from core.stack_video_export import (
    DEFAULT_FPS,
    FPS_MAX,
    FPS_MIN,
    FPS_PRESETS,
    PLAYBACK_MODES,
    QUALITY_PRESETS,
    RESOLUTION_ORDER,
    VIDEO_BITRATE_MAX,
    VIDEO_DURATION_MAX,
    VIDEO_DURATION_MIN,
    VIDEO_FORMAT_ORDER,
    VIDEO_HOLD_MAX,
    VIDEO_LOOPS_MAX,
    VIDEO_STRIDE_MAX,
    VideoEncoderCapabilities,
    VideoExportOptions,
    compute_output_dimensions,
    format_label_key,
    smart_default_resolution,
)
from locales import trans
from ui.context_help import register_help_target
from utils.design_tokens import SPACE
from utils.ui_utils import size_dialog_to_content

SETTINGS_VIDEO_FPS_KEY = "export/video_fps"
SETTINGS_VIDEO_CONTAINER_KEY = "export/video_container"
SETTINGS_VIDEO_QUALITY_KEY = "export/video_quality"
SETTINGS_VIDEO_CODEC_KEY = "export/video_codec"
SETTINGS_VIDEO_TIMING_KEY = "export/video_timing_mode"
SETTINGS_VIDEO_QUALITY_MODE_KEY = "export/video_quality_mode"
SETTINGS_VIDEO_RESOLUTION_KEY = "export/video_resolution"
SETTINGS_VIDEO_PLAYBACK_KEY = "export/video_playback_mode"

_CUSTOM_MAX_EDGE = 8192


class _EncoderProbeSignals(QObject):
    finished = pyqtSignal(int, object, object)


class _EncoderProbeRunnable(QRunnable):
    def __init__(self, generation: int, prefer_ffmpeg: bool):
        super().__init__()
        self.generation = generation
        self.prefer_ffmpeg = prefer_ffmpeg
        self.signals = _EncoderProbeSignals()
        self.future: Future[VideoEncoderCapabilities] = Future()

    def run(self) -> None:
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            caps = stack_video_export.probe_video_encoder_capabilities(
                prefer_ffmpeg=self.prefer_ffmpeg,
            )
        except Exception as exc:
            self.future.set_exception(exc)
            if not sip.isdeleted(self.signals):
                self.signals.finished.emit(self.generation, None, exc)
            return
        self.future.set_result(caps)
        if not sip.isdeleted(self.signals):
            self.signals.finished.emit(self.generation, caps, None)


def _form_label(text: str) -> str:
    """Normalize form row labels so every row shares the active locale's colon."""
    stripped = text.rstrip()
    if not stripped or stripped.endswith((":", "：")):
        return stripped
    fmt = trans.t("video_export_format_label").rstrip()
    colon = "：" if fmt.endswith("：") else ":"
    return f"{stripped}{colon}"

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

_CODEC_KEYS = {
    "auto": "video_codec_auto",
    "h264": "video_codec_h264",
    "hevc": "video_codec_hevc",
    "h264_lossless": "video_codec_h264_lossless",
    "prores": "video_codec_prores",
    "vp9": "video_codec_vp9",
    "vp8": "video_codec_vp8",
    "mjpeg": "video_codec_mjpeg",
}


def _source_dimensions(size: tuple[int, int] | None) -> tuple[int, int] | None:
    if size is None or len(size) < 2:
        return None
    return max(1, int(size[0])), max(1, int(size[1]))


def _spin_box(parent, minimum: int, maximum: int, hint: str) -> QSpinBox:
    spin = QSpinBox(parent)
    spin.setRange(minimum, maximum)
    spin.setToolTip(trans.t(hint))
    spin.setKeyboardTracking(False)
    return spin


def _seconds_box(parent, minimum: float, maximum: float, hint: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setDecimals(2)
    spin.setRange(minimum, maximum)
    spin.setSuffix(trans.t("video_export_seconds_suffix"))
    spin.setToolTip(trans.t(hint))
    spin.setKeyboardTracking(False)
    return spin


class StackVideoExportDialog(QDialog):
    """Configure source frames, playback, and encoding for stack video export."""

    def __init__(
        self,
        parent=None,
        *,
        target_type: str = "registered",
        frame_count: int = 0,
        source_size: Optional[tuple[int, int]] = None,
        checked_frame_count: int | None = None,
        checked_source_size: tuple[int, int] | None = None,
        settings=None,
        has_ffmpeg: Optional[bool] = None,
    ):
        super().__init__(parent)
        self._target_type = "input" if str(target_type).lower() == "input" else "registered"
        self._frame_count = max(0, int(frame_count))
        self._source_size = _source_dimensions(source_size)
        self._checked_count = (
            self._frame_count
            if checked_frame_count is None
            else max(0, min(self._frame_count, int(checked_frame_count)))
        )
        self._checked_source_size = (self._source_size if checked_frame_count is None
                                     else _source_dimensions(checked_source_size))
        self._settings = settings
        self._prefer_ffmpeg = has_ffmpeg is not False
        self._capabilities: VideoEncoderCapabilities | None = None
        self._backend_probe: Future[VideoEncoderCapabilities] | None = None
        self._probe_generation = 0
        self._probe_signals: set[_EncoderProbeSignals] = set()

        self.setWindowTitle(trans.t("video_export_dialog_title"))
        self.setMinimumWidth(540)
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
        self.output_summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        card_layout.addWidget(self.output_summary_label)

        self.timing_notice_label = QLabel(self.summary_card)
        self.timing_notice_label.setObjectName("mutedLabel")
        self.timing_notice_label.setWordWrap(True)
        card_layout.addWidget(self.timing_notice_label)

        self.fallback_notice_label = QLabel(self.summary_card)
        self.fallback_notice_label.setObjectName("mutedLabel")
        self.fallback_notice_label.setWordWrap(True)
        backend_row = QHBoxLayout()
        backend_row.addWidget(self.fallback_notice_label, 1)
        self.ffmpeg_settings_button = QPushButton(trans.t("video_export_ffmpeg_settings"), self.summary_card)
        self.ffmpeg_settings_button.setObjectName("secondaryButton")
        self.ffmpeg_settings_button.setToolTip(trans.t("video_export_ffmpeg_settings_hint"))
        self.ffmpeg_settings_button.clicked.connect(self._configure_ffmpeg)
        backend_row.addWidget(self.ffmpeg_settings_button, 0, Qt.AlignmentFlag.AlignRight)
        card_layout.addLayout(backend_row)

        layout.addWidget(self.summary_card)

        scroll = QScrollArea(self)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self._scroll = scroll
        controls = QWidget(scroll)
        scroll.setWidget(controls)
        layout.addWidget(scroll, 1)

        form = QFormLayout(controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)

        self.skip_unchecked_check = QCheckBox(trans.t("video_export_skip_unchecked"), self)
        self.skip_unchecked_check.setToolTip(trans.t("video_export_skip_unchecked_hint"))
        form.addRow(self.skip_unchecked_check)

        self.timing_mode_combo = QComboBox(self)
        self.timing_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.timing_mode_combo.setAccessibleName(trans.t("video_export_timing_label"))
        self.timing_mode_combo.addItem(trans.t("video_export_timing_fps"), "fps")
        self.timing_mode_combo.addItem(trans.t("video_export_timing_duration"), "duration")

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
        timing_fields = QHBoxLayout()
        timing_fields.setSpacing(SPACE["sm"])
        timing_fields.addWidget(self.timing_mode_combo)
        self.fps_controls = QWidget(self)
        self.fps_controls.setLayout(fps_container)
        timing_fields.addWidget(self.fps_controls, 1)
        self.duration_spin = _seconds_box(
            self, VIDEO_DURATION_MIN, VIDEO_DURATION_MAX, "video_export_duration_hint",
        )
        self.duration_spin.setAccessibleName(trans.t("video_export_timing_duration"))
        timing_fields.addWidget(self.duration_spin, 1)
        self.fps_spin.setAccessibleName(trans.t("video_export_fps_label"))
        form.addRow(_form_label(trans.t("video_export_timing_label")), timing_fields)

        # Container / Format
        self.format_combo = QComboBox(self)
        for container in VIDEO_FORMAT_ORDER:
            self.format_combo.addItem(self._format_label(container), container)
        self.format_combo.setToolTip(trans.t("video_export_format_hint"))
        self.format_combo.setAccessibleName(trans.t("video_export_format_label"))
        form.addRow(_form_label(trans.t("video_export_format_label")), self.format_combo)
        self.codec_combo = QComboBox(self)
        self.codec_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.codec_combo.setToolTip(trans.t("video_export_codec_hint"))
        codec_label = trans.t("video_export_codec_label")
        self.codec_combo.setAccessibleName(codec_label)
        form.addRow(_form_label(codec_label), self.codec_combo)

        # Quality
        self.quality_combo = QComboBox(self)
        for quality_id in QUALITY_PRESETS:
            self.quality_combo.addItem(trans.t(_QUALITY_KEYS[quality_id]), quality_id)
        self.quality_combo.setToolTip(trans.t("video_export_quality_hint"))
        self.custom_quality_button = QToolButton(self)
        self.custom_quality_button.setObjectName("paramDisclosureButton")
        self.custom_quality_button.setCheckable(True)
        self.custom_quality_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.custom_quality_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.custom_quality_button.setText(trans.t("video_export_custom_quality"))
        quality_row = QHBoxLayout()
        quality_row.addWidget(self.quality_combo, 1)
        quality_row.addWidget(self.custom_quality_button)
        self.quality_combo.setAccessibleName(trans.t("video_export_quality_label"))
        form.addRow(trans.t("video_export_quality_label"), quality_row)

        self.quality_mode_combo = QComboBox(self)
        self.quality_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.quality_mode_combo.addItem(trans.t("video_export_quality_preset"), "preset")
        self.quality_mode_combo.addItem(trans.t("video_export_quality_crf"), "crf")
        self.quality_mode_combo.addItem(trans.t("video_export_quality_bitrate"), "bitrate")
        self.quality_mode_combo.setAccessibleName(trans.t("video_export_custom_quality"))
        self.crf_spin = _spin_box(self, 0, 63, "video_export_crf_hint")
        self.crf_spin.setAccessibleName(trans.t("video_export_quality_crf"))
        self.bitrate_spin = _spin_box(self, 1, VIDEO_BITRATE_MAX, "video_export_bitrate_hint")
        self.bitrate_spin.setAccessibleName(trans.t("video_export_quality_bitrate"))
        self.bitrate_spin.setSuffix(trans.t("video_export_bitrate_suffix"))
        custom_quality_row = QHBoxLayout()
        custom_quality_row.addWidget(self.quality_mode_combo)
        custom_quality_row.addWidget(self.crf_spin, 1)
        custom_quality_row.addWidget(self.bitrate_spin, 1)
        self.custom_quality_controls = QWidget(self)
        self.custom_quality_controls.setLayout(custom_quality_row)
        form.addRow(self.custom_quality_controls)

        # Resolution
        self.resolution_combo = QComboBox(self)
        for res_id in RESOLUTION_ORDER:
            self.resolution_combo.addItem(trans.t(_RESOLUTION_KEYS[res_id]), res_id)
        self.resolution_combo.addItem(trans.t("video_res_custom"), "custom")
        self.resolution_combo.setToolTip(trans.t("video_export_resolution_hint"))
        form.addRow(trans.t("video_export_resolution_label"), self.resolution_combo)
        self.max_edge_spin = _spin_box(self, 2, _CUSTOM_MAX_EDGE, "video_export_custom_resolution_hint")
        self.max_edge_spin.setSingleStep(2)
        long_edge_label = trans.t("video_export_long_edge")
        self.max_edge_spin.setAccessibleName(long_edge_label)
        form.addRow(_form_label(long_edge_label), self.max_edge_spin)

        def update_custom_size_row():
            form.setRowVisible(self.max_edge_spin, self.resolution_combo.currentData() == "custom")
            if self.isVisible():
                size_dialog_to_content(self, self._scroll, preferred_width=max(540, self.width()))

        # Playback Mode
        self.playback_combo = QComboBox(self)
        for mode_id in PLAYBACK_MODES:
            self.playback_combo.addItem(trans.t(_PLAYBACK_KEYS[mode_id]), mode_id)
        self.playback_combo.setToolTip(trans.t("video_export_playback_hint"))
        form.addRow(trans.t("video_export_playback_label"), self.playback_combo)

        self.stride_spin = _spin_box(self, 1, VIDEO_STRIDE_MAX, "video_export_stride_hint")
        self.loops_spin = _spin_box(self, 1, VIDEO_LOOPS_MAX, "video_export_loops_hint")
        self._add_paired_row(form, "video_export_stride", self.stride_spin, "video_export_loops", self.loops_spin)

        self.first_hold_spin = _seconds_box(self, 0, VIDEO_HOLD_MAX, "video_export_first_hold_hint")
        self.last_hold_spin = _seconds_box(self, 0, VIDEO_HOLD_MAX, "video_export_last_hold_hint")
        self._add_paired_row(
            form, "video_export_first_hold", self.first_hold_spin, "video_export_last_hold", self.last_hold_spin,
        )

        self.progress_bar_check = QCheckBox(trans.t("video_export_progress_bar"), self)
        self.progress_bar_check.setToolTip(trans.t("video_export_progress_bar_hint"))
        form.addRow(self.progress_bar_check)
        self.filename_timestamp_check = QCheckBox(trans.t("video_export_filename_timestamp"), self)
        self.filename_timestamp_check.setToolTip(trans.t("video_export_filename_timestamp_hint"))
        form.addRow(self.filename_timestamp_check)

        self._spin_preferences = (
            ("export/video_target_duration", self.duration_spin, 5.0),
            ("export/video_stride", self.stride_spin, 1),
            ("export/video_loops", self.loops_spin, 1),
            ("export/video_first_hold", self.first_hold_spin, 0.0),
            ("export/video_last_hold", self.last_hold_spin, 0.0),
            ("export/video_custom_crf", self.crf_spin, 20),
            ("export/video_bitrate_kbps", self.bitrate_spin, 5000),
            ("export/video_max_edge", self.max_edge_spin, 1920),
        )
        self._check_preferences = (
            ("export/video_skip_unchecked", self.skip_unchecked_check, True),
            ("export/video_progress_bar", self.progress_bar_check, False),
            ("export/video_filename_timestamp", self.filename_timestamp_check, False),
        )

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
        update_custom_size_row()

        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        self.format_combo.currentIndexChanged.connect(self._refresh_codecs)
        self.codec_combo.currentIndexChanged.connect(self._update_quality_controls)
        self.timing_mode_combo.currentIndexChanged.connect(self._update_timing_controls)
        self.quality_mode_combo.currentIndexChanged.connect(self._update_quality_controls)
        self.custom_quality_button.toggled.connect(self._update_quality_controls)
        self.quality_combo.currentIndexChanged.connect(self._update_summary)
        self.resolution_combo.currentIndexChanged.connect(update_custom_size_row)
        self.resolution_combo.currentIndexChanged.connect(self._update_summary)
        self.playback_combo.currentIndexChanged.connect(self._update_summary)
        self.skip_unchecked_check.toggled.connect(self._update_summary)
        for spin in (
            self.duration_spin, self.stride_spin, self.loops_spin, self.first_hold_spin, self.last_hold_spin,
            self.crf_spin, self.bitrate_spin,
            self.max_edge_spin,
        ):
            spin.valueChanged.connect(self._update_summary)

        self._sync_fps_preset_buttons()
        self._update_timing_controls()
        register_help_target(self, "stack_video_export")
        size_dialog_to_content(self, self._scroll, preferred_width=540)

    @staticmethod
    def _add_paired_row(form: QFormLayout, first_key: str, first: QWidget, second_key: str, second: QWidget) -> None:
        first_text = trans.t(first_key)
        first.setAccessibleName(first_text)
        second_text = trans.t(second_key)
        second.setAccessibleName(second_text)
        second_label = QLabel(_form_label(second_text))
        second_label.setBuddy(second)
        second_label.setToolTip(second.toolTip())
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACE["sm"])
        row.addWidget(first, 1)
        row.addSpacing(SPACE["sm"])
        row.addWidget(second_label)
        row.addWidget(second, 1)
        form.addRow(_form_label(first_text), row)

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

    @staticmethod
    def _read_setting(settings, key: str, default):
        try:
            return settings.value(key, default, type=type(default))
        except (TypeError, ValueError):
            return default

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

        for key, spin, default in self._spin_preferences:
            spin.setValue(self._read_setting(settings, key, default))
        for key, checkbox, default in self._check_preferences:
            checkbox.setChecked(self._read_setting(settings, key, default))

        source_size = self._selected_source_size()
        default_res = (
            smart_default_resolution(*source_size)
            if source_size is not None
            else "original"
        )
        saved_res = settings.value(SETTINGS_VIDEO_RESOLUTION_KEY, None)
        res_choice = str(saved_res).lower() if saved_res is not None and str(saved_res).strip() else default_res
        self._select_combo_data(self.resolution_combo, res_choice, default_res)

        playback = str(settings.value(SETTINGS_VIDEO_PLAYBACK_KEY, "forward") or "forward").lower()
        self._select_combo_data(self.playback_combo, playback, "forward")

        timing_mode = str(settings.value(SETTINGS_VIDEO_TIMING_KEY, "fps"))
        self._select_combo_data(self.timing_mode_combo, timing_mode, "fps")
        quality_mode = str(settings.value(SETTINGS_VIDEO_QUALITY_MODE_KEY, "preset"))
        self._select_combo_data(self.quality_mode_combo, quality_mode, "preset")
        self.custom_quality_button.setChecked(self.quality_mode_combo.currentData() != "preset")
        self._preferred_codec = str(settings.value(SETTINGS_VIDEO_CODEC_KEY, "auto"))
        self._populate_codecs(self._preferred_codec)
        self._update_quality_controls(update_summary=False)

    def save_preferences(self) -> None:
        opts = self.options()
        settings = self._get_settings()
        settings.setValue(SETTINGS_VIDEO_FPS_KEY, opts.fps)
        settings.setValue(SETTINGS_VIDEO_CONTAINER_KEY, opts.container)
        settings.setValue(SETTINGS_VIDEO_QUALITY_KEY, opts.quality)
        settings.setValue(SETTINGS_VIDEO_RESOLUTION_KEY, self.resolution_combo.currentData())
        settings.setValue(SETTINGS_VIDEO_PLAYBACK_KEY, opts.playback_mode)
        settings.setValue(SETTINGS_VIDEO_CODEC_KEY, opts.codec)
        settings.setValue(SETTINGS_VIDEO_TIMING_KEY, self.timing_mode_combo.currentData())
        settings.setValue(SETTINGS_VIDEO_QUALITY_MODE_KEY, self.quality_mode_combo.currentData())
        for key, spin, _default in self._spin_preferences:
            settings.setValue(key, spin.value())
        for key, checkbox, _default in self._check_preferences:
            settings.setValue(key, checkbox.isChecked())
        settings.sync()

    def done(self, result: int) -> None:
        if result == QDialog.DialogCode.Accepted:
            if not self._eligible_count() or not self._codec_selected():
                return
            self.save_preferences()
        self._stop_backend_probe()
        super().done(result)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._backend_probe is None:
            self._start_backend_probe()

    def _stop_backend_probe(self) -> None:
        self._probe_generation += 1
        if self._backend_probe is not None:
            self._backend_probe.cancel()
            self._backend_probe = None
        self._probe_signals.clear()

    def _start_backend_probe(self) -> None:
        self._stop_backend_probe()
        if self._codec_selected():
            self._preferred_codec = str(self.codec_combo.currentData())
        self._capabilities = None
        self._refresh_codecs()
        job = _EncoderProbeRunnable(self._probe_generation, self._prefer_ffmpeg)
        self._probe_signals.add(job.signals)
        job.signals.finished.connect(
            self._on_backend_probe_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self._backend_probe = job.future
        QThreadPool.globalInstance().start(job)

    def _on_backend_probe_finished(
        self,
        generation: int,
        capabilities: object,
        error: object,
    ) -> None:
        sender = self.sender()
        if isinstance(sender, _EncoderProbeSignals):
            self._probe_signals.discard(sender)
        if sip.isdeleted(self) or generation != self._probe_generation:
            return
        self._backend_probe = None
        if error is not None or not isinstance(capabilities, VideoEncoderCapabilities):
            self._capabilities = VideoEncoderCapabilities(False, frozenset(), frozenset())
        else:
            self._capabilities = capabilities
        self._refresh_codecs()

    def _auto_ffmpeg_codec(self, container: str) -> str | None:
        if self._capabilities is None:
            return None
        return stack_video_export.auto_video_codec(container, self._capabilities.ffmpeg_codecs(container))

    def _format_label(self, container: str) -> str:
        codec = self._auto_ffmpeg_codec(container)
        if codec == "vp8":
            return trans.t("video_fmt_webm_vp8")
        if codec is None and (self._capabilities is None or container not in self._capabilities.opencv_containers):
            return container.upper()
        return trans.t(format_label_key(container, has_ffmpeg=codec is not None))

    def _configure_ffmpeg(self) -> None:
        from dialogs.video_ffmpeg import choose_video_ffmpeg

        if choose_video_ffmpeg(self):
            self._prefer_ffmpeg = True
            self._start_backend_probe()

    def _populate_codecs(self, preferred: str) -> None:
        container = str(self.format_combo.currentData() or "mp4")
        capabilities = self._capabilities
        available = capabilities.ffmpeg_codecs(container) if capabilities is not None else ()
        if capabilities is not None and (
            self._auto_ffmpeg_codec(container) is not None or container in capabilities.opencv_containers
        ):
            available = ("auto", *available)
        with QSignalBlocker(self.codec_combo):
            self.codec_combo.clear()
            for codec in ("auto", *stack_video_export.compatible_video_codecs(container)):
                label = trans.t(_CODEC_KEYS[codec])
                reason = ""
                if capabilities is not None and codec not in available:
                    if codec == "auto":
                        reason = trans.t("video_export_auto_unavailable")
                    elif not capabilities.has_ffmpeg:
                        reason = trans.t("video_export_codec_ffmpeg_missing")
                    else:
                        reason = trans.t("video_export_codec_encoder_missing")
                self.codec_combo.addItem(f"{label} — {reason}" if reason else label, codec)
                index = self.codec_combo.count() - 1
                item = self.codec_combo.model().item(index)
                item.setEnabled(codec in available)
                item.setSelectable(codec in available)
                if reason:
                    item.setToolTip(reason)
            if preferred in available:
                self.codec_combo.setCurrentIndex(self.codec_combo.findData(preferred))
            else:
                self.codec_combo.setCurrentIndex(0 if "auto" in available else -1)

    def _codec_selected(self) -> bool:
        index = self.codec_combo.currentIndex()
        return self._capabilities is not None and index >= 0 and self.codec_combo.model().item(index).isEnabled()

    def _refresh_codecs(self) -> None:
        self._populate_codecs(str(self.codec_combo.currentData() or self._preferred_codec))
        self._update_quality_controls()

    def _update_quality_controls(self, *, update_summary: bool = True) -> None:
        container = str(self.format_combo.currentData() or "mp4")
        codec = self.codec_combo.currentData() if self._codec_selected() else None
        active_codec = self._auto_ffmpeg_codec(container) if codec == "auto" else codec
        limit = stack_video_export.video_codec_crf_limit(container, active_codec) if active_codec is not None else None
        for index, fmt in enumerate(VIDEO_FORMAT_ORDER):
            label = self._format_label(fmt) if fmt != container or codec in ("auto", None) else fmt.upper()
            if self.format_combo.itemText(index) != label:
                self.format_combo.setItemText(index, label)
        notice = ""
        if self._capabilities is None:
            notice = trans.t("video_export_checking_encoders")
        elif codec is None:
            notice = self.codec_combo.currentData(Qt.ItemDataRole.ToolTipRole) or trans.t("video_export_auto_unavailable")
        elif active_codec is None:
            notice = trans.t("video_export_opencv_quality_note")
        self.fallback_notice_label.setText(notice)
        self.fallback_notice_label.setVisible(bool(notice))
        custom_supported = active_codec is not None and limit is not None
        self.custom_quality_button.setEnabled(custom_supported)
        mode = self.quality_mode_combo.currentData() if custom_supported else "preset"
        opened = custom_supported and self.custom_quality_button.isChecked()
        self.custom_quality_button.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        button_text = (
            self.quality_mode_combo.currentText()
            if not opened and mode != "preset"
            else trans.t("video_export_custom_quality")
        )
        self.custom_quality_button.setText(button_text)
        self.custom_quality_controls.setVisible(opened)
        self.crf_spin.setVisible(mode == "crf")
        self.bitrate_spin.setVisible(mode == "bitrate")
        if custom_supported and limit is not None:
            with QSignalBlocker(self.crf_spin):
                self.crf_spin.setMaximum(limit)

        preset_supported = active_codec is not None and active_codec not in ("h264_lossless", "prores")
        self.quality_combo.setEnabled(preset_supported and mode == "preset")
        if codec is None:
            hint = "video_export_custom_unavailable"
        elif active_codec is None:
            hint = "video_export_opencv_quality_note"
        elif not preset_supported:
            hint = "video_export_codec_fixed_quality"
        else:
            hint = "video_export_quality_hint"
        self.quality_combo.setToolTip(trans.t(hint))
        custom_hint = "video_export_custom_quality_hint" if custom_supported else "video_export_custom_unavailable"
        self.custom_quality_button.setToolTip(trans.t(custom_hint))
        if update_summary:
            self._update_summary()

    def _update_timing_controls(self) -> None:
        by_duration = self.timing_mode_combo.currentData() == "duration"
        self.fps_controls.setVisible(not by_duration)
        self.duration_spin.setVisible(by_duration)
        self._update_summary()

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

    def _eligible_count(self) -> int:
        return self._checked_count if self.skip_unchecked_check.isChecked() else self._frame_count

    def _selected_source_size(self) -> tuple[int, int] | None:
        if not self._eligible_count():
            return None
        return self._checked_source_size if self.skip_unchecked_check.isChecked() else self._source_size

    def _resolution_settings(self) -> tuple[str, int | None]:
        resolution = str(self.resolution_combo.currentData() or "original")
        if resolution == "custom":
            limit = self.max_edge_spin.value()
            return "original", limit - limit % 2
        return resolution, None

    def output_dimensions(self) -> Optional[tuple[int, int, bool]]:
        source_size = self._selected_source_size()
        if source_size is None:
            return None
        resolution, max_edge = self._resolution_settings()
        return compute_output_dimensions(*source_size, resolution, max_edge=max_edge)

    def effective_frames(self) -> int:
        return stack_video_export.plan_video_timing(self._eligible_count(), self.options()).frame_count

    def duration_seconds(self) -> float:
        return stack_video_export.plan_video_timing(self._eligible_count(), self.options()).duration_seconds

    def _update_summary(self) -> None:
        stack_name = trans.t(
            "menu_input_stack" if self._target_type == "input" else "menu_registered_stack"
        )
        count = self._eligible_count()
        opts = self.options()
        source_size = self._selected_source_size()
        if source_size is not None:
            stack_summary = trans.t("video_export_summary_stack").format(
                stack=stack_name, count=count, width=source_size[0], height=source_size[1],
            )
        else:
            stack_summary = trans.t("video_export_summary_stack_nosize").format(stack=stack_name, count=count)
        if count and opts.stride > 1:
            stack_summary += trans.t("video_export_summary_stride").format(stride=opts.stride)
        self.stack_summary_label.setText(stack_summary)

        self.export_btn.setEnabled(count > 0 and self._codec_selected())
        if not count:
            message = "video_export_all_unchecked" if self._frame_count else "video_export_no_frames"
            self.output_summary_label.setText(trans.t(message))
            self.timing_notice_label.hide()
            return

        timing = stack_video_export.plan_video_timing(count, opts)
        fps = f"{timing.fps:.3f}".rstrip("0")
        if fps.endswith("."):
            fps += "0"
        duration = f"{timing.duration_seconds:.2f}"
        dims = self.output_dimensions()
        if dims is not None:
            out_w, out_h, even_adjusted = dims
            even_note = f" ({trans.t('video_export_even_aligned')})" if even_adjusted else ""
            summary = trans.t("video_export_summary_output").format(
                width=out_w, height=out_h, even_note=even_note,
                frames=timing.frame_count, duration=duration, fps=fps,
            )
            estimated_bytes = stack_video_export.estimate_video_size_bytes(timing, out_w, out_h, opts)
            summary += trans.t("video_export_summary_filesize").format(
                size=QLocale().formattedDataSize(estimated_bytes, 1),
            )
        else:
            summary = trans.t("video_export_summary_output_nosize").format(
                frames=timing.frame_count, duration=duration, fps=fps,
            )
        self.output_summary_label.setText(summary)

        notice = ""
        requested = opts.target_duration
        if requested is not None and abs(requested - timing.duration_seconds) >= 0.005:
            limited = (
                timing.fps == FPS_MIN and timing.duration_seconds < requested
                or timing.fps == FPS_MAX and timing.duration_seconds > requested
            )
            key = "video_export_duration_limited" if limited else "video_export_duration_rounded"
            notice = trans.t(key).format(fps=fps, duration=duration)
        self.timing_notice_label.setText(notice)
        self.timing_notice_label.setVisible(bool(notice))

    def options(self) -> VideoExportOptions:
        quality_mode = self.quality_mode_combo.currentData() if self.custom_quality_button.isEnabled() else "preset"
        resolution, max_edge = self._resolution_settings()
        return VideoExportOptions(
            fps=float(self.fps_spin.value()),
            container=str(self.format_combo.currentData() or "mp4"),
            quality=str(self.quality_combo.currentData() or "balanced"),
            resolution=resolution,
            max_edge=max_edge,
            playback_mode=str(self.playback_combo.currentData() or "forward"),
            skip_unchecked=self.skip_unchecked_check.isChecked(),
            stride=self.stride_spin.value(),
            target_duration=self.duration_spin.value() if self.timing_mode_combo.currentData() == "duration" else None,
            first_hold=self.first_hold_spin.value(),
            last_hold=self.last_hold_spin.value(),
            loops=self.loops_spin.value(),
            codec=str(self.codec_combo.currentData() or "auto"),
            custom_crf=self.crf_spin.value() if quality_mode == "crf" else None,
            bitrate_kbps=self.bitrate_spin.value() if quality_mode == "bitrate" else None,
            progress_bar=self.progress_bar_check.isChecked(),
            filename_timestamp=self.filename_timestamp_check.isChecked(),
        ).normalized()
