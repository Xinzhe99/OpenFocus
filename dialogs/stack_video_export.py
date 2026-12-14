"""Options dialog for exporting an image stack as a video file."""
from __future__ import annotations

from concurrent.futures import Future
from typing import Optional

from PyQt6 import sip
from PyQt6.QtCore import QLocale, QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractScrollArea, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFormLayout, QFrame, QLabel, QScrollArea, QSpinBox, QToolButton, QWidget,
)

from core import stack_video_export
from core.stack_video_export import (
    DEFAULT_FPS, FPS_MAX, FPS_MIN, FPS_PRESETS, PLAYBACK_MODES, QUALITY_PRESETS,
    RESOLUTION_ORDER, VIDEO_BITRATE_MAX, VIDEO_DURATION_MAX, VIDEO_DURATION_MIN,
    VIDEO_FORMAT_ORDER, VIDEO_HOLD_MAX, VIDEO_LOOPS_MAX, VIDEO_STRIDE_MAX,
    VideoEncoderCapabilities, VideoExportOptions, compute_output_dimensions,
    format_label_key, smart_default_resolution,
)
from locales import trans
from ui._qt_builders import button_bar, make_button, make_card, make_hbox, make_vbox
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

_QUALITY_KEYS = {"high": "video_quality_high", "balanced": "video_quality_balanced", "compact": "video_quality_compact"}
_RESOLUTION_KEYS = {"original": "video_res_original", "4k": "video_res_4k", "1080p": "video_res_1080p", "720p": "video_res_720p"}
_PLAYBACK_KEYS = {"forward": "video_playback_forward", "ping_pong": "video_playback_ping_pong", "reverse": "video_playback_reverse"}
_CODEC_KEYS = {
    "auto": "video_codec_auto", "h264": "video_codec_h264", "hevc": "video_codec_hevc",
    "h264_lossless": "video_codec_h264_lossless", "prores": "video_codec_prores",
    "vp9": "video_codec_vp9", "vp8": "video_codec_vp8", "mjpeg": "video_codec_mjpeg",
}


class _EncoderProbeSignals(QObject):
    finished = pyqtSignal(int, object, object)


class _EncoderProbeRunnable(QRunnable):
    def __init__(self, generation: int, prefer_ffmpeg: bool):
        super().__init__()
        self.generation, self.prefer_ffmpeg = generation, prefer_ffmpeg
        self.signals = _EncoderProbeSignals()
        self.future: Future[VideoEncoderCapabilities] = Future()

    def run(self) -> None:
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            caps = stack_video_export.probe_video_encoder_capabilities(prefer_ffmpeg=self.prefer_ffmpeg)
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
    return f"{stripped}{'：' if trans.t('video_export_format_label').rstrip().endswith('：') else ':'}"


def _source_dimensions(size: tuple[int, int] | None) -> tuple[int, int] | None:
    return (max(1, int(size[0])), max(1, int(size[1]))) if size is not None and len(size) >= 2 else None


def _spin_box(parent, minimum: int, maximum: int, hint: str, *, suffix: str = "", step: int = 1) -> QSpinBox:
    spin = QSpinBox(parent, singleStep=step, keyboardTracking=False)
    spin.setRange(minimum, maximum)
    spin.setToolTip(trans.t(hint))
    if suffix:
        spin.setSuffix(suffix)
    return spin


def _seconds_box(parent, minimum: float, maximum: float, hint: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent, decimals=2, keyboardTracking=False, suffix=trans.t("video_export_seconds_suffix"))
    spin.setRange(minimum, maximum)
    spin.setToolTip(trans.t(hint))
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
            self._frame_count if checked_frame_count is None
            else max(0, min(self._frame_count, int(checked_frame_count)))
        )
        self._checked_source_size = self._source_size if checked_frame_count is None else _source_dimensions(checked_source_size)
        self._settings = settings
        self._prefer_ffmpeg = has_ffmpeg is not False
        self._capabilities: VideoEncoderCapabilities | None = None
        self._backend_probe: Future[VideoEncoderCapabilities] | None = None
        self._probe_generation = 0
        self._probe_signals: set[_EncoderProbeSignals] = set()

        self.setWindowTitle(trans.t("video_export_dialog_title"))
        self.setMinimumWidth(540)
        self.setToolTip(trans.t("video_export_dialog_hint"))
        layout = make_vbox(self, margins=(16, 14, 16, 14), spacing=12)

        self.summary_card, card_layout = make_card("card", margins=(12, 10, 12, 10), spacing=4)
        self.stack_summary_label = QLabel(self.summary_card, wordWrap=True)
        card_layout.addWidget(self.stack_summary_label)
        self.output_summary_label = self._muted_label(card_layout, selectable=True)
        self.timing_notice_label = self._muted_label(card_layout)
        self.fallback_notice_label = QLabel(self.summary_card, wordWrap=True, objectName="mutedLabel")
        backend_row = make_hbox()
        backend_row.addWidget(self.fallback_notice_label, 1)
        self.ffmpeg_settings_button = make_button(
            trans.t("video_export_ffmpeg_settings"), self._configure_ffmpeg,
            object_name="secondaryButton", tooltip=trans.t("video_export_ffmpeg_settings_hint"),
            parent=self.summary_card,
        )
        backend_row.addWidget(self.ffmpeg_settings_button, 0, Qt.AlignmentFlag.AlignRight)
        card_layout.addLayout(backend_row)
        layout.addWidget(self.summary_card)

        self._scroll = scroll = QScrollArea(self, widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        controls = QWidget(scroll)
        scroll.setWidget(controls)
        layout.addWidget(scroll, 1)

        form = QFormLayout(
            controls, rowWrapPolicy=QFormLayout.RowWrapPolicy.WrapLongRows,
            fieldGrowthPolicy=QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow,
            horizontalSpacing=12, verticalSpacing=6,
        )
        form.setContentsMargins(0, 0, 0, 0)

        self.skip_unchecked_check = self._check("video_export_skip_unchecked", "video_export_skip_unchecked_hint")
        form.addRow(self.skip_unchecked_check)

        self.timing_mode_combo = self._combo(
            (("fps", "video_export_timing_fps"), ("duration", "video_export_timing_duration")),
            name_key="video_export_timing_label", adjust_contents=True,
        )
        fps_container = make_vbox(margins=0, spacing=6)
        self.fps_spin = QDoubleSpinBox(self, decimals=1, singleStep=1.0, suffix=" FPS")
        self.fps_spin.setRange(FPS_MIN, FPS_MAX)
        self.fps_spin.setToolTip(trans.t("video_export_fps_hint"))
        self.fps_spin.setAccessibleName(trans.t("video_export_fps_label"))
        fps_container.addWidget(self.fps_spin)

        preset_row = make_hbox(margins=0, spacing=4)
        self.fps_preset_buttons: dict[int, QToolButton] = {}
        for preset in FPS_PRESETS:
            btn = QToolButton(self, checkable=True, text=str(preset), objectName="paramDisclosureButton")
            btn.setToolTip(trans.t("video_export_fps_preset_hint").format(fps=preset))
            btn.clicked.connect(lambda _checked=False, value=preset: self._apply_fps_preset(value))
            preset_row.addWidget(btn)
            self.fps_preset_buttons[preset] = btn
        preset_row.addStretch(1)
        fps_container.addLayout(preset_row)

        timing_fields = make_hbox(spacing=SPACE["sm"])
        timing_fields.addWidget(self.timing_mode_combo)
        self.fps_controls = QWidget(self)
        self.fps_controls.setLayout(fps_container)
        timing_fields.addWidget(self.fps_controls, 1)
        self.duration_spin = _seconds_box(self, VIDEO_DURATION_MIN, VIDEO_DURATION_MAX, "video_export_duration_hint")
        self.duration_spin.setAccessibleName(trans.t("video_export_timing_duration"))
        timing_fields.addWidget(self.duration_spin, 1)
        form.addRow(_form_label(trans.t("video_export_timing_label")), timing_fields)

        self.playback_combo = self._combo([(m, _PLAYBACK_KEYS[m]) for m in PLAYBACK_MODES], tip_key="video_export_playback_hint")
        form.addRow(_form_label(trans.t("video_export_playback_label")), self.playback_combo)

        self.format_combo = self._combo(
            [(c, None, self._format_label(c)) for c in VIDEO_FORMAT_ORDER],
            tip_key="video_export_format_hint", name_key="video_export_format_label",
        )
        form.addRow(_form_label(trans.t("video_export_format_label")), self.format_combo)

        self.codec_combo = self._combo((), tip_key="video_export_codec_hint", name_key="video_export_codec_label", adjust_contents=True)
        form.addRow(_form_label(trans.t("video_export_codec_label")), self.codec_combo)

        self.quality_combo = self._combo(
            [(q, _QUALITY_KEYS[q]) for q in QUALITY_PRESETS],
            tip_key="video_export_quality_hint", name_key="video_export_quality_label",
        )
        self.custom_quality_button = QToolButton(
            self, checkable=True, objectName="paramDisclosureButton", text=trans.t("video_export_custom_quality"),
            focusPolicy=Qt.FocusPolicy.StrongFocus, toolButtonStyle=Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        quality_row = make_hbox()
        quality_row.addWidget(self.quality_combo, 1)
        quality_row.addWidget(self.custom_quality_button)
        form.addRow(_form_label(trans.t("video_export_quality_label")), quality_row)

        self.quality_mode_combo = self._combo(
            (("preset", "video_export_quality_preset"), ("crf", "video_export_quality_crf"), ("bitrate", "video_export_quality_bitrate")),
            name_key="video_export_custom_quality", adjust_contents=True,
        )
        self.crf_spin = _spin_box(self, 0, 63, "video_export_crf_hint")
        self.crf_spin.setAccessibleName(trans.t("video_export_quality_crf"))
        self.bitrate_spin = _spin_box(self, 1, VIDEO_BITRATE_MAX, "video_export_bitrate_hint", suffix=trans.t("video_export_bitrate_suffix"))
        self.bitrate_spin.setAccessibleName(trans.t("video_export_quality_bitrate"))
        custom_quality_row = make_hbox()
        custom_quality_row.addWidget(self.quality_mode_combo)
        custom_quality_row.addWidget(self.crf_spin, 1)
        custom_quality_row.addWidget(self.bitrate_spin, 1)
        self.custom_quality_controls = QWidget(self)
        self.custom_quality_controls.setLayout(custom_quality_row)
        form.addRow(self.custom_quality_controls)

        self.resolution_combo = self._combo(
            [(r, _RESOLUTION_KEYS[r]) for r in RESOLUTION_ORDER] + [("custom", "video_res_custom")],
            tip_key="video_export_resolution_hint",
        )
        form.addRow(_form_label(trans.t("video_export_resolution_label")), self.resolution_combo)
        self.max_edge_spin = _spin_box(self, 2, _CUSTOM_MAX_EDGE, "video_export_custom_resolution_hint", step=2)
        self.max_edge_spin.setAccessibleName(trans.t("video_export_long_edge"))
        form.addRow(_form_label(trans.t("video_export_long_edge")), self.max_edge_spin)

        def update_custom_size_row():
            form.setRowVisible(self.max_edge_spin, self.resolution_combo.currentData() == "custom")
            if self.isVisible():
                size_dialog_to_content(self, self._scroll, preferred_width=max(540, self.width()))

        self.stride_spin = _spin_box(self, 1, VIDEO_STRIDE_MAX, "video_export_stride_hint")
        self.loops_spin = _spin_box(self, 1, VIDEO_LOOPS_MAX, "video_export_loops_hint")
        self._add_paired_row(form, "video_export_stride", self.stride_spin, "video_export_loops", self.loops_spin)

        self.first_hold_spin = _seconds_box(self, 0, VIDEO_HOLD_MAX, "video_export_first_hold_hint")
        self.last_hold_spin = _seconds_box(self, 0, VIDEO_HOLD_MAX, "video_export_last_hold_hint")
        self._add_paired_row(form, "video_export_first_hold", self.first_hold_spin, "video_export_last_hold", self.last_hold_spin)

        self.progress_bar_check = self._check("video_export_progress_bar", "video_export_progress_bar_hint")
        self.filename_timestamp_check = self._check("video_export_filename_timestamp", "video_export_filename_timestamp_hint")
        form.addRow(self.progress_bar_check)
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

        btn_row, (self.cancel_btn, self.export_btn) = button_bar((
            (trans.t("btn_cancel"), self.reject, {"object_name": "secondaryButton", "parent": self}),
            (trans.t("video_export_btn"), self.accept, {"object_name": "primaryButton", "parent": self}),
        ))
        self.export_btn.setDefault(True)
        layout.addLayout(btn_row)

        self._load_preferences()
        update_custom_size_row()

        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        self.format_combo.currentIndexChanged.connect(self._refresh_codecs)
        self.codec_combo.currentIndexChanged.connect(self._update_quality_controls)
        self.timing_mode_combo.currentIndexChanged.connect(self._update_timing_controls)
        self.quality_mode_combo.currentIndexChanged.connect(self._update_quality_controls)
        self.custom_quality_button.toggled.connect(self._update_quality_controls)
        self.resolution_combo.currentIndexChanged.connect(update_custom_size_row)
        for signal in (
            self.quality_combo.currentIndexChanged, self.resolution_combo.currentIndexChanged,
            self.playback_combo.currentIndexChanged, self.skip_unchecked_check.toggled,
            *(s.valueChanged for s in (
                self.duration_spin, self.stride_spin, self.loops_spin, self.first_hold_spin,
                self.last_hold_spin, self.crf_spin, self.bitrate_spin, self.max_edge_spin,
            )),
        ):
            signal.connect(self._update_summary)

        self._sync_fps_preset_buttons()
        self._update_timing_controls()
        register_help_target(self, "stack_video_export")
        size_dialog_to_content(self, self._scroll, preferred_width=540)

    def _muted_label(self, layout, *, selectable: bool = False) -> QLabel:
        label = QLabel(self.summary_card, wordWrap=True, objectName="mutedLabel")
        if selectable:
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(label)
        return label

    def _check(self, key: str, tip_key: str) -> QCheckBox:
        chk = QCheckBox(trans.t(key), self)
        chk.setToolTip(trans.t(tip_key))
        return chk

    def _combo(self, items, *, tip_key: str | None = None, name_key: str | None = None, adjust_contents: bool = False) -> QComboBox:
        combo = QComboBox(self)
        if adjust_contents:
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for entry in items:
            combo.addItem(entry[2] if len(entry) == 3 else trans.t(entry[1]), entry[0])
        if tip_key:
            combo.setToolTip(trans.t(tip_key))
        if name_key:
            combo.setAccessibleName(trans.t(name_key))
        return combo

    @staticmethod
    def _add_paired_row(form: QFormLayout, first_key: str, first: QWidget, second_key: str, second: QWidget) -> None:
        first_text, second_text = trans.t(first_key), trans.t(second_key)
        first.setAccessibleName(first_text)
        second.setAccessibleName(second_text)
        second_label = QLabel(_form_label(second_text), toolTip=second.toolTip())
        second_label.setBuddy(second)
        row = make_hbox(margins=0, spacing=SPACE["sm"])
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

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str, fallback: str) -> None:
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
        try:
            fps = float(settings.value(SETTINGS_VIDEO_FPS_KEY, DEFAULT_FPS))
        except (TypeError, ValueError):
            fps = DEFAULT_FPS
        self.fps_spin.setValue(max(FPS_MIN, min(FPS_MAX, fps)))

        for key, combo, default, lower in (
            (SETTINGS_VIDEO_CONTAINER_KEY, self.format_combo, "mp4", True),
            (SETTINGS_VIDEO_QUALITY_KEY, self.quality_combo, "balanced", True),
            (SETTINGS_VIDEO_PLAYBACK_KEY, self.playback_combo, "forward", True),
            (SETTINGS_VIDEO_TIMING_KEY, self.timing_mode_combo, "fps", False),
            (SETTINGS_VIDEO_QUALITY_MODE_KEY, self.quality_mode_combo, "preset", False),
        ):
            raw = str(settings.value(key, default) or default)
            self._select_combo_data(combo, raw.lower() if lower else raw, default)

        for key, spin, default in self._spin_preferences:
            spin.setValue(self._read_setting(settings, key, default))
        for key, checkbox, default in self._check_preferences:
            checkbox.setChecked(self._read_setting(settings, key, default))

        source_size = self._selected_source_size()
        default_res = smart_default_resolution(*source_size) if source_size is not None else "original"
        saved_res = settings.value(SETTINGS_VIDEO_RESOLUTION_KEY, None)
        res_choice = str(saved_res).lower() if saved_res is not None and str(saved_res).strip() else default_res
        self._select_combo_data(self.resolution_combo, res_choice, default_res)

        self.custom_quality_button.setChecked(self.quality_mode_combo.currentData() != "preset")
        self._preferred_codec = str(settings.value(SETTINGS_VIDEO_CODEC_KEY, "auto"))
        self._populate_codecs(self._preferred_codec)
        self._update_quality_controls(update_summary=False)

    def save_preferences(self) -> None:
        opts, settings = self.options(), self._get_settings()
        for key, value in (
            (SETTINGS_VIDEO_FPS_KEY, opts.fps), (SETTINGS_VIDEO_CONTAINER_KEY, opts.container),
            (SETTINGS_VIDEO_QUALITY_KEY, opts.quality), (SETTINGS_VIDEO_RESOLUTION_KEY, self.resolution_combo.currentData()),
            (SETTINGS_VIDEO_PLAYBACK_KEY, opts.playback_mode), (SETTINGS_VIDEO_CODEC_KEY, opts.codec),
            (SETTINGS_VIDEO_TIMING_KEY, self.timing_mode_combo.currentData()),
            (SETTINGS_VIDEO_QUALITY_MODE_KEY, self.quality_mode_combo.currentData()),
        ):
            settings.setValue(key, value)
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
        job.signals.finished.connect(self._on_backend_probe_finished, Qt.ConnectionType.QueuedConnection)
        self._backend_probe = job.future
        QThreadPool.globalInstance().start(job)

    def _on_backend_probe_finished(self, generation: int, capabilities: object, error: object) -> None:
        if isinstance(sender := self.sender(), _EncoderProbeSignals):
            self._probe_signals.discard(sender)
        if sip.isdeleted(self) or generation != self._probe_generation:
            return
        self._backend_probe = None
        self._capabilities = (
            capabilities if error is None and isinstance(capabilities, VideoEncoderCapabilities)
            else VideoEncoderCapabilities(False, frozenset(), frozenset())
        )
        self._refresh_codecs()

    def _auto_ffmpeg_codec(self, container: str) -> str | None:
        return None if self._capabilities is None else stack_video_export.auto_video_codec(
            container, self._capabilities.ffmpeg_codecs(container),
        )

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
        container, caps = str(self.format_combo.currentData() or "mp4"), self._capabilities
        available = caps.ffmpeg_codecs(container) if caps is not None else ()
        if caps is not None and (self._auto_ffmpeg_codec(container) is not None or container in caps.opencv_containers):
            available = ("auto", *available)
        with QSignalBlocker(self.codec_combo):
            self.codec_combo.clear()
            for codec in ("auto", *stack_video_export.compatible_video_codecs(container)):
                label, reason = trans.t(_CODEC_KEYS[codec]), ""
                if caps is not None and codec not in available:
                    reason = trans.t(
                        "video_export_auto_unavailable" if codec == "auto"
                        else "video_export_codec_ffmpeg_missing" if not caps.has_ffmpeg
                        else "video_export_codec_encoder_missing"
                    )
                self.codec_combo.addItem(f"{label} — {reason}" if reason else label, codec)
                item = self.codec_combo.model().item(self.codec_combo.count() - 1)
                item.setEnabled(codec in available)
                item.setSelectable(codec in available)
                if reason:
                    item.setToolTip(reason)
            self.codec_combo.setCurrentIndex(
                self.codec_combo.findData(preferred) if preferred in available else (0 if "auto" in available else -1)
            )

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

        notice = (
            trans.t("video_export_checking_encoders") if self._capabilities is None
            else (self.codec_combo.currentData(Qt.ItemDataRole.ToolTipRole) or trans.t("video_export_auto_unavailable"))
            if codec is None else trans.t("video_export_opencv_quality_note") if active_codec is None else ""
        )
        self.fallback_notice_label.setText(notice)
        self.fallback_notice_label.setVisible(bool(notice))

        custom_supported = active_codec is not None and limit is not None
        self.custom_quality_button.setEnabled(custom_supported)
        mode = self.quality_mode_combo.currentData() if custom_supported else "preset"
        opened = custom_supported and self.custom_quality_button.isChecked()
        self.custom_quality_button.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        self.custom_quality_button.setText(
            self.quality_mode_combo.currentText() if not opened and mode != "preset" else trans.t("video_export_custom_quality")
        )
        self.custom_quality_controls.setVisible(opened)
        self.crf_spin.setVisible(mode == "crf")
        self.bitrate_spin.setVisible(mode == "bitrate")
        if custom_supported and limit is not None:
            with QSignalBlocker(self.crf_spin):
                self.crf_spin.setMaximum(limit)

        preset_supported = active_codec is not None and active_codec not in ("h264_lossless", "prores")
        self.quality_combo.setEnabled(preset_supported and mode == "preset")
        hint = (
            "video_export_custom_unavailable" if codec is None
            else "video_export_opencv_quality_note" if active_codec is None
            else "video_export_codec_fixed_quality" if not preset_supported
            else "video_export_quality_hint"
        )
        self.quality_combo.setToolTip(trans.t(hint))
        self.custom_quality_button.setToolTip(trans.t("video_export_custom_quality_hint" if custom_supported else "video_export_custom_unavailable"))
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
            btn.setChecked(abs(current - float(preset)) < 1e-6)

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
        return None if source_size is None else compute_output_dimensions(*source_size, *self._resolution_settings()[:1], max_edge=self._resolution_settings()[1])

    def effective_frames(self) -> int:
        return stack_video_export.plan_video_timing(self._eligible_count(), self.options()).frame_count

    def duration_seconds(self) -> float:
        return stack_video_export.plan_video_timing(self._eligible_count(), self.options()).duration_seconds

    def _update_summary(self) -> None:
        stack_name = trans.t("menu_input_stack" if self._target_type == "input" else "menu_registered_stack")
        count, opts, source_size = self._eligible_count(), self.options(), self._selected_source_size()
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
            self.output_summary_label.setText(trans.t("video_export_all_unchecked" if self._frame_count else "video_export_no_frames"))
            self.timing_notice_label.hide()
            return

        timing = stack_video_export.plan_video_timing(count, opts)
        fps = f"{timing.fps:.3f}".rstrip("0")
        if fps.endswith("."):
            fps += "0"
        duration = f"{timing.duration_seconds:.2f}"
        if (dims := self.output_dimensions()) is not None:
            out_w, out_h, even_adjusted = dims
            even_note = f" ({trans.t('video_export_even_aligned')})" if even_adjusted else ""
            summary = trans.t("video_export_summary_output").format(
                width=out_w, height=out_h, even_note=even_note, frames=timing.frame_count, duration=duration, fps=fps,
            )
            summary += trans.t("video_export_summary_filesize").format(
                size=QLocale().formattedDataSize(stack_video_export.estimate_video_size_bytes(timing, out_w, out_h, opts), 1),
            )
        else:
            summary = trans.t("video_export_summary_output_nosize").format(frames=timing.frame_count, duration=duration, fps=fps)
        self.output_summary_label.setText(summary)

        notice = ""
        if (req := opts.target_duration) is not None and abs(req - timing.duration_seconds) >= 0.005:
            limited = (timing.fps == FPS_MIN and timing.duration_seconds < req) or (timing.fps == FPS_MAX and timing.duration_seconds > req)
            notice = trans.t("video_export_duration_limited" if limited else "video_export_duration_rounded").format(fps=fps, duration=duration)
        self.timing_notice_label.setText(notice)
        self.timing_notice_label.setVisible(bool(notice))

    def options(self) -> VideoExportOptions:
        quality_mode = self.quality_mode_combo.currentData() if self.custom_quality_button.isEnabled() else "preset"
        resolution, max_edge = self._resolution_settings()
        return VideoExportOptions(
            fps=float(self.fps_spin.value()), container=str(self.format_combo.currentData() or "mp4"),
            quality=str(self.quality_combo.currentData() or "balanced"), resolution=resolution, max_edge=max_edge,
            playback_mode=str(self.playback_combo.currentData() or "forward"),
            skip_unchecked=self.skip_unchecked_check.isChecked(), stride=self.stride_spin.value(),
            target_duration=self.duration_spin.value() if self.timing_mode_combo.currentData() == "duration" else None,
            first_hold=self.first_hold_spin.value(), last_hold=self.last_hold_spin.value(),
            loops=self.loops_spin.value(), codec=str(self.codec_combo.currentData() or "auto"),
            custom_crf=self.crf_spin.value() if quality_mode == "crf" else None,
            bitrate_kbps=self.bitrate_spin.value() if quality_mode == "bitrate" else None,
            progress_bar=self.progress_bar_check.isChecked(),
            filename_timestamp=self.filename_timestamp_check.isChecked(),
        ).normalized()
