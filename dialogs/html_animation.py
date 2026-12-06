"""Options dialog for exporting an interactive single-file HTML5 focus-stack viewer."""
from __future__ import annotations

from concurrent.futures import Future
import logging
from threading import Event

from PyQt6 import sip
from PyQt6.QtCore import QLocale, QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from core.html_animation_export import (
    HtmlAnimationOptions,
    estimate_html_animation_size,
    has_cached_html_animation_estimate,
)
from locales import trans
from ui.context_help import register_help_target
from utils.settings_store import get_settings
from widgets.stepper import StepperSpinBox


logger = logging.getLogger(__name__)
_DEFAULT_ESTIMATOR = estimate_html_animation_size


class _EstimateSignals(QObject):
    finished = pyqtSignal(int, object, object)


class _EstimateTask(QRunnable):
    def __init__(self, generation: int, future: Future, cancel_event: Event, fn, args: tuple, kwargs: dict):
        super().__init__()
        self.setAutoDelete(True)
        self.signals = _EstimateSignals()
        self._generation = generation
        self._future = future
        self._cancel_event = cancel_event
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self):
        if self._cancel_event.is_set():
            self._future.cancel()
            return
        if not self._future.set_running_or_notify_cancel():
            return
        try:
            size = self._fn(*self._args, **self._kwargs)
        except Exception as exc:
            self._future.set_exception(exc)
            if not sip.isdeleted(self.signals):
                self.signals.finished.emit(self._generation, None, exc)
        else:
            self._future.set_result(size)
            if not sip.isdeleted(self.signals):
                self.signals.finished.emit(self._generation, size, None)


def _read_int(settings, key, default):
    try:
        return settings.value(f"html_animation/{key}", default, type=int)
    except (TypeError, ValueError):
        return default


class HtmlAnimationDialog(QDialog):
    """Configure options for single-file interactive HTML5 focus-stack export."""

    def __init__(
        self,
        parent=None,
        *,
        has_registered: bool = False,
        has_input: bool = True,
        has_fused: bool = False,
        default_title: str = "OpenFocus Interactive Focus Stack",
        sources=None,
        fused_image=None,
    ):
        super().__init__(parent)
        self._sources = sources or {}
        self._fused_image = fused_image
        if sources is not None:
            has_registered = "registered" in sources
            has_input = "input" in sources
            has_fused = fused_image is not None
        self._estimate: Future | None = None
        self._estimate_cancel: Event | None = None
        self._estimate_gen = 0
        self._estimate_cache: dict = {}
        self._estimate_timer = QTimer(self)
        self._estimate_timer.setSingleShot(True)
        self._estimate_timer.timeout.connect(self._dispatch_estimate)
        settings = get_settings()
        defaults = HtmlAnimationOptions()
        self.setWindowTitle(trans.t("html_anim_dialog_title"))
        self.setMinimumWidth(440)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.setToolTip(trans.t("html_anim_dialog_hint"))

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        # Source stack selection
        self.source_combo = QComboBox()
        if has_registered:
            self.source_combo.addItem(trans.t("menu_registered_stack"), "registered")
        if has_input:
            self.source_combo.addItem(trans.t("menu_input_stack"), "input")
        form.addRow(trans.t("html_anim_source_label"), self.source_combo)

        self.first_frame = QSpinBox()
        self.last_frame = QSpinBox()
        first_label = trans.t("html_anim_first_frame")
        last_label = trans.t("html_anim_last_frame")
        self.first_frame.setAccessibleName(first_label)
        self.first_frame.setToolTip(first_label)
        self.last_frame.setAccessibleName(last_label)
        self.last_frame.setToolTip(last_label)
        range_row = QHBoxLayout()
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.setSpacing(6)
        range_row.addWidget(self.first_frame, 1)
        range_sep = QLabel("–")
        range_sep.setObjectName("mutedLabel")
        range_sep.setAlignment(Qt.AlignmentFlag.AlignCenter)
        range_row.addWidget(range_sep)
        range_row.addWidget(self.last_frame, 1)
        form.addRow(f"{first_label} / {last_label}:", range_row)

        # Max width preset
        self.width_combo = QComboBox()
        self.width_combo.addItem("800 px", 800)
        self.width_combo.addItem("1280 px", 1280)
        self.width_combo.addItem("1920 px", 1920)
        self.width_combo.addItem(trans.t("html_anim_original_size"), 0)
        saved_width = _read_int(settings, "max_width", defaults.max_width)
        width_index = self.width_combo.findData(saved_width)
        self.width_combo.setCurrentIndex(width_index if width_index >= 0 else 1)
        form.addRow(trans.t("html_anim_max_width"), self.width_combo)

        # Image format
        self.format_combo = QComboBox()
        self.format_combo.addItem("WebP", "webp")
        self.format_combo.addItem("JPEG", "jpeg")
        form.addRow(trans.t("html_anim_format"), self.format_combo)

        # Quality (75-95)
        q_row = QHBoxLayout()
        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(75, 95)
        self.quality_slider.setSingleStep(1)
        self.quality_slider.setValue(_read_int(settings, "quality", defaults.quality))
        self.quality_slider.setAccessibleName(trans.t("html_anim_quality"))
        self.quality_value = QLabel(f"{self.quality_slider.value()}%")
        self.quality_value.setMinimumWidth(38)
        self.quality_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.quality_slider.valueChanged.connect(lambda v: self.quality_value.setText(f"{v}%"))
        q_row.addWidget(self.quality_slider, 1)
        q_row.addWidget(self.quality_value)
        form.addRow(trans.t("html_anim_quality"), q_row)

        # Default FPS
        self.fps_spin = StepperSpinBox(minimum=1, maximum=60, decimals=0, step=1, value=defaults.fps)
        self.fps_spin.setValue(_read_int(settings, "fps", int(defaults.fps)))
        self.fps_spin.setSuffix(" FPS")
        form.addRow(trans.t("html_anim_fps"), self.fps_spin)

        # Viewer title
        self.title_edit = QLineEdit(default_title or "OpenFocus Interactive Focus Stack")
        form.addRow(trans.t("html_anim_title_label"), self.title_edit)

        # Toggles
        self.ping_pong_chk = QCheckBox(trans.t("html_anim_ping_pong"))
        self.ping_pong_chk.setChecked(True)
        form.addRow("", self.ping_pong_chk)

        self.include_fused_chk = QCheckBox(trans.t("html_anim_include_fused"))
        self.include_fused_chk.setEnabled(bool(has_fused))
        self.include_fused_chk.setChecked(bool(has_fused))
        form.addRow("", self.include_fused_chk)

        self.footer_chk = QCheckBox(trans.t("html_anim_show_footer"))
        self.footer_chk.setChecked(True)
        form.addRow("", self.footer_chk)

        layout.addLayout(form)
        self.frame_count = QLabel()
        self.frame_count.setObjectName("mutedLabel")
        self.size_estimate = QLabel()
        self.size_estimate.setObjectName("mutedLabel")
        layout.addWidget(self.frame_count)
        layout.addWidget(self.size_estimate)
        self.frame_count.setVisible(bool(self._sources))
        self.size_estimate.setVisible(bool(self._sources))

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(trans.t("btn_cancel"))
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton(trans.t("html_anim_export_btn"))
        ok_btn.setObjectName("primaryButton")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        register_help_target(self, "html_animation")
        self.source_combo.currentIndexChanged.connect(self._reset_range)
        self.first_frame.valueChanged.connect(self._range_changed)
        self.last_frame.valueChanged.connect(self._range_changed)
        for changed in (
            self.width_combo.currentIndexChanged, self.format_combo.currentIndexChanged,
            self.quality_slider.valueChanged, self.fps_spin.valueChanged, self.title_edit.textChanged,
            self.ping_pong_chk.toggled, self.include_fused_chk.toggled, self.footer_chk.toggled,
        ):
            changed.connect(self._queue_estimate)
        self._reset_range()

    def _reset_range(self):
        frames, _, _ = self._sources.get(self.selected_source(), ((), (), None))
        with QSignalBlocker(self.first_frame), QSignalBlocker(self.last_frame):
            for spin in (self.first_frame, self.last_frame):
                spin.setRange(1, max(1, len(frames)))
                spin.setEnabled(len(frames) > 1)
            self.first_frame.setValue(1)
            self.last_frame.setValue(len(frames))
        self._queue_estimate()

    def _range_changed(self, value):
        if self.first_frame.value() > self.last_frame.value():
            peer = self.last_frame if self.sender() is self.first_frame else self.first_frame
            with QSignalBlocker(peer):
                peer.setValue(value)
        self._queue_estimate()

    def _cancel_estimate(self):
        self._estimate_gen += 1
        self._estimate_timer.stop()
        if self._estimate_cancel is not None:
            self._estimate_cancel.set()
            self._estimate_cancel = None
        if self._estimate is not None:
            self._estimate.cancel()
            self._estimate = None

    def _apply_estimated_size(self, size: int):
        size_text = QLocale(trans.current_lang).formattedDataSize(size, 1)
        self.size_estimate.setText(trans.t("html_anim_estimated_size").format(size=size_text))

    def _queue_estimate(self):
        self._cancel_estimate()
        if not self._sources:
            return
        count = self.last_frame.value() - self.first_frame.value() + 1
        self.frame_count.setText(trans.t("html_anim_frame_count").format(count=count))
        frames, labels, metadata = self._sources[self.selected_source()]
        opts = self.options()
        if (estimate_html_animation_size is _DEFAULT_ESTIMATOR
                and has_cached_html_animation_estimate(
                    frames, fused_image=self._fused_image, options=opts,
                    linear_dng_metadata=metadata, cache=self._estimate_cache,
                )):
            try:
                size = estimate_html_animation_size(
                    frames, labels=labels, fused_image=self._fused_image,
                    options=opts, linear_dng_metadata=metadata, cache=self._estimate_cache,
                )
            except Exception:
                logger.debug("Could not estimate HTML animation size", exc_info=True)
                self.size_estimate.setText(trans.t("html_anim_size_unavailable"))
            else:
                self._apply_estimated_size(size)
            return
        self.size_estimate.setText(trans.t("html_anim_estimating_size"))
        self._estimate_timer.start(175)

    def _dispatch_estimate(self):
        if not self._sources or sip.isdeleted(self):
            return
        frames, labels, metadata = self._sources[self.selected_source()]
        gen = self._estimate_gen
        cancel_event = Event()
        future: Future = Future()
        self._estimate_cancel = cancel_event
        self._estimate = future
        task = _EstimateTask(
            gen,
            future,
            cancel_event,
            estimate_html_animation_size,
            (frames,),
            {
                "labels": labels,
                "fused_image": self._fused_image,
                "options": self.options(),
                "should_cancel": cancel_event.is_set,
                "linear_dng_metadata": metadata,
                "cache": self._estimate_cache,
            },
        )
        task.signals.finished.connect(self._on_estimate_finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(task)

    def _on_estimate_finished(self, generation: int, size, error):
        if sip.isdeleted(self) or generation != self._estimate_gen:
            return
        self._estimate = self._estimate_cancel = None
        if error is not None or size is None:
            logger.debug("Could not estimate HTML animation size: %s", error)
            self.size_estimate.setText(trans.t("html_anim_size_unavailable"))
        else:
            self._apply_estimated_size(int(size))

    def done(self, result):
        self._cancel_estimate()
        self._estimate_cache.clear()
        if result == QDialog.DialogCode.Accepted:
            settings = get_settings()
            settings.setValue("html_animation/max_width", self.width_combo.currentData())
            settings.setValue("html_animation/quality", self.quality_slider.value())
            settings.setValue("html_animation/fps", int(self.fps_spin.value()))
        super().done(result)

    def selected_source(self) -> str:
        return str(self.source_combo.currentData() or "input")

    def options(self) -> HtmlAnimationOptions:
        return HtmlAnimationOptions(
            max_width=int(self.width_combo.currentData() or 0),
            quality=int(self.quality_slider.value()),
            image_format=str(self.format_combo.currentData() or "webp"),
            fps=float(self.fps_spin.value()),
            ping_pong=self.ping_pong_chk.isChecked(),
            autoplay=False,
            include_fused_frame=self.include_fused_chk.isEnabled() and self.include_fused_chk.isChecked(),
            title=self.title_edit.text().strip() or "OpenFocus Interactive Focus Stack",
            show_footer=self.footer_chk.isChecked(),
            theme="auto",
            language=trans.current_lang,
            frame_range=(self.first_frame.value() - 1, self.last_frame.value()) if self._sources else None,
        ).normalized()
