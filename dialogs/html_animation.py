"""Options dialog and shared export form/estimate helpers for HTML5 viewers."""
from __future__ import annotations

from concurrent.futures import Future
from threading import Event

from PyQt6 import sip
from PyQt6.QtCore import QLocale, QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QComboBox, QDialog, QFormLayout, QLabel, QLineEdit, QPushButton, QSpinBox

from core.html_animation_export import (
    HtmlAnimationOptions,
    estimate_html_animation_size,
    has_cached_html_animation_estimate,
)
from locales import trans
from ui._qt_builders import button_bar, make_hbox, make_slider_row, make_vbox
from ui.context_help import register_help_target
from utils.logging_setup import get_logger
from utils.settings_store import get_settings
from widgets.stepper import StepperSpinBox

logger = get_logger(__name__)
_DEFAULT_ESTIMATOR = estimate_html_animation_size


class _EstimateSignals(QObject):
    finished = pyqtSignal(int, object, object)


class _EstimateTask(QRunnable):
    def __init__(self, generation: int, cancel_event: Event, fn, args: tuple, kwargs: dict,
                 *, future: Future | None = None, ignored_errors: tuple = ()):
        super().__init__()
        self.setAutoDelete(True)
        self.signals = _EstimateSignals()
        self._generation, self._future, self._cancel_event = generation, future, cancel_event
        self._fn, self._args, self._kwargs, self._ignored = fn, args, kwargs, ignored_errors

    def run(self):
        if self._cancel_event.is_set():
            if self._future is not None:
                self._future.cancel()
            return
        if self._future is not None and not self._future.set_running_or_notify_cancel():
            return
        try:
            result = self._fn(*self._args, **self._kwargs)
        except self._ignored:
            if self._future is not None:
                self._future.cancel()
        except Exception as exc:
            if self._future is not None:
                self._future.set_exception(exc)
            if not sip.isdeleted(self.signals):
                self.signals.finished.emit(self._generation, None, exc)
        else:
            if self._future is not None:
                self._future.set_result(result)
            if not sip.isdeleted(self.signals):
                self.signals.finished.emit(self._generation, result, None)


class AsyncEstimator:
    """Shared debounced background size estimator for HTML export dialogs."""

    def __init__(self, owner: QDialog, delay_ms: int, dispatch_fn, on_result):
        self.owner = owner
        self.gen = 0
        self.cancel_event: Event | None = None
        self.future: Future | None = None
        self.cache: dict = {}
        self._dispatch_fn = dispatch_fn
        self._on_result = on_result
        self.timer = QTimer(owner, singleShot=True)
        self.timer.setInterval(delay_ms)
        self.timer.timeout.connect(self._dispatch)

    def cancel(self) -> None:
        self.gen += 1
        self.timer.stop()
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.cancel_event = None
        if self.future is not None:
            self.future.cancel()
            self.future = None

    def schedule(self) -> None:
        self.timer.start()

    def _dispatch(self) -> None:
        if sip.isdeleted(self.owner):
            return
        spec = self._dispatch_fn()
        if spec is None:
            return
        fn, args, kwargs, use_future, ignored = spec
        cancel_event = Event()
        future = Future() if use_future else None
        self.cancel_event, self.future = cancel_event, future
        kwargs = {**kwargs, "should_cancel": cancel_event.is_set, "cache": self.cache}
        task = _EstimateTask(self.gen, cancel_event, fn, args, kwargs, future=future, ignored_errors=ignored)
        task.signals.finished.connect(self._finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(task)

    def _finished(self, generation: int, result, error) -> None:
        if sip.isdeleted(self.owner) or generation != self.gen:
            return
        self.cancel_event = self.future = None
        self._on_result(result, error)


def init_export_form(dialog: QDialog, title_key: str, min_width: int, hint_key: str | None = None) -> tuple:
    """Configure common export dialog shell and return ``(layout, form)``."""
    dialog.setWindowTitle(trans.t(title_key))
    dialog.setMinimumWidth(min_width)
    if hint_key:
        dialog.setToolTip(trans.t(hint_key))
    layout = make_vbox(dialog, margins=(16, 14, 16, 14), spacing=10)
    form = QFormLayout()
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    layout.addLayout(form)
    return layout, form


def add_combo_row(form: QFormLayout, label_key: str, items, *, current_data=None, current_index: int | None = None) -> QComboBox:
    """Create a populated ``QComboBox`` and append it to ``form``."""
    combo = QComboBox()
    for text, data in items:
        combo.addItem(text, data)
    if current_data is not None and (idx := combo.findData(current_data)) >= 0:
        combo.setCurrentIndex(idx)
    elif current_index is not None:
        combo.setCurrentIndex(current_index)
    form.addRow(trans.t(label_key), combo)
    return combo


def add_ok_cancel_buttons(dialog: QDialog, layout, *, accept_key: str = "btn_ok", help_topic: str | None = None) -> QPushButton:
    """Append standard Cancel / primary-accept buttons and optional help target."""
    row, (_, ok_btn) = button_bar((
        (trans.t("btn_cancel"), dialog.reject, {"object_name": "secondaryButton"}),
        (trans.t(accept_key), dialog.accept, {"object_name": "primaryButton"}),
    ))
    ok_btn.setDefault(True)
    layout.addLayout(row)
    if help_topic:
        register_help_target(dialog, help_topic)
    return ok_btn


def _read_int(settings, key, default):
    try:
        return settings.value(f"html_animation/{key}", default, type=int)
    except (TypeError, ValueError):
        return default


class HtmlAnimationDialog(QDialog):
    """Configure options for single-file interactive HTML5 focus-stack export."""

    def __init__(
        self, parent=None, *, has_registered: bool = False, has_input: bool = True,
        has_fused: bool = False, default_title: str = "OpenFocus Interactive Focus Stack",
        sources=None, fused_image=None,
    ):
        super().__init__(parent)
        self._sources, self._fused_image = sources or {}, fused_image
        if sources is not None:
            has_registered, has_input, has_fused = "registered" in sources, "input" in sources, fused_image is not None
        self._estimator = AsyncEstimator(self, 175, self._build_estimate_task, self._on_estimate_finished)
        settings, defaults = get_settings(), HtmlAnimationOptions()

        layout, form = init_export_form(self, "html_anim_dialog_title", 440, "html_anim_dialog_hint")
        src_items = ([((trans.t("menu_registered_stack"), "registered"))] if has_registered else []) + (
            [((trans.t("menu_input_stack"), "input"))] if has_input else []
        )
        self.source_combo = add_combo_row(form, "html_anim_source_label", src_items)

        self.first_frame, self.last_frame = QSpinBox(), QSpinBox()
        first_label, last_label = trans.t("html_anim_first_frame"), trans.t("html_anim_last_frame")
        for spin, text in ((self.first_frame, first_label), (self.last_frame, last_label)):
            spin.setAccessibleName(text)
            spin.setToolTip(text)
        range_row = make_hbox(margins=0, spacing=6)
        range_row.addWidget(self.first_frame, 1)
        range_sep = QLabel("–", alignment=Qt.AlignmentFlag.AlignCenter)
        range_sep.setObjectName("mutedLabel")
        range_row.addWidget(range_sep)
        range_row.addWidget(self.last_frame, 1)
        form.addRow(f"{first_label} / {last_label}:", range_row)

        self.width_combo = add_combo_row(
            form, "html_anim_max_width",
            [("800 px", 800), ("1280 px", 1280), ("1920 px", 1920), (trans.t("html_anim_original_size"), 0)],
            current_data=_read_int(settings, "max_width", defaults.max_width), current_index=1,
        )
        self.format_combo = add_combo_row(form, "html_anim_format", [("WebP", "webp"), ("JPEG", "jpeg")])

        q_row, self.quality_slider, self.quality_value = make_slider_row(
            75, 95, _read_int(settings, "quality", defaults.quality),
            format_value=lambda v: f"{v}%", label_width=38,
        )
        self.quality_slider.setAccessibleName(trans.t("html_anim_quality"))
        form.addRow(trans.t("html_anim_quality"), q_row)

        self.fps_spin = StepperSpinBox(
            minimum=1, maximum=60, decimals=0, step=1, value=_read_int(settings, "fps", int(defaults.fps)),
        )
        self.fps_spin.setSuffix(" FPS")
        form.addRow(trans.t("html_anim_fps"), self.fps_spin)

        self.ping_pong_chk = QCheckBox(trans.t("html_anim_ping_pong"), checked=True)
        self.include_fused_chk = QCheckBox(trans.t("html_anim_include_fused"), checked=bool(has_fused))
        self.include_fused_chk.setEnabled(bool(has_fused))
        self.footer_chk = QCheckBox(trans.t("html_anim_show_footer"), checked=True)
        form.addRow("", self.ping_pong_chk)
        form.addRow("", self.include_fused_chk)
        self.title_edit = QLineEdit(default_title or "OpenFocus Interactive Focus Stack")
        form.addRow(trans.t("html_anim_title_label"), self.title_edit)
        form.addRow("", self.footer_chk)

        self.frame_count, self.size_estimate = QLabel(), QLabel()
        for lbl in (self.frame_count, self.size_estimate):
            lbl.setObjectName("mutedLabel")
            lbl.setVisible(bool(self._sources))
            layout.addWidget(lbl)

        add_ok_cancel_buttons(self, layout, accept_key="html_anim_export_btn", help_topic="html_animation")
        self.source_combo.currentIndexChanged.connect(self._reset_range)
        self.first_frame.valueChanged.connect(self._range_changed)
        self.last_frame.valueChanged.connect(self._range_changed)
        for sig in (
            self.width_combo.currentIndexChanged, self.format_combo.currentIndexChanged,
            self.quality_slider.valueChanged, self.fps_spin.valueChanged, self.title_edit.textChanged,
            self.ping_pong_chk.toggled, self.include_fused_chk.toggled, self.footer_chk.toggled,
        ):
            sig.connect(self._queue_estimate)
        self._reset_range()

    @property
    def _estimate(self):
        return self._estimator.future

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

    def _apply_estimated_size(self, size: int):
        size_text = QLocale(trans.current_lang).formattedDataSize(size, 1)
        self.size_estimate.setText(trans.t("html_anim_estimated_size").format(size=size_text))

    def _queue_estimate(self):
        self._estimator.cancel()
        if not self._sources:
            return
        self.frame_count.setText(trans.t("html_anim_frame_count").format(
            count=self.last_frame.value() - self.first_frame.value() + 1,
        ))
        frames, labels, metadata = self._sources[self.selected_source()]
        opts = self.options()
        if (estimate_html_animation_size is _DEFAULT_ESTIMATOR
                and has_cached_html_animation_estimate(
                    frames, fused_image=self._fused_image, options=opts,
                    linear_dng_metadata=metadata, cache=self._estimator.cache,
                )):
            try:
                size = estimate_html_animation_size(
                    frames, labels=labels, fused_image=self._fused_image,
                    options=opts, linear_dng_metadata=metadata, cache=self._estimator.cache,
                )
            except Exception:
                logger.debug("Could not estimate HTML animation size", exc_info=True)
                self.size_estimate.setText(trans.t("html_anim_size_unavailable"))
            else:
                self._apply_estimated_size(size)
            return
        self.size_estimate.setText(trans.t("html_anim_estimating_size"))
        self._estimator.schedule()

    def _build_estimate_task(self):
        if not self._sources:
            return None
        frames, labels, metadata = self._sources[self.selected_source()]
        return (
            estimate_html_animation_size, (frames,),
            {"labels": labels, "fused_image": self._fused_image, "options": self.options(), "linear_dng_metadata": metadata},
            True, (),
        )

    def _on_estimate_finished(self, size, error):
        if error is not None or size is None:
            logger.debug("Could not estimate HTML animation size: %s", error)
            self.size_estimate.setText(trans.t("html_anim_size_unavailable"))
        else:
            self._apply_estimated_size(int(size))

    def done(self, result):
        self._estimator.cancel()
        self._estimator.cache.clear()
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
