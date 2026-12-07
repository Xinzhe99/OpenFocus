"""Settings and configuration dialogs."""

import itertools
import math
import os
import threading

from PyQt6.QtCore import QObject, QSignalBlocker, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QGridLayout,
    QLabel, QPushButton, QSlider, QSpinBox,
)

from locales import trans
from ui._qt_builders import button_bar, make_button, make_group, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils.logging_setup import get_logger
from widgets.stepper import StepperSpinBox, hide_spin_buttons

_LOG = get_logger(__name__)


class _DimensionSignals(QObject):
    ready = pyqtSignal(int, object)


_dimension_signals = _DimensionSignals()
_dimension_requests = itertools.count()


def _source_dimensions(path, linear_raw=False):
    """Inspect header geometry only; return oriented dimensions when known."""
    try:
        from core.image_loader import is_raw_source

        if is_raw_source(path):
            import rawpy

            with rawpy.RawPy() as raw:
                raw.open_file(os.fspath(path))
                sizes = raw.sizes
                width, height = sizes.width, sizes.height
                if sizes.pixel_aspect < 1:
                    height = round(height / sizes.pixel_aspect)
                elif sizes.pixel_aspect > 1:
                    width = round(width * sizes.pixel_aspect)
                if sizes.flip in (4, 5, 6, 7):
                    width, height = height, width
        elif os.path.splitext(path)[1].lower() in (".tif", ".tiff"):
            import tifffile

            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                width, height = page.imagewidth, page.imagelength
                tag = page.tags.get("Orientation")
                if tag is not None and int(tag.value) in (5, 6, 7, 8):
                    width, height = height, width
        else:
            from PIL import Image
            from utils.image_utils import read_image_exif

            with Image.open(path) as image:
                width, height = image.size
                if read_image_exif(image).get(274, 1) in (5, 6, 7, 8):
                    width, height = height, width
        return (int(width), int(height)) if width > 0 and height > 0 else None
    except Exception as exc:
        _LOG.debug("Header dimension inspection failed for %s: %s", path, exc)
        return None


def _inspect_dimensions(request, paths, folder, linear_raw):
    try:
        if folder:
            from core.image_loader import ImageStackLoader
            from utils.sorting import natural_sort_key

            with os.scandir(folder) as entries:
                paths = sorted(
                    (
                        entry.path for entry in entries
                        if entry.is_file()
                        and os.path.splitext(entry.name)[1].lower() in ImageStackLoader.SUPPORTED_FORMATS
                    ),
                    key=lambda p: natural_sort_key(os.path.basename(p)),
                )
        path = paths[0] if paths else None
        result = (_source_dimensions(path, linear_raw=linear_raw) if path else None, os.path.basename(path) if path else "")
    except Exception as exc:
        _LOG.debug("Folder dimension inspection failed: %s", exc)
        result = (None, "")
    _dimension_signals.ready.emit(request, result)


def _inspect_video_dimensions(request, path, should_cancel):
    from core.video_import import probe_video_dimensions

    try:
        dimensions = probe_video_dimensions(path, should_cancel)
    except Exception as exc:
        _LOG.debug("Video dimension inspection failed for %s: %s", path, exc)
        dimensions = None
    if not should_cancel():
        _dimension_signals.ready.emit(request, (dimensions, os.path.basename(path)))


class DurationDialog(QDialog):
    """Settings for an animated GIF of the selected stack frames."""

    _DURATION_KEY = "export/gif_duration_ms"
    _RESOLUTION_KEY = "export/gif_resolution"
    _DEFAULT_DURATION = 500

    def __init__(self, parent=None):
        super().__init__(parent)
        from core.stack_video_export import RESOLUTION_ORDER
        from utils.settings_store import get_settings

        self.setWindowTitle(trans.t("action_save_gif"))
        self.setMinimumWidth(340)
        settings = get_settings()

        layout = make_vbox(self)
        options = QFormLayout()
        self.duration_spinbox = StepperSpinBox(
            minimum=50, maximum=10000, decimals=0, step=50, value=self._DEFAULT_DURATION,
        )
        self.duration_spinbox.setSuffix(" ms")
        self.duration_spinbox.setMinimumHeight(30)
        self.duration_spinbox.setMinimumWidth(180)
        try:
            duration = int(settings.value(self._DURATION_KEY, self._DEFAULT_DURATION, type=str))
        except (TypeError, ValueError):
            duration = self._DEFAULT_DURATION
        if self.duration_spinbox.minimum() <= duration <= self.duration_spinbox.maximum():
            self.duration_spinbox.setValue(duration)
        options.addRow(trans.t("dialog_duration_label"), self.duration_spinbox)

        self.resolution_combo = QComboBox(self)
        for resolution in RESOLUTION_ORDER:
            self.resolution_combo.addItem(trans.t(f"video_res_{resolution}"), resolution)
        saved_res = settings.value(self._RESOLUTION_KEY, "original", type=str)
        self.resolution_combo.setCurrentIndex(max(0, self.resolution_combo.findData(saved_res)))
        options.addRow(trans.t("video_export_resolution_label"), self.resolution_combo)
        layout.addLayout(options)

        btn_row, (self.cancel_button, self.ok_button) = button_bar((
            (trans.t("btn_cancel"), self.reject, {"object_name": "secondaryButton"}),
            (trans.t("btn_ok"), self.accept, {"object_name": "primaryButton"}),
        ))
        self.ok_button.setDefault(True)
        layout.addLayout(btn_row)
        register_help_target(self, "gif_export")
        self.adjustSize()

    def get_duration(self):
        return int(self.duration_spinbox.value())

    def get_resolution(self):
        return self.resolution_combo.currentData()

    def save_preferences(self):
        from utils.settings_store import get_settings

        settings = get_settings()
        settings.setValue(self._DURATION_KEY, self.get_duration())
        settings.setValue(self._RESOLUTION_KEY, self.get_resolution())
        settings.sync()


class _DownsamplePercentSpinBox(QSpinBox):
    """Replace the old percentage when typing after entering the field."""

    def focusInEvent(self, event):
        super().focusInEvent(event)
        # Mouse press places the cursor after focusInEvent; defer selection
        # until that press has completed, while allowing later cursor edits.
        QTimer.singleShot(0, self._select_if_focused)

    def _select_if_focused(self):
        if self.hasFocus():
            self.selectAll()


class DownsampleDialog(QDialog):
    """下采样设置对话框"""

    def __init__(self, parent=None, initial_scale=1.0, max_scale=1.0,
                 show_dont_ask=False, source_paths=(), source_folder=None,
                 source_video=None, linear_raw=False, base_dimensions=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("action_resize" if base_dimensions is not None else "ds_title"))
        self.dont_ask_chk = None
        self._show_dont_ask = bool(show_dont_ask)
        self.setMinimumWidth(380)
        self._max_scale = min(1.0, max(0.01, float(max_scale)))
        self.max_percent = max(1, min(100, int(round(self._max_scale * 100))))
        self.scale_percent = min(max(1, int(round(initial_scale * 100))), self.max_percent)
        self._dimensions = base_dimensions
        self._base_scale = self._max_scale if base_dimensions else 1.0
        self._source_name = ""
        self._resize_source = base_dimensions is not None
        self._preset_scale = None
        self.preset_buttons = {}
        initial = min(max(0.01, initial_scale), self._max_scale)
        if abs(initial - self.scale_percent / 100.0) > 1e-12:
            self._preset_scale = initial
        self._dimension_request = next(_dimension_requests)
        self._cancel_video_probe = None

        self._build_layout()
        _dimension_signals.ready.connect(self._dimensions_ready)
        self.finished.connect(self._stop_dimensions)
        self._update_dimensions()
        if base_dimensions is None and source_video:
            self._cancel_video_probe = threading.Event()
            threading.Thread(
                target=_inspect_video_dimensions,
                args=(self._dimension_request, source_video, self._cancel_video_probe.is_set),
                daemon=True,
            ).start()
        elif base_dimensions is None and (source_paths or source_folder):
            threading.Thread(
                target=_inspect_dimensions,
                args=(self._dimension_request, tuple(source_paths), source_folder, linear_raw),
                daemon=True,
            ).start()

    def _build_layout(self):
        layout = make_vbox(self)
        register_help_target(self, "adv_startup")
        layout.addWidget(QLabel(trans.t("action_resize" if self._resize_source else "ds_label")))
        layout.addWidget(QLabel(trans.t("ds_presets")))

        presets_layout = QGridLayout()
        for index, (name, target) in enumerate((("2K", 2048), ("4K", 4096), ("8K", 8192), ("base", None))):
            button = make_button(
                trans.t("ds_preset_base") if target is None else name,
                lambda _checked=False, t=target: self._select_preset(t),
                checkable=True,
            )
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.preset_buttons[name] = button
            presets_layout.addWidget(button, index // 2, index % 2)
        layout.addLayout(presets_layout)
        self.preset_scale_label = QLabel()
        layout.addWidget(self.preset_scale_label)
        self.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips)
        self._refresh_presets()
        if self._preset_scale is not None:
            percent = f"{self._preset_scale * 100:.6f}".rstrip("0").rstrip(".")
            self.preset_scale_label.setText(trans.t("ds_preset_scale").format(percent=percent))

        controls_layout = make_hbox()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(1, self.max_percent)
        self.slider.setValue(self.scale_percent)
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setTickInterval(10)
        self.slider.setToolTip(trans.t("ds_hint"))

        self.decrease_btn = self._step_button("-", -1)
        self.increase_btn = self._step_button("+", 1)

        self.spinbox = _DownsamplePercentSpinBox(suffix="%", minimumWidth=80)
        hide_spin_buttons(self.spinbox)
        self.spinbox.setRange(1, self.max_percent)
        self.spinbox.setValue(self.scale_percent)
        self.spinbox.setToolTip(trans.t("ds_hint"))

        self.slider.valueChanged.connect(lambda v: self._sync_scale_control(self.spinbox, v))
        self.spinbox.valueChanged.connect(lambda v: self._sync_scale_control(self.slider, v))
        self.slider.sliderPressed.connect(self._set_manual)
        self.spinbox.lineEdit().textEdited.connect(self._set_manual)

        for widget in (self.decrease_btn, self.slider, self.increase_btn, self.spinbox):
            controls_layout.addWidget(widget)
        layout.addLayout(controls_layout)

        self.resolution_label = QLabel(wordWrap=True)
        self.resolution_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.resolution_label)

        if self._show_dont_ask:
            self.dont_ask_chk = QCheckBox(trans.t("ds_dont_ask"))
            self.dont_ask_chk.setToolTip(trans.t("ds_dont_ask_hint"))
            layout.addWidget(self.dont_ask_chk)

        btn_row, (self.cancel_button, self.ok_button) = button_bar((
            (trans.t("btn_cancel"), self.reject, {"object_name": "secondaryButton"}),
            (trans.t("btn_ok"), self.accept, {"object_name": "primaryButton"}),
        ))
        self.ok_button.setDefault(True)
        layout.addLayout(btn_row)
        self.adjustSize()

    def _step_button(self, text, delta):
        btn = make_button(text, lambda: self.slider.setValue(self.slider.value() + delta), object_name="stepButton")
        btn.setFixedSize(30, 30)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setAutoRepeat(True)
        btn.setAutoRepeatDelay(300)
        btn.setAutoRepeatInterval(50)
        return btn

    def _set_manual(self, *_args):
        self._preset_scale = None
        for button in self.preset_buttons.values():
            if button.isChecked() or button.objectName():
                button.setChecked(False)
                button.setObjectName("")
                button.style().unpolish(button)
                button.style().polish(button)
        self.preset_scale_label.clear()
        self._update_dimensions()

    def _sync_scale_control(self, target, value):
        with QSignalBlocker(target):
            target.setValue(value)
        self._set_manual()

    def _refresh_presets(self):
        longest = int(max(self._dimensions) * (self._max_scale / self._base_scale)) if self._dimensions else 0
        for name, target in (("2K", 2048), ("4K", 4096), ("8K", 8192)):
            button = self.preset_buttons[name]
            button.setEnabled(target <= longest)
            button.setToolTip(
                f"{target} px" if target <= longest
                else trans.t("ds_preset_unavailable").format(size=target) if longest
                else trans.t("ds_resolution_unknown")
            )
        self.preset_buttons["base"].setToolTip(trans.t("ds_preset_base_hint"))

    def _select_preset(self, target):
        longest = max(self._dimensions) if self._dimensions else 0
        if target is None:
            scale = self._max_scale
        elif target == longest and self._max_scale == self._base_scale:
            scale = self._base_scale
        elif not longest or target > longest * (self._max_scale / self._base_scale):
            return
        else:
            scale = self._base_scale * (target / longest)
            while int(longest * (scale / self._base_scale)) < target:
                scale = math.nextafter(scale, math.inf)
        self._preset_scale = scale
        percent = min(self.max_percent, max(1, round(scale * 100)))
        with QSignalBlocker(self.slider), QSignalBlocker(self.spinbox):
            self.slider.setValue(percent)
            self.spinbox.setValue(percent)
        for name, button in self.preset_buttons.items():
            selected = name == ("base" if target is None else f"{target // 1024}K")
            button.setChecked(selected)
            button.setObjectName("primaryButton" if selected else "")
            button.style().unpolish(button)
            button.style().polish(button)
        precise = f"{scale * 100:.6f}".rstrip("0").rstrip(".")
        self.preset_scale_label.setText(trans.t("ds_preset_scale").format(percent=precise))
        self._update_dimensions()

    def _stop_dimensions(self, _result):
        self._dimension_request = None
        if self._cancel_video_probe is not None:
            self._cancel_video_probe.set()
        try:
            _dimension_signals.ready.disconnect(self._dimensions_ready)
        except (TypeError, RuntimeError):
            pass

    def _dimensions_ready(self, request, result):
        if request != self._dimension_request:
            return
        self._dimensions, self._source_name = result
        self._refresh_presets()
        self._update_dimensions()

    def _update_dimensions(self, _value=None):
        if not self._dimensions:
            self.resolution_label.setText(trans.t("ds_resolution_unknown"))
            self.resolution_label.setToolTip("")
        else:
            width, height = self._dimensions
            factor = self.get_scale_factor() / self._base_scale
            result = f"{max(1, int(width * factor))} × {max(1, int(height * factor))}"
            source = f"{width} × {height}"
            template = trans.t("ds_resolution_base" if self._resize_source else "ds_resolution_first")
            full = template.format(name=self._source_name, source=source, result=result)
            name = self.resolution_label.fontMetrics().elidedText(
                self._source_name, Qt.TextElideMode.ElideMiddle, max(80, self.resolution_label.width() // 2),
            )
            self.resolution_label.setText(template.format(name=name, source="\n" + source, result=result))
            self.resolution_label.setToolTip(full)
        label_width = max(1, self.resolution_label.width())
        self.resolution_label.setMinimumHeight(max(
            self.resolution_label.fontMetrics().lineSpacing() * 2,
            self.resolution_label.heightForWidth(label_width),
        ))
        if self.isVisible():
            self.adjustSize()

    def get_scale_factor(self):
        """返回缩放因子 (0.0 - 1.0)"""
        if self._preset_scale is not None:
            return self._preset_scale
        return min(self.slider.value() / 100.0, self._max_scale)

    def dont_ask_again(self) -> bool:
        return bool(self.dont_ask_chk is not None and self.dont_ask_chk.isChecked())


class _NumericSettingDialog(QDialog):
    """Shared layout and persistence scaffold for single-integer setting dialogs."""

    _title_key: str
    _group_key: str
    _label_key: str
    _help_tip_key: str
    _help_title_key: str
    _help_text_key: str
    _attr_name: str
    _spin_attr: str
    _minimum: int
    _maximum: int
    _default_value: int

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.setWindowTitle(trans.t(self._title_key))
        self.setMinimumWidth(360)

        layout = make_vbox(self)
        group, g_layout = make_group(trans.t(self._group_key), make_hbox().__class__)
        lbl = QLabel(trans.t(self._label_key))
        lbl.setMinimumWidth(max(140, lbl.sizeHint().width()))
        g_layout.addWidget(lbl)

        spin = StepperSpinBox(minimum=self._minimum, maximum=self._maximum, decimals=0, step=1)
        spin.setMinimumWidth(150)
        setattr(self, self._spin_attr, spin)
        g_layout.addWidget(spin)
        g_layout.addStretch()

        layout.addWidget(group)
        register_help_target(self, "adv_resources")

        btn_layout, _ = button_bar((
            (trans.t("btn_cancel"), self.reject, {"object_name": "secondaryButton"}),
            (trans.t("btn_ok"), self.on_accept, {"object_name": "primaryButton"}),
        ))
        help_btn = make_button("?", self.show_help, tooltip=trans.t(self._help_tip_key), object_name="helpButton")
        help_btn.setFixedSize(26, 26)
        btn_layout.insertWidget(0, help_btn)
        btn_layout.itemAt(btn_layout.count() - 1).widget().setDefault(True)
        layout.addLayout(btn_layout)

        self.load_defaults()
        self.adjustSize()

    def show_help(self):
        from dialogs.help import HelpDialog

        HelpDialog(trans.t(self._help_title_key), trans.t(self._help_text_key), parent=self).exec()

    def load_defaults(self):
        spin = getattr(self, self._spin_attr)
        val = getattr(self.parent_window, self._attr_name, self._default_value) if self.parent_window else self._default_value
        try:
            spin.setValue(int(val))
        except (TypeError, ValueError):
            spin.setValue(self._default_value)

    def on_accept(self):
        val = int(getattr(self, self._spin_attr).value())
        if self.parent_window:
            setattr(self.parent_window, self._attr_name, val)
            if hasattr(self.parent_window, "persist_settings"):
                self.parent_window.persist_settings()
        self.accept()


class ThreadSettingsDialog(_NumericSettingDialog):
    """Thread count settings dialog."""

    _title_key = "dialog_thread_title"
    _group_key = "dialog_thread_group"
    _label_key = "advanced_threads"
    _help_tip_key = "help_btn_app"
    _help_title_key = "dialog_thread_help_title"
    _help_text_key = "dialog_thread_help_text"
    _attr_name = "thread_count"
    _spin_attr = "spin_threads"
    _minimum = 0
    _maximum = 256
    _default_value = 0


class AIBatchSettingsDialog(_NumericSettingDialog):
    """StackMFF V3 Batch Size settings dialog for tile batch processing."""

    _title_key = "dialog_ai_batch_title"
    _group_key = "dialog_ai_batch_group"
    _label_key = "dialog_ai_batch_label"
    _help_tip_key = "help_btn_ai_batch"
    _help_title_key = "dialog_ai_batch_help_title"
    _help_text_key = "dialog_ai_batch_help_text"
    _attr_name = "ai_batch_size"
    _spin_attr = "spin_batch_size"
    _minimum = 1
    _maximum = 16
    _default_value = 2
