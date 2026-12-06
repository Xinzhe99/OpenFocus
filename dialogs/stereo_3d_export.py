"""Options dialogs for direct 3D stereoscopic & turntable video exports."""
from __future__ import annotations

import json
import logging
from threading import Event

import cv2
from PyQt6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from core.stereo_3d_export import LightingSettings, TurntableOptions, render_anaglyph, render_stereo_pair
from locales import trans
from ui.context_help import register_help_target
from utils.settings_store import get_settings
from widgets.stepper import StepperSpinBox


_PREVIEW_WIDTH = 480
_PREVIEW_HEIGHT = 240
_PREVIEW_DEBOUNCE_MS = 75
_logger = logging.getLogger(__name__)


class _PreviewSignals(QObject):
    ready = pyqtSignal(int, object, object)


class _StereoPreviewJob(QRunnable):
    def __init__(self, render, source, prepared, options, generation, closed, pair):
        super().__init__()
        self.signals = _PreviewSignals()
        self.render = render
        self.source = source
        self.prepared = prepared
        self.options = options
        self.generation = generation
        self.closed = closed
        self.pair = pair

    def run(self):
        prepared = self.prepared
        image = None
        try:
            if self.closed.is_set():
                return
            if prepared is None:
                texture, depth = self.source
                h, w = depth.shape if callable(texture) else texture.shape[:2]
                eye_width = (_PREVIEW_WIDTH - 4) // 2 if self.pair else _PREVIEW_WIDTH
                scale = min(1.0, eye_width / w, _PREVIEW_HEIGHT / h)
                size = max(1, round(w * scale)), max(1, round(h * scale))
                if callable(texture):
                    texture = texture(size)
                elif scale < 1.0:
                    texture = cv2.resize(texture, size, interpolation=cv2.INTER_AREA)
                if depth.shape != (size[1], size[0]):
                    depth = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR)
                # Preserve the renderer's minimum disparity at the export size.
                prepared = texture, depth, w
            if self.closed.is_set():
                return
            texture, depth, full_width = prepared
            disparity = max(1.0, self.options['separation'] * full_width)
            self.options['max_disparity_px'] = disparity * texture.shape[1] / full_width
            pixels = self.render(texture, depth, **self.options)
            h, w = pixels.shape[:2]
            image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_BGR888).copy()
        except Exception:
            _logger.exception('Stereo preview failed')
        if not self.closed.is_set():
            self.signals.ready.emit(self.generation, prepared, image)


class _StereoExportDialog(QDialog):
    def __init__(self, parent=None, *, default_invert=False, preview_source=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t(self.title_key))
        self.setMinimumWidth(380)
        self._source = preview_source
        self._prepared = None
        self._generation = 0
        self._running = False
        self._closed = Event()
        self._preview_timer = QTimer(self, singleShot=True)
        self._preview_timer.timeout.connect(self._start_preview)
        self.finished.connect(self._stop_preview)
        self.destroyed.connect(self._closed.set)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.mode_combo = QComboBox()
        for mode in self.modes:
            self.mode_combo.addItem(trans.t(f'{self.mode_key}_{mode}'), mode)
        form.addRow(trans.t(self.mode_label), self.mode_combo)

        sep_row = QHBoxLayout()
        self.sep_slider = QSlider(Qt.Orientation.Horizontal)
        self.sep_slider.setRange(5, 100)  # 0.5% to 10.0%
        self.sep_slider.setValue(30)      # 3.0%
        self.sep_value = QLabel("3.0%")
        self.sep_value.setMinimumWidth(44)
        self.sep_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.sep_slider.valueChanged.connect(lambda v: self.sep_value.setText(f"{v / 10.0:.1f}%"))
        sep_row.addWidget(self.sep_slider, 1)
        sep_row.addWidget(self.sep_value)
        form.addRow(trans.t("depth_3d_stereo_separation"), sep_row)

        self.conv_spin = StepperSpinBox(minimum=0.0, maximum=1.0, decimals=2, step=0.05, value=0.50)
        self.conv_spin.setKeyboardTracking(True)
        form.addRow(trans.t("depth_3d_stereo_convergence"), self.conv_spin)

        if self.pair:
            self.divider_chk = QCheckBox(trans.t('depth_3d_stereo_divider'))
            self.divider_chk.setChecked(True)
            form.addRow('', self.divider_chk)

        self.invert_chk = QCheckBox(trans.t("depth_invert"))
        self.invert_chk.setChecked(bool(default_invert))
        form.addRow("", self.invert_chk)

        layout.addLayout(form)
        self._restore_options()
        if self._source is not None:
            self.preview = QLabel(trans.t('label_preview'))
            self.preview.setObjectName('depthPreview')
            self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.preview.setAccessibleName(trans.t('label_preview'))
            self.preview.setMinimumSize(_PREVIEW_WIDTH, _PREVIEW_HEIGHT)
            layout.addWidget(self.preview)
            self.mode_combo.currentIndexChanged.connect(self._schedule_preview)
            self.sep_slider.valueChanged.connect(self._schedule_preview)
            self.conv_spin.valueChanged.connect(self._schedule_preview)
            self.invert_chk.toggled.connect(self._schedule_preview)
            if self.pair:
                self.divider_chk.toggled.connect(self._schedule_preview)
            self._preview_timer.start(0)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton(trans.t("btn_cancel"))
        cancel_btn.setObjectName("secondaryButton")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton(trans.t("btn_ok"))
        ok_btn.setObjectName("primaryButton")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(ok_btn)
        layout.addLayout(btns)
        register_help_target(self, "stereo_3d")

    def _restore_options(self):
        try:
            saved = json.loads(get_settings().value(self.settings_key, '{}'))
        except (TypeError, ValueError):
            return
        if not isinstance(saved, dict):
            return
        mode = saved.get('mode')
        if mode in self.modes:
            self.mode_combo.setCurrentIndex(self.mode_combo.findData(mode))
        separation = saved.get('separation')
        if type(separation) in (int, float) and 0.005 <= separation <= 0.1:
            self.sep_slider.setValue(round(separation * 1000))
        convergence = saved.get('convergence')
        if type(convergence) in (int, float) and 0.0 <= convergence <= 1.0:
            self.conv_spin.setValue(convergence)
        invert = saved.get('invert_depth')
        if isinstance(invert, bool):
            self.invert_chk.setChecked(invert)
        if self.pair and type(saved.get('divider_width')) is int and saved['divider_width'] in (0, 4):
            self.divider_chk.setChecked(bool(saved['divider_width']))

    def done(self, result):
        if result == QDialog.DialogCode.Accepted:
            self.conv_spin.interpretText()
            get_settings().setValue(self.settings_key, json.dumps(self.options()))
        super().done(result)

    def options(self) -> dict:
        options = {
            'mode': self.mode_combo.currentData(),
            'separation': self.sep_slider.value() / 1000.0,
            'convergence': self.conv_spin.value(),
            'invert_depth': self.invert_chk.isChecked(),
        }
        if self.pair:
            options['divider_width'] = 4 if self.divider_chk.isChecked() else 0
        return options

    def _schedule_preview(self):
        self._generation += 1
        self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)

    def _start_preview(self):
        if self._running or self._closed.is_set():
            return
        self._running = True
        job = _StereoPreviewJob(self.render, self._source, self._prepared, self.options(),
                                self._generation, self._closed, self.pair)
        job.signals.ready.connect(self._preview_ready, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    @pyqtSlot(int, object, object)
    def _preview_ready(self, generation, prepared, image):
        self._running = False
        if self._closed.is_set():
            return
        self._prepared = prepared
        if generation == self._generation:
            if image is None:
                self.preview.setText(trans.t('depth_stereo_preview_failed'))
            else:
                self.preview.setPixmap(QPixmap.fromImage(image))
        elif not self._preview_timer.isActive():
            self._start_preview()

    def _stop_preview(self):
        self._closed.set()
        self._preview_timer.stop()
        self._source = self._prepared = None


class AnaglyphExportDialog(_StereoExportDialog):
    title_key = 'depth_3d_anaglyph_title'
    mode_key = 'depth_3d_anaglyph'
    mode_label = 'depth_3d_stereo_mode'
    modes = ('red_cyan', 'red_green')
    settings_key = 'depthmap/stereo/anaglyph'
    pair = False
    render = staticmethod(render_anaglyph)


class StereoPairExportDialog(_StereoExportDialog):
    title_key = 'depth_3d_stereo_pair_title'
    mode_key = 'depth_3d_stereo'
    mode_label = 'depth_3d_stereo_layout'
    modes = ('parallel', 'cross_eyed')
    settings_key = 'depthmap/stereo/stereo_pair'
    pair = True
    render = staticmethod(render_stereo_pair)


class _DimensionSpinBox(StepperSpinBox):
    """Integer dimension stepper that allows typing intermediate out-of-range digits for live validation."""

    def validate(self, text: str, pos: int):  # noqa: N802
        stripped = text.strip()
        if not stripped:
            return QValidator.State.Intermediate, text, pos
        if stripped.isdecimal() and len(stripped) <= 4:
            val = int(stripped)
            if self.minimum() <= val <= self.maximum():
                return QValidator.State.Acceptable, text, pos
            return QValidator.State.Intermediate, text, pos
        return QValidator.State.Invalid, text, pos


class TurntableExportDialog(QDialog):
    """Configure the camera motion and output of a 3D turntable animation."""

    _FORMATS = ("mp4", "avi", "gif")
    _SETTINGS = "export/turntable"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("depth_3d_turntable_title"))
        self.setMinimumWidth(410)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.format_combo = QComboBox()
        for container in self._FORMATS:
            self.format_combo.addItem(trans.t(f"depth_3d_video_format_{container}"), container)
        form.addRow(trans.t("depth_3d_video_format"), self.format_combo)

        self.motion_combo = QComboBox()
        self.motion_combo.addItem(trans.t("depth_3d_motion_360"), "turntable_360")
        self.motion_combo.addItem(trans.t("depth_3d_motion_rock"), "rock_25")
        self.motion_combo.addItem(trans.t("depth_3d_motion_orbit_pitch"), "orbit_pitch")
        form.addRow(trans.t("depth_3d_motion_mode"), self.motion_combo)

        self.res_combo = QComboBox()
        self.res_combo.addItem("640 × 480", (640, 480))
        self.res_combo.addItem("800 × 600", (800, 600))
        self.res_combo.addItem("1280 × 720", (1280, 720))
        self.res_combo.addItem(trans.t("depth_3d_video_custom"), None)
        self.res_combo.setCurrentIndex(1)
        form.addRow(trans.t("depth_3d_video_resolution"), self.res_combo)

        self.width_edit = _DimensionSpinBox(minimum=64, maximum=4096, step=2, decimals=0, value=800)
        self.width_edit.setKeyboardTracking(True)
        self.height_edit = _DimensionSpinBox(minimum=64, maximum=4096, step=2, decimals=0, value=600)
        self.height_edit.setKeyboardTracking(True)
        form.addRow(trans.t("depth_3d_video_width"), self.width_edit)
        form.addRow(trans.t("depth_3d_video_height"), self.height_edit)

        self.frames_spin = StepperSpinBox(minimum=12, maximum=360, step=6, value=48)
        form.addRow(trans.t("depth_3d_video_frames"), self.frames_spin)

        self.fps_spin = StepperSpinBox(minimum=6, maximum=60, decimals=0, step=2, value=24)
        self.fps_spin.setKeyboardTracking(True)
        self.fps_spin.setSuffix(" FPS")
        form.addRow(trans.t("depth_3d_video_fps"), self.fps_spin)

        self._form = form
        layout.addLayout(form)
        self.timing_label = QLabel(trans.t("depth_3d_video_gif_timing"))
        self.timing_label.setObjectName("mutedLabel")
        self.timing_label.setWordWrap(True)
        layout.addWidget(self.timing_label)
        self.error_label = QLabel()
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton(trans.t("btn_cancel"))
        cancel_btn.setObjectName("secondaryButton")
        cancel_btn.clicked.connect(self.reject)
        self.ok_btn = QPushButton(trans.t("btn_ok"))
        self.ok_btn.setObjectName("primaryButton")
        self.ok_btn.setDefault(True)
        self.ok_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(self.ok_btn)
        layout.addLayout(btns)
        register_help_target(self, "stereo_3d")

        settings = get_settings()
        container = settings.value(f"{self._SETTINGS}/format", "mp4")
        if container in self._FORMATS:
            self.format_combo.setCurrentIndex(self.format_combo.findData(container))
        self._restore_format(restore_fps=True)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        self.res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        for spin in (self.width_edit, self.height_edit, self.frames_spin, self.fps_spin):
            spin.lineEdit().textChanged.connect(self._update_validation)
            spin.valueChanged.connect(self._update_validation)
            spin.editingFinished.connect(self._update_validation)
            spin.installEventFilter(self)
            spin.lineEdit().installEventFilter(self)
        self.timing_label.setVisible(self.format_combo.currentData() == "gif")
        self._on_resolution_changed()
        self.adjustSize()

    def _on_format_changed(self):
        self._restore_format(restore_fps=False)
        self.timing_label.setVisible(self.format_combo.currentData() == "gif")
        self._update_validation()
        self._fit_height()

    def _on_resolution_changed(self):
        custom = self.res_combo.currentData() is None
        self._form.setRowVisible(self.width_edit, custom)
        self._form.setRowVisible(self.height_edit, custom)
        self._update_validation()
        self._fit_height()

    def _fit_height(self):
        if self.layout() is not None:
            self.layout().activate()
        self.adjustSize()

    def _restore_format(self, *, restore_fps):
        container = self.format_combo.currentData()
        saved = get_settings().value(f"{self._SETTINGS}/{container}")
        if not isinstance(saved, dict):
            return
        width, height = saved.get("width"), saved.get("height")
        if (type(width) is int and type(height) is int
                and not self._dimension_error((width, height), container)):
            self.width_edit.setValue(width)
            self.height_edit.setValue(height)
            preset = self.res_combo.findData((width, height)) if saved.get("preset") else -1
            self.res_combo.setCurrentIndex(preset if preset >= 0 else self.res_combo.count() - 1)
        motion = self.motion_combo.findData(saved.get("motion"))
        if motion >= 0:
            self.motion_combo.setCurrentIndex(motion)
        frames, fps = saved.get("frames"), saved.get("fps")
        if type(frames) is int and 12 <= frames <= 360:
            self.frames_spin.setValue(frames)
        if restore_fps and type(fps) is int and 6 <= fps <= self._max_fps(container):
            self.fps_spin.setValue(fps)

    def remember_options(self, options: TurntableOptions):
        """Persist the options after confirming a valid destination."""
        container = options.output_format
        settings = get_settings()
        settings.setValue(f"{self._SETTINGS}/{container}", {
            "width": options.width,
            "height": options.height,
            "preset": self.res_combo.currentData() is not None,
            "motion": options.motion_mode,
            "frames": options.frame_count,
            "fps": options.fps,
        })
        settings.setValue(f"{self._SETTINGS}/format", container)

    def _dimensions(self):
        preset = self.res_combo.currentData()
        if preset is not None:
            return preset
        width, height = self.width_edit.text().strip(), self.height_edit.text().strip()
        if width.isdecimal() and height.isdecimal() and max(len(width), len(height)) <= 4:
            return int(width), int(height)
        return 0, 0

    @staticmethod
    def _dimension_error(dimensions, container):
        width, height = dimensions
        if not (64 <= width <= 4096 and 64 <= height <= 4096):
            return "depth_3d_video_dimension_range"
        if container != "gif" and (width % 2 or height % 2):
            return "depth_3d_video_even_dimensions"
        return ""

    @staticmethod
    def _max_fps(container):
        return 50 if container == "gif" else 60

    def _update_validation(self):
        container = self.format_combo.currentData()
        errors = []
        dimension_error = self._dimension_error(self._dimensions(), container)
        if dimension_error:
            errors.append(trans.t(dimension_error))
        if not self.frames_spin.hasAcceptableInput():
            errors.append(trans.t("depth_3d_video_frame_range"))
        max_fps = self._max_fps(container)
        fps = self.fps_spin.valueFromText(self.fps_spin.text())
        if not self.fps_spin.hasAcceptableInput() or fps > max_fps:
            errors.append(trans.t("depth_3d_video_fps_range").format(max_fps=max_fps))
        self.error_label.setText("\n".join(errors))
        self.error_label.setVisible(bool(errors))
        self.ok_btn.setEnabled(not errors)
        return not errors

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.Type.KeyPress
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not self._update_validation()):
            return True
        return super().eventFilter(watched, event)

    def accept(self):
        if self._update_validation():
            super().accept()

    def build_options(
        self,
        *,
        start_yaw: float,
        base_pitch: float,
        zoom: float,
        relief: float,
        invert: bool,
        mesh_step: int,
        render_mode: str,
        lighting: LightingSettings,
        background_rgb: tuple[int, int, int],
        accent_rgb: tuple[int, int, int],
        wireframe_rgb: tuple[int, int, int] | None = None,
        pan: tuple[float, float] = (0.0, 0.0),
    ) -> TurntableOptions:
        width, height = self._dimensions()
        return TurntableOptions(
            output_format=self.format_combo.currentData(),
            width=width,
            height=height,
            frame_count=int(self.frames_spin.valueFromText(self.frames_spin.text())),
            fps=int(self.fps_spin.valueFromText(self.fps_spin.text())),
            motion_mode=self.motion_combo.currentData(),
            start_yaw=start_yaw,
            base_pitch=base_pitch,
            zoom=zoom,
            relief=relief,
            invert=invert,
            mesh_step=mesh_step,
            render_mode=render_mode,
            lighting=lighting,
            background_rgb=background_rgb,
            accent_rgb=accent_rgb,
            wireframe_rgb=wireframe_rgb,
            pan=pan,
        )
