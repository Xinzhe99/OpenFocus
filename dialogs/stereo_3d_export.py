"""Options dialogs for direct 3D stereoscopic & turntable video exports."""
from __future__ import annotations

import json
import logging
from threading import Event

import cv2
from PyQt6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap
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


class TurntableExportDialog(QDialog):
    """Configure 3D turntable rotation MP4 video / animated GIF export."""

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
        self.format_combo.addItem("MP4 Video (.mp4)", "mp4")
        self.format_combo.addItem("Animated GIF (.gif)", "gif")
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
        self.res_combo.setCurrentIndex(1)
        form.addRow(trans.t("depth_3d_video_resolution"), self.res_combo)

        self.frames_spin = StepperSpinBox(minimum=12, maximum=180, decimals=0, step=6, value=48)
        self.frames_spin.setRange(12, 180)
        self.frames_spin.setValue(48)
        form.addRow(trans.t("depth_3d_video_frames"), self.frames_spin)

        self.fps_spin = StepperSpinBox(minimum=6, maximum=60, decimals=0, step=2, value=24)
        self.fps_spin.setRange(6, 60)
        self.fps_spin.setValue(24)
        self.fps_spin.setSuffix(" FPS")
        form.addRow(trans.t("depth_3d_video_fps"), self.fps_spin)

        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        layout.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton(trans.t("btn_cancel"))
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton(trans.t("btn_ok"))
        ok_btn.setObjectName("primaryButton")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(ok_btn)
        layout.addLayout(btns)
        register_help_target(self, "stereo_3d")

    def _on_format_changed(self):
        fmt = self.format_combo.currentData()
        if fmt == "gif" and self.fps_spin.value() > 20:
            self.fps_spin.setValue(15)
        elif fmt == "mp4" and self.fps_spin.value() == 15:
            self.fps_spin.setValue(24)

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
        width, height = self.res_combo.currentData() or (800, 600)
        return TurntableOptions(
            output_format=str(self.format_combo.currentData() or "mp4"),
            width=int(width),
            height=int(height),
            frame_count=int(self.frames_spin.value()),
            fps=int(self.fps_spin.value()),
            motion_mode=str(self.motion_combo.currentData() or "turntable_360"),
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
        ).normalized()
