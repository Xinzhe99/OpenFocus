"""Options dialogs for direct 3D stereoscopic & turntable video exports."""
from __future__ import annotations

import json
from threading import Event

import cv2
from PyQt6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QValidator
from PyQt6.QtWidgets import QCheckBox, QDialog, QLabel

from core.stereo_3d_export import LightingSettings, TurntableOptions, render_anaglyph, render_stereo_pair
from dialogs.html_animation import add_combo_row, add_ok_cancel_buttons, init_export_form
from locales import trans
from ui._qt_builders import make_slider_row
from utils.logging_setup import get_logger
from utils.settings_store import get_settings
from widgets.stepper import StepperSpinBox

_PREVIEW_WIDTH, _PREVIEW_HEIGHT, _PREVIEW_DEBOUNCE_MS = 480, 240, 75
_logger = get_logger(__name__)


class _PreviewSignals(QObject):
    ready = pyqtSignal(int, object, object)


class _StereoPreviewJob(QRunnable):
    def __init__(self, render, source, prepared, options, generation, closed, pair):
        super().__init__()
        self.signals = _PreviewSignals()
        self.render, self.source, self.prepared = render, source, prepared
        self.options, self.generation, self.closed, self.pair = options, generation, closed, pair

    def run(self):
        prepared, image = self.prepared, None
        try:
            if self.closed.is_set():
                return
            if prepared is None:
                texture, depth = self.source
                h, w = depth.shape if callable(texture) else texture.shape[:2]
                eye_w = (_PREVIEW_WIDTH - 4) // 2 if self.pair else _PREVIEW_WIDTH
                scale = min(1.0, eye_w / w, _PREVIEW_HEIGHT / h)
                size = max(1, round(w * scale)), max(1, round(h * scale))
                texture = texture(size) if callable(texture) else (
                    cv2.resize(texture, size, interpolation=cv2.INTER_AREA) if scale < 1.0 else texture
                )
                if depth.shape != (size[1], size[0]):
                    depth = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR)
                prepared = texture, depth, w
            if self.closed.is_set():
                return
            texture, depth, full_width = prepared
            self.options['max_disparity_px'] = max(1.0, self.options['separation'] * full_width) * texture.shape[1] / full_width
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
        self._source, self._prepared, self._generation, self._running = preview_source, None, 0, False
        self._closed = Event()
        self._preview_timer = QTimer(self, singleShot=True)
        self._preview_timer.timeout.connect(self._start_preview)
        self.finished.connect(self._stop_preview)
        self.destroyed.connect(self._closed.set)

        layout, form = init_export_form(self, self.title_key, 380)
        self.mode_combo = add_combo_row(
            form, self.mode_label, [(trans.t(f'{self.mode_key}_{m}'), m) for m in self.modes],
        )
        sep_row, self.sep_slider, self.sep_value = make_slider_row(
            5, 100, 30, format_value=lambda v: f"{v / 10.0:.1f}%", label_width=44,
        )
        form.addRow(trans.t("depth_3d_stereo_separation"), sep_row)

        self.conv_spin = StepperSpinBox(minimum=0.0, maximum=1.0, decimals=2, step=0.05, value=0.50)
        self.conv_spin.setKeyboardTracking(True)
        form.addRow(trans.t("depth_3d_stereo_convergence"), self.conv_spin)
        if self.pair:
            self.divider_chk = QCheckBox(trans.t('depth_3d_stereo_divider'), checked=True)
            form.addRow('', self.divider_chk)
        self.invert_chk = QCheckBox(trans.t("depth_invert"), checked=bool(default_invert))
        form.addRow("", self.invert_chk)

        self._restore_options()
        if self._source is not None:
            self.preview = QLabel(trans.t('label_preview'), alignment=Qt.AlignmentFlag.AlignCenter)
            self.preview.setObjectName('depthPreview')
            self.preview.setAccessibleName(trans.t('label_preview'))
            self.preview.setMinimumSize(_PREVIEW_WIDTH, _PREVIEW_HEIGHT)
            layout.addWidget(self.preview)
            for sig in (self.mode_combo.currentIndexChanged, self.sep_slider.valueChanged,
                        self.conv_spin.valueChanged, self.invert_chk.toggled):
                sig.connect(self._schedule_preview)
            if self.pair:
                self.divider_chk.toggled.connect(self._schedule_preview)
            self._preview_timer.start(0)
        add_ok_cancel_buttons(self, layout, help_topic="stereo_3d")

    def _restore_options(self):
        try:
            saved = json.loads(get_settings().value(self.settings_key, '{}'))
        except (TypeError, ValueError):
            return
        if not isinstance(saved, dict):
            return
        if (mode := saved.get('mode')) in self.modes:
            self.mode_combo.setCurrentIndex(self.mode_combo.findData(mode))
        if type(sep := saved.get('separation')) in (int, float) and 0.005 <= sep <= 0.1:
            self.sep_slider.setValue(round(sep * 1000))
        if type(conv := saved.get('convergence')) in (int, float) and 0.0 <= conv <= 1.0:
            self.conv_spin.setValue(conv)
        if isinstance(invert := saved.get('invert_depth'), bool):
            self.invert_chk.setChecked(invert)
        if self.pair and type(saved.get('divider_width')) is int and saved['divider_width'] in (0, 4):
            self.divider_chk.setChecked(bool(saved['divider_width']))

    def done(self, result):
        if result == QDialog.DialogCode.Accepted:
            self.conv_spin.interpretText()
            get_settings().setValue(self.settings_key, json.dumps(self.options()))
        super().done(result)

    def options(self) -> dict:
        opts = {
            'mode': self.mode_combo.currentData(),
            'separation': self.sep_slider.value() / 1000.0,
            'convergence': self.conv_spin.value(),
            'invert_depth': self.invert_chk.isChecked(),
        }
        if self.pair:
            opts['divider_width'] = 4 if self.divider_chk.isChecked() else 0
        return opts

    def _schedule_preview(self):
        self._generation += 1
        self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)

    def _start_preview(self):
        if self._running or self._closed.is_set():
            return
        self._running = True
        job = _StereoPreviewJob(
            self.render, self._source, self._prepared, self.options(),
            self._generation, self._closed, self.pair,
        )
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
    title_key, mode_key, mode_label = 'depth_3d_anaglyph_title', 'depth_3d_anaglyph', 'depth_3d_stereo_mode'
    modes, settings_key, pair = ('red_cyan', 'red_green'), 'depthmap/stereo/anaglyph', False
    render = staticmethod(render_anaglyph)


class StereoPairExportDialog(_StereoExportDialog):
    title_key, mode_key, mode_label = 'depth_3d_stereo_pair_title', 'depth_3d_stereo', 'depth_3d_stereo_layout'
    modes, settings_key, pair = ('parallel', 'cross_eyed'), 'depthmap/stereo/stereo_pair', True
    render = staticmethod(render_stereo_pair)


class _DimensionSpinBox(StepperSpinBox):
    """Integer dimension stepper allowing intermediate out-of-range digits during typing."""

    def validate(self, text: str, pos: int):  # noqa: N802
        stripped = text.strip()
        if not stripped:
            return QValidator.State.Intermediate, text, pos
        if stripped.isdecimal() and len(stripped) <= 4:
            ok = self.minimum() <= int(stripped) <= self.maximum()
            return (QValidator.State.Acceptable if ok else QValidator.State.Intermediate), text, pos
        return QValidator.State.Invalid, text, pos


class TurntableExportDialog(QDialog):
    """Configure the camera motion and output of a 3D turntable animation."""

    _FORMATS, _SETTINGS = ("mp4", "avi", "gif"), "export/turntable"

    def __init__(self, parent=None):
        super().__init__(parent)
        layout, form = init_export_form(self, "depth_3d_turntable_title", 410)
        self._form = form
        self.format_combo = add_combo_row(
            form, "depth_3d_video_format", [(trans.t(f"depth_3d_video_format_{c}"), c) for c in self._FORMATS],
        )
        self.res_combo = add_combo_row(
            form, "depth_3d_video_resolution",
            [("640 × 480", (640, 480)), ("800 × 600", (800, 600)),
             ("1280 × 720", (1280, 720)), (trans.t("depth_3d_video_custom"), None)],
            current_index=1,
        )
        self.width_edit = _DimensionSpinBox(minimum=64, maximum=4096, step=2, decimals=0, value=800)
        self.height_edit = _DimensionSpinBox(minimum=64, maximum=4096, step=2, decimals=0, value=600)
        for key, widget in (
            ("depth_3d_video_width", self.width_edit), ("depth_3d_video_height", self.height_edit),
        ):
            form.addRow(trans.t(key), widget)
        self.motion_combo = add_combo_row(
            form, "depth_3d_motion_mode",
            [(trans.t(k), m) for k, m in (
                ("depth_3d_motion_360", "turntable_360"),
                ("depth_3d_motion_rock", "rock_25"),
                ("depth_3d_motion_orbit_pitch", "orbit_pitch"),
            )],
        )
        self.frames_spin = StepperSpinBox(minimum=12, maximum=360, step=6, value=48)
        self.fps_spin = StepperSpinBox(minimum=6, maximum=60, decimals=0, step=2, value=24)
        self.fps_spin.setSuffix(" FPS")
        for w in (self.width_edit, self.height_edit, self.fps_spin):
            w.setKeyboardTracking(True)
        for key, widget in (
            ("depth_3d_video_frames", self.frames_spin), ("depth_3d_video_fps", self.fps_spin),
        ):
            form.addRow(trans.t(key), widget)

        self.timing_label = QLabel(trans.t("depth_3d_video_gif_timing"), wordWrap=True)
        self.timing_label.setObjectName("mutedLabel")
        self.error_label = QLabel(wordWrap=True)
        self.error_label.setObjectName("errorLabel")
        layout.addWidget(self.timing_label)
        layout.addWidget(self.error_label)
        self.ok_btn = add_ok_cancel_buttons(self, layout, help_topic="stereo_3d")

        if (container := get_settings().value(f"{self._SETTINGS}/format", "mp4")) in self._FORMATS:
            self.format_combo.setCurrentIndex(self.format_combo.findData(container))
        self._restore_format(restore_fps=True)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        self.res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        for spin in (self.width_edit, self.height_edit, self.frames_spin, self.fps_spin):
            for sig in (spin.lineEdit().textChanged, spin.valueChanged, spin.editingFinished):
                sig.connect(self._update_validation)
            spin.installEventFilter(self)
            spin.lineEdit().installEventFilter(self)
        self.timing_label.setVisible(self.format_combo.currentData() == "gif")
        self._on_resolution_changed()
        self.adjustSize()

    def _on_format_changed(self):
        self._restore_format(restore_fps=False)
        self.timing_label.setVisible(self.format_combo.currentData() == "gif")
        self._fit_after_change()

    def _on_resolution_changed(self):
        custom = self.res_combo.currentData() is None
        self._form.setRowVisible(self.width_edit, custom)
        self._form.setRowVisible(self.height_edit, custom)
        self._fit_after_change()

    def _fit_after_change(self):
        self._update_validation()
        if self.layout() is not None:
            self.layout().activate()
        self.adjustSize()

    def _restore_format(self, *, restore_fps):
        container = self.format_combo.currentData()
        saved = get_settings().value(f"{self._SETTINGS}/{container}")
        if not isinstance(saved, dict):
            return
        w, h = saved.get("width"), saved.get("height")
        if type(w) is int and type(h) is int and not self._dimension_error((w, h), container):
            self.width_edit.setValue(w)
            self.height_edit.setValue(h)
            preset = self.res_combo.findData((w, h)) if saved.get("preset") else -1
            self.res_combo.setCurrentIndex(preset if preset >= 0 else self.res_combo.count() - 1)
        if (motion := self.motion_combo.findData(saved.get("motion"))) >= 0:
            self.motion_combo.setCurrentIndex(motion)
        if type(frames := saved.get("frames")) is int and 12 <= frames <= 360:
            self.frames_spin.setValue(frames)
        if restore_fps and type(fps := saved.get("fps")) is int and 6 <= fps <= self._max_fps(container):
            self.fps_spin.setValue(fps)

    def remember_options(self, options: TurntableOptions):
        """Persist options after confirming a valid destination."""
        container, settings = options.output_format, get_settings()
        settings.setValue(f"{self._SETTINGS}/{container}", {
            "width": options.width, "height": options.height,
            "preset": self.res_combo.currentData() is not None,
            "motion": options.motion_mode, "frames": options.frame_count, "fps": options.fps,
        })
        settings.setValue(f"{self._SETTINGS}/format", container)

    def _dimensions(self):
        if (preset := self.res_combo.currentData()) is not None:
            return preset
        w, h = self.width_edit.text().strip(), self.height_edit.text().strip()
        return (int(w), int(h)) if w.isdecimal() and h.isdecimal() and max(len(w), len(h)) <= 4 else (0, 0)

    @staticmethod
    def _dimension_error(dimensions, container):
        w, h = dimensions
        if not (64 <= w <= 4096 and 64 <= h <= 4096):
            return "depth_3d_video_dimension_range"
        return "depth_3d_video_even_dimensions" if container != "gif" and (w % 2 or h % 2) else ""

    @staticmethod
    def _max_fps(container):
        return 50 if container == "gif" else 60

    def _update_validation(self):
        container = self.format_combo.currentData()
        errors = [trans.t(err)] if (err := self._dimension_error(self._dimensions(), container)) else []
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
        self, *, start_yaw: float, base_pitch: float, zoom: float, relief: float,
        invert: bool, mesh_step: int, render_mode: str, lighting: LightingSettings,
        background_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int],
        wireframe_rgb: tuple[int, int, int] | None = None, pan: tuple[float, float] = (0.0, 0.0),
    ) -> TurntableOptions:
        width, height = self._dimensions()
        return TurntableOptions(
            output_format=self.format_combo.currentData(), width=width, height=height,
            frame_count=int(self.frames_spin.valueFromText(self.frames_spin.text())),
            fps=int(self.fps_spin.valueFromText(self.fps_spin.text())),
            motion_mode=self.motion_combo.currentData(), start_yaw=start_yaw, base_pitch=base_pitch,
            zoom=zoom, relief=relief, invert=invert, mesh_step=mesh_step, render_mode=render_mode,
            lighting=lighting, background_rgb=background_rgb, accent_rgb=accent_rgb,
            wireframe_rgb=wireframe_rgb, pan=pan,
        )
