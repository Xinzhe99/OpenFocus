"""Prepare flat-field previews and atomic stack corrections off the GUI thread."""
import copy
import os

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QCheckBox, QComboBox, QDialog, QFrame, QLabel, QRadioButton, QScrollArea, QWidget

from locales import trans
from ui._qt_builders import button_bar, labeled_row, make_button, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils.dust_map import DEFAULT_SIGMA, apply_flat_field, compute_flat_field, load_flat_field_reference
from utils.file_dialogs import FileDialog
from utils.memory import InsufficientMemoryError
from utils.platform_utils import configure_native_worker_stack
from utils.ui_utils import size_dialog_to_content
from widgets.stepper import StepperSpinBox


def _prepare_preview(img, width=340, *, linear_dng_metadata=None):
    """Prepare independent, bounded BGR pixels in the worker thread."""
    from core.resource_policy import require_memory
    from core.source_frames import display_image
    from utils.image_utils import to_display_uint8

    if getattr(img, 'preview_is_display', False):
        linear_dng_metadata = None
    img = display_image(img)
    scale = min(width / img.shape[1], 180 / img.shape[0])
    sw, sh = max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale))
    full = img.size * (3 * img.dtype.itemsize + 1) if linear_dng_metadata is None else 0
    require_memory(full + sw * sh * 3 * max(16, img.dtype.itemsize * 8))
    if linear_dng_metadata is None:
        img = to_display_uint8(img)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    if linear_dng_metadata is not None:
        from utils.linear_dng import develop_linear
        small = to_display_uint8(develop_linear(small, linear_dng_metadata))
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    return np.array(small, dtype=np.uint8, order='C', copy=True)


def _to_pixmap(small):
    h, w = small.shape[:2]
    pixmap = QPixmap.fromImage(QImage(small.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy())
    if pixmap.isNull():
        raise InsufficientMemoryError('Unable to create preview pixmap')
    return pixmap


class _FlatFieldWorker(QThread):
    def __init__(self, operation, revision, raw, base, *, white=None, path="",
                 sigma=DEFAULT_SIGMA, target=0, gain=None, linear_dng_metadata=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.operation, self.revision = operation, revision
        self.raw, self.base = tuple(raw), tuple(base)
        self.white, self.path, self.sigma = white, path, sigma
        self.target, self.gain, self.linear_dng_metadata = target, gain, linear_dng_metadata
        self.result = self.reference_hash = None
        self.error, self.error_key = "", "msg_proc_error"

    def _check_cancel(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def run(self):
        try:
            self._check_cancel()
            if self.operation == "preview":
                self.result = self._run_preview()
            else:
                from core.frame_storage import store_frame
                from core.source_frames import resolve_frame

                corrected = []
                for frames in (self.raw, self.base):
                    group = []
                    for frame in frames:
                        self._check_cancel()
                        group.append(store_frame(apply_flat_field(resolve_frame(frame), self.gain)))
                    corrected.append(group)
                self.result = tuple(corrected)
            self._check_cancel()
        except InterruptedError:
            self.result = None
        except MemoryError as exc:
            self.result, self.error_key = None, 'msg_proc_error'
            self.error = str(exc) or 'Insufficient memory for flat-field processing'
        except Exception as exc:
            self.result, self.error = None, str(exc)

    def _run_preview(self):
        from core.resource_policy import require_memory
        from core.source_frames import resolve_frame

        white = resolve_frame(self.white) if self.white is not None else None
        if self.path:
            self.error_key = "dust_err_decode"
            white, self.reference_hash = load_flat_field_reference(self.path)
        if white is None:
            raise ValueError(trans.t("dust_err_decode"))
        self._check_cancel()
        self.error_key = "msg_size_mismatch_title"
        if any(frame.shape[:2] != white.shape[:2] for frame in self.raw + self.base):
            raise ValueError(trans.t("msg_size_mismatch_title"))
        self.error_key = "dust_err_not_white"
        gain = compute_flat_field(white, sigma=self.sigma)
        self._check_cancel()
        self.error_key = "msg_proc_error"
        frame = resolve_frame(self.raw[self.target])
        fixed = apply_flat_field(frame, gain)
        g = gain[:, :, 0] if gain.ndim == 3 else gain
        require_memory(g.size * (4 * g.dtype.itemsize + 4))
        heat = cv2.applyColorMap((np.clip((g - 0.5) / 1.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        self._check_cancel()
        heat_preview = _prepare_preview(heat)
        del heat
        self._check_cancel()
        before = _prepare_preview(frame, linear_dng_metadata=self.linear_dng_metadata)
        self._check_cancel()
        after = _prepare_preview(fixed, linear_dng_metadata=self.linear_dng_metadata)
        return (None if self.path else white, gain, heat_preview, before, after)


class DustMapDialog(QDialog):
    def __init__(self, window_main, parent=None):
        super().__init__(parent or window_main)
        self.window_main = window_main
        self._gain = self._white = self._worker = self._gain_reference = self._gain_sources = None
        self._revision, self._gain_revision, self._close_pending, self._file_path = 0, -1, False, ""
        self.setWindowTitle(trans.t("dust_title"))
        self.setModal(True)
        self._build_ui()
        size_dialog_to_content(self, self._scroll)

    def _build_ui(self):
        from ui.styles import CURRENT_THEME
        from utils.design_tokens import palette

        outer = make_vbox(self, margins=(14, 12, 14, 12))
        self._scroll = QScrollArea(widgetResizable=True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        lay = make_vbox(content, margins=0)
        self._scroll.setWidget(content)
        outer.addWidget(self._scroll, 1)

        self.lbl_context = QLabel(wordWrap=True)
        lay.addWidget(self.lbl_context)
        self.rb_file = QRadioButton(trans.t("dust_from_file"), checked=True, toolTip=trans.t("dust_intro"))
        self.rb_stack = QRadioButton(trans.t("dust_from_stack"), toolTip=trans.t("dust_intro"))
        lay.addWidget(self.rb_file)
        lay.addWidget(self.rb_stack)

        self.file_row = QWidget()
        pick_row = make_hbox(self.file_row, margins=0)
        self.btn_browse = make_button(trans.t("dust_browse"), self._browse)
        self.lbl_path = QLabel(trans.t("dust_no_file"))
        self.lbl_path.setWordWrap(True)
        self.lbl_path.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        pick_row.addWidget(self.btn_browse)
        pick_row.addWidget(self.lbl_path, 1)
        lay.addWidget(self.file_row)

        self.combo_stack = QComboBox(enabled=False)
        self.stack_row = QWidget()
        stack_wrap = make_vbox(self.stack_row, margins=0)
        stack_row, _ = labeled_row(trans.t("dust_stack_frame"), self.combo_stack)
        stack_wrap.addLayout(stack_row)
        lay.addWidget(self.stack_row)

        self.combo_target = QComboBox(accessibleName=trans.t("dust_preview_frame"))
        target_row, self.lbl_target = labeled_row(trans.t("dust_preview_frame"), self.combo_target)
        self.lbl_target.setBuddy(self.combo_target)
        lay.addLayout(target_row)

        size_row = make_hbox()
        self.lbl_size = QLabel(trans.t("dust_size"), toolTip=trans.t("dust_size_hint"))
        self.spin_sigma = StepperSpinBox(minimum=1.0, maximum=40.0, decimals=1, step=1.0, value=DEFAULT_SIGMA)
        self.spin_sigma.setMinimumWidth(112)
        self.spin_sigma.setToolTip(trans.t("dust_size_hint"))
        self.spin_sigma.valueChanged.connect(self._invalidate_gain)
        size_row.addWidget(self.lbl_size)
        size_row.addStretch()
        size_row.addWidget(self.spin_sigma)
        lay.addLayout(size_row)

        self.chk_remove = QCheckBox(trans.t("dust_remove_hint"), enabled=False)
        lay.addWidget(self.chk_remove)
        self.btn_preview = make_button(trans.t("dust_preview"), self._preview)
        lay.addWidget(self.btn_preview)

        grid = make_hbox()
        self.lbl_gain = QLabel(trans.t("dust_no_preview"))
        self.lbl_before, self.lbl_after = QLabel(trans.t("dust_before")), QLabel(trans.t("dust_after"))
        p = palette(CURRENT_THEME)
        qss = f"background:{p['surfaceSunken']};border:1px solid {p['border']};color:{p['textMuted']};"
        for lbl, min_h in ((self.lbl_gain, 220), (self.lbl_before, 104), (self.lbl_after, 104)):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(340, min_h)
            lbl.setStyleSheet(qss)
        grid.addWidget(self.lbl_gain)
        before_after = make_vbox()
        before_after.addWidget(self.lbl_before)
        before_after.addWidget(self.lbl_after)
        grid.addLayout(before_after)
        lay.addLayout(grid, 1)

        self.lbl_status = QLabel("", wordWrap=True)
        lay.addWidget(self.lbl_status)

        btns, (self.btn_close, self.btn_cancel, self.btn_apply) = button_bar((
            (trans.t("dialog_close"), self.reject),
            (trans.t("btn_cancel_compute"), self._cancel),
            (trans.t("dust_apply"), self._apply,
             {"enabled": False, "object_name": "primaryButton", "auto_default": False}),
        ))
        self.btn_cancel.setVisible(False)
        outer.addLayout(btns)

        self.rb_file.toggled.connect(self._source_changed)
        self.rb_stack.toggled.connect(self._source_changed)
        self.file_row.setVisible(self.rb_file.isChecked())
        self.stack_row.setVisible(self.rb_stack.isChecked())
        register_help_target(self, "dust_map")
        self._fill_stack_combo()
        self.combo_stack.currentIndexChanged.connect(self._source_changed)
        self.combo_target.currentIndexChanged.connect(self._invalidate_gain)
        self._update_preview_enabled()

    def _preview_source_ready(self) -> bool:
        raw, _ = self._sources()
        if not raw:
            return False
        return bool(self._file_path) if self.rb_file.isChecked() else (self._current_white() is not None)

    def _update_preview_enabled(self) -> None:
        ready = self._preview_source_ready()
        self.btn_preview.setEnabled(ready and self._worker is None)
        self.btn_preview.setToolTip("" if ready else trans.t("dust_err_no_source"))

    def _fill_stack_combo(self):
        self.combo_stack.clear()
        self.combo_target.clear()
        frames = getattr(self.window_main, "raw_images", None) or []
        names = getattr(self.window_main, "image_filenames", None) or []
        for i in range(len(frames)):
            text = trans.t("dialog_roi_frame_named").format(i=i + 1, name=names[i] if i < len(names) else "")
            self.combo_stack.addItem(text, i)
            self.combo_target.addItem(text, i)
        if frames:
            f = frames[0]
            self.lbl_context.setText(f"{trans.t('panel_source_stack')}: {len(frames)} · {f.shape[1]}×{f.shape[0]} · {f.dtype}")

    def _source_changed(self):
        from_file = self.rb_file.isChecked()
        self.file_row.setVisible(from_file)
        self.stack_row.setVisible(not from_file)
        self.btn_browse.setEnabled(from_file)
        self.lbl_path.setEnabled(from_file)
        self.combo_stack.setEnabled(not from_file)
        self.chk_remove.setEnabled(not from_file)
        self.chk_remove.setToolTip(self.combo_stack.currentText() if not from_file else "")
        self._invalidate_gain()
        self._update_preview_enabled()

    def _invalidate_gain(self, *_args):
        self._revision += 1
        if self._worker is not None:
            self._worker.requestInterruption()
        self._gain, self._gain_revision = None, -1
        self.btn_apply.setEnabled(False)
        self.lbl_gain.setText(trans.t("dust_no_preview"))
        self.lbl_before.setText(self.combo_target.currentText())
        self.lbl_after.setText(trans.t("dust_after"))
        self.lbl_status.setText("")

    def _browse(self):
        path, _ = FileDialog.getOpenFileName(
            self, trans.t("dust_browse"), "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)",
        )
        if path:
            self._file_path, self._white = path, None
            self.lbl_path.setText(path)
            self.lbl_path.setToolTip(path)
            self._invalidate_gain()
            self._update_preview_enabled()
            self._preview()

    def _current_white(self):
        if self.rb_file.isChecked():
            return self._white
        idx = self.combo_stack.currentData()
        frames = getattr(self.window_main, "raw_images", None) or []
        return frames[idx] if idx is not None and 0 <= idx < len(frames) else None

    def _sources(self):
        return (
            tuple(getattr(self.window_main, "raw_images", ()) or ()),
            tuple(getattr(self.window_main, "base_images", ()) or ()),
        )

    def _sources_match(self, sources):
        return all(
            len(old) == len(new) and all(a is b for a, b in zip(old, new))
            for old, new in zip(sources, self._sources())
        )

    def _preview(self):
        if self._worker is not None:
            return
        raw, base = self._sources()
        white, path = self._current_white(), (self._file_path if self.rb_file.isChecked() else "")
        if not raw or (white is None and not path):
            self._fail(trans.t("dust_err_no_source"))
            return
        self._invalidate_gain()
        self._start_worker(_FlatFieldWorker(
            "preview", self._revision, raw, base, white=white, path=path,
            sigma=float(self.spin_sigma.value()), target=self.combo_target.currentIndex(),
            linear_dng_metadata=copy.deepcopy(getattr(self.window_main, 'linear_dng_metadata', None)),
        ))

    def _start_worker(self, worker):
        self._worker = worker
        self.btn_apply.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setVisible(True)
        self.lbl_status.setText(trans.t("msg_gif_processing_title"))
        worker.finished.connect(self._worker_finished)
        worker.start()

    def _worker_finished(self):
        worker, self._worker = self._worker, None
        self.btn_cancel.setVisible(False)
        self._update_preview_enabled()
        worker.deleteLater()
        if self._close_pending:
            worker.result = None
            super().reject()
            return
        if worker.revision != self._revision or not self._sources_match((worker.raw, worker.base)):
            worker.result = None
            self._invalidate_gain()
            return
        if worker.isInterruptionRequested():
            worker.result = None
            self.lbl_status.setText(trans.t("compare_cancelled"))
            self.btn_apply.setEnabled(self._gain is not None)
            return
        if worker.error:
            worker.result = None
            self._fail(trans.t(worker.error_key) + "\n" + worker.error)
            return
        if worker.operation == "apply":
            prepared, worker.result = worker.result, None
            if self.window_main.apply_flat_field_to_stack(
                worker.gain, remove_index=worker.remove_index,
                prepared=prepared, reference=getattr(worker, 'reference', None),
            ) is True:
                self.accept()
            else:
                self.btn_apply.setEnabled(True)
                self.lbl_status.setText(trans.t("msg_proc_error"))
            return
        white, gain, heat, before, after = worker.result
        worker.result = None
        try:
            gain_pm, before_pm, after_pm = _to_pixmap(heat), _to_pixmap(before), _to_pixmap(after)
        except Exception as exc:
            self._fail(trans.t('msg_proc_error') + '\n' + str(exc))
            return
        if self.rb_file.isChecked():
            self._white = white
        self._gain, self._gain_revision, self._gain_sources = gain, worker.revision, (worker.raw, worker.base)
        self._gain_reference = (
            {'path': os.path.abspath(worker.path), 'sha256': worker.reference_hash, 'sigma': worker.sigma}
            if worker.path and worker.reference_hash else None
        )
        self.lbl_gain.setPixmap(gain_pm)
        self.lbl_gain.setToolTip('0.5–2.0')
        self.lbl_before.setPixmap(before_pm)
        self.lbl_after.setPixmap(after_pm)
        self.btn_apply.setEnabled(True)
        self.lbl_status.setText(trans.t('dust_ready'))

    def _fail(self, message):
        self._invalidate_gain()
        self.lbl_status.setText(message)

    def _apply(self):
        if self._worker is not None or self._gain is None or self._gain_revision != self._revision:
            return
        if not self._sources_match(self._gain_sources):
            self._invalidate_gain()
            return
        raw, base = self._sources()
        worker = _FlatFieldWorker("apply", self._revision, raw, base, gain=self._gain)
        worker.remove_index = (
            self.combo_stack.currentData() if self.rb_stack.isChecked() and self.chk_remove.isChecked() else None
        )
        worker.reference = self._gain_reference
        self._start_worker(worker)

    def _cancel(self):
        if self._worker is not None:
            self._worker.requestInterruption()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText(trans.t("depth_cancelling"))

    def reject(self):
        if self._worker is not None:
            self._close_pending = True
            self._cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self._worker is not None:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
