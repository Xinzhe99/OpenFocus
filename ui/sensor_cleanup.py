"""Controls for optional sensor-space cleanup."""
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QCheckBox, QLabel, QLineEdit, QWidget

from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils.file_dialogs import FileDialog

_INSPECTIONS = set()
_RETIREMENTS = {}


class _Inspection(QThread):
    inspected = pyqtSignal(int, object, str)

    def __init__(self, serial, path):
        super().__init__()
        self.serial, self.path = serial, path

    def run(self):
        from utils.sensor_cleanup import SensorCleanupCancelled, load_sensor_defect_mask
        try:
            mask = load_sensor_defect_mask(self.path, cancel_callback=self.isInterruptionRequested)
            self.inspected.emit(self.serial, mask, '')
        except SensorCleanupCancelled:
            pass
        except Exception as exc:
            self.inspected.emit(self.serial, None, str(exc))


class _InspectionRetirement(QObject):
    def __init__(self, owner, job):
        super().__init__()
        self.owner, self.job = weakref.ref(owner), job

    @pyqtSlot()
    def cancel(self):
        if (job := self.job) is not None and not sip.isdeleted(job):
            job.requestInterruption()

    @pyqtSlot()
    def finished(self):
        if self.job is not None:
            _retire(self.owner, self.job)


class SensorCleanupControls(QWidget):
    def __init__(self, path='', denoise=False, parent=None, *, show_scope=True):
        super().__init__(parent)
        self._serial = 0
        self._result_path = self._result_mask = self._worker = self._queued = self.mask = None
        self._result_error = self.error = ''
        self._stopped = False

        layout = make_vbox(self, margins=0)
        self._show_scope = bool(show_scope)
        row = make_hbox()
        self._mask_label = QLabel(trans.t('sensor_mask'))
        row.addWidget(self._mask_label)
        self.path = QLineEdit(path or '')
        self.path.setPlaceholderText(trans.t('sensor_mask_none'))
        mask_hint = trans.t('sensor_mask_hint') + ('\n\n' + trans.t('sensor_settings_scope') if show_scope else '')
        self.path.setToolTip(mask_hint)
        row.addWidget(self.path, 1)
        self._browse_button = make_button(trans.t('dust_browse'), self._browse, tooltip=mask_hint)
        row.addWidget(self._browse_button)
        layout.addLayout(row)
        self.extent = QLabel()
        self.extent.setWordWrap(True)
        layout.addWidget(self.extent)
        self.denoise = QCheckBox(trans.t('sensor_denoise'))
        if show_scope:
            self.denoise.setToolTip(trans.t('sensor_settings_scope'))
        self.denoise.setChecked(bool(denoise))
        layout.addWidget(self.denoise)
        self.path.textChanged.connect(self._text_changed)
        self.path.editingFinished.connect(self._inspect)
        register_help_target(self, 'sensor_cleanup')
        self._inspect()

    def _browse(self):
        path, _ = FileDialog.getOpenFileName(self, trans.t('sensor_mask'), '', 'Images (*.png *.tif *.tiff *.bmp)')
        if path:
            self.path.setText(path)
            self._inspect()

    def _text_changed(self, _text):
        self.mask, self.error = None, ''
        self.extent.setText(trans.t('sensor_mask_checking' if self.path.text().strip() else 'sensor_mask_none'))
        if not self.path.text().strip():
            self._inspect()

    def _reset_results(self, *, clear_results=True, bump_serial=True):
        if bump_serial:
            self._serial += 1
        self._queued = None
        if clear_results:
            self._result_path = self._result_mask = None
            self._result_error = ''
        self.mask, self.error = None, ''

    def _inspect(self):
        if self._stopped:
            return
        path = self.path.text().strip()
        if not path:
            self._reset_results()
            if self._worker is not None:
                self._worker.requestInterruption()
            self.extent.setText(trans.t('sensor_mask_none'))
            return
        if self._result_path == path:
            if self._queued or (self._worker is not None and self._worker.path != path):
                self._reset_results(clear_results=False)
                if self._worker is not None:
                    self._worker.requestInterruption()
            self._show_result()
            return
        if ((self._queued and self._queued[1] == path)
                or (self._worker is not None and self._worker.path == path and not self._worker.isInterruptionRequested())):
            return
        self._reset_results(clear_results=False)
        self.extent.setText(trans.t('sensor_mask_checking'))
        self._queued = (self._serial, path)
        if self._worker is not None:
            self._worker.requestInterruption()
        else:
            self._start_queued()

    def _start_queued(self):
        if self._stopped or not self._queued:
            return
        serial, path = self._queued
        self._queued = None
        job = self._worker = _Inspection(serial, path)
        _INSPECTIONS.add(job)
        retirement = _RETIREMENTS[job] = _InspectionRetirement(self, job)
        self.destroyed.connect(retirement.cancel)
        job.inspected.connect(self._inspection_finished)
        job.finished.connect(retirement.finished)
        job.start()

    def _inspection_finished(self, serial, mask, error):
        if self._stopped or serial != self._serial or self._worker is None:
            return
        self._result_path, self._result_mask, self._result_error = self._worker.path, mask, error
        if self.path.text().strip() == self._result_path:
            self._show_result()

    def _show_result(self):
        self.mask, self.error = self._result_mask, self._result_error
        if self.error:
            self.extent.setText(trans.t('sensor_mask_invalid').format(error=self.error))
        elif self.mask is not None:
            self.extent.setText(trans.t('sensor_mask_extent').format(
                width=self.mask.width, height=self.mask.height, coverage=self.mask.coverage * 100))

    def stop_inspection(self):
        self._stopped = True
        self._reset_results()
        if self._worker is not None:
            self._worker.requestInterruption()

    def set_values(self, path, denoise):
        self.path.setText(path or '')
        self.denoise.setChecked(bool(denoise))
        self._inspect()

    def retranslate(self):
        hint = trans.t('sensor_mask_hint') + ('\n\n' + trans.t('sensor_settings_scope') if self._show_scope else '')
        self._mask_label.setText(trans.t('sensor_mask'))
        self.path.setPlaceholderText(trans.t('sensor_mask_none'))
        self.path.setToolTip(hint)
        self._browse_button.setText(trans.t('dust_browse'))
        self._browse_button.setToolTip(hint)
        self.denoise.setText(trans.t('sensor_denoise'))
        if self._show_scope:
            self.denoise.setToolTip(trans.t('sensor_settings_scope'))
        if not self.path.text().strip():
            self.extent.setText(trans.t('sensor_mask_none'))
        elif self.error:
            self.extent.setText(trans.t('sensor_mask_invalid').format(error=self.error))
        elif self.mask is not None:
            self.extent.setText(trans.t('sensor_mask_extent').format(
                width=self.mask.width, height=self.mask.height, coverage=self.mask.coverage * 100))

    def closeEvent(self, event):
        self.stop_inspection()
        super().closeEvent(event)

    def validate(self, window=None):
        self._inspect()
        path = self.path.text().strip()
        if not path:
            return ''
        if self._result_path != path:
            return trans.t('sensor_mask_checking')
        if self.error:
            return trans.t('sensor_mask_invalid').format(error=self.error)
        if self.mask is not None and window is not None:
            from utils.path_identity import same_path
            if any(same_path(path, src) for src in (getattr(window, 'image_source_paths', None) or [])):
                return trans.t('sensor_mask_in_stack')
            images = getattr(window, 'raw_images', None) or []
            if images and (float(getattr(window, 'current_scale_factor', 1.0) or 1.0) != 1.0
                           or any(img.shape[:2] != (self.mask.height, self.mask.width) for img in images)):
                return trans.t('sensor_mask_size_error')
        return ''


def _retire(owner, job):
    _INSPECTIONS.discard(job)
    if (retirement := _RETIREMENTS.pop(job, None)) is not None:
        retirement.job = None
        retirement.deleteLater()
    if (controls := owner()) is not None and not sip.isdeleted(controls) and controls._worker is job:
        controls._worker = None
        if not controls._stopped and not getattr(controls.window(), '_shutting_down', False):
            controls._start_queued()
    job.deleteLater()


def cancel_sensor_inspections(window):
    for controls in window.findChildren(SensorCleanupControls):
        if not sip.isdeleted(controls):
            controls.stop_inspection()
    for job in tuple(_INSPECTIONS):
        job.requestInterruption()
    return any(job.isRunning() for job in tuple(_INSPECTIONS))
