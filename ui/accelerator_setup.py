"""Offer a hardware-matched inference pack without blocking desktop startup."""
from pathlib import Path

from PyQt6.QtCore import QLocale, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFrame, QLabel, QProgressBar, QScrollArea, QSizePolicy, QWidget,
)

from locales import trans
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox
from ui.right_panel import ElidingButton
from utils.design_tokens import SPACE
from utils.file_dialogs import FileDialog
from utils.settings_store import get_settings
from utils.ui_utils import size_dialog_to_content

_PRIORITY_OPTIONS = (('ai_pack_source_auto', None), ('ai_pack_source_mirrors', True), ('ai_pack_source_official', False))
_ORPHAN_THREADS: list = []


class _PackJob(QThread):
    progress = pyqtSignal(object)

    def __init__(self, install, artifact_dir, prefer_mirror, parent):
        super().__init__(parent)
        self.install, self.artifact_dir, self.prefer_mirror = install, artifact_dir, prefer_mirror
        self.status, self.error, self.cancelled = None, '', False

    def run(self):
        try:
            from core import inference_pack
            if not self.install:
                self.status = inference_pack.pack_status()
                return
            last = None

            def progress(phase, name, done, total):
                nonlocal last
                current = (phase, name, done, total)
                if current != last:
                    self.progress.emit(current)
                    last = current

            try:
                self.status = inference_pack.install_pack(
                    progress=progress, cancelled=self.isInterruptionRequested,
                    artifact_dir=self.artifact_dir, prefer_mirror=self.prefer_mirror)
            except inference_pack.PackCancelled:
                self.cancelled = True
                return
            from fusion_methods.neural_runtime import refresh_accelerator_pack
            refresh_accelerator_pack()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def _plain_label(parent=None, *, object_name=None, selectable=False):
    label = QLabel(parent)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if object_name:
        label.setObjectName(object_name)
    if selectable:
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class _PackDialog(QDialog):
    def __init__(self, banner):
        super().__init__(banner.window())
        self.banner = banner
        self.setProperty('controlId', 'ai_accelerator_dialog')
        layout = make_vbox(self, margins=(SPACE['lg'], SPACE['lg'], SPACE['lg'], SPACE['md']), spacing=SPACE['md'])

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        body = make_vbox(page, margins=0, spacing=SPACE['sm'])
        body.setAlignment(Qt.AlignmentFlag.AlignTop)

        card, summary = make_card('card', margins=(SPACE['lg'], SPACE['md'], SPACE['lg'], SPACE['md']), spacing=SPACE['sm'])
        self.heading = _plain_label(card, object_name='acceleratorStatus')
        self.device = _plain_label(card, selectable=True)
        self.engines = _plain_label(card)
        self.description = _plain_label(card, object_name='mutedLabel')
        for label in (self.heading, self.device, self.engines, self.description):
            summary.addWidget(label)
        body.addWidget(card)

        self.feedback = _plain_label(page)
        self.error = _plain_label(page, object_name='errorLabel', selectable=True)
        self.progress = QProgressBar(page)
        self.progress.setTextVisible(False)
        for widget in (self.error, self.feedback, self.progress):
            body.addWidget(widget)

        self.source = QComboBox(page)
        self.source.setProperty('controlId', 'ai_pack_download_source')
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for key, prefer_mirror in _PRIORITY_OPTIONS:
            self.source.addItem(trans.t(key), prefer_mirror)
        self.install_button = ElidingButton(parent=page)
        self.install_button.setObjectName('primaryButton')
        self.install_button.setAutoDefault(False)
        self.install_button.clicked.connect(self._download)
        self.local_button = ElidingButton(parent=page)
        self.local_button.setAutoDefault(False)
        self.local_button.clicked.connect(self._pick_archives)
        for widget in (self.source, self.install_button, self.local_button):
            body.addWidget(widget)
        self._scroll.setWidget(page)
        layout.addWidget(self._scroll, 1)

        self.close_button = make_button('', self.reject, object_name='secondaryButton', parent=self)
        self.close_button.setDefault(True)
        layout.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignRight)

    def fit(self):
        root = self.layout()
        margins = root.contentsMargins()
        size_dialog_to_content(self, self._scroll, preferred_width=500)
        width = self.width() - margins.left() - margins.right()
        body_height = self._scroll.widget().layout().totalHeightForWidth(max(1, width))
        footer = margins.top() + margins.bottom() + root.spacing() + self.close_button.sizeHint().height()
        self.resize(self.width(), min(self.height(), body_height + footer))

    def _download(self):
        self.banner.request_install(prefer_mirror=self.source.currentData())

    def _pick_archives(self):
        if folder := FileDialog.getExistingDirectory(self, trans.t('ai_pack_archive_folder')):
            self.banner.request_install(Path(folder))

    def reject(self):
        if self.banner.installing():
            self.banner.job.requestInterruption()
            self.banner.retranslate()
            return
        super().reject()


class InlineBanner(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        row = make_hbox(self, margins=(8, 2, 8, 2))
        self.label = _plain_label(self)
        self.action_button = make_button('', parent=self, object_name='secondaryButton')
        self.dismiss_button = make_button('', parent=self, object_name='secondaryButton')
        row.addWidget(self.label, 1)
        row.addWidget(self.action_button)
        row.addWidget(self.dismiss_button)
        self.hide()

    def set_message(self, text, *, action='', dismiss=''):
        self.label.setText(text)
        self.action_button.setText(action)
        self.action_button.setVisible(bool(action))
        self.dismiss_button.setText(dismiss)
        self.dismiss_button.setVisible(bool(dismiss))
        self.setVisible(bool(text))


class AcceleratorBanner(InlineBanner):
    installed = pyqtSignal()

    def __init__(self, parent):
        super().__init__(parent)
        self.status = self.job = self.dialog = self._progress = None
        self.error = ''
        self.cancelled = self.offer = False
        self.action_button.clicked.connect(self.open_settings)
        self.dismiss_button.clicked.connect(self.hide)

    def check_at_startup(self):
        if self.window().isVisible() and self.dialog is None:
            self.offer = True
            self._start(False)

    def open_settings(self):
        self.offer = False
        self.hide()
        if self.dialog is None:
            self.dialog = _PackDialog(self)
        if self.job is None:
            self._start(False)
        self.retranslate()
        self.dialog.show()
        self.dialog.fit()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def installing(self):
        return self.job is not None and self.job.install

    def request_install(self, artifact_dir=None, *, prefer_mirror=None):
        if self.job is None and self.status and self.status.supported and not self.status.installed:
            self._start(True, artifact_dir, prefer_mirror)

    def _start(self, install, artifact_dir=None, prefer_mirror=None):
        if self.job is not None or getattr(self.window(), '_shutting_down', False):
            return
        self.error, self.cancelled, self._progress = '', False, None
        self.job = _PackJob(install, artifact_dir, prefer_mirror, self)
        self.job.progress.connect(self._update_progress)
        self.job.finished.connect(self._finished)
        self.job.start()
        self.retranslate()

    def _update_progress(self, progress):
        previous, self._progress = self._progress, progress
        if self.dialog is not None and self.job is not None:
            self._show_progress()
            if self.dialog.isVisible() and (previous is None or previous[:2] != progress[:2]):
                self.dialog.fit()

    def _show_progress(self):
        from ui.progress import show_waiting
        bar, feedback = self.dialog.progress, self.dialog.feedback
        if self.job.isInterruptionRequested():
            show_waiting(bar)
            feedback.setText(trans.t('depth_cancelling'))
            feedback.show()
            return
        if self._progress is None:
            show_waiting(bar)
            feedback.hide()
            return
        phase, name, done, total = self._progress
        stage = trans.t(f'ai_pack_progress_{phase}').format(name=name)
        if total:
            bar.setRange(0, 100)
            percent = 100 * done // total
            bar.setValue(percent)
            locale = QLocale(trans.current_lang)
            stage += (f'\n{locale.toString(done / 1048576, "f", 1)} / '
                      f'{locale.toString(total / 1048576, "f", 1)} MiB ({percent}%)')
        else:
            show_waiting(bar)
        feedback.setText(stage)
        feedback.show()

    def _finished(self):
        job, self.job = self.job, None
        self.error, self.cancelled = job.error, job.cancelled
        if job.status is not None or not job.install:
            self.status = job.status
        job.deleteLater()
        if getattr(self.window(), '_shutting_down', False):
            return
        self.retranslate()
        if job.install and self.status and self.status.installed:
            self.installed.emit()
        if self.offer and self.status and self.status.supported and not self.status.installed:
            settings, key = get_settings(), 'ai/accelerator_offer_seen'
            if settings.value(key) != self.status.version:
                settings.setValue(key, self.status.version)
                self.show()
        self.offer = False

    def shutdown_running(self):
        if self.job is None:
            return False
        if self.job.install:
            self.job.requestInterruption()
            return True
        job, self.job = self.job, None
        for sig, slot in ((job.progress, self._update_progress), (job.finished, self._finished)):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        job.requestInterruption()
        job.setParent(None)
        if job.isRunning():
            _ORPHAN_THREADS.append(job)

            def _release(thread=job):
                try:
                    _ORPHAN_THREADS.remove(thread)
                except ValueError:
                    pass
                thread.deleteLater()

            job.finished.connect(_release)
        else:
            job.deleteLater()
        return False

    def retranslate(self):
        self.action_button.setText(trans.t('ai_pack_title'))
        self.dismiss_button.setText(trans.t('report_not_now'))
        status, engines = self.status, ''
        if status and status.supported:
            from fusion_methods.neural_runtime import display_name
            engines = ' · '.join(display_name(engine, include_adapter=False) for engine in status.backends)
            self.label.setText(trans.t('ai_pack_offer').format(device=status.device, engines=engines))
        if (dialog := self.dialog) is None:
            return
        dialog.setWindowTitle(trans.t('ai_pack_title'))
        busy = self.installing()
        checking = self.job is not None and not busy
        can_install = self.job is None and status is not None and status.supported and not status.installed
        dialog.close_button.setText(trans.t('btn_cancel' if busy else 'btn_close'))
        dialog.close_button.setEnabled(not busy or not self.job.isInterruptionRequested())
        dialog.install_button.setText(trans.t('btn_download_install'))
        dialog.local_button.setText(trans.t('ai_pack_install_local'))
        source_label = trans.t('ai_pack_download_source')
        dialog.source.setAccessibleName(source_label)
        dialog.source.setToolTip(source_label)
        for index, (key, _) in enumerate(_PRIORITY_OPTIONS):
            dialog.source.setItemText(index, trans.t(key))
        for widget in (dialog.install_button, dialog.local_button, dialog.source):
            widget.setVisible(can_install)
        dialog.progress.setVisible(self.job is not None)
        dialog.error.setText(self.error)
        dialog.error.setVisible(bool(self.error))
        if self.job is not None:
            self._show_progress()
        else:
            feedback = trans.t('compare_cancelled') if self.cancelled else ''
            dialog.feedback.setText(feedback)
            dialog.feedback.setVisible(bool(feedback))

        device = description = ''
        if checking:
            heading = trans.t('ai_pack_check')
        elif status is None:
            heading = trans.t('ai_pack_check_failed')
        else:
            device = status.device
            if busy:
                heading = trans.t('ai_pack_installing')
            elif not status.supported:
                heading = trans.t('ai_pack_bundled')
                description = trans.t({'driver': 'ai_pack_driver', 'os_version': 'ai_pack_macos_update'}.get(status.reason, 'ai_pack_base'))
            elif status.installed:
                heading = trans.t('ai_pack_installed')
                description = trans.t('ai_pack_ready')
            else:
                heading = trans.t('ai_pack_available')
                locale = QLocale(trans.current_lang)
                description = trans.t('ai_pack_details').format(
                    size=f'{locale.toString(status.download_bytes / 10**9, "f", 2)} GB',
                    disk=f'{locale.toString(status.required_free_bytes / 10**9, "f", 1)} GB')

        dialog.heading.setText(heading)
        dialog.progress.setAccessibleName(heading)
        for label, text in ((dialog.device, device), (dialog.engines, engines), (dialog.description, description)):
            label.setText(text)
            label.setVisible(bool(text))
        if dialog.isVisible():
            dialog.fit()
