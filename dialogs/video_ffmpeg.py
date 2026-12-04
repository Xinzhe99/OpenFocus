"""Desktop controls for choosing or downloading FFmpeg."""
from __future__ import annotations

import subprocess
import sys
from http.client import HTTPException
from threading import Event
from typing import Callable
from zipfile import BadZipFile

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QMessageBox, QProgressBar, QVBoxLayout,
)

from locales import trans
from locales.video_ffmpeg_i18n import TEXT
from utils.file_dialogs import FileDialog
from utils.video_ffmpeg import FFmpegInstallCancelled, available_wheel, configure_ffmpeg, install_ffmpeg


class _SetupWorker(QThread):
    progress = pyqtSignal(int)

    def __init__(self, selected: str | None, parent: QDialog):
        super().__init__(parent)
        self.selected = selected
        self.cancelled = Event()
        self.success = False
        self.error = ''

    def run(self):
        try:
            if self.selected is None:
                install_ffmpeg(cancelled=self.cancelled.is_set, progress=self.progress.emit)
            else:
                configure_ffmpeg(self.selected, self.cancelled.is_set)
            self.success = True
        except FFmpegInstallCancelled:
            pass
        except (OSError, ValueError, RuntimeError, HTTPException, subprocess.SubprocessError, BadZipFile) as exc:
            if not self.cancelled.is_set():
                self.error = str(exc)


class _SetupProgress(QDialog):
    def __init__(self, selected: str | None, text: Callable[[str], str], parent):
        super().__init__(parent)
        self._text = text
        self.setWindowTitle(text('title'))
        self.setMinimumWidth(340)
        layout = QVBoxLayout(self)
        self._status = QLabel(text('downloading' if selected is None else 'verifying'))
        self._progress = QProgressBar()
        self._progress.setRange(0, 100 if selected is None else 0)
        self._progress.setValue(0)
        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(self._status)
        layout.addWidget(self._progress)
        layout.addWidget(self._buttons)
        self._buttons.rejected.connect(self.reject)
        self.worker = _SetupWorker(selected, self)
        self.worker.finished.connect(self.accept)
        self.worker.progress.connect(self._update_progress)

    def _update_progress(self, percent: int):
        if self.worker.cancelled.is_set():
            return
        self._progress.setValue(percent)
        if percent == 100:
            self._status.setText(self._text('verifying'))
            self._progress.setRange(0, 0)

    def reject(self):
        self.worker.cancelled.set()
        self._status.setText(self._text('cancelling'))
        self._buttons.setEnabled(False)


def choose_video_ffmpeg(parent) -> bool:
    """Open the setup dialog and return whether the active executable changed."""
    text = TEXT.get(trans.current_lang, TEXT['en']).__getitem__
    wheel = available_wheel()
    dialog = QMessageBox(parent)
    dialog.setWindowTitle(text('title'))
    dialog.setText(text('prompt' if wheel else 'select_prompt'))
    choose = dialog.addButton(text('choose'), QMessageBox.ButtonRole.ActionRole)
    install = None
    if wheel:
        label = text('install').format(size=round(wheel.download_size / 1_000_000))
        install = dialog.addButton(label, QMessageBox.ButtonRole.ActionRole)
    cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
    dialog.setDefaultButton(cancel)
    dialog.exec()
    clicked = dialog.clickedButton()
    if clicked is choose:
        filters = text('windows_filter') if sys.platform == 'win32' else ''
        selected, _ = FileDialog.getOpenFileName(parent, text('choose'), filter=filters)
        if not selected:
            return False
    elif install is not None and clicked is install:
        selected = None
    else:
        return False

    progress = _SetupProgress(selected, text, parent)
    progress.worker.start()
    progress.exec()
    progress.worker.wait()
    if progress.worker.error:
        error = QMessageBox(QMessageBox.Icon.Warning, text('title'), text('failed'),
                            QMessageBox.StandardButton.Ok, parent)
        error.setDetailedText(progress.worker.error)
        error.exec()
    return progress.worker.success
