"""Shared Qt QThread base for desktop background workers."""
from PyQt6.QtCore import QThread, pyqtSignal  # noqa: F401

from core.workers import _BasePipelineMixin
from utils.platform_utils import configure_native_worker_stack


class _BaseWorker(_BasePipelineMixin, QThread):
    """QThread-backed worker inheriting shared cancellation and pipeline helpers."""

    def __init__(self, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
