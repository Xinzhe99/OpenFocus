"""Lightweight background job wrapper for optional account I/O."""
import threading
import time

from PyQt6.QtCore import QObject, pyqtSignal

_ACTIVE_JOBS = set()


class _AccountJob(QObject):
    started = pyqtSignal()
    finished = pyqtSignal(object, object)

    def __init__(self, call, owner, *, sign_in_method=None, cancel=None):
        super().__init__()
        self.call = call
        self.owner = owner
        self.sign_in_method = sign_in_method
        self.cancel = cancel
        self._thread = None

    def _release(self, _result, _error):
        self._thread.join()
        _ACTIVE_JOBS.discard(self)
        self.deleteLater()

    def start(self):
        _ACTIVE_JOBS.add(self)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        from utils.account_client import AccountError, _sign_in_stage, log_sign_in_failure
        stage = _sign_in_stage.set("unknown")
        started_at = time.monotonic()
        try:
            try:
                value = self.call(self.started.emit)
            except AccountError as exc:
                error = exc
            except Exception:
                error = AccountError("unknown")
            else:
                self.finished.emit(value, None)
                return
            if self.sign_in_method is not None and (self.cancel is None or not self.cancel.is_set()):
                log_sign_in_failure(self.sign_in_method, error, round((time.monotonic() - started_at) * 1000))
            self.finished.emit(None, error)
        finally:
            _sign_in_stage.reset(stage)
