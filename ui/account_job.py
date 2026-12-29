"""Lightweight background job wrapper for optional account I/O."""
import threading
import time

from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QObject, pyqtSignal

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
        self._stopped = False

    def _release(self, _result, _error):
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        _ACTIVE_JOBS.discard(self)
        if not sip.isdeleted(self):
            self.deleteLater()

    def stop(self, timeout: float = 2.0) -> None:
        self._stopped = True
        if self.cancel is not None and hasattr(self.cancel, "set"):
            self.cancel.set()
        if not sip.isdeleted(self):
            try:
                self.finished.disconnect()
            except (TypeError, RuntimeError):
                pass
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout)
        _ACTIVE_JOBS.discard(self)
        if not sip.isdeleted(self) and QCoreApplication.instance() is not None:
            self.deleteLater()

    def start(self):
        _ACTIVE_JOBS.add(self)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _emit_finished(self, value, error):
        if self._stopped or QCoreApplication.instance() is None or sip.isdeleted(self):
            return
        try:
            self.finished.emit(value, error)
        except RuntimeError:
            pass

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
                self._emit_finished(value, None)
                return
            if (not self._stopped and self.sign_in_method is not None
                    and (self.cancel is None or not self.cancel.is_set())):
                log_sign_in_failure(self.sign_in_method, error, round((time.monotonic() - started_at) * 1000))
            self._emit_finished(None, error)
        finally:
            _sign_in_stage.reset(stage)
