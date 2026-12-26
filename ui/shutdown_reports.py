"""Finish consented error-report delivery after the last window closes."""
import threading
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

from utils.account_client import AccountClient
from utils.app_paths import user_data_dir
from utils.logging_setup import get_logger
from utils.settings_store import (
    REPORTS_AUTO_SEND_KEY, REPORTS_CHOICE_KEY, automatic_reports_allowed, get_settings,
)

_ACTIVE_JOBS = set()


class _ShutdownReport(QObject):
    finished = pyqtSignal()

    def __init__(self, account, auto_send, account_only, *, opted_out):
        super().__init__()
        from utils.report_client import automatic_snapshot
        self.account, self.auto_send, self.account_only, self.opted_out = account, auto_send, account_only, opted_out
        self.cancel = threading.Event()
        self.deadline = time.monotonic() + 5.0
        self.permission = automatic_snapshot(user_data_dir() / 'reports')

    def start(self):
        _ACTIVE_JOBS.add(self)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            from utils.report_client import ReportClient, revoke_automatic
            from utils.reporting import retry_reports
            reports_dir = user_data_dir() / 'reports'
            if self.opted_out:
                revoke_automatic(reports_dir)
                ReportClient(reports_dir).discard_automatic(only_if_revoked=True)
            account = self.account if self.account is not None else AccountClient()
            enabled = self.auto_send and (not self.account_only or account.is_signed_in())
            retry_reports(account, include_auto=enabled, account_only_auto=self.account_only,
                          permission=self.permission, cancel=self.cancel, deadline=self.deadline)
        except Exception:
            get_logger(__name__).warning('Could not deliver queued reports at shutdown')
        finally:
            self.finished.emit()
            _ACTIVE_JOBS.discard(self)


def shutdown_reports_active() -> bool:
    """True while queued reports are being delivered; that job quits the app when done."""
    return bool(_ACTIVE_JOBS)


def quit_if_closed_before_loop(app, window) -> None:
    """Quit once the event loop starts if the window already shut down before it.

    Sign-in cancelled from a dialog shown during startup closes the window
    before app.exec(), so the quit it requested was lost. A report delivery
    started by that shutdown quits when it ends.
    """
    if getattr(window, '_shutdown_complete', False) and not shutdown_reports_active():
        QTimer.singleShot(0, app.quit)


def start_shutdown_reports(window):
    """Keep only the event loop alive for up to 1.5 seconds after UI closure."""
    settings = get_settings()
    if not automatic_reports_allowed(settings):
        return
    if not (user_data_dir() / 'reports' / 'reports.json').exists() or (app := QApplication.instance()) is None:
        return
    app.setQuitOnLastWindowClosed(False)
    job = _ShutdownReport(
        getattr(window, '_account_client', None),
        automatic_reports_allowed(settings),
        settings.value(REPORTS_CHOICE_KEY) == 'account_default',
        opted_out=not settings.value(REPORTS_AUTO_SEND_KEY, True, type=bool),
    )
    timer = QTimer(app, singleShot=True)
    timer.timeout.connect(lambda: (job.cancel.set(), app.quit()))
    job.finished.connect(app.quit)
    job.finished.connect(timer.stop)
    timer.start(1500)
    job.start()
