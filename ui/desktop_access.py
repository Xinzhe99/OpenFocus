"""Coordinate desktop trial admission and the registration prompt."""
from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog

from dialogs.account import AccountDialog
from locales import trans
from ui.desktop_trial import DesktopTrial, TrialStatus


class DesktopAccess(QObject):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._trial = None
        self._account_seen = False
        self._running = False
        self._dialog = None
        self._paused_work = None
        self._timer = QTimer(self, singleShot=True, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._check_workspace)

    def _trial_state(self) -> DesktopTrial:
        if self._trial is None:
            self._trial = DesktopTrial()
            if self._account_seen:
                self._trial.remember_account()
        return self._trial

    def remember_account(self) -> None:
        self._account_seen = True
        if self._trial is not None:
            self._trial.remember_account()

    def _signed_in(self) -> bool:
        client = getattr(self._window, '_account_client', None)
        return client is not None and client.is_signed_in()

    def _can_enter(self) -> bool:
        if self._signed_in():
            self.remember_account()
            self._trial_state()
            return True
        return self._trial_state().remaining_ms() > 0

    def _run_dialog(self, *, required: bool) -> int:
        dialog = AccountDialog(self._window, required=required, trial=self._trial_state())
        self._dialog = dialog
        try:
            return dialog.exec()
        finally:
            self._dialog = None
            dialog.deleteLater()

    def _request_access(self) -> bool:
        while not getattr(self._window, '_shutting_down', False):
            if self._can_enter():
                return True
            result = self._run_dialog(required=True)
            if result != QDialog.DialogCode.Accepted:
                return self._can_enter()
        return False

    def admit(self) -> bool:
        if not self._request_access():
            return False
        self._running = True
        QApplication.instance().applicationStateChanged.connect(self._application_state_changed)
        self._schedule_expiry()
        return True

    def _application_state_changed(self, state) -> None:
        if state == Qt.ApplicationState.ApplicationActive and not self._account_seen:
            self.check_soon()

    def check_soon(self) -> None:
        if self._running and not getattr(self._window, '_shutting_down', False):
            self._timer.start(0)

    def _schedule_expiry(self) -> None:
        if self._account_seen:
            self._timer.stop()
            return
        # Recheck wall time after a suspend or clock change. Ordinary expiry
        # uses the full remaining duration once it falls under one minute.
        self._timer.start(min(self._trial_state().remaining_ms(), 60_000))

    def workspace_available(self) -> bool:
        if not self._running or self._can_enter():
            return True
        if self._dialog is None:
            self.check_soon()
        return False

    def sign_in_message(self) -> str:
        key = ('account_trial_expired' if self._trial_state().status() is TrialStatus.EXPIRED
               else 'account_subtitle')
        return trans.t(key)

    def manage_account(self) -> None:
        if self._dialog is not None:
            return
        self._run_dialog(required=False)
        self._window._refresh_account_action()
        self._check_workspace()

    def _pause_automatic_work(self) -> None:
        if self._paused_work is not None:
            return
        self._paused_work = []
        queue = self._window.render_queue
        if not queue.is_paused():
            self._paused_work.append(queue)
            queue.pause()
        for dialog in self._window._opened_dialogs('watch_folder', 'WatchFolderDialog'):
            engine = dialog.engine
            if engine.is_running and not engine.is_paused:
                self._paused_work.append(engine)
                engine.pause()

    def _resume_automatic_work(self) -> None:
        paused, self._paused_work = self._paused_work, None
        for worker in paused or ():
            if not sip.isdeleted(worker):
                worker.resume()

    def _check_workspace(self) -> None:
        window = self._window
        if getattr(window, '_shutting_down', False):
            # A cooperative close can still be cancelled by the save prompt.
            if window.isVisible():
                self._timer.start(250)
            return
        if self._can_enter():
            if self._running:
                self._schedule_expiry()
            self._resume_automatic_work()
            return
        self._pause_automatic_work()
        if self._dialog is not None:
            self._dialog.refresh_trial_prompt()
            return
        if window._close_confirmation_active:
            self._timer.start(250)
            return
        if self._request_access():
            if self._running:
                self._schedule_expiry()
            self._resume_automatic_work()
        elif not getattr(window, '_shutting_down', False) and not window.close():
            self._timer.start(0)
