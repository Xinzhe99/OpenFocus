"""Account session restoration, community gallery bridge, and developer grant mixin."""
import sys
import threading

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFontMetrics

from locales import trans
from ui._main_hooks import open_modal_dialog, peek_lazy_attr
from utils.logging_setup import get_logger


class AccountBridgeMixin:
    """Account session loading/verification, gallery entrypoints, and community feature toggles."""

    def _start_account_load(self) -> None:
        from ui.account_job import _AccountJob
        account_module = sys.modules.get("dialogs.account")
        job_class = getattr(account_module, "_AccountJob", _AccountJob) if account_module is not None else _AccountJob

        def _load_client(_started):
            from utils.account_client import AccountClient
            return AccountClient()

        job = self._account_load_job = job_class(_load_client, self)
        job.finished.connect(self._account_loaded)
        job.finished.connect(job._release)
        job.start()
        self._refresh_account_action()

    def _account_loaded(self, client, error) -> None:
        self._account_load_job = None
        if error is not None:
            from utils.account_client import log_sign_in_failure
            log_sign_in_failure("restore", error)
        should_verify = False
        if error is None and getattr(self, "_account_client", None) is None:
            self._account_client = client
            if client.is_signed_in() and not getattr(self, "_shutting_down", False):
                should_verify = True
                from dialogs.account import enable_disclosed_reports
                from utils.report_client import ReportError
                try:
                    enable_disclosed_reports(self, client.accepted_terms_version())
                except (OSError, ReportError) as exc:
                    get_logger(__name__).warning("Could not restore automatic reporting: %s", type(exc).__name__)
                    self.statusBar().showMessage(trans.t("report_cleanup_failed"), 5000)
        if not getattr(self, "_shutting_down", False):
            if should_verify:
                self._start_account_session_verify(client)
            self.account_session_loaded.emit(getattr(self, "_account_client", None), error)
            self._refresh_account_action()

    def _start_account_session_verify(self, client) -> None:
        """Asynchronously verify a restored local session via /v1/me off the UI thread."""
        if (getattr(self, "_shutting_down", False) or client is None
                or not hasattr(client, "is_signed_in") or not client.is_signed_in()
                or not callable(getattr(client, "me", None))):
            return
        initial_generation = getattr(client, "_generation", None)

        def _is_invalid_session(exc) -> bool:
            return (getattr(exc, "status", None) == 401
                    or getattr(exc, "category", None) in (
                        "account_disabled", "invalid_token", "token_revoked", "session_revoked"))

        def _worker() -> None:
            if getattr(self, "_shutting_down", False):
                return
            from utils.account_client import AccountError
            invalidated = False
            try:
                client.me()
            except AccountError as exc:
                if _is_invalid_session(exc):
                    invalidated = True
                    if (client.is_signed_in() and not getattr(client, "logout_cleanup_pending", False)
                            and getattr(client, "_generation", None) == initial_generation):
                        try:
                            if callable(getattr(client, "clear_local_session", None)):
                                client.clear_local_session()
                            elif (getattr(client, "store", None) is not None
                                  and callable(getattr(client.store, "clear", None))):
                                client.store.clear()
                        except (AccountError, OSError) as clear_exc:
                            get_logger(__name__).debug("startup local session clear failed: %s", type(clear_exc).__name__)
                elif exc.status in (401, 403) and not client.is_signed_in():
                    invalidated = True
                else:
                    get_logger(__name__).debug("startup account session verification skipped (%s, status=%s)",
                                               exc.category, exc.status)
            except Exception as exc:
                get_logger(__name__).debug("startup account session verification failed: %s", type(exc).__name__)
            if not getattr(self, "_shutting_down", False):
                try:
                    self._account_session_verified.emit(client, invalidated)
                except RuntimeError:
                    pass

        thread = self._account_verify_thread = threading.Thread(
            target=_worker, daemon=True, name="openfocus-account-verify")
        thread.start()

    def _on_account_session_verified(self, client, _invalidated: bool) -> None:
        if (thread := getattr(self, "_account_verify_thread", None)) is not None and not thread.is_alive():
            self._account_verify_thread = None
        if getattr(self, "_shutting_down", False) or getattr(self, "_account_client", None) is not client:
            return
        self._refresh_account_action()
        self.account_session_changed.emit(client)

    def _refresh_account_action(self) -> None:
        client = getattr(self, "_account_client", None)
        if (gallery := peek_lazy_attr(self, "gallery_controller", "_gallery_controller")) is not None:
            gallery.sync_account_session(client)
        if (action := getattr(self, "ui_objs", {}).get("action_account")) is None:
            return
        if client is not None and getattr(client, "logout_cleanup_pending", False):
            text = trans.t("account_cleanup_pending")
        elif client is not None and client.is_signed_in():
            user = client.current_user() or {}
            text = trans.t("account_signed_in").format(email=user.get("email") or user.get("name") or trans.t("account_title"))
        elif getattr(self, "_account_load_job", None) is not None:
            text = trans.t("account_checking")
        else:
            text = trans.t("account_heading")
        action.setToolTip(text)
        action.setText(QFontMetrics(action.font()).elidedText(text, Qt.TextElideMode.ElideRight, 360).replace("&", "&&"))

    def _require_account(self) -> bool:
        """Resolve a restored session briefly, then admit the anonymous workspace."""
        from PyQt6.QtCore import QEventLoop
        if getattr(self, "_account_load_job", None) is not None:
            loop = QEventLoop()
            timer = QTimer(loop, singleShot=True, interval=75)
            timer.timeout.connect(loop.quit)
            self.account_session_loaded.connect(loop.quit)
            try:
                timer.start()
                loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            finally:
                self.account_session_loaded.disconnect(loop.quit)
                timer.stop()
        return self._desktop_access.admit()

    def show_account_dialog(self) -> None:
        self._desktop_access.manage_account()

    def _gallery_call(self, method_name: str, *args, **kwargs):
        gallery = getattr(self, "gallery_controller", None)
        return getattr(gallery, method_name)(*args, **kwargs) if gallery is not None else None

    def open_account_center(self, initial_tab: int = 0):
        return self._gallery_call("open_account_center", initial_tab=initial_tab)

    def open_gallery_hub(self, initial_tab: int = 0):
        return self._gallery_call("open_gallery_hub", initial_tab=initial_tab)

    def open_gallery_downloads(self):
        return self._gallery_call("open_downloads_folder")

    @property
    def gallery_showcase_page(self):
        gallery = getattr(self, "gallery_controller", None)
        return gallery.showcase if gallery is not None else None

    def open_gallery_showcase(self):
        return self._gallery_call("show_gallery_showcase", force=True)

    def open_gallery_screensaver(self):
        return self._gallery_call("open_screensaver")

    def apply_community_feature_state(self, *, start_remote: bool = True) -> bool:
        from core.developer_options import is_community_enabled
        from ui.menus import apply_community_menu_visibility
        enabled = is_community_enabled()
        apply_community_menu_visibility(self, enabled)
        start_timer = getattr(self, "_gallery_start_timer", None)
        if not enabled and start_timer is not None and start_timer.isActive():
            start_timer.stop()
        if (gallery := getattr(self, "gallery_controller", None)) is not None:
            gallery.set_community_enabled(enabled, start_remote=start_remote)
        return enabled

    def _start_developer_grant_revalidation(self) -> None:
        if getattr(self, "_shutting_down", False):
            return
        from core.developer_options import load_developer_grant, revalidate_saved_developer_grant
        if load_developer_grant() is None:
            return
        client = getattr(self, "_account_client", None)

        def _worker() -> None:
            bearer = None
            if client is not None and hasattr(client, "is_signed_in"):
                try:
                    if client.is_signed_in() and hasattr(client, "token"):
                        bearer = client.token()
                except Exception:
                    bearer = None
            try:
                result = revalidate_saved_developer_grant(bearer_token=bearer)
            except Exception:
                result = None
            if not getattr(self, "_shutting_down", False):
                try:
                    self._developer_grant_revalidated.emit(result)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, daemon=True, name="openfocus-dev-revalidate").start()

    def _on_developer_grant_revalidated(self, result: object) -> None:
        if getattr(self, "_shutting_down", False):
            return
        self._refresh_account_action()
        if (client := getattr(self, "_account_client", None)) is not None:
            self.account_session_changed.emit(client)
        if result is not None and getattr(result, "revoked", False):
            self.apply_community_feature_state(start_remote=False)

    def show_feedback_dialog(self) -> None:
        open_modal_dialog(self, "dialogs.feedback", "FeedbackDialog")
