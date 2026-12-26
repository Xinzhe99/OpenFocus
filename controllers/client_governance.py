"""Present the account service's desktop policy without blocking the workspace."""
import math
import sys
from threading import Thread

from PyQt6.QtCore import QObject, QTimer, QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPushButton, QVBoxLayout

from constants import app_display_version
from locales import trans
from ui._qt_builders import set_confirmation_button_order
from ui.inline_banner import InlineBanner
from utils.settings_store import get_settings
from utils.version_tags import is_beta

_PLATFORMS = {'win32': 'windows', 'darwin': 'macos', 'linux': 'linux'}
_DISMISSED_NOTICES = 'client_config/dismissed_notices'
_MAX_DISMISSALS = 128


def _open_url(url):
    QDesktopServices.openUrl(QUrl(url))


def _is_newer(latest_tag: str, current_version: str) -> bool:
    from utils.updater import is_newer
    return is_newer(latest_tag, current_version)


def set_remote_telemetry_enabled(enabled: bool) -> None:
    from utils.feature_telemetry import set_remote_telemetry_enabled as set_enabled
    set_enabled(enabled)


class AnnouncementBanner(InlineBanner):
    def __init__(self, parent, dismiss):
        super().__init__(parent)
        self._notices = ()
        self._index = 0
        self._dismiss = dismiss
        self.next_button = QPushButton(self)
        self.next_button.setObjectName('secondaryButton')
        self.layout().insertWidget(2, self.next_button)
        self.action_button.clicked.connect(self._open_action)
        self.dismiss_button.clicked.connect(self._dismiss_current)
        self.next_button.clicked.connect(self._show_next)

    def set_notices(self, notices):
        current = self._notices[self._index].id if self._notices else None
        self._notices = notices
        self._index = next((i for i, notice in enumerate(notices) if notice.id == current), 0)
        self.retranslate()

    def retranslate(self):
        self.next_button.setText(trans.t('client_notice_next'))
        self.next_button.setVisible(len(self._notices) > 1)
        if not self._notices:
            self.hide()
            return
        notice = self._notices[self._index]
        severity_key = {'warn': 'msg_warning', 'critical': 'client_notice_critical'}.get(notice.severity)
        title = f'{trans.t(severity_key)} · {notice.title}' if severity_key else notice.title
        self.set_message('\n'.join(filter(None, (title, notice.body))),
                         action=notice.cta_label if notice.cta_url else '',
                         dismiss=trans.t('client_notice_dismiss') if notice.dismissible else '')

    def _open_action(self):
        if self._notices and (url := self._notices[self._index].cta_url):
            _open_url(url)

    def _dismiss_current(self):
        if self._notices and (notice := self._notices[self._index]).dismissible:
            self._dismiss(notice.id)

    def _show_next(self):
        if self._notices:
            self._index = (self._index + 1) % len(self._notices)
            self.retranslate()


class ClientGovernance(QObject):
    _poll_finished = pyqtSignal(object, object)

    def __init__(self, window, *, client=None):
        super().__init__(window)
        self._window = window
        self._client = client
        self._version = app_display_version()
        self._language = self._service_language()
        self._channel = 'beta' if is_beta(self._version) else 'stable'
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._poll)
        self._poll_finished.connect(self._apply_poll, Qt.ConnectionType.QueuedConnection)
        self._running = self._polling = False
        self.config = None
        self._dismissed = get_settings().value(_DISMISSED_NOTICES, [], type=list)[-_MAX_DISMISSALS:]
        self._dismissed_release = self._release_identity = None
        self._release_url = ''
        self._terms_context = self._terms_checked = self._terms_job = self._terms_dialog = None
        self._terms_url = ''
        self._terms_failed = False

        self.release_banner = InlineBanner(window)
        self.release_banner.action_button.clicked.connect(self._open_release)
        self.release_banner.dismiss_button.clicked.connect(self._dismiss_release)
        self.terms_banner = InlineBanner(window)
        self.terms_banner.action_button.clicked.connect(self._review_terms)
        self.announcements = AnnouncementBanner(window, self._dismiss_notice)
        self.runtime_announcements = AnnouncementBanner(window, self._dismiss_notice)
        window.account_session_loaded.connect(self._account_changed)
        window.account_session_changed.connect(self._account_changed)
        trans.languageChanged.connect(self._language_changed)

    @staticmethod
    def _service_language():
        return 'zh' if trans.current_lang == 'zh' else 'en'

    def _request_scope(self):
        from utils.usage_analytics import SEED_KEY, client_config_install_id
        install_id = None
        if self._window.usage_analytics.enabled():
            if seed := get_settings().value(SEED_KEY, '', type=str):
                install_id = client_config_install_id(seed)
        return self._language, install_id

    def start(self):
        self._running = sys.platform in _PLATFORMS
        if self._running:
            self._poll()

    def _poll(self):
        if self._polling:
            return
        if getattr(self._window, '_shutting_down', False):
            self._timer.start(1000)
            return
        self._timer.stop()
        self._polling = True
        scope = self._request_scope()
        platform = _PLATFORMS[sys.platform]

        def refresh():
            from utils.client_config import ClientConfigClient
            if self._client is None:
                self._client = ClientConfigClient()
            result = self._client.refresh(version=self._version, platform=platform, channel=self._channel,
                                          language=scope[0], install_id=scope[1])
            try:
                self._poll_finished.emit(scope, result)
            except RuntimeError:
                pass  # The window can close while a public request is in flight.

        Thread(target=refresh, name='openfocus-client-config', daemon=True).start()

    def _apply_poll(self, scope, result):
        self._polling = False
        if getattr(self._window, '_shutting_down', False):
            self._timer.start(1000)
            return
        if scope != self._request_scope():
            self._set_config(None)
            self._poll()
            return
        if result.config is not None and (
                self.config is None or result.config.telemetry_enabled != self.config.telemetry_enabled):
            set_remote_telemetry_enabled(result.config.telemetry_enabled)
        self._set_config(result.config)
        self._timer.start(max(250, min(2**31 - 1, math.ceil(result.delay_seconds * 1000))))

    def _set_config(self, config):
        if self.config != config:
            self.config = config
            self._render_notices()
            self._render_release()
        self._sync_terms()

    def _language_changed(self):
        language = self._service_language()
        if language != self._language:
            self._language = language
            self._set_config(None)
            if self._running:
                self._poll()
        self.announcements.retranslate()
        self.runtime_announcements.retranslate()
        self._render_release()
        self._render_terms()

    def _render_notices(self):
        notices = self.config.notices if self.config is not None else ()
        visible = [notice for notice in notices if not notice.dismissible or notice.id not in self._dismissed]
        self.announcements.set_notices(tuple(n for n in visible if n.display_style == 'banner'))
        self.runtime_announcements.set_notices(tuple(n for n in visible if n.display_style == 'runtime_banner'))

    def _dismiss_notice(self, notice_id):
        self._dismissed = [*self._dismissed[-(_MAX_DISMISSALS - 1):], notice_id]
        get_settings().setValue(_DISMISSED_NOTICES, self._dismissed)
        self._render_notices()

    def _render_release(self):
        release = self.config.release if self.config is not None else None
        self._release_url = ''
        if release is None:
            self.release_banner.hide()
            return
        status = release.current_version_status
        recommended = release.latest_recommended_version
        self._release_identity = (release.revision, recommended)
        if status == 'recalled':
            text = trans.t('client_release_recalled')
        elif status == 'deprecated':
            text = trans.t('client_release_deprecated')
            if release.min_supported_version:
                text += ' ' + trans.t('client_release_minimum').format(version=release.min_supported_version)
        elif (release.update_eligible and self._release_identity != self._dismissed_release
              and _is_newer(recommended.split('+', 1)[0], self._version)):
            text = trans.t('client_release_recommended').format(version=recommended)
        else:
            self.release_banner.hide()
            return
        if release.reason:
            text += '\n' + release.reason
        if status == 'recalled' or release.update_eligible:
            self._release_url = release.update_url
        self.release_banner.set_message(text, action=trans.t('btn_open_downloads') if self._release_url else '',
                                        dismiss=trans.t('btn_later') if status == 'ok' else '')

    def _open_release(self):
        if self._release_url:
            _open_url(self._release_url)

    def _dismiss_release(self):
        self._dismissed_release = self._release_identity
        self._render_release()

    def _account_changed(self, *_args):
        self._terms_checked = None
        self._sync_terms()

    def _current_terms_context(self):
        if self.config is None or not self.config.terms.reconsent_required:
            return None
        client = getattr(self._window, '_account_client', None)
        if client is not None and client.is_signed_in():
            user = client.current_user() or {}
            if user_id := user.get('id'):
                return client, user_id, self.config.terms.version
        return None

    def _sync_terms(self):
        if getattr(self._window, '_shutting_down', False):
            return
        context = self._current_terms_context()
        if context != self._terms_context:
            self._terms_context = context
            self._terms_checked = None
            self._terms_url = ''
            self._terms_failed = False
            self._render_terms()
        if context is None or self._terms_job is not None or self._terms_checked == context:
            return
        client, _, version = context

        def check(_started):
            terms = (client.me() or {}).get('terms')
            if (not isinstance(terms, dict) or terms.get('up_to_date') is not False
                    or terms.get('current_version') != version):
                return ''
            official = client.terms()
            if official['version'] == version and official.get('reconsent_required') is not False:
                return official['url']
            return ''

        self._start_terms_job(context, check, accepting=False)

    def _start_terms_job(self, context, call, *, accepting):
        from dialogs.account import _AccountJob
        job = _AccountJob(call, self._window)
        self._terms_job = context, accepting
        job.finished.connect(self._terms_finished)
        job.finished.connect(job._release)
        job.start()

    def _terms_finished(self, result, error):
        context, accepting = self._terms_job
        self._terms_job = None
        if getattr(self._window, '_shutting_down', False):
            return
        if context != self._current_terms_context():
            self._sync_terms()
            return
        if accepting:
            self._terms_failed = error is not None
            if error is None or error.category == 'invalid_terms_version':
                self._terms_url = ''
            if error is None:
                self._window.statusBar().showMessage(trans.t('account_terms_accepted'), 5000)
        elif error is None:
            self._terms_checked = context
            self._terms_url = result
        self._render_terms()

    def _render_terms(self):
        if not self._terms_url:
            self.terms_banner.hide()
            if self._terms_dialog is not None:
                self._terms_dialog.reject()
            return
        text = trans.t('account_terms_update')
        if self._terms_failed:
            text += '\n' + trans.t('account_terms_accept_failed')
        self.terms_banner.set_message(text, action=trans.t('account_terms_review'))
        self.terms_banner.action_button.setEnabled(self._terms_job is None)

    def _review_terms(self):
        context = self._terms_context
        if (self._terms_job is not None or self._terms_dialog is not None or not self._terms_url
                or context != self._current_terms_context()):
            return
        client, user_id, version = context
        url = self._terms_url
        dialog = QDialog(self._window)
        self._terms_dialog = dialog
        dialog.setWindowTitle(trans.t('account_terms_review'))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        message = QLabel(trans.t('account_terms_version').format(version=version), dialog)
        message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(message)
        buttons = QDialogButtonBox(dialog)
        review = buttons.addButton(trans.t('account_terms_review'), QDialogButtonBox.ButtonRole.ActionRole)
        consent = buttons.addButton(trans.t('account_terms_accept'), QDialogButtonBox.ButtonRole.AcceptRole)
        for button in (review, consent):
            button.setAutoDefault(False)
        cancel = buttons.addButton(trans.t('btn_cancel'), QDialogButtonBox.ButtonRole.RejectRole)
        set_confirmation_button_order(buttons)
        cancel.setDefault(True)
        cancel.setFocus()
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        review.clicked.connect(lambda: _open_url(url))
        layout.addWidget(buttons)

        def accept():
            if context == self._current_terms_context() and self._terms_job is None:
                self._terms_failed = False
                self._start_terms_job(context, lambda _: client.accept_terms(version, expected_user_id=user_id),
                                      accepting=True)
                self._render_terms()

        dialog.accepted.connect(accept)
        dialog.finished.connect(self._terms_dialog_closed)
        dialog.open()

    def _terms_dialog_closed(self, _result):
        self._terms_dialog = None
