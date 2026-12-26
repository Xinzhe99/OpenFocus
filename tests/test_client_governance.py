from dataclasses import replace
import subprocess
import sys
from threading import get_ident
from types import SimpleNamespace
from pathlib import Path

import pytest
from PyQt6.QtCore import QSettings, Qt, pyqtSignal
from PyQt6.QtWidgets import QDialogButtonBox, QMainWindow, QVBoxLayout, QWidget

from controllers import client_governance as governance
from locales import trans
from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until
from ui.inline_banner import InlineBanner
from utils.account_client import AccountError
from utils.client_config import ClientConfig, ClientNotice, ConfigRefresh, ReleasePolicy, TermsPolicy
from utils.usage_analytics import SEED_KEY, client_config_install_id


def test_gui_governance_import_defers_report_and_update_payloads():
    script = (
        "import sys\n"
        "import controllers.client_governance\n"
        "import ui.report_retry\n"
        "deferred = ('utils.client_config', 'utils.feature_telemetry', 'utils.updater',\n"
        "            'utils.report_bundle', 'utils.report_client', 'dialogs.account')\n"
        "print(','.join(name for name in deferred if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ''


class Origin:
    def __init__(self, config):
        self.config = config
        self.requests = []

    def refresh(self, **query):
        self.requests.append((query, get_ident()))
        return ConfigRefresh(self.config, 60)


class Account:
    def __init__(self, user_id, *, up_to_date=False):
        self.user_id = user_id
        self.up_to_date = up_to_date
        self.reads = 0
        self.acceptances = []
        self.error = None

    def is_signed_in(self):
        return True

    def current_user(self):
        return {'id': self.user_id}

    def me(self):
        self.reads += 1
        return {'terms': {'up_to_date': self.up_to_date, 'current_version': '2026-12-01'}}

    def terms(self):
        return {'version': '2026-12-01', 'url': 'https://account.openfocus.top/terms',
                'reconsent_required': True}

    def accept_terms(self, version, *, expected_user_id):
        self.acceptances.append((version, expected_user_id, get_ident()))
        if self.error:
            raise self.error
        self.up_to_date = True
        return {'ok': True}


def config(*notices, reconsent=False, telemetry=True, status='ok', eligible=False):
    release = ReleasePolicy(current_version_status=status, reason='Reason', min_supported_version='2.1.3',
                            latest_recommended_version='2.1.5+build', update_eligible=eligible,
                            update_url='https://openfocus.top/download', revision=4, rollout_percent=0)
    return ClientConfig(notices, release, TermsPolicy('2026-12-01', True, reconsent),
                        {'example_flag': True}, telemetry)


def notice(key, style, *, dismissible=True):
    return ClientNotice(key, 'info', style, dismissible, f'<{key}>', 'Service notice',
                        'Status page', 'https://openfocus.top/status')


class Desktop(QMainWindow):
    account_session_loaded = pyqtSignal(object, object)
    account_session_changed = pyqtSignal(object)


@pytest.fixture
def desktop(qapp, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(governance, 'get_settings', lambda: settings)
    monkeypatch.setattr(governance, 'app_display_version', lambda: '2.1.4')
    previous = trans.current_lang
    trans.set_language('en')
    window = Desktop()
    enabled = False
    window.usage_analytics = SimpleNamespace(enabled=lambda: enabled)
    origin = Origin(config())
    controller = governance.ClientGovernance(window, client=origin)
    center = QWidget(window)
    layout = QVBoxLayout(center)
    for banner in (controller.release_banner, controller.terms_banner, controller.announcements,
                   controller.runtime_announcements):
        layout.addWidget(banner)
    window.setCentralWidget(center)
    window.resize(800, 420)
    window.show()
    yield window, controller, origin, settings
    window.deleteLater()
    qapp.processEvents()
    trans.set_language(previous)


def refresh(controller, origin, updated):
    origin.config = updated
    previous = len(origin.requests)
    controller.start()
    assert wait_until(lambda: len(origin.requests) > previous and controller.config is updated)


def test_main_workspace_uses_runtime_reminder_and_stays_operable_anonymously(qapp, tmp_path, monkeypatch):
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        assert wait_until(lambda: window._account_load_job is None)
        assert not window._account_client.is_signed_in()
        desktop = window._client_governance
        origin = Origin(config(notice('runtime', 'runtime_banner'), reconsent=True, telemetry=False))
        monkeypatch.setattr(desktop, '_client', origin)
        desktop.start()
        assert wait_until(desktop.runtime_announcements.isVisible)
        assert isinstance(desktop.runtime_announcements, InlineBanner)
        assert desktop.runtime_announcements.label.text() == '<runtime>\nService notice'
        assert desktop.runtime_announcements.label.textFormat() == Qt.TextFormat.PlainText
        assert desktop.terms_banner.isHidden()
        assert window.main_splitter.isEnabled() and window.main_splitter.isVisible()
        assert origin.requests[0][1] != get_ident()
    finally:
        _destroy_main_window(qapp, window)


def test_notices_cycle_dismiss_and_expire_with_localized_scope(desktop, monkeypatch):
    window, controller, origin, settings = desktop
    opened = []
    monkeypatch.setattr(governance, '_open_url', opened.append)
    monkeypatch.setattr(window.usage_analytics, 'enabled', lambda: True)
    settings.setValue(SEED_KEY, 'local-usage-seed')
    first = config(notice('first', 'banner'), notice('second', 'banner', dismissible=False))
    refresh(controller, origin, first)
    bar = controller.announcements
    query = origin.requests[-1][0]
    assert query['language'] == 'en' and query['channel'] == 'stable'
    assert query['platform'] in {'windows', 'macos', 'linux'}
    assert query['install_id'] == client_config_install_id('local-usage-seed')
    assert query['install_id'] != 'local-usage-seed'
    assert controller.config.feature_flags['example_flag'] is True
    assert bar.next_button.isVisible() and '<first>' in bar.label.text()
    bar.next_button.click()
    assert '<second>' in bar.label.text() and bar.dismiss_button.isHidden()
    bar.action_button.click()
    assert opened == ['https://openfocus.top/status']
    bar.next_button.click()
    bar.dismiss_button.click()
    assert '<second>' in bar.label.text() and bar.next_button.isHidden()
    monkeypatch.setattr(window.usage_analytics, 'enabled', lambda: False)
    origin.config = replace(first, notices=(first.notices[0],))
    trans.set_language('zh')
    assert wait_until(lambda: controller.config is origin.config)
    assert origin.requests[-1][0]['language'] == 'zh'
    assert origin.requests[-1][0]['install_id'] is None
    assert bar.isHidden()
    refresh(controller, origin, first)
    assert bar.isVisible()
    refresh(controller, origin, None)
    assert bar.isHidden() and controller.runtime_announcements.isHidden()


def test_remote_release_rollout_and_telemetry_are_applied_independently(desktop, monkeypatch):
    _, controller, origin, _ = desktop
    opened, gate = [], []
    monkeypatch.setattr(governance, '_open_url', opened.append)
    monkeypatch.setattr(governance, 'set_remote_telemetry_enabled', gate.append)
    refresh(controller, origin, config(telemetry=False))
    assert controller.release_banner.isHidden()
    refresh(controller, origin, config(status='deprecated', telemetry=False))
    assert '2.1.3' in controller.release_banner.label.text()
    assert controller.release_banner.action_button.isHidden()
    refresh(controller, origin, config(status='recalled', eligible=True, telemetry=False))
    assert controller.release_banner.isVisible() and controller.release_banner.dismiss_button.isHidden()
    controller.release_banner.action_button.click()
    assert opened == ['https://openfocus.top/download']
    refresh(controller, origin, None)
    assert gate == [False] and controller.release_banner.isHidden()
    refresh(controller, origin, config(eligible=True))
    assert gate == [False, True] and '2.1.5' in controller.release_banner.label.text()
    controller.release_banner.dismiss_button.click()
    assert controller.release_banner.isHidden()


def test_terms_prompt_checks_server_and_requires_an_explicit_acceptance(desktop, monkeypatch):
    window, controller, origin, _ = desktop
    account = Account('account-one', up_to_date=True)
    window._account_client = account
    refresh(controller, origin, config())
    assert account.reads == 0
    refresh(controller, origin, config(reconsent=True))
    assert wait_until(lambda: controller._terms_job is None)
    assert account.reads == 1 and controller.terms_banner.isHidden()
    opened = []
    monkeypatch.setattr(governance, '_open_url', opened.append)
    account.up_to_date = False
    window.account_session_changed.emit(account)
    assert wait_until(controller.terms_banner.isVisible)

    def button(role):
        box = controller._terms_dialog.findChild(QDialogButtonBox)
        return next(item for item in box.buttons() if box.buttonRole(item) == role)

    controller.terms_banner.action_button.click()
    button(QDialogButtonBox.ButtonRole.ActionRole).click()
    assert opened == ['https://account.openfocus.top/terms'] and account.acceptances == []
    button(QDialogButtonBox.ButtonRole.RejectRole).click()
    assert account.acceptances == [] and controller.terms_banner.isVisible()

    account.error = AccountError('network')
    controller.terms_banner.action_button.click()
    button(QDialogButtonBox.ButtonRole.AcceptRole).click()
    assert wait_until(lambda: controller.terms_banner.action_button.isEnabled())
    assert trans.t('account_terms_accept_failed') in controller.terms_banner.label.text()
    account.error = None
    controller.terms_banner.action_button.click()
    button(QDialogButtonBox.ButtonRole.AcceptRole).click()
    assert wait_until(controller.terms_banner.isHidden)
    assert len(account.acceptances) == 2
    assert all(item[:2] == ('2026-12-01', 'account-one') and item[2] != get_ident()
               for item in account.acceptances)
    assert window.statusBar().currentMessage() == trans.t('account_terms_accepted')


def test_account_switch_invalidates_open_terms_review(desktop):
    window, controller, origin, _ = desktop
    account = window._account_client = Account('account-one')
    refresh(controller, origin, config(reconsent=True))
    assert wait_until(controller.terms_banner.isVisible)
    controller.terms_banner.action_button.click()
    assert controller._terms_dialog.isVisible()
    other = window._account_client = Account('account-two', up_to_date=True)
    window.account_session_changed.emit(other)
    assert controller._terms_dialog is None
    assert wait_until(lambda: controller._terms_job is None)
    assert controller.terms_banner.isHidden() and account.acceptances == other.acceptances == []
