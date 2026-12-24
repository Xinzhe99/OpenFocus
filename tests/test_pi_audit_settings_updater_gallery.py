"""Regression tests for settings/inert-status, updater-cancel UI, gallery pagination, and thumb parsing."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QLabel, QProgressBar, QPushButton, QWidget


def test_ini_settings_status_enum_matches_qsettings_contract(tmp_path):
    from utils._ini_settings import IniSettings

    settings = IniSettings(tmp_path / "settings.ini")
    assert settings.Status.NoError == 0
    assert settings.Status.AccessError == 1
    assert settings.NO_ERROR == settings.Status.NoError
    assert settings.ACCESS_ERROR == settings.Status.AccessError
    assert settings.status() == settings.Status.NoError
    assert settings.status() == 0


def test_settings_write_ok_accepts_ini_qsettings_and_mocks(tmp_path):
    from PyQt6.QtCore import QSettings
    from utils._ini_settings import IniSettings
    from utils.settings_store import settings_write_ok

    assert settings_write_ok(IniSettings(tmp_path / "ini.ini"))
    assert settings_write_ok(QSettings(str(tmp_path / "qt.ini"), QSettings.Format.IniFormat))

    class FakeStatus:
        class NoError:
            value = 0

    assert settings_write_ok(SimpleNamespace(Status=FakeStatus, status=lambda: FakeStatus.NoError()))
    assert settings_write_ok(SimpleNamespace(status=lambda: 0))
    assert not settings_write_ok(SimpleNamespace(status=lambda: 1))

    class AccessError:
        value = 1

    assert not settings_write_ok(SimpleNamespace(Status=FakeStatus, status=lambda: AccessError()))


def test_update_manager_bool_settings_work_with_ini_settings(qapp, tmp_path, monkeypatch):
    from controllers.update_manager import UpdateManager
    from utils import settings_store
    from utils._ini_settings import IniSettings

    ini_path = tmp_path / "manager.ini"
    ini = IniSettings(ini_path)
    monkeypatch.setattr(settings_store, "get_settings", lambda: ini)
    host = SimpleNamespace(_shutting_down=False, prepare_for_update_restart=lambda: True)
    manager = UpdateManager(host)
    try:
        manager.set_auto_download(False)
        manager.set_include_beta(True)
        manager.set_include_beta(False)
        assert manager.auto_download is False
        assert manager.include_beta is False
        persisted = IniSettings(ini_path)
        assert persisted.value("updates/auto_download") == "false"
        assert persisted.value("updates/include_beta") == "false"
    finally:
        manager._idle_timer.stop()
        manager._check_timer.stop()
        manager.deleteLater()
        qapp.processEvents()


def test_save_bool_setting_rolls_back_on_access_error(monkeypatch):
    from controllers.update_manager import UpdateManager

    class BrokenSettings:
        Status = SimpleNamespace(NoError=0)

        def __init__(self):
            self.values = {}

        def setValue(self, key, value):
            self.values[key] = value

        def sync(self):
            return None

        def status(self):
            return 1

    settings = BrokenSettings()
    with pytest.raises(OSError):
        UpdateManager._save_bool_setting(settings, "updates/auto_download", True, False)
    assert settings.values["updates/auto_download"] is False


@pytest.fixture
def settings_host(qapp):
    window = QWidget()
    window.tile_enabled = True
    window.tile_block_size = 1024
    window.tile_overlap = 256
    window.tile_threshold = 2048
    window.thread_count = 4
    window.reg_downscale_width = 1024
    window.ai_batch_size = 2
    window._fusion_parameters_by_method = {"stackmffv3": {"mode": "soft", "inference_scale": "single"}}
    window.fusion_parameters_for = lambda method, depth=False: dict(
        window._fusion_parameters_by_method.get(method, {}))
    window.set_fusion_parameters = lambda method, values: window._fusion_parameters_by_method.__setitem__(
        method, dict(values))
    window.resource_preference = "maximum"
    window.restore_last_stack = False
    window.ask_load_scale = True
    window.saved = []
    window.persist_settings = lambda: window.saved.append(window.tile_block_size)
    window.update_manager = SimpleNamespace(auto_download=True, include_beta=False)
    window.update_manager.set_auto_download = lambda value: setattr(
        window.update_manager, "auto_download", value)
    window.update_manager.set_include_beta = lambda value: setattr(
        window.update_manager, "include_beta", value)
    yield window
    window.deleteLater()
    qapp.processEvents()


def test_advanced_settings_apply_accepts_ini_settings(qapp, settings_host, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store
    from utils._ini_settings import IniSettings

    ini = IniSettings(tmp_path / "dialog.ini")
    monkeypatch.setattr(settings_store, "get_settings", lambda: ini)
    dialog = AdvancedSettingsDialog(settings_host)
    try:
        dialog._reports_choice_touched = True
        dialog._apply()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert ini.value(settings_store.REPORTS_CHOICE_KEY) == "chosen"
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_advanced_settings_apply_rejects_access_error(qapp, settings_host, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store
    from utils._ini_settings import IniSettings

    class FailingIniSettings(IniSettings):
        def sync(self):
            self._status = self.Status.AccessError

    ini = FailingIniSettings(tmp_path / "dialog-fail.ini")
    monkeypatch.setattr(settings_store, "get_settings", lambda: ini)
    dialog = AdvancedSettingsDialog(settings_host)
    try:
        dialog._reports_choice_touched = True
        dialog._apply()
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert dialog.status.text()
    finally:
        dialog.deleteLater()
        qapp.processEvents()


@pytest.fixture
def update_manager(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from controllers.update_manager import UpdateManager
    from utils import settings_store

    settings = QSettings(str(tmp_path / "update.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: settings)
    host = SimpleNamespace(_shutting_down=False, prepare_for_update_restart=lambda: True)
    manager = UpdateManager(host)
    try:
        yield manager
    finally:
        manager._idle_timer.stop()
        manager._check_timer.stop()
        manager.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("kind", ["download", "stage"])
def test_cancelled_beta_task_after_disabling_beta_finishes_idle(
    update_manager, monkeypatch, kind
):
    from controllers import update_manager as um
    from utils import self_update

    manager = update_manager
    monkeypatch.setattr(self_update, "discard_staging", lambda tag: None)
    manager.set_include_beta(True)
    manager.tag = "v999-beta.1"
    manager.zip_url = "https://example.invalid/update.zip"
    if kind == "download":
        manager.state = um.STATE_DOWNLOADING
        manager._download = SimpleNamespace(isRunning=lambda: True, cancel=lambda: None)
    else:
        manager.state = um.STATE_STAGING
        manager._stage = SimpleNamespace(isRunning=lambda: True, cancel=lambda: None)

    manager.set_include_beta(False)
    assert manager.tag == "" and manager.zip_url == ""
    if kind == "download":
        manager._on_download_done(False, "cancelled", "v999-beta.1", generation=1)
    else:
        manager._on_staged(False, "cancelled", "update.zip", "stage-root", "v999-beta.1", generation=1)
    assert manager.state == um.STATE_IDLE


def test_non_beta_cancellation_keeps_cancelled_state(update_manager):
    from controllers import update_manager as um

    manager = update_manager
    manager.tag = "v999"
    manager.state = um.STATE_CANCELLING
    manager._on_download_done(False, "cancelled", "v999")
    assert manager.state == um.STATE_CANCELLED


def _indicator_host(manager):
    indicator = QWidget()
    label = QLabel()
    progress = QProgressBar()
    button = QPushButton()
    bar = SimpleNamespace(visible=None)
    bar.setVisible = lambda value: setattr(bar, "visible", value)
    host = SimpleNamespace(
        _update_indicator=indicator,
        _update_manager_instance=manager,
        ui_objs={},
        btn_update_action=button,
        lbl_update_status=label,
        update_progress=progress,
        statusBar=lambda: bar,
    )
    return host, (indicator, label, progress, button)


def test_update_indicator_hides_dead_cancel_and_retry_actions(qapp):
    import main  # ensure main._peek_lazy_attr hook is active (matches full-suite import order)
    from controllers import update_manager as um
    from ui.update_ui import UpdateUIMixin
    assert hasattr(main, "_peek_lazy_attr")

    def fake_manager(state, zip_url=""):
        return SimpleNamespace(
            state=state, tag="v999-beta.1", percent=0, zip_url=zip_url, staged_tag=lambda: None,
        )

    host, widgets = _indicator_host(fake_manager(um.STATE_CANCELLED))
    try:
        UpdateUIMixin._refresh_update_indicator(host)
        assert host._update_indicator.isHidden()
    finally:
        for widget in widgets:
            widget.deleteLater()

    host, widgets = _indicator_host(fake_manager(um.STATE_FAILED))
    try:
        UpdateUIMixin._refresh_update_indicator(host)
        assert not host._update_indicator.isHidden()
        assert host.btn_update_action.isHidden()
    finally:
        for widget in widgets:
            widget.deleteLater()

    host, widgets = _indicator_host(fake_manager(um.STATE_FAILED, "https://example.invalid/update.zip"))
    try:
        UpdateUIMixin._refresh_update_indicator(host)
        assert not host.btn_update_action.isHidden()
        assert host.btn_update_action.text() != ""
    finally:
        for widget in widgets:
            widget.deleteLater()


def test_gallery_append_after_filtered_empty_page_clears_placeholder(qapp):
    from dialogs.gallery_hub import GalleryHubDialog

    hub = GalleryHubDialog()
    try:
        hub._active_search = "focus"
        hub._square_works = [{"id": "hidden", "title": "Other"}]
        hub._square_next_cursor = "page-2"
        hub._render_square_grid()
        assert hub._square_grid.count() == 1
        assert isinstance(hub._square_grid.itemAtPosition(0, 0).widget(), QLabel)

        hub._square_feed_generation = 4
        hub._apply_feed_page(
            4,
            {"items": [{"id": "match", "title": "Focus stack"}], "next_cursor": None},
            append=True,
        )
        assert hub._square_grid.count() == 1
        assert not isinstance(hub._square_grid.itemAtPosition(0, 0).widget(), QLabel)
        assert [w["id"] for w in hub._square_works] == ["hidden", "match"]
    finally:
        hub.close()
        qapp.processEvents()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("inf", 40),
        ("-inf", 40),
        ("infinity", 40),
        (float("inf"), 40),
        ("nan", 40),
        ("bad", 40),
        (None, 40),
        ("88", 88),
        ("1", 24),
        ("999", 160),
    ],
)
def test_source_list_thumb_size_handles_nonfinite_and_bad_values(monkeypatch, raw, expected):
    from utils import settings_store

    monkeypatch.setattr(settings_store, "get_settings", lambda: SimpleNamespace(
        value=lambda *args, **kwargs: raw,
    ))
    assert settings_store.get_source_list_thumb_size() == expected
