"""Behavioral boundaries for settings drafts, flat fields, and feedback."""
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog, QPushButton, QWidget


@pytest.fixture
def settings_window(qapp):
    window = QWidget()
    window.tile_enabled = True
    window.tile_block_size = 1024
    window.tile_overlap = 256
    window.tile_threshold = 2048
    window.thread_count = 4
    window.reg_downscale_width = 1024
    window.align_cache_enabled = True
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

def test_advanced_form_resists_centered_style_and_wraps_long_rows(qapp):
    from PyQt6.QtCore import QRect, Qt
    from PyQt6.QtWidgets import (
        QLabel, QLineEdit, QProxyStyle, QStyle, QStyleFactory, QVBoxLayout,
    )
    from dialogs.advanced_settings import _section

    class CenteredFormStyle(QProxyStyle):
        def styleHint(self, hint, option=None, widget=None, returnData=None):
            if hint == QStyle.StyleHint.SH_FormLayoutFormAlignment:
                return (Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop).value
            return super().styleHint(hint, option, widget, returnData)

    host = QWidget()
    style = CenteredFormStyle(QStyleFactory.create("Fusion"))
    style.setParent(host)
    host.setStyle(style)
    form = _section(QVBoxLayout(host), "Settings")
    label = QLabel("A long translated setting")
    label.setFixedWidth(180)
    field = QLineEdit()
    field.setFixedWidth(110)
    form.addRow(label, field)
    try:
        form.setGeometry(QRect(0, 0, 600, 100))
        assert label.geometry().left() < 20
        assert label.geometry().top() <= field.geometry().bottom()
        assert field.geometry().top() <= label.geometry().bottom()
        form.setGeometry(QRect(0, 0, 240, 100))
        assert field.geometry().top() > label.geometry().top()
    finally:
        host.deleteLater()


def test_settings_overlap_is_visible_and_cancel_is_a_draft(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.spin_block.setValue(256)
    assert dialog.spin_overlap.maximum() == 128
    assert dialog.spin_overlap.value() == 128
    dialog.chk_auto_update.setChecked(False)
    dialog.chk_include_beta.setChecked(True)
    dialog.reject()
    assert settings_window.tile_block_size == 1024
    assert settings_window.tile_overlap == 256
    assert settings_window.update_manager.auto_download
    assert not settings_window.update_manager.include_beta
    assert not settings_window.saved
    dialog.deleteLater()


def test_storage_directory_browse_cancel_and_save(settings_window, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from core import frame_storage
    from dialogs import advanced_settings
    from utils import settings_store

    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    store = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: store)
    monkeypatch.setattr(advanced_settings.FileDialog, 'getExistingDirectory',
                        lambda *args: str(tmp_path))
    settings_window.persist_settings = lambda: settings_store.save_window_settings(settings_window)

    dialog = advanced_settings.AdvancedSettingsDialog(settings_window)
    dialog._browse_storage_directory()
    dialog.reject()
    assert frame_storage.storage_directory() == frame_storage.tempfile.gettempdir()
    assert not store.contains('rendering/storage_directory')

    dialog = advanced_settings.AdvancedSettingsDialog(settings_window)
    dialog.storage_directory.setText(str(tmp_path))
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    image = frame_storage.create_frame((2, 2), np.uint8)
    assert Path(image.filename).parent == tmp_path
    restored = SimpleNamespace()
    settings_store.load_window_settings(restored)
    assert restored.storage_directory == str(tmp_path)
    del image

    dialog = advanced_settings.AdvancedSettingsDialog(settings_window)
    dialog.storage_directory.clear()
    dialog._apply()
    assert frame_storage.storage_directory() == frame_storage.tempfile.gettempdir()
    assert store.value('rendering/storage_directory') == ''


def test_unavailable_saved_storage_does_not_block_other_settings(settings_window, tmp_path, monkeypatch):
    from core import frame_storage
    from dialogs import advanced_settings

    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    missing = str(tmp_path / 'missing')
    settings_window.storage_directory = missing
    frame_storage.restore_storage_directory(missing)
    dialog = advanced_settings.AdvancedSettingsDialog(settings_window)
    dialog.spin_block.setValue(512)
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.tile_block_size == 512
    assert settings_window.storage_directory == frame_storage._storage_directory == missing
    assert frame_storage.storage_directory() == frame_storage.tempfile.gettempdir()


def test_invalid_storage_directory_keeps_previous_settings(settings_window, tmp_path, monkeypatch):
    from core import frame_storage
    from dialogs import advanced_settings

    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    previous = tmp_path / 'previous'
    previous.mkdir()
    frame_storage.configure_storage_directory(previous)
    settings_window.storage_directory = str(previous)
    dialog = advanced_settings.AdvancedSettingsDialog(settings_window)
    dialog.storage_directory.setText(str(tmp_path / 'missing'))
    dialog.spin_block.setValue(512)
    dialog._apply()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert frame_storage.storage_directory() == settings_window.storage_directory == str(previous)
    assert settings_window.tile_block_size == 1024
    assert dialog.status.text()
    assert not settings_window.saved


@pytest.mark.parametrize('previous_exists', [True, False])
def test_storage_directory_rolls_back_when_save_fails(settings_window, tmp_path, monkeypatch, previous_exists):
    from core import frame_storage
    from dialogs import advanced_settings

    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    previous, requested = tmp_path / 'previous', tmp_path / 'requested'
    if previous_exists:
        previous.mkdir()
    requested.mkdir()
    frame_storage.restore_storage_directory(previous)
    settings_window.storage_directory = str(previous)
    def fail():
        raise OSError('disk full')
    settings_window.persist_settings = fail
    dialog = advanced_settings.AdvancedSettingsDialog(settings_window)
    dialog.storage_directory.setText(str(requested))
    dialog._apply()
    assert frame_storage._storage_directory == settings_window.storage_directory == str(previous)
    effective = str(previous) if previous_exists else frame_storage.tempfile.gettempdir()
    assert frame_storage.storage_directory() == effective
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_saved_storage_directory_restores_or_reports_unavailable(tmp_path, monkeypatch):
    import main
    from core import frame_storage

    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    window = SimpleNamespace(storage_directory=str(tmp_path))
    assert main._restore_storage_directory(window) is None
    assert frame_storage.storage_directory() == str(tmp_path)
    missing = str(tmp_path / 'missing')
    window.storage_directory = missing
    warning = main._restore_storage_directory(window)
    assert window.storage_directory == missing
    assert frame_storage.storage_directory() == frame_storage.tempfile.gettempdir()
    assert frame_storage._storage_directory == missing
    assert missing in warning and frame_storage.tempfile.gettempdir() in warning


def test_full_saved_storage_does_not_claim_fallback(tmp_path, monkeypatch):
    import errno
    import main
    from core import frame_storage

    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    def full(path):
        raise OSError(errno.ENOSPC, 'disk full')
    monkeypatch.setattr(main, 'configure_storage_directory', full)
    window = SimpleNamespace(storage_directory=str(tmp_path))
    warning = main._restore_storage_directory(window)
    assert 'disk full' in warning
    assert frame_storage._storage_directory == str(tmp_path)
    assert frame_storage.tempfile.gettempdir() not in warning


def test_settings_preserve_supported_tile_and_registration_ranges(settings_window):
    """Values the renderer accepts must not be clamped on the way through."""
    settings_window.tile_block_size = 8192
    settings_window.tile_overlap = 4096
    settings_window.tile_threshold = 60000
    settings_window.reg_downscale_width = 8192

    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    assert dialog.spin_block.value() == 8192
    assert dialog.spin_overlap.value() == 4096
    assert dialog.spin_threshold.value() == 60000
    assert dialog.spin_reg_width.value() == 8192

    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.tile_block_size == 8192
    assert settings_window.tile_overlap == 4096
    assert settings_window.tile_threshold == 60000
    assert settings_window.reg_downscale_width == 8192
    dialog.deleteLater()


def test_settings_pages_expose_translated_controls_and_privacy_defaults(settings_window):
    from PyQt6.QtWidgets import QTabWidget
    from core import developer_options as dev_opts
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from locales import trans

    dialog = AdvancedSettingsDialog(settings_window)
    tabs = dialog.findChild(QTabWidget)
    pages = (
        ('advanced_tab_general', [dialog.chk_experimental_features, dialog.chk_auto_error_reports,
                                  dialog.chk_usage, dialog.storage_directory, dialog.output_prefix]),
        ('group_fusion', [dialog.manual_tile_disclosure,
                          dialog.combo_resources, dialog.tile_status]),
        ('advanced_tab_registration', [dialog.spin_reg_width, dialog.registration_options_disclosure]),
        ('advanced_tab_other', [dialog.chk_restore, dialog.chk_ask_scale,
                                dialog.chk_auto_update, dialog.chk_include_beta]),
        ('developer_options_tab', [dialog.edit_dev_key, dialog.btn_dev_key_toggle,
                                   dialog.btn_dev_verify, dialog.btn_dev_lock,
                                   dialog.chk_dev_community]),
    )
    dialog.show()
    try:
        # Community/Gallery tab is strictly hidden by default unless unlocked & enabled.
        assert tabs.count() == len(pages) and tabs.currentIndex() == 0
        assert tabs.property('controlId') == 'advanced_settings_tabs'
        assert dialog.chk_usage.isChecked() and dialog.chk_auto_error_reports.isChecked()
        assert dialog.chk_usage.text() == trans.t('usage_enabled')
        assert dialog.chk_auto_error_reports.text() == trans.t('report_auto_setting')
        assert not dialog.chk_dev_community.isEnabled()
        assert not dialog.chk_dev_community.isChecked()
        for index, (key, controls) in enumerate(pages):
            assert tabs.tabText(index) == trans.t(key)
            tabs.setCurrentIndex(index)
            assert all(control.isVisible() for control in controls)
            assert all(tabs.currentWidget().isAncestorOf(control) for control in controls)
        assert dialog.manual_tile_panel.isHidden()
        assert dialog.openfocus_registration_panel.isHidden()
        keys = {key for key, _ in pages} | {'advanced_privacy', 'advanced_working_storage',
                                              'advanced_tile_memory_status', 'advanced_tile_manual',
                                              'advanced_tile_neural_status', 'gallery_settings_tab'}
        for code in trans.PACK_ORDER:
            assert all(trans.translations[code].get(key) for key in keys)
    finally:
        dialog.reject()
        dialog.deleteLater()

    # When Community is unlocked and enabled via Developer Options, gallery_settings_tab appears.
    dev_opts.save_developer_grant(
        dev_opts.DeveloperGrant(
            key_prefix="ofdev_test...",
            label="Test",
            features=[dev_opts.FEATURE_COMMUNITY],
            verified_at="2026-11-27T00:00:00Z",
            server_validated=True,
        )
    )
    dev_opts.set_developer_feature_enabled(dev_opts.FEATURE_COMMUNITY, True)
    unlocked_dialog = AdvancedSettingsDialog(settings_window)
    unlocked_tabs = unlocked_dialog.findChild(QTabWidget)
    unlocked_dialog.show()
    try:
        assert unlocked_tabs.count() == 6
        assert unlocked_tabs.tabText(4) == trans.t('gallery_settings_tab')
        assert unlocked_tabs.tabText(5) == trans.t('developer_options_tab')
        unlocked_tabs.setCurrentIndex(4)
        gallery_controls = [
            unlocked_dialog.chk_danmaku_enabled, unlocked_dialog.combo_danmaku_position,
            unlocked_dialog.spin_danmaku_font_size, unlocked_dialog.spin_danmaku_opacity,
            unlocked_dialog.combo_danmaku_density, unlocked_dialog.gallery_download_dir,
            unlocked_dialog.gallery_cache_dir, unlocked_dialog.spin_gallery_cache_limit,
            unlocked_dialog.btn_clear_gallery_cache,
        ]
        assert all(control.isVisible() for control in gallery_controls)
        assert all(unlocked_tabs.currentWidget().isAncestorOf(control) for control in gallery_controls)
    finally:
        unlocked_dialog.reject()
        unlocked_dialog.deleteLater()
        dev_opts.clear_developer_grant()


def test_registration_page_fits_collapsed_and_expanded_controls(qapp, settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog

    settings_window.legacy_features = True
    dialog = AdvancedSettingsDialog(settings_window)
    try:
        dialog.show()
        dialog.tabs.setCurrentIndex(2)
        qapp.processEvents()
        collapsed = dialog.height()
        toggle = dialog.registration_options_disclosure
        toggle.click()
        qapp.processEvents()
        assert dialog.openfocus_registration_panel.isVisible()
        assert dialog.height() > collapsed
        toggle.click()
        qapp.processEvents()
        assert dialog.height() == collapsed
    finally:
        dialog.reject()
        dialog.deleteLater()


def test_collapsing_optional_settings_preserves_edits(settings_window):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from core.algorithms import get_fusion
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from locales import trans

    settings_window.legacy_features = True
    settings_window.current_fusion_method = lambda: 'stackmffv3'
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.show()
    dialog.tabs.setCurrentIndex(1)
    manual_tiles = dialog.manual_tile_disclosure
    tile_controls = (dialog.chk_tile, dialog.spin_block, dialog.spin_overlap, dialog.spin_threshold)
    assert not manual_tiles.isChecked() and dialog.tile_status.isVisible()
    assert not any(control.isVisible() for control in tile_controls)
    status = trans.t('advanced_tile_neural_status')
    method = get_fusion('stackmffv3').display_name
    assert dialog.tile_status.text() == status.format(method=method, block=1024)
    manual_tiles.setFocus()
    QTest.keyClick(manual_tiles, Qt.Key.Key_Space)
    assert manual_tiles.isChecked() and all(control.isVisible() for control in tile_controls)
    dialog.spin_block.setValue(768)
    dialog.spin_overlap.setValue(192)
    dialog.spin_threshold.setValue(4096)
    assert dialog.tile_status.text() == status.format(method=method, block=768)
    QTest.keyClick(manual_tiles, Qt.Key.Key_Space)
    assert not manual_tiles.isChecked() and dialog.manual_tile_panel.isHidden()
    dialog.tabs.setCurrentIndex(2)
    dialog.registration_options_disclosure.click()
    editor = dialog.openfocus_registration_panel.editors['reference_frame']
    assert editor.isVisible()
    editor.setValue(3)
    dialog.registration_options_disclosure.click()
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.tile_enabled
    assert (settings_window.tile_block_size, settings_window.tile_overlap,
            settings_window.tile_threshold) == (768, 192, 4096)
    assert settings_window._registration_parameters_by_method['openfocus']['reference_frame'] == 3
    dialog.deleteLater()


def _render_settings_window():
    from PyQt6.QtWidgets import QCheckBox

    window = QWidget()
    window.sharpen_strength = 100
    window.defect_mask_path, window.sensor_denoise = '', False
    for name in ('chk_reverse_order', 'chk_exposure_match', 'chk_exposure_match_rgb',
                 'chk_auto_defect_repair', 'chk_base_correct', 'chk_sharpen_output'):
        setattr(window, name, QCheckBox(window))
    return window


def test_render_settings_blocks_accept_on_unverified_sensor_mask(qapp, tmp_path):
    from dialogs.render_settings import RenderSettingsDialog

    window = _render_settings_window()
    dialog = RenderSettingsDialog(window)
    try:
        dialog.show()
        dialog.sensor_cleanup.path.setText(str(tmp_path / 'missing-mask.png'))
        dialog.accept()
        assert dialog.isVisible() and dialog.sensor_cleanup.extent.text()
        assert dialog.focusWidget() is dialog.sensor_cleanup.path
    finally:
        dialog.close()
        window.deleteLater()


def test_sensor_cleanup_controls_live_in_render_settings_only(qapp, settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from dialogs.render_settings import RenderSettingsDialog
    from ui.sensor_cleanup import SensorCleanupControls

    window = _render_settings_window()
    render_dialog = RenderSettingsDialog(window)
    advanced = AdvancedSettingsDialog(settings_window)
    try:
        assert isinstance(render_dialog.sensor_cleanup, SensorCleanupControls)
        assert not any(isinstance(widget, SensorCleanupControls)
                       for widget in advanced.findChildren(QWidget))
        render_dialog.sensor_cleanup.denoise.setChecked(True)
        render_dialog.accept()
        assert window.sensor_denoise
        assert render_dialog.result() == QDialog.DialogCode.Accepted
    finally:
        advanced.deleteLater()
        render_dialog.close()
        window.deleteLater()


def test_apply_preserves_hidden_and_unedited_preferences(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog

    previous = dict(collect_alignment_report=True, align_cache_enabled=False, profile_performance=True,
                    thread_count=300, ai_batch_size=7)
    for name, value in previous.items():
        setattr(settings_window, name, value)
    dialog = AdvancedSettingsDialog(settings_window)
    removed = ('chk_collect_alignment_report', 'btn_alignment_report', 'chk_align_cache',
               'btn_clear_align_cache', 'combo_align_failure', 'chk_profile_performance',
               'btn_performance_report', 'chk_debug_logging', 'btn_open_logs')
    assert not any(hasattr(dialog, name) for name in removed)
    assert (dialog.spin_threads.value(), dialog.spin_batch_size.value()) == (256, 7)
    dialog.output_prefix.setText('series')
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert all(getattr(settings_window, name) == value for name, value in previous.items())
    dialog.deleteLater()


def test_disabled_tiling_ignores_invalid_draft_and_preserves_settings(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog

    dialog = AdvancedSettingsDialog(settings_window)
    dialog.spin_block.setValue(512)
    dialog.chk_tile.setChecked(False)
    dialog.spin_threshold.lineEdit().setText('')
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.tile_enabled is False
    assert settings_window.tile_block_size == 1024
    assert settings_window.tile_overlap == 256
    assert settings_window.tile_threshold == 2048
    dialog.deleteLater()


def test_settings_submit_commits_visible_values_and_update_preference(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.spin_block.setValue(256)
    dialog.chk_auto_update.setChecked(False)
    dialog.chk_include_beta.setChecked(True)
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.tile_block_size == 256
    assert settings_window.tile_overlap == 128
    assert settings_window.update_manager.auto_download is False
    assert settings_window.update_manager.include_beta is True
    assert settings_window.saved == [256]
    dialog.deleteLater()


def test_beta_preference_in_welcome_and_settings(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from dialogs.welcome import WelcomeDialog

    welcome = WelcomeDialog(settings_window, main_window=settings_window)
    welcome.show()
    assert not welcome.chk_include_beta.isVisible()
    welcome._settings_button.click()
    assert welcome.chk_include_beta.isVisible()
    assert not welcome.chk_include_beta.isChecked()
    welcome.chk_include_beta.click()
    assert settings_window.update_manager.include_beta
    welcome.close()

    welcome = WelcomeDialog(settings_window, main_window=settings_window)
    assert welcome.chk_include_beta.isChecked()
    welcome.close()

    dialog = AdvancedSettingsDialog(settings_window)
    assert dialog.chk_include_beta.isChecked()
    dialog.chk_include_beta.setChecked(False)
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not settings_window.update_manager.include_beta
    welcome = WelcomeDialog(settings_window, main_window=settings_window)
    assert not welcome.chk_include_beta.isChecked()
    welcome.close()
    dialog.deleteLater()


def test_beta_preference_rolls_back_if_settings_save_fails(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog

    def fail():
        raise OSError("settings unavailable")

    settings_window.persist_settings = fail
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.chk_include_beta.setChecked(True)
    dialog._apply()
    assert not settings_window.update_manager.include_beta
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.deleteLater()


def test_resource_mode_is_a_visible_draft(settings_window):
    """Resource mode commits like every other field and defaults to maximum."""
    from constants import RESOURCE_PREFERENCE_DEFAULT
    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    assert dialog.combo_resources.itemData(0) == RESOURCE_PREFERENCE_DEFAULT
    assert dialog.combo_resources.currentData() == RESOURCE_PREFERENCE_DEFAULT
    dialog.combo_resources.setCurrentIndex(
        dialog.combo_resources.findData("responsive"))
    dialog.reject()
    assert settings_window.resource_preference == RESOURCE_PREFERENCE_DEFAULT

    dialog = AdvancedSettingsDialog(settings_window)
    dialog.combo_resources.setCurrentIndex(
        dialog.combo_resources.findData("balanced"))
    dialog._apply()
    assert settings_window.resource_preference == "balanced"
    dialog.deleteLater()


def test_resource_mode_only_changes_concurrency(settings_window):
    """It must never reach the fusion parameters that shape the image."""
    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.combo_resources.setCurrentIndex(
        dialog.combo_resources.findData("responsive"))
    dialog.spin_block.setValue(512)
    dialog._apply()
    assert settings_window.resource_preference == "responsive"
    assert settings_window.tile_block_size == 512
    assert settings_window.fusion_parameters_for("stackmffv3") == {"mode": "soft", "inference_scale": "single"}
    dialog.deleteLater()


def test_settings_failure_does_not_partially_commit(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.spin_block.setValue(512)
    dialog.chk_auto_update.setChecked(False)

    def fail():
        raise OSError("disk full")

    settings_window.persist_settings = fail
    dialog._apply()
    assert settings_window.tile_block_size == 1024
    assert settings_window.update_manager.auto_download is True
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "disk full" in dialog.status.text()
    dialog.deleteLater()

def test_accepting_an_unrelated_change_preserves_tile_requests(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog

    settings_window.tile_block_size = 256
    settings_window.tile_overlap = 256  # Effective cap for this block is 128 px.
    dialog = AdvancedSettingsDialog(settings_window)
    assert dialog.spin_overlap.value() == 128
    dialog.chk_restore.setChecked(True)
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.tile_overlap == 256
    assert settings_window.tile_block_size == 256
    dialog.deleteLater()


def test_openfocus_advanced_draft_accept_and_persistence(settings_window, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from core.algorithms import desktop_registration_parameters
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store

    store = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: store)
    window = settings_window
    window.legacy_features = True
    window._registration_parameters_by_method = {
        'openfocus': {'max_shift_ratio': .12, 'reference_frame': 4, 'failure_policy': 'fail'},
        'ecc': {'failure_policy': 'continue'},
    }
    window.current_alignment_method = lambda: 'ecc'
    window.registration_parameters_for = lambda method: desktop_registration_parameters(
        method, window._registration_parameters_by_method.get(method))
    window.persist_settings = lambda: settings_store.save_parameter_memories(window)

    dialog = AdvancedSettingsDialog(window)
    editors = dialog.openfocus_registration_panel.editors
    assert set(editors) == {
        'max_shift_x_ratio', 'max_shift_y_ratio', 'rotation', 'magnification',
        'auto_crop', 'interpolation', 'reference_frame', 'failure_policy',
    }
    assert editors['max_shift_x_ratio'].value() == .12
    assert editors['max_shift_y_ratio'].value() == .12
    assert editors['auto_crop'].isChecked() is True
    assert editors['interpolation'].currentData() == 'lanczos'
    assert editors['reference_frame'].value() == 4
    policy = editors['failure_policy']
    assert policy.currentData() == 'fail'
    policy.setCurrentIndex(policy.findData('continue'))
    editors['rotation'].setValue(8)
    dialog.reject()
    assert window.registration_parameters_for('openfocus')['rotation'] == 0
    assert window.registration_parameters_for('openfocus')['failure_policy'] == 'fail'
    assert not store.allKeys()

    dialog = AdvancedSettingsDialog(window)
    editors = dialog.openfocus_registration_panel.editors
    for key, value in {'max_shift_x_ratio': .2, 'max_shift_y_ratio': .15, 'rotation': 8,
                       'magnification': 5, 'reference_frame': 2}.items():
        editors[key].setValue(value)
    editors['auto_crop'].setChecked(False)
    editors['interpolation'].setCurrentIndex(editors['interpolation'].findData('cubic'))
    policy = editors['failure_policy']
    policy.setCurrentIndex(policy.findData('continue'))
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    store.sync()
    reloaded = QSettings(store.fileName(), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: reloaded)
    restored = SimpleNamespace()
    settings_store.load_parameter_memories(restored)
    assert restored._registration_parameters_by_method['openfocus'] == {
        'max_shift_x_ratio': .2, 'max_shift_y_ratio': .15,
        'rotation': 8., 'magnification': 5.,
        'auto_crop': False, 'interpolation': 'cubic',
        'reference_frame': 2, 'failure_policy': 'continue'}
    assert restored._registration_parameters_by_method['ecc']['failure_policy'] == 'continue'


def test_ecc_advanced_settings_persist_and_reach_opencv(settings_window, qapp, tmp_path, monkeypatch):
    import cv2
    from PyQt6.QtCore import QSettings
    from core.registration import ImageRegistration
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store

    store = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: store)
    window = settings_window
    window.persist_settings = lambda: settings_store.save_parameter_memories(window)
    dialog = AdvancedSettingsDialog(window)
    dialog.show()
    dialog.tabs.setCurrentIndex(2)
    dialog.ecc_registration_disclosure.click()
    qapp.processEvents()
    panel = dialog.ecc_registration_panel
    assert panel.isVisible()
    assert panel.values()['iterations'] == 50
    assert panel.values()['epsilon'] == 1e-4
    assert {'max_shift_x_ratio', 'auto_crop', 'interpolation', 'failure_policy'} <= set(panel.editors)
    panel.editors['iterations'].setValue(1)
    panel.editors['epsilon'].setValue(0.002)
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    store.sync()
    reloaded = QSettings(store.fileName(), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: reloaded)
    restored = SimpleNamespace()
    settings_store.load_parameter_memories(restored)
    values = restored._registration_parameters_by_method['ecc']
    assert values['iterations'] == 1
    assert values['epsilon'] == 0.002

    solver = cv2.findTransformECC
    calls = []

    def record(*args):
        result = solver(*args)
        calls.append((args[4], result[1].copy()))
        return result

    monkeypatch.setattr(cv2, 'findTransformECC', record)
    frame = np.random.default_rng(34).integers(0, 256, (128, 160), dtype=np.uint8)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 1.4], [0, 1, -0.8]]), (160, 128),
                             borderMode=cv2.BORDER_REFLECT)
    frames = [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) for image in (frame, shifted)]
    for parameters in ({}, {'iterations': 50, 'epsilon': 1e-4}, values):
        registration = ImageRegistration(method='ecc', parameters=parameters, accelerate_ecc=False)
        registration.process(frames, thread_count=1)

    flags = cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT
    assert [criteria for criteria, _ in calls] == [(flags, 50, 1e-4)] * 2 + [(flags, 1, 0.002)]
    np.testing.assert_array_equal(calls[0][1], calls[1][1])
    assert not np.array_equal(calls[0][1], calls[2][1])


def test_export_copy_path_setting_is_a_draft_and_persists(settings_window, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store

    store = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: store)
    window = settings_window
    window.persist_settings = lambda: settings_store.save_window_settings(window)
    settings_store.load_window_settings(window)
    dialog = AdvancedSettingsDialog(window)
    combo = dialog.combo_export_copy_path
    assert combo.currentData() == 'default'
    combo.setCurrentIndex(combo.findData('always'))
    dialog.reject()
    assert window.export_copy_path == 'default'

    dialog = AdvancedSettingsDialog(window)
    combo = dialog.combo_export_copy_path
    combo.setCurrentIndex(combo.findData('never'))
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    reloaded = QSettings(store.fileName(), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: reloaded)
    restored = SimpleNamespace()
    settings_store.load_window_settings(restored)
    assert restored.export_copy_path == 'never'


def test_openfocus_advanced_invalid_and_save_failure_roll_back(settings_window):
    from core.algorithms import desktop_registration_parameters
    from dialogs.advanced_settings import AdvancedSettingsDialog

    window = settings_window
    window.legacy_features = True
    original = {'openfocus': {'reference_frame': 3}, 'ecc': {'failure_policy': 'continue'}}
    window._registration_parameters_by_method = original
    window.current_alignment_method = lambda: 'ecc'
    window.registration_parameters_for = lambda method: desktop_registration_parameters(
        method, window._registration_parameters_by_method.get(method))
    dialog = AdvancedSettingsDialog(window)
    editor = dialog.openfocus_registration_panel.editors['rotation']
    editor.lineEdit().setText('')
    dialog._apply()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.tabs.currentWidget().isAncestorOf(editor)
    assert dialog.registration_options_disclosure.isChecked()
    assert window._registration_parameters_by_method == original
    assert not window.saved

    editor.setValue(4)
    def fail():
        raise OSError('disk full')
    window.persist_settings = fail
    dialog._apply()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert window._registration_parameters_by_method == original
    assert 'disk full' in dialog.status.text()


def test_dtcwt_uses_memory_instead_of_the_size_threshold(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from core.algorithms import get_fusion
    from locales import trans

    settings_window.current_fusion_method = lambda: 'dtcwt'
    dialog = AdvancedSettingsDialog(settings_window)
    assert not dialog.spin_threshold.isEnabled()
    assert dialog.spin_block.isEnabled() and dialog.spin_overlap.isEnabled()
    assert dialog.tile_status.text() == trans.t('advanced_tile_memory_status').format(
        method=get_fusion('dtcwt').display_name)
    dialog.reject()
    dialog.deleteLater()



def test_settings_invalid_text_prevents_any_commit(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.show()
    dialog.tabs.setCurrentIndex(3)
    dialog.spin_block.lineEdit().clear()
    dialog.chk_auto_update.setChecked(False)
    dialog._apply()
    assert dialog.tabs.currentWidget().isAncestorOf(dialog.spin_block)
    assert dialog.manual_tile_disclosure.isChecked() and dialog.spin_block.isVisible()
    assert dialog.focusWidget() in (dialog.spin_block, dialog.spin_block.lineEdit())
    assert dialog.status.text()
    assert settings_window.update_manager.auto_download
    assert not settings_window.saved
    dialog.deleteLater()


def test_output_prefix_preview_validation_and_cancel(settings_window):
    from dialogs.advanced_settings import AdvancedSettingsDialog
    settings_window.output_name_prefix = "old"
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.output_prefix.setText("specimen-12")
    assert dialog.output_prefix_preview.text().startswith("specimen-12_OpenFocus_")
    dialog.reject()
    assert settings_window.output_name_prefix == "old"
    assert not settings_window.saved

    dialog = AdvancedSettingsDialog(settings_window)
    dialog.output_prefix.setText("../source")
    dialog.spin_block.setValue(512)
    dialog.tabs.setCurrentIndex(1)
    dialog._apply()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.tabs.currentWidget().isAncestorOf(dialog.output_prefix)
    assert settings_window.tile_block_size == 1024
    assert settings_window.output_name_prefix == "old"
    assert not settings_window.saved

    dialog.output_prefix.setText("標本_12")
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert settings_window.output_name_prefix == "標本_12"
    assert settings_window.saved == [512]
    dialog.deleteLater()


def test_output_prefix_default_and_safe_suggested_name(settings_window):
    import re
    from controllers.export_manager import ExportManager
    from utils.export_paths import valid_output_prefix
    manager = ExportManager(settings_window)
    settings_window.current_fusion_method = lambda: 'openfocus_a'
    settings_window.current_alignment_method = lambda: 'none'
    original = manager.generate_default_filename()
    assert re.fullmatch(r"\d{8}_\d{6}_OpenFocusA(?:_R\d+_S\d+)?", original)
    settings_window.output_name_prefix = "sample"
    name = manager.generate_default_filename()
    assert re.fullmatch(r"sample_\d{8}_\d{6}_OpenFocusA(?:_R\d+_S\d+)?", name)
    assert manager.filename_from_label(name) == name
    settings_window.output_name_prefix = "../bad"
    assert re.fullmatch(r"\d{8}_\d{6}_OpenFocusA(?:_R\d+_S\d+)?", manager.generate_default_filename())
    assert not valid_output_prefix("a" * 41)
    assert not valid_output_prefix("a/b")
    assert not valid_output_prefix("a b")


def test_output_prefix_is_translated_in_every_locale():
    from locales import trans
    for table in trans.translations.values():
        for key in ("output_prefix_section", "output_prefix_label",
                    "output_prefix_preview", "output_prefix_hint"):
            assert table.get(key)


@pytest.fixture
def dust_window(qapp):
    window = QWidget()
    window.raw_images = [np.full((8, 12, 3), 100, np.uint16),
                         np.full((8, 12, 3), 200, np.uint16)]
    window.base_images = list(window.raw_images)
    window.image_filenames = ["白场.tif", "sample.tif"]
    window.commits = []
    window.apply_flat_field_to_stack = lambda *a, **k: window.commits.append((a, k)) or True
    yield window
    window.deleteLater()
    qapp.processEvents()


def _publish_preview(dialog):
    from dialogs.dustmap import _FlatFieldWorker
    raw, base = dialog._sources()
    worker = _FlatFieldWorker("preview", dialog._revision, raw, base,
                             white=dialog._current_white(), target=0)
    worker.run()
    assert worker.result is not None
    dialog._worker = worker
    dialog._worker_finished()


def test_white_source_and_sigma_changes_invalidate_gain(dust_window):
    from dialogs.dustmap import DustMapDialog
    dialog = DustMapDialog(dust_window)
    dialog.rb_stack.setChecked(True)
    _publish_preview(dialog)
    assert dialog.btn_apply.isEnabled()
    dialog.combo_stack.setCurrentIndex(1)
    assert dialog._gain is None
    assert not dialog.btn_apply.isEnabled()
    _publish_preview(dialog)
    dialog.spin_sigma.setValue(7)
    assert dialog._gain is None
    assert not dialog.btn_apply.isEnabled()
    assert not dust_window.commits
    dialog.deleteLater()


def test_white_worker_rejects_base_domain_without_mutation(dust_window):
    from dialogs.dustmap import _FlatFieldWorker
    raw = dust_window.raw_images
    base = [np.full((16, 24, 3), 100, np.uint16)]
    worker = _FlatFieldWorker("apply", 1, raw, base,
                             gain=np.ones((8, 12, 3), np.float32))
    worker.run()
    assert worker.result is None
    assert worker.error
    assert all(np.all(frame == value) for frame, value in zip(raw, (100, 200)))
    assert np.all(base[0] == 100)
    worker.deleteLater()


def test_old_white_worker_result_cannot_enable_apply(dust_window):
    from dialogs.dustmap import DustMapDialog, _FlatFieldWorker
    dialog = DustMapDialog(dust_window)
    dialog.rb_stack.setChecked(True)
    raw, base = dialog._sources()
    worker = _FlatFieldWorker("preview", dialog._revision, raw, base, white=raw[0])
    worker.run()
    dialog.combo_stack.setCurrentIndex(1)
    dialog._worker = worker
    dialog._worker_finished()
    assert dialog._gain is None
    assert not dialog.btn_apply.isEnabled()
    dialog.deleteLater()


def test_failed_flatfield_commit_keeps_dialog_and_selected_frame(dust_window):
    from dialogs.dustmap import DustMapDialog, _FlatFieldWorker
    dialog = DustMapDialog(dust_window)
    dialog.rb_stack.setChecked(True)
    dialog.combo_stack.setCurrentIndex(1)
    dialog.chk_remove.setChecked(True)
    _publish_preview(dialog)
    raw, base = dialog._sources()
    worker = _FlatFieldWorker("apply", dialog._revision, raw, base, gain=dialog._gain)
    worker.remove_index = 1
    worker.run()
    calls = []
    dust_window.apply_flat_field_to_stack = lambda *a, **kw: calls.append(kw) or False
    dialog._worker = worker
    dialog._worker_finished()
    assert calls[0]["remove_index"] == 1
    assert len(calls[0]["prepared"][0]) == 2
    assert len(dust_window.raw_images) == 2
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.deleteLater()


def test_feedback_copy_matches_visible_log_and_export_failure_is_inline(qapp, monkeypatch, tmp_path):
    from dialogs import feedback
    monkeypatch.setattr(feedback.logging_setup, "session_log_excerpt", lambda *_a: "session only")
    monkeypatch.setattr(feedback.logging_setup, "logs_dir", lambda: tmp_path)
    dialog = feedback.FeedbackDialog(None)
    dialog._copy_log()
    assert qapp.clipboard().text() == dialog.log_view.toPlainText() == "session only"
    monkeypatch.setattr(feedback.FileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "report.zip"), ""))

    def fail(_dest):
        raise OSError("disk full")

    monkeypatch.setattr(feedback.logging_setup, "export_feedback_package", fail)
    dialog._export_package()
    assert "disk full" in dialog.diagnostic_status.text()
    assert "report.zip" in dialog.diagnostic_status.text()
    assert not dialog._export_path
    from PyQt6.QtWidgets import QLabel, QPushButton
    from locales import trans
    label_texts = {lbl.text() for lbl in dialog.findChildren(QLabel)}
    assert trans.t('feedback_local_export_scope') not in label_texts
    assert any(button.toolTip() == trans.t('feedback_package_scope') for button in dialog.findChildren(QPushButton))
    assert trans.t('feedback_channels_hint') not in label_texts
    assert trans.t('feedback_error_hint') not in label_texts
    dialog.deleteLater()


def test_feedback_cancel_does_not_write(qapp, monkeypatch, tmp_path):
    from dialogs import feedback
    monkeypatch.setattr(feedback.logging_setup, "session_log_excerpt", lambda *_a: "log")
    monkeypatch.setattr(feedback.logging_setup, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(feedback.FileDialog, "getSaveFileName", lambda *a: ("", ""))
    calls = []
    monkeypatch.setattr(feedback.logging_setup, "export_feedback_package", lambda *a: calls.append(a))
    dialog = feedback.FeedbackDialog(None)
    dialog._export_package()
    assert not calls
    dialog.deleteLater()


def test_feedback_failed_replace_preserves_previous_archive(monkeypatch, tmp_path):
    from utils import logging_setup
    monkeypatch.setattr(logging_setup, "session_log_excerpt", lambda *_a: "log")
    dest = tmp_path / "report.zip"
    dest.write_bytes(b"previous report")

    def fail(*args):
        raise OSError("locked destination")

    monkeypatch.setattr(logging_setup.os, "replace", fail)
    with pytest.raises(OSError, match="locked destination"):
        logging_setup.export_feedback_package(dest, include_all_logs=False)
    assert dest.read_bytes() == b"previous report"
    assert list(tmp_path.iterdir()) == [dest]


def test_environment_reports_missing_onnx_runtime(monkeypatch):
    import sys
    from dialogs.about import EnvironmentInfoDialog
    from locales import trans

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    text = EnvironmentInfoDialog.environment_report()
    assert f"StackMFF V1/V2/V3: {trans.t('env_not_installed')}" in text
    assert trans.t('env_stackmff_unavailable') in text


@pytest.mark.parametrize("kind,device", [
    ("N/A", "CPU"), ("DIRECTML", "DirectML"), ("COREML", "CoreML"),
])
def test_environment_reports_neural_provider(monkeypatch, kind, device):
    import sys
    from dialogs.about import EnvironmentInfoDialog
    from locales import trans
    import core.multi_focus_fusion as mff

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__="1.0"))
    monkeypatch.setattr(mff, "ensure_neural_device_kind", lambda: kind)
    text = EnvironmentInfoDialog.environment_report()
    assert f"StackMFF V1/V2/V3: {device}" in text
    if kind == "N/A":
        assert trans.t('env_no_gpu') in text
        assert trans.t('env_cpu_mode') in text
    else:
        assert trans.t('env_gpu_accel') in text
        assert trans.t('env_no_gpu') not in text


@pytest.mark.parametrize('available', [False, True])
def test_environment_reports_openfocus_bc_capability(monkeypatch, available):
    from dialogs.about import EnvironmentInfoDialog
    import core.multi_focus_fusion as mff

    monkeypatch.setattr(mff, 'ensure_openfocus_gpu_available', lambda: available)
    text = EnvironmentInfoDialog.environment_report()
    expected = 'OpenCL GPU available; CPU fallback' if available else 'CPU'
    assert f'OpenFocus A/B/C / Guided Filter / GFG-FGF: {expected}' in text
    assert f'DCT: {expected}' in text
    assert f'DTCWT: {expected}' in text
    assert 'OpenFocus A/B/C / Guided Filter / GFG-FGF / DCT / DTCWT / OpenCL' in text


def test_environment_explains_an_unadmitted_provider(monkeypatch):
    """A verified provider whose memory cannot be read is reported as such,
    not as a failed verification."""
    import sys
    from dialogs.about import EnvironmentInfoDialog
    from fusion_methods import neural_runtime
    from locales import trans
    import core.multi_focus_fusion as mff

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__="1.0"))
    monkeypatch.setattr(mff, "ensure_neural_device_kind", lambda: "CUDA")
    monkeypatch.setattr(neural_runtime, "_UNADMITTED", "CUDA")
    text = EnvironmentInfoDialog.environment_report()
    assert "StackMFF V1/V2/V3: CPU" in text
    assert trans.t('env_gpu_memory_unknown').format(device="CUDA") in text
    assert trans.t('env_no_gpu') not in text
    assert trans.t('env_cpu_mode') in text


def test_environment_probe_populates_selectable_report(qapp, monkeypatch):
    from dialogs import about
    monkeypatch.setattr(about._EnvironmentProbe, "start", lambda self: None)
    dialog = about.EnvironmentInfoDialog()
    dialog._probe.text = "CPU methods available; optional AI missing"
    dialog._probe_finished()
    assert dialog.text_edit.toPlainText() == dialog._probe.text
    assert not dialog.findChildren(QPushButton)
    dialog.deleteLater()


def test_feedback_uses_environment_probe_and_offers_signed_in_account(qapp, monkeypatch):
    from dialogs import about, feedback

    monkeypatch.setattr(about._EnvironmentProbe, "start", lambda self: None)
    window = QWidget()
    window._account_client = SimpleNamespace(is_signed_in=lambda: True)
    dialog = feedback.FeedbackDialog(window)
    dialog._show_facts(True)
    dialog._facts_probe.text = "shared environment report"
    dialog._facts_probe.finished.set()
    dialog._poll_facts()
    assert dialog.facts_view.toPlainText() == dialog._facts_probe.text
    dialog.deleteLater()
    window.deleteLater()


def test_feedback_account_handoff_uses_account_client(qapp, monkeypatch):
    from dialogs import account, feedback

    calls = []
    class Job:
        def __init__(self, call, owner):
            self.call = call
            self.finished = SimpleNamespace(connect=lambda callback: None)
        def start(self):
            self.call(None)
        def _release(self, *_args):
            pass

    monkeypatch.setattr(account, '_AccountJob', Job)
    window = QWidget()
    window._account_client = SimpleNamespace(
        is_signed_in=lambda: True,
        open_web_handoff=lambda **kwargs: calls.append(kwargs))
    dialog = feedback.FeedbackDialog(window)
    dialog.account_button.click()
    assert calls == [{'timeout': 30}]
    dialog.deleteLater()
    window.deleteLater()


def test_environment_dialog_closes_while_probe_is_running(qapp, monkeypatch):
    import threading
    from dialogs import about

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_report():
        entered.set()
        release.wait(5)
        finished.set()
        return "CPU"

    monkeypatch.setattr(about.EnvironmentInfoDialog, "environment_report", staticmethod(slow_report))
    dialog = about.EnvironmentInfoDialog()
    dialog.show()
    try:
        assert entered.wait(2)
        dialog.reject()
        assert not dialog.isVisible()
        assert not dialog._probe_timer.isActive()
        from PyQt6 import sip
        from PyQt6.QtCore import QCoreApplication, QEvent
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(dialog)
    finally:
        release.set()
        assert finished.wait(5)
        from PyQt6.QtTest import QTest
        QTest.qWait(50)




@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("dismiss", ["reject", "close", "escape"])
def test_usage_settings_are_drafts_until_ok(settings_window, tmp_path, initial, dismiss):
    from PyQt6.QtCore import QSettings, Qt
    from PyQt6.QtTest import QTest
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils.usage_analytics import UsageAnalytics, ENABLED_KEY, SEED_KEY

    store = QSettings(str(tmp_path / 'usage.ini'), QSettings.Format.IniFormat)
    if not initial:
        store.setValue(ENABLED_KEY, False)
    calls = []
    reporter = UsageAnalytics(settings=store, sender=lambda payload: calls.append(payload) or True)
    settings_window.usage_analytics = reporter
    dialog = AdvancedSettingsDialog(settings_window)
    try:
        assert dialog.chk_usage.isChecked() is initial
        dialog.chk_usage.setChecked(not initial)
        if dismiss == 'escape':
            dialog.show()
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        else:
            getattr(dialog, dismiss)()
        assert reporter.enabled() is initial
        assert not store.contains(SEED_KEY)
        assert not calls
    finally:
        reporter.shutdown()
        dialog.deleteLater()


@pytest.mark.parametrize("initial", [True, False])
def test_usage_ok_persists_without_consent_popup(settings_window, tmp_path, monkeypatch, initial):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QMessageBox
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils.usage_analytics import UsageAnalytics, ENABLED_KEY, SEED_KEY

    store = QSettings(str(tmp_path / 'usage.ini'), QSettings.Format.IniFormat)
    store.setValue(ENABLED_KEY, initial)
    reporter = UsageAnalytics(settings=store, sender=lambda payload: True)
    settings_window.usage_analytics = reporter
    def unexpected_popup(*args):
        pytest.fail('Advanced Settings must not request additional usage consent')
    monkeypatch.setattr(QMessageBox, 'exec', unexpected_popup)
    dialog = AdvancedSettingsDialog(settings_window)
    try:
        dialog.chk_usage.setChecked(not initial)
        dialog._apply()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert reporter.enabled() is (not initial)
        reopened = QSettings(str(tmp_path / 'usage.ini'), QSettings.Format.IniFormat)
        assert reopened.value(ENABLED_KEY, type=bool) is (not initial)
        assert reopened.contains(SEED_KEY) is (not initial)
        next_dialog = AdvancedSettingsDialog(settings_window)
        assert next_dialog.chk_usage.isChecked() is (not initial)
        next_dialog.reject()
        next_dialog.deleteLater()
    finally:
        reporter.shutdown()
        dialog.deleteLater()


def test_failed_settings_apply_does_not_enable_reporting(settings_window, tmp_path):
    from PyQt6.QtCore import QSettings
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils.usage_analytics import UsageAnalytics, ENABLED_KEY, SEED_KEY

    store = QSettings(str(tmp_path / 'usage.ini'), QSettings.Format.IniFormat)
    store.setValue(ENABLED_KEY, False)
    calls = []
    reporter = UsageAnalytics(settings=store, sender=lambda payload: calls.append(payload) or True)
    settings_window.usage_analytics = reporter
    def fail_save():
        raise OSError('settings unavailable')
    settings_window.persist_settings = fail_save
    dialog = AdvancedSettingsDialog(settings_window)
    try:
        dialog.chk_usage.setChecked(True)
        dialog._apply()
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert not reporter.enabled()
        assert not store.contains(SEED_KEY) and not calls
    finally:
        reporter.shutdown()
        dialog.deleteLater()


def test_image_save_dialogs_start_where_the_last_image_was_saved(tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    import utils.settings_store as store
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, "get_settings", lambda: settings)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))   # Windows home is USERPROFILE
    assert store.image_save_dir() == str(home)
    saved = tmp_path / "exports"
    saved.mkdir()
    store.remember_image_save(str(saved / "stack.tif"))
    assert store.image_save_dir() == str(saved)
    assert store.image_save_default("next.png") == str(saved / "next.png")
    assert store.image_save_default("/elsewhere/next.png") == str(saved / "next.png")
    assert store.get_last_dialog_dir() == str(saved)
    saved.rmdir()                                       # a vanished folder is not offered
    assert store.image_save_dir() == str(home)


def test_image_save_dialogs_remember_the_chosen_format(tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    import utils.settings_store as store
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, "get_settings", lambda: settings)
    saved = tmp_path / "exports"
    saved.mkdir()
    output = ("PNG 8/16-bit (*.png);;TIFF 8/16-bit (*.tif *.tiff);;JPG 8-bit (*.jpg);;"
              "Linear DNG (*.dng);;Layered TIFF (*.tif *.tiff)")
    # Nothing chosen yet: callers keep their own defaults.
    assert store.image_save_filter(output) == ""
    assert Path(store.image_save_default("next.png", output)).name == "next.png"

    store.remember_image_save(str(saved / "stack.tif"), "TIFF 8/16-bit (*.tif *.tiff)")
    assert store.image_save_default("next.png", output) == str(saved / "next.tif")
    assert store.image_save_filter(output) == "TIFF 8/16-bit (*.tif *.tiff)"

    # Layered and plain TIFF share an extension; the exact choice comes back.
    store.remember_image_save(str(saved / "layers.tif"), "Layered TIFF (*.tif *.tiff)")
    assert store.image_save_filter(output) == "Layered TIFF (*.tif *.tiff)"

    # A typed name without a suffix records the chosen filter's type.
    store.remember_image_save(str(saved / "noext"), "JPG 8-bit (*.jpg)")
    assert store.image_save_default("next.png", output) == str(saved / "next.jpg")

    # Fixed-format exports (GIF, multi-page TIFF, depth maps) keep the folder
    # but never change the default format.
    store.remember_image_save(str(saved / "anim.gif"))
    store.remember_image_save(str(saved / "depth.tif"))
    assert store.image_save_type(output) == ".jpg"

    # A dialog that cannot write the remembered type is left alone.
    mosaic = "TIFF image (*.tif *.tiff);;PNG image (*.png)"
    assert store.image_save_filter(mosaic) == ""
    assert store.image_save_default("mask.png", "PNG (*.png)") == str(saved / "mask.png")
    assert store.image_save_default("animation.gif") == str(saved / "animation.gif")

    # A stale label (for example after a language change) falls back to the type.
    settings.setValue(store.LAST_IMAGE_SAVE_FILTER_KEY, "JPEG-Bild (*.jpg)")
    assert store.image_save_filter(output) == "JPG 8-bit (*.jpg)"

    # A typed suffix the selected filter does not offer is what was written,
    # so it is the format remembered, not the filter's.
    store.remember_image_save(str(saved / "typed.png"), "TIFF image (*.tif *.tiff)")
    assert store.image_save_type(output) == ".png"
    assert store.image_save_filter(output) == "PNG 8/16-bit (*.png)"
    assert store.image_save_filter(mosaic) == "PNG image (*.png)"

@pytest.mark.parametrize("suffix", [".jpeg", ".jpe", ".jfif", ".JPEG"])
@pytest.mark.parametrize("selected", ["JPG 8-bit (*.jpg)", "PNG 8/16-bit (*.png)"])
def test_image_save_remembers_jpeg_alias_as_offered_format(tmp_path, monkeypatch, suffix, selected):
    from PyQt6.QtCore import QSettings
    import utils.settings_store as store

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, "get_settings", lambda: settings)
    filters = "PNG 8/16-bit (*.png);;JPG 8-bit (*.jpg)"
    store.remember_image_save(str(tmp_path / "previous.png"), "PNG 8/16-bit (*.png)")
    store.remember_image_save(str(tmp_path / ("image" + suffix)), selected)
    assert store.image_save_type(filters) == ".jpg"
    assert store.image_save_filter(filters) == "JPG 8-bit (*.jpg)"
    assert store.image_save_default("next.png", filters) == str(tmp_path / "next.jpg")
    assert store.image_save_filter("JPEG (*.jpeg);;PNG (*.png)") == "JPEG (*.jpeg)"



def test_restore_preferences_keeps_workspace_and_user_data(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from utils import settings_store as store
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, 'get_settings', lambda: settings)
    source, output = object(), object()
    window = SimpleNamespace(
        raw_images=[source], fusion_results=[output], project_path='session.ofproj',
        recent_files=['source.tif'], recent_projects=['session.ofproj'],
        thread_count=13, tile_enabled=False, storage_directory=str(tmp_path),
        _fusion_parameters_by_method={'stackmffv3': {'mode': 'soft'}},
        _registration_parameters_by_method={}, _brightness_by_method={})
    store.save_window_settings(window)
    settings.setValue('retouch/auto_bg_mode', 'sharp')
    settings.setValue('depthmap/custom_schemes', 'my palette')
    settings.setValue('ui/source_magnifier_size', 640.0)
    settings.setValue('ui/result_magnifier_zoom', 3.25)
    settings.setValue('depthmap/surface_view', {'camera': [-25, 115, 1.2], 'detail': 80})
    settings.setValue('ui/wipe_divider_ratio', 0.63)
    settings.setValue('ui/last_image_save_dir', str(tmp_path))
    settings.setValue('usage/enabled', False)
    settings.setValue('updates/auto_download', False)
    settings.setValue('rendering/ai_cpu_warning_dismissed', True)
    previous_language = settings.value(store.LANGUAGE_KEY)
    store.restore_default_settings(window)
    assert window.thread_count == 0 and window.tile_enabled
    assert window.exposure_match and not window.base_frame_correct
    assert not window.stack_reverse_order and not window.sharpen_output
    assert window.storage_directory == ''
    assert window._fusion_parameters_by_method == {}
    assert window._registration_parameters_by_method == {}
    assert window._brightness_by_method == {}
    assert window.raw_images == [source] and window.raw_images[0] is source
    assert window.fusion_results == [output] and window.fusion_results[0] is output
    assert window.project_path == 'session.ofproj'
    assert settings.value('depthmap/custom_schemes') == 'my palette'
    assert not settings.contains('ui/source_magnifier_size')
    assert not settings.contains('ui/result_magnifier_zoom')
    assert not settings.contains('depthmap/surface_view')
    assert not settings.contains('ui/wipe_divider_ratio')
    assert settings.value('ui/last_image_save_dir') == str(tmp_path)
    assert not settings.value('usage/enabled', type=bool)
    assert not settings.value('updates/auto_download', type=bool)
    assert settings.value(store.LANGUAGE_KEY) == previous_language
    assert not settings.contains('retouch/auto_bg_mode')
    assert not settings.contains('rendering/ai_cpu_warning_dismissed')
    restored = SimpleNamespace()
    store.load_window_settings(restored)
    assert restored.thread_count == 0 and restored.tile_enabled
    assert restored.recent_files == ['source.tif']
    assert restored.recent_projects == ['session.ofproj']


def test_account_report_default_survives_incidental_saves(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from utils import settings_store as store

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, 'get_settings', lambda: settings)
    window = SimpleNamespace()
    store.load_window_settings(window)
    assert window.auto_error_reports and not store.automatic_reports_allowed(settings)
    store.save_window_settings(window)
    restored = SimpleNamespace()
    store.load_window_settings(restored)
    assert restored.auto_error_reports and not store.automatic_reports_allowed(settings)
    store.enable_account_default_reports(restored)
    assert restored.auto_error_reports
    assert settings.value(store.REPORTS_AUTO_SEND_KEY, type=bool)
    assert store.automatic_reports_allowed(settings)
    store.save_window_settings(restored)
    again = SimpleNamespace()
    store.load_window_settings(again)
    assert again.auto_error_reports


@pytest.mark.parametrize('enabled', [False, True])
def test_account_report_default_preserves_ambiguous_legacy_value(qapp, tmp_path, monkeypatch, enabled):
    from PyQt6.QtCore import QSettings
    from utils import settings_store as store

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, 'get_settings', lambda: settings)
    settings.setValue(store.REPORTS_AUTO_SEND_KEY, enabled)
    window = SimpleNamespace()
    store.load_window_settings(window)
    store.save_window_settings(window)
    store.enable_account_default_reports(window)
    assert window.auto_error_reports is enabled
    assert settings.value(store.REPORTS_AUTO_SEND_KEY, type=bool) is enabled


def test_advanced_reporting_choice_and_reset_remain_off_on_sign_in(
        settings_window, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store as store
    from ui import report_retry

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, 'get_settings', lambda: settings)
    discarded = []
    monkeypatch.setattr(report_retry, 'discard_automatic_reports', lambda: discarded.append(True))
    settings_window.persist_settings = lambda: store.save_window_settings(settings_window)
    store.enable_account_default_reports(settings_window)
    dialog = AdvancedSettingsDialog(settings_window)
    dialog.chk_auto_error_reports.click()
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert discarded == [True]
    store.enable_account_default_reports(settings_window)
    assert not settings_window.auto_error_reports
    restored = SimpleNamespace()
    store.load_window_settings(restored)
    store.enable_account_default_reports(restored)
    assert not restored.auto_error_reports

    store.restore_default_settings(settings_window)
    assert discarded == [True]
    store.enable_account_default_reports(settings_window)
    assert not settings_window.auto_error_reports
    assert not store.automatic_reports_allowed(settings)


def test_unchanged_advanced_reporting_is_not_a_choice(settings_window, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store as store

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, 'get_settings', lambda: settings)
    settings_window.persist_settings = lambda: store.save_window_settings(settings_window)
    dialog = AdvancedSettingsDialog(settings_window)
    dialog._apply()
    assert dialog.result() == QDialog.DialogCode.Accepted
    store.enable_account_default_reports(settings_window)
    assert settings_window.auto_error_reports


@pytest.mark.parametrize('decision', ['cancel', 'escape', 'busy', 'busy_after_confirmation'])
def test_restore_confirmation_rejection_never_writes(qapp, tmp_path, monkeypatch, decision):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QMainWindow, QMessageBox
    import main as main_module
    from utils import settings_store as store
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, 'get_settings', lambda: settings)
    settings.setValue('rendering/thread_count', 17)
    settings.sync()
    before = (tmp_path / 'settings.ini').read_bytes()
    window = QMainWindow()
    window.thread_count = 17
    source, output = object(), object()
    window.raw_images, window.fusion_results = [source], [output]
    checks = iter([decision == 'busy', decision == 'busy_after_confirmation'])
    window._settings_reset_busy = lambda: next(checks)
    warnings, confirmations = [], []
    monkeypatch.setattr(main_module, 'show_warning_box', lambda *args: warnings.append(args))

    def confirm(box):
        confirmations.append(box)
        assert box.buttonRole(box.defaultButton()) == QMessageBox.ButtonRole.RejectRole
        assert box.escapeButton() is box.defaultButton()
        if decision == 'busy_after_confirmation':
            next(button for button in box.buttons()
                 if box.buttonRole(button) == QMessageBox.ButtonRole.DestructiveRole).click()
        elif decision == 'cancel':
            box.defaultButton().click()
        else:
            box.reject()
        return box.result()

    monkeypatch.setattr(QMessageBox, 'exec', confirm)
    try:
        main_module.OpenFocus.restore_default_settings(window)
        settings.sync()
        assert (tmp_path / 'settings.ini').read_bytes() == before
        assert window.thread_count == 17
        assert window.raw_images[0] is source and window.fusion_results[0] is output
        assert bool(warnings) == decision.startswith('busy')
        assert len(confirmations) == (0 if decision == 'busy' else 1)
    finally:
        window.deleteLater()


@pytest.mark.parametrize('method', ['none', 'openfocus_a', 'openfocus_b', 'openfocus_c'])
def test_openfocus_desktop_tiling_status_stays_whole_frame(settings_window, method):
    from core.algorithms import get_fusion
    from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from locales import trans
    settings_window.current_fusion_method = lambda: method
    settings_window.tile_threshold = _DEFAULT_TILE_THRESHOLD
    dialog = AdvancedSettingsDialog(settings_window)
    try:
        assert dialog.chk_tile.isChecked()
        controls = (dialog.spin_threshold, dialog.spin_block, dialog.spin_overlap)
        assert all(not control.isHidden() and control.isEnabled() for control in controls)
        expected = (trans.t('advanced_tile_alignment_only') if method == 'none' else
                    trans.t('advanced_tile_full_frame_status').format(method=get_fusion(method).display_name))
        assert dialog.tile_status.text() == expected
        full_frame_status = dialog.tile_status.text()
        dialog.spin_threshold.setValue(_DEFAULT_TILE_THRESHOLD + 256)
        dialog.spin_block.setValue(768)
        dialog.spin_overlap.setValue(192)
        assert all(control.isEnabled() for control in controls)
        assert dialog.tile_status.text() == full_frame_status
        dialog.chk_tile.setChecked(False)
        assert all(not control.isEnabled() for control in controls)
        assert dialog.tile_status.text() == full_frame_status
        dialog.chk_tile.setChecked(True)
        dialog._apply()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert settings_window.tile_threshold == _DEFAULT_TILE_THRESHOLD + 256
        assert (settings_window.tile_block_size, settings_window.tile_overlap) == (768, 192)
    finally:
        dialog.deleteLater()


def test_sharpening_controls_and_risk_are_reachable_in_small_render_dialog(qapp):
    from PyQt6.QtCore import QPoint, QRect
    from dialogs.render_settings import RenderSettingsDialog
    from locales import trans
    from ui.right_panel import ElidingCheckBox

    window = QWidget()
    window.sharpen_strength = 85
    for name in ('chk_reverse_order', 'chk_exposure_match',
                 'chk_exposure_match_rgb', 'chk_auto_defect_repair',
                 'chk_base_correct', 'chk_sharpen_output'):
        setattr(window, name, ElidingCheckBox(trans.t(name), trans.t(name + '_hint'), window))
    dialog = RenderSettingsDialog(window)
    sharpen = dialog._options['sharpen_output']
    try:
        dialog.show()
        dialog.resize(360, 210)
        qapp.processEvents()
        assert not dialog._sharpen_risk.isVisible()
        sharpen.click()
        qapp.processEvents()
        qapp.processEvents()
        viewport = dialog._scroll.viewport()
        risk_rect = QRect(dialog._sharpen_risk.mapTo(viewport, QPoint()),
                          dialog._sharpen_risk.size())
        assert dialog._sharpen_risk.isVisible()
        assert viewport.rect().contains(risk_rect)
        assert viewport.rect().contains(QRect(
            dialog._strength_spin.mapTo(viewport, QPoint()), dialog._strength_spin.size()))
        assert dialog._strength_spin.value() == 85
        dialog._strength_spin.setValue(175)
        assert dialog._strength_slider.value() == 175
        sharpen.click()
        assert not dialog._sharpen_risk.isVisible()
        sharpen.click()
        assert dialog._strength_spin.value() == 175
        dialog._strength_reset.click()
        assert dialog._strength_spin.value() == 100
        assert window.sharpen_strength == 85
    finally:
        dialog.close()
        window.deleteLater()


def test_render_settings_apply_and_discard_workspace_draft(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtTest import QTest

    from tests.test_control_channel import _destroy_main_window, _new_main_window

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.set_fusion_method("openfocus_a")
        window.chk_exposure_match.setChecked(False)
        window.chk_sharpen_output.setChecked(False)
        window.set_sharpen_strength(85)

        def cancel_first_open():
            window._render_settings_dialog._cancel_button.click()

        QTimer.singleShot(0, cancel_first_open)
        window.right_panel_components.btn_render_settings.click()
        dialog = window._render_settings_dialog
        assert dialog.result() == QDialog.DialogCode.Rejected

        settings = {
            "reverse_order": "stack_reverse_order",
            "auto_defect_repair": "auto_defect_repair",
            "exposure_match": "exposure_match",
            "exposure_match_rgb": "exposure_match_rgb",
            "base_correct": "base_frame_correct",
            "sharpen_output": "sharpen_output",
        }

        def read_workspace():
            return {name: getattr(window, attr) for name, attr in settings.items()}

        initial = read_workspace()
        expected = {name: not checked for name, checked in initial.items()}
        for name in settings:
            control_id = f"chk_{name}"
            assert [widget for widget in window.findChildren(QWidget)
                    if widget.property("controlId") == control_id] == [getattr(window, control_id)]
            draft_id = f"render_settings_{name}"
            assert [widget for widget in window.findChildren(QWidget)
                    if widget.property("controlId") == draft_id] == [dialog._options[name]]

        persisted = []
        monkeypatch.setattr(window, "persist_settings", lambda: persisted.append(read_workspace()))

        def edit_draft():
            for name, checked in expected.items():
                option = dialog._options[name]
                assert option.isChecked() == initial[name]
                assert option.isEnabled()
                option.click()
                assert option.isChecked() == checked
            assert dialog._strength_spin.value() == 85
            dialog._strength_spin.setValue(175)

        for discard in (dialog._cancel_button.click,
                        lambda: QTest.keyClick(dialog, Qt.Key.Key_Escape), dialog.close):
            dialog.show()
            assert not dialog._options["exposure_match_rgb"].isEnabled()
            edit_draft()
            assert read_workspace() == initial
            assert window.sharpen_strength == 85
            discard()
            assert dialog.result() == QDialog.DialogCode.Rejected
            assert read_workspace() == initial
            assert window.sharpen_strength == 85
            assert persisted == []

        dialog.show()
        edit_draft()
        dialog._options["exposure_match"].click()
        assert not dialog._options["exposure_match_rgb"].isEnabled()
        dialog._options["exposure_match"].click()
        assert dialog._options["exposure_match_rgb"].isEnabled()
        assert read_workspace() == initial
        assert persisted == []
        assert dialog.btn_apply.isDefault()
        window.render_manager._set_render_settings_enabled(False)
        assert not dialog.btn_apply.isEnabled()
        dialog.btn_apply.click()
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        dialog.accept()
        assert dialog.isVisible() and read_workspace() == initial
        assert window.sharpen_strength == 85 and persisted == []
        window.render_manager._set_render_settings_enabled(True)
        assert dialog.btn_apply.isEnabled()
        assert dialog._strength_spin.value() == 175
        assert {name: option.isChecked() for name, option in dialog._options.items()} == expected
        dialog.close()

        def apply_from_modal():
            for name, checked in expected.items():
                dialog._options[name].setChecked(checked)
            dialog._strength_spin.setValue(175)
            dialog.btn_apply.click()

        QTimer.singleShot(0, apply_from_modal)
        window.right_panel_components.btn_render_settings.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert read_workspace() == expected
        assert window.sharpen_strength == 175
        assert len(persisted) == len(settings) + 1

        dialog.show()
        assert {name: option.isChecked() for name, option in dialog._options.items()} == expected
        assert dialog._strength_spin.value() == 175
        dialog.close()

        window.set_fusion_method("none")
        dialog.show()
        assert not dialog._options["exposure_match_rgb"].isEnabled()
        dialog.close()
    finally:
        _destroy_main_window(qapp, window)


def test_restore_default_settings_clears_overnight_keys_and_has_last_stack_validates(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from utils import settings_store as store

    settings = QSettings(str(tmp_path / "reset.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(store, "get_settings", lambda: settings)

    # Corrupt or empty LAST_STACK_KEY payloads must NOT make has_last_stack() return True.
    settings.setValue(store.LAST_STACK_KEY, {"kind": "frames", "paths": []})
    assert not store.has_last_stack()
    settings.setValue(store.LAST_STACK_KEY, "corrupt-value")
    assert not store.has_last_stack()
    settings.setValue(store.LAST_STACK_KEY, {"kind": "folder", "path": str(tmp_path)})
    assert store.has_last_stack()

    overnight_keys = {
        "html_animation/max_width": 1920,
        "html_animation/quality": 90,
        "html_animation/fps": 24,
        "depthmap/stereo/anaglyph": "{}",
        "depthmap/stereo/stereo_pair": "{}",
        "export/turntable/format": "gif",
        "export/turntable/mp4": {"fps": 30},
        "export/turntable/avi": {"fps": 24},
        "export/turntable/gif": {"fps": 12},
        "export/video_max_edge": 1080,
        "export/video_resolution": "1080p",
        "export/video_codec": "h264",
        "export/gif_duration_ms": 120,
        "export/gif_resolution": 800,
        "retouch/depth_colormap": "viridis",
        "retouch/depth_opacity_percent": 75,
        "compare/geometry": b"geom",
        "compare/splitter": b"split",
        "depthmap/mesh_export_format": "stl",
        "depthmap/calibrations": "[[\"abc\",{\"z_step\":2.0}]]",
        "depthmap/calibration/legacydeadbeef": {"z_step": 1.0},
        "watch_folder/methods_by_pair": "{}",
        "watch_folder/expected_frames": 12,
        "ui/open_video_filter": "MP4 (*.mp4)",
    }
    for k, v in overnight_keys.items():
        settings.setValue(k, v)

    window = SimpleNamespace(
        _fusion_parameters_by_method={},
        _registration_parameters_by_method={},
        _brightness_by_method={},
    )
    store.restore_default_settings(window)

    for k in (*overnight_keys, store.LAST_STACK_KEY):
        assert not settings.contains(k), f"Expected reset to clear {k}"
    assert not store.has_last_stack()
