"""Exercise the profile through the widgets, the picker, and the INI store."""
import json
from PyQt6.QtCore import QPoint, QSettings, QTimer, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialogButtonBox, QLineEdit, QMessageBox, QWidget

from dialogs.advanced_settings import AdvancedSettingsDialog
from locales import trans
from tests._support import wait_until
from utils import settings_store
from ui.file_dialogs import FileDialog, control_picker_context


import pytest

@pytest.fixture
def settings_host(qapp, tmp_path, monkeypatch):
    store = QSettings(str(tmp_path / 'preferences.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, '_settings_singleton', store)
    monkeypatch.setattr(trans, 'current_lang', 'en')

    class Host(QWidget):
        def persist_settings(self):
            settings_store.save_window_settings(self)

    host = Host()
    host.output_name_prefix = 'Baseline'
    host.recent_files = ['workspace-private.tif']
    host.recent_projects = ['workspace-private.ofproj']
    host.persist_settings()
    yield host, store
    host.close()


def _show(host, qapp):
    dialog = AdvancedSettingsDialog(host)
    dialog.show()
    qapp.processEvents()
    return dialog


def _click(button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def _profile_action(dialog, qapp, path, *, import_choice=None, export=False):
    confirmations = []
    errors = []

    def choose_file():
        picker = qapp.activeModalWidget()
        try:
            assert isinstance(picker, FileDialog)
            picker.findChild(QLineEdit, 'fileNameEdit').setText(str(path))
            buttons = picker.findChild(QDialogButtonBox)
            button = QDialogButtonBox.StandardButton.Save if export else QDialogButtonBox.StandardButton.Open
            _click(buttons.button(button))
        except Exception as exc:
            errors.append(exc)
            if picker is not None:
                picker.reject()

    def confirm():
        box = qapp.activeModalWidget()
        if isinstance(box, QMessageBox):
            confirmations.append(box.text())
            _click(box.button(import_choice or QMessageBox.StandardButton.No))

    watcher = QTimer()
    watcher.timeout.connect(confirm)
    watcher.start(5)
    # Also retire a picker if opening/clicking it regresses, so failures stay bounded.
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(lambda: qapp.activeModalWidget() and qapp.activeModalWidget().reject())
    watchdog.start(10_000)
    try:
        QTimer.singleShot(0, choose_file)
        with control_picker_context():
            _click(dialog._profile_export if export else dialog._profile_import)
        wait_until(lambda: dialog._profile_import.isEnabled() and dialog._profile_request is None,
                   timeout=10.0, interval=0.005, qapp=qapp)
    finally:
        watchdog.stop()
        watcher.stop()
    if errors:
        raise errors[0]
    assert len(confirmations) == (import_choice is not None)


def test_search_finds_options_across_pages_and_escape_keeps_draft(settings_host, qapp):
    dialog = _show(settings_host[0], qapp)
    try:
        dialog.output_prefix.setText('Edited_')
        search = dialog.settings_search
        search.setFocus()
        search.setText(trans.t('advanced_resource_maximum'))
        assert dialog.combo_resources.isVisible()
        assert not dialog.tabs.isTabVisible(0)
        search.setText(trans.t('advanced_reg_width'))
        assert dialog.spin_reg_width.isVisible()
        QTest.keyClick(search, Qt.Key.Key_Escape)
        assert dialog.isVisible() and not search.text()
        assert all(dialog.tabs.isTabVisible(i) for i in range(dialog.tabs.count()))
        assert dialog.output_prefix.text() == 'Edited_'
    finally:
        dialog.close()


def test_filter_uses_translated_rows_and_restores_disclosures(settings_host, qapp):
    host, _ = settings_host
    trans.current_lang = 'de'
    dialog = _show(host, qapp)
    search = dialog.settings_search
    search.setText(trans.t('output_prefix_section').upper())
    assert dialog.output_prefix.isVisible()
    assert dialog.output_template.isVisible()
    assert not dialog.chk_auto_error_reports.isVisible()
    search.setFocus()
    QTest.keyClick(search, Qt.Key.Key_Return)
    assert dialog.isVisible()
    search.setText('!!!!!!!!')
    assert dialog._no_search_results.isVisible()
    assert dialog.height() < 360
    xs = [btn.mapTo(dialog, QPoint(0, 0)).x()
          for btn in (dialog._profile_import, dialog._profile_export,
                      dialog._settings_cancel, dialog._settings_ok)]
    assert xs == sorted(xs) and len(set(xs)) == 4
    search.clear()
    assert dialog.chk_auto_error_reports.isVisible()
    assert not dialog._no_search_results.isVisible()

    dialog.tabs.setCurrentIndex(2)
    disclosure = dialog.ecc_registration_disclosure
    assert not disclosure.isChecked()
    editor = dialog.ecc_registration_panel.editors['iterations']
    search.setText(editor.accessibleName())
    assert editor.isVisible() and disclosure.isChecked()
    assert not dialog.spin_reg_width.isVisible()
    search.clear()
    assert not editor.isVisible() and not disclosure.isChecked()
    assert dialog.spin_reg_width.isVisible()
    disclosure.setChecked(True)
    search.setText('!!!!!!!!')
    search.clear()
    assert disclosure.isChecked() and editor.isVisible()

    dialog.tabs.setCurrentIndex(3)
    search.setText(trans.t('ds_title'))
    assert not dialog.lbl_load_scale.isVisible()
    dialog.chk_ask_scale.setChecked(False)
    assert dialog.lbl_load_scale.isVisible()
    search.clear()
    assert dialog.lbl_load_scale.isVisible()
    dialog.close()


def test_profile_round_trip_preserves_privacy_and_cancel(settings_host, qapp, tmp_path):
    host, store = settings_host
    host.auto_error_reports = False
    host.storage_directory = str(tmp_path / 'storage-private')
    private = {
        'account/email': 'private@example.invalid', 'auth/token': 'token-private',
        'device/id': 'device-private', 'reports/auto_send_choice': 'chosen',
        'reports/auto_send': False, 'analytics/share_usage': False,
        'rendering/storage_directory': str(tmp_path / 'storage-private'),
        'workspace/path': str(tmp_path / 'workspace-private'), 'render_queue/active_jobs': 'jobs-private',
        settings_store.RECENT_FILES_KEY: ['workspace-private.tif'],
        settings_store.RECENT_PROJECTS_KEY: ['workspace-private.ofproj'],
    }
    for key, value in private.items():
        store.setValue(key, value)
    store.sync()
    dialog = _show(host, qapp)
    dialog.output_prefix.setText('QA_61')
    dialog.output_template.setText('[DATE]_[METHOD]_édition')
    dialog.chk_render_complete_sound.setChecked(False)
    dialog.chk_strip_exif_on_export.setChecked(True)
    dialog.chk_tile.setChecked(False)
    dialog.spin_block.setValue(2048)
    dialog.spin_overlap.setValue(320)
    dialog.spin_threshold.setValue(4096)
    dialog.spin_reg_width.setValue(1536)
    dialog.combo_resources.setCurrentIndex(dialog.combo_resources.findData('responsive'))
    profile = tmp_path / 'export.json'
    _profile_action(dialog, qapp, profile, export=True)
    assert json.loads(profile.read_text(encoding='utf-8')) == {
        'version': 1,
        'settings': {
            'experimental_features': False, 'legacy_features': False,
            'resource_preference': 'responsive', 'tile_enabled': False,
            'tile_block_size': 2048, 'tile_overlap': 320, 'tile_threshold': 4096,
            'reg_downscale_width': 1536, 'output_name_prefix': 'QA_61',
            'output_filename_template': '[DATE]_[METHOD]_édition', 'render_complete_sound': False,
            'strip_exif_on_export': True, 'export_copy_path': 'default',
            'enable_ui_icc_preview': True, 'restore_last_stack': False,
            'ask_load_scale': True, 'retouch_undo_strokes': 100,
            'retouch_undo_mib': 512, 'ecc_iterations': 50, 'ecc_epsilon': 1e-4,
        },
    }
    assert store.value('export/name_prefix') == 'Baseline'
    dialog.close()

    extended = json.loads(profile.read_bytes())
    extended['future_metadata'] = {'name': 'Portable'}
    extended['settings'].update({
        'auto_error_reports': True, 'share_usage': True, 'device_identity': 'replacement',
        'dev_key': 'replacement', 'account': {'token': 'replacement'},
        'recent_files': ['replacement'], 'recent_projects': ['replacement'],
        'storage_directory': str(tmp_path / 'replacement'), 'raw_dng_converter_path': 'replacement',
        'defect_mask_path': 'replacement', 'gallery_cache_dir': 'replacement',
        'gallery_download_dir': 'replacement', 'render_queue': {'jobs': ['replacement']},
    })
    profile.write_text(json.dumps(extended), encoding='utf-8')

    dialog = _show(host, qapp)
    _profile_action(dialog, qapp, profile, import_choice=QMessageBox.StandardButton.No)
    assert dialog.output_prefix.text() == 'Baseline'
    _profile_action(dialog, qapp, profile, import_choice=QMessageBox.StandardButton.Yes)
    assert dialog.output_prefix.text() == 'QA_61'
    assert dialog.spin_reg_width.value() == 1536
    assert store.value('export/name_prefix') == 'Baseline'
    _click(dialog._settings_cancel)
    assert host.output_name_prefix == 'Baseline'
    assert store.value('export/name_prefix') == 'Baseline'

    dialog = _show(host, qapp)
    _profile_action(dialog, qapp, profile, import_choice=QMessageBox.StandardButton.Yes)
    _click(dialog._settings_ok)
    persisted = QSettings(store.fileName(), QSettings.Format.IniFormat)
    assert persisted.value('export/name_prefix') == 'QA_61'
    assert persisted.value('export/filename_template') == '[DATE]_[METHOD]_édition'
    assert persisted.value('rendering/resource_preference') == 'responsive'
    assert persisted.value('rendering/tile_enabled', type=bool) is False
    assert persisted.value('rendering/tile_block_size', type=int) == 2048
    assert persisted.value('rendering/tile_overlap', type=int) == 320
    assert persisted.value('rendering/tile_threshold', type=int) == 4096
    assert persisted.value('registration/downscale_width', type=int) == 1536
    assert persisted.value('ui/render_complete_sound', type=bool) is False
    assert persisted.value('export/strip_exif_on_export', type=bool) is True
    for key, value in private.items():
        assert persisted.value(key, type=type(value)) == value


@pytest.mark.parametrize(('contents', 'error', 'field'), [
    (b'{"version":1,"settings":{"output_name_prefix":"First","tile_enabled":1}}',
     'settings_profile_invalid_field', 'tile_enabled'),
    (b'{"version":1,"settings":{"output_name_prefix":"First","reg_downscale_width":8193}}',
     'settings_profile_invalid_field', 'reg_downscale_width'),
    (b'{"version":1,"settings":{"tile_block_size":64,"tile_overlap":33}}',
     'settings_profile_invalid_field', 'tile_overlap'),
    (b'{"version":1,"settings":{"ecc_epsilon":1' + b'0' * 400 + b'}}',
     'settings_profile_invalid_field', 'ecc_epsilon'),
    (b'{"version":1,"settings":{"output_filename_template":"D:/work/[DATE]"}}',
     'settings_profile_invalid_field', 'output_filename_template'),
    (b'{"version":1,"settings":{"device_identity":"ignored"}}', 'settings_profile_empty', ''),
    (b'{"version":2,"settings":{"output_name_prefix":"First"}}', 'settings_profile_version', ''),
    (b'{' + b' ' * 200_000, 'settings_profile_invalid', ''),
    (b'{' + b' ' * 1_048_576, 'settings_profile_too_large', ''),
])
def test_invalid_profile_leaves_existing_draft_intact(settings_host, qapp, tmp_path, contents, error, field):
    host, store = settings_host
    dialog = _show(host, qapp)
    try:
        dialog.output_prefix.setText('Existing_draft')
        path = tmp_path / 'invalid.json'
        path.write_bytes(contents)
        _profile_action(dialog, qapp, path)
        assert dialog.status.text() == trans.t(error).format(field=field, kib=256)
        assert dialog.output_prefix.text() == 'Existing_draft'
        assert store.value('export/name_prefix') == 'Baseline'
    finally:
        dialog.close()
