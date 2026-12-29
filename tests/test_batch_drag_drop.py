"""Dragging folders onto the batch dialog queues them as stacks.

The dialog's folder list is the batch queue. Dragging a folder used to do
nothing there (only the main window handled drops), so the documented
"drag several stack folders" workflow silently required the picker instead.
"""
from contextlib import contextmanager
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEventLoop, QMimeData, QPointF, Qt, QTimer, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent


def _make_stacks(root, count=3, frames=3):
    folders = []
    for s in range(count):
        folder = os.path.join(str(root), f"stack{s}")
        os.makedirs(folder)
        folders.append(folder)
        for i in range(frames):
            assert cv2.imwrite(
                os.path.join(folder, f"img{i}.png"),
                np.full((48, 64, 3), (s * 40 + i * 10) % 255, np.uint8))
    return folders


def _wait_import(dialog, qapp, timeout_ms=20000):
    loop = QEventLoop()

    def poll():
        if dialog._import_busy:
            QTimer.singleShot(20, poll)
        else:
            loop.quit()

    QTimer.singleShot(20, poll)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    qapp.processEvents()


def _drag(folders):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(path) for path in folders])
    return mime


def _drop_on(target, folders, app):
    """Deliver the real drag sequence: enter first, then drop.

    Qt drops a Drop event that was not preceded by an accepted DragEnter, so a
    bare dropEvent() call does not reproduce what a user does.
    """
    mime = _drag(folders)
    enter = QDragEnterEvent(
        QPointF(5, 5).toPoint(), Qt.DropAction.CopyAction, mime,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(target, enter)
    drop = QDropEvent(
        QPointF(5, 5), Qt.DropAction.CopyAction, mime,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(target, drop)
    return enter, drop


def _select_fusion(dialog, method='openfocus_b'):
    """Pick a real fusion method; grouping is unavailable without one."""
    index = dialog.fusion_combo.findData(method)
    assert index >= 0, method
    dialog.fusion_combo.setCurrentIndex(index)
    assert dialog.fusion_combo.currentData() == method


@pytest.fixture
def batch_dialog(qapp):
    from dialogs.batch import BatchProcessingDialog

    dialog = BatchProcessingDialog(None)
    try:
        yield dialog
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


@pytest.fixture
def host_window(qapp):
    from PyQt6.QtWidgets import QWidget

    window = QWidget()
    try:
        yield window
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


@contextmanager
def _folder_import_dialog(path):
    from dialogs.batch import FolderImportDialog

    dlg = FolderImportDialog(str(path))
    try:
        yield dlg
    finally:
        dlg.close()
        dlg.deleteLater()


def _drive_typed_path_navigation(qapp, target, trigger, *, dialog_type=None):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLineEdit

    seen, errors = [], []

    def navigate():
        dialog = qapp.activeModalWidget()
        try:
            line = dialog.findChild(QLineEdit, "folderPathEdit")
            line.setText(str(target))
            QTest.keyClick(line, Qt.Key.Key_Return)
            seen.append((dialog.isVisible(), dialog.directory().absolutePath()))
        except Exception as exc:
            errors.append(exc)
        finally:
            if dialog_type is None or isinstance(dialog, dialog_type):
                dialog.reject()

    QTimer.singleShot(0, navigate)
    trigger()
    assert not errors
    assert seen[0][0], "Enter should navigate without closing the picker"
    assert os.path.normcase(os.path.normpath(seen[0][1])) == os.path.normcase(str(target))


def test_dropped_folder_choice_fits_screen_and_keeps_full_path(qapp):
    from PyQt6.QtWidgets import QLineEdit

    folder = os.path.join('photos', *(['focus-session-with-a-long-name'] * 60), 'frame-set')
    with _folder_import_dialog(folder) as dialog:
        dialog.show()
        qapp.processEvents()
        assert dialog.frameGeometry().width() <= dialog.screen().availableGeometry().width()
        path_field = dialog.findChild(QLineEdit)
        path_field.selectAll()
        assert path_field.selectedText() == folder
        assert dialog.summary_label.isHidden()
        dialog.rb_batch.click()
        dialog.ok_button.click()
        assert dialog.result() == dialog.DialogCode.Accepted and not dialog.is_single_stack()


def test_drop_queues_every_folder_in_order(qapp, tmp_path, batch_dialog):
    folders = _make_stacks(tmp_path)
    enter, _drop = _drop_on(batch_dialog, folders, qapp)
    assert enter.isAccepted(), "a folder drag must be accepted"

    assert [os.path.basename(p) for p in batch_dialog.folder_paths] == [
        "stack0", "stack1", "stack2"]
    assert batch_dialog.folder_list.count() == 3
    _wait_import(batch_dialog, qapp)
    assert all(not batch_dialog.folder_list.item(i).icon().isNull()
               for i in range(batch_dialog.folder_list.count()))


def test_drop_on_the_list_uses_the_same_queue(qapp, tmp_path, batch_dialog):
    """The list does not consume drops; the dialog queues them instead."""
    folders = _make_stacks(tmp_path, count=2)
    _enter, drop = _drop_on(batch_dialog.folder_list, folders, qapp)
    assert batch_dialog.folder_paths == [os.path.normpath(p) for p in folders]
    assert drop.isAccepted()


def test_drop_switches_single_folder_mode_to_multiple(qapp, tmp_path, batch_dialog):
    folders = _make_stacks(tmp_path, count=2)
    batch_dialog.rb_single_folder.setChecked(True)
    _drop_on(batch_dialog, folders, qapp)
    assert batch_dialog.rb_multiple_folders.isChecked(), (
        "dropped stack folders must be processed in multi-folder mode")


def test_dropped_files_are_not_treated_as_folders(qapp, tmp_path, batch_dialog):
    _make_stacks(tmp_path, count=1)
    loose = os.path.join(str(tmp_path), "loose.png")
    assert cv2.imwrite(loose, np.zeros((16, 16, 3), np.uint8))
    mime = _drag([loose])
    enter = QDragEnterEvent(
        QPointF(5, 5).toPoint(), Qt.DropAction.CopyAction, mime,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    qapp.sendEvent(batch_dialog, enter)
    assert not enter.isAccepted(), (
        "a loose image is not a stack folder; the queue must not gain it")
    assert batch_dialog.folder_paths == []


def test_dropping_the_same_folder_twice_keeps_one_row(qapp, tmp_path, batch_dialog):
    folders = _make_stacks(tmp_path, count=1)
    for _ in range(2):
        _drop_on(batch_dialog, folders, qapp)
    assert batch_dialog.folder_paths == [os.path.normpath(folders[0])]
    assert batch_dialog.folder_list.count() == 1


@pytest.mark.parametrize('enable_first', [False, True])
def test_grouped_folder_selection_keeps_bounded_previews(
        qapp, tmp_path, monkeypatch, batch_dialog, enable_first):
    import core.image_loader as loader
    import core.source_frames as source_frames

    folders = _make_stacks(tmp_path, count=1, frames=4)
    decoded = []
    original_scan = source_frames.scan_source
    original_decode = loader.decode_image
    monkeypatch.setattr(source_frames, 'scan_source',
                        lambda path, *a, **kw: decoded.append(path) or original_scan(path, *a, **kw))
    monkeypatch.setattr(loader, 'decode_image',
                        lambda path: decoded.append(path) or original_decode(path))
    _select_fusion(batch_dialog)
    if enable_first:
        batch_dialog.chk_grouping.setChecked(True)
        batch_dialog.group_size_spin.setValue(4)
    batch_dialog.add_folders_to_list(folders)
    _wait_import(batch_dialog, qapp)
    if not enable_first:
        batch_dialog.chk_grouping.setChecked(True)
        batch_dialog.group_size_spin.setValue(4)
    assert len(decoded) == 1
    assert not batch_dialog.folder_list.item(0).icon().isNull()
    assert batch_dialog.get_processing_settings()['group_size'] == 4
    assert batch_dialog.group_overlap_spin.value() == 1
    batch_dialog.group_size_spin.setValue(2)
    assert batch_dialog.group_overlap_spin.value() == 0
    batch_dialog.group_size_spin.setValue(4)
    assert batch_dialog.group_overlap_spin.value() == 1


def test_grouped_split_import_is_rejected_before_decoding(monkeypatch, batch_dialog):
    from PyQt6.QtWidgets import QMessageBox

    messages = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: messages.append(args))
    _select_fusion(batch_dialog)
    batch_dialog.chk_grouping.setChecked(True)
    batch_dialog.group_size_spin.setValue(4)
    assert not batch_dialog._start_import('stack', folder_path='unused')
    assert messages and not batch_dialog._import_busy


def test_grouping_toggle_preserves_values_and_output_modes(batch_dialog):
    _select_fusion(batch_dialog)
    assert batch_dialog.group_controls.isHidden()
    assert batch_dialog.get_processing_settings()['group_size'] == 0
    batch_dialog.chk_grouping.setChecked(True)
    assert not batch_dialog.group_controls.isHidden()
    batch_dialog.group_size_spin.setValue(7)
    batch_dialog.group_overlap_spin.setValue(3)
    batch_dialog.chk_grouping.setChecked(False)
    assert batch_dialog.group_controls.isHidden()
    assert batch_dialog.get_processing_settings()['group_size'] == 0
    batch_dialog.chk_grouping.setChecked(True)
    assert batch_dialog.get_processing_settings()['group_size'] == 7
    assert batch_dialog.group_overlap_spin.value() == 3
    batch_dialog.rb_custom_folder.setChecked(True)
    assert batch_dialog.subfolder_controls.isHidden()
    assert not batch_dialog.custom_folder_controls.isHidden()
    batch_dialog.rb_same_folder.setChecked(True)
    assert batch_dialog.custom_folder_controls.isHidden()


def test_single_folder_switch_preserves_imported_split_stack(batch_dialog):
    from locales import trans

    _select_fusion(batch_dialog)
    images = [('frame.tif', 123)]
    stacks = [images]
    batch_dialog.single_folder_images_with_times = images
    batch_dialog.single_folder_stacks = stacks
    batch_dialog.single_folder_path_label.setText('selected stack')
    batch_dialog.preview_label.setText('split preview')
    batch_dialog.rb_single_folder.setChecked(True)
    assert not batch_dialog.chk_grouping.isEnabled()
    assert not batch_dialog.chk_grouping.isChecked()
    assert batch_dialog.group_note.text() == trans.t('batch_group_split_error')
    assert batch_dialog.single_folder_images_with_times is images
    assert batch_dialog.single_folder_stacks is stacks
    assert batch_dialog.single_folder_path_label.text() == 'selected stack'
    assert batch_dialog.preview_label.text() == 'split preview'


def test_batch_picker_text_uses_current_language(qapp, monkeypatch):
    from ui.file_dialogs import FileDialog
    from dialogs.batch import BatchProcessingDialog
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'zh')
    dialog = BatchProcessingDialog(None)
    titles = []
    try:
        monkeypatch.setattr(FileDialog, 'getExistingDirectory',
                            lambda parent, title, path: titles.append(title) or '')
        dialog.add_single_folder()
        dialog.browse_output_folder()
        assert titles == [trans.t('batch_btn_select_split'), trans.t('batch_out_custom')]
        monkeypatch.setattr(dialog, 'update_single_folder_preview', lambda: None)
        folder = os.path.join('root', 'stack')
        dialog._apply_single_folder_import(folder, [('frame.tif', 123)], '')
        assert dialog.single_folder_path_label.text() == trans.t('import_folder_display').format('stack')
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("cancel_at", [None, "picker", "raw", "scale"])
def test_open_frames_uses_stack_import_and_honors_cancel(tmp_path, monkeypatch, host_window, cancel_at):
    from PyQt6.QtCore import QSettings
    from controllers.source_manager import SourceManager
    from utils import settings_store
    from ui.file_dialogs import FileDialog

    manager = SourceManager(host_window)
    paths = [str(tmp_path / "frame10.dng"), str(tmp_path / "frame2.dng")]
    saved, modes, scales, loads, picker = [], [], [], [], []
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: settings)
    monkeypatch.setattr(settings_store, "get_last_dialog_dir", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "set_last_dialog_dir", saved.append)

    def choose(*args):
        picker.append(args)
        return ([] if cancel_at == "picker" else paths, "")

    monkeypatch.setattr(FileDialog, "getOpenFileNames", choose)
    monkeypatch.setattr(manager, "_choose_raw_import_mode",
                        lambda selected, append: modes.append((selected, append)) or
                        (None if cancel_at == "raw" else True))
    monkeypatch.setattr(manager, "_ask_load_scale",
                        lambda **kwargs: scales.append(True) or (None if cancel_at == "scale" else 0.5))
    monkeypatch.setattr(manager, "_start_load_worker", lambda **kwargs: loads.append(kwargs))
    manager.prompt_and_load_frames()
    assert picker[0][2] == str(tmp_path)
    assert "*.png" in picker[0][3]
    assert saved == ([] if cancel_at == "picker" else [paths[0]])
    if cancel_at != "picker":
        assert modes == [(paths[::-1], False)]
    assert bool(scales) == (cancel_at in (None, "scale"))
    if cancel_at is None:
        assert len(loads) == 1
        on_success = loads[0].pop("on_success")
        assert loads == [dict(filepaths=paths[::-1], scale=0.5, append=False,
                              linear_raw=True, required_frame_paths=(), focus_order=True)]
        assert not getattr(host_window, "recent_files", [])
        host_window.image_source_paths = paths[::-1]
        on_success()
        assert host_window.recent_files == [{"paths": paths[::-1], "linear_raw": True}]
    else:
        assert not loads


def test_open_frames_picker_navigates_typed_directory(qapp, tmp_path, monkeypatch, host_window):
    from controllers.source_manager import SourceManager
    from ui import file_dialogs
    from utils import settings_store

    monkeypatch.setattr(file_dialogs, "_use_native_file_dialog", lambda: False)
    target = tmp_path / "image frames"
    target.mkdir()
    monkeypatch.setattr(settings_store, "get_last_dialog_dir", lambda: str(tmp_path))
    manager = SourceManager(host_window)
    _drive_typed_path_navigation(qapp, target, manager.prompt_and_load_frames)


@pytest.mark.parametrize("has_frame", [True, False])
def test_open_stack_folder_accepts_a_typed_directory(
        qapp, tmp_path, monkeypatch, host_window, has_frame):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLabel, QLineEdit
    from PIL import Image
    from controllers.source_manager import SourceManager
    from core.image_loader import ImageStackLoader
    from ui.workers import StackLoadWorker
    from locales import trans
    from ui import file_dialogs
    from utils import settings_store

    monkeypatch.setattr(file_dialogs, "_use_native_folder_dialog", lambda: False)

    target = tmp_path / "stack 文件夹"
    target.mkdir()
    (target / "child").mkdir()
    if has_frame:
        Image.new("RGB", (8, 8)).save(target / "child" / "frame.png")
    (target / "ignored.txt").touch()
    saved, loaded, seen, invalid, errors = [], [], [], [], []
    monkeypatch.setattr(settings_store, "get_last_dialog_dir", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "set_last_dialog_dir", saved.append)
    manager = SourceManager(host_window)
    host_window.ask_load_scale = False
    host_window.load_scale_default = 1.0

    def load(**kwargs):
        worker = StackLoadWorker(ImageStackLoader(), folder=kwargs["folder"], scale=kwargs["scale"])
        worker.finished_load.connect(lambda *result: loaded.append(result))
        worker.run()

    monkeypatch.setattr(manager, "_start_load_worker", load)

    def choose():
        dialog = qapp.activeModalWidget()
        try:
            line = dialog.findChild(QLineEdit, "folderPathEdit")
            line.setText(str(tmp_path / "missing"))
            QTest.keyClick(line, Qt.Key.Key_Return)
            invalid.append((dialog.isVisible(), line.text()))
            line.setText(f'"{target}"')
            QTest.keyClick(line, Qt.Key.Key_Return)
            seen.append((dialog.isVisible(), dialog.directory().absolutePath()))
            dialog.accept()
            assert dialog.isVisible()
            summary = dialog.findChild(QLabel, "mutedLabel").text()
            assert trans.t("single_stack_folder_count").format(count=0) in summary
            assert trans.t("single_stack_folder_nested") in summary
            line.setText(str(target / "child"))
            QTest.keyClick(line, Qt.Key.Key_Return)
            dialog.accept()
        except Exception as exc:
            errors.append(exc)
            if dialog is not None:
                dialog.reject()

    QTimer.singleShot(0, choose)
    manager.prompt_and_load_stack()
    assert not errors
    assert invalid[0][0]
    assert invalid[0][1] == str(tmp_path / "missing")
    assert seen[0][0], "Enter should navigate without closing the picker"
    assert os.path.normcase(os.path.normpath(seen[0][1])) == os.path.normcase(str(target))
    assert [os.path.normcase(os.path.normpath(path)) for path in saved] == [
        os.path.normcase(str(target / "child"))
    ]
    (ok, message, frames, names), = loaded
    if has_frame:
        assert ok and names == ["frame.png"]
        assert frames[0].shape == (8, 8, 3)
    else:
        assert not ok and not names
        assert message == "No supported image files found in the folder"


def test_batch_folder_picker_navigates_typed_path_on_enter(qapp, tmp_path, monkeypatch, batch_dialog):
    from ui import file_dialogs
    from ui.file_dialogs import FileDialog

    monkeypatch.setattr(file_dialogs, "_use_native_folder_dialog", lambda: False)
    target = tmp_path / "stack 文件夹"
    target.mkdir()
    _drive_typed_path_navigation(qapp, target, batch_dialog.add_folders, dialog_type=FileDialog)


def test_batch_fusion_noop_entry_is_no_fusion_not_no_alignment(batch_dialog):
    """The fusion dropdown's no-op entry must not read like registration's."""
    from locales import trans

    fusion_none = batch_dialog.fusion_combo.findData('none')
    assert fusion_none >= 0
    assert batch_dialog.fusion_combo.itemText(fusion_none) == trans.t('radio_no_fusion')
    assert batch_dialog.fusion_combo.itemData(
        fusion_none, Qt.ItemDataRole.ToolTipRole) == trans.t('radio_no_fusion_hint')
    align_none = batch_dialog.align_combo.findData('none')
    assert align_none >= 0
    assert batch_dialog.align_combo.itemText(align_none) == trans.t('check_align_none')


def test_batch_sharpen_strength_is_seeded_and_retained(qapp, host_window):
    from dialogs.batch import BatchProcessingDialog

    host_window.current_fusion_method = lambda: 'openfocus_a'
    host_window.current_alignment_method = lambda: 'none'
    host_window.sharpen_output = False
    host_window.sharpen_strength = 155
    dialog = BatchProcessingDialog(host_window)
    try:
        spin = dialog.sharpen_strength_spin
        assert not spin.isEnabled() and spin.value() == 155
        dialog.chk_sharpen_output.setChecked(True)
        assert spin.isEnabled()
        spin.setValue(125)
        _select_fusion(dialog, 'none')
        assert not spin.isEnabled()
        _select_fusion(dialog, 'openfocus_a')
        assert spin.isEnabled() and spin.value() == 125
        dialog.chk_sharpen_output.setChecked(False)
        runtime = dialog.get_processing_settings()['runtime_settings']
        assert runtime['sharpen_output'] is False
        assert runtime['sharpen_strength'] == 125
        dialog.chk_sharpen_output.setChecked(True)
        assert spin.isEnabled() and spin.value() == 125
        assert host_window.sharpen_strength == 155
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_batch_fusion_only_options_follow_the_selected_method(qapp, monkeypatch):
    """Alignment-only disables fusion-only inputs but keeps exposure matching."""
    import ui.algorithm_combo as algorithm_combo
    from dialogs.batch import BatchProcessingDialog
    from locales import trans

    monkeypatch.setattr(algorithm_combo, 'legacy_enabled', lambda _w: True)
    dialog = BatchProcessingDialog(None)
    try:
        assert dialog.fusion_combo.currentData() == 'none'
        assert dialog.chk_exposure_match.isEnabled()
        assert dialog.chk_exposure_match.toolTip() == trans.t('chk_exposure_match_hint')
        for box in (dialog.chk_base_correct, dialog.chk_sharpen_output, dialog.chk_reverse_order):
            assert not box.isEnabled()
            assert box.toolTip() == trans.t('radio_no_fusion_hint')
        dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('ecc'))
        assert dialog.chk_exposure_match.isEnabled()

        _select_fusion(dialog)
        for box in (dialog.chk_exposure_match, dialog.chk_base_correct,
                    dialog.chk_sharpen_output, dialog.chk_reverse_order):
            assert box.isEnabled()
        assert dialog.chk_exposure_match.isChecked()

        dialog.chk_exposure_match.setChecked(True)
        _select_fusion(dialog, 'none')
        assert dialog.chk_exposure_match.isEnabled()
        assert dialog.chk_exposure_match.isChecked()
        _select_fusion(dialog)
        assert dialog.chk_exposure_match.isEnabled()
        assert dialog.chk_exposure_match.isChecked()

        dialog.chk_reverse_order.setChecked(True)
        index = dialog.fusion_combo.findData('stackmffv2')
        assert index >= 0
        dialog.fusion_combo.setCurrentIndex(index)
        assert not dialog.chk_reverse_order.isEnabled()
        assert dialog.chk_reverse_order.toolTip() == trans.t('chk_reverse_order_locked_hint')
        assert dialog.chk_reverse_order.isChecked(), (
            "locking must not overwrite the stored preference")

        _select_fusion(dialog)
        assert dialog.chk_reverse_order.isEnabled()
        assert dialog.chk_reverse_order.isChecked()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_batch_exposure_uses_method_choices_and_keeps_drafts(batch_dialog):
    batch_dialog.parent_window = SimpleNamespace(
        brightness_option_for=lambda option, method: method != 'openfocus_a')
    _select_fusion(batch_dialog, 'openfocus_a')
    assert not batch_dialog.chk_exposure_match.isChecked()
    assert not batch_dialog.get_processing_settings()['runtime_settings']['exposure_match']
    _select_fusion(batch_dialog, 'openfocus_b')
    assert batch_dialog.chk_exposure_match.isChecked()
    batch_dialog.chk_exposure_match.setChecked(False)
    _select_fusion(batch_dialog, 'none')
    _select_fusion(batch_dialog, 'openfocus_a')
    assert not batch_dialog.chk_exposure_match.isChecked()
    batch_dialog.chk_exposure_match.setChecked(True)
    _select_fusion(batch_dialog, 'openfocus_b')
    assert not batch_dialog.chk_exposure_match.isChecked()
    _select_fusion(batch_dialog, 'openfocus_a')
    assert batch_dialog.chk_exposure_match.isChecked()


@pytest.mark.parametrize('method,expected', [
    ('openfocus_a', 'first'), ('openfocus_b', 'first'),
    ('openfocus_c', 'first'), ('guided_filter', 'last'),
])
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_batch_freezes_method_base_and_processing_order(
        batch_dialog, method, expected, enabled, reverse):
    from ui.workers import BatchWorker

    if method == 'guided_filter':
        batch_dialog.parent_window = SimpleNamespace(experimental_features=True)
        batch_dialog._apply_fusion_availability()
    _select_fusion(batch_dialog, method)
    batch_dialog.chk_base_correct.setChecked(enabled)
    batch_dialog.chk_reverse_order.setChecked(reverse)
    settings = batch_dialog.get_processing_settings()
    worker = BatchWorker([], 'custom', '', settings)
    assert worker.runtime_settings['base_frame'] == (expected if enabled else 'none')
    assert worker.runtime_settings['sort_mode'] == ('desc' if reverse else 'asc')


def test_batch_grouping_conflicts_are_visible_before_start(batch_dialog):
    from locales import trans

    assert not batch_dialog.chk_grouping.isEnabled()
    assert batch_dialog.group_note.text() == trans.t('batch_group_output_error')

    _select_fusion(batch_dialog)
    assert batch_dialog.chk_grouping.isEnabled()
    assert batch_dialog.group_note.isHidden()

    batch_dialog.chk_grouping.setChecked(True)
    assert batch_dialog.chk_grouping.isChecked()
    assert not batch_dialog.save_aligned_cb.isEnabled()
    assert not batch_dialog.save_aligned_cb.isChecked()
    assert batch_dialog.save_aligned_note.text() == trans.t('batch_group_output_error')
    assert not batch_dialog.save_aligned_note.isHidden()

    batch_dialog.chk_grouping.setChecked(False)
    assert batch_dialog.save_aligned_cb.isEnabled()
    batch_dialog.save_aligned_cb.setChecked(True)
    assert not batch_dialog.chk_grouping.isEnabled()
    assert batch_dialog.group_note.text() == trans.t('batch_group_output_error')

    batch_dialog.save_aligned_cb.setChecked(False)
    assert batch_dialog.chk_grouping.isEnabled()

    batch_dialog.chk_grouping.setChecked(True)
    batch_dialog.rb_single_folder.setChecked(True)
    assert not batch_dialog.chk_grouping.isChecked()
    assert not batch_dialog.chk_grouping.isEnabled()
    assert batch_dialog.group_note.text() == trans.t('batch_group_split_error')
    batch_dialog.rb_multiple_folders.setChecked(True)
    assert batch_dialog.chk_grouping.isEnabled()
    assert batch_dialog.chk_grouping.isChecked(), (
        "switching modes must not discard the grouping preference")


def test_batch_disables_unavailable_methods_without_dropping_selection(
        qapp, monkeypatch, host_window):
    from dataclasses import replace
    import core.algorithms as algorithms
    import core.multi_focus_fusion as mff
    import ui.algorithm_combo as algorithm_combo
    from dialogs.batch import BatchProcessingDialog
    from locales import trans

    monkeypatch.setitem(
        algorithms._FUSION, 'dtcwt',
        replace(algorithms.get_fusion('dtcwt'), optional_packages=('dtcwt',)),
    )
    monkeypatch.setattr(mff, 'is_ai_fusion_available', lambda: False)
    monkeypatch.setattr(algorithm_combo, '_package_available', lambda _name: False)
    host_window.experimental_features = True
    host_window.legacy_features = True
    host_window.current_fusion_method = lambda: 'stackmffv3'
    host_window.current_alignment_method = lambda: 'none'
    host_window.stack_reverse_order = False
    host_window.sharpen_output = False
    dialog = BatchProcessingDialog(host_window)
    try:
        assert dialog.fusion_combo.currentData() == 'stackmffv3'
        for method in ('stackmff', 'stackmffv2', 'stackmffv3'):
            index = dialog.fusion_combo.findData(method)
            assert index >= 0
            assert not dialog.fusion_combo.model().item(index).isEnabled()
            assert trans.t('msg_stackmff_unavailable_text') in dialog.fusion_combo.itemData(
                index, Qt.ItemDataRole.ToolTipRole)
        dtcwt = dialog.fusion_combo.findData('dtcwt')
        assert not dialog.fusion_combo.model().item(dtcwt).isEnabled()
        assert trans.t('env_dtcwt_unavailable') in dialog.fusion_combo.itemData(
            dtcwt, Qt.ItemDataRole.ToolTipRole)
        guided = dialog.fusion_combo.findData('guided_filter')
        assert dialog.fusion_combo.model().item(guided).isEnabled()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_batch_depth_warning_only_appears_for_eight_bit_formats(batch_dialog):
    from locales import trans

    assert batch_dialog.depth_hint.isHidden()
    assert trans.t('export_depth_hint') in batch_dialog.format_combo.toolTip()
    for image_format in ('JPG', 'BMP', 'PNG', 'TIFF'):
        batch_dialog.format_combo.setCurrentText(image_format)
        assert batch_dialog.depth_hint.isHidden()
        assert trans.t('export_depth_hint') in batch_dialog.format_combo.toolTip()


def test_split_preview_tracks_current_reference_paths(qapp, tmp_path, host_window):
    from dialogs.batch import BatchProcessingDialog

    host_window.experimental_features = True
    host_window.current_fusion_method = lambda: 'none'
    host_window.current_alignment_method = lambda: 'none'
    dialog = BatchProcessingDialog(host_window)
    try:
        paths = [str(tmp_path / name) for name in ('a.png', 'b.png', 'c.png', 'mask.png')]
        dialog.single_folder_images_with_times = [(path, None, float(i), os.path.basename(path))
                                                  for i, path in enumerate(paths)]
        dialog.split_method_combo.setCurrentIndex(dialog.split_method_combo.findData('count'))
        dialog.param_spinbox.setValue(2)
        dialog.sensor_cleanup.path.setText(paths[3])
        assert [[entry[0] for entry in stack] for stack in dialog.single_folder_stacks] == [paths[:2], paths[2:3]]
        assert [[entry[0] for entry in stack] for stack in dialog.get_processing_settings()['frozen_stacks']] == [paths[:2], paths[2:3]]
        dialog.sensor_cleanup.path.setText(paths[0])
        assert [[entry[0] for entry in stack] for stack in dialog.single_folder_stacks] == [paths[1:3], paths[3:]]
        dialog.sensor_cleanup.path.clear()
        assert [[entry[0] for entry in stack] for stack in dialog.single_folder_stacks] == [paths[:2], paths[2:]]
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_cancelled_import_signals_cannot_replace_new_request(qapp, monkeypatch, batch_dialog):
    from PyQt6.QtCore import QObject, pyqtSignal
    from core import workers

    class ImportWorker(QObject):
        stack_loaded = pyqtSignal(object, object, object)
        folders_loaded = pyqtSignal(object)
        finished = pyqtSignal()

        def __init__(self, *args, **kwargs):
            super().__init__()

        def start(self):
            pass

        def cancel(self):
            pass

    from ui import workers as ui_workers
    monkeypatch.setattr(ui_workers, 'BatchImportWorker', ImportWorker)
    received = []
    assert batch_dialog._start_import('stack', folder_path='old', on_stack=lambda *args: received.append(args))
    old = batch_dialog._import_worker
    old.stack_loaded.disconnect(batch_dialog._on_import_stack_ready)
    old.stack_loaded.connect(batch_dialog._on_import_stack_ready, Qt.ConnectionType.QueuedConnection)
    old.finished.disconnect(batch_dialog._on_import_finished)
    old.finished.connect(batch_dialog._on_import_finished, Qt.ConnectionType.QueuedConnection)
    old.stack_loaded.emit('old', [], 'error')
    old.finished.emit()
    batch_dialog.cancel_imports()
    assert batch_dialog._start_import('stack', folder_path='new', on_stack=lambda *args: received.append(args))
    new = batch_dialog._import_worker
    qapp.processEvents()
    assert batch_dialog._import_worker is new and batch_dialog._import_busy
    assert received == []
    new.stack_loaded.emit('new', ['frame'], '')
    assert received == [('new', ['frame'], '')]
    new.finished.emit()
    assert not batch_dialog._import_busy


def test_folder_thumbnail_queue_survives_active_import(monkeypatch, batch_dialog):
    from PyQt6.QtCore import QObject, pyqtSignal
    from core import workers

    requests = []

    class ImportWorker(QObject):
        stack_loaded = pyqtSignal(object, object, object)
        folders_loaded = pyqtSignal(object)
        finished = pyqtSignal()

        def __init__(self, mode, **kwargs):
            super().__init__()
            requests.append(kwargs['folder_paths'])

        def start(self):
            pass

        def cancel(self):
            pass

    from ui import workers as ui_workers
    monkeypatch.setattr(ui_workers, 'BatchImportWorker', ImportWorker)
    batch_dialog.add_folders_to_list(['first'])
    first = batch_dialog._import_worker
    batch_dialog.add_folders_to_list(['second', 'third'])
    assert requests == [['first']]
    first.folders_loaded.emit([('first', None)])
    first.finished.emit()
    assert requests == [['first'], ['second', 'third']]
    second = batch_dialog._import_worker
    second.folders_loaded.emit([('second', None), ('third', None)])
    second.finished.emit()
    assert not batch_dialog._import_busy
    assert batch_dialog.folder_list.item(1).toolTip()


def test_native_stack_folder_explains_nested_only_selection(qapp, tmp_path, monkeypatch, host_window):
    from PyQt6.QtWidgets import QMessageBox
    from controllers.source_manager import SourceManager
    from locales import trans
    from ui import file_dialogs
    from utils import settings_store

    child = tmp_path / "child"
    child.mkdir()
    (child / "frame.png").touch()
    monkeypatch.setattr(settings_store, "get_last_dialog_dir", lambda: str(tmp_path))
    shown = []
    manager = SourceManager(host_window)
    monkeypatch.setattr(manager, "load_image_stack", lambda *a, **kw: pytest.fail("nested stack imported"))

    def inspect_message():
        dialog = qapp.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            shown.append((dialog.text(), dialog.informativeText()))
            dialog.accept()

    def select_native(parent, caption, directory, multiple):
        assert parent is host_window and caption == trans.t("single_stack_folder_title")
        assert directory == str(tmp_path) and not multiple
        QTimer.singleShot(0, inspect_message)
        return [str(tmp_path)]

    monkeypatch.setattr(file_dialogs, "_use_native_folder_dialog", lambda: True)
    monkeypatch.setattr(file_dialogs, "_native_folder_paths", select_native)
    manager.prompt_and_load_stack()
    assert shown == [(trans.t("single_stack_folder_count").format(count=0),
                      trans.t("single_stack_folder_nested"))]


def test_folder_import_dialog_shows_image_and_subfolder_counts(qapp, tmp_path, monkeypatch):
    from locales import trans

    summary_keys = (
        "import_folder_summary_images",
        "import_folder_summary_images_and_subfolders",
        "import_folder_summary_subfolders_only",
        "import_folder_summary_empty",
        "single_stack_folder_title",
        "single_stack_folder_count",
        "single_stack_folder_nested",
    )
    assert len(trans.PACK_ORDER) == 12
    for code in trans.PACK_ORDER:
        pack = trans.translations[code]
        for key in summary_keys:
            assert pack.get(key), f"{code}: missing {key}"

    monkeypatch.setattr(trans, "current_lang", "zh")

    # 1. Direct images only (ignores non-image files and derived *_registered copies)
    direct = tmp_path / "direct_stack"
    direct.mkdir()
    (direct / "frame_01.jpg").write_bytes(b"a")
    (direct / "frame_01_registered.jpg").write_bytes(b"dup")
    (direct / "frame_02.png").write_bytes(b"b")
    (direct / "notes.txt").write_text("ignore", encoding="utf-8")

    with _folder_import_dialog(direct) as dlg_direct:
        dlg_direct.show()
        qapp.processEvents()
        assert dlg_direct.ok_button.x() > dlg_direct.cancel_button.x()
        assert dlg_direct.ok_button.isDefault()
        assert dlg_direct.image_count == 2
        assert dlg_direct.subfolder_count == 0
        assert not dlg_direct.summary_label.isHidden()
        assert dlg_direct.summary_label.text() == trans.t("single_stack_folder_count").format(count=2)

    # 2. Mixed images + visible subfolders (ignores hidden dirs)
    mixed = tmp_path / "mixed_stack"
    mixed.mkdir()
    (mixed / "a.tif").write_bytes(b"a")
    (mixed / "stack_sub1").mkdir()
    (mixed / "stack_sub2").mkdir()
    (mixed / ".git").mkdir()

    monkeypatch.setattr(trans, "current_lang", "en")
    with _folder_import_dialog(mixed) as dlg_mixed:
        assert dlg_mixed.image_count == 1
        assert dlg_mixed.subfolder_count == 2
        assert dlg_mixed.summary_label.text() == trans.t("single_stack_folder_count").format(count=1)
        dlg_mixed.rb_batch.setChecked(True)
        assert dlg_mixed.summary_label.text() == "Found 1 images · 2 subfolders"

    # 3. Subfolders only (no direct images)
    sub_only = tmp_path / "batch_parent"
    sub_only.mkdir()
    (sub_only / "specimen_a").mkdir()

    monkeypatch.setattr(trans, "current_lang", "zh")
    with _folder_import_dialog(sub_only) as dlg_sub:
        assert dlg_sub.image_count == 0
        assert dlg_sub.subfolder_count == 1
        assert dlg_sub.summary_label.text() == (
            trans.t("single_stack_folder_count").format(count=0) + "\n" + trans.t("single_stack_folder_nested")
        )
        assert not dlg_sub.ok_button.isEnabled()
        dlg_sub.rb_batch.setChecked(True)
        assert dlg_sub.ok_button.isEnabled()
        assert dlg_sub.summary_label.text() == "当前目录无图片 · 含 1 个子文件夹"

    # 4. Empty folder
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with _folder_import_dialog(empty_dir) as dlg_empty:
        assert dlg_empty.image_count == 0
        assert dlg_empty.subfolder_count == 0
        assert dlg_empty.summary_label.text() == trans.t("single_stack_folder_count").format(count=0)
        assert dlg_empty.ok_button.isEnabled()
        dlg_empty.rb_batch.setChecked(True)
        assert dlg_empty.summary_label.text() == "当前目录未检测到支持的图片"


def test_open_frames_filters_offer_each_file_type():
    from controllers.source_manager import open_frames_filters

    filters = open_frames_filters("Open", {".JPG", ".jpeg", ".orf", ".cr3", ".png", ".tif"})
    assert filters == [
        "Open (*.cr3 *.jpeg *.jpg *.orf *.png *.tif)",
        "JPEG (*.jpeg *.jpg)",
        "TIFF (*.tif)",
        "PNG (*.png)",
        "All RAW (*.cr3 *.orf)",
        "CR3 (*.cr3)",
        "ORF (*.orf)",
        "All Files (*)",
    ]


def test_open_frames_picker_remembers_the_chosen_type(tmp_path, monkeypatch, host_window):
    from controllers import source_manager
    from controllers.source_manager import SourceManager
    from utils import settings_store

    frame = tmp_path / "a.jpg"
    frame.write_bytes(b"")
    values = {}

    class Settings:
        def value(self, key, default=None):
            return values.get(key, default)

        def setValue(self, key, value):
            values[key] = value

    monkeypatch.setattr(settings_store, "get_settings", lambda: Settings())
    monkeypatch.setattr(settings_store, "get_last_dialog_dir", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "set_last_dialog_dir", lambda path: None)
    calls = []

    def choose(parent, caption, directory, file_filter, initial, options):
        calls.append((file_filter.split(";;"), initial))
        jpeg = next(f for f in file_filter.split(";;") if f.startswith("JPEG"))
        return [str(frame)], jpeg

    monkeypatch.setattr(source_manager.FileDialog, "getOpenFileNames", choose)
    manager = SourceManager(host_window)
    monkeypatch.setattr(manager, "_offer_ome_import", lambda paths: True)
    manager.prompt_and_load_frames()
    manager.prompt_and_load_frames()
    assert calls[0][1] == ""
    assert calls[1][1].startswith("JPEG (")
    assert calls[1][1] in calls[1][0]


def test_open_video_remembers_filter_across_language_change_and_cancel(
        qapp, tmp_path, monkeypatch, host_window):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QFileDialog

    from controllers.source_manager import SourceManager
    from locales import trans
    from ui import file_dialogs
    from utils import settings_store

    video = tmp_path / "recording.mp4"
    video.touch()
    monkeypatch.setattr(file_dialogs, "_use_native_file_dialog", lambda: False)
    settings_file = str(tmp_path / "settings.ini")
    settings = QSettings(settings_file, QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: settings)
    monkeypatch.setattr(settings_store, "get_last_dialog_dir", lambda: str(tmp_path))
    monkeypatch.setattr(trans, "current_lang", "en")
    manager = SourceManager(host_window)
    opened = []
    monkeypatch.setattr(manager, "load_video_stack", opened.append)
    seen = []

    def use_picker(index, *, accept):
        def choose():
            dialog = qapp.activeModalWidget()
            if not isinstance(dialog, QFileDialog):
                return
            seen.append(dialog.selectedNameFilter())
            dialog.selectNameFilter(dialog.nameFilters()[index])
            if accept:
                dialog.selectFile(str(video))
                dialog.accept()
            else:
                dialog.reject()

        QTimer.singleShot(0, choose)
        manager.prompt_and_load_video()

    use_picker(1, accept=True)
    settings.sync()
    settings = QSettings(settings_file, QSettings.Format.IniFormat)
    monkeypatch.setattr(trans, "current_lang", "zh")
    use_picker(0, accept=False)
    use_picker(0, accept=True)
    use_picker(1, accept=False)
    assert seen[0].startswith("Video Files (")
    assert seen[1:3] == ["所有文件 (*)", "所有文件 (*)"]
    assert seen[3].startswith("视频文件 (")
    assert [os.path.normcase(os.path.normpath(path)) for path in opened] == [
        os.path.normcase(str(video))] * 2
