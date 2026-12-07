"""Behavioral boundaries for directory artifacts and stable image exports."""
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtWidgets import QLabel, QSlider, QWidget

from controllers.export_manager import ExportManager, _read_image_any
from controllers.output_manager import OutputManager, OutputRecord, publish_aligned_stack
from core.image_loader import ImageStackLoader
from core.workers import BatchWorker, GifSaverWorker
from utils.image_utils import imwrite_auto, imwrite_multi_tiff
from widgets.output_list import OutputListWidget

from widgets.magnifier_label import MagnifierLabel

@pytest.fixture(autouse=True)
def fail_on_export_error(monkeypatch):
    def unexpected_error(_parent, *details):
        pytest.fail(" | ".join(map(str, details)))
    monkeypatch.setattr("controllers.output_manager.show_error_box", unexpected_error)


class Labels:
    @property
    def labels(self):
        return ()

    def snapshot(self, *, frame_ids_override=None):
        return self

    def applicable_labels(self, target, index, output_id=None):
        return []

    def prepare_bgr_image(self, target, image, index, **kwargs):
        return image


class Status:
    def __init__(self):
        self.messages = []

    def showMessage(self, message, *args):
        self.messages.append(message)


def host(qapp):
    window = QWidget()
    window.output_list = OutputListWidget(window)
    window.output_list.set_window(window)
    window.output_label = QLabel(window)
    window.lbl_result_info = QLabel(window)
    window.result_slider = QSlider(window)
    window.result_control_bar = QWidget(window)
    window.fusion_results = []
    window.fusion_result = None
    window.registration_results = []
    window.image_filenames = []
    window.label_manager = Labels()
    window.current_folder_path = ''
    window.scale_bar_enabled = False
    window.status = Status()
    window.statusBar = lambda: window.status
    window.output_manager = OutputManager(window)
    window.export_manager = ExportManager(window)
    return window


@pytest.fixture
def export_window(qapp):
    from PyQt6.QtCore import QCoreApplication, QEvent

    window = host(qapp)
    yield window
    window._shutting_down = True
    manager = window.output_manager
    manager.cancel_stack_thumbnails()
    worker = manager._stack_thumbnail_worker
    if worker is not None:
        assert worker.wait(5000), 'Stack thumbnail did not finish'
        qapp.processEvents()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def make_stack(path, names=('img1.png', 'img2.png'), dtype=np.uint16):
    path.mkdir(parents=True)
    for index, name in enumerate(names):
        pixels = np.full((12, 16, 3), 1000 + index * 1000 if dtype == np.uint16 else 50 + index, dtype)
        assert imwrite_auto(str(path / name), pixels, exif=b'')
    return path


def run_batch(folders, destination, **overrides):
    settings = {'format': 'png', 'fusion_method': 'none', 'reg_methods': [], 'save_aligned': True}
    settings.update(overrides)
    worker = BatchWorker([str(path) for path in folders], 'custom', str(destination), settings, use_gpu=False)
    result = {}
    worker.finished.connect(result.update)
    worker.error.connect(lambda message: result.update(error=message))
    worker.run()
    assert 'error' not in result, result
    return worker, result


def test_align_only_is_one_directory_per_stack_with_original_names(qapp, tmp_path):
    first = make_stack(tmp_path / 'a' / 'stack')
    second = make_stack(tmp_path / 'b' / 'stack')
    originals = {path: path.read_bytes() for folder in (first, second) for path in folder.iterdir()}
    worker, result = run_batch([first, second], tmp_path / 'out')
    assert result['counts']['success'] == 2
    assert result['outputs'] == []
    assert [Path(item['path']).name for item in result['aligned_stacks']] == ['stack_aligned', 'stack_aligned_2']
    for artifact in result['aligned_stacks']:
        directory = Path(artifact['path'])
        assert sorted(path.name for path in directory.iterdir()) == ['img1.png', 'img2.png']
        assert _read_image_any(str(directory / 'img1.png')).dtype == np.uint16
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not list(tmp_path.rglob('*_registered*'))
    assert not list(tmp_path.rglob('.openfocus_cache'))
    assert worker.written_paths == []


def test_batch_exports_to_entered_subfolder_with_leading_space(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog, QMessageBox
    from dialogs.batch import BatchProcessingDialog

    source = make_stack(tmp_path / 'stack')
    entered = source / ' Exports'
    trimmed = source / 'Exports'
    entered.mkdir()
    trimmed.mkdir()
    monkeypatch.setattr(QMessageBox, 'warning',
                        lambda _parent, *details: pytest.fail(' | '.join(map(str, details))))

    dialog = BatchProcessingDialog()
    dialog.rb_multiple_folders.setChecked(True)
    dialog.folder_paths = [str(source)]
    dialog.rb_subfolder.setChecked(True)
    dialog.subfolder_name.setText(entered.name)
    dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('none'))
    dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData('none'))
    dialog.format_combo.setCurrentText('PNG')
    dialog.start_batch_processing()
    assert dialog.result() == QDialog.DialogCode.Accepted

    worker = BatchWorker(dialog.folder_paths, *dialog.get_output_settings(),
                         dialog.get_processing_settings(), use_gpu=False)
    outcome = {}
    worker.finished.connect(outcome.update)
    worker.error.connect(lambda message: outcome.update(error=message))
    worker.run()
    assert outcome['counts']['success'] == 1, outcome
    artifact = Path(outcome['aligned_stacks'][0]['path'])
    assert artifact.parent == entered.resolve()
    assert sorted(path.name for path in artifact.iterdir()) == ['img1.png', 'img2.png']
    assert not list(trimmed.iterdir())


def test_leftover_aligned_copies_are_not_reloaded_as_frames(qapp, tmp_path):
    """A folder that already received `*_registered*` copies must keep its
    original frame count: older builds wrote them beside the sources, and
    reloading the folder then fused every frame three times over."""
    source = make_stack(tmp_path / 'stack')
    for original in sorted(source.iterdir()):
        stem = original.stem
        (source / f'{stem}_registered.png').write_bytes(original.read_bytes())
        (source / f'{stem}_registered_2.png').write_bytes(original.read_bytes())
        (source / f'{stem}_registered_registered.png').write_bytes(original.read_bytes())

    loader = ImageStackLoader()
    ok, message, images, names = loader.load_from_folder(str(source))
    assert ok and len(images) == 2, names
    assert names == ['img1.png', 'img2.png']
    assert loader.skipped_derived_count == 6
    assert 'skipped' in message


def test_derived_copy_names_keep_real_user_files():
    from utils.export_paths import derived_aligned_source
    assert derived_aligned_source('01_registered.jpg') == '01'
    assert derived_aligned_source('01_registered_2.jpg') == '01'
    assert derived_aligned_source('01_registered_registered.jpg') == '01'
    assert derived_aligned_source('Railroad_model01.JPG') == ''
    assert derived_aligned_source('registered.jpg') == ''


def test_batch_output_panel_lists_folders_only_without_fusion(qapp, tmp_path):
    """Fusion runs show their fused result alone; align-only runs show the
    stack folders, labelled with the directory that exists on disk."""
    from controllers.batch_manager import BatchManager

    window = host(qapp)
    window.slider_smooth = window.combo_fusion = window.combo_align = window.btn_reset = None
    manager = BatchManager(window)
    shown = []
    manager._show_message = lambda **kwargs: shown.append(kwargs)
    # The fixture window has no result canvas; only the list contract matters.
    window.output_manager.display_specific_fusion_result = lambda image: None
    folders = [{'path': str(tmp_path / 'stack_aligned'), 'name': 'stack', 'files': []}]
    (tmp_path / 'stack_aligned').mkdir()

    manager._handle_finished({'success': 1, 'total': 1, 'outputs': [], 'aligned_stacks': folders})
    assert window.output_list.count() == 1
    assert window.output_list.item(0).text() == 'stack_aligned'

    window.output_list.clear()
    window.fusion_results.clear()
    fused = tmp_path / 'stack.png'
    assert imwrite_auto(str(fused), np.full((8, 8, 3), 60, np.uint8))
    manager._handle_finished({'success': 1, 'total': 1, 'outputs': [str(fused)],
                              'aligned_stacks': folders})
    assert window.output_list.count() == 1
    assert window.output_list.item(0).text() == 'stack.png'


@pytest.mark.parametrize('outcome', ['finished', 'error'])
def test_batch_summary_releases_previous_progress_dialog(qapp, outcome):
    from controllers.batch_manager import BatchManager

    window = host(qapp)
    manager = BatchManager(window)
    manager._initialise_progress_dialog(1)
    previous = manager._progress_dialog
    replacements = []

    def show_summary(**_):
        assert previous.isHidden()
        manager._initialise_progress_dialog(1)
        replacements.append(manager._progress_dialog)

    manager._show_message = show_summary
    if outcome == 'finished':
        manager._handle_finished({'success': 1, 'total': 1})
    else:
        manager._handle_error('failed')

    assert manager._progress_dialog is replacements[0]
    assert not replacements[0].isHidden()
    manager._close_progress_dialog()
    window.close()


@pytest.mark.parametrize('mode', ['multiple_folders', 'single_folder', 'ome_tiff'])
def test_batch_retry_keeps_partial_exports_and_original_stack_identity(qapp, tmp_path, monkeypatch, mode):
    source = make_stack(tmp_path / 'stack')
    options = {'folder_paths': [str(source)], 'import_mode': mode, 'output_type': 'same',
               'output_path': '', 'use_gpu': False, 'thread_count': 1}
    settings = {'format': 'png', 'fusion_method': 'guided_filter', 'save_aligned': True}
    initial_settings = settings.copy()
    if mode == 'single_folder':
        entries = [(str(path), _read_image_any(str(path)), None) for path in sorted(source.iterdir())]
        initial_settings['frozen_stacks'] = [entries, entries]
    elif mode == 'ome_tiff':
        import tifffile

        path = source / 'study.ome.tiff'
        volumes = np.full((2, 2, 12, 16), 1000, np.uint16)
        tifffile.imwrite(path, volumes, ome=True, metadata={'axes': 'TZYX'}, photometric='minisblack')
        options['folder_paths'] = [str(path)]

    save_image = BatchWorker._save_image
    fail_once = True
    task_index = 0 if mode == 'multiple_folders' else 1

    def reject_one_aligned_frame(worker, path, *args, **kwargs):
        nonlocal fail_once
        if fail_once and worker._task_progress[0] == task_index and Path(path).parent.name.endswith('_aligned'):
            fail_once = False
            return False
        return save_image(worker, path, *args, **kwargs)

    def run(worker):
        errors, result = [], {}
        worker.finished.connect(result.update)
        worker.error.connect(errors.append)
        worker.run()
        assert not errors, errors
        return result

    monkeypatch.setattr(BatchWorker, '_save_image', reject_one_aligned_frame)
    initial = run(BatchWorker(processing_settings=initial_settings, **options))
    assert initial['counts']['success'] == task_index
    assert initial['counts']['partial'] == 1
    previous = {path: path.read_bytes() for path in source.rglob('*') if path.is_file()}
    artifacts = [path for task in initial['tasks'] for path in task['artifacts']]
    options['folder_paths'] = []
    retry = run(BatchWorker(processing_settings=settings, retry_tasks=initial['retry_tasks'],
                            previous_artifacts=artifacts, **options))
    assert retry['success'] == retry['total'] == 1
    assert retry['tasks'][0]['name'] == initial['tasks'][task_index]['name']
    assert retry['outputs'][0] not in initial['outputs']
    assert all(path.read_bytes() == content for path, content in previous.items())


@pytest.mark.parametrize('cancel_retry', [False, True])
def test_batch_summary_retries_only_live_failures(qapp, tmp_path, monkeypatch, cancel_retry):
    from threading import Event

    from PyQt6.QtCore import QEventLoop, QTimer
    from PyQt6.QtWidgets import QMessageBox

    from controllers.batch_manager import BatchManager
    from locales import trans
    from tests.test_control_channel import wait_until

    window = QWidget()
    window.render_complete_sound = False
    window.use_gpu = False
    window.show()
    manager = BatchManager(window)
    success = make_stack(tmp_path / 'first')
    failed = make_stack(tmp_path / 'second.mp4')
    removed = tmp_path / 'removed'
    removed.mkdir()
    damaged = failed / 'img2.png'
    repaired = damaged.read_bytes()
    damaged.write_bytes(b'broken image')
    output = tmp_path / 'out'
    output.mkdir()
    collision = output / 'capture_second.mp4.png'
    collision.write_bytes(b'existing output')
    settings = {'format': 'png', 'fusion_method': 'guided_filter', 'reg_methods': [],
                'output_name_prefix': 'capture', 'runtime_settings': {'thread_count': 1}}
    paths = [str(path) for path in (success, failed, removed)]
    entered, release = Event(), Event()
    processed = []
    real_process = BatchWorker.process_single_folder

    def process_folder(worker, path):
        processed.append((path, worker.thread_count, worker.use_gpu))
        if cancel_retry and worker._retry_tasks is not None:
            entered.set()
            release.wait(5)
        return real_process(worker, path)

    monkeypatch.setattr(BatchWorker, 'process_single_folder', process_folder)
    loop = QEventLoop()
    poll = QTimer()
    initial_results, final_buttons, competing_dialogs = [], [], []
    errors = []
    first_output = output / 'capture_first.png'
    exec_message = QMessageBox.exec
    active_message = None

    def respond(dialog, title):
        if title == trans.t('batch_running_title'):
            competing_dialogs.append((dialog.icon(), dialog.text(), dialog.informativeText()))
            dialog.accept()
            return
        buttons = {button.text(): button for button in dialog.buttons()}
        if title == trans.t('batch_error_title') or (not initial_results and not first_output.exists()):
            errors.append(dialog.informativeText())
            dialog.accept()
            loop.quit()
            return
        if not initial_results:
            initial_results.append((manager.last_results, first_output.read_bytes(), buttons.keys()))
            damaged.write_bytes(repaired)
            removed.rmdir()
            settings['format'] = 'jpg'
            settings['runtime_settings']['thread_count'] = 3
            window.use_gpu = True
            manager.start_batch_processing(paths, 'custom', str(output), settings)
            retry = buttons.get(trans.t('batch_retry_failed'))
            (retry or dialog.button(QMessageBox.StandardButton.Ok)).click()
        else:
            final_buttons.append((title, set(buttons)))
            dialog.button(QMessageBox.StandardButton.Ok).click()

    def exec_and_respond(dialog):
        nonlocal active_message
        previous_message, active_message = active_message, dialog
        response_timer = QTimer(dialog)
        response_timer.setSingleShot(True)
        title = dialog.windowTitle()
        response_timer.timeout.connect(lambda: respond(dialog, title))
        response_timer.start(0)
        try:
            return exec_message(dialog)
        finally:
            response_timer.stop()
            active_message = previous_message

    monkeypatch.setattr(QMessageBox, 'exec', exec_and_respond)

    def advance():
        if entered.is_set() and not release.is_set():
            manager._progress_dialog._cancel_btn.click()
            release.set()
        elif final_buttons and manager._thread is None and not manager._finishing_batch:
            loop.quit()

    poll.setInterval(10)
    poll.timeout.connect(advance)
    deadline = QTimer()
    deadline.setSingleShot(True)

    def abort():
        poll.stop()
        release.set()
        window._shutting_down = True
        manager._cancel_running_batch()
        if active_message is not None:
            active_message.reject()
        loop.quit()

    deadline.timeout.connect(abort)
    try:
        manager.start_batch_processing(paths, 'custom', str(output), settings)
        poll.start()
        deadline.start(15000)
        loop.exec()
        assert not errors, errors
        assert deadline.isActive(), (processed, initial_results, final_buttons, manager.last_error)
        assert competing_dialogs == [(QMessageBox.Icon.Warning, trans.t('batch_running_text'),
                                      trans.t('batch_running_info'))]
        initial, original_content, initial_buttons = initial_results[0]
        assert (initial['counts']['success'], initial['counts']['failed']) == (1, 2)
        assert trans.t('batch_retry_failed') in initial_buttons
        assert processed == [(path, 1, False) for path in (*paths, paths[1])]
        assert first_output.read_bytes() == original_content
        assert collision.read_bytes() == b'existing output'
        final_title, buttons = final_buttons[0]
        assert trans.t('batch_retry_failed') not in buttons
        assert manager.last_results['total'] == 1
        if cancel_retry:
            assert final_title == trans.t('compare_cancelled')
            assert manager.last_results['counts']['cancelled'] == 1
            assert set(output.iterdir()) == {first_output, collision}
        else:
            assert final_title == trans.t('batch_done_title')
            assert manager.last_results['counts']['success'] == 1
            assert set(output.iterdir()) == {first_output, collision, output / 'capture_second.mp4_2.png'}
    finally:
        poll.stop()
        deadline.stop()
        release.set()
        window._shutting_down = True
        manager._teardown_worker()
        assert wait_until(lambda: manager._thread is None), 'Batch worker did not finish'
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_explicit_encoding_and_duplicate_stems_do_not_overwrite(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack', ('frame.png', 'frame.tif'))
    _, result = run_batch([source], tmp_path / 'out', format='jpg')
    files = result['aligned_stacks'][0]['files']
    assert [Path(path).name for path in files] == ['frame.jpg', 'frame_2.jpg']
    assert all(_read_image_any(path).dtype == np.uint8 for path in files)


def test_split_loader_keeps_tiff_pages_and_export_names(qapp, tmp_path):
    source = tmp_path / 'stack'
    source.mkdir()
    pages = [np.full((10, 12, 3), value, np.uint16) for value in (1000, 2000, 3000)]
    assert imwrite_multi_tiff(str(source / 'volume.tif'), pages)
    loader = ImageStackLoader()
    ok, _, entries, names = loader.load_images_with_timestamps(str(source))
    assert ok and len(entries) == 3
    assert names == ['volume_page_001.tif', 'volume_page_002.tif', 'volume_page_003.tif']
    assert all(entry[0] == str(source / 'volume.tif') for entry in entries)
    result = {}
    worker = BatchWorker([], 'custom', str(tmp_path / 'out'),
        {'format': 'tiff', 'fusion_method': 'none', 'frozen_stacks': loader.split_by_count(entries, 2)},
        import_mode='single_folder', single_folder_images_with_times=entries)
    worker.finished.connect(result.update)
    worker.run()
    assert result['counts']['success'] == 2
    assert [Path(path).name for stack in result['aligned_stacks'] for path in stack['files']] == [
        'volume_page_001.tiff', 'volume_page_002.tiff', 'volume_page_003.tiff']


def test_partial_writes_and_cancel_preserve_only_committed_files(qapp, tmp_path, monkeypatch):
    import utils.image_utils as image_utils
    source = make_stack(tmp_path / 'stack')
    original_write = image_utils.imwrite_auto
    calls = []
    def fail_second(path, *args, **kwargs):
        calls.append(path)
        return False if len(calls) == 2 else original_write(path, *args, **kwargs)
    monkeypatch.setattr(image_utils, 'imwrite_auto', fail_second)
    _, result = run_batch([source], tmp_path / 'partial')
    assert result['counts']['partial'] == 1 and result['success'] == 0
    assert len(result['tasks'][0]['artifacts']) == 1
    assert result['tasks'][0]['failures'][0]['path'].endswith('img2.png')
    monkeypatch.setattr(image_utils, 'imwrite_auto', original_write)
    worker = BatchWorker([str(source), str(source)], 'custom', str(tmp_path / 'cancel'),
                         {'format': 'png', 'fusion_method': 'none'})
    save = worker._save_image

    def cancel_after_first(*args, **kwargs):
        ok = save(*args, **kwargs)
        worker.cancel()
        return ok

    monkeypatch.setattr(worker, '_save_image', cancel_after_first)
    result = {}
    worker.finished.connect(result.update)
    worker.run()
    assert result['counts']['cancelled'] == 1
    assert result['counts']['not_started'] == 1
    assert result['counts']['failed'] == 0
    assert len(result['tasks'][0]['artifacts']) == 1
    assert len(list((tmp_path / 'cancel').rglob('*.png'))) == 1


def test_both_batch_entries_export_same_scaled_16bit_fusion(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack')
    settings = {'format': 'png', 'fusion_method': 'guided_filter', 'reg_methods': [],
                'load_scale_factor': .5, 'fusion_params': {'kernel_size': 3},
                'runtime_settings': {'base_frame': 'last', 'sort_mode': 'desc', 'exposure_match': False}}
    normal = BatchWorker([str(source)], 'custom', str(tmp_path / 'normal'), settings,
                         exposure_match=True, use_gpu=False, thread_count=1)
    normal_result = {}
    normal.finished.connect(normal_result.update)
    normal.run()
    loader = ImageStackLoader()
    ok, _, entries, _ = loader.load_images_with_timestamps(str(source), scale_factor=.5)
    assert ok
    split = BatchWorker([], 'custom', str(tmp_path / 'split'), settings,
                        import_mode='single_folder', split_method='count', split_param=2,
                        single_folder_images_with_times=entries, exposure_match=True,
                        use_gpu=False, thread_count=1)
    split_result = {}
    split.finished.connect(split_result.update)
    split.run()
    assert normal_result['success'] == split_result['success'] == 1
    normal_pixels = _read_image_any(normal_result['outputs'][0])
    split_pixels = _read_image_any(split_result['outputs'][0])
    assert normal_pixels.dtype == split_pixels.dtype == np.uint16
    assert normal_pixels.shape == split_pixels.shape == (6, 8, 3)
    np.testing.assert_array_equal(normal_pixels, split_pixels)


def test_batch_dialog_applies_the_workspace_exposure_reference(qapp, tmp_path):
    from dialogs.batch import BatchProcessingDialog

    stack = tmp_path / 'stack'
    stack.mkdir()
    texture = np.random.default_rng(39).integers(36, 64, size=(54, 72), dtype=np.uint8)
    image = np.repeat(texture[:, :, None], 3, axis=2)
    for i, gain in enumerate((1, 2, 3), 1):
        assert imwrite_auto(str(stack / f'f{i}.png'), image * gain)
    window = QWidget()
    window.exposure_reference_index = 2
    window.use_gpu = False
    window.current_fusion_method = lambda: 'openfocus_a'
    window.current_alignment_method = lambda: 'none'
    dialog = BatchProcessingDialog(window)
    try:
        dialog.format_combo.setCurrentText('PNG')
        dialog.chk_exposure_match.setChecked(True)
        settings = dialog.get_processing_settings()
        window.exposure_reference_index = 0
        worker = BatchWorker([str(stack)], 'custom', str(tmp_path / 'results'), settings,
                             use_gpu=False, thread_count=1)
        result = {}
        worker.finished.connect(result.update)
        worker.run()
        assert result['success'] == 1, result['failed']
        pixels = _read_image_any(result['outputs'][0])
        assert abs(float(pixels.mean()) - float((image * 3).mean())) < 2
    finally:
        dialog.close()
        window.close()


def test_aligned_publication_is_memory_only_and_exports_once(export_window, tmp_path):
    window = export_window
    window.current_folder_path = str(tmp_path)
    frames = [np.full((10, 12, 3), 2000, np.uint16)] * 2
    publish_aligned_stack(window, frames, filenames=['original.tif', 'original.png'])
    assert not list(tmp_path.iterdir())
    assert window.output_list.count() == 1 and window.fusion_results == [None]
    record = window.output_manager.record_for_row(0)
    assert record.image is None and record.kind == 'aligned'
    directory = window.export_manager.save_aligned_frames_as(frames, record.aligned_names,
        'stack', destination=str(tmp_path), extension='tiff', record=record)
    assert sorted(path.name for path in Path(directory).iterdir()) == ['original.tiff', 'original_2.tiff']
    assert _read_image_any(str(Path(directory) / 'original.tiff')).dtype == np.uint16


def test_save_as_freezes_output_identity_before_dialog(export_window, tmp_path, monkeypatch):
    import controllers.output_manager as module
    window = export_window
    a = OutputRecord.create(np.full((8, 8, 3), 1200, np.uint16), 'A')
    b = OutputRecord.create(np.full((8, 8, 3), 3400, np.uint16), 'B')
    item_a = window.output_manager._insert_output(a.image, a.label, a)
    window.output_manager._insert_output(b.image, b.label, b)

    def pick(*args, **kwargs):
        window.output_list.setCurrentRow(0)
        return str(tmp_path / 'chosen'), 'TIFF Files (*.tif *.tiff)'

    monkeypatch.setattr(module.FileDialog, 'getSaveFileName', pick)
    window.output_manager.save_output_image_as(item_a)
    image = _read_image_any(str(tmp_path / 'chosen.tif'))
    assert image.dtype == np.uint16 and int(image[0, 0, 0]) == 1200
    assert a.exported and not b.exported


def test_export_records_keeps_folder_artifact_and_baked_pixels(export_window, tmp_path, monkeypatch):
    import controllers.output_manager as module
    window = export_window
    image = np.full((8, 8, 3), 80, np.uint8)
    record = OutputRecord.create(image, 'historical name', kind='batch', exported=True)
    record.annotations_baked = True
    window.output_manager._insert_output(image, record.label, record)
    source = make_stack(tmp_path / 'source', dtype=np.uint8)
    image_source = source / 'img1.png'
    os.utime(image_source, (1234567890, 1234567890))
    if os.name != 'nt':
        image_source.chmod(0o600)
    files = [str(path) for path in sorted(source.iterdir())]
    window.output_manager.add_batch_aligned_stacks([{'path': str(source), 'files': files, 'name': 'source'}])
    destination = tmp_path / 'export'
    destination.mkdir()
    (destination / 'historical_name.png').write_bytes(b'keep')
    monkeypatch.setattr(module.FileDialog, 'getExistingDirectory', lambda *args, **kwargs: str(destination))
    window.label_manager.prepare_bgr_image = lambda *args, **kwargs: pytest.fail('Baked output annotated twice')
    manager = window.output_manager
    assert manager.export_records([manager.record_for_row(0), manager.record_for_row(1)])
    assert (destination / 'historical_name.png').read_bytes() == b'keep'
    assert _read_image_any(str(destination / 'historical_name_2.png'))[0, 0, 0] == 80
    copied = destination / 'source_aligned' / 'img1.png'
    assert copied.read_bytes() == image_source.read_bytes()
    assert copied.stat().st_mtime_ns == image_source.stat().st_mtime_ns
    if os.name != 'nt':
        assert stat.S_IMODE(copied.stat().st_mode) == 0o600
    assert window.output_list.count() == 2


@pytest.mark.parametrize('strip_exif', [False, True], ids=['copy', 'strip-exif'])
def test_export_all_preserves_saved_jpeg_when_no_rewrite_is_needed(qapp, tmp_path, monkeypatch, strip_exif):
    from PIL import Image
    from PyQt6.QtCore import QSettings
    from controllers.output_manager import FileDialog
    from utils import settings_store

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: settings)
    window = host(qapp)
    window.strip_exif_on_export = strip_exif
    settings_store.set_drag_export_format(window, '.jpg')
    source = tmp_path / 'source'
    source.mkdir()
    frame = source / 'frame.jpg'
    pixels = np.random.default_rng(552).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[270] = 'Aligned source description'
    Image.fromarray(pixels).save(frame, quality=72, exif=exif)
    window.output_manager.add_batch_aligned_stacks([{
        'path': str(source), 'files': [str(frame)], 'name': 'source',
    }])
    destination = tmp_path / 'export'
    destination.mkdir()
    monkeypatch.setattr(FileDialog, 'getExistingDirectory', lambda *_a, **_k: str(destination))

    window.output_manager.export_all_results()
    exported = destination / 'source_aligned' / frame.name
    if strip_exif:
        with Image.open(exported) as written:
            assert written.format == 'JPEG'
            assert not written.getexif()
    else:
        assert exported.read_bytes() == frame.read_bytes()


@pytest.mark.parametrize(('preference', 'suffix', 'encoding'), [
    (None, '.png', 'PNG'),
    ('.jpg', '.jpg', 'JPEG'),
    ('.png', '.png', 'PNG'),
    ('.webp', '.webp', 'WEBP'),
    ('.tif', '.tif', 'TIFF'),
])
def test_export_all_writes_persisted_format(qapp, tmp_path, monkeypatch, preference, suffix, encoding):
    from PIL import Image
    from PyQt6.QtCore import QSettings
    from controllers.output_manager import FileDialog
    from utils import settings_store

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: settings)
    if preference is not None:
        settings_store.set_drag_export_format(SimpleNamespace(), preference)
    window = host(qapp)
    settings_store.load_drag_export_format(window)
    image = np.full((16, 16, 3), 80, np.uint8)
    if preference is None:
        image = np.full((16, 16, 4), 2000, np.uint16)
    record = OutputRecord.create(image, 'result', kind='fusion')
    window.output_manager._insert_output(image, record.label, record)
    publish_aligned_stack(window, [image], filenames=['frame.png'], label='memory')
    source = make_stack(tmp_path / 'source', names=('img1.tif', 'img2.tif'), dtype=np.uint8)
    files = [str(path) for path in sorted(source.iterdir())]
    window.output_manager.add_batch_aligned_stacks([{'path': str(source), 'files': files, 'name': 'source'}])

    destination = tmp_path / 'export'
    destination.mkdir()
    existing_image = destination / f'result{suffix}'
    existing_image.write_bytes(b'keep')
    existing_folder = destination / 'source_aligned'
    existing_folder.mkdir()
    monkeypatch.setattr(FileDialog, 'getExistingDirectory', lambda *args, **kwargs: str(destination))

    window.output_manager.export_all_results()

    assert existing_image.read_bytes() == b'keep'
    assert list(existing_folder.iterdir()) == []
    rendered = destination / f'result_2{suffix}'
    memory_frame = destination / 'memory_aligned' / f'frame{suffix}'
    for path in (rendered, memory_frame):
        with Image.open(path) as written:
            assert written.format == encoding
            written.load()
    for original in sorted(source.iterdir()):
        path = destination / 'source_aligned_2' / original.name
        if preference is None:
            assert path.read_bytes() == original.read_bytes()
        else:
            with Image.open(path.with_suffix(suffix)) as written:
                assert written.format == encoding
                written.load()
    if preference is None:
        for path in (rendered, memory_frame):
            decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(decoded, image)


def test_gif_cancel_does_not_replace_previous_file(qapp, tmp_path, monkeypatch):
    from PIL import GifImagePlugin
    destination = tmp_path / 'existing.gif'
    destination.write_bytes(b'previous')
    worker = GifSaverWorker([np.zeros((8, 8, 3), np.uint8)], str(destination), .1, Labels(), 'registered')

    encode = GifImagePlugin.getdata
    def cancel_after_encoding(*args, **kwargs):
        data = encode(*args, **kwargs)
        worker.cancel()
        return data

    monkeypatch.setattr(GifImagePlugin, 'getdata', cancel_after_encoding)
    outcomes = []
    worker.finished_signal.connect(lambda ok, message: outcomes.append((ok, message)))
    worker.run()
    assert destination.read_bytes() == b'previous'
    assert outcomes == [(False, 'CANCELLED')]
    # The encoder's scratch may register a session; the test fixtures keep
    # that registry in this directory.
    from core import scratch_registry
    registry = scratch_registry.registry_directory()
    assert [path for path in tmp_path.iterdir() if path != registry] == [destination]


@pytest.fixture
def checked_export_stack(qapp, tmp_path, monkeypatch):
    from PIL import Image
    from controllers import export_manager
    from controllers.label_manager import LabelManager
    from utils.label_model import Label
    from utils.validators import LabelAdder, LabelConfig

    window = host(qapp)
    window.raw_images = tuple(np.full((12, 16, 3), value, np.uint8) for value in (20, 80, 140))
    window.image_filenames = ['a_page_001.tif', 'b.tif', 'c.tif']
    window.current_folder_path = str(tmp_path / 'source')
    window.excluded_frames = {1}
    window.label_manager = LabelManager(window)
    identities = window.label_manager.frame_ids('input')
    exifs = []
    for name in window.image_filenames:
        exif = Image.Exif()
        exif[271] = name
        exifs.append(exif.tobytes())
    window.image_source_exifs = exifs

    order = (1, 2, 0)
    window.registration_results = tuple(window.raw_images[i] for i in order)
    window.registration_frame_ids = [identities[i] for i in order]
    window.registration_filenames = [window.image_filenames[i] for i in order]
    record = OutputRecord.create(None, 'aligned', kind='aligned')
    record.aligned_frame_ids = tuple(window.registration_frame_ids)
    record.frame_exif = tuple(exifs[i] for i in order)
    monkeypatch.setattr(window.export_manager, '_registered_record', lambda: record)
    monkeypatch.setattr(window.export_manager, 'generate_default_filename', lambda: 'stack')

    for target in ('input', 'registered'):
        config = LabelConfig()
        config.target = target
        config.frame_ids = [identities[2]]
        window.label_manager.labels.add(Label(config))

    def mark(self, image, index, **kwargs):
        result = image.copy()
        result[:3, :3] = 255
        return result

    monkeypatch.setattr(LabelAdder, 'add_label_to_image', mark)
    errors = []
    monkeypatch.setattr(export_manager, '_show_saved_box_with_open_folder', lambda *a, **kw: None)
    monkeypatch.setattr(export_manager, 'show_error_box', lambda *a: errors.append(a[1:]))
    monkeypatch.setattr(export_manager, 'show_message_box', lambda *a: errors.append(a[1:]))
    yield window
    window.close()
    assert not errors


@pytest.fixture
def gif_export_settings(tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from utils import settings_store

    settings = QSettings(str(tmp_path / 'gif-settings.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, '_settings_singleton', settings)
    return settings


@pytest.mark.parametrize('cancel_in_picker', [False, True])
def test_gif_cancel_preserves_saved_options_and_image_folder(
        qapp, tmp_path, checked_export_stack, gif_export_settings, cancel_in_picker):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QDialogButtonBox
    from utils.file_dialogs import FileDialog, control_picker_context
    from utils.settings_store import LAST_IMAGE_SAVE_DIR_KEY

    settings = gif_export_settings
    settings.setValue('export/gif_duration_ms', 750)
    settings.setValue('export/gif_resolution', '1080p')
    settings.setValue(LAST_IMAGE_SAVE_DIR_KEY, str(tmp_path))
    settings.sync()
    original = {key: settings.value(key) for key in settings.allKeys()}
    seen = []

    def dismiss_picker():
        picker = qapp.activeModalWidget()
        seen.append(type(picker))
        buttons = picker.findChild(QDialogButtonBox)
        QTest.mouseClick(buttons.button(QDialogButtonBox.StandardButton.Cancel), Qt.MouseButton.LeftButton)

    def change_options():
        dialog = qapp.activeModalWidget()
        seen.append((dialog.get_duration(), dialog.get_resolution()))
        dialog.duration_spinbox.setValue(200)
        dialog.resolution_combo.setCurrentIndex(dialog.resolution_combo.findData('720p'))
        if cancel_in_picker:
            QTimer.singleShot(0, dismiss_picker)
        QTest.mouseClick(dialog.ok_button if cancel_in_picker else dialog.cancel_button,
                         Qt.MouseButton.LeftButton)

    QTimer.singleShot(0, change_options)
    manager = checked_export_stack.export_manager
    with control_picker_context():
        manager.save_as_gif('input')

    assert seen == ([(750, '1080p'), FileDialog] if cancel_in_picker else [(750, '1080p')])
    assert manager.gif_worker is None
    assert {key: settings.value(key) for key in settings.allKeys()} == original


def test_gif_dialog_falls_back_from_invalid_preferences(qapp, gif_export_settings):
    from dialogs.settings import DurationDialog

    settings = gif_export_settings
    settings.setValue('export/gif_duration_ms', 'invalid')
    settings.setValue('export/gif_resolution', 'custom')
    dialog = DurationDialog()
    assert (dialog.get_duration(), dialog.get_resolution()) == (500, 'original')
    assert settings.value('export/gif_duration_ms') == 'invalid'
    assert settings.value('export/gif_resolution') == 'custom'


@pytest.mark.parametrize(('target', 'values'), [('input', [20, 140]), ('registered', [140, 20])])
def test_gif_skips_unchecked_frames_and_keeps_frame_labels(
        qapp, tmp_path, monkeypatch, checked_export_stack, gif_export_settings, target, values):
    from PIL import Image, ImageSequence
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtTest import QTest
    from controllers import export_manager
    from dialogs.settings import DurationDialog
    from ui.context_help import resolve_help_target
    from utils import settings_store

    window = checked_export_stack
    window.raw_images = tuple(np.full((1002, 1601, 3), int(frame[0, 0, 0]), np.uint8)
                              for frame in window.raw_images)
    window.registration_results = tuple(window.raw_images[i] for i in (1, 2, 0))

    destination = tmp_path / 'checked.gif'
    remembered = []
    remember = settings_store.remember_image_save

    def remember_destination(path):
        remembered.append(path)
        remember(path)

    seen = []

    def accept_options():
        dialog = qapp.activeModalWidget()
        seen.append((dialog.get_duration(), dialog.get_resolution(),
                     resolve_help_target(dialog.resolution_combo)[1]))
        dialog.duration_spinbox.setValue(120)
        dialog.resolution_combo.setCurrentIndex(dialog.resolution_combo.findData('720p'))
        QTest.mouseClick(dialog.ok_button, Qt.MouseButton.LeftButton)

    monkeypatch.setattr(settings_store, 'remember_image_save', remember_destination)
    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName',
                        lambda *a: (str(destination.with_suffix('.png')), ''))
    QTimer.singleShot(0, accept_options)

    manager = checked_export_stack.export_manager
    manager.save_as_gif(target)
    worker = manager.gif_worker
    assert worker is not None
    if not worker.wait(5000):
        worker.cancel()
        worker.wait()
        pytest.fail('GIF export did not finish')
    qapp.processEvents()
    assert seen == [(500, 'original', 'gif_export')]
    assert remembered == [str(destination)]
    reopened = DurationDialog(window)
    assert (reopened.get_duration(), reopened.get_resolution()) == (120, '720p')
    with Image.open(destination) as saved:
        assert saved.size == (1280, 801)
        decoded = []
        for frame in ImageSequence.Iterator(saved):
            with frame.convert('RGB') as rgb:
                decoded.append((rgb.getpixel((8, 8))[0], rgb.getpixel((0, 0))[0], frame.info['duration']))
        assert decoded == [(value, 255 if value == 140 else value, 120) for value in values]


@pytest.mark.parametrize(('target', 'indices'), [('input', (0, 2)), ('registered', (2, 0))])
def test_multipage_tiff_skips_unchecked_frames_and_keeps_page_metadata(
        tmp_path, monkeypatch, checked_export_stack, target, indices):
    import tifffile
    from controllers import export_manager

    window = checked_export_stack
    destination = tmp_path / 'checked.tif'
    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName', lambda *a: (str(destination), ''))

    window.export_manager.save_stack_as_multipage_tiff(target)
    with tifffile.TiffFile(destination) as saved:
        assert len(saved.pages) == len(indices)
        for page, index in zip(saved.pages, indices):
            expected = window.raw_images[index].copy()
            if index == 2:
                expected[:3, :3] = 255
            np.testing.assert_array_equal(page.asarray(), expected)
            assert page.tags[271].value == window.image_filenames[index]


@pytest.mark.parametrize('target', ['input', 'registered'])
@pytest.mark.parametrize('ext', ['tif', 'gif', 'avi'])
def test_stack_exports_burn_macros_for_the_exported_source_frames(
        qapp, tmp_path, monkeypatch, gif_export_settings, target, ext):
    from PIL import Image, ImageSequence
    from PyQt6.QtCore import QTimer
    from controllers import export_manager
    from controllers.label_manager import LabelManager
    from core.stack_video_export import VideoExportOptions
    from utils import watermark

    window = host(qapp)
    shape = (800, 1408, 3) if ext == 'gif' else (150, 220, 3)
    window.raw_images = tuple(np.full(shape, level, np.uint8) for level in (40, 80, 120))
    window.image_filenames = ['20261203T133634.tif', '20261203T140302.tif', '20261203T141202.tif']
    exif = Image.Exif()
    exif[306] = '2026:11:27 08:00:00'
    window.image_source_exifs = [exif.tobytes(), b'', b'']
    window.excluded_frames = {1}
    window.label_manager = LabelManager(window)
    window.watermark_source_enabled = True
    window.watermark_text = '{filename} | {date_compact} {time_short} | {value}'
    window.watermark_font_family = 'Arial'
    window.watermark_size_percent = 12.0
    manager = window.export_manager
    if target == 'registered':
        order = (2, 1, 0)
        window.registration_results = tuple(window.raw_images[i] for i in order)
        window.registered_source_indices = order
        window.registration_filenames = [window.image_filenames[i] for i in order]
        record = OutputRecord.create(None, 'aligned', kind='aligned')
        identities = window.label_manager.frame_ids('input')
        record.aligned_frame_ids = tuple(identities[i] for i in order)
        record.annotations_baked = True
        watermark.set_record_config(record, watermark.normalize_config({
            'text': window.watermark_text, 'font_family': 'Arial', 'size_percent': 12.0,
        }))
        monkeypatch.setattr(manager, '_registered_record', lambda: record)

    destination = tmp_path / f'checked.{ext}'
    monkeypatch.setattr(manager, 'generate_default_filename', lambda: 'stack')
    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName', lambda *a: (str(destination), ''))
    monkeypatch.setattr(export_manager, '_show_saved_box_with_open_folder', lambda *a, **k: None)
    monkeypatch.setattr(export_manager, 'show_error_box', lambda _parent, *args: pytest.fail(str(args)))
    monkeypatch.setattr(export_manager, 'show_message_box', lambda _parent, *args: pytest.fail(str(args)))
    burned_text = {}
    burn = watermark.burn

    def observe(pixels, config, *, exif_meta=None, value=None, **kwargs):
        text = watermark.effective_text(watermark.normalize_config(config), exif_meta, value=value)
        burned_text[int(pixels[0, 0, 0])] = text
        return burn(pixels, config, exif_meta=exif_meta, value=value, **kwargs)

    monkeypatch.setattr(watermark, 'burn', observe)
    worker = None
    try:
        if ext == 'tif':
            manager.save_stack_as_multipage_tiff(target)
        elif ext == 'gif':
            def accept_gif_options():
                dialog = qapp.activeModalWidget()
                dialog.duration_spinbox.setValue(120)
                dialog.resolution_combo.setCurrentIndex(dialog.resolution_combo.findData('720p'))
                dialog.ok_button.click()

            QTimer.singleShot(0, accept_gif_options)
            manager.save_as_gif(target)
            worker = manager.gif_worker
        else:
            options = VideoExportOptions(container='avi')
            dialog = SimpleNamespace(exec=lambda: True, options=lambda: options)
            monkeypatch.setattr(export_manager, 'StackVideoExportDialog', lambda *a, **kw: dialog)
            manager.save_as_video(target)
            worker = manager.video_worker
        if worker is not None:
            assert worker.wait(5000), 'Stack export did not finish'
            qapp.processEvents()
        assert destination.stat().st_size > 0
        if ext == 'gif':
            with Image.open(destination) as saved:
                assert saved.size == (1280, 727)
                frames = [(frame.convert('RGB').getpixel((0, 0))[0], frame.info['duration'])
                          for frame in ImageSequence.Iterator(saved)]
            assert frames == ([(40, 120), (120, 120)] if target == 'input' else [(120, 120), (40, 120)])
        first, last = ('1', '3') if target == 'input' else ('3', '1')
        assert burned_text == {
            40: f'20261203T133634.tif | 20261127 13:36 | {first}',
            120: f'20261203T141202.tif | 20261203 14:12 | {last}',
        }
    finally:
        if worker is not None and worker.isRunning():
            worker.cancel()
            worker.wait()
        window.close()


def test_input_tiff_proposes_a_name_from_the_exported_pages(tmp_path, monkeypatch, checked_export_stack):
    from pathlib import Path

    from controllers import export_manager

    window = checked_export_stack
    manager = window.export_manager
    generate_filename = export_manager.ExportManager.generate_default_filename.__get__(manager)
    monkeypatch.setattr(manager, "generate_default_filename", generate_filename)
    window.output_filename_template = "[FIRST_FILE]_[LAST_FILE]_[FRAMES]_[WIDTH]x[HEIGHT].png"
    proposed = []

    def choose(_parent, _title, suggestion, _filters):
        proposed.append(Path(suggestion).name)
        return "", ""

    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName', choose)
    manager.save_stack_as_multipage_tiff('input')
    assert proposed == ["a_page_001_c_2_16x12.tif"]


@pytest.mark.parametrize(('encoding', 'suffix', 'last_stem'), [
    ('PNG', '.png', 'c'),
    ('TIFF', '.tiff', 'frame_0003'),
])
def test_processed_input_stack_skips_unchecked_frames_and_keeps_names_and_metadata(
        tmp_path, monkeypatch, checked_export_stack, encoding, suffix, last_stem):
    from PIL import Image
    from controllers import export_manager

    window = checked_export_stack
    original_names = tuple(window.image_filenames)
    if encoding == 'TIFF':
        # A frame without a filename keeps its original number after filtering.
        window.image_filenames[2] = ''
    monkeypatch.setattr(export_manager.FileDialog, 'getExistingDirectory', lambda *a: str(tmp_path))

    def choose_encoding(_window, _title, _text, options, default_index, _editable):
        assert options[default_index] == 'PNG'
        return encoding, True

    monkeypatch.setattr(export_manager.QInputDialog, 'getItem', choose_encoding)
    window.export_manager.save_processed_input_stack()
    files = sorted((tmp_path / 'source_processed').iterdir())
    assert [file.name for file in files] == ['a_page_001' + suffix, last_stem + suffix]
    for file, index in zip(files, (0, 2)):
        expected = window.raw_images[index].copy()
        if index == 2 and encoding == 'PNG':
            expected[:3, :3] = 255
        np.testing.assert_array_equal(_read_image_any(str(file)), expected)
        with Image.open(file) as saved:
            assert saved.format == encoding
            assert saved.getexif()[271] == original_names[index]


@pytest.mark.parametrize(('method', 'args', 'action', 'destination'), [
    ('save_as_gif', ('registered',), 'action_save_gif', 'stack.gif'),
    ('save_stack_as_multipage_tiff', ('input',), 'action_save_multipage_tiff', 'stack.tif'),
    ('save_processed_input_stack', (), 'action_save_folder', 'source_processed/old.png'),
])
def test_all_unchecked_preserves_existing_stack_export(
        tmp_path, monkeypatch, checked_export_stack, method, args, action, destination):
    from controllers import export_manager
    from locales import trans

    window = checked_export_stack
    window.excluded_frames = {0, 1, 2}
    path = tmp_path / destination
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b'previous export')
    warnings = []
    monkeypatch.setattr(export_manager, 'show_warning_box', lambda _w, *args: warnings.append(args))

    def unexpected_dialog(*args):
        pytest.fail('An empty selection opened an export dialog')

    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName', unexpected_dialog)
    monkeypatch.setattr(export_manager.FileDialog, 'getExistingDirectory', unexpected_dialog)
    monkeypatch.setattr(export_manager, 'DurationDialog', unexpected_dialog)
    before = set(tmp_path.rglob('*'))

    getattr(window.export_manager, method)(*args)

    assert warnings == [(trans.t(action), trans.t('video_export_no_frames'))]
    assert path.read_bytes() == b'previous export'
    assert set(tmp_path.rglob('*')) == before


def test_batch_cancellation_keeps_controls_until_worker_finishes(qapp):
    from controllers.batch_manager import BatchManager
    window = host(qapp)
    manager = BatchManager(window)
    calls = []
    manager._worker = SimpleNamespace(cancel=lambda: calls.append('cancel'))
    manager._restore_controls = lambda: calls.append('restore')
    manager._cancel_running_batch()
    assert calls == ['cancel']


def test_unknown_export_extension_is_not_silently_reencoded():
    with pytest.raises(ValueError):
        ExportManager(None).normalize_export_path('image.xyz')


@pytest.mark.parametrize('suffix', ['.jpeg', '.jpe', '.jfif', '.JPEG', '.PNG'])
def test_export_preserves_confirmed_filename_and_writes_that_file(tmp_path, suffix):
    destination = tmp_path / ('image' + suffix)
    destination.write_bytes(b'old contents')
    other = tmp_path / ('image.jpg' if suffix.lower() != '.png' else 'other.png')
    other.write_bytes(b'untouched')

    path = ExportManager(None).normalize_export_path(str(destination))
    assert path == str(destination)
    assert imwrite_auto(path, np.zeros((8, 8, 3), np.uint8))
    assert cv2.imdecode(np.frombuffer(destination.read_bytes(), np.uint8), cv2.IMREAD_COLOR) is not None
    assert other.read_bytes() == b'untouched'


def test_source_paths_cannot_be_export_targets(qapp, tmp_path):
    window = host(qapp)
    source = make_stack(tmp_path / 'source')
    path = source / 'img1.png'
    original = path.read_bytes()
    window.image_source_paths = [str(path)]
    with pytest.raises(ValueError):
        window.export_manager.normalize_export_path(str(path))
    assert path.read_bytes() == original


def test_export_protects_a_hard_link_to_a_saved_record_source(tmp_path):
    source = tmp_path / 'input.png'
    source.write_bytes(b'original image')
    alias = tmp_path / 'alias.png'
    try:
        os.link(source, alias)
    except OSError as exc:
        pytest.skip(f'Hard links unavailable: {exc}')
    duplicate = str(tmp_path / 'current.png')
    window = SimpleNamespace(image_source_paths=[duplicate],
                             image_loader=SimpleNamespace(image_paths=[duplicate]))
    with pytest.raises(ValueError):
        ExportManager(window)._safe_export_path(str(alias), [source])
    assert source.read_bytes() == b'original image'


def test_failed_cache_write_keeps_previous_complete_cache(qapp, tmp_path, monkeypatch):
    from utils import align_cache
    source = make_stack(tmp_path / 'source')
    frames = [np.full((8, 8, 3), 45, np.uint8)] * 2
    names = ['img1.png', 'img2.png']
    align_cache.save_aligned(str(source), names, frames, ("homography",), 1024)
    monkeypatch.setattr(align_cache, 'imwrite_auto', lambda *args, **kwargs: False)
    align_cache.save_aligned(str(source), names, frames, ("ecc",), 1024)
    assert align_cache.load_aligned(str(source), names, ("homography",), 1024) is not None
    assert align_cache.load_aligned(str(source), names, ("ecc",), 1024) is None
    assert not list(Path(align_cache.cache_dir()).glob('.pending-*'))
    assert not (source / '.openfocus_cache').exists()


def test_batch_scale_scope_and_downsample_calibration(qapp):
    worker = BatchWorker([], 'custom', '', {
        'load_scale_factor': .5,
        'scale_bar': {'manual_px_um': .4, 'target': 'registered',
                      'font_size': 19, 'custom_x': .3, 'custom_y': .8}})
    assert worker._stack_scale_cfg('output') is None
    cfg = worker._stack_scale_cfg('registered')
    assert cfg['px_um'] == .8 and cfg['font_size'] == 19
    assert (cfg['custom_x'], cfg['custom_y']) == (.3, .8)


def test_cancelled_loader_never_publishes_decoded_frames(qapp, tmp_path):
    from core.workers import StackLoadWorker
    source = make_stack(tmp_path / 'source')
    worker = StackLoadWorker(ImageStackLoader(), folder=str(source))
    results = []
    worker.finished_load.connect(lambda *args: results.append(args))
    worker.request_cancel()
    worker.run()
    assert results == [(False, 'CANCELLED', [], [])]


def test_export_annotation_edits_and_undo_restore_saved_state(qapp, tmp_path, monkeypatch):
    from controllers.label_manager import LabelManager
    from utils.label_model import Label
    import controllers.output_manager as module

    window = host(qapp)
    window.label_manager = LabelManager(window)
    record = OutputRecord.create(np.full((64, 96, 3), 90, np.uint8), 'result', kind='compare')
    item = window.output_manager._insert_output(record.image, record.label, record)
    label = Label.from_dict({'target': 'output', 'output_id': record.output_id,
                             'format': 'A', 'font_size': 12, 'x_location': 5,
                             'y_location': 24, 'enabled': True})
    window.label_manager.labels.add(label)
    monkeypatch.setattr(module.FileDialog, 'getSaveFileName',
                        lambda *args, **kwargs: (str(tmp_path / 'result.png'), 'PNG Files (*.png)'))
    window.output_manager.save_output_image_as(item)
    assert (tmp_path / 'result.png').exists()
    saved_bytes = (tmp_path / 'result.png').read_bytes()
    assert record.exported and not record.changed_since_export and not record.protected

    label.config.format = 'B'
    window.output_manager.refresh_annotation_export_state()
    assert record.changed_since_export and record.protected
    label.config.format = 'A'
    window.output_manager.refresh_annotation_export_state()
    assert not record.changed_since_export and not record.protected

    window.label_manager.labels.add(Label.from_dict({
        'target': 'output', 'output_id': 'unrelated-output', 'format': 'Other'}))
    window.output_manager.refresh_annotation_export_state()
    assert not record.changed_since_export

    record.scale_bar_config = {'px_um': .5, 'position': 'bottom-right', 'color': 'white'}
    window.output_manager.refresh_annotation_export_state()
    assert record.changed_since_export and record.protected
    record.scale_bar_config = None
    window.output_manager.refresh_annotation_export_state()
    assert not record.changed_since_export and not record.protected
    assert (tmp_path / 'result.png').read_bytes() == saved_bytes


def test_baked_output_stays_saved_when_workspace_annotations_change(qapp, tmp_path, monkeypatch):
    from controllers.label_manager import LabelManager
    from utils.label_model import Label
    import controllers.output_manager as module
    window = host(qapp)
    window.label_manager = LabelManager(window)
    record = OutputRecord.create(np.full((16, 16, 3), 80, np.uint8), 'batch', kind='batch', exported=True)
    record.annotations_baked = True
    item = window.output_manager._insert_output(record.image, record.label, record)
    monkeypatch.setattr(module.FileDialog, 'getSaveFileName',
                        lambda *args, **kwargs: (str(tmp_path / 'batch.png'), 'PNG Files (*.png)'))
    window.output_manager.save_output_image_as(item)
    window.label_manager.labels.add(Label.from_dict({'target': 'output', 'format': 'New'}))
    record.scale_bar_config = {'px_um': 2}
    window.output_manager.refresh_annotation_export_state()
    assert record.exported and not record.changed_since_export
    np.testing.assert_array_equal(_read_image_any(str(tmp_path / 'batch.png')), record.image)


@pytest.mark.parametrize('reverse', [False, True])
def test_grouped_batch_registers_each_round_without_loading_stack(qapp, tmp_path, monkeypatch, reverse):
    import core.grouped_fusion as grouped
    import core.workers as workers

    source = make_stack(tmp_path / 'stack', ('img10.png', 'img2.png', 'img1.png'), np.uint8)
    registered = []
    stages = []

    class Registration:
        def __init__(self, **kwargs):
            pass

        def process(self, images, **kwargs):
            assert not kwargs['should_cancel']()
            registered.append(len(images))
            return images

    def grouped_fuse(paths, size, overlap, fuse_group, **kwargs):
        expected = ['img1.png', 'img2.png', 'img10.png']
        assert [Path(path).name for path in paths] == (expected[::-1] if reverse else expected)
        assert (size, overlap) == (3, 1)
        image = np.full((12, 16, 3), 50, np.uint8)
        first = fuse_group([image, image])
        result = fuse_group([first, first])
        kwargs['progress'](2, 1, 1)
        return result

    monkeypatch.setattr(workers, 'ImageRegistration', Registration)
    monkeypatch.setattr(grouped, 'grouped_fuse', grouped_fuse)
    monkeypatch.setattr(ImageStackLoader, 'load_from_folder', lambda *a, **kw: pytest.fail('preloaded stack'))
    def fuse_whole(self, fusion, method, images, params):
        assert not fusion.tile_enabled
        return images[0]
    monkeypatch.setattr(BatchWorker, '_fuse_one_stack', fuse_whole)
    settings = {'format': 'png', 'fusion_method': 'openfocus_a', 'alignment': 'openfocus',
                'save_aligned': False, 'group_size': 3, 'group_overlap': 1,
                'runtime_settings': {'sort_mode': 'desc' if reverse else 'asc',
                                     'tile_enabled': True, 'tile_threshold': 8}}
    worker = BatchWorker([str(source)], 'custom', str(tmp_path / 'out'), settings, use_gpu=False)
    result = {}
    worker.progress_updated.connect(lambda done, total, text: stages.append(text))
    worker.finished.connect(result.update)
    worker.run()
    assert result['counts']['success'] == 1
    assert registered == [2, 2]
    assert result['aligned_stacks'] == []
    assert len(result['outputs']) == 1
    assert any('2' in text and '1 / 1' in text for text in stages)


def test_grouped_batch_real_registration_keeps_singleton_coordinates(qapp, tmp_path):
    source = tmp_path / 'registered'
    source.mkdir()
    y, x = np.indices((64, 68))
    frame = np.stack([x, y, x + y], axis=-1).astype(np.uint16) * 257
    for index in range(5):
        assert cv2.imwrite(str(source / f'{index}.png'), frame)
    settings = {'format': 'png', 'fusion_method': 'openfocus_a', 'alignment': 'openfocus',
                'group_size': 2, 'group_overlap': 0}
    worker = BatchWorker([str(source)], 'custom', str(tmp_path / 'out'), settings, use_gpu=False)
    result = {}
    worker.finished.connect(result.update)
    worker.run()
    assert result['counts']['success'] == 1
    saved = cv2.imread(result['outputs'][0], cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(saved, frame)


def test_grouped_batch_rejects_split_and_aligned_export(qapp, tmp_path):
    settings = {'fusion_method': 'openfocus_a', 'group_size': 2, 'group_overlap': 0,
                'save_aligned': True}
    worker = BatchWorker([], 'custom', str(tmp_path), settings, import_mode='single_folder')
    errors = []
    worker.error.connect(errors.append)
    worker.run()
    assert errors and 'split mode' in errors[0]

    source = make_stack(tmp_path / 'stack', dtype=np.uint8)
    worker = BatchWorker([str(source)], 'custom', str(tmp_path / 'out'), settings)
    result = {}
    worker.finished.connect(result.update)
    worker.run()
    assert result['counts']['failed'] == 1
    assert 'aligned' in result['failed'][0]


def test_batch_thumbnail_decodes_only_first_readable_image(qapp, tmp_path, monkeypatch):
    import core.image_loader as loader
    import core.source_frames as source_frames
    from core.workers import BatchImportWorker

    source = make_stack(tmp_path / 'stack', ('img1.png', 'img2.png', 'img3.png'), np.uint8)
    decoded = []
    original_scan = source_frames.scan_source
    original_decode = loader.decode_image
    def scan(path, *args, **kwargs):
        decoded.append(Path(path).name)
        return original_scan(path, *args, **kwargs)
    def decode(path):
        decoded.append(Path(path).name)
        return original_decode(path)
    monkeypatch.setattr(source_frames, 'scan_source', scan)
    monkeypatch.setattr(loader, 'decode_image', decode)
    monkeypatch.setattr(ImageStackLoader, 'load_from_folder', lambda *a, **kw: pytest.fail('preloaded stack'))
    worker = BatchImportWorker('thumbnails', folder_paths=[str(source)])
    results = []
    worker.folders_loaded.connect(results.extend)
    worker.run()
    assert decoded == ['img1.png']
    assert results[0][0] == str(source) and results[0][1] is not None


def test_grouped_batch_cancellation_is_reported(qapp, tmp_path, monkeypatch):
    import core.grouped_fusion as grouped
    import core.workers as workers
    from core.registration import RegistrationCancelled

    source = make_stack(tmp_path / 'stack', dtype=np.uint8)
    class Registration:
        def __init__(self, **kwargs):
            pass
        def process(self, images, **kwargs):
            worker.cancel()
            assert kwargs['should_cancel']()
            raise RegistrationCancelled()
    def cancel_during_group(paths, size, overlap, fuse_group, **kwargs):
        assert not kwargs['should_cancel']()
        image = np.full((12, 16, 3), 50, np.uint8)
        return fuse_group([image, image])
    monkeypatch.setattr(workers, 'ImageRegistration', Registration)
    monkeypatch.setattr(grouped, 'grouped_fuse', cancel_during_group)
    settings = {'fusion_method': 'openfocus_a', 'alignment': 'openfocus',
                'group_size': 2, 'group_overlap': 0}
    worker = BatchWorker([str(source)], 'custom', str(tmp_path / 'out'), settings)
    result = {}
    worker.finished.connect(result.update)
    worker.run()
    assert result['cancelled'] and result['counts']['cancelled'] == 1
    assert not result['outputs']


@pytest.mark.parametrize('keep_history', [False, True])
def test_stack_change_discards_draft_and_preserves_only_history(qapp, monkeypatch, keep_history):
    from PyQt6.QtGui import QAction
    from controllers.transform_manager import TransformManager
    import controllers.export_manager as exporter

    window = host(qapp)
    window.lbl_result_img = QLabel(window)
    window.lbl_result_img.set_roi_rect = lambda _rect: None
    window.add_label_action = QAction(window)
    window.resize_action = QAction(window)
    full = np.full((12, 16, 3), 40000, np.uint16)
    if keep_history:
        record = OutputRecord.create(full, 'full')
        window.output_manager._insert_output(full, record.label, record)
    draft = np.full((6, 8, 3), 1000, np.uint16)
    window.fusion_result = draft
    window._wipe_preview_record = OutputRecord.create(draft, 'draft')

    TransformManager(window).invalidate_processing_results(clear_output_view=True, preserve_outputs=True)

    assert window._wipe_preview_record is None
    assert window.fusion_result is (full if keep_history else None)
    assert window.output_list.count() == int(keep_history)
    if not keep_history:
        warnings = []
        monkeypatch.setattr(exporter, 'show_warning_box', lambda *args: warnings.append(args))
        monkeypatch.setattr(exporter.FileDialog, 'getSaveFileName',
                            lambda *args: pytest.fail('offered to export a discarded preview'))
        window.export_manager.save_result()
        assert len(warnings) == 1


def test_aligned_history_remains_navigable_after_stack_change(qapp):
    from PyQt6.QtGui import QAction
    from controllers.label_manager import LabelManager
    from controllers.transform_manager import TransformManager
    from utils.image_utils import to_display_uint8

    window = host(qapp)
    window.lbl_result_img = MagnifierLabel(parent=window)
    window.lbl_result_img.resize(16, 12)
    window.lbl_result_img.set_roi_rect = lambda _rect: None
    window.add_label_action = QAction(window)
    window.resize_action = QAction(window)
    window.label_manager = LabelManager(window)
    frames = tuple(np.full((12, 16, 3), value, np.uint16) for value in (1000, 60000))
    record = OutputRecord.create(None, 'aligned', kind='aligned')
    record.aligned_frames = frames
    record.aligned_names = ('first.tif', 'second.tif')
    item = window.output_manager._insert_output(None, record.label, record)
    window.result_slider.valueChanged.connect(window.output_manager.show_registration_result)

    TransformManager(window).invalidate_processing_results(clear_output_view=True, preserve_outputs=True)
    assert not window.result_slider.isEnabled()
    window.output_manager.display_output_image_in_result_view(item)

    assert window.result_slider.isEnabled()
    window.result_slider.setValue(1)
    from PyQt6.QtTest import QTest
    import time
    deadline = time.monotonic() + 10
    while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window.current_result_index == 1
    assert window.lbl_result_info.text() == '2 / 2'
    color = window.lbl_result_img.pixmap().toImage().pixelColor(0, 0)
    expected = int(to_display_uint8(frames[1])[0, 0, 0])
    assert color.red() == color.green() == color.blue() == expected


def test_aligned_slider_resolves_lazy_frames_without_popup_and_discards_old_frame(qapp):
    import threading
    import time
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from controllers.label_manager import LabelManager
    from core.source_frames import ProcessedFrame

    window = host(qapp)
    window.lbl_result_img = MagnifierLabel(parent=window)
    window.lbl_result_img.resize(16, 12)
    window.label_manager = LabelManager(window)
    entered, release = threading.Event(), threading.Event()
    pixels = np.full((12, 16, 3), 30, np.uint8)

    def slow(image):
        entered.set()
        release.wait(5)
        return image

    first = ProcessedFrame(pixels, slow, pixels.shape, pixels.dtype)
    second_pixels = np.full_like(pixels, 210)
    second = ProcessedFrame(second_pixels, lambda image: image, pixels.shape, pixels.dtype)
    window.registration_results = [first, second]
    window.result_slider.setRange(0, 1)
    window.result_slider.valueChanged.connect(window.output_manager.show_registration_result)
    before = set(QApplication.topLevelWidgets())
    try:
        window.output_manager.show_registration_result(0)
        assert entered.wait(5)
        window.result_slider.setValue(1)
        qapp.processEvents()
        assert window.lbl_result_info.text() == '2 / 2'
        assert not any(widget.isVisible() for widget in set(QApplication.topLevelWidgets()) - before)
        release.set()
        deadline = time.monotonic() + 10
        while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        assert window.output_manager._registration_preview_worker is None
        assert window.lbl_result_img.pixmap().toImage().pixelColor(0, 0).red() == 210
    finally:
        release.set()
        worker = window.output_manager._registration_preview_worker
        if worker is not None:
            worker.wait(10000)
        window.output_manager.cancel_registration_preview()
        window.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize('invalidate', ['source', 'shutdown'])
def test_aligned_preview_cannot_publish_after_invalidation(qapp, invalidate):
    import threading
    import time
    from PyQt6.QtTest import QTest
    from controllers.label_manager import LabelManager
    from core.source_frames import ProcessedFrame

    window = host(qapp)
    window.lbl_result_img = MagnifierLabel(parent=window)
    window.lbl_result_img.resize(16, 12)
    window.label_manager = LabelManager(window)
    entered, release = threading.Event(), threading.Event()
    pixels = np.full((12, 16, 3), 30, np.uint8)

    def slow(image):
        entered.set()
        release.wait(5)
        return image

    window.registration_results = [ProcessedFrame(pixels, slow, pixels.shape, pixels.dtype)]
    try:
        window.output_manager.show_registration_result(0)
        assert entered.wait(5)
        if invalidate == 'source':
            window.registration_results = [np.full_like(pixels, 200)]
        else:
            window._shutting_down = True
            assert window.output_manager.cancel_registration_preview()
        release.set()
        deadline = time.monotonic() + 10
        while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        assert window.output_manager._registration_preview_worker is None
        assert window.lbl_result_img.pixmap() is None or window.lbl_result_img.pixmap().isNull()
    finally:
        release.set()
        worker = window.output_manager._registration_preview_worker
        if worker is not None:
            worker.wait(10000)
        window.output_manager.cancel_registration_preview()
        window.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize('running', [False, True])
def test_stack_reset_releases_completed_sources_and_keeps_inflight_sources(qapp, running):
    import gc
    import weakref
    from PyQt6.QtGui import QAction
    from controllers.transform_manager import TransformManager
    from core.render_context import build_render_context

    window = host(qapp)
    window.lbl_result_img = QLabel(window)
    window.lbl_result_img.set_roi_rect = lambda _rect: None
    window.add_label_action = QAction(window)
    window.resize_action = QAction(window)

    def completed_source():
        source = np.full((12, 16, 3), 40000, np.uint16)
        result = np.full_like(source, 1000)
        window.last_render_context = build_render_context([source], result)
        window.render_manager = SimpleNamespace(
            worker=object() if running else None,
            _render_context={'source': [source]})
        return weakref.ref(source)

    captured = completed_source()
    TransformManager(window).invalidate_processing_results(clear_output_view=True)
    gc.collect()

    assert (captured() is not None) is running


def test_retouch_child_keeps_original_sources_after_replacement_and_parent_removal(qapp):
    from PyQt6.QtGui import QAction
    from controllers.label_manager import LabelManager
    from controllers.transform_manager import TransformManager
    from core.render_context import build_render_context
    from utils.retouch import RetouchDocument

    window = host(qapp)
    window.lbl_result_img = QLabel(window)
    window.lbl_result_img.set_display_pixmap = window.lbl_result_img.setPixmap
    window.lbl_result_img.set_roi_rect = lambda _rect: None
    window.add_label_action = QAction(window)
    window.resize_action = QAction(window)
    window.label_manager = LabelManager(window)
    source = np.full((12, 16, 3), 40000, np.uint16)
    fused = np.full_like(source, 1000)
    context = build_render_context([source], fused, filenames=['original.tif'])
    base = OutputRecord.create(fused, 'stack', context=context)
    parent = window.output_manager._insert_output(fused, base.label, base)
    child = window.output_manager.add_retouched_output(base, np.full_like(source, 2000))
    window.output_manager._remove_row(window.output_list.row(parent))
    window.raw_images = [np.full_like(source, 60000)]

    TransformManager(window).invalidate_processing_results(clear_output_view=True, preserve_outputs=True)

    assert window.output_manager.stacked_source(child) is None
    assert child.retouchable
    document = RetouchDocument(child.image, child.context)
    document.diameter = 4
    document.hardness = 1.0
    assert document.begin_stroke(8, 6)
    assert document.end_stroke() == 'committed'
    np.testing.assert_array_equal(document.working[6, 8], source[6, 8])
    assert int(child.image[6, 8, 0]) == 2000


def test_registered_preview_applies_warp_and_crop_without_resolving_original(monkeypatch):
    from core.aligned_previews import registered_preview
    from core.registration import PerspectiveWarp
    from core.source_frames import ProcessedFrame, crop_frame, process_frame

    source = np.zeros((64, 64, 3), np.uint8)
    source[18:28, 22:32] = (40, 120, 220)
    matrix = np.array([[1., 0., 7.], [0., 1., -3.], [0., 0., 1.]])
    warped = process_frame(source, PerspectiveWarp(None, tuple(matrix.flat), 'float64', (64, 64)))
    cropped = crop_frame(warped, 8, 4, 48, 52)
    monkeypatch.setattr(ProcessedFrame, 'full_resolution',
                        lambda *args, **kwargs: pytest.fail('resolved original pixels'))
    actual, is_display = registered_preview(cropped)
    expected = cv2.warpPerspective(source, matrix, (64, 64), flags=cv2.INTER_LINEAR)[4:56, 8:56]
    assert not is_display
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, source[4:56, 8:56])


def test_aligned_previews_remain_responsive_during_heavy_render_and_bounded(qapp, monkeypatch):
    import threading
    import time
    from PyQt6.QtTest import QTest
    from controllers.label_manager import LabelManager
    from core.registration import PerspectiveWarp
    from core.resource_policy import heavy_job
    from core.source_frames import process_frame
    monkeypatch.setattr('controllers.output_manager._REGISTRATION_PREVIEW_BYTES', 1200)

    window = host(qapp)
    window.lbl_result_img = MagnifierLabel(parent=window)
    window.lbl_result_img.resize(16, 12)
    window.label_manager = LabelManager(window)
    matrix = tuple(np.eye(3).flat)
    frames = tuple(process_frame(np.full((12, 16, 3), value, np.uint8),
                                 PerspectiveWarp(None, matrix, 'float64', (16, 12)))
                   for value in (30, 100, 210))
    record = OutputRecord.create(None, 'aligned', kind='aligned')
    record.aligned_frames, record.aligned_names = frames, ('a', 'b', 'c')
    item = window.output_manager._insert_output(None, record.label, record)
    entered, release = threading.Event(), threading.Event()

    def hold_render():
        with heavy_job():
            entered.set()
            release.wait(10)

    thread = threading.Thread(target=hold_render)
    thread.start()
    try:
        assert entered.wait(5)
        window.output_manager.display_output_image_in_result_view(item)
        deadline = time.monotonic() + 5
        while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        assert window.output_manager._registration_preview_worker is None
        assert len(window.output_manager._registration_previews) == 2
        assert window.output_manager._registration_preview_bytes <= 1200
        window.output_manager.show_registration_result(2)
        assert window.lbl_result_info.text() == '3 / 3'
        assert window.lbl_result_img._base_pixmap.toImage().pixelColor(0, 0).red() == 210
        assert window.output_manager._registration_preview_worker is None
        window.output_manager._remove_row(window.output_list.row(item))
        assert not window.output_manager._registration_previews
        assert window.output_manager._registration_preview_bytes == 0
    finally:
        release.set()
        thread.join(10)
        window.output_manager.clear_registration_previews()
        window.deleteLater()
        qapp.processEvents()


def test_aligned_cached_preview_rejects_changed_source(qapp, tmp_path, monkeypatch):
    import time
    from PyQt6.QtTest import QTest
    from controllers.label_manager import LabelManager
    from core.source_frames import scan_source

    path = tmp_path / 'frame.png'
    assert cv2.imwrite(str(path), np.full((12, 16, 3), 80, np.uint8))
    frame = scan_source(str(path))[0]
    window = host(qapp)
    window.lbl_result_img = MagnifierLabel(parent=window)
    window.lbl_result_img.resize(16, 12)
    window.label_manager = LabelManager(window)
    record = OutputRecord.create(None, 'aligned', kind='aligned')
    record.aligned_frames, record.aligned_names = (frame,), ('frame.png',)
    item = window.output_manager._insert_output(None, record.label, record)
    errors = []
    monkeypatch.setattr(window.output_manager, '_registration_display_error', errors.append)
    window.output_manager.display_output_image_in_result_view(item)
    deadline = time.monotonic() + 5
    while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window.lbl_result_img._base_pixmap is not None
    with path.open('ab') as stream:
        stream.write(b'changed')
    window.output_manager.show_registration_result(0)
    assert errors and isinstance(errors[0], OSError)
    assert window.lbl_result_img._base_pixmap is None
    assert not window.output_manager._registration_previews
    window.output_manager.clear_registration_previews()
    window.deleteLater()
    qapp.processEvents()



def test_aligned_output_switch_rejects_late_other_record(qapp):
    import threading
    import time
    from PyQt6.QtTest import QTest
    from controllers.label_manager import LabelManager
    from core.source_frames import ProcessedFrame

    window = host(qapp)
    window.lbl_result_img = MagnifierLabel(parent=window)
    window.lbl_result_img.resize(16, 12)
    window.label_manager = LabelManager(window)
    entered, release = threading.Event(), threading.Event()
    old_pixels = np.full((12, 16, 3), 30, np.uint8)

    def slow(image):
        entered.set()
        release.wait(5)
        return image

    first = OutputRecord.create(None, 'first', kind='aligned')
    first.aligned_frames = (ProcessedFrame(old_pixels, slow, old_pixels.shape, old_pixels.dtype),)
    first.aligned_names, first.aligned_frame_ids = ('old',), ('old-id',)
    old_item = window.output_manager._insert_output(None, first.label, first)
    window.output_manager.display_output_image_in_result_view(old_item)
    try:
        assert entered.wait(5)
        second = OutputRecord.create(None, 'second', kind='aligned')
        second.aligned_frames = (np.full_like(old_pixels, 220),)
        second.aligned_names, second.aligned_frame_ids = ('new',), ('new-id',)
        new_item = window.output_manager._insert_output(None, second.label, second)
        window.output_manager.display_output_image_in_result_view(new_item)
        release.set()
        deadline = time.monotonic() + 10
        while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        assert window.registration_frame_ids == ['new-id']
        assert window.lbl_result_img._base_pixmap.toImage().pixelColor(0, 0).red() == 220
        window.output_list.setCurrentItem(old_item)
        window.output_manager.display_output_image_in_result_view(old_item)
        deadline = time.monotonic() + 10
        while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        assert window.registration_frame_ids == ['old-id']
        assert window.lbl_result_img._base_pixmap.toImage().pixelColor(0, 0).red() == 30
    finally:
        release.set()
        window.output_manager.clear_registration_previews()
        worker = window.output_manager._registration_preview_worker
        if worker is not None:
            worker.wait(10000)
        window.deleteLater()
        qapp.processEvents()


def test_aligned_tooltip_preserves_result_provenance_after_source_changes(qapp, monkeypatch):
    from locales import trans
    from core.algorithms import get_registration

    window = host(qapp)
    window.registration_frame_ids = ['old-a', 'old-b']
    window.registered_source_indices = [1, 3]
    frames = [np.zeros((24, 36, 3), np.uint16), np.zeros((24, 36, 3), np.uint16)]
    monkeypatch.setattr(window.output_manager, '_queue_stack_thumbnail', lambda *args: None)
    publish_aligned_stack(window, frames, filenames=('a.tif', 'b.tif'), icc_profile=b'',
                          source_frames=frames, source_indices=(1, 3), source_revision=4,
                          alignment_options=('ecc',))
    item = window.output_list.item(0)
    record = window.output_manager.record_for_item(item)
    window.registration_frame_ids = ['new']
    window.registered_source_indices = [0]
    window.image_filenames = ['new.tif']
    window.output_manager._refresh_output_tooltip(0)
    tooltip = item.toolTip()
    assert trans.t('output_aligned_stack').format(n=2) in tooltip
    assert trans.t('status_res_fmt').format(36, 24) in tooltip
    assert trans.t(get_registration('ecc').label_key) in tooltip
    assert record.aligned_frame_ids == ('old-a', 'old-b')
    assert record.aligned_source_indices == (1, 3)


def test_fused_tooltip_keeps_render_details_after_export(qapp):
    from locales import trans

    window = host(qapp)
    pixels = np.zeros((21, 34, 3), np.uint8)
    record = OutputRecord.create(pixels, 'result')
    record.tooltip_details = ('method: example', 'time: 1.2s')
    item = window.output_manager._insert_output(pixels, record.label, record)
    window.output_manager.mark_exported(window.output_list.row(item), 'saved.tif')
    assert trans.t('status_res_fmt').format(34, 21) in item.toolTip()
    assert 'method: example' in item.toolTip()
    assert 'time: 1.2s' in item.toolTip()
    assert 'saved.tif' in item.toolTip()


def test_aligned_zoom_preserves_original_geometry_and_refines_selected_frame(qapp):
    import time
    from PyQt6.QtTest import QTest
    from controllers.label_manager import LabelManager

    window = host(qapp)
    view = MagnifierLabel(parent=window)
    view.resize(160, 120)
    window.lbl_result_img = view
    window.label_manager = LabelManager(window)
    frames = tuple(np.full((1200, 1600, 3), value, np.uint8) for value in (50, 220))
    record = OutputRecord.create(None, 'aligned', kind='aligned')
    record.aligned_frames, record.aligned_names = frames, ('a', 'b')
    item = window.output_manager._insert_output(None, record.label, record)
    try:
        window.output_manager.display_output_image_in_result_view(item)
        deadline = time.monotonic() + 10
        while window.output_manager._registration_preview_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        assert (view._source_size.width(), view._source_size.height()) == (1600, 1200)
        view._zoom_factor = 8.0
        view.refresh_display()
        window.output_manager.show_registration_result(1)
        assert view._zoom_factor == 8.0
        deadline = time.monotonic() + 10
        while ('view' not in view._source_regions or window.current_result_index != 1) and time.monotonic() < deadline:
            QTest.qWait(10)
        tile, _ = view._source_regions['view']
        assert tile.toImage().pixelColor(tile.width() // 2, tile.height() // 2).red() == 220
        assert (view._source_size.width(), view._source_size.height()) == (1600, 1200)
    finally:
        window.output_manager.clear_registration_previews()
        worker = window.output_manager._registration_region_worker
        if worker is not None:
            worker.wait(10000)
        window.deleteLater()
        qapp.processEvents()


def test_tiff_capture_times_form_expected_batch_groups(tmp_path):
    from PIL import Image

    for index, second in enumerate((0, 1, 20)):
        timestamp = f'2026:11:10 12:00:{second:02d}'
        exif = Image.Exif()
        exif[0x8769] = {36867: timestamp}
        # Reload the serialized IFD so Pillow has its backing stream when
        # resolving the nested Exif IFD during TIFF serialization.
        serialized = exif.tobytes()
        exif = Image.Exif()
        exif.load(serialized)
        path = tmp_path / f'{index}.tif'
        Image.new('RGB', (6, 4), (index * 20, 0, 0)).save(path, exif=exif)
        with Image.open(path) as image:
            assert image.getexif().get_ifd(0x8769)[36867] == timestamp
    loader = ImageStackLoader()
    ok, message, entries, _ = loader.load_images_with_timestamps(str(tmp_path), sort_by='timestamp')
    assert ok, message
    assert all(entry[2] is not None for entry in entries)
    groups = loader.split_by_time_threshold(entries, 5)
    assert [[Path(entry[0]).name for entry in group] for group in groups] == [['0.tif', '1.tif'], ['2.tif']]


def test_historical_aligned_exports_use_each_record_identity(qapp, tmp_path, monkeypatch):
    from controllers.label_manager import LabelManager
    from utils.label_model import Label
    from utils.validators import LabelAdder, LabelConfig

    window = host(qapp)
    window.registration_frame_ids = ['B', 'A']
    window.label_manager = LabelManager(window)
    config = LabelConfig()
    config.target = 'registered'
    config.frame_ids = ['A']
    window.label_manager.labels.add(Label(config))
    frames = [np.zeros((4, 5, 3), np.uint8) for _ in range(2)]
    window.raw_images = frames
    window.excluded_frames = {0}

    def mark(self, image, index, **kwargs):
        result = image.copy()
        result[0, 0] = 255
        return result

    monkeypatch.setattr(LabelAdder, 'add_label_to_image', mark)
    monkeypatch.setattr('controllers.export_manager.run_pixel_worker', lambda window, title, fn: fn())
    for name, identities, expected in [('first', ('A', 'B'), 0), ('second', ('B', 'A'), 1)]:
        record = OutputRecord.create(None, name, kind='aligned')
        record.aligned_frames = tuple(frames)
        record.aligned_names = ('one.png', 'two.png')
        record.aligned_frame_ids = identities
        path = window.export_manager.save_aligned_frames_as(
            frames, record.aligned_names, name, destination=str(tmp_path),
            extension='png', record=record)
        result = [_read_image_any(str(Path(path) / filename)) for filename in record.aligned_names]
        assert [bool(image[0, 0, 0]) for image in result] == [i == expected for i in range(2)]
        assert len(window.output_manager._annotation_state(record)['labels']) == 1
    assert window.registration_frame_ids == ['B', 'A']
