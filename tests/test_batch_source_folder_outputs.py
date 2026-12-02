"""Batch results written into a source folder, and the metadata they carry."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core.cli import run_cli
from core.image_loader import ImageStackLoader
from core.workers import BatchWorker


def _write_frame(path, value, make, *, gps=False):
    image = Image.fromarray(np.full((16, 24, 3), value, np.uint8))
    exif = image.getexif()
    exif[271] = make  # Make
    if gps:
        exif[0x8825] = {1: 'N', 2: (48.0, 2.0, 22.4), 3: 'W', 4: (123.0, 26.0, 0.45)}
    image.save(path, exif=exif)


def make_stack(folder, makes=('CameraOne', 'CameraTwo'), suffix='.jpg'):
    folder.mkdir(parents=True)
    for index, make in enumerate(makes):
        _write_frame(folder / f'img{index + 1}{suffix}', 60 + 40 * index, make)
    return folder


def read_make(path):
    with Image.open(path) as image:
        return image.getexif().get(271)


def run_batch(folders, output_type, output_path=None, *, method='guided_filter',
              save_aligned=False, image_format='png', **options):
    settings = {'format': image_format, 'fusion_method': method, 'reg_methods': [],
                'save_aligned': save_aligned}
    settings.update(options.pop('settings', {}))
    worker = BatchWorker([str(path) for path in folders], output_type, output_path, settings,
                         use_gpu=False, thread_count=1, **options)
    result = {}
    worker.finished.connect(result.update)
    worker.error.connect(lambda message: result.update(error=message))
    worker.run()
    return worker, result


def test_same_folder_rerun_refuses_the_earlier_result(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack')
    _worker, first = run_batch([source], 'same')
    assert first.get('counts', {}).get('success') == 1, first
    assert (source / 'stack.png').is_file()

    _worker, second = run_batch([source], 'same')
    assert 'error' in second, second
    assert str(source / 'stack.png') in second['error']
    assert sorted(path.name for path in source.iterdir()) == ['img1.jpg', 'img2.jpg', 'stack.png']


def test_same_folder_rerun_refuses_the_earlier_prefixed_result(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack')
    settings = {'output_name_prefix': 'fused'}
    _worker, first = run_batch([source], 'same', settings=settings)
    assert first.get('counts', {}).get('success') == 1, first
    assert (source / 'fused_stack.png').is_file()

    _worker, second = run_batch([source], 'same', settings=settings)
    assert 'error' in second, second
    assert str(source / 'fused_stack.png') in second['error']


def test_templated_result_names_are_not_predicted(tmp_path):
    # A filename template can depend on the fused result, so the pre-flight
    # check does not guess its name; a frame named like the default result
    # is not mistaken for an earlier result.
    from utils.export_paths import batch_result_among_inputs
    source = make_stack(tmp_path / 'stack', suffix='.png')
    (source / 'img1.png').rename(source / 'stack.png')
    assert batch_result_among_inputs([str(source)], None, 'same', None, 'png') == str(source / 'stack.png')
    assert batch_result_among_inputs([str(source)], None, 'same', None, 'png',
                                     template='{folder}_{method}') == ''


def test_split_same_folder_rerun_refuses_the_earlier_result(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack')

    def split_run():
        loader = ImageStackLoader()
        ok, _message, entries, _names = loader.load_images_with_timestamps(str(source))
        assert ok
        return run_batch([], 'same', import_mode='single_folder',
                         single_folder_images_with_times=entries,
                         settings={'frozen_stacks': loader.split_by_count(entries, 5)})

    _worker, first = split_run()
    assert first.get('counts', {}).get('success') == 1, first
    assert (source / 'stack_001.png').is_file()
    _worker, second = split_run()
    assert 'error' in second, second
    assert str(source / 'stack_001.png') in second['error']
    assert not (source / 'stack_001_2.png').exists()


def test_result_written_into_a_later_source_folder_is_not_fused_there(qapp, tmp_path):
    first = make_stack(tmp_path / 'first')
    second = make_stack(tmp_path / 'second')
    worker = BatchWorker([str(first), str(second)], 'custom', str(second),
                         {'format': 'png', 'fusion_method': 'guided_filter', 'reg_methods': []},
                         use_gpu=False, thread_count=1)
    loaded = []
    original = worker.image_loader.load_from_folder

    def recording(folder, *args, **kwargs):
        outcome = original(folder, *args, **kwargs)
        loaded.append(sorted(outcome[3]))
        return outcome

    worker.image_loader.load_from_folder = recording
    result = {}
    worker.finished.connect(result.update)
    worker.error.connect(lambda message: result.update(error=message))
    worker.run()
    assert result.get('counts', {}).get('success') == 2, result
    assert loaded == [['img1.jpg', 'img2.jpg'], ['img1.jpg', 'img2.jpg']]
    assert sorted(path.name for path in second.iterdir()) == [
        'first.png', 'img1.jpg', 'img2.jpg', 'second.png']


@pytest.mark.parametrize('group_size', [0, 2])
def test_written_result_does_not_hide_a_later_input(qapp, tmp_path, group_size):
    first = make_stack(tmp_path / 'img1')
    second = make_stack(tmp_path / 'second', ('SecondOne', 'SecondTwo'))
    (second / 'img1.jpg').rename(second / 'img1_registered.jpg')

    # img1_registered.jpg is a genuine input here. The newly written img1.png
    # must be excluded before the loader checks for registered copies.
    _worker, result = run_batch([first, second], 'custom', str(second),
                                settings={'group_size': group_size})
    assert result.get('counts', {}).get('success') == 2, result
    assert (second / 'img1.png').is_file()
    assert read_make(second / 'second.png') == 'SecondOne'


def test_new_output_directory_with_image_suffix_is_not_a_frame(qapp, tmp_path):
    second = make_stack(tmp_path / 'second')
    first = make_stack(second / 'first')
    output = second / 'exports.png'
    _worker, result = run_batch([first, second], 'custom', str(output))
    assert result.get('counts', {}).get('success') == 2, result
    assert sorted(path.name for path in output.iterdir()) == ['first.png', 'second.png']


def _dialog_stub(folders=(), stacks=(), method='guided_filter', image_format='PNG'):
    from dialogs.batch import BatchProcessingDialog
    stub = SimpleNamespace(
        folder_paths=[str(path) for path in folders],
        single_folder_stacks=[list(stack) for stack in stacks],
        single_folder_folder_path=str(Path(stacks[0][0][0]).parent) if stacks else '',
        fusion_combo=SimpleNamespace(currentData=lambda: method),
        format_combo=SimpleNamespace(currentText=lambda: image_format),
        sensor_cleanup=SimpleNamespace(path=SimpleNamespace(text=lambda: '')),
        get_import_mode=lambda: 'single_folder' if stacks else 'multiple_folders')
    for name in ('_source_output_folders', '_existing_result_input'):
        setattr(stub, name, getattr(BatchProcessingDialog, name).__get__(stub))
    return stub


def test_batch_preflight_reports_listing_failure_before_work(qapp, tmp_path, monkeypatch):
    from dialogs.batch import BatchProcessingDialog

    blocked = make_stack(tmp_path / 'blocked')
    readable = make_stack(tmp_path / 'readable')
    output = str(tmp_path / 'out')
    scandir = os.scandir
    failed_listings = []

    def scan_directory(path='.'):
        if path == str(blocked):
            assert not Path(output).exists()
            failed_listings.append(path)
            raise PermissionError('source listing denied')
        return scandir(path)

    monkeypatch.setattr(os, 'scandir', scan_directory)
    stub = _dialog_stub([blocked, readable])
    problem = BatchProcessingDialog._validate_output_target(stub, 'custom', output)
    assert problem and str(blocked) in problem and 'source listing denied' in problem

    _worker, result = run_batch([blocked, readable], 'custom', output)
    assert [task['status'] for task in result['tasks']] == ['failed', 'success'], result
    assert result['failed'] == ['blocked: source listing denied']
    assert failed_listings == [str(blocked), str(blocked)]
    assert [Path(path).name for path in result['outputs']] == ['readable.png']


def test_batch_result_preflight_detects_hardlinked_input(tmp_path):
    from utils.export_paths import batch_result_among_inputs

    source = make_stack(tmp_path / 'stack', suffix='.png')
    destination = tmp_path / 'out'
    destination.mkdir()
    planned = destination / 'stack.png'
    try:
        os.link(source / 'img1.png', planned)
    except OSError as exc:
        pytest.skip(f'hard links unavailable: {exc}')
    assert batch_result_among_inputs([str(source)], None, 'custom', str(destination), 'png') == str(planned)


@pytest.mark.parametrize('output_type', ['same', 'custom'])
def test_batch_dialog_refuses_a_result_that_is_already_an_input(qapp, tmp_path, output_type):
    from dialogs.batch import BatchProcessingDialog
    source = make_stack(tmp_path / 'stack')
    output_path = str(source) if output_type == 'custom' else None
    stub = _dialog_stub([source])
    assert BatchProcessingDialog._validate_output_target(stub, output_type, output_path) is None
    _write_frame(source / 'stack.png', 10, 'Earlier')
    problem = BatchProcessingDialog._validate_output_target(stub, output_type, output_path)
    assert problem and str(source / 'stack.png') in problem
    # Without fusion only aligned-frame folders are written; a JPG plan does
    # not reach the PNG either.
    assert BatchProcessingDialog._validate_output_target(
        _dialog_stub([source], method='none'), output_type, output_path) is None
    assert BatchProcessingDialog._validate_output_target(
        _dialog_stub([source], image_format='JPG'), output_type, output_path) is None


def test_batch_dialog_refuses_an_earlier_split_result(qapp, tmp_path):
    from dialogs.batch import BatchProcessingDialog
    source = make_stack(tmp_path / 'stack')
    _write_frame(source / 'stack_001.png', 10, 'Earlier')
    loader = ImageStackLoader()
    ok, _message, entries, _names = loader.load_images_with_timestamps(str(source))
    assert ok and len(entries) == 3
    stub = _dialog_stub(stacks=loader.split_by_count(entries, 5))
    problem = BatchProcessingDialog._validate_output_target(stub, 'same', None)
    assert problem and str(source / 'stack_001.png') in problem
    assert BatchProcessingDialog._validate_output_target(
        stub, 'subfolder', 'results') is None


def test_batch_aligned_frames_keep_their_own_exif(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack')
    _worker, result = run_batch([source], 'custom', str(tmp_path / 'out'),
                                save_aligned=True, image_format='jpg')
    assert result.get('counts', {}).get('success') == 1, result
    assert read_make(tmp_path / 'out' / 'stack.jpg') == 'CameraOne'
    [aligned] = result['aligned_stacks']
    assert [read_make(path) for path in aligned['files']] == ['CameraOne', 'CameraTwo']


def test_split_batch_aligned_frames_keep_their_own_exif(qapp, tmp_path):
    source = make_stack(tmp_path / 'stack')
    loader = ImageStackLoader()
    ok, _message, entries, _names = loader.load_images_with_timestamps(str(source))
    assert ok
    _worker, result = run_batch([], 'custom', str(tmp_path / 'out'), method='none',
                                image_format='jpg', import_mode='single_folder',
                                single_folder_images_with_times=entries,
                                settings={'frozen_stacks': loader.split_by_count(entries, 5)})
    assert result.get('counts', {}).get('success') == 1, result
    [aligned] = result['aligned_stacks']
    assert [read_make(path) for path in aligned['files']] == ['CameraOne', 'CameraTwo']


def test_split_tiff_batch_exports_only_the_metadata_of_each_page(qapp, tmp_path):
    import tifffile

    source = tmp_path / 'stack'
    source.mkdir()
    makes = ['CameraOne', 'CameraTwo', None, 'CameraFour']
    with tifffile.TiffWriter(source / 'volume.tif') as volume:
        for index, make in enumerate(makes):
            pixels = np.full((16, 24, 3), 60 + 30 * index, np.uint8)
            tags = [(271, 's', 0, make, False)] if make else []
            volume.write(pixels, photometric='rgb', metadata=None, extratags=tags)

    loader = ImageStackLoader()
    ok, message, entries, _names = loader.load_images_with_timestamps(str(source))
    assert ok, message
    _worker, result = run_batch([], 'custom', str(tmp_path / 'out'),
                                save_aligned=True, image_format='jpg', import_mode='single_folder',
                                single_folder_images_with_times=entries,
                                settings={'frozen_stacks': loader.split_by_count(entries, 2)})
    assert result.get('counts', {}).get('success') == 2, result
    assert [read_make(path) for artifact in result['aligned_stacks'] for path in artifact['files']] == makes
    assert [read_make(path) for path in result['outputs']] == ['CameraOne', None]


@pytest.mark.parametrize('strip_exif', [False, True])
def test_desktop_batch_strip_exif_covers_fused_and_aligned_jpegs(qapp, tmp_path, strip_exif):
    from dialogs.batch import BatchProcessingDialog

    source = make_stack(tmp_path / 'stack')
    _write_frame(source / 'img2.jpg', 100, 'CameraTwo', gps=True)
    dialog = BatchProcessingDialog()
    dialog.parent_window = SimpleNamespace(strip_exif_on_export=strip_exif)
    dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData('guided_filter'))
    dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('none'))
    dialog.format_combo.setCurrentText('JPG')
    dialog.save_aligned_cb.setChecked(True)

    _worker, result = run_batch([source], 'custom', str(tmp_path / 'out'),
                                settings=dialog.get_processing_settings())
    assert result.get('counts', {}).get('success') == 1, result
    [aligned] = result['aligned_stacks']
    paths = result['outputs'] + aligned['files']
    assert [read_make(path) for path in paths] == (
        [None, None, None] if strip_exif else ['CameraOne', 'CameraOne', 'CameraTwo'])
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            exif = image.getexif()
            assert bool(exif.get_ifd(0x8825)) == (index == 2 and not strip_exif)
            if strip_exif:
                assert not exif


@pytest.mark.parametrize('batch', [False, True])
def test_cli_output_keeps_the_first_frame_exif(tmp_path, monkeypatch, batch):
    # A fresh CLI process starts without the single-stack source EXIF; an
    # earlier in-process run must not supply it.
    monkeypatch.setattr('utils.image_utils.SOURCE_EXIF', b'')
    source = make_stack(tmp_path / 'stack')
    if batch:
        destination, output = ['--output-dir', str(tmp_path / 'out')], tmp_path / 'out' / 'stack.png'
    else:
        destination, output = ['--output', str(tmp_path / 'out.png')], tmp_path / 'out.png'
    assert run_cli(['--input', str(source), *destination,
                    '--method', 'guided_filter', '--experimental', '--align', 'none']) == 0
    assert read_make(output) == 'CameraOne'


def test_cli_batch_keeps_each_folders_exif_in_a_nested_destination(tmp_path):
    first = make_stack(tmp_path / 'first')
    second = make_stack(tmp_path / 'second', ('SecondOne', 'SecondTwo'))
    destination = second / 'results'
    assert run_cli(['--input', str(first), str(second), '--output-dir', str(destination),
                    '--method', 'guided_filter', '--experimental', '--align', 'none']) == 0
    assert read_make(destination / 'first.png') == 'CameraOne'
    assert read_make(destination / 'second.png') == 'SecondOne'
