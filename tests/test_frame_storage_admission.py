"""Regression coverage for temporary frame storage, admission, transfer, write, read-ahead, and list state."""
from ui import workers as _ui_workers
import builtins
import concurrent.futures
import errno
import gc
import io
import os
import pickle
import plistlib
import posixpath
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile

from controllers import source_manager
from core import frame_storage, image_loader, resource_policy, scratch_registry, source_frames, workers
from core.frame_transport import FrameDecoder, FrameEncoder
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import ImageRegistration, RegistrationCancelled
from core.source_frames import (
    PreparedFrame,
    RetainedFrame,
    crop_frame,
    display_image,
    materialize_frames,
    mapped_pixels,
    process_frame,
    resolve_frame,
    scan_source,
    store_preview,
)
from fusion_methods import _frame_prefetch
from tests._support import wait_until
from utils.image_utils import imwrite_auto


@pytest.fixture(autouse=True)
def isolated_storage_directory(monkeypatch):
    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    monkeypatch.setattr(frame_storage, '_storage_notice_path', None)
    monkeypatch.setattr(frame_storage, '_storage_fallback_notifier', None)


@pytest.fixture
def mapped(tmp_path):
    path = tmp_path / 'frame.bin'
    array = np.memmap(path, dtype=np.uint16, mode='w+', shape=(40, 30, 3), offset=4096)
    array[:] = 7
    array.flush()
    yield path, array
    del array


@pytest.fixture
def stand_in_volume_answers():
    """Answers a stand-in gives must not be remembered for other tests."""
    frame_storage._forget_volume_facts()
    yield
    frame_storage._forget_volume_facts()


def _usage(total, used, free):
    return SimpleNamespace(total=total, used=used, free=free)


def _app_folder(volume):
    """The app scratch folder automatic placement creates on a volume."""
    return os.path.join(str(volume), frame_storage.SCRATCH_FOLDER_NAME)


def _limit_temp_space(monkeypatch, tmp_path, available):
    reserve = 1024 ** 3
    monkeypatch.setattr(frame_storage.tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(frame_storage.shutil, 'disk_usage',
                        lambda _path: _usage(20 * 1024 ** 3, 0, reserve + available))


def _fake_volumes(monkeypatch, tmp_path, default_available, alternative_available):
    default, alternative = tmp_path / 'default', tmp_path / 'alternative'
    default.mkdir()
    alternative.mkdir()
    monkeypatch.setattr(frame_storage.tempfile, 'gettempdir', lambda: str(default))
    monkeypatch.setattr(frame_storage, '_default_is_local', lambda _path: True)
    monkeypatch.setattr(frame_storage, '_local_mounts', lambda: [str(alternative)])

    def space(path):
        available = (default_available if os.path.commonpath((str(default), str(path))) == str(default)
                     else alternative_available)
        return None, 0, available

    monkeypatch.setattr(frame_storage, '_space', space)
    return default, alternative


def _deny_folder(monkeypatch, folder):
    """Make creating ``folder`` fail as on a volume root the user cannot write."""
    original = os.makedirs

    def makedirs(path, *args, **kwargs):
        if os.path.abspath(path) == os.path.abspath(folder):
            raise PermissionError(13, 'Permission denied', str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'makedirs', makedirs)


def _run_load_worker(worker):
    results = []
    worker.finished_load.connect(lambda *args: results.append(args))
    worker.run()
    return results


def _macos_volume_queries(monkeypatch, *, fail_info=(), mounts=1):
    """Stand in for macOS: count diskutil and df calls against a mount table."""
    calls = []
    table = {'signature': (mounts, ('Macintosh HD',))}
    disks = {'disk0s1': {'Internal': True, 'RemovableMedia': False, 'MountPoint': '/System/Volumes/Data'},
             'disk2s1': {'Internal': True, 'RemovableMedia': False, 'MountPoint': '/Volumes/Work'}}

    def run(command, timeout, text=False):
        calls.append(command[:3])
        if command[0] == '/bin/df':
            return 'Filesystem 512-blocks Used Available Capacity Mounted on\n/dev/disk0s1 100 1 99 1% /\n'
        if command[1] == 'list':
            return plistlib.dumps({'AllDisks': list(disks)})
        name = command[-1].removeprefix('/dev/')
        if name in fail_info:
            raise subprocess.TimeoutExpired(command, timeout)
        return plistlib.dumps(disks[name])

    monkeypatch.setattr(frame_storage, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(frame_storage, 'subprocess', SimpleNamespace(
        check_output=run, SubprocessError=subprocess.SubprocessError))
    monkeypatch.setattr(frame_storage, '_mount_table_signature', lambda: table['signature'])
    return calls, table, fail_info


def _real_folders(root, *names):
    """Folders that exist, so locality answers can be keyed by their file system."""
    folders = []
    for name in names:
        (root / name).mkdir()
        folders.append(str(root / name))
    return folders


# ---------------------------------------------------------------------------
# Directory configuration, admission, and scratch volume selection
# ---------------------------------------------------------------------------

def test_switching_directories_preserves_existing_mapping(tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    frame_storage.configure_storage_directory(first)
    old = frame_storage.create_frame((2, 2), np.uint8)
    old_path = first / os.path.basename(old.filename)
    view = old[:]
    old[:] = 37
    frame_storage.configure_storage_directory(second)
    new = frame_storage.create_frame((2, 2), np.uint8)
    new_path = second / os.path.basename(new.filename)
    assert old_path.exists() and new_path.exists()
    assert np.all(old == 37)
    del old
    gc.collect()
    assert old_path.exists()
    del view
    gc.collect()
    assert not old_path.exists()
    del new
    gc.collect()
    assert not new_path.exists()
    frame_storage.configure_storage_directory('')
    assert frame_storage.storage_directory() == frame_storage.tempfile.gettempdir()


@pytest.mark.parametrize('prefer_ram', [False, True])
@pytest.mark.parametrize('layout', ['crop', 'transpose', 'reverse'])
def test_stored_frame_preserves_strides_pixels_and_live_views(tmp_path, monkeypatch, layout, prefer_ram):
    frame_storage.configure_storage_directory(tmp_path)
    monkeypatch.setattr(resource_policy, 'FRAME_RAM_BUDGET_BYTES', 0)
    source = np.arange(21 * 27 * 3, dtype=np.uint16).reshape(21, 27, 3)
    pixels = {'crop': source[2:-2, 3:-3],
              'transpose': source.transpose(1, 0, 2),
              'reverse': source[::-1, ::-1]}[layout]
    mapped_frame = frame_storage.store_frame(pixels, prefer_ram=prefer_ram)
    path = mapped_frame.filename
    np.testing.assert_array_equal(mapped_frame, pixels)
    assert mapped_frame.dtype == pixels.dtype
    view = mapped_frame[1:-1, 1:-1]
    expected = pixels[1:-1, 1:-1].copy()
    del mapped_frame
    gc.collect()
    assert os.path.exists(path)
    np.testing.assert_array_equal(view, expected)
    del view
    gc.collect()
    assert not os.path.exists(path)


def test_invalid_directory_keeps_previous_configuration(monkeypatch, tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    with pytest.raises(OSError):
        frame_storage.configure_storage_directory(tmp_path / 'missing')
    assert frame_storage.storage_directory() == str(tmp_path)
    monkeypatch.setattr(frame_storage.tempfile, 'mkstemp',
                        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError('denied')))
    with pytest.raises(OSError):
        frame_storage.configure_storage_directory(tmp_path)
    assert frame_storage._storage_directory == str(tmp_path)


def test_mapping_checks_and_creates_in_same_captured_directory(monkeypatch, tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    frame_storage.configure_storage_directory(first)
    checked = []

    def disk_usage(path):
        checked.append(path)
        frame_storage.configure_storage_directory(second)
        return _usage(20 * 1024 ** 3, 0, 2 * 1024 ** 3)

    monkeypatch.setattr(frame_storage.shutil, 'disk_usage', disk_usage)
    image = frame_storage.create_frame((2, 2), np.uint8)
    assert checked == [str(first)]
    assert os.path.dirname(image.filename) == str(first)
    del image
    gc.collect()


def test_disk_error_reports_directory_and_space(monkeypatch, tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    monkeypatch.setattr(frame_storage.shutil, 'disk_usage',
                        lambda _path: _usage(20 * 1024 ** 3, 0, 100))
    with pytest.raises(OSError) as error:
        frame_storage.require_disk_space(200)
    message = str(error.value)
    assert str(tmp_path) in message and '200 B' in message and '0 B' in message
    assert error.value.required == 200 and error.value.available == 0


def test_mapping_checks_disk_before_creating_file(monkeypatch, tmp_path):
    _limit_temp_space(monkeypatch, tmp_path, 0)
    with pytest.raises(frame_storage.ScratchSpaceError):
        frame_storage.create_frame((2, 2, 3), np.uint16)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('multipage', [False, True])
def test_known_stack_open_does_not_admit_full_stack(qapp, monkeypatch, tmp_path, multipage):
    paths = []
    if multipage:
        path = tmp_path / 'stack.tif'
        tifffile.imwrite(path, np.zeros((2, 8, 10), np.uint16), photometric='minisblack')
        paths.append(str(path))
        available = 10 * 8 * 3 * 2
    else:
        for index in range(2):
            path = tmp_path / f'{index}.png'
            assert cv2.imwrite(str(path), np.zeros((8, 10, 3), np.uint8))
            paths.append(str(path))
        available = 10 * 8 * 3
    _limit_temp_space(monkeypatch, tmp_path, available)
    loaded = [np.zeros((2, 3, 3), np.uint8)]
    loader = SimpleNamespace(
        images=loaded, should_cancel=None, progress_callback=None,
        load_from_filepaths=lambda *args, **kwargs: (True, '', loaded, ['source']),
    )
    results = _run_load_worker(_ui_workers.StackLoadWorker(loader, filepaths=paths))
    assert results[0] == (True, '', loaded, ['source'])
    assert not list(tmp_path.glob('openfocus-frame-*.bin'))


@pytest.mark.parametrize('registration_steps', [0, 1, 2])
def test_processing_stack_rejected_before_allocations(monkeypatch, tmp_path, registration_steps):
    frames = [np.zeros((8, 10, 3), np.uint16) for _ in range(2)]
    _limit_temp_space(monkeypatch, tmp_path, frames[0].nbytes)
    with pytest.raises(frame_storage.ScratchSpaceError) as error:
        workers._check_processing_space(frames, registration_steps)
    assert error.value.directory == str(tmp_path)
    assert error.value.required > error.value.available == frames[0].nbytes
    assert list(tmp_path.iterdir()) == []


def test_large_disk_reserve_is_capped(monkeypatch, tmp_path):
    monkeypatch.setattr(frame_storage.tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(frame_storage.shutil, 'disk_usage',
                        lambda _path: _usage(10 * 1024 ** 4, 0, 4 * 1024 ** 3 + 100))
    frame_storage.require_disk_space(100)


@pytest.mark.parametrize('extension', ['.tiff', '.nef'])
@pytest.mark.parametrize('linear', [False, True])
@pytest.mark.parametrize('folder', [False, True])
def test_image_open_reaches_loader_without_full_stack_disk_admission(
        qapp, monkeypatch, tmp_path, extension, linear, folder):
    paths = []
    for index in range(2):
        path = tmp_path / f'{index}{extension}'
        path.write_bytes(b'header read belongs to the lazy loader')
        paths.append(str(path))
    _limit_temp_space(monkeypatch, tmp_path, 0)
    monkeypatch.setattr(image_loader, 'is_raw_source', lambda _path: True)
    frames = [np.zeros((2, 3, 3), np.uint16)]
    calls = []

    def load(*args, **_kwargs):
        calls.append(args)
        return True, '', frames, ['source']

    loader = SimpleNamespace(
        images=frames, should_cancel=None, progress_callback=None,
        load_from_filepaths=load, load_from_folder=load,
        load_linear_raw_stack=load, linear_dng_metadata=None,
    )
    worker = _ui_workers.StackLoadWorker(
        loader, folder=str(tmp_path) if folder else None,
        filepaths=None if folder else paths, linear_raw=linear,
    )
    results = _run_load_worker(worker)
    assert len(calls) == 1
    assert results[0] == (True, '', frames, ['source'])
    assert not list(tmp_path.glob('openfocus-frame-*.bin'))


def test_cancelled_open_does_not_enter_loader(qapp):
    loader = SimpleNamespace(
        images=[], should_cancel=None, progress_callback=None,
        load_from_filepaths=lambda *args, **kwargs: pytest.fail('cancelled open entered loader'),
    )
    worker = _ui_workers.StackLoadWorker(loader, filepaths=['source.png'])
    worker.request_cancel()
    assert _run_load_worker(worker) == [(False, 'CANCELLED', [], [])]


@pytest.mark.parametrize('outcome', ['mixed', 'append', 'superseded', 'prepare_error', 'shutdown', 'apply_error'])
def test_rejected_load_restores_loader_and_releases_frames(qapp, monkeypatch, outcome):
    monkeypatch.setattr(frame_storage, 'require_disk_space', lambda *_a, **_kw: None)
    previous = [np.zeros((2, 2, 3), np.uint8)]
    loader = SimpleNamespace(
        images=previous, image_paths=['old'], px_size_um=2,
        source_exif=b'old', source_icc_profiles=(b'icc',),
        should_cancel=None, progress_callback=None,
    )
    released = []

    def load(paths, **_kwargs):
        image = frame_storage.store_frame(np.ones((3, 3, 3), np.uint8))
        released.append(weakref.ref(image))
        loader.images = [image]
        loader.image_paths = ['new']
        loader.px_size_um = 7
        loader.source_exif = b'new'
        loader.source_icc_profiles = (b'new-icc',)
        return True, '', loader.images, ['new']

    loader.load_from_filepaths = load
    window = SimpleNamespace(raw_images=previous, image_loader=loader,
                             current_scale_factor=1.0, current_folder_path='old', source_px_um=2)
    manager = source_manager.SourceManager(window)
    monkeypatch.setattr(manager, '_show_load_status', lambda: None)
    monkeypatch.setattr(manager, '_finish_load_worker', lambda _worker: None)

    def mixed(_images):
        if outcome == 'superseded':
            manager._load_generation += 1
        if outcome == 'shutdown':
            window._shutting_down = True
        return outcome != 'mixed'

    monkeypatch.setattr(manager, '_confirm_mixed_sizes', mixed)
    monkeypatch.setattr(manager, '_confirm_append_dimensions', lambda _images: outcome != 'append')

    def apply(options, **_kwargs):
        window.raw_images = options.working_images
        window.source_px_um = 99
        raise ValueError('apply failed')

    if outcome == 'apply_error':
        monkeypatch.setattr(manager, '_apply_load_options', apply)

    def prepare(options):
        if outcome == 'prepare_error':
            raise ValueError('prepare failed')
        return options

    class SynchronousWorker(_ui_workers.StackLoadWorker):
        def start(self):
            self.run()

    monkeypatch.setattr(source_manager, 'StackLoadWorker', SynchronousWorker)
    errors = []
    manager._start_load_worker(filepaths=['new'], append=True,
                               prepare_options=prepare, on_error=errors.append)
    gc.collect()
    assert loader.images is previous and loader.image_paths == ['old']
    assert loader.px_size_um == 2 and loader.source_exif == b'old'
    assert loader.source_icc_profiles == (b'icc',)
    assert window.raw_images is previous and window.source_px_um == 2
    assert released[0]() is None


def test_failed_load_restores_loader_metadata(qapp):
    previous = [np.zeros((1, 1), np.uint8)]
    loader = SimpleNamespace(images=previous, image_paths=['old'], px_size_um=4,
                             failed_count=3, should_cancel=None, progress_callback=None)

    def fail(_paths, **_kwargs):
        loader.image_paths = ['new']
        loader.px_size_um = None
        loader.failed_count = 1
        raise ValueError('decode failed')

    loader.load_from_filepaths = fail
    results = _run_load_worker(_ui_workers.StackLoadWorker(loader, filepaths=['new']))
    assert not results[0][0]
    assert loader.images is previous and loader.image_paths == ['old']
    assert loader.px_size_um == 4 and loader.failed_count == 3


@pytest.mark.parametrize('cancelled', [False, True])
def test_failed_load_does_not_restore_over_newer_stack(qapp, cancelled):
    previous = [np.zeros((1, 1), np.uint8)]
    replacement = [np.ones((1, 1), np.uint8)]
    loader = SimpleNamespace(images=previous, image_paths=['old'], px_size_um=4,
                             should_cancel=None, progress_callback=None)

    def fail(_paths, **_kwargs):
        loader.images = replacement
        loader.image_paths = ['replacement']
        loader.px_size_um = 9
        if cancelled:
            worker.request_cancel()
        raise ValueError('decode failed')

    loader.load_from_filepaths = fail
    worker = _ui_workers.StackLoadWorker(loader, filepaths=['new'])
    worker.run()
    assert loader.images is replacement
    assert loader.image_paths == ['replacement'] and loader.px_size_um == 9


def test_default_uses_alternative_and_releases_views(monkeypatch, tmp_path):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 3, 10000)
    pixels = [np.arange(48, dtype=np.uint16).reshape(4, 4, 3)] * 2
    with frame_storage.scratch_directory():
        mapped_frames = materialize_frames(pixels, staging_bytes=96, prefer_ram=False)
        directory = os.path.dirname(mapped_frames[0].filename)
        assert os.path.dirname(directory) == _app_folder(alternative)
        assert all(os.path.dirname(frame.filename) == directory for frame in mapped_frames)
        np.testing.assert_array_equal(mapped_frames[0], pixels[0])
        view = mapped_frames[0][:]
    assert not list(default.iterdir())
    del mapped_frames
    gc.collect()
    assert os.path.isdir(directory)
    del view
    gc.collect()
    assert not os.path.exists(directory)


def test_explicit_directory_never_falls_back(monkeypatch, tmp_path):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 3, 10000)
    frame_storage.configure_storage_directory(default)
    with pytest.raises(frame_storage.ScratchSpaceError) as error:
        materialize_frames([np.zeros((4, 4), np.uint8)])
    assert error.value.directory == str(default)
    assert error.value.required == 16 and error.value.available == 3
    assert not list(default.iterdir()) and not list(alternative.iterdir())


@pytest.mark.parametrize('goal,expected', [(50, 'default'), (1000, 'alternative')])
def test_ram_backed_temp_is_ranked_after_disk_for_large_jobs(monkeypatch, tmp_path, goal, expected):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 5000, 5000)
    monkeypatch.setattr(frame_storage, '_ram_backed', lambda path: path == str(default))
    monkeypatch.setattr(frame_storage, '_ram_backed_limit', lambda: 100)
    with frame_storage.scratch_directory():
        chosen = frame_storage.select_scratch(0, preferred_size=goal)
    if expected == 'default':
        assert chosen == str(default)
    else:
        assert os.path.dirname(chosen) == _app_folder(alternative)


def test_scratch_candidates_are_listed_only_as_far_as_needed(monkeypatch):
    listed = []

    def candidates(_explicit, _source_paths):
        for candidate in ('temp', 'disk', 'other'):
            listed.append(candidate)
            yield candidate

    monkeypatch.setattr(frame_storage, '_scratch_candidates', candidates)
    monkeypatch.setattr(frame_storage, '_ram_backed', lambda path: path == 'temp')
    monkeypatch.setattr(frame_storage, '_ram_backed_limit', lambda: 100)
    assert next(frame_storage._ordered_candidates(None, (), 50)) == 'temp'
    assert listed == ['temp']
    listed.clear()
    ordered = frame_storage._ordered_candidates(None, (), 1000)
    assert next(ordered) == 'disk'
    assert listed == ['temp', 'disk']
    assert list(ordered) == ['other', 'temp']


def test_explicit_ram_backed_directory_is_still_used(monkeypatch, tmp_path):
    default, _ = _fake_volumes(monkeypatch, tmp_path, 5000, 5000)
    monkeypatch.setattr(frame_storage, '_ram_backed', lambda _path: True)
    monkeypatch.setattr(frame_storage, '_ram_backed_limit', lambda: 100)
    frame_storage.configure_storage_directory(default)
    try:
        with frame_storage.scratch_directory():
            assert frame_storage.select_scratch(0, preferred_size=1000) == str(default)
    finally:
        frame_storage.configure_storage_directory(None)


def test_source_volume_scratch_goes_to_its_app_folder_not_the_source_folder(monkeypatch, tmp_path):
    volume = tmp_path / 'volume'
    photos = volume / 'photos'
    photos.mkdir(parents=True)
    source = photos / 'frame.tif'
    source.write_bytes(b'x')
    monkeypatch.setattr(frame_storage, '_default_is_local', lambda _path: False)
    monkeypatch.setattr(frame_storage, '_local_mounts', lambda: [str(volume)])
    monkeypatch.setattr(frame_storage, '_space', lambda _path: (None, 0, 10000))
    with frame_storage.scratch_directory():
        chosen = frame_storage.select_scratch(0, [str(source)], preferred_size=100)
        assert os.path.dirname(chosen) == _app_folder(volume)
        assert sorted(p.name for p in photos.iterdir()) == ['frame.tif']
    assert os.path.isdir(_app_folder(volume)) and not os.listdir(_app_folder(volume))


def test_render_binds_scratch_for_the_whole_job_before_its_stages(qapp, monkeypatch, tmp_path):
    paths = []
    for value in (1000, 2000):
        path = tmp_path / f'frame{value}.tif'
        assert cv2.imwrite(str(path), np.full((40, 56, 3), value, np.uint16))
        paths.append(path)
    frames = [scan_source(str(path))[0] for path in paths]
    _, alternative = _fake_volumes(monkeypatch, tmp_path, 1024 * 1024, 1024 ** 4)
    events = []
    monkeypatch.setattr(workers, 'log_action', lambda event, **details: events.append((event, details)))
    worker = _ui_workers.RenderWorker(frames, algorithm='openfocus_b', alignment='ecc',
                                  exposure_match=True, use_gpu=False, thread_count=1)
    monkeypatch.setattr(worker, '_run_admitted_body',
                        lambda: frame_storage.capture_scratch().directory)
    with frame_storage.scratch_directory():
        bound = worker._run_admitted()
    assert os.path.dirname(bound) == _app_folder(alternative)
    scratch = [details for event, details in events if event == 'render.scratch']
    assert scratch and scratch[0]['directory'] == bound and scratch[0]['goal_bytes'] > 1024 * 1024


def test_render_without_a_whole_job_volume_leaves_selection_to_its_stages(qapp, monkeypatch, tmp_path):
    path = tmp_path / 'frame.tif'
    assert cv2.imwrite(str(path), np.full((40, 56, 3), 1000, np.uint16))
    frames = [scan_source(str(path))[0]]
    _, alternative = _fake_volumes(monkeypatch, tmp_path, 1024 * 1024, 8 * 1024 * 1024)
    worker = _ui_workers.RenderWorker(frames, algorithm='openfocus_b', alignment='ecc',
                                  exposure_match=True, use_gpu=False, thread_count=1)

    def stage():
        assert frame_storage.capture_scratch().directory is None
        return frame_storage.select_scratch(4 * 1024 * 1024)

    monkeypatch.setattr(worker, '_run_admitted_body', stage)
    with frame_storage.scratch_directory():
        chosen = worker._run_admitted()
        assert os.path.dirname(chosen) == _app_folder(alternative)


def test_unwritable_alternative_is_skipped(monkeypatch, tmp_path):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 0, 10000)
    _deny_folder(monkeypatch, _app_folder(alternative))
    monkeypatch.setattr(frame_storage, '_user_scratch_folder', lambda: None)
    with pytest.raises(frame_storage.ScratchSpaceError):
        materialize_frames([np.zeros((4, 4), np.uint8)])
    assert not list(default.iterdir()) and not list(alternative.iterdir())


def test_unwritable_volume_root_uses_the_user_cache_folder_on_that_volume(monkeypatch, tmp_path):
    default, volume = _fake_volumes(monkeypatch, tmp_path, 100, 10000)
    photos = volume / 'alan' / 'Pictures'
    photos.mkdir(parents=True)
    source = photos / 'frame.tif'
    source.write_bytes(b'x')
    user = volume / 'alan' / '.cache' / 'OpenFocus' / 'scratch'
    _deny_folder(monkeypatch, _app_folder(volume))
    monkeypatch.setattr(frame_storage, '_user_scratch_folder', lambda: str(user))
    monkeypatch.setattr(frame_storage, '_ram_backed', lambda path: path == str(default))
    monkeypatch.setattr(frame_storage, '_ram_backed_limit', lambda: 500)
    with frame_storage.scratch_directory():
        chosen = frame_storage.select_scratch(0, [str(source)], preferred_size=1000)
        assert os.path.dirname(chosen) == str(user)
        assert sorted(p.name for p in photos.iterdir()) == ['frame.tif']
    assert not os.path.exists(_app_folder(volume)) and not os.listdir(user)


def test_user_cache_folder_on_another_volume_is_not_used(monkeypatch, tmp_path):
    _, volume = _fake_volumes(monkeypatch, tmp_path, 0, 10000)
    user = tmp_path / 'elsewhere' / 'scratch'
    user.parent.mkdir()
    _deny_folder(monkeypatch, _app_folder(volume))
    monkeypatch.setattr(frame_storage, '_user_scratch_folder', lambda: str(user))
    real_volume = frame_storage._scratch_volume
    monkeypatch.setattr(
        frame_storage, '_scratch_volume',
        lambda path: 'other' if str(path).startswith(str(tmp_path / 'elsewhere')) else real_volume(path),
    )
    with frame_storage.scratch_directory(), pytest.raises(frame_storage.ScratchSpaceError):
        frame_storage.select_scratch(1000)
    assert not user.exists()


@pytest.mark.parametrize('operation', ['fusion', 'registration', 'retained'])
def test_deferred_processing_uses_available_local_volume(monkeypatch, tmp_path, operation):
    pixels = np.random.default_rng(998).integers(0, 65536, (48, 64, 3), np.uint16)
    paths = [tmp_path / 'first.png', tmp_path / 'second.png']
    for path in paths:
        assert imwrite_auto(path, pixels, exif=b'')
    frames = [scan_source(str(path), header_only=True)[0] for path in paths]

    def fuse():
        return MultiFocusFusion('guided_filter', use_gpu=False, tile_enabled=False,
                                exposure_match=False).fuse(frames, thread_count=1)

    def register():
        return ImageRegistration('ecc', defer_warps=True).process(frames, thread_count=1)

    def flipped_mapping(image):
        result = frame_storage.create_frame(image.shape, image.dtype)
        result[:] = image[:, ::-1]
        return result

    retained = process_frame(frames[0], flipped_mapping)
    expected = (
        fuse().copy() if operation == 'fusion'
        else resolve_frame(register()[1]).copy() if operation == 'registration'
        else pixels[:, ::-1]
    )
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 0, 32 * 1024 ** 2)
    if operation == 'retained':
        np.testing.assert_array_equal(resolve_frame(retained), expected)
    else:
        with frame_storage.scratch_directory():
            actual = fuse() if operation == 'fusion' else resolve_frame(register()[1])
            np.testing.assert_array_equal(actual, expected)
            assert os.path.commonpath((str(alternative), frame_storage.storage_directory())) == str(alternative)
    assert not list(default.iterdir())


def test_bounded_workspace_hint_precedes_ram_only_fallback(monkeypatch, tmp_path):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 3, 1000)
    with frame_storage.scratch_directory():
        directory = frame_storage.select_scratch(0, preferred_size=10000, working_size=500)
        assert os.path.dirname(directory) == _app_folder(alternative)
        result = frame_storage.create_frame((2, 2), np.uint16)
        result[:] = [[7, 257], [1001, 65535]]
        np.testing.assert_array_equal(result, [[7, 257], [1001, 65535]])
    assert not list(default.iterdir())


def test_openfocus_spill_keeps_both_reference_chains_within_scratch(monkeypatch, tmp_path):
    mib = 1024 ** 2
    first = np.random.default_rng(37).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    frames = [np.roll(first, 2, axis=1), first, np.roll(first, -2, axis=1)]
    default, alternative = _fake_volumes(monkeypatch, tmp_path, mib // 2, 2 * mib)
    capacity = frame_storage._space

    def remaining(path):
        volume = default if os.path.commonpath((str(default), path)) == str(default) else alternative
        return None, 0, capacity(path)[2] - sum(
            mapping.stat().st_size for mapping in volume.rglob('openfocus-frame-*.bin')
        )

    snapshot = resource_policy.ResourceSnapshot(
        available_ram=4 * 1024 ** 3, total_ram=4 * 1024 ** 3, commit_headroom=19 * mib,
    )
    monkeypatch.setattr(frame_storage, '_space', remaining)
    monkeypatch.setattr(resource_policy, 'FRAME_RAM_BUDGET_BYTES', 1)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: snapshot)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda kind='CPU': snapshot)
    registration = ImageRegistration('openfocus', defer_warps=True, parameters={
        'reference_frame': 2, 'max_shift_ratio': 0.02, 'magnification': 0.0,
    })
    with frame_storage.scratch_directory():
        registration.process(frames, thread_count=1)
        assert os.path.dirname(frame_storage.storage_directory()) == _app_folder(alternative)
        left, center, right = registration.alignment_plan.transforms
        assert center.is_identity and not left.is_identity and not right.is_identity
    assert not list(default.iterdir()) and not os.listdir(_app_folder(alternative))
    assert os.listdir(alternative) == [frame_storage.SCRATCH_FOLDER_NAME]


def test_materialization_spills_snapshot_to_admit_next_decode(monkeypatch, tmp_path):
    pixels = [np.full((128, 128), value, np.uint16) for value in (17, 29)]
    sources = [source_frames.SourceFrame(f'{i}.png', 0, image.shape, image.dtype, None, (1, 0))
               for i, image in enumerate(pixels)]
    ceiling = 8 * 1024 ** 2
    decode_peak = ceiling - pixels[0].nbytes // 2
    baseline_ram = frame_storage.ram_snapshot_bytes()

    def probe(kind='CPU'):
        return resource_policy.ResourceSnapshot(
            available_ram=6 * 1024 ** 3, total_ram=8 * 1024 ** 3,
            commit_headroom=ceiling - (frame_storage.ram_snapshot_bytes() - baseline_ram),
        )

    def decode(frame, *, should_cancel=None):
        resource_policy.require_memory(decode_peak, probe())
        return pixels[0 if frame is sources[0] else 1]

    monkeypatch.setattr(resource_policy, 'probe_memory', probe)
    monkeypatch.setattr(resource_policy, 'probe_resources', probe)
    monkeypatch.setattr(source_frames, 'resolve_frame', decode)
    monkeypatch.setattr(source_frames, 'frame_resolution_bytes', lambda _frame: decode_peak)
    with frame_storage.scratch_directory(explicit_directory=tmp_path), source_frames.without_source_cache_growth():
        stored = materialize_frames(sources, thread_count=1)
    assert frame_storage.is_mapped_frame(stored[0])
    np.testing.assert_array_equal(stored, pixels)


def test_optional_estimate_prefers_larger_volume_without_rejecting_explicit(monkeypatch, tmp_path):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 100, 1000)
    with frame_storage.scratch_directory():
        chosen = frame_storage.select_scratch(50, preferred_size=500)
        assert os.path.dirname(chosen) == _app_folder(alternative)
    frame_storage.configure_storage_directory(default)
    with frame_storage.scratch_directory():
        assert frame_storage.select_scratch(50, preferred_size=500) == str(default)


def test_independent_scopes_keep_their_own_directory(monkeypatch, tmp_path):
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 100, 1000)
    barrier = threading.Barrier(2, timeout=30)

    def job(size):
        with frame_storage.scratch_directory():
            selected = frame_storage.select_scratch(size)
            barrier.wait()
            mapped_frame = frame_storage.store_frame(np.zeros(2, np.uint8), prefer_ram=False)
            assert os.path.dirname(mapped_frame.filename) == selected
            return selected

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(job, (50, 200)))
    assert first == str(default) and os.path.dirname(second) == _app_folder(alternative)


def test_unavailable_saved_directory_falls_back_and_recovers(monkeypatch, tmp_path):
    configured, fallback = tmp_path / 'missing', tmp_path / 'system-temp'
    fallback.mkdir()
    monkeypatch.setattr(frame_storage.tempfile, 'gettempdir', lambda: str(fallback))
    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _snapshot: 0)
    notices = []
    frame_storage.set_storage_fallback_notifier(lambda *args: notices.append(args))
    frame_storage.restore_storage_directory(configured)
    assert frame_storage.storage_directory() == str(fallback)

    with frame_storage.scratch_directory():
        frame_storage.select_scratch(4)
        frames = materialize_frames([np.arange(4, dtype=np.uint8).reshape(2, 2)], prefer_ram=False)
        assert os.path.dirname(frames[0].filename) == str(fallback)
        np.testing.assert_array_equal(frames[0], [[0, 1], [2, 3]])
    assert frame_storage._storage_directory == str(configured)
    assert len(notices) == 1 and notices[0][0] == str(configured)
    del frames
    gc.collect()

    configured.mkdir()
    with frame_storage.scratch_directory():
        assert frame_storage.select_scratch(4) == str(configured)
    assert frame_storage._storage_directory == str(configured)


def test_full_explicit_directory_does_not_switch_volumes(monkeypatch, tmp_path):
    configured, fallback = tmp_path / 'configured', tmp_path / 'fallback'
    configured.mkdir()
    fallback.mkdir()
    frame_storage.restore_storage_directory(configured)
    monkeypatch.setattr(frame_storage.tempfile, 'gettempdir', lambda: str(fallback))
    original = frame_storage.tempfile.mkstemp

    def full(*args, **kwargs):
        if kwargs.get('dir') == str(configured):
            raise OSError(errno.ENOSPC, 'disk full')
        return original(*args, **kwargs)

    monkeypatch.setattr(frame_storage.tempfile, 'mkstemp', full)
    with frame_storage.scratch_directory(), pytest.raises(frame_storage.ScratchSpaceError) as error:
        frame_storage.select_scratch(4)
    assert error.value.directory == str(configured)
    assert not list(fallback.iterdir())


def test_preview_keeps_alternative_directory_alive(monkeypatch, tmp_path):
    _, alternative = _fake_volumes(monkeypatch, tmp_path, 0, 10000)
    with frame_storage.scratch_directory():
        directory = frame_storage.select_scratch(4)
        preview = store_preview(np.zeros((2, 2), np.uint8))
    assert os.path.dirname(directory) == _app_folder(alternative)
    assert os.path.exists(preview.path)
    del preview
    gc.collect()
    assert not os.path.exists(directory)


@pytest.mark.parametrize('source', ['files', 'folder'])
@pytest.mark.parametrize('explicit', [False, True])
def test_import_preview_respects_available_temporary_storage(monkeypatch, tmp_path, source, explicit):
    images_dir = tmp_path / 'images'
    images_dir.mkdir()
    path = images_dir / 'small.png'
    pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    assert imwrite_auto(str(path), pixels, exif=b'')
    default, alternative = _fake_volumes(monkeypatch, tmp_path, 0, 10000)
    if explicit:
        frame_storage.configure_storage_directory(default)
    loader = image_loader.ImageStackLoader()
    ok, message, frames, _ = (
        loader.load_from_folder(str(images_dir)) if source == 'folder'
        else loader.load_from_filepaths([str(path)])
    )
    if explicit:
        assert not ok and str(default) in message
        assert not list(alternative.iterdir())
        return
    assert ok, message
    preview_path = frames[0].preview.path
    directory = os.path.dirname(preview_path)
    assert os.path.dirname(directory) == _app_folder(alternative)
    np.testing.assert_array_equal(display_image(frames[0]), pixels)
    assert not list(default.iterdir())
    del frames, loader
    gc.collect()
    assert not os.path.exists(preview_path) and not os.path.exists(directory)


def test_headless_error_and_unsafe_default_selection(monkeypatch, tmp_path):
    original = builtins.__import__

    def without_qt(name, *args, **kwargs):
        if name == 'locales':
            raise ImportError('Qt unavailable')
        return original(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, '__import__', without_qt)
        message = str(frame_storage.ScratchSpaceError(str(tmp_path), 2048, 1024))
    assert str(tmp_path) in message and '2.00 KiB' in message and '1.00 KiB' in message
    assert 'Advanced settings' in message

    default, alternative = _fake_volumes(monkeypatch, tmp_path, 10000, 10000)
    monkeypatch.setattr(frame_storage, '_default_is_local', lambda _path: False)
    with frame_storage.scratch_directory():
        chosen = frame_storage.select_scratch(16)
        assert os.path.dirname(chosen) == _app_folder(alternative)
    assert not list(default.iterdir())


def test_failed_preallocation_removes_partial_file(monkeypatch, tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    monkeypatch.setattr(
        frame_storage.os, 'posix_fallocate',
        lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOSPC, 'disk full')),
        raising=False,
    )
    observed = []
    with frame_storage.observe_temp_files(observed.append), pytest.raises(frame_storage.ScratchSpaceError):
        frame_storage.create_frame((4, 4), np.uint8)
    assert len(observed) == 1
    assert not os.path.exists(observed[0])
    assert not list(tmp_path.glob('openfocus-frame-*'))


def test_cancelled_materialization_cleans_alternative(monkeypatch, tmp_path):
    _, alternative = _fake_volumes(monkeypatch, tmp_path, 0, 10000)
    original = source_frames.store_frame
    cancelled = False

    def store(image, **kwargs):
        nonlocal cancelled
        result = original(image, **kwargs)
        cancelled = True
        return result

    monkeypatch.setattr(source_frames, 'store_frame', store)
    with frame_storage.scratch_directory():
        directory = frame_storage.select_scratch(100)
        with pytest.raises(RegistrationCancelled):
            materialize_frames([np.zeros(10, np.uint8)] * 2,
                               should_cancel=lambda: cancelled, prefer_ram=False)
    gc.collect()
    assert os.path.dirname(directory) == _app_folder(alternative)
    assert not os.path.exists(directory)


# ---------------------------------------------------------------------------
# Linux / macOS volume locality probing
# ---------------------------------------------------------------------------

def _fake_linux_disks(monkeypatch, mounts, devices, flags, nodes=()):
    """Stand in for the mount table, sysfs disks with their removable flags, and /dev nodes."""
    nodes = dict(nodes)

    def node(path):
        if path not in nodes:
            raise FileNotFoundError(errno.ENOENT, 'no such device', path)
        return SimpleNamespace(st_rdev=nodes[path])

    path_api = SimpleNamespace(
        realpath=lambda path: devices.get(path, posixpath.normpath(path)),
        exists=lambda path: path in devices.values() or path in flags,
        dirname=posixpath.dirname, commonpath=posixpath.commonpath, join=posixpath.join,
    )
    monkeypatch.setattr(frame_storage, 'os', SimpleNamespace(
        path=path_api, stat=node, major=lambda number: number[0], minor=lambda number: number[1]))
    monkeypatch.setattr(frame_storage, 'sys', SimpleNamespace(
        platform='linux', getfilesystemencoding=lambda: 'utf-8'))
    original_open = builtins.open

    def open_mount(path, *args, **kwargs):
        if path == '/proc/self/mountinfo':
            return io.TextIOWrapper(io.BytesIO(mounts.encode('utf-8', 'surrogateescape')), **kwargs)
        if path in flags:
            return io.StringIO(flags[path])
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', open_mount)


def test_linux_recognizes_fixed_mounts_and_rejects_network_or_removable(monkeypatch):
    mounts = (
        '1 0 8:1 / / rw - ext4 /dev/sda1 rw\n'
        '2 0 8:2 / /media/Drive\\040One rw - ext4 /dev/nvme0n1p1 rw\n'
        '3 0 8:3 / /media/USB rw - vfat /dev/sdb1 rw\n'
        '4 0 0:40 / /mnt/network rw - nfs server:/share rw\n'
        '5 0 0:41 / /run/temp rw - tmpfs tmpfs rw\n'
    )
    devices = {'/sys/dev/block/8:1': '/sys/devices/sda/sda1',
               '/sys/dev/block/8:2': '/sys/devices/nvme0n1/nvme0n1p1',
               '/sys/dev/block/8:3': '/sys/devices/sdb/sdb1'}
    flags = {'/sys/devices/sda/removable': '0',
             '/sys/devices/nvme0n1/removable': '0',
             '/sys/devices/sdb/removable': '1'}
    _fake_linux_disks(monkeypatch, mounts, devices, flags)
    assert frame_storage._local_mounts() == ['/', '/media/Drive One']
    assert frame_storage._default_is_local('/media/Drive One/tmp')
    assert frame_storage._default_is_local('/run/temp')
    assert not frame_storage._default_is_local('/media/USB/tmp')
    assert not frame_storage._default_is_local('/mnt/network/tmp')
    assert frame_storage._ram_backed('/run/temp/openfocus')
    assert not frame_storage._ram_backed('/media/Drive One/tmp')


def test_linux_finds_the_disk_behind_btrfs_mounts(monkeypatch):
    # btrfs mounts carry an anonymous device number (0:N) that /sys/dev/block does not list.
    mounts = (
        '1 0 0:34 /@ / rw - btrfs /dev/mapper/root rw,subvol=/@\n'
        '2 1 0:50 / /media/USB rw - btrfs /dev/sdb1 rw\n'
        '3 1 0:51 / /media/gone rw - btrfs /dev/gone rw\n'
        '4 1 0:52 / /mnt/cloud rw - fuse.app /dev/mapper/root rw\n'
        '5 1 0:34 /@home /home rw - btrfs /dev/mapper/root rw,subvol=/@home\n'
        '6 1 0:60 / /tmp rw - tmpfs tmpfs rw\n'
        '7 1 0:53 / /data rw - btrfs /dev/mapper/my\\040disk rw\n'
    )
    devices = {'/sys/dev/block/252:0': '/sys/devices/virtual/block/dm-0',
               '/sys/dev/block/252:1': '/sys/devices/virtual/block/dm-1',
               '/sys/dev/block/8:17': '/sys/devices/sdb/sdb1'}
    flags = {'/sys/devices/virtual/block/dm-0/removable': '0', '/sys/devices/virtual/block/dm-1/removable': '0',
             '/sys/devices/sdb/removable': '1'}
    _fake_linux_disks(monkeypatch, mounts, devices, flags, {
        '/dev/mapper/root': (252, 0), '/dev/mapper/my disk': (252, 1), '/dev/sdb1': (8, 17)})
    assert frame_storage._local_mounts() == ['/', '/home', '/data']
    assert frame_storage._default_is_local('/home/alan/tmp')
    assert frame_storage._default_is_local('/var/tmp')
    for path in ('/media/USB/tmp', '/media/gone/tmp', '/mnt/cloud/tmp'):
        assert not frame_storage._default_is_local(path)
    assert not frame_storage._ram_backed('/home/alan/tmp')


def test_linux_ignores_mounts_covered_by_another_one(monkeypatch):
    mounts = (
        '1 0 8:1 / / rw - ext4 /dev/sda1 rw\n'
        '2 1 8:1 /home /home rw - ext4 /dev/sda1 rw\n'
        '3 2 0:40 / /home rw - nfs server:/home rw\n'
        '4 1 8:1 /photos /data/photos rw - ext4 /dev/sda1 rw\n'
        '5 1 0:41 / /data rw - nfs server:/data rw\n'
        '6 1 0:42 / /disk rw - autofs systemd-1 rw\n'
        '7 6 8:1 /disk /disk rw - ext4 /dev/sda1 rw\n'
        '8 1 0:43 / / rw - nfs server:/root rw\n'  # the process keeps its own root
        '9 1 0:44 / /ram rw - tmpfs tmpfs rw\n'
        '10 9 0:45 / /ram rw - nfs server:/ram rw\n'
        '11 99 8:1 /far /far/disk rw - ext4 /dev/sda1 rw\n'  # parent 99 is not listed
    )
    _fake_linux_disks(monkeypatch, mounts, {'/sys/dev/block/8:1': '/sys/devices/sda/sda1'},
                      {'/sys/devices/sda/removable': '0'})
    assert frame_storage._local_mounts() == ['/', '/disk', '/far/disk']
    assert frame_storage._default_is_local('/disk/tmp')
    assert frame_storage._mount_of('/disk/tmp')[1] == 'ext4'
    assert not frame_storage._default_is_local('/home/alan/tmp')
    assert not frame_storage._default_is_local('/data/photos/tmp')
    assert frame_storage._default_is_local('/tmp')
    assert not frame_storage._default_is_local('/ram/tmp') and not frame_storage._ram_backed('/ram/tmp')


def test_linux_mount_table_that_repeats_an_id_does_not_hang():
    # Mount IDs are reused, so a table that changes while it is read can seem to go round in a circle.
    table = [([number, parent, '8:1'], ('ext4', '/dev/sda1'), mount) for number, parent, mount in (
        ('1', '0', '/'), ('13', '1', '/data'), ('12', '13', '/data'), ('13', '12', '/data'))]
    assert frame_storage._visible_mount('/data/photos', table)[2] == '/data'
    assert frame_storage._visible_mount('/tmp', table) is table[0]


def test_linux_mount_names_that_are_not_plain_text_do_not_hide_other_disks(monkeypatch):
    mounts = (
        '1 0 8:1 / / rw - ext4 /dev/sda1 rw\n'
        '2 1 0:40 / /mnt/bad\udcff rw - nfs server:/bad rw\n'
        '3 1 0:41 / /mnt/a\u00a0b rw - nfs server:/share rw\n'
        '4 1 0:42 / /mnt/c\rd rw - nfs server:/other rw\n'
        '5 1 8:1 / /disk rw - ext4 /dev/sda1 rw\n'
    )
    _fake_linux_disks(monkeypatch, mounts, {'/sys/dev/block/8:1': '/sys/devices/sda/sda1'},
                      {'/sys/devices/sda/removable': '0'})
    assert frame_storage._local_mounts() == ['/', '/disk']
    for name in ('bad\udcff', 'a\u00a0b', 'c\rd'):
        assert not frame_storage._default_is_local(f'/mnt/{name}/tmp')


def _btrfs_subvolumes(monkeypatch, table, subvolumes):
    """Mount ``table`` and give each subvolume folder its own st_dev, as btrfs does."""
    subvolumes = [os.path.realpath(folder) for folder in subvolumes]

    class SubvolumeOs:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def stat(path, *args, **kwargs):
            info, resolved = list(os.stat(path, *args, **kwargs)), Path(os.path.realpath(path))
            info[2] = os.makedev(0, 100 + sum(resolved.is_relative_to(folder) for folder in subvolumes))
            return os.stat_result(info)

    entries = [([str(number), str(parent), device], (kind, source), os.path.realpath(mount))
               for number, parent, device, kind, source, mount in table]
    monkeypatch.setattr(frame_storage, '_iter_mountinfo', lambda: iter(entries))
    monkeypatch.setattr(frame_storage, 'os', SubvolumeOs())


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux mount table')
@pytest.mark.parametrize('over_cache, shared', [
    ([], True),
    ([(2, 1, '0:34', 'btrfs', '/dev/mapper/root')], True),
    ([(2, 1, '0:35', 'btrfs', '/dev/sdb1')], False),
    ([(2, 1, '0:34', 'btrfs', '/dev/mapper/root'), (3, 2, '0:40', 'nfs', 'server:/home')], False),
], ids=['nested', 'mounted', 'other-disk', 'covered-by-network'])
def test_user_cache_folder_in_a_btrfs_subvolume_shares_its_volume(monkeypatch, tmp_path, over_cache, shared):
    _, volume = _fake_volumes(monkeypatch, tmp_path, 0, 10000)
    cache = volume / 'user' / '.cache'
    cache.mkdir(parents=True)
    _deny_folder(monkeypatch, _app_folder(volume))
    monkeypatch.setattr(frame_storage, '_user_scratch_folder', lambda: str(cache / 'scratch'))
    _btrfs_subvolumes(monkeypatch, [(1, 0, '0:34', 'btrfs', '/dev/mapper/root', volume),
                                    *((*mount, cache) for mount in over_cache)], [cache])
    with frame_storage.scratch_directory():
        if shared:
            assert os.path.dirname(frame_storage.select_scratch(1000)) == str(cache / 'scratch')
        else:
            with pytest.raises(frame_storage.ScratchSpaceError):
                frame_storage.select_scratch(1000)
    assert (cache / 'scratch').exists() == shared


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux mount table')
def test_photos_in_a_btrfs_subvolume_use_their_own_disk_first(monkeypatch, tmp_path):
    work, data = tmp_path / 'work', tmp_path / 'data'
    photos = data / 'photos'
    work.mkdir()
    photos.mkdir(parents=True)
    monkeypatch.setattr(frame_storage, '_default_is_local', lambda _path: False)
    monkeypatch.setattr(frame_storage, '_local_mounts', lambda: [str(work), str(data)])
    monkeypatch.setattr(frame_storage, '_space', lambda _path: (None, 0, 10000))
    _btrfs_subvolumes(monkeypatch, [(1, 0, '0:34', 'btrfs', '/dev/sda1', work),
                                    (2, 0, '0:35', 'btrfs', '/dev/sdb1', data)], [photos])
    lookups, mount_of = [], frame_storage._mount_of
    monkeypatch.setattr(frame_storage, '_mount_of', lambda path: lookups.append(path) or mount_of(path))
    sources = [str(photos / f'frame{index}.tif') for index in range(200)]
    for source in sources:
        Path(source).touch()
    assert list(frame_storage._scratch_candidates(None, sources))[0] == str(data)
    assert len(lookups) < 10  # looked up per folder, not per photo
    with frame_storage.scratch_directory():
        assert os.path.dirname(frame_storage.select_scratch(1000, sources)) == _app_folder(data)


@pytest.mark.skipif(os.name == 'nt', reason='symbolic links')
def test_photo_linked_from_another_disk_does_not_count_for_the_folder_it_is_in(monkeypatch, tmp_path):
    data, photos = tmp_path / 'data', tmp_path / 'photos'
    for folder in (data, photos):
        folder.mkdir()
    (photos / 'frame.tif').touch()
    (data / 'own.tif').touch()
    (data / 'link.tif').symlink_to(photos / 'frame.tif')
    monkeypatch.setattr(frame_storage, '_default_is_local', lambda _path: False)
    monkeypatch.setattr(frame_storage, '_local_mounts', lambda: ['/', str(data)])

    class TwoDisks:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def stat(path, *args, **kwargs):
            info = list(os.stat(path, *args, **kwargs))
            info[2] = 2049 + Path(os.path.realpath(path)).is_relative_to(os.path.realpath(data))
            return os.stat_result(info)

    monkeypatch.setattr(frame_storage, 'os', TwoDisks())
    assert list(frame_storage._scratch_candidates(None, [str(data / 'link.tif')]))[0] == '/'
    assert list(frame_storage._scratch_candidates(None, [str(data / 'own.tif')]))[0] == str(data)
    assert list(frame_storage._scratch_candidates(None, [str(data / 'own.tif'), str(data / 'link.tif')]))[:2] == [str(data), '/']


def test_repeated_candidates_are_checked_for_ram_once(monkeypatch):
    checked = []
    monkeypatch.setattr(frame_storage, '_scratch_candidates', lambda *_: iter(['/data'] * 50 + ['/other']))
    monkeypatch.setattr(frame_storage, '_ram_backed_limit', lambda: 100)
    monkeypatch.setattr(frame_storage, '_ram_backed', lambda path: checked.append(path) or False)
    assert list(frame_storage._ordered_candidates(None, (), 1000)) == ['/data', '/other']
    assert checked == ['/data', '/other']


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux mount table')
def test_volume_checks_work_without_a_readable_mount_table(monkeypatch, tmp_path):
    def unreadable():
        raise PermissionError(errno.EACCES, 'mountinfo')

    _btrfs_subvolumes(monkeypatch, [], [])
    monkeypatch.setattr(frame_storage, '_iter_mountinfo', unreadable)
    assert frame_storage._scratch_volume(tmp_path) == os.makedev(0, 100)


def test_macos_recognizes_internal_fixed_volumes_only(monkeypatch, stand_in_volume_answers):
    disks = {'disk0s1': {'Internal': True, 'RemovableMedia': False, 'MountPoint': '/System/Volumes/Data'},
             'disk2s1': {'Internal': False, 'RemovableMedia': True, 'MountPoint': '/Volumes/USB'},
             'disk3s1': {'Internal': False, 'RemovableMedia': False, 'MountPoint': '/Volumes/Network'}}
    paths = {'/System/Volumes/Data/tmp': '/dev/disk0s1',
             '/private/var/folders/app/tmp': '/dev/disk0s1',
             '/Volumes/USB/tmp': '/dev/disk2s1',
             '/Volumes/Network/tmp': '/dev/disk3s1'}

    def diskutil(command, timeout, text=False):
        if command[0] == '/bin/df':
            return 'Filesystem 512-blocks Used Available Capacity Mounted on\n' + paths[command[-1]] + ' 100 1 99 1% /\n'
        if command[1] == 'list':
            return plistlib.dumps({'AllDisks': list(disks)})
        value = command[-1].removeprefix('/dev/')
        if value not in disks:
            raise subprocess.CalledProcessError(1, command)
        return plistlib.dumps(disks[value])

    monkeypatch.setattr(frame_storage, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(frame_storage, 'subprocess', SimpleNamespace(
        check_output=diskutil, SubprocessError=subprocess.SubprocessError))
    assert frame_storage._local_mounts() == ['/System/Volumes/Data']
    assert frame_storage._default_is_local('/System/Volumes/Data/tmp')
    assert frame_storage._default_is_local('/private/var/folders/app/tmp')
    assert not frame_storage._default_is_local('/Volumes/USB/tmp')
    assert not frame_storage._default_is_local('/Volumes/Network/tmp')


def test_macos_volume_answers_are_reused_until_the_mounted_volumes_change(monkeypatch, tmp_path, stand_in_volume_answers):
    temp, other = _real_folders(tmp_path, 'tmp', 'var')
    calls, table, _ = _macos_volume_queries(monkeypatch)
    assert [frame_storage._default_is_local(temp) for _ in range(5)] == [True] * 5
    assert len(calls) == 2
    first = frame_storage._local_mounts()
    assert first == ['/System/Volumes/Data', '/Volumes/Work']
    first.append('caller edit')
    assert frame_storage._local_mounts() == ['/System/Volumes/Data', '/Volumes/Work']
    assert len(calls) == 5
    assert frame_storage._default_is_local(other)
    assert len(calls) == 7

    table['signature'] = ((b'/', b'/dev/disk1', (1, 2)), (b'/Volumes/Camera', b'/dev/disk5', (5, 6)))
    assert frame_storage._default_is_local(temp)
    assert frame_storage._local_mounts() == ['/System/Volumes/Data', '/Volumes/Work']
    assert len(calls) == 12


def test_macos_volume_failures_are_asked_again(monkeypatch, tmp_path, stand_in_volume_answers):
    temp, _ = _real_folders(tmp_path, 'tmp', 'var')
    failing = {'disk0s1'}
    calls, _, _ = _macos_volume_queries(monkeypatch, fail_info=failing)
    assert not frame_storage._default_is_local(temp)
    assert frame_storage._local_mounts() == ['/Volumes/Work']
    asked = len(calls)
    failing.clear()
    assert frame_storage._default_is_local(temp)
    assert frame_storage._local_mounts() == ['/System/Volumes/Data', '/Volumes/Work']
    assert len(calls) == asked + 5
    assert frame_storage._default_is_local(temp)
    assert len(calls) == asked + 5


@pytest.mark.parametrize('error', [OSError('getfsstat failed'), AttributeError('getfsstat'),
                                   TypeError('no C library handle'), ValueError('bad count')])
def test_macos_volume_answers_are_not_kept_without_a_mount_signature(monkeypatch, tmp_path, stand_in_volume_answers, error):
    temp, _ = _real_folders(tmp_path, 'tmp', 'var')
    calls, _, _ = _macos_volume_queries(monkeypatch)
    monkeypatch.setattr(frame_storage, '_mount_table_signature', lambda: (_ for _ in ()).throw(error))
    assert frame_storage._default_is_local(temp)
    assert frame_storage._default_is_local(temp)
    assert len(calls) == 4


def test_macos_volume_answers_survive_concurrent_tile_threads(monkeypatch, tmp_path, stand_in_volume_answers):
    temp, _ = _real_folders(tmp_path, 'tmp', 'var')
    calls, _, _ = _macos_volume_queries(monkeypatch)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: frame_storage._default_is_local(temp), range(64)))
    assert answers == [True] * 64
    assert 2 <= len(calls) <= 16


def test_macos_locality_follows_a_retargeted_symbolic_link(monkeypatch, tmp_path, stand_in_volume_answers):
    calls, _, _ = _macos_volume_queries(monkeypatch)
    first, second = _real_folders(tmp_path, 'first', 'second')
    link = tmp_path / 'TMPDIR'
    link.symlink_to(first, target_is_directory=True)
    assert frame_storage._default_is_local(str(link))
    assert frame_storage._default_is_local(str(link))
    asked = len(calls)
    link.unlink()
    link.symlink_to(second, target_is_directory=True)
    assert frame_storage._default_is_local(str(link))
    assert len(calls) == asked + 2


def test_macos_paths_that_cannot_be_resolved_are_asked_each_time(monkeypatch, tmp_path, stand_in_volume_answers):
    calls, _, _ = _macos_volume_queries(monkeypatch)
    missing = str(tmp_path / 'missing')
    assert frame_storage._default_is_local(missing)
    assert frame_storage._default_is_local(missing)
    assert len(calls) == 4


@pytest.mark.skipif(sys.platform != 'darwin', reason='reads the macOS mount table')
def test_macos_mount_signature_lists_every_mounted_file_system():
    signature = frame_storage._mount_table_signature()
    mounted = {entry[0].decode() for entry in signature}
    assert '/' in mounted
    for line in subprocess.check_output(['/sbin/mount'], text=True).splitlines():
        assert line.split(' on ', 1)[1].rsplit(' (', 1)[0] in mounted
    assert all(len(entry[2]) == 2 for entry in signature)
    assert frame_storage._mount_table_signature() == signature


def test_collecting_snapshot_during_admission_reclaims_budget_without_deadlock(tmp_path):
    script = dedent('''
        import gc
        import sys
        import weakref
        import numpy as np
        from core import frame_storage as storage, resource_policy as policy

        snapshot = policy.ResourceSnapshot(available_ram=8 * 1024**3, total_ram=16 * 1024**3)
        policy.probe_memory = lambda: snapshot
        policy.FRAME_RAM_BUDGET_BYTES = 64
        storage.configure_storage_directory(sys.argv[1])
        gc.disable()
        first = storage.create_transient_frame((8, 8), np.uint8)
        assert not isinstance(first, np.memmap)
        reference = weakref.ref(first)
        cycle = [first]
        cycle.append(cycle)
        del first, cycle

        def collect_snapshot():
            gc.collect()
            assert reference() is None
            return snapshot

        policy.probe_memory = collect_snapshot
        saved = storage.store_frame(np.full((8, 8), 37, np.uint8))
        assert not isinstance(saved, np.memmap)
        view = saved[1:3, 1:3]
        del saved
        spilled = storage.create_transient_frame((1,), np.uint8)
        assert isinstance(spilled, np.memmap)
        np.testing.assert_array_equal(view, np.full((2, 2), 37, np.uint8))
        del view, spilled
        gc.collect()
        reclaimed = storage.create_transient_frame((8, 8), np.uint8)
        assert not isinstance(reclaimed, np.memmap)
    ''')
    completed = subprocess.run(
        [sys.executable, '-c', script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=20,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_flush_mapped_frame_handles_mapped_and_ram_arrays(tmp_path):
    assert frame_storage.flush_mapped_frame(np.zeros((4, 4, 3), np.uint8)) is False
    mapped_frame = frame_storage.create_frame((8, 8, 3), np.uint8, directory=str(tmp_path))
    with frame_storage.frame_region(mapped_frame, slice(0, 4), write=True) as region:
        region[...] = 19
    ro_view = frame_storage.open_frame(frame_storage.describe_frame(mapped_frame))
    try:
        assert frame_storage.flush_mapped_frame(ro_view) is False
        assert frame_storage.flush_mapped_frame(mapped_frame) is True
        assert np.all(mapped_frame[:4] == 19)
    finally:
        del ro_view, mapped_frame
        gc.collect()


# ---------------------------------------------------------------------------
# Mapped frame descriptions, transfer, ownership, and cleanup
# ---------------------------------------------------------------------------

def test_heap_arrays_have_no_mapping(tmp_path):
    assert frame_storage.describe_frame(np.zeros((4, 5, 3), np.uint16)) is None
    assert not frame_storage.owns_temp_file(tmp_path / 'ordinary-user-file.bin')


@pytest.mark.parametrize('is_mapped', [False, True])
def test_empty_structured_array_preserves_dtype(tmp_path, is_mapped):
    dtype = np.dtype([('row', '<u2'), ('value', '<f4')])
    if is_mapped:
        path = tmp_path / 'records.bin'
        value = np.memmap(path, mode='w+', dtype=dtype, shape=(2, 3))[:0]
    else:
        value = np.empty((0, 3), dtype=dtype)
    encoder = FrameEncoder(allow_shared_memory=False)
    try:
        decoded = FrameDecoder().decode(pickle.loads(pickle.dumps(encoder.encode(value))))
        assert decoded.shape == value.shape and decoded.dtype == dtype
        if is_mapped:
            assert not decoded.flags.writeable and path.is_file()
        else:
            assert not encoder.paths
    finally:
        encoder.close()


def test_encoder_context_retains_mapping_only_until_receiver_releases_it(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    pixels = np.arange(24, dtype=np.uint16).reshape(4, 6)
    encoder = FrameEncoder(allow_shared_memory=False)
    with encoder:
        encoded = encoder.encode(pixels)
        path, = encoder.owned_paths
        assert Path(path).is_file()
        received = FrameDecoder().decode(encoded)
    np.testing.assert_array_equal(received, pixels)
    del received
    gc.collect()
    assert not Path(path).exists()


@pytest.mark.parametrize('layout', ['crop', 'transpose', 'reverse', 'strided'])
def test_uint16_mapped_views_roundtrip_without_copy(tmp_path, layout):
    frame_storage.configure_storage_directory(tmp_path)
    source = np.arange(12 * 10 * 3, dtype=np.uint16).reshape(12, 10, 3)
    mapped_frame = frame_storage.store_frame(source, prefer_ram=False)
    path = mapped_frame.filename
    views = {
        'crop': mapped_frame[2:9, 3:8],
        'transpose': mapped_frame.transpose(1, 0, 2),
        'reverse': mapped_frame[::-1, ::-1],
        'strided': mapped_frame[::2, ::3, ::2],
    }
    view = views[layout]
    description = frame_storage.describe_frame(view)
    assert description is not None and description['path'] == path
    assert description['shape'] == view.shape and description['strides'] == view.strides
    assert description['dtype'] == np.dtype(np.uint16).str
    pointer = view.__array_interface__['data'][0]
    base = mapped_frame.__array_interface__['data'][0]
    assert description['offset'] == pointer - base + mapped_frame.offset
    reopened = frame_storage.open_frame(description)
    assert reopened.dtype == np.uint16 and reopened.shape == view.shape and not reopened.flags.writeable
    np.testing.assert_array_equal(reopened, view)
    if layout == 'reverse':
        assert any(stride < 0 for stride in description['strides'])
    with pytest.raises(ValueError):
        reopened.flat[0] = 0
    del reopened, view, views, description
    gc.collect()
    assert os.path.exists(path)
    del mapped_frame
    gc.collect()
    assert not os.path.exists(path)


def test_reopened_views_keep_absolute_offsets(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    source = np.arange(7 * 9 * 2, dtype=np.uint16).reshape(7, 9, 2)
    mapped_frame = frame_storage.store_frame(source, prefer_ram=False)
    path = mapped_frame.filename
    outer = frame_storage.open_frame(frame_storage.describe_frame(mapped_frame))
    inner = outer[1:-1, ::2]
    description = frame_storage.describe_frame(inner)
    assert description is not None and description['path'] == path
    reopened = frame_storage.open_frame(description)
    np.testing.assert_array_equal(reopened, inner)
    del reopened, inner, outer, description
    gc.collect()
    assert os.path.exists(path)
    del mapped_frame
    gc.collect()
    assert not os.path.exists(path)


@pytest.mark.parametrize('filename', ['user-frame.bin', 'openfocus-frame-user-owned.bin'])
def test_borrowed_user_mapping_is_never_unlinked(tmp_path, filename):
    path = tmp_path / filename
    user = np.memmap(path, dtype=np.uint16, mode='w+', shape=(6, 4))
    user[:] = np.arange(24, dtype=np.uint16).reshape(6, 4)
    user.flush()
    description = frame_storage.describe_frame(user)
    assert description is not None
    expected = np.array(user)
    del user
    gc.collect()
    reopened = frame_storage.open_frame(description)
    np.testing.assert_array_equal(reopened, expected)
    del reopened
    gc.collect()
    assert path.exists() and not frame_storage.owns_temp_file(path)


def test_owned_reopen_deletes_after_the_last_owner(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    mapped_frame = frame_storage.create_frame((8,), np.uint16)
    path = mapped_frame.filename
    reopened = frame_storage.open_frame(frame_storage.describe_frame(mapped_frame), owned=True)
    del mapped_frame
    gc.collect()
    assert os.path.exists(path)
    del reopened
    gc.collect()
    assert not os.path.exists(path)


def test_duplicate_owners_and_disown_keep_the_file_until_manual_cleanup(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    mapped_frame = frame_storage.create_frame((8,), np.uint16)
    mapped_frame[:] = np.arange(8, dtype=np.uint16)
    path = mapped_frame.filename
    first = frame_storage.open_frame(frame_storage.describe_frame(mapped_frame), owned=True)
    second = frame_storage.open_frame(frame_storage.describe_frame(mapped_frame[::-1]), owned=True)
    frame_storage.disown_temp_files([path])
    for holder in ('mapped_frame', 'first', 'second'):
        if holder == 'mapped_frame':
            del mapped_frame
        elif holder == 'first':
            del first
        else:
            del second
        gc.collect()
        assert os.path.exists(path)
    os.unlink(path)


def test_disowning_still_releases_scratch_reference(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    directory = tmp_path / 'owned-scratch'
    directory.mkdir()
    state = frame_storage._Scratch()
    state.directory = str(directory)
    state.owned = True
    mapped_frame = frame_storage.run_with_scratch(state, frame_storage.create_frame, (4,), np.uint16)
    path = mapped_frame.filename
    assert state.live == 1
    frame_storage.disown_temp_files([path])
    del mapped_frame
    gc.collect()
    assert state.live == 0 and os.path.exists(path)
    state.close()
    assert directory.exists()
    os.unlink(path)
    os.rmdir(directory)


@pytest.mark.parametrize('has_foreign_file', [False, True])
def test_cleanup_directory_removal_respects_foreign_files(tmp_path, has_foreign_file):
    frame_storage.configure_storage_directory(tmp_path)
    directory = tmp_path / 'scratch-dir'
    directory.mkdir()
    sentinel = directory / 'keep.txt'
    if has_foreign_file:
        sentinel.write_text('keep')
    mapped_frame = frame_storage.create_frame((2, 3), np.uint16, directory=str(directory))
    path = mapped_frame.filename
    description = frame_storage.describe_frame(mapped_frame)
    description['cleanup_directory'] = str(directory)
    reopened = frame_storage.open_frame(description, owned=True)
    del mapped_frame
    gc.collect()
    assert os.path.exists(path)
    del reopened
    gc.collect()
    assert not os.path.exists(path)
    if has_foreign_file:
        assert sentinel.exists() and directory.exists()
    else:
        assert not directory.exists()


def test_observer_reports_creation_and_failed_observer_removes_partial_file(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    seen, produced = [], []
    with frame_storage.observe_temp_files(lambda path: seen.append((path, os.path.getsize(path)))):
        thread = threading.Thread(target=lambda: produced.append(frame_storage.create_frame((1024,), np.uint16)))
        thread.start()
        thread.join()
    mapped_frame = produced.pop()
    path = mapped_frame.filename
    assert seen == [(path, 0)] and frame_storage.owns_temp_file(path)
    del mapped_frame
    gc.collect()
    assert not os.path.exists(path)

    observed = []

    def reject(obs_path):
        observed.append(obs_path)
        raise RuntimeError(f'cannot observe {obs_path}')

    with pytest.raises(RuntimeError), frame_storage.observe_temp_files(reject):
        frame_storage.create_frame((4,), np.uint8)
    assert len(observed) == 1 and not os.path.exists(observed[0])
    assert not list(tmp_path.glob('openfocus-frame-*'))


@pytest.mark.parametrize('change', ['negative-shape', 'text-shape', 'past-end'])
def test_open_frame_validates_numeric_layout_and_file_span(tmp_path, change):
    frame_storage.configure_storage_directory(tmp_path)
    mapped_frame = frame_storage.create_frame((4, 5), np.uint16)
    path = mapped_frame.filename
    description = frame_storage.describe_frame(mapped_frame)
    if change == 'negative-shape':
        description['shape'] = (-1, 5)
    elif change == 'text-shape':
        description['shape'] = ('4', 5)
    else:
        description['offset'] = os.path.getsize(path)
    with pytest.raises(ValueError):
        frame_storage.open_frame(description)
    del mapped_frame
    gc.collect()
    assert not os.path.exists(path)


def test_tracked_preview_shares_owners_and_the_cleanup_directory(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    directory = tmp_path / 'preview-scratch'
    directory.mkdir()
    fd, path = frame_storage._frame_file(str(directory), 4, prefix='openfocus-preview-')
    with os.fdopen(fd, 'wb') as stream:
        stream.write(b'abcd')

    class Holder:
        pass

    first, second = Holder(), Holder()
    frame_storage.track_temp_file(first, path, cleanup_directory=str(directory))
    frame_storage.track_temp_file(second, path)
    assert frame_storage.owns_temp_file(path)
    del first
    gc.collect()
    assert os.path.exists(path)
    del second
    gc.collect()
    assert not os.path.exists(path) and not directory.exists()


def test_ram_snapshot_reports_live_transient_reservations(monkeypatch):
    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _snapshot: 1 << 20)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: SimpleNamespace(ram_known=True))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda size, snapshot=None: size)
    before = frame_storage.ram_snapshot_bytes()
    frame = frame_storage._try_ram_frame((512,), np.uint16)
    assert frame is not None and frame.flags.owndata
    assert frame_storage.ram_snapshot_bytes() == before + 1024
    del frame
    gc.collect()
    assert frame_storage.ram_snapshot_bytes() == before


@pytest.mark.parametrize('source_kind', ['sequence', 'iterator'])
def test_materializing_reopened_strided_frames_reuses_owned_storage(tmp_path, source_kind):
    frame_storage.configure_storage_directory(tmp_path)
    pixels = np.arange(12 * 10 * 3, dtype=np.uint16).reshape(12, 10, 3)
    mapped_frame = frame_storage.store_frame(pixels, prefer_ram=False)
    path = mapped_frame.filename
    reopened = frame_storage.open_frame(frame_storage.describe_frame(mapped_frame[::-1, ::2]), owned=True)
    expected = pixels[::-1, ::2].copy()
    argument = [reopened] if source_kind == 'sequence' else iter((reopened,))
    result = materialize_frames(argument, prefer_ram=False)
    registry = Path(scratch_registry._handle_path)
    assert set(tmp_path.iterdir()) == {Path(path), registry.parent}
    assert set(registry.parent.iterdir()) == {registry}
    assert path in registry.read_text(encoding='utf-8').splitlines()
    assert frame_storage.describe_frame(result[0])['path'] == path
    assert result[0].strides == reopened.strides
    del argument, reopened, mapped_frame
    gc.collect()
    assert os.path.exists(path)
    np.testing.assert_array_equal(result[0], expected)
    del result
    gc.collect()
    assert not os.path.exists(path) and registry.exists()


# ---------------------------------------------------------------------------
# Large-chunk writes and read-ahead hinting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape,dtype,transform', [
    ((7, 11), np.uint8, 'plain'),
    ((5, 6, 3), np.uint16, 'plain'),
    ((5, 6, 3), np.uint16, 'reversed'),
    ((5, 6, 3), '>u2', 'reversed'),
    ((4, 5), 'datetime64[ns]', 'reversed'),
    ((8, 30, 3), np.uint16, 'strided'),
    ((9, 4), np.float32, 'fortran'),
    ((13, 5, 1), np.uint16, 'drop'),
    ((0, 4, 3), np.uint8, 'plain'),
])
def test_write_frame_writes_what_tofile_writes(tmp_path, monkeypatch, shape, dtype, transform):
    rng = np.random.default_rng(5)
    image = (rng.random(size=shape).astype(np.float32) if dtype == np.float32
             else rng.integers(0, 65536, size=shape, dtype=np.uint16).astype(dtype))
    if transform == 'reversed':
        image = image[..., ::-1]
    elif transform == 'strided':
        image = np.repeat(np.repeat(image, 3, axis=1), 2, axis=0)[:, ::3, :]
    elif transform == 'fortran':
        image = np.asfortranarray(image)
    elif transform == 'drop':
        image = image[..., 0]
    monkeypatch.setattr(frame_storage, '_WRITE_CHUNK_BYTES', 13)
    expected = tmp_path / 'expected.bin'
    image.tofile(str(expected))
    target = tmp_path / 'actual.bin'
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0))
    try:
        frame_storage.write_frame(descriptor, image)
    finally:
        os.close(descriptor)
    assert image.dtype == dtype
    assert target.read_bytes() == expected.read_bytes()


def test_write_frame_short_writes_stalled_and_object_arrays(tmp_path, monkeypatch):
    image = np.arange(3000, dtype=np.uint16).reshape(10, 300)
    real_write = os.write
    sizes = []

    def short_write(descriptor, data):
        sizes.append(len(data))
        return real_write(descriptor, bytes(data[:777]))

    monkeypatch.setattr(frame_storage.os, 'write', short_write)
    target = tmp_path / 'short.bin'
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0))
    try:
        frame_storage.write_frame(descriptor, image)
    finally:
        os.close(descriptor)
    assert sizes == [6000 - i * 777 for i in range(8)]
    assert np.frombuffer(target.read_bytes(), dtype=np.uint16).tolist() == image.ravel().tolist()

    monkeypatch.setattr(frame_storage.os, 'write', lambda _d, _data: 0)
    descriptor = os.open(tmp_path / 'stalled.bin', os.O_WRONLY | os.O_CREAT | getattr(os, 'O_BINARY', 0))
    try:
        with pytest.raises(OSError, match='no progress'):
            frame_storage.write_frame(descriptor, np.ones((2, 2), np.uint8))
    finally:
        os.close(descriptor)

    obj_path = tmp_path / 'objects.bin'
    with obj_path.open('wb', buffering=0) as stream, pytest.raises(OSError, match='object arrays'):
        frame_storage.write_frame(stream.fileno(), np.array([None], dtype=object))
    assert obj_path.stat().st_size == 0


def test_stored_mapped_frame_round_trips_a_reversed_view(tmp_path):
    frame_storage.configure_storage_directory(tmp_path)
    source = np.arange(3 * 4 * 3, dtype=np.uint16).reshape(3, 4, 3)
    mapped_frame = frame_storage.store_frame(source[..., ::-1], prefer_ram=False)
    assert isinstance(mapped_frame, np.memmap)
    np.testing.assert_array_equal(np.asarray(mapped_frame), source[..., ::-1])


@pytest.mark.parametrize('preview', [False, True])
def test_partial_scratch_write_discards_file(tmp_path, monkeypatch, preview):
    def disk_full(fd, _image):
        os.write(fd, b'\x01')
        raise OSError(errno.ENOSPC, 'disk full during frame write')

    frame_storage.configure_storage_directory(tmp_path)
    monkeypatch.setattr(frame_storage, 'write_frame', disk_full)
    image = np.ones((5, 6, 3), np.uint16)
    observed = []
    with frame_storage.observe_temp_files(observed.append), pytest.raises(frame_storage.ScratchSpaceError) as failure:
        if preview:
            store_preview(image)
        else:
            frame_storage.store_frame(image, prefer_ram=False)
    assert failure.value.required == image.nbytes
    assert failure.value.__cause__.errno == errno.ENOSPC
    path, = observed
    assert not os.path.exists(path) and not frame_storage.owns_temp_file(path)


def test_mapped_extent_and_mapped_pixels_contracts(mapped, monkeypatch):
    path, array = mapped
    assert frame_storage._mapped_extent(array) == (str(path), 4096, array.nbytes)
    rows = array[10:20]
    assert frame_storage._mapped_extent(rows) == (str(path), 4096 + 10 * 30 * 3 * 2, rows.nbytes)
    assert frame_storage._mapped_extent(array[..., ::-1]) == (str(path), 4096, array.nbytes)
    assert frame_storage._mapped_extent(array[:, 5:9, 1]) == (
        str(path), 4096 + (5 * 3 + 1) * 2, (39 * 30 * 3 + 3 * 3) * 2 + 2)
    assert frame_storage._mapped_extent(array[::-1, ::-2]) == (
        str(path), 4096 + 3 * 2, array.nbytes - 3 * 2)
    assert frame_storage._mapped_extent(np.zeros((4, 4), np.uint16)) is None
    assert frame_storage._mapped_extent(array[:0]) is None

    monkeypatch.delattr(np, 'byte_bounds', raising=False)
    assert frame_storage._mapped_extent(array[2:4]) == (str(path), 4096 + 2 * 180, 2 * 180)

    assert mapped_pixels(array) is array
    assert mapped_pixels(np.zeros(3)) is None
    assert mapped_pixels(PreparedFrame(source=array, processor=None, shape=array.shape,
                                       dtype=array.dtype)) is array
    retained = RetainedFrame(source=None, processor=None, shape=array.shape,
                             dtype=array.dtype, pixels=array)
    assert mapped_pixels(retained) is array


@pytest.mark.skipif(not hasattr(os, 'posix_fadvise'), reason='no posix_fadvise')
def test_read_ahead_hints_only_within_the_comfortable_memory_share(mapped, monkeypatch):
    _path, array = mapped
    hinted = []
    real_fadvise = os.posix_fadvise

    def record(fd, offset, length, advice):
        hinted.append((offset, length, advice))
        return real_fadvise(fd, offset, length, advice)

    monkeypatch.setattr(frame_storage, '_READ_AHEAD_PIECE', 4096)
    monkeypatch.setattr(frame_storage.os, 'posix_fadvise', record)
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: array.nbytes)
    assert not frame_storage.read_ahead(array)

    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 2 * array.nbytes)
    assert frame_storage.read_ahead(array)
    wait_until(lambda: sum(length for _, length, _ in hinted) >= array.nbytes, timeout=10.0)
    assert hinted[0] == (4096, 4096, os.POSIX_FADV_WILLNEED)
    assert sum(length for _, length, _ in hinted) == array.nbytes
    assert hinted[-1][0] + hinted[-1][1] == 4096 + array.nbytes
    assert not frame_storage.read_ahead(np.zeros((40, 30, 3), np.uint16))


@pytest.mark.parametrize('prefetch', [False, True])
def test_frame_passes_hint_the_next_mapped_frame(tmp_path, monkeypatch, prefetch):
    frames = [np.memmap(tmp_path / f'{index}.bin', dtype=np.uint8, mode='w+', shape=(8, 8))
              for index in range(4)]
    items = [frames[0], np.zeros((8, 8), np.uint8), frames[2], frames[3]]
    hinted = []
    monkeypatch.setattr(frame_storage, 'read_ahead', lambda image: hinted.append(image) or True)
    kwargs = dict(enabled=True, max_in_flight=1) if prefetch else dict(enabled=False)
    seen = [(index, len(hinted)) for index, _ in _frame_prefetch._iter_prefetched(items, lambda i, _it, _c: i, **kwargs)]
    assert seen == [(0, 0), (1, 1), (2, 2), (3, 2)]
    assert hinted[0] is frames[2] and hinted[1] is frames[3]


def test_a_failed_hint_never_stops_a_pass(tmp_path, monkeypatch):
    frames = [np.memmap(tmp_path / f'{index}.bin', dtype=np.uint8, mode='w+', shape=(8, 8))
              for index in range(3)]
    monkeypatch.setattr(frame_storage, 'read_ahead',
                        lambda _image: (_ for _ in ()).throw(AttributeError('hint failed')))
    got = list(_frame_prefetch._iter_prefetched(frames, lambda index, _item, _c: index, enabled=False))
    assert got == [(0, 0), (1, 1), (2, 2)]


def test_read_ahead_is_safe_for_mapped_frames(mapped, monkeypatch):
    """L6b: read_ahead never raises for a mapped frame on any platform. POSIX
    queues a fadvise hint; Windows issues a PrefetchVirtualMemory hint."""
    _path, array = mapped
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 2 * array.nbytes)
    assert frame_storage.read_ahead(array) in (True, False)
    assert frame_storage.read_ahead(np.zeros((40, 30, 3), np.uint16)) is False


@pytest.mark.skipif(not hasattr(__import__('ctypes'), 'WinDLL'), reason='ctypes.WinDLL is Windows-only')
def test_prefetch_windows_swallows_a_missing_api(mapped, monkeypatch):
    """L6b: a kernel32 without PrefetchVirtualMemory (or any call failure)
    degrades to False instead of raising."""
    import ctypes

    _path, array = mapped

    class _NoPrefetch:
        def GetCurrentProcess(self):
            return None

    monkeypatch.setattr(ctypes, 'WinDLL', lambda *_a, **_k: _NoPrefetch())
    assert frame_storage._prefetch_windows(array, ('f', 0, array.nbytes)) is False


@pytest.mark.skipif(not hasattr(__import__('ctypes'), 'WinDLL'), reason='ctypes.WinDLL is Windows-only')
def test_prefetch_windows_hints_the_real_mapping(mapped):
    """L6b: on Windows the real PrefetchVirtualMemory call succeeds for the
    mapped frame and for a negative-stride view of it."""
    _path, array = mapped
    assert frame_storage._prefetch_windows(array, ('f', 0, array.nbytes)) is True
    assert frame_storage._prefetch_windows(array[::-1], ('f', 0, array.nbytes)) is True


def test_remove_defers_windows_lock_and_retries(monkeypatch):
    attempts = []

    def fake_unlink(path):
        attempts.append(path)
        if path == 'locked' and attempts.count('locked') == 1:
            raise PermissionError(13, 'mapping still open')

    monkeypatch.setattr(frame_storage.os, 'unlink', fake_unlink)
    frame_storage._deferred_removals.clear()
    frame_storage._remove('locked')
    assert frame_storage._deferred_removals == {'locked'}
    frame_storage._remove('free')
    assert frame_storage._deferred_removals == set()
    assert attempts == ['locked', 'locked', 'free']
    frame_storage._deferred_removals.clear()


def test_prefetch_macos_sends_bounded_rdadvise(monkeypatch):
    import struct
    import types
    calls = []

    def fake_fcntl(fd, command, arg):
        calls.append((fd, command, arg))
        return 0

    fake = types.ModuleType('fcntl')
    fake.F_RDADVISE = 42
    fake.fcntl = fake_fcntl
    monkeypatch.setitem(sys.modules, 'fcntl', fake)
    monkeypatch.setattr(frame_storage.os, 'open', lambda *_args: 7)
    monkeypatch.setattr(frame_storage.os, 'close', lambda _fd: None)

    assert frame_storage._prefetch_macos(('/tmp/x.bin', 4096, 1 << 20)) is True
    assert calls[0] == (7, 42, struct.pack('qi', 4096, 1 << 20))
    assert frame_storage._prefetch_macos(('/tmp/x.bin', 0, 1 << 40)) is True
    assert struct.unpack('qi', calls[1][2])[1] == 0x7FFFFFFF

    def failing(*_args):
        raise OSError(5, 'io')

    fake.fcntl = failing
    assert frame_storage._prefetch_macos(('/tmp/x.bin', 0, 1)) is False
