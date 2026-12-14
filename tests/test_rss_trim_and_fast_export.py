"""Working-set page release, throttled trimming, and parallel compressed TIFF export."""
import gc
import mmap
import os
import tempfile
import threading

import cv2
import numpy as np
import pytest
import tifffile

from core import frame_storage, resource_policy
from core.registration import RegistrationCancelled
from utils import image_utils, platform_utils


@pytest.fixture(autouse=True)
def isolated_storage_directory(monkeypatch, tmp_path):
    """Keep frame files on pytest's scratch directory, as other storage tests do."""
    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    monkeypatch.setattr(frame_storage, '_storage_notice_path', None)
    monkeypatch.setattr(frame_storage, '_storage_fallback_notifier', None)
    monkeypatch.setattr(frame_storage, '_released_pages', 0)
    frame_storage.configure_storage_directory(tmp_path)


def _parallel_tiff_resources(monkeypatch):
    """Give compressed TIFF export a deterministic multi-worker CPU/RAM picture."""
    monkeypatch.setattr(platform_utils, 'cpu_limits', lambda: (4, 8, 0, True))
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda snapshot: 64 * 1024 ** 2)


def test_release_frame_pages_reclaims_disk_backed_pages_without_losing_pixels():
    pixels = np.random.default_rng(7).integers(0, 65536, size=(96, 128, 3), dtype=np.uint16)
    frame = frame_storage.store_frame(pixels, prefer_ram=False)
    assert frame_storage.is_mapped_frame(frame)
    assert os.path.getsize(frame.filename) == frame.nbytes
    assert frame_storage.release_frame_pages(frame) is True
    np.testing.assert_array_equal(frame, pixels)  # pages fault back in, bytes intact
    frame[0, 0, 0] = 12345  # the mapping stays live and writable after release
    np.testing.assert_array_equal(frame[0, 0, 0], 12345)


def test_release_frame_pages_ignores_ram_arrays_and_closed_mappings(tmp_path):
    ram = np.arange(4096, dtype=np.uint16).reshape(64, 64)
    assert frame_storage.release_frame_pages(ram) is False
    handle, path = tempfile.mkstemp(dir=tmp_path)
    try:
        os.write(handle, bytes(8192))
        mapping = mmap.mmap(handle, 8192)
    finally:
        os.close(handle)
    mapping.close()
    assert frame_storage.release_frame_pages(mapping) is False
    stray = np.memmap(path, dtype=np.uint8, mode='r', shape=(8192,))
    stray._mmap.close()
    assert frame_storage.release_frame_pages(stray) is False


def test_trim_working_set_runs_cleanly_and_respects_its_interval():
    pixels = np.random.default_rng(8).integers(0, 256, size=(256, 256), dtype=np.uint8)
    frame = frame_storage.store_frame(pixels, prefer_ram=False)
    assert isinstance(frame_storage.trim_working_set(min_interval_s=0.0), bool)
    np.testing.assert_array_equal(frame, pixels)  # trimming never corrupts mapped data
    assert frame_storage.trim_working_set(min_interval_s=60.0) is False  # rate limited
    np.testing.assert_array_equal(frame, pixels)


def test_closing_a_large_owned_frame_trims_and_still_cleans_up(tmp_path, monkeypatch):
    gc.collect()  # settle finalizers from earlier tests before recording trims
    trims = []

    def record_trim(**kwargs):
        trims.append(kwargs)
        return True

    monkeypatch.setattr(frame_storage, 'trim_working_set', record_trim)
    baseline = len(trims)
    pixels = np.random.default_rng(14).integers(0, 65536, size=(8192, 4096), dtype=np.uint16)
    large = frame_storage.store_frame(pixels, prefer_ram=False)  # exactly 64 MiB
    large_path = large.filename
    del large
    gc.collect()
    assert not os.path.exists(large_path)  # frame cleanup still works
    assert len(trims) == baseline + 1  # closing a >= 64 MiB frame requests a throttled trim
    small = frame_storage.store_frame(np.zeros((64, 64), np.uint16), prefer_ram=False)
    small_path = small.filename
    del small
    gc.collect()
    assert not os.path.exists(small_path)
    assert len(trims) == baseline + 1  # small frames never trigger a trim


def test_frame_region_releases_large_read_only_pages_and_keeps_pixels_usable(monkeypatch):
    pixels = np.random.default_rng(13).integers(0, 65536, size=(4096, 4096), dtype=np.uint16)
    frame = frame_storage.store_frame(pixels, prefer_ram=False)  # exactly 32 MiB
    released = []
    original = frame_storage.release_frame_pages

    def record_release(target):
        released.append(target)
        return original(target)

    monkeypatch.setattr(frame_storage, 'release_frame_pages', record_release)
    with frame_storage.frame_region(frame, np.s_[...]) as region:
        np.testing.assert_array_equal(region, pixels)
    assert len(released) == 1
    assert released[0].nbytes >= 32 * 1024 * 1024
    np.testing.assert_array_equal(frame, pixels)  # data intact after release and region close
    with frame_storage.frame_region(frame, np.s_[:2048]) as band:
        np.testing.assert_array_equal(band, pixels[:2048])
    assert len(released) == 1  # regions below 32 MiB do not trigger a release


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('compression', [5, 8], ids=['lzw', 'deflate'])
def test_parallel_compressed_tiff_export_is_byte_identical_and_pixel_exact(tmp_path, monkeypatch, dtype, compression):
    _parallel_tiff_resources(monkeypatch)
    high = 256 if dtype == np.uint8 else 65536
    pixels = np.random.default_rng(11).integers(0, high, size=(2048, 1024, 3), dtype=dtype)
    thread_ids, lock = set(), threading.Lock()
    original = image_utils._compressed_tiff_strip

    def tracked(strip, params):
        with lock:
            thread_ids.add(threading.get_ident())
        return original(strip, params)

    monkeypatch.setattr(image_utils, '_compressed_tiff_strip', tracked)
    params = [cv2.IMWRITE_TIFF_COMPRESSION, compression]
    parallel = tmp_path / 'parallel.tif'
    assert image_utils.imwrite_auto(parallel, pixels, params, exif=b'', stream_tiff=True)
    assert len(thread_ids) > 1  # the bounded parallel window encoded strips concurrently
    thread_ids.clear()
    monkeypatch.setattr(platform_utils, 'cpu_limits', lambda: (1, 1, 0, True))
    sequential = tmp_path / 'sequential.tif'
    assert image_utils.imwrite_auto(sequential, pixels, params, exif=b'', stream_tiff=True)
    assert len(thread_ids) <= 1  # a one-worker cap stays on the sequential path
    assert parallel.read_bytes() == sequential.read_bytes()  # byte-identical output
    for path in (parallel, sequential):
        np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), pixels)
        with tifffile.TiffFile(path) as saved:
            assert len(saved.pages[0].dataoffsets) >= 4
            # BGR-convention pixels are stored as RGB-ordered samples in every mode.
            np.testing.assert_array_equal(saved.pages[0].asarray(), pixels[..., ::-1])


def test_parallel_compressed_tiff_export_honors_cancellation(tmp_path, monkeypatch):
    _parallel_tiff_resources(monkeypatch)
    pixels = np.random.default_rng(12).integers(0, 256, size=(2048, 1024, 3), dtype=np.uint8)
    path = tmp_path / 'existing.tif'
    path.write_bytes(b'keep-existing')
    cancelled, lock, state = threading.Event(), threading.Lock(), {'seen': 0}
    original = image_utils._compressed_tiff_strip

    def interrupting(strip, params):
        with lock:
            state['seen'] += 1
            if state['seen'] >= 5:
                cancelled.set()
        return original(strip, params)

    monkeypatch.setattr(image_utils, '_compressed_tiff_strip', interrupting)
    with pytest.raises(RegistrationCancelled):
        image_utils.imwrite_auto(
            path, pixels, [cv2.IMWRITE_TIFF_COMPRESSION, 5], exif=b'',
            should_cancel=cancelled.is_set, raise_on_error=True, stream_tiff=True)
    assert state['seen'] >= 5
    assert path.read_bytes() == b'keep-existing'
    assert set(tmp_path.iterdir()) == {path}