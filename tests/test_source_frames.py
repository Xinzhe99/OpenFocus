"""Original pixels are an explicit operation, independent of workspace previews."""

import cv2
import numpy as np
import pytest
from PIL import Image

from core import image_loader
from core import source_frames as sources


def _jpeg(tmp_path, name='原始图.jpg', shape=(900, 1200)):
    path = tmp_path / name
    y, x = np.indices(shape)
    pixels = np.stack((x % 251, y % 239, (x + y) % 241), axis=-1).astype(np.uint8)
    Image.fromarray(pixels).save(path, quality=95)
    return str(path)


def test_open_is_preview_only_with_original_metadata(tmp_path, monkeypatch):
    path = _jpeg(tmp_path)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('workspace open invoked original decoder')
    monkeypatch.setattr(image_loader, 'decode_image', forbidden)
    ok, message, frames, names = image_loader.ImageStackLoader().load_from_filepaths([path])
    assert ok, message
    assert names == ['原始图.jpg']
    assert frames[0].shape == (900, 1200, 3)
    preview = sources.display_image(frames[0])
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE
    assert preview.shape[:2] != frames[0].shape[:2]
    assert sources.SOURCE_CACHE.bytes == 0 or sources.SOURCE_CACHE.bytes <= sources.SOURCE_CACHE.max_bytes


@pytest.mark.parametrize('scaled_codec', [False, True])
def test_large_progressive_jpeg_import_builds_real_preview(tmp_path, monkeypatch, scaled_codec):
    if not scaled_codec:
        import sys
        monkeypatch.setitem(sys.modules, 'imagecodecs', None)
    path = tmp_path / 'progressive.jpg'
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (3200, 2400), (173, 92, 31)).save(path, progressive=True, subsampling=0, exif=exif)
    monkeypatch.setattr(image_loader, 'decode_image', lambda *_a, **_kw: pytest.fail('decoded original raster'))

    ok, message, frames, _ = image_loader.ImageStackLoader().load_from_filepaths([str(path)])
    assert ok, message
    frame, = frames
    assert frame.shape == (3200, 2400, 3) and frame.preview_is_available
    preview = sources.display_image(frame)
    assert preview.shape == (768, 576, 3)
    np.testing.assert_allclose(preview[384, 288], [31, 92, 173], atol=2)


@pytest.mark.parametrize('cached_frames', [1, 2])
def test_cache_releases_old_pixels_before_next_decode(tmp_path, monkeypatch, cached_frames):
    import weakref
    from utils.image_utils import imwrite_auto

    pixels = [np.full((32, 40, 3), value, np.uint16) for value in (257, 19001, 65001)]
    paths = [str(tmp_path / f'cache-{index}.png') for index in range(len(pixels))]
    for path, expected in zip(paths, pixels):
        assert imwrite_auto(path, expected)
    frames = [sources.scan_source(path, header_only=True)[0] for path in paths]
    cache = sources.FrameCache(cached_frames * pixels[0].nbytes)
    monkeypatch.setattr(sources, 'SOURCE_CACHE', cache)
    original = image_loader.decode_image
    decoded = []

    def decode(path, **kwargs):
        live_bytes = sum(image.nbytes for ref in decoded if (image := ref()) is not None)
        assert live_bytes + pixels[0].nbytes <= cache.max_bytes
        image = original(path, **kwargs)
        decoded.append(weakref.ref(image))
        return image

    monkeypatch.setattr(image_loader, 'decode_image', decode)
    for frame, expected in zip(frames, pixels):
        actual = sources.resolve_frame(frame)
        np.testing.assert_array_equal(actual, expected)
        del actual
    np.testing.assert_array_equal(sources.resolve_frame(frames[0]), pixels[0])


def test_oversized_frame_is_not_retained(tmp_path, monkeypatch):
    cache = sources.FrameCache(1)
    monkeypatch.setattr(sources, 'SOURCE_CACHE', cache)
    frame = sources.scan_source(_jpeg(tmp_path, shape=(30, 40)))[0]
    assert sources.resolve_frame(frame).shape == frame.shape
    assert cache.bytes == 0


def test_source_decode_reclaims_cache_when_headroom_is_low(tmp_path, monkeypatch):
    from core import resource_policy

    frame = sources.scan_source(_jpeg(tmp_path, shape=(30, 40)), header_only=True)[0]
    cache = sources.FrameCache(1024 * 1024)
    cache.put('old', np.zeros((30, 40, 3), np.uint8))
    monkeypatch.setattr(sources, 'SOURCE_CACHE', cache)
    snapshots = []

    def probe():
        snapshot = resource_policy.ResourceSnapshot()
        snapshots.append((snapshot, cache.bytes))
        return snapshot

    def admit(_required, *, snapshot):
        assert snapshot is snapshots[-1][0]
        if cache.bytes:
            raise resource_policy.ResourceLimitError('low memory')

    monkeypatch.setattr(resource_policy, 'probe_memory', probe)
    monkeypatch.setattr(resource_policy, 'require_memory', admit)

    assert sources.resolve_frame(frame).shape == frame.shape
    assert cache.get('old') is None
    assert [retained for _, retained in snapshots] == [30 * 40 * 3, 0]


@pytest.mark.parametrize('outcome', ['resume', 'cancel', 'exhausted'])
def test_source_decode_drains_concurrent_work_before_rejecting(tmp_path, monkeypatch, outcome):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from core import resource_policy
    from core.registration import RegistrationCancelled

    paths = [_jpeg(tmp_path, f'pressure-{index}.jpg', (30, 40)) for index in range(2)]
    frames = [sources.scan_source(path, header_only=True)[0] for path in paths]
    monkeypatch.setattr(sources, 'SOURCE_CACHE', sources.FrameCache(0))
    started, release, finished, rejected, cancelled = (Event() for _ in range(5))
    decoded = []

    def admit(_required, *, snapshot):
        if started.is_set() and (not finished.is_set() or outcome == 'exhausted'):
            rejected.set()
            raise resource_policy.ResourceLimitError('low memory')

    def decode(path, **_kwargs):
        decoded.append(path)
        if path == paths[0]:
            started.set()
            assert release.wait(5)
            finished.set()
        return np.zeros((30, 40, 3), np.uint8)

    monkeypatch.setattr(resource_policy, 'require_memory', admit)
    monkeypatch.setattr(image_loader, 'decode_image', decode)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(sources.resolve_frame, frames[0])
        try:
            assert started.wait(5)
            second = pool.submit(sources.resolve_frame, frames[1], should_cancel=cancelled.is_set)
            assert rejected.wait(5)
            if outcome == 'cancel':
                cancelled.set()
                with pytest.raises(RegistrationCancelled):
                    second.result(timeout=5)
            else:
                release.set()
                if outcome == 'exhausted':
                    with pytest.raises(resource_policy.ResourceLimitError, match='low memory'):
                        second.result(timeout=5)
                else:
                    assert second.result(timeout=5).shape == frames[1].shape
        finally:
            release.set()
        assert first.result(timeout=5).shape == frames[0].shape
    assert decoded == (paths if outcome == 'resume' else paths[:1])


def test_transforms_remain_lazy_then_materialize_exact_pixels(tmp_path, monkeypatch):
    path = _jpeg(tmp_path)
    frame = sources.scan_source(path)[0]
    original_decoder = image_loader.decode_image
    def forbidden(*_args, **_kwargs):
        raise AssertionError('transform decoded original pixels')
    monkeypatch.setattr(image_loader, 'decode_image', forbidden)
    rotated = sources.transform_frame(frame, 'rotate', code=cv2.ROTATE_90_CLOCKWISE)
    resized = sources.transform_frame(rotated, 'resize', width=450, height=600)
    assert resized.shape == (600, 450, 3)
    assert max(sources.display_image(resized).shape[:2]) <= sources.PREVIEW_EDGE
    monkeypatch.setattr(image_loader, 'decode_image', original_decoder)
    materialized = sources.materialize_frames([resized])
    expected = cv2.resize(cv2.rotate(original_decoder(path), cv2.ROTATE_90_CLOCKWISE),
                          (450, 600), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(materialized[0], expected)


def test_tiff_pages_keep_original_depth_and_page_identity(tmp_path, monkeypatch):
    path = str(tmp_path / '多页.tif')
    original = [np.full((48, 64, 3), value, np.uint16) for value in (1024, 50000)]
    import tifffile
    # OpenCV filename-based writers are not Unicode-safe on Windows; create
    # the actual requested container through Python's Unicode filesystem API.
    with tifffile.TiffWriter(path) as writer:
        for page in original:
            writer.write(page[:, :, ::-1], photometric='rgb')
    assert (tmp_path / '多页.tif').is_file()
    frames = sources.scan_source(path)
    assert [frame.page for frame in frames] == [0, 1]
    assert all(frame.dtype == np.uint16 for frame in frames)
    for frame, expected in zip(frames, original):
        np.testing.assert_array_equal(sources.resolve_frame(frame), expected)
    assert (tmp_path / '多页.tif').is_file()


@pytest.mark.parametrize('subifd', [False, True])
def test_reduced_tiff_preview_keeps_full_resolution_pages(tmp_path, subifd):
    import tifffile
    from core import batch_converter

    path = tmp_path / 'stack.tif'
    full = [np.full((60, 90, 3), (1000, 2000, value), np.uint16)
            for value in (3000, 5000)]
    thumbnail = np.full((20, 30, 3), (11, 22, 33), np.uint8)
    with tifffile.TiffWriter(path) as writer:
        for pixels in full:
            writer.write(pixels, photometric='rgb', compression='deflate', rowsperstrip=16,
                         subifds=1 if subifd else None,
                         extratags=[(274, 'H', 1, 6, False)])
            writer.write(thumbnail, photometric='rgb', subfiletype=1)
    frames = sources.scan_source(path)
    assert len(frames) == image_loader.count_frames(path) == batch_converter.page_count(path) == 2
    assert [frame.page for frame in frames] == ([0, 1] if subifd else [0, 2])
    for index, frame in enumerate(frames):
        assert frame.shape == (90, 60, 3)
        np.testing.assert_array_equal(sources.display_image(frame),
                                      cv2.rotate(thumbnail[:, :, ::-1], cv2.ROTATE_90_CLOCKWISE))
        np.testing.assert_array_equal(sources.resolve_frame(frame),
                                      cv2.rotate(full[index][:, :, ::-1], cv2.ROTATE_90_CLOCKWISE))
        np.testing.assert_array_equal(batch_converter._decode(str(path), index),
                                      cv2.rotate(full[index][:, :, ::-1], cv2.ROTATE_90_CLOCKWISE))


def test_incompatible_reduced_tiff_preview_falls_back_to_full_page(tmp_path):
    import tifffile
    path = tmp_path / 'incompatible.tif'
    pixels = np.full((40, 60, 3), (1000, 2000, 3000), np.uint16)
    with tifffile.TiffWriter(path) as writer:
        writer.write(pixels, photometric='rgb')
        writer.write(np.zeros((10, 10, 3), np.uint8), photometric='rgb', subfiletype=1)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.display_image(frame), pixels[:, :, ::-1])


def test_transparent_reduced_preview_does_not_hide_opaque_original(tmp_path):
    import tifffile
    path = tmp_path / 'alpha.tif'
    pixels = np.full((40, 60, 4), (1000, 2000, 3000, 65535), np.uint16)
    preview = np.full((20, 30, 4), (11, 22, 33, 0), np.uint8)
    with tifffile.TiffWriter(path) as writer:
        writer.write(pixels, photometric='rgb', extrasamples='unassalpha')
        writer.write(preview, photometric='rgb', extrasamples='unassalpha', subfiletype=1)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.display_image(frame), pixels[:, :, 2::-1])


def test_reduced_opaque_preview_does_not_hide_transparent_original(tmp_path):
    import tifffile
    path = tmp_path / 'transparent.tif'
    pixels = np.full((40, 60, 4), (1000, 2000, 3000, 65535), np.uint16)
    pixels[0, 0, 3] = 0
    preview = np.full((20, 30, 4), (11, 22, 33, 255), np.uint8)
    with tifffile.TiffWriter(path) as writer:
        writer.write(pixels, photometric='rgb', extrasamples='unassalpha')
        writer.write(preview, photometric='rgb', extrasamples='unassalpha', subfiletype=1)
    with pytest.raises(image_loader.UnsupportedTransparency):
        sources.scan_source(path)


def test_png_header_retains_rgb16_samples(tmp_path):
    path = str(tmp_path / '16位.png')
    original = np.full((48, 64, 3), (1000, 30000, 60000), np.uint16)
    ok, data = cv2.imencode('.png', original)
    assert ok
    data.tofile(path)
    frame = sources.scan_source(path)[0]
    assert frame.dtype == np.uint16
    np.testing.assert_array_equal(sources.resolve_frame(frame), original)


def test_changed_source_never_returns_cached_stale_pixels(tmp_path, monkeypatch):
    path = _jpeg(tmp_path, shape=(30, 40))
    frame = sources.scan_source(path)[0]
    sources.resolve_frame(frame)
    monkeypatch.setattr(sources, '_fingerprint', lambda _path: (0, 0))
    with pytest.raises(OSError, match='Source changed'):
        sources.resolve_frame(frame)


def test_pathless_result_arrays_remain_supported():
    image = np.full((24, 32, 3), 60000, np.uint16)
    assert sources.display_image(image) is image
    assert sources.resolve_frame(image) is image
    materialized = sources.materialize_frames([image])
    np.testing.assert_array_equal(materialized[0], image)


def test_materialize_parallel_window_preserves_order_and_progress(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from core import frame_storage
    from core import resource_policy

    paths = [_jpeg(tmp_path, f'parallel-{i}.jpg', (8, 10)) for i in range(4)]
    frames = [sources.scan_source(path, header_only=True)[0] for path in paths]
    monkeypatch.setattr(resource_policy, 'plan_execution', lambda *a, **k:
                        SimpleNamespace(workers=2, max_in_flight=2))
    second_started = threading.Event()
    lock = threading.Lock()
    active = peak = 0

    def decode(frame, *, should_cancel=None):
        nonlocal active, peak
        index = paths.index(frame.path)
        assert frame_storage._scratch.get() is not None
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if index == 0:
                assert second_started.wait(5)
            elif index == 1:
                second_started.set()
            return np.full(frame.shape, index, frame.dtype)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(sources, 'resolve_frame', decode)
    progress = []
    result = sources.materialize_frames(frames, progress_callback=lambda done, total:
                                        progress.append((done, total)))
    assert peak == 2
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    for index, image in enumerate(result):
        np.testing.assert_array_equal(
            image, np.full(frames[index].shape, index, frames[index].dtype))


def test_materialize_waits_for_running_decode_after_failure(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from core import resource_policy

    paths = [_jpeg(tmp_path, f'failure-{i}.jpg', (8, 10)) for i in range(2)]
    frames = [sources.scan_source(path, header_only=True)[0] for path in paths]
    monkeypatch.setattr(resource_policy, 'plan_execution', lambda *a, **k:
                        SimpleNamespace(workers=2, max_in_flight=2))
    started = threading.Event()
    completed = threading.Event()
    release = threading.Event()

    def decode(frame, *, should_cancel=None):
        if frame is frames[0]:
            started.set()
            assert release.wait(5)
            completed.set()
            return np.zeros(frame.shape, frame.dtype)
        assert started.wait(5)
        threading.Timer(0.1, release.set).start()
        raise ValueError('decode failure')

    monkeypatch.setattr(sources, 'resolve_frame', decode)
    with pytest.raises(ValueError, match='decode failure'):
        sources.materialize_frames(frames)
    assert completed.is_set()


def test_materialize_cancellation_waits_for_running_decode(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from core import resource_policy
    from core.registration import RegistrationCancelled

    paths = [_jpeg(tmp_path, f'cancel-{i}.jpg', (8, 10)) for i in range(2)]
    frames = [sources.scan_source(path, header_only=True)[0] for path in paths]
    monkeypatch.setattr(resource_policy, 'plan_execution', lambda *a, **k:
                        SimpleNamespace(workers=2, max_in_flight=2))
    cancelled = threading.Event()
    released = threading.Event()
    completed = threading.Event()
    started = threading.Barrier(2)

    def decode(frame, *, should_cancel=None):
        started.wait(timeout=5)
        if frame is frames[0]:
            cancelled.set()
            threading.Timer(0.1, released.set).start()
        assert released.wait(5)
        if frame is frames[1]:
            completed.set()
        return np.zeros(frame.shape, frame.dtype)

    monkeypatch.setattr(sources, 'resolve_frame', decode)
    progress = []
    with pytest.raises(RegistrationCancelled):
        sources.materialize_frames(frames, cancelled.is_set,
                                   progress_callback=lambda *args: progress.append(args))
    assert completed.is_set()
    assert not progress


def test_manifest_opens_before_remaining_previews(tmp_path, monkeypatch):
    paths = [_jpeg(tmp_path, f'{index}.jpg', (90, 120)) for index in range(4)]
    original = Image.Image.thumbnail
    previews = []
    def thumbnail(image, *args, **kwargs):
        previews.append(image.size)
        return original(image, *args, **kwargs)
    monkeypatch.setattr(Image.Image, 'thumbnail', thumbnail)
    ok, message, frames, _ = image_loader.ImageStackLoader().load_from_filepaths(paths)
    assert ok, message
    assert len(previews) == 1
    assert sources.preview_ready(frames[0])
    assert all(not sources.preview_ready(frame) for frame in frames[1:])


def test_preview_pixels_do_not_pin_all_frames_in_ram(tmp_path, monkeypatch):
    cache = sources.FrameCache(90 * 120 * 3)
    monkeypatch.setattr(sources, 'PREVIEW_CACHE', cache)
    frames = [sources.scan_source(_jpeg(tmp_path, f'{index}.jpg', (90, 120)))[0]
              for index in range(5)]
    assert all(isinstance(frame.preview, sources.PreviewPixels) for frame in frames)
    for frame in frames:
        preview = sources.display_image(frame)
        assert preview.shape == (90, 120, 3)
        assert cache.bytes <= cache.max_bytes
    # Disk-owned previews remain available after eviction, without decoding originals.
    assert sources.display_image(frames[0]).shape == (90, 120, 3)
    assert cache.bytes <= cache.max_bytes


def _fast_path_jpeg(tmp_path, name='fast.jpg', width=3200, height=2400, orientation=None):
    path = tmp_path / name
    params = {'progressive': False, 'subsampling': 0}
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        params['exif'] = exif
    Image.new('RGB', (width, height), (173, 92, 31)).save(path, **params)
    return str(path)


def test_fast_single_scan_jpeg_preview_matches_the_scan_path(tmp_path):
    path = _fast_path_jpeg(tmp_path, orientation=6)
    frame = sources.scan_source(path, header_only=True)[0]
    assert frame.preview is None and frame._jpeg_single_scan and frame._jpeg_components == 3
    preview = sources.ensure_preview(frame)
    reference = sources.scan_source(path)[0].preview.get()
    np.testing.assert_array_equal(preview, reference)
    assert preview.shape == (768, 576, 3)  # EXIF orientation 6 applied like the scan path
    assert frame.preview_is_available and not frame.preview_is_display


def test_fast_single_scan_jpeg_preview_rejects_a_changed_source(tmp_path, monkeypatch):
    path = _fast_path_jpeg(tmp_path, 'stale.jpg', width=2000, height=1500)
    frame = sources.scan_source(path, header_only=True)[0]
    assert frame._jpeg_single_scan
    with open(path, 'ab') as fh:
        fh.write(b'\x00')
    monkeypatch.setattr(sources, 'scan_source',
                        lambda *_args, **_kwargs: pytest.fail('a changed source must not be rescanned'))
    with pytest.raises(OSError, match='Source changed'):
        sources.ensure_preview(frame)
    assert frame.preview is None


def test_fast_single_scan_jpeg_preview_yields_to_a_patched_thumbnail(tmp_path, monkeypatch):
    path = _fast_path_jpeg(tmp_path, 'patched.jpg', width=2000, height=1500)
    frame = sources.scan_source(path, header_only=True)[0]
    scanned = []
    real_scan = sources.scan_source

    def recording_scan(scan_path, *args, **kwargs):
        scanned.append(scan_path)
        return real_scan(scan_path, *args, **kwargs)

    monkeypatch.setattr(sources, 'scan_source', recording_scan)
    original_thumbnail = Image.Image.thumbnail
    monkeypatch.setattr(Image.Image, 'thumbnail',
                        lambda image, *args, **kwargs: original_thumbnail(image, *args, **kwargs))
    preview = sources.ensure_preview(frame)
    assert scanned == [frame.path]
    np.testing.assert_array_equal(preview, real_scan(path)[0].preview.get())


def test_raw_manifest_does_not_unpack_sensor_or_postprocess(tmp_path, monkeypatch):
    from types import SimpleNamespace
    rawpy = pytest.importorskip('rawpy')
    path = tmp_path / '原生.raf'
    path.write_bytes(b'header fixture')
    opened = []
    class HeaderRaw:
        sizes = SimpleNamespace(width=80, height=60, raw_width=80, raw_height=60, pixel_aspect=1.0, flip=6)
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, filename): opened.append(filename)
        def unpack(self): raise AssertionError('manifest unpacked RAW sensor')
        def postprocess(self, **_kwargs): raise AssertionError('manifest demosaiced RAW')
        def extract_thumb(self): raise AssertionError('manifest decoded thumbnail before publication')
    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    monkeypatch.setattr(image_loader, 'is_raw_source', lambda _path: True)
    frame = sources.scan_source(str(path), header_only=True)[0]
    assert opened == [str(path)]
    assert frame.shape == (80, 60, 3)
    assert frame.orientation == 6 and frame.dtype == np.uint16
    assert not sources.preview_ready(frame)


def test_large_raw_missing_preview_never_unpacks_sensor(monkeypatch):
    from types import SimpleNamespace
    import rawpy
    from core import batch_converter
    monkeypatch.setattr(batch_converter, '_embedded_raw_jpegs', lambda _path, **_kwargs: iter(()))
    class LargeRaw:
        sizes = SimpleNamespace(width=8000, height=6000)
        def extract_thumb(self): raise rawpy.LibRawNoThumbnailError('no thumbnail')
        def unpack(self): raise AssertionError('large sensor unpack')
        def postprocess(self, **_kwargs): raise AssertionError('large RAW demosaic')
    preview = sources._raw_preview(LargeRaw(), 1, 'missing-preview.raf')
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE
    assert preview.dtype == np.uint8


def test_large_nondraft_preview_never_calls_pillow_decoder():
    class HeaderImage:
        mode = 'RGB'
        size = (20000, 12000)
        width, height = size
        def getbands(self): return ('R', 'G', 'B')
        def draft(self, *_args): return None
        def thumbnail(self, *_args): raise AssertionError('oversized PNG/BMP decode')
        def convert(self, *_args): raise AssertionError('oversized PNG/BMP pixel conversion')
    preview = sources._pil_preview(HeaderImage(), itemsize=2)
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE
    assert preview.dtype == np.uint8


def test_large_single_strip_tiff_preview_refuses_before_decode():
    from types import SimpleNamespace
    def forbidden(**_kwargs):
        raise AssertionError('oversized TIFF strip decoded')
    page = SimpleNamespace(imagelength=12000, imagewidth=20000, samplesperpixel=3,
                           parent=SimpleNamespace(filehandle=SimpleNamespace(path='header-only.tif')),
                           photometric=2,
                           planarconfig=1, dtype=np.dtype(np.uint16), is_memmappable=False,
                           is_tiled=False, rowsperstrip=12000, databytecounts=(1000,),
                           segments=forbidden)
    preview = sources._tiff_preview(page)
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE


def test_mappable_tiff_preview_samples_without_segment_decoder():
    from types import SimpleNamespace
    sample = np.array([[[1000, 2000, 3000]]], np.uint16)
    # Header/mock only: broadcast_to does not allocate this virtual sensor grid.
    mapped = np.broadcast_to(sample, (4000, 5000, 3))
    def asarray(*, out):
        assert out == 'memmap'
        return mapped
    def forbidden(**_kwargs): raise AssertionError('mapped TIFF invoked strip decoder')
    page = SimpleNamespace(imagelength=4000, imagewidth=5000, samplesperpixel=3,
                           parent=SimpleNamespace(filehandle=SimpleNamespace(path='mapped-header.tif')),
                           planarconfig=1, dtype=np.dtype(np.uint16), is_memmappable=True,
                           asarray=asarray, segments=forbidden, photometric=2)
    preview = sources._tiff_preview(page)
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE
    assert preview.dtype == np.uint16
    np.testing.assert_array_equal(preview[0, 0], [3000, 2000, 1000])


def test_oversized_progressive_jpeg_refuses_coefficient_allocation():
    class ProgressiveHeader:
        format = 'JPEG'
        filename = 'oversized.jpg'
        mode = 'RGB'
        size = (16000, 12000)
        width, height = size
        info = {'progressive': True}
        def getbands(self): return ('R', 'G', 'B')
        def draft(self, _mode, target):
            self.width, self.height = target
        def thumbnail(self, *_args): raise AssertionError('progressive coefficient allocation')
        def convert(self, *_args): raise AssertionError('progressive pixels decoded')
    preview = sources._pil_preview(ProgressiveHeader())
    assert isinstance(preview, sources._UnavailablePreview)
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE


def test_small_lzw_preview_uses_bundled_opencv_codec(tmp_path, monkeypatch):
    import tifffile
    path = str(tmp_path / '压缩预览.tif')
    expected = np.full((24, 32, 3), (1000, 22000, 57000), np.uint16)
    ok, data = cv2.imencode('.tiff', expected, [cv2.IMWRITE_TIFF_COMPRESSION, 5])
    assert ok
    data.tofile(path)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('LZW preview required imagecodecs')
    monkeypatch.setattr(tifffile.TiffPage, 'segments', forbidden)
    frame = sources.scan_source(path)[0]
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)


@pytest.mark.parametrize('reader_orients', [False, True])
def test_rotated_lzw_preview_matches_oriented_dimensions(tmp_path, monkeypatch, reader_orients):
    import tifffile
    from types import SimpleNamespace
    from core import _source_frame_tiff
    from core.image_loader import _apply_orientation_value
    path = str(tmp_path / 'rotated-lzw.tif')
    rgb = np.arange(12 * 20 * 3, dtype=np.uint16).reshape(12, 20, 3)
    with tifffile.TiffWriter(path) as writer:
        writer.write(rgb, photometric='rgb', compression='lzw',
                     extratags=[(274, 'H', 1, 6, False)])
    raw = np.ascontiguousarray(rgb[:, :, ::-1])
    expected = _apply_orientation_value(raw, 6)
    decode = lambda *_a, **_k: (True, [expected if reader_orients else raw])
    monkeypatch.setattr(_source_frame_tiff, 'cv2',
                        SimpleNamespace(IMREAD_UNCHANGED=cv2.IMREAD_UNCHANGED, imdecodemulti=decode))
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        for preview in (sources._opencv_tiff_preview(page), sources._tiff_preview(page)):
            assert preview.shape == expected.shape == (20, 12, 3)
            np.testing.assert_array_equal(preview, expected)


def test_oversized_lzw_preview_never_calls_full_decoder(monkeypatch):
    from types import SimpleNamespace
    def forbidden(*_args, **_kwargs): raise AssertionError('oversized LZW decode')
    monkeypatch.setattr(cv2, 'imdecodemulti', forbidden)
    page = SimpleNamespace(imagelength=12000, imagewidth=20000, samplesperpixel=3,
                           parent=SimpleNamespace(filehandle=SimpleNamespace(path='lzw-header.tif')),
                           photometric=2,
                           planarconfig=1, dtype=np.dtype(np.uint16), compression=5, tags={})
    preview = sources._tiff_preview(page)
    assert isinstance(preview, sources._UnavailablePreview)


@pytest.mark.parametrize('orientation,code', [(3, cv2.ROTATE_180),
                                            (6, cv2.ROTATE_90_CLOCKWISE),
                                            (8, cv2.ROTATE_90_COUNTERCLOCKWISE)])
def test_tiff_orientation_is_applied_once_for_previews_and_originals(tmp_path, orientation, code):
    import tifffile
    path = str(tmp_path / f'orientation-{orientation}.tif')
    rgb = np.arange(12 * 20 * 3, dtype=np.uint16).reshape(12, 20, 3)
    with tifffile.TiffWriter(path) as writer:
        for offset in (0, 1000):
            writer.write(rgb + offset, photometric='rgb',
                         extratags=[(274, 'H', 1, orientation, False)])
    frames = sources.scan_source(path)
    for frame, offset in zip(frames, (0, 1000)):
        expected = cv2.rotate(np.ascontiguousarray((rgb + offset)[:, :, ::-1]), code)
        assert frame.shape == expected.shape
        np.testing.assert_array_equal(sources.display_image(frame), expected)
        np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


def _rgb16_png_with_exif(path, placement):
    from utils.image_utils import _png_insert_exif
    y, x = np.indices((12, 20), dtype=np.uint16)
    pixels = np.stack((x * 1800 + y * 101 + 123,
                       y * 2200 + x * 61 + 456,
                       (x + y) * 900 + 789), axis=-1).astype(np.uint16)
    ok, encoded = cv2.imencode('.png', pixels)
    assert ok
    png = encoded.tobytes()
    if placement is not None:
        exif = Image.Exif()
        exif[274], exif[271], exif[272] = 6, 'Header-only camera', 'RGB16 PNG'
        tiff_exif = exif.tobytes()[6:]  # PNG eXIf contains TIFF bytes, not Exif\0\0.
        prefixed = _png_insert_exif(png, tiff_exif)
        if placement == 'before':
            png = prefixed
        else:
            assert placement == 'after' and png[-8:-4] == b'IEND'
            chunk = prefixed[33:33 + 12 + len(tiff_exif)]
            png = png[:-12] + chunk + png[-12:]
    path.write_bytes(png)
    return pixels


@pytest.mark.parametrize('placement', [None, 'before', 'after'])
def test_rgb16_png_metadata_never_loads_pixels_and_originals_remain_exact(tmp_path, monkeypatch, placement):
    from PIL import PngImagePlugin
    from utils.image_utils import read_image_exif
    path = tmp_path / '带方向的16位.png'
    original = _rgb16_png_with_exif(path, placement)
    attempts = []
    def forbidden(image, *_args, **_kwargs):
        attempts.append(image.filename)
        raise AssertionError('PNG metadata loaded image pixels')
    with monkeypatch.context() as guard:
        guard.setattr(PngImagePlugin.PngImageFile, 'load', forbidden)
        with Image.open(path) as image:
            position = image.fp.tell()
            exif = read_image_exif(image)
            assert image.fp.tell() == position
            assert exif.get(274, 1) == (1 if placement is None else 6)
        frame = sources.scan_source(path, header_only=True)[0]
        metadata = image_loader._read_exif_bytes(str(path))
        assert attempts == []
        assert frame.dtype == np.uint16 and frame.preview is None
        assert frame.orientation == (1 if placement is None else 6)
        assert frame.shape == ((12, 20, 3) if placement is None else (20, 12, 3))
        if placement is None:
            assert metadata == b''
        else:
            exported = Image.Exif()
            exported.load(metadata)
            assert exported[271] == 'Header-only camera' and exported[272] == 'RGB16 PNG'
    expected = original if placement is None else cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)
    decoded = sources.resolve_frame(frame)
    assert decoded.dtype == np.uint16
    np.testing.assert_array_equal(decoded, expected)


@pytest.mark.parametrize('placement', [None, 'before', 'after'])
def test_png_stack_open_only_loads_the_first_preview_pixels(tmp_path, monkeypatch, placement):
    from pathlib import Path
    from PIL import PngImagePlugin
    paths = [tmp_path / f'帧-{index}.png' for index in range(3)]
    for path in paths:
        _rgb16_png_with_exif(path, placement)
    load = PngImagePlugin.PngImageFile.load
    decoded_paths = []
    def preview_only(image, *args, **kwargs):
        path = Path(image.filename)
        decoded_paths.append(path)
        if path != paths[0]:
            raise AssertionError('metadata decoded a non-selected PNG frame')
        return load(image, *args, **kwargs)
    monkeypatch.setattr(PngImagePlugin.PngImageFile, 'load', preview_only)
    ok, message, frames, _ = image_loader.ImageStackLoader().load_from_filepaths(
        [str(path) for path in paths])
    assert ok, message
    assert len(frames) == 3 and set(decoded_paths) == {paths[0]}
    assert sources.preview_ready(frames[0])
    assert all(not sources.preview_ready(frame) for frame in frames[1:])
    assert all(frame.dtype == np.uint16 for frame in frames)
    assert all(frame.shape == ((12, 20, 3) if placement is None else (20, 12, 3)) for frame in frames)


def test_raw_source_dimensions_are_header_only_and_unicode_safe(tmp_path, monkeypatch):
    from types import SimpleNamespace
    rawpy = pytest.importorskip('rawpy')
    path = tmp_path / '原生尺寸.raf'
    path.write_bytes(b'RAW header fixture')
    class HeaderRaw:
        sizes = SimpleNamespace(width=80, height=60)
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, filename):
            assert isinstance(filename, str) and filename == str(path)
        def open_buffer(self, *_args): raise AssertionError('RAW metadata read the complete encoded file')
        def unpack(self): raise AssertionError('RAW dimensions unpacked sensor pixels')
        def postprocess(self, **_kwargs): raise AssertionError('RAW dimensions demosaiced sensor pixels')
    def forbidden(*_args, **_kwargs):
        raise AssertionError('RAW dimensions used the unpacking convenience decoder')
    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    monkeypatch.setattr(rawpy, 'imread', forbidden)
    monkeypatch.setattr(image_loader, 'RAWPY_AVAILABLE', True)
    assert image_loader.source_dimensions(path) == (80, 60)


def _dng_preview_fixture(tmp_path, monkeypatch, *, bitmap=True, orientation=1,
                         compression=None, previews=None):
    """A real TIFF/DNG preview IFD beside a header-only 48MP CFA sensor."""
    from types import SimpleNamespace
    import tifffile
    rawpy = pytest.importorskip('rawpy')
    path = tmp_path / '大传感器预览.dng'
    rgb = np.arange(24 * 32 * 3, dtype=np.uint16).reshape(24, 32, 3) * 23
    previews = [rgb] if previews is None else previews
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 8), np.uint16), photometric=32803, subifds=len(previews),
                     extratags=[(50706, 'B', 4, (1, 4, 0, 0), False)])
        for preview in previews:
            writer.write(preview if bitmap else np.zeros(preview.shape[:2], np.uint16),
                         photometric='rgb' if bitmap else 32803, subfiletype=1,
                         compression=compression, rowsperstrip=4,
                         extratags=[(274, 'H', 1, orientation, False)])
    # Inflate only the sensor header. Preview data stay real and small; attempting
    # to decode the CFA strip would fail rather than allocate a giant fixture.
    with tifffile.TiffFile(path, mode='r+b') as tif:
        tif.pages[0].tags['ImageWidth'].overwrite(8000)
        tif.pages[0].tags['ImageLength'].overwrite(6000)
    class HeaderRaw:
        sizes = SimpleNamespace(width=8000, height=6000, raw_width=8000, raw_height=6000, pixel_aspect=1.0, flip=6)
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, filename): assert filename == str(path)
        def unpack(self): raise AssertionError('preview unpacked sensor')
        def postprocess(self, **_kwargs): raise AssertionError('preview demosaiced sensor')
        def extract_thumb(self): raise rawpy.LibRawNoThumbnailError('no embedded thumbnail')
    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    return path, rgb


def test_raw_bitmap_preview_uses_smaller_admitted_ifd(tmp_path, monkeypatch):
    from core import resource_policy
    large = np.full((512, 768, 3), (1000, 2000, 3000), np.uint16)
    small = np.arange(120 * 160 * 3, dtype=np.uint16).reshape(120, 160, 3)
    path, _ = _dng_preview_fixture(tmp_path, monkeypatch, previews=[large, small])
    def admit(required, **_kwargs):
        if required > 1024 * 1024:
            raise resource_policy.ResourceLimitError('preview admission')
        return 1024 * 1024
    monkeypatch.setattr(resource_policy, 'require_memory', admit)
    frame = sources.scan_source(path)[0]
    assert frame.preview_is_available and frame.shape == (8000, 6000, 3)
    expected = cv2.rotate(np.ascontiguousarray(small[:, :, ::-1]), cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(sources.display_image(frame), expected)


@pytest.mark.parametrize('orientation', [1, 3, 6, 8])
def test_large_dng_bitmap_subifd_is_real_oriented_display_only(tmp_path, monkeypatch, orientation):
    path, rgb = _dng_preview_fixture(tmp_path, monkeypatch, orientation=orientation)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('preview invoked full-resolution decoder')
    monkeypatch.setattr(image_loader, 'decode_image', forbidden)
    frame = sources.scan_source(path)[0]
    assert frame.shape == (8000, 6000, 3) and frame.dtype == np.uint16
    assert frame.preview_is_available and frame.preview_is_display
    assert frame.fingerprint == sources._fingerprint(path)
    expected = cv2.rotate(np.ascontiguousarray(rgb[:, :, ::-1]), cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    from core import resource_policy
    with monkeypatch.context() as guard:
        guard.setattr(resource_policy, 'require_memory', lambda *_args, **_kwargs: None)
        with pytest.raises(AssertionError, match='full-resolution'):
            sources.resolve_frame(frame)


def test_linear_raw_preview_uses_embedded_pixels_without_reloading_calibration(tmp_path, monkeypatch):
    from dataclasses import replace
    path, rgb = _dng_preview_fixture(tmp_path, monkeypatch)
    frame = sources.scan_source(path, header_only=True)[0]
    frame = replace(frame, linear_metadata=object())
    preview = sources.ensure_preview(frame)
    expected = cv2.rotate(np.ascontiguousarray(rgb[:, :, ::-1]), cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(preview, expected)
    assert frame.preview_is_display and frame.preview_is_available


def test_dng_cfa_pyramid_never_masquerades_as_display_pixels(tmp_path, monkeypatch):
    path, _ = _dng_preview_fixture(tmp_path, monkeypatch, bitmap=False)
    frame = sources.scan_source(path)[0]
    assert not frame.preview_is_available
    assert max(sources.display_image(frame).shape[:2]) <= sources.PREVIEW_EDGE


def test_dng_preview_cancellation_does_not_publish_partial_pixels(tmp_path, monkeypatch):
    import tifffile
    path, _ = _dng_preview_fixture(tmp_path, monkeypatch, compression='deflate')
    frame = sources.scan_source(path, header_only=True)[0]
    cancelled = False
    segments = tifffile.TiffPage.segments
    def cancel_between_segments(page, **kwargs):
        nonlocal cancelled
        for segment in segments(page, **kwargs):
            cancelled = True
            yield segment
    monkeypatch.setattr(tifffile.TiffPage, 'segments', cancel_between_segments)
    with pytest.raises(InterruptedError, match='cancelled'):
        sources.ensure_preview(frame, should_cancel=lambda: cancelled)
    assert frame.preview is None


def test_preview_rejects_source_replaced_between_identity_check_and_scan(tmp_path, monkeypatch):
    from dataclasses import replace
    path = _jpeg(tmp_path, shape=(30, 40))
    frame = sources.scan_source(path, header_only=True)[0]
    replacement = replace(sources.scan_source(path)[0], fingerprint=(1, 2))
    monkeypatch.setattr(sources, 'scan_source', lambda *_args, **_kwargs: [replacement])
    with pytest.raises(OSError, match='Source changed'):
        sources.ensure_preview(frame)
    assert frame.preview is None


def test_large_raf_embedded_jpeg_is_admitted_without_libraw_thumbnail(tmp_path):
    from io import BytesIO
    from types import SimpleNamespace
    import struct
    pytest.importorskip('rawpy')
    encoded = BytesIO()
    Image.new('RGB', (96, 64), (20, 80, 160)).save(encoded, format='JPEG')
    payload = encoded.getvalue()
    header = bytearray(92)
    header[:16] = b'FUJIFILMCCD-RAW '
    struct.pack_into('>II', header, 84, len(header), len(payload))
    path = tmp_path / '大传感器.raf'
    path.write_bytes(header + payload)
    class LargeRaw:
        sizes = SimpleNamespace(width=10000, height=10000)
        def extract_thumb(self): raise AssertionError('unadmitted LibRaw thumbnail')
    preview = sources._raw_preview(LargeRaw(), 6, path)
    with Image.open(BytesIO(payload)) as image:
        expected = cv2.rotate(np.asarray(image)[:, :, ::-1].copy(), cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(preview, expected)


@pytest.mark.parametrize('linear', [False, True])
def test_raf_manifest_uses_embedded_display_preview(tmp_path, monkeypatch, linear):
    from io import BytesIO
    from types import SimpleNamespace
    import struct
    rawpy = pytest.importorskip('rawpy')
    from utils import linear_dng

    encoded = BytesIO()
    Image.new('RGB', (96, 64), (20, 80, 160)).save(encoded, format='JPEG')
    payload = encoded.getvalue()
    header = bytearray(92)
    header[:16] = b'FUJIFILMCCD-RAW '
    struct.pack_into('>II', header, 84, len(header), len(payload))
    paths = [tmp_path / f'帧{i}.raf' for i in range(2)]
    for path in paths:
        path.write_bytes(header + payload)

    class HeaderRaw:
        sizes = SimpleNamespace(width=10000, height=8000, raw_width=10000, raw_height=8000, pixel_aspect=1.0, flip=0)
        rgb_xyz_matrix = np.eye(4, 3)
        camera_whitebalance = [2.0, 1.0, 1.5, 1.0]
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, _path): pass
        def unpack(self): pytest.fail('workspace import unpacked sensor')
        def postprocess(self, **_kwargs): pytest.fail('workspace import developed sensor')
        def extract_thumb(self): pytest.fail('workspace import extracted unbounded thumbnail')

    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    monkeypatch.setattr(linear_dng, '_camera_identity', lambda *_: ('FUJIFILM', 'Camera'))
    loader = image_loader.ImageStackLoader()
    result = (loader.load_linear_raw_stack(paths) if linear else
              loader.load_from_filepaths(paths, thread_count=1))
    assert result[0], result[1]
    frames = result[2]
    assert len(frames) == 2
    assert all(frame.shape == (8000, 10000, 3) and frame.dtype == np.uint16 for frame in frames)
    assert (frames[0].linear_metadata is not None) == linear
    assert frames[0].preview_is_available and frames[0].preview_is_display
    assert sources.display_image(frames[0]).shape == (64, 96, 3)
    assert frames[1].preview is None


@pytest.mark.parametrize('rows_per_strip', [1, 24])
def test_large_raw_lzw_thumbnail_uses_only_its_encoded_ranges(tmp_path, monkeypatch, rows_per_strip):
    import tifffile
    path = tmp_path / '大容器小缩略图.tif'
    expected = np.arange(24 * 32 * 3, dtype=np.uint16).reshape(24, 32, 3) * 19
    ok, encoded = cv2.imencode('.tiff', expected, [cv2.IMWRITE_TIFF_COMPRESSION, 5,
                                               cv2.IMWRITE_TIFF_ROWSPERSTRIP, rows_per_strip])
    assert ok
    path.write_bytes(encoded.tobytes())
    # A full-container admission would reject this file even though the real
    # compressed preview is tiny. Truncation extends without a giant allocation.
    with path.open('r+b') as stream:
        stream.truncate(sources.PREVIEW_DECODE_BUDGET)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('LZW thumbnail required optional tifffile codec')
    monkeypatch.setattr(tifffile.TiffPage, 'segments', forbidden)
    with tifffile.TiffFile(path) as tif:
        actual = sources._raw_lzw_preview(tif.pages[0])
    np.testing.assert_array_equal(actual, expected)


def test_camera_linear_processing_never_uses_embedded_display_samples(tmp_path, monkeypatch):
    from dataclasses import replace
    path, _ = _dng_preview_fixture(tmp_path, monkeypatch)
    display = sources.scan_source(path)[0]
    linear = replace(display, linear_metadata=object())
    calibrated = np.full((24, 32, 3), (123, 456, 789), np.uint16)
    calls = []
    def resolve(frame):
        calls.append(frame)
        return calibrated
    monkeypatch.setattr(sources, 'resolve_frame', resolve)
    np.testing.assert_array_equal(sources.processing_preview(linear), calibrated)
    assert calls == [linear]
    assert not np.array_equal(sources.display_image(linear), calibrated)


@pytest.mark.parametrize('offset,length', [(92, 33 * 1024 * 1024), (2**31, 100), (92, 0)])
def test_raf_preview_rejects_unbounded_or_invalid_encoded_range(tmp_path, monkeypatch, offset, length):
    import struct
    from core import batch_converter
    header = bytearray(92)
    header[:16] = b'FUJIFILMCCD-RAW '
    struct.pack_into('>II', header, 84, offset, length)
    path = tmp_path / 'invalid.raf'
    path.write_bytes(header)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('invalid JPEG payload was admitted')
    monkeypatch.setattr(batch_converter.resource_policy, 'require_memory', forbidden)
    assert list(batch_converter._embedded_raw_jpegs(path)) == []


def _preview_jpeg(color=(41, 91, 161)):
    from io import BytesIO
    with BytesIO() as output:
        Image.new('RGB', (8, 6), color).save(output, format='JPEG')
        return output.getvalue()


def _interchange_tiff(tmp_path, payloads, name='interchange.tif'):
    """TIFF IFD whose 513/514 tags point at independently encoded JPEGs."""
    import tifffile
    path = tmp_path / name
    count = len(payloads)
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((2, 2, 3), np.uint8), photometric='rgb',
                     extratags=[(513, 'I', count, (0,) * count, False),
                                (514, 'I', count, (0,) * count, False)])
    ranges = []
    with path.open('ab') as stream:
        for payload in payloads:
            ranges.append((stream.tell(), len(payload)))
            stream.write(payload)
    return path, ranges


def _set_interchange_tags(path, offsets, lengths):
    import tifffile
    with tifffile.TiffFile(path, mode='r+b') as tif:
        page = tif.pages[0]
        page.tags['JPEGInterchangeFormat'].overwrite(tuple(offsets))
        page.tags['JPEGInterchangeFormatLength'].overwrite(tuple(lengths))


@pytest.mark.parametrize('value,expected', [
    (163096, (163096,)),
    ((163096,), (163096,)),
    ((163096, 595456), (163096, 595456)),
    ([163096], (163096,)),
])
def test_tiff_offset_tags_accept_scalars_and_vectors(value, expected):
    from types import SimpleNamespace
    from core import batch_converter
    assert batch_converter._tiff_tag_integers(SimpleNamespace(value=value)) == expected


@pytest.mark.parametrize('value', [
    None, '', '163096', [], (), (163096, 'length'), (163096, 595456.5), (-1,),
])
def test_tiff_offset_tags_reject_malformed_values(value):
    from types import SimpleNamespace
    from core import batch_converter
    assert batch_converter._tiff_tag_integers(SimpleNamespace(value=value)) is None


def test_embedded_raw_jpegs_read_singleton_tuple_interchange_tags(tmp_path):
    import tifffile
    from core import batch_converter
    payload = _preview_jpeg()
    path, ranges = _interchange_tiff(tmp_path, [payload])
    _set_interchange_tags(path, (ranges[0][0],), (ranges[0][1],))
    with tifffile.TiffFile(path) as tif:
        # The real NEFs report these single-value tags as one-element tuples.
        assert tif.pages[0].tags['JPEGInterchangeFormat'].value == (ranges[0][0],)
    assert list(batch_converter._embedded_raw_jpegs(path)) == [payload]


def test_embedded_raw_jpegs_accept_paired_multiple_interchange_values(tmp_path):
    from core import batch_converter
    payloads = [_preview_jpeg((220, 30, 40)), _preview_jpeg((20, 180, 60))]
    path, ranges = _interchange_tiff(tmp_path, payloads)
    _set_interchange_tags(path, [item[0] for item in ranges], [item[1] for item in ranges])
    assert list(batch_converter._embedded_raw_jpegs(path)) == payloads


@pytest.mark.parametrize('offset_count,length_count', [(2, 1), (1, 2)])
def test_embedded_raw_jpegs_reject_unequal_interchange_vector_lengths(
        tmp_path, offset_count, length_count):
    from core import batch_converter
    payloads = [_preview_jpeg((220, 30, 40)), _preview_jpeg((20, 180, 60))]
    path, ranges = _interchange_tiff(tmp_path, payloads)
    _set_interchange_tags(path,
                          [item[0] for item in ranges[:offset_count]],
                          [item[1] for item in ranges[:length_count]])
    # Neither a truncated prefix nor one broadcast length may be admitted.
    assert list(batch_converter._embedded_raw_jpegs(path)) == []


def test_embedded_raw_jpegs_ignore_malformed_interchange_ranges(tmp_path):
    from core import batch_converter
    payload = _preview_jpeg()
    path, ranges = _interchange_tiff(tmp_path, [payload])
    offset, length = ranges[0]
    file_size = path.stat().st_size
    for bad_offset, bad_length in ((0, 8), (offset, 0), (file_size + 1024, length),
                                   (offset, 33 * 1024 * 1024)):
        _set_interchange_tags(path, (bad_offset,), (bad_length,))
        assert list(batch_converter._embedded_raw_jpegs(path)) == []


def test_embedded_raw_jpegs_cancel_before_reading_any_range(tmp_path):
    from core import batch_converter
    payload = _preview_jpeg()
    path, _ranges = _interchange_tiff(tmp_path, [payload])
    with pytest.raises(InterruptedError, match='cancelled'):
        next(batch_converter._embedded_raw_jpegs(path, should_cancel=lambda: True))


def test_scan_raw_libraw_unsupported_falls_back_to_embedded_preview(tmp_path):
    payload = _preview_jpeg()
    path, ranges = _interchange_tiff(tmp_path, [payload], name='unsupported.cr2')
    _set_interchange_tags(path, (ranges[0][0],), (ranges[0][1],))
    frames = sources.scan_source(str(path))
    assert len(frames) == 1
    assert frames[0].preview_is_available
    assert frames[0].shape == (6, 8, 3)
    assert sources.ensure_preview(frames[0]).shape == (6, 8, 3)


def test_scan_raw_libraw_unsupported_header_only_uses_tiff_dimensions(tmp_path):
    payload = _preview_jpeg()
    path, ranges = _interchange_tiff(tmp_path, [payload], name='unsupported.cr2')
    _set_interchange_tags(path, (ranges[0][0],), (ranges[0][1],))
    frames = sources.scan_source(str(path), header_only=True)
    assert len(frames) == 1
    assert frames[0].shape == (2, 2, 3)


def test_scan_linear_raw_libraw_unsupported_stays_strict(tmp_path):
    payload = _preview_jpeg()
    path, ranges = _interchange_tiff(tmp_path, [payload], name='unsupported.cr2')
    _set_interchange_tags(path, (ranges[0][0],), (ranges[0][1],))
    with pytest.raises(Exception):
        sources.scan_source(str(path), linear=True)


def _multiple_raw_jpegs(tmp_path, monkeypatch):
    """Real progressive and baseline JPEG strips in a RAW TIFF container."""
    from io import BytesIO
    from types import SimpleNamespace
    import tifffile
    rawpy = pytest.importorskip('rawpy')
    path = tmp_path / '多预览.dng'
    specs = [((1024, 768), True), ((160, 120), False)]
    payloads = []
    for size, progressive in specs:
        with BytesIO() as output:
            Image.new('RGB', size, (11, 41, 211)).save(output, format='JPEG', progressive=progressive)
            payloads.append(output.getvalue())
    # Start with ordinary tiny IFDs, then point their strips at the independently
    # encoded JPEGs. This creates real YCbCr JPEG pages without imagecodecs.
    with tifffile.TiffWriter(path) as writer:
        for _ in specs:
            writer.write(np.zeros((1, 1, 3), np.uint8), photometric='rgb')
    ranges = []
    with path.open('ab') as stream:
        for payload in payloads:
            ranges.append((stream.tell(), len(payload)))
            stream.write(payload)
    with tifffile.TiffFile(path, mode='r+b') as tif:
        for page, (size, _), (offset, length) in zip(tif.pages, specs, ranges):
            for name, value in (('ImageWidth', size[0]), ('ImageLength', size[1]),
                                ('Compression', 7), ('PhotometricInterpretation', 6),
                                ('StripOffsets', offset), ('StripByteCounts', length),
                                ('RowsPerStrip', size[1])):
                page.tags[name].overwrite(value)
    class HeaderRaw:
        sizes = SimpleNamespace(width=8000, height=6000, raw_width=8000, raw_height=6000, pixel_aspect=1.0, flip=6)
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, filename): assert filename == str(path)
        def unpack(self): raise AssertionError('JPEG preview unpacked sensor')
        def postprocess(self, **_kwargs): raise AssertionError('JPEG preview demosaiced sensor')
        def extract_thumb(self): raise AssertionError('JPEG preview used unadmitted LibRaw extraction')
    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    # Exercise the same coefficient-admission boundary with a smaller real
    # progressive image, avoiding a 144MB encoder allocation in the regression.
    monkeypatch.setattr(sources, 'PREVIEW_DECODE_BUDGET', 2 * 1024 * 1024)
    return path, payloads


@pytest.mark.parametrize('consumer', ['source', 'converter'])
def test_raw_consumers_try_smaller_jpeg_after_progressive_admission_refusal(tmp_path, monkeypatch, consumer):
    from io import BytesIO
    from PIL import JpegImagePlugin
    from core import batch_converter
    path, payloads = _multiple_raw_jpegs(tmp_path, monkeypatch)
    with Image.open(BytesIO(payloads[1])) as image:
        expected = image.transpose(Image.Transpose.ROTATE_270)
        if consumer == 'converter':
            expected.thumbnail((96, 72), Image.Resampling.LANCZOS)
        expected = np.asarray(expected).copy()
    loads = []
    original_load = JpegImagePlugin.JpegImageFile.load
    def admitted_only(image, *args, **kwargs):
        assert image.size != (1024, 768), 'rejected progressive JPEG decoded pixels'
        loads.append(image.size)
        return original_load(image, *args, **kwargs)
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, 'load', admitted_only)
    if consumer == 'source':
        frame = sources.scan_source(path)[0]
        assert frame.preview_is_available and frame.shape == (8000, 6000, 3)
        assert frame.fingerprint == sources._fingerprint(path)
        actual = sources.display_image(frame)[:, :, ::-1]
    else:
        actual = batch_converter.thumbnail_rgb(str(path))
    np.testing.assert_array_equal(actual, expected)
    assert (160, 120) in loads


def test_raw_jpeg_fallback_cancels_before_reading_next_preview(tmp_path, monkeypatch):
    path, _ = _multiple_raw_jpegs(tmp_path, monkeypatch)
    frame = sources.scan_source(path, header_only=True)[0]
    cancelled = False
    original = sources._pil_preview
    attempts = []
    def cancel_after_admission(image, **kwargs):
        nonlocal cancelled
        attempts.append(image.size)
        result = original(image, **kwargs)
        cancelled = True
        return result
    monkeypatch.setattr(sources, '_pil_preview', cancel_after_admission)
    with pytest.raises(InterruptedError, match='cancelled'):
        sources.ensure_preview(frame, should_cancel=lambda: cancelled)
    assert frame.preview is None and attempts == [(1024, 768)]


@pytest.mark.parametrize('scan', ['sequential', 'progressive', 'noninterleaved'])
def test_jpeg_resolution_and_ecc_budget_account_for_first_scan(tmp_path, scan):
    from core import registration

    path = tmp_path / 'source.jpg'
    width, height = 1536, 1024
    Image.new('RGB', (width, height)).save(path, progressive=scan == 'progressive', subsampling=0)
    if scan == 'noninterleaved':
        # Header-only fixture with one component in the first sequential scan.
        data = path.read_bytes()
        start = data.index(b'\xff\xda')
        path.write_bytes(data[:start + 2] + b'\x00\x08\x01' + data[start + 5:start + 7]
                         + b'\x00\x3f\x00')

    frame = sources.scan_source(path, header_only=True)[0]
    encoded = frame.fingerprint[0]
    assert frame._jpeg_single_scan is (scan == 'sequential')
    estimate = sources.frame_resolution_bytes(frame, metadata_only=True)
    ecc = registration._plan_jpeg_ecc(frame, 768)
    if scan == 'sequential':
        assert estimate < encoded + 3 * frame.nbytes
        assert ecc.workspace_bytes < encoded + frame.nbytes
    else:
        assert estimate >= encoded + 3 * frame.nbytes
        assert ecc.workspace_bytes >= encoded + 2 * frame.nbytes


def test_deferred_jpeg_perspective_admits_one_full_size_output(tmp_path):
    from dataclasses import replace
    from core import registration

    frame = sources.scan_source(_jpeg(tmp_path, shape=(24, 32)), header_only=True)[0]
    shape = (8736, 11648, 3)
    frame = replace(frame, shape=shape, native_shape=shape)
    identity = registration._perspective_source_file(frame, None)
    matrix = (1., 0., .25, 0., 1., .5, 0., 0., 1.)
    stage = registration.PerspectiveStage('ecc', (identity, identity), (matrix, matrix),
                                          ('float32', 'float32'), (0, 0, 0, 0), shape[1::-1])
    warped, _ = stage.apply([frame, frame], defer_warps=True)

    assert warped.nbytes <= warped.scratch_bytes < warped.nbytes * 2
    assert sources.frame_resolution_bytes(warped) < 832 * 1024 ** 2


@pytest.mark.parametrize('budget_mib', [2, 16])
def test_mapped_jpeg_perspective_stages_exact_exposure_under_memory_limit(tmp_path, monkeypatch, budget_mib):
    from core import frame_resolution_cache, frame_storage, registration, resource_policy

    jpeg = pytest.importorskip('imagecodecs')
    if not hasattr(getattr(jpeg.JPEG8, 'CS', None), 'EXT_BGR'):
        pytest.skip('imagecodecs lacks packed BGR JPEG output')
    first = tmp_path / 'detailed.jpg'
    pixels = np.random.default_rng(311).integers(0, 256, (768, 1024, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(first, quality=100, subsampling=0)
    second = tmp_path / 'darker.jpg'
    Image.new('RGB', (1024, 768), (49, 62, 75)).save(second)
    frames = [sources.scan_source(path, header_only=True)[0] for path in (first, second)]
    identities = tuple(registration._perspective_source_file(frame, None) for frame in frames)
    matrices = ((1., 0., -4., 0., 1., -2., 0., 0., 1.),
                (1., 0., -4.25, 0., 1., -2.125, 0.000001, 0., 1.))
    stage = registration.PerspectiveStage('ecc', identities, matrices, ('float32', 'float32'),
                                         (2, 762, 4, 1012), (1008, 760))
    warped = stage.apply(frames, defer_warps=True)
    expected = sources.match_exposure_frames(
        [frame.processor(image_loader.decode_image(frame.source.path)) for frame in warped],
        reference_index=0,
    )
    expected = [sources.resolve_frame(frame) for frame in expected]
    assert not np.array_equal(expected[1], warped[1].processor(image_loader.decode_image(second)))

    decode_into = image_loader._decode_jpeg_bgr_into
    paths = []

    def decode_mapped(path, encoded, destination):
        assert frame_storage.is_mapped_frame(destination)
        paths.append(path)
        return decode_into(path, encoded, destination)

    def decode_heap(*args, **kwargs):
        pytest.fail('Heap JPEG decoding exceeded the test budget')

    monkeypatch.setattr(image_loader, '_decode_jpeg_bgr_into', decode_mapped)
    monkeypatch.setattr(image_loader, 'decode_image', decode_heap)
    mib = 1024 ** 2
    limit = budget_mib * mib
    assert frames[0].fingerprint[0] > 2 * mib
    budget = resource_policy.ProcessBudget(limit, limit, frame_ram=2 * mib)
    with (resource_policy.process_budget(budget),
          frame_storage.scratch_directory(explicit_directory=str(tmp_path)),
          frame_resolution_cache.render_scope(frames) as scope):
        with scope.reuse_only(), sources.without_source_cache_growth():
            matched = sources.match_exposure_frames(warped, reference_index=0)
            staged = sources.materialize_for_repeated_access(matched, required=True)
        # The reference can be resolved again because this job keeps no
        # one-use aligned inputs in the resolution cache.
        assert set(paths) == {frame.path for frame in frames}
        for snapshot, pixels in zip(staged, expected):
            assert isinstance(snapshot, sources.PreparedFrame)
            actual = sources.resolve_frame(snapshot)
            assert frame_storage.is_mapped_frame(actual)
            np.testing.assert_array_equal(actual, pixels)
    with open(second, 'ab') as stream:
        stream.write(b'changed')
    with pytest.raises(OSError, match='Source changed'):
        sources.resolve_frame(staged[1])


@pytest.mark.parametrize('cancel_decode', [False, True])
def test_mapped_jpeg_perspective_stops_when_decode_cannot_finish(tmp_path, monkeypatch, cancel_decode):
    from core import frame_storage, registration, resource_policy

    frame = sources.scan_source(_jpeg(tmp_path, shape=(768, 1024)), header_only=True)[0]
    identity = registration._perspective_source_file(frame, None)
    matrix = (1., 0., 0., 0., 1., 0., 0., 0., 1.)
    stage = registration.PerspectiveStage('ecc', (identity, identity), (matrix, matrix),
                                         ('float32', 'float32'), (0, 0, 0, 0), (1024, 768))
    warped, _ = stage.apply([frame, frame], defer_warps=True)
    cancelled = False
    attempts = []

    def stop_decode(path, encoded, destination):
        nonlocal cancelled
        assert frame_storage.is_mapped_frame(destination)
        attempts.append(path)
        cancelled = cancel_decode
        return cancel_decode

    def unexpected_warp(*args, **kwargs):
        pytest.fail('Warp started without a successful, current decode')

    monkeypatch.setattr(image_loader, '_decode_jpeg_bgr_into', stop_decode)
    monkeypatch.setattr(registration.PerspectiveWarp, '_call_mapped_jpeg', unexpected_warp)
    limit = 2 * 1024 ** 2
    error = registration.RegistrationCancelled if cancel_decode else resource_policy.ResourceLimitError
    with (resource_policy.process_budget(resource_policy.ProcessBudget(limit, limit)),
          frame_storage.scratch_directory(explicit_directory=str(tmp_path)), pytest.raises(error)):
        sources.resolve_frame(warped, should_cancel=lambda: cancelled)
    assert attempts == [frame.path]


def test_full_size_jpeg_resolves_with_bounded_workspace(tmp_path, monkeypatch):
    from core import resource_policy

    path = _jpeg(tmp_path, shape=(480, 640))
    frame = sources.scan_source(path, header_only=True)[0]
    expected = image_loader.decode_image(path)
    limit = 4 * 1024 ** 2

    with resource_policy.process_budget(resource_policy.ProcessBudget(limit, limit)):
        with sources.without_source_cache_growth():
            np.testing.assert_array_equal(sources.resolve_frame(frame), expected)

            # The fallback must admit Pillow's larger simultaneous copies.
            jpeg_decoder = pytest.importorskip('imagecodecs')
            monkeypatch.setattr(jpeg_decoder, 'jpeg8_decode', lambda *a, **kw: None)
            monkeypatch.setattr(cv2, 'imdecode', lambda *a, **kw: None)
            monkeypatch.setattr(image_loader, '_read_via_pil',
                                lambda _path: pytest.fail('Pillow fallback started'))
            with pytest.raises(resource_policy.ResourceLimitError):
                sources.resolve_frame(frame)


@pytest.mark.parametrize('replace_at', ['before_decode', 'after_decode'])
def test_original_rejects_source_replaced_during_decode(tmp_path, monkeypatch, replace_at):
    import os
    path = tmp_path / '替换中的原图.png'
    Image.new('RGB', (40, 30), (20, 40, 60)).save(path)
    frame = sources.scan_source(path, header_only=True)[0]
    cache = sources.FrameCache()
    monkeypatch.setattr(sources, 'SOURCE_CACHE', cache)
    decode = image_loader.decode_image

    def replace_source():
        Image.new('RGB', (40, 30), (160, 180, 200)).save(path)
        os.utime(path, ns=(frame.fingerprint[1] + 1_000_000_000,
                           frame.fingerprint[1] + 1_000_000_000))

    def decode_during_replacement(filename, **kwargs):
        if replace_at == 'before_decode':
            replace_source()
        pixels = decode(filename, **kwargs)
        if replace_at == 'after_decode':
            replace_source()
        return pixels

    monkeypatch.setattr(image_loader, 'decode_image', decode_during_replacement)
    with pytest.raises(OSError, match='Source changed'):
        sources.resolve_frame(frame)
    assert cache.bytes == 0
    monkeypatch.setattr(image_loader, 'decode_image', decode)
    reopened = sources.scan_source(path, header_only=True)[0]
    np.testing.assert_array_equal(sources.resolve_frame(reopened),
                                  np.full((30, 40, 3), (200, 180, 160), np.uint8))


@pytest.mark.parametrize('cancel_at', ['decode', 'store'])
def test_materialization_discards_last_frame_after_cancellation(tmp_path, monkeypatch, cancel_at):
    import gc
    from core import frame_storage
    from core.registration import RegistrationCancelled
    path = _jpeg(tmp_path, shape=(30, 40))
    frame = sources.scan_source(path, header_only=True)[0]
    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    monkeypatch.setattr(sources, 'SOURCE_CACHE', sources.FrameCache())
    cancelled = False
    decode, store = image_loader.decode_image, sources.store_frame

    def decode_and_cancel(filename, **kwargs):
        nonlocal cancelled
        pixels = decode(filename, **kwargs)
        cancelled = cancel_at == 'decode'
        return pixels

    def store_and_cancel(image, **kwargs):
        nonlocal cancelled
        mapped = store(image, **kwargs)
        cancelled = True
        return mapped

    monkeypatch.setattr(image_loader, 'decode_image', decode_and_cancel)
    monkeypatch.setattr(sources, 'store_frame', store_and_cancel)
    with pytest.raises(RegistrationCancelled):
        sources.materialize_frames([frame], should_cancel=lambda: cancelled)
    gc.collect()
    assert not list(tmp_path.glob('openfocus-frame-*.bin'))
    monkeypatch.setattr(sources, 'store_frame', store)
    mapped = sources.materialize_frames([frame])[0]
    np.testing.assert_array_equal(mapped, decode(path))


def test_materialization_rejects_known_stack_before_decode(monkeypatch, tmp_path):
    from core import frame_storage
    paths = [_jpeg(tmp_path, f'early-{i}.jpg', (30, 40)) for i in range(2)]
    frames = [sources.scan_source(path, header_only=True)[0] for path in paths]
    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    monkeypatch.setattr(frame_storage, '_space', lambda path: (None, 0, frames[0].nbytes))
    def forbidden(*args, **kwargs):
        raise AssertionError('decoded before stack admission')
    monkeypatch.setattr(sources.SourceFrame, 'full_resolution', forbidden)
    with pytest.raises(frame_storage.ScratchSpaceError) as error:
        sources.materialize_frames(frames, staging_bytes=10)
    assert error.value.required == 2 * frames[0].nbytes + 10
    assert not list(tmp_path.glob('openfocus-frame-*.bin'))


def test_existing_maps_are_not_charged_as_new_allocations(monkeypatch, tmp_path):
    from core import frame_storage
    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    existing = frame_storage.store_frame(np.arange(16, dtype=np.uint8), prefer_ram=False)
    monkeypatch.setattr(frame_storage, '_space', lambda path: (None, 0, 20))
    result = sources.materialize_frames([existing, np.zeros(10, np.uint8)], staging_bytes=10)
    assert result[0] is existing
    np.testing.assert_array_equal(result[1], np.zeros(10, np.uint8))


def test_generator_is_not_consumed_before_processing(monkeypatch, tmp_path):
    from core import frame_storage
    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    first = np.arange(10, dtype=np.uint8)
    stored = []
    original = sources.store_frame
    def record(image, **kwargs):
        stored.append(True)
        return original(image, **kwargs)
    def frames():
        yield first
        assert stored, 'generator was exhausted before the first frame was stored'
        yield first
    monkeypatch.setattr(sources, 'store_frame', record)
    mapped = sources.materialize_frames(frames())
    assert len(mapped) == 2
    np.testing.assert_array_equal(mapped[1], first)


def test_scratch_headers_skip_unreadable_and_propagate_cancel(monkeypatch, tmp_path):
    from core.registration import RegistrationCancelled
    path = _jpeg(tmp_path, shape=(20, 30))
    headers = sources.scratch_source_headers([path, str(tmp_path / 'missing.jpg')])
    assert len(headers) == 1 and headers[0].shape == (20, 30, 3)
    monkeypatch.setattr(sources, 'scan_source', lambda *args, **kwargs: (_ for _ in ()).throw(InterruptedError()))
    with pytest.raises(RegistrationCancelled):
        sources.scratch_source_headers([path])


def test_cancelled_source_cache_never_returns_or_retains_pixels(tmp_path, monkeypatch):
    from core.registration import RegistrationCancelled
    frame = sources.scan_source(_jpeg(tmp_path, shape=(8, 10)), header_only=True)[0]
    cache = sources.FrameCache()
    monkeypatch.setattr(sources, 'SOURCE_CACHE', cache)
    frame.full_resolution()
    with pytest.raises(RegistrationCancelled):
        frame.full_resolution(should_cancel=lambda: True)
    cache.clear()
    cancelled = []
    decode = image_loader.decode_image
    def cancelling_decode(*args, **kwargs):
        result = decode(*args, **kwargs)
        cancelled.append(True)
        return result
    monkeypatch.setattr(image_loader, 'decode_image', cancelling_decode)
    with pytest.raises(RegistrationCancelled):
        frame.full_resolution(should_cancel=lambda: bool(cancelled))
    assert cache.bytes == 0


def test_retired_owned_source_waits_for_replaced_descriptors(tmp_path):
    import gc
    from dataclasses import replace
    frame = sources.scan_source(_jpeg(tmp_path, shape=(8, 10)), header_only=True)[0]
    replacement = replace(frame)
    cleaned = []
    sources.retire_owned_files([frame.path], lambda: cleaned.append(True))
    del frame
    gc.collect()
    assert not cleaned
    another = replace(replacement)
    del replacement
    gc.collect()
    assert not cleaned
    del another
    gc.collect()
    assert cleaned == [True]


def test_source_lifetime_key_resolves_only_at_retirement(tmp_path, monkeypatch):
    import gc
    path = _jpeg(tmp_path, shape=(8, 10))
    calls = []
    realpath = sources.os.path.realpath
    def record(path):
        calls.append(path)
        return realpath(path)
    monkeypatch.setattr(sources.os.path, 'realpath', record)
    frame = sources.scan_source(path, header_only=True)[0]
    assert calls == []
    cleaned = []
    sources.retire_owned_files([path], lambda: cleaned.append(True))
    assert calls and not cleaned
    del frame
    gc.collect()
    assert cleaned == [True]


def test_lifetime_aliases_share_canonical_retirement(tmp_path, monkeypatch):
    import gc
    from dataclasses import replace
    path = _jpeg(tmp_path, shape=(8, 10))
    alias = str(tmp_path / 'alias.jpg')
    with open(path, 'rb') as source, open(alias, 'wb') as target:
        target.write(source.read())
    raw_key = sources._source_lifetime_raw_key
    original_key = sources._source_lifetime_key
    canonical = original_key(path)
    aliases = {raw_key(path), raw_key(alias)}
    monkeypatch.setattr(sources, '_source_lifetime_key',
                        lambda value: canonical if raw_key(value) in aliases else original_key(value))
    first = sources.scan_source(path, header_only=True)[0]
    second = sources.scan_source(alias, header_only=True)[0]
    cleaned = []
    sources.retire_owned_files([path], lambda: cleaned.append(True))
    del first
    gc.collect()
    assert not cleaned
    replacement = replace(second)
    del second
    gc.collect()
    assert not cleaned
    del replacement
    gc.collect()
    assert cleaned == [True]


def test_tiff_alpha_validation_stops_before_next_band():
    from types import SimpleNamespace
    cancelled = []
    class Bands:
        def __getitem__(self, key):
            cancelled.append(True)
            return np.full((1, 1), 255, np.uint8)
    page = SimpleNamespace(samplesperpixel=4, planarconfig=1, dtype=np.uint8, is_memmappable=True,
                           imagelength=256, asarray=lambda **kwargs: Bands())
    with pytest.raises(InterruptedError):
        sources._validate_tiff_alpha(page, lambda: bool(cancelled))
    assert len(cancelled) == 1


def test_gray_alpha_validation_budget_uses_two_samples(monkeypatch):
    from types import SimpleNamespace
    from core import resource_policy
    side = 2048
    segment = np.full((1, 1, 1, 2), 255, np.uint8)
    def segments(**_kwargs):
        yield segment, (0, 0, 0, 0, 0), 0
    page = SimpleNamespace(samplesperpixel=2, planarconfig=1, dtype=np.dtype(np.uint8),
                           is_memmappable=False, compression=1, imagelength=side, imagewidth=side,
                           is_tiled=False, rowsperstrip=side, databytecounts=(),
                           segments=segments, nodata=0)
    admitted = []
    monkeypatch.setattr(resource_policy, 'require_memory', lambda required, *_a, **_k: admitted.append(required))
    sources._validate_tiff_alpha(page)
    assert admitted == [sources.PREVIEW_DECODE_BUDGET]


def test_raw_frame_budget_includes_masked_sensor_margins(tmp_path):
    path = tmp_path / 'raw.bin'
    path.write_bytes(b'12345')
    frame = sources.SourceFrame(str(path), 0, (1000, 1500, 3), np.dtype(np.uint16),
                                None, sources._fingerprint(str(path)),
                                native_shape=(4000, 6000, 3), raw_sensor_shape=(4100, 6200))
    assert sources.frame_resolution_bytes(frame) == 4100 * 6200 * 16 + frame.nbytes + 5


def test_fast_os_check_and_jpeg_single_pass_metadata(tmp_path):
    from PIL import Image
    from core.image_loader import ImageStackLoader, decode_image
    from utils.image_utils import srgb_icc_profile
    from utils.platform_utils import get_os_type

    assert get_os_type() in ('windows', 'macos', 'linux')

    rgb = np.zeros((900, 1200, 3), dtype=np.uint8)
    rgb[:450, :, 0] = 200
    rgb[450:, :, 2] = 180
    exif = Image.Exif()
    exif[271] = 'OpenFocusTestCam'
    exif[274] = 6  # 90 CW rotation on load
    profile = srgb_icc_profile()
    paths = []
    for i in range(3):
        p = tmp_path / f'img_{i:02d}.jpg'
        Image.fromarray(rgb, 'RGB').save(p, format='JPEG', quality=95, exif=exif.tobytes(), icc_profile=profile)
        paths.append(str(p))

    loader = ImageStackLoader()
    ok, _msg, images, names = loader.load_from_filepaths(paths, thread_count=2)
    assert ok and len(images) == 3 and len(names) == 3
    assert loader.source_icc_profile == profile
    assert len(loader.source_exifs) == 3 and loader.source_exif
    # Oriented size after Orientation=6 turns 1200x900 -> height=1200, width=900
    assert images[0].shape == (1200, 900, 3)
    assert images[0].preview is not None and max(images[0].preview.shape[:2]) <= sources.PREVIEW_EDGE
    decoded = decode_image(paths[0])
    assert decoded.shape == (1200, 900, 3)


def test_store_resolved_frame_monkeypatch_signatures_and_suppression(tmp_path, monkeypatch):
    from core import frame_resolution_cache as cache_module
    from core import frame_storage

    path = tmp_path / 'sample.png'
    pixels = np.full((12, 16, 3), 73, np.uint8)
    assert cv2.imwrite(str(path), pixels)
    frame = sources.scan_source(str(path))[0]

    source_cache = sources.FrameCache()
    monkeypatch.setattr(sources, 'SOURCE_CACHE', source_cache)

    decode_calls = []
    original_decode = sources.SourceFrame._decode

    def wrapped_decode(self, key, cache, should_cancel=None):
        decode_calls.append((key, cache, sources._store_resolved_frame.get()))
        return original_decode(self, key, cache, should_cancel)

    monkeypatch.setattr(sources.SourceFrame, '_decode', wrapped_decode)

    inner = sources.process_frame(frame, lambda image: image.copy())
    outer = sources.process_frame(inner, lambda image: image.copy(), store_source=False)

    with cache_module.render_scope([outer]) as scope, frame_storage.scratch_directory():
        sources.select_frame_scratch([outer])
        resolved = outer.full_resolution()
        np.testing.assert_array_equal(resolved, pixels)
        assert scope.enabled is True
        assert scope.get(frame) is None
        assert scope.get(inner) is None
        assert scope.get(outer) is not None

    assert decode_calls == [(None, None, False)]
    assert source_cache.bytes == 0
    assert sources._store_resolved_frame.get() is True

    # Direct _decode invocation also honors _store_resolved_frame=False.
    with cache_module.render_scope([frame]) as scope, frame_storage.scratch_directory():
        sources.select_frame_scratch([frame])
        token = sources._store_resolved_frame.set(False)
        try:
            direct = original_decode(frame, frame._source_cache_key(), scope)
        finally:
            sources._store_resolved_frame.reset(token)
        np.testing.assert_array_equal(direct, pixels)
        assert scope.get(frame) is None
        assert source_cache.bytes == 0

    # Monkeypatched SourceFrame.full_resolution without store_result= works and resets context.
    seen_flags = []

    def patched_full_resolution(self, *, should_cancel=None):
        seen_flags.append(sources._store_resolved_frame.get())
        raise RuntimeError('stop')

    monkeypatch.setattr(sources.SourceFrame, 'full_resolution', patched_full_resolution)
    processed = sources.process_frame(frame, lambda image: image.copy(), store_source=False)
    with pytest.raises(RuntimeError, match='stop'):
        processed.full_resolution()
    assert seen_flags == [False]
    assert sources._store_resolved_frame.get() is True


def test_raw_preview_extract_thumb_sensor_cap(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    import rawpy
    from core import batch_converter

    path = tmp_path / 'sample.cr3'
    path.write_bytes(b'header')
    monkeypatch.setattr(batch_converter, '_embedded_raw_jpegs', lambda *a, **kw: iter(()))
    monkeypatch.setattr(sources, '_raw_rw2_preview', lambda *a, **kw: None)
    monkeypatch.setattr(sources, '_raw_bitmap_preview', lambda *a, **kw: None)

    giant_raw = SimpleNamespace(
        sizes=SimpleNamespace(raw_width=100000, raw_height=100000, width=100000, height=100000, flip=0),
        extract_thumb=lambda: pytest.fail('extract_thumb must not run for >500 MP headers'),
    )
    preview = sources._raw_preview(giant_raw, 1, str(path))
    assert isinstance(preview, sources._UnavailablePreview)

    buf = BytesIO()
    Image.new('RGB', (16, 12), (10, 20, 30)).save(buf, format='JPEG')
    thumb_calls = []
    normal_raw = SimpleNamespace(
        sizes=SimpleNamespace(raw_width=8256, raw_height=5504, width=8256, height=5504, flip=0),
        extract_thumb=lambda: thumb_calls.append(True) or SimpleNamespace(
            format=rawpy.ThumbFormat.JPEG, data=buf.getvalue()
        ),
    )
    ok_preview = sources._raw_preview(normal_raw, 1, str(path))
    assert thumb_calls == [True]
    assert not isinstance(ok_preview, sources._UnavailablePreview)
    assert ok_preview.shape == (12, 16, 3)


def test_jpeg_preview_falls_back_when_imagecodecs_cannot_scale(tmp_path, monkeypatch):
    imagecodecs = pytest.importorskip('imagecodecs')
    edge = sources.PREVIEW_EDGE
    path = _jpeg(tmp_path, 'scaled.jpg', shape=(edge * 3, edge * 4))
    calls = []

    # Releases before scaled decoding have no ``scale`` keyword.
    def jpeg8_decode(data, *, tables=None, colorspace=None, outcolorspace=None,
                     shape=None, out=None):
        calls.append(outcolorspace)
        return pytest.fail('unscaled decode should not run')

    monkeypatch.setattr(imagecodecs, 'jpeg8_decode', jpeg8_decode)
    with Image.open(path) as image:
        preview = sources._pil_preview(image)

    assert calls == []
    assert preview.shape[:2] == (edge * 3 // 4, edge)
    assert preview.dtype == np.uint8


def test_fast_scan_png_header_parity_and_fallbacks(tmp_path, monkeypatch):
    from PIL import Image
    from core import _fast_header_scan as fhs
    from utils.image_utils import srgb_icc_profile

    profile = srgb_icc_profile()
    exif = Image.Exif()
    exif[271] = 'OpenFocusPngCam'
    exif[274] = 6  # 90 CW -> (30, 20) becomes (20, 30) -> shape (30, 20, 3)

    # 1. 8-bit RGB PNG with EXIF + ICC at scale=1.0 and scale=0.5
    rgb_path = tmp_path / 'rgb_meta.png'
    Image.fromarray(np.full((20, 30, 3), 120, np.uint8), 'RGB').save(
        rgb_path, format='PNG', exif=exif.tobytes(), icc_profile=profile,
    )
    meta_fast, prof_fast = [], []
    fast_frame = sources.scan_source(str(rgb_path), 1.0, header_only=True, metadata_out=meta_fast, profiles_out=prof_fast)[0]
    assert fast_frame.shape == (30, 20, 3)
    assert fast_frame.dtype == np.uint8 and not fast_frame.grayscale and fast_frame.orientation == 6
    assert prof_fast == [profile] and len(meta_fast) == 1 and meta_fast[0][0]
    scaled_frame = sources.scan_source(str(rgb_path), 0.5, header_only=True)[0]
    assert scaled_frame.shape == (15, 10, 3)

    # 2. 16-bit RGB and 16-bit Grayscale PNGs handled without Pillow
    rgb16_path = tmp_path / 'rgb16.png'
    gray16_path = tmp_path / 'gray16.png'
    assert cv2.imwrite(str(rgb16_path), np.full((12, 16, 3), 40000, np.uint16))
    assert cv2.imwrite(str(gray16_path), np.full((12, 16), 30000, np.uint16))
    monkeypatch.setattr(sources, '_scan_pil_source', lambda *a, **kw: pytest.fail('fast PNG path should handle opaque 8/16-bit PNGs'))
    f_rgb16 = sources.scan_source(str(rgb16_path), header_only=True)[0]
    f_gray16 = sources.scan_source(str(gray16_path), header_only=True)[0]
    assert f_rgb16.shape == (12, 16, 3) and f_rgb16.dtype == np.uint16 and not f_rgb16.grayscale
    assert f_gray16.shape == (12, 16, 3) and f_gray16.dtype == np.uint16 and f_gray16.grayscale

    # 3. RGBA and palette/tRNS PNGs return None from fast_scan_png_header so Pillow validates transparency
    rgba_path = tmp_path / 'rgba.png'
    pal_path = tmp_path / 'palette.png'
    Image.new('RGBA', (10, 8), (10, 20, 30, 128)).save(rgba_path, format='PNG')
    Image.new('P', (10, 8), 0).save(pal_path, format='PNG', transparency=0)
    assert fhs.fast_scan_png_header(str(rgba_path), 1.0, None, None, None) is None
    assert fhs.fast_scan_png_header(str(pal_path), 1.0, None, None, None) is None
