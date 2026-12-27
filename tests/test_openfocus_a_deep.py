"""Exact hard-response rows and bounded OpenFocus A workspaces."""
import numpy as np
import pytest

from fusion_methods import openfocus_a
from fusion_methods.openfocus_ab import _check_cancel


def _burt_numerator(plane, shape, level):
    factor = 1 << level
    denominator = 2 * factor

    def axes(size, coarse_size):
        coordinate = 2 * np.arange(size, dtype=np.int64) + 1 - factor
        lower, fraction = np.divmod(coordinate, denominator)
        return (lower.clip(0, coarse_size - 1), (lower + 1).clip(0, coarse_size - 1),
                fraction)

    y0, y1, fy = axes(shape[0], plane.shape[0])
    x0, x1, fx = axes(shape[1], plane.shape[1])
    top = plane[np.ix_(y0, x0)] * (denominator - fx) + plane[np.ix_(y0, x1)] * fx
    bottom = plane[np.ix_(y1, x0)] * (denominator - fx) + plane[np.ix_(y1, x1)] * fx
    return top * (denominator - fy[:, None]) + bottom * fy[:, None]


@pytest.mark.parametrize('shape,radius', [((1, 1), 64), ((1, 17), 64), ((23, 1), 64),
                                          ((32, 34), 1), ((41, 39), 32), ((21, 31), 7),
                                          ((81, 95), 7), ((125, 131), 9), ((259, 273), 50)])
def test_a_streamed_rows_match_exact_burt_response(shape, radius):
    from fusion_methods._openfocus_kernels import select_rows

    gray = np.random.default_rng(723).integers(0, 65536, size=shape, dtype=np.uint16)
    half_gray, laplacians, levels = openfocus_a._hard_pyramid(gray, radius, None, _check_cancel)
    response = np.empty(shape[1], np.int32)
    best = np.empty(shape, np.int32)
    output = np.empty(shape, np.uint16)
    background = np.empty(shape + (3,), np.float32)
    for start in range(0, shape[0], 7):
        stop = min(start + 7, shape[0])
        select_rows(gray, gray, half_gray, laplacians, levels, response, best, output,
                    start, stop, 1, True, background[start:stop])

    expected = np.zeros(shape, np.int64)
    plane = gray.astype(np.int64)
    full = int(np.log2(radius)) + 3
    for level in range(int(np.ceil(np.log2(radius))) + 3):
        padded = np.pad(plane, ((0, plane.shape[0] % 2), (0, plane.shape[1] % 2)), mode='edge')
        reduced = (padded[::2, ::2] + padded[1::2, ::2]
                   + padded[::2, 1::2] + padded[1::2, 1::2]) // 4
        laplacian = np.abs(plane * 16 - _burt_numerator(reduced, plane.shape, 1))
        if level == full:
            weight = round(2048 * np.log2(radius / (1 << (full - 3))))
            laplacian = (laplacian * weight + 1024) // 2048
        if level == 0:
            expected += laplacian
        else:
            area = (2 << level) ** 2
            expected += (_burt_numerator(laplacian, shape, level) + area // 2) // area
        plane = reduced

    np.testing.assert_array_equal(best, expected.clip(0, 65535 * 16))
    np.testing.assert_array_equal(gray, output)


def test_a_keeps_the_sharpest_band_per_region():
    shape = (256, 41, 4)
    stripes = np.where(np.indices((128, shape[1])).sum(axis=0) % 2,
                       1000, 60000)[:, :, None]
    first = np.full(shape, 31000, np.uint16)
    first[:128, :, :3] = stripes
    second = np.full(shape, 31000, np.uint16)
    second[128:, :, :3] = stripes
    result = openfocus_a.openfocus_a_impl([first, second], thread_count=1, use_gpu=False,
                                          blend_smoothing=0.0)
    expected = np.concatenate((first[:128], second[128:]))
    assert result.shape == expected.shape
    assert float(np.abs(result[..., :3] - expected[..., :3] / np.float32(257)).max()) < 120.0


def test_a_zero_response_frames_add_no_weight():
    first = np.empty((2, 2, 4), np.uint16)
    first[..., :3] = np.array([[30100, 29900], [29900, 30100]])[..., None]
    first[..., 3] = 20000
    second = first.copy()
    second[..., 3] = 40000
    flat = np.full_like(first, 30000)
    flat[..., 3] = 65000

    # Tied responses average the tied frames; the flat frame has no response.
    tied = openfocus_a.openfocus_a_impl([first, second], thread_count=1)
    expected = first.copy()
    expected[..., 3] = 30000
    np.testing.assert_allclose(tied, expected.astype(np.float32) * np.float32(1 / 257),
                               rtol=1e-6, atol=1e-4)

    blended = openfocus_a.openfocus_a_impl([first, second, flat], thread_count=1)
    assert float(np.abs(blended - tied).max()) < 50.0


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_a_gpu_reads_output_in_chunks(dtype, monkeypatch):
    from fusion_methods import _openfocus_gpu, _openfocus_gpu_a

    if not _openfocus_gpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')
    monkeypatch.setattr(_openfocus_gpu, '_free_vram',
                        lambda device: (int(device.global_mem_size),) * 2)
    monkeypatch.setattr(_openfocus_gpu_a, '_READBACK_BUFFER_BYTES', 509)
    rng = np.random.default_rng(275)
    shape = (19, 21, 4)
    frames = [rng.integers(0, np.iinfo(dtype).max + 1, size=shape, dtype=dtype)
              for _ in range(3)]
    frames.append(np.full(shape, 112, dtype=dtype))
    devices = []
    expected = openfocus_a.openfocus_a_impl(frames, thread_count=1)
    actual = openfocus_a.openfocus_a_impl(frames, thread_count=1, use_gpu=True,
                                         device_callback=devices.append)
    assert devices[0].startswith('OpenCL: ')
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    assert diff.max() <= (1.5 if dtype == np.uint8 else 0.02)


def test_a_cpu_does_not_grow_source_cache(tmp_path, monkeypatch):
    import cv2
    from core.source_frames import SOURCE_CACHE, scan_source

    SOURCE_CACHE.clear()
    original_put = SOURCE_CACHE.put
    retained = []

    def track_put(key, image, **kwargs):
        retained.append(key)
        return original_put(key, image, **kwargs)

    monkeypatch.setattr(SOURCE_CACHE, 'put', track_put)
    try:
        shape = (32, 32, 3)
        rng = np.random.default_rng(101)
        frames = []
        for idx in range(2):
            path = tmp_path / f'src_{idx}.png'
            assert cv2.imwrite(str(path), rng.integers(0, 256, size=shape, dtype=np.uint8))
            frames.extend(scan_source(str(path), header_only=True))
        result = openfocus_a.openfocus_a_impl(frames, thread_count=1, use_gpu=False)
        assert result.shape == shape
        assert not retained, 'CPU A stored decoded sources during fusion'
    finally:
        SOURCE_CACHE.clear()


def test_a_flushes_mapped_planes_when_headroom_tight(monkeypatch, tmp_path):
    import os

    from core import frame_storage, resource_policy

    shape = (64, 48, 3)
    rng = np.random.default_rng(202)
    f0 = rng.integers(0, 256, size=shape, dtype=np.uint8)
    f1 = rng.integers(0, 256, size=shape, dtype=np.uint8)
    expected = openfocus_a.openfocus_a_impl([f0, f1], thread_count=1, use_gpu=False)

    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    monkeypatch.setattr(openfocus_a, '_BACKGROUND_RAM_LIMIT_BYTES', 0)
    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _snap: 0)
    monkeypatch.setattr(resource_policy, '_detected_ram_ceiling', lambda _snap: 64 * 1024 * 1024)

    flushes = []
    original_flush = openfocus_a.flush_mapped_frame

    def spy_flush(image):
        ok = original_flush(image)
        if ok:
            flushes.append(image.dtype)
        return ok

    monkeypatch.setattr(openfocus_a, 'flush_mapped_frame', spy_flush)
    actual = openfocus_a.openfocus_a_impl([f0, f1], thread_count=1, use_gpu=False)
    np.testing.assert_array_equal(actual, expected)
    if os.name == 'nt':
        assert np.dtype(np.float32) in flushes
    else:
        assert not flushes


def test_mapped_jpeg_warp_reclaims_source_cache_before_rejecting(monkeypatch, tmp_path):
    import gc
    from types import SimpleNamespace
    from core import frame_storage, registration, resource_policy
    from core.source_frames import SOURCE_CACHE

    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    SOURCE_CACHE.clear()
    try:
        SOURCE_CACHE.put(('dummy', 0), np.ones((16, 16, 3), dtype=np.uint8))
        assert SOURCE_CACHE.bytes > 0

        def flaky_require(required, snapshot=None, user_limit=None):
            if SOURCE_CACHE.bytes > 0:
                raise resource_policy.ResourceLimitError('tight cache')
            return required

        monkeypatch.setattr(resource_policy, 'require_memory', flaky_require)
        src = frame_storage.store_frame(np.full((8, 8, 3), 42, dtype=np.uint8), prefer_ram=False)
        warp = registration.PerspectiveWarp(
            source=SimpleNamespace(validate_pixels=lambda *a, **k: None),
            matrix=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            matrix_dtype='float64',
            dsize=(8, 8),
        )
        out = warp._call_mapped_jpeg(src, src)
        assert SOURCE_CACHE.bytes == 0
        assert np.all(out == 42)
        del out, src
        gc.collect()

        monkeypatch.setattr(
            resource_policy,
            'require_memory',
            lambda *a, **k: (_ for _ in ()).throw(resource_policy.ResourceLimitError('exhausted')),
        )
        src2 = frame_storage.store_frame(np.full((8, 8, 3), 7, dtype=np.uint8), prefer_ram=False)
        with pytest.raises(resource_policy.ResourceLimitError, match='exhausted'):
            warp._call_mapped_jpeg(src2, src2)
        del src2
        gc.collect()
    finally:
        SOURCE_CACHE.clear()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_a_python_fallback_matches_native_kernels(dtype, monkeypatch):
    rng = np.random.default_rng(733)
    limit = 256 if dtype is np.uint8 else 65536
    frames = [rng.integers(0, limit, (24, 28, 3), dtype=dtype) for _ in range(2)]
    native = openfocus_a.openfocus_a_impl(frames, thread_count=1, use_gpu=False)
    monkeypatch.setattr("core._native.load_native", lambda: None)
    fallback = openfocus_a.openfocus_a_impl(frames, thread_count=1, use_gpu=False)
    np.testing.assert_array_equal(fallback, native)
