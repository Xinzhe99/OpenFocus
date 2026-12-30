"""OpenFocus B reads JPEG stacks at full size, and active row-span ROI keeps merge semantics exact."""
import functools

import cv2
import numpy as np
import pytest

from fusion_methods import openfocus_bc as bc


def _write_jpeg(path, image_bgr, quality=90):
    ok, buf = cv2.imencode('.jpg', image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    path.write_bytes(buf.tobytes())
    return str(path)


def _smooth_stack(height, width, count, seed=11, shift=0):
    """Low-frequency focus levels, softer from frame to frame."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (max(2, height // 96), max(2, width // 96)), np.uint8)
    base = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    base += np.linspace(0, 30, height, dtype=np.float32)[:, None]
    base = np.clip(base, 0, 255).astype(np.uint8)
    frames = []
    for k in range(count):
        level = cv2.GaussianBlur(base, (0, 0), 1.0 + 2.5 * k)
        if shift and k:
            matrix = np.float32([[1, 0, shift], [0, 1, -shift]])
            level = cv2.warpAffine(level, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        frames.append(level)
    return frames


def _brute_force_spans(depth, count):
    """Rows whose output-affecting pixels each frame can write.

    A pixel with code q writes frame floor(q / step) as a full replacement, and
    frame floor(q / step) + 1 only when q is not an exact step multiple. The
    +step-boundary write of frame floor(q / step) - 1 is always overwritten by
    the next frame's replacement write, so it cannot affect the output (this is
    exactly the set ``_active_sources`` marks).
    """
    height = int(depth.shape[0])
    step = 65535 // max(1, count - 1)
    codes = np.asarray(depth).astype(np.int64)
    quotient, remainder = np.divmod(codes, step)
    # An exact count * step code is frame count - 1's final replacement write.
    quotient = np.where((quotient == count) & (remainder == 0), count - 1, quotient)
    spans = [(0, height)] * count
    for k in range(1, count):
        hit = (quotient == k) | ((remainder != 0) & (quotient == k - 1))
        rows = np.flatnonzero(hit.any(axis=1))
        if rows.size:
            spans[k] = (int(rows[0]), int(rows[-1]) + 1)
    return spans


@pytest.mark.parametrize('count', [2, 3, 7, 52, 92])
@pytest.mark.parametrize('dtype', [np.uint16, np.int64])
def test_active_row_spans_cover_every_merge_row(count, dtype):
    rng = np.random.default_rng(count * 17 + np.dtype(dtype).itemsize)
    step = 65535 // (count - 1)
    shape = (259, 37)
    if dtype == np.uint16:
        depth = rng.integers(0, 65536, shape, dtype)
        depth[::3] = 3 * step if count > 3 else 0
    else:
        # Depth overrides arrive as int64 codes, also outside the code range.
        depth = rng.integers(-2 * step, 65535 + 2 * step, shape, dtype=np.int64)
        depth[::2] = 2 * step
    # Feather boundaries: codes exactly on and adjacent to step multiples.
    for k in range(1, min(count, 6)):
        depth[3, 3 + k % (shape[1] - 3)] = min(k * step, 65535)
        if 4 + k < shape[1]:
            depth[5, 4 + k] = max(k * step - 1, 0)
    if dtype == np.int64 or count * step <= 65535:
        # The exact count * step boundary is the last frame's final write.
        depth[7, 7] = count * step
    spans = bc._active_row_spans(depth, count, None)
    brute = _brute_force_spans(depth, count)
    height = shape[0]
    assert spans[0] == (0, height)
    for k in range(count):
        y0, y1 = spans[k]
        assert 0 <= y0 <= y1 <= height
        b0, b1 = brute[k]
        if k >= 1:
            # The spans are exact: rows with no output-affecting pixel of the
            # frame keep a safe full-frame span, every other frame matches.
            assert (y0, y1) == (b0, b1) if b1 > b0 else True


def test_active_row_spans_single_frame_and_empty_rows():
    height = 64
    spans = bc._active_row_spans(np.zeros((height, 5), np.uint16), 1, None)
    assert spans == [(0, height)]
    depth = np.full((height, 7), 65535, np.uint16)
    spans = bc._active_row_spans(depth, 2, None)
    assert spans[0] == (0, height)
    assert spans[1] == (0, height)
    # A frame with no code of its own keeps a safe full-frame span.
    depth = np.zeros((height, 7), np.uint16)
    spans = bc._active_row_spans(depth, 3, None)
    assert spans[0] == (0, height)
    assert all(span == (0, height) for span in spans[1:])


def test_active_row_spans_narrow_for_banded_depth():
    count = 5
    step = 65535 // (count - 1)
    depth = np.zeros((301, 257), np.uint16)
    depth[40:80] = 2 * step
    spans = bc._active_row_spans(depth, count, None)
    assert spans[0] == (0, 301)
    y0, y1 = spans[2]
    assert y0 <= 40 and y1 >= 80 and y1 - y0 < 301


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('with_tiles', [False, True])
def test_merge_codes_row_span_is_bit_exact(dtype, with_tiles):
    rng = np.random.default_rng(4242)
    height, width, count = 321, 137, 6
    step = 65535 // (count - 1)
    depth = np.zeros((height, width), np.uint16)
    for k, (y0, y1) in enumerate([(10, 70), (60, 130), (120, 190), (180, 260), (250, 321), (300, 321)]):
        depth[y0:y1, :] = min(k * step + 1, 65535)
    limit = 256 if dtype == np.uint8 else 65536
    frames = [rng.integers(0, limit, (height, width, 3), dtype) for _ in range(count)]
    scale = 256 if dtype == np.uint8 else 1
    tiles = None
    if with_tiles:
        tiles = np.zeros(((height + 127) // 128, (width + 127) // 128, count), bool)
        bc._active_sources(depth, count, None, tiles=tiles)
    reference = np.zeros((height, width, 3), np.uint16)
    for k in range(count):
        bc._merge_codes(reference, frames[k], depth, k, count, None, source_scale=scale,
                        tiles=None if tiles is None else tiles[:, :, k])
    spans = bc._active_row_spans(depth, count, None)
    assert any(y1 - y0 < height for y0, y1 in spans[1:])
    optimized = np.zeros((height, width, 3), np.uint16)
    for k in range(count):
        bc._merge_codes(optimized, frames[k], depth, k, count, None, source_scale=scale,
                        tiles=None if tiles is None else tiles[:, :, k], row_span=spans[k])
    np.testing.assert_array_equal(optimized, reference)
    # An empty span merges nothing and the first frame always spans every row.
    untouched = np.zeros((height, width, 3), np.uint16)
    assert bc._merge_codes(untouched, frames[1], depth, 1, count, None,
                           source_scale=scale, row_span=(5, 5)) is None
    np.testing.assert_array_equal(untouched, np.zeros_like(untouched))


@pytest.mark.parametrize('feather', [0, 3])
def test_openfocus_b_impl_row_spans_bit_exact(monkeypatch, feather):
    rng = np.random.default_rng(99)
    height, width, count = 301, 257, 5
    frames = []
    for k in range(count):
        frame = rng.integers(0, 200, (height, width, 3), np.uint8)
        y0, y1 = (height * k) // count, (height * (k + 1)) // count
        frame[y0:y1] = np.clip(frame[y0:y1].astype(np.int32) + 120, 0, 255).astype(np.uint8)
        frames.append(frame)
    options = dict(thread_count=1, use_gpu=False, feather=feather)
    optimized = bc.openfocus_b_impl(frames, **options)

    full_spans = lambda depth, c, cancel: [(0, int(depth.shape[0]))] * c
    monkeypatch.setattr(bc, '_active_row_spans', full_spans)
    monkeypatch.setattr(bc, '_tile_row_spans',
                        lambda tiles, height: [(0, height)] * tiles.shape[2])
    reference = bc.openfocus_b_impl(frames, **options)
    np.testing.assert_array_equal(optimized, reference)


def test_tile_row_spans_band_boundaries():
    """Tile-derived spans clip to _MERGE_TILE bands and cover the exact rows."""
    height, width, count = 301, 257, 5
    step = 65535 // (count - 1)
    depth = np.zeros((height, width), np.uint16)
    depth[127] = step                 # last row of band 0
    depth[128] = 2 * step             # first row of band 1
    depth[256] = 4 * step + 1         # first row of the partial band
    tiles = np.zeros(((height + bc._MERGE_TILE - 1) // bc._MERGE_TILE,
                      (width + bc._MERGE_TILE - 1) // bc._MERGE_TILE, count), bool)
    bc._active_sources(depth, count, None, tiles=tiles)
    assert bc._tile_row_spans(tiles, height) == [
        (0, 301), (0, 128), (128, 256), (0, 301), (256, 301)]


def test_openfocus_b_impl_band_resolution_matches_full_merge(tmp_path, monkeypatch):
    from core import openfocus_alignment as oa
    from core import source_frames
    from core._alignment_fingerprint import _build_source_fingerprint

    rng = np.random.default_rng(5)
    height, width, count = 301, 257, 4
    images = [rng.integers(0, 256, (height, width, 3), np.uint8) for _ in range(count)]
    sources = []
    for k, image in enumerate(images):
        path = tmp_path / f'frame_{k}.png'
        cv2.imwrite(str(path), image)
        sources.append(source_frames.scan_source(str(path), header_only=True)[0])
    source_frames.SOURCE_CACHE.clear()
    aligned = []
    for source, image in zip(sources, images):
        fingerprint = _build_source_fingerprint(source, image, None)
        transform = oa.TranslationTransform(1, 2.0, -1.0, 0.0, 0.0, fingerprint)
        processor = functools.partial(oa.apply_translation, transform=transform)
        aligned.append(source_frames.process_frame(
            source, processor, shape=source.shape, dtype=source.dtype,
            should_cancel=None, scratch_bytes=0, store_source=False))
    depth_override = np.zeros((height, width), np.float32)
    for k in range(count):
        depth_override[30 + k * 60: 75 + k * 60] = k
    options = dict(depth_override=depth_override, thread_count=1, use_gpu=False)

    bands = []
    real_region = source_frames.resolve_region

    def counted_region(frame, x, y, band_width, band_height, **kwargs):
        bands.append((y, band_height))
        return real_region(frame, x, y, band_width, band_height, **kwargs)

    monkeypatch.setattr(source_frames, 'resolve_region', counted_region)
    optimized = bc.openfocus_b_impl(aligned, **options)
    assert bands, 'the narrow-span path must resolve row bands'
    assert all(0 < band_height < height for _y, band_height in bands)

    monkeypatch.setattr(bc, '_active_row_spans',
                        lambda depth, c, cancel: [(0, int(depth.shape[0]))] * c)
    reference = bc.openfocus_b_impl(aligned, **options)
    np.testing.assert_array_equal(optimized, reference)


@pytest.mark.parametrize('kind', ['plain', 'aligned', 'rotated'])
@pytest.mark.parametrize('use_gpu', [False, True])
def test_large_jpeg_depth_reads_full_size_photos(tmp_path, monkeypatch, use_gpu, kind):
    """A half-size JPEG decode is noisier, and softer once aligned, so depth must come from the full photo."""
    from PIL import Image

    from core import openfocus_alignment as oa
    from core import source_frames
    from fusion_methods import _openfocus_gpu

    if use_gpu:
        if not _openfocus_gpu.gpu_available():
            pytest.skip('no OpenCL GPU')
        monkeypatch.setattr(_openfocus_gpu, '_free_vram', lambda device: (int(device.global_mem_size),) * 2)
    frames = []
    for k, gray in enumerate(_smooth_stack(2576, 3264, 3, seed=12)):
        color = np.dstack([gray, 255 - gray, gray // 2])
        path = tmp_path / f'macro_{k}.jpg'
        exif = Image.Exif()
        exif[274] = 6 if kind == 'rotated' else 1
        Image.fromarray(color).save(path, quality=90, exif=exif)
        frame = source_frames.scan_source(str(path), header_only=True)[0]
        if kind == 'aligned' and k:
            f8 = (1632.4, 1288.7, 1632., 1288., .1, 1.002, 1.002, 1.)
            fingerprint = oa._build_source_fingerprint(frame, frame.full_resolution(), None)
            frame = source_frames.process_frame(frame, functools.partial(
                oa.apply_alignment, transform=oa.AlignmentTransform(1, f8, f8, fingerprint, 0, 1, '')))
        frames.append(frame)
    source_frames.SOURCE_CACHE.clear()
    assert bc._depth_proxy_frames(frames, frames[0].shape, None, thread_count=1) is None
    devices = []
    options = dict(thread_count=1, use_gpu=use_gpu, device_callback=devices.append)
    from_files = bc.openfocus_b_impl(frames, **options)
    pixels = [np.asarray(source_frames.resolve_frame(frame)) for frame in frames]
    np.testing.assert_array_equal(from_files, bc.openfocus_b_impl(pixels, **options))
    assert devices and all(device.startswith('OpenCL: ') == use_gpu for device in devices)


def _native_spans_reference(depth, step, count):
    height = int(depth.shape[0])
    if count < 2 or height <= 0 or depth.shape[1] <= 0 or step < 1:
        return [(0, height)] * max(0, count)
    codes = depth.astype(np.int64)
    quotient, remainder = np.divmod(codes, step)
    lower = np.minimum(quotient, count - 1)
    spans = [(0, height)] * count
    for k in range(1, count):
        hit = (lower == k) | ((remainder != 0) & (lower + 1 == k))
        rows = np.flatnonzero(hit.any(axis=1))
        if rows.size:
            spans[k] = (int(rows[0]), int(rows[-1]) + 1)
    return spans


@pytest.mark.parametrize('count', [2, 3, 7, 64, 256, 257])
def test_native_of_b_active_row_spans_exact_parity(count):
    from core._native import load_native

    native = load_native()
    if native is None or not hasattr(native, 'of_b_active_row_spans'):
        pytest.skip('native extension without of_b_active_row_spans')
    step = 65535 // (count - 1)
    height, width = 321, 53
    rng = np.random.default_rng(1000 + count)
    depth = rng.integers(0, 65536, (height, width), dtype=np.uint16)
    # Force boundary codes: 0, exact step multiples, step-1, count*step if representable, 65535
    depth[0, :] = 0
    depth[5, 0] = min(step, 65535)
    depth[6, 1] = max(step - 1, 0)
    depth[7, 2] = 65535
    if count * step <= 65535:
        depth[11, 3] = count * step
    for threads in (1, 4):
        low = np.zeros(count, dtype=np.int64)
        high = np.full(count, height, dtype=np.int64)
        native.of_b_active_row_spans(depth, step, low, high, count, threads)
        got = list(zip(low.tolist(), high.tolist()))
        expected = _native_spans_reference(depth, step, count)
        assert got == expected, f'mismatch for count={count}, threads={threads}'


def test_native_of_b_active_row_spans_edge_cases():
    from core._native import load_native

    native = load_native()
    if native is None or not hasattr(native, 'of_b_active_row_spans'):
        pytest.skip('native extension without of_b_active_row_spans')
    # Single-row hit, multi-row hit, unhit frames, step=1 and step=65535
    for step, count in ((1, 16), (65535, 2), (255, 257), (500, 128)):
        height, width = 200, 32
        depth = np.zeros((height, width), dtype=np.uint16)
        depth[42, 7] = min(3 * step, 65535)
        depth[150, 19] = min(3 * step + 1, 65535)
        depth[199, 31] = 65535
        low = np.zeros(count, dtype=np.int64)
        high = np.full(count, height, dtype=np.int64)
        native.of_b_active_row_spans(depth, step, low, high, count, 4)
        assert list(zip(low.tolist(), high.tolist())) == _native_spans_reference(depth, step, count)

    # All zeros: frame 0 and unhit frames stay [0, height)
    depth_zero = np.zeros((100, 20), dtype=np.uint16)
    low = np.zeros(10, dtype=np.int64)
    high = np.full(10, 100, dtype=np.int64)
    native.of_b_active_row_spans(depth_zero, 65535 // 9, low, high, 10, 2)
    assert list(zip(low.tolist(), high.tolist())) == [(0, 100)] * 10

    # count == 1 stays [0, height)
    low1 = np.zeros(1, dtype=np.int64)
    high1 = np.full(1, 100, dtype=np.int64)
    native.of_b_active_row_spans(depth_zero, 1, low1, high1, 1, 1)
    assert list(zip(low1.tolist(), high1.tolist())) == [(0, 100)]

    # Multi-thread parity with Python _active_row_spans on large >65536-pixel depth map
    rng = np.random.default_rng(2026)
    big_depth = rng.integers(0, 65536, (512, 256), dtype=np.uint16)
    low_b = np.zeros(32, dtype=np.int64)
    high_b = np.full(32, 512, dtype=np.int64)
    native.of_b_active_row_spans(big_depth, 65535 // 31, low_b, high_b, 32, 4)
    assert list(zip(low_b.tolist(), high_b.tolist())) == _native_spans_reference(big_depth, 65535 // 31, 32)
    assert bc._active_row_spans(big_depth, 32, None) == list(zip(low_b.tolist(), high_b.tolist()))