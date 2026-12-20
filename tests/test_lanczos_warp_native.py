"""The native Lanczos4 warp returns cv2.warpPerspective's exact bytes, and is gated."""
import platform
import zlib

import numpy as np
import pytest
import cv2

from core import _lanczos_warp as lw

native = pytest.mark.skipif(lw._native() is None, reason='native module not built')
X86_64 = platform.machine().lower() in ('x86_64', 'amd64')
# Byte parity is established against x86-64 OpenCV builds. On arm64 macOS, cv2's own
# Lanczos4 sums round differently in a few values (up to 1 level), and the native path
# is off there anyway (it needs AVX2).
x86_parity = pytest.mark.skipif(not X86_64, reason='exact parity is checked on x86-64 OpenCV builds')


def _avx2():
    mod = lw._native()
    return mod is not None and 'AVX2' in mod.simd_info()


MATRICES = {
    'identity': np.eye(3),
    'near': np.array(((1.002, -.004, 5.37), (.003, .998, -3.81), (1e-6, -2e-6, 1))),
    'strong': np.array(((0.9, 0.12, 30.5), (-0.08, 1.1, -12.25), (2e-4, -1e-4, 1))),
    'rotation': np.array(((.94, .08, -7.4), (-.06, 1.05, 6.7), (4e-4, -3e-4, 1))),
    'outside': np.array(((1.0, 0.0, -350.3), (0.0, 1.0, 410.7), (0.0, 0.0, 1))),
    'downscale': np.array(((0.5, 0.0, 0.25), (0.0, 0.5, 0.25), (0.0, 0.0, 1))),
    'integer': np.array(((1.0, 0.0, 61.0), (0.0, 1.0, 23.0), (0.0, 0.0, 1))),
}


WARP_FLAGS = (
    pytest.param(cv2.INTER_LANCZOS4, id='forward'),
    pytest.param(cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, id='inverse'),
)


def _reference(src, M, dsize, flags):
    return cv2.warpPerspective(src, M, dsize, flags=flags, borderMode=cv2.BORDER_CONSTANT)


@x86_parity
@native
@pytest.mark.parametrize('allow_simd', [True, False], ids=['simd', 'scalar'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('name', sorted(MATRICES))
@pytest.mark.parametrize('shape', [(117, 89, 3), (64, 9, 3), (40, 50, 1), (33, 31, 4)])
@pytest.mark.parametrize('pixels', [np.uint8, np.uint16])
def test_kernel_matches_cv2_bytes(shape, name, dtype, allow_simd, pixels):
    rng = np.random.default_rng(zlib.crc32(repr((shape, name)).encode()))
    src = rng.integers(0, np.iinfo(pixels).max + 1, shape, dtype=pixels)
    if shape[2] == 1:
        src = src[..., 0]
    M = MATRICES[name].astype(dtype)
    h, w = shape[:2]
    for flags in (cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP):
        for dsize in ((w, h), (w + 13, max(1, h - 5))):
            np.testing.assert_array_equal(lw.native_warp(src, M, dsize, flags, allow_simd=allow_simd),
                                          _reference(src, M, dsize, flags))


@x86_parity
@native
@pytest.mark.parametrize('rows', range(1, 17))
def test_short_outputs_use_opencvs_block_widths(rows):
    # Outputs under 16 rows tall change OpenCV's block width (1024 / rows columns).
    src = np.random.default_rng(rows).integers(0, 65536, (40, 300, 3), dtype=np.uint16)
    M = MATRICES['rotation']
    np.testing.assert_array_equal(lw.native_warp(src, M, (290, rows), cv2.INTER_LANCZOS4),
                                  _reference(src, M, (290, rows), cv2.INTER_LANCZOS4))


@x86_parity
@native
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_every_phase_and_saturation(dtype):
    # A 33/32 scale visits all 32 phases on both axes; the extremes exercise clamping.
    src = np.where(np.random.default_rng(3).random((70, 70, 3)) < 0.5, 0, np.iinfo(dtype).max).astype(dtype)
    M = np.array(((33 / 32, 0, 0), (0, 33 / 32, 0), (0, 0, 1.0)))
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    np.testing.assert_array_equal(lw.native_warp(src, M, (66, 66), flags), _reference(src, M, (66, 66), flags))


@x86_parity
@native
@pytest.mark.parametrize('slope', [0.0, 1 / 64, 3.5 / 64, 4.5 / 64, 0.2])
@pytest.mark.parametrize('scale', [1.0, 1.003, 3.9, 3.94, 3.95, 4.2])
def test_source_row_bands_and_column_spans_around_the_kernel_limits(slope, scale):
    # A 64-column block of interior pixels is computed from source columns gathered once
    # per source row band, for up to 4 bands of up to 256 columns, and pixel by pixel
    # otherwise. The slope sets how many bands a block crosses; the scale, how many columns.
    rng = np.random.default_rng(zlib.crc32(repr((slope, scale)).encode()))
    src = rng.integers(0, 65536, (330, 1100, 3), dtype=np.uint16)
    M = np.array(((scale, 0.0, 0.37), (slope * scale, scale, 3.61), (0.0, 0.0, 1.0)))
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    for dsize in ((256, 40), (131, 17)):
        np.testing.assert_array_equal(lw.native_warp(src, M, dsize, flags), _reference(src, M, dsize, flags))


FUSED_GAINS = (
    0.35,
    0.83,
    1.27,
    2.5,
    (0.83, 1.0, 1.27),
    (1.8, 0.65, 2.3),
    (0.4, 0.7, 1.9),
)
FUSED_MATRICES = {
    'affine': np.array(((0.97, -0.08, 3.4), (0.06, 1.02, -2.1), (0.0, 0.0, 1.0))),
    'perspective-near': MATRICES['near'],
    'perspective-strong': MATRICES['rotation'],
}


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('name', sorted(FUSED_MATRICES))
@pytest.mark.parametrize('flags', WARP_FLAGS)
@pytest.mark.parametrize('gain', FUSED_GAINS, ids=lambda value: repr(value))
def test_fused_simd_exposure_gain_matches_scalar_bit_exact(dtype, name, flags, gain):
    mod = lw._native()
    rng = np.random.default_rng(zlib.crc32(repr((dtype.__name__, name, flags, gain)).encode()))
    src = rng.integers(0, np.iinfo(dtype).max + 1, (97, 83, 3), dtype=dtype)
    minv = lw._inverse(FUSED_MATRICES[name], flags)
    assert minv is not None
    out_h, out_w = 101, 96
    frames = np.ascontiguousarray(src[None, ...]).copy()
    matrices = minv.reshape(1, 3, 3)
    gains = np.asarray(gain if isinstance(gain, tuple) else (gain,) * 3, dtype=np.float32).reshape(1, 3)
    outputs = {}
    for allow_simd in (True, False):
        out = np.empty((1, out_h, out_w, 3), dtype)
        summary = mod.of_ring_warp_gain_stack_cpp(
            frames=frames, matrices=matrices, gains=gains,
            wtab=lw.weight_table(dtype), output=out,
            out_h=out_h, out_w=out_w, num_slots=2, num_workers=1,
            allow_simd=allow_simd, cancel_at=-1,
        )
        assert summary['consumed'] == 1 and not summary['cancelled']
        assert summary['order_ok'] and summary['checksum_ok']
        outputs[allow_simd] = out[0]
    diff = np.abs(outputs[True].astype(np.int64) - outputs[False].astype(np.int64)).max()
    assert diff == 0
    np.testing.assert_array_equal(outputs[True], outputs[False])


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
def test_gate_passes_and_the_native_path_runs(monkeypatch):
    assert lw.self_check()
    calls = []
    monkeypatch.setattr(lw, '_run', lambda *a, **k: calls.append(1) or lw._native().of_lanczos4_warp_rows(
        a[1], a[2], a[3], lw.weight_table(), int(a[4]), int(a[5]), True))
    src = np.random.default_rng(5).integers(0, 65536, (600, 700, 3), dtype=np.uint16)
    M = MATRICES['near']
    for threads in (1, 3):
        out = lw.warp(src, M, (700, 600), cv2.INTER_LANCZOS4, threads=threads)
        np.testing.assert_array_equal(out, _reference(src, M, (700, 600), cv2.INTER_LANCZOS4))
    assert calls


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('flags', WARP_FLAGS)
@pytest.mark.parametrize('M', [
    pytest.param(MATRICES['near'], id='ordinary'),
    pytest.param(np.array(((1., 0., 0.), (0., 1., 0.), (0.25, 0., -1.))), id='exact-zero-denominator'),
])
def test_perspective_warp_uses_it_with_cv2s_result(monkeypatch, M, flags):
    from core.registration import PerspectiveWarp
    used = []
    original = lw.warp
    monkeypatch.setattr(lw, 'warp', lambda *a, **k: used.append(original(*a, **k)) or used[-1])
    src = np.random.default_rng(6).integers(0, 65536, (300, 320, 3), dtype=np.uint16)
    warped = PerspectiveWarp._run_cv_warp(None, src, M, (320, 300), flags, 2)
    np.testing.assert_array_equal(warped, _reference(src, M, (320, 300), flags))
    assert used and used[-1] is not None


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_destination_is_filled(dtype):
    src = np.random.default_rng(7).integers(0, np.iinfo(dtype).max + 1, (200, 210, 3), dtype=dtype)
    dst = np.zeros((190, 205, 3), dtype)
    out = lw.warp(src, MATRICES['rotation'], (205, 190), cv2.INTER_LANCZOS4, destination=dst)
    assert out is dst
    np.testing.assert_array_equal(dst, _reference(src, MATRICES['rotation'], (205, 190), cv2.INTER_LANCZOS4))


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('flags', WARP_FLAGS)
@pytest.mark.parametrize('layout', ['singleton-row', 'source-row-padding',
                                   'unaligned-source', 'unaligned-destination'])
def test_perspective_warp_falls_back_for_destination_layouts(layout, flags):
    from core.registration import PerspectiveWarp

    assert lw.self_check()
    storage = np.random.default_rng(19).integers(0, 65536, (40, 128, 3), dtype=np.uint16)
    src = storage[:, :80]
    if layout == 'singleton-row':
        dst = np.empty((72, 3), np.uint16)[None, ...]
        assert dst.strides[0] == 0
    elif layout == 'source-row-padding':
        dst = storage[0, 80:116].reshape(3, 12, 3)
        assert not np.shares_memory(src, dst)
        assert np.may_share_memory(src, dst)
    else:
        dst = np.empty((18, 32, 3), np.uint16)
        image = src if layout == 'unaligned-source' else dst
        unaligned = np.ndarray(image.shape, np.uint16, buffer=bytearray(image.nbytes + 1), offset=1)
        assert not unaligned.flags.aligned
        if layout == 'unaligned-source':
            unaligned[:] = src
            src = unaligned
        else:
            dst = unaligned
    assert dst.flags.c_contiguous
    h, w = dst.shape[:2]
    dsize = (w, h)
    M = MATRICES['rotation']
    expected = _reference(src, M, dsize, flags)
    assert lw.warp(src, M, dsize, flags, destination=dst) is None
    warped = PerspectiveWarp._run_cv_warp(None, src, M, dsize, flags, 1, destination=dst)
    assert warped is dst
    np.testing.assert_array_equal(dst, expected)


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('flags', WARP_FLAGS)
@pytest.mark.parametrize('M', [
    pytest.param(np.array(((1e-308, 0., 0.), (0., 1., 0.), (-1., 0., 1.))), id='linear-form-overflow'),
    pytest.param(np.diag((1e-305, 1., 1.)), id='scaled-coordinate-overflow'),
    pytest.param(np.diag((1., 1., 1e308)), id='reciprocal-overflow'),
])
def test_perspective_warp_falls_back_for_coordinate_overflow(M, flags):
    from core.registration import PerspectiveWarp

    assert lw.self_check()
    if flags & cv2.WARP_INVERSE_MAP:
        ok, M = cv2.invert(M, flags=cv2.DECOMP_LU)
        assert ok and np.isfinite(M).all()
    src = np.full((8, 32766, 3), 65535, np.uint16)
    dsize = (128, 8)
    assert lw.warp(src, M, dsize, flags) is None
    warped = PerspectiveWarp._run_cv_warp(None, src, M, dsize, flags, 1)
    np.testing.assert_array_equal(warped, _reference(src, M, dsize, flags))


@native
def test_declines_what_it_does_not_reproduce():
    src = np.random.default_rng(8).integers(0, 65536, (100, 120, 3), dtype=np.uint16)
    M = MATRICES['near']
    assert lw.warp(src, M, (120, 100), cv2.INTER_LINEAR) is None
    assert lw.warp(src, M, (120, 100), cv2.INTER_LANCZOS4 | cv2.WARP_FILL_OUTLIERS) is None
    assert lw.warp(src[..., 0], M, (120, 100), cv2.INTER_LANCZOS4) is None
    assert lw.warp(src.astype(np.float32), M, (120, 100), cv2.INTER_LANCZOS4) is None
    assert lw.warp(src, M, (120, 100), cv2.INTER_LANCZOS4, destination=src.astype(np.uint8)) is None
    assert lw.warp(src[..., ::-1], M, (120, 100), cv2.INTER_LANCZOS4) is None
    assert lw.warp(src, np.full((3, 3), np.nan), (120, 100), cv2.INTER_LANCZOS4) is None
    assert lw.warp(src, np.zeros((3, 3)), (120, 100), cv2.INTER_LANCZOS4) is None  # singular
    assert lw.warp(src, M, (40000, 100), cv2.INTER_LANCZOS4) is None
    assert lw.warp(src, M, (120, 100), cv2.INTER_LANCZOS4, destination=np.zeros((99, 120, 3), np.uint16)) is None
    assert lw.warp(src, M, (120, 100), cv2.INTER_LANCZOS4, destination=src[:100, :120]) is None


@native
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_failed_self_check_falls_back_to_cv2(monkeypatch, dtype):
    monkeypatch.setitem(lw._state, ('ok', np.dtype(dtype)), None)
    wrong = lw.weight_table(dtype).copy()
    wrong[5] = 0
    monkeypatch.setitem(lw._state, ('table', np.dtype(dtype)), wrong)
    assert lw.self_check(dtype) is False
    src = np.random.default_rng(9).integers(0, np.iinfo(dtype).max + 1, (100, 120, 3), dtype=dtype)
    assert lw.warp(src, MATRICES['near'], (120, 100), cv2.INTER_LANCZOS4) is None


@native
def test_forced_scalar_turns_the_path_off():
    mod = lw._native()
    mod.set_force_scalar(True)
    try:
        src = np.random.default_rng(10).integers(0, 65536, (100, 120, 3), dtype=np.uint16)
        assert lw.warp(src, MATRICES['near'], (120, 100), cv2.INTER_LANCZOS4) is None
    finally:
        mod.set_force_scalar(False)


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_cancellation_stops_between_bands(dtype):
    from core.registration import RegistrationCancelled
    src = np.random.default_rng(11).integers(0, np.iinfo(dtype).max + 1, (1100, 1100, 3), dtype=dtype)
    with pytest.raises(RegistrationCancelled):
        lw.warp(src, MATRICES['near'], (1100, 1100), cv2.INTER_LANCZOS4, threads=2, should_cancel=lambda: True)


@native
@pytest.mark.skipif(X86_64, reason='checks platforms without the AVX2 kernel')
def test_other_platforms_keep_cv2():
    src = np.random.default_rng(12).integers(0, 65536, (100, 120, 3), dtype=np.uint16)
    assert lw.warp(src, MATRICES['near'], (120, 100), cv2.INTER_LANCZOS4) is None


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_cropped_tile_mask_preserves_phases_at_odd_edges(dtype):
    src = np.random.default_rng(16).integers(0, np.iinfo(dtype).max + 1, (301, 421, 3), dtype=dtype)
    mask = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.uint8)
    size, matrix, flags = (397, 263), MATRICES['near'], cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    expected = _reference(src, matrix, size, flags)
    expected[mask.repeat(128, 0).repeat(128, 1)[:263, :397] == 0] = 0
    actual = lw.warp(src, matrix, size, flags, threads=3, should_cancel=lambda: False, tile_mask=(mask, 128))
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='tile mask'):
        lw.warp(src, matrix, size, flags, tile_mask=(mask[:2], 128))


@native
def test_binding_rejects_bad_layouts():
    mod = lw._native()
    src = np.zeros((40, 50, 3), np.uint16)
    out = np.zeros((40, 50, 3), np.uint16)
    minv = np.eye(3).reshape(9)
    overlapping = np.lib.stride_tricks.as_strided(lw.weight_table(), shape=(512, 128), strides=(64 * 4, 4))
    with pytest.raises(ValueError):
        mod.of_lanczos4_warp_rows(src, out, minv, overlapping, 0, 40, True)
    with pytest.raises(ValueError):
        mod.of_lanczos4_warp_rows(src, src, minv, lw.weight_table(), 0, 40, True)  # overlap



def _misaligned(shape, dtype, fill=None):
    """An array of `dtype` whose data starts one byte past an aligned address."""
    count = int(np.prod(shape))
    raw = np.zeros(count * np.dtype(dtype).itemsize + 8, np.uint8)
    arr = np.frombuffer(raw.data, dtype=dtype, count=count, offset=1).reshape(shape)
    assert not arr.flags.aligned
    if fill is not None:
        arr[...] = fill
    return arr


@native
@pytest.mark.parametrize('which', ['src', 'dst', 'minv', 'wtab'])
def test_binding_rejects_misaligned_arrays(which):
    mod = lw._native()
    args = {
        'src': np.zeros((40, 50, 3), np.uint16),
        'dst': np.zeros((40, 50, 3), np.uint16),
        'minv': np.eye(3).reshape(9),
        'wtab': lw.weight_table(),
    }
    original = args[which]
    args[which] = _misaligned(original.shape, original.dtype, original)
    with pytest.raises(ValueError, match='aligned'):
        mod.of_lanczos4_warp_rows(args['src'], args['dst'], args['minv'], args['wtab'], 0, 40, True)

@native
def test_declines_rows_shorter_than_one_row():
    src = np.zeros((120, 1, 3), np.uint16).transpose(1, 0, 2)  # shape (1, 120, 3), strides (6, 6, 2)
    assert lw.warp(src, MATRICES['near'], (120, 1), cv2.INTER_LANCZOS4) is None


NORMALIZED_GAINS = (
    pytest.param((0.35, 0.35, 0.35), id='darken'),
    pytest.param((2.5, 2.5, 2.5), id='brighten'),
    pytest.param((12.0, 1.0, 12.0), id='saturate'),
    pytest.param((0.4, 0.7, 1.9), id='mixed-rgb'),
)


@native
@pytest.mark.skipif(not _avx2(), reason='the native path is enabled only with AVX2')
@pytest.mark.parametrize('gain', NORMALIZED_GAINS)
def test_normalized_u16_exposure_gain_simd_matches_scalar_bit_exact(tmp_path, gain):
    import tifffile
    from core import _native

    mod = _native.load_native()
    rng = np.random.default_rng(zlib.crc32(repr(gain).encode()))
    src = rng.integers(0, 65536, (97, 83, 3), dtype=np.uint16)
    path = tmp_path / 'normalized_gain.tif'
    tifffile.imwrite(str(path), src, photometric='rgb', compression=None, metadata=None)
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        offset = int(page.dataoffsets[0])
        count = int(page.databytecounts[0])
        big = tif.byteorder == '>'
    minv = lw._inverse(FUSED_MATRICES['affine'], cv2.INTER_LANCZOS4)
    assert minv is not None
    out_h, out_w = 101, 96
    gains = np.asarray(gain, dtype=np.float32).reshape(1, 3)
    outputs = {}
    for allow_simd in (True, False):
        output = np.empty((out_h, out_w, 3), dtype=np.float32)
        summary = mod.of_fuse_openfocus_c_tiff_ring(
            [str(path)], [offset], [count], [big], [False],
            97, 83, 2, minv.reshape(1, 3, 3), gains,
            lw.weight_table(np.uint16), output, out_h, out_w, 2.4,
            num_slots=2, producer_workers=1, fuse_threads=1,
            allow_simd=allow_simd, cancel_at=-1,
            gain_normalize_flags=[True], warp_threads=1,
        )
        assert summary['consumed'] == 1 and not summary['cancelled']
        assert summary['order_ok'] and summary['checksum_ok']
        outputs[allow_simd] = output
    np.testing.assert_array_equal(outputs[True], outputs[False])
