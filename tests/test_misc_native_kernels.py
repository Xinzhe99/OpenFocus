"""Bit-exact parity tests for the C++ misc kernels in core._openfocus_native.

Every kernel added by ``cpp/misc_kernels.*`` is compared against an
independent pure-NumPy reference across shapes, dtypes, and edge cases (tiny
images, odd dimensions, 16-bit extremes). The Python kernel modules are also
verified to import and run cleanly with numba blocked, including the
pure-NumPy tier that replaces both the native and Numba implementations.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from core import _native

_REPO_ROOT = Path(__file__).resolve().parents[1]

_SCALE_U16 = np.float32(255.0 / 65535.0)

# Shapes exercise tiny images, odd dimensions, and block boundaries.
_SHAPES = [(1, 1), (3, 17), (29, 31), (64, 64), (65, 67)]
# Block sizes straddle the uint32/float64 accumulator switch at 16.
_BLOCKS = [4, 8, 16, 17, 32]


def _require_native():
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native module not built')
    return mod


def _run_py_subprocess(code, *, timeout=180):
    return subprocess.run(
        [sys.executable, '-c', textwrap.dedent(code)],
        cwd=_REPO_ROOT, capture_output=True, text=True, encoding='utf-8', timeout=timeout,
    )


def _assert_f32_bits_equal(actual, expected):
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint32),
        np.ascontiguousarray(expected).view(np.uint32),
    )


def _seed_for(*values):
    return 1000 + sum(abs(int(v)) * 97 for v in values) % 1_000_003


# --------------------------------------------------------------------------
# Pure-NumPy references for the C++ kernels.
# --------------------------------------------------------------------------

def _ref_bt601(r, g, b):
    """BT.601 integer luma exactly as the ported _bt601_u8_luma defines it."""
    total = (r.astype(np.int64) * 9798 + g.astype(np.int64) * 19235
             + b.astype(np.int64) * 3735 + 16384)
    return np.float32(total >> 15) / np.float32(255.0)


def _ref_bgr_pixel_u8(bgr):
    return ((bgr[:, :, 0].astype(np.uint32) * np.uint32(3735)
             + bgr[:, :, 1].astype(np.uint32) * np.uint32(19235)
             + bgr[:, :, 2].astype(np.uint32) * np.uint32(9798)
             + np.uint32(16384)) >> np.uint32(15))


def _ref_block_variance_u8(src, orig_h, orig_w, block_size, bgr):
    """Loop reference over exact integer sums; the kernel accumulators cannot
    overflow for these block sizes, so order does not matter."""
    map_h = (orig_h + block_size - 1) // block_size
    map_w = (orig_w + block_size - 1) // block_size
    out = np.zeros((map_h, map_w), dtype=np.float32)
    inv = np.float32(1.0) / np.float32(block_size * block_size)
    region = src[:orig_h]
    if bgr:
        pixels = _ref_bgr_pixel_u8(region[:, :orig_w, :])
    else:
        pixels = region[:, :orig_w].astype(np.uint32)
    for by in range(map_h):
        for bx in range(map_w):
            total = total2 = 0
            for dy in range(block_size):
                y = min(by * block_size + dy, orig_h - 1)
                for dx in range(block_size):
                    x = min(bx * block_size + dx, orig_w - 1)
                    v = int(pixels[y, x])
                    total += v
                    total2 += v * v
            mean = np.float32(total) * inv
            out[by, bx] = np.float32(total2) * inv - mean * mean
    return out


def _ref_block_variance_f32(gray, orig_h, orig_w, block_size):
    """Order-exact float32 reference mirroring the kernel's accumulation."""
    map_h = (orig_h + block_size - 1) // block_size
    map_w = (orig_w + block_size - 1) // block_size
    out = np.zeros((map_h, map_w), dtype=np.float32)
    inv_side = np.float32(1.0) / np.float32(block_size)
    full_by, full_bx = orig_h // block_size, orig_w // block_size
    for by in range(map_h):
        col_s = np.zeros(map_w, dtype=np.float32)
        col_s2 = np.zeros(map_w, dtype=np.float32)
        y0, interior = by * block_size, by < full_by
        for dy in range(block_size):
            row = gray[y0 + dy if interior else min(y0 + dy, orig_h - 1)]
            for bx in range(map_w):
                x0 = bx * block_size
                rs = np.float32(0.0)
                rs2 = np.float32(0.0)
                for dx in range(block_size):
                    x = x0 + dx if bx < full_bx else min(x0 + dx, orig_w - 1)
                    v = np.float32(row[x])
                    rs = np.float32(rs + v)
                    rs2 = np.float32(rs2 + np.float32(v * v))
                col_s[bx] = np.float32(col_s[bx] + np.float32(rs * inv_side))
                col_s2[bx] = np.float32(col_s2[bx] + np.float32(rs2 * inv_side))
        mean = col_s * inv_side
        out[by] = col_s2 * inv_side - mean * mean
    return out


def _ref_pack_rgb(src, gain, is_u16, to_f32):
    """RGB-ordered source read as BGR-ordered destination samples."""
    if not to_f32:
        return np.ascontiguousarray(src[:, :, ::-1]).astype(np.uint8)
    samples = src.astype(np.float32)
    if is_u16:
        samples = samples * _SCALE_U16
    out = np.empty(samples.shape[:2] + (3,), dtype=np.float32)
    if gain != 1.0:
        g32 = np.float32(gain)
        lo, hi = np.float32(0.0), np.float32(255.0)
        out[:, :, 0] = np.clip(samples[:, :, 2] * g32, lo, hi)
        out[:, :, 1] = np.clip(samples[:, :, 1] * g32, lo, hi)
        out[:, :, 2] = np.clip(samples[:, :, 0] * g32, lo, hi)
    else:
        out[:, :, 0], out[:, :, 1], out[:, :, 2] = samples[:, :, 2], samples[:, :, 1], samples[:, :, 0]
    return out


def _ref_v2_weighted_sum(probs, p_start, p_stop):
    """Order-exact float32 mirror of the Numba 1024-block layer sum."""
    n_layers = probs.shape[0]
    out = np.empty(p_stop - p_start, dtype=np.float32)
    for b0 in range(p_start, p_stop, 1024):
        b1 = min(p_stop, b0 + 1024)
        if n_layers == 0:
            out[b0 - p_start:b1 - p_start] = np.float32(0.0)
            continue
        acc = probs[0, b0:b1] * np.float32(1.0)
        for n in range(1, n_layers):
            acc = acc + probs[n, b0:b1] * np.float32(n + 1)
        out[b0 - p_start:b1 - p_start] = acc
    return out


def _ref_v2_scatter(src, idx, layer, is_rgb, gain, clamp_max):
    """Float32-destination mirror of the _make_v2_scatter read/write helpers."""
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)
    samples = src.astype(np.float32)
    if src.dtype == np.uint16:
        samples = samples * _SCALE_U16
    out = np.full(src.shape[:2] + (3,), np.nan, dtype=np.float32)
    ys, xs = np.nonzero(idx == layer)
    b, g, r = samples[ys, xs, c0], samples[ys, xs, c1], samples[ys, xs, c2]
    if gain != 1.0:
        g32 = np.float32(gain)
        lo, hi = np.float32(0.0), np.float32(clamp_max)
        b = np.clip(b * g32, lo, hi)
        g = np.clip(g * g32, lo, hi)
        r = np.clip(r * g32, lo, hi)
    out[ys, xs, 0], out[ys, xs, 1], out[ys, xs, 2] = b, g, r
    return out


def _ref_v2_scatter_u8(src, idx, layer, is_rgb):
    """Plain uint8 channel-swap mirror of the uint8 destination path."""
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)
    out = np.full_like(src, 255)
    ys, xs = np.nonzero(idx == layer)
    out[ys, xs, 0], out[ys, xs, 1], out[ys, xs, 2] = src[ys, xs, c0], src[ys, xs, c1], src[ys, xs, c2]
    return out


def _ref_sum_u16_2d_norm(arr, start, stop):
    scale = _SCALE_U16
    width = arr.shape[1]
    width4 = width & ~3
    total = np.float64(0.0)
    for y in range(start, stop):
        row = arr[y]
        s0 = s1 = s2 = s3 = np.float64(0.0)
        for x in range(0, width4, 4):
            s0 += np.float64(np.float32(row[x]) * scale)
            s1 += np.float64(np.float32(row[x + 1]) * scale)
            s2 += np.float64(np.float32(row[x + 2]) * scale)
            s3 += np.float64(np.float32(row[x + 3]) * scale)
        row_sum = (s0 + s1) + (s2 + s3)
        for x in range(width4, width):
            row_sum += np.float64(np.float32(row[x]) * scale)
        total += row_sum
    return total


def _ref_sum_u16_3ch_norm(arr, start, stop):
    scale = _SCALE_U16
    total = np.float64(0.0)
    for y in range(start, stop):
        row = arr[y]
        s0 = s1 = s2 = np.float64(0.0)
        for x in range(arr.shape[1]):
            s0 += np.float64(np.float32(row[x, 0]) * scale)
            s1 += np.float64(np.float32(row[x, 1]) * scale)
            s2 += np.float64(np.float32(row[x, 2]) * scale)
        total += (s0 + s1) + s2
    return total


def _display_u8(sample):
    return ((sample.astype(np.uint32) + np.uint32(128)) // np.uint32(257)).astype(np.uint8)


# --------------------------------------------------------------------------
# DCT block variance.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('shape', _SHAPES)
@pytest.mark.parametrize('block', _BLOCKS)
def test_misc_block_variance_u8_matches_reference(shape, block):
    mod = _require_native()
    h, w = shape
    rng = np.random.default_rng(_seed_for(h, w, block))
    gray = rng.integers(0, 256, (h, w), dtype=np.uint8)
    gray[0, 0], gray[-1, -1] = 0, 255
    map_h, map_w = (h + block - 1) // block, (w + block - 1) // block
    out = np.empty((map_h, map_w), dtype=np.float32)
    mod.of_block_variance_u8_band(gray, h, w, block, out, 0, map_h, False)
    _assert_f32_bits_equal(out, _ref_block_variance_u8(gray, h, w, block, False))


@pytest.mark.parametrize('shape', _SHAPES)
@pytest.mark.parametrize('block', _BLOCKS)
def test_misc_block_variance_bgr_u8_matches_reference(shape, block):
    mod = _require_native()
    h, w = shape
    rng = np.random.default_rng(_seed_for(h, w, block, 3))
    bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    bgr[0, 0], bgr[-1, -1] = 0, 255
    map_h, map_w = (h + block - 1) // block, (w + block - 1) // block
    out = np.empty((map_h, map_w), dtype=np.float32)
    mod.of_block_variance_u8_band(bgr, h, w, block, out, 0, map_h, True)
    _assert_f32_bits_equal(out, _ref_block_variance_u8(bgr, h, w, block, True))


def test_misc_block_variance_u8_band_covers_subranges():
    mod = _require_native()
    h, w, block = 35, 27, 8
    rng = np.random.default_rng(5)
    gray = rng.integers(0, 256, (h, w), dtype=np.uint8)
    map_h, map_w = (h + block - 1) // block, (w + block - 1) // block
    # Band calls write absolute rows, so each destination spans the full map.
    full = np.empty((map_h, map_w), dtype=np.float32)
    mod.of_block_variance_u8_band(gray, h, w, block, full, 0, map_h, False)
    first = np.empty((map_h, map_w), dtype=np.float32)
    rest = np.empty((map_h, map_w), dtype=np.float32)
    mod.of_block_variance_u8_band(gray, h, w, block, first, 0, 2, False)
    mod.of_block_variance_u8_band(gray, h, w, block, rest, 2, map_h, False)
    _assert_f32_bits_equal(full[:2], first[:2])
    _assert_f32_bits_equal(full[2:], rest[2:])


@pytest.mark.parametrize('shape', _SHAPES)
@pytest.mark.parametrize('block', _BLOCKS)
def test_misc_block_variance_f32_matches_reference(shape, block):
    mod = _require_native()
    h, w = shape
    rng = np.random.default_rng(_seed_for(h, w, block, 7))
    gray = (rng.integers(0, 256, (h, w)) / 255.0).astype(np.float32)
    gray[0, 0], gray[-1, -1] = np.float32(0.0), np.float32(1.0)
    map_h, map_w = (h + block - 1) // block, (w + block - 1) // block
    out = np.empty((map_h, map_w), dtype=np.float32)
    mod.of_block_variance_f32(gray, h, w, block, out)
    _assert_f32_bits_equal(out, _ref_block_variance_f32(gray, h, w, block))


# --------------------------------------------------------------------------
# StackMFF packing and luma.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('gain', [1.0, 1.35, 0.4])
def test_misc_smf_pack_rgb_window_matches_reference(dtype, gain):
    mod = _require_native()
    h, w = 17, 23
    rng = np.random.default_rng(_seed_for(h, w, int(gain * 100)))
    hi = 256 if dtype == np.uint8 else 65536
    src = rng.integers(0, hi, (h, w, 3), dtype=dtype)
    src[0, 0], src[-1, -1] = 0, hi - 1
    is_u16 = dtype == np.uint16
    dst = np.empty((h, w, 3), dtype=np.float32)
    mod.of_smf_pack_rgb_window(src, 0, 0, h, w, dst, gain, is_u16, True)
    _assert_f32_bits_equal(dst, _ref_pack_rgb(src, gain, is_u16, True))


def test_misc_smf_pack_rgb_window_offset_and_indexed():
    mod = _require_native()
    h, w = 12, 15
    rng = np.random.default_rng(11)
    src = rng.integers(0, 65536, (h + 4, w + 6, 3), dtype=np.uint16)
    dst = np.empty((h, w, 3), dtype=np.float32)
    mod.of_smf_pack_rgb_window(src, 2, 3, h, w, dst, 1.0, True, True)
    _assert_f32_bits_equal(dst, _ref_pack_rgb(src[2:2 + h, 3:3 + w], 1.0, True, True))
    rows = rng.integers(0, h + 4, 7).astype(np.int32)
    cols = rng.integers(0, w + 6, 9).astype(np.int32)
    dst_idx = np.empty((7, 9, 3), dtype=np.float32)
    mod.of_smf_pack_rgb_indexed(src, rows, cols, dst_idx, 1.25, True, True)
    _assert_f32_bits_equal(dst_idx, _ref_pack_rgb(src[np.ix_(rows, cols)], 1.25, True, True))


def test_misc_smf_pack_rgb_u8_swap_matches_reference():
    mod = _require_native()
    rng = np.random.default_rng(13)
    src = rng.integers(0, 256, (9, 11, 3), dtype=np.uint8)
    dst = np.empty((9, 11, 3), dtype=np.uint8)
    mod.of_smf_pack_rgb_window(src, 0, 0, 9, 11, dst, 1.0, False, False)
    np.testing.assert_array_equal(dst, _ref_pack_rgb(src, 1.0, False, False))
    rows = np.array([8, 0, 4], dtype=np.int32)
    cols = np.array([10, 2], dtype=np.int32)
    dst_idx = np.empty((3, 2, 3), dtype=np.uint8)
    mod.of_smf_pack_rgb_indexed(src, rows, cols, dst_idx, 1.0, False, False)
    np.testing.assert_array_equal(dst_idx, _ref_pack_rgb(src[np.ix_(rows, cols)], 1.0, False, False))


def test_misc_smf_luma_matches_reference():
    mod = _require_native()
    rng = np.random.default_rng(17)
    src = rng.integers(0, 256, (13, 19, 3), dtype=np.uint8)
    src[0, 0], src[-1, -1] = 0, 255
    dst = np.empty((13, 19), dtype=np.float32)
    mod.of_smf_rgb_u8_to_luma_window(src, 0, 0, 13, 19, dst)
    _assert_f32_bits_equal(dst, _ref_bt601(src[:, :, 0], src[:, :, 1], src[:, :, 2]))
    rows = np.array([12, 0], dtype=np.int32)
    cols = np.array([18, 5, 0], dtype=np.int32)
    dst_idx = np.empty((2, 3), dtype=np.float32)
    mod.of_smf_rgb_u8_to_luma_indexed(src, rows, cols, dst_idx)
    _assert_f32_bits_equal(dst_idx, _ref_bt601(src[rows][:, cols, 0], src[rows][:, cols, 1],
                                               src[rows][:, cols, 2]))
    # Row kernels: BGR order reads r=ch2, b=ch0; RGB order reads r=ch0, b=ch2.
    rows_dst = np.empty((13, 19), dtype=np.float32)
    mod.of_smf_u8_to_luma_rows(src, rows_dst, 0, 13, False)
    _assert_f32_bits_equal(rows_dst, _ref_bt601(src[:, :, 2], src[:, :, 1], src[:, :, 0]))
    rgb_dst = np.empty((13, 19), dtype=np.float32)
    mod.of_smf_u8_to_luma_rows(src, rgb_dst, 3, 13, True)
    _assert_f32_bits_equal(rgb_dst[3:], _ref_bt601(src[3:, :, 0], src[3:, :, 1], src[3:, :, 2]))
    # A partial band writes absolute rows, so it must equal the full map there.
    band = np.full((13, 19), np.nan, dtype=np.float32)
    mod.of_smf_u8_to_luma_rows(src, band, 4, 9, True)
    _assert_f32_bits_equal(band[4:9], rgb_dst[4:9])


def test_misc_smf_pack_rows_f32_matches_reference():
    mod = _require_native()
    rng = np.random.default_rng(19)
    for is_rgb in (False, True):
        for is_u16 in (False, True):
            dtype = np.uint16 if is_u16 else np.uint8
            hi = 65536 if is_u16 else 256
            src = rng.integers(0, hi, (11, 13, 3), dtype=dtype)
            dst = np.empty((7, 13, 3), dtype=np.float32)
            mod.of_smf_pack_rows_f32(src, 2, 9, dst, is_rgb, is_u16)
            samples = src[2:9].astype(np.float32)
            if is_u16:
                samples = samples * _SCALE_U16
            c0, c2 = (2, 0) if is_rgb else (0, 2)
            ref = np.stack([samples[:, :, c0], samples[:, :, 1], samples[:, :, c2]], axis=-1)
            _assert_f32_bits_equal(dst, ref)


# --------------------------------------------------------------------------
# StackMFF V2 weighted sum and strip scatter.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('n_layers', [0, 1, 5, 37])
@pytest.mark.parametrize('total', [1, 1023, 1025, 3000])
def test_misc_v2_weighted_sum_layers_matches_reference(n_layers, total):
    mod = _require_native()
    rng = np.random.default_rng(_seed_for(n_layers, total))
    probs = rng.random((n_layers, total), dtype=np.float32)
    out = np.empty(total, dtype=np.float32)
    mod.of_v2_weighted_sum_layers(probs, 0, total, out)
    _assert_f32_bits_equal(out, _ref_v2_weighted_sum(probs, 0, total))
    # Threaded callers partition [0, total) across a shared full output buffer.
    mid = total // 2
    split = np.empty(total, dtype=np.float32)
    mod.of_v2_weighted_sum_layers(probs, 0, mid, split)
    mod.of_v2_weighted_sum_layers(probs, mid, total, split)
    _assert_f32_bits_equal(split, out)


@pytest.mark.parametrize('src_dtype', [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize('is_rgb', [False, True])
@pytest.mark.parametrize('gain', [1.0, 1.35, 0.4])
def test_misc_v2_scatter_strip_f32_matches_reference(src_dtype, is_rgb, gain):
    mod = _require_native()
    rng = np.random.default_rng(_seed_for(np.dtype(src_dtype).itemsize, int(is_rgb)))
    h, w = 29, 31
    if src_dtype == np.uint8:
        src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    elif src_dtype == np.uint16:
        src = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
    else:
        src = (rng.random((h, w, 3)) * np.float32(255.0)).astype(np.float32)
    src[0, 0], src[-1, -1] = 0, 255
    idx = rng.integers(0, 4, (h, w)).astype(np.int64)
    layer = 2
    out = np.full((h, w, 3), np.nan, dtype=np.float32)
    mod.of_v2_scatter_strip(src, idx, layer, out, is_rgb, gain, 255.0)
    _assert_f32_bits_equal(out, _ref_v2_scatter(src, idx, layer, is_rgb, gain, 255.0))


@pytest.mark.parametrize('is_rgb', [False, True])
def test_misc_v2_scatter_strip_u8_swap_matches_reference(is_rgb):
    mod = _require_native()
    rng = np.random.default_rng(_seed_for(1, int(is_rgb)))
    h, w = 17, 19
    src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    idx = rng.integers(0, 3, (h, w)).astype(np.int32)
    layer = 1
    out = np.full((h, w, 3), 255, dtype=np.uint8)
    mod.of_v2_scatter_strip(src, idx, layer, out, is_rgb, 1.0, 255.0)
    np.testing.assert_array_equal(out, _ref_v2_scatter_u8(src, idx, layer, is_rgb))


# --------------------------------------------------------------------------
# Image pipeline utilities.
# --------------------------------------------------------------------------

@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('width', [17, 31, 32, 33])
def test_misc_sum_u16_2d_norm_matches_reference(dtype, width):
    mod = _require_native()
    height = 9
    rng = np.random.default_rng(_seed_for(width, np.dtype(dtype).itemsize))
    arr = rng.integers(0, 256 if dtype == np.uint8 else 65536, (height, width), dtype=dtype)
    arr[0, 0], arr[-1, -1] = 0, (255 if dtype == np.uint8 else 65535)
    for start, stop in ((0, height), (2, 7), (height - 1, height)):
        native = mod.of_sum_u16_2d_norm_f64(arr, start, stop)
        assert native == _ref_sum_u16_2d_norm(arr, start, stop)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_misc_sum_u16_3ch_norm_matches_reference(dtype):
    mod = _require_native()
    height, width = 7, 11
    rng = np.random.default_rng(_seed_for(width, np.dtype(dtype).itemsize, 5))
    arr = rng.integers(0, 256 if dtype == np.uint8 else 65536, (height, width, 3), dtype=dtype)
    arr[0, 0], arr[-1, -1] = 0, (255 if dtype == np.uint8 else 65535)
    native = mod.of_sum_u16_3ch_norm_f64(arr, 1, 5)
    assert native == _ref_sum_u16_3ch_norm(arr, 1, 5)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_misc_apply_lut_bgr_rev_matches_reference(dtype):
    mod = _require_native()
    height, width = 8, 13
    rng = np.random.default_rng(_seed_for(width, np.dtype(dtype).itemsize))
    hi = 256 if dtype == np.uint8 else 65536
    base = rng.integers(0, hi, (height, width, 3), dtype=dtype)
    lut = rng.integers(0, hi, hi, dtype=dtype)
    # image_utils passes a reversed view; the kernel must honor negative strides.
    src = base[:, :, ::-1]
    dst = np.empty((height, width, 3), dtype=dtype)
    mod.of_apply_lut_bgr_rev_rows(src, lut, dst, 0, height)
    np.testing.assert_array_equal(dst[:, :, 0], lut[src[:, :, 2]])
    np.testing.assert_array_equal(dst[:, :, 1], lut[src[:, :, 1]])
    np.testing.assert_array_equal(dst[:, :, 2], lut[src[:, :, 0]])
    band = np.empty((height, width, 3), dtype=dtype)
    mod.of_apply_lut_bgr_rev_rows(src, lut, band, 2, 5)
    np.testing.assert_array_equal(band[2:5], dst[2:5])


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_misc_apply_lut_exchange_red_blue_matches_reference(dtype):
    mod = _require_native()
    height, width = 9, 12
    rng = np.random.default_rng(_seed_for(width, np.dtype(dtype).itemsize, 3))
    hi = 256 if dtype == np.uint8 else 65536
    image = rng.integers(0, hi, (height, width, 3), dtype=dtype)
    lut = rng.integers(0, hi, hi, dtype=dtype)
    expected = np.empty_like(image)
    expected[:, :, 0] = lut[image[:, :, 2]]
    expected[:, :, 1] = lut[image[:, :, 1]]
    expected[:, :, 2] = lut[image[:, :, 0]]
    mod.of_apply_lut_exchange_red_blue_rows(image, lut, 0, height)
    np.testing.assert_array_equal(image, expected)
    # Every sample is read before any write; a band call agrees with the full one.
    fresh = rng.integers(0, hi, (height, width, 3), dtype=dtype)
    full = fresh.copy()
    mod.of_apply_lut_exchange_red_blue_rows(full, lut, 0, height)
    banded = fresh.copy()
    mod.of_apply_lut_exchange_red_blue_rows(banded, lut, 3, 6)
    np.testing.assert_array_equal(banded[3:6], full[3:6])


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_misc_apply_lut_bgra_matches_reference(dtype):
    mod = _require_native()
    height, width = 6, 10
    rng = np.random.default_rng(_seed_for(width, np.dtype(dtype).itemsize, 7))
    hi = 256 if dtype == np.uint8 else 65536
    src = rng.integers(0, hi, (height, width, 4), dtype=dtype)
    lut = rng.integers(0, hi, hi, dtype=dtype)
    dst = np.empty((height, width, 4), dtype=dtype)
    mod.of_apply_lut_bgra_rows(src, lut, dst, 0, height)
    np.testing.assert_array_equal(dst[:, :, :3], lut[src[:, :, :3]])
    np.testing.assert_array_equal(dst[:, :, 3], src[:, :, 3])


def test_misc_u16_bgr_rev_to_display_matches_reference():
    mod = _require_native()
    height, width = 8, 15
    rng = np.random.default_rng(23)
    base = rng.integers(0, 65536, (height, width, 3), dtype=np.uint16)
    base[0, 0], base[-1, -1] = 0, 65535
    src = base[:, :, ::-1]
    dst = np.empty((height, width, 3), dtype=np.uint8)
    mod.of_u16_bgr_rev_to_display_u8(src, dst, 0, height)
    np.testing.assert_array_equal(dst[:, :, 0], _display_u8(src[:, :, 2]))
    np.testing.assert_array_equal(dst[:, :, 1], _display_u8(src[:, :, 1]))
    np.testing.assert_array_equal(dst[:, :, 2], _display_u8(src[:, :, 0]))
    band = np.empty((height, width, 3), dtype=np.uint8)
    mod.of_u16_bgr_rev_to_display_u8(src, band, 3, 5)
    np.testing.assert_array_equal(band[3:5], dst[3:5])


# --------------------------------------------------------------------------
# Python-module wiring and numba-free operation.
# --------------------------------------------------------------------------

_BLOCK_NUMBA_CODE = textwrap.dedent('''
    import sys

    class _BlockNumba:
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split('.')[0]
            if root in ('numba', 'llvmlite'):
                raise ImportError(root + ' is blocked in this test')
            return None

    sys.meta_path.insert(0, _BlockNumba())
''')


def test_misc_modules_import_with_numba_blocked():
    code = _BLOCK_NUMBA_CODE + textwrap.dedent('''
        import sys
        import fusion_methods._dct_kernels as dct
        import fusion_methods._stackmff_kernels as smf
        import utils._image_kernels as img
        assert 'numba' not in sys.modules, 'numba imported although blocked'
        assert 'llvmlite' not in sys.modules, 'llvmlite imported although blocked'
        assert not dct._HAS_NUMBA and not smf._HAS_NUMBA and not img._HAS_NUMBA
        print('IMPORT-OK')
    ''')
    res = _run_py_subprocess(code, timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr
    assert 'IMPORT-OK' in res.stdout


def test_misc_kernel_tiers_agree_without_numba():
    _require_native()
    code = _BLOCK_NUMBA_CODE + textwrap.dedent('''
        import numpy as np

        from core import _native
        from fusion_methods import _dct_kernels as dct
        from fusion_methods import _stackmff_kernels as smf
        from fusion_methods.neural_common import StackMFFKernelUnavailable
        from utils import _image_kernels as img

        assert not dct._HAS_NUMBA and not smf._HAS_NUMBA and not img._HAS_NUMBA

        rng = np.random.default_rng(7)
        h, w = 35, 27
        gray = rng.integers(0, 256, (h, w), dtype=np.uint8)
        gray16 = rng.integers(0, 65536, (h, w), dtype=np.uint16)
        stack = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        stack16 = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
        gray_f32 = (gray.astype(np.float32) / np.float32(255.0))
        map_shape = ((h + 7) // 8, (w + 7) // 8)
        lut8 = rng.integers(0, 256, 256, dtype=np.uint8)
        bgra_src = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)

        def run_tier():
            results = []
            out_u8 = np.empty(map_shape, np.float32)
            out_bgr = np.empty(map_shape, np.float32)
            out_f32 = np.empty(map_shape, np.float32)
            dct.block_variance_u8(gray, h, w, 8, out_u8)
            dct.block_variance_bgr_u8(stack, h, w, 8, out_bgr)
            dct.block_variance_f32(gray_f32, h, w, 8, out_f32)
            results += [out_u8, out_bgr, out_f32]
            max_var = np.full(map_shape, -1.0, np.float32)
            best = np.zeros(map_shape, np.int32)
            dct.argmax_update_blocks(out_u8, max_var, best, 1)
            dct.argmax_update_blocks(out_bgr, max_var, best, 2)
            results += [max_var, best]
            med = np.empty(map_shape, np.int32)
            dct.median_filter_i32(best, med, 5)
            results.append(med)
            dst = np.zeros((h, w, 3), np.uint8)
            dct.copy_selected_blocks(stack, best, dst, h, w, 8, 1, False)
            results.append(dst)
            dst16 = np.zeros((h, w, 3), np.float32)
            dct.copy_selected_blocks(stack16, best, dst16, h, w, 8, 2, True)
            results.append(dst16)
            results.append(img.sum_u16_2d_norm_f64(gray16, 0, h))
            results.append(img.sum_u16_2d_norm_f64(gray16, 3, 10))
            results.append(img.sum_u16_3ch_norm_f64(stack, 0, h))
            results.append(img.sum_u16_3ch_norm_f64(stack, 2, 6))
            bgr_dst = np.empty((h, w, 3), np.uint8)
            img.apply_lut_bgr_rev_rows(stack, lut8, bgr_dst, 0, h)
            results.append(bgr_dst)
            exch = stack.copy()
            img.apply_lut_exchange_red_blue_rows(exch, lut8, 0, h)
            results.append(exch)
            bgra_dst = np.empty((h, w, 4), np.uint8)
            img.apply_lut_bgra_rows(bgra_src, lut8, bgra_dst, 0, h)
            results.append(bgra_dst)
            disp_dst = np.empty((h, w, 3), np.uint8)
            img.u16_bgr_rev_to_display_u8(stack16[:, :, ::-1], disp_dst, 0, h)
            results.append(disp_dst)
            return results

        native_results = run_tier()
        # StackMFF packing runs on the native tier while numba is blocked.
        rgb = rng.integers(0, 256, (12, 15, 3), dtype=np.uint8)
        packed = np.empty((12, 15, 3), np.float32)
        smf.pack_rgb_u8_to_bgr_f32(rgb, 0, 0, 12, 15, packed, 1.35)
        assert np.isfinite(packed).all() and packed.dtype == np.float32
        luma = np.empty((12, 15), np.float32)
        smf.rgb_u8_to_luma_rows(rgb, luma, 0, 12)
        assert np.isfinite(luma).all()

        # Without native and numba, DCT and image kernels fall back to NumPy.
        _native.load_native = lambda: None
        numpy_results = run_tier()
        for native_value, numpy_value in zip(native_results, numpy_results):
            np.testing.assert_array_equal(native_value, numpy_value)

        # StackMFF native packing/luma kernels signal unavailability so callers
        # keep their pure-NumPy paths, while vectorized V1/V3 helpers run directly.
        for call in (
            lambda: smf.pack_rgb_u8_to_bgr_f32(rgb, 0, 0, 12, 15, packed, 1.0),
            lambda: smf.pack_rgb_u8_to_bgr_u8(rgb, 0, 0, 12, 15,
                                              np.empty((12, 15, 3), np.uint8)),
            lambda: smf.rgb_u8_to_luma(rgb, 0, 0, 12, 15, np.empty((12, 15), np.float32)),
            lambda: smf.bgr_u8_to_luma_rows(rgb, np.empty((12, 15), np.float32), 0, 12),
            lambda: smf.pack_rgb_u16_to_bgr_f32_rows(
                rgb.astype(np.uint16), 0, 12, np.empty((12, 15, 3), np.float32)),
        ):
            try:
                call()
            except StackMFFKernelUnavailable:
                pass
            else:
                raise AssertionError('expected StackMFFKernelUnavailable')

        v1_out = np.full((12, 15), -1.0, np.float32)
        smf.v1_weighted_luma_rows(
            np.zeros((1, 2, 12, 15), np.float32), np.zeros((1, 2, 12, 15), np.float32),
            v1_out, 0, 12)
        assert np.all(v1_out == 0.0)
        v3_best = np.full((12, 15), -1, np.int32)
        v3_counts = np.zeros(2, np.int32)
        smf.v3_argmax_rows(np.zeros((2, 12, 15), np.float32), v3_best, v3_counts, 0, 12)
        assert int(v3_counts.sum()) == 12 * 15
        print('TIERS-OK')
    ''')
    res = _run_py_subprocess(code, timeout=300)
    assert res.returncode == 0, res.stdout + res.stderr
    assert 'TIERS-OK' in res.stdout


def test_misc_python_modules_prefer_native(monkeypatch):
    _require_native()
    from fusion_methods import _dct_kernels as dct
    from fusion_methods import _stackmff_kernels as smf
    from utils import _image_kernels as img

    seen = []
    real_misc = _native.misc_kernel

    def spy(name):
        fn = real_misc(name)
        if fn is not None:
            seen.append(name)
        return fn

    monkeypatch.setattr(_native, 'misc_kernel', spy)
    rng = np.random.default_rng(29)
    h, w = 16, 12
    gray = rng.integers(0, 256, (h, w), np.uint8)
    bgr = rng.integers(0, 256, (h, w, 3), np.uint8)
    gray_f32 = gray.astype(np.float32) / 255.0
    dct.block_variance_u8_band(gray, h, w, 8, np.empty((2, 2), np.float32), 0, 2)
    dct.block_variance_bgr_u8(bgr, h, w, 8, np.empty((2, 2), np.float32))
    dct.block_variance_f32(gray_f32, h, w, 8, np.empty((2, 2), np.float32))
    rgb = rng.integers(0, 256, (10, 14, 3), np.uint8)
    smf.pack_rgb_u8_to_bgr_f32(rgb, 0, 0, 10, 14, np.empty((10, 14, 3), np.float32), 1.0)
    smf.rgb_u8_to_luma_indexed(rgb, np.arange(10, dtype=np.int32), np.arange(14, dtype=np.int32),
                               np.empty((10, 14), np.float32))
    smf.bgr_u8_to_luma_rows(rgb, np.empty((10, 14), np.float32), 0, 10)
    smf.pack_rgb_u16_to_bgr_f32_rows(rgb.astype(np.uint16), 0, 10,
                                     np.empty((10, 14, 3), np.float32))
    u16 = rng.integers(0, 65536, (10, 14), np.uint16)
    u16_3ch = rng.integers(0, 65536, (10, 14, 3), np.uint16)
    img.sum_u16_2d_norm_f64(u16, 0, 10)
    img.apply_lut_bgr_rev_rows(rgb, rng.integers(0, 256, 256, dtype=np.uint8),
                               np.empty((10, 14, 3), np.uint8), 0, 10)
    img.u16_bgr_rev_to_display_u8(u16_3ch, np.empty((10, 14, 3), np.uint8), 0, 10)
    expected = {
        'of_block_variance_u8_band', 'of_block_variance_f32',
        'of_smf_pack_rgb_window', 'of_smf_rgb_u8_to_luma_indexed',
        'of_smf_u8_to_luma_rows', 'of_smf_pack_rows_f32',
        'of_sum_u16_2d_norm_f64', 'of_apply_lut_bgr_rev_rows',
        'of_u16_bgr_rev_to_display_u8',
    }
    assert expected <= set(seen)