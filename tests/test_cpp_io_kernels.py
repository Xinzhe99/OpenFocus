"""Bit-exact parity and end-to-end tests for C++17 I/O & decode kernels (cpp/io_kernels.cpp)."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile

from core import _native, image_loader, psd_export, raw_proxy


def _require_io_kernels():
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_io_tiff_postprocess_inplace"):
        pytest.skip("Native C++17 io_kernels not built")
    return mod


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("byteswap", [False, True])
@pytest.mark.parametrize("unpredict", [False, True])
@pytest.mark.parametrize("swap_rb", [False, True])
def test_tiff_postprocess_inplace_bit_exact(dtype, channels, byteswap, unpredict, swap_rb):
    mod = _require_io_kernels()
    if dtype == np.uint8 and byteswap:
        return
    rng = np.random.default_rng(77)
    shape = (37, 53) if channels == 1 else (37, 53, channels)
    raw = rng.integers(0, 256 if dtype == np.uint8 else 65536, shape, dtype=dtype)

    expected = raw.copy()
    if byteswap:
        expected = expected.byteswap()
    if unpredict:
        expected = np.cumsum(expected, axis=1, dtype=dtype)
    if swap_rb and channels >= 3:
        expected = expected.copy()
        expected[..., [0, 2]] = expected[..., [2, 0]]

    actual = raw.copy()
    mod.of_io_tiff_postprocess_inplace(actual, byteswap, unpredict, swap_rb, 2)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bpp,sample_bytes", [(2, 1), (4, 1), (4, 2), (6, 2)])
@pytest.mark.parametrize("filter_type", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("row_idx", [0, 1])
def test_png_scanline_opaque_parity(monkeypatch, bpp, sample_bytes, filter_type, row_idx):
    from core import _native
    from core._source_frame_preview import _png_scanline_is_opaque

    rng = np.random.default_rng(41 + bpp + sample_bytes + filter_type + row_idx)
    width = 17
    row_bytes = 1 + width * bpp
    buf = bytearray(rng.integers(0, 256, size=row_bytes + 9, dtype=np.uint8).tobytes())
    buf[9] = filter_type
    alpha_offsets = tuple(bpp - sample_bytes + i for i in range(sample_bytes))
    mod = _require_io_kernels()
    actual = int(mod.of_io_png_scanline_opaque(
        np.frombuffer(buf, dtype=np.uint8), 9, row_bytes, row_idx, bpp, sample_bytes))
    monkeypatch.setattr(_native, "load_native", lambda: None)
    expected = _png_scanline_is_opaque(buf, 9, row_bytes, row_idx, bpp, alpha_offsets)
    assert actual == (-1 if expected is None else int(expected))
    if filter_type <= 4:
        # Build an all-opaque scanline for the filter's raw-byte convention.
        opaque = bytearray(row_bytes + 4)
        opaque[4] = filter_type
        for x in range(width):
            for c in range(bpp):
                opaque[5 + x * bpp + c] = 0
            for off in alpha_offsets:
                if filter_type == 0 or (row_idx == 0 and filter_type == 2):
                    opaque[5 + x * bpp + off] = 255
                elif filter_type == 1 or (row_idx == 0 and filter_type == 4):
                    opaque[5 + x * bpp + off] = 255 if x == 0 else 0
                elif row_idx == 0 and filter_type == 3:
                    opaque[5 + x * bpp + off] = 255 if x == 0 else 128
                elif row_idx > 0 and filter_type == 3:
                    opaque[5 + x * bpp + off] = 128 if x == 0 else 0
        assert _png_scanline_is_opaque(opaque, 4, row_bytes, row_idx, bpp, alpha_offsets) is True
        assert int(mod.of_io_png_scanline_opaque(
            np.frombuffer(opaque, dtype=np.uint8), 4, row_bytes, row_idx, bpp, sample_bytes)) == 1


def test_packbits_decode_roundtrip_and_edge_cases():
    mod = _require_io_kernels()
    rng = np.random.default_rng(19)
    for payload in (
        b"",
        b"\x00" * 512,
        bytes(range(256)) * 3,
        b"AAAABBBBBBCDEFGH" + rng.integers(0, 256, 4096, dtype=np.uint8).tobytes(),
    ):
        encoded = psd_export.packbits_encode(payload)
        decoded = psd_export.packbits_decode(encoded, expected_length=len(payload))
        assert decoded == payload
    # C++ encoder must match the NumPy reference byte-for-byte and round-trip.
    edge_cases = (
        b"",
        b"\x00",
        b"\x7f\x80",
        b"\xaa" * 3,
        b"\xaa" * 127,
        b"\xaa" * 128,
        b"\xaa" * 129,
        b"\xaa" * 130,
        b"\xaa" * 256,
        b"\xaa" * 258,
        b"\x01\x02" + b"\xbb" * 130,
        bytes(i & 0xFF for i in range(513)),
        rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes(),
    )
    for raw in edge_cases:
        arr = np.frombuffer(raw, dtype=np.uint8)
        encoded = bytes(mod.of_io_packbits_encode(arr))
        assert encoded == psd_export._packbits_encode_numpy(raw)
        assert psd_export.packbits_encode(raw) == encoded
        assert psd_export.packbits_decode(encoded, expected_length=len(raw)) == raw

    # Whole-strip encoder: big-endian row counts + concatenated rows match the reference.
    strip_rows = np.stack([
        np.zeros(777, dtype=np.uint8),
        np.arange(777, dtype=np.uint8) & 0xFF,
        np.repeat(np.arange(60, dtype=np.uint8), 13)[:777],
        rng.integers(0, 256, size=777, dtype=np.uint8),
    ])
    for count_bytes, count_dtype in ((2, ">u2"), (4, ">u4")):
        counts, packed = mod.of_io_packbits_encode_rows(strip_rows, count_bytes)
        ref_rows = [psd_export._packbits_encode_numpy(row.tobytes()) for row in strip_rows]
        ref_counts = np.array([len(row) for row in ref_rows], dtype=count_dtype).tobytes()
        ref_packed = b"".join(ref_rows)
        assert bytes(counts) == ref_counts
        assert bytes(packed) == ref_packed
        assert psd_export._encode_rle_strip(strip_rows, count_dtype=count_dtype) == (
            ref_counts, ref_packed)
    empty_counts, empty_packed = mod.of_io_packbits_encode_rows(
        np.empty((0, 8), dtype=np.uint8), 2)
    assert bytes(empty_counts) == b"" and bytes(empty_packed) == b""

    # Strided channel planes encode identically without a contiguous full-plane copy.
    rgb = rng.integers(0, 256, size=(7, 777, 3), dtype=np.uint8)
    for plane in (rgb[..., 1], rgb[::2, ::-1, 0], np.asfortranarray(rgb[..., 0])):
        for count_bytes, count_dtype in ((2, ">u2"), (4, ">u4")):
            counts, packed = mod.of_io_packbits_encode_rows(plane, count_bytes)
            contiguous = np.ascontiguousarray(plane, dtype=np.uint8)
            ref_counts, ref_packed = psd_export._encode_rle_strip(
                np.ascontiguousarray(contiguous, dtype=np.uint8), count_dtype=count_dtype)
            assert bytes(counts) == ref_counts and bytes(packed) == ref_packed
            assert psd_export._encode_rle_plane(plane, count_dtype=count_dtype) == (
                ref_counts, (ref_packed,))

    # Header 128 is a PackBits no-op; must skip cleanly without corrupting output.
    stream = np.frombuffer(bytes([128, 1, 10, 20, 128, 254, 77]), dtype=np.uint8)
    dst = np.empty(16, dtype=np.uint8)
    got = int(mod.of_io_packbits_decode(stream, dst))
    assert dst[:got].tobytes() == bytes([10, 20, 77, 77, 77])


@pytest.mark.parametrize("spec", [
    {"dtype": np.uint16, "byteorder": ">", "compression": None, "predictor": 1},
    {"dtype": np.uint8, "byteorder": "<", "compression": "packbits", "predictor": 1},
    {"dtype": np.uint16, "byteorder": ">", "compression": "packbits", "predictor": 1},
    {"dtype": np.uint16, "byteorder": ">", "compression": "zlib", "predictor": 2},
])
def test_tiff_loader_end_to_end_matches_reference(tmp_path, spec):
    _require_io_kernels()
    rng = np.random.default_rng(101)
    h, w = 520, 520  # >= _PARALLEL_STRIP_MIN_PIXELS so parallel strip path runs
    limit = 256 if spec["dtype"] == np.uint8 else 65536
    rgb = rng.integers(0, limit, (h, w, 3), dtype=spec["dtype"])
    path = tmp_path / "sample.tif"
    tifffile.imwrite(
        str(path), rgb,
        photometric="rgb",
        byteorder=spec["byteorder"],
        compression=spec["compression"],
        predictor=spec["predictor"] if spec["compression"] else None,
        rowsperstrip=64,
    )
    loaded = image_loader.decode_image(str(path))
    assert loaded is not None
    expected_bgr = rgb[:, :, ::-1]
    np.testing.assert_array_equal(loaded, expected_bgr)


@pytest.mark.parametrize("out_dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("layout", [
    ((0, 0), (0, 1), (1, 0), (1, 1)),  # RGGB
    ((1, 1), (0, 1), (1, 0), (0, 0)),  # BGGR
    ((0, 1), (0, 0), (1, 1), (1, 0)),  # GRBG
])
def test_bayer_proxies_match_python_fallback_bit_exact(monkeypatch, out_dtype, layout):
    _require_io_kernels()
    rng = np.random.default_rng(303)
    vis = rng.integers(400, 16000, (130, 166), dtype=np.uint16)
    blacks = (512.0, 510.0, 514.0, 508.0)
    white = 15200.0
    wb = (1.85, 1.0, 1.45)

    native_luma = raw_proxy._bayer_luma_proxy(
        vis, layout, blacks, white, wb, 1.25, 2.4, 12.92, np.dtype(out_dtype),
        full_res=False, require_memory_fn=lambda _n: None,
    )
    native_bgr = raw_proxy._bayer_rgb_proxy(
        vis, layout, blacks, white, wb, 1.25, 2.4, 12.92, np.dtype(out_dtype),
        require_memory_fn=lambda _n: None,
    )
    monkeypatch.setattr(_native, "load_native", lambda: None)
    ref_luma = raw_proxy._bayer_luma_proxy(
        vis, layout, blacks, white, wb, 1.25, 2.4, 12.92, np.dtype(out_dtype),
        full_res=False, require_memory_fn=lambda _n: None,
    )
    ref_bgr = raw_proxy._bayer_rgb_proxy(
        vis, layout, blacks, white, wb, 1.25, 2.4, 12.92, np.dtype(out_dtype),
        require_memory_fn=lambda _n: None,
    )
    np.testing.assert_array_equal(native_luma, ref_luma)
    np.testing.assert_array_equal(native_bgr, ref_bgr)


@pytest.mark.parametrize("out_dtype", [np.uint8, np.uint16])
def test_xtrans_luma_proxy_matches_python_fallback_bit_exact(monkeypatch, out_dtype):
    _require_io_kernels()
    rng = np.random.default_rng(404)
    vis = rng.integers(400, 16000, (132, 168), dtype=np.uint16)
    # Standard Fujifilm 6x6 X-Trans CFA pattern (0=R, 1=G, 2=B).
    colors = np.array([
        [1, 2, 1, 1, 0, 1],
        [0, 1, 0, 2, 1, 2],
        [1, 2, 1, 1, 0, 1],
        [1, 0, 1, 1, 2, 1],
        [2, 1, 2, 0, 1, 0],
        [1, 0, 1, 1, 2, 1],
    ], dtype=np.uint8)
    blacks = (512.0, 512.0, 512.0)
    white = 15200.0
    wb = (1.9, 1.0, 1.5)

    native_luma = raw_proxy._xtrans_luma_proxy(
        vis, colors, blacks, white, wb, 1.15, 2.4, 12.92, np.dtype(out_dtype),
        require_memory_fn=lambda _n: None,
    )
    monkeypatch.setattr(_native, "load_native", lambda: None)
    ref_luma = raw_proxy._xtrans_luma_proxy(
        vis, colors, blacks, white, wb, 1.15, 2.4, 12.92, np.dtype(out_dtype),
        require_memory_fn=lambda _n: None,
    )
    np.testing.assert_array_equal(native_luma, ref_luma)
