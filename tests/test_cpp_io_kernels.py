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


def test_packbits_fallback_without_native_matches_canonical_numpy_bytes(monkeypatch):
    from core import _native

    rng = np.random.default_rng(29)
    raw_cases = (
        b"\xaa" * 130,
        b"\x01\x02" + b"\xbb" * 130,
        bytes(range(256)) * 3,
        rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes(),
    )
    monkeypatch.setattr(psd_export, "_native_packbits_encode", lambda: None)
    monkeypatch.setattr(psd_export, "_native_packbits_encode_rows", lambda: None)
    for raw in raw_cases:
        expected = psd_export._packbits_encode_numpy(raw)
        assert psd_export.packbits_encode(raw) == expected
        assert psd_export.packbits_decode(expected, expected_length=len(raw)) == raw

    strip = np.stack([np.zeros(777, dtype=np.uint8), np.arange(777, dtype=np.uint8) & 0xFF,
                      rng.integers(0, 256, size=777, dtype=np.uint8)])
    rows = [psd_export._packbits_encode_numpy(row.tobytes()) for row in strip]
    expected_counts = np.array([len(row) for row in rows], dtype=">u2").tobytes()
    assert psd_export._encode_rle_strip(strip) == (expected_counts, b"".join(rows))

    monkeypatch.setattr(_native, "load_native", lambda: None)
    for raw in raw_cases:
        encoded = psd_export._packbits_encode_numpy(raw)
        assert psd_export.packbits_decode(encoded, expected_length=len(raw)) == raw


def test_packbits_native_byte_exact_for_run_and_pair_dense_rows():
    """Native word-level scanner must match canonical NumPy bytes on every run density.

    Rows with many equal adjacent pairs but few triples (pairs, or runs just
    below the PackBits run threshold) and rows with long homogeneous runs cover
    both sides of the encoder's previous scalar/word split: the emitted byte
    stream must stay identical to the canonical reference.
    """
    mod = _require_io_kernels()
    rng = np.random.default_rng(20261227)
    pair_dense = np.repeat(rng.integers(0, 256, size=512, dtype=np.uint8), 2)
    run_rows = (
        pair_dense,
        np.zeros(1024, dtype=np.uint8),
        np.full(1024, 255, dtype=np.uint8),
        np.repeat(np.array([0, 1, 2], dtype=np.uint8), [3, 4, 127]),
        np.repeat(np.array([0, 1, 2, 3], dtype=np.uint8), [63, 64, 128, 129]),
        np.repeat(np.array([7, 8, 9], dtype=np.uint8), [129, 130, 128]),
        np.concatenate([np.tile(np.array([1, 1, 1, 2, 2, 3], dtype=np.uint8), 23),
                        rng.integers(0, 256, size=1024 - 138 - 130, dtype=np.uint8),
                        np.full(130, 9, dtype=np.uint8)]),
        np.concatenate([rng.integers(0, 256, size=60, dtype=np.uint8),
                        np.full(3, 5, dtype=np.uint8)]),
        rng.integers(0, 4, size=4096, dtype=np.uint8) * 64,
        # Mixed two-byte runs separated by single bytes (no triple except the 2-run pair boundary).
        np.tile(np.array([10, 10, 11, 12, 12, 13, 14, 14, 15], dtype=np.uint8), 80),
    )
    for row in run_rows:
        expected = psd_export._packbits_encode_numpy(row.tobytes())
        assert bytes(mod.of_io_packbits_encode(row)) == expected
        assert psd_export.packbits_encode(row) == expected
        assert psd_export.packbits_decode(expected, expected_length=row.size) == row.tobytes()
    rows = np.stack([row for row in run_rows if row.size == 1024])
    for count_bytes, count_dtype in ((2, ">u2"), (4, ">u4")):
        ref_rows = [psd_export._packbits_encode_numpy(row.tobytes()) for row in rows]
        ref_counts = np.array([len(r) for r in ref_rows], dtype=count_dtype).tobytes()
        counts, packed = mod.of_io_packbits_encode_rows(rows, count_bytes)
        assert bytes(counts) == ref_counts
        assert bytes(packed) == b"".join(ref_rows)


def test_layered_psd_bytes_match_canonical_numpy_encoder(monkeypatch):
    """Full PSD document bytes (headers, counts, RLE strips) are encoder-independent."""
    rng = np.random.default_rng(1717)
    h, w = 67, 53
    composite = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    composite[:, : w // 2] = 128  # run-heavy half
    layers = []
    for i in range(2):
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        rgb[:, :w // 3] = ((np.arange(w // 3, dtype=np.uint8) // 4) * 7 + i)[None, :, None]
        mask = np.where(np.arange(w)[None, :] < w // 2, 255, 0).astype(np.uint8)
        layers.append(psd_export.PsdLayerSpec(
            name=f"Layer {i}", rgb=rgb, visible=(i == 0),
            alpha=mask if i == 0 else None, user_mask=None if i == 0 else mask))

    native_bytes = psd_export.write_psd_bytes(composite, layers)
    monkeypatch.setattr(psd_export, "_native_packbits_encode", lambda: None)
    monkeypatch.setattr(psd_export, "_native_packbits_encode_rows", lambda: None)
    fallback_bytes = psd_export.write_psd_bytes(composite, layers)
    assert native_bytes == fallback_bytes
    assert native_bytes.startswith(b"8BPS\x00\x01")


def test_layered_psd_gray_layers_reuse_gray_plane(monkeypatch):
    """Grayscale composites/layers expand to three channel views over one plane, byte-identically."""
    rng = np.random.default_rng(2718)
    h, w = 59, 71
    comp_gray = np.ascontiguousarray(rng.integers(0, 256, (h, w), dtype=np.uint8))
    layer_grays = [np.ascontiguousarray(rng.integers(0, 256, (h, w), dtype=np.uint8))
                   for _ in range(2)]
    mask = np.where(np.arange(w)[None, :] < w // 2, 255, 0).astype(np.uint8)

    comp_rgb, comp_alpha = psd_export._to_color_uint8(comp_gray, rgb=True)
    assert comp_rgb.shape == (h, w, 3) and comp_alpha is None
    assert np.shares_memory(comp_rgb, comp_gray)
    assert np.shares_memory(comp_rgb[..., 0], comp_rgb[..., 2])
    layers = []
    for i, gray in enumerate(layer_grays):
        rgb, alpha = psd_export._to_color_uint8(gray, rgb=True)
        assert np.shares_memory(rgb, gray)
        layers.append(psd_export.PsdLayerSpec(
            name=f"Gray {i}", rgb=rgb, visible=(i == 0),
            alpha=alpha, user_mask=mask if i == 0 else None))

    native_bytes = psd_export.write_psd_bytes(comp_rgb, layers, icc_profile=b"profile")
    ref_layers = [psd_export.PsdLayerSpec(
        name=spec.name, rgb=np.repeat(gray[..., None], 3, axis=2), visible=spec.visible,
        alpha=spec.alpha, user_mask=spec.user_mask)
        for spec, gray in zip(layers, layer_grays)]
    ref_bytes = psd_export.write_psd_bytes(
        np.repeat(comp_gray[..., None], 3, axis=2), ref_layers, icc_profile=b"profile")
    assert native_bytes == ref_bytes

    monkeypatch.setattr(psd_export, "_native_packbits_encode", lambda: None)
    monkeypatch.setattr(psd_export, "_native_packbits_encode_rows", lambda: None)
    assert psd_export.write_psd_bytes(comp_rgb, layers, icc_profile=b"profile") == ref_bytes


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


@pytest.mark.parametrize("spec", [
    {"dtype": np.uint8, "byteorder": "<", "compression": "packbits", "predictor": 1},
    {"dtype": np.uint16, "byteorder": "<", "compression": "deflate", "predictor": 2},
    {"dtype": np.uint16, "byteorder": ">", "compression": "lzw", "predictor": 2},
])
def test_tiff_loader_without_native_uses_tifffile_fallback(tmp_path, monkeypatch, spec):
    from core import _native
    rng = np.random.default_rng(107)
    h, w = 520, 520  # >= _PARALLEL_STRIP_MIN_PIXELS so the parallel strip path runs
    limit = 256 if spec["dtype"] == np.uint8 else 65536
    rgb = rng.integers(0, limit, (h, w, 3), dtype=spec["dtype"])
    path = tmp_path / "fallback.tif"
    tifffile.imwrite(
        str(path), rgb,
        photometric="rgb",
        byteorder=spec["byteorder"],
        compression=spec["compression"],
        predictor=spec["predictor"],
        rowsperstrip=64,
    )
    monkeypatch.setattr(_native, "load_native", lambda: None)
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        np.testing.assert_array_equal(image_loader._decode_strips_parallel(page, 4), page.asarray())
    np.testing.assert_array_equal(image_loader.decode_image(str(path)), rgb[:, :, ::-1])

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
@pytest.mark.parametrize("layout", [
    ((0, 0), (0, 1), (1, 0), (1, 1)),  # RGGB
    ((1, 1), (0, 1), (1, 0), (0, 0)),  # BGGR
    ((0, 1), (0, 0), (1, 1), (1, 0)),  # GRBG
    ((1, 0), (0, 0), (1, 1), (0, 1)),  # GBRG
])
def test_bayer_full_res_luma_matches_python_fallback_bit_exact(
    monkeypatch, out_dtype, layout,
):
    mod = _require_io_kernels()
    if not hasattr(mod, "of_raw_bayer_luma_full_prepare"):
        pytest.skip("Native C++17 full-res Bayer luma kernels not built")
    rng = np.random.default_rng(313)
    vis = rng.integers(0, 65536, (130, 166), dtype=np.uint16)
    blacks = (512.0, 510.0, 514.0, 508.0)
    white = 15200.0
    wb = (1.85, 1.0, 1.45)

    native = raw_proxy._bayer_luma_proxy(
        vis, layout, blacks, white, wb, 1.25, 2.4, 12.92, np.dtype(out_dtype),
        full_res=True, require_memory_fn=lambda _n: None,
    )
    monkeypatch.setattr(_native, "load_native", lambda: None)
    fallback = raw_proxy._bayer_luma_proxy(
        vis, layout, blacks, white, wb, 1.25, 2.4, 12.92, np.dtype(out_dtype),
        full_res=True, require_memory_fn=lambda _n: None,
    )
    np.testing.assert_array_equal(native, fallback)


@pytest.mark.parametrize("shape", [(2, 2), (6, 10), (34, 18)])
def test_bayer_full_res_luma_edge_dimensions_and_strided_input_match_fallback(
    monkeypatch, shape,
):
    mod = _require_io_kernels()
    if not hasattr(mod, "of_raw_bayer_luma_full_apply"):
        pytest.skip("Native C++17 full-res Bayer luma kernels not built")
    rng = np.random.default_rng(317)
    base = rng.integers(0, 65536, (shape[0] * 2 + 4, shape[1] * 2 + 6), dtype=np.uint16)
    vis = base[1:1 + shape[0] * 2:2, 2:2 + shape[1] * 2:2]
    layout = ((0, 0), (0, 1), (1, 0), (1, 1))
    blacks = (100.0, 200.0, 300.0, 400.0)
    white = 65535.0
    wb = (0.25, 1.0, 2.5)

    native = raw_proxy._bayer_luma_proxy(
        vis, layout, blacks, white, wb, 0.3, 1.0, 0.0, np.dtype(np.uint16),
        full_res=True, require_memory_fn=lambda _n: None,
    )
    monkeypatch.setattr(_native, "load_native", lambda: None)
    fallback = raw_proxy._bayer_luma_proxy(
        vis, layout, blacks, white, wb, 0.3, 1.0, 0.0, np.dtype(np.uint16),
        full_res=True, require_memory_fn=lambda _n: None,
    )
    np.testing.assert_array_equal(native, fallback)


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


@pytest.mark.parametrize("out_dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("strided", [False, True])
def test_mono_luma_proxy_matches_python_fallback_bit_exact(monkeypatch, out_dtype, strided):
    mod = _require_io_kernels()
    if not hasattr(mod, "of_io_mono_luma_full"):
        pytest.skip("Native C++17 monochrome RAW luma kernel not built")
    rng = np.random.default_rng(505)
    if strided:
        full = rng.integers(0, 65536, (133, 169), dtype=np.uint16)
        vis = full[1::2, 2::2]
    else:
        vis = rng.integers(0, 65536, (66, 84), dtype=np.uint16)
    thresholds = np.array(
        [0, 1, 511, 512, 513, 4096, 8192, 15199, 15200, 15201, 65535], dtype=np.uint16,
    )
    vis[0, :thresholds.size] = thresholds
    kwargs = dict(
        black_val=512.0, white_val=15200.0, exp_shift=1.25,
        gamma_a=2.4, gamma_b=12.92, out_dtype=out_dtype,
    )
    native = raw_proxy._mono_luma_proxy(vis, **kwargs)
    monkeypatch.setattr(_native, "load_native", lambda: None)
    fallback = raw_proxy._mono_luma_proxy(vis, **kwargs)
    np.testing.assert_array_equal(native, fallback)


def _psd_score_reference(src, reference, lap):
    diff = np.abs(src.astype(np.int16) - reference.astype(np.int16)).astype(np.uint8)
    score = (diff[..., 0].astype(np.float32) + diff[..., 1] + diff[..., 2]) * np.float32(1.0 / 3.0)
    capped = np.minimum(np.abs(lap), np.float32(64.0))
    return score - np.float32(0.05) * capped


def test_psd_score_rows_matches_reference_bit_exact():
    mod = _require_io_kernels()
    rng = np.random.default_rng(73)
    for shape in ((1, 1), (3, 4), (37, 53), (257, 13)):
        h, w = shape
        src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        ref = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        lap = rng.uniform(-200.0, 200.0, (h, w)).astype(np.float32)
        if h == 3 and w == 4:
            lap[0, :] = [0.0, -0.0, 64.0, -64.0]
            lap[1, :] = [65.0, np.inf, -np.inf, np.nan]
        out = np.empty((h, w), dtype=np.float32)
        mod.of_io_psd_score_rows(src, ref, lap, out)
        expected = _psd_score_reference(src, ref, lap)
        assert np.array_equal(out, expected, equal_nan=True)

    # Strided row/column slices must not need a contiguous copy.
    base = rng.integers(0, 256, (30, 80, 3), dtype=np.uint8)
    src = base[::2, 1::2]
    ref = base[::-2, ::-2]
    lap = rng.uniform(-100.0, 100.0, (30, 80)).astype(np.float32)[::2, 1::2]
    out = np.empty((15, 80), dtype=np.float32)[:, ::2]
    mod.of_io_psd_score_rows(src, ref, lap, out)
    assert np.array_equal(out, _psd_score_reference(src, ref, lap), equal_nan=True)


@pytest.mark.parametrize("winner_dtype", [np.int16, np.int32])
def test_psd_winner_update_matches_reference_bit_exact(winner_dtype):
    mod = _require_io_kernels()
    rng = np.random.default_rng(91 + np.dtype(winner_dtype).itemsize)
    for shape in ((1, 1), (3, 4), (37, 53)):
        h, w = shape
        score = rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
        score[0, 0], score[-1, -1] = np.nan, np.inf
        base_best = rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
        base_best[0, 0] = np.inf
        best = base_best.copy()
        winner = np.zeros((h, w), dtype=winner_dtype)
        mod.of_io_psd_winner_update(score, best, winner, 7)
        expected_best = base_best.copy()
        expected_winner = np.zeros((h, w), dtype=winner_dtype)
        better = score < expected_best
        expected_best[better] = score[better]
        expected_winner[better] = 7
        assert np.array_equal(best, expected_best)
        assert np.array_equal(winner, expected_winner)

    # Non-contiguous target views preserve strict-< tie handling in place.
    score = rng.normal(0.0, 2.0, (30, 40)).astype(np.float32)
    score[1, 1] = score[0, 0]
    best_base = np.full((60, 80), np.inf, dtype=np.float32)
    winner_base = np.zeros((60, 80), dtype=winner_dtype)
    mod.of_io_psd_winner_update(score, best_base[::2, 1::2], winner_base[::2, 1::2], 3)
    expected_best = np.full((30, 40), np.inf, dtype=np.float32)
    expected_winner = np.zeros((30, 40), dtype=winner_dtype)
    better = score < expected_best
    expected_best[better] = score[better]
    expected_winner[better] = 3
    assert np.array_equal(best_base[::2, 1::2], expected_best)
    assert np.array_equal(winner_base[::2, 1::2], expected_winner)


def test_psd_fallback_winner_map_matches_python_scoring_and_merges(monkeypatch):
    mod = _require_io_kernels()
    assert hasattr(mod, "of_io_psd_score_rows") and hasattr(mod, "of_io_psd_winner_update")
    rng = np.random.default_rng(199)
    h, w = 131, 157
    result = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    frames = [rng.integers(0, 256, (h - 5, w - 7, 3), dtype=np.uint8) for _ in range(4)]
    valid = rng.integers(0, 2, (h - 5, w - 7), dtype=np.uint8).astype(bool)
    offsets = [(i, i * 2) for i in range(len(frames))]
    kwargs = dict(frame_loader=lambda i: frames[i], offsets=offsets,
                  valid_masks=[valid] * len(frames), compute_valid_flags=[False] * len(frames),
                  max_work_edge=80)
    native = psd_export._compute_winner_map(result, len(frames), **kwargs)
    native_score = psd_export._frame_work_score(
        result[:90, :110], frames[0], valid, 0, 0, 110, 90, 110, 90)
    with monkeypatch.context() as patch:
        patch.setattr(psd_export, "_native_psd_score", lambda: None)
        patch.setattr(psd_export, "_native_psd_update", lambda: None)
        fallback = psd_export._compute_winner_map(result, len(frames), **kwargs)
        fallback_score = psd_export._frame_work_score(
            result[:90, :110], frames[0], valid, 0, 0, 110, 90, 110, 90)
    assert np.array_equal(native, fallback)
    assert np.array_equal(native_score, fallback_score)

    calls = []

    def cancelled():
        calls.append(None)
        return len(calls) > 1

    with pytest.raises(ValueError, match="cancelled"):
        psd_export._compute_winner_map(result, len(frames), cancelled=cancelled,
                                       frame_loader=lambda i: frames[i], offsets=offsets)
    assert len(calls) > 1


def test_psd_build_layer_mask_bit_exact():
    mod = _require_io_kernels()
    assert hasattr(mod, "of_io_psd_build_layer_mask")
    rng = np.random.default_rng(4242)
    res_h, res_w = 23, 31
    fh, fw = 19, 27
    offsets = [(0, 0), (3, 0), (0, 4), (3, 4),
               (res_w - 5, res_h - 7), (res_w + 4, res_h + 3),
               (res_w, res_h - 2), (res_w - 6, res_h)]
    for dtype in (np.int16, np.uint16, np.uint8, np.int32):
        winner = rng.integers(0, 6, (res_h, res_w), dtype=dtype)
        for ox, oy in offsets:
            expected = np.zeros((fh, fw), dtype=np.uint8)
            roi = winner[oy:min(res_h, oy + fh), ox:min(res_w, ox + fw)]
            if roi.size:
                expected[:roi.shape[0], :roi.shape[1]] = np.where(
                    roi == 2, np.uint8(255), np.uint8(0))
            mask = np.full((fh, fw), 77, dtype=np.uint8)
            mod.of_io_psd_build_layer_mask(winner, 2, ox, oy, mask, 2)
            np.testing.assert_array_equal(mask, expected)
