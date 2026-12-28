"""Parity tests for the native C++ JPEG/TIFF fast header scanners and Python fallback."""
from __future__ import annotations

import struct

import numpy as np
import pytest
import tifffile
from PIL import Image

from core import _fast_header_scan as fhs
from core import source_frames as sf
from utils.image_utils import srgb_icc_profile


def _native_module():
    module = fhs._native_header_module()
    if module is None:
        pytest.skip("native fast header scanner extension not built")
    return module


def _frame_signature(frame):
    return (
        frame.shape, frame.dtype.str, frame.orientation, frame.grayscale,
        frame._jpeg_components, frame._jpeg_single_scan, frame._tiff_strip_bytes,
        frame._direct_tiff_hint, frame.preview_is_available,
    )


def _scan_jpeg(path, monkeypatch=None):
    meta, prof = [], []
    if monkeypatch is None:
        result = fhs.fast_scan_jpeg_header(path, 1.0, None, meta, prof)
    else:
        with monkeypatch.context() as ctx:
            ctx.setattr(fhs, "_native_header_module", lambda: None)
            result = fhs.fast_scan_jpeg_header(path, 1.0, None, meta, prof)
    return result, meta, prof


def _scan_png(path, monkeypatch=None):
    meta, prof = [], []
    args = (path, 1.0, None, meta, prof)
    if monkeypatch is None:
        result = fhs.fast_scan_png_header(*args)
    else:
        with monkeypatch.context() as ctx:
            ctx.setattr(fhs, "_native_header_module", lambda: None)
            result = fhs.fast_scan_png_header(*args)
    return result, meta, prof


def _scan_dng(path, monkeypatch=None):
    if monkeypatch is None:
        return fhs.fast_is_dng_tiff(path)
    with monkeypatch.context() as ctx:
        ctx.setattr(fhs, "_native_header_module", lambda: None)
        return fhs.fast_is_dng_tiff(path)


def _scan_tiff(path, monkeypatch=None):
    meta, prof, px = [], [], []
    args = (path, 1.0, None, meta, px, prof)
    if monkeypatch is None:
        result = fhs.fast_scan_tiff_header(*args)
    else:
        with monkeypatch.context() as ctx:
            ctx.setattr(fhs, "_native_header_module", lambda: None)
            result = fhs.fast_scan_tiff_header(*args)
    return result, meta, prof, px


def _assert_same_scan(native, python, meta_n=None, meta_p=None, prof_n=None, prof_p=None, px_n=None, px_p=None):
    assert (native is None) == (python is None)
    if native is None:
        return
    assert _frame_signature(native[0][0]) == _frame_signature(python[0][0])
    assert native[1] == python[1]
    if meta_n is not None:
        assert meta_n == meta_p
    if prof_n is not None:
        assert prof_n == prof_p
    if px_n is not None:
        assert px_n == px_p


def test_native_jpeg_header_parity_and_dispatch(tmp_path, monkeypatch):
    _native_module()
    profile = srgb_icc_profile()
    exif = Image.Exif()
    exif[271] = "OpenFocusCam"
    exif[274] = 6
    rgb = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    gray = np.arange(20 * 28, dtype=np.uint8).reshape(20, 28)
    rgb_path = str(tmp_path / "rgb.jpg")
    gray_path = str(tmp_path / "gray.jpg")
    Image.fromarray(rgb).save(rgb_path, format="JPEG", quality=92, exif=exif.tobytes(), icc_profile=profile)
    Image.fromarray(gray).save(gray_path, format="JPEG", quality=92, exif=exif.tobytes())

    # The native path is actually used when the extension is present.
    monkeypatch.setattr(fhs, "_scan_jpeg_header_python", lambda *a, **kw: pytest.fail("native JPEG path not used"))
    native, meta_n, prof_n = _scan_jpeg(rgb_path)
    assert native is not None and len(native) == 2
    frame = native[0][0]
    assert frame.shape == (32, 24, 3) and frame.orientation == 6
    assert frame._jpeg_components == 3 and frame._jpeg_single_scan is True
    assert meta_n and meta_n[0][0] and prof_n == [profile]

    monkeypatch.undo()
    python, meta_p, prof_p = _scan_jpeg(rgb_path, monkeypatch)
    _assert_same_scan(native, python, meta_n, meta_p, prof_n, prof_p)

    native_g, meta_n_g, _ = _scan_jpeg(gray_path)
    assert native_g is not None
    gframe = native_g[0][0]
    assert gframe.shape == (28, 20, 3) and gframe.grayscale is True
    assert gframe._jpeg_components == 1 and gframe.orientation == 6
    python_g, meta_p_g, prof_p_g = _scan_jpeg(gray_path, monkeypatch)
    _assert_same_scan(native_g, python_g, meta_n_g, meta_p_g, None, prof_p_g)


def test_native_jpeg_unsupported_and_malformed_fail_closed(tmp_path, monkeypatch):
    _native_module()
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    progressive = str(tmp_path / "progressive.jpg")
    Image.fromarray(rgb).save(progressive, format="JPEG", quality=90, progressive=True)
    assert _scan_jpeg(progressive)[0] is None
    assert _scan_jpeg(progressive, monkeypatch)[0] is None

    valid = str(tmp_path / "valid.jpg")
    Image.fromarray(rgb).save(valid, format="JPEG", quality=90)
    raw = (tmp_path / "valid.jpg").read_bytes()
    malformed = tmp_path / "malformed.jpg"
    malformed.write_bytes(b"not a jpeg")
    truncated = tmp_path / "truncated.jpg"
    truncated.write_bytes(raw[:40])
    for path in (malformed, truncated):
        assert _scan_jpeg(str(path))[0] is None
        assert _scan_jpeg(str(path), monkeypatch)[0] is None


def _patch_tiff_short(raw: bytes, tag_id: int, value: int) -> bytes:
    data = bytearray(raw)
    order = data[:2]
    endian = "<" if order == b"II" else ">"
    assert struct.unpack_from(f"{endian}H", data, 2)[0] == 42
    ifd_off = struct.unpack_from(f"{endian}I", data, 4)[0]
    n = struct.unpack_from(f"{endian}H", data, ifd_off)[0]
    for i in range(n):
        off = ifd_off + 2 + i * 12
        tag, ftype, count = struct.unpack_from(f"{endian}HHI", data, off)
        if tag == tag_id and ftype == 3 and count == 1:
            struct.pack_into(f"{endian}H", data, off + 8, value)
            return bytes(data)
    raise AssertionError(f"tag {tag_id} not found")


def _rename_tiff_tag(raw: bytes, old_tag: int, new_tag: int) -> bytes:
    data = bytearray(raw)
    endian = "<" if data[:2] == b"II" else ">"
    assert struct.unpack_from(f"{endian}H", data, 2)[0] == 42
    ifd_off = struct.unpack_from(f"{endian}I", data, 4)[0]
    n = struct.unpack_from(f"{endian}H", data, ifd_off)[0]
    for i in range(n):
        off = ifd_off + 2 + i * 12
        if struct.unpack_from(f"{endian}H", data, off)[0] == old_tag:
            struct.pack_into(f"{endian}H", data, off, new_tag)
            return bytes(data)
    raise AssertionError(f"tag {old_tag} not found")


def test_native_tiff_header_parity_and_dispatch(tmp_path, monkeypatch):
    _native_module()
    rng = np.random.default_rng(17)
    rgb16 = rng.integers(0, 65536, (64, 80, 3), dtype=np.uint16)
    p = str(tmp_path / "rgb16.tif")
    tifffile.imwrite(
        p, rgb16, photometric="rgb", rowsperstrip=16, software="OpenFocusTest",
        description='<?xml version="1.0"?><OME><Image><Pixels PhysicalSizeX="0.25" PhysicalSizeXUnit="um"/></Image></OME>',
        resolution=(300, 300), resolutionunit="CENTIMETER", metadata=None,
    )

    # Direct native dispatch.
    monkeypatch.setattr(fhs, "_scan_tiff_header_python", lambda *a, **kw: pytest.fail("native TIFF path not used"))
    native, meta_n, prof_n, px_n = _scan_tiff(p)
    assert native is not None and len(native) == 2
    frame = native[0][0]
    assert frame.shape == (64, 80, 3) and frame.dtype == np.uint16
    assert frame._direct_tiff_hint is not None
    assert px_n and abs(px_n[0] - 0.25) < 1e-9
    assert meta_n and meta_n[0][0]

    monkeypatch.undo()
    python, meta_p, prof_p, px_p = _scan_tiff(p, monkeypatch)
    _assert_same_scan(native, python, meta_n, meta_p, prof_n, prof_p, px_n, px_p)

    # Orientation 6 swaps logical dimensions for both paths.
    oriented_path = str(tmp_path / "orient6.tif")
    rgb8 = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    tifffile.imwrite(
        oriented_path, rgb8, photometric="rgb", metadata=None,
        extratags=[(274, "H", 1, 6, False)],
    )
    native_o, meta_n_o, prof_n_o, px_n_o = _scan_tiff(oriented_path)
    assert native_o is not None and native_o[0][0].shape == (30, 20, 3)
    assert native_o[0][0].orientation == 6
    python_o, meta_p_o, prof_p_o, px_p_o = _scan_tiff(oriented_path, monkeypatch)
    _assert_same_scan(native_o, python_o, meta_n_o, meta_p_o, prof_n_o, prof_p_o, px_n_o, px_p_o)

    # Compressed many-strip zlib RGB TIFF exposes strip_bytes for both paths.
    zlib_path = str(tmp_path / "zlib_strips.tif")
    zrgb = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    tifffile.imwrite(zlib_path, zrgb, photometric="rgb", compression="zlib", rowsperstrip=64, metadata=None)
    native_z, meta_n_z, prof_n_z, px_n_z = _scan_tiff(zlib_path)
    assert native_z is not None and native_z[0][0]._tiff_strip_bytes > 0
    python_z, meta_p_z, prof_p_z, px_p_z = _scan_tiff(zlib_path, monkeypatch)
    _assert_same_scan(native_z, python_z, meta_n_z, meta_p_z, prof_n_z, prof_p_z, px_n_z, px_p_z)

    # Miniswhite grayscale zlib has no parallel RGB strip hint.
    gray_path = str(tmp_path / "miniswhite.tif")
    tifffile.imwrite(
        gray_path, np.zeros((256, 256), dtype=np.uint8), photometric="miniswhite",
        compression="zlib", rowsperstrip=32, metadata=None,
    )
    native_g, meta_n_g, prof_n_g, px_n_g = _scan_tiff(gray_path)
    assert native_g is not None and native_g[0][0]._tiff_strip_bytes == 0
    python_g, meta_p_g, prof_p_g, px_p_g = _scan_tiff(gray_path, monkeypatch)
    _assert_same_scan(native_g, python_g, meta_n_g, meta_p_g, prof_n_g, prof_p_g, px_n_g, px_p_g)


def test_native_tiff_icc_and_exif_parity(tmp_path, monkeypatch):
    _native_module()
    profile = srgb_icc_profile()
    rgb = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    p = str(tmp_path / "pil_meta.tif")
    Image.fromarray(rgb).save(p, format="TIFF", icc_profile=profile)

    native, meta_n, prof_n, px_n = _scan_tiff(p)
    assert native is not None
    assert prof_n == [profile]
    python, meta_p, prof_p, px_p = _scan_tiff(p, monkeypatch)
    _assert_same_scan(native, python, meta_n, meta_p, prof_n, prof_p, px_n, px_p)


def test_native_tiff_unsupported_and_malformed_fail_closed(tmp_path, monkeypatch):
    _native_module()
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    valid = str(tmp_path / "valid.tif")
    tifffile.imwrite(valid, rgb, photometric="rgb", metadata=None)
    raw = (tmp_path / "valid.tif").read_bytes()

    multi = str(tmp_path / "multi.tif")
    with tifffile.TiffWriter(multi) as tw:
        tw.write(rgb, photometric="rgb", metadata=None)
        tw.write(rgb, photometric="rgb", metadata=None)
    tiled = str(tmp_path / "tiled.tif")
    tifffile.imwrite(tiled, rgb, photometric="rgb", tile=(16, 16), metadata=None)
    bigtiff = str(tmp_path / "big.tif")
    tifffile.imwrite(bigtiff, rgb, photometric="rgb", bigtiff=True, metadata=None)

    for path in (multi, tiled, bigtiff):
        assert _scan_tiff(path)[0] is None
        assert _scan_tiff(path, monkeypatch)[0] is None

    # Unsupported compression (JPEG = 7) and bad BitsPerSample fail closed.
    bad_compression = tmp_path / "bad_compression.tif"
    bad_compression.write_bytes(_patch_tiff_short(raw, 259, 7))
    # Missing PhotometricInterpretation must not default to miniswhite.
    gray = tmp_path / "gray.tif"
    tifffile.imwrite(gray, np.zeros((32, 48), dtype=np.uint8), metadata=None)
    missing_photometric = tmp_path / "missing_photometric.tif"
    missing_photometric.write_bytes(_rename_tiff_tag(gray.read_bytes(), 262, 65000))
    for path in (bad_compression, missing_photometric):
        assert _scan_tiff(str(path))[0] is None
        assert _scan_tiff(str(path), monkeypatch)[0] is None

    truncated = tmp_path / "truncated.tif"
    truncated.write_bytes(raw[:20])
    header_only = tmp_path / "header_only.tif"
    header_only.write_bytes(raw[:8])
    garbage = tmp_path / "garbage.tif"
    garbage.write_bytes(b"II*\x00" + b"\xff" * 32)
    for path in (truncated, header_only, garbage):
        assert _scan_tiff(str(path))[0] is None
        assert _scan_tiff(str(path), monkeypatch)[0] is None


def _move_png_exif_to_tail(raw: bytes) -> bytes:
    out = [raw[:8]]
    exif = b""
    pos = 8
    while pos + 12 <= len(raw):
        length = struct.unpack_from(">I", raw, pos)[0]
        end = pos + 12 + length
        ctype = raw[pos + 4:pos + 8]
        if ctype == b"eXIf":
            exif = raw[pos:end]
        elif ctype == b"IEND":
            out.append(exif)
            out.append(raw[pos:end])
            break
        else:
            out.append(raw[pos:end])
        pos = end
    return b"".join(out)


def test_native_png_header_parity_and_dispatch(tmp_path, monkeypatch):
    _native_module()
    exif = Image.Exif()
    exif[271] = "OpenFocusPngCam"
    exif[274] = 6
    rgb = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    rgb_path = str(tmp_path / "rgb.png")
    Image.fromarray(rgb, "RGB").save(rgb_path, format="PNG", exif=exif.tobytes())

    monkeypatch.setattr(fhs, "_scan_png_header_python", lambda *a, **kw: pytest.fail("native PNG path not used"))
    native, meta_n, prof_n = _scan_png(rgb_path)
    assert native is not None and len(native) == 2
    frame = native[0][0]
    assert frame.shape == (30, 20, 3) and frame.dtype == np.uint8 and frame.orientation == 6
    assert not frame.grayscale and meta_n and meta_n[0][0]

    monkeypatch.undo()
    python, meta_p, prof_p = _scan_png(rgb_path, monkeypatch)
    _assert_same_scan(native, python, meta_n, meta_p, prof_n, prof_p)

    gray_path = str(tmp_path / "gray.png")
    Image.fromarray(np.arange(16 * 24, dtype=np.uint8).reshape(16, 24), "L").save(gray_path, format="PNG")
    native_g, meta_n_g, prof_n_g = _scan_png(gray_path)
    assert native_g is not None
    gframe = native_g[0][0]
    assert gframe.shape == (16, 24, 3) and gframe.dtype == np.uint8 and gframe.grayscale is True
    python_g, meta_p_g, prof_p_g = _scan_png(gray_path, monkeypatch)
    _assert_same_scan(native_g, python_g, meta_n_g, meta_p_g, prof_n_g, prof_p_g)


def test_native_png_icc_16bit_and_tail_exif_parity(tmp_path, monkeypatch):
    _native_module()
    import cv2
    profile = srgb_icc_profile()
    rgb = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    icc_path = str(tmp_path / "icc.png")
    Image.fromarray(rgb, "RGB").save(icc_path, format="PNG", icc_profile=profile)

    monkeypatch.setattr(fhs, "_scan_png_header_python", lambda *a, **kw: pytest.fail("native PNG path not used"))
    native, meta_n, prof_n = _scan_png(icc_path)
    assert native is not None and prof_n == [profile]
    monkeypatch.undo()
    python, meta_p, prof_p = _scan_png(icc_path, monkeypatch)
    _assert_same_scan(native, python, meta_n, meta_p, prof_n, prof_p)

    rgb16_path = str(tmp_path / "rgb16.png")
    assert cv2.imwrite(rgb16_path, np.full((10, 14, 3), 40000, np.uint16))
    native16, meta_n16, prof_n16 = _scan_png(rgb16_path)
    assert native16 is not None and native16[0][0].shape == (10, 14, 3)
    assert native16[0][0].dtype == np.uint16
    python16, meta_p16, prof_p16 = _scan_png(rgb16_path, monkeypatch)
    _assert_same_scan(native16, python16, meta_n16, meta_p16, prof_n16, prof_p16)

    tail_exif = Image.Exif()
    tail_exif[271] = "OpenFocusTail"
    tail_exif[274] = 8
    pre = tmp_path / "pre.png"
    Image.fromarray(rgb, "RGB").save(pre, format="PNG", exif=tail_exif.tobytes())
    tail_path = tmp_path / "tail.png"
    tail_path.write_bytes(_move_png_exif_to_tail(pre.read_bytes()))
    native_t, meta_n_t, prof_n_t = _scan_png(str(tail_path))
    assert native_t is not None and native_t[0][0].orientation == 8
    python_t, meta_p_t, prof_p_t = _scan_png(str(tail_path), monkeypatch)
    _assert_same_scan(native_t, python_t, meta_n_t, meta_p_t, prof_n_t, prof_p_t)


def test_native_png_unsupported_and_malformed_fail_closed(tmp_path, monkeypatch):
    _native_module()
    rgba = tmp_path / "rgba.png"
    palette = tmp_path / "palette.png"
    rgb = tmp_path / "rgb.png"
    Image.new("RGBA", (10, 8), (10, 20, 30, 128)).save(rgba, format="PNG")
    Image.new("P", (10, 8), 0).save(palette, format="PNG", transparency=0)
    Image.fromarray(np.zeros((10, 12, 3), dtype=np.uint8), "RGB").save(rgb, format="PNG")
    raw = rgb.read_bytes()
    malformed = tmp_path / "malformed.png"
    malformed.write_bytes(b"not a png")
    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(raw[:40])
    bad_ihdr = tmp_path / "bad_ihdr.png"
    patched = bytearray(raw)
    patched[16:20] = struct.pack(">I", 0)
    bad_ihdr.write_bytes(bytes(patched))

    for path in (rgba, palette, malformed, truncated, bad_ihdr):
        assert _scan_png(str(path))[0] is None
        assert _scan_png(str(path), monkeypatch)[0] is None


def test_native_dng_tiff_parity_and_dispatch(tmp_path, monkeypatch):
    _native_module()
    pixels = np.zeros((8, 12), dtype=np.uint16)
    plain = str(tmp_path / "plain.tif")
    dng = str(tmp_path / "dng.tif")
    tifffile.imwrite(plain, pixels, metadata=None)
    tifffile.imwrite(dng, pixels, metadata=None, extratags=[(50706, "B", 4, (1, 4, 0, 0), True)])

    monkeypatch.setattr(fhs, "_fast_is_dng_tiff_python", lambda *a, **kw: pytest.fail("native DNG path not used"))
    assert _scan_dng(plain) is False
    assert _scan_dng(dng) is True
    monkeypatch.undo()
    assert _scan_dng(plain, monkeypatch) is False
    assert _scan_dng(dng, monkeypatch) is True

    big = str(tmp_path / "big.tif")
    tifffile.imwrite(big, pixels, bigtiff=True, metadata=None)
    assert _scan_dng(big) is None and _scan_dng(big, monkeypatch) is None

    short = tmp_path / "short.tif"
    short.write_bytes(b"II*\x00")
    garbage = tmp_path / "garbage.tif"
    garbage.write_bytes(b"not a tiff")
    empty_ifd = tmp_path / "empty_ifd.tif"
    empty_ifd.write_bytes(b"II*\x00\x08\x00\x00\x00\x00\x00")
    for path in (short, garbage):
        assert _scan_dng(str(path)) is False
        assert _scan_dng(str(path), monkeypatch) is False
    assert _scan_dng(str(empty_ifd)) is None
    assert _scan_dng(str(empty_ifd), monkeypatch) is None
    missing = str(tmp_path / "missing.tif")
    assert _scan_dng(missing) is False and _scan_dng(missing, monkeypatch) is False


def test_native_absent_keeps_python_header_scan_working(tmp_path, monkeypatch):
    rgb = np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)
    jpg = str(tmp_path / "fallback.jpg")
    Image.fromarray(rgb).save(jpg, format="JPEG", quality=90)
    tif = str(tmp_path / "fallback.tif")
    tifffile.imwrite(tif, rgb, photometric="rgb", metadata=None)
    png = str(tmp_path / "fallback.png")
    Image.fromarray(rgb, "RGB").save(png, format="PNG")
    monkeypatch.setattr(fhs, "_native_header_module", lambda: None)
    assert fhs.fast_scan_jpeg_header(jpg, 1.0, None, None, None) is not None
    assert fhs.fast_scan_tiff_header(tif, 1.0, None, None, None, None) is not None
    assert fhs.fast_scan_png_header(png, 1.0, None, None, None) is not None
    assert fhs.fast_is_dng_tiff(tif) is False
    assert sf.scan_source(jpg, header_only=True)[0].shape == (16, 24, 3)
    assert sf.scan_source(tif, header_only=True)[0].shape == (16, 24, 3)
    assert sf.scan_source(png, header_only=True)[0].shape == (16, 24, 3)
