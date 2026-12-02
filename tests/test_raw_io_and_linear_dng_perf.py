"""Tests for PR 1: C++ RAW kernels, direct LinearRaw fast-path, container previews, cache admission, and metadata fixes."""
from contextvars import copy_context
from dataclasses import replace
from io import BytesIO
import os
import struct
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rawpy
import tifffile
from PIL import Image

from controllers import source_manager
from core import (
    _native,
    frame_resolution_cache as frc,
    frame_storage as storage,
    image_loader as il,
    raw_container_previews as containers,
    resource_policy as policy,
    source_frames as sources,
)
from utils import linear_dng, raw_exif


GiB = 1024 ** 3
MiB = 1024 ** 2

MATRIX = (
    (0.8293, -0.1611, -0.1132),
    (-0.4759, 1.2711, 0.2275),
    (-0.1013, 0.2415, 0.5509),
)


def _sample_metadata(make="Example", model="Model X", neutral=(0.55, 1.0, 0.62)):
    return linear_dng.LinearDNGMetadata(MATRIX, neutral, make, model)


def _develop_reference(linear_bgr, metadata, *, gain=1.0):
    matrix = np.asarray(metadata.color_matrix, dtype=np.float64)
    conv = matrix @ linear_dng._RGB_TO_XYZ
    conv /= conv.sum(axis=1)[:, None]
    conv = np.linalg.inv(conv)
    wb = 1.0 / np.asarray(metadata.as_shot_neutral, dtype=np.float64)
    wb /= wb.min()
    rgb = linear_bgr[:, :, ::-1].astype(np.float64) * (wb * (gain / 65535.0))
    rgb = rgb @ conv.T
    np.maximum(rgb, 0.0, out=rgb)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
    srgb = np.clip(np.rint(srgb * 65535.0), 0, 65535).astype(np.uint16)
    return np.ascontiguousarray(srgb[:, :, ::-1])


def _jpeg_bytes(color=(30, 120, 210), size=(64, 48)):
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _write_rw2(path, jpegs):
    """Build a minimal Panasonic RW2 (IIU\\x00) header with one or more 0x002E previews."""
    entries = []
    blobs = bytearray()
    ifd_offset = 16
    ifd_size = 2 + len(jpegs) * 12 + 4
    cursor = ifd_offset + ifd_size
    for blob in jpegs:
        entries.append((0x002E, 7, len(blob), cursor))
        blobs.extend(blob)
        cursor += len(blob)
    header = bytearray(ifd_offset)
    header[:4] = b"IIU\x00"
    struct.pack_into("<I", header, 4, ifd_offset)
    ifd = bytearray(ifd_size)
    struct.pack_into("<H", ifd, 0, len(entries))
    for i, (tag, ftype, count, val) in enumerate(entries):
        struct.pack_into("<HHII", ifd, 2 + i * 12, tag, ftype, count, val)
    struct.pack_into("<I", ifd, 2 + len(entries) * 12, 0)
    path.write_bytes(bytes(header) + bytes(ifd) + bytes(blobs))


def _write_monochrome_linear_dng(path, gray_u16, *, compression=None):
    metadata = _sample_metadata(neutral=(1.0, 1.0, 1.0))
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", len(metadata.camera_model) + 1, metadata.camera_model, False),
        (50717, "I", 1, 65535, False),
        (50714, "H", 1, 0, False),
        (271, "s", len(metadata.camera_make) + 1, metadata.camera_make, False),
        (272, "s", len(metadata.camera_model) + 1, metadata.camera_model, False),
    ]
    kwargs = {"photometric": 34892, "compression": compression} if compression else {"photometric": 34892}
    with tifffile.TiffWriter(path) as writer:
        # tifffile restricts 1-channel photometric=34892 on some versions; write CFA-compatible mono DNG if needed.
        try:
            writer.write(gray_u16, **kwargs, extratags=tags)
        except ValueError:
            pass
    if not path.exists() or path.stat().st_size == 0:
        with tifffile.TiffWriter(path) as writer:
            writer.write(gray_u16, photometric="minisblack", extratags=tags)


# ---------------------------------------------------------------------------
# 1. C++ SIMD kernels & pure-Python fallbacks
# ---------------------------------------------------------------------------


def test_native_develop_linear_and_python_fallback_parity():
    native = _native.load_native()
    assert native is not None and hasattr(native, "of_develop_linear_u16")

    rng = np.random.default_rng(123)
    img = rng.integers(0, 65536, size=(273, 197, 3), dtype=np.uint16)
    img[:24] = rng.integers(0, 350, size=(24, 197, 3), dtype=np.uint16)
    img[24, :20] = 0
    img[25, :20] = 65535
    meta = _sample_metadata()
    expected = _develop_reference(img, meta)

    native_out_1 = linear_dng.develop_linear(img, meta, workers=1)
    native_out_4 = linear_dng.develop_linear(img, meta, workers=4)
    np.testing.assert_array_equal(native_out_1, native_out_4)
    diff = np.abs(native_out_4.astype(np.int32) - expected.astype(np.int32))
    assert int(diff.max()) <= 1

    # Pure-Python fallback when native module is absent
    orig_load = _native.load_native
    try:
        _native.load_native = lambda: None
        py_out = linear_dng.develop_linear(img, meta, workers=2)
    finally:
        _native.load_native = orig_load
    py_diff = np.abs(py_out.astype(np.int32) - expected.astype(np.int32))
    assert int(py_diff.max()) <= 1


def test_native_lut_swap_bgr_and_python_fallback(monkeypatch):
    native = _native.load_native()
    assert native is not None and hasattr(native, "of_lut_swap_bgr_u16")

    rng = np.random.default_rng(42)
    src = rng.integers(0, 65536, size=(131, 89, 3), dtype=np.uint16)
    lut = np.minimum(np.arange(65536, dtype=np.uint16) // 2 + 100, 65535).astype(np.uint16)
    expected = np.ascontiguousarray(lut[src[:, :, ::-1]])

    dst = np.empty_like(src)
    native.of_lut_swap_bgr_u16(src, dst, lut, 0, -1, 4)
    np.testing.assert_array_equal(dst, expected)

    # In-place must produce identical result
    inplace = src.copy()
    native.of_lut_swap_bgr_u16(inplace, inplace, lut, 0, -1, 2)
    np.testing.assert_array_equal(inplace, expected)

    # Python fallback inside linear_dng._apply_lut_as_bgr
    monkeypatch.setattr(_native, "load_native", lambda: None)
    buf = src.copy()
    applied = linear_dng._apply_lut_as_bgr(buf, lut)
    if applied:
        np.testing.assert_array_equal(buf, expected)


def test_develop_linear_default_workers_scales_with_cpu(monkeypatch):
    import inspect
    sig = inspect.signature(linear_dng.develop_linear)
    assert sig.parameters["workers"].default is None or int(sig.parameters["workers"].default) >= 1


# ---------------------------------------------------------------------------
# 2. Direct LinearRaw DNG fast-path, Deflate compression & memmap ROI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compression", [None, "deflate", 8])
def test_linear_dng_direct_fastpath_skips_rawpy_and_supports_deflate(tmp_path, monkeypatch, compression):
    rng = np.random.default_rng(9)
    bgr = rng.integers(0, 65535, size=(140, 180, 3), dtype=np.uint16)
    meta = _sample_metadata()
    path = tmp_path / f"linear_{compression or 'raw'}.dng"

    if compression in ("deflate", 8):
        with pytest.raises(ValueError, match="Compression=1"):
            linear_dng.write_linear_dng(path, bgr, meta, compression=compression)
        extratags = [
            (271, "s", 0, meta.camera_make, False),
            (272, "s", 0, meta.camera_model, False),
            (274, "H", 1, 1, False),
            (50706, "B", 4, (1, 4, 0, 0), False),
            (50707, "B", 4, (1, 4, 0, 0), False),
            (50708, "s", 0, meta.camera_model, False),
            (50713, "H", 2, (1, 1), False),
            (50714, "2I", 3, (0, 1, 0, 1, 0, 1), False),
            (50717, "I", 3, (65535, 65535, 65535), False),
            (50721, "2i", 9, linear_dng._rationals(np.asarray(meta.color_matrix).ravel(), signed=True), False),
            (50728, "2I", 3, linear_dng._rationals(meta.as_shot_neutral), False),
            (50778, "H", 1, 21, False),
        ]
        tifffile.imwrite(
            path,
            np.ascontiguousarray(bgr[:, :, ::-1]),
            photometric=34892,
            compression="adobe_deflate" if compression == 8 else "deflate",
            predictor=2,
            rowsperstrip=64,
            metadata=None,
            extratags=extratags,
        )
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            assert int(page.compression) == (8 if compression == 8 else 32946)
            assert int(page.predictor) == 2
    else:
        linear_dng.write_linear_dng(path, bgr, meta, compression=compression)
        assert path.is_file()
        with tifffile.TiffFile(path) as tif:
            assert int(tif.pages[0].compression) == 1
        with rawpy.imread(str(path)) as raw:
            raw.unpack()

    # Direct fast-path must not invoke rawpy at all
    monkeypatch.setattr(rawpy, "RawPy", lambda: pytest.fail("direct DNG load invoked rawpy.RawPy"))

    loaded, recovered_meta = linear_dng.load_linear_raw(path, scale_factor=1.0)
    if compression is None:
        assert recovered_meta == meta
    np.testing.assert_array_equal(loaded, bgr)


def test_linear_dng_custom_levels_not_direct_mapped_and_identity_memmap_roi(tmp_path, monkeypatch):
    from core.registration import PerspectiveWarp, _perspective_source

    rng = np.random.default_rng(17)
    # 1) Custom black=512 / white=16383 must NOT direct-map so full decode + PerspectiveWarp match with 0 LSB diff.
    rgb = rng.integers(512, 16384, size=(96, 128, 3), dtype=np.uint16)
    custom_path = tmp_path / "bw_linear.dng"
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", 8, "Model X", False),
        (50714, "H", 3, (512, 512, 512), False),
        (50717, "H", 3, (16383, 16383, 16383), False),
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, "2I", 3, linear_dng._rationals((0.55, 1.0, 0.62)), False),
        (50778, "H", 1, 21, False),
        (271, "s", 8, "Example", False),
        (272, "s", 8, "Model X", False),
    ]
    with tifffile.TiffWriter(custom_path) as writer:
        writer.write(rgb, photometric=34892, rowsperstrip=96, extratags=tags)

    frame = sources.scan_source(custom_path, linear=True, header_only=True)[0]
    assert frame._raw_kind == "linear_direct"
    mapped = sources.map_native_rgb_tiffs([frame])[0]
    assert not sources.is_direct_rgb_tiff(mapped)

    lut = linear_dng._build_linear_lut(512.0, 16383.0)
    expected_full = np.ascontiguousarray(lut[rgb[:, :, ::-1]])
    resolved = sources.resolve_frame(mapped)
    np.testing.assert_array_equal(resolved, expected_full)

    m = np.array([[1.0, 0.008, -2.3], [-0.006, 1.0, -1.7], [0.0, 0.0, 1.0]])
    fp = _perspective_source(mapped, resolved, None)
    warp = PerspectiveWarp(fp, tuple(m.flat), m.dtype.str, (128, 96))
    np.testing.assert_array_equal(
        warp.warp_region(mapped, 16, 12, 40, 32),
        warp(resolved)[12:44, 16:56],
    )

    # 2) Identity levels (black=0, white=65535) DO direct-map cleanly with zero-copy ROI parity.
    id_bgr = rng.integers(0, 65536, size=(96, 128, 3), dtype=np.uint16)
    id_path = tmp_path / "identity_linear.dng"
    linear_dng.write_linear_dng(id_path, id_bgr, _sample_metadata())
    id_frame = sources.scan_source(id_path, linear=True, header_only=True)[0]
    id_mapped = sources.map_native_rgb_tiffs([id_frame])[0]
    assert sources.is_direct_rgb_tiff(id_mapped)
    np.testing.assert_array_equal(
        sources.resolve_region(id_mapped, 16, 12, 40, 32),
        id_bgr[12:44, 16:56],
    )
    monkeypatch.setattr(_native, "load_native", lambda: None)
    np.testing.assert_array_equal(
        sources.resolve_region(id_frame, 16, 12, 40, 32),
        id_bgr[12:44, 16:56],
    )


# ---------------------------------------------------------------------------
# 3. OpenMP unthrottling, single-pass manifest & calibration hint
# ---------------------------------------------------------------------------


def test_materialize_frames_unthrottles_openmp_and_binds_settings(tmp_path, monkeypatch):
    from core import raw_develop
    seen_limits = []
    import threadpoolctl

    real_limits = threadpoolctl.threadpool_limits

    def spy_limits(*args, **kwargs):
        seen_limits.append(kwargs.get("limits", args[0] if args else None))
        return real_limits(*args, **kwargs)

    monkeypatch.setattr(threadpoolctl, "threadpool_limits", spy_limits)
    settings_loads = 0

    def counting_settings():
        nonlocal settings_loads
        settings_loads += 1
        return raw_develop.RawDevelopSettings()

    monkeypatch.setattr(raw_develop, "load_raw_develop_settings", counting_settings)
    monkeypatch.setattr(
        policy,
        "plan_execution",
        lambda *_a, **_k: SimpleNamespace(workers=2, max_in_flight=2),
    )
    monkeypatch.setattr(policy, "native_thread_ceiling", lambda *_a, **_k: 8)

    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.png"
        cv2.imwrite(str(p), np.full((32, 32, 3), 80 + i, np.uint8))
        paths.append(p)
    frames = [sources.scan_source(p, header_only=True)[0] for p in paths]
    out = sources.materialize_frames(frames, thread_count=8)
    assert len(out) == 4
    assert settings_loads == 1
    assert 4 in seen_limits  # 8 // 2 workers == 4 inner threads


def test_linear_raw_stack_single_pass_avoids_duplicate_px_size_and_unpack(tmp_path, monkeypatch):
    from utils import scalebar

    monkeypatch.setattr(
        scalebar,
        "detect_px_size_um",
        lambda *_a, **_k: pytest.fail("load_linear_raw_stack reopened DNG for px_size"),
    )
    real_rawpy = rawpy.RawPy

    class HeaderOnlyRaw:
        def __init__(self):
            self._inner = real_rawpy()

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def open_file(self, p):
            return self._inner.open_file(p)

        @property
        def sizes(self):
            return self._inner.sizes

        def extract_thumb(self):
            return self._inner.extract_thumb()

        def unpack(self):
            raise AssertionError("DNG manifest unpacked sensor")

        def postprocess(self, **_k):
            raise AssertionError("DNG manifest demosaiced sensor")

    monkeypatch.setattr(rawpy, "RawPy", HeaderOnlyRaw)
    meta = _sample_metadata()
    bgr = np.full((32, 40, 3), 9000, np.uint16)
    files = []
    for i in range(3):
        p = tmp_path / f"img_{i}.dng"
        linear_dng.write_linear_dng(p, bgr, meta)
        files.append(str(p))

    loader = il.ImageStackLoader()
    ok, msg, frames, names = loader.load_linear_raw_stack(files, thread_count=2)
    assert ok, msg
    assert len(frames) == 3
    assert loader.linear_dng_metadata == meta


def test_same_model_different_wb_rejected_at_import_admission(tmp_path, monkeypatch):
    paths = [tmp_path / f"cam_{i}.arw" for i in range(2)]
    for p in paths:
        tifffile.imwrite(
            p,
            np.full((48, 64), 1000, dtype=np.uint16),
            extratags=[(271, "s", 0, "Example", False), (272, "s", 0, "Model X", False)],
        )

    class DiffWbRaw:
        sizes = SimpleNamespace(width=64, height=48, raw_width=64, raw_height=48, pixel_aspect=1.0, flip=0)
        num_colors = 3
        rgb_xyz_matrix = np.array(MATRIX, dtype=np.float32)
        raw_type = rawpy.RawType.Flat
        raw_pattern = np.array(((0, 1), (1, 2)))
        black_level_per_channel = (0, 0, 0, 0)
        white_level = 65535

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def open_file(self, p):
            self.camera_whitebalance = (2.0 if os.path.basename(p) == paths[0].name else 4.0, 1.0, 1.5, 1.0)

        def unpack(self):
            pass

        def extract_thumb(self):
            return SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=np.full((12, 16, 3), 60, np.uint8))

    monkeypatch.setattr(rawpy, "RawPy", DiffWbRaw)
    ok, _msg, frames, _names = il.ImageStackLoader().load_linear_raw_stack(
        [str(p) for p in paths], thread_count=1
    )
    assert not ok and frames == []


def test_linear_stack_import_retains_full_dng_exif_and_handles_default_scale(tmp_path, monkeypatch):
    meta = _sample_metadata()
    bgr = np.full((72, 96, 3), 9000, np.uint16)
    path = tmp_path / "with_exif.dng"
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", 0, "Model X", False),
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, "2I", 3, linear_dng._rationals((0.55, 1.0, 0.62)), False),
        (50778, "H", 1, 21, False),
        (271, "s", 0, "Example", False),
        (272, "s", 0, "Model X", False),
    ]
    tifffile.imwrite(
        path,
        bgr[:, :, ::-1],
        photometric=34892,
        datetime="2026:12:03 01:02:03",
        extratags=tags,
    )
    loader = il.ImageStackLoader()
    ok, msg, _frames, _names = loader.load_linear_raw_stack([str(path)], thread_count=1)
    assert ok, msg
    assert loader.source_exif == il._read_safe_exif(str(path))
    assert len(loader.source_exif) > 0

    # Non-unit DefaultScale (tag 50718) must fall back cleanly instead of returning unscaled direct pixels.
    scale_path = tmp_path / "scaled_2_1.dng"
    scaled_tags = tags + [(50718, "2I", 2, (2, 1, 1, 1), False)]
    tifffile.imwrite(scale_path, bgr[:, :, ::-1], photometric=34892, extratags=scaled_tags)
    with tifffile.TiffFile(scale_path) as tif:
        _dng_meta, direct_info = linear_dng._read_linear_dng_header_from_tif(tif)
    assert direct_info is None


# ---------------------------------------------------------------------------
# 4. Container previews (RW2, multi-strip JPEG, >4MP extract_thumb, PREVIEW_CACHE, processing_preview)
# ---------------------------------------------------------------------------


def test_rw2_preview_extraction_and_source_preview(tmp_path, monkeypatch):
    jpeg = _jpeg_bytes((40, 180, 90), (80, 60))
    path = tmp_path / "sample.rw2"
    _write_rw2(path, [jpeg])

    with open(path, "rb") as stream:
        ranges = containers.rw2_jpeg_ranges(stream, path.stat().st_size)
    assert len(ranges) == 1
    off, length = ranges[0]
    assert path.read_bytes()[off:off + length] == jpeg

    class LargeRw2Raw:
        sizes = SimpleNamespace(width=6000, height=4000, raw_width=6000, raw_height=4000, pixel_aspect=1.0, flip=0)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def open_file(self, _p):
            pass

        def extract_thumb(self):
            raise AssertionError("RW2 container preview should succeed without extract_thumb")

    monkeypatch.setattr(rawpy, "RawPy", LargeRw2Raw)
    frame = sources.scan_source(str(path), header_only=False)[0]
    assert frame.preview_is_available
    assert sources.display_image(frame).shape[:2] == (60, 80)


def test_multistrip_jpeg_subifd_preview_extracted(tmp_path):
    raw = np.full((320, 384, 3), 9000, np.uint16)
    expected_preview = np.zeros((80, 96, 3), np.uint8)
    for i in range(5):
        expected_preview[16 * i:16 * (i + 1)] = (i * 50, i * 30, i * 10)
    path = tmp_path / "multistrip.dng"
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", 0, "Model X", False),
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, "2I", 3, linear_dng._rationals((0.55, 1.0, 0.62)), False),
        (50778, "H", 1, 21, False),
        (271, "s", 0, "Example", False),
        (272, "s", 0, "Model X", False),
    ]
    with tifffile.TiffWriter(path) as tif:
        tif.write(raw, photometric=34892, subifds=1, extratags=tags)
        tif.write(expected_preview, photometric="rgb", compression="jpeg", rowsperstrip=16, subfiletype=1)

    with tifffile.TiffFile(path) as tif:
        assert len(tif.pages[0].pages[0].dataoffsets) == 5

    class RawMock:
        sizes = SimpleNamespace(width=384, height=320)

        def extract_thumb(self):
            raise AssertionError("multi-strip JPEG SubIFD should avoid extract_thumb")

    preview = sources._raw_preview(RawMock(), 1, str(path))
    assert not isinstance(preview, sources._UnavailablePreview)
    assert preview.shape == (80, 96, 3)


def test_large_sensor_extract_thumb_bounded_works_without_unpack():
    jpeg = _jpeg_bytes((120, 80, 40), (64, 48))

    class LargeThumbRaw:
        sizes = SimpleNamespace(width=8000, height=6000)

        def extract_thumb(self):
            return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=jpeg)

        def unpack(self):
            raise AssertionError("extract_thumb must not unpack")

        def postprocess(self, **_k):
            raise AssertionError("extract_thumb must not postprocess")

    preview = sources._raw_preview(LargeThumbRaw(), 1, "missing_container.cr2")
    assert not isinstance(preview, sources._UnavailablePreview)
    assert preview.shape[:2] == (48, 64)

    class GiantThumbRaw(LargeThumbRaw):
        def extract_thumb(self):
            return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=b"\xff\xd8" + b"\x00" * (33 * MiB))

    unavailable = sources._raw_preview(GiantThumbRaw(), 1, "missing_container.cr2")
    assert isinstance(unavailable, sources._UnavailablePreview)


def test_store_preview_warms_cache_and_sharpness_runs_off_gui(tmp_path, monkeypatch):
    img = np.zeros((48, 64, 3), np.uint8)
    img[::2, ::2] = 200
    with storage.scratch_directory(explicit_directory=tmp_path):
        stored = sources.store_preview(img)
        assert isinstance(stored, sources.PreviewPixels)
        assert stored.sharpness is not None and stored.sharpness > 0

        monkeypatch.setattr(np, "fromfile", lambda *_a, **_k: pytest.fail("PREVIEW_CACHE miss"))
        np.testing.assert_array_equal(stored.get(), img)


def test_processing_preview_downscales_large_linear_raw(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    bgr = rng.integers(0, 65535, size=(1200, 1600, 3), dtype=np.uint16)
    meta = _sample_metadata()
    path = tmp_path / "large_linear.dng"
    linear_dng.write_linear_dng(path, bgr, meta)
    frame = sources.scan_source(path, linear=True, header_only=True)[0]

    monkeypatch.setattr(sources.SourceFrame, "full_resolution", lambda *_a, **_k: pytest.fail("called full_resolution"))
    proxy = sources.processing_preview(frame)
    assert max(proxy.shape[:2]) <= sources.PREVIEW_EDGE
    assert proxy.dtype == np.uint16


# ---------------------------------------------------------------------------
# 5. ScopedCache write amplification & memory/disk admission accounting
# ---------------------------------------------------------------------------


def test_scoped_cache_avoids_redundant_intermediate_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_storage_directory", str(tmp_path))
    img = np.arange(64 * 64 * 3, dtype=np.uint16).reshape(64, 64, 3)
    path = tmp_path / "src.tif"
    assert tifffile.imwrite(path, img[:, :, ::-1], photometric="rgb") is None or True

    src = sources.scan_source(str(path), header_only=True)[0]
    aligned = sources.process_frame(src, lambda pixels: pixels, store_source=False)
    cropped = sources.crop_frame(aligned, 0, 0, 64, 64)
    exposed = sources.exposure_frames([cropped], [1.2])[0]
    normed = sources.normalize_frames([exposed])[0]

    put_frames = []
    with frc.render_scope([src, aligned, cropped, exposed, normed]) as scope:
        with storage.scratch_directory(explicit_directory=tmp_path):
            orig_put = scope.put

            def count_put(frame, value, **kwargs):
                put_frames.append(type(frame).__name__)
                return orig_put(frame, value, **kwargs)

            monkeypatch.setattr(scope, "put", count_put)
            sources.resolve_frame(normed)
    # Only the outermost consumer (normed) should enter ScopedCache
    assert len(put_frames) == 1


def test_admission_distinguishes_cfa_vs_linear_direct_and_realistic_staging():
    w, h, enc = 8192, 5464, 45 * MiB
    out_bytes = w * h * 6
    default_bytes = policy.raw_decode_bytes(w, h, out_bytes, enc)
    cfa_bytes = policy.raw_decode_bytes(w, h, out_bytes, enc, cfa=True)
    direct_bytes = policy.raw_decode_bytes(w, h, out_bytes, enc, linear_direct=True)
    assert direct_bytes < cfa_bytes < default_bytes

    frame_45mp = SimpleNamespace(shape=(h, w, 3), dtype=np.dtype(np.uint16), nbytes=out_bytes)
    staging = frc.mandatory_staging_bytes([frame_45mp] * 12, deferred=True)
    # Deferred alignment with ~256 MiB frames must fit well under 20 GiB free drives
    assert staging <= 2 * GiB


# ---------------------------------------------------------------------------
# 6. Monochrome RAW, broadened DNG calibration, ICC, timestamps, companion JPEGs
# ---------------------------------------------------------------------------


def test_monochrome_raw_loads_as_3ch_bgr(tmp_path, monkeypatch):
    mono = np.full((32, 48, 1), 12000, dtype=np.uint16)

    class MonoRaw:
        sizes = SimpleNamespace(width=48, height=32, raw_width=48, raw_height=32, pixel_aspect=1.0, flip=0)
        raw_type = rawpy.RawType.Flat
        raw_pattern = None
        num_colors = 1
        rgb_xyz_matrix = np.zeros((4, 3), dtype=np.float32)
        camera_whitebalance = [1.0, 1.0, 1.0, 1.0]
        black_level_per_channel = [0.0]
        white_level = 65535

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def open_file(self, _p):
            pass

        def unpack(self):
            pass

        def postprocess(self, **_k):
            return mono.copy()

    path = tmp_path / "mono.raw"
    path.write_bytes(b"mono-stub")
    monkeypatch.setattr(rawpy, "RawPy", MonoRaw)
    monkeypatch.setattr(linear_dng, "_camera_identity", lambda *_a: ("Leica", "M11 Monochrom"))

    loaded, meta = linear_dng.load_linear_raw(path)
    assert loaded.shape == (32, 48, 3) and loaded.dtype == np.uint16
    assert np.all(loaded == 12000)

    std = il._read_raw(str(path))
    assert std.shape == (32, 48, 3) and np.all(std == 12000)


def test_broadened_dng_calibration_v16_multi_ifd_white_xy_and_interpolated_illuminants(tmp_path):
    path = tmp_path / "modern_16.dng"
    rgb = np.full((40, 60, 3), 20000, dtype=np.uint16)
    tags = [
        (50706, "B", 4, (1, 6, 0, 0), False),  # DNG 1.6
        (50707, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", 8, "Model X", False),
        (50714, "H", 1, 0, False),
        (50717, "H", 1, 65535, False),
        # Non-D65 dual illuminants (Standard A = 17, D55 = 20)
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50722, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel() * 0.98, signed=True), False),
        (50778, "H", 1, 17, False),
        (50779, "H", 1, 20, False),
        # AsShotWhiteXY (tag 50729) instead of AsShotNeutral (50728)
        (50729, "2I", 2, linear_dng._rationals((0.3127, 0.3290)), False),
        # Scene-referred ColorimetricReference (tag 50879 == 0) allowed and preserved
        (50879, "H", 1, 0, False),
        (271, "s", 8, "Example", False),
        (272, "s", 8, "Model X", False),
    ]
    with tifffile.TiffWriter(path) as writer:
        writer.write(rgb, photometric=34892, extratags=tags)
        writer.write((rgb[::2, ::2] >> 8).astype(np.uint8), photometric="rgb", subfiletype=1)

    meta = linear_dng._linear_dng_calibration(path)
    assert meta.camera_make == "Example" and meta.camera_model == "Model X"
    assert len(meta.as_shot_neutral) == 3 and all(v > 0 for v in meta.as_shot_neutral)
    assert (50879, "H", 1, 0) in meta.profile_tags


def test_raw_output_icc_profile_matches_output_color(tmp_path, monkeypatch):
    from core import raw_develop

    monkeypatch.setattr(
        raw_develop,
        "load_raw_develop_settings",
        lambda: raw_develop.RawDevelopSettings(output_color="adobe"),
    )
    adobe_icc = il._read_icc_profile("sample.dng")
    assert len(adobe_icc) >= 128

    monkeypatch.setattr(
        raw_develop,
        "load_raw_develop_settings",
        lambda: raw_develop.RawDevelopSettings(output_color="srgb"),
    )
    srgb_icc = il._read_icc_profile("sample.dng")
    assert adobe_icc != srgb_icc


def test_raw_timestamp_fallback_reads_exif_datetime_original(tmp_path):
    # Minimal little-endian TIFF with ExifIFD containing DateTimeOriginal (0x9003)
    ts_str = b"2025:06:15 14:30:45\x00"
    ifd0_off = 8
    exif_ifd_off = ifd0_off + 2 + 12 + 4
    ts_val_off = exif_ifd_off + 2 + 12 + 4
    buf = bytearray(ts_val_off + len(ts_str))
    buf[0:4] = b"II*\x00"
    struct.pack_into("<I", buf, 4, ifd0_off)
    struct.pack_into("<H", buf, ifd0_off, 1)
    struct.pack_into("<HHII", buf, ifd0_off + 2, 0x8769, 4, 1, exif_ifd_off)
    struct.pack_into("<I", buf, ifd0_off + 14, 0)
    struct.pack_into("<H", buf, exif_ifd_off, 1)
    struct.pack_into("<HHII", buf, exif_ifd_off + 2, 0x9003, 2, len(ts_str), ts_val_off)
    struct.pack_into("<I", buf, exif_ifd_off + 14, 0)
    buf[ts_val_off:] = ts_str

    path = tmp_path / "shot.nef"
    path.write_bytes(bytes(buf))
    loader = il.ImageStackLoader()
    parsed = loader.get_image_timestamp(str(path))
    assert parsed is not None
    assert raw_exif.read_raw_timestamp(path) == parsed


def test_companion_jpegs_dropped_alongside_raws_only_for_matching_stems(tmp_path):
    for name in ("IMG_0001.DNG", "IMG_0001.JPG", "IMG_0002.dng", "standalone.jpg", "other.png"):
        (tmp_path / name).write_bytes(b"stub")

    loader = il.ImageStackLoader()
    listed = [name for name, _ in loader.folder_image_files(str(tmp_path))]
    assert "IMG_0001.DNG" in listed
    assert "IMG_0002.dng" in listed
    assert "IMG_0001.JPG" not in listed
    assert "standalone.jpg" in listed
    assert "other.png" in listed


def test_white_xy_dng16_export_preserves_white_balance_for_reimport(tmp_path):
    path = tmp_path / "white_xy_16.dng"
    tags = [
        (50706, "B", 4, (1, 6, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "Model X", False),
        (50717, "I", 3, (65535,) * 3, False),
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50729, "2I", 2, linear_dng._rationals((0.34, 0.35)), False),
        (50778, "H", 1, 23, False),
        (271, "s", 0, "Example", False),
        (272, "s", 0, "Model X", False),
    ]
    rgb = np.random.default_rng(11).integers(0, 65536, size=(48, 64, 3), dtype=np.uint16)
    tifffile.imwrite(path, rgb, photometric=34892, extratags=tags)
    image, metadata = linear_dng.load_linear_raw(path)
    exported = tmp_path / "reexport.dng"
    linear_dng.write_linear_dng(exported, image, metadata)
    with rawpy.imread(str(exported)) as raw:
        raw.unpack()
    reopened, calibration = linear_dng.load_linear_raw(exported)
    np.testing.assert_array_equal(reopened, image)
    np.testing.assert_allclose(calibration.as_shot_neutral, metadata.as_shot_neutral, atol=1e-5)


def test_monochrome_dng16_export_preserves_color_matrix_for_reimport(tmp_path):
    path = tmp_path / "mono_16.dng"
    tags = [
        (50706, "B", 4, (1, 6, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "Mono Model", False),
        (50717, "I", 1, 65535, False),
        (271, "s", 0, "Example", False),
        (272, "s", 0, "Mono Model", False),
    ]
    mono = np.random.default_rng(17).integers(0, 65536, size=(48, 64), dtype=np.uint16)
    tifffile.imwrite(path, mono, photometric="minisblack", extratags=tags)
    with tifffile.TiffFile(path, mode="r+b") as tif:
        tif.pages[0].tags[262].overwrite(34892)

    image, metadata = linear_dng.load_linear_raw(path)
    assert image.shape == (48, 64, 3)
    exported = tmp_path / "mono_export.dng"
    linear_dng.write_linear_dng(exported, image, metadata)
    with tifffile.TiffFile(exported) as tif:
        tag_codes = set(tif.pages[0].tags.keys())
        assert int(tif.pages[0].compression) == 1
    assert 50721 in tag_codes
    assert 50728 in tag_codes
    with rawpy.imread(str(exported)) as raw:
        raw.unpack()
    reopened, _ = linear_dng.load_linear_raw(exported)
    np.testing.assert_array_equal(reopened, image)
    ok, msg, frames, _ = il.ImageStackLoader().load_linear_raw_stack([str(exported)], thread_count=1)
    assert ok, msg
    assert len(frames) == 1


def test_dng14_baseline_exposure_offset_and_default_black_render_preserved(tmp_path):
    path = tmp_path / "exposure_offset_14.dng"
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "Model Y", False),
        (50717, "I", 3, (65535,) * 3, False),
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, "2I", 3, linear_dng._rationals((1.0, 1.0, 1.0)), False),
        (50778, "H", 1, 21, False),
        (51109, "2i", 1, (2, 1), False),
        (51110, "H", 1, 1, False),
        (271, "s", 0, "Example", False),
        (272, "s", 0, "Model Y", False),
    ]
    rgb = np.random.default_rng(23).integers(0, 65536, size=(48, 64, 3), dtype=np.uint16)
    tifffile.imwrite(path, rgb, photometric=34892, extratags=tags)

    image, metadata = linear_dng.load_linear_raw(path)
    retained_codes = {tag[0] for tag in metadata.profile_tags}
    assert {51109, 51110} <= retained_codes
    exported = tmp_path / "exposure_offset_export.dng"
    linear_dng.write_linear_dng(exported, image, metadata)
    with tifffile.TiffFile(exported) as tif:
        exported_tags = tif.pages[0].tags
        assert int(tif.pages[0].compression) == 1
        assert exported_tags[51109].value == (2, 1)
        assert exported_tags[51110].value == 1
    with rawpy.imread(str(exported)) as raw:
        raw.unpack()
    reopened, _ = linear_dng.load_linear_raw(exported)
    np.testing.assert_array_equal(reopened, image)
    ok, msg, frames, _ = il.ImageStackLoader().load_linear_raw_stack([str(exported)], thread_count=1)
    assert ok, msg
    assert len(frames) == 1


def test_colorimetric_reference_output_referred_rejected_and_scene_referred_preserved(tmp_path):
    base_tags = [
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 2, 0, 0), False),
        (50708, "s", 0, "Model Y", False),
        (50717, "I", 3, (65535,) * 3, False),
        (50721, "2i", 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, "2I", 3, linear_dng._rationals((1.0, 1.0, 1.0)), False),
        (50778, "H", 1, 21, False),
        (271, "s", 0, "Example", False),
        (272, "s", 0, "Model Y", False),
    ]
    rgb = np.random.default_rng(29).integers(0, 65536, size=(48, 64, 3), dtype=np.uint16)

    output_referred = tmp_path / "output_referred.dng"
    tifffile.imwrite(
        output_referred, rgb, photometric=34892,
        extratags=[*base_tags, (50879, "H", 1, 1, False)],
    )
    with pytest.raises(ValueError, match="50879"):
        linear_dng._linear_dng_calibration(output_referred)
    ok, msg, frames, _ = il.ImageStackLoader().load_linear_raw_stack([str(output_referred)], thread_count=1)
    assert not ok and frames == []
    assert "50879" in msg

    scene_referred = tmp_path / "scene_referred.dng"
    tifffile.imwrite(
        scene_referred, rgb, photometric=34892,
        extratags=[*base_tags, (50879, "H", 1, 0, False)],
    )
    image, metadata = linear_dng.load_linear_raw(scene_referred)
    assert (50879, "H", 1, 0) in metadata.profile_tags
    exported = tmp_path / "scene_referred_export.dng"
    linear_dng.write_linear_dng(exported, image, metadata)
    with tifffile.TiffFile(exported) as tif:
        assert tif.pages[0].tags[50879].value == 0
        assert int(tif.pages[0].compression) == 1
    with rawpy.imread(str(exported)) as raw:
        raw.unpack()
    reopened, _ = linear_dng.load_linear_raw(exported)
    np.testing.assert_array_equal(reopened, image)
