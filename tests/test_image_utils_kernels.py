"""Bit-exact parity, cancellation, parallel TIFF export, and metadata limit tests for utils/image_utils.py."""
from __future__ import annotations

import sys
import threading
from threading import Event
from types import ModuleType

import cv2
import numpy as np
from PIL import Image
import pytest
import tifffile

from core import _native, resource_policy
from core.frame_storage import configure_storage_directory, is_mapped_frame
from core.registration import RegistrationCancelled
from fusion_methods._openfocus_execution import serial_execution_scope
from utils import image_utils, platform_utils


def _fallback_exposure_mean(monkeypatch, frame, *, normalize_uint16=False):
    monkeypatch.setattr(_native, "load_native", lambda: None)
    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: None)
    return image_utils._exposure_mean(frame, normalize_uint16=normalize_uint16)


def _make_layout(seed, h, w, dtype, layout, *, float_range=(-10.0, 270.0)):
    rng = np.random.default_rng(seed)
    c = 4 if layout == "bgra" else (None if layout == "gray" else 3)
    base_h, base_w = (h * 2, w * 2) if layout == "strided" else (h, w)
    shape = (base_h, base_w) if c is None else (base_h, base_w, c)
    if dtype == np.float32:
        arr = rng.uniform(float_range[0], float_range[1], size=shape).astype(np.float32)
    else:
        arr = rng.integers(0, 256 if dtype == np.uint8 else 65536, size=shape, dtype=dtype)
    if layout == "bgr_rev":
        frame = arr[..., ::-1]
    elif layout == "bgra":
        arr[..., 3] = 0
        frame = arr
    elif layout == "strided":
        frame = arr[::2, ::2]
    else:
        frame = arr
    frame.flags.writeable = False
    return frame


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgr_rev", "bgra", "strided"])
@pytest.mark.parametrize("normalize_uint16", [False, True])
def test_exposure_mean_matches_fallback_across_layouts(monkeypatch, dtype, layout, normalize_uint16):
    frame = _make_layout(101, 140, 250, dtype, layout)
    actual = image_utils._exposure_mean(frame, normalize_uint16=normalize_uint16)
    expected = _fallback_exposure_mean(monkeypatch, frame, normalize_uint16=normalize_uint16)
    tol = 1e-12 if dtype == np.float32 else 1e-13
    assert actual == pytest.approx(expected, rel=tol, abs=tol)


def test_exposure_mean_wide_rows_and_parallel_path_and_edge_cases(monkeypatch):
    assert np.isnan(image_utils._exposure_mean(np.empty((0, 10, 3), np.uint16)))

    f32 = np.ones((16, 16, 3), np.float32)
    f32[3, 4, 1] = np.nan
    assert np.isnan(image_utils._exposure_mean(f32))

    wide = np.full((4, 80000), 65535, dtype=np.uint16)
    assert image_utils._exposure_mean(wide) == pytest.approx(65535.0, rel=0, abs=1e-12)

    large_u16 = np.random.default_rng(707).integers(0, 65536, size=(512, 768, 3), dtype=np.uint16)[..., ::-1]
    actual_u16 = image_utils._exposure_mean(large_u16, normalize_uint16=True)
    expected_u16 = _fallback_exposure_mean(monkeypatch, large_u16, normalize_uint16=True)
    assert actual_u16 == pytest.approx(expected_u16, rel=1e-12, abs=1e-12)


def test_float_exposure_keeps_opencv_channel_sum_order():
    frame = np.array([[[1e30, 1.0, 0.0, 255.0]], [[-1e30, 0.0, 0.0, 255.0]]], np.float32)
    assert image_utils._exposure_mean(frame) == 1.0 / 6.0


def test_already_cancelled_exposure_does_not_load_kernels(monkeypatch):
    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: pytest.fail("native startup ran after cancellation"))
    with pytest.raises(RegistrationCancelled):
        image_utils._exposure_mean(np.ones((16, 16), np.uint16), should_cancel=lambda: True)


def test_parallel_exposure_polls_cancellation_on_caller(monkeypatch):
    from utils import _image_kernels

    monkeypatch.setattr(_native, "load_native", lambda: None)
    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: _image_kernels)
    monkeypatch.setattr(_image_kernels, "worker_count", lambda *args, **kwargs: 2)
    caller = threading.get_ident()

    def should_cancel():
        assert threading.get_ident() == caller
        return False

    frame = np.full((384, 160, 3), 65535, np.uint16)
    assert image_utils._exposure_mean(frame, should_cancel, normalize_uint16=True) == 255.0


@pytest.mark.parametrize("shape,normalize", [((300, 300, 3), False), ((700, 700, 3), True)])
def test_exposure_mean_cancellation(shape, normalize):
    arr = np.zeros(shape, dtype=np.uint16)
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(RegistrationCancelled):
        image_utils._exposure_mean(arr, should_cancel=cancel, normalize_uint16=normalize)


def test_exposure_gains_matches_fallback(monkeypatch):
    rng = np.random.default_rng(33)
    frames = [
        rng.integers(0, 65536, size=(128, 200, 3), dtype=np.uint16)[..., ::-1],
        rng.integers(0, 65536, size=(128, 200, 3), dtype=np.uint16),
        rng.integers(0, 65536, size=(128, 200, 3), dtype=np.uint16),
    ]
    actual = image_utils.exposure_gains(frames)
    monkeypatch.setattr(_native, "load_native", lambda: None)
    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: None)
    np.testing.assert_allclose(actual, image_utils.exposure_gains(frames), rtol=1e-13, atol=1e-13)
    assert image_utils.exposure_gains([]) == []
    assert image_utils.exposure_gains([np.zeros((8, 8, 3), np.uint8)] * 2) == [1.0, 1.0]


def test_rgb_mode_keeps_scalar_gains_for_grayscale():
    frames = [np.full((8, 8), level, np.uint8) for level in (30, 60, 120)]
    assert image_utils.exposure_gains(frames, reference_index=1, match_rgb=True) == [2.0, 1.0, 0.5]


def test_image_kernel_memory_refusal_does_not_disable_future_admission(monkeypatch):
    from utils import _image_kernels

    def refuse(required_bytes):
        raise resource_policy.ResourceLimitError("test memory refusal")

    monkeypatch.setattr(image_utils, "_IMAGE_KERNELS", None)
    monkeypatch.setattr(resource_policy, "require_memory", refuse)
    assert image_utils._load_image_kernels() is None

    monkeypatch.setattr(resource_policy, "require_memory", lambda required_bytes: required_bytes)
    monkeypatch.setattr(_image_kernels, "_JIT_ENABLED", True)
    assert image_utils._load_image_kernels() is _image_kernels


def test_disabled_numba_leaves_quantization_on_numpy(monkeypatch):
    from utils import _image_kernels

    monkeypatch.setattr(image_utils, "_IMAGE_KERNELS", None)
    monkeypatch.setattr(_image_kernels, "_JIT_ENABLED", False)
    monkeypatch.setattr(resource_policy, "require_memory", lambda required_bytes, *_: required_bytes)
    result = image_utils.quantize_fuse_output(np.full((256, 256), 1.5, np.float32), False)
    np.testing.assert_array_equal(result, 2)


@pytest.mark.parametrize("workers", [1, 2])
def test_quantize_overwrites_partial_native_output_after_compile_error(monkeypatch, workers):
    from numba.core.errors import TypingError
    from utils import _image_kernels

    def fails_after_writing(src, dst, start, stop):
        dst[start:stop] = 0
        if start:
            raise TypingError("test unsupported specialization")

    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: _image_kernels)
    monkeypatch.setattr(_image_kernels, "worker_count", lambda *args: workers)
    monkeypatch.setattr(_image_kernels, "quantize_f32_to_u8_2d", fails_after_writing)
    result = image_utils.quantize_fuse_output(np.full((256, 256), 1.5, np.float32), False)
    np.testing.assert_array_equal(result, 2)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgr_rev", "bgra", "strided"])
@pytest.mark.parametrize("gain", [1.0, 0.0, 0.5, 1.07321, 3.5])
def test_apply_exposure_gain_bit_exact(monkeypatch, dtype, layout, gain):
    frame = _make_layout(404, 300, 650, dtype, layout, float_range=(-5.0, 260.0))
    actual = image_utils.apply_exposure_gain(frame, gain)
    if gain == 1.0:
        assert actual is frame
        return
    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: None)
    expected = image_utils.apply_exposure_gain(frame, gain)
    np.testing.assert_array_equal(actual, expected)
    if layout == "bgra":
        np.testing.assert_array_equal(actual[..., 3], frame[..., 3])


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_rgb_exposure_gain_matches_numpy_and_preserves_alpha(dtype, channels):
    limit = 65535 if dtype == np.uint16 else 255
    frame = np.random.default_rng(403).uniform(0, limit, size=(137, 131, channels)).astype(dtype)
    gain = (0.793017293, 1.0732197321, 2.9593061)
    expected = frame.astype(np.float32)
    expected[..., :3] = np.clip(expected[..., :3] * np.float32(gain), 0, limit)
    expected = expected.astype(dtype)

    np.testing.assert_array_equal(image_utils.apply_exposure_gain(frame, gain), expected)
    if dtype == np.float32:
        image_utils.apply_exposure_gain(frame, gain, copy=False)
        np.testing.assert_array_equal(frame, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("is_16bit", [True, False])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgr_rev", "strided"])
def test_quantize_fuse_output_bit_exact_and_edge_values(monkeypatch, dtype, is_16bit, layout):
    shape = (300, 320) if layout == "gray" else ((600, 640, 3) if layout == "strided" else (300, 320, 3))
    arr = np.random.default_rng(505).uniform(-10.0, 270.0, size=shape).astype(dtype)
    edge_vals = np.array([
        -np.inf, -10.0, -0.0, 0.0, 0.5 / 257.0, 1.5 / 257.0,
        0.5, 1.5, 2.5, 127.5, 254.999, 255.0, 256.0, np.inf, np.nan,
    ], dtype=dtype)
    src = arr[..., ::-1] if layout == "bgr_rev" else (arr[::2, ::2] if layout == "strided" else arr)
    src.flat[: len(edge_vals)] = edge_vals
    src.flags.writeable = False

    actual = image_utils.quantize_fuse_output(src, is_16bit)
    monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: None)
    with np.errstate(invalid="ignore"):
        expected = image_utils.quantize_fuse_output(src, is_16bit)
    np.testing.assert_array_equal(actual, expected)


def test_quantize_fuse_output_disk_backed_memmap(tmp_path, monkeypatch):
    configure_storage_directory(str(tmp_path))
    try:
        monkeypatch.setattr(resource_policy, "frame_ram_budget", lambda snapshot: 0)
        src = np.random.default_rng(606).uniform(0.0, 255.0, size=(320, 320, 3)).astype(np.float32)
        actual = image_utils.quantize_fuse_output(src, True)
        assert is_mapped_frame(actual)
        monkeypatch.setattr(image_utils, "_load_image_kernels", lambda: None)
        np.testing.assert_array_equal(actual, image_utils.quantize_fuse_output(src, True))
        del actual
    finally:
        configure_storage_directory(None)


def test_to_display_uint8_exhaustive_u16_and_layouts():
    all_codes = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    big = np.tile(all_codes, (4, 1))
    big.flags.writeable = False
    np.testing.assert_array_equal(
        image_utils.to_display_uint8(big)[:256, :],
        cv2.convertScaleAbs(all_codes, alpha=1.0 / 257.0).reshape(all_codes.shape),
    )

    rgb = np.random.default_rng(707).integers(0, 65536, size=(600, 640, 3), dtype=np.uint16)
    for arr in (rgb, rgb[..., ::-1], rgb[::2, ::2]):
        np.testing.assert_array_equal(
            image_utils.to_display_uint8(arr),
            cv2.convertScaleAbs(arr, alpha=1.0 / 257.0).reshape(arr.shape),
        )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble, ">f4"])
def test_to_display_uint8_float_quantization_matches_original(dtype):
    image = np.random.default_rng(444).uniform(-0.1, 1.1, (257, 263, 3)).astype(dtype)
    ties = ((np.arange(255) + 0.5) / 255).astype(dtype)
    image[0, :255, 0] = ties
    image[0, :255, 1] = np.nextafter(ties, np.zeros_like(ties))
    image[0, :255, 2] = np.nextafter(ties, np.ones_like(ties))
    image[1, 0] = [np.nan, -np.inf, np.inf]
    image.flags.writeable = False

    layouts = (image, image[::-2, 1::2, ::-1], image[..., 1], np.asfortranarray(image), image[:0], np.array(ties[0], dtype=dtype))
    with np.errstate(invalid="ignore"):
        for pixels in layouts:
            expected = (np.clip(pixels, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            np.testing.assert_array_equal(image_utils.to_display_uint8(pixels), expected)


def test_serial_execution_scope_and_parallel_workers(monkeypatch):
    from utils import _image_kernels

    monkeypatch.setattr(platform_utils, "cpu_limits", lambda: (4, 8, 0, True))
    assert _image_kernels.worker_count(2_000_000, 1024, 128, 4) > 1
    with serial_execution_scope(None):
        assert _image_kernels.worker_count(2_000_000, 1024, 128, 4) == 1


@pytest.fixture
def parallel_tiff_resources(monkeypatch):
    monkeypatch.setattr(platform_utils, "cpu_limits", lambda: (4, 8, 0, True))
    monkeypatch.setattr(resource_policy, "ram_budget", lambda snapshot: 64 * 1024 ** 2)
    monkeypatch.setattr(image_utils, "_TIFF_STRIP_TARGET_BYTES", 512 * 1024)


@pytest.mark.parametrize("compression", [1, 5, 8, 32946, 32773])
def test_parallel_compressed_tiff_and_uncomp_bgr_rev_roundtrip(tmp_path, monkeypatch, parallel_tiff_resources, compression):
    rgb = np.random.default_rng(808).integers(0, 65536, size=(900, 1024, 3), dtype=np.uint16)
    thread_ids = set()
    lock = threading.Lock()
    original_strip = image_utils._compressed_tiff_strip

    def tracked_strip(strip, params):
        with lock:
            thread_ids.add(threading.get_ident())
        return original_strip(strip, params)

    monkeypatch.setattr(image_utils, "_compressed_tiff_strip", tracked_strip)
    for idx, img in enumerate((rgb, rgb[..., ::-1])):
        path = tmp_path / f"out_{compression}_{idx}.tif"
        assert image_utils.imwrite_auto(path, img, [cv2.IMWRITE_TIFF_COMPRESSION, compression], exif=b"", stream_tiff=True)
        np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), img)
        with tifffile.TiffFile(path) as saved:
            assert int(saved.pages[0].compression) == compression
            assert len(saved.pages[0].dataoffsets) >= 4
    if compression != 1:
        assert len(thread_ids) > 1


@pytest.mark.parametrize("failure", ["cancel", "codec"])
def test_parallel_compressed_tiff_failure_is_atomic(tmp_path, monkeypatch, parallel_tiff_resources, failure):
    path = tmp_path / "existing.tif"
    path.write_bytes(b"keep-existing")
    img = np.random.default_rng(909).integers(0, 65536, size=(900, 1024, 3), dtype=np.uint16)
    cancel_event = Event()
    original_strip = image_utils._compressed_tiff_strip
    seen = 0
    seen_lock = threading.Lock()
    caller = threading.get_ident()

    def should_cancel():
        assert threading.get_ident() == caller
        return cancel_event.is_set()

    def interrupting_strip(strip, params):
        nonlocal seen
        with seen_lock:
            seen += 1
            if seen >= 3:
                if failure == "codec":
                    raise ValueError("test TIFF strip encoding error")
                cancel_event.set()
        return original_strip(strip, params)

    monkeypatch.setattr(image_utils, "_compressed_tiff_strip", interrupting_strip)
    with pytest.raises(RegistrationCancelled if failure == "cancel" else ValueError):
        image_utils.imwrite_auto(
            path, img, [cv2.IMWRITE_TIFF_COMPRESSION, 5], exif=b"", should_cancel=should_cancel, raise_on_error=True,
        )
    assert seen >= 3 and path.read_bytes() == b"keep-existing"
    assert set(tmp_path.iterdir()) == {path}


@pytest.mark.parametrize("reversed_rgb", [False, True])
def test_streamed_uncompressed_tiff_keeps_mapped_strip_alive(tmp_path, reversed_rgb):
    shape = (257, 71, 3) if reversed_rgb else (257, 71)
    mapping = np.memmap(tmp_path / "pixels.bin", dtype=np.uint16, mode="w+", shape=shape)
    mapping[:] = np.arange(mapping.size, dtype=np.uint16).reshape(shape)
    image = mapping[..., ::-1] if reversed_rgb else mapping
    path = tmp_path / "mapped.tif"
    assert image_utils.imwrite_auto(path, image, exif=b"", stream_tiff=True)
    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), image)


def test_worker_count_tolerates_a_module_another_thread_is_still_importing(monkeypatch):
    from utils import _image_kernels

    monkeypatch.setattr(platform_utils, "cpu_limits", lambda: (4, 8, 0, True))
    unscoped = _image_kernels.worker_count(2_000_000, 1024, 128, 4)
    assert unscoped > 1
    monkeypatch.setitem(sys.modules, "fusion_methods._openfocus_execution", ModuleType("fusion_methods._openfocus_execution"))
    assert _image_kernels.worker_count(2_000_000, 1024, 128, 4) == unscoped


# --- JPEG/EXIF/ICC write limits & oversized EXIF snapshot errors -------------

class _Meta:
    def __init__(self, size):
        self.size = size

    def tobytes(self):
        return b"E" * self.size


@pytest.mark.parametrize("exif_size,icc_profile,code", [
    (70000, b"", "exif_too_large"),
    (4, b"I" * (255 * 65519 + 1), "icc_too_large"),
])
def test_jpeg_oversized_metadata_raises_specific_error(tmp_path, monkeypatch, exif_size, icc_profile, code):
    monkeypatch.setattr(image_utils, "export_exif", lambda _data: _Meta(exif_size))
    target = tmp_path / f"{code}.jpg"
    with pytest.raises(image_utils.ImageWriteError) as caught:
        image_utils.imwrite_auto(str(target), np.zeros((8, 8, 3), np.uint8), exif=b"source", icc_profile=icc_profile)
    assert caught.value.code == code
    if code == "exif_too_large":
        assert "EXIF" in str(caught.value)
    assert not target.exists()


def test_jpeg_normal_metadata_and_real_oversized_exif_and_cancel(tmp_path, monkeypatch):
    path = tmp_path / "ok.jpg"
    with monkeypatch.context() as guard:
        guard.setattr(image_utils, "export_exif", lambda _data: _Meta(4))
        assert image_utils.imwrite_auto(str(path), np.zeros((8, 8, 3), np.uint8), exif=b"source")
        assert path.is_file()

    exif = Image.Exif()
    exif[270] = "D" * 70000
    bad = tmp_path / "real-large.jpg"
    with pytest.raises(image_utils.ImageWriteError) as caught:
        image_utils.imwrite_auto(str(bad), np.zeros((8, 8, 3), np.uint8), exif=exif.tobytes())
    assert caught.value.code == "exif_too_large" and "EXIF" in str(caught.value) and not bad.exists()

    cancelled = tmp_path / "cancelled.jpg"
    with pytest.raises(RegistrationCancelled):
        image_utils.imwrite_auto(str(cancelled), np.zeros((8, 8, 3), np.uint8), exif=b"", should_cancel=lambda: True)
    assert not cancelled.exists()


def test_invalid_and_oversized_exif_snapshots(monkeypatch):
    import core.image_loader as loader

    monkeypatch.setattr(loader, "_read_exif_bytes", lambda _path: b"not-an-exif-block")
    assert loader._read_safe_exif("/invalid.jpg") == b""

    exif = Image.Exif()
    exif[270] = "D" * (16 * 1024 * 1024 + 16)
    raw = exif.tobytes()
    assert len(raw) > 16 * 1024 * 1024
    monkeypatch.setattr(loader, "_read_exif_bytes", lambda _path: raw)
    with pytest.raises(loader.SourceExifTooLarge) as caught:
        loader._read_safe_exif("/huge.jpg")
    exc = caught.value
    assert exc.path == "/huge.jpg" and exc.limit == 16 * 1024 * 1024 and exc.size > exc.limit
    assert "/huge.jpg" in str(exc) and "export without metadata" not in str(exc)


def _write_oversized_exif(tmp_path, fmt, ext):
    path = tmp_path / ("huge-exif" + ext)
    exif = Image.Exif()
    exif[270] = "D" * (16 * 1024 * 1024 + 16)
    Image.new("RGB", (8, 8), (10, 20, 30)).save(path, format=fmt, exif=exif.tobytes())
    return path


@pytest.mark.parametrize(("fmt", "ext"), [("PNG", ".png"), ("TIFF", ".tif")])
def test_real_oversized_exif_loader_and_worker_errors(qapp, tmp_path, fmt, ext):
    from core.image_loader import ImageStackLoader
    from core.workers import StackLoadWorker
    from locales import trans
    from utils.image_utils import SourceExifTooLarge

    path = _write_oversized_exif(tmp_path, fmt, ext)
    with pytest.raises(SourceExifTooLarge) as caught:
        ImageStackLoader().load_from_filepaths([str(path)])
    exc = caught.value
    assert exc.filename == str(path) and exc.size > exc.limit and "export without metadata" not in str(exc)

    previous = trans.current_lang
    trans.set_language("zh")
    try:
        expected = trans.t("source_exif_snapshot_too_large").format(path=str(path))
        worker = StackLoadWorker(ImageStackLoader(), filepaths=[str(path)])
        messages = []
        worker.finished_load.connect(lambda *args: messages.append(args))
        worker.run()
    finally:
        trans.set_language(previous)
    assert messages == [(False, expected, [], [])]
