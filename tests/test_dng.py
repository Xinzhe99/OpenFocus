"""DNG detection, embedded display IFDs, and selected display preview recovery."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import logging
from threading import Event
from types import SimpleNamespace

from ui import source_preview_workers as _ui_sp

import cv2
import numpy as np
from PIL import Image
import pytest
import rawpy
import tifffile

from core import source_frames as sources
from tests.test_cfa_dng import MATRIX, Sensor, export_sensor
from utils import linear_dng


@pytest.fixture(params=["cfa", "linear"])
def no_preview_dng(request, tmp_path, monkeypatch):
    if request.param == "cfa":
        return export_sensor(tmp_path, monkeypatch, Sensor())
    path = tmp_path / "无预览.dng"
    pixels = np.empty((128, 160, 3), np.uint16)
    pixels[:] = (7000, 11000, 14000)
    pixels[20:90, 40:120] = (14000, 5000, 9000)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    linear_dng.write_linear_dng(path, pixels, metadata)
    return path


# ---------------------------------------------------------------------------
# 1. DNG Signature Probe
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("header", [
    b"IIRO\x08\x00\x00\x00", b"MMOR\x00\x00\x00\x08",
    b"\x00\x00\x00\x18ftypcrx ", b"FUJIFILMCCD-RAW ", b"",
])
def test_non_tiff_raw_headers_never_reach_the_tiff_parser(tmp_path, monkeypatch, caplog, header):
    path = tmp_path / "frame.raw"
    path.write_bytes(header + bytes(64))
    monkeypatch.setattr(
        linear_dng.tifffile, "TiffFile",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("TIFF parser opened a non-TIFF RAW")),
    )
    with caplog.at_level(logging.WARNING):
        assert linear_dng.is_dng_file(path) is False
    assert not caplog.records


def test_dng_plain_tiff_missing_and_invalid_detection(tmp_path):
    pixels = np.zeros((4, 4), np.uint16)
    plain = tmp_path / "plain.tif"
    dng = tmp_path / "frame.dng"
    big = tmp_path / "big.dng"
    tifffile.imwrite(plain, pixels)
    tifffile.imwrite(dng, pixels, extratags=[(50706, "B", 4, (1, 4, 0, 0), True)])
    tifffile.imwrite(big, pixels, bigtiff=True, extratags=[(50706, "B", 4, (1, 4, 0, 0), True)])
    assert linear_dng.is_dng_file(plain) is False
    assert linear_dng.is_dng_file(dng) is True
    assert linear_dng.is_dng_file(big) is True

    truncated = tmp_path / "cut.dng"
    truncated.write_bytes(b"II*\x00\xff\xff")
    assert linear_dng.is_dng_file(tmp_path / "missing.dng") is False
    assert linear_dng.is_dng_file(truncated) is False

    fake = tmp_path / "fake.dng"
    fake.write_bytes(b"IIRO" + bytes(64))
    with pytest.raises(ValueError, match="Invalid DNG"):
        linear_dng.load_linear_raw(fake)


# ---------------------------------------------------------------------------
# 2. Display IFDs & Selected Preview Recovery
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("linear", [False, True])
def test_existing_dng_recovers_real_content_and_develops_only_once(no_preview_dng, monkeypatch, linear):
    frame = sources.scan_source(no_preview_dng, linear=linear)[0]
    assert not frame.preview_is_available
    before = no_preview_dng.read_bytes()
    cache_bytes = sources.SOURCE_CACHE.bytes
    developed = []
    original = linear_dng.develop_linear

    def develop(image, metadata):
        developed.append(image.shape)
        return original(image, metadata)

    monkeypatch.setattr(linear_dng, "develop_linear", develop)
    actual = sources.ensure_display_preview(frame)
    assert frame.preview_is_available and frame.preview_is_display
    assert max(actual.shape[:2]) <= sources.PREVIEW_EDGE
    assert actual.dtype == np.uint16 and np.mean(actual) > 500 and np.ptp(actual) > 1000
    np.testing.assert_array_equal(sources.display_image(frame), actual)
    np.testing.assert_array_equal(sources.ensure_display_preview(frame), actual)
    assert len(developed) == int(linear)
    assert sources.SOURCE_CACHE.bytes == cache_bytes and no_preview_dng.read_bytes() == before


@pytest.mark.parametrize("flip", [0, 6])
def test_conversion_embeds_bounded_display_ifd_without_changing_sensor_or_profile(tmp_path, monkeypatch, flip):
    sensor = Sensor(flip=flip)
    baseline = export_sensor(tmp_path, monkeypatch, sensor)
    with tifffile.TiffFile(baseline) as tif:
        profile = {
            code: tif.pages[0].tags[code].value
            for code in (
                271, 272, 274, 33421, 33422, 50706, 50707, 50708, 50713,
                50714, 50717, 50719, 50720, 50721, 50728, 50778, 50829,
            )
        }
    rgb = np.empty((1000, 1600, 3), np.uint8)
    rgb[:] = (220, 70, 20)
    rgb[:500, :800] = (10, 150, 240)
    encoded = BytesIO()
    Image.fromarray(rgb).save(encoded, format="JPEG")
    sensor.extract_thumb = lambda: SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=encoded.getvalue())
    output = export_sensor(tmp_path, monkeypatch, sensor)
    with tifffile.TiffFile(output) as tif:
        root = tif.pages[0]
        assert len(tif.pages) == 1 and len(root.pages) == 1
        display = root.pages[0]
        assert display.photometric == 2 and display.is_reduced
        assert display.compression == 1 and display.dtype == np.uint8
        assert max(display.shape[:2]) <= sources.PREVIEW_EDGE
        assert display.tags[50970].value == 2 and display.tags[274].value == root.tags[274].value
        assert max(display.shape[:2]) <= max(sensor.sizes.width, sensor.sizes.height)
        assert all(root.tags[code].value == value for code, value in profile.items())
        np.testing.assert_array_equal(root.asarray(), sensor.raw_image_visible)
        assert 50721 not in display.tags and 50728 not in display.tags
    with open(output, "rb") as stream, rawpy.imread(stream) as raw:
        np.testing.assert_array_equal(raw.raw_image, sensor.raw_image_visible)
        assert raw.postprocess(output_bps=16).shape == (128, 128, 3)
    frame = sources.scan_source(output, linear=True)[0]
    assert frame.preview_is_available and frame.preview_is_display
    with Image.open(BytesIO(encoded.getvalue())) as image:
        expected = sources._small(sources._pil_preview(image), edge=128)
    if flip == 6:
        expected = cv2.rotate(expected, cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    copied = tmp_path / "verbatim.dng"
    linear_dng.convert_raw_to_dng(copied, output)
    assert copied.read_bytes() == output.read_bytes()


def test_linear_conversion_display_has_oriented_pixels_and_exact_profile(tmp_path, monkeypatch):
    source = tmp_path / "camera.raw"
    source.write_bytes(b"non-CFA container")
    output = tmp_path / "linear-preview.dng"
    sensor = Sensor(flip=6)
    sensor.raw_type = rawpy.RawType.Stack
    sensor.extract_thumb = lambda: SimpleNamespace(
        format=rawpy.ThumbFormat.BITMAP,
        data=np.full((40, 80, 3), (230, 80, 30), np.uint8),
    )
    pixels = np.full((128, 160, 3), (7000, 11000, 14000), np.uint16)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    with monkeypatch.context() as context:
        context.setattr(rawpy, "RawPy", lambda: sensor)
        context.setattr(linear_dng, "load_linear_raw", lambda _path: (pixels, metadata))
        linear_dng.convert_raw_to_dng(output, source)
    with tifffile.TiffFile(output) as tif:
        np.testing.assert_array_equal(tif.pages[0].asarray(), pixels[:, :, ::-1])
        assert tif.pages[0].pages[0].shape == (80, 40, 3)
    assert linear_dng._linear_dng_calibration(output) == metadata
    with open(output, "rb") as stream, rawpy.imread(stream) as raw:
        assert raw.postprocess(output_bps=16).shape == pixels.shape
    frame = sources.scan_source(output, linear=True)[0]
    assert frame.preview_is_available and frame.preview_is_display
    np.testing.assert_array_equal(sources.display_image(frame)[0, 0], [30, 80, 230])


@pytest.mark.parametrize("boundary", ["cancel", "changed", "failed", "calibration"])
def test_selected_decode_failure_never_publishes_pixels(no_preview_dng, monkeypatch, boundary):
    from core import image_loader

    linear = boundary == "calibration"
    frame = sources.scan_source(no_preview_dng, linear=linear)[0]
    old_preview = frame.preview
    old_cache = sources.SOURCE_CACHE.bytes
    cancelled = False
    original = image_loader.decode_image

    def decode(*args, **kwargs):
        nonlocal cancelled
        result = original(*args, **kwargs)
        if boundary == "cancel":
            cancelled = True
        elif boundary == "changed":
            with no_preview_dng.open("ab") as stream:
                stream.write(b"changed")
        elif boundary == "failed":
            return None
        return result

    if linear:
        original_linear = linear_dng.load_linear_raw

        def load(*args, **kwargs):
            image, metadata = original_linear(*args, **kwargs)
            return image, replace(metadata, as_shot_neutral=(1.0, 1.0, 1.0))

        monkeypatch.setattr(linear_dng, "load_linear_raw", load)
    else:
        monkeypatch.setattr(image_loader, "decode_image", decode)
    error = {"cancel": InterruptedError, "changed": OSError, "failed": ValueError, "calibration": ValueError}[boundary]
    with pytest.raises(error):
        sources.ensure_display_preview(frame, should_cancel=lambda: cancelled)
    assert frame.preview is old_preview and not frame.preview_is_available
    assert sources.SOURCE_CACHE.bytes == old_cache


def test_selected_memory_denial_precedes_sensor_unpack(no_preview_dng, monkeypatch):
    from core import image_loader, resource_policy

    frame = sources.scan_source(no_preview_dng)[0]
    attempts = []

    def denied(size, *_args, **_kwargs):
        attempts.append(size)
        raise resource_policy.ResourceLimitError("denied sensor allocation")

    monkeypatch.setattr(resource_policy, "require_memory", denied)
    monkeypatch.setattr(image_loader, "decode_image", lambda *a, **k: pytest.fail("sensor unpacked without admission"))
    with pytest.raises(resource_policy.ResourceLimitError, match="denied"):
        sources.ensure_display_preview(frame)
    assert len(attempts) == 1 and attempts[0] >= 128 * 128 * 64
    assert not frame.preview_is_available


@pytest.mark.parametrize("failure", ["missing", "malformed", "budget"])
def test_unusable_embedded_preview_keeps_lossless_sensor_export(tmp_path, monkeypatch, failure):
    sensor = Sensor()
    if failure == "malformed":
        sensor.extract_thumb = lambda: SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=b"bad jpeg")
    elif failure == "budget":
        def rejected():
            raise MemoryError("bounded decoder denied")
        sensor.extract_thumb = rejected
    output = export_sensor(tmp_path, monkeypatch, sensor)
    with open(output, "rb") as stream, rawpy.imread(stream) as raw:
        np.testing.assert_array_equal(raw.raw_image, sensor.raw_image_visible)
    with tifffile.TiffFile(output) as tif:
        assert not tif.pages[0].subifds


@pytest.mark.parametrize("scenario,exc_type,match", [
    ("cancel", InterruptedError, None),
    ("replaced", OSError, "Source changed"),
])
def test_conversion_abort_after_preview_does_not_write_output(tmp_path, monkeypatch, scenario, exc_type, match):
    source, output = tmp_path / "source.nef", tmp_path / "out.dng"
    source.write_bytes(b"initial camera container")
    sensor = Sensor()
    cancelled = False

    def thumb():
        nonlocal cancelled
        if scenario == "cancel":
            cancelled = True
        else:
            source.write_bytes(b"a different camera container")
        return SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=np.full((40, 60, 3), 90, np.uint8))

    sensor.extract_thumb = thumb
    monkeypatch.setattr(rawpy, "RawPy", lambda: sensor)
    with pytest.raises(exc_type, match=match):
        linear_dng.convert_raw_to_dng(output, source, should_cancel=lambda: cancelled)
    assert not output.exists()
    if scenario == "cancel":
        assert source.read_bytes() == b"initial camera container"


def test_bulk_previews_never_recover_sensors_but_selected_worker_does(no_preview_dng, monkeypatch, qapp):
    from PyQt6.QtCore import QThread
    from PyQt6.QtTest import QSignalSpy
    from core import image_loader, source_previews

    frames = [sources.scan_source(no_preview_dng, header_only=True)[0] for _ in range(3)]
    original = image_loader.decode_image
    decoded = []

    def decode(*args, **kwargs):
        decoded.append(QThread.currentThread() is qapp.thread())
        return original(*args, **kwargs)

    monkeypatch.setattr(image_loader, "decode_image", decode)
    bulk = _ui_sp.SourcePreviewWorker(frames, "bulk")
    bulk.start()
    assert bulk.wait(10000)
    assert decoded == [] and all(not f.preview_is_available for f in frames)

    selected = _ui_sp.SourcePreviewWorker(frames, "selected", [1], selected_display=True)
    ready, failed = QSignalSpy(selected.ready), QSignalSpy(selected.failed)
    selected.start()
    assert selected.wait(10000)
    qapp.processEvents()
    assert not failed and len(ready) == 1 and decoded == [False]
    assert [f.preview_is_available for f in frames] == [False, True, False]


@pytest.mark.parametrize("linear", [False, True])
def test_initial_stack_worker_recovers_only_first_source(no_preview_dng, monkeypatch, qapp, linear):
    from PyQt6.QtCore import QThread
    from PyQt6.QtTest import QSignalSpy
    from core import image_loader
    from ui.workers import StackLoadWorker

    second = no_preview_dng.with_name("second.dng")
    second.write_bytes(no_preview_dng.read_bytes())
    decoded = []
    owner = linear_dng if linear else image_loader
    name = "load_linear_raw" if linear else "decode_image"
    original = getattr(owner, name)

    def decode(path, *args, **kwargs):
        decoded.append((str(path), QThread.currentThread() is qapp.thread()))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(owner, name, decode)
    worker = StackLoadWorker(
        image_loader.ImageStackLoader(),
        filepaths=[str(no_preview_dng), str(second)],
        linear_raw=linear,
    )
    result = QSignalSpy(worker.finished_load)
    worker.start()
    assert worker.wait(10000)
    qapp.processEvents()
    assert len(result) == 1 and result[0][0], result[0][1] if result else "No load result"
    assert decoded == [(str(no_preview_dng), False)]
    first, other = result[0][2]
    assert first.preview_is_available and first.preview_is_display and other.preview is None


def test_selected_cancel_discards_native_result_and_releases_admission(no_preview_dng, monkeypatch, qapp):
    from PyQt6.QtTest import QSignalSpy
    from core import image_loader, source_previews

    frame = sources.scan_source(no_preview_dng)[0]
    original = image_loader.decode_image
    entered, release = Event(), Event()
    old_preview = frame.preview
    cache_bytes = sources.SOURCE_CACHE.bytes

    def decode(*args, **kwargs):
        image = original(*args, **kwargs)
        entered.set()
        assert release.wait(5), "Native decode was not released"
        return image

    monkeypatch.setattr(image_loader, "decode_image", decode)
    old = _ui_sp.SourcePreviewWorker([frame], "cancelled", [0], selected_display=True)
    ready, failed = QSignalSpy(old.ready), QSignalSpy(old.failed)
    old.start()
    try:
        assert entered.wait(5)
        old.request_cancel()
    finally:
        release.set()
        assert old.wait(10000)
    qapp.processEvents()
    assert not ready and not failed
    assert frame.preview is old_preview and not frame.preview_is_available
    assert sources.SOURCE_CACHE.bytes == cache_bytes

    current = _ui_sp.SourcePreviewWorker([frame], "replacement", [0], selected_display=True)
    current_ready = QSignalSpy(current.ready)
    current.start()
    assert current.wait(10000)
    qapp.processEvents()
    assert len(current_ready) == 1 and frame.preview_is_available


def _camera_exif_bytes():
    ex = Image.Exif()
    ex.endian = "<"
    ex[270] = "focus stack"
    ex[271] = "Canon"
    ex[272] = "Canon EOS R6"
    ex[306] = "2026:10:15 18:21:27"
    ex[315] = "OpenFocus test"
    ex[0x8769] = {
        0x829A: (1, 125),
        0x829D: 3.5,
        0x8827: 400,
        0x9003: "2026:10:15 18:21:27",
        0x920A: 100.0,
        0xA434: "RF100mm macro",
        0xA405: 100,
        0x927C: b"MakerNoteMustNotSurvive" + b"\0" * 16,
        40962: 6000,
        40963: 4000,
    }
    ex[0x8825] = {1: "N", 2: (48.0, 2.0, 22.4), 3: "W", 4: (123.0, 26.0, 0.45)}
    return ex.tobytes()


def _assert_camera_exif_tags(tags):
    assert tags[306].value == "2026:10:15 18:21:27"
    assert tags[270].value == "focus stack"
    exif = tags[34665].value
    assert exif["DateTimeOriginal"] == "2026:10:15 18:21:27"
    assert exif["ExposureTime"] == (1, 125)
    assert exif["FNumber"] == pytest.approx(3.5)
    assert exif["ISOSpeedRatings"] == 400
    assert exif["FocalLength"] == pytest.approx(100.0)
    assert exif["LensModel"] == "RF100mm macro"
    assert "MakerNote" not in exif
    assert "PixelXDimension" not in exif and "PixelYDimension" not in exif
    assert tags[34853].value["GPSLatitudeRef"] == "N"
    assert tags[34853].value["GPSLongitudeRef"] == "W"


def test_linear_dng_export_preserves_sanitized_source_exif(tmp_path):
    from core.image_loader import _read_exif_bytes

    pixels = np.full((32, 48, 3), (7000, 11000, 14000), np.uint16)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    path = tmp_path / "stack.dng"
    linear_dng.write_linear_dng(path, pixels, metadata, px_size_um=0.65, exif=_camera_exif_bytes())
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        _assert_camera_exif_tags(page.tags)
        # The writer's own identity/software tags win over source copies.
        assert page.tags[271].value == "Nikon"
        assert page.tags[272].value == "Nikon Synthetic"
        assert page.tags[305].value == "OpenFocus"
        assert page.tags[296].value == 3  # cm, from px_size_um above
        np.testing.assert_array_equal(page.asarray(), pixels[:, :, ::-1])
    loaded, loaded_metadata = linear_dng.load_linear_raw(path)
    assert loaded_metadata == metadata
    np.testing.assert_array_equal(loaded, pixels)
    exif = Image.Exif()
    exif.load(_read_exif_bytes(str(path)))
    assert exif.get_ifd(0x8769)[0x9003] == "2026:10:15 18:21:27"
    assert exif.get_ifd(0x8825)[3] == "W"


@pytest.mark.parametrize("exif", [b"", b"not an exif block"])
def test_linear_dng_export_without_usable_exif_stays_plain(tmp_path, exif):
    pixels = np.full((16, 16, 3), 1000, np.uint16)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    path = tmp_path / "plain.dng"
    linear_dng.write_linear_dng(path, pixels, metadata, exif=exif)
    with tifffile.TiffFile(path) as tif:
        assert 306 not in tif.pages[0].tags
        assert 34665 not in tif.pages[0].tags
    np.testing.assert_array_equal(linear_dng.load_linear_raw(path)[0], pixels)


def test_imwrite_auto_dng_honours_source_exif_and_strip(tmp_path, monkeypatch):
    from utils import image_utils

    pixels = np.full((16, 16, 3), 1000, np.uint16)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    monkeypatch.setattr(image_utils, "SOURCE_EXIF", _camera_exif_bytes())
    kept, stripped = tmp_path / "kept.dng", tmp_path / "stripped.dng"
    assert image_utils.imwrite_auto(str(kept), pixels, linear_dng_metadata=metadata)
    assert image_utils.imwrite_auto(str(stripped), pixels, linear_dng_metadata=metadata, strip_exif=True)
    with tifffile.TiffFile(kept) as tif:
        _assert_camera_exif_tags(tif.pages[0].tags)
    with tifffile.TiffFile(stripped) as tif:
        assert 306 not in tif.pages[0].tags and 34665 not in tif.pages[0].tags


def test_dng_exif_budget_excludes_writer_owned_tags(tmp_path, monkeypatch):
    from utils import image_utils

    exif = Image.Exif()
    exif[271] = "Long source camera identity" * 10
    exif[0x8769] = {36867: "2026:10:15 18:21:27"}
    monkeypatch.setattr(image_utils, "_EXIF_PARTS_MAX_BYTES", 24)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    path = tmp_path / "capture.dng"
    linear_dng.write_linear_dng(path, np.full((16, 16, 3), 1000, np.uint16), metadata, exif=exif.tobytes())
    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        assert tags[271].value == "Nikon"
        assert tags[34665].value["DateTimeOriginal"] == "2026:10:15 18:21:27"


def test_dng_exif_attach_supports_bigtiff(tmp_path):
    _flat, nested = linear_dng._dng_exif_parts(_camera_exif_bytes())
    assert nested
    path = tmp_path / "big.dng"
    with tifffile.TiffWriter(path, byteorder="<", bigtiff=True) as writer:
        writer.write(np.zeros((8, 8), "<u2"), photometric="minisblack",
                     extratags=[(50706, "B", 4, (1, 4, 0, 0), True)])
    assert linear_dng._attach_dng_exif_ifds(path, nested)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].tags[34665].value["DateTimeOriginal"] == "2026:10:15 18:21:27"
        assert tif.pages[0].tags[34853].value["GPSLatitudeRef"] == "N"


def test_linear_conversion_keeps_exif_with_display_preview(tmp_path, monkeypatch):
    source = tmp_path / "camera.raw"
    source.write_bytes(b"non-CFA container")
    output = tmp_path / "linear-exif.dng"
    sensor = Sensor(flip=6)
    sensor.raw_type = rawpy.RawType.Stack
    sensor.extract_thumb = lambda: SimpleNamespace(
        format=rawpy.ThumbFormat.BITMAP,
        data=np.full((40, 80, 3), (230, 80, 30), np.uint8),
    )
    pixels = np.full((128, 160, 3), (7000, 11000, 14000), np.uint16)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, (0.5, 1.0, 2 / 3), "Nikon", "Nikon Synthetic")
    with monkeypatch.context() as context:
        context.setattr(rawpy, "RawPy", lambda: sensor)
        context.setattr(linear_dng, "load_linear_raw", lambda _path: (pixels, metadata))
        context.setattr(linear_dng, "_source_exif_bytes", lambda _path: _camera_exif_bytes())
        linear_dng.convert_raw_to_dng(output, source)
    with tifffile.TiffFile(output) as tif:
        root = tif.pages[0]
        _assert_camera_exif_tags(root.tags)
        assert len(root.pages) == 1  # display preview SubIFD survives the IFD rewrite
        np.testing.assert_array_equal(root.asarray(), pixels[:, :, ::-1])
    assert linear_dng._linear_dng_calibration(output) == metadata
    with open(output, "rb") as stream, rawpy.imread(stream) as raw:
        assert raw.postprocess(output_bps=16).shape == pixels.shape


def test_recovered_display_applies_source_transforms_with_bounded_pixels(no_preview_dng):
    from core.image_loader import decode_image

    expected = decode_image(str(no_preview_dng))
    frame = sources.scan_source(no_preview_dng)[0]
    frame = sources.transform_frame(frame, "rotate", code=cv2.ROTATE_90_CLOCKWISE)
    frame = sources.transform_frame(frame, "resize", width=1200, height=600)
    expected = cv2.resize(cv2.rotate(expected, cv2.ROTATE_90_CLOCKWISE), (768, 384), interpolation=cv2.INTER_AREA)
    actual = sources.ensure_display_preview(frame)
    assert frame.shape == (600, 1200, 3) and frame.preview_is_display
    assert frame.preview_is_available and actual.shape == (384, 768, 3)
    np.testing.assert_array_equal(actual, expected)
