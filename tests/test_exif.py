"""EXIF metadata preservation, 16-bit/RAW export, per-record attribution, and orientation."""
from __future__ import annotations

import builtins
from contextlib import contextmanager
import struct

import cv2
import numpy as np
from PIL import Image, ImageOps
import pytest

from core import image_loader
from core.image_loader import ImageStackLoader, _quarter_turn, _read_exif_bytes, decode_image
from core.render_context import build_render_context
from core.source_frames import scan_source, source_area_resizer
from utils import image_utils


def _camera_exif():
    ex = Image.Exif()
    ex.endian = "<"
    ex[271] = "OM Digital Solutions"
    ex[272] = "OM-1"
    ex[274] = 6
    ex[256] = 5220
    ex[273] = 123456
    ex[0x8769] = {
        0x829D: 3.5,
        0x9003: "2026:10:15 18:21:27",
        0xA434: "OM 90mm F3.5",
        0x927C: b"OLYMPUS\x00" + b"\x00" * 64,
        0x9403: -1.5,
    }
    ex[0x8825] = {1: "N", 2: (48.0, 2.0, 22.4), 3: "W", 4: (123.0, 26.0, 0.45)}
    return ex


def _exif_bytes(make: str) -> bytes:
    exif = Image.Exif()
    exif[271] = make
    return exif.tobytes()


def _read_back(path):
    with Image.open(path) as im:
        im.load()
        return im.getexif()


def _make_jpeg_with_make(path, make: str) -> None:
    Image.new("RGB", (8, 8), (40, 80, 120)).save(path, exif=_exif_bytes(make))


def _blocks(h: int = 48, w: int = 72) -> np.ndarray:
    arr = np.zeros((h, w, 3), np.uint8)
    arr[: h // 2, : w // 2] = (220, 20, 20)
    arr[h // 2 :, w // 2 :] = (20, 220, 20)
    arr[: h // 3, w // 2 :] = (20, 20, 220)
    arr[h // 2 :, : w // 3] = (230, 230, 230)
    return arr


def _write_jpeg(path, orientation: int, rgb: np.ndarray) -> None:
    Image.fromarray(rgb).save(path, quality=100)
    with Image.open(path) as im:
        ex = im.getexif()
        ex[274] = orientation
        im.save(path, exif=ex, quality=100)


class _Labels:
    def snapshot(self):
        return self

    def prepare_bgr_image(self, _target, image, _index, **_kwargs):
        return image


class _Status:
    def showMessage(self, *_args, **_kwargs):
        pass


class _ExportWindow:
    def __init__(self, tmp_path):
        self.current_folder_path = str(tmp_path)
        self.image_icc_profiles = ()
        self.raw_images = []
        self.image_filenames = []
        self.image_source_exifs = ()
        self.registered_source_indices = ()
        self.registration_results = []
        self.linear_dng_metadata = None
        self.label_manager = _Labels()

    def statusBar(self):
        return _Status()


# ---------------------------------------------------------------------------
# 1. 16-bit & RAW EXIF Export
# ---------------------------------------------------------------------------

def test_orf_and_common_formats_supply_cleaned_exif(tmp_path):
    orf = tmp_path / "PA157502.ORF"
    data = bytearray(_camera_exif().tobytes()[6:])
    data[2:4] = b"RO"
    orf.write_bytes(bytes(data) + b"\x00" * 64)

    tiff = tmp_path / "frame.tif"
    assert image_utils.imwrite_auto(str(tiff), np.zeros((8, 8, 3), np.uint8), exif=_camera_exif().tobytes())

    for path in (orf, tiff):
        ex = Image.Exif()
        ex.load(_read_exif_bytes(str(path)))
        assert ex[272] == "OM-1"
        assert ex[274] == 1
        assert 256 not in ex and 273 not in ex
        sub = ex.get_ifd(0x8769)
        assert sub[0xA434] == "OM 90mm F3.5"
        assert 0x927C not in sub


@pytest.mark.parametrize("endian,magic", [
    ("<", b"II*\x00"), ("<", b"IIRO"), ("<", b"IIU\x00"), (">", b"MMOR"),
])
def test_raw_exif_preserves_metadata_without_reading_image_payload(tmp_path, monkeypatch, endian, magic):
    source = _camera_exif()
    source.endian = endian
    data = bytearray(source.tobytes()[6:])
    data[:4] = magic
    path = tmp_path / "camera.raw"
    with builtins.open(path, "wb") as stream:
        stream.write(data)
        stream.seek(8 * 1024 * 1024)
        stream.write(b"\0")

    bytes_read = []

    class ObservedFile:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size=-1):
            chunk = self.stream.read(size)
            bytes_read.append(len(chunk))
            return chunk

        def __getattr__(self, name):
            return getattr(self.stream, name)

    monkeypatch.setattr(
        image_loader, "open",
        lambda *args, **kwargs: ObservedFile(builtins.open(*args, **kwargs)),
        raising=False,
    )
    result = Image.Exif()
    result.load(image_loader._read_exif_bytes(str(path)))
    assert result[272] == "OM-1"
    assert result.get_ifd(0x8769)[0xA434] == "OM 90mm F3.5"
    assert result.get_ifd(0x8825)[3] == "W"
    assert sum(bytes_read) < 1024 * 1024


@pytest.mark.parametrize("ext", [".png", ".tif"])
@pytest.mark.parametrize("shape", [(37, 53, 3), (37, 53)])
def test_16bit_export_keeps_depth_pixels_and_exif(tmp_path, monkeypatch, ext, shape):
    monkeypatch.setattr(image_utils, "SOURCE_EXIF", _camera_exif().tobytes())
    img = np.random.default_rng(3).integers(0, 65536, shape).astype(np.uint16)
    p = str(tmp_path / f"fused{ext}")
    assert image_utils.imwrite_auto(p, img, image_utils.get_imwrite_params(ext))

    back = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint16 and np.array_equal(back, img)

    ex = _read_back(p)
    assert ex[271] == "OM Digital Solutions" and ex[274] == 1
    sub = ex.get_ifd(0x8769)
    assert float(sub[0x829D]) == 3.5 and float(sub[0x9403]) == -1.5
    assert ex.get_ifd(0x8825)[3] == "W"


def test_webp_export_sanitizes_source_exif_like_png_tiff(tmp_path, monkeypatch):
    # Loader bytes for a JPEG source are unsanitized (MakerNote, source
    # pixel-layout tags); PNG/TIFF/JPEG exports drop those, WebP must too.
    monkeypatch.setattr(image_utils, "SOURCE_EXIF", _camera_exif().tobytes())
    for params in ([], [cv2.IMWRITE_WEBP_QUALITY, 100]):
        p = str(tmp_path / f"fused-{len(params)}.webp")
        assert image_utils.imwrite_auto(p, _blocks(), params)
        ex = _read_back(p)
        assert ex[271] == "OM Digital Solutions" and ex[274] == 1
        assert 256 not in ex and 273 not in ex
        sub = ex.get_ifd(0x8769)
        assert sub[0x9003] == "2026:10:15 18:21:27"
        assert 0x927C not in sub
        assert ex.get_ifd(0x8825)[3] == "W"


def _jp2_exif_tiff(path):
    data = path.read_bytes()
    pos = 0
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        header = 16 if length == 1 else 8
        if length == 1:
            length = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        elif length == 0:
            length = len(data) - pos
        if length < header:
            break
        if kind == b"uuid" and data[pos + header:pos + header + 16] == b"JpgTiffExif->JP2":
            return data[pos + header + 16:pos + length]
        pos += length
    return b""


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_jp2_export_preserves_sanitized_exif_in_uuid_box(tmp_path, monkeypatch, dtype):
    monkeypatch.setattr(image_utils, "SOURCE_EXIF", _camera_exif().tobytes())
    img = _blocks().astype(dtype) * (257 if dtype == np.uint16 else 1)
    kept = tmp_path / f"fused-{dtype.__name__}.jp2"
    stripped = tmp_path / f"stripped-{dtype.__name__}.jp2"
    assert image_utils.imwrite_auto(str(kept), img)
    assert image_utils.imwrite_auto(str(stripped), img, strip_exif=True)
    tiff = _jp2_exif_tiff(kept)
    assert tiff
    ex = Image.Exif()
    ex.load(b"Exif\x00\x00" + tiff)
    assert ex[271] == "OM Digital Solutions"
    assert ex.get_ifd(0x8769)[0x9003] == "2026:10:15 18:21:27"
    assert 0x927C not in ex.get_ifd(0x8769)
    assert ex.get_ifd(0x8825)[3] == "W"
    assert not _jp2_exif_tiff(stripped)
    np.testing.assert_array_equal(cv2.imread(str(kept), cv2.IMREAD_UNCHANGED), img)


def test_jp2_exif_partial_write_keeps_previous_export(tmp_path, monkeypatch):
    path = tmp_path / "existing.jp2"
    path.write_bytes(b"previous")

    @contextmanager
    def fail_uuid_write(part, mode):
        with builtins.open(part, mode) as stream:
            write = stream.write

            def write_until_exif(data):
                if data[4:24] == b"uuidJpgTiffExif->JP2":
                    write(data[:20])
                    raise OSError("EXIF write failed")
                return write(data)

            stream.write = write_until_exif
            yield stream

    monkeypatch.setattr(image_utils, "open", fail_uuid_write, raising=False)
    with pytest.raises(OSError, match="EXIF write failed"):
        image_utils.imwrite_auto(path, _blocks(), exif=_camera_exif().tobytes(), raise_on_error=True)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(("extension", "params"), [
    (".webp", None), (".webp", [cv2.IMWRITE_WEBP_QUALITY, 100]), (".jp2", None),
])
def test_unserializable_exif_does_not_block_image_export(tmp_path, extension, params):
    # The input IFD calls Make a float. EXIF requires that tag to be ASCII.
    exif = b"Exif\0\0II*\0" + struct.pack("<IHHHIfI", 8, 1, 271, 11, 1, 1.25, 0)
    path = tmp_path / f"output{extension}"
    image = _blocks()
    profile = image_utils.srgb_icc_profile() if extension == ".webp" else b""
    assert image_utils.imwrite_auto(path, image, params, exif=exif, icc_profile=profile)
    with Image.open(path) as saved:
        saved.load()
        assert saved.size == (image.shape[1], image.shape[0])
        assert not saved.getexif()
        if profile:
            assert saved.info['icc_profile'] == profile
    if extension == ".jp2":
        assert not _jp2_exif_tiff(path)


def test_gps_stub_dropped_and_empty_exif_writes_plain_file(monkeypatch, tmp_path):
    ex = _camera_exif()
    ex[0x8825] = {0: b"\x02\x03\x00\x00", 1: "N", 3: "W"}
    monkeypatch.setattr(image_utils, "SOURCE_EXIF", ex.tobytes())
    p_tif = str(tmp_path / "fused.tif")
    assert image_utils.imwrite_auto(p_tif, np.zeros((8, 8, 3), np.uint16))
    assert not _read_back(p_tif).get_ifd(0x8825)

    monkeypatch.setattr(image_utils, "SOURCE_EXIF", b"")
    img = np.full((8, 8, 3), 40000, np.uint16)
    p_png = str(tmp_path / "fused.png")
    assert image_utils.imwrite_auto(p_png, img)
    assert np.array_equal(cv2.imread(p_png, cv2.IMREAD_UNCHANGED), img)
    assert not _read_back(p_png)


def test_png_exif_rejects_oversized_chunk_and_bad_crc(tmp_path):
    path_big = tmp_path / "oversized-metadata.png"
    Image.new("RGB", (2, 2), "red").save(path_big)
    encoded = path_big.read_bytes()
    path_big.write_bytes(encoded[:-12] + struct.pack(">I4s", 0x7FFFFFFF, b"eXIf") + encoded[-12:])

    class HeaderReadsOnly:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size=-1):
            assert 0 <= size <= 8, "EXIF lookup attempted an unbounded payload read"
            return self.stream.read(size)

        def __getattr__(self, name):
            return getattr(self.stream, name)

    with Image.open(path_big) as image:
        position = image.fp.tell()
        image.fp = HeaderReadsOnly(image.fp)
        with pytest.raises(OSError):
            image_utils.read_image_exif(image)
        assert image.fp.tell() == position

    path_crc = tmp_path / "invalid-metadata-crc.png"
    Image.new("RGB", (2, 2), "red").save(path_crc)
    encoded_crc = path_crc.read_bytes()
    payload = _camera_exif().tobytes()[6:]
    chunk = struct.pack(">I4s", len(payload), b"eXIf") + payload + b"\0\0\0\0"
    path_crc.write_bytes(encoded_crc[:-12] + chunk + encoded_crc[-12:])
    with Image.open(path_crc) as image:
        position = image.fp.tell()
        with pytest.raises(OSError):
            image_utils.read_image_exif(image)
        assert image.fp.tell() == position


# ---------------------------------------------------------------------------
# 2. Per-Record EXIF & ICC Attribution
# ---------------------------------------------------------------------------

def test_render_context_and_output_record_exif_snapshots(monkeypatch):
    from controllers.output_manager import OutputRecord

    monkeypatch.setattr(
        image_loader, "_read_exif_bytes",
        lambda path: (_ for _ in ()).throw(AssertionError(path)),
    )
    frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(3)]
    context = build_render_context(
        frames, frames[0], filenames=["a", "b", "a"],
        algorithm="openfocus_c", source_paths=("/a.jpg", "", "/a.jpg"),
        frame_exif=(b"A", b"", b"A"),
    )
    assert context is not None
    assert context.source_exif == b"A"
    assert context.frame_exif == (b"A", b"", b"A")

    record = OutputRecord.create(frames[:1][0], "result", context=build_render_context(
        frames[:1], frames[0], source_paths=(), frame_exif=(b"X",),
    ))
    assert record.source_exif == b"X" and record.frame_exif == (b"X",)


def test_real_exif_survives_cross_stack_history_write_and_reload(tmp_path):
    stack_a = tmp_path / "a"
    stack_b = tmp_path / "b"
    stack_a.mkdir()
    stack_b.mkdir()
    _make_jpeg_with_make(stack_a / "a0.jpg", "StackA")
    _make_jpeg_with_make(stack_a / "a1.jpg", "StackA")
    _make_jpeg_with_make(stack_b / "b0.jpg", "StackB")
    _make_jpeg_with_make(stack_b / "b1.jpg", "StackB")

    loader = ImageStackLoader()
    assert loader.load_from_filepaths([str(stack_a / "a0.jpg"), str(stack_a / "a1.jpg")])[0]
    frames_a = [np.asarray(Image.open(path)) for path in sorted(stack_a.glob("*.jpg"))]
    assert all(b"StackA" in data for data in loader.source_exifs)
    context_a = build_render_context(frames_a, frames_a[0], source_paths=(), frame_exif=loader.source_exifs)

    assert loader.load_from_filepaths([str(stack_b / "b0.jpg"), str(stack_b / "b1.jpg")])[0]
    out_a = tmp_path / "a.png"
    assert image_utils.imwrite_auto(str(out_a), frames_a[0], exif=context_a.source_exif)
    with Image.open(out_a) as written:
        assert written.getexif().get(271) == "StackA"
    assert b"StackB" in _read_exif_bytes(str(stack_b / "b0.jpg"))

    same = tmp_path / "same.jpg"
    _make_jpeg_with_make(same, "OldMake")
    assert loader.load_from_filepaths([str(same)])[0]
    old = loader.source_exifs
    _make_jpeg_with_make(same, "NewMake")
    assert loader.load_from_filepaths([str(same)])[0]
    assert old[0] != loader.source_exifs[0] and b"NewMake" in loader.source_exifs[0]


def test_output_record_write_uses_result_exif_after_cross_stack_render(tmp_path):
    from controllers.output_manager import OutputManager, OutputRecord

    frames = [np.zeros((8, 8, 3), np.uint8)]
    context_a = build_render_context(frames, frames[0], source_paths=("/a.jpg",), frame_exif=(_exif_bytes("StackA"),))
    record_a = OutputRecord.create(frames[0], "A result", context=context_a)
    context_b = build_render_context(frames, frames[0], source_paths=("/b.jpg",), frame_exif=(_exif_bytes("StackB"),))
    assert context_b.source_exif != context_a.source_exif
    manager = OutputManager(_ExportWindow(tmp_path))
    path = tmp_path / "history-a.png"
    manager._write_record_pixels(
        record_a, str(path), _Labels(), None, None,
        {"labels": [], "scale": None, "watermark": None},
    )
    with Image.open(path) as written:
        assert written.getexif().get(271) == "StackA"


def _current_source_export_fixture(tmp_path, monkeypatch):
    import controllers.export_manager as export_manager
    from utils import watermark

    monkeypatch.setattr(export_manager.scalebar, "export_cfg", lambda *a, **k: None)
    monkeypatch.setattr(watermark, "export_cfg", lambda *a, **k: None)
    window = _ExportWindow(tmp_path)
    frames = [np.zeros((8, 8, 3), np.uint8), np.ones((8, 8, 3), np.uint8)]
    window.raw_images = frames
    window.image_source_exifs = (_exif_bytes("InputA"), _exif_bytes("InputB"))
    window.image_filenames = ["a0.tif", "a1.tif"]
    return window, frames, export_manager.ExportManager(window)


def test_aligned_and_source_exports_keep_frame_exif_and_icc_mapping(tmp_path, monkeypatch):
    import controllers.export_manager as export_manager
    from controllers.output_manager import OutputRecord

    images = [np.zeros((8, 8, 3), np.uint8), np.ones((8, 8, 3), np.uint8)]
    rec_aligned = OutputRecord.create(None, "aligned", kind="aligned")
    rec_aligned.annotations_baked = rec_aligned.watermark_baked = True
    rec_aligned.frame_exif = (_exif_bytes("FrameA0"), _exif_bytes("FrameA1"))
    rec_aligned.source_exif = rec_aligned.frame_exif[0]
    exporter0 = export_manager.ExportManager(_ExportWindow(tmp_path))
    exporter0._save_frames_as(
        images, ["a0.tif", "a1.tif"], "registered", label="A",
        baked=False, destination=str(tmp_path), extension="png", record=rec_aligned,
    )
    written = sorted((tmp_path / "A_aligned").glob("*.png"))
    assert [Image.open(p).getexif().get(271) for p in written] == ["FrameA0", "FrameA1"]

    window, frames, exporter = _current_source_export_fixture(tmp_path, monkeypatch)
    exporter._save_frames_as(
        frames, window.image_filenames, "input", label="InputTest",
        destination=str(tmp_path), extension="png",
    )
    assert [
        Image.open(p).getexif().get(271)
        for p in sorted((tmp_path / "InputTest_processed").glob("*.png"))
    ] == ["InputA", "InputB"]

    window.registered_source_indices = (1, 0)
    window.registration_results = [frames[1], frames[0]]
    exporter._save_frames_as(
        window.registration_results, window.image_filenames, "registered",
        label="RegTest", destination=str(tmp_path), extension="png",
    )
    assert [
        Image.open(p).getexif().get(271)
        for p in sorted((tmp_path / "RegTest_aligned").glob("*.png"))
    ] == ["InputB", "InputA"]

    window.image_icc_profiles = (b"profile-A", b"profile-B")
    seen = []
    monkeypatch.setattr(
        export_manager, "imwrite_auto",
        lambda path, image, params, **kwargs: seen.append(kwargs["icc_profile"]) or True,
    )
    exporter._save_frames_as(
        [frames[1], frames[0]], window.image_filenames, "registered",
        label="ICC", destination=str(tmp_path), extension="png",
    )
    assert seen == [b"profile-B", b"profile-A"]

    seen.clear()
    window.image_icc_profiles = (b"new-A", b"new-B")
    rec_hist = OutputRecord.create(None, "historical", kind="aligned")
    rec_hist.frame_icc_profiles = (b"old-A", b"old-B")
    rec_hist.annotations_baked = rec_hist.watermark_baked = True
    exporter._save_frames_as(
        frames, window.image_filenames, "registered", label="HistoryICC",
        destination=str(tmp_path), extension="png", record=rec_hist,
    )
    assert seen == [b"old-A", b"old-B"]


# ---------------------------------------------------------------------------
# 3. EXIF Orientation & Quarter-Turn Geometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("gray", [False, True])
def test_scaled_jpeg_eager_and_lazy_loaders_preserve_upright_geometry(tmp_path, orientation, gray):
    from core.image_loader import _decode_one_source

    path = str(tmp_path / "odd.jpg")
    pixels = _blocks(71, 97)
    _write_jpeg(path, orientation, pixels[..., 0] if gray else pixels)
    scale = 0.37
    full = decode_image(path)
    h, w = full.shape[:2]
    expected = cv2.resize(full, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    frame, = scan_source(path, scale=scale, header_only=True)
    actual = frame.full_resolution()
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)
    eager, = _decode_one_source(path, scale).pages
    np.testing.assert_array_equal(eager, actual)
    if gray:
        np.testing.assert_array_equal(
            decode_image(path, scale_factor=scale, preserve_grayscale=True), actual[..., 0],
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_portrait_jpeg_uses_registration_resizer_before_rotation(tmp_path, fallback):
    path = str(tmp_path / "portrait.jpg")
    _write_jpeg(path, 6, _blocks())
    frame, = scan_source(path, scale=0.5, header_only=True)
    calls = []

    class Resizer:
        def resize(self, image, target):
            calls.append((image.shape, target))
            return None if fallback else cv2.resize(image, target, interpolation=cv2.INTER_AREA)

    with source_area_resizer(Resizer()):
        actual = frame.full_resolution()
    assert calls == [((48, 72, 3), (36, 24))]
    np.testing.assert_array_equal(actual, decode_image(path, scale_factor=0.5))


def _numpy_orientation(image, orientation):
    transforms = {
        2: lambda a: a[:, ::-1],
        3: lambda a: np.rot90(a, 2),
        4: lambda a: a[::-1, :],
        5: lambda a: np.rot90(a[:, ::-1], 1),
        6: lambda a: np.rot90(a, -1),
        7: lambda a: np.rot90(a[::-1, :], 1),
        8: lambda a: np.rot90(a, 1),
    }
    return np.ascontiguousarray(transforms[orientation](image))


@pytest.mark.parametrize("orientation", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 1), (17, 23, 3), (17, 23, 4)])
def test_apply_orientation_value_matches_numpy_bit_exact(dtype, shape, orientation):
    rng = np.random.default_rng(1009)
    image = rng.integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype)
    actual = image_loader._apply_orientation_value(image, orientation)
    expected = _numpy_orientation(image, orientation)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("orientation", [2, 3, 5])
def test_apply_orientation_value_view_and_fallback_parity(orientation):
    rng = np.random.default_rng(1013)
    base = rng.integers(0, 65536, (40, 50, 3), dtype=np.uint16)
    view = base[::2, ::2]
    expected_view = _numpy_orientation(view, orientation)
    assert image_loader._apply_orientation_value(view, orientation).tobytes() == expected_view.tobytes()
    floats = np.ascontiguousarray(base.astype(np.float32))
    expected_float = _numpy_orientation(floats, orientation)
    assert image_loader._apply_orientation_value(floats, orientation).tobytes() == expected_float.tobytes()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_decode_image_applies_orientation_exactly_once(tmp_path, orientation):
    path = str(tmp_path / f"o{orientation}.jpg")
    _write_jpeg(path, orientation, _blocks())
    with Image.open(path) as im:
        expected = np.array(ImageOps.exif_transpose(im))
    got = decode_image(path)
    assert got is not None and got.shape == expected.shape
    diff = np.abs(got[:, :, ::-1].astype(np.int16) - expected.astype(np.int16))
    assert float(diff.mean()) <= 3.0, f"orientation {orientation} decoded wrong"


def test_export_neutralizes_orientation_tag_and_png_orientation_once(tmp_path):
    src = str(tmp_path / "portrait.jpg")
    _write_jpeg(src, 6, _blocks())
    upright = decode_image(src)
    with Image.open(src) as im:
        assert upright.shape == np.array(ImageOps.exif_transpose(im)).shape
    out = str(tmp_path / "export.png")
    assert image_utils.imwrite_auto(out, upright, exif=_read_exif_bytes(src))
    with Image.open(out) as im:
        assert im.getexif().get(274, 1) == 1
        assert np.array_equal(np.array(im.convert("RGB")), upright[:, :, ::-1])

    png_o6 = str(tmp_path / "o6.png")
    Image.fromarray(_blocks()).save(png_o6)
    with Image.open(png_o6) as im:
        ex = im.getexif()
        ex[274] = 6
        im.save(png_o6, exif=ex)
    with Image.open(png_o6) as im:
        expected = np.array(ImageOps.exif_transpose(im))
    got = decode_image(png_o6)
    assert got.shape == expected.shape and np.array_equal(got[:, :, ::-1], expected)


@pytest.mark.parametrize("turns", [1, -1])
@pytest.mark.parametrize("shape, dtype, contiguous", [
    ((5, 7), np.uint8, True), ((5, 7), np.uint16, True),
    ((5, 7, 3), np.uint8, True), ((5, 7, 4), np.uint16, True),
    ((5, 7, 1), np.uint8, False), ((5, 7, 2), np.uint8, False),
    ((5, 7, 3), np.float32, False), ((0, 7, 3), np.uint8, False),
])
def test_quarter_turn_matches_rot90(shape, dtype, contiguous, turns):
    image = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    turned = _quarter_turn(image, turns)
    assert turned.dtype == image.dtype
    np.testing.assert_array_equal(turned, np.rot90(image, turns))
    assert turned.flags.c_contiguous == (contiguous or not image.size)
    mirrored = image[:, ::-1]
    np.testing.assert_array_equal(_quarter_turn(mirrored, turns), np.rot90(mirrored, turns))
