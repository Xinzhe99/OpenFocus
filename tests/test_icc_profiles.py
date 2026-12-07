"""Color profiles belong to the pixels that produced each exported result."""
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageCms
import pytest
import tifffile

from core.image_loader import ImageStackLoader, common_icc_profile, stack_icc_profile
from utils.image_utils import imwrite_auto


@pytest.fixture
def rgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _flip_profile(profile: bytes, offset: int = -1, patch: bytes | None = None) -> bytes:
    buf = bytearray(profile)
    if patch is None:
        buf[offset] ^= 1
    else:
        buf[offset : offset + len(patch)] = patch
    return bytes(buf)


@pytest.mark.parametrize("extension", [".png", ".tif"])
@pytest.mark.parametrize("channels", [3, 4])
def test_16bit_export_keeps_pixels_exif_and_icc(tmp_path, rgb_profile, extension, channels):
    image = np.random.default_rng(3).integers(0, 65536, (17, 23, channels), dtype=np.uint16)
    if channels == 4 and extension == ".tif":
        image[:, :, 3] = np.iinfo(np.uint16).max
    exif = Image.Exif()
    exif[271] = "Camera"
    path = tmp_path / f"结果{extension}"
    assert imwrite_auto(str(path), image, exif=exif.tobytes(), icc_profile=rgb_profile)
    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), image)
    with Image.open(path) as saved:
        assert saved.info.get("icc_profile") == rgb_profile
        assert saved.getexif()[271] == "Camera"


@pytest.mark.parametrize("extension", [".png", ".tif", ".jpg", ".webp"])
def test_8bit_formats_keep_the_profile(tmp_path, rgb_profile, extension):
    image = np.full((16, 18, 3), (20, 90, 160), dtype=np.uint8)
    path = tmp_path / f"out{extension}"
    assert imwrite_auto(str(path), image, exif=b"", icc_profile=rgb_profile)
    with Image.open(path) as saved:
        assert saved.info.get("icc_profile") == rgb_profile
    if extension in (".png", ".tif", ".webp"):
        np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), image)


def test_loader_does_not_attribute_mixed_or_previous_profiles(tmp_path, rgb_profile):
    tagged, mixed = tmp_path / "tagged", tmp_path / "mixed"
    for folder, profiles in ((tagged, [rgb_profile, rgb_profile]), (mixed, [rgb_profile, None])):
        folder.mkdir()
        for index, profile in enumerate(profiles):
            Image.fromarray(np.full((12, 15, 3), 50 + index * 50, np.uint8)).save(
                folder / f"{index}.png", **({"icc_profile": profile} if profile else {}),
            )
    loader = ImageStackLoader()
    assert loader.load_from_folder(str(tagged), thread_count=1)[0]
    assert loader.source_icc_profile == rgb_profile
    assert loader.load_from_folder(str(mixed), thread_count=1)[0]
    assert loader.source_icc_profile == b""
    assert common_icc_profile([str(mixed / "0.png"), str(mixed / "1.png")]) == b""


def test_invalid_rgb_profile_is_not_propagated(tmp_path):
    invalid = bytearray(128)
    invalid[:4] = (128).to_bytes(4, "big")
    invalid[16:20], invalid[36:40] = b"RGB ", b"acsp"
    path = tmp_path / "invalid.png"
    Image.new("RGB", (12, 12)).save(path, icc_profile=bytes(invalid))
    assert common_icc_profile([str(path)]) == b""


def test_conversion_uses_valid_profile_of_each_tiff_page(tmp_path, rgb_profile, monkeypatch):
    from core import batch_converter
    from core.image_loader import _read_icc_profile

    second_profile = _flip_profile(rgb_profile, 48, b"TEST")
    invalid_profile = _flip_profile(rgb_profile, 36, b"bad!")
    source = tmp_path / "pages.tif"
    with tifffile.TiffWriter(source) as tif:
        for index, profile in enumerate((rgb_profile, second_profile, invalid_profile, None)):
            tags = [(34675, "B", len(profile), profile, False)] if profile else []
            tif.write(np.full((16, 16, 3), 40 + 40 * index, np.uint8), photometric="rgb", extratags=tags)

    assert common_icc_profile([str(source)]) == b""
    monkeypatch.setattr(batch_converter, "available_memory_bytes", lambda: 8 * 1024**3)
    for index, expected in enumerate((rgb_profile, second_profile, b"", b"")):
        assert _read_icc_profile(str(source), page=index) == expected
        output = batch_converter.convert_one(str(source), str(tmp_path), ".png", index, 4)
        with Image.open(output) as image:
            assert image.info.get("icc_profile", b"") == expected
            assert np.asarray(image).min() == 40 + 40 * index


def test_historical_and_linear_raw_output_profiles(qapp, tmp_path, rgb_profile):
    from controllers.label_manager import LabelManager
    from controllers.output_manager import OutputManager, OutputRecord
    from core.render_context import build_render_context
    from utils.image_utils import srgb_icc_profile
    from utils.linear_dng import LinearDNGMetadata, develop_linear

    image = np.full((12, 15, 3), 120, np.uint8)
    context = build_render_context([image], image, icc_profile=rgb_profile)
    window = SimpleNamespace(
        scale_bar_enabled=False,
        image_loader=SimpleNamespace(source_icc_profile=b"different"),
        export_manager=SimpleNamespace(_safe_export_path=lambda path: path),
    )
    old_path = tmp_path / "old.png"
    OutputManager(window)._write_record(OutputRecord.create(image, "old", context=context), str(old_path), LabelManager(window))
    with Image.open(old_path) as saved:
        assert saved.info.get("icc_profile") == rgb_profile

    raw = np.full((12, 15, 3), (6000, 12000, 24000), np.uint16)
    metadata = LinearDNGMetadata(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (1.0, 1.0, 1.0), "Camera", "Model")
    lin_ctx = build_render_context([raw], raw, linear_dng_metadata=metadata)
    lin_path = tmp_path / "developed.tif"
    OutputManager(window)._write_record(OutputRecord.create(raw, "linear", context=lin_ctx), str(lin_path), LabelManager(window))
    with Image.open(lin_path) as saved:
        assert saved.info.get("icc_profile") == srgb_icc_profile()
    actual = cv2.imdecode(np.fromfile(lin_path, np.uint8), cv2.IMREAD_UNCHANGED)
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, develop_linear(raw, metadata))


def test_multipage_16bit_tiff_embeds_profile_on_every_page(tmp_path, rgb_profile):
    from utils.image_utils import imwrite_multi_tiff

    pages = [
        np.full((8, 12, 3), (1000, 5000, 30000), np.uint16),
        np.full((8, 12, 3), (1500, 9000, 40000), np.uint16),
    ]
    path = tmp_path / "pages-色彩.tif"
    assert imwrite_multi_tiff(str(path), pages, icc_profile=rgb_profile)
    with tifffile.TiffFile(path) as tif:
        assert len(tif.pages) == 2
        for page, expected in zip(tif.pages, pages):
            assert page.tags[34675].value == rgb_profile
            np.testing.assert_array_equal(page.asarray(), expected[..., ::-1])


@pytest.mark.parametrize("second", ["same", "different", "missing"])
def test_multipage_tiff_requires_matching_profile_on_every_page(tmp_path, rgb_profile, second):
    path = tmp_path / "pages.tif"
    profiles = (rgb_profile, {"same": rgb_profile, "different": _flip_profile(rgb_profile), "missing": b""}[second])
    with tifffile.TiffWriter(path) as writer:
        for profile in profiles:
            tags = [(34675, "B", len(profile), profile, False)] if profile else []
            writer.write(np.zeros((12, 12, 3), np.uint8), photometric="rgb", extratags=tags)
    assert common_icc_profile([str(path)]) == (rgb_profile if second == "same" else b"")


def test_video_clears_previous_profile_and_metadata(tmp_path, rgb_profile, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.touch()
    frame = np.zeros((8, 8, 3), np.uint8)

    class Capture:
        def __init__(self, _path):
            self.frames = iter([frame])

        def isOpened(self):
            return True

        def get(self, _prop):
            return 1

        def read(self):
            image = next(self.frames, None)
            return image is not None, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    loader = ImageStackLoader()
    loader.source_icc_profile = rgb_profile
    loader.source_icc_profiles = (rgb_profile,)
    loader.source_exif = b"old"
    assert loader.load_from_video(str(path))[0]
    assert loader.source_icc_profile == b"" and loader.source_icc_profiles == (b"",) and loader.source_exif == b""


def test_append_profiles_follow_frames_and_exclusions(qapp, tmp_path, rgb_profile):
    from controllers.source_manager import SourceManager
    from tests.test_gui_units import _source_window

    other = _flip_profile(rgb_profile)
    window = _source_window([])
    window.raw_images, window.image_filenames, window.image_source_paths, window.image_icc_profiles = [], [], [], []
    window.image_loader = ImageStackLoader()
    manager = SourceManager(window)
    for index, profile in enumerate((rgb_profile, rgb_profile, other, None)):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (12, 12)).save(path, **({"icc_profile": profile} if profile else {}))
        ok, _, images, names = window.image_loader.load_from_filepaths([str(path)], thread_count=1)
        assert ok
        manager._load_source = (None, None, [str(path)])
        manager._apply_load_options(manager._build_load_options(images, names, 1.0), append=index > 0)
        assert stack_icc_profile(window) == (rgb_profile if index < 2 else b"")
    assert stack_icc_profile(window, [0, 1]) == rgb_profile
    assert stack_icc_profile(window, [0, 2]) == b""
    assert stack_icc_profile(window, [0, 3]) == b""


def test_project_frame_order_uses_cached_source_profiles(qapp, tmp_path, rgb_profile):
    from controllers.source_manager import SourceManager
    from tests.test_gui_units import _source_window
    from utils.project_file import _prepare_project_load

    paths = [tmp_path / "a.png", tmp_path / "b.png"]
    for path in paths:
        Image.new("RGB", (12, 12)).save(path, icc_profile=rgb_profile)
    window = _source_window([])
    window.raw_images, window.image_filenames = [], []
    window.image_loader = ImageStackLoader()
    ok, _, images, names = window.image_loader.load_from_filepaths([str(p) for p in paths], thread_count=1)
    assert ok
    manager = SourceManager(window)
    manager._load_source = (None, None, [str(p) for p in paths])
    options = manager._build_load_options(images, names, 1.0)
    state = {"sources": [str(p) for p in paths], "frame_order": [{"source": 1, "name": names[1]}, {"source": 0, "name": names[0]}]}
    manager._apply_load_options(_prepare_project_load(window, state, options))
    assert window.image_source_paths == [str(paths[1]), str(paths[0])]
    assert stack_icc_profile(window) == rgb_profile


def test_apng_first_frame_profile_never_decodes_animation(tmp_path, rgb_profile, monkeypatch):
    from PIL import PngImagePlugin

    path = tmp_path / "animation.png"
    Image.new("RGB", (8, 6), "red").save(
        path, save_all=True, append_images=[Image.new("RGB", (8, 6), "blue")], duration=100, icc_profile=rgb_profile,
    )
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", lambda *_: pytest.fail("decoded animation pixels"))
    assert common_icc_profile([str(path)]) == rgb_profile


def test_loader_snapshots_physical_tiff_page_metadata(tmp_path, rgb_profile):
    other = _flip_profile(rgb_profile)
    path = tmp_path / "metadata-pages.tif"
    with tifffile.TiffWriter(path) as writer:
        for index, profile in enumerate((rgb_profile, b"", other)):
            tags = [(271, "s", 0, f"Camera{index}", False)]
            if profile:
                tags.append((34675, "B", len(profile), profile, False))
            writer.write(
                np.full((4, 6, 3), 20 + index, np.uint8),
                photometric="rgb",
                subfiletype=1 if index == 1 else 0,
                extratags=tags,
            )
    loader = ImageStackLoader()
    ok, _, frames, _ = loader.load_from_filepaths([str(path)], thread_count=1)
    assert ok and [frame.page for frame in frames] == [0, 2]
    assert loader.source_icc_profiles == (rgb_profile, other) and loader.source_icc_profile == b""
    names = []
    for data in loader.source_exifs:
        exif = Image.Exif()
        exif.load(data)
        names.append(exif.get(271))
    assert names == ["Camera0", "Camera2"]
    window = SimpleNamespace(raw_images=frames, image_icc_profiles=list(loader.source_icc_profiles))
    assert stack_icc_profile(window, [0]) == rgb_profile
    assert stack_icc_profile(window, [1]) == other
    assert stack_icc_profile(window, [0, 1]) == b""
