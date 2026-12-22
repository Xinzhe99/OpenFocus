"""Display color management, ICC transforms, pixmap conversion, magnifier repaint, and wipe cache."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QWidget

from core import color_management as color
from ui import display_profiles as displays
from utils import image_utils
from utils.image_utils import to_display_uint8
from ui.qt_image_utils import cv2_to_pixmap


@pytest.fixture
def monitor_profiles():
    codec = pytest.importorskip("imagecodecs")
    from tests.test_fusion_color import _p3

    return _p3(), codec.cms_profile("adobergb")


@contextmanager
def _shown_widget(qapp, widget):
    widget.show()
    qapp.processEvents()
    try:
        yield widget
    finally:
        widget.close()
        widget.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        displays.invalidate_display_profiles()
        qapp.processEvents()


def _rgb_array(pixmap) -> np.ndarray:
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = image.bits()
    ptr.setsize(image.sizeInBytes())
    return np.frombuffer(ptr, np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4,
    )[:, :image.width(), :3].copy()


# ---------------------------------------------------------------------------
# 1. Per-Monitor ICC Profiles & Color Transforms
# ---------------------------------------------------------------------------

def test_two_monitors_use_distinct_cached_transforms(monkeypatch, monitor_profiles):
    codec = pytest.importorskip("imagecodecs")
    first, second = object(), object()
    profiles = dict(zip((first, second), monitor_profiles))
    queries = []

    def read_profile(screen):
        queries.append(screen)
        return profiles[screen]

    monkeypatch.setattr(displays, "_read_screen_profile", read_profile)
    monkeypatch.setattr(displays, "_profiles", {})
    window = SimpleNamespace(screen=lambda: first)
    source = image_utils.srgb_icc_profile()
    bgr = np.array([[[32, 192, 93], [180, 102, 130], [217, 86, 42]]], np.uint8)
    original = bgr.copy()
    color.clear_transform_cache()
    results = []
    for screen in (first, second, first):
        window.screen = lambda s=screen: s
        target = displays.display_profile_for(window)
        assert target is profiles[screen]
        converted = color.convert_bgr_for_display(bgr, source, target)
        expected = codec.cms_transform(bgr, source, target, colorspace="bgr", outcolorspace="bgr")
        np.testing.assert_allclose(converted, expected, atol=2)
        results.append(converted)
    assert queries == [first, second]
    assert color._display_transform.cache_info().hits == 1
    assert not np.array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])
    np.testing.assert_array_equal(bgr, original)


def test_bypass_and_untagged_source(monitor_profiles):
    target, source = monitor_profiles
    bgr = np.array([[[9, 155, 72], [201, 93, 51]]], np.uint8)
    srgb = image_utils.srgb_icc_profile()
    convert = color.convert_bgr_for_display
    assert convert(bgr, source, target, enabled=False) is bgr
    assert convert(bgr) is bgr
    assert convert(bgr, display_profile=srgb) is bgr
    assert convert(bgr, target, bytes(bytearray(target))) is bgr
    assert convert(bgr, display_profile=b"bad profile") is bgr
    expected = convert(bgr, srgb, target)
    assert not np.array_equal(expected, bgr)
    np.testing.assert_array_equal(convert(bgr, display_profile=target), expected)
    np.testing.assert_array_equal(convert(bgr, source, b"bad profile"), convert(bgr, source))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_convert_alpha_and_roi_without_mutating_source(monitor_profiles, dtype):
    source = np.array([[[170, 53, 37, 0], [30, 64, 130, 83], [50, 170, 220, 200]]], np.uint8)
    if dtype == np.uint16:
        source = source.astype(dtype) * 257
    elif dtype == np.float32:
        source = source.astype(dtype) / 255
    roi = source[:, ::-1]
    roi.setflags(write=False)
    original = source.copy()
    converted = color.convert_bgr_for_display(roi, *monitor_profiles)
    assert converted.dtype == np.uint8
    np.testing.assert_array_equal(converted[..., 3], to_display_uint8(roi)[..., 3])
    np.testing.assert_array_equal(source, original)


def test_littlecms_fallback_and_full_precision_16bit_transforms(monitor_profiles):
    from core.source_previews import render_source_region

    codec = pytest.importorskip("imagecodecs")
    source, target = monitor_profiles
    pixels = np.full((4, 6, 4), (10000, 16000, 40000, 83 * 257), np.uint16)[:, ::-2]
    direct = color._apply_cms_display_transform(pixels, source, target)
    expected = codec.cms_transform(
        np.ascontiguousarray(pixels), source, target,
        colorspace="bgra", outcolorspace="bgra", outdtype=np.uint8,
        flags=codec.CMS.FLAGS.COPY_ALPHA,
    )
    assert direct.dtype == np.uint8
    np.testing.assert_array_equal(direct, expected)
    np.testing.assert_array_equal(direct[..., 3], 83)

    bgr16 = np.zeros((1, 65536, 3), np.uint16)
    bgr16[..., 1] = 40000
    bgr16[..., 2] = np.arange(65536, dtype=np.uint16)
    assert np.count_nonzero(
        color.convert_bgr_for_display(bgr16, source, target)
        != color.convert_bgr_for_display(to_display_uint8(bgr16), source, target)
    ) > 100

    region_src = np.random.default_rng(142).integers(0, 65536, (32, 53, 3), np.uint16)
    region, bounds = render_source_region(
        region_src, (5, 7, 39, 20), (39, 20), icc_profile=source, display_profile=target,
    )
    crop = region_src[7:27, 5:44]
    assert bounds == (5, 7, 39, 20)
    np.testing.assert_array_equal(region, color.convert_bgr_for_display(crop, source, target))
    assert np.any(region != color.convert_bgr_for_display(to_display_uint8(crop), source, target))


@pytest.mark.parametrize("channels", [3, 4])
def test_qpixmap_shares_the_converted_raster(qapp, monkeypatch, monitor_profiles, channels):
    source, target = monitor_profiles
    value = (5000, 37000, 57000, 32000)[:channels]
    pixels = np.full((145, 17, channels), value, np.uint16)
    converted = color.convert_bgr_for_display(pixels, source, target)
    qimage = color._qimage_for_display_pixels(converted)
    if qimage is None:
        pytest.skip("Direct Qt ICC transform requires Qt 6.8 or newer")
    expected = image_utils.composite_transparent_for_display(converted) if channels == 4 else converted.copy()
    address = int(qimage.constBits())
    monkeypatch.setattr(color, "convert_bgr_for_display", lambda *_: converted)

    pixmap = cv2_to_pixmap(pixels, icc_profile=source, display_profile=target)
    assert not pixmap.isNull()
    result = pixmap.toImage()
    if qapp.platformName() == "offscreen":
        assert int(result.constBits()) == address
    for y in (0, 127, 128, 144):
        assert result.pixelColor(0, y).getRgb()[:3] == tuple(expected[y, 0, ::-1])
    assert result.format() == QImage.Format.Format_RGB32
    np.testing.assert_array_equal(pixels, np.full_like(pixels, value))
    disabled = cv2_to_pixmap(pixels, icc_profile=source, display_profile=target, apply_icc=False)
    assert disabled.toImage() == cv2_to_pixmap(pixels).toImage()


def test_window_watcher_and_inactive_observer_polling(qapp, monkeypatch, monitor_profiles):
    monitor = [monitor_profiles[0]]
    calls = []
    monkeypatch.setattr(displays, "_read_screen_profile", lambda _: monitor[0])
    displays.invalidate_display_profiles()
    with _shown_widget(qapp, QWidget()) as widget:
        displays.watch_display_profile(widget, lambda: calls.append("old"))
        displays.watch_display_profile(widget, lambda: calls.append(displays.display_profile_for(widget)))
        monitor[0] = monitor_profiles[1]
        displays.invalidate_display_profiles()
        displays.invalidate_display_profiles()
        qapp.processEvents()
        assert calls == [monitor_profiles[1]]
        monitor[0] = monitor_profiles[0]
        displays._observer.poll_profiles()
        assert calls == [monitor_profiles[1], monitor_profiles[0]]

        observer = displays._observer
        observer.app_state_changed(Qt.ApplicationState.ApplicationActive)
        assert observer.poll.isActive()
        observer.app_state_changed(Qt.ApplicationState.ApplicationInactive)
        assert not observer.poll.isActive()
        observer.app_state_changed(Qt.ApplicationState.ApplicationActive)
        assert observer.poll.isActive()


# ---------------------------------------------------------------------------
# 2. Display Conversion, Magnifier Repaint, Wipe Cache & Panel Hints
# ---------------------------------------------------------------------------

class TestBitDepthToPixmap:
    def test_bgr_grayscale_and_uint8_nocopy(self, qapp):
        bgr = np.zeros((4, 5, 3), np.uint8)
        bgr[..., 0] = 200
        bgr[..., 2] = 30
        got = _rgb_array(cv2_to_pixmap(bgr))
        assert got.shape[:2] == (4, 5) and tuple(got[0, 0]) == (30, 0, 200)

        gray = np.full((3, 4), 120, np.uint8)
        got_gray = _rgb_array(cv2_to_pixmap(gray))
        assert got_gray.shape[:2] == (3, 4) and tuple(got_gray[0, 0]) == (120, 120, 120)

        img = np.zeros((8, 8, 3), np.uint8)
        assert to_display_uint8(img) is img
        flat = np.array([0, 257, 65535], np.uint16)
        assert to_display_uint8(flat).shape == flat.shape

    @pytest.mark.parametrize("value,expected", [(0, 0), (257, 1), (32768, 128), (65535, 255)])
    def test_uint16_is_scaled_not_truncated(self, qapp, value, expected):
        pixmap = cv2_to_pixmap(np.full((2, 3, 3), value, np.uint16))
        assert tuple(_rgb_array(pixmap)[0, 0]) == (expected,) * 3


class TestMagnifierRepaintsAfterResize:
    def test_composite_matches_the_label_and_zoom_survives_resize(self, qapp):
        from widgets.magnifier_label import MagnifierLabel

        label = MagnifierLabel()
        label.resize(600, 400)
        pixmap = cv2_to_pixmap(np.random.RandomState(0).randint(0, 255, (300, 400, 3), dtype=np.uint8))
        label.set_display_pixmap(pixmap)
        with _shown_widget(qapp, label):
            for size in ((481, 321), (641, 461), (601, 401)):
                label.resize(*size)
                qapp.processEvents()
                composite = label.pixmap()
                assert composite is not None and not composite.isNull()
                ratio = label.devicePixelRatioF()
                assert composite.devicePixelRatioF() == pytest.approx(ratio)
                assert (composite.width(), composite.height()) == tuple(round(d * ratio) for d in size)
                assert _rgb_array(composite).std() > 1.0

            label._zoom_factor = 2.5
            label._cached_scaled_pixmap = None
            label._composite_key = None
            label._update_scaled_pixmap()
            label.resize(560, 390)
            qapp.processEvents()
            assert label._zoom_factor == 2.5


class TestWipePixmapCache:
    """The A/B wipe caches one pixmap per side across slider steps."""

    pytestmark = pytest.mark.usefixtures("qapp")

    def _window(self):
        from controllers.label_manager import LabelManager
        from main import OpenFocus
        from utils.label_model import Label

        window = SimpleNamespace(
            fusion_results=[],
            output_manager=SimpleNamespace(record_for_image=lambda _i: None, record_for_item=lambda _i: None),
            output_list=SimpleNamespace(currentItem=lambda: None),
            _bgr_to_pixmap=cv2_to_pixmap,
        )
        window._wipe_right_shows_registration = lambda: True
        window.label_manager = LabelManager(window)
        window.caption = Label.from_dict({
            "target": "registered", "format": "A", "enabled": False,
            "x_location": 5, "y_location": 20, "font_size": 12,
        })
        window.label_manager.labels.add(window.caption)
        window._wipe_pixmap = lambda kind, index, image: OpenFocus._wipe_pixmap(window, kind, index, image)
        return window

    def test_cached_pixmap_tracks_frame_labels_and_side(self):
        window = self._window()
        image = np.full((40, 60, 3), 80, np.uint8)
        assert np.all(_rgb_array(window._wipe_pixmap("right", 0, image)) == 80)
        other = np.full((40, 60, 3), 200, np.uint8)
        assert tuple(_rgb_array(window._wipe_pixmap("right", 0, other))[0, 0]) == (200, 200, 200)

        unlabeled = _rgb_array(window._wipe_pixmap("right", 0, image)).copy()
        window.caption.enabled = True
        labeled = _rgb_array(window._wipe_pixmap("right", 0, image))
        assert not np.array_equal(unlabeled, labeled)
        assert tuple(_rgb_array(window._wipe_pixmap("left", 0, image))[0, 0]) == (80, 80, 80)

        window.caption.enabled = False
        assert np.array_equal(unlabeled, _rgb_array(window._wipe_pixmap("right", 0, image)))

    def test_independent_aligned_history_keeps_its_watermark_and_baked_state(self):
        from utils import watermark

        window = self._window()
        window.caption.enabled = True
        first_pixels = np.full((160, 240, 3), 80, np.uint8)
        first_cfg = watermark.normalize_config({"text": "OWNER", "size_percent": 10})
        second_cfg = watermark.normalize_config({"text": "BAKED", "size_percent": 10})
        second_pixels = watermark.burn(np.full_like(first_pixels, 150), second_cfg)
        records = [
            SimpleNamespace(
                kind="aligned", aligned_frames=(pixels,), output_id=str(index),
                annotations_baked=baked, watermark_baked=baked,
                watermark_initialized=True, watermark_config=config.to_dict(),
                scale_bar_initialized=True, scale_bar_config=None, linear_dng_metadata=None,
            )
            for index, (pixels, config, baked) in enumerate(
                ((first_pixels, first_cfg, False), (second_pixels, second_cfg, True)),
            )
        ]
        selected = [0]
        window.output_manager.record_for_item = lambda _item: records[selected[0]]
        window.output_manager.record_for_row = lambda row: records[row]
        window.output_list.count = lambda: len(records)
        expected = _rgb_array(window._wipe_pixmap("right", 0, first_pixels))
        assert not np.array_equal(expected, _rgb_array(cv2_to_pixmap(first_pixels)))
        selected[0] = 1
        window._wipe_pix_cache.clear()
        np.testing.assert_array_equal(_rgb_array(window._wipe_pixmap("right", 0, first_pixels)), expected)
        np.testing.assert_array_equal(
            _rgb_array(window._wipe_pixmap("right", 0, second_pixels)),
            _rgb_array(cv2_to_pixmap(second_pixels)),
        )


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_empty_source_and_result_hints_have_the_same_color(qapp, theme):
    from ui.image_panels import _panel_qss, create_result_panel, create_source_panel

    source = create_source_panel()
    result = create_result_panel()
    try:
        for panel in (source, result):
            panel.widget.setStyleSheet(_panel_qss(theme))
            panel.widget.show()
        qapp.processEvents()
        assert source.image_label.palette().color(source.image_label.foregroundRole()) == (
            result.image_label.palette().color(result.image_label.foregroundRole())
        )
    finally:
        for panel in (source, result):
            panel.widget.close()
            panel.widget.deleteLater()
        qapp.processEvents()
