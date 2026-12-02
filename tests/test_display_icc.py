"""Per-monitor profile selection, conversion precision, and preview ownership."""
from types import SimpleNamespace

import numpy as np
import pytest

from core import color_management as color
from core import display_profiles as displays
from utils import image_utils


@pytest.fixture
def monitor_profiles():
    codec = pytest.importorskip('imagecodecs')
    from tests.test_fusion_color import _p3

    return _p3(), codec.cms_profile('adobergb')


def test_two_monitors_use_distinct_cached_transforms(monkeypatch, monitor_profiles):
    codec = pytest.importorskip('imagecodecs')
    first, second = object(), object()
    profiles = dict(zip((first, second), monitor_profiles))
    queries = []

    def read_profile(screen):
        queries.append(screen)
        return profiles[screen]

    monkeypatch.setattr(displays, '_read_screen_profile', read_profile)
    monkeypatch.setattr(displays, '_profiles', {})
    window = SimpleNamespace(screen=lambda: first)
    source = image_utils.srgb_icc_profile()
    bgr = np.array([[[32, 192, 93], [180, 102, 130], [217, 86, 42]]], np.uint8)
    original = bgr.copy()
    color.clear_transform_cache()
    results = []
    for screen in (first, second, first):
        window.screen = lambda: screen
        target = displays.display_profile_for(window)
        assert target is profiles[screen]
        converted = color.convert_bgr_for_display(bgr, source, target)
        expected = codec.cms_transform(bgr, source, target, colorspace='bgr', outcolorspace='bgr')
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
    assert convert(bgr, display_profile=b'bad profile') is bgr
    expected = convert(bgr, srgb, target)
    assert not np.array_equal(expected, bgr)
    np.testing.assert_array_equal(convert(bgr, display_profile=target), expected)
    np.testing.assert_array_equal(convert(bgr, source, b'bad profile'), convert(bgr, source))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.float32])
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
    np.testing.assert_array_equal(converted[..., 3], image_utils.to_display_uint8(roi)[..., 3])
    np.testing.assert_array_equal(source, original)


def test_littlecms_fallback_preserves_16bit_alpha_and_strides(monitor_profiles):
    codec = pytest.importorskip('imagecodecs')
    source, target = monitor_profiles
    pixels = np.full((4, 6, 4), (10000, 16000, 40000, 83 * 257), np.uint16)[:, ::-2]
    direct = color._apply_cms_display_transform(pixels, source, target)
    expected = codec.cms_transform(np.ascontiguousarray(pixels), source, target,
                                   colorspace='bgra', outcolorspace='bgra', outdtype=np.uint8,
                                   flags=codec.CMS.FLAGS.COPY_ALPHA)
    assert direct.dtype == np.uint8
    np.testing.assert_array_equal(direct, expected)
    np.testing.assert_array_equal(direct[..., 3], 83)


def test_16bit_uses_original_samples_for_color_transform(monitor_profiles):
    # Record whether two colors that export to the same 8-bit code still
    # differ after color conversion at their original precision.
    source, target = monitor_profiles
    bgr = np.zeros((1, 65536, 3), np.uint16)
    bgr[..., 1] = 40000
    bgr[..., 2] = np.arange(65536, dtype=np.uint16)
    premapped = image_utils.to_display_uint8(bgr)
    converted = color.convert_bgr_for_display(bgr, source, target)
    rounded_first = color.convert_bgr_for_display(premapped, source, target)
    assert np.count_nonzero(converted != rounded_first) > 100


def test_native_zoom_uses_the_full_precision_profile_transform(monitor_profiles):
    from core.source_previews import render_source_region

    source, target = monitor_profiles
    pixels = np.random.default_rng(142).integers(0, 65536, (32, 53, 3), np.uint16)
    region, bounds = render_source_region(pixels, (5, 7, 39, 20), (39, 20),
                                          icc_profile=source, display_profile=target)
    crop = pixels[7:27, 5:44]
    expected = color.convert_bgr_for_display(crop, source, target)
    rounded_first = color.convert_bgr_for_display(image_utils.to_display_uint8(crop), source, target)
    assert bounds == (5, 7, 39, 20)
    np.testing.assert_array_equal(region, expected)
    assert np.any(region != rounded_first)


@pytest.mark.parametrize('channels', [3, 4])
def test_qpixmap_shares_the_converted_raster(qapp, monkeypatch, monitor_profiles, channels):
    from PyQt6.QtGui import QImage

    source, target = monitor_profiles
    value = (5000, 37000, 57000, 32000)[:channels]
    pixels = np.full((145, 17, channels), value, np.uint16)
    converted = color.convert_bgr_for_display(pixels, source, target)
    qimage = color._qimage_for_display_pixels(converted)
    if qimage is None:
        pytest.skip('Direct Qt ICC transform requires Qt 6.8 or newer')
    expected = image_utils.composite_transparent_for_display(converted) if channels == 4 else converted.copy()
    address = int(qimage.constBits())
    monkeypatch.setattr(color, 'convert_bgr_for_display', lambda *_: converted)

    pixmap = image_utils.cv2_to_pixmap(pixels, icc_profile=source, display_profile=target)
    assert not pixmap.isNull()
    result = pixmap.toImage()
    if qapp.platformName() == 'offscreen':
        assert int(result.constBits()) == address
    for y in (0, 127, 128, 144):
        assert result.pixelColor(0, y).getRgb()[:3] == tuple(expected[y, 0, ::-1])
    assert result.format() == QImage.Format.Format_RGB32
    np.testing.assert_array_equal(pixels, np.full_like(pixels, value))
    disabled = image_utils.cv2_to_pixmap(pixels, icc_profile=source, display_profile=target, apply_icc=False)
    reference = image_utils.cv2_to_pixmap(pixels)
    assert disabled.toImage() == reference.toImage()


def test_window_watcher_refreshes_once_per_effective_change(qapp, monkeypatch, monitor_profiles):
    from PyQt6.QtCore import QEvent
    from PyQt6.QtWidgets import QWidget

    monitor = [monitor_profiles[0]]
    calls = []
    monkeypatch.setattr(displays, '_read_screen_profile', lambda _: monitor[0])
    displays.invalidate_display_profiles()
    widget = QWidget()
    try:
        widget.show()
        qapp.processEvents()
        displays.watch_display_profile(widget, lambda: calls.append('old'))
        displays.watch_display_profile(widget, lambda: calls.append(displays.display_profile_for(widget)))
        monitor[0] = monitor_profiles[1]
        displays.invalidate_display_profiles()
        displays.invalidate_display_profiles()
        qapp.processEvents()
        assert calls == [monitor_profiles[1]]
        monitor[0] = monitor_profiles[0]
        displays._observer.poll_profiles()
        assert calls == [monitor_profiles[1], monitor_profiles[0]]
    finally:
        widget.close()
        widget.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        displays.invalidate_display_profiles()
        qapp.processEvents()


def test_observer_pauses_polling_when_inactive(qapp, monkeypatch, monitor_profiles):
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtWidgets import QWidget

    monkeypatch.setattr(displays, '_read_screen_profile', lambda _: monitor_profiles[0])
    displays.invalidate_display_profiles()
    widget = QWidget()
    try:
        widget.show()
        qapp.processEvents()
        displays.watch_display_profile(widget, lambda: None)
        observer = displays._observer
        observer.app_state_changed(Qt.ApplicationState.ApplicationActive)
        assert observer.poll.isActive()
        observer.app_state_changed(Qt.ApplicationState.ApplicationInactive)
        assert not observer.poll.isActive()
        observer.app_state_changed(Qt.ApplicationState.ApplicationActive)
        assert observer.poll.isActive()
    finally:
        widget.close()
        widget.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        displays.invalidate_display_profiles()
        qapp.processEvents()
