"""Coordinate/pixel regressions use tiny synthetic frames, never camera RAW files."""
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPixmap, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from widgets.magnifier_label import MAGNIFIER_MAX_SIZE, MAGNIFIER_MIN_SIZE, MagnifierLabel


def _solid_pixmap(w: int, h: int, color) -> QPixmap:
    pixmap = QPixmap(w, h)
    pixmap.fill(QColor(color))
    return pixmap


def coordinate_grid(width=317, height=193):
    image = QImage(width, height, QImage.Format.Format_RGB32)
    for y in range(height):
        for x in range(width):
            # Coordinates stay distinguishable after smooth resampling.
            image.setPixelColor(x, y, QColor(int(230 * x / width),
                                             int(230 * y / height),
                                             35 if (x // 19 + y // 19) % 2 else 170))
    return QPixmap.fromImage(image)


@pytest.fixture
def view(qapp):
    label = MagnifierLabel()
    label.resize(503, 347)
    label.show()
    yield label
    label.close()


def mouse(label, kind, pos, button=Qt.MouseButton.NoButton, *, buttons=None):
    if buttons is None:
        buttons = Qt.MouseButton.LeftButton if kind != QMouseEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton
    event = QMouseEvent(kind, pos, label.mapToGlobal(pos), button, buttons,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(label, event)


def wheel(label, pos, control=False, held=False, *, delta=120):
    event = QWheelEvent(pos, label.mapToGlobal(pos), QPoint(), QPoint(0, delta),
                        Qt.MouseButton.LeftButton if held else Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.ControlModifier if control else Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(label, event)
    return event


def pixel(pixmap, point):
    dpr = pixmap.devicePixelRatioF()
    return pixmap.toImage().pixelColor(round(point.x() * dpr), round(point.y() * dpr))


def assert_color(actual, expected, tolerance=5):
    for channel in ("red", "green", "blue"):
        assert abs(getattr(actual, channel)() - getattr(expected, channel)()) <= tolerance


def install_loupe(view, pixmap, key, request=None):
    request = request or view._region_requests['loupe']
    return view.set_source_region(pixmap, request[2], source_key=key, request=request)


@pytest.mark.parametrize("dpr", [1.0, 1.25, 2.0])
@pytest.mark.parametrize("zoom,pan", [(0.2, (0, 0)), (1.0, (13.25, -9.5)), (3.7, (-389.5, 186.25))])
def test_loupe_centre_matches_drawn_pixel_at_edges(view, qapp, dpr, zoom, pan):
    original = coordinate_grid()
    original.setDevicePixelRatio(dpr)
    view.set_display_pixmap(original)
    view._zoom_factor = zoom
    view._pan_offset = QPointF(*pan)
    view.devicePixelRatioF = lambda: dpr
    view.refresh_display()
    view.set_magnifier_settings(size=96, zoom=3)
    # A corner and off-centre points reproduce the former source-window clamp.
    for fraction in ((0.025, 0.04), (0.65, 0.7), (0.975, 0.95)):
        source_point = QPointF(original.width() * fraction[0], original.height() * fraction[1])
        pos = view._map_from_base(source_point)
        # Panning can put some points outside the viewport. Geometry must still
        # hold there; rendering comparisons apply to visible points only.
        view._magnifier_pos = pos
        sample, target = view._magnifier_rects()
        assert target.center().x() == pytest.approx(pos.x())
        assert target.center().y() == pytest.approx(pos.y())
        assert sample.center().x() == pytest.approx(source_point.x())
        assert sample.center().y() == pytest.approx(source_point.y())
        mapped = view._map_from_base(sample.center())
        assert mapped.x() == pytest.approx(pos.x())
        assert mapped.y() == pytest.approx(pos.y())
        if 2 <= pos.x() < view.width() - 2 and 2 <= pos.y() < view.height() - 2:
            view._magnifier_active = False
            before = view.grab()
            view._magnifier_active = True
            after = view.grab()
            # Red/green encode position. The blue checkerboard is averaged
            # by the reduced base image and resolved differently by the loupe.
            actual, expected = pixel(after, pos), pixel(before, pos)
            for channel in ("red", "green"):
                assert abs(getattr(actual, channel)() - getattr(expected, channel)()) <= 12
    view._magnifier_active = False


def test_wheel_rebuilds_composite_after_anchor_pan(view, qapp):
    view.set_display_pixmap(coordinate_grid())
    view._zoom_factor = 2.5
    view._pan_offset = QPointF(35.25, -19.5)
    view.refresh_display()
    pos = QPointF(211, 179)
    source_point = view._map_to_base(pos)
    before = pixel(view.pixmap(), pos)
    wheel(view, pos)
    assert view._map_to_base(pos).x() == pytest.approx(source_point.x())
    assert view._map_to_base(pos).y() == pytest.approx(source_point.y())
    # Test the actual cached pixels immediately, not only invertible formulas.
    assert_color(pixel(view.pixmap(), pos), before)


@pytest.mark.parametrize('dpr', [1.0, 1.25, 2.0])
def test_wheel_requests_native_detail_for_final_anchored_view(view, qapp, dpr):
    view.devicePixelRatioF = lambda: dpr
    preview = _solid_pixmap(100, 75, 'magenta')
    view.set_display_pixmap(preview, source_size=(4000, 3000), source_key='frame')
    view.zoom_view(True)
    view.zoom_view(True)
    previous = view._region_requests['view']
    requests = []
    view.sourceRegionRequested.connect(lambda key, request: requests.append((key, request)))

    pos = QPointF(419.25, 271.5)
    anchor = view._map_to_base(pos)
    wheel(view, pos)
    mapped = view._map_to_base(pos)
    assert (mapped.x(), mapped.y()) == pytest.approx((anchor.x(), anchor.y()))

    [(key, request)] = requests
    assert key == 'frame' and request[0] == 'view'
    origin = view._map_to_base(QPointF())
    end = view._map_to_base(QPointF(view.width(), view.height()))
    assert request[2] == pytest.approx((origin.x(), origin.y(),
                                       end.x() - origin.x(), end.y() - origin.y()))
    assert request[3] == (round(view.width() * dpr), round(view.height() * dpr))
    assert not view.set_source_region(preview, previous[2], source_key=key, request=previous)
    assert view.set_source_region(preview, request[2], source_key=key, request=request)


@pytest.mark.parametrize('finish, cursor', [
    ('idle', Qt.CursorShape.ClosedHandCursor),
    ('mouse', Qt.CursorShape.OpenHandCursor),
    ('space_then_mouse', Qt.CursorShape.ArrowCursor),
])
def test_pan_defers_view_regions_until_refinement(view, finish, cursor):
    preview = _solid_pixmap(100, 75, 'magenta')
    view.set_display_pixmap(preview, source_size=(4000, 3000), source_key='frame')
    view.zoom_view(True)
    requests = []
    view.sourceRegionRequested.connect(lambda key, request: requests.append((key, request)))

    start = QPointF(200, 150)
    end = QPointF(240, 180)
    view.set_space_pressed(True)
    mouse(view, QMouseEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton)
    mouse(view, QMouseEvent.Type.MouseMove, end)
    assert view.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    assert view._interactive_transform
    view.grab()
    assert not requests

    if finish == 'idle':
        view._refine_timer.timeout.emit()
    else:
        if finish == 'space_then_mouse':
            view.set_space_pressed(False)
            assert view.cursor().shape() == Qt.CursorShape.ClosedHandCursor
            assert view._interactive_transform and view._refine_timer.isActive()
            before = QPointF(view._pan_offset)
            delta = QPointF(15, 10)
            end += delta
            mouse(view, QMouseEvent.Type.MouseMove, end)
            assert view._pan_offset == before + delta
            view.grab()
            assert not requests
        mouse(view, QMouseEvent.Type.MouseButtonRelease, end, Qt.MouseButton.LeftButton)
    assert not view._interactive_transform
    assert not view._refine_timer.isActive()
    assert view.cursor().shape() == cursor
    view.grab()
    [(key, request)] = requests
    assert key == 'frame' and request[0] == 'view'
    _, x, y = view._get_layout_params()
    visible_origin = view._map_to_base(QPointF(max(0, x), max(0, y)))
    assert request[2][:2] == pytest.approx((visible_origin.x(), visible_origin.y()))

    if finish != 'idle':
        final_pan = QPointF(view._pan_offset)
        mouse(view, QMouseEvent.Type.MouseMove, end + QPointF(20, 15), buttons=Qt.MouseButton.NoButton)
        assert not view._is_panning and not view._interactive_transform
        assert view._pan_offset == final_pan
        view.grab()
        assert requests == [(key, request)]


def test_reset_view_finishes_wheel_refinement(view):
    view.set_display_pixmap(coordinate_grid())
    wheel(view, QPointF(200, 150))
    assert view._interactive_transform

    view.reset_view()

    assert not view._interactive_transform
    assert not view._refine_timer.isActive()
    assert view._zoom_factor == 1.0
    assert view._pan_offset == QPointF()


def test_leaving_roi_mode_clears_delete_hover_and_cursor(view):
    view.set_display_pixmap(coordinate_grid())
    view.roi_mode = True
    view.set_roi_rect(QRectF(80, 60, 80, 80))
    roi = view._roi_in_widget(view.get_roi_rect())
    delete_center = view._get_handle_rects(roi)['del'].center()
    mouse(view, QMouseEvent.Type.MouseMove, delete_center)
    assert view._hovering_handle == 'del'
    assert view.cursor().shape() == Qt.CursorShape.PointingHandCursor

    view.roi_mode = False

    assert view._hovering_handle is None
    assert view.cursor().shape() == Qt.CursorShape.ArrowCursor


def test_move_and_wheel_keep_cursor_as_loupe_centre(view, qapp):
    view.set_display_pixmap(coordinate_grid())
    start = QPointF(190, 140)
    finish = QPointF(340, 225)
    mouse(view, QMouseEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton)
    mouse(view, QMouseEvent.Type.MouseMove, finish)
    size, zoom = view._magnifier_size, view._magnifier_zoom
    wheel(view, finish, control=True, held=True)
    assert view._magnifier_size == pytest.approx(size * 1.1)
    assert view._magnifier_zoom == zoom
    wheel(view, finish, held=True)
    assert view._magnifier_zoom == pytest.approx(zoom * 1.2)
    sample, target = view._magnifier_rects()
    assert target.center() == finish
    assert view._map_from_base(sample.center()).x() == pytest.approx(finish.x())
    assert view._map_from_base(sample.center()).y() == pytest.approx(finish.y())
    mouse(view, QMouseEvent.Type.MouseButtonRelease, finish, Qt.MouseButton.LeftButton)


def test_lazy_original_pixels_and_stale_completion(view, qapp):
    preview = _solid_pixmap(106, 64, "magenta")
    requests = []
    view.sourceRegionRequested.connect(lambda key, request: requests.append((key, request)))
    # Simulated 100MP domain, with a rounded preview aspect and no large allocation.
    view.set_display_pixmap(preview, source_size=(12500, 7500), source_key=(1, 0))
    pos = QPointF(325, 217)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    assert requests[-1][0] == (1, 0)
    assert requests[-1][1][0] == 'loupe'
    before = (view._zoom_factor, QPointF(view._pan_offset), view._map_to_base(pos))
    original = _solid_pixmap(*view._region_requests['loupe'][3], "lime")
    original_request = view._region_requests['loupe']
    assert install_loupe(view, original, (1, 0))
    assert (view._zoom_factor, view._pan_offset, view._map_to_base(pos)) == before
    assert_color(pixel(view.grab(), pos), QColor("lime"))
    # A portrait frame arrives while the button remains held; old worker results
    # must never appear inside its loupe, including when returning to frame 0.
    portrait = _solid_pixmap(64, 106, "cyan")
    view.set_display_pixmap(portrait, source_size=(7500, 12500), source_key=(1, 1))
    assert requests[-1][0] == (1, 1)
    assert not install_loupe(view, original, (1, 0), original_request)
    assert view._source_pixmap is None
    sample, target = view._magnifier_rects()
    assert target.center() == pos
    assert view._map_from_base(sample.center()).x() == pytest.approx(pos.x())
    assert view._map_from_base(sample.center()).y() == pytest.approx(pos.y())
    portrait_full = _solid_pixmap(*view._region_requests['loupe'][3], "yellow")
    assert install_loupe(view, portrait_full, (1, 1))
    assert_color(pixel(view.grab(), pos), QColor("yellow"))
    view.set_display_pixmap(preview, source_size=(12500, 7500), source_key=(2, 0))
    latest_request = view._region_requests['loupe']
    assert not install_loupe(view, original, (1, 0), original_request)
    view.clear()
    assert not install_loupe(view, original, (2, 0), latest_request)


def test_styled_label_uses_widget_coordinates(view, qapp):
    view.setStyleSheet("border: 3px solid black; padding: 7px")
    view.set_display_pixmap(coordinate_grid())
    pos = QPointF(291, 209)
    expected = pixel(view.pixmap(), pos)
    assert_color(pixel(view.grab(), pos), expected)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    assert_color(pixel(view.grab(), pos), expected, tolerance=12)

def test_original_sampling_uses_metadata_scale_in_both_axes(view, qapp):
    original = coordinate_grid(500, 300)
    preview = _solid_pixmap(106, 64, "magenta")
    view.set_display_pixmap(preview, source_size=(12500, 7500), source_key="frame",
                            source_pixmap=original)
    scale = min(view.width() / 12500, view.height() / 7500)
    # Compute the displayed point independently of the widget's mapping helpers.
    fx, fy = .62, .73
    pos = QPointF((view.width() - 12500 * scale) / 2 + fx * 12500 * scale,
                  (view.height() - 7500 * scale) / 2 + fy * 7500 * scale)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    expected = original.toImage().pixelColor(round(fx * 500), round(fy * 300))
    assert_color(pixel(view.grab(), pos), expected)
    sample, _ = view._magnifier_rects()
    assert sample.center().x() == pytest.approx(fx * 12500)
    assert sample.center().y() == pytest.approx(fy * 7500)



@pytest.mark.parametrize('dpr', [1.0, 1.25, 2.0])
@pytest.mark.parametrize('source_size', [(10000, 10000), (48000, 32000), (8000, 24000)])
def test_large_source_reaches_native_pixels_with_anchored_pan_and_roi(view, qapp, source_size, dpr):
    view.devicePixelRatioF = lambda: dpr
    preview = _solid_pixmap(96, 64, 'gray')
    view.set_display_pixmap(preview, source_size=source_size, source_key=source_size)
    view._zoom_factor = 2
    view.refresh_display()
    pos = QPointF(291, 209)
    native = view._map_to_base(pos)
    view.set_roi_rect(QRectF(native.x() - 25, native.y() - 20, 50, 40))
    roi = view.get_roi_rect()
    for _ in range(100):
        wheel(view, pos)
    scale, _, _ = view._get_layout_params()
    assert scale * view.devicePixelRatioF() == pytest.approx(8)
    assert view._zoom_factor > 10
    assert view._map_to_base(pos).x() == pytest.approx(native.x())
    assert view._map_to_base(pos).y() == pytest.approx(native.y())
    assert view.get_roi_rect() == roi
    assert view._map_to_base(view._map_from_base(roi.topLeft())).x() == pytest.approx(roi.x())
    assert view.pixmap().width() <= round(view.width() * view.devicePixelRatioF())
    assert view.pixmap().height() <= round(view.height() * view.devicePixelRatioF())


@pytest.mark.parametrize('dpr', [1.0, 1.25, 2.0])
def test_large_loupe_starts_at_native_and_stale_regions_cannot_reappear(view, qapp, dpr):
    view.devicePixelRatioF = lambda: dpr
    preview = _solid_pixmap(100, 100, 'gray')
    view.set_display_pixmap(preview, source_size=(10000, 10000), source_key='large')
    pos = QPointF(250, 170)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    source, target = view._magnifier_rects()
    assert target.width() / source.width() * view.devicePixelRatioF() >= 1 - 1e-12
    assert view._magnifier_zoom > 10
    first = view._region_requests['loupe']
    tile = _solid_pixmap(32, 32, 'green')
    mouse(view, QMouseEvent.Type.MouseMove, QPointF(270, 190))
    assert not view.set_source_region(tile, first[2], source_key='large', request=first)
    for _ in range(60):
        wheel(view, QPointF(270, 190), held=True)
    source, target = view._magnifier_rects()
    assert target.width() / source.width() * view.devicePixelRatioF() == pytest.approx(16)
    zoom = view._magnifier_zoom
    wheel(view, QPointF(270, 190), control=True, held=True)
    assert view._magnifier_zoom == zoom
    source, target = view._magnifier_rects()
    assert target.width() / source.width() * view.devicePixelRatioF() == pytest.approx(16)


def test_pending_native_crop_keeps_useful_pixels_and_bounded_region_memory(view, qapp):
    preview = _solid_pixmap(100, 100, 'magenta')
    view.set_display_pixmap(preview, source_size=(10000, 10000), source_key='continuous')
    view.set_magnifier_settings(size=120)
    pos = QPointF(250, 180)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    # The thumbnail fills the loupe immediately until native detail arrives.
    assert_color(pixel(view.grab(), pos), QColor('magenta'))
    first = view._region_requests['loupe']
    native = _solid_pixmap(120, 120, 'lime')
    assert view.set_source_region(native, first[2], source_key='continuous', request=first)
    assert_color(pixel(view.grab(), pos), QColor('lime'))
    near = pos + QPointF(1, 1)
    mouse(view, QMouseEvent.Type.MouseMove, near)
    assert_color(pixel(view.grab(), near), QColor('lime'))
    # A distant crop returns to the thumbnail instead of showing stale detail.
    far = QPointF(390, 270)
    mouse(view, QMouseEvent.Type.MouseMove, far)
    assert_color(pixel(view.grab(), far), QColor('magenta'))
    assert not view.set_source_region(native, first[2], source_key='continuous', request=first)
    for step in range(40):
        mouse(view, QMouseEvent.Type.MouseMove, QPointF(250 + step, 180))
    assert set(view._source_regions) <= {'view', 'loupe'}
    assert len(view._region_requests) <= 2
    assert view._source_pixmap is None
    view.set_source_region_failed('earlier generation')
    assert not view._source_region_failed
    view.set_source_region_failed('continuous')
    assert view._source_region_failed
    assert_color(pixel(view.grab(), QPointF(289, 180)), QColor('magenta'))
    view.clear()
    assert not view._source_regions and not view._region_requests


def test_user_loupe_zoom_survives_release_and_reopen(view, qapp):
    view.set_display_pixmap(_solid_pixmap(100, 100, 'gray'), source_size=(10000, 10000), source_key='zoom-memory')
    pos = QPointF(250, 180)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    original = view._magnifier_zoom
    for _ in range(4):
        wheel(view, pos, held=True, delta=-120)
    chosen = view._magnifier_zoom
    assert chosen < original
    mouse(view, QMouseEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton)
    mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
    assert view._magnifier_zoom == chosen
    assert view._magnifier_active
    assert view._magnifier_rects()[1].center() == pos
    mouse(view, QMouseEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton)


@pytest.mark.parametrize('adjust_zoom', [False, True])
def test_loupe_restores_zoom_after_a_tighter_view_limit(view, tmp_path, monkeypatch, adjust_zoom):
    from PyQt6.QtCore import QSettings

    from utils import settings_store

    settings = QSettings(str(tmp_path / 'loupe.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, '_settings_singleton', settings)
    settings_store.bind_magnifier_settings(view, 'source')
    key = 'ui/source_magnifier_zoom'
    view.devicePixelRatioF = lambda: 2.0
    width = 10000 if adjust_zoom else 20000
    preview = _solid_pixmap(100, 80, 'gray')
    view.set_display_pixmap(preview, source_size=(width, width * 4 // 5), source_key='large')
    pos = QPointF(view.rect().center())

    def start():
        mouse(view, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
        return sampled_zoom()

    def sampled_zoom():
        sample, target = view._magnifier_rects()
        return target.width() / (sample.width() * view._get_layout_params()[0])

    def stop():
        mouse(view, QMouseEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton)

    chosen = start()
    assert not settings.contains(key)
    if adjust_zoom:
        for _ in range(10):
            wheel(view, pos, held=True)
        chosen = float(settings.value(key))
    assert chosen > 16.0
    stop()

    view.zoom_to_actual_pixels()
    assert start() == pytest.approx(16.0)
    wheel(view, pos, held=True)
    assert sampled_zoom() == pytest.approx(16.0)
    assert settings.value(key) == (chosen if adjust_zoom else None)
    stop()

    view.zoom_to_fit()
    assert start() == pytest.approx(chosen)
    stop()

    view.zoom_to_actual_pixels()
    assert start() == pytest.approx(16.0)
    wheel(view, pos, held=True, delta=-120)
    assert sampled_zoom() == pytest.approx(16.0 / 1.2)
    assert float(settings.value(key)) == pytest.approx(16.0 / 1.2)
    stop()
    view.zoom_to_fit()
    assert start() == pytest.approx(16.0 / 1.2)
    stop()


def test_workspace_loupes_restore_independent_choices(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings

    from main import OpenFocus
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    from utils import settings_store

    def measure(label, size_steps=0, zoom_steps=0):
        label.set_display_pixmap(pixmap)
        pos = QPointF(label.rect().center())
        mouse(label, QMouseEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton)
        for _ in range(size_steps):
            wheel(label, pos, control=True, held=True)
        for _ in range(zoom_steps):
            wheel(label, pos, held=True)
        sample, target = label._magnifier_rects()
        scale = label._get_layout_params()[0]
        mouse(label, QMouseEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton)
        return target.width(), target.width() / (sample.width() * scale)

    pixmap = _solid_pixmap(320, 240, 'gray')
    first = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        source = measure(first.lbl_source_img, size_steps=1, zoom_steps=2)
        result = measure(first.lbl_result_img, size_steps=2, zoom_steps=1)
        assert source != result
        settings = settings_store.get_settings()
        settings.sync()
        profile = settings.fileName()
    finally:
        _destroy_main_window(qapp, first)

    monkeypatch.setattr(settings_store, '_settings_singleton', QSettings(profile, QSettings.Format.IniFormat))
    reopened = OpenFocus()
    try:
        reopened.show()
        qapp.processEvents()
        assert measure(reopened.lbl_source_img) == pytest.approx(source)
        assert measure(reopened.lbl_result_img) == pytest.approx(result)
    finally:
        _destroy_main_window(qapp, reopened)


@pytest.fixture
def magnifier_pair(qapp):
    result = []
    for _ in range(2):
        label = MagnifierLabel()
        label.resize(600, 600)
        label.set_display_pixmap(_solid_pixmap(600, 600, Qt.GlobalColor.blue))
        label.show()
        result.append(label)
    qapp.processEvents()
    yield result
    for label in result:
        label.close()


def _hold_loupe(label):
    QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=QPoint(300, 300))
    assert label._magnifier_active


def _release_loupe(label):
    QTest.mouseRelease(label, Qt.MouseButton.LeftButton, pos=QPoint(300, 300))
    assert not label._magnifier_active


def test_resize_preserves_zoom_and_each_label_remembers_its_size(magnifier_pair):
    source, output = magnifier_pair
    center = QPointF(300, 300)
    _hold_loupe(source)
    original_size = source._magnifier_size
    original_zoom = source._magnifier_zoom
    assert wheel(source, center, control=True, held=True, delta=-60).isAccepted()
    assert 0 < source._magnifier_size < original_size
    assert source._magnifier_zoom == original_zoom
    assert source._magnifier_pos == center
    smaller_size = source._magnifier_size
    wheel(source, center, control=True, held=True, delta=60)
    assert source._magnifier_size == pytest.approx(original_size)
    wheel(source, center, control=True, held=True, delta=-120)
    resized = source._magnifier_size
    assert resized < smaller_size
    wheel(source, center, held=True, delta=120)
    assert source._magnifier_size == resized
    assert source._magnifier_zoom == pytest.approx(original_zoom * 1.2)
    _release_loupe(source)

    _hold_loupe(output)
    assert output._magnifier_size == original_size
    assert output._magnifier_zoom == original_zoom
    wheel(output, center, control=True, held=True, delta=120)
    assert output._magnifier_size > original_size
    _release_loupe(output)
    _hold_loupe(source)
    assert source._magnifier_size == resized
    assert source._magnifier_zoom == pytest.approx(original_zoom * 1.2)
    _release_loupe(source)


def test_resize_has_finite_bounds_and_inactive_control_wheel_zooms_view(magnifier_pair):
    label = magnifier_pair[0]
    center = QPointF(300, 300)
    _hold_loupe(label)
    zoom = label._magnifier_zoom
    for _ in range(100):
        wheel(label, center, control=True, held=True, delta=-120)
    assert label._magnifier_size == MAGNIFIER_MIN_SIZE
    wheel(label, center, control=True, held=True, delta=120)
    assert label._magnifier_size > MAGNIFIER_MIN_SIZE
    for _ in range(100):
        wheel(label, center, control=True, held=True, delta=120)
    assert label._magnifier_size == MAGNIFIER_MAX_SIZE
    assert label._magnifier_zoom == zoom
    _release_loupe(label)
    size = label._magnifier_size
    view_zoom = label._zoom_factor
    wheel(label, center, control=True, held=False, delta=120)
    assert label._zoom_factor > view_zoom
    assert label._magnifier_size == size
    assert label._magnifier_zoom == zoom
