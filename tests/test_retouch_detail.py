"""Detail Brush: adds only the detail that the result lacks, and picks and waits for its photo."""
import dataclasses
import threading

import cv2
import numpy as np
import pytest

from core.render_context import SourceFrame, build_render_context
from tests.test_retouch import _close_dlg, _dialog, _wait_until
from utils import _retouch_detail as detail
from utils.retouch import RetouchDocument

HEIGHT, WIDTH = 200, 260
PLACE = (130, 100)


def _pattern(seed):
    grain = np.random.default_rng(seed).normal(size=(HEIGHT, WIDTH)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 1.0) - cv2.GaussianBlur(grain, (0, 0), 3.0)
    return grain / grain.std()


def _photos(dtype=np.uint8, channels=3, contrast=18.):
    """A blurry result with one sharp corner, and photos of which 2 and 3 show the detail everywhere."""
    color = np.float32([90, 110, 130])[:channels] if channels == 3 else np.float32([110])
    shape = _pattern(5)[..., None] * np.float32(contrast)
    sharp = color + shape
    haze = 0.6 * sharp + 0.4 * 200
    blurry = np.broadcast_to(color, sharp.shape).copy()
    result = blurry.copy()
    result[:60, :60] = sharp[:60, :60]
    scale = 257 if dtype == np.uint16 else 1

    def pixels(image):
        out = np.clip(np.rint(image * scale), 0, 255 * scale).astype(dtype)
        return out[..., 0] if channels == 1 else out
    return pixels(result), [pixels(image) for image in (blurry, blurry, haze, haze, blurry)], pixels(sharp)


def _document(result, photos, **kwargs):
    context = build_render_context(photos, result, algorithm='test')
    doc = RetouchDocument(result, context, **kwargs)
    doc.set_tool('detail')
    doc.set_brush(60, 1.0, 1.0)
    return doc


def _paint(doc, frame, *points):
    doc.set_frame(frame)
    assert doc.begin_stroke(*points[0])
    for point in points[1:]:
        doc.stroke_to(*point)
    return doc.end_stroke()


def _fine(image, area=np.s_[85:115, 115:145]):
    image = np.float32(image)
    return (image - cv2.GaussianBlur(image, (0, 0), 3))[area]


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [1, 3])
def test_adds_missing_detail_and_keeps_color(dtype, channels):
    result, photos, sharp = _photos(dtype, channels)
    doc = _document(result, photos)
    assert _paint(doc, 2, PLACE) == 'committed'
    assert doc.working.dtype == dtype
    unit = 257. if dtype == np.uint16 else 1.
    share = (_fine(doc.working) * _fine(sharp)).sum() / np.square(_fine(sharp)).sum()
    assert 0.6 < share < 1.2                               # the photo's haze had left 0.6 of it
    area = np.s_[80:120, 110:150]
    shift = np.float32(doc.working[area]).mean((0, 1)) - np.float32(result[area]).mean((0, 1))
    assert np.abs(shift).max() < 1.5 * unit                # the photo itself is about 36 levels brighter
    outside = np.ones(result.shape[:2], bool)
    outside[65:136, 95:166] = False
    np.testing.assert_array_equal(doc.working[outside], result[outside])
    assert doc.undo()
    np.testing.assert_array_equal(doc.working, result)


def test_painting_twice_does_not_double_detail():
    result, photos, sharp = _photos()
    doc = _document(result, photos)
    _paint(doc, 2, PLACE)
    once = np.square(_fine(doc.working)).mean()
    for _ in range(4):
        _paint(doc, 2, PLACE, (134, 102), PLACE)
    assert np.square(_fine(doc.working)).mean() < 1.3 * once


def test_sharp_places_noise_and_blurry_photos_change_nothing():
    result, photos, _sharp = _photos()
    doc = _document(result, photos)
    assert _paint(doc, 2, (25, 25)) == 'empty'
    assert _paint(doc, 0, PLACE) == 'empty'
    noisy = [np.clip(np.float32(photos[0]) + 2 * _pattern(index)[..., None], 0, 255).astype(np.uint8)
             for index in range(5)]
    doc = _document(result, noisy)
    _paint(doc, 2, PLACE)
    assert np.abs(np.int32(doc.working) - result).mean() < 0.05   # its neighbors do not show the same
    assert doc.find_detail(*PLACE) is None


def test_strength_scales_the_detail_and_is_limited():
    result, photos, _sharp = _photos()
    energy = []
    for strength in (50, 100, 200):
        doc = _document(result, photos)
        assert doc.set_detail_strength(strength)
        _paint(doc, 2, PLACE)
        energy.append(np.square(_fine(doc.working)).mean())
    assert energy[0] < energy[1] < energy[2]
    doc.set_detail_strength(10000)
    assert doc.detail_strength == detail.STRENGTH_RANGE[1]


def test_result_does_not_depend_on_tiles_or_kept_areas():
    result, photos, _sharp = _photos()
    whole = detail.with_detail(*(np.float32(image) for image in (result, photos[2])), 1., detail.coarsest(HEIGHT, WIDTH),
                               neighbors=[np.float32(photos[1]), np.float32(photos[3])])
    doc = _document(result, photos)
    source = detail.DetailSource(doc, 2, 100, None)
    area = np.s_[100:180, 100:200]                         # crosses tile borders
    np.testing.assert_allclose(source[area], whole[area], atol=0.02)
    detail.load_photo(doc, *PLACE, 2)
    assert set(doc.photo_areas._kept) == {1, 2, 3}
    np.testing.assert_array_equal(detail.DetailSource(doc, 2, 100, None)[area], source[area])


def test_finds_whether_detail_is_missing():
    result, photos, sharp = _photos()
    doc = _document(result, photos)
    found, step = doc.find_detail(*PLACE)
    assert found in (2, 3) and step == 2                   # only OpenFocus B has a first step
    assert doc.find_detail(*PLACE, lambda: True) is None
    assert _document(result, photos[:2]).find_detail(*PLACE) is None
    assert _document(sharp, photos).find_detail(*PLACE) is None
    blurry, *_rest = photos
    assert _document(result, [blurry, photos[2], photos[2], blurry, blurry]).find_detail(*PLACE)[0] in (1, 2)


@pytest.mark.parametrize('chosen', [0, 1])
def test_camera_linear_photos_are_judged_as_they_look(chosen):
    """Dark places have small values there, so their detail once looked too faint to count."""
    from utils._linear_tones import LinearTones
    from utils.linear_dng import LinearDNGMetadata
    metadata = LinearDNGMetadata(color_matrix=((0.9, -0.2, -0.1), (-0.4, 1.2, 0.2), (0., 0.2, 0.6)),
                                 as_shot_neutral=(0.5, 1., 0.7))
    tones, (result, photos, _sharp) = LinearTones(metadata), _photos(contrast=6.)
    dark = [np.clip(image * np.float32(.4), 0, 255) for image in (result, *photos)]
    seen = _document(*(lambda first, *rest: (first, rest))(*(np.rint(image * 257).astype(np.uint16) for image in dark)))
    result, *photos = (np.rint(tones.stored(image) * 257).astype(np.uint16) for image in dark)
    np.testing.assert_allclose(tones.shown(result), dark[0], atol=.2)
    context = build_render_context(photos, result, algorithm='test')
    plain, linear = (RetouchDocument(result, context_) for context_ in (
        context, dataclasses.replace(context, linear_dng_metadata=metadata)))
    for doc in (plain, linear):
        doc.set_tool('detail')
        doc.set_brush(60, 1., 1.)
    assert plain.find_detail(*PLACE) is None
    found, step = linear.find_detail(*PLACE)
    assert found in (2, 3) and (found, step) == seen.find_detail(*PLACE)
    for doc in (linear, seen):
        doc.detail_step = chosen * step
        _paint(doc, found, PLACE)
    assert _fine(seen.working / 257).std() > .5
    np.testing.assert_allclose(tones.shown(linear.working), seen.working / 257, atol=.3)
    np.testing.assert_array_equal(linear.working[:, 200:], result[:, 200:])
    np.testing.assert_array_equal(linear.working[:60, :60], result[:60, :60])


def test_kept_areas_follow_the_free_memory(monkeypatch):
    result, photos, _sharp = _photos()
    monkeypatch.setattr(detail, '_free_memory', lambda: 0)
    monkeypatch.setattr(detail, '_KEPT_BYTES', (5 * 3 * 170 ** 2, 1 << 30))
    doc = _document(result, photos)
    assert detail._readers(doc) == 2
    detail.load_photo(doc, *PLACE, 2)
    assert len(doc.photo_areas._kept) == 3 and all(pixels.shape[:2] == (170, 170) for _top, _left, pixels in doc.photo_areas._kept.values())


def test_offset_photos_and_invalid_borders():
    result, photos, _sharp = _photos()
    frames = [SourceFrame(str(index), f'{index}.png', photo[20:, 30:], offset_x=30, offset_y=20) for index, photo in enumerate(photos)]
    whole, shifted = _document(result, photos), _document(result, photos)
    shifted.frames = frames
    assert shifted.find_detail(*PLACE) == whole.find_detail(*PLACE)
    assert _paint(whole, 2, PLACE) == _paint(shifted, 2, PLACE) == 'committed'
    np.testing.assert_array_equal(shifted.working, whole.working)
    assert not shifted.source_valid_at(5, 5)
    shifted.detail_step = 2
    assert shifted.source_valid_at(5, 5)                   # other photos may reach there


def test_source_offset_belongs_to_the_source_brush_only():
    result, photos, _sharp = _photos()
    plain, moved = _document(result, photos), _document(result, photos)
    moved.set_source_offset(40, -30)
    _paint(plain, 2, PLACE)
    _paint(moved, 2, PLACE)
    np.testing.assert_array_equal(moved.working, plain.working)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_saved_session_replays_detail_strokes(tmp_path, dtype):
    result, photos, _sharp = _photos(dtype)
    doc = _document(result, photos)
    doc.initialize_checkpoint()
    doc.set_detail_strength(150)
    _paint(doc, 2, PLACE, (150, 110))
    doc.detail_step = 2
    _paint(doc, 3, (160, 120))
    path = tmp_path / 'session.json'
    doc.save_checkpoint(path)
    again = _document(result, photos)
    again.initialize_checkpoint()
    again.load_checkpoint(path)
    np.testing.assert_array_equal(again.working, doc.working)


# The window ------------------------------------------------------------------------------------------


@pytest.fixture
def window(qapp):
    from controllers.output_manager import OutputRecord
    result, photos, _sharp = _photos()
    record = OutputRecord.create(result, 'demo.png', context=build_render_context(photos, result, algorithm='test'))
    dialog, _published = _dialog(qapp, record=record)
    dialog._set_tool('detail')
    dialog.num_diameter.setValue(60)
    dialog._on_brush_changed()
    yield dialog
    from PyQt6 import sip
    if not sip.isdeleted(dialog):
        _close_dlg(dialog)
    qapp.processEvents()


@pytest.fixture
def held_search(window, monkeypatch):
    """Keeps the search from finishing until the returned event is set."""
    release, search = threading.Event(), window.doc.find_detail

    def held(*args):
        release.wait(10)
        return search(*args)
    monkeypatch.setattr(window.doc, 'find_detail', held)
    yield release
    release.set()


def _idle(window):
    _wait_until(lambda: window._waiting_stroke is None and window._detail_worker is None, 'The stroke did not start')


def test_key_button_and_options(window, qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    window._set_tool('source')
    assert not window.detail_options_box.isVisibleTo(window)
    window.result_canvas.setFocus()
    QTest.keyClick(window.result_canvas, Qt.Key.Key_D)
    assert window.doc.tool == 'detail' and window.rb_detail.isChecked()
    assert window.detail_options_box.isVisibleTo(window) and not window.source_options_box.isVisibleTo(window)
    window.num_detail_strength.setValue(150)
    window._on_detail_strength_changed(150)
    assert window.doc.detail_strength == 150 and '150' in window.num_detail_strength._label.text()


def test_stroke_waits_for_its_photo_and_loses_no_points(window, held_search):
    from locales import trans
    before = window.doc.working.copy()
    assert window.begin_stroke(*PLACE)
    window.stroke_to(150, 110)
    window.end_stroke()
    window.stroke_to(10, 190)                              # after the button was released
    np.testing.assert_array_equal(window.doc.working, before)
    assert not window.begin_stroke(60, 60) and not window._can_apply()
    held_search.set()
    _idle(window)
    assert window.doc.frame_index in (2, 3) and window.doc.undo_usage()[0] == 1 and not window.doc.stroke_active
    assert window._notice == trans.t('retouch_detail_more').format(i=window.doc.frame_index + 1, n=5)
    changed = np.argwhere((window.doc.working != before).any(2))
    assert changed[:, 1].max() > 165 and changed[:, 0].max() < 150


def test_stroke_goes_on_when_the_photo_arrives_while_painting(window):
    assert window.begin_stroke(*PLACE)
    _idle(window)
    assert window.doc.stroke_active
    window.stroke_to(170, 110)
    window.end_stroke()
    assert not window.doc.stroke_active and window.doc.undo_usage()[0] == 1


@pytest.mark.parametrize('cancel', ['tool', 'undo', 'escape', 'frame', 'automatic', 'close'])
def test_waiting_stroke_is_dropped(window, held_search, qapp, cancel):
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtGui import QKeyEvent
    from PyQt6.QtTest import QTest
    before, doc = window.doc.working.copy(), window.doc
    assert window.begin_stroke(*PLACE)
    {'tool': lambda: window._set_tool('restore'), 'undo': window._undo,
     'escape': lambda: window._handle_key(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)),
     'frame': lambda: window._select_frame(4), 'automatic': lambda: window.chk_detail_auto.setChecked(False),
     'close': lambda: _close_dlg(window)}[cancel]()
    assert window._waiting_stroke is None and window._detail_worker is None
    held_search.set()
    QTest.qWait(100)
    np.testing.assert_array_equal(doc.working, before)
    assert cancel == 'close' or not window._closing


def test_the_brush_stays_as_it_is_while_a_stroke_waits(window, held_search):
    """Looking at the result before retouching once dropped the stroke, and another size painted what was not ready."""
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtGui import QKeyEvent
    from PyQt6.QtTest import QTest
    assert window.begin_stroke(*PLACE)
    window.end_stroke()
    assert not any(widget.isEnabled() for widget in (window.num_diameter, window.num_hardness, window.num_opacity,
                                                     window.num_detail_strength, window.btn_before))
    window.result_canvas.setFocus()
    for key in (Qt.Key.Key_Tab, Qt.Key.Key_Alt):
        if window._canvas_focused():
            assert window._handle_key(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))
        window._press_preview('before' if key == Qt.Key.Key_Tab else 'source')
        assert window.preview_mode is None
    size = window.doc.diameter
    window._bump_diameter(2.)
    assert window.doc.diameter == size == window.num_diameter.value()
    held_search.set()
    _idle(window)
    QTest.qWait(10)
    assert window.doc.undo_usage()[0] == 1 and window.num_diameter.isEnabled() and window.btn_before.isEnabled()
    window._press_preview('before')
    assert window.preview_mode == 'before'
    window._release_preview('before')


def test_no_photo_with_more_detail_starts_no_stroke(window, monkeypatch):
    from locales import trans
    monkeypatch.setattr(window.doc, 'find_detail', lambda *_: None)
    window.result_canvas._drawing = True
    assert window.begin_stroke(25, 25)
    _idle(window)
    assert not window.doc.is_dirty and not window.doc.stroke_active and not window.result_canvas._drawing
    assert window._notice.startswith(trans.t('retouch_detail_none')) and '(B)' in window._notice


def test_selected_photo_is_used_without_the_automatic_choice(window):
    from locales import trans
    window.chk_detail_auto.setChecked(False)
    window._select_frame(3)
    assert window.begin_stroke(*PLACE)
    window.end_stroke()
    _idle(window)
    assert window.doc.frame_index == 3 and window.doc.undo_usage()[0] == 1
    window._select_frame(0)
    assert window.begin_stroke(200, 150)
    window.end_stroke()
    _idle(window)
    assert window.doc.undo_usage()[0] == 1 and window._notice == trans.t('retouch_detail_empty')


def test_failed_search_reports_and_recovers(window, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: shown.append(args[-1]))
    monkeypatch.setattr(window.doc, 'find_detail', lambda *_: (_ for _ in ()).throw(OSError('photo is gone')))
    assert window.begin_stroke(*PLACE)
    _idle(window)
    assert shown == ['photo is gone'] and not window.doc.stroke_active and window._action_blocked() is False


def test_waiting_message_fits_its_pill(window):
    from PyQt6.QtGui import QFontMetrics
    canvas = window.result_canvas
    for message in ('Finding the best photo…', 'Finding the best photo… ' * 20):
        canvas.flash_hud(message)
        font, text, _width, _height = canvas._hud_layout()
        rect = canvas.hud_rect()
        assert rect.width() >= QFontMetrics(font).horizontalAdvance(text) + 22 and rect.right() < canvas.width()
    assert text.endswith('…') and len(text) < len(message)
