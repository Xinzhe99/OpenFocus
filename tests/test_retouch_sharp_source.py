"""The left side of the retouch window shows the selected photo in full resolution after a quick preview."""
import dataclasses

import cv2
import numpy as np
import pytest

from core.render_context import build_render_context
from core.source_frames import scan_source
from tests.test_retouch import _close_dlg, _dialog, _wait_until

HEIGHT, WIDTH = 1500, 2400


@pytest.fixture
def window(qapp, tmp_path, request):
    from controllers.output_manager import OutputRecord
    images = [np.random.default_rng(seed).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8) for seed in range(3)]
    frames = []
    for index, image in enumerate(images):
        cv2.imwrite(str(tmp_path / f'{index}.png'), image)
        frames += scan_source(str(tmp_path / f'{index}.png'))
    if getattr(request, 'param', None) == 'no previews':
        frames = [dataclasses.replace(frame, preview=None) for frame in frames]
    result = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    record = OutputRecord.create(result, 'demo.png', context=build_render_context(frames, result, algorithm='test'))
    dialog, _published = _dialog(qapp, record=record)
    dialog.images = images
    yield dialog
    from PyQt6 import sip
    if not sip.isdeleted(dialog):
        _close_dlg(dialog)
    qapp.processEvents()


def _enlarge(window):
    window.view.scale, window.view.fit = 1.0, False
    window._update_views()


def _sharp(window):
    return window._source_display.shape[:2] == (HEIGHT, WIDTH)


def _settled(window):
    _wait_until(lambda: window._source_ready and window._sharp_worker is None and not window._sharp_timer.isActive(),
                'The photo did not finish loading')


def test_enlarged_photo_is_shown_in_full_resolution(window):
    from PyQt6.QtTest import QTest
    _wait_until(lambda: window._source_ready, 'The preview did not load')
    window.view.scale, window.view.fit = 0.2, False
    window._sharp_timer.stop()
    window._drop_sharp_source()
    _settled(window)
    if not _sharp(window):
        window._update_views()
        QTest.qWait(300)
        assert not _sharp(window)               # the preview is enough for a small view
    _enlarge(window)
    _wait_until(lambda: _sharp(window), 'The photo stayed a preview')
    np.testing.assert_array_equal(window._source_display, window.images[0])
    assert window._has_current_source() and not window.lbl_source_header.text().endswith('…')
    assert window.canvas_image('source')[1:3] == (WIDTH, HEIGHT)


def test_browsing_loads_only_the_photo_that_stays_selected(window, monkeypatch):
    _enlarge(window)
    _wait_until(lambda: _sharp(window), 'The photo stayed a preview')
    loaded, publish = [], window._sharp_source_finished
    monkeypatch.setattr(window, '_sharp_source_finished', lambda worker: (loaded.append(worker.index), publish(worker)))
    window._select_frame(1)
    assert not _sharp(window)
    window._select_frame(2)
    _wait_until(lambda: _sharp(window), 'The photo stayed a preview')
    np.testing.assert_array_equal(window._source_display, window.images[2])
    assert loaded == [2]
    window._select_frame(0)                     # was shown before, so it is there at once
    _wait_until(lambda: window._source_ready, 'The photo did not come back')
    assert _sharp(window) and loaded == [2]


@pytest.mark.parametrize('window', ['no previews'], indirect=True)
def test_strip_loads_the_pictures_that_are_missing(window):
    """A stack that is rendered right after loading has no previews yet."""
    strip = window._filmstrip_delegate
    assert window.doc.source_previews[1] is None and window.doc.source_previews[2] is None
    _wait_until(lambda: all(row in strip._icons and not strip._icons[row][0].isNull() for row in range(3)),
                'The strip stayed blank')
    for row, image in enumerate(window.images):
        shown = strip._icons[row][0].pixmap(112, 112).toImage().scaled(1, 1).pixelColor(0, 0)
        assert abs(shown.green() - image[..., 1].mean()) < 40
    window.frame_list.viewport().repaint()
    _wait_until(lambda: strip._worker is None and not strip._timer.isActive(), 'The strip kept loading')
    assert window.doc.frame_index == 0


@pytest.mark.parametrize('window', ['no previews'], indirect=True)
def test_strip_goes_on_after_a_long_scroll(window, monkeypatch):
    """Photos that were scrolled past while another one loaded once filled the queue for good."""
    from types import SimpleNamespace
    strip = window._filmstrip_delegate

    def loaded():
        return strip._worker is None and all(row in strip._icons and strip._icons[row][2] for row in (1, 2))

    _wait_until(loaded, 'The strip did not load')
    monkeypatch.setattr(strip, '_BATCH_SIZE', 2, raising=False)
    slow = SimpleNamespace(requestInterruption=lambda: None)
    strip._worker, strip._wanted = slow, {1, 2}
    for row in (1, 2):
        strip.invalidate(row)
    with monkeypatch.context() as patch:
        patch.setattr(strip, 'sender', lambda: slow, raising=False)
        strip._load_finished()
    _wait_until(loaded, 'The strip stayed blank')


def test_photo_can_be_painted_from_before_and_after_it_is_sharp(window):
    _wait_until(lambda: window._source_ready, 'The preview did not load')
    window._set_tool('source')
    _enlarge(window)
    assert window.begin_stroke(700, 600)
    _wait_until(lambda: _sharp(window), 'The photo stayed a preview')
    assert window.stroke_to(720, 600) is not False
    window.end_stroke()
    np.testing.assert_array_equal(window.doc.working[600, 700], window.images[0][600, 700])


def test_unreadable_photo_keeps_its_preview(window, monkeypatch):
    from utils.retouch import RetouchDocument

    def broken(*_args):
        raise OSError('gone')
    _settled(window)
    monkeypatch.setattr(RetouchDocument, 'resolve_source_frame', staticmethod(broken))
    window._select_frame(1)
    _wait_until(lambda: window._source_ready, 'The preview did not load')
    _enlarge(window)
    _wait_until(lambda: bool(window._sharp_failed), 'The error was not noticed')
    _settled(window)
    window._update_views()
    assert not window._sharp_timer.isActive() and window._source_display is not None and window._has_current_source()


def test_closing_stops_the_loading(window):
    _wait_until(lambda: window._source_ready, 'The preview did not load')
    window.view.scale = 1.0
    window._sharp_timer.stop()
    if window._sharp_worker is None and not _sharp(window):
        window._load_sharp_source()
    worker = window._sharp_worker
    _close_dlg(window)
    if worker is not None:
        assert worker.wait(5000)
