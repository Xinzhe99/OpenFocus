"""The source canvas keeps its last image while frames load, and RAW previews keep one look."""
import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from core import raw_preview_match, source_frames
from core.raw_look import finish_raw_look, raw_look_profile
from core.raw_preview_match import RawPreviewMatch, fit_raw_preview_match
from core.source_frames import SourceFrame
from locales import trans
from tests.test_control_channel import control_window as control_window
from tests.test_sharpness_previews import preview_workers as preview_workers

SHAPE = (48, 64, 3)


def _scene(seed):
    small = np.random.default_rng(seed).integers(20, 200, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, SHAPE[1::-1], interpolation=cv2.INTER_LINEAR)


def _developed(camera):
    """A darker, more saturated look than the camera's own preview."""
    pixels = camera.astype(np.float32) / 255
    gray = pixels.mean(axis=2, keepdims=True)
    return np.clip((gray + (pixels - gray) * 1.3) * .8 * 255 + .5, 0, 255).astype(np.uint8)


def _frame(path, preview, *, embedded=False):
    return SourceFrame(path, 0, SHAPE, np.dtype(np.uint8), preview, (), preview_is_display=embedded,
                       _preview_is_embedded=embedded)


def _load(window, frames):
    window.raw_images = list(frames)
    window.image_filenames = [frame.path for frame in frames]
    assert window.transform_manager.reload_image_stack()


def _finish(worker, frame, preview=None):
    if preview is not None:
        object.__setattr__(frame, "preview", preview)
    worker.ready.emit(worker.request, worker.indices[0], id(frame), np.zeros((30, 40, 3), np.uint8))
    worker.finished.emit()


def _shown(window):
    image = window.lbl_source_img._base_pixmap.toImage()
    return np.array([[image.pixelColor(x, y).getRgb()[2::-1] for x in range(0, 64, 9)] for y in range(0, 48, 9)], int)


def test_unready_frame_keeps_last_image_zoom_and_pan(control_window, preview_workers):
    window, label = control_window, control_window.lbl_source_img
    frames = [_frame("a.jpg", _scene(1)), _frame("b.jpg", None)]
    _load(window, frames)
    label.set_view_zoom(2.0)
    availability = []
    label.displayPixmapChanged.connect(availability.append)

    window.file_list.setCurrentRow(1)
    assert window.current_display_index == 1 and window.lbl_stack_info.text() == "2 / 2"
    assert label.source_key()[1] == id(frames[0]) and label.text() == ""

    # The bulk worker started by the load retires first, then the selected frame gets its own.
    preview_workers[-1].finished.emit()
    _finish(preview_workers[-1], frames[1], _scene(2))
    assert label.source_key()[1] == id(frames[1])
    np.testing.assert_allclose(_shown(window), _scene(2)[::9, ::9], atol=1)
    assert label.view_zoom_state()[0] == 2.0
    assert availability == [True]


def test_failed_frame_does_not_leave_another_photo_on_the_canvas(control_window, preview_workers):
    window = control_window
    _load(window, [_frame("a.jpg", _scene(1)), _frame("b.jpg", None)])
    window.file_list.setCurrentRow(1)
    preview_workers[-1].finished.emit()
    selected = preview_workers[-1]
    assert selected.indices == (1,)
    selected.failed.emit(selected.request, "unreadable")
    assert not window.lbl_source_img._has_pixmap()
    assert window.lbl_source_img.text() == trans.t("msg_display_source_failed_text")


def test_releasing_a_scrub_loads_the_frame_behind_a_held_image(control_window, preview_workers):
    window = control_window
    frames = [_frame("a.jpg", _scene(1)), _frame("b.jpg", None)]
    _load(window, frames)
    window.stack_slider.setSliderDown(True)
    window.stack_slider.setValue(1)
    assert window.lbl_source_img.source_key()[1] == id(frames[0])
    window.stack_slider.setSliderDown(False)
    preview_workers[-1].finished.emit()
    assert preview_workers[-1].request[2] == 1
    _finish(preview_workers[-1], frames[1], _scene(2))
    assert window.lbl_source_img.source_key()[1] == id(frames[1])


def test_scrub_release_before_any_frame_was_shown(control_window, preview_workers):
    window = control_window
    window.raw_images, window.stack_images = [_scene(1)], [None]
    window.current_display_index = 0
    window.__dict__.pop("_source_display_key", None)
    window._finish_source_slider_drag()
    assert preview_workers[-1].request[2] == 0


def test_differently_sized_frame_is_not_held(control_window, preview_workers):
    window = control_window
    other = SourceFrame("b.jpg", 0, (96, 64, 3), np.dtype(np.uint8), None, ())
    _load(window, [_frame("a.jpg", _scene(1)), other])
    window.file_list.setCurrentRow(1)
    assert not window.lbl_source_img._has_pixmap()
    assert window.lbl_source_img.text() == trans.t("msg_loading_stack")


def test_raw_previews_wait_for_one_match_then_all_use_developed_colours(control_window, preview_workers):
    window = control_window
    scenes = [_scene(seed) for seed in (1, 2)]
    frames = [_frame(f"{i}.orf", scene, embedded=True) for i, scene in enumerate(scenes)]
    _load(window, frames)
    assert not window.lbl_source_img._has_pixmap()
    worker = preview_workers[-1]
    worker.raw_match = fit_raw_preview_match(scenes[0], _developed(scenes[0]), [frame.path for frame in frames])
    _finish(worker, frames[0])
    np.testing.assert_allclose(_shown(window), _developed(scenes[0])[::9, ::9], atol=8)

    count = len(preview_workers)
    window.file_list.setCurrentRow(1)
    assert len(preview_workers) == count
    assert window.lbl_source_img.source_key()[1] == id(frames[1])
    np.testing.assert_allclose(_shown(window), _developed(scenes[1])[::9, ::9], atol=8)


def test_cancelled_worker_still_delivers_the_match(control_window, preview_workers):
    """Following a render quickly must not postpone the match forever."""
    window = control_window
    scenes = [_scene(seed) for seed in (1, 2)]
    frames = [_frame(f"{i}.orf", scene, embedded=True) for i, scene in enumerate(scenes)]
    _load(window, frames)
    first = preview_workers[-1]
    window.file_list.setCurrentRow(1)
    assert first.cancelled
    first.raw_match = fit_raw_preview_match(scenes[0], _developed(scenes[0]), [frame.path for frame in frames])
    first.finished.emit()
    assert window._raw_preview_match is first.raw_match
    _finish(preview_workers[-1], frames[1])
    np.testing.assert_allclose(_shown(window), _developed(scenes[1])[::9, ::9], atol=8)


def test_failed_match_shows_camera_colours_once(control_window, preview_workers):
    window = control_window
    frames = [_frame(f"{i}.orf", _scene(i), embedded=True) for i in range(2)]
    _load(window, frames)
    _finish(preview_workers[-1], frames[0])
    np.testing.assert_allclose(_shown(window), _scene(0)[::9, ::9], atol=1)
    count = len(preview_workers)
    window.file_list.setCurrentRow(1)
    assert len(preview_workers) == count and window.lbl_source_img.source_key()[1] == id(frames[1])


def test_new_stack_learns_its_own_match(control_window, preview_workers):
    window = control_window
    frame = _frame("0.orf", _scene(0), embedded=True)
    _load(window, [frame])
    _finish(preview_workers[-1], frame)
    first = window._raw_preview_match
    other = _frame("other.orf", _scene(3), embedded=True)
    _load(window, [other])
    worker = preview_workers[-1]
    _finish(worker, other)
    assert window._raw_preview_match is not first and window._raw_preview_match.covers(other)


def test_match_applies_only_to_embedded_previews_of_its_stack():
    camera = _scene(4)
    match = fit_raw_preview_match(camera, _developed(camera), ["a.orf"])
    embedded = _frame("a.orf", camera, embedded=True)
    result = match.apply(embedded, camera)
    assert np.abs(result.astype(int) - _developed(camera)).mean() < 2
    assert match.apply(_frame("b.orf", camera, embedded=True), camera) is camera
    assert match.apply(_frame("a.orf", camera), camera) is camera
    assert match.apply(camera, camera) is camera
    assert match.apply(embedded, camera.astype(np.uint16)).dtype == np.uint16
    assert RawPreviewMatch(["a.orf"]).apply(embedded, camera) is camera
    # A preview that OpenFocus developed itself already has the final colours.
    embedded._set_raw_develop_preview(camera)
    assert match.apply(embedded, camera) is camera


def test_selected_worker_fits_match_even_when_cancelled(qapp, monkeypatch):
    from ui.source_preview_workers import SourcePreviewWorker
    camera = _scene(5)
    frame = _frame("a.orf", camera, embedded=True)

    def develop(source, should_cancel, *, develop):
        assert source is frame and develop
        worker.request_cancel()
        return _developed(camera).astype(np.uint16) * 257

    monkeypatch.setattr(source_frames, "_decode_raw_preview", develop)
    worker = SourcePreviewWorker([frame], "request", [0], selected_display=True, match_paths=("a.orf",))
    ready = []
    worker.ready.connect(lambda *args: ready.append(args))
    worker.run()
    assert not ready
    assert isinstance(worker.raw_match, raw_preview_match.RawPreviewMatch)
    finished = finish_raw_look(_developed(camera), raw_look_profile())
    unmatched = np.abs(camera.astype(int) - finished).mean()
    assert np.abs(worker.raw_match.apply(frame, camera).astype(int) - finished).mean() < unmatched / 4
