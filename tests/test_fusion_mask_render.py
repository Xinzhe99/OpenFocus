"""Verify exclusions in real renders and in a reopened desktop project."""
import cv2
import numpy as np
import pytest

pytest.importorskip('PyQt6')
from PyQt6.QtCore import QPoint, QRectF, Qt
from PyQt6.QtTest import QTest

from core.compare_worker import PreviewWorker
from core.fusion_masks import mask_regions
from core.source_frames import resolve_frame
from core.workers import RenderWorker
from locales import trans
from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until
from tests.test_render_alignment_timing import _textured_stack
from utils.project_file import save_project


def _render(sources, method, **options):
    worker = RenderWorker(sources, algorithm=method, thread_count=1, use_gpu=False,
                          exposure_match=False, **options)
    results, errors = [], []
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.error_signal.connect(errors.append)
    worker.run()
    assert not errors, errors
    assert len(results) == 1
    return worker, results[0]


def _paint(x, y, radius=.11):
    return ((False, radius, radius, ((x, y),)),)


@pytest.mark.parametrize('method,dtype', [('openfocus_a', np.uint8), ('openfocus_b', np.uint16)])
def test_fusion_mask_composes_only_eligible_source_pixels(method, dtype):
    rng = np.random.default_rng(412)
    high = np.iinfo(dtype).max
    a = rng.integers(0, high, (96, 128, 3), dtype=dtype)
    b = np.full_like(a, high // 3 + 11)
    sources = [a, b]
    _, (_, baseline, *_) = _render(sources, method, sort_mode='desc')
    masks = {0: _paint(.30, .30), 1: _paint(.70, .65)}
    worker, (_, output, *_) = _render(sources, method, sort_mode='desc', fusion_masks=masks)
    untouched = np.ones(a.shape[:2], dtype=bool)
    for region in mask_regions(sources, masks):
        x, y, w, h = region.rect
        target = np.s_[y:y + h, x:x + w]
        excluded, = region.excluded
        np.testing.assert_array_equal(output[target][region.pixels], sources[1 - excluded][target][region.pixels])
        untouched[target][region.pixels] = False
        if method == 'openfocus_b':
            assert np.all(worker.rendered_depth['index'][target][region.pixels] == excluded)
    np.testing.assert_array_equal(output[untouched], baseline[untouched])
    assert output.dtype == dtype


def test_fusion_mask_tracks_ecc_warp_into_roi_crop(tmp_path):
    sources, _ = _textured_stack(tmp_path, count=2)
    roi = QRectF(26, 21, 61, 48)
    masks = {0: _paint(.37, .37)}
    worker, (aligned, output, registered, *_) = _render(
        sources, 'openfocus_a', alignment='ecc', fusion_masks=masks, roi_rect=roi)
    assert registered
    x, y, w, h = worker._normalize_roi_rect(aligned[0].shape)
    expected = resolve_frame(aligned[1])[y:y + h, x:x + w]
    selected = mask_regions(aligned, masks)
    assert len(selected) == 1
    mask = np.zeros(aligned[0].shape[:2], dtype=bool)
    rx, ry, rw, rh = selected[0].rect
    mask[ry:ry + rh, rx:rx + rw] = selected[0].pixels
    mask = mask[y:y + h, x:x + w]
    assert mask.any() and not mask.all()
    np.testing.assert_array_equal(output[mask], expected[mask])


def test_fusion_mask_reports_when_no_source_covers_the_same_pixels():
    sources = [np.full((48, 64, 3), value, np.uint8) for value in (21, 160)]
    worker = RenderWorker(sources, algorithm='openfocus_a', use_gpu=False, thread_count=1,
                          fusion_masks={0: _paint(.5, .5), 1: _paint(.5, .5)})
    results, errors = [], []
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.error_signal.connect(errors.append)
    worker.run()
    assert errors == [trans.t('fusion_mask_all_excluded')]
    assert not results


def test_overlapping_masks_use_only_the_remaining_candidate_subset():
    rng = np.random.default_rng(944)
    shape = (160, 192, 3)
    sources = [np.full(shape, value, np.uint8) for value in (31, 63, 105, 190)]
    sources[0][:] = rng.integers(15, 235, shape, dtype=np.uint8)
    masks = {0: _paint(.50, .46), 1: _paint(.50, .54)}
    _, (_, expected, *_) = _render(sources[2:], 'openfocus_a')
    _, (_, actual, *_) = _render(sources, 'openfocus_a', fusion_masks=masks)
    np.testing.assert_array_equal(actual[80, 96], expected[80, 96])
    _, (_, unmasked, *_) = _render(sources, 'openfocus_a')
    assert np.any(unmasked[80, 96] != actual[80, 96])


def test_method_comparison_applies_same_mask_to_the_candidate():
    frames = [np.full((72, 96, 3), value, np.uint8) for value in (45, 185)]
    worker = PreviewWorker(frames, ['openfocus_a'], {}, {
        'use_gpu': False, 'thread_count': 1, 'exposure_match': False,
        'fusion_masks': {0: _paint(.5, .5)},
    }, None, roi_only=False)
    results, errors = [], []
    worker.result_ready.connect(lambda *args: results.append(args))
    worker.method_failed.connect(lambda *args: errors.append(args))
    worker.run()
    assert not errors, errors
    method, output, _bounds = results[0]
    np.testing.assert_array_equal(output[36, 48], frames[1][36, 48])
    assert dict(worker.fusion_details[method].options)['fusion_mask_frames'] == 1


def test_desktop_mask_paint_undo_and_reopen_project(qapp, tmp_path, monkeypatch):
    folder = tmp_path / 'sources'
    folder.mkdir()
    for index, value in enumerate((60, 150)):
        data = np.full((96, 128, 3), value, np.uint8)
        ok, encoded = cv2.imencode('.png', data)
        assert ok
        (folder / f'frame-{index}.png').write_bytes(encoded.tobytes())
    project = tmp_path / 'masks.ofproj'
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.source_manager._start_load_worker(folder=str(folder), non_interactive=True)
        canvas = window.lbl_source_img
        assert wait_until(lambda: not canvas.visible_image_rect().isEmpty() and len(window.raw_images) == 2,
                          timeout=15)
        QTest.mouseClick(window.btn_fusion_mask, Qt.MouseButton.LeftButton)
        rect = canvas.visible_image_rect()
        a = rect.topLeft() + QPoint(rect.width() // 3, rect.height() // 3)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=a)
        first = window.fusion_masks[0]
        window.stack_slider.setValue(1)
        assert wait_until(lambda: window.current_display_index == 1
                          and not canvas.visible_image_rect().isEmpty())
        assert 1 not in window.fusion_masks
        rect = canvas.visible_image_rect()
        b = rect.topLeft() + QPoint(rect.width() * 2 // 3, rect.height() * 2 // 3)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=b)
        second = window.fusion_masks[1]
        window.undo()
        assert window.fusion_masks == {0: first}
        window.redo()
        assert window.fusion_masks == {0: first, 1: second}
        window.set_alignment_method('none')
        window.set_fusion_method('openfocus_a')
        window.set_brightness_option('exposure_match', 'openfocus_a', False)
        window.set_brightness_option('base_correct', 'openfocus_a', False)
        assert save_project(window, str(project))[0]
    finally:
        _destroy_main_window(qapp, window)

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.open_project_path(str(project))
        assert wait_until(lambda: getattr(window, 'project_path', None) == str(project), timeout=15)
        assert window.fusion_masks == {0: first, 1: second}
        manager = window.render_manager
        start = manager.start_render(interactive=False, confirmed=True)
        assert start in ('started', 'preflight'), start
        assert wait_until(lambda: manager.last_state in ('done', 'error', 'discarded', 'cancelled'), timeout=35)
        assert manager.last_state == 'done', manager.last_error
        for original, sample in ((0, first), (1, second)):
            _, _, _, ((x, y),) = sample[0]
            row, column = int(y * 96), int(x * 128)
            np.testing.assert_array_equal(window.fusion_result[row, column], 150 if original == 0 else 60)
    finally:
        _destroy_main_window(qapp, window)
