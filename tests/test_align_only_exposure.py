"""Align-only output must honor the exposure-matching render setting."""
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")


@pytest.fixture(autouse=True)
def _application(qapp, monkeypatch, tmp_path):
    from core import frame_storage

    monkeypatch.setattr(frame_storage, "_storage_directory", str(tmp_path))
    return qapp


def _mean(image):
    return float(np.asarray(image, dtype=np.float32).mean())


def _run(worker):
    from PyQt6.QtCore import Qt

    results, errors = [], []
    worker.finished_signal.connect(lambda *args: results.append(args), Qt.ConnectionType.DirectConnection)
    worker.error_signal.connect(errors.append, Qt.ConnectionType.DirectConnection)
    worker.run()
    return results, errors


@pytest.mark.parametrize("dtype,values", [
    (np.uint8, (40, 80, 20)),
    (np.uint16, (10280, 20560, 5140)),
])
def test_align_only_render_matches_exposure_and_keeps_canonical_alignment(dtype, values):
    from core.source_frames import resolve_frame
    from ui.workers import RenderWorker

    frames = [np.full((24, 32, 3), value, dtype) for value in values]
    worker = RenderWorker(
        frames, algorithm=None, need_fusion=False, alignment="none",
        exposure_match=True, thread_count=1, use_gpu=False)
    results, errors = _run(worker)
    assert errors == []
    emitted, fusion_result, *_ = results[0]
    assert fusion_result is None
    resolved = [resolve_frame(frame) for frame in emitted]
    np.testing.assert_array_equal(resolved[0], frames[0])
    for frame in resolved[1:]:
        assert _mean(frame) == pytest.approx(values[0], abs=1.0)
    cached = [resolve_frame(frame) for frame in worker.cache_aligned_images]
    np.testing.assert_array_equal(cached[1], frames[1])
    np.testing.assert_array_equal(cached[2], frames[2])


def test_align_only_render_uses_selected_reference_and_rgb_channels():
    from core.source_frames import resolve_frame
    from ui.workers import RenderWorker

    other = np.full((12, 16, 3), (60, 100, 20), np.uint8)
    reference = np.full((12, 16, 3), (120, 80, 40), np.uint8)
    worker = RenderWorker(
        [other, reference], algorithm=None, need_fusion=False, alignment="none",
        exposure_match=True, exposure_match_rgb=True, exposure_reference_index=1,
        thread_count=1, use_gpu=False)
    results, errors = _run(worker)
    assert errors == []
    resolved = [resolve_frame(frame) for frame in results[0][0]]
    np.testing.assert_array_equal(resolved[1], reference)
    for channel, target in enumerate((120, 80, 40)):
        assert _mean(resolved[0][:, :, channel]) == pytest.approx(target, abs=1.0)


def test_align_only_render_leaves_frames_unchanged_when_matching_is_off():
    from core.source_frames import resolve_frame
    from ui.workers import RenderWorker

    frames = [np.full((12, 16, 3), value, np.uint8) for value in (50, 100)]
    worker = RenderWorker(
        frames, algorithm=None, need_fusion=False, alignment="none",
        exposure_match=False, thread_count=1, use_gpu=False)
    results, errors = _run(worker)
    assert errors == []
    resolved = [resolve_frame(frame) for frame in results[0][0]]
    for actual, expected in zip(resolved, frames):
        np.testing.assert_array_equal(actual, expected)
    assert worker.cache_aligned_images is None


def test_exposure_matched_frames_survive_render_transport():
    from core import frame_storage, source_frames
    from core.frame_transport import FrameDecoder, FrameEncoder

    frames = [np.full((64, 64, 3), value, np.uint8) for value in (40, 80)]
    with frame_storage.scratch_directory():
        matched = source_frames.match_align_only_exposure(frames)
        with FrameEncoder() as encoder:
            payload = encoder.encode({"result": matched, "cache": frames})
            decoded = FrameDecoder(owned_paths=encoder.owned_paths, should_cancel=lambda: False).decode(payload)
        outputs = [source_frames.resolve_frame(frame) for frame in decoded["result"]]
        cached = [source_frames.resolve_frame(frame) for frame in decoded["cache"]]
    assert [_mean(image) for image in outputs] == pytest.approx([40.0, 40.0])
    assert [_mean(image) for image in cached] == [40.0, 80.0]


def test_render_completion_caches_registered_frames_before_exposure_match(qapp, monkeypatch):
    from core.source_frames import resolve_frame
    from tests.test_gui_units import _patched_render_manager, _render_window

    frames = [np.full((12, 16, 3), value, np.uint8) for value in (30, 90)]
    window = _render_window(frames)
    window.set_fusion_method("none")
    window.set_alignment_method("ecc")
    manager, saved = _patched_render_manager(monkeypatch, window)
    assert manager.start_render() == "started"
    first_worker = manager.worker
    canonical = [np.full((12, 16, 3), value, np.uint8) for value in (30, 90)]
    matched = [np.full((12, 16, 3), value, np.uint8) for value in (30, 30)]
    manager.worker.cache_aligned_images = canonical
    manager.on_render_finished(matched, None, True, 0.1, 0.0, "CPU")
    assert [_mean(resolve_frame(frame)) for frame in window.aligned_images] == [30.0, 90.0]
    assert [_mean(resolve_frame(frame)) for frame in window.registration_results] == [30.0, 30.0]
    assert saved == []
    assert manager.start_render() == "started"
    assert manager.worker is not first_worker


@pytest.mark.parametrize("enabled,expected", [(True, (60, 60)), (False, (60, 120))])
def test_batch_align_only_matches_exposure(tmp_path, enabled, expected):
    from ui.workers import BatchWorker

    folder = tmp_path / "stack"
    folder.mkdir()
    assert cv2.imwrite(str(folder / "f1.png"), np.full((24, 32, 3), 60, np.uint8))
    assert cv2.imwrite(str(folder / "f2.png"), np.full((24, 32, 3), 120, np.uint8))
    worker = BatchWorker(
        [str(folder)], "same", str(folder),
        {"fusion_method": "none", "fusion_params": {}, "format": "png", "save_aligned": True,
         "alignment": "none", "reg_methods": []},
        thread_count=1, use_gpu=False, exposure_match=enabled)
    worker.process_single_folder(str(folder))

    artifact, = worker.aligned_stacks
    outputs = [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in artifact["files"]]
    assert [_mean(image) for image in outputs] == pytest.approx(list(expected), abs=1.0)


def test_watch_align_only_matches_exposure(tmp_path):
    from core.watch_folder import StackCandidate, WatchFolderConfig, _default_render_stack

    watch = tmp_path / "watch"
    watch.mkdir()
    assert cv2.imwrite(str(watch / "0.png"), np.full((24, 32, 3), 60, np.uint8))
    assert cv2.imwrite(str(watch / "1.png"), np.full((24, 32, 3), 120, np.uint8))
    paths = tuple(str(path) for path in sorted(watch.glob("*.png")))
    candidate = StackCandidate("stack", "stack", str(watch), paths, "signature")
    config = WatchFolderConfig(
        str(watch), str(tmp_path / "results"), fusion_method="none", alignment_method="none",
        exposure_match=True, use_gpu=False, thread_count=1)
    directory, count = _default_render_stack(candidate, config, lambda: False)
    assert count == 2
    outputs = [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in sorted(Path(directory).glob("*.png"))]
    assert [_mean(image) for image in outputs] == pytest.approx([60.0, 60.0], abs=1.0)
