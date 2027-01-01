"""Regression tests for Match Frame Sizes (Align & Crop) across core, GUI, ctl, and CLI."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import cv2
import numpy as np
import pytest

from core.algorithms import ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT
from core.openfocus_alignment import estimate_alignment_plan
from core.registration import RegistrationCancelled
from core.source_frames import resolve_frame, scan_source
from core.stack_align_crop import align_and_crop_stack, center_crop_frames
from core.stack_video_export import VideoExportOptions, export_stack_video
from tests.test_batch_export_contract import OutputRecord, _slow_frame, _wait_preview, preview_window  # noqa: F401
from tests.test_control_channel import control_window  # noqa: F401
from utils.image_utils import imwrite_auto


def _make_mixed_size_asymmetric_crops(seed: int = 42, dtype=np.uint8):
    """Build 3 mixed-size frames asymmetrically cropped from one textured canvas."""
    rng = np.random.default_rng(seed)
    hi = 65536 if dtype == np.uint16 else 256
    base = cv2.GaussianBlur(rng.integers(0, hi, (220, 320, 3), dtype=dtype), (5, 5), 1.5)
    # True common overlap in base coords: x in [60, 270) (width 210), y in [30, 195) (height 165)
    f0 = base[10:210, 10:310].copy()   # 200x300
    f1 = base[30:200, 60:290].copy()   # 170x230
    f2 = base[5:195, 25:270].copy()    # 190x245
    return [f0, f1, f2]


def test_align_and_crop_stack_preserves_full_fov_and_eliminates_offset_jitter(tmp_path):
    frames = _make_mixed_size_asymmetric_crops()
    # Compare pure center-crop vs align-and-crop
    cropped = [resolve_frame(f) for f in center_crop_frames(frames)]
    crop_mad = float(np.abs(cropped[0].astype(np.float32) - cropped[1].astype(np.float32)).mean())
    assert crop_mad > 15.0  # pure center-crop is heavily misaligned due to asymmetric offsets

    progress_events: list[tuple[int, int]] = []
    aligned = align_and_crop_stack(frames, defer_warps=True, progress_callback=lambda d, t: progress_events.append((d, t)))
    resolved = [resolve_frame(f) for f in aligned]
    assert len(resolved) == 3
    assert len({r.shape for r in resolved}) == 1
    # True max overlap is 165x210; premature center-crop would lose ~30-50px on each axis!
    h, w = resolved[0].shape[:2]
    assert h >= 160 and w >= 205
    mad01 = float(np.abs(resolved[0].astype(np.float32) - resolved[1].astype(np.float32)).mean())
    mad02 = float(np.abs(resolved[0].astype(np.float32) - resolved[2].astype(np.float32)).mean())
    assert mad01 < 3.5 and mad02 < 3.5
    assert progress_events and progress_events[-1] == (3, 3)

    # Also verify lazy SourceFrame inputs on disk
    paths = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"fused_{idx:02d}.png"
        assert imwrite_auto(str(path), frame, exif=b"")
        paths.append(str(path))
    sources = [f for p in paths for f in scan_source(p, header_only=True)]
    lazy_out = align_and_crop_stack(sources, defer_warps=True)
    lazy_resolved = [resolve_frame(f) for f in lazy_out]
    assert [r.shape for r in lazy_resolved] == [r.shape for r in resolved]
    assert float(np.abs(lazy_resolved[0].astype(np.float32) - lazy_resolved[1].astype(np.float32)).mean()) < 3.5


def test_align_and_crop_stack_edge_cases_and_strict_openfocus_preserved():
    assert align_and_crop_stack([]) == []

    # 16-bit mixed-size frames
    frames16 = _make_mixed_size_asymmetric_crops(seed=7, dtype=np.uint16)
    out16 = [resolve_frame(f) for f in align_and_crop_stack(frames16, defer_warps=False)]
    assert out16[0].dtype == np.uint16
    assert len({f.shape for f in out16}) == 1
    assert float(np.abs(out16[0].astype(np.float32) - out16[1].astype(np.float32)).mean()) < 900.0

    # Single frame is kept unchanged; transparent single RGBA frame is rejected
    single = frames16[0]
    assert align_and_crop_stack([single]) == [single]
    rgba = np.full((32, 32, 4), 128, dtype=np.uint8)
    rgba[0, 0, 3] = 0
    with pytest.raises(Exception, match="transparent"):
        align_and_crop_stack([rgba])

    # Cancellation
    with pytest.raises(RegistrationCancelled):
        align_and_crop_stack(_make_mixed_size_asymmetric_crops(), should_cancel=lambda: True)

    # Standard OpenFocus alignment still rejects mismatched dimensions
    with pytest.raises(ValueError, match="equal shapes required"):
        estimate_alignment_plan(_make_mixed_size_asymmetric_crops())


@pytest.mark.parametrize("entry", ["render", "queue", "tools"])
def test_align_crop_gui_entries_align_and_export_video(control_window, tmp_path, entry):
    from tests.test_control_channel import wait_until

    window = control_window
    f0, f1, f2 = _make_mixed_size_asymmetric_crops(seed=11)
    window.raw_images = [f0, np.zeros((16, 16, 3), dtype=np.uint8), f1, f2]
    window.base_images = list(window.raw_images)
    window.image_filenames = ["s0.png", "skip.png", "s1.png", "s2.png"]
    assert window.transform_manager.reload_image_stack()
    window.source_manager.set_rows_checked([1], False)

    if entry == "tools":
        window.ui_objs["action_align_crop_stack"].trigger()
        assert wait_until(lambda: window.render_manager.last_state == "done" and not window.render_manager.is_pipeline_busy(), timeout=15.0)
    else:
        fusion = window.current_fusion_method()
        idx = window.combo_align.findData(ALIGN_CROP_ALIGNMENT)
        assert idx >= 0
        window.combo_align.setCurrentIndex(idx)
        assert window.is_align_crop_selected()
        assert window.is_stack_crop_selected()
        assert not window.is_crop_only_selected()
        assert not window.combo_fusion.isEnabled()
        assert not window.ui_objs["action_method_compare"].isEnabled()
        assert not window.ui_objs["menu_depth_map"].isEnabled()
        assert not window.ui_objs["action_render_substacks"].isEnabled()

        if entry == "queue":
            window.render_queue.pause()
            job_id = window.enqueue_render_job()
            window.set_alignment_method("ecc")
            window.source_manager.set_rows_checked([1], True)
            window.render_queue.resume()
            item = next(job for job in window.render_queue.items() if job.job_id == job_id)
            assert wait_until(lambda: item.status == "completed", timeout=15.0)
            assert item.result_output_id
        else:
            window.btn_render.click()
            assert wait_until(lambda: window.render_manager.last_state == "done" and not window.render_manager.is_pipeline_busy(), timeout=15.0)
            window.set_alignment_method("ecc")
        assert window.combo_fusion.isEnabled()
        assert window.current_fusion_method() == fusion

    record = window.output_manager.record_for_row(0)
    assert record.aligned_methods == (ALIGN_CROP_ALIGNMENT,)
    assert record.aligned_names == ("s0.png", "s1.png", "s2.png")
    assert record.aligned_source_indices == (0, 2, 3)
    resolved = [resolve_frame(f) for f in window.registration_results]
    assert len(resolved) == 3 and len({r.shape for r in resolved}) == 1
    assert float(np.abs(resolved[0].astype(np.float32) - resolved[1].astype(np.float32)).mean()) < 3.5

    dest = tmp_path / "aligned_crop.avi"
    result = export_stack_video(window.registration_results, dest,
                                VideoExportOptions(container="avi"), prefer_ffmpeg=False)
    assert result.frame_count == 3 and dest.is_file()


def test_align_crop_render_honors_exposure_matching(control_window):
    from tests.test_control_channel import wait_until

    window = control_window
    base = _make_mixed_size_asymmetric_crops(seed=23)
    frames = [base[0], (base[1] * 0.35).astype(np.uint8), (base[2] * 0.65).astype(np.uint8)]
    window.raw_images = list(frames)
    window.base_images = list(frames)
    window.image_filenames = ["a.png", "b.png", "c.png"]
    assert window.transform_manager.reload_image_stack()
    window.set_fusion_method("none")
    window.set_alignment_method(ALIGN_CROP_ALIGNMENT)
    window.chk_exposure_match.setChecked(True)

    def render():
        window.btn_render.click()
        assert wait_until(
            lambda: window.render_manager.last_state in ("done", "error")
            and not window.render_manager.is_pipeline_busy(), timeout=20.0)
        assert window.render_manager.last_state == "done", window.render_manager.last_error
        return [np.asarray(resolve_frame(frame), np.float32) for frame in window.registration_results]

    matched = render()
    matched_means = [float(frame.mean()) for frame in matched]
    assert max(matched_means) - min(matched_means) < 1.5

    window.chk_exposure_match.setChecked(False)
    unmatched = render()
    unmatched_means = [float(frame.mean()) for frame in unmatched]
    assert unmatched_means[1] < unmatched_means[0] * 0.6


def test_align_crop_queue_snapshot_captures_exposure_choice(control_window):
    window = control_window
    frames = [np.full((16, 24, 3), value, np.uint8) for value in (20, 40, 60)]
    window.raw_images = frames
    window.base_images = list(frames)
    window.image_filenames = ["a.png", "b.png", "c.png"]
    assert window.transform_manager.reload_image_stack()
    window.set_fusion_method("none")
    window.set_alignment_method(ALIGN_CROP_ALIGNMENT)
    window.chk_exposure_match.setChecked(False)
    window.render_queue.pause()
    job_id = window.enqueue_render_job()
    try:
        item = window.render_queue.get_job(job_id)
        assert item is not None and item.options["exposure_match"] is False
        assert item.options["exposure_reference_index"] == window.exposure_reference_index
    finally:
        window.render_queue.remove_job(job_id)
        window.render_queue.resume()


def test_align_only_exposure_reference_badge_uses_first_included_frame(control_window):
    window = control_window
    frames = [np.full((16, 24, 3), value, np.uint8) for value in (20, 40, 60)]
    window.raw_images = frames
    window.base_images = list(frames)
    window.image_filenames = ["a.png", "b.png", "c.png"]
    assert window.transform_manager.reload_image_stack()
    window.source_manager.set_rows_checked([0], False)
    window.set_fusion_method("none")
    window.set_alignment_method("ecc")
    assert window.source_manager._effective_exposure_reference() == 1
    window.set_alignment_method("none")
    assert window.source_manager._effective_exposure_reference() == 1
    window.set_alignment_method(ALIGN_CROP_ALIGNMENT)
    assert window.source_manager._effective_exposure_reference() == 1
    window.set_alignment_method(CROP_ONLY_ALIGNMENT)
    assert window.source_manager._effective_exposure_reference() is None


def test_align_crop_project_restore_and_recipe_rejection(control_window, tmp_path):
    from core.recipes import capture_project_recipe
    from utils import project_file

    window = control_window
    frames = _make_mixed_size_asymmetric_crops(seed=5)
    paths = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"frame_{idx}.png"
        assert imwrite_auto(str(path), frame, exif=b"")
        paths.append(str(path))
    window.raw_images = [f for p in paths for f in scan_source(p, header_only=True)]
    window.base_images = list(window.raw_images)
    window.image_filenames = [Path(p).name for p in paths]
    window.image_source_paths = list(paths)
    assert window.transform_manager.reload_image_stack()
    window.set_alignment_method(ALIGN_CROP_ALIGNMENT)

    proj = tmp_path / "align_crop.ofproj"
    saved, message = project_file.save_project(window, str(proj))
    assert saved, message
    window.set_alignment_method("ecc")
    project_file.apply_template(window, project_file.load_template(proj))
    assert window.combo_align.currentData() == ALIGN_CROP_ALIGNMENT
    assert not window.combo_fusion.isEnabled()

    with pytest.raises(ValueError, match="desktop application"):
        capture_project_recipe(str(tmp_path / "recipe.json"), str(proj), ["-i", str(tmp_path), "-o", str(tmp_path / "out.png")])


def test_align_crop_control_channel(control_window):
    from tests.test_control_channel import call, wait_until
    from ui.control.server import ControlServer

    server = ControlServer(control_window)
    try:
        assert ALIGN_CROP_ALIGNMENT in call(server, "app.info")["result"]["registrations"]
        assert CROP_ONLY_ALIGNMENT in call(server, "app.info")["result"]["registrations"]
        assert call(server, "align.set", id=ALIGN_CROP_ALIGNMENT, parameters={"auto_crop": True})["error"]["code"] == "invalid_argument"
        assert call(server, "align.set", id=ALIGN_CROP_ALIGNMENT)["result"] == {"id": ALIGN_CROP_ALIGNMENT, "parameters": {}}
        assert call(server, "app.state")["result"]["alignment"]["id"] == ALIGN_CROP_ALIGNMENT
        assert call(server, "render.start", preview=True)["error"]["code"] == "invalid_argument"
        assert call(server, "render.start")["error"]["code"] == "invalid_argument"

        frames = _make_mixed_size_asymmetric_crops(seed=19)
        control_window.raw_images = frames
        control_window.base_images = list(frames)
        control_window.image_filenames = ["a.png", "b.png", "c.png"]
        assert control_window.transform_manager.reload_image_stack()

        started = call(server, "render.start")["result"]
        assert started["alignment"] == ALIGN_CROP_ALIGNMENT and not started["preview"]
        assert wait_until(lambda: call(server, "render.state")["result"]["state"] == "done", timeout=15.0)
        result = call(server, "render.result")["result"]
        assert result["output"]["kind"] == "aligned"
        assert result["registration_performed"] is True
    finally:
        server.close()


def test_cli_video_and_inspect_support_align_crop_and_center_crop(tmp_path, monkeypatch, capsys):
    import json
    from core.cli import run_cli

    stack_dir = tmp_path / "mixed_stack"
    stack_dir.mkdir()
    for idx, frame in enumerate(_make_mixed_size_asymmetric_crops(seed=23)):
        assert imwrite_auto(str(stack_dir / f"f{idx:02d}.png"), frame, exif=b"")

    assert run_cli(["inspect", str(stack_dir), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["uniform_size"] is False
    assert payload["recommendation"]["align"] == ALIGN_CROP_ALIGNMENT

    # Reject align_crop in fuse subcommand
    rc = run_cli(["fuse", str(stack_dir), "-o", str(tmp_path / "out.png"), "--align", ALIGN_CROP_ALIGNMENT])
    assert rc != 0
    capsys.readouterr()

    # Verify video export with align_crop and center_crop (mock ffmpeg encoder requirement to use OpenCV AVI)
    import core._cli.video as cli_video
    monkeypatch.setattr(cli_video, "_require_video_encoder", lambda opts: opts)
    exported_shapes: dict[str, list[tuple[int, ...]]] = {}
    orig_export = export_stack_video

    def _capture_export(frames, out_path, options, **kwargs):
        resolved = [resolve_frame(f) for f in frames]
        exported_shapes[Path(out_path).stem] = [r.shape for r in resolved]
        return orig_export(resolved, out_path, VideoExportOptions(container="avi"), prefer_ffmpeg=False)

    monkeypatch.setattr("core.stack_video_export.export_stack_video", _capture_export)
    for mode in (ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT):
        out_video = tmp_path / f"out_{mode}.avi"
        assert run_cli(["video", str(stack_dir), "-o", str(out_video), "--align", mode, "--source", "rendered"]) == 0
        assert out_video.is_file()
        shapes = exported_shapes[f"out_{mode}"]
        assert len(shapes) == 3 and len(set(shapes)) == 1


def test_align_crop_registered_preview_and_direct_region_avoid_full_decode(tmp_path, monkeypatch):
    from core.aligned_previews import can_preview, instant_registered_preview, registered_preview
    from core.source_frames import ProcessedFrame, _small, resolve_region

    frames = _make_mixed_size_asymmetric_crops(seed=37)
    paths = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"crop_{idx:02d}.png"
        assert imwrite_auto(str(path), frame, exif=b"")
        paths.append(str(path))
    sources = [scan_source(p)[0] for p in paths]
    aligned = align_and_crop_stack(sources, defer_warps=True)
    expected_full = [resolve_frame(f) for f in aligned]

    monkeypatch.setattr(
        ProcessedFrame, "full_resolution",
        lambda *args, **kwargs: pytest.fail("align_crop preview/region resolved full frame"),
    )
    for frame, full in zip(aligned, expected_full):
        assert can_preview(frame) is True
        preview, is_display = registered_preview(frame, captured_only=True)
        assert not is_display
        expected_preview = _small(full)
        assert preview.shape == expected_preview.shape
        mad = float(np.abs(preview.astype(np.float32) - expected_preview.astype(np.float32)).mean())
        assert mad < 3.0

        instant = instant_registered_preview(frame)
        assert instant is not None
        np.testing.assert_array_equal(instant[0], preview)

        region = resolve_region(frame, 12, 10, 48, 36)
        np.testing.assert_array_equal(region, full[10:46, 12:60])


def test_registered_slider_scrub_is_instant_and_never_flashes_loading_within_stack(
    tmp_path, monkeypatch, preview_window,
):
    from core.aligned_previews import prefetch_order
    from core.source_frames import ProcessedFrame

    assert list(prefetch_order(6, 3)) == [3, 4, 2, 5, 1, 0]
    assert list(prefetch_order(6, 3, radius=1)) == [3, 4, 2]

    window, releases = preview_window
    # 1. Ready align-crop SourceFrames display synchronously without flashing loading text or spawning workers while dragging
    paths = []
    for idx, img in enumerate(_make_mixed_size_asymmetric_crops(seed=53)):
        path = tmp_path / f"drag_{idx:02d}.png"
        assert imwrite_auto(str(path), img, exif=b"")
        paths.append(str(path))
    sources = [scan_source(p)[0] for p in paths]
    aligned = align_and_crop_stack(sources, defer_warps=True)
    record = OutputRecord.create(None, "align_crop", kind="aligned")
    record.aligned_methods = (ALIGN_CROP_ALIGNMENT,)
    record.aligned_frames = tuple(aligned)
    record.aligned_names = tuple(Path(p).name for p in paths)
    item = window.output_manager._insert_output(None, record.label, record)

    with monkeypatch.context() as mp:
        mp.setattr(
            ProcessedFrame, "full_resolution",
            lambda *args, **kwargs: pytest.fail("slider scrub resolved full frame"),
        )
        window.output_manager.display_output_image_in_result_view(item)
        assert window.lbl_result_img._has_pixmap()
        assert window.lbl_result_img.text() == ""
        _wait_preview(window)
        # All 3 frames prefetched (not capped at ±1 when can_preview is True)
        assert len(window.output_manager._registration_previews) == 3

        window.output_manager.clear_registration_previews()
        window.result_slider.setSliderDown(True)
        for idx in (0, 1, 2, 1):
            window.output_manager.show_registration_result(idx)
            assert window.lbl_result_img._has_pixmap()
            assert window.lbl_result_img.text() == ""
            assert window.output_manager._registration_preview_worker is None
        window.result_slider.setSliderDown(False)
        window.output_manager._finish_result_slider_drag()
        _wait_preview(window)

    # 2. Slow non-previewable frames keep previous frame visible within the same stack (no blank loading flash)
    first = np.full((12, 16, 3), 40, np.uint8)
    slow, entered, release = _slow_frame(np.full((12, 16, 3), 200, np.uint8))
    releases.append(release)
    rec2 = OutputRecord.create(None, "slow_aligned", kind="aligned")
    rec2.aligned_frames, rec2.aligned_names = (first, slow), ("a.png", "b.png")
    item2 = window.output_manager._insert_output(None, rec2.label, rec2)
    window.output_manager.display_output_image_in_result_view(item2)
    assert window.lbl_result_img._has_pixmap()
    assert window.lbl_result_img._base_pixmap.toImage().pixelColor(0, 0).red() == 40

    from tests.test_control_channel import wait_until

    window.output_manager.show_registration_result(1)
    assert wait_until(entered.is_set, timeout=5.0)
    assert window.lbl_result_img._has_pixmap()
    assert window.lbl_result_img.text() == ""
    assert window.lbl_result_img._base_pixmap.toImage().pixelColor(0, 0).red() == 40
    release.set()
    _wait_preview(window)
    assert window.lbl_result_img._base_pixmap.toImage().pixelColor(0, 0).red() == 200


@pytest.mark.parametrize("queued", ["result", "thread end"])
def test_align_crop_signals_that_arrive_after_the_window_is_gone_are_ignored(qapp, monkeypatch, queued):
    """The window can be deleted while the last signals of the worker still wait for the event loop."""
    from types import MethodType, SimpleNamespace
    from unittest.mock import MagicMock

    from PyQt6 import sip
    from PyQt6.QtWidgets import QWidget

    import core.stack_align_crop
    from controllers import _render_helpers
    from controllers._render_progress import _RenderProgressMixin
    from tests.test_control_channel import wait_until

    may_end = threading.Event()

    class SlowToEnd(_render_helpers._AlignCropWorker):
        def run(self):
            super().run()
            assert may_end.wait(10)

    monkeypatch.setattr(_render_helpers, "_AlignCropWorker", SlowToEnd)
    monkeypatch.setattr(core.stack_align_crop, "align_and_crop_stack", lambda frames, **_kwargs: list(frames))
    # PyQt aborts the process for an exception in a slot unless a hook is installed.
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _type, error, _traceback: errors.append(error))

    window = QWidget()
    window.raw_images = frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    window.output_manager = MagicMock()
    window.output_manager.center_crop_stack.return_value = SimpleNamespace(aligned_shape=(4, 4), label="", output_id="")
    window.statusBar = MagicMock()
    manager = MagicMock(window=window, worker=None, _retiring_workers=set())
    manager._dispose_worker = MethodType(_RenderProgressMixin._dispose_worker, manager)

    _render_helpers.run_align_crop_render(manager, frames, ["a.png", "b.png"], [0, 1], None, None, False)
    worker = manager.worker
    try:
        if queued == "thread end":
            assert wait_until(lambda: manager.worker is None)
            assert manager.last_state == "done"
            assert manager._retiring_workers == {worker}
    finally:
        may_end.set()
        assert worker.wait(10_000)
    sip.delete(window)
    qapp.processEvents()

    assert errors == []
    assert not manager._retiring_workers
    assert window.output_manager.center_crop_stack.called == (queued == "thread end")


@pytest.mark.parametrize("late", ["window gone", "next worker"])
def test_align_crop_progress_that_arrives_late_is_ignored(qapp, monkeypatch, late):
    from unittest.mock import MagicMock

    from PyQt6 import sip
    from PyQt6.QtWidgets import QWidget

    from controllers import _render_helpers

    monkeypatch.setattr(_render_helpers._AlignCropWorker, "run", lambda self: self.progress_signal.emit(1, 2))
    window = QWidget()
    window.raw_images = frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    manager = MagicMock(window=window, worker=None)

    def start():
        _render_helpers.run_align_crop_render(manager, frames, ["a.png", "b.png"], [0, 1], None, None, False)
        assert manager.worker.wait(10_000)
        return manager.worker

    worker = start()
    qapp.processEvents()
    manager.on_render_progress.assert_called_once_with(1, 2)
    manager.on_render_progress.reset_mock()
    worker = start()
    if late == "window gone":
        sip.delete(window)
    else:
        manager.worker = object()
    qapp.processEvents()
    manager.on_render_progress.assert_not_called()
    assert worker.isFinished()
