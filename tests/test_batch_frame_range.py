"""Behavioral tests for batch frame-range / head-tail trimming and interactive preview."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication, QDialog

from core.batch_frame_range import (
    BatchFrameRange,
    FrameRangeError,
    MODE_ALL,
    MODE_RANGE,
    MODE_TRIM,
    PreviewStackDescriptor,
    compute_frame_sharpness,
)
from core.image_loader import ImageStackLoader
from dialogs.batch import BatchProcessingDialog
from dialogs.batch_frame_range import BatchFrameRangePreviewDialog
from ui.workers import BatchWorker
from utils.image_utils import imwrite_auto


def _make_numbered_stack(folder: Path, count: int, *, sharp_range: tuple[int, int] = (3, 6)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lo, hi = sharp_range
    for i in range(count):
        base = np.full((64, 80, 3), 20 + i * 15, dtype=np.uint8)
        if lo <= i <= hi:
            # High-frequency checkerboard pattern for sharp middle frames.
            ys, xs = np.indices((64, 80))
            checker = (((ys // 4) + (xs // 4)) % 2 == 0)
            base[checker] = np.clip(base[checker].astype(np.int32) + 80, 0, 255).astype(np.uint8)
        assert imwrite_auto(str(folder / f"frame_{i + 1:02d}.png"), base, exif=b"")
    return folder


def _exec_batch_worker(worker: BatchWorker) -> tuple[dict, list[str]]:
    result: dict = {}
    errors: list[str] = []
    worker.finished.connect(result.update)
    worker.error.connect(errors.append)
    worker.run()
    return result, errors


def _wait_until(qapp: QApplication, predicate, timeout_s: float = 10.0) -> None:
    import time
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    assert predicate(), "Timed out waiting for Qt condition"


# ---------------------------------------------------------------------------
# Headless BatchFrameRange model tests
# ---------------------------------------------------------------------------

def test_frame_range_modes_clamping_and_validation():
    default = BatchFrameRange.from_dict(None)
    assert default.mode == MODE_ALL and not default.is_active
    assert default.resolve_slice(10, min_frames=2) == (0, 10)

    fixed = BatchFrameRange.from_dict({"mode": MODE_RANGE, "start": 20, "end": 30})
    assert fixed.is_active
    assert fixed.resolve_slice(40, min_frames=2) == (19, 30)
    # Shorter stack clamps end to stack length.
    assert fixed.resolve_slice(25, min_frames=2) == (19, 25)
    # Too few frames remaining raises FrameRangeError with structured counts.
    with pytest.raises(FrameRangeError) as exc_info:
        fixed.resolve_slice(20, min_frames=2)
    assert exc_info.value.kept == 1
    assert exc_info.value.total == 20
    assert exc_info.value.min_frames == 2

    open_end = BatchFrameRange.from_dict({"mode": MODE_RANGE, "start": 5, "end": 0})
    assert open_end.resolve_slice(12, min_frames=2) == (4, 12)

    trimmed = BatchFrameRange.from_dict({"mode": MODE_TRIM, "trim_start": 3, "trim_end": 2})
    assert trimmed.is_active
    assert trimmed.resolve_slice(10, min_frames=2) == (3, 8)
    with pytest.raises(FrameRangeError):
        trimmed.resolve_slice(6, min_frames=2)

    assert BatchFrameRange.from_slider_bounds(MODE_RANGE, 19, 29, 40) == BatchFrameRange(mode=MODE_RANGE, start=20, end=30)
    assert BatchFrameRange.from_slider_bounds(MODE_TRIM, 19, 29, 40) == BatchFrameRange(mode=MODE_TRIM, trim_start=19, trim_end=10)

    with pytest.raises(ValueError):
        BatchFrameRange(mode=MODE_RANGE, start=10, end=5)
    with pytest.raises(ValueError):
        BatchFrameRange(mode="bogus")


def test_compute_frame_sharpness_distinguishes_sharp_and_blurry():
    ys, xs = np.indices((128, 128))
    sharp = np.where(((ys // 4) + (xs // 4)) % 2 == 0, 220, 30).astype(np.uint8)
    sharp_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
    blurry_bgr = cv2.GaussianBlur(sharp_bgr, (21, 21), 6.0)
    assert compute_frame_sharpness(sharp_bgr) > compute_frame_sharpness(blurry_bgr) * 10.0


# ---------------------------------------------------------------------------
# BatchWorker execution & pre-decode optimization tests
# ---------------------------------------------------------------------------

def test_batch_worker_folder_range_pre_slices_before_decode_and_isolates_short_stack(tmp_path, monkeypatch):
    stack_full = _make_numbered_stack(tmp_path / "珊瑚_A", 10)
    stack_clamped = _make_numbered_stack(tmp_path / "珊瑚_B", 6)
    stack_short = _make_numbered_stack(tmp_path / "珊瑚_C", 4)
    out_dir = tmp_path / "out"

    seen_calls: list[list[str]] = []
    orig_load = ImageStackLoader.load_from_filepaths

    def spy_load(self, filepaths, *args, **kwargs):
        seen_calls.append([os.path.basename(p) for p in filepaths])
        return orig_load(self, filepaths, *args, **kwargs)

    monkeypatch.setattr(ImageStackLoader, "load_from_filepaths", spy_load)

    settings = {
        "format": "png",
        "fusion_method": "openfocus_a",
        "reg_methods": [],
        "save_aligned": True,
        "frame_range": {"mode": MODE_RANGE, "start": 4, "end": 7},
    }
    worker = BatchWorker(
        [str(stack_full), str(stack_clamped), str(stack_short)],
        "custom",
        str(out_dir),
        settings,
        use_gpu=False,
    )
    res, errors = _exec_batch_worker(worker)
    assert not errors
    # A (4 frames) & B (clamped to 3 frames) succeed; C (only 1 frame left < 2) fails cleanly.
    assert res["success"] == 2
    assert res["counts"]["failed"] == 1
    assert len(res["failed"]) == 1 and "珊瑚_C" in res["failed"][0]
    # Pre-decode slicing: discarded frames 1..3 and 8..10 were never passed to load_from_filepaths!
    assert seen_calls == [
        ["frame_04.png", "frame_05.png", "frame_06.png", "frame_07.png"],
        ["frame_04.png", "frame_05.png", "frame_06.png"],
    ]
    aligned_a = sorted(p.name for p in (out_dir / "珊瑚_A_aligned").iterdir())
    assert aligned_a == ["frame_04.png", "frame_05.png", "frame_06.png", "frame_07.png"]


def test_batch_worker_trim_mode_and_reverse_order_apply_after_natural_slice(tmp_path):
    stack = _make_numbered_stack(tmp_path / "trim_stack", 8)
    out_dir = tmp_path / "out"
    settings = {
        "format": "png",
        "fusion_method": "openfocus_a",
        "reg_methods": [],
        "save_aligned": True,
        "runtime_settings": {"sort_mode": "desc"},
        "frame_range": {"mode": MODE_TRIM, "trim_start": 2, "trim_end": 3},
    }
    worker = BatchWorker([str(stack)], "custom", str(out_dir), settings, use_gpu=False)
    res, errors = _exec_batch_worker(worker)
    assert not errors
    assert res["success"] == 1
    # 8 frames, drop first 2 and last 3 -> keeps frames 3, 4, 5 in natural input order.
    aligned = sorted(p.name for p in (out_dir / "trim_stack_aligned").iterdir())
    assert aligned == ["frame_03.png", "frame_04.png", "frame_05.png"]


def test_batch_worker_single_folder_split_slices_each_stack(tmp_path):
    src = _make_numbered_stack(tmp_path / "split_src", 12)
    out_dir = tmp_path / "out"
    loader = ImageStackLoader()
    ok, _msg, entries, _names = loader.load_images_with_timestamps(str(src), sort_by="filename")
    assert ok and len(entries) == 12
    frozen = [entries[:6], entries[6:]]
    settings = {
        "format": "png",
        "fusion_method": "openfocus_a",
        "reg_methods": [],
        "save_aligned": True,
        "frozen_stacks": frozen,
        "frame_range": {"mode": MODE_TRIM, "trim_start": 1, "trim_end": 2},
    }
    worker = BatchWorker(
        [],
        "custom",
        str(out_dir),
        settings,
        import_mode="single_folder",
        split_method="count",
        split_param=6,
        single_folder_images_with_times=entries,
        use_gpu=False,
    )
    res, errors = _exec_batch_worker(worker)
    assert not errors
    assert res["success"] == 2
    aligned_1 = sorted(p.name for p in (out_dir / "split_src_001_aligned").iterdir())
    aligned_2 = sorted(p.name for p in (out_dir / "split_src_002_aligned").iterdir())
    assert aligned_1 == ["frame_02.png", "frame_03.png", "frame_04.png"]
    assert aligned_2 == ["frame_08.png", "frame_09.png", "frame_10.png"]


def test_batch_worker_video_range_and_trim(tmp_path):
    video_path = tmp_path / "coral_pull.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    assert writer.isOpened()
    for i in range(10):
        frame = np.full((48, 64, 3), 15 + i * 22, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    out_range = tmp_path / "out_range"
    worker = BatchWorker(
        [str(video_path)],
        "custom",
        str(out_range),
        {
            "format": "png",
            "fusion_method": "none",
            "reg_methods": [],
            "save_aligned": True,
            "frame_range": {"mode": MODE_RANGE, "start": 4, "end": 7},
        },
        use_gpu=False,
    )
    res, errors = _exec_batch_worker(worker)
    assert not errors and res["success"] == 1
    files = sorted((out_range / "coral_pull_aligned").iterdir())
    assert len(files) == 4
    # First kept frame should match frame index 3 (intensity ~81), not frame 0 (~15).
    first_px = cv2.imread(str(files[0]))
    assert abs(int(first_px.mean()) - (15 + 3 * 22)) < 12

    out_trim = tmp_path / "out_trim"
    worker_trim = BatchWorker(
        [str(video_path)],
        "custom",
        str(out_trim),
        {
            "format": "png",
            "fusion_method": "none",
            "reg_methods": [],
            "save_aligned": True,
            "frame_range": {"mode": MODE_TRIM, "trim_start": 2, "trim_end": 3},
        },
        use_gpu=False,
    )
    res_t, errors_t = _exec_batch_worker(worker_trim)
    assert not errors_t and res_t["success"] == 1
    assert len(list((out_trim / "coral_pull_aligned").iterdir())) == 5


def test_batch_worker_ome_tiff_z_slice(tmp_path):
    ome_path = tmp_path / "coral.ome.tif"
    volume = np.stack([np.full((32, 32, 3), 20 + z * 25, dtype=np.uint8) for z in range(8)], axis=0)
    tifffile.imwrite(str(ome_path), volume, photometric="rgb", metadata={"axes": "ZYXC"})

    out_dir = tmp_path / "out_ome"
    worker = BatchWorker(
        [str(ome_path)],
        "custom",
        str(out_dir),
        {
            "format": "tif",
            "fusion_method": "none",
            "reg_methods": [],
            "save_aligned": True,
            "frame_range": {"mode": MODE_RANGE, "start": 3, "end": 6},
        },
        import_mode="ome_tiff",
        use_gpu=False,
    )
    res, errors = _exec_batch_worker(worker)
    assert not errors and res["success"] == 1
    aligned_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(aligned_dirs) == 1
    exported = sorted(p.name for p in aligned_dirs[0].iterdir())
    assert len(exported) == 4
    assert all(f"_Z{z:03d}" in name for z, name in zip(range(3, 7), exported))


def test_batch_worker_grouped_folder_frame_range(tmp_path):
    stack = _make_numbered_stack(tmp_path / "grouped", 10)
    out_dir = tmp_path / "out_grp"
    worker = BatchWorker(
        [str(stack)],
        "custom",
        str(out_dir),
        {
            "format": "png",
            "fusion_method": "openfocus_a",
            "reg_methods": [],
            "save_aligned": False,
            "group_size": 3,
            "group_overlap": 1,
            "frame_range": {"mode": MODE_RANGE, "start": 3, "end": 8},
        },
        use_gpu=False,
    )
    res, errors = _exec_batch_worker(worker)
    assert not errors and res["success"] == 1
    assert len(res["outputs"]) == 1 and os.path.isfile(res["outputs"][0])


# ---------------------------------------------------------------------------
# GUI & Interactive Preview Dialog tests
# ---------------------------------------------------------------------------

def test_batch_dialog_frame_range_controls_default_off_and_serialize(qapp, tmp_path):
    stack = _make_numbered_stack(tmp_path / "s1", 8)
    dlg = BatchProcessingDialog()
    try:
        ctrl = dlg.frame_range_controls
        assert not ctrl.chk_enable.isChecked()
        assert not ctrl.body.isVisible()
        assert not ctrl.btn_preview.isEnabled()
        assert dlg.get_processing_settings()["frame_range"] is None

        dlg.add_folders_to_list([str(stack)])
        assert ctrl.btn_preview.isEnabled()

        ctrl.chk_enable.setChecked(True)
        ctrl.start_spin.setValue(3)
        ctrl.end_spin.setValue(6)
        assert dlg.get_processing_settings()["frame_range"] == {"mode": MODE_RANGE, "start": 3, "end": 6}

        ctrl.mode_combo.setCurrentIndex(ctrl.mode_combo.findData(MODE_TRIM))
        ctrl.trim_start_spin.setValue(2)
        ctrl.trim_end_spin.setValue(1)
        assert dlg.get_processing_settings()["frame_range"] == {"mode": MODE_TRIM, "trim_start": 2, "trim_end": 1}
    finally:
        dlg.reject()
        dlg.deleteLater()
        qapp.processEvents()


def test_preview_dialog_loads_sharpness_curve_handles_drag_and_stack_jump(qapp, tmp_path):
    s1 = _make_numbered_stack(tmp_path / "t001", 10, sharp_range=(4, 6))
    s2 = _make_numbered_stack(tmp_path / "t002", 10, sharp_range=(3, 5))
    s3 = _make_numbered_stack(tmp_path / "t003", 8, sharp_range=(2, 4))
    descriptors = [
        PreviewStackDescriptor("folder", "t001", str(s1)),
        PreviewStackDescriptor("folder", "t002", str(s2)),
        PreviewStackDescriptor("folder", "t003", str(s3)),
    ]
    dlg = BatchFrameRangePreviewDialog(
        descriptors,
        BatchFrameRange(mode=MODE_RANGE, start=2, end=9),
        min_frames=2,
    )
    dlg.show()
    try:
        _wait_until(qapp, lambda: len(dlg._frame_names) == 10 and dlg.canvas.has_image())
        _wait_until(qapp, lambda: dlg.sharpness_curve.isVisible() and not dlg.lbl_sharpness_status.isVisible())

        # Sharpness curve peak should lie inside the sharp middle frames (4..6).
        vals = dlg.sharpness_curve._values
        assert len(vals) == 10
        peak_idx = int(np.argmax(vals))
        assert 4 <= peak_idx <= 6

        # Drag left handle on SubstackRangeSlider to index 4 (frame 5) -> previews frame 5 & updates spins.
        slider = dlg.range_slider
        target_x = slider._x_for_val(4)
        cy = slider.height() * 0.5
        press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(slider._x_for_val(1), cy), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        move = QMouseEvent(QEvent.Type.MouseMove, QPointF(target_x, cy), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        release = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(target_x, cy), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        slider.mousePressEvent(press)
        slider.mouseMoveEvent(move)
        slider.mouseReleaseEvent(release)

        assert dlg.result_range() == BatchFrameRange(mode=MODE_RANGE, start=5, end=9)
        assert dlg._current_index == 4

        # Switch to trim mode -> preserves the same visual interval (drop 4 leading, 1 trailing).
        dlg.mode_combo.setCurrentIndex(dlg.mode_combo.findData(MODE_TRIM))
        assert dlg.result_range() == BatchFrameRange(mode=MODE_TRIM, trim_start=4, trim_end=1)

        # Jump to last stack (8 frames) -> reloads cleanly without crashing.
        dlg.btn_last_stack.click()
        _wait_until(qapp, lambda: len(dlg._frame_names) == 8 and dlg.canvas.has_image())
        assert dlg.stack_combo.currentIndex() == 2

        dlg.accept()
        assert dlg.result() == QDialog.DialogCode.Accepted
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()
        assert not dlg._worker.isRunning()
