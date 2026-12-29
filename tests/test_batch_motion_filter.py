"""Tests for C++17 static-stack motion scoring, Batch UI controls, and BatchWorker skipping."""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import pytest

from core import _native
from core.stack_motion import (
    BatchMotionFilter,
    MOTION_PRESET_BALANCED,
    MOTION_PRESET_RELAXED,
    MOTION_PRESET_STRICT,
    score_batch_source,
    score_thumbnails,
    source_cache_key,
)


def _make_scene(shift_x: int = 0, shift_y: int = 0, blur_sigma: float = 0.0, gain: float = 1.0) -> np.ndarray:
    img = np.full((120, 160, 3), 60, dtype=np.uint8)
    cv2.circle(img, (50 + shift_x, 55 + shift_y), 18, (220, 190, 80), -1)
    cv2.rectangle(img, (90 + shift_x, 35 + shift_y), (125 + shift_x, 85 + shift_y), (180, 230, 120), -1)
    cv2.circle(img, (80 + shift_x, 90 + shift_y), 10, (240, 120, 160), -1)
    if blur_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    if gain != 1.0:
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return img


def test_motion_score_cpp_matches_python_and_separates_defocus_from_motion(monkeypatch):
    static_defocus = [
        cv2.cvtColor(_make_scene(0, 0, blur_sigma=s, gain=g), cv2.COLOR_BGR2GRAY)
        for s, g in ((0.0, 0.90), (0.8, 0.96), (1.6, 1.00), (2.4, 1.06), (3.2, 1.12))
    ]
    moving = [
        cv2.cvtColor(_make_scene(dx, dy, blur_sigma=0.6), cv2.COLOR_BGR2GRAY)
        for dx, dy in ((0, 0), (5, 2), (12, 4), (20, 7), (28, 10))
    ]

    cpp_static = score_thumbnails(static_defocus)
    cpp_moving = score_thumbnails(moving)
    assert cpp_static is not None and cpp_moving is not None
    assert cpp_static < 12.0, f"Static defocused+drifted stack scored too high: {cpp_static}"
    assert cpp_moving > 30.0, f"Moving stack scored too low: {cpp_moving}"

    # Verify exact parity with Python fallback
    monkeypatch.setattr(_native, "misc_kernel", lambda _name: None)
    py_static = score_thumbnails(static_defocus)
    py_moving = score_thumbnails(moving)
    assert abs(cpp_static - py_static) < 0.25
    assert abs(cpp_moving - py_moving) < 0.25


def test_motion_filter_dialog_realtime_slider_badges_and_override(qapp, tmp_path):
    from PyQt6.QtWidgets import QWidget
    from dialogs.batch import BatchProcessingDialog

    static_dir = tmp_path / "stack_static"
    moving_dir = tmp_path / "stack_moving"
    static_dir.mkdir()
    moving_dir.mkdir()
    for i, s in enumerate((0.0, 0.8, 1.5, 2.2, 3.0)):
        cv2.imwrite(str(static_dir / f"z{i:02d}.png"), _make_scene(0, 0, blur_sigma=s))
    for i, dx in enumerate((0, 6, 14, 22, 30)):
        cv2.imwrite(str(moving_dir / f"z{i:02d}.png"), _make_scene(dx, dx // 2))

    host = QWidget()
    host.current_fusion_method = lambda: "openfocus_b"
    host.current_alignment_method = lambda: "none"
    host.fusion_parameters_for = lambda _m: {}
    host.registration_parameters_for = lambda _a: {}
    host.brightness_option_for = lambda _k, _m: False
    host.strip_exif_on_export = False
    host.scale_bar_enabled = False
    host.experimental_features = False

    dlg = BatchProcessingDialog(host)
    try:
        dlg.add_folders_to_list([str(static_dir), str(moving_dir)])
        ctrl = dlg.motion_filter_controls
        ctrl.chk_enabled.setChecked(True)

        # Wait for lightweight async background scan to finish
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            qapp.processEvents()
            _sk, scored, total = ctrl.summary_counts()
            if not ctrl._scanning and scored == total == 2:
                break
            time.sleep(0.02)

        skipped, scored, total = ctrl.summary_counts()
        assert total == 2 and scored == 2
        assert skipped == 1
        static_key = source_cache_key(str(static_dir))
        moving_key = source_cache_key(str(moving_dir))
        assert not ctrl.will_skip_key(static_key)
        assert ctrl.will_skip_key(moving_key)

        # Slider drag updates skip count instantaneously without rescanning
        ctrl.threshold_slider.setValue(100)
        assert ctrl.summary_counts()[0] == 0
        ctrl.threshold_slider.setValue(MOTION_PRESET_BALANCED)
        assert ctrl.summary_counts()[0] == 1

        # Presets sync slider & spinbox
        ctrl.preset_combo.setCurrentIndex(ctrl.preset_combo.findData("strict"))
        assert ctrl.threshold_spin.value() == MOTION_PRESET_STRICT
        ctrl.preset_combo.setCurrentIndex(ctrl.preset_combo.findData("relaxed"))
        assert ctrl.threshold_spin.value() == MOTION_PRESET_RELAXED
        ctrl.preset_combo.setCurrentIndex(ctrl.preset_combo.findData("balanced"))
        assert ctrl.threshold_spin.value() == MOTION_PRESET_BALANCED

        # Manual keep override keeps moving stack and updates badge & skip count
        ctrl.toggle_keep_override(moving_key)
        assert not ctrl.will_skip_key(moving_key)
        assert ctrl.summary_counts()[0] == 0
        ctrl.toggle_keep_override(moving_key)
        assert ctrl.will_skip_key(moving_key)

        settings = dlg.get_processing_settings()
        assert settings["motion_filter"]["enabled"] is True
        assert settings["motion_filter"]["max_motion"] == float(MOTION_PRESET_BALANCED)
        assert moving_key in settings["motion_scores"]
    finally:
        dlg.motion_filter_controls.stop_scan()
        dlg.close()
        dlg.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_batch_worker_skips_moving_stack_and_processes_static_stack(tmp_path):
    from ui.workers._batch_workers import BatchWorker

    static_dir = tmp_path / "stack_static"
    moving_dir = tmp_path / "stack_moving"
    out_dir = tmp_path / "out"
    for d in (static_dir, moving_dir, out_dir):
        d.mkdir()
    for i, s in enumerate((0.0, 0.8, 1.5, 2.2, 3.0)):
        cv2.imwrite(str(static_dir / f"z{i:02d}.png"), _make_scene(0, 0, blur_sigma=s))
    for i, dx in enumerate((0, 6, 14, 22, 30)):
        cv2.imwrite(str(moving_dir / f"z{i:02d}.png"), _make_scene(dx, dx // 2))

    # Sanity-check direct folder scoring
    assert score_batch_source(str(static_dir)) < 15.0
    assert score_batch_source(str(moving_dir)) > 25.0

    results_box = {}
    worker = BatchWorker(
        [str(static_dir), str(moving_dir)],
        output_type="custom",
        output_path=str(out_dir),
        processing_settings={
            "format": "png",
            "fusion_method": "openfocus_b",
            "fusion_params": {},
            "reg_methods": [],
            "alignment": "none",
            "save_aligned": False,
            "motion_filter": BatchMotionFilter(enabled=True, max_motion=25.0).to_dict(),
            "runtime_settings": {
                "exposure_match": False,
                "base_frame": "none",
                "sort_mode": "asc",
                "sharpen_output": False,
            },
        },
        use_gpu=False,
    )
    worker.finished.connect(lambda res: results_box.update(res))
    worker.run()

    assert results_box["counts"]["success"] == 1
    assert results_box["counts"]["skipped_motion"] == 1
    assert results_box["counts"]["failed"] == 0
    assert results_box["retry_tasks"] == []
    assert len(worker.written_paths) == 1
    assert os.path.basename(worker.written_paths[0]).startswith("stack_static")
    statuses = {t["name"]: t["status"] for t in results_box["tasks"]}
    assert statuses == {"stack_static": "success", "stack_moving": "skipped_motion"}
