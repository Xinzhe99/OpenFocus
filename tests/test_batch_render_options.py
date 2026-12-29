"""Regression tests for Render Settings parity in Batch Processing."""
from __future__ import annotations

import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


def _make_host_window(**overrides):
    from PyQt6.QtWidgets import QWidget

    host = QWidget()
    defaults = dict(
        current_fusion_method=lambda: "openfocus_b",
        current_alignment_method=lambda: "openfocus",
        fusion_parameters_for=lambda _m: {},
        registration_parameters_for=lambda _a: {},
        brightness_option_for=lambda key, _m: key == "exposure_match",
        stack_reverse_order=True,
        auto_defect_repair=True,
        exposure_match=True,
        exposure_match_rgb=True,
        sharpen_output=True,
        sharpen_strength=85,
        defect_mask_path="",
        sensor_denoise=True,
        strip_exif_on_export=False,
        scale_bar_enabled=False,
        experimental_features=False,
    )
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(host, k, v)
    return host


def test_batch_options_tab_exposes_and_seeds_all_render_settings(qapp, tmp_path):
    from dialogs.batch import BatchProcessingDialog

    mask_file = tmp_path / "mask.png"
    cv2.imwrite(str(mask_file), np.zeros((32, 32), dtype=np.uint8))
    host = _make_host_window(defect_mask_path=str(mask_file))
    dialog = BatchProcessingDialog(host)
    try:
        dialog.show()
        qapp.processEvents()

        # Sensor cleanup must live in the visible Options tab, NOT in hidden legacy controls.
        assert not dialog.sensor_cleanup.isAncestorOf(dialog._hidden_legacy_controls)
        assert not dialog._hidden_legacy_controls.isAncestorOf(dialog.sensor_cleanup)
        assert not dialog.sensor_cleanup.isHidden()

        # All Render Settings checkboxes/fields seeded from parent window.
        assert dialog.chk_reverse_order.isChecked() is True
        assert dialog.chk_auto_defect_repair.isChecked() is True
        assert dialog.chk_exposure_match.isChecked() is True
        assert dialog.chk_exposure_match_rgb.isChecked() is True
        assert not dialog.exposure_match_rgb_row.isHidden()
        assert dialog.exposure_match_rgb_row.isEnabled() is True
        assert dialog.sensor_cleanup.path.text() == str(mask_file)
        assert dialog.sensor_cleanup.denoise.isChecked() is True
        assert dialog.chk_sharpen_output.isChecked() is True
        assert dialog.sharpen_strength_spin.value() == 85

        # Toggling exposure_match hides/disables exposure_match_rgb_row.
        dialog.chk_exposure_match.setChecked(False)
        assert dialog.exposure_match_rgb_row.isHidden()
        assert dialog.exposure_match_rgb_row.isEnabled() is False
        dialog.chk_exposure_match.setChecked(True)
        assert not dialog.exposure_match_rgb_row.isHidden()
        assert dialog.exposure_match_rgb_row.isEnabled() is True

        # get_processing_settings propagates all options consistently.
        settings = dialog.get_processing_settings()
        runtime = settings["runtime_settings"]
        assert settings["auto_defect_repair"] is True
        assert runtime["auto_defect_repair"] is True
        assert runtime["exposure_match_rgb"] is True
        assert settings["defect_mask_path"] == str(mask_file)
        assert settings["sensor_denoise"] is True

        # Switching to Align-only disables sensor denoise but keeps auto defect repair & mask enabled.
        dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData("none"))
        assert dialog.chk_auto_defect_repair.isEnabled() is True
        assert dialog.sensor_cleanup.path.isEnabled() is True
        assert dialog.sensor_cleanup.denoise.isEnabled() is False
    finally:
        dialog.close()
        dialog.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_stream_batch_bridge_declines_auto_defect_repair_and_exposure_rgb(monkeypatch):
    from core import _stream_batch_bridge

    captured = {}

    def fake_check(**kwargs):
        captured.update(kwargs)
        return False

    monkeypatch.setattr(_stream_batch_bridge, "check_streaming_eligibility", fake_check)
    worker = SimpleNamespace(
        exposure_match=True,
        exposure_match_rgb=True,
        exposure_reference_index=None,
        use_gpu=False,
        registration_parameters={},
        _resolve_tile_kwargs=lambda _m: {"tile_enabled": False, "tile_threshold": 0},
    )
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(3)]
    res = _stream_batch_bridge.try_stream_batch_align_fuse(
        worker, frames, "openfocus_b",
        {"save_aligned": False},
        {"auto_defect_repair": True, "sort_mode": "asc", "base_frame": "none"},
        steps=("openfocus",),
    )
    assert res is None
    assert captured["auto_defect_repair"] is True
    assert captured["exposure_match_rgb"] is True
    assert captured["allow_exposure_match_rgb"] is False


def test_batch_worker_executes_auto_defect_repair(tmp_path):
    from ui.workers._batch_workers import BatchWorker

    stack_dir = tmp_path / "stack_hot_px"
    out_dir = tmp_path / "out"
    stack_dir.mkdir()
    out_dir.mkdir()

    # Build a 4-frame stack with a persistent bright hot pixel at (32, 32).
    rng = np.random.default_rng(7)
    base = np.full((64, 64, 3), 80, dtype=np.uint8)
    for idx in range(4):
        frame = base.copy()
        # Add mild texture away from the hot pixel so fusion runs cleanly.
        frame[4:16, 4:16] = rng.integers(50, 120, size=(12, 12, 3), dtype=np.uint8)
        frame[32, 32] = (255, 255, 255)
        cv2.imwrite(str(stack_dir / f"f_{idx:02d}.png"), frame)

    worker = BatchWorker(
        [str(stack_dir)],
        output_type="custom",
        output_path=str(out_dir),
        processing_settings={
            "format": "png",
            "fusion_method": "openfocus_b",
            "fusion_params": {},
            "reg_methods": [],
            "alignment": "none",
            "save_aligned": False,
            "auto_defect_repair": True,
            "runtime_settings": {
                "exposure_match": False,
                "exposure_match_rgb": False,
                "auto_defect_repair": True,
                "base_frame": "none",
                "sort_mode": "asc",
                "sharpen_output": False,
            },
        },
        use_gpu=False,
    )
    worker.run()
    assert len(worker.written_paths) == 1
    assert os.path.isfile(worker.written_paths[0])
    fused = cv2.imread(worker.written_paths[0], cv2.IMREAD_UNCHANGED)
    assert fused is not None
    # Persistent hot pixel (255, 255, 255) must be repaired back near the ~80 neighborhood.
    assert int(fused[32, 32].max()) < 140, f"hot pixel was not repaired: {fused[32, 32]}"
