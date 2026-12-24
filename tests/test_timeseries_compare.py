"""Comprehensive tests for the Time-Series Fused vs. Unfused Comparison Video Tool."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QMimeData, QPointF, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import QMainWindow, QMessageBox

from core import timeseries_compare as tc
from core.stack_video_export import VideoExportCancelled, VideoExportOptions
from utils.image_utils import imwrite_auto


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert vw.isOpened()
    for frame in frames:
        vw.write(frame)
    vw.release()


def _make_dataset(root: Path, *, w: int = 128, h: int = 96):
    raw_dir = root / "raw"
    fused_dir = root / "fused"
    raw_dir.mkdir()
    fused_dir.mkdir()

    # stack_2 (folder, 4 frames), stack_10 (video, 6 frames), stack_3 (folder, 1 frame),
    # stack_missing (unmatched raw), stack_empty (empty dir), .hidden (ignored)
    s2 = raw_dir / "stack_2"
    s2.mkdir()
    for z in range(4):
        img = np.full((h, w, 3), (20 + z * 50, 30, 40), dtype=np.uint8)
        imwrite_auto(str(s2 / f"20261224_120000_z{z + 1}.png"), img)
    (s2 / ".DS_Store").write_bytes(b"junk")

    # Video stack with distinct per-frame intensity
    vid_frames = [np.full((h, w, 3), (30, 20 + z * 35, 60), dtype=np.uint8) for z in range(6)]
    _write_video(raw_dir / "stack_10.avi", vid_frames)

    # Single-frame stack
    s3 = raw_dir / "stack_3"
    s3.mkdir()
    imwrite_auto(str(s3 / "frame_01.png"), np.full((h, w, 3), (80, 90, 100), dtype=np.uint8))

    # Unmatched raw stack (user deleted poor fused image)
    sm = raw_dir / "stack_missing"
    sm.mkdir()
    imwrite_auto(str(sm / "img_01.png"), np.full((h, w, 3), 120, dtype=np.uint8))

    # Empty folder + hidden folder + _aligned sibling folder (must be ignored)
    (raw_dir / "stack_empty").mkdir()
    (raw_dir / ".hidden_dir").mkdir()
    (raw_dir / "stack_2_aligned").mkdir()

    # Fused images: exact, batch-suffix (_fused, _dmap), and orphan
    imwrite_auto(str(fused_dir / "stack_2_fused.png"), np.full((h - 8, w - 10, 3), (180, 190, 200), dtype=np.uint8))
    imwrite_auto(str(fused_dir / "stack_3_dmap.png"), np.full((h - 6, w - 6, 3), (170, 180, 190), dtype=np.uint8))
    imwrite_auto(str(fused_dir / "stack_10.png"), np.full((h - 10, w - 12, 3), (160, 170, 180), dtype=np.uint8))
    imwrite_auto(str(fused_dir / "orphan_fused.png"), np.full((h, w, 3), 50, dtype=np.uint8))
    return raw_dir, fused_dir


def test_scan_and_match_natural_order_suffixes_and_mismatches(tmp_path):
    raw_dir, fused_dir = _make_dataset(tmp_path)
    report = tc.scan_and_match(str(raw_dir), str(fused_dir))

    # Natural order: stack_2, stack_3, stack_10
    assert [p.name for p in report.pairs] == ["stack_2", "stack_3", "stack_10"]
    assert [p.rule for p in report.pairs] == ["suffix", "suffix", "exact"]
    assert [p.raw.frame_count for p in report.pairs] == [4, 1, 6]
    assert len(report.single_layer_pairs) == 1 and report.single_layer_pairs[0].name == "stack_3"

    # Unmatched raw & empty folder & unmatched fused detected
    assert [r.name for r in report.unmatched_raw] == ["stack_missing"]
    assert [r.name for r in report.invalid_raw] == ["stack_empty"]
    assert [f.name for f in report.unmatched_fused] == ["orphan_fused.png"]
    assert report.has_mismatches
    assert report.signature() == tc.scan_and_match(str(raw_dir), str(fused_dir)).signature()


def test_match_batch_suffix_pyramid_prefix_duplicates_and_zero_matches(tmp_path):
    raws = [
        tc.RawStack("tp_01", str(tmp_path / "tp_01"), tc.KIND_FOLDER, ("a.png",), 3),
        tc.RawStack("tp_01.mp4", str(tmp_path / "tp_01.mp4"), tc.KIND_VIDEO, (), 3),  # duplicate key
        tc.RawStack("tp_02", str(tmp_path / "tp_02"), tc.KIND_FOLDER, ("b.png",), 3),
    ]
    fuseds = [
        tc.FusedImage("tp_01_pyramid.png", str(tmp_path / "tp_01_pyramid.png")),
        tc.FusedImage("tp_01_pyramid.jpg", str(tmp_path / "tp_01_pyramid.jpg")),  # duplicate key
        tc.FusedImage("lab_tp_02_OpenFocusB.tif", str(tmp_path / "lab_tp_02_OpenFocusB.tif")),
    ]
    rep = tc.match_stacks(raws, fuseds)
    assert [(p.name, p.rule) for p in rep.pairs] == [("tp_01", "suffix"), ("tp_02", "prefix")]
    assert len(rep.duplicate_raw) == 1
    assert len(rep.duplicate_fused) == 1

    # Zero matches
    empty = tc.match_stacks([raws[0]], [tc.FusedImage("unrelated.png", str(tmp_path / "unrelated.png"))])
    assert empty.pairs == ()
    assert len(empty.unmatched_raw) == 1 and len(empty.unmatched_fused) == 1


def test_layer_selection_index_clamping_and_percent():
    assert tc.resolve_layer(10, "index", 1) == 0
    assert tc.resolve_layer(10, "index", 5) == 4
    assert tc.resolve_layer(3, "index", 99) == 2  # clamped to last layer
    assert tc.resolve_layer(1, "index", 10) == 0
    assert tc.resolve_layer(11, "percent", 0.0) == 0
    assert tc.resolve_layer(11, "percent", 50.0) == 5
    assert tc.resolve_layer(11, "percent", 100.0) == 10
    assert tc.resolve_layer(1, "percent", 50.0) == 0


def test_alignment_center_crop_scale_fill_and_bitdepth_normalization():
    # Center-crop preserves 1:1 center pixels
    src = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(80, 100, 3)
    cropped = tc.fit_panel(src, 60, 40, scale=False)
    assert cropped.shape == (40, 60, 3)
    assert np.array_equal(cropped, src[20:60, 20:80])

    # Fallback when raw is smaller than target (centered on canvas)
    small = np.full((30, 40, 3), 200, dtype=np.uint8)
    padded = tc.fit_panel(small, 60, 50, scale=False)
    assert padded.shape == (50, 60, 3)
    assert padded[25, 30, 0] == 200 and padded[0, 0, 0] == 0

    # Scale-fill resizes then crops
    scaled = tc.fit_panel(src, 50, 40, scale=True)
    assert scaled.shape == (40, 50, 3)

    # 16-bit, grayscale, BGRA, float32 normalization
    u16 = np.full((20, 30, 3), 65535, dtype=np.uint16)
    assert tc.to_bgr8(u16).dtype == np.uint8 and tc.to_bgr8(u16)[0, 0, 0] == 255
    gray = np.full((20, 30), 123, dtype=np.uint8)
    assert tc.to_bgr8(gray).shape == (20, 30, 3) and tc.to_bgr8(gray)[0, 0, 1] == 123
    bgra = np.full((20, 30, 4), (100, 150, 200, 255), dtype=np.uint8)
    assert tc.to_bgr8(bgra).shape == (20, 30, 3) and tuple(tc.to_bgr8(bgra)[0, 0]) == (100, 150, 200)
    flt = np.full((20, 30, 3), 0.5, dtype=np.float32)
    assert tc.to_bgr8(flt).dtype == np.uint8 and abs(int(tc.to_bgr8(flt)[0, 0, 0]) - 128) <= 1


def test_synchronized_scalebar_label_watermark_and_badges_pixel_verified(tmp_path):
    raw_dir, fused_dir = _make_dataset(tmp_path, w=320, h=240)
    report = tc.scan_and_match(str(raw_dir), str(fused_dir))
    panel_size = tc.common_panel_size(report.pairs)
    assert panel_size == (308, 230)

    # Render onto identical uniform backgrounds to pixel-verify scale bar + label + watermark identity
    settings = tc.AnnotationSettings(
        scale_bar={"px_um": 0.5, "position": "bottom-right", "color": "white"},
        label=tc.LabelStyle(enabled=True, text="TP {value}/{frames} · {date}", position="top-left", size_percent=5.0, transparent_bg=False),
        badges=tc.BadgeStyle(enabled=True, raw_text="RAW L{layer}", fused_text="FUSED", position="auto"),
        watermark={"text": "OpenFocus", "mode": "single", "position": "center", "opacity": 0.5, "size_percent": 5.0},
    )
    annotator = tc.PanelAnnotator(308, 230, settings)
    info = tc.TimepointInfo(number=2, total=5, layer=3, layers=6, meta={"date": "2026-12-24"})
    raw_canvas = np.full((230, 308, 3), 40, dtype=np.uint8)
    fused_canvas = np.full((230, 308, 3), 40, dtype=np.uint8)
    raw_out = annotator.burn(raw_canvas, "raw", info)
    fused_out = annotator.burn(fused_canvas, "fused", info)

    # Scale bar region (bottom-right) must be pixel-identical on both sides and visibly drawn
    x0, y0, x1, y1 = annotator._bar_bounds
    assert np.array_equal(raw_out[y0:y1, x0:x1], fused_out[y0:y1, x0:x1])
    assert raw_out[y0:y1, x0:x1].max() > 200

    # Synchronized label region (top-left) must be pixel-identical on both sides and visibly drawn
    assert np.array_equal(raw_out[:50, :180], fused_out[:50, :180])
    assert raw_out[:50, :180].max() > 200

    # Center watermark region must be pixel-identical on both sides and visibly drawn
    assert np.array_equal(raw_out[85:145, 70:240], fused_out[85:145, 70:240])
    assert raw_out[85:145, 70:240].max() > 80

    # Auto-placed badges should land in top-right (avoiding top-left label & bottom-right scale bar) and differ between panels
    assert not np.array_equal(raw_out[:50, 180:], fused_out[:50, 180:])


@pytest.mark.parametrize("layout", tc.LAYOUTS)
def test_all_six_export_modes_swap_slice_and_save_frame(tmp_path, layout):
    raw_dir, fused_dir = _make_dataset(tmp_path, w=131, h=97)  # odd dims test even alignment
    report = tc.scan_and_match(str(raw_dir), str(fused_dir))
    sliced = tc.slice_pairs(report.pairs, start=1, end=3, stride=1)
    assert len(sliced) == 3

    settings = tc.RenderSettings(
        layout=layout,
        layer_mode="percent",
        layer_value=50.0,
        align_mode="center_crop",
        swap_sides=(layout == "side_by_side"),
        wipe_motion="ping_pong",
        wipe_period=1.0,
        annotations=tc.AnnotationSettings(
            scale_bar={"px_um": 1.0, "position": "bottom-right", "color": "white"},
            label=tc.LabelStyle(enabled=True, text="{value}/{frames}", position="top-left"),
            badges=tc.BadgeStyle(enabled=True),
        ),
    )
    out_file = tmp_path / f"cmp_{layout}.mp4"
    res = tc.export_comparison_video(
        sliced, str(out_file), settings,
        VideoExportOptions(fps=10.0, container="mp4", quality="balanced", resolution="original"),
        hold_frames=2,
    )
    assert res.width % 2 == 0 and res.height % 2 == 0
    assert res.frames == 6
    if layout == "dual_streams":
        assert len(res.paths) == 2
        assert res.paths[0].endswith("_single_layer.mp4") and res.paths[1].endswith("_fused.mp4")
    else:
        assert len(res.paths) == 1

    # Verify every exported video is readable and has exact matching dimensions & frame count
    for path in res.paths:
        assert os.path.isfile(path) and os.path.getsize(path) > 0
        cap = cv2.VideoCapture(path)
        try:
            assert cap.isOpened()
            read_frames = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                assert frame.shape[:2] == (res.height, res.width)
                read_frames += 1
            assert read_frames == res.frames
        finally:
            cap.release()

    # Save current comparison frame
    if layout == "side_by_side":
        still = tc.save_comparison_frame(sliced[0], str(tmp_path / "still.png"), settings, number=1, total=3)
        assert os.path.isfile(still) and os.path.getsize(still) > 0


def test_export_cancellation_cleans_up_dual_stream_partial_files(tmp_path):
    raw_dir, fused_dir = _make_dataset(tmp_path, w=128, h=96)
    report = tc.scan_and_match(str(raw_dir), str(fused_dir))
    out_base = tmp_path / "cancelled.mp4"
    calls = 0

    def cancel_after_first() -> bool:
        nonlocal calls
        calls += 1
        return calls > 4

    with pytest.raises(VideoExportCancelled):
        tc.export_comparison_video(
            report.pairs, str(out_base), tc.RenderSettings(layout="dual_streams"),
            VideoExportOptions(fps=10.0, container="mp4"), hold_frames=3,
            should_cancel=cancel_after_first, max_workers=1,
        )
    for target in tc.output_paths(str(out_base), "dual_streams"):
        assert not os.path.exists(target)
    assert not list(tmp_path.glob(".openfocus-video-*"))


def _wait_until(qapp, pred, timeout: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return pred()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_dialog_qt_smoke_drag_drop_scrubbing_and_mismatch_confirm(qapp, tmp_path, monkeypatch, theme):
    from dialogs.timeseries_compare import TimeseriesCompareDialog
    from ui.styles import build_stylesheet

    raw_dir, fused_dir = _make_dataset(tmp_path, w=128, h=96)
    host = QMainWindow()
    host.ui_theme = theme
    host.theme_mode = theme
    host.scale_bar_enabled = True
    host.scale_um_per_px_manual = 0.5
    qapp.setStyleSheet(build_stylesheet(theme))

    prompts: list[str] = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: (prompts.append("asked"), QMessageBox.StandardButton.Yes)[1])

    dlg = TimeseriesCompareDialog(host)
    dlg.resize(1040, 700)
    dlg.show()
    qapp.processEvents()
    try:
        # Drag-and-drop raw folder onto left half of canvas, fused folder onto right half
        def drop_on_canvas(folder: Path, x_ratio: float):
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(folder))])
            pos = QPointF(dlg.canvas.width() * x_ratio, dlg.canvas.height() * 0.5)
            enter = QDragEnterEvent(pos.toPoint(), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            dlg.canvas.dragEnterEvent(enter)
            assert enter.isAccepted()
            drop = QDropEvent(pos, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            dlg.canvas.dropEvent(drop)
            assert drop.isAccepted()

        drop_on_canvas(raw_dir, 0.2)
        assert dlg.raw_path_edit.text() == os.path.normpath(str(raw_dir))
        drop_on_canvas(fused_dir, 0.8)
        assert dlg.fused_path_edit.text() == os.path.normpath(str(fused_dir))

        assert _wait_until(qapp, lambda: len(dlg._report.pairs) == 3 and not dlg._preview_busy and dlg.canvas._pixmap is not None)
        assert prompts == ["asked"]
        assert dlg.mismatch_btn.isEnabled()
        assert dlg.export_btn.isEnabled()

        # Scrub timepoint and focus layer
        dlg.tp_slider.setValue(3)
        dlg.layer_mode_combo.setCurrentIndex(1)  # percent
        dlg.layer_slider.setValue(60)
        assert _wait_until(qapp, lambda: not dlg._preview_busy)

        # Switch to wipe and drag split
        wipe_idx = dlg.layout_combo.findData("wipe")
        dlg.layout_combo.setCurrentIndex(wipe_idx)
        dlg._on_canvas_wipe_drag(0.35)
        assert dlg.wipe_split_slider.value() == 35

        # Swap paths button
        dlg._swap_paths()
        assert dlg.raw_path_edit.text() == os.path.normpath(str(fused_dir))
        assert dlg.fused_path_edit.text() == os.path.normpath(str(raw_dir))
    finally:
        dlg.close()
        dlg.deleteLater()
        host.deleteLater()
        qapp.processEvents()


def test_menu_and_command_finder_expose_timeseries_compare(qapp):
    from dialogs.command_finder import CommandFinder
    from ui.menus import setup_menus

    # Minimal stub main window matching tests/test_menu_translations.py pattern
    class _DummyMgr:
        def __getattr__(self, _name):
            return lambda *_a, **_k: None

    win = QMainWindow()
    for attr in ("source_manager", "export_manager", "output_manager", "render_manager", "label_manager"):
        setattr(win, attr, _DummyMgr())
    for method in (
        "open_folder_dialog", "open_video_dialog", "open_project_dialog", "save_project_dialog",
        "open_template_dialog", "save_template_dialog", "undo", "redo", "flip_stack", "resize_all_images",
        "show_retouch_dialog", "show_standalone_retouch", "show_batch_processing_dialog",
        "show_compare_dialog", "show_depth_map_dialog", "show_scale_bar_dialog", "remove_scale_bar",
        "show_watermark_dialog", "remove_watermark", "show_advanced_settings_dialog", "set_use_gpu",
        "apply_theme", "set_ui_font_size", "set_language", "restore_default_settings",
        "show_account_dialog", "show_feedback_dialog", "show_contact_info",
        "check_for_updates", "install_update_now",
    ):
        setattr(win, method, lambda *_a, **_k: None)
    setup_menus(win)
    assert "action_timeseries_compare" in win.ui_objs
    finder = CommandFinder(win)
    try:
        actions = [row[1] for row in finder._rows]
        assert win.ui_objs["action_timeseries_compare"] in actions
    finally:
        finder.close()
        finder.deleteLater()
        win.deleteLater()
        qapp.processEvents()
