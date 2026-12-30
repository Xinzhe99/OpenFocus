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


def test_fast_mkv_mjpg_probe_seek_pixel_match_and_fallback(tmp_path):
    from core._mkv_mjpg_fast import probe_mkv_mjpg, read_mkv_mjpg_frame

    mkv_path = tmp_path / "stack.mkv"
    frames = []
    for i in range(8):
        img = np.zeros((96, 128, 3), dtype=np.uint8)
        img[:, :, 0] = (i * 30 + 15) % 256
        img[:, :, 1] = (255 - i * 25) % 256
        img[10:40, 20:80, 2] = 200
        frames.append(img)
    _write_video(mkv_path, frames)

    probed = probe_mkv_mjpg(str(mkv_path))
    assert probed == (8, 128, 96)

    # Verify pixel equivalence against cv2.VideoCapture across several indices + out-of-range clamp
    cap = cv2.VideoCapture(str(mkv_path))
    try:
        for idx in (0, 3, 7):
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, ref = cap.read()
            assert ok and ref is not None
            fast = read_mkv_mjpg_frame(str(mkv_path), idx)
            assert fast is not None and fast.shape == ref.shape
            # Allow tiny IDCT / 4:2:0 chroma-upsampling edge diffs between FFmpeg and libjpeg-turbo
            assert float(np.mean(np.abs(fast.astype(np.int16) - ref.astype(np.int16)))) < 2.0
            assert int(np.max(np.abs(fast[50:90, 50:120].astype(np.int16) - ref[50:90, 50:120].astype(np.int16)))) <= 3
        clamped = read_mkv_mjpg_frame(str(mkv_path), 99)
        assert clamped is not None and np.array_equal(clamped, read_mkv_mjpg_frame(str(mkv_path), 7))
    finally:
        cap.release()

    # Non-MKV (.avi) and non-MJPEG (.mkv with MP4V) must cleanly return None and fall back via read_raw_layer
    avi_path = tmp_path / "stack.avi"
    _write_video(avi_path, frames[:3])
    assert probe_mkv_mjpg(str(avi_path)) is None
    assert read_mkv_mjpg_frame(str(avi_path), 1) is None

    mp4v_mkv = tmp_path / "mp4v.mkv"
    vw = cv2.VideoWriter(str(mp4v_mkv), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 96))
    if vw.isOpened():
        for f in frames[:3]:
            vw.write(f)
        vw.release()
        assert probe_mkv_mjpg(str(mp4v_mkv)) is None
        assert read_mkv_mjpg_frame(str(mp4v_mkv), 1) is None
        stack = tc.RawStack("mp4v.mkv", str(mp4v_mkv), tc.KIND_VIDEO, (), 3, 128, 96)
        fb = tc.read_raw_layer(stack, 1)
        assert fb.shape == (96, 128, 3)


def test_fast_decode_still_bitdepths_alpha_gray_and_exif_rotation(tmp_path):
    from PIL import Image
    from core.image_loader import decode_image

    # 8-bit BGR PNG
    p8 = tmp_path / "bgr8.png"
    img8 = np.full((32, 48, 3), (12, 34, 56), dtype=np.uint8)
    cv2.imwrite(str(p8), img8)
    assert np.array_equal(tc.decode_still(str(p8)), img8)

    # 16-bit PNG
    p16 = tmp_path / "bgr16.png"
    img16 = np.full((32, 48, 3), (0, 32768, 65535), dtype=np.uint16)
    cv2.imwrite(str(p16), img16)
    d16 = tc.decode_still(str(p16))
    assert d16.dtype == np.uint8 and np.array_equal(d16, tc.to_bgr8(decode_image(str(p16), allow_transparent_png=True)))

    # BGRA transparent PNG (alpha premultiplication must match)
    pa = tmp_path / "bgra.png"
    bgra = np.full((24, 24, 4), (100, 150, 200, 128), dtype=np.uint8)
    cv2.imwrite(str(pa), bgra)
    da = tc.decode_still(str(pa))
    assert np.array_equal(da, tc.to_bgr8(decode_image(str(pa), allow_transparent_png=True)))

    # Grayscale PNG
    pg = tmp_path / "gray.png"
    cv2.imwrite(str(pg), np.full((24, 32), 77, dtype=np.uint8))
    dg = tc.decode_still(str(pg))
    assert dg.shape == (24, 32, 3) and int(dg[0, 0, 0]) == 77

    # EXIF-rotated JPEG (Orientation=6 -> 90 deg CW: 40x20 becomes 20x40)
    pj = tmp_path / "rot.jpg"
    pil_im = Image.new("RGB", (40, 20), (200, 50, 20))
    exif = pil_im.getexif()
    exif[274] = 6
    pil_im.save(str(pj), exif=exif)
    dj = tc.decode_still(str(pj))
    assert dj.shape == (40, 20, 3)


def test_cached_annotator_equivalence_and_custom_scalebar_font_size_scaling():
    from utils import scalebar

    # Verify cached scale bar matches scalebar.burn on both dark and bright backgrounds (color="auto")
    settings = tc.AnnotationSettings(
        scale_bar={"px_um": 0.5, "position": "bottom-right", "color": "auto"},
        label=tc.LabelStyle(enabled=True, text="TP {value}/{frames}", position="top-left", transparent_bg=False),
        badges=tc.BadgeStyle(enabled=True, raw_text="RAW", fused_text="FUSED", position="auto"),
    )
    ann = tc.PanelAnnotator(320, 240, settings)
    x0, y0, x1, y1 = ann._bar_bounds
    for bg_val in (30, 225):
        fast_panel = np.full((240, 320, 3), bg_val, dtype=np.uint8)
        ref_panel = fast_panel.copy()
        ann._burn_scale_bar(fast_panel)
        ref_roi = scalebar.burn(ref_panel[y0:y1, x0:x1], ann.scale_cfg, canvas_size=(320, 240), origin=(x0, y0))
        assert int(np.max(np.abs(fast_panel[y0:y1, x0:x1].astype(np.int16) - ref_roi.astype(np.int16)))) <= 1

    # Regression test: custom scale_bar font_size > 0 must scale proportionally across Original / Preview / 1080p
    orig_w, orig_h = 1603, 1103
    prev_w, prev_h = 1280, 881
    exp_w, exp_h = 958, 658
    sb_cfg = {"px_um": 0.5, "position": "bottom-right", "color": "white", "font_size": 70.0}
    ratios_font, ratios_bar = [], []
    for w, h in ((orig_w, orig_h), (prev_w, prev_h), (exp_w, exp_h)):
        a = tc.PanelAnnotator(w, h, tc.AnnotationSettings(scale_bar=sb_cfg), px_scale=orig_w / float(w))
        probe = np.zeros((h, w, 3), dtype=np.uint8)
        _, info = scalebar.draw_scale_bar_ex(
            probe, a.scale_cfg["px_um"], a.scale_cfg["position"], a.scale_cfg["color"],
            font_size=a.scale_cfg.get("font_size", 0.0),
        )
        ratios_font.append(info["font_size_px"] / float(h))
        ratios_bar.append(info["bar_px"] / float(w))
    assert max(ratios_font) - min(ratios_font) < 0.003
    assert max(ratios_bar) - min(ratios_bar) < 0.003

    # Regression tests: panel badge font size syncs with label.size_percent and respects transparent_bg
    trans_settings = tc.AnnotationSettings(
        label=tc.LabelStyle(enabled=True, text="TP 1", position="top-left", size_percent=6.0, transparent_bg=True),
        badges=tc.BadgeStyle(enabled=True, raw_text="RAW", fused_text="FUSED", position="top-right"),
    )
    t_ann = tc.PanelAnnotator(320, 240, trans_settings)
    assert t_ann._badge_px == t_ann._label_px
    bg_panel = np.full((240, 320, 3), 120, dtype=np.uint8)
    burned = t_ann.burn(bg_panel, "fused", tc.TimepointInfo(1, 1, 1, 1, {}))
    # Top-right badge area should NOT have an opaque dark box painted (min pixel stays >= 120 when fg=white on 120 bg)
    assert int(burned[:40, 220:].min()) == 120 and int(burned[:40, 220:].max()) > 200


def test_parallel_scan_defers_unmatched_videos_and_handles_corrupt_matched_video(tmp_path):
    raw_dir = tmp_path / "raw"
    fused_dir = tmp_path / "fused"
    raw_dir.mkdir()
    fused_dir.mkdir()
    frames = [np.full((64, 80, 3), i * 40, dtype=np.uint8) for i in range(4)]
    for idx in range(4):
        _write_video(raw_dir / f"tp_{idx:02d}.mkv", frames)
    # Unmatched corrupt video should NOT fail or block matching of valid pairs
    (raw_dir / "unmatched_bad.mkv").write_bytes(b"not a valid video")
    # Matched corrupt video should be demoted to invalid_raw
    (raw_dir / "tp_bad.mkv").write_bytes(b"corrupt")
    imwrite_auto(str(fused_dir / "tp_00.png"), frames[0])
    imwrite_auto(str(fused_dir / "tp_02.png"), frames[0])
    imwrite_auto(str(fused_dir / "tp_bad.png"), frames[0])

    rep = tc.scan_and_match(str(raw_dir), str(fused_dir))
    assert [p.name for p in rep.pairs] == ["tp_00", "tp_02"]
    assert all(p.raw.frame_count == 4 and p.raw.width == 80 and p.raw.height == 64 for p in rep.pairs)
    assert [r.name for r in rep.invalid_raw] == ["tp_bad.mkv"]
    assert [f.name for f in rep.unmatched_fused] == ["tp_bad.png"]


def test_multi_folder_scan_and_parent_container_descent(tmp_path):
    """Hourly raw folders + single or split fused folders (and parent-dir selection) all match cleanly."""
    day = tmp_path / "25"
    h09, h10, h11 = day / "09", day / "10", day / "11"
    fused_all = day / "fused_OpenFocusB"
    fused_extra = tmp_path / "fused_extra"
    for d in (h09, h10, h11, fused_all, fused_extra):
        d.mkdir(parents=True)

    img = np.full((64, 80, 3), 110, dtype=np.uint8)
    for hour_dir, name in ((h09, "20261225_090100"), (h10, "20261225_100200"), (h11, "20261225_110300")):
        sdir = hour_dir / name
        sdir.mkdir()
        imwrite_auto(str(sdir / "z01.png"), img)
        imwrite_auto(str(sdir / "z02.png"), img)

    # First two fused images in fused_all, third in fused_extra
    imwrite_auto(str(fused_all / "20261225_090100_fused.png"), img)
    imwrite_auto(str(fused_all / "20261225_100200_fused.png"), img)
    imwrite_auto(str(fused_extra / "20261225_110300_fused.png"), img)

    # 1. Explicit multi-folder lists on both sides (out-of-order input still sorts naturally)
    rep = tc.scan_and_match([str(h10), str(h11), str(h09)], [str(fused_all), str(fused_extra)])
    assert [p.name for p in rep.pairs] == ["20261225_090100", "20261225_100200", "20261225_110300"]
    assert not rep.has_mismatches

    # 2. Selecting parent day folder automatically descends into 09/10/11 and excludes fused_all
    rep_parent = tc.scan_and_match(str(day), [str(fused_all), str(fused_extra)])
    assert [p.name for p in rep_parent.pairs] == ["20261225_090100", "20261225_100200", "20261225_110300"]
    assert not rep_parent.has_mismatches


def test_dialog_multi_folder_drop_chips_remove_and_swap(qapp, tmp_path):
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    day = tmp_path / "25"
    h09, h10 = day / "09", day / "10"
    fused = day / "fused"
    for d in (h09, h10, fused):
        d.mkdir(parents=True)
    img = np.full((64, 80, 3), 120, dtype=np.uint8)
    for hd, name in ((h09, "tp_09"), (h10, "tp_10")):
        (hd / name).mkdir()
        imwrite_auto(str(hd / name / "z1.png"), img)
        imwrite_auto(str(fused / f"{name}_fused.png"), img)

    dlg = TimeseriesCompareDialog()
    dlg.show()
    qapp.processEvents()
    try:
        # Drop 2 folders at once onto raw input
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(h09)), QUrl.fromLocalFile(str(h10))])
        pos = QPointF(10, 10)
        dlg.raw_path_edit.dropEvent(QDropEvent(pos, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        assert dlg._folders_for("raw") == [os.path.normpath(str(h09)), os.path.normpath(str(h10))]
        assert dlg.raw_chips_bar.isVisible()

        dlg._set_folders("fused", [str(fused)])
        assert not dlg.fused_chips_bar.isVisible()
        assert _wait_until(qapp, lambda: len(dlg._report.pairs) == 2)
        assert [p.name for p in dlg._report.pairs] == ["tp_09", "tp_10"]

        # Remove one folder chip -> collapses chip bar and rescans to 1 pair
        dlg._remove_folder("raw", str(h10))
        assert dlg._folders_for("raw") == [os.path.normpath(str(h09))]
        assert not dlg.raw_chips_bar.isVisible()
        assert _wait_until(qapp, lambda: len(dlg._report.pairs) == 1 and dlg._report.pairs[0].name == "tp_09")

        # Add back and swap preserves full multi-folder list
        dlg._add_folders("raw", [str(h10)], scan=False)
        dlg._swap_paths()
        assert dlg._folders_for("fused") == [os.path.normpath(str(h09)), os.path.normpath(str(h10))]
        assert dlg._folders_for("raw") == [os.path.normpath(str(fused))]
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_common_panel_size_resists_extreme_crop_outliers():
    def _pair(i: int, rw: int, rh: int, fw: int, fh: int) -> tc.MatchedPair:
        return tc.MatchedPair(
            tc.RawStack(f"tp_{i}", f"/raw/{i}", tc.KIND_VIDEO, (), 10, rw, rh),
            tc.FusedImage(f"tp_{i}.png", f"/fused/{i}.png", fw, fh),
            "exact",
        )

    # Small stacks (< 5) preserve exact minimum
    small = [_pair(0, 1600, 1100, 1590, 1080), _pair(1, 1600, 1100, 720, 400)]
    assert tc.common_panel_size(small) == (720, 400)

    # Medium stacks (5..19) reject isolated < 75% median crop outliers
    medium = [_pair(i, 1600, 1100, 1590, 1080) for i in range(9)] + [_pair(9, 1600, 1100, 721, 398)]
    assert tc.common_panel_size(medium) == (1590, 1080)

    # Large stacks (>= 20) use outlier-resistant 1st-percentile lower bound
    large = [_pair(i, 1600, 1100, 1595, 1085) for i in range(98)]
    large.append(_pair(98, 1600, 1100, 880, 521))
    large.append(_pair(99, 1600, 1100, 721, 398))
    w, h = tc.common_panel_size(large)
    assert (w, h) == (1595, 1085)

    # Asymmetric alignment-crop outliers (narrow portrait + short strip) must never
    # collapse aspect ratio in either scale_fill or center_crop, and filter_size_outliers
    # isolates them cleanly.
    mixed = [_pair(i, 1608, 1104, 1580, 1084) for i in range(18)]
    mixed.append(_pair(18, 1608, 1104, 800, 1016))   # narrow outlier
    mixed.append(_pair(19, 1608, 1104, 1527, 757))   # short outlier
    assert tc.common_panel_size(mixed, "scale_fill") == (1580, 1084)
    cw, ch = tc.common_panel_size(mixed, "center_crop")
    assert (cw, ch) == (1580, 1084)
    kept, outliers = tc.filter_size_outliers(mixed)
    assert len(kept) == 18
    assert [p.fused.width for p in outliers] == [800, 1527]
    report = tc.MatchReport(tuple(mixed))
    filtered = report.with_size_outliers_excluded(True)
    assert len(filtered.pairs) == 18 and len(filtered.size_outliers) == 2 and filtered.has_mismatches
    restored = filtered.with_size_outliers_excluded(False)
    assert len(restored.pairs) == 20 and len(restored.size_outliers) == 0


def test_dialog_notifies_user_when_size_outliers_are_excluded(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    def _pair(i: int, fw: int, fh: int) -> tc.MatchedPair:
        return tc.MatchedPair(
            tc.RawStack(f"tp_{i:02d}", f"/raw/{i}", tc.KIND_VIDEO, (), 10, 1608, 1104),
            tc.FusedImage(f"tp_{i:02d}.png", f"/fused/{i}.png", fw, fh),
            "exact",
        )

    infos: list[tuple[str, str]] = []
    questions: list[tuple[str, str]] = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(
        lambda _p, title, body, *a, **kw: (infos.append((title, body)), QMessageBox.StandardButton.Ok)[1]
    ))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda _p, title, body, *a, **kw: (questions.append((title, body)), QMessageBox.StandardButton.Yes)[1]
    ))

    st = QSettings(str(tmp_path / "outlier_prompt.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    try:
        pairs = tuple([_pair(i, 1580, 1084) for i in range(6)] + [_pair(6, 800, 1016)])
        # Outlier-only report notifies via QMessageBox.information once per signature.
        dlg._raw_report = tc.MatchReport(pairs)
        dlg._apply_report_filter(preserve_selection=False)
        assert len(dlg._report.size_outliers) == 1
        assert dlg._confirm_mismatches() is True
        assert len(infos) == 1 and "800\u00d71016" in infos[0][1]
        assert dlg._confirm_mismatches() is True and len(infos) == 1

        # Combined skipped_raw + size_outliers surfaces both in one QMessageBox.question.
        unmatched = (tc.RawStack("tp_missing", "/raw/missing", tc.KIND_FOLDER, (), 0, 0, 0),)
        dlg._raw_report = tc.MatchReport(pairs, unmatched_raw=unmatched)
        dlg._confirmed_signature = None
        dlg._apply_report_filter(preserve_selection=False)
        assert dlg._confirm_mismatches() is True
        assert len(questions) == 1 and "tp_missing" in questions[0][1] and "800\u00d71016" in questions[0][1]
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_dialog_fullscreen_chrome_and_canvas_zoom_pan(qapp, tmp_path):
    from PyQt6.QtCore import QPoint, QSettings
    from PyQt6.QtGui import QMouseEvent, QPixmap, QWheelEvent
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    st = QSettings(str(tmp_path / "ts_ux.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    dlg.show()
    qapp.processEvents()
    try:
        flags = dlg.windowFlags()
        assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
        assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
        assert dlg.isSizeGripEnabled()
        assert hasattr(dlg, "_workspace_window_ctl")
        assert dlg.fullscreen_btn.isVisible()

        canvas = dlg.canvas
        canvas.set_pixmap(QPixmap(1600, 900))
        qapp.processEvents()
        assert canvas.is_fit()
        fit_s = canvas.zoom_factor()

        # Wheel up zooms in around cursor
        center = QPointF(canvas.width() * 0.5, canvas.height() * 0.5)
        wheel = QWheelEvent(
            center, canvas.mapToGlobal(center.toPoint()).toPointF(), QPoint(), QPoint(0, 120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        )
        canvas.wheelEvent(wheel)
        assert not canvas.is_fit()
        assert canvas.zoom_factor() > fit_s

        # Set 200% zoom and drag-pan
        canvas.set_zoom(2.0)
        pan_before = QPointF(canvas._pan)
        p1 = QPointF(canvas.width() * 0.25, canvas.height() * 0.5)
        p2 = QPointF(p1.x() + 60.0, p1.y() + 40.0)
        canvas.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, p1, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        canvas.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, p2, p2, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        canvas.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p2, p2, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        assert canvas._pan != pan_before

        # Double-click resets back to Fit
        canvas.mouseDoubleClickEvent(QMouseEvent(QMouseEvent.Type.MouseButtonDblClick, p1, p1, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        assert canvas.is_fit()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_clean_panel_sample_avoids_duplicate_scalebar_and_double_width(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **kw: QMessageBox.StandardButton.Yes))
    raw_dir, fused_dir = _make_dataset(tmp_path, w=200, h=140)
    st = QSettings(str(tmp_path / "sb.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    dlg.show()
    qapp.processEvents()
    try:
        dlg._set_folders("raw", [str(raw_dir)], scan=False)
        dlg._set_folders("fused", [str(fused_dir)], scan=True)
        assert _wait_until(qapp, lambda: len(dlg._report.pairs) == 3 and dlg._last_sample_bgr is not None)
        # Side-by-side preview is 2x panel width + divider and has burned labels/badges
        assert dlg._panel_size is not None
        pw, ph = dlg._panel_size
        assert dlg._last_sample_bgr.shape[1] > pw * 2 - 4

        # Clean panel sample for ScaleBarDialog / WatermarkDialog is a single unannotated panel at exact panel_size
        sample = dlg._clean_panel_sample()
        assert sample is not None
        assert sample.shape == (ph, pw, 3)
        # Uniform fused test image (180, 190, 200) must have zero pre-burned scale bar or label pixels
        assert int(sample.min()) == 180 and int(sample.max()) == 200
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_timepoint_slider_keeps_generous_width_and_scrubs_preview(qapp, tmp_path):
    from PyQt6.QtCore import QSettings
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    st = QSettings(str(tmp_path / "tp_slider.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    dlg.resize(980, 680)
    dlg.show()
    qapp.processEvents()
    try:
        pairs = tuple(
            tc.MatchedPair(
                raw=tc.RawStack(f"20261228_0000{i:02d}_000011_exp3p7ms_gain5dB_long_microscopy_name", f"/raw/{i}", tc.KIND_FOLDER, (), 26, 1608, 1104),
                fused=tc.FusedImage(f"20261228_0000{i:02d}_000011_exp3p7ms_gain5dB_long_microscopy_name", f"/fused/{i}.tif", 1580, 1084),
            )
            for i in range(1, 201)
        )
        dlg._raw_report = tc.MatchReport(pairs)
        dlg._apply_report_filter(preserve_selection=False)
        qapp.processEvents()

        # Timepoint slider must keep generous draggable track width even at minimum dialog size
        # with long microscopy filenames (previously crushed to ~14px on one shared row).
        assert dlg.tp_slider.isVisible()
        assert dlg.tp_slider.width() >= 250
        assert dlg.tp_slider.maximum() == 200

        # Scrubbing slider pauses active playback, syncs spinbox & readout, and schedules preview.
        scheduled = []
        dlg._schedule_preview = lambda: scheduled.append(dlg.tp_spin.value())
        dlg._playing = True
        dlg.tp_slider.sliderPressed.emit()
        assert not dlg._playing

        dlg.tp_slider.setValue(123)
        assert dlg.tp_spin.value() == 123
        assert "(123/200)" in dlg.tp_info_label.text()
        assert dlg.tp_info_label.toolTip() == dlg.tp_info_label.text()
        assert scheduled == [123]
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_parse_format_frame_ranges_and_slice_pairs_exclusions():
    assert tc.parse_frame_ranges("3, 5-7，10~11", 12) == {3, 5, 6, 7, 10, 11}
    assert tc.parse_frame_ranges("7-5", 12) == {5, 6, 7}
    assert tc.format_frame_ranges({3, 5, 6, 7, 10, 11}) == "3, 5–7, 10–11"
    with pytest.raises(ValueError):
        tc.parse_frame_ranges("0-3", 10)
    with pytest.raises(ValueError):
        tc.parse_frame_ranges("12", 10)
    with pytest.raises(ValueError):
        tc.parse_frame_ranges("abc", 10)

    pairs = tuple(
        tc.MatchedPair(
            raw=tc.RawStack(f"tp_{i:02d}", f"/raw/{i}", tc.KIND_FOLDER, (), 5, 64, 48),
            fused=tc.FusedImage(f"tp_{i:02d}", f"/fused/{i}.png", 64, 48),
        )
        for i in range(1, 11)
    )
    kept = tc.slice_pairs(pairs, start=2, end=8, stride=1, excluded={3, 6, 7})
    assert [p.name for p in kept] == ["tp_02", "tp_04", "tp_05", "tp_08"]
    strided = tc.slice_pairs(pairs, start=1, end=9, stride=2, excluded={3, 7})
    assert [p.name for p in strided] == ["tp_01", "tp_05", "tp_09"]


def test_dialog_frame_range_exclusion_playback_and_manage(qapp, tmp_path):
    from PyQt6.QtCore import QSettings
    from dialogs._timeseries_widgets import _ManageExcludedDialog
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    st = QSettings(str(tmp_path / "tp_curate.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    dlg.resize(980, 680)
    dlg.show()
    qapp.processEvents()
    try:
        pairs = tuple(
            tc.MatchedPair(
                raw=tc.RawStack(f"tp_{i:02d}", f"/raw/{i}", tc.KIND_FOLDER, (), 5, 160, 120),
                fused=tc.FusedImage(f"tp_{i:02d}", f"/fused/{i}.png", 160, 120),
            )
            for i in range(1, 11)
        )
        dlg._raw_report = tc.MatchReport(pairs)
        dlg._apply_report_filter(preserve_selection=False)
        dlg._schedule_preview = lambda: None
        qapp.processEvents()

        # Slider must still keep generous track width with curation bar present.
        assert dlg.tp_slider.width() >= 250

        # Set Start = 3, Set End = 8, Exclude frame 5.
        dlg.tp_spin.setValue(3)
        dlg._set_current_as_start()
        dlg.tp_spin.setValue(8)
        dlg._set_current_as_end()
        dlg.tp_spin.setValue(5)
        dlg._toggle_exclude_current()

        assert dlg.start_tp_spin.value() == 3
        assert dlg.end_tp_spin.value() == 8
        assert dlg._excluded_tps == {5}
        assert [p.name for p in dlg._selected_export_pairs()] == ["tp_03", "tp_04", "tp_06", "tp_07", "tp_08"]
        assert dlg.exclude_tp_btn.isChecked()
        assert dlg.canvas._overlay_notice != ""
        assert dlg.reset_selection_btn.isEnabled()

        # Playback skips excluded frame 5 and wraps from 8 back to 3.
        dlg._playing = True
        dlg._preview_busy = False
        dlg.tp_spin.setValue(4)
        dlg._advance_playback()
        assert dlg.tp_spin.value() == 6
        dlg.tp_spin.setValue(8)
        dlg._advance_playback()
        assert dlg.tp_spin.value() == 3
        dlg._stop_playback()

        # Out-of-range frame shows out-of-range overlay notice.
        dlg.tp_spin.setValue(1)
        assert dlg.canvas._overlay_notice != ""

        # Manage dialog batch range exclude & restore works and updates main dialog.
        mgr = _ManageExcludedDialog(pairs, dlg._excluded_tps, on_jump=lambda i: dlg.tp_spin.setValue(i), on_change=dlg._sync_controls, parent=dlg)
        try:
            mgr._range_edit.setText("3-4, 6-8")
            mgr._apply_range(True)
            assert len(dlg._selected_export_pairs()) == 0
            assert not dlg.export_btn.isEnabled()
            mgr._range_edit.setText("6-7")
            mgr._apply_range(False)
            assert [p.name for p in dlg._selected_export_pairs()] == ["tp_06", "tp_07"]
            assert dlg.export_btn.isEnabled()
        finally:
            mgr.close()
            mgr.deleteLater()

        # Reset restores full 1..10 range and clears all exclusions.
        dlg._reset_selection()
        assert dlg.start_tp_spin.value() == 1
        assert dlg.end_tp_spin.value() == 10
        assert not dlg._excluded_tps
        assert len(dlg._selected_export_pairs()) == 10
        assert not dlg.reset_selection_btn.isEnabled()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_inter_stack_temporal_anomaly_detects_drifting_leaf_occlusion():
    from core import _timeseries_anomaly as anom

    rng = np.random.default_rng(7)
    base = rng.integers(50, 140, size=(72, 96, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    thumbs: list[np.ndarray] = []
    for t in range(20):
        # Smooth gradual illumination drift across the sequence
        frame = np.clip(base.astype(np.int16) + int(round((t - 10) * 1.5)), 0, 255).astype(np.uint8)
        # Multi-frame drifting leaf occlusion on frames 9, 10, 11 (3 consecutive frames)
        if t in (9, 10, 11):
            cv2.ellipse(frame, (48, 36), (34, 24), 15, 0, 360, (25, 225, 40), -1)
        thumbs.append(frame)

    scores = anom.score_temporal_thumbnails(thumbs)
    assert len(scores) == 20
    assert all(s is not None for s in scores)
    for t in range(20):
        if t in (9, 10, 11):
            assert scores[t] > 35.0, f"expected leaf occlusion frame {t} > 35, got {scores[t]}"
        else:
            assert scores[t] < 18.0, f"expected clean frame {t} < 18, got {scores[t]}"


def test_inter_stack_temporal_anomaly_native_matches_python_fallback(monkeypatch):
    import core._native as native_mod
    from core import _timeseries_anomaly as anom

    if anom._native_temporal_anomaly() is None:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(31)
    base = cv2.GaussianBlur(rng.integers(40, 150, (72, 96, 3), dtype=np.uint8), (5, 5), 0)

    def drifted(t: int, n: int) -> np.ndarray:
        return np.clip(base.astype(np.int16) + int(round((t - n / 2.0) * 1.5)), 0, 255).astype(np.uint8)

    cases: dict[str, list] = {
        "normal_serial": [drifted(t, 8) for t in range(8)],
        "normal_parallel": [drifted(t, 18) for t in range(18)],
    }
    for total in (2, 3, 4, 5):
        cases[f"boundary_{total}"] = [drifted(t, total) for t in range(total)]

    invalid: list = []
    for t in range(14):
        if t == 0:
            invalid.append(None)
        elif t == 5:
            invalid.append(np.zeros((0, 0, 3), dtype=np.uint8))
        elif t == 13:
            invalid.append(None)
        else:
            invalid.append(drifted(t, 14))
    cases["invalid_frames"] = invalid

    occlusion: list = []
    for t in range(20):
        frame = drifted(t, 20)
        if t in (9, 10, 11):
            cv2.ellipse(frame, (48, 36), (34, 24), 15, 0, 360, (25, 225, 40), -1)
        occlusion.append(frame)
    cases["multi_frame_occlusion"] = occlusion

    native_results = {name: anom.score_temporal_thumbnails(thumbs) for name, thumbs in cases.items()}

    monkeypatch.setattr(native_mod, "load_native", lambda: None)
    for name, thumbs in cases.items():
        native = native_results[name]
        fallback = anom.score_temporal_thumbnails(thumbs)
        assert len(native) == len(fallback) == len(thumbs), name
        max_diff = 0.0
        for a, b in zip(native, fallback):
            if b is None:
                assert a is None, (name, a)
                continue
            assert a is not None, (name, b)
            max_diff = max(max_diff, abs(float(a) - float(b)))
        assert max_diff < 0.05, f"{name}: max_diff={max_diff}"


def test_temporal_anomaly_kernel_writes_nan_for_invalid_frames():
    import core._native as native_mod

    mod = native_mod.load_native()
    if mod is None or not hasattr(mod, "of_timeseries_temporal_anomaly"):
        pytest.skip("native extension unavailable")
    rng = np.random.default_rng(47)
    cube = rng.integers(0, 256, (4, 12, 16, 3), dtype=np.uint8)
    valid = np.array([1, 0, 1, 1], dtype=np.uint8)
    out = np.empty(4, dtype=np.float32)
    assert mod.of_timeseries_temporal_anomaly(cube, valid, out, 2, 8, 0) == 0
    assert np.isnan(out[1])
    assert np.all(np.isfinite(out[[0, 2, 3]]))


def test_export_comparison_video_save_frames_sibling_dir_chinese_path_and_dual_streams(tmp_path):
    raw_dir, fused_dir = _make_dataset(tmp_path, w=128, h=96)
    report = tc.scan_and_match(str(raw_dir), str(fused_dir))

    video_path = tmp_path / "2026年12月26日早上三倍物镜拍摄的时间序列对比.mp4"
    expected_dir = tmp_path / "2026年12月26日早上三倍物镜拍摄的时间序列对比"
    assert tc.default_frames_dir(str(video_path)) == os.path.abspath(str(expected_dir))

    res = tc.export_comparison_video(
        report.pairs, str(video_path), tc.RenderSettings(layout="side_by_side"),
        VideoExportOptions(fps=10.0, container="mp4"), hold_frames=3,
        save_frames=True, frame_format="png",
    )
    assert res.frames == 9
    assert res.frames_dir == os.path.abspath(str(expected_dir))
    assert res.saved_frames == 3  # 1 unique still per exported timepoint (not duplicated by hold_frames=3)
    pngs = sorted(expected_dir.glob("*.png"))
    assert len(pngs) == 3
    sample = cv2.imdecode(np.fromfile(str(pngs[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert sample is not None and sample.shape[:2] == (res.height, res.width)

    # Dual-stream export saves both _single_layer and _fused stills per timepoint
    dual_video = tmp_path / "dual_cmp.mp4"
    dual_res = tc.export_comparison_video(
        report.pairs, str(dual_video), tc.RenderSettings(layout="dual_streams"),
        VideoExportOptions(fps=10.0, container="mp4"), hold_frames=2,
        save_frames=True, frame_format="jpg",
    )
    dual_dir = Path(dual_res.frames_dir)
    assert dual_res.saved_frames == 6
    assert len(list(dual_dir.glob("*_single_layer.jpg"))) == 3
    assert len(list(dual_dir.glob("*_fused.jpg"))) == 3


def test_dialog_label_bg_default_prefs_and_export_complete_open_folder(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    st = QSettings(str(tmp_path / "ts_prefs.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    try:
        # Default label background must be unchecked (transparent) and save_frames unchecked
        assert not dlg.label_bg_chk.isChecked()
        assert dlg._build_render_settings().annotations.label.transparent_bg is True
        assert not dlg.save_frames_chk.isChecked()
        assert not dlg.frame_format_combo.isEnabled()

        dlg.label_bg_chk.setChecked(True)
        dlg.save_frames_chk.setChecked(True)
        assert dlg.frame_format_combo.isEnabled()
        dlg.frame_format_combo.setCurrentIndex(dlg.frame_format_combo.findData("tif"))
        dlg.save_preferences()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()

    # Reload from QSettings and verify persistence
    dlg2 = TimeseriesCompareDialog(settings=st)
    try:
        assert dlg2.label_bg_chk.isChecked()
        assert dlg2.save_frames_chk.isChecked()
        assert dlg2.frame_format_combo.currentData() == "tif"

        # Verify _on_export_completed offers both Open Folder and Open Frames Folder buttons
        video_file = tmp_path / "demo.mp4"
        video_file.write_bytes(b"fake")
        frames_dir = tmp_path / "demo"
        frames_dir.mkdir()
        revealed: list[str] = []
        captured_buttons: list[str] = []
        monkeypatch.setattr(dlg2, "_reveal_path", lambda p: revealed.append(p))

        def _fake_exec(self_box):
            captured_buttons.extend(b.text() for b in self_box.buttons())
            for b in self_box.buttons():
                if b.text() == dlg2.open_output_btn.text():
                    self_box.setClickedButton(b) if hasattr(self_box, "setClickedButton") else None
                    # Trigger button click behavior via private mock on clickedButton
                    self_box._test_clicked = b
                    break
            return int(QMessageBox.StandardButton.Ok)

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self_box: getattr(self_box, "_test_clicked", None))

        res = tc.ExportResult(
            paths=(str(video_file),), width=320, height=240, fps=24.0, frames=10,
            timepoints=10, backend="ffmpeg", codec="libx264",
            frames_dir=str(frames_dir), saved_frames=10,
        )
        dlg2._on_export_completed(True, res, "")
        assert dlg2.open_output_btn.text() in captured_buttons
        assert len(captured_buttons) >= 3  # Ok + Open Folder + Open Frames Folder
        assert revealed == [str(video_file)]
    finally:
        dlg2.close()
        dlg2.deleteLater()
        qapp.processEvents()


def test_dialog_dual_quality_filter_timeline_strip_and_manual_override(qapp, tmp_path):
    from PyQt6.QtCore import QSettings
    from dialogs._timeseries_quality import _STATE_INTER, _STATE_INTRA, _STATE_KEPT
    from dialogs.timeseries_compare import TimeseriesCompareDialog

    raw_dir = tmp_path / "raw"
    fused_dir = tmp_path / "fused"
    raw_dir.mkdir()
    fused_dir.mkdir()
    rng = np.random.default_rng(19)
    scene = cv2.GaussianBlur(rng.integers(40, 150, size=(96, 128, 3), dtype=np.uint8), (5, 5), 0)
    cv2.circle(scene, (64, 48), 22, (190, 120, 80), -1)

    for i in range(1, 13):
        sdir = raw_dir / f"tp_{i:02d}"
        sdir.mkdir()
        for z in range(5):
            if i == 4:
                # Strong intra-stack motion (object leaps horizontally across Z frames)
                frame = np.roll(scene, shift=z * 16, axis=1)
            else:
                frame = cv2.GaussianBlur(scene, (2 * (abs(z - 2)) + 1, 2 * (abs(z - 2)) + 1), 0)
            imwrite_auto(str(sdir / f"z{z + 1:02d}.png"), frame)
        fused_img = scene.copy()
        if i == 8:
            # Inter-stack drifting leaf occlusion on fused image
            cv2.ellipse(fused_img, (64, 48), (44, 30), 20, 0, 360, (20, 230, 35), -1)
        imwrite_auto(str(fused_dir / f"tp_{i:02d}.png"), fused_img)

    st = QSettings(str(tmp_path / "qf.ini"), QSettings.Format.IniFormat)
    dlg = TimeseriesCompareDialog(settings=st)
    dlg.resize(1040, 720)
    dlg.show()
    qapp.processEvents()
    try:
        dlg._set_folders("raw", [str(raw_dir)], scan=False)
        dlg._set_folders("fused", [str(fused_dir)], scan=True)
        assert _wait_until(qapp, lambda: len(dlg._report.pairs) == 12)
        dlg._schedule_preview = lambda: None
        assert dlg.tp_slider.width() >= 250
        assert dlg.timeline_strip.isVisible()

        # Enable both intra-stack staticity and inter-stack occlusion filters
        dlg.quality_panel.intra_chk.setChecked(True)
        dlg.quality_panel.inter_chk.setChecked(True)
        assert _wait_until(
            qapp,
            lambda: (
                len(dlg._intra_scores_by_path) == 12
                and len(dlg._inter_scores_by_path) == 12
                and (dlg._intra_worker is None or not dlg._intra_worker.isRunning())
                and (dlg._inter_worker is None or not dlg._inter_worker.isRunning())
            ),
            timeout=10.0,
        )
        assert 4 in dlg._auto_intra_tps
        assert 8 in dlg._auto_inter_tps
        assert dlg.timeline_strip._state_for(4) == _STATE_INTRA
        assert dlg.timeline_strip._state_for(8) == _STATE_INTER
        assert dlg.timeline_strip._state_for(1) == _STATE_KEPT
        assert len(dlg._selected_export_pairs()) == 10

        # Quick jump visits flagged frames
        dlg.tp_spin.setValue(1)
        dlg._jump_flagged(1)
        assert dlg.tp_spin.value() == 4
        dlg._jump_flagged(1)
        assert dlg.tp_spin.value() == 8

        # Clicking Restore on an auto-filtered frame rescues it via _force_keep_tps
        dlg._toggle_exclude_current()
        assert 8 in dlg._force_keep_tps
        assert 8 not in dlg._auto_inter_tps
        assert len(dlg._selected_export_pairs()) == 11

        # Clicking timeline strip jumps to timepoint
        dlg.timeline_strip.timepointSelected.emit(4)
        assert dlg.tp_spin.value() == 4
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("is_premul_u8", [True, False])
def test_native_blend_patch_u8_bit_exact_on_strided_roi(is_premul_u8):
    import core._native as native_mod

    mod = native_mod.load_native()
    fn = None if mod is None else getattr(mod, "of_timeseries_blend_patch_u8", None)
    if fn is None:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(17 if is_premul_u8 else 23)
    full = rng.integers(0, 256, size=(17, 23, 3), dtype=np.uint8)
    before = full.copy()
    roi = full[3:14, 5:20]
    h, w = roi.shape[:2]
    expected = roi.copy()
    if is_premul_u8:
        fg = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        inv = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint16)
        expected[:] = fg + ((expected.astype(np.uint16) * inv + 127) // 255).astype(np.uint8)
        assert fn(roi, fg, inv, True) == 0
    else:
        alpha = rng.integers(0, 256, size=(h, w, 1), dtype=np.uint16)
        fg = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint16) * alpha
        inv = 255 - alpha
        expected[:] = ((fg + expected.astype(np.uint16) * inv + 127) // 255).astype(np.uint8)
        assert fn(roi, fg, inv, False) == 0
    assert np.array_equal(roi, expected)
    outside = np.ones(full.shape[:2], dtype=bool)
    outside[3:14, 5:20] = False
    assert np.array_equal(full[outside], before[outside])
