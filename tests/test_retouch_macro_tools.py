"""Tests for OpenFocus Retouching macro precision tools (#6, #7, #8, #9)."""
from __future__ import annotations

import time
import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit

from controllers.output_manager import OutputRecord
from core.render_context import RenderedDepth, build_render_context
from dialogs.retouch import RetouchDialog
from locales import trans
from locales._retouch_macro import RETOUCH_MACRO_TRANSLATIONS
from ui.styles import get_theme_style
from utils.retouch import RetouchDocument


def _context(frames, result, **kwargs):
    return build_render_context(
        frames, result, filenames=[f"frame_{i + 1:02d}.png" for i in range(len(frames))],
        algorithm="openfocus_b", **kwargs)


def _wait_for_source(qapp, dialog):
    for _ in range(500):
        if dialog._source_ready and not dialog._source_loading:
            return
        QTest.qWait(10)
    raise AssertionError("Retouch source did not become ready")


def _open_dialog(qapp, frames, result, *, rendered_depth=None):
    ctx = _context(frames, result, rendered_depth=rendered_depth)
    record = OutputRecord.create(result, "macro_stack.png", context=ctx)
    dlg = RetouchDialog(None, record=record, apply_callback=lambda *_: (True, ""))
    dlg.show()
    _wait_for_source(qapp, dlg)
    return dlg


# ---------------------------------------------------------------------------
# #6 Edge-Aware Color Tolerance
# ---------------------------------------------------------------------------

def test_color_tolerance_preserves_high_contrast_macro_edge():
    # Light background (220) with a thin dark macro hair (25) across y=30..34
    base = np.full((64, 64, 3), 220, dtype=np.uint8)
    base[30:35, :] = 25
    # Source frame has clean lavender-tinted background (180, 140, 160) everywhere
    source = np.full((64, 64, 3), (180, 140, 160), dtype=np.uint8)

    # Standard brush (tolerance=0) overwrites the dark hair
    doc_off = RetouchDocument(base.copy(), _context([source], base))
    doc_off.set_brush(diameter=24, hardness=1.0, opacity=1.0)
    doc_off.set_color_tolerance(0)
    assert doc_off.begin_stroke(32, 26)
    doc_off.stroke_to(32, 32)
    assert doc_off.end_stroke() == "committed"
    assert np.all(doc_off.working[32, 32] == (180, 140, 160))

    # Color tolerance=25 anchored on background (220) replaces background
    # pixels but preserves the dark hair (25) untouched!
    doc_tol = RetouchDocument(base.copy(), _context([source], base))
    doc_tol.set_brush(diameter=24, hardness=1.0, opacity=1.0)
    assert doc_tol.set_color_tolerance(25)
    assert doc_tol.begin_stroke(32, 26)
    doc_tol.stroke_to(32, 32)
    assert doc_tol.end_stroke() == "committed"
    assert np.all(doc_tol.working[26, 32] == (180, 140, 160))
    assert np.all(doc_tol.working[32, 32] == 25)
    assert np.all(doc_tol.working[38, 32] == (180, 140, 160))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_color_tolerance_16bit_and_checkpoint_roundtrip(tmp_path, dtype):
    hi = 220 if dtype == np.uint8 else 56000
    lo = 20 if dtype == np.uint8 else 5000
    src_val = 150 if dtype == np.uint8 else 38000
    base = np.full((64, 64, 3), hi, dtype=dtype)
    base[28:36, :] = lo
    source = np.full((64, 64, 3), src_val, dtype=dtype)

    doc = RetouchDocument(base.copy(), _context([source], base))
    doc.initialize_checkpoint()
    doc.set_brush(diameter=20, hardness=1.0, opacity=1.0)
    doc.set_color_tolerance(20)
    assert doc.begin_stroke(32, 24)
    doc.stroke_to(32, 32)
    assert doc.end_stroke() == "committed"
    assert np.all(doc.working[24, 32] == src_val)
    assert np.all(doc.working[32, 32] == lo)

    path = tmp_path / "tol.ofretouch"
    doc.save_checkpoint(path)
    replayed = RetouchDocument(base.copy(), _context([source], base))
    replayed.initialize_checkpoint()
    replayed.load_checkpoint(path)
    np.testing.assert_array_equal(replayed.working, doc.working)


def test_color_tolerance_dab_is_fast_enough_for_60fps():
    rng = np.random.default_rng(42)
    base = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    source = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    doc = RetouchDocument(base, _context([source], base))
    doc.set_brush(diameter=128, hardness=0.5, opacity=1.0)
    doc.set_color_tolerance(30)
    t0 = time.perf_counter()
    assert doc.begin_stroke(128, 128)
    for x in range(132, 172, 4):
        doc.stroke_to(x, 128)
    assert doc.end_stroke() == "committed"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # 11 large 128px dabs should complete well within interactive budget
    assert elapsed_ms < 500.0


# ---------------------------------------------------------------------------
# #7 Clone Stamp (Clone Area & Paint with Pattern)
# ---------------------------------------------------------------------------

def test_clone_area_tracks_offset_undo_redo_and_checkpoint(tmp_path):
    base = np.full((96, 96, 3), 40, dtype=np.uint8)
    # Distinctive colored marker block around (20, 20)
    base[15:26, 15:26] = (30, 180, 240)
    base[20, 20] = (255, 10, 200)
    doc = RetouchDocument(base.copy(), _context([base.copy()], base))
    doc.initialize_checkpoint()

    assert doc.set_tool("clone")
    assert doc.set_clone_mode("area")
    # Without an origin, stroke must be refused
    assert doc.source_valid_at(60, 60) is False
    assert doc.begin_stroke(60, 60) is False

    assert doc.set_clone_origin(20, 20)
    doc.set_brush(diameter=12, hardness=1.0, opacity=1.0)
    assert doc.begin_stroke(60, 60)
    doc.stroke_to(63, 60)
    assert doc.end_stroke() == "committed"

    # At (60, 60) we sampled (20, 20); at (63, 60) we sampled (23, 20)
    assert tuple(doc.working[60, 60]) == (255, 10, 200)
    assert tuple(doc.working[60, 63]) == (30, 180, 240)
    # Original source block untouched
    assert tuple(doc.working[20, 20]) == (255, 10, 200)

    painted = doc.working.copy()
    assert doc.undo()
    np.testing.assert_array_equal(doc.working, base)
    assert doc.redo()
    np.testing.assert_array_equal(doc.working, painted)

    path = tmp_path / "clone_area.ofretouch"
    doc.save_checkpoint(path)
    replayed = RetouchDocument(base.copy(), _context([base.copy()], base))
    replayed.initialize_checkpoint()
    replayed.load_checkpoint(path)
    np.testing.assert_array_equal(replayed.working, painted)


def test_clone_pattern_tiles_around_origin_without_drifting_off_subject(tmp_path):
    base = np.full((128, 128, 3), 20, dtype=np.uint8)
    # Textured 24x24 patch around (24, 24) with values in [160..220]
    yy, xx = np.mgrid[12:36, 12:36]
    base[12:36, 12:36, 0] = (170 + ((xx * 7 + yy * 5) % 40)).astype(np.uint8)
    base[12:36, 12:36, 1] = 190
    base[12:36, 12:36, 2] = 210

    doc = RetouchDocument(base.copy(), _context([base.copy()], base))
    doc.initialize_checkpoint()
    assert doc.set_tool("clone")
    assert doc.set_clone_mode("pattern")
    assert doc.set_clone_origin(24, 24)
    doc.set_brush(diameter=16, hardness=1.0, opacity=1.0)

    # Paint a long horizontal stroke far across the canvas (x=40 -> x=110)
    assert doc.begin_stroke(40, 96)
    doc.stroke_to(110, 96)
    assert doc.end_stroke() == "committed"

    # Even 70px away from stroke start, Paint with Pattern stays strictly
    # within the sampled subject texture around (24, 24) instead of drifting
    # into the dark background (20)!
    for x in (40, 60, 80, 100, 110):
        px = doc.working[96, x]
        assert px[1] == 190 and px[2] == 210
        assert 170 <= int(px[0]) <= 210

    painted = doc.working.copy()
    assert doc.undo()
    np.testing.assert_array_equal(doc.working, base)
    assert doc.redo()
    np.testing.assert_array_equal(doc.working, painted)

    path = tmp_path / "clone_pattern.ofretouch"
    doc.save_checkpoint(path)
    replayed = RetouchDocument(base.copy(), _context([base.copy()], base))
    replayed.initialize_checkpoint()
    replayed.load_checkpoint(path)
    np.testing.assert_array_equal(replayed.working, painted)


# ---------------------------------------------------------------------------
# #8 F9 Contributing Source Frame Lookup & Depth/Source Map Overlay
# ---------------------------------------------------------------------------

def test_contributing_frame_lookup_uses_rendered_depth_and_reverse_order():
    frames = [np.full((48, 64, 3), v, dtype=np.uint8) for v in (40, 120, 210)]
    result = np.full((48, 64, 3), 120, dtype=np.uint8)
    # Top third = 0.0 (frame 0), middle = 0.5 (frame 1), bottom = 1.0 (frame 2)
    index01 = np.zeros((48, 64), dtype=np.float32)
    index01[16:32, :] = 0.5
    index01[32:, :] = 1.0

    for reverse_order, expected in ((False, (0, 1, 2)), (True, (2, 1, 0))):
        rendered = {
            "index": index01.copy(),
            "valid_rect": (0, 0, 64, 48),
            "reverse_order": reverse_order,
            "parameters": {},
            "frame_count": 3,
            "method": "openfocus_b",
            "roi_rect": None,
        }
        ctx = _context(frames, result, rendered_depth=rendered)
        assert isinstance(ctx.rendered_depth, RenderedDepth)
        doc = RetouchDocument(result.copy(), ctx)
        assert doc.locate_contributing_frame(32, 8) == expected[0]
        assert doc.locate_contributing_frame(32, 24) == expected[1]
        assert doc.locate_contributing_frame(32, 40) == expected[2]
        idx_map, origin, valid_mask = doc.source_index_map()
        assert idx_map.dtype == np.uint8
        assert origin == (0, 0) and valid_mask is None
        assert int(idx_map[8, 32]) == expected[0]
        assert int(idx_map[24, 32]) == expected[1]
        assert int(idx_map[40, 32]) == expected[2]


def test_contributing_frame_fallback_estimator_without_rendered_depth():
    # Three source frames with distinct bands; fused result combines band i from frame i
    h, w = 60, 90
    frames = [
        np.full((h, w, 3), (30, 50, 200), dtype=np.uint8),
        np.full((h, w, 3), (40, 210, 60), dtype=np.uint8),
        np.full((h, w, 3), (220, 70, 40), dtype=np.uint8),
    ]
    result = np.zeros((h, w, 3), dtype=np.uint8)
    result[:, :30] = frames[0][:, :30]
    result[:, 30:60] = frames[1][:, 30:60]
    result[:, 60:] = frames[2][:, 60:]

    doc = RetouchDocument(result.copy(), _context(frames, result))
    assert doc.context.rendered_depth is None
    # Single-pixel lookup before full map exists
    assert doc.locate_contributing_frame(15, 30) == 0
    assert doc.locate_contributing_frame(45, 30) == 1
    assert doc.locate_contributing_frame(75, 30) == 2

    # Full fallback source index map
    idx_map, origin, _valid = doc.source_index_map()
    assert idx_map.dtype == np.uint8
    assert origin == (0, 0)
    assert int(idx_map[30, 15]) == 0
    assert int(idx_map[30, 45]) == 1
    assert int(idx_map[30, 75]) == 2


# ---------------------------------------------------------------------------
# #9 Source Brush Brightness Compensation & Local Alignment Offset
# ---------------------------------------------------------------------------

def test_source_brush_manual_and_auto_brightness_compensation(tmp_path):
    base = np.full((64, 64, 3), 150, dtype=np.uint8)
    source = np.full((64, 64, 3), 100, dtype=np.uint8)

    # Manual +20% brightness: 100 * 1.20 = 120
    doc_manual = RetouchDocument(base.copy(), _context([source], base))
    doc_manual.set_brush(diameter=12, hardness=1.0, opacity=1.0)
    assert doc_manual.set_brush_brightness(20)
    assert doc_manual.begin_stroke(32, 32)
    assert doc_manual.end_stroke() == "committed"
    assert np.all(doc_manual.working[32, 32] == 120)

    # Auto match brightness: source=100, target=150 -> gain=1.5 -> painted=150
    # Add a slight blue tint on source so auto brightness matches luminance while keeping hue!
    tinted_src = np.full((64, 64, 3), (120, 100, 80), dtype=np.uint8)
    doc_auto = RetouchDocument(base.copy(), _context([tinted_src], base))
    doc_auto.initialize_checkpoint()
    doc_auto.set_brush(diameter=16, hardness=1.0, opacity=1.0)
    assert doc_auto.set_brush_auto_brightness(True)
    assert doc_auto.begin_stroke(32, 32)
    assert doc_auto.end_stroke() == "committed"
    painted = doc_auto.working[32, 32].astype(np.float32)
    painted_luma = painted[0] * 0.114 + painted[1] * 0.587 + painted[2] * 0.299
    assert abs(painted_luma - 150.0) <= 3.0
    # Hue relationship preserved (B > G > R)
    assert painted[0] > painted[1] > painted[2]

    # Checkpoint roundtrip preserves auto brightness gain
    path = tmp_path / "auto_br.ofretouch"
    doc_auto.save_checkpoint(path)
    replayed = RetouchDocument(base.copy(), _context([tinted_src], base))
    replayed.initialize_checkpoint()
    replayed.load_checkpoint(path)
    np.testing.assert_array_equal(replayed.working, doc_auto.working)


def test_source_local_offset_and_auto_align_patch(tmp_path):
    rng = np.random.default_rng(7)
    h, w = 128, 128
    # Create textured target and a source shifted by (-6x, +4y) relative to target
    # (i.e. target[y, x] == source[y + 4, x - 6] => shifting source by (+6, -4) aligns them)
    pattern = rng.integers(40, 220, (h, w, 3), dtype=np.uint8)
    source = pattern.copy()
    target = np.roll(np.roll(source, 6, axis=1), -4, axis=0)
    # Mark a distinct pixel in source at (58, 68) which shifts to (64, 64)
    source[68, 58] = (10, 250, 30)

    doc = RetouchDocument(target.copy(), _context([source], target))
    doc.initialize_checkpoint()
    dx, dy, resp = doc.auto_align_patch(64, 64, window_size=96)
    assert abs(dx - 6) <= 1 and abs(dy - (-4)) <= 1
    assert resp > 0.2
    assert (doc.source_offset_x, doc.source_offset_y) == (dx, dy)

    # Painting with exact offset (6, -4) copies aligned pixel without ghosting
    doc.set_source_offset(6, -4)
    doc.set_brush(diameter=8, hardness=1.0, opacity=1.0)
    assert doc.begin_stroke(64, 64)
    assert doc.end_stroke() == "committed"
    assert tuple(doc.working[64, 64]) == (10, 250, 30)

    path = tmp_path / "offset.ofretouch"
    doc.save_checkpoint(path)
    replayed = RetouchDocument(target.copy(), _context([source], target))
    replayed.initialize_checkpoint()
    replayed.load_checkpoint(path)
    np.testing.assert_array_equal(replayed.working, doc.working)


# ---------------------------------------------------------------------------
# GUI integration: Sidebar visibility, F9, Depth Map Overlay, Alt+Click, Themes
# ---------------------------------------------------------------------------

def test_canvas_quick_actions_respect_focus_and_edit_guards(qapp):
    result = np.full((80, 100, 3), 100, dtype=np.uint8)
    dlg = _open_dialog(qapp, [result, result + 20], result)
    canvas = dlg.result_canvas
    keys = (Qt.Key.Key_X, Qt.Key.Key_T, Qt.Key.Key_A)
    opened = []

    def focus_canvas(widget):
        # Offscreen Qt has no window manager to reactivate the owner of a closed modal.
        QApplication.setActiveWindow(dlg)
        widget.setFocus()
        assert qapp.focusWidget() is widget

    def dismiss_action():
        modal = qapp.activeModalWidget()
        if modal is not None and modal is not dlg:
            opened.append(modal.windowTitle())
            for key in keys:
                QTest.keyClick(modal, key)
            modal.reject()

    # Dismiss real dialogs even if a guarded key unexpectedly opens one.
    timer = QTimer(dlg)
    timer.timeout.connect(dismiss_action)
    timer.start(10)
    try:
        dlg.activateWindow()
        for widget in (dlg.source_canvas, canvas):
            focus_canvas(widget)
            QTest.keyClick(widget, Qt.Key.Key_B)
            assert dlg.doc.tool == "source"
            QTest.keyClick(widget, Qt.Key.Key_X)
            assert dlg.doc.tool == "exposure"

        for key, title in ((Qt.Key.Key_T, "retouch_tones_title"),
                           (Qt.Key.Key_A, "retouch_auto_bg")):
            focus_canvas(canvas)
            QTest.keyClick(canvas, key)
            assert opened[-1] == trans.t(title)
            assert dlg.doc.tool == "exposure"
        assert len(opened) == 2
        opened.clear()

        focus_canvas(canvas)
        QTest.keyClick(canvas, Qt.Key.Key_E)
        assert dlg.doc.tool == "restore"
        QTest.keyClick(canvas, Qt.Key.Key_S)
        assert dlg.doc.tool == "clone"
        QTest.keyClick(canvas, Qt.Key.Key_B)

        spin = dlg.num_diameter.spin
        text = QLineEdit(dlg)
        text.show()
        for widget in (text, spin, spin.lineEdit()):
            widget.setFocus()
            focused = qapp.focusWidget()
            assert focused in (widget, spin)
            for key in keys:
                QTest.keyClick(focused, key)
            assert dlg.doc.tool == "source"
            assert not opened
        text.hide()

        focus_canvas(canvas)
        for key in keys:
            for modifier in (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier,
                             Qt.KeyboardModifier.MetaModifier, Qt.KeyboardModifier.ShiftModifier):
                QTest.keyClick(canvas, key, modifier)
            repeat = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "", True)
            qapp.sendEvent(canvas, repeat)
        assert dlg.doc.tool == "source"
        assert not opened

        assert dlg.begin_stroke(30, 30)
        for key in keys:
            QTest.keyClick(canvas, key)
        assert dlg.doc.tool == "source"
        assert not opened
        dlg._cancel_stroke()

        # A child modal which is not one of the workspace's tracked edit dialogs.
        child = QDialog(dlg)
        child.setModal(True)
        child.show()
        assert qapp.activeModalWidget() is child
        for key in keys:
            QTest.keyClick(child, key)
        child.reject()
        assert dlg.doc.tool == "source"
        assert not opened

        focus_canvas(canvas)
        QTest.keyPress(canvas, Qt.Key.Key_Tab)
        assert dlg.preview_mode == "before"
        for key in keys:
            QTest.keyClick(canvas, key)
        QTest.keyRelease(canvas, Qt.Key.Key_Tab)
        assert dlg.preview_mode is None
        assert dlg.doc.tool == "source"
        assert not opened

        QTest.keyClick(canvas, Qt.Key.Key_X)
        assert dlg.begin_stroke(30, 30)
        dlg.end_stroke()
        assert dlg.doc.is_dirty
        dlg.close()
        confirm = dlg._confirm_box
        assert confirm is not None and confirm.isVisible()
        for key in keys:
            QTest.keyClick(confirm, key)
        assert dlg._confirm_box is confirm
        assert not opened
        confirm.reject()
        focus_canvas(canvas)

        def apply_with_keyboard_attempts(*_):
            assert dlg._applying
            for key in keys:
                QTest.keyClick(canvas, key)
            return True, ""

        dlg.apply_callback = apply_with_keyboard_attempts
        assert dlg._apply(close_on_success=False)
        assert dlg.doc.tool == "exposure"
        assert not opened
    finally:
        timer.stop()
        dlg._allow_close = True
        dlg.close()


def test_gui_tool_specific_sidebar_visibility_and_shortcuts(qapp, monkeypatch):
    h, w = 80, 100
    frames = [
        np.full((h, w, 3), (40, 60, 200), dtype=np.uint8),
        np.full((h, w, 3), (50, 200, 70), dtype=np.uint8),
        np.full((h, w, 3), (210, 80, 50), dtype=np.uint8),
    ]
    result = np.zeros((h, w, 3), dtype=np.uint8)
    result[:, :34] = frames[0][:, :34]
    result[:, 34:67] = frames[1][:, 34:67]
    result[:, 67:] = frames[2][:, 67:]

    dlg = _open_dialog(qapp, frames, result)
    monkeypatch.setattr(dlg, "_canvas_focused", lambda: True)
    try:
        # Source tool active by default -> only source_options_box visible
        assert dlg.source_options_box.isVisible()
        assert not dlg.clone_options_box.isVisible()
        assert not dlg.num_exposure.isVisible()

        # Switch to Clone tool via 'S' key -> only clone_options_box visible
        key_s = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_S, Qt.KeyboardModifier.NoModifier)
        assert dlg._handle_key(key_s)
        qapp.processEvents()
        assert dlg.doc.tool == "clone"
        assert dlg.clone_options_box.isVisible()
        assert not dlg.source_options_box.isVisible()
        assert not dlg.num_exposure.isVisible()

        # In Clone tool, Alt does NOT enter source preview mode (reserved for Alt+Click)
        key_alt = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Alt, Qt.KeyboardModifier.AltModifier)
        assert not dlg._handle_key(key_alt)
        assert dlg.preview_mode is None

        # Alt+Click on result canvas picks clone origin
        widget_pt = dlg.result_canvas.image_to_widget(20, 30)
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress, widget_pt, widget_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.AltModifier,
        )
        dlg.result_canvas.mousePressEvent(press)
        assert dlg.doc.clone_origin is not None
        assert abs(dlg.doc.clone_origin[0] - 20) <= 1.5
        assert abs(dlg.doc.clone_origin[1] - 30) <= 1.5
        assert dlg.live_clone_source_point() == dlg.doc.clone_origin

        # Switch back to Source tool and test Shift+Arrow local offset nudging
        dlg._set_tool("source")
        key_right = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        key_up = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        assert dlg._handle_key(key_right)
        assert dlg._handle_key(key_up)
        assert (dlg.doc.source_offset_x, dlg.doc.source_offset_y) == (1, -1)
        assert dlg.spin_offset_x.value() == 1 and dlg.spin_offset_y.value() == -1
        dlg.btn_reset_offset.click()
        assert (dlg.doc.source_offset_x, dlg.doc.source_offset_y) == (0, 0)

        # F9 locates contributing source frame at cursor
        dlg.set_cursor(80, 40)
        key_f9 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F9, Qt.KeyboardModifier.NoModifier)
        assert dlg._handle_key(key_f9)
        assert dlg.doc.frame_index == 2
        assert "3 / 3" in dlg._notice
        _wait_for_source(qapp, dlg)
        dlg.result_canvas.flash_hud("")

        # Toggle Depth/Source Map overlay on and wait for worker completion
        before_display = dlg._result_display.copy()
        before_canvas = dlg.result_canvas.grab().toImage()
        dlg.chk_depth_map.setChecked(True)
        for _ in range(300):
            if dlg._depth_overlay_pixmap is not None:
                break
            QTest.qWait(10)
        assert dlg._depth_overlay_pixmap is not None
        # Overlay composites directly in paintEvent without mutating _result_display
        np.testing.assert_array_equal(dlg._result_display, before_display)
        with_depth_canvas = dlg.result_canvas.grab().toImage()
        assert with_depth_canvas != before_canvas
        # Toggle off restores identical clean canvas render
        dlg.chk_depth_map.setChecked(False)
        qapp.processEvents()
        after_canvas = dlg.result_canvas.grab().toImage()
        assert after_canvas == before_canvas
    finally:
        dlg._allow_close = True
        dlg.close()


def test_dual_circle_clone_cursor_bounds_and_live_tracking(qapp):
    base = np.full((120, 140, 3), 90, dtype=np.uint8)
    base[20:40, 20:40] = (40, 180, 220)
    dlg = _open_dialog(qapp, [base.copy()], base)
    try:
        dlg._set_tool("clone")
        dlg.doc.set_brush(diameter=40, hardness=0.5, opacity=1.0)
        dlg._pick_clone_origin(30, 30)
        dlg.set_cursor(80, 70)

        # Dual-circle dirty rect must cover both cursor circle and source-point circle
        rect = dlg.result_canvas.cursor_rect()
        src_center = dlg.result_canvas.image_to_widget(30, 30)
        cur_center = dlg.result_canvas.image_to_widget(80, 70)
        assert rect.contains(src_center.toPoint())
        assert rect.contains(cur_center.toPoint())

        # During an active Area clone stroke, source reticle tracks delta in real time
        assert dlg.begin_stroke(80, 70)
        dlg.set_cursor(95, 82)
        live = dlg.live_clone_source_point()
        assert live is not None
        assert abs(live[0] - 45.0) < 1e-3 and abs(live[1] - 42.0) < 1e-3
        dlg.end_stroke()

        # In Pattern mode, source reticle remains fixed at pattern center during stroke
        dlg._set_clone_mode("pattern")
        assert dlg.begin_stroke(80, 70)
        dlg.set_cursor(105, 90)
        live_pat = dlg.live_clone_source_point()
        assert live_pat == dlg.doc.clone_origin
        dlg.end_stroke()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_live_color_tolerance_swatch_hover_and_stroke_lock(qapp):
    base = np.full((80, 80, 3), (30, 120, 210), dtype=np.uint8)
    base[:, 40:] = (200, 60, 40)
    source = np.full((80, 80, 3), 150, dtype=np.uint8)
    dlg = _open_dialog(qapp, [source], base)
    try:
        # Tolerance off -> swatch inactive / unset
        assert dlg.color_tolerance_swatch.rgb is None
        dlg.num_color_tolerance.setValue(30)
        dlg._on_color_tolerance_changed(30)

        # Hovering left half updates live preview swatch to RGB(210, 120, 30)
        dlg.set_cursor(20, 40)
        assert dlg.color_tolerance_swatch.rgb == (210, 120, 30)
        assert not dlg.color_tolerance_swatch.locked

        # Starting a stroke locks the swatch to the stroke anchor color even as cursor moves
        assert dlg.begin_stroke(20, 40)
        assert dlg.color_tolerance_swatch.locked
        assert dlg.color_tolerance_swatch.rgb == (210, 120, 30)
        dlg.set_cursor(60, 40)
        assert dlg.color_tolerance_swatch.locked
        assert dlg.color_tolerance_swatch.rgb == (210, 120, 30)

        # Ending the stroke unlocks swatch and resumes live cursor sampling
        dlg.end_stroke()
        assert not dlg.color_tolerance_swatch.locked
        assert dlg.color_tolerance_swatch.rgb == (40, 60, 200)
    finally:
        dlg._allow_close = True
        dlg.close()


def test_f9_hud_pill_and_non_focus_stealing_jump(qapp, monkeypatch):
    h, w = 64, 96
    frames = [
        np.full((h, w, 3), (40, 60, 200), dtype=np.uint8),
        np.full((h, w, 3), (50, 200, 70), dtype=np.uint8),
        np.full((h, w, 3), (210, 80, 50), dtype=np.uint8),
    ]
    result = np.zeros((h, w, 3), dtype=np.uint8)
    result[:, :32] = frames[0][:, :32]
    result[:, 32:64] = frames[1][:, 32:64]
    result[:, 64:] = frames[2][:, 64:]
    dlg = _open_dialog(qapp, frames, result)
    monkeypatch.setattr(dlg, "_canvas_focused", lambda: True)
    try:
        dlg.result_canvas.setFocus()
        qapp.processEvents()
        dlg.set_cursor(80, 32)
        key_f9 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F9, Qt.KeyboardModifier.NoModifier)
        assert dlg._handle_key(key_f9)
        qapp.processEvents()
        assert dlg.doc.frame_index == 2
        assert dlg.frame_list.currentRow() == 2
        assert dlg.result_canvas._hud_text == trans.t("retouch_f9_hud_pill").format(i=3, n=3)
        assert dlg.result_canvas._hud_opacity == 1.0
        assert not dlg.result_canvas.hud_rect().isEmpty()
        assert dlg._f9_flash_row == 2
        assert dlg.focusWidget() is not dlg.frame_list
        pix = dlg.result_canvas.grab()
        assert not pix.isNull()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_depth_overlay_cached_pixmap_no_full_redraw_on_toggle(qapp, monkeypatch):
    frames = [
        np.full((64, 80, 3), 60, dtype=np.uint8),
        np.full((64, 80, 3), 180, dtype=np.uint8),
    ]
    result = np.full((64, 80, 3), 120, dtype=np.uint8)
    index01 = np.linspace(0.0, 1.0, 80, dtype=np.float32)[None, :].repeat(64, axis=0)
    rendered = {
        "index": index01,
        "valid_rect": (0, 0, 80, 64),
        "reverse_order": False,
        "parameters": {},
        "frame_count": 2,
        "method": "openfocus_b",
        "roi_rect": None,
    }
    dlg = _open_dialog(qapp, frames, result, rendered_depth=rendered)
    try:
        # Toggling the Depth/Source Map must NEVER call _refresh_result_display
        monkeypatch.setattr(
            dlg, "_refresh_result_display",
            lambda: (_ for _ in ()).throw(AssertionError("Full display refresh on depth toggle")),
        )
        dlg.chk_depth_map.setChecked(True)
        qapp.processEvents()
        first_pix = dlg._depth_overlay_pixmap
        assert first_pix is not None
        # Pan/zoom/cursor move reuses exact same cached QPixmap without re-colormapping
        dlg.pan_by(10.0, 5.0)
        dlg.set_cursor(40, 32)
        dlg.result_canvas.grab()
        assert dlg._depth_overlay_pixmap is first_pix
        dlg.chk_depth_map.setChecked(False)
        qapp.processEvents()
        dlg.chk_depth_map.setChecked(True)
        qapp.processEvents()
        assert dlg._depth_overlay_pixmap is first_pix
    finally:
        dlg._allow_close = True
        dlg.close()

def test_depth_overlay_palette_and_opacity_persist(qapp, tmp_path, monkeypatch):
    import cv2
    from PyQt6.QtCore import QSettings
    from PyQt6.QtGui import QImage, QPixmap
    from utils import settings_store
    from utils.colormap import get_lut

    ini = str(tmp_path / "retouch.ini")
    settings = QSettings(ini, QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    result = np.full((64, 80, 3), 120, dtype=np.uint8)
    frames = [np.full_like(result, value) for value in (60, 180)]
    rendered = {
        "index": np.tile(np.linspace(0, 1, 80, dtype=np.float32), (64, 1)),
        "valid_rect": (0, 0, 80, 64),
        "reverse_order": False,
        "parameters": {},
        "frame_count": 2,
        "method": "openfocus_b",
        "roi_rect": None,
    }
    dlg = _open_dialog(qapp, frames, result, rendered_depth=rendered)
    try:
        assert not dlg.depth_overlay_controls.isVisible()
        indices, _, valid = dlg.doc.overlay_depth_index()
        levels = np.clip(indices * 255.0, 0, 255).astype(np.uint8)
        default = cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGBA)
        default[..., 3] = 115 if valid is None else np.where(valid, 115, 0)
        legacy = QImage(default.data, 80, 64, 320, QImage.Format.Format_RGBA8888)

        dlg.chk_depth_map.setChecked(True)
        assert dlg.depth_overlay_controls.isVisible()
        # Cached overlay pixmap stores full-opacity color+mask; depth_opacity is applied in paintEvent.
        full_alpha = cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGBA)
        full_alpha[..., 3] = 255 if valid is None else np.where(valid, 255, 0)
        expected_pixmap = QImage(full_alpha.data, 80, 64, 320, QImage.Format.Format_RGBA8888)
        assert dlg._depth_overlay_pixmap.toImage() == QPixmap.fromImage(expected_pixmap.copy()).toImage()
        assert dlg.depth_colormap.itemText(dlg.depth_colormap.findData("turbo")) == "Turbo"
        assert not dlg.depth_colormap.itemIcon(0).isNull()

        first = dlg._depth_overlay_pixmap.cacheKey()
        monkeypatch.setattr(dlg.doc, "overlay_depth_index", lambda: pytest.fail("Recomputed depth indices"))
        # Changing opacity alone must NOT rebuild the cached colormap QPixmap.
        dlg.depth_opacity.setValue(80)
        QTest.qWait(40)
        assert dlg._depth_overlay_pixmap.cacheKey() == first

        # Changing colormap DOES rebuild the cached pixmap with the new LUT.
        dlg.depth_colormap.setCurrentIndex(dlg.depth_colormap.findData("viridis"))
        dlg.depth_opacity.setValue(100)
        for _ in range(100):
            if dlg._depth_overlay_pixmap.cacheKey() != first:
                break
            QTest.qWait(10)
        color = dlg._depth_overlay_pixmap.toImage().pixelColor(60, 30)
        assert color.getRgb() == (*map(int, get_lut("viridis")[levels[30, 60]][::-1]), 255)
        dlg.chk_depth_map.setChecked(False)
        assert not dlg.depth_overlay_controls.isVisible()

        # _AutoBackgroundDialog keeps static guidance in tooltip + help target instead of an inline essay.
        from dialogs.retouch import _AutoBackgroundDialog
        from locales import trans
        bg_dlg = _AutoBackgroundDialog(dlg.doc, dlg)
        try:
            assert bg_dlg.property("helpTopic") == "retouch_overlays"
            assert trans.t("retouch_auto_bg_suitable") in bg_dlg.toolTip()
            from PyQt6.QtWidgets import QLabel
            inline_texts = [lbl.text() for lbl in bg_dlg.findChildren(QLabel)]
            assert trans.t("retouch_auto_bg_suitable") not in inline_texts
        finally:
            bg_dlg.close()
            bg_dlg.deleteLater()
    finally:
        dlg._allow_close = True
        dlg.close()

    settings.sync()
    monkeypatch.setattr(settings_store, "_settings_singleton", QSettings(ini, QSettings.Format.IniFormat))
    reopened = _open_dialog(qapp, frames, result, rendered_depth=rendered)
    try:
        assert not reopened.depth_overlay_controls.isVisible()
        reopened.chk_depth_map.setChecked(True)
        assert reopened.depth_colormap.currentData() == "viridis"
        assert reopened.depth_opacity.value() == 100
        assert reopened._depth_overlay_pixmap.toImage().pixelColor(60, 30) == color
    finally:
        reopened._allow_close = True
        reopened.close()



def test_45mp_16bit_macro_dab_latency_under_4ms():
    """Verify 45MP 16-bit retouching stays well below the 4ms/dab 120Hz+ budget."""
    rng = np.random.default_rng(19)
    tile = rng.integers(8000, 56000, (128, 128, 3), dtype=np.uint16)
    base = np.tile(tile, (43, 64, 1))[:5464, :8192].copy()
    source = (base // 2 + 12000).astype(np.uint16)
    doc = RetouchDocument(base, _context([source], base))
    doc.set_brush(diameter=128, hardness=0.5, opacity=0.85)
    doc.set_color_tolerance(30)
    doc.set_brush_auto_brightness(True)
    doc.set_source_offset(4, -3)

    # Warmup
    assert doc.begin_stroke(4000, 2700)
    doc.stroke_to(4016, 2700)
    doc.cancel_stroke()

    assert doc.begin_stroke(4000, 2700)
    times = []
    for i in range(1, 16):
        t0 = time.perf_counter()
        doc.stroke_to(4000 + i * 16, 2700)
        times.append((time.perf_counter() - t0) * 1000.0)
    doc.cancel_stroke()
    assert float(np.median(times)) < 4.0
    assert float(np.mean(times)) < 8.0

    # Clone Pattern on 45MP 16-bit
    doc.set_tool("clone")
    doc.set_clone_mode("pattern")
    doc.set_clone_origin(3600, 2500)
    assert doc.begin_stroke(4000, 2700)
    clone_times = []
    for i in range(1, 16):
        t0 = time.perf_counter()
        doc.stroke_to(4000 + i * 16, 2700)
        clone_times.append((time.perf_counter() - t0) * 1000.0)
    doc.cancel_stroke()
    assert float(np.mean(clone_times)) < 4.0


@pytest.mark.parametrize("theme", ["light", "dark", "gray"])
def test_retouch_macro_tools_render_in_all_themes(qapp, theme):
    previous_style = qapp.styleSheet()
    qapp.setStyleSheet(get_theme_style(theme))
    frames = [
        np.full((64, 80, 3), 60, dtype=np.uint8),
        np.full((64, 80, 3), 180, dtype=np.uint8),
    ]
    result = np.full((64, 80, 3), 120, dtype=np.uint8)
    index01 = np.linspace(0.0, 1.0, 80, dtype=np.float32)[None, :].repeat(64, axis=0)
    rendered = {
        "index": index01,
        "valid_rect": (0, 0, 80, 64),
        "reverse_order": False,
        "parameters": {},
        "frame_count": 2,
        "method": "openfocus_b",
        "roi_rect": None,
    }
    dlg = _open_dialog(qapp, frames, result, rendered_depth=rendered)
    try:
        dlg.chk_depth_map.setChecked(True)
        qapp.processEvents()
        assert dlg._depth_overlay_pixmap is not None
        pix = dlg.grab()
        assert not pix.isNull() and pix.width() > 0 and pix.height() > 0
    finally:
        dlg._allow_close = True
        dlg.close()
        qapp.setStyleSheet(previous_style)


def test_retouch_macro_translations_exist_in_all_12_languages():
    en_keys = set(RETOUCH_MACRO_TRANSLATIONS["en"])
    assert len(en_keys) >= 30
    for code in trans.PACK_ORDER:
        table = trans.translations[code]
        missing = en_keys - set(table)
        assert not missing, f"{code}: missing retouch macro keys {sorted(missing)}"
        for key in en_keys:
            assert table[key] and table[key].strip(), f"{code}: empty translation for {key}"
