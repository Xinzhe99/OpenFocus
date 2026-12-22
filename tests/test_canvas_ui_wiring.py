"""Tests, parity checks, and 4K benchmarks for C++17 canvas engine UI wiring.

Covers both wired desktop surfaces:
- Surface A: Wipe / Split Compare (`widgets/wipe_compare.py` + `ui/wipe_compare.py`)
- Surface B: Retouch brush dab & dirty-rect display pyramid (`utils/retouch.py`,
  `utils/_retouch_canvas.py`, `dialogs/retouch.py`, `dialogs/_retouch_widgets.py`)
"""
from __future__ import annotations

import time
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from core import canvas_engine
from core.canvas_engine import DisplayPyramid, native_canvas_available
from core.render_context import build_render_context
from utils.retouch import RetouchDocument, StrokeCoverage, TileHistory, apply_dab


def _require_native() -> None:
    if not native_canvas_available():
        pytest.skip("Native C++17 canvas engine extension is not built")


def _qimage_to_bgra(qimg) -> np.ndarray:
    from PyQt6.QtGui import QImage

    img = qimg.convertToFormat(QImage.Format.Format_ARGB32)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    bits = img.constBits()
    bits.setsize(bpl * h)
    return np.frombuffer(bits, dtype=np.uint8).reshape((h, bpl // 4, 4))[:, :w, :].copy()


# ---------------------------------------------------------------------------
# Surface A — Wipe / Split Compare
# ---------------------------------------------------------------------------


def test_wipe_widget_native_canvas_parity_peek_and_buffer_reuse(qapp) -> None:
    _require_native()
    from PyQt6.QtCore import QPointF
    from ui.qt_image_utils import cv2_to_pixmap
    from widgets.wipe_compare import WipeCompareWidget

    # Distinct synthetic patterns so any misalignment or channel swap fails loudly.
    h, w = 240, 320
    y_grad = np.linspace(20, 230, h, dtype=np.uint8)[:, None]
    x_grad = np.linspace(15, 240, w, dtype=np.uint8)[None, :]
    img_a = np.stack([np.full((h, w), 30, np.uint8), y_grad.repeat(w, 1), np.full((h, w), 220, np.uint8)], axis=2)
    img_b = np.stack([np.full((h, w), 220, np.uint8), x_grad.repeat(h, 0), np.full((h, w), 25, np.uint8)], axis=2)

    pix_a, pix_b = cv2_to_pixmap(img_a), cv2_to_pixmap(img_b)
    widget = WipeCompareWidget()
    try:
        widget.resize(360, 260)
        widget.set_images(pix_a, pix_b, "A: left", "B: right")

        # Compare native C++17 path vs fallback QPainter path across split, zoom/pan, and Space peek.
        for ratio, zoom, pan in ((0.5, 1.0, QPointF(0, 0)), (0.3, 1.8, QPointF(14, -9)), (0.75, 2.5, QPointF(-12, 8))):
            widget._divider_ratio, widget._zoom, widget._pan = ratio, zoom, pan

            widget._use_canvas_engine = True
            native_split = _qimage_to_bgra(widget.grab().toImage())
            assert widget._left_pyramid is not None and widget._left_pyramid.is_native
            assert widget._right_pyramid is not None and widget._right_pyramid.is_native
            buf_ref = widget._canvas_buf
            assert buf_ref is not None

            # Dragging divider or toggling peek reuses the exact same BGRA32 buffer (zero realloc).
            widget.set_divider_ratio(min(0.95, ratio + 0.05))
            widget.grab()
            assert widget._canvas_buf is buf_ref
            widget._divider_ratio = ratio

            widget._use_canvas_engine = False
            fallback_split = _qimage_to_bgra(widget.grab().toImage())

            # Compare away from the 4 px divider seam & top chips where interpolation edge differs slightly.
            div_x = int(ratio * widget.width())
            left_diff = np.abs(
                native_split[50:220, 20 : max(21, div_x - 8), :3].astype(np.int16)
                - fallback_split[50:220, 20 : max(21, div_x - 8), :3].astype(np.int16)
            )
            right_diff = np.abs(
                native_split[50:220, min(widget.width() - 21, div_x + 8) : widget.width() - 20, :3].astype(np.int16)
                - fallback_split[50:220, min(widget.width() - 21, div_x + 8) : widget.width() - 20, :3].astype(np.int16)
            )
            assert int(left_diff.max()) <= 3
            assert int(right_diff.max()) <= 3

        # Space-hold peek via C++17 peek override flips whole view cleanly and restores identically.
        widget._use_canvas_engine = True
        widget._divider_ratio, widget._zoom, widget._pan = 0.4, 1.2, QPointF(0, 0)
        before_peek = widget.grab().toImage()
        assert widget.begin_peek(QPointF(280, 130)) and widget.peek_side() == "left"
        peek_left = _qimage_to_bgra(widget.grab().toImage())
        # Both left and right halves show A (red-dominant: R > 200, B < 50).
        assert peek_left[130, 60, 2] > 200 and peek_left[130, 60, 0] < 50
        assert peek_left[130, 280, 2] > 200 and peek_left[130, 280, 0] < 50
        assert widget.end_peek() and widget.peek_side() == ""
        assert widget.begin_peek(QPointF(40, 130)) and widget.peek_side() == "right"
        peek_right = _qimage_to_bgra(widget.grab().toImage())
        # Both left and right halves show B (blue-dominant: B > 200, R < 50).
        assert peek_right[130, 60, 0] > 200 and peek_right[130, 60, 2] < 50
        assert peek_right[130, 280, 0] > 200 and peek_right[130, 280, 2] < 50
        assert widget.end_peek()
        assert widget.grab().toImage() == before_peek
    finally:
        widget.close()


def test_wipe_widget_cleanup_and_fallback_without_native(qapp, monkeypatch) -> None:
    from ui.qt_image_utils import cv2_to_pixmap
    from widgets.wipe_compare import WipeCompareWidget

    img_a = np.full((120, 160, 3), (20, 40, 210), np.uint8)
    img_b = np.full((120, 160, 3), (210, 40, 20), np.uint8)
    img_c = np.full((120, 160, 3), (20, 210, 40), np.uint8)

    widget = WipeCompareWidget()
    try:
        widget.resize(260, 200)
        if native_canvas_available():
            widget.set_images(cv2_to_pixmap(img_a), cv2_to_pixmap(img_b))
            widget.grab()
            first_pyr = widget._left_pyramid
            assert first_pyr is not None and widget._canvas_buf is not None

            # Switching left image immediately invalidates the previous pyramid.
            widget.set_images(cv2_to_pixmap(img_c), widget._right_pixmap)
            assert widget._left_pyramid is None
            widget.grab()
            assert widget._left_pyramid is not None and widget._left_pyramid is not first_pyr

            # Passing external pyramids and calling hide/clear drops memory cleanly.
            ext_a = DisplayPyramid(img_a, pixel_format="bgr", min_dim=64)
            ext_b = DisplayPyramid(img_b, pixel_format="bgr", min_dim=64)
            widget.set_images(cv2_to_pixmap(img_a), cv2_to_pixmap(img_b), left_pyramid=ext_a, right_pyramid=ext_b)
            widget.grab()
            assert widget._left_pyramid is ext_a and widget._right_pyramid is ext_b

            widget.show()
            widget.hide()
            assert widget._canvas_buf is None and widget._canvas_qimage is None

            widget.clear()
            assert widget._left_pyramid is None and widget._right_pyramid is None
            assert widget._canvas_buf is None and widget._canvas_qimage is None

        # Seamless fallback when _openfocus_native is unavailable.
        monkeypatch.setattr(canvas_engine, "native_canvas_available", lambda: False)
        widget._use_canvas_engine = None
        widget.set_images(cv2_to_pixmap(img_a), cv2_to_pixmap(img_b))
        grab = _qimage_to_bgra(widget.grab().toImage())
        assert widget._left_pyramid is None and widget._right_pyramid is None and widget._canvas_buf is None
        assert grab[100, 60, 2] > 190 and grab[100, 200, 0] > 190
    finally:
        widget.close()


def test_wipe_mixin_caches_highres_pyramids_and_respects_icc_and_exit(qapp, monkeypatch) -> None:
    _require_native()
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtWidgets import QCheckBox, QComboBox, QLabel, QListWidget, QSlider
    from controllers.output_manager import OutputRecord
    from main import OpenFocus
    from ui import wipe_outputs
    from ui.qt_image_utils import cv2_to_pixmap
    from utils import scalebar, watermark
    from widgets.wipe_compare import WipeCompareWidget

    src = np.full((1000, 1200, 3), (15, 25, 210), np.uint8)
    res_b = np.full((1000, 1200, 3), (210, 35, 15), np.uint8)
    res_a = np.full((1000, 1200, 3), (25, 205, 30), np.uint8)
    ctx_b = build_render_context([src], res_b)
    ctx_a = build_render_context([src], res_a)
    record_b = OutputRecord.create(res_b, "highres_b", context=ctx_b)
    record_a = OutputRecord.create(res_a, "highres_a", context=ctx_a)
    all_records = [record_b, record_a]

    records = SimpleNamespace(
        record_for_image=lambda img: next((r for r in all_records if r.image is img), None),
        record_for_row=lambda row: all_records[row] if 0 <= row < len(all_records) else None,
    )
    host = SimpleNamespace(
        output_manager=records,
        fusion_results=[r.image for r in all_records],
        fusion_result=record_b.image,
        registration_results=[],
        current_result_index=0,
        current_display_index=0,
        raw_images=[],
        wipe_active=True,
        enable_ui_icc_preview=False,
        slider_wipe_left=QSlider(Qt.Orientation.Horizontal),
        chk_wipe_follow_left=QCheckBox(),
        lbl_wipe_left_index=QLabel(),
        combo_wipe_left=QComboBox(),
        combo_wipe_right=QComboBox(),
        wipe_widget=WipeCompareWidget(),
        output_list=QListWidget(),
        label_manager=SimpleNamespace(is_enabled_for_target=lambda _t: False, revision=0),
        _bgr_to_pixmap=cv2_to_pixmap,
    )
    host.combo_wipe_left.addItem("source")
    host.combo_wipe_right.addItem("selected")
    for name in (
        "_setup_wipe_sliders", "_setup_wipe_left_slider", "_wipe_record", "_wipe_left_index",
        "_wipe_left_frame", "_wipe_right_index", "_wipe_right_image",
        "_wipe_right_shows_registration", "_wipe_pixmap", "_update_wipe_images",
    ):
        setattr(host, name, MethodType(getattr(OpenFocus, name), host))
    host.chk_wipe_follow_left.setChecked(True)
    for rec in all_records:
        host.output_list.addItem(rec.label)
    host.output_list.setCurrentRow(0)
    monkeypatch.setattr(scalebar, "export_cfg", lambda *a, **kw: None)
    monkeypatch.setattr(watermark, "export_cfg", lambda *a, **kw: None)

    try:
        host.wipe_widget.resize(400, 300)
        host._update_wipe_images()
        assert host.wipe_widget._left_pyramid is not None and host.wipe_widget._left_pyramid.is_native
        assert (host.wipe_widget._left_pyramid.width, host.wipe_widget._left_pyramid.height) == (1200, 1000)
        assert host.wipe_widget._right_pyramid is not None and host.wipe_widget._right_pyramid.is_native
        assert (host.wipe_widget._right_pyramid.width, host.wipe_widget._right_pyramid.height) == (1200, 1000)
        grab = _qimage_to_bgra(host.wipe_widget.grab().toImage())
        assert grab[150, 80, 2] > 190 and grab[150, 320, 0] > 190

        # Pick second output on Side A: both sides use native DisplayPyramids and Space-hold peek flips cleanly.
        host.combo_wipe_left.setCurrentIndex(2)
        wipe_outputs.on_left_changed(host, 2)
        assert host.wipe_widget._left_pyramid is not None and host.wipe_widget._left_pyramid.is_native
        assert (host.wipe_widget._left_pyramid.width, host.wipe_widget._left_pyramid.height) == (1200, 1000)
        assert host.wipe_widget._right_pyramid is not None and host.wipe_widget._right_pyramid.is_native
        assert (host.wipe_widget._right_pyramid.width, host.wipe_widget._right_pyramid.height) == (1200, 1000)
        grab_two = _qimage_to_bgra(host.wipe_widget.grab().toImage())
        assert grab_two[150, 80, 1] > 190 and grab_two[150, 320, 0] > 190

        assert host.wipe_widget.begin_peek(QPointF(320, 150)) and host.wipe_widget.peek_side() == "left"
        peek_a = _qimage_to_bgra(host.wipe_widget.grab().toImage())
        assert peek_a[150, 80, 1] > 190 and peek_a[150, 320, 1] > 190
        assert host.wipe_widget.end_peek()

        # Clearing wipe caches drops the pyramids cleanly.
        host.wipe_widget.clear()
        host._wipe_source_cache = None
        host._wipe_pix_cache = {}
        assert host.wipe_widget._left_pyramid is None and host.wipe_widget._right_pyramid is None
    finally:
        host.wipe_widget.close()


# ---------------------------------------------------------------------------
# Surface B — Retouch Brush Dab & Dirty-Rect DisplayPyramid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("hardness", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("opacity", [0.35, 1.0])
@pytest.mark.parametrize("use_valid_mask", [False, True])
def test_retouch_direct_dab_native_vs_numpy_parity(
    monkeypatch, dtype, channels: int, hardness: float, opacity: float, use_valid_mask: bool
) -> None:
    _require_native()
    rng = np.random.default_rng(17)
    hi = 256 if dtype is np.uint8 else 65536
    shape = (96, 112) if channels == 1 else (96, 112, 3)
    target_native = rng.integers(0, hi, size=shape, dtype=dtype)
    target_ref = target_native.copy()
    source = rng.integers(0, hi, size=shape, dtype=dtype)
    valid = None
    if use_valid_mask:
        valid = np.ones((96, 112), dtype=bool)
        valid[:40, :] = False

    rect_native = apply_dab(
        target_native, source, cx=52.3, cy=46.7, diameter=35,
        hardness=hardness, opacity=opacity, source_valid=valid, offset=(4, -3),
    )
    with monkeypatch.context() as patch:
        patch.setattr(canvas_engine, "native_canvas_available", lambda: False)
        rect_ref = apply_dab(
            target_ref, source, cx=52.3, cy=46.7, diameter=35,
            hardness=hardness, opacity=opacity, source_valid=valid, offset=(4, -3),
        )

    assert rect_native == rect_ref
    diff = np.abs(target_native.astype(np.int32) - target_ref.astype(np.int32))
    # C++ linearly interpolates its cosine LUT whereas NumPy brush_mask rounds to the nearest 1/4096 entry
    # (up to ~13 LSB on 16-bit [0..65535], <= 1 LSB on 8-bit).
    assert int(diff.max()) <= (1 if dtype is np.uint8 else 16)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("tool", ["source", "restore", "clone"])
def test_retouch_document_stroke_native_vs_numpy_and_undo_redo(monkeypatch, dtype, tool: str) -> None:
    _require_native()
    rng = np.random.default_rng(29)
    hi = 256 if dtype is np.uint8 else 65536
    f0 = rng.integers(0, hi, size=(160, 180, 3), dtype=dtype)
    f1 = rng.integers(0, hi, size=(160, 180, 3), dtype=dtype)
    base = rng.integers(0, hi, size=(160, 180, 3), dtype=dtype)

    def run_stroke(native_on: bool) -> RetouchDocument:
        with monkeypatch.context() as patch:
            if not native_on:
                patch.setattr(canvas_engine, "native_canvas_available", lambda: False)
            doc = RetouchDocument(base.copy(), build_render_context([f0, f1], base))
            doc.set_frame(1)
            doc.set_brush(diameter=42, hardness=0.45, opacity=0.65)
            if tool == "restore":
                # Paint once first so restore actually modifies pixels.
                assert doc.begin_stroke(60, 70)
                doc.stroke_to(110, 90)
                assert doc.end_stroke() == "committed"
                doc.set_tool("restore")
            elif tool == "clone":
                doc.set_tool("clone")
                assert doc.set_clone_origin(30, 30)
            assert doc.begin_stroke(65, 75)
            doc.stroke_to(95, 82)
            doc.stroke_to(125, 105)
            assert doc.end_stroke() == "committed"
            return doc

    doc_native = run_stroke(True)
    doc_ref = run_stroke(False)

    diff = np.abs(doc_native.working.astype(np.int32) - doc_ref.working.astype(np.int32))
    assert int(diff.max()) <= 1

    # Undo/redo must be bit-exact back to before/after states.
    painted = doc_native.working.copy()
    assert doc_native.undo()
    if tool == "restore":
        assert doc_native.undo()
    np.testing.assert_array_equal(doc_native.working, doc_native.base)
    assert doc_native.redo()
    if tool == "restore":
        assert doc_native.redo()
    np.testing.assert_array_equal(doc_native.working, painted)


def test_retouch_dialog_dirty_rect_pyramid_updates_and_release(qapp) -> None:
    _require_native()
    from tests.test_retouch import _dialog, _wait_for_source

    dlg, _ = _dialog(qapp)
    try:
        canvas = dlg.result_canvas
        assert canvas._result_pyramid is not None and canvas._result_pyramid.is_native

        dlg._select_frame(2)  # pixel value 180 over base 110
        _wait_for_source(qapp, dlg)
        dlg.doc.set_brush(diameter=24, hardness=0.5, opacity=1.0)
        assert dlg.begin_stroke(50, 48)
        dlg.stroke_to(72, 52)
        dlg.end_stroke()

        # Incremental dirty-rect pyramid must be bit-exact with a full DisplayPyramid rebuild across all levels.
        rebuilt = DisplayPyramid(dlg._result_display, pixel_format="bgr", min_dim=256)
        assert canvas._result_pyramid.num_levels == rebuilt.num_levels
        for lvl in range(rebuilt.num_levels):
            np.testing.assert_array_equal(canvas._result_pyramid.level_bgra(lvl), rebuilt.level_bgra(lvl))

        # Rendered canvas pixels match the fallback QImage path cleanly.
        canvas._use_canvas_engine = True
        native_img = _qimage_to_bgra(canvas.grab().toImage())
        assert canvas._canvas_buf is not None
        canvas._use_canvas_engine = False
        fallback_img = _qimage_to_bgra(canvas.grab().toImage())
        diff = np.abs(native_img[:, :, :3].astype(np.int16) - fallback_img[:, :, :3].astype(np.int16))
        assert int(diff.mean()) < 2.0

        # Undo updates the dirty rect in the pyramid bit-for-bit back to original base.
        canvas._use_canvas_engine = True
        dlg._undo()
        rebuilt_undo = DisplayPyramid(dlg._result_display, pixel_format="bgr", min_dim=256)
        for lvl in range(rebuilt_undo.num_levels):
            np.testing.assert_array_equal(canvas._result_pyramid.level_bgra(lvl), rebuilt_undo.level_bgra(lvl))
    finally:
        dlg._allow_close = True
        dlg.close()
        qapp.processEvents()

    assert dlg.result_canvas._result_pyramid is None
    assert dlg.result_canvas._canvas_buf is None


# ---------------------------------------------------------------------------
# Performance Benchmarks (4K Wipe Redraw + 4K Retouch Brush Stroke)
# ---------------------------------------------------------------------------


def test_benchmark_4k_wipe_and_retouch_speedup(qapp, monkeypatch) -> None:
    """Measure before/after latency on 4K Wipe redraw and 4K Retouch brush + dirty-rect repaint."""
    _require_native()
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtCore import QRectF
    from ui.qt_image_utils import cv2_to_pixmap
    from widgets.wipe_compare import WipeCompareWidget

    w, h = 3840, 2160
    vw, vh = 1280, 720
    x_grad = (np.arange(w, dtype=np.uint32) * 255 // (w - 1)).astype(np.uint8)
    y_grad = (np.arange(h, dtype=np.uint32) * 255 // (h - 1)).astype(np.uint8)
    img_a = np.empty((h, w, 3), dtype=np.uint8)
    img_a[:, :, 0] = x_grad[None, :]
    img_a[:, :, 1] = y_grad[:, None]
    img_a[:, :, 2] = 200
    img_b = np.empty((h, w, 3), dtype=np.uint8)
    img_b[:, :, 0] = 200
    img_b[:, :, 1] = y_grad[:, None]
    img_b[:, :, 2] = 255 - x_grad[None, :]

    # 1. 4K Wipe redraw benchmark (1280x720 viewport, 10 divider positions rendered onto reusable surface).
    pix_a, pix_b = cv2_to_pixmap(img_a), cv2_to_pixmap(img_b)
    pyr_a = DisplayPyramid(img_a, pixel_format="bgr", min_dim=256)
    pyr_b = DisplayPyramid(img_b, pixel_format="bgr", min_dim=256)
    surface = QImage(vw, vh, QImage.Format.Format_ARGB32_Premultiplied)
    widget = WipeCompareWidget()
    try:
        widget.resize(vw, vh)
        widget.set_images(pix_a, pix_b, "A", "B", left_pyramid=pyr_a, right_pyramid=pyr_b)
        iters = 10

        widget._use_canvas_engine = True
        widget.render(surface)  # warm up buffer & thread pool
        t0 = time.perf_counter()
        for i in range(iters):
            widget._divider_ratio = 0.2 + 0.06 * i
            widget.render(surface)
        wipe_native_ms = (time.perf_counter() - t0) * 1000.0 / iters

        widget._use_canvas_engine = False
        widget.render(surface)
        t0 = time.perf_counter()
        for i in range(iters):
            widget._divider_ratio = 0.2 + 0.06 * i
            widget.render(surface)
        wipe_fallback_ms = (time.perf_counter() - t0) * 1000.0 / iters
    finally:
        widget.close()

    # 2. 4K Retouch brush dab (diameter=512) + dirty-rect pyramid update + 1280x720 viewport repaint.
    stroke_iters = 8
    target_native = img_a.copy()
    pyr = DisplayPyramid(target_native, pixel_format="bgr", min_dim=256)
    vp_buf = np.empty((vh, vw, 4), dtype=np.uint8)
    vp_qimg = QImage(vp_buf.data, vw, vh, vw * 4, QImage.Format.Format_ARGB32)
    t0 = time.perf_counter()
    for i in range(stroke_iters):
        dirty = apply_dab(
            target_native, img_b, cx=1100.0 + i * 64.0, cy=1080.0,
            diameter=512, hardness=0.4, opacity=0.75,
        )
        assert dirty is not None
        pyr.update_dirty_rect(target_native, dirty, pixel_format="bgr")
        pyr.render_viewport(vp_buf, src_x=0.0, src_y=0.0, zoom=vw / float(w))
        p = QPainter(surface)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        p.drawImage(0, 0, vp_qimg)
        p.end()
    retouch_native_ms = (time.perf_counter() - t0) * 1000.0 / stroke_iters

    target_ref = img_a.copy()
    q_ref = QImage(target_ref.data, w, h, w * 3, QImage.Format.Format_BGR888)
    with monkeypatch.context() as patch:
        patch.setattr(canvas_engine, "native_canvas_available", lambda: False)
        t0 = time.perf_counter()
        for i in range(stroke_iters):
            dirty = apply_dab(
                target_ref, img_b, cx=1100.0 + i * 64.0, cy=1080.0,
                diameter=512, hardness=0.4, opacity=0.75,
            )
            assert dirty is not None
            p = QPainter(surface)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(QRectF(0, 0, vw, vh), q_ref, QRectF(0, 0, w, h))
            p.end()
        retouch_fallback_ms = (time.perf_counter() - t0) * 1000.0 / stroke_iters

    assert int(np.abs(target_native.astype(np.int16) - target_ref.astype(np.int16)).max()) <= 1
    assert wipe_native_ms < 250.0
    assert retouch_native_ms < 250.0
    print(
        f"\n[4K Canvas UI Wiring Benchmark] "
        f"Wipe(1280x720): native={wipe_native_ms:.2f}ms vs fallback={wipe_fallback_ms:.2f}ms "
        f"({wipe_fallback_ms / max(wipe_native_ms, 1e-6):.2f}x) | "
        f"Retouch(d=512+dirty_rect+repaint): native={retouch_native_ms:.2f}ms vs fallback={retouch_fallback_ms:.2f}ms "
        f"({retouch_fallback_ms / max(retouch_native_ms, 1e-6):.2f}x)"
    )
