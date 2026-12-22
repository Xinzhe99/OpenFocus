"""Unit, parity, lifecycle, fallback, and 4K/8K benchmark tests for C++17 canvas wiring.

Covers:
- Shared bounded pyramid cache (`widgets/_canvas_pyramid.py`)
- Surface 1: Main zoomable preview canvas (`widgets/magnifier_label.py`)
- Surface 2: Method Compare canvases & dialog (`widgets/compare_canvas.py`, `dialogs/compare.py`)
"""
from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QImage, QPixmap

from core import canvas_engine
from core.canvas_engine import DisplayPyramid, native_canvas_available
from ui.qt_image_utils import cv2_to_pixmap
from widgets import _canvas_pyramid as cp
from widgets._canvas_pyramid import (
    PYRAMID_MAX_BYTES,
    CanvasPyramidCache,
    compare_array_pyramid,
    compare_entry_pyramid,
)
from widgets.compare_canvas import DetailCanvas, SourceCanvas
from widgets.magnifier_label import MagnifierLabel


def _require_native() -> None:
    if not native_canvas_available():
        pytest.skip("Native C++17 canvas engine extension is not built")


def _qimage_to_bgra(qimg: QImage) -> np.ndarray:
    img = qimg.convertToFormat(QImage.Format.Format_ARGB32)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    bits = img.constBits()
    bits.setsize(bpl * h)
    return np.frombuffer(bits, dtype=np.uint8).reshape((h, bpl // 4, 4))[:, :w, :].copy()


def _make_pattern_bgr(h: int, w: int) -> np.ndarray:
    """Distinct smooth gradient + color quadrant pattern to catch channel/offset bugs."""
    y_grad = np.linspace(20, 235, h, dtype=np.uint8)[:, None]
    x_grad = np.linspace(15, 240, w, dtype=np.uint8)[None, :]
    b = np.broadcast_to(x_grad, (h, w)).copy()
    g = np.broadcast_to(y_grad, (h, w)).copy()
    r = ((b.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    img = np.stack([b, g, r], axis=2)
    img[: h // 4, : w // 4] = (30, 50, 220)
    img[3 * h // 4 :, 3 * w // 4 :] = (220, 60, 30)
    return img


# ---------------------------------------------------------------------------
# Shared CanvasPyramidCache, Memory Bounds & WeakSet/atexit Lifecycle
# ---------------------------------------------------------------------------


def test_pyramid_cache_bounds_icc_and_atexit_release() -> None:
    _require_native()
    small = np.full((400, 400, 3), (30, 80, 190), np.uint8)
    large = np.full((1024, 1024, 3), (30, 80, 190), np.uint8)

    # Below 1 MP threshold -> skipped by default.
    assert compare_array_pyramid(small) is None
    # Above 1 MP unmanaged -> native DisplayPyramid built.
    pyr = compare_array_pyramid(large)
    assert pyr is not None and pyr.is_native and pyr.memory_bytes <= PYRAMID_MAX_BYTES

    # Linear DNG metadata or active ICC/display profile -> skipped to preserve color management.
    assert compare_array_pyramid(large, metadata={"wb": 1}) is None
    assert compare_array_pyramid(large, icc_profile=b"fake-icc", apply_icc=True) is None
    assert compare_array_pyramid(large, display_profile=b"fake-disp", apply_icc=True) is None
    # When apply_icc=False, ICC profile does not block pyramid acceleration.
    assert compare_array_pyramid(large, icc_profile=b"fake-icc", apply_icc=False) is not None

    # Oversize memory budget guard (> max_bytes) -> skipped.
    assert cp.array_to_pyramid(large, max_bytes=1024, min_pixels=0) is None

    # Compare entry peer budget cap & priority eviction.
    e1 = {"image": large}
    e2 = {"image": large.copy()}
    cap = int(pyr.memory_bytes * 1.4)
    p1 = compare_entry_pyramid(e1, peer_entries=[e1, e2], max_total_bytes=cap, priority=False)
    assert p1 is not None and e1["pyramid"] is p1
    # Second entry without priority respects total cap.
    assert compare_entry_pyramid(e2, peer_entries=[e1, e2], max_total_bytes=cap, priority=False) is None
    # With priority=True, peer is evicted so total stays <= cap.
    p2 = compare_entry_pyramid(e2, peer_entries=[e1, e2], max_total_bytes=cap, priority=True)
    assert p2 is not None and e1["pyramid"] is None and e2["pyramid"] is p2

    # WeakSet + atexit helper releases all live caches deterministically.
    cache = CanvasPyramidCache(min_pixels=0)
    pix = cv2_to_pixmap(small)
    cache.sync(pix)
    assert cache.ensure_pyramid(pix) is not None
    cache.ensure_buffer(64, 64)
    assert cache in cp._LIVE_CACHES
    cp._release_all_caches()
    assert cache.pyramid is None and cache.buf is None and cache.qimage is None


# ---------------------------------------------------------------------------
# Surface 1 — Main Preview Canvas (MagnifierLabel)
# ---------------------------------------------------------------------------


def test_magnifier_label_native_vs_fallback_parity_and_buffer_reuse(qapp) -> None:
    _require_native()
    img = _make_pattern_bgr(1024, 1280)
    pix = cv2_to_pixmap(img)

    label = MagnifierLabel()
    try:
        label.resize(480, 360)
        label.set_display_pixmap(pix)
        assert label._source_pixmap is pix

        for zoom, pan, interactive in (
            (1.0, QPointF(0.0, 0.0), False),
            (2.2, QPointF(36.0, -24.0), False),
            (3.5, QPointF(-48.0, 32.0), True),
        ):
            label._zoom_factor = zoom
            label._pan_offset = QPointF(pan)
            label._interactive_transform = interactive

            label._canvas_cache.use_native = True
            native_img = _qimage_to_bgra(label.grab().toImage())
            assert label._canvas_cache.pyramid is not None and label._canvas_cache.pyramid.is_native
            buf_ref = label._canvas_cache.buf
            qimg_ref = label._canvas_cache.qimage
            assert buf_ref is not None and qimg_ref is not None
            assert qimg_ref.format() == QImage.Format.Format_ARGB32

            # Pan slightly -> exact same BGRA32 backing buffer reused (zero reallocation).
            label._pan_offset = pan + QPointF(5.0, -3.0)
            label.grab()
            assert label._canvas_cache.buf is buf_ref
            assert label._canvas_cache.qimage is qimg_ref
            label._pan_offset = QPointF(pan)

            label._canvas_cache.use_native = False
            fallback_img = _qimage_to_bgra(label.grab().toImage())

            # Interior pixels match closely (ignoring minor edge rounding on letterbox boundary).
            diff = np.abs(native_img[20:-20, 20:-20, :3].astype(np.int16) - fallback_img[20:-20, 20:-20, :3].astype(np.int16))
            assert float(diff.mean()) <= 2.5
            assert int(np.percentile(diff, 99)) <= 6
    finally:
        label.close()


def test_magnifier_label_loupe_alpha_overlays_and_external_pyramid(qapp, monkeypatch) -> None:
    _require_native()
    img = _make_pattern_bgr(1024, 1280)
    preview = cv2_to_pixmap(img[::4, ::4])
    ext_pyr = DisplayPyramid(img, pixel_format="bgr", min_dim=256)
    region_requests = []

    label = MagnifierLabel()
    try:
        label.resize(420, 320)
        label.sourceRegionRequested.connect(lambda key, req: region_requests.append((key, req)))
        label.set_display_pixmap(preview, source_size=(1280, 1024), source_key="ext-frame", source_pyramid=ext_pyr)
        label._zoom_factor = 2.0
        label._magnifier_active = True
        label._magnifier_pos = QPointF(210.0, 160.0)
        label.roi_mode = True
        label._roi_rect = QRectF(100, 100, 300, 200)

        grab = _qimage_to_bgra(label.grab().toImage())
        assert label._canvas_cache.pyramid is ext_pyr
        assert label._canvas_cache._loupe_buf is not None
        assert region_requests == []
        # Verify image rendered non-blank content and ROI overlay survived.
        assert grab[:, :, :3].std() > 10.0

        # High-DPI fractional scaling (1.5x) renders cleanly without crash or mismatch.
        monkeypatch.setattr(label, "devicePixelRatioF", lambda: 1.5)
        label._composite_key = None
        dpi_grab = _qimage_to_bgra(label.grab().toImage())
        assert dpi_grab.shape[0] > 0 and dpi_grab.shape[1] > 0

        # Transparent / alpha-channel image preserves transparency on native path.
        alpha_pix = QPixmap(1024, 1024)
        alpha_pix.fill(Qt.GlobalColor.transparent)
        label.roi_mode = False
        label._magnifier_active = False
        label.set_display_pixmap(alpha_pix)
        label._zoom_factor = 1.0
        label._pan_offset = QPointF(0.0, 0.0)
        label._update_scaled_pixmap(clamp=False, schedule_update=False)
        backing = label._backing_pixmaps[label._backing_index].toImage()
        assert backing.pixelColor(backing.width() // 2, backing.height() // 2).alpha() == 0
    finally:
        label.close()


def test_magnifier_label_cleanup_and_fallback_without_native(qapp, monkeypatch) -> None:
    img_a = np.full((1024, 1024, 3), (20, 40, 210), np.uint8)
    img_b = np.full((1024, 1024, 3), (210, 40, 20), np.uint8)
    pix_a, pix_b = cv2_to_pixmap(img_a), cv2_to_pixmap(img_b)

    label = MagnifierLabel()
    try:
        label.resize(320, 240)
        if native_canvas_available():
            label.set_display_pixmap(pix_a)
            label.grab()
            first_pyr = label._canvas_cache.pyramid
            assert first_pyr is not None and label._canvas_cache.buf is not None

            # Replacing image invalidates old pyramid and builds a fresh one.
            label.set_display_pixmap(pix_b)
            label.grab()
            assert label._canvas_cache.pyramid is not None and label._canvas_cache.pyramid is not first_pyr

            # Hide releases internal pyramid & BGRA32 buffers.
            label.show()
            label.hide()
            assert label._canvas_cache.pyramid is None and label._canvas_cache.buf is None

            # Clear & close release everything including external pyramids.
            ext_pyr = DisplayPyramid(img_a, pixel_format="bgr", min_dim=256)
            label.set_display_pixmap(pix_a, source_size=(1024, 1024), source_key="k", source_pyramid=ext_pyr)
            label.show()
            label.hide()
            assert label._canvas_cache.pyramid is ext_pyr and label._canvas_cache.buf is None
            label.clear()
            assert label._canvas_cache.pyramid is None and label._canvas_cache.buf is None

        # Seamless fallback when _openfocus_native is absent.
        monkeypatch.setattr(canvas_engine, "native_canvas_available", lambda: False)
        label._canvas_cache.use_native = None
        label.set_display_pixmap(pix_a)
        grab = _qimage_to_bgra(label.grab().toImage())
        assert label._canvas_cache.pyramid is None and label._canvas_cache.buf is None
        center = grab[grab.shape[0] // 2, grab.shape[1] // 2]
        assert center[2] > 190 and center[0] < 40
    finally:
        label.close()


# ---------------------------------------------------------------------------
# Surface 2 — Method Compare Canvases & CompareDialog
# ---------------------------------------------------------------------------


def test_source_and_detail_canvas_parity_cleanup_and_fallback(qapp, monkeypatch) -> None:
    img = _make_pattern_bgr(1024, 1280)
    pix = cv2_to_pixmap(img)

    src_canvas = SourceCanvas("Ref")
    det_canvas = DetailCanvas("Method A")
    try:
        src_canvas.resize(400, 300)
        det_canvas.resize(340, 340)

        if native_canvas_available():
            ext_pyr = DisplayPyramid(img, pixel_format="bgr", min_dim=256)

            # SourceCanvas: full-rect pixmap_rect + zoom/pan parity & buffer reuse.
            src_canvas.set_pixmap(pix, reset=True, pixmap_rect=QRectF(pix.rect()))
            src_canvas._zoom, src_canvas._pan = 0.6, QPointF(18.0, -14.0)
            src_canvas.set_region_enabled(False)

            src_canvas._canvas_cache.use_native = True
            native_src = _qimage_to_bgra(src_canvas.grab().toImage())
            assert src_canvas._canvas_cache.pyramid is not None and src_canvas._canvas_cache.pyramid.is_native
            buf_ref = src_canvas._canvas_cache.buf
            src_canvas._pan = QPointF(22.0, -10.0)
            src_canvas.grab()
            assert src_canvas._canvas_cache.buf is buf_ref
            src_canvas._pan = QPointF(18.0, -14.0)

            src_canvas._canvas_cache.use_native = False
            fallback_src = _qimage_to_bgra(src_canvas.grab().toImage())
            # Exclude top-right title badge and 2px border.
            diff_src = np.abs(native_src[36:-4, 4:-4, :3].astype(np.int16) - fallback_src[36:-4, 4:-4, :3].astype(np.int16))
            assert float(diff_src.mean()) <= 2.5

            # External pyramid skips viewport_tiles requests.
            src_canvas.set_pixmap(pix, reset=True, source_size=(1280, 1024), preview_only=True, pyramid=ext_pyr)
            src_canvas.show()
            assert src_canvas.viewport_tiles(512) == ()
            src_canvas.hide()
            assert src_canvas._canvas_cache.buf is None and src_canvas._canvas_cache.pyramid is ext_pyr
            src_canvas.set_pixmap(None)
            assert src_canvas._canvas_cache.pyramid is None

            # DetailCanvas: non-zero origin pyramid_bounds detail crop + full-view parity.
            entry_bounds = (100, 80, 1280, 1024)
            region = (340, 260, 340, 340)
            crop = img[260 - 80 : 260 - 80 + 340, 340 - 100 : 340 - 100 + 340]
            crop_pix = cv2_to_pixmap(crop)
            det_canvas.set_region(region)
            det_canvas.set_view_mode("detail")
            det_canvas.set_result(crop_pix, region, full=False, pyramid=ext_pyr, pyramid_bounds=entry_bounds)

            det_canvas._canvas_cache.use_native = True
            native_det = _qimage_to_bgra(det_canvas.grab().toImage())
            assert det_canvas._canvas_cache.buf is not None

            det_canvas._canvas_cache.use_native = False
            fallback_det = _qimage_to_bgra(det_canvas.grab().toImage())
            diff_det = np.abs(native_det[36:-4, 4:-4, :3].astype(np.int16) - fallback_det[36:-4, 4:-4, :3].astype(np.int16))
            assert int(diff_det.max()) <= 2

            # Full view mode parity.
            det_canvas.set_view_mode("full")
            det_canvas.set_result(pix, entry_bounds, full=True, pyramid=ext_pyr, pyramid_bounds=entry_bounds)
            det_canvas._canvas_cache.use_native = True
            native_full = _qimage_to_bgra(det_canvas.grab().toImage())
            det_canvas._canvas_cache.use_native = False
            fallback_full = _qimage_to_bgra(det_canvas.grab().toImage())
            diff_full = np.abs(native_full[36:-4, 4:-4, :3].astype(np.int16) - fallback_full[36:-4, 4:-4, :3].astype(np.int16))
            assert float(diff_full.mean()) <= 2.5

            det_canvas.show()
            det_canvas.hide()
            assert det_canvas._canvas_cache.buf is None
            det_canvas.set_result(None, None)
            assert det_canvas._canvas_cache.pyramid is None

        # Seamless fallback when _openfocus_native is absent.
        monkeypatch.setattr(canvas_engine, "native_canvas_available", lambda: False)
        src_canvas._canvas_cache.use_native = None
        det_canvas._canvas_cache.use_native = None
        src_canvas.set_pixmap(pix, reset=True)
        src_grab = _qimage_to_bgra(src_canvas.grab().toImage())
        assert src_canvas._canvas_cache.pyramid is None and src_canvas._canvas_cache.buf is None
        assert src_grab[:, :, :3].std() > 10.0

        det_canvas.set_view_mode("full")
        det_canvas.set_result(pix, (0, 0, 1280, 1024), full=True)
        det_grab = _qimage_to_bgra(det_canvas.grab().toImage())
        assert det_canvas._canvas_cache.pyramid is None and det_canvas._canvas_cache.buf is None
        assert det_grab[:, :, :3].std() > 10.0
    finally:
        src_canvas.close()
        det_canvas.close()


def test_compare_dialog_wires_and_releases_pyramids(qapp) -> None:
    _require_native()
    from PyQt6.QtWidgets import QWidget
    from dialogs.compare import CompareDialog

    frame_a = _make_pattern_bgr(1024, 1280)
    frame_b = np.clip(frame_a.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    host = QWidget()
    host.experimental_features = True
    host.legacy_features = True
    host.raw_images = [frame_a, frame_b]
    host.image_filenames = ["a.png", "b.png"]
    host.excluded_indices = set()
    host.source_revision = 1
    host.enable_ui_icc_preview = False
    host.linear_dng_metadata = None
    host.image_icc_profiles = []
    host.fusion_results = []
    host.registration_results = []
    host.output_manager = None
    host.current_fusion_method = lambda: "openfocus_a"
    host.current_alignment_method = lambda: "none"
    host.brightness_option_for = lambda _opt, _m: False
    host.registration_parameters_for = lambda _m: {}
    host.reg_downscale_width = 1024
    host.sharpen_output = False
    host.stack_reverse_order = False
    host.tile_enabled = False
    host.thread_count = 1

    dialog = CompareDialog(host)
    try:
        dialog._auto_enabled = False
        dialog._preview_timer.stop()
        # Wire unmanaged 1.3 MP reference frame -> ref_canvas gets native DisplayPyramid.
        dialog._set_reference_image(frame_a, frame_a[::4, ::4], True)
        assert dialog.ref_canvas._canvas_cache.pyramid is not None
        assert dialog.ref_canvas._canvas_cache.pyramid.is_native

        # Inject a full fused candidate entry & refresh -> DetailCanvas + result_detail get pyramid.
        method = dialog._selected_methods()[0]
        key = dialog._result_key(method)
        small_pix = cv2_to_pixmap(frame_a[::4, ::4])
        bounds = (0, 0, 1280, 1024)
        entry = {
            "key": key,
            "image": frame_a,
            "bounds": bounds,
            "full": True,
            "display": ((key, True, None, 340, False, b""), small_pix, bounds, True),
        }
        dialog._results[method] = entry
        dialog._full_results[method] = entry
        dialog.view_combo.setCurrentIndex(dialog.view_combo.findData("full"))
        dialog._select_method(method)
        dialog._refresh_panes()

        canvas = dialog._canvases[method]
        assert entry.get("pyramid") is not None and entry["pyramid"].is_native
        assert canvas._canvas_cache.pyramid is entry["pyramid"]

        dialog._toggle_inspection()
        assert dialog.result_detail._canvas_cache.pyramid is entry["pyramid"]
        dialog.result_detail.grab()
        assert dialog.result_detail._canvas_cache.buf is not None

        # Close releases every pyramid & buffer across ref_canvas, DetailCanvas, and result_detail.
        dialog.close()
        deadline = time.monotonic() + 5.0
        while not dialog._finalized and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert dialog._finalized
        assert dialog.ref_canvas._canvas_cache.pyramid is None
        assert dialog.result_detail._canvas_cache.pyramid is None
        assert canvas._canvas_cache.pyramid is None
    finally:
        if not dialog._finalized:
            dialog.close()
            deadline = time.monotonic() + 3.0
            while not dialog._finalized and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.01)
        host.close()


# ---------------------------------------------------------------------------
# 4K / 8K Before/After Latency & Memory Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label_name,shape", [("4K", (2160, 3840)), ("8K", (4320, 7680))])
def test_4k_8k_canvas_benchmarks_main_and_compare(qapp, label_name: str, shape: tuple[int, int]) -> None:
    _require_native()
    h, w = shape
    row = np.linspace(10, 245, w, dtype=np.uint8)
    col = np.linspace(20, 235, h, dtype=np.uint8)
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = row[None, :]
    img[:, :, 1] = col[:, None]
    img[:, :, 2] = (row[None, :] ^ col[:, None])
    pix = cv2_to_pixmap(img)
    ext_pyr = DisplayPyramid(img, pixel_format="bgr", min_dim=256)
    assert ext_pyr.is_native and ext_pyr.memory_bytes <= PYRAMID_MAX_BYTES

    vw, vh = 1280, 720
    frames = 15
    zooms = [1.0 + 0.15 * (i % 5) for i in range(frames)]
    pans = [QPointF(-30.0 + i * 5.0, 20.0 - i * 4.0) for i in range(frames)]

    # --- Surface 1: MagnifierLabel (interactive drag/wheel + refined smooth) ---
    mag = MagnifierLabel()
    try:
        mag.resize(vw, vh)
        mag.set_display_pixmap(pix, source_size=(w, h), source_key=label_name, source_pixmap=pix, source_pyramid=ext_pyr)

        def _bench_mag(use_native: bool, interactive: bool) -> float:
            mag._canvas_cache.use_native = use_native
            mag._interactive_transform = interactive
            mag._zoom_factor, mag._pan_offset = 1.2, QPointF(0, 0)
            mag._update_scaled_pixmap(clamp=False, schedule_update=False)
            t0 = time.perf_counter()
            for z, p in zip(zooms, pans):
                mag._zoom_factor, mag._pan_offset = z, p
                mag._update_scaled_pixmap(clamp=False, schedule_update=False)
            return (time.perf_counter() - t0) * 1000.0 / frames

        mag_inter_before = _bench_mag(False, True)
        mag_inter_after = _bench_mag(True, True)
        buf_ref = mag._canvas_cache.buf
        mag_ref_before = _bench_mag(False, False)
        mag_ref_after = _bench_mag(True, False)
        assert mag._canvas_cache.buf is buf_ref
    finally:
        mag.close()

    # --- Surface 2: Compare SourceCanvas (fit-to-viewport pan/zoom) ---
    cmp_canvas = SourceCanvas(f"Compare {label_name}")
    try:
        cmp_canvas.resize(vw, vh)
        cmp_canvas.set_pixmap(pix, reset=True, source_size=(w, h), pyramid=ext_pyr)
        cmp_canvas.set_region_enabled(False)
        fit_z = cmp_canvas._fit_zoom()

        def _bench_cmp(use_native: bool, *, drag_pan: bool = False) -> float:
            cmp_canvas._canvas_cache.use_native = use_native
            cmp_canvas._pan_from = QPointF(0, 0) if drag_pan else None
            cmp_canvas._zoom, cmp_canvas._pan = fit_z * 1.1, QPointF(0, 0)
            cmp_canvas.grab()
            t0 = time.perf_counter()
            for z, p in zip(zooms, pans):
                cmp_canvas._zoom, cmp_canvas._pan = fit_z * z, p
                cmp_canvas.grab()
            cmp_canvas._pan_from = None
            return (time.perf_counter() - t0) * 1000.0 / frames

        cmp_pan_before = _bench_cmp(False, drag_pan=True)
        cmp_pan_after = _bench_cmp(True, drag_pan=True)
        cmp_before = _bench_cmp(False, drag_pan=False)
        cmp_after = _bench_cmp(True, drag_pan=False)
        buf_ref = cmp_canvas._canvas_cache.buf
        cmp_canvas._pan = QPointF(1.0, 1.0)
        cmp_canvas.grab()
        assert cmp_canvas._canvas_cache.buf is buf_ref
    finally:
        cmp_canvas.close()

    pyr_mib = ext_pyr.memory_bytes / (1024.0 * 1024.0)
    print(
        f"\n[BENCH {label_name} {w}x{h} -> {vw}x{vh}, pyr={pyr_mib:.1f} MiB]\n"
        f"  MagnifierLabel interactive:   {mag_inter_before:.2f} ms -> {mag_inter_after:.2f} ms ({mag_inter_before / max(mag_inter_after, 1e-3):.2f}x)\n"
        f"  MagnifierLabel refined:       {mag_ref_before:.2f} ms -> {mag_ref_after:.2f} ms ({mag_ref_before / max(mag_ref_after, 1e-3):.2f}x)\n"
        f"  Compare SourceCanvas pan:     {cmp_pan_before:.2f} ms -> {cmp_pan_after:.2f} ms ({cmp_pan_before / max(cmp_pan_after, 1e-3):.2f}x)\n"
        f"  Compare SourceCanvas refined: {cmp_before:.2f} ms -> {cmp_after:.2f} ms ({cmp_before / max(cmp_after, 1e-3):.2f}x)"
    )
    assert mag_inter_after < 200.0 and mag_ref_after < 200.0 and cmp_pan_after < 200.0 and cmp_after < 200.0
    assert ext_pyr.memory_bytes <= PYRAMID_MAX_BYTES
