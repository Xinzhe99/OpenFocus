"""Tests and 8K performance benchmarks for the C++17 canvas engine and Python facade."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import pytest

from core.canvas_engine import (
    DisplayPyramid,
    composite_brush_dab,
    native_canvas_available,
    render_viewport_bgra,
    render_wipe_viewport_bgra,
)


def _require_native() -> None:
    if not native_canvas_available():
        pytest.skip("Native C++17 canvas engine extension is not built")


def _make_pattern_u8(h: int, w: int, channels: int = 3, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if channels == 1:
        return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    return rng.integers(0, 256, size=(h, w, channels), dtype=np.uint8)


def _make_pattern_u16(h: int, w: int, channels: int = 3, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if channels == 1:
        return rng.integers(0, 65536, size=(h, w), dtype=np.uint16)
    return rng.integers(0, 65536, size=(h, w, channels), dtype=np.uint16)


@pytest.mark.parametrize("pixel_format,channels", [
    ("bgr", 3),
    ("rgb", 3),
    ("bgra", 4),
    ("rgba", 4),
    ("gray", 1),
])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_pyramid_build_bit_exact_parity_all_formats(pixel_format: str, channels: int, dtype) -> None:
    _require_native()
    img = _make_pattern_u8(137, 193, channels) if dtype is np.uint8 else _make_pattern_u16(137, 193, channels)

    pyr_cpp = DisplayPyramid(img, pixel_format=pixel_format, min_dim=32, use_native=True)  # type: ignore[arg-type]
    pyr_np = DisplayPyramid(img, pixel_format=pixel_format, min_dim=32, use_native=False)  # type: ignore[arg-type]

    assert pyr_cpp.is_native
    assert not pyr_np.is_native
    assert pyr_cpp.width == 193
    assert pyr_cpp.height == 137
    assert pyr_cpp.num_levels == pyr_np.num_levels >= 3
    assert pyr_cpp.memory_bytes == pyr_np.memory_bytes

    expected_mem = 0
    for lvl in range(pyr_cpp.num_levels):
        assert pyr_cpp.level_shape(lvl) == pyr_np.level_shape(lvl)
        bgra_cpp = pyr_cpp.level_bgra(lvl)
        bgra_np = pyr_np.level_bgra(lvl)
        assert bgra_cpp.dtype == np.uint8
        assert bgra_cpp.shape[2] == 4
        np.testing.assert_array_equal(bgra_cpp, bgra_np)
        expected_mem += bgra_cpp.nbytes
    assert pyr_cpp.memory_bytes == expected_mem


def test_mipmap_level_selection_and_auto_interp() -> None:
    img = _make_pattern_u8(1024, 2048, 3)
    pyr = DisplayPyramid(img, pixel_format="bgr", min_dim=256)
    # 1024 -> 512 -> 256 => 3 levels (0, 1, 2)
    assert pyr.num_levels == 3
    assert pyr.level_shape(0) == (1024, 2048)
    assert pyr.level_shape(1) == (512, 1024)
    assert pyr.level_shape(2) == (256, 512)

    assert pyr.select_level(8.0) == 0
    assert pyr.select_level(2.0) == 0
    assert pyr.select_level(1.0) == 0
    assert pyr.select_level(0.75) == 0
    assert pyr.select_level(0.5) == 1
    assert pyr.select_level(0.3) == 1
    assert pyr.select_level(0.25) == 2
    assert pyr.select_level(0.05) == 2

    # Auto mode switches to nearest at zoom >= 2.0 and bilinear below 2.0.
    out_auto_hi = np.empty((64, 64, 4), dtype=np.uint8)
    out_near_hi = np.empty((64, 64, 4), dtype=np.uint8)
    render_viewport_bgra(pyr, out_auto_hi, src_x=10.0, src_y=20.0, zoom=2.0, interp="auto")
    render_viewport_bgra(pyr, out_near_hi, src_x=10.0, src_y=20.0, zoom=2.0, interp="nearest")
    np.testing.assert_array_equal(out_auto_hi, out_near_hi)

    out_auto_lo = np.empty((64, 64, 4), dtype=np.uint8)
    out_bili_lo = np.empty((64, 64, 4), dtype=np.uint8)
    render_viewport_bgra(pyr, out_auto_lo, src_x=10.3, src_y=20.7, zoom=1.5, interp="auto")
    render_viewport_bgra(pyr, out_bili_lo, src_x=10.3, src_y=20.7, zoom=1.5, interp="bilinear")
    np.testing.assert_array_equal(out_auto_lo, out_bili_lo)


@pytest.mark.parametrize("zoom", [0.05, 0.25, 0.5, 0.73, 1.0, 1.5, 2.0, 4.0, 8.0])
@pytest.mark.parametrize("interp", ["auto", "nearest", "bilinear"])
def test_viewport_render_parity_across_zooms_and_pan(zoom: float, interp: str) -> None:
    _require_native()
    img = _make_pattern_u8(257, 389, 3, seed=42)
    pyr_cpp = DisplayPyramid(img, pixel_format="rgb", min_dim=32, use_native=True)
    pyr_np = DisplayPyramid(img, pixel_format="rgb", min_dim=32, use_native=False)

    bg = (17, 34, 51, 255)
    out_cpp = np.empty((120, 160, 4), dtype=np.uint8)
    out_np = np.empty((120, 160, 4), dtype=np.uint8)

    # Pan partially out-of-bounds on top-left to test background fill + clamping.
    render_viewport_bgra(pyr_cpp, out_cpp, src_x=-18.5, src_y=-11.25, zoom=zoom, interp=interp, bg_bgra=bg)  # type: ignore[arg-type]
    render_viewport_bgra(pyr_np, out_np, src_x=-18.5, src_y=-11.25, zoom=zoom, interp=interp, bg_bgra=bg)  # type: ignore[arg-type]

    diff = np.abs(out_cpp.astype(np.int16) - out_np.astype(np.int16))
    if interp == "nearest" or (interp == "auto" and zoom >= 2.0):
        assert int(diff.max()) == 0
    else:
        assert int(diff.max()) <= 1


def test_viewport_out_of_bounds_fill() -> None:
    img = _make_pattern_u8(64, 64, 3)
    pyr = DisplayPyramid(img, pixel_format="bgr", min_dim=32)
    bg = (11, 22, 33, 255)

    # Completely off-screen right/bottom and top/left.
    for sx, sy in [(-500.0, -500.0), (500.0, 500.0), (-200.0, 10.0), (10.0, 200.0)]:
        out = pyr.render_viewport(viewport_size=(80, 60), src_x=sx, src_y=sy, zoom=1.0, bg_bgra=bg)
        expected = np.broadcast_to(np.array(bg, dtype=np.uint8), (60, 80, 4))
        np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("split_pos", [0.0, 0.35, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("divider_thickness", [0, 1, 2])
def test_wipe_viewport_render_parity_and_peek(
    orientation: str,
    split_pos: float,
    divider_thickness: int,
) -> None:
    _require_native()
    img_a = _make_pattern_u8(180, 240, 3, seed=1)
    img_b = _make_pattern_u8(180, 240, 3, seed=2)
    pyr_a_cpp = DisplayPyramid(img_a, pixel_format="bgr", min_dim=32, use_native=True)
    pyr_b_cpp = DisplayPyramid(img_b, pixel_format="bgr", min_dim=32, use_native=True)
    pyr_a_np = DisplayPyramid(img_a, pixel_format="bgr", min_dim=32, use_native=False)
    pyr_b_np = DisplayPyramid(img_b, pixel_format="bgr", min_dim=32, use_native=False)

    div_col = (255, 200, 10, 255)
    bg = (25, 25, 25, 255)
    out_cpp = np.empty((110, 150, 4), dtype=np.uint8)
    out_np = np.empty((110, 150, 4), dtype=np.uint8)

    render_wipe_viewport_bgra(
        pyr_a_cpp,
        pyr_b_cpp,
        out_cpp,
        src_x=-10.0,
        src_y=-5.0,
        zoom=0.75,
        split_pos=split_pos,
        orientation=orientation,  # type: ignore[arg-type]
        divider_thickness=divider_thickness,
        divider_bgra=div_col,
        bg_bgra=bg,
    )
    render_wipe_viewport_bgra(
        pyr_a_np,
        pyr_b_np,
        out_np,
        src_x=-10.0,
        src_y=-5.0,
        zoom=0.75,
        split_pos=split_pos,
        orientation=orientation,  # type: ignore[arg-type]
        divider_thickness=divider_thickness,
        divider_bgra=div_col,
        bg_bgra=bg,
    )
    diff = np.abs(out_cpp.astype(np.int16) - out_np.astype(np.int16))
    assert int(diff.max()) <= 1

    # Peek overrides must match single-pyramid render exactly and omit divider.
    for peek, target_pyr in [("a", pyr_a_cpp), ("b", pyr_b_cpp)]:
        out_peek = np.empty((110, 150, 4), dtype=np.uint8)
        out_single = np.empty((110, 150, 4), dtype=np.uint8)
        render_wipe_viewport_bgra(
            pyr_a_cpp,
            pyr_b_cpp,
            out_peek,
            src_x=-10.0,
            src_y=-5.0,
            zoom=0.75,
            split_pos=0.5,
            orientation=orientation,  # type: ignore[arg-type]
            peek=peek,  # type: ignore[arg-type]
            divider_thickness=2,
            divider_bgra=div_col,
            bg_bgra=bg,
        )
        render_viewport_bgra(target_pyr, out_single, src_x=-10.0, src_y=-5.0, zoom=0.75, bg_bgra=bg)
        np.testing.assert_array_equal(out_peek, out_single)


@pytest.mark.parametrize("shape", [(128, 128), (137, 193), (257, 513)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("pixel_format", ["bgr", "rgb"])
def test_update_dirty_rect_bit_exact_vs_full_rebuild(
    shape: tuple[int, int],
    dtype,
    pixel_format: str,
) -> None:
    _require_native()
    h, w = shape
    src = _make_pattern_u8(h, w, 3, seed=10) if dtype is np.uint8 else _make_pattern_u16(h, w, 3, seed=10)
    pyr = DisplayPyramid(src, pixel_format=pixel_format, min_dim=16, use_native=True)  # type: ignore[arg-type]

    # Mutate multiple regions including interior, odd boundaries, and corners.
    rects = [
        (17, 23, 61, 79),
        (0, 0, 5, 7),
        (w - 9, h - 11, w + 20, h + 15),  # extends past edge -> clamped
        (w // 2, h // 2, w // 2 + 1, h // 2 + 1),  # 1x1 update
        (50, 50, 50, 80),  # empty rect -> no-op
    ]
    rng = np.random.default_rng(99)
    max_val = 256 if dtype is np.uint8 else 65536
    for x0, y0, x1, y1 in rects:
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if cx0 < cx1 and cy0 < cy1:
            src[cy0:cy1, cx0:cx1] = rng.integers(0, max_val, size=(cy1 - cy0, cx1 - cx0, 3), dtype=dtype)
        updated = pyr.update_dirty_rect(src, (x0, y0, x1, y1), pixel_format=pixel_format)  # type: ignore[arg-type]
        if cx0 < cx1 and cy0 < cy1:
            assert updated == (cx0, cy0, cx1, cy1)
        else:
            assert updated == (0, 0, 0, 0)

    rebuilt = DisplayPyramid(src, pixel_format=pixel_format, min_dim=16, use_native=True)  # type: ignore[arg-type]
    assert pyr.num_levels == rebuilt.num_levels
    for lvl in range(pyr.num_levels):
        np.testing.assert_array_equal(pyr.level_bgra(lvl), rebuilt.level_bgra(lvl))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("hardness", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("opacity", [0.35, 1.0])
@pytest.mark.parametrize("mask_kind", [None, "float32", "uint8", "bool"])
def test_composite_brush_dab_parity_and_pyramid_chain(
    dtype,
    channels: int,
    hardness: float,
    opacity: float,
    mask_kind: str | None,
) -> None:
    _require_native()
    h, w = 128, 160
    canvas_cpp = _make_pattern_u8(h, w, channels, seed=3) if dtype is np.uint8 else _make_pattern_u16(h, w, channels, seed=3)
    source = _make_pattern_u8(h, w, channels, seed=4) if dtype is np.uint8 else _make_pattern_u16(h, w, channels, seed=4)
    canvas_np = canvas_cpp.copy()

    rng = np.random.default_rng(123)
    mask: np.ndarray | None = None
    if mask_kind == "float32":
        mask = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
        mask[:20, :] = 0.0
    elif mask_kind == "uint8":
        mask = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        mask[:, :20] = 0
    elif mask_kind == "bool":
        mask = rng.integers(0, 2, size=(h, w), dtype=np.uint8).astype(np.bool_)

    rect_cpp = composite_brush_dab(
        canvas_cpp, source, cx=64.25, cy=52.75, radius=24.5,
        hardness=hardness, opacity=opacity, mask=mask, offset=(3, -2), use_native=True,
    )
    rect_np = composite_brush_dab(
        canvas_np, source, cx=64.25, cy=52.75, radius=24.5,
        hardness=hardness, opacity=opacity, mask=mask, offset=(3, -2), use_native=False,
    )

    assert rect_cpp == rect_np
    assert rect_cpp[0] < rect_cpp[2] and rect_cpp[1] < rect_cpp[3]
    diff = np.abs(canvas_cpp.astype(np.int32) - canvas_np.astype(np.int32))
    assert int(diff.max()) <= 1

    # Chain tight dirty rect straight into DisplayPyramid.update_dirty_rect for 3-channel images.
    if channels == 3:
        orig_canvas = _make_pattern_u8(h, w, 3, seed=3) if dtype is np.uint8 else _make_pattern_u16(h, w, 3, seed=3)
        pyr = DisplayPyramid(orig_canvas, pixel_format="bgr", min_dim=16, use_native=True)
        pyr.update_dirty_rect(canvas_cpp, rect_cpp, pixel_format="bgr")
        rebuilt = DisplayPyramid(canvas_cpp, pixel_format="bgr", min_dim=16, use_native=True)
        for lvl in range(pyr.num_levels):
            np.testing.assert_array_equal(pyr.level_bgra(lvl), rebuilt.level_bgra(lvl))


def test_edge_cases_and_thread_safety() -> None:
    _require_native()
    # Tiny 1x1, 1x5, 5x1 images.
    for h, w in [(1, 1), (1, 5), (5, 1), (2, 3), (3, 2)]:
        img = _make_pattern_u8(h, w, 3, seed=h * 10 + w)
        pyr = DisplayPyramid(img, pixel_format="bgr", min_dim=1, use_native=True)
        out = pyr.render_viewport(viewport_size=(16, 16), src_x=-2.0, src_y=-2.0, zoom=3.0)
        assert out.shape == (16, 16, 4)
        out_bili = pyr.render_viewport(viewport_size=(16, 16), src_x=-2.0, src_y=-2.0, zoom=0.5, interp="bilinear")
        assert out_bili.shape == (16, 16, 4)

    # Empty viewport (0 width or 0 height) is a clean no-op.
    img = _make_pattern_u8(64, 64, 3)
    pyr = DisplayPyramid(img, pixel_format="bgr")
    assert pyr.render_viewport(viewport_size=(0, 32)).shape == (32, 0, 4)
    assert pyr.render_viewport(viewport_size=(32, 0)).shape == (0, 32, 4)

    # Out-of-bounds brush dab, zero radius, zero opacity, and all-zero mask return empty rect.
    canvas = _make_pattern_u8(64, 64, 3, seed=5)
    source = _make_pattern_u8(64, 64, 3, seed=6)
    snap = canvas.copy()
    assert composite_brush_dab(canvas, source, -50.0, -50.0, 10.0) == (0, 0, 0, 0)
    assert composite_brush_dab(canvas, source, 32.0, 32.0, 0.0) == (0, 0, 0, 0)
    assert composite_brush_dab(canvas, source, 32.0, 32.0, 10.0, opacity=0.0) == (0, 0, 0, 0)
    zero_mask = np.zeros((64, 64), dtype=np.uint8)
    assert composite_brush_dab(canvas, source, 32.0, 32.0, 10.0, mask=zero_mask) == (0, 0, 0, 0)
    np.testing.assert_array_equal(canvas, snap)

    # Concurrent viewport renders on shared DisplayPyramid (GIL released in C++).
    big = _make_pattern_u8(512, 512, 3, seed=8)
    shared_pyr = DisplayPyramid(big, pixel_format="bgr", min_dim=64, use_native=True)
    ref = shared_pyr.render_viewport(viewport_size=(256, 256), src_x=12.5, src_y=24.5, zoom=0.65)

    def _worker(_: int) -> np.ndarray:
        return shared_pyr.render_viewport(viewport_size=(256, 256), src_x=12.5, src_y=24.5, zoom=0.65, num_threads=2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(8)))
    for res in results:
        np.testing.assert_array_equal(res, ref)


def test_benchmark_8k_canvas_engine() -> None:
    """8K (7680x4320) workload benchmark: pyramid build, 1080p pan/zoom, wipe, and dirty-rect brush."""
    _require_native()
    w, h = 7680, 4320
    vw, vh = 1920, 1080

    # Deterministic lightweight 8K synthetic gradient/checkerboard (fast to initialize).
    x_grad = (np.arange(w, dtype=np.uint32) * 255 // (w - 1)).astype(np.uint8)
    y_grad = (np.arange(h, dtype=np.uint32) * 255 // (h - 1)).astype(np.uint8)
    img_a = np.empty((h, w, 3), dtype=np.uint8)
    img_a[:, :, 0] = x_grad[None, :]
    img_a[:, :, 1] = y_grad[:, None]
    img_a[:, :, 2] = (x_grad[None, :] ^ y_grad[:, None])

    img_b = np.empty((h, w, 3), dtype=np.uint8)
    img_b[:, :, 0] = 255 - x_grad[None, :]
    img_b[:, :, 1] = y_grad[:, None]
    img_b[:, :, 2] = x_grad[None, :]

    # 1. Pyramid build (8K BGR -> BGRA32 mipmap stack).
    t0 = time.perf_counter()
    pyr_a = DisplayPyramid(img_a, pixel_format="bgr", min_dim=256, use_native=True)
    build_ms = (time.perf_counter() - t0) * 1000.0
    pyr_b = DisplayPyramid(img_b, pixel_format="bgr", min_dim=256, use_native=True)
    assert pyr_a.num_levels == 6  # 4320 -> 2160 -> 1080 -> 540 -> 270 -> 135
    assert pyr_a.memory_bytes > h * w * 4

    # 2. 1080p viewport pan/zoom render (zero per-frame allocations).
    out_vp = np.empty((vh, vw, 4), dtype=np.uint8)
    # Warm up thread pool.
    render_viewport_bgra(pyr_a, out_vp, src_x=500.0, src_y=300.0, zoom=0.5)
    vp_iters = 20
    t0 = time.perf_counter()
    for i in range(vp_iters):
        render_viewport_bgra(pyr_a, out_vp, src_x=400.0 + i * 7.5, src_y=250.0 + i * 5.0, zoom=0.5)
    vp_ms = (time.perf_counter() - t0) * 1000.0 / vp_iters

    # 3. 1080p single-pass wipe render.
    render_wipe_viewport_bgra(pyr_a, pyr_b, out_vp, src_x=500.0, src_y=300.0, zoom=0.5, split_pos=0.5, divider_thickness=2)
    t0 = time.perf_counter()
    for i in range(vp_iters):
        render_wipe_viewport_bgra(
            pyr_a, pyr_b, out_vp,
            src_x=500.0, src_y=300.0, zoom=0.5,
            split_pos=0.2 + 0.03 * i,
            orientation="vertical",
            divider_thickness=2,
        )
    wipe_ms = (time.perf_counter() - t0) * 1000.0 / vp_iters

    # 4. 256x256 (radius=128) brush dab + incremental dirty-rect pyramid update.
    brush_iters = 10
    t0 = time.perf_counter()
    for i in range(brush_iters):
        dirty = composite_brush_dab(
            img_a, img_b, cx=3840.0 + i * 12.0, cy=2160.0, radius=128.0, hardness=0.4, opacity=0.8
        )
        pyr_a.update_dirty_rect(img_a, dirty, pixel_format="bgr")
    dirty_brush_ms = (time.perf_counter() - t0) * 1000.0 / brush_iters

    # Sanity assertions (generous CI upper bounds while verifying real native speedup).
    assert vp_ms < 15.0, f"8K->1080p viewport render unexpectedly slow: {vp_ms:.2f} ms"
    assert wipe_ms < 15.0, f"8K->1080p wipe render unexpectedly slow: {wipe_ms:.2f} ms"
    assert dirty_brush_ms < 15.0, f"256x256 brush + dirty-rect update unexpectedly slow: {dirty_brush_ms:.2f} ms"
    assert build_ms < 1000.0, f"8K pyramid build unexpectedly slow: {build_ms:.2f} ms"
