"""Tests for the OpenFocus Interactive Live Color Preview engine (core/live_preview.py)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import laplacian_sharpness as _laplacian_var
from core.live_preview import (
    LIVE_PREVIEW_METHODS,
    PREVIEW_SIZES,
    LivePreviewCancelled,
    LivePreviewRequest,
    LivePreviewResult,
    LivePreviewSession,
    extract_cached_transforms,
)


def _make_synthetic_focus_stack(
    n_frames: int = 5,
    height: int = 240,
    width: int = 360,
    *,
    shifts: list[tuple[float, float]] | None = None,
) -> list[np.ndarray]:
    """Create a vivid multi-band focus stack where slice k is sharpest in vertical band k."""
    rng = np.random.default_rng(42)
    base = np.zeros((height, width, 3), dtype=np.uint8)
    # Build high-contrast colored checkerboard + fine textured bands so each slice owns a zone.
    band_w = width // n_frames
    yy, xx = np.mgrid[0:height, 0:width]
    colors = [
        (220, 60, 40),
        (50, 210, 80),
        (40, 110, 235),
        (215, 180, 40),
        (190, 60, 210),
        (60, 200, 210),
    ]
    for k in range(n_frames):
        x0 = k * band_w
        x1 = width if k == n_frames - 1 else (k + 1) * band_w
        checker = (((yy[:, x0:x1] // 6) + (xx[:, x0:x1] // 6)) % 2).astype(np.uint8)
        fine = (((yy[:, x0:x1] // 2) + (xx[:, x0:x1] // 2)) % 2).astype(np.uint8)
        col = np.array(colors[k % len(colors)], dtype=np.uint8)
        bg = np.array([30, 30, 35], dtype=np.uint8)
        patch = np.where((checker ^ fine)[:, :, None] > 0, col, bg)
        noise = rng.integers(0, 18, size=patch.shape, dtype=np.uint8)
        base[:, x0:x1] = np.clip(patch.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    blurred_strong = cv2.GaussianBlur(base, (31, 31), 9.0)
    blurred_mid = cv2.GaussianBlur(base, (15, 15), 4.0)

    frames: list[np.ndarray] = []
    for k in range(n_frames):
        frame = blurred_strong.copy()
        x0 = k * band_w
        x1 = width if k == n_frames - 1 else (k + 1) * band_w
        # Smoothly transition focus so adjacent bands have moderate blur and band k is razor sharp.
        if k > 0:
            px0 = (k - 1) * band_w
            frame[:, px0:x0] = blurred_mid[:, px0:x0]
        if k + 1 < n_frames:
            nx1 = width if k + 1 == n_frames - 1 else (k + 2) * band_w
            frame[:, x1:nx1] = blurred_mid[:, x1:nx1]
        frame[:, x0:x1] = base[:, x0:x1]

        if shifts is not None:
            dx, dy = shifts[k]
            m = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float64)
            frame = cv2.warpAffine(
                frame, m, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        frames.append(frame)
    return frames


def _register_custom_preview(monkeypatch, module_name, runners, specs):
    import sys
    import types
    from core import algorithms

    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
    module = types.ModuleType(module_name)
    for attr, fn in runners.items():
        setattr(module, attr, fn)
    monkeypatch.setitem(sys.modules, module_name, module)
    for spec in specs:
        algorithms.register_fusion(spec)


class TestProxyAcquisitionAndMemory:
    def test_size_presets_and_low_memory(self):
        big_stack = _make_synthetic_focus_stack(n_frames=4, height=1200, width=1800)
        for preset, edge in PREVIEW_SIZES.items():
            with LivePreviewSession(big_stack, size=preset, align_method="none") as session:
                assert session.size_name == preset
                assert session.frame_count == 4
                w, h = session.proxy_size
                assert max(w, h) == edge
                assert session.proxy_shape == (h, w, 3)
                assert session.source_shape == (1200, 1800)
                # Contiguous uint8 BGR + float32 gray must be far smaller than full 1800x1200 stack.
                full_bytes = 4 * 1200 * 1800 * 3
                assert session.approx_memory_bytes < full_bytes

    @pytest.mark.parametrize('size, edge', [('medium', 720), ('large', 768)])
    def test_reuses_source_frame_preview_without_full_decode(self, tmp_path: Path, monkeypatch, size, edge):
        from core.source_frames import SourceFrame

        frames = _make_synthetic_focus_stack(n_frames=3, height=960, width=1440)
        sources: list[SourceFrame] = []
        for idx, img in enumerate(frames):
            path = tmp_path / f"frame_{idx}.jpg"
            cv2.imwrite(str(path), img)
            stat = os.stat(path)
            preview = cv2.resize(img, (768, 512), interpolation=cv2.INTER_AREA)
            sf = SourceFrame(
                path=str(path),
                page=0,
                shape=img.shape,
                dtype=img.dtype,
                preview=preview,
                fingerprint=(stat.st_size, stat.st_mtime_ns),
            )
            sources.append(sf)

        from core import source_frames

        def forbid_full(*_args, **_kwargs):
            pytest.fail('A valid source preview must preclude a new decode')

        monkeypatch.setattr(SourceFrame, 'full_resolution', forbid_full)
        monkeypatch.setattr(source_frames, 'scan_source', forbid_full)
        with LivePreviewSession(sources, size=size, align_method='none') as session:
            assert max(session.proxy_size) == edge
            assert session.frame_count == 3

    def test_deep_stack_adapts_resolution_and_retains_every_slice(self):
        stack = [np.full((400, 600, 3), row, np.uint8) for row in range(50)]
        budget = 16 * 1024 * 1024
        with LivePreviewSession(stack, size='large', align_method='none', max_cache_bytes=budget) as session:
            assert session.frame_count == len(stack)
            assert max(session.proxy_size) < 600
            assert session.approx_memory_bytes <= budget
            assert np.all(session.get_source_frame(49) == 49)
            for method in LIVE_PREVIEW_METHODS:
                result = session.render(LivePreviewRequest(method=method))
                assert result.image_bgr.shape == session.proxy_shape
                assert session.approx_memory_bytes <= budget

    def test_missing_previews_serialize_full_frame_decodes(self, monkeypatch):
        import threading
        from core import source_frames

        pixels = np.full((48, 64, 3), 512, np.uint16)
        frames = [source_frames.SourceFrame(
            f'frame-{index}.tif', 0, pixels.shape, pixels.dtype, None, (), preview_is_available=False)
            for index in range(8)]
        monkeypatch.setattr(source_frames, 'ensure_display_preview', lambda *_args, **_kwargs: None)
        lock = threading.Lock()
        active = 0
        calls = []

        def decode(frame, **_kwargs):
            nonlocal active
            with lock:
                assert active == 0
                active += 1
                calls.append(frame)
            time.sleep(.01)
            with lock:
                active -= 1
            return pixels

        monkeypatch.setattr(source_frames.SourceFrame, 'full_resolution', decode)
        with LivePreviewSession(frames, size=32, align_method='none', max_workers=4) as session:
            assert set(calls) == set(frames) and len(calls) == len(frames)
            assert session.get_source_frame(3).shape == (24, 32, 3)

    def test_unicode_path_jpeg_and_png_loading(self, tmp_path: Path):
        unicode_dir = tmp_path / "测试目录_微距"
        unicode_dir.mkdir()
        frames = _make_synthetic_focus_stack(n_frames=3, height=640, width=960)
        paths = []
        for i, img in enumerate(frames):
            ext = ".jpg" if i < 2 else ".png"
            p = unicode_dir / f"切片_{i}{ext}"
            ok, encoded = cv2.imencode(ext, img)
            assert ok
            p.write_bytes(encoded.tobytes())
            paths.append(str(p))

        with LivePreviewSession(paths, size="small", align_method="none") as session:
            assert session.frame_count == 3
            assert max(session.proxy_size) == PREVIEW_SIZES["small"]
            res = session.render(LivePreviewRequest(method="openfocus_a"))
            assert res.image_bgr.dtype == np.uint8
            assert res.image_rgb.shape == res.image_bgr.shape


class TestLazyPixIndices:
    """_pix_indices must stay unmaterialized after _prepare; only the NumPy gather fallback builds it."""

    def test_gather_helpers_materialize_indices_when_passed_none(self, monkeypatch):
        import core.live_preview as lp
        stack = np.random.default_rng(3).integers(0, 256, (4, 12, 16, 3), dtype=np.uint8)
        idx = np.random.default_rng(4).integers(0, 4, (12, 16), dtype=np.int16)
        cached = np.arange(12 * 16, dtype=np.int32)
        # Native or fallback: an explicit cached index array must equal the helper-built one.
        assert np.array_equal(lp._gather_color_indexed(stack, idx, None), lp._gather_color_indexed(stack, idx, cached))
        depth = (np.random.default_rng(5).random((12, 16)) * np.float32(3.0)).astype(np.float32)
        assert np.array_equal(lp._gather_color_continuous(stack, depth, None), lp._gather_color_continuous(stack, depth, cached))
        monkeypatch.setattr(lp, "_ensure_native", lambda: False)
        assert np.array_equal(lp._gather_color_indexed(stack, idx), lp._gather_color_indexed(stack, idx, cached))
        assert np.array_equal(lp._gather_color_continuous(stack, depth), lp._gather_color_continuous(stack, depth, cached))

    def test_session_pix_indices_stays_none_in_native_and_fallback_modes(self, monkeypatch):
        import core.live_preview as lp
        stack = _make_synthetic_focus_stack(n_frames=3, height=160, width=240)
        session = LivePreviewSession(stack, size="small", align_method="none")
        try:
            assert session._pix_indices is None  # native gather kernels never read it
            native = session.render(LivePreviewRequest(method="openfocus_a", radius=4, smoothing=2.0))
        finally:
            session.close()
        monkeypatch.setattr(lp, "_ensure_native", lambda: False)
        session = LivePreviewSession(stack, size="small", align_method="none")
        try:
            assert session._pix_indices is None  # fallback materializes inside the gather helpers, not the session
            fb_a = session.render(LivePreviewRequest(method="openfocus_a", radius=4, smoothing=2.0))
            fb_b = session.render(LivePreviewRequest(method="openfocus_b", radius=4, smoothing=2.0, feather=2))
            fb_draft = session.render(LivePreviewRequest(method="openfocus_a", radius=4, smoothing=2.0, draft=True))
        finally:
            session.close()
        assert fb_a.image_bgr.shape == native.image_bgr.shape
        assert fb_a.image_bgr.dtype == np.uint8
        assert fb_b.image_bgr.shape == native.image_bgr.shape
        assert fb_draft.is_draft and fb_draft.image_bgr.shape[0] < native.image_bgr.shape[0]


class TestCachedTransformsAndAlignment:
    def test_cached_matrix_rescaling_aligns_shifted_stack(self):
        # Create full-res stack (960x1440) with known pixel shifts, then supply exact inverse full-res matrices.
        full_shifts = [(0.0, 0.0), (24.0, -12.0), (-18.0, 16.0), (12.0, 20.0)]
        stack = _make_synthetic_focus_stack(n_frames=4, height=960, width=1440, shifts=full_shifts)
        # Forward matrices that undo the shifts in full-resolution coordinates.
        cached_mats = [
            np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]], dtype=np.float64)
            for dx, dy in full_shifts
        ]

        with LivePreviewSession(
            stack,
            size="small",
            align_method="ecc",
            cached_transforms=cached_mats,
        ) as session:
            assert session.used_cached_alignment is True
            # After inverse shift alignment, overlapping central regions should have low difference
            # compared to an unaligned session.
            res = session.render(LivePreviewRequest(method="openfocus_b"))
            assert res.used_cached_alignment is True
            # Verify alignment actually shifted frame 1 back onto frame 0's grid.
            s0 = session.get_source_frame(0)
            s1 = session.get_source_frame(1)
            # Band 0 vs Band 1 have different blur, but color centroids across the full frame stay aligned.
            diff_aligned = float(np.mean(np.abs(s0.astype(np.float32) - s1.astype(np.float32))))

        with LivePreviewSession(stack, size="small", align_method="none") as unaligned:
            assert unaligned.used_cached_alignment is False
            u0 = unaligned.get_source_frame(0)
            u1 = unaligned.get_source_frame(1)
            diff_unaligned = float(np.mean(np.abs(u0.astype(np.float32) - u1.astype(np.float32))))

        assert diff_aligned < diff_unaligned

    def test_extract_cached_transforms_from_processed_frames(self):
        from core.openfocus_alignment import SourceFingerprint
        from core.registration import PerspectiveWarp
        from core.source_frames import process_frame

        stack = _make_synthetic_focus_stack(n_frames=3, height=320, width=480)
        processed = []
        for idx, frame in enumerate(stack):
            fp = SourceFingerprint(shape=frame.shape, dtype=frame.dtype.str, sha256="0" * 64)
            mat = (1.0, 0.0, float(-idx * 2), 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            warp = PerspectiveWarp(fp, mat, "<f8", (476, 320), None, method="ecc")
            processed.append(process_frame(frame, warp, shape=(320, 476, 3)))

        extracted = extract_cached_transforms(processed)
        assert extracted is not None

        with LivePreviewSession(
            stack,
            size="small",
            align_method="ecc",
            aligned_frames=processed,
        ) as session:
            assert session.used_cached_alignment is True
            res = session.render(LivePreviewRequest(method="openfocus_b"))
            assert res.used_cached_alignment is True

    def test_proxy_auto_alignment_recovers_shift(self):
        shifts = [(0.0, 0.0), (8.0, -4.0), (14.0, -8.0), (6.0, 4.0)]
        stack = _make_synthetic_focus_stack(n_frames=4, height=320, width=480, shifts=shifts)

        with LivePreviewSession(stack, size="small", align_method="ecc") as aligned:
            assert aligned.used_cached_alignment is False
            # Proxy alignment should crop borders slightly and keep sharp fused result.
            res = aligned.render(LivePreviewRequest(method="openfocus_b"))
            assert _laplacian_var(res.image_bgr) > _laplacian_var(aligned.get_source_frame(0))


class TestFusionMethodsAndParameters:
    @pytest.fixture
    def session(self):
        stack = _make_synthetic_focus_stack(n_frames=5, height=240, width=360)
        s = LivePreviewSession(stack, size="medium", align_method="none")
        yield s
        s.close()

    @pytest.mark.parametrize("method", LIVE_PREVIEW_METHODS)
    def test_all_methods_produce_sharp_valid_output_and_histogram(self, session: LivePreviewSession, method: str):
        res = session.render(LivePreviewRequest(method=method, radius=8, smoothing=4.0, feather=3))
        assert isinstance(res, LivePreviewResult)
        assert res.method == method
        assert res.image_bgr.dtype == np.uint8
        assert res.image_bgr.shape == session.proxy_shape
        assert res.image_rgb.shape == session.proxy_shape
        assert np.array_equal(res.image_rgb[:, :, 0], res.image_bgr[:, :, 2])
        assert res.proxy_size == session.proxy_size
        assert res.elapsed_ms >= 0.0

        # Fused output must be substantially sharper than any single partially-focused slice.
        single_max_sharp = max(_laplacian_var(session.get_source_frame(i)) for i in range(session.frame_count))
        assert _laplacian_var(res.image_bgr) > single_max_sharp * 1.4

        # Depth histogram validity: length N, non-negative, sums to 1.0, active across all 5 bands.
        hist = res.depth_histogram
        assert hist.shape == (session.frame_count,)
        assert hist.dtype == np.float32
        assert np.all(hist >= 0.0)
        assert float(hist.sum()) == pytest.approx(1.0, abs=1e-4)
        # All 5 vertical bands are equally sized, so every slice should contribute meaningfully.
        assert np.all(hist > 0.05)

    def test_openfocus_a_radius_and_smoothing_sensitivity(self, session: LivePreviewSession):
        r1 = session.render(LivePreviewRequest(method="openfocus_a", radius=2, smoothing=1.0))
        r2 = session.render(LivePreviewRequest(method="openfocus_a", radius=24, smoothing=1.0))
        r3 = session.render(LivePreviewRequest(method="openfocus_a", radius=24, smoothing=8.0))
        assert not np.array_equal(r1.image_bgr, r2.image_bgr)
        # Smoothing box-filters the OpenFocus A focus response during live preview.
        assert not np.array_equal(r2.image_bgr, r3.image_bgr)

    def test_openfocus_b_parameter_sensitivity(self, session: LivePreviewSession):
        base = session.render(LivePreviewRequest(method="openfocus_b", radius=4, smoothing=2.0, feather=0))
        diff_radius = session.render(LivePreviewRequest(method="openfocus_b", radius=28, smoothing=2.0, feather=0))
        diff_smooth = session.render(LivePreviewRequest(method="openfocus_b", radius=4, smoothing=24.0, feather=0))
        diff_feather = session.render(LivePreviewRequest(method="openfocus_b", radius=4, smoothing=24.0, feather=10))

        assert not np.array_equal(base.image_bgr, diff_radius.image_bgr)
        assert not np.array_equal(base.image_bgr, diff_smooth.image_bgr)
        assert not np.array_equal(diff_smooth.image_bgr, diff_feather.image_bgr)

    def test_openfocus_c_smoothing_sensitivity(self, session: LivePreviewSession):
        c0 = session.render(LivePreviewRequest(method="openfocus_c", smoothing=1.0))
        c1 = session.render(LivePreviewRequest(method="openfocus_c", smoothing=12.0))
        assert not np.array_equal(c0.image_bgr, c1.image_bgr)

    @pytest.mark.parametrize("method", LIVE_PREVIEW_METHODS)
    def test_draft_scale_and_full_refine_parity(self, method: str):
        stack = _make_synthetic_focus_stack(n_frames=5, height=320, width=480)
        with LivePreviewSession(stack, size="small", align_method="none") as session:
            draft_res = session.render(
                LivePreviewRequest(method=method, radius=10, smoothing=4.0, feather=3, draft=True)
            )
            full_res = session.render(
                LivePreviewRequest(method=method, radius=10, smoothing=4.0, feather=3, draft=False)
            )
            assert draft_res.is_draft is True
            assert full_res.is_draft is False
            assert draft_res.image_bgr.dtype == np.uint8
            assert draft_res.image_bgr.shape[0] < full_res.image_bgr.shape[0]
            assert draft_res.image_bgr.shape[1] < full_res.image_bgr.shape[1]
            assert full_res.image_bgr.shape == session.proxy_shape
            assert draft_res.depth_histogram.shape == (session.frame_count,)
            assert float(draft_res.depth_histogram.sum()) == pytest.approx(1.0, abs=1e-4)
            # Upscaled draft should visually agree closely with the full-proxy render.
            draft_up = cv2.resize(
                draft_res.image_bgr,
                (full_res.image_bgr.shape[1], full_res.image_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            mae = float(np.mean(np.abs(draft_up.astype(np.float32) - full_res.image_bgr.astype(np.float32))))
            assert mae < 35.0

    def test_cache_memory_budget_evicts_inactive_methods(self):
        stack = _make_synthetic_focus_stack(n_frames=12, height=480, width=720)
        # Tight 24 MB cap forces LRU eviction of inactive method caches when switching A -> B -> C.
        budget = 24 * 1024 * 1024
        with LivePreviewSession(
            stack,
            size="medium",
            align_method="none",
            max_cache_bytes=budget,
        ) as session:
            session.render(LivePreviewRequest(method="openfocus_a", radius=8))
            assert session._a_burt_levels is not None
            session.render(LivePreviewRequest(method="openfocus_b", radius=8))
            assert session._b_gray_half is not None
            session.render(LivePreviewRequest(method="openfocus_c", smoothing=4.0))
            assert session._c_weight_levels is not None
            # Switching through all 3 methods under a tight budget evicts older caches.
            assert session._a_burt_levels is None or session._b_gray_half is None
            assert session.approx_memory_bytes <= budget
            # Switching back rebuilds seamlessly with accurate output.
            res_a = session.render(LivePreviewRequest(method="openfocus_a", radius=8))
            assert res_a.image_bgr.shape == session.proxy_shape


class TestSubstackSelection:
    @pytest.mark.parametrize("method", LIVE_PREVIEW_METHODS)
    def test_substack_slicing_and_histogram_alignment(self, method: str):
        stack = _make_synthetic_focus_stack(n_frames=6, height=200, width=300)
        with LivePreviewSession(stack, size="medium", align_method="none") as session:
            # Warm cache on full stack first.
            full = session.render(LivePreviewRequest(method=method))
            mem_after_warm = session.approx_memory_bytes
            proxy_id = id(session._proxy_bgr)

            # Trim to middle substack [1, 4] (inclusive).
            sub = session.render(LivePreviewRequest(method=method, substack_range=(1, 4)))
            assert sub.substack_range == (1, 4)
            assert sub.depth_histogram.shape == (6,)
            assert float(sub.depth_histogram[0]) == 0.0
            assert float(sub.depth_histogram[5]) == 0.0
            assert float(sub.depth_histogram[1:5].sum()) == pytest.approx(1.0, abs=1e-4)
            assert not np.array_equal(full.image_bgr, sub.image_bgr)

            # Zero rebuild: underlying proxy stack unchanged and memory does not explode.
            assert id(session._proxy_bgr) == proxy_id
            assert session.approx_memory_bytes <= mem_after_warm + 2 * 1024 * 1024

            # Single-frame substack returns exact slice and one-hot histogram.
            single = session.render(LivePreviewRequest(method=method, substack_range=(3, 3)))
            assert np.array_equal(single.image_bgr, session.get_source_frame(3))
            expected_hist = np.zeros(6, dtype=np.float32)
            expected_hist[3] = 1.0
            assert np.allclose(single.depth_histogram, expected_hist)

    def test_substack_validation_errors(self):
        stack = _make_synthetic_focus_stack(n_frames=4, height=120, width=180)
        with LivePreviewSession(stack, size="small", align_method="none") as session:
            with pytest.raises(ValueError):
                LivePreviewRequest(substack_range=(3, 1))
            with pytest.raises(ValueError):
                LivePreviewRequest(substack_range=(-1, 2))
            with pytest.raises(ValueError):
                session.render(LivePreviewRequest(substack_range=(0, 4)))


class TestLookupCancellationAndLifecycle:
    def test_instant_source_lookup(self):
        stack = _make_synthetic_focus_stack(n_frames=5, height=200, width=300)
        with LivePreviewSession(stack, size="medium", align_method="none") as session:
            t0 = time.perf_counter()
            frame = session.get_source_frame(2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert frame.shape == session.proxy_shape
            assert frame.dtype == np.uint8
            assert elapsed_ms < 5.0
            rgb = session.get_source_frame_rgb(2)
            assert np.array_equal(rgb[:, :, 0], frame[:, :, 2])
            with pytest.raises(IndexError):
                session.get_source_frame(5)
            with pytest.raises(IndexError):
                session.get_source_frame(-1)

    def test_cancellation_during_prepare_and_render(self):
        stack = _make_synthetic_focus_stack(n_frames=4, height=160, width=240)
        with pytest.raises(LivePreviewCancelled):
            LivePreviewSession(stack, size="small", align_method="none", cancel_check=lambda: True)

        with LivePreviewSession(stack, size="small", align_method="none") as session:
            with pytest.raises(LivePreviewCancelled):
                session.render(LivePreviewRequest(method="openfocus_b"), cancel_check=lambda: True)

    def test_progress_callback_invoked(self):
        stack = _make_synthetic_focus_stack(n_frames=4, height=160, width=240)
        events: list[tuple[int, int, str]] = []
        with LivePreviewSession(
            stack,
            size="small",
            align_method="ecc",
            progress_cb=lambda d, t, st: events.append((d, t, st)),
        ):
            pass
        stages = {st for _, _, st in events}
        assert "load" in stages
        assert "align" in stages
        assert "warp" in stages

    def test_close_releases_memory_and_blocks_further_use(self):
        stack = _make_synthetic_focus_stack(n_frames=5, height=300, width=450)
        session = LivePreviewSession(stack, size="medium", align_method="none")
        for method in LIVE_PREVIEW_METHODS:
            session.render(LivePreviewRequest(method=method))
        assert session.approx_memory_bytes > 0
        assert not session.is_closed

        session.close()
        assert session.is_closed
        assert session.approx_memory_bytes == 0
        assert session.frame_count == 0
        # Calling close() twice is idempotent.
        session.close()

        with pytest.raises(RuntimeError):
            session.get_source_frame(0)
        with pytest.raises(RuntimeError):
            session.render(LivePreviewRequest(method="openfocus_b"))


def test_registered_live_preview_extensions_render_via_descriptor(monkeypatch):
    from dataclasses import replace
    from core import algorithms

    _register_custom_preview(
        monkeypatch,
        "openfocus_test_custom_preview",
        {"blend_preview": lambda fusion, images, img_resize=None, **kw: images[-1].copy()},
        [
            replace(algorithms.get_fusion("openfocus_b"), id="qa_preview_extension", display_name="QA Preview Ext"),
            algorithms.FusionAlgorithm(
                id="qa_custom_preview",
                label_key="qa_custom_preview",
                display_name="QA Custom Preview",
                file_tag="QACustom",
                runner="openfocus_test_custom_preview:blend_preview",
                supports_live_preview=True,
                manual_tiling_supported=False,
            ),
        ],
    )

    stack = _make_synthetic_focus_stack(n_frames=3, height=96, width=144)
    with LivePreviewSession(stack, size="small", align_method="none") as session:
        res_alias = session.render(LivePreviewRequest(method="qa_preview_extension"))
        assert res_alias.method == "qa_preview_extension"
        assert res_alias.image_bgr.dtype == np.uint8
        assert res_alias.image_bgr.ndim == 3

        res_custom = session.render(LivePreviewRequest(method="qa_custom_preview"))
        assert res_custom.method == "qa_custom_preview"
        assert res_custom.image_bgr.dtype == np.uint8
        assert res_custom.image_bgr.shape[:2] == session.proxy_shape[:2]
        assert res_custom.depth_histogram.size == 0


def test_custom_preview_parameters_ranges_and_attached_depth_histogram(monkeypatch):
    from core import algorithms

    def _level_runner(fusion, images, img_resize=None, level=24, focus_callback=None, **kw):
        h, w = images[0].shape[:2]
        if focus_callback is not None:
            focus_callback(np.full((h, w), float(len(images) - 1), dtype=np.float32), len(images) - 1)
        return np.full((h, w, 3), int(level), dtype=np.uint8)

    def _radius_runner(fusion, images, img_resize=None, radius=64, **kw):
        h, w = images[0].shape[:2]
        return np.full((h, w, 3), int(radius), dtype=np.uint8)

    _register_custom_preview(
        monkeypatch,
        "openfocus_test_custom_params_preview",
        {"level_runner": _level_runner, "radius_runner": _radius_runner},
        [
            algorithms.FusionAlgorithm(
                id="qa_custom_level",
                label_key="qa_level",
                display_name="QA Custom Level",
                file_tag="QALevel",
                runner="openfocus_test_custom_params_preview:level_runner",
                parameters=(algorithms.ParameterSpec("level", "qa_level", 24, 0, 255),),
                depth=algorithms.DepthSpec("openfocus_test_custom_params_preview:level_runner", (), render_attached=True),
                supports_live_preview=True,
                manual_tiling_supported=False,
            ),
            algorithms.FusionAlgorithm(
                id="qa_custom_radius",
                label_key="qa_radius",
                display_name="QA Custom Radius",
                file_tag="QARadius",
                runner="openfocus_test_custom_params_preview:radius_runner",
                parameters=(algorithms.ParameterSpec("radius", "qa_radius", 64, 51, 128),),
                supports_live_preview=True,
                manual_tiling_supported=False,
            ),
        ],
    )

    stack = _make_synthetic_focus_stack(n_frames=2, height=48, width=64)
    with LivePreviewSession(stack, size="small", align_method="none") as session:
        res = session.render(LivePreviewRequest(method="qa_custom_level", parameters={"level": 196}))
        assert int(res.image_bgr[0, 0, 0]) == 196
        np.testing.assert_allclose(res.depth_histogram, np.array([0.0, 1.0], dtype=np.float32))

        for req in (
            LivePreviewRequest(method="qa_custom_radius"),
            LivePreviewRequest(method="qa_custom_radius", radius=64),
            LivePreviewRequest(method="qa_custom_radius", parameters={"radius": 64}),
        ):
            r_res = session.render(req)
            assert int(r_res.image_bgr[0, 0, 0]) == 64

    with pytest.raises(ValueError):
        LivePreviewRequest(method="qa_custom_radius", radius=20)
    with pytest.raises(ValueError):
        LivePreviewRequest(method="qa_custom_radius", parameters={"radius": 200})


def test_choice_and_unbounded_parameter_specs_render_in_live_preview(monkeypatch):
    from core import algorithms

    def _choice_smoothing_runner(fusion, images, img_resize=None, smoothing="coarse", **kw):
        h, w = images[0].shape[:2]
        return np.full((h, w, 3), 180 if smoothing == "fine" else 60, dtype=np.uint8)

    def _unbounded_radius_runner(fusion, images, img_resize=None, radius=8, **kw):
        h, w = images[0].shape[:2]
        return np.full((h, w, 3), int(radius), dtype=np.uint8)

    _register_custom_preview(
        monkeypatch,
        "openfocus_test_choice_unbounded",
        {"choice_runner": _choice_smoothing_runner, "unbounded_runner": _unbounded_radius_runner},
        [
            algorithms.FusionAlgorithm(
                id="qa_choice_smoothing",
                label_key="qa_smoothing",
                display_name="QA Choice Smoothing",
                file_tag="QAChoice",
                runner="openfocus_test_choice_unbounded:choice_runner",
                parameters=(algorithms.ParameterSpec("smoothing", "qa_smoothing", "coarse", choices=("coarse", "fine")),),
                supports_live_preview=True,
                manual_tiling_supported=False,
            ),
            algorithms.FusionAlgorithm(
                id="qa_unbounded_radius",
                label_key="qa_radius",
                display_name="QA Unbounded Radius",
                file_tag="QAUnbounded",
                runner="openfocus_test_choice_unbounded:unbounded_runner",
                parameters=(algorithms.ParameterSpec("radius", "qa_radius", 8),),
                supports_live_preview=True,
                manual_tiling_supported=False,
            ),
        ],
    )

    stack = _make_synthetic_focus_stack(n_frames=2, height=48, width=64)
    with LivePreviewSession(stack, size="small", align_method="none") as session:
        res_choice = session.render(
            LivePreviewRequest(method="qa_choice_smoothing", parameters={"smoothing": "fine"})
        )
        assert int(res_choice.image_bgr[0, 0, 0]) == 180

        for req in (
            LivePreviewRequest(method="qa_unbounded_radius", radius=64),
            LivePreviewRequest(method="qa_unbounded_radius", parameters={"radius": 64}),
        ):
            res_unbounded = session.render(req)
            assert int(res_unbounded.image_bgr[0, 0, 0]) == 64


def test_cached_transform_warp_emits_midstage_progress_before_frame16_finishes(monkeypatch):
    import threading
    import cv2

    n = 16
    stack = _make_synthetic_focus_stack(n_frames=n, height=64, width=96)
    cached_mats = [
        np.array([[1.0, 0.0, -float(i + 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        for i in range(n)
    ]

    frame16_paused = threading.Event()
    release_frame16 = threading.Event()
    mid_warp_seen = threading.Event()
    orig_warp_affine = cv2.warpAffine

    def hook_warp_affine(src, mat, dsize, *args, **kwargs):
        # Frame index 15 (16th frame) has horizontal shift -16.0.
        if abs(float(mat[0, 2]) + 16.0) < 0.01:
            frame16_paused.set()
            release_frame16.wait(5.0)
        return orig_warp_affine(src, mat, dsize, *args, **kwargs)

    monkeypatch.setattr(cv2, "warpAffine", hook_warp_affine)

    events: list[tuple[int, int, str]] = []

    def on_progress(done, total, stage):
        evt = (done, total, stage)
        events.append(evt)
        if evt == (8, 16, "warp"):
            mid_warp_seen.set()

    holder: list[LivePreviewSession] = []
    err: list[BaseException] = []

    def _run():
        try:
            holder.append(
                LivePreviewSession(
                    stack,
                    size="small",
                    align_method="ecc",
                    cached_transforms=cached_mats,
                    max_workers=2,
                    progress_cb=on_progress,
                )
            )
        except BaseException as exc:  # pragma: no cover
            err.append(exc)

    t = threading.Thread(target=_run)
    t.start()
    try:
        assert frame16_paused.wait(3.0), "Frame 16 warp did not reach pause gate"
        assert mid_warp_seen.wait(3.0), "(8, 16, 'warp') was not emitted while frame 16 paused"
        assert (16, 16, "warp") not in events
    finally:
        release_frame16.set()
        t.join(timeout=5.0)
        for s in holder:
            s.close()

    assert not err
    assert (8, 16, "warp") in events
    assert (16, 16, "warp") in events


class TestAdaptiveProxyEdgeAndClassicMethods:
    """Task 1.1-1.3: adaptive proxy floor, decode budget, classic methods, sensor denoise."""

    def test_adaptive_proxy_edge_below_threshold_returns_requested(self):
        from core._live_preview_helpers import adaptive_proxy_edge
        assert adaptive_proxy_edge(29, 720, 16 * 1024 * 1024, 16 * 1024 * 1024, 64 * 64) == 720

    def test_adaptive_proxy_edge_small_budget_floors_at_256(self):
        from core._live_preview_helpers import adaptive_proxy_edge
        edge = adaptive_proxy_edge(100, 1024, 1024 * 1024, 1024 * 1024, 64 * 64)
        assert 256 <= edge < 1024
        edge300 = adaptive_proxy_edge(300, 1024, 1024 * 1024, 1024 * 1024, 64 * 64)
        assert 256 <= edge300 < 1024

    def test_uniform_depth_histogram_shape_and_sum(self):
        from core._live_preview_helpers import uniform_depth_histogram
        hist = uniform_depth_histogram(10, 2, 6)
        assert hist.shape == (10,)
        assert float(hist.sum()) == pytest.approx(1.0)
        assert float(hist[0]) == 0.0 and float(hist[9]) == 0.0

    def test_deep_stack_guided_filter_renders_with_flat_histogram(self):
        stack = [np.full((64, 64, 3), i, np.uint8) for i in range(100)]
        with LivePreviewSession(stack, size='small', align_method='none', max_cache_bytes=16 * 1024 * 1024) as session:
            result = session.render(LivePreviewRequest(method='guided_filter'))
            assert result.image_bgr.dtype == np.uint8
            assert result.image_bgr.shape[:2] == session.proxy_shape[:2]
            assert result.depth_histogram.shape == (100,)
            assert float(result.depth_histogram.sum()) == pytest.approx(1.0)

    def test_gfgfgf_smoke_renders(self):
        stack = [np.full((64, 64, 3), i, np.uint8) for i in range(8)]
        with LivePreviewSession(stack, size='small', align_method='none') as session:
            result = session.render(LivePreviewRequest(method='gfgfgf'))
            assert result.image_bgr.dtype == np.uint8
            assert result.depth_histogram.shape == (8,)

    def test_sensor_denoise_request_field_and_render(self):
        from core.live_preview import LivePreviewRequest
        req = LivePreviewRequest(method='openfocus_b', sensor_denoise=True)
        assert req.sensor_denoise is True
        stack = [np.full((64, 64, 3), i, np.uint8) for i in range(5)]
        with LivePreviewSession(stack, size='small', align_method='none') as session:
            plain = session.render(LivePreviewRequest(method='openfocus_b'))
            denoised = session.render(LivePreviewRequest(method='openfocus_b', sensor_denoise=True))
            assert denoised.image_bgr.dtype == np.uint8
            assert denoised.image_bgr.shape == plain.image_bgr.shape
