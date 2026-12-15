"""Regression tests: preview resolution cap, parallel reduced-DCT JPEG decode,
live preview parameter rows, and the unified frame-count progress denominator."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core._live_preview_helpers import (
    ADAPTIVE_PROXY_MIN_EDGE, adaptive_proxy_edge, default_preview_cache_bytes, estimate_decode_slot_bytes,
    jpeg_dct_plan, prepare_slot_cost, weber_laplacian_response,
)
from core.workers import RenderWorker

MIB = 1024 * 1024
_K8_SHAPE = (5010, 7634)  # 8K-class sensor: h x w


class TestAdaptiveProxyEdgeResolutionCap:
    """The stack-wide budget must size the proxy from pixels, never re-shrink the request."""

    def test_8k_273_frame_large_mode_keeps_high_resolution(self):
        src_pixels = _K8_SHAPE[0] * _K8_SHAPE[1]
        edge_512 = adaptive_proxy_edge(273, 1024, 512 * MIB, 512 * MIB, src_pixels, src_shape=_K8_SHAPE)
        assert edge_512 >= 800  # was pinned to the 256 floor by a double-shrink computation
        edge_768 = adaptive_proxy_edge(273, 1024, 768 * MIB, 768 * MIB, src_pixels, src_shape=_K8_SHAPE)
        assert edge_768 == 1024  # roomy budgets restore the full Large preview

    def test_legacy_five_arg_call_never_double_shrinks(self):
        edge = adaptive_proxy_edge(100, 1024, 64 * MIB, 64 * MIB, _K8_SHAPE[0] * _K8_SHAPE[1])
        assert edge > ADAPTIVE_PROXY_MIN_EDGE
        tiny = adaptive_proxy_edge(100, 1024, MIB, MIB, 64 * 64)
        assert tiny == ADAPTIVE_PROXY_MIN_EDGE

    def test_small_stack_returns_requested_edge(self):
        assert adaptive_proxy_edge(29, 1024, 512 * MIB, 512 * MIB, src_shape=_K8_SHAPE) == 1024

    def test_default_cache_budget_scales_with_ram(self):
        assert default_preview_cache_bytes(4 * 1024 * MIB) == 768 * MIB
        assert default_preview_cache_bytes(600 * MIB) == 300 * MIB
        assert default_preview_cache_bytes(200 * MIB) == 155 * MIB

    def test_session_default_cache_stays_within_ceilings(self):
        from core.live_preview import LivePreviewSession
        from core.resource_policy import frame_ram_budget, probe_memory
        stack = [np.full((32, 48, 3), i, np.uint8) for i in range(2)]
        with LivePreviewSession(stack, size="small", align_method="none") as session:
            assert session.max_cache_bytes <= 768 * MIB
            assert session.max_cache_bytes <= frame_ram_budget(probe_memory())


class TestReducedJpegDecode:
    def _scan(self, tmp_path, name, shape=(1365, 2048, 3)):
        path = tmp_path / name
        assert cv2.imwrite(str(path), np.full(shape, 90, np.uint8))
        from core.source_frames import scan_source
        return scan_source(str(path), header_only=True, page_index=0)[0]

    def test_dct_plan_picks_divisor_and_skips_other_sources(self, tmp_path):
        jpg = self._scan(tmp_path, "stack_000.jpg")
        png = self._scan(tmp_path, "stack_000.png")
        plan = jpeg_dct_plan(jpg, 1024)
        assert plan is not None and plan[1] == 1 and plan[2] == 2 and plan[0].endswith("stack_000.jpg")
        assert jpeg_dct_plan(jpg, 512)[2] == 4
        assert jpeg_dct_plan(jpg, 256)[2] == 8
        assert jpeg_dct_plan(jpg, 1100) is None  # ratio below 2 keeps the standard decode
        assert jpeg_dct_plan(png, 512) is None
        assert jpeg_dct_plan(np.zeros((8, 8, 3), np.uint8), 512) is None

    def test_prepare_slot_cost_uses_reduced_bytes_for_jpegs(self, tmp_path):
        jpg = self._scan(tmp_path, "cost.jpg")
        assert prepare_slot_cost(jpg, 1024) == (2048 // 2) * (1365 // 2) * 3
        arr = np.zeros((64, 64, 3), np.uint8)
        assert prepare_slot_cost(arr, 1024) == estimate_decode_slot_bytes(arr)

    def test_decode_jpeg_reduced_returns_oriented_bgr(self, tmp_path):
        from core._live_preview_helpers import decode_jpeg_reduced
        from core.source_frames import scan_source
        path = tmp_path / "grad.jpg"
        grad = np.tile(np.linspace(0, 255, 2048, dtype=np.uint8), (1365, 1))
        assert cv2.imwrite(str(path), cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR))
        frame = scan_source(str(path), header_only=True, page_index=0)[0]
        decoded = decode_jpeg_reduced(frame, 1024)
        assert decoded is not None and decoded.ndim == 3 and decoded.shape[2] == 3
        assert max(decoded.shape[:2]) >= 1024

    def test_session_decodes_large_jpegs_in_parallel_at_target_resolution(self, tmp_path, monkeypatch):
        from core.live_preview import LivePreviewSession
        from core.source_frames import scan_source
        rng = np.random.default_rng(7)
        grad = np.linspace(0, 255, 2048, dtype=np.float32)[None, :, None]
        sources = []
        for i in range(40):
            path = tmp_path / f"stack_{i:03d}.jpg"
            frame = np.clip(grad + rng.integers(0, 48, (1365, 2048, 3)), 0, 255).astype(np.uint8)
            assert cv2.imwrite(str(path), frame)
            sources.append(scan_source(str(path), header_only=True, page_index=0)[0])
        real_imdecode, lock = cv2.imdecode, threading.Lock()
        flags, active, peak = [], 0, 0
        reduced = {cv2.IMREAD_REDUCED_COLOR_2, cv2.IMREAD_REDUCED_COLOR_4, cv2.IMREAD_REDUCED_COLOR_8}

        def spy(data, flag=0):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                flags.append(int(flag))
            try:
                time.sleep(0.05)
                return real_imdecode(data, flag)
            finally:
                with lock:
                    active -= 1

        monkeypatch.setattr(cv2, "imdecode", spy)
        with LivePreviewSession(sources, size="large", align_method="none", max_cache_bytes=256 * MIB) as session:
            assert session.frame_count == 40
            assert 800 <= max(session.proxy_size) <= 1024  # not the 241x157-style collapse
        assert len(flags) >= 40
        assert set(flags) <= reduced  # every frame decoded through libjpeg DCT reduction
        assert peak >= 2  # decode lanes run in parallel, not behind one global lock


class TestFusionProgressDenominator:
    """Every fusion stage reports progress against the number of frames being fused."""

    def _collector(self):
        events = []
        worker = SimpleNamespace(
            stage_signal=SimpleNamespace(emit=lambda stage: events.append(("stage", stage))),
            progress_signal=SimpleNamespace(emit=lambda done, total: events.append(("progress", done, total))),
        )
        return worker, events

    @pytest.mark.parametrize("internal_total", [60, 600, 35, 546])
    def test_internal_totals_map_onto_frame_count(self, internal_total):
        worker, events = self._collector()
        prog = RenderWorker._fusion_progress(worker, 30)
        step = max(1, internal_total // 10)
        for done in range(0, internal_total, step):
            prog.preparation(done, internal_total)
        prog.preparation(internal_total, internal_total)
        for done in range(0, internal_total, step):
            prog(done, internal_total)
        prog(internal_total, internal_total)
        emitted = [payload for kind, *payload in events if kind == "progress"]
        assert all(total == 30 for _, total in emitted)
        prep, fuse = emitted[: len(emitted) // 2], emitted[len(emitted) // 2:]
        for stage in (prep, fuse):
            dones = [done for done, _ in stage]
            assert dones == sorted(dones)  # monotonic within a stage
            assert dones[0] == 0 and dones[-1] == 30
            assert all(d < 30 for d in dones[:-1])  # never completes before the algorithm does

    def test_stage_transitions_and_mask_reset(self):
        worker, events = self._collector()
        prog = RenderWorker._fusion_progress(worker, 30)
        prog.preparation(10, 30)
        prog(5, 60)
        prog.mask(0, 60)
        prog.mask(60, 60)
        assert [e for e in events if e[0] == "stage"] == [("stage", "prepare"), ("stage", "fuse"), ("stage", "mask")]
        assert ("progress", 30, 30) in events

    def test_zero_total_passes_through_and_default_keeps_raw_counts(self):
        worker, events = self._collector()
        prog = RenderWorker._fusion_progress(worker, 30)
        prog.preparation(3, 0)
        raw = RenderWorker._fusion_progress(worker)
        raw.preparation(1, 92)
        raw(0, 228)
        progress = [e for e in events if e[0] == "progress"]
        assert ("progress", 3, 0) in progress
        assert progress[-2:] == [("progress", 1, 92), ("progress", 0, 228)]


class TestOpenFocusAWeberResponse:
    def test_weber_boosts_dark_region_detail(self):
        dark = weber_laplacian_response(np.uint8([[30]]), np.uint8([[20]]))
        bright = weber_laplacian_response(np.uint8([[230]]), np.uint8([[220]]))
        flat = weber_laplacian_response(np.uint8([[128]]), np.uint8([[128]]))
        assert flat.dtype == np.uint8 and int(flat[0, 0]) == 0
        assert int(dark[0, 0]) > int(bright[0, 0])  # equal absolute detail scores higher when dark

    def test_openfocus_a_smoothing_changes_render(self):
        from core.live_preview import LivePreviewRequest, LivePreviewSession
        from tests._support import make_synthetic_stack
        stack = make_synthetic_stack(shape=(240, 360), count=5)
        with LivePreviewSession(stack, size="medium", align_method="none") as session:
            s1 = session.render(LivePreviewRequest(method="openfocus_a", radius=24, smoothing=1.0))
            s8 = session.render(LivePreviewRequest(method="openfocus_a", radius=24, smoothing=8.0))
        assert not np.array_equal(s1.image_bgr, s8.image_bgr)

    def test_requests_keep_default_feather_and_smoothing(self):
        from core.live_preview import LivePreviewRequest
        assert LivePreviewRequest(method="openfocus_b").feather == 3
        assert LivePreviewRequest(method="openfocus_a").smoothing == 4.0


class TestLivePreviewParameterRows:
    def test_smoothing_visible_for_a_and_feather_hidden_for_b(self, qapp):
        from tests.test_live_preview_dialog import _MockLiveSession, _open_dialog, _stack
        frames = _stack(5)
        session = _MockLiveSession(frames)
        with _open_dialog(qapp, frames, session_factory=lambda _sz: session) as dlg:
            assert dlg.row_smoothing.isVisible()
            assert not dlg.row_feather.isVisible()  # feather stays at its default in live preview
            dlg.method_radios["openfocus_a"].click()
            qapp.processEvents()
            assert dlg.current_method() == "openfocus_a"
            assert dlg.row_smoothing.isVisible()
            assert dlg.row_smoothing.slider.minimum() == 1
            assert dlg.row_smoothing.slider.maximum() == 8  # the OpenFocus A smoothing spec range
            assert not dlg.row_feather.isVisible()