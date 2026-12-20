"""Targeted regression tests for vetted core fixes and concurrency hygiene."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import threading

import numpy as np
import pytest


def test_quantize_ev_handles_non_finite_and_half_away_from_zero():
    from core.exposure_split import quantize_ev

    assert quantize_ev(float('nan')) == 0.0
    assert quantize_ev(float('inf')) == 0.0
    assert quantize_ev(float('-inf')) == 0.0
    assert quantize_ev(0.25, step=0.5) == 0.5
    assert quantize_ev(-0.25, step=0.5) == -0.5
    assert quantize_ev(0.75, step=0.5) == 1.0
    assert quantize_ev(-0.75, step=0.5) == -1.0


def test_fusion_live_preview_quantize_u8_clamps_negative_values():
    from core.fusion_live_preview import _quantize_u8

    arr = np.array([[-10.4, -0.6, 0.0, 127.6, 255.4, 300.0]], dtype=np.float32)
    out = _quantize_u8(arr.copy())
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, np.array([[0, 0, 0, 128, 255, 255]], dtype=np.uint8))


def test_cached_status_probes_survives_partial_module(monkeypatch):
    import sys
    import types
    from core._startup_probes import cached_status_probes

    partial = types.ModuleType('core.multi_focus_fusion')
    monkeypatch.setitem(sys.modules, 'core.multi_focus_fusion', partial)
    neural_kind, gpu_avail, gpu_name, short_name, _nr = cached_status_probes()
    assert neural_kind() is None
    assert gpu_avail() is None
    assert gpu_name() is None
    assert callable(short_name)


def test_cached_device_probes_survive_partial_module(monkeypatch):
    import sys
    import types
    from core._startup_probes import cached_device_probes

    monkeypatch.setitem(sys.modules, 'core.multi_focus_fusion', types.ModuleType('core.multi_focus_fusion'))
    neural_kind, gpu_avail = cached_device_probes()
    assert neural_kind() is None and gpu_avail() is None


def test_startup_probes_survive_partially_initialized_modules(monkeypatch):
    """Issue 807: probe threads run while core.multi_focus_fusion and
    fusion_methods.neural_runtime are still mid-import; no probe may raise AttributeError."""
    import sys
    import types
    from core import _startup_probes as probes

    mff = types.ModuleType('core.multi_focus_fusion')
    neural = types.ModuleType('fusion_methods.neural_runtime')
    neural.prefer_v4_device = staticmethod(lambda kind: kind)  # one of six status helpers
    monkeypatch.setitem(sys.modules, 'core.multi_focus_fusion', mff)
    monkeypatch.setitem(sys.modules, 'fusion_methods.neural_runtime', neural)
    specs = []
    monkeypatch.setattr(probes.importlib.util, 'find_spec', lambda name: specs.append(name) or object())

    # Partially initialized multi_focus_fusion: the availability probe falls through to find_spec.
    assert probes.fast_ai_fusion_available() is True and specs == ['onnxruntime']
    mff.is_ai_fusion_available = lambda: 1
    assert probes.fast_ai_fusion_available() is True and specs == ['onnxruntime']
    mff.is_ai_fusion_available = 5  # attribute bound but not callable yet
    assert probes.fast_ai_fusion_available() is True and specs == ['onnxruntime', 'onnxruntime']
    mff.is_ai_fusion_available = lambda: False
    assert probes.fast_ai_fusion_available() is False

    # Partially initialized neural_runtime: the status timer keeps the idle stub.
    assert probes.cached_status_probes()[4] is probes._IdleNeuralRuntime
    for name in ('unadmitted_accelerator', 'admitted_kind', 'is_accelerator', 'display_name',
                 'device_diagnostics'):
        setattr(neural, name, staticmethod(lambda *a, **k: None))
    assert probes.cached_status_probes()[4] is neural


def test_fusion_progress_rounding_and_nonzero_floor():
    from core.workers import RenderWorker

    worker = RenderWorker.__new__(RenderWorker)
    emitted = []
    stages = []

    class _Sig:
        def __init__(self, target):
            self._target = target

        def emit(self, *args):
            self._target.append(args)

    worker.progress_signal = _Sig(emitted)
    worker.stage_signal = _Sig(stages)
    cb = worker._fusion_progress(frame_count=10)
    cb(1, 100)
    cb(50, 100)
    cb(100, 100)
    assert emitted[0] == (1, 10)
    assert emitted[1] == (5, 10)
    assert emitted[2] == (10, 10)


def test_homography_inlier_validation_rejects_low_inliers_and_high_reproj():
    from core._alignment_grid import validate_homography_inliers

    eye = np.eye(3, dtype=np.float64)
    pts = np.array([[[float(i * 10), float((i * 7) % 50)]] for i in range(20)], dtype=np.float32)
    # 3 inliers out of 20 -> rejected
    low_mask = np.zeros((20, 1), dtype=np.uint8)
    low_mask[:3] = 1
    reason = validate_homography_inliers(eye, low_mask, pts, pts, 20)
    assert reason is not None and 'inliers' in reason

    # 20/200 inliers (macro stack with blurry background) -> accepted when accurate
    big_pts = np.array([[[float(i), float(i % 40)]] for i in range(200)], dtype=np.float32)
    macro_mask = np.zeros((200, 1), dtype=np.uint8)
    macro_mask[:20] = 1
    assert validate_homography_inliers(eye, macro_mask, big_pts, big_pts, 200) is None

    # High reprojection error -> rejected
    shifted = pts + np.array([[[12.0, 0.0]]], dtype=np.float32)
    all_mask = np.ones((20, 1), dtype=np.uint8)
    reason = validate_homography_inliers(eye, all_mask, pts, shifted, 20)
    assert reason == 'homography reprojection error too high'


def test_image_registration_downscale_width_explicit_flag():
    from core.registration import ImageRegistration

    default_reg = ImageRegistration(method='ecc')
    assert default_reg.downscale_width == 1024
    assert default_reg._downscale_width_explicit is False

    explicit_reg = ImageRegistration(method='ecc', downscale_width=1024)
    assert explicit_reg.downscale_width == 1024
    assert explicit_reg._downscale_width_explicit is True


def test_collect_neural_futures_cancels_queued_work_on_failure():
    from fusion_methods._neural_state import collect_neural_futures

    gate = threading.Event()
    ran = []

    def _worker(idx):
        gate.wait(timeout=2.0)
        ran.append(idx)
        return idx

    with ThreadPoolExecutor(max_workers=1) as pool:
        futs = [pool.submit(_worker, i) for i in (1, 2, 3)]
        try:
            def _fail(_item):
                raise RuntimeError('boom')

            with pytest.raises(RuntimeError, match='boom'):
                collect_neural_futures(0, _fail, futs)
        finally:
            gate.set()
    # Queued items beyond the single running slot should be cancelled
    assert len(ran) <= 1


def test_contextvars_propagate_across_fusion_worker_pools():
    from core.frame_storage import capture_scratch
    from fusion_methods._cpu_common import run_bounded_window
    from fusion_methods.openfocus_ab import _ordered_frame_results

    probe: ContextVar[str] = ContextVar('test_probe_ctx', default='default')
    tok = probe.set('active-scope')
    try:
        seen_bw = []
        run_bounded_window(
            [0, 1, 2, 3], 2, capture_scratch(),
            lambda idx: (idx, probe.get()),
            lambda idx, val: seen_bw.append(val),
            lambda: None,
        )
        assert [v for _, v in seen_bw] == ['active-scope'] * 4

        seen_ord = list(_ordered_frame_results(
            4, lambda idx, _c: probe.get(), workers=2, should_cancel=None,
        ))
        assert [v for _, v in seen_ord] == ['active-scope'] * 4
    finally:
        probe.reset(tok)


def test_live_preview_session_keeps_cache_budget_when_ram_unknown(monkeypatch):
    from core import live_preview, resource_policy

    unknown = resource_policy.ResourceSnapshot(
        available_ram=0, total_ram=0, physical_cores=4, logical_cpus=4,
    )
    assert unknown.ram_known is False
    seen_limits = []
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: unknown)
    monkeypatch.setattr(
        resource_policy, 'require_memory',
        lambda req, snapshot=None, user_limit=None, **kw: (seen_limits.append(user_limit), user_limit or req)[1],
    )
    frames = [np.full((32, 32, 3), v, dtype=np.uint8) for v in (40, 180)]
    session = live_preview.LivePreviewSession(frames, size='small', max_cache_bytes=16 * 1024 * 1024)
    try:
        assert session.max_cache_bytes == 16 * 1024 * 1024
        assert 16 * 1024 * 1024 in seen_limits
    finally:
        session.close()


def test_alignment_gray16_fused_float_validation():
    from core.openfocus_alignment import _alignment_gray16

    good = np.full((16, 16, 3), 127.5, dtype=np.float32)
    gray = _alignment_gray16(good, None)
    assert gray.dtype == np.uint16
    assert gray.shape == (16, 16)

    bad = good.copy()
    bad[4, 4, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        _alignment_gray16(bad, None)

    oob = good.copy()
    oob[2, 2, 1] = 256.0
    with pytest.raises(ValueError, match='finite'):
        _alignment_gray16(oob, None)


def test_bit_exact_tiled_fusion_uses_deterministic_order(monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import BIT_EXACT, FAST, precision_scope
    from core import _fusion_helpers

    calls = []
    orig = _fusion_helpers._wait_next_tiles

    def _spy(window, fast_unordered):
        calls.append(fast_unordered)
        return orig(window, fast_unordered)

    monkeypatch.setattr('core.multi_focus_fusion._wait_next_tiles', _spy)
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 255, (96, 96, 3), dtype=np.uint8) for _ in range(3)]
    fusion = MultiFocusFusion(algorithm='openfocus_a', use_gpu=False, tile_enabled=True,
                              tile_block_size=48, tile_overlap=16, tile_threshold=32)

    with precision_scope(BIT_EXACT):
        out_exact = fusion.fuse(frames, thread_count=2)
    assert calls and all(v is False for v in calls)

    calls.clear()
    with precision_scope(FAST):
        out_fast = fusion.fuse(frames, thread_count=2)
    assert calls and all(v is True for v in calls)
    np.testing.assert_allclose(out_exact.astype(np.float32), out_fast.astype(np.float32), atol=1.0)


def test_update_ready_state_does_not_duplicate_status_bar_message():
    import types
    import main
    from controllers.update_manager import STATE_READY

    shown_messages = []
    refreshed = []
    banners = []
    host = types.SimpleNamespace(
        _update_indicator=object(),
        _show_status_message=lambda text, timeout=5000: shown_messages.append((text, timeout)),
        _show_update_banner=lambda tag, ready=False: banners.append((tag, ready)),
        _refresh_update_indicator=lambda: refreshed.append(True),
    )
    main.OpenFocus._on_update_state(host, STATE_READY, 'v2.2.0', 100)
    assert shown_messages == []
    assert banners == [('v2.2.0', True)]
    assert refreshed == [True]
