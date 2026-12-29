"""DTCWT fusion parity, native kernels, OpenCL GPU fallback, cancellation, and parallelism."""
from __future__ import annotations

import builtins
import concurrent.futures
import threading
import time
from types import SimpleNamespace
import warnings
import weakref

import cv2
import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from core.source_frames import SOURCE_CACHE, process_frame
from fusion_methods import _openfocus_gpu, _openfocus_gpu_dtcwt, dtcwt as module
from fusion_methods._dtcwt_kernels import get_native_dtcwt
from utils.image_utils import normalize_fuse_input, quantize_fuse_output

pytestmark = pytest.mark.skipif(module.dtcwt is None, reason="dtcwt backend not installed")


def _random_strided_stack(kind: str = "bgr", count: int = 4) -> list[np.ndarray]:
    rng = np.random.default_rng(4242)
    dtype = np.uint16 if kind == "uint16" else np.uint8
    limit = 65536 if dtype == np.uint16 else 256
    frames = [rng.integers(0, limit, (66, 78, 3), dtype=dtype)[::2, ::-2] for _ in range(count)]
    if kind == "gray":
        return [f[:, :, 0] for f in frames]
    if kind == "alpha":
        return [np.concatenate((f, np.full((*f.shape[:2], 1), 219, np.uint8)), axis=2) for f in frames]
    return frames


def _focus_stack(
    shape: tuple[int, int] = (65, 67),
    dtype=np.uint8,
    channels: int = 3,
    count: int = 4,
    *,
    active: int | None = None,
    low_detail: bool = False,
    strided: bool = False,
    channel_offset: bool = False,
    seed: int = 4019,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = shape
    if low_detail:
        base = rng.integers(100, 104, shape if channels == 1 else (h, w, channels), dtype=dtype)
        return [base.copy() for _ in range(count)]
    tex = rng.integers(0, 256, (h, w), dtype=np.uint8)
    blur = cv2.GaussianBlur(tex, (21, 21), 0)
    active_count = count if active is None else active
    frames = []
    for k in range(count):
        if k < active_count:
            band = np.zeros((h, w), dtype=bool)
            band[(k * h) // active_count:((k + 1) * h) // active_count] = True
            gray = np.where(band, tex, blur)
        else:
            gray = blur.copy()
        if channels == 1:
            arr = gray.copy()
        elif channels == 3:
            arr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if channel_offset and k % 2 == 1:
                arr[:, :, 0] = np.clip(arr[:, :, 0].astype(np.int16) + 5, 0, 255).astype(np.uint8)
        elif channels == 4:
            arr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        else:
            raise ValueError(channels)
        if dtype == np.uint16:
            arr = arr.astype(np.uint16) * 257
        elif dtype == np.float32:
            arr = arr.astype(np.float32) + rng.uniform(-0.2, 0.2, arr.shape).astype(np.float32)
            np.clip(arr, 0.0, 255.0, out=arr)
        if strided:
            big = np.zeros((arr.shape[0] * 2, arr.shape[1] * 2) + arr.shape[2:], dtype=arr.dtype)
            big[::2, ::2] = arr
            arr = big[::2, ::2][::-1, ::-1]
        frames.append(arr)
    return frames


def _reference_activity(highpass: np.ndarray) -> np.ndarray:
    # Keep NumPy's input and output apart even when heap allocations touch.
    absolute = np.empty(highpass.size + 2, dtype=np.float32)[1:-1].reshape(highpass.shape)
    np.abs(highpass, out=absolute)
    return absolute.sum(axis=2)


def _reference(frames: list[np.ndarray], levels: int) -> np.ndarray:
    """Baseline 4659b7bc: stacked activity/votes, original lowpass summation."""
    images = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for f in frames]
    h, w = images[0].shape[:2]
    n = len(images)
    transform = module.dtcwt.Transform2d()
    activities = [[] for _ in range(levels)]
    for image in images:
        luma = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
        pyramid = transform.forward(luma, nlevels=levels)
        for level in range(levels):
            activities[level].append(
                module.maximum_filter(_reference_activity(pyramid.highpasses[level]), size=3, mode="reflect")
            )
    decisions = []
    for activity in activities:
        index = np.argmax(np.stack(activity), axis=0)
        votes = np.stack([
            module.convolve((index == i).astype(np.float32), np.ones((3, 3), np.float32), mode="nearest")
            for i in range(n)
        ])
        decisions.append(np.argmax(votes, axis=0))
    weights = None
    channels = []
    for channel in range(3):
        high = low = None
        for i, image in enumerate(images):
            pyramid = transform.forward(image[:, :, channel], nlevels=levels)
            if high is None:
                high = [np.zeros_like(band) for band in pyramid.highpasses]
                low = np.zeros_like(pyramid.lowpass)
                if weights is None:
                    size = (low.shape[1], low.shape[0])
                    masks = [
                        cv2.resize((decisions[-1] == k).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
                        for k in range(n)
                    ]
                    ws = np.stack([cv2.GaussianBlur(mask, (0, 0), 1.5) for mask in masks])
                    weights = ws / np.maximum(ws.sum(axis=0, keepdims=True), 1e-6)
            for level in range(levels):
                selected = decisions[level] == i
                high[level][selected] = pyramid.highpasses[level][selected]
            low += weights[i] * pyramid.lowpass
        channels.append(transform.inverse(module.dtcwt.Pyramid(low, tuple(high)))[:h, :w])
    result = np.clip(np.stack(channels, axis=-1) * 255.0, 0, 255)
    if frames[0].dtype == np.uint8:
        # The uint8 exit rounds to nearest, like _write_reconstructed.
        result = np.rint(result).astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def _to_ref_bgr(frames: list[np.ndarray]) -> list[np.ndarray]:
    norm, _ = normalize_fuse_input(frames)
    out = []
    for f in norm:
        if f.ndim == 2:
            out.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        elif f.ndim == 3 and f.shape[2] == 1:
            out.append(cv2.cvtColor(f[:, :, 0], cv2.COLOR_GRAY2BGR))
        elif f.ndim == 3 and f.shape[2] == 4:
            out.append(f[:, :, :3])
        else:
            out.append(f)
    return out


def _observe_forward_threads(monkeypatch, hold: float = 0.0):
    original = module.dtcwt.Transform2d.forward
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "threads": set()}

    def observed(self, *args, **kwargs):
        with lock:
            state["threads"].add(threading.get_ident())
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            if hold:
                time.sleep(hold)
            return original(self, *args, **kwargs)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(module.dtcwt.Transform2d, "forward", observed)
    return state


def _require_gpu(monkeypatch=None):
    if not _openfocus_gpu.gpu_available():
        pytest.skip("No OpenCL GPU is available")
    if monkeypatch is not None:
        monkeypatch.setattr(
            _openfocus_gpu,
            "_free_vram",
            lambda device: (int(device.global_mem_size), int(device.global_mem_size)),
        )


# ---------------------------------------------------------------------------
# 1. Determinism, Thread Caps & Resource Bounds
# ---------------------------------------------------------------------------

def _assert_matches_reference(actual, ref):
    assert actual.dtype == ref.dtype and actual.shape == ref.shape
    if np.issubdtype(ref.dtype, np.integer):
        diff = np.abs(actual.astype(np.int64) - ref.astype(np.int64))
        assert int(diff.max()) <= 1
        assert int(np.count_nonzero(diff)) <= max(1, ref.size // 100)
    else:
        np.testing.assert_allclose(actual, ref, atol=1e-3, rtol=0)


@pytest.mark.parametrize("kind", ["bgr", "uint16", "gray", "alpha"])
@pytest.mark.parametrize("levels", [2, 4])
def test_baseline_parity_odd_strided_frames_and_depth(kind, levels):
    raw = _random_strided_stack(kind)
    originals = [f.copy() for f in raw]
    frames, is16 = normalize_fuse_input(raw)
    colors = [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) if f.ndim == 2 else f[:, :, :3] for f in frames]
    expected = _reference(colors, levels)
    first_result = None
    for workers in (1, 2, 4):
        result = module._dtcwt_impl(frames, None, levels, False, thread_count=workers)
        if first_result is None:
            first_result = result
        else:
            np.testing.assert_array_equal(result, first_result)
        _assert_matches_reference(result, expected)
        _assert_matches_reference(
            quantize_fuse_output(result, is16), quantize_fuse_output(expected, is16)
        )
    for frame, original in zip(raw, originals):
        np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize("cap", [1, 2, 4])
def test_real_transforms_obey_thread_cap(monkeypatch, cap):
    caller = threading.get_ident()
    state = _observe_forward_threads(monkeypatch)
    frames = _random_strided_stack()
    module._dtcwt_impl(frames, None, 3, False, thread_count=cap)
    assert state["peak"] <= min(cap, module._DTCWT_MAX_WORKERS, len(frames))
    if cap == 1:
        assert state["threads"] == {caller}
    assert state["active"] == 0


def test_module_cap_one_keeps_default_activity_pass_serial(monkeypatch):
    monkeypatch.setattr(module, "_DTCWT_MAX_WORKERS", 1)
    original = module.dtcwt.Transform2d.forward
    caller = threading.get_ident()

    def observed(self, *args, **kwargs):
        assert threading.get_ident() == caller
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.dtcwt.Transform2d, "forward", observed)
    module._dtcwt_impl(_random_strided_stack(), None, 3, False)


def test_transform_window_drops_consumed_future_before_refill(monkeypatch):
    refs = []
    peak = 0

    class ObservedPool(concurrent.futures.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            nonlocal peak
            future = super().submit(*args, **kwargs)
            refs.append(weakref.ref(future))
            peak = max(peak, sum(ref() is not None for ref in refs))
            return future

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", ObservedPool)
    transform = module.dtcwt.Transform2d()
    planes = [f[:, :, 0].astype(np.float32) for f in _random_strided_stack(count=7)]
    for plane, pyramid in zip(
        planes,
        module._iter_forward(transform, planes, 3, workers=2, transform_factory=module.dtcwt.Transform2d),
    ):
        expected = transform.forward(plane, nlevels=3)
        np.testing.assert_array_equal(pyramid.lowpass, expected.lowpass)
        for actual, reference in zip(pyramid.highpasses, expected.highpasses):
            np.testing.assert_array_equal(actual, reference)
        del pyramid
    assert peak <= 2
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("cancel_at,count,expected_max", [(0, 4, 0), (1, 4, 1), (3, 8, 23)])
def test_forward_cancellation_stops_without_publishing(monkeypatch, cancel_at, count, expected_max):
    original = module.dtcwt.Transform2d.forward
    cancelled = threading.Event()
    calls = []
    if cancel_at == 0:
        cancelled.set()

    def observed(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        calls.append(1)
        if len(calls) >= cancel_at:
            cancelled.set()
        return result

    monkeypatch.setattr(module.dtcwt.Transform2d, "forward", observed)
    with pytest.raises(RegistrationCancelled):
        module._dtcwt_impl(
            _focus_stack(count=count, shape=(66, 78)) if count == 8 else _random_strided_stack(count=count),
            None, 3, False, thread_count=1, should_cancel=cancelled.is_set,
        )
    assert len(calls) <= expected_max


def test_flat_ties_and_deep_stack_and_raw_uint16():
    flat_frames = [np.full((32, 40, 3), value, np.uint8) for value in (32, 96, 160)]
    np.testing.assert_array_equal(
        module._dtcwt_impl(flat_frames, None, 3, False, thread_count=1),
        _reference(flat_frames, 3),
    )

    flat = np.full((8, 8, 3), 64, np.uint8)
    sharp = np.random.default_rng(99).integers(0, 256, flat.shape, dtype=np.uint8)
    deep_frames = [flat] * 259 + [sharp]
    expected_deep = _reference(deep_frames, 2)
    result_deep = module._dtcwt_impl(deep_frames, None, 2, False, thread_count=1)
    np.testing.assert_array_equal(result_deep, expected_deep)
    assert np.abs(result_deep.astype(int) - sharp.astype(int)).mean() < 2

    raw = _random_strided_stack("uint16")
    norm_frames, _ = normalize_fuse_input(raw)
    expected_16 = module._dtcwt_impl(norm_frames, None, 3, False, thread_count=1)
    result_16 = module._dtcwt_impl(raw, None, 3, False, thread_count=1)
    np.testing.assert_array_equal(result_16, expected_16)
    assert result_16.dtype == np.float32


# ---------------------------------------------------------------------------
# 2. Native CPU Kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("operation", ["luma", "channel"])
def test_uint8_extractors_bound_writes_and_fill_padded_columns(color, operation):
    engine = get_native_dtcwt()
    if engine is None:
        pytest.skip("Native DTCWT engine unavailable")
    raw = np.arange(1, 13, dtype=np.uint8).reshape(2, 6)
    if color:
        raw = np.repeat(raw[..., None], 3, axis=2)

    def extract(dst):
        if operation == "luma":
            engine.extract_luma(raw, dst)
        else:
            engine.extract_channel(raw, 0, dst)

    reference = np.empty((2, 6), np.float32)
    extract(reference)
    shared = np.full(12, -999, np.float32)
    narrower = shared[:8].reshape(2, 4)
    extract(narrower)
    np.testing.assert_array_equal(narrower, reference[:, :4])
    np.testing.assert_array_equal(shared[8:], -999)
    wider = np.full((2, 9), -999, np.float32)
    extract(wider)
    np.testing.assert_array_equal(wider[:, :6], reference)
    np.testing.assert_array_equal(wider[:, 6:], np.repeat(reference[:, -1:], 3, axis=1))


@pytest.mark.parametrize("shape", [
    (1, 1), (2, 2), (3, 3), (5, 7), (6, 6), (8, 8), (33, 41), (64, 64), (65, 67), (100, 150),
])
@pytest.mark.parametrize("nlevels", [1, 2, 3, 4, 5, 6])
def test_native_forward_inverse_bit_exact_with_upstream(shape, nlevels):
    eng = get_native_dtcwt()
    if eng is None:
        pytest.skip("Native DTCWT kernels unavailable")
    rng = np.random.default_rng(100 + shape[0] * 7 + nlevels)
    img = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    ws = eng.make_workspace(shape[0], shape[1], nlevels)

    eng.extract_luma(img, ws.buf_a)
    mags = eng.forward_activity_into(ws, nlevels)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    ref_pyr = module.dtcwt.Transform2d().forward(luma, nlevels=nlevels)

    for lvl in range(nlevels):
        np.testing.assert_array_equal(mags[lvl], _reference_activity(ref_pyr.highpasses[lvl]))

    dec = [np.zeros((sp.hp_h, sp.hp_w), dtype=np.int32) for sp in ws.plans]
    active_row = np.ones(nlevels, dtype=np.int32)
    fused_hi = [np.zeros((sp.hp_h, sp.hp_w, 6), dtype=np.complex64) for sp in ws.plans]
    eng.extract_luma(img, ws.buf_a)
    lp = eng.forward_select_into(ws, nlevels, nlevels, True, active_row, dec, 0, fused_hi, is_packed=False)
    np.testing.assert_array_equal(lp, ref_pyr.lowpass)
    for lvl in range(nlevels):
        np.testing.assert_array_equal(fused_hi[lvl], ref_pyr.highpasses[lvl])

    rec_nat = eng.inverse(lp, fused_hi, ws.plans)
    rec_ref = module.dtcwt.Transform2d().inverse(ref_pyr)
    np.testing.assert_allclose(rec_nat, rec_ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("dtype,channels,strided", [
    (np.uint8, 3, False), (np.uint8, 3, True), (np.uint8, 1, False), (np.uint8, 4, False),
    (np.uint16, 3, False), (np.uint16, 1, False), (np.float32, 3, False), (np.float32, 1, False),
])
@pytest.mark.parametrize("nlevels", [1, 3, 5])
def test_native_impl_bit_exact_across_dtypes_and_modes(dtype, channels, strided, nlevels, monkeypatch):
    frames = _focus_stack(
        count=4, shape=(65, 67), dtype=dtype, channels=channels,
        strided=strided, channel_offset=True, seed=4091,
    )
    expected = _reference(_to_ref_bgr(frames), nlevels)
    for workers in (1, 2, 4):
        _assert_matches_reference(
            module._dtcwt_impl(frames, None, nlevels, False, thread_count=workers), expected
        )
    monkeypatch.setattr(
        module, "_choose_channel_groups",
        lambda all_gray, *args: ((0,),) if all_gray else ((0,), (1,), (2,)),
    )
    _assert_matches_reference(
        module._dtcwt_impl(frames, None, nlevels, False, thread_count=2), expected
    )


def test_deep_stack_skips_inactive_frames_and_matches_reference():
    SOURCE_CACHE.clear()
    raw = _focus_stack(count=16, active=4, shape=(64, 72), dtype=np.uint8, channels=3, channel_offset=True, seed=4091)
    expected = _reference(raw, 4)
    resolve_counts = [0] * len(raw)

    def _make_lazy():
        lazy = []
        for idx, frame in enumerate(raw):
            def _fn(_unused, i=idx, arr=frame):
                resolve_counts[i] += 1
                return arr.copy()
            lazy.append(process_frame(frame, _fn))
        return lazy

    lazy = _make_lazy()
    for workers in (1, 4):
        SOURCE_CACHE.clear()
        resolve_counts[:] = [0] * len(raw)
        result = module._dtcwt_impl(lazy, None, 4, False, thread_count=workers)
        np.testing.assert_array_equal(result, expected)
        assert all(resolve_counts[k] == 1 for k in range(4, len(raw))), resolve_counts
        assert all(resolve_counts[k] <= 2 for k in range(4)), resolve_counts
    SOURCE_CACHE.clear()


def test_grayscale_3d_one_channel_matches_reference():
    raw_2d = _focus_stack(count=3, shape=(37, 43), dtype=np.uint8, channels=1, seed=4091)
    raw_3d = [f[:, :, np.newaxis] for f in raw_2d]
    expected = _reference(_to_ref_bgr(raw_2d), 3)
    np.testing.assert_array_equal(module._dtcwt_impl(raw_2d, None, 3, False, thread_count=2), expected)
    np.testing.assert_array_equal(module._dtcwt_impl(raw_3d, None, 3, False, thread_count=2), expected)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("bad_frame", [0, 1])
def test_nonfinite_float32_matches_cpu_fallback(bad_val, bad_frame, monkeypatch):
    frames = _focus_stack(count=3, shape=(35, 41), dtype=np.float32, channels=3, channel_offset=True, seed=4091)
    frames[bad_frame][5, 7, 1] = bad_val
    actual = module._dtcwt_impl(frames, None, 3, False, thread_count=2)
    monkeypatch.setattr("fusion_methods._dtcwt_kernels.get_native_dtcwt", lambda: None)
    expected = module._dtcwt_impl(frames, None, 3, False, thread_count=2)
    np.testing.assert_array_equal(actual, expected)


def test_native_fallback_when_compiler_unavailable(monkeypatch):
    frames = _focus_stack(count=3, shape=(48, 52), dtype=np.uint8, channels=3, channel_offset=True, seed=4091)
    expected = _reference(frames, 3)
    monkeypatch.setattr("fusion_methods._dtcwt_kernels.get_native_dtcwt", lambda: None)
    monkeypatch.setattr("core._native.load_native", lambda: None)
    np.testing.assert_array_equal(module._dtcwt_impl(frames, None, 3, False, thread_count=2), expected)


def test_native_cancellation_during_pass1_and_pass2():
    frames = _focus_stack(count=6, shape=(64, 64), dtype=np.uint8, channels=3, channel_offset=True, seed=4091)
    for pass_two in (False, True):
        calls = []
        with pytest.raises(RegistrationCancelled):
            module._dtcwt_impl(
                frames, None, 3, False, thread_count=2,
                progress_callback=lambda done, _t: calls.append(done),
                should_cancel=(lambda: bool(calls and calls[-1] > len(frames))) if pass_two
                else (lambda: len(calls) >= 2),
            )
        if pass_two:
            assert calls[-1] < 2 * len(frames) + 1
        else:
            assert len(calls) < 2 * len(frames)


@pytest.mark.parametrize("shape,channels,dtype", [
    ((512, 512), 3, np.uint8),
    ((513, 515), 1, np.uint8),
    ((512, 512), 3, np.uint16),
])
def test_native_row_parallel_matches_serial_bit_exact(shape, channels, dtype):
    frames = _focus_stack(count=3, shape=shape, dtype=dtype, channels=channels, channel_offset=True, seed=4091)
    expected = module._dtcwt_impl(frames, None, 3, False, thread_count=1)
    actual = module._dtcwt_impl(frames, None, 3, False, thread_count=4)
    np.testing.assert_array_equal(actual, expected)


def test_native_row_parallel_cancellation():
    frames = _focus_stack(count=4, shape=(512, 512), dtype=np.uint8, channels=3, channel_offset=True, seed=4091)
    steps = []
    with pytest.raises(RegistrationCancelled):
        module._dtcwt_impl(
            frames, None, 3, False, thread_count=4,
            progress_callback=lambda done, _total: steps.append(done),
            should_cancel=lambda: bool(steps and steps[-1] >= 2),
        )
    assert steps and steps[-1] < 2 * len(frames) + 1


# ---------------------------------------------------------------------------
# 3. Parallel Colour Reconstruction & Estimator
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 2, 4])
def test_parallel_colour_matches_serial_implementation(workers):
    frames = _focus_stack(count=4, shape=(66, 78), seed=7)
    np.testing.assert_array_equal(
        module._dtcwt_impl(frames, None, 3, False, thread_count=workers),
        _reference(frames, 3),
    )


def test_colour_phase_actually_runs_in_parallel(monkeypatch):
    from core.resource_policy import PREFERENCE_BALANCED, cpu_capacity, probe_resources

    if cpu_capacity(probe_resources(), PREFERENCE_BALANCED) < 3:
        pytest.skip("host admits fewer than three concurrent frame transforms")
    monkeypatch.setattr(module, "_DTCWT_MAX_WORKERS", 4)
    state = _observe_forward_threads(monkeypatch, hold=0.02)
    module._dtcwt_impl(_focus_stack(count=6, shape=(66, 78), seed=7), None, 3, False, thread_count=4)
    assert module._DTCWT_ACTIVITY_WORKERS < state["peak"] <= 4
    assert state["active"] == 0


def test_plan_cap_is_an_upper_bound(monkeypatch):
    from core.resource_policy import ExecutionPlan

    state = _observe_forward_threads(monkeypatch)
    plan = ExecutionPlan(workers=2, native_threads=1, max_in_flight=2, device_kind="CPU")
    module._dtcwt_impl(
        _focus_stack(count=6, shape=(66, 78), seed=7),
        None, 3, False, thread_count=4, execution_plan=plan,
    )
    assert 1 <= state["peak"] <= 2


def test_tiled_child_plan_is_serial(monkeypatch):
    seen = {}
    real = module._dtcwt_impl

    def observed(
        input_source, img_resize, N, use_gpu, thread_count=None,
        should_cancel=None, execution_plan=None, **callbacks,
    ):
        seen["plan"] = execution_plan
        return real(
            input_source, img_resize, N, use_gpu,
            thread_count=thread_count, should_cancel=should_cancel,
            execution_plan=execution_plan, **callbacks,
        )

    monkeypatch.setattr(module, "_dtcwt_impl", observed)
    tile_fixed, tile_worker = module.estimate_working_set(32, 32, 4, 3)
    full_fixed, full_worker = module.estimate_working_set(48, 48, 4, 3)
    budget = tile_fixed + tile_worker
    assert budget < full_fixed + full_worker
    monkeypatch.setattr("core.multi_focus_fusion.memory_budget_bytes", lambda: budget)
    fusion = MultiFocusFusion(
        algorithm="dtcwt", use_gpu=False,
        tile_enabled=True, tile_block_size=32, tile_overlap=8, tile_threshold=1,
        exposure_match=False,
    )
    fusion.fuse(_focus_stack(count=3, shape=(48, 48), seed=7), thread_count=2)
    assert seen["plan"] is not None
    assert seen["plan"].workers == 1
    assert seen["plan"].max_in_flight == 1


def test_forward_failure_in_a_later_frame_propagates(monkeypatch):
    calls = []

    class Boom(RuntimeError):
        pass

    original = module.dtcwt.Transform2d.forward

    def observed(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise Boom("forward failed")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.dtcwt.Transform2d, "forward", observed)
    with pytest.raises(Boom):
        module._dtcwt_impl(_focus_stack(count=6, shape=(66, 78), seed=7), None, 3, False, thread_count=2)


def test_pyramid_envelope_and_estimator_working_set():
    transform = module.dtcwt.Transform2d()
    for size in ((64, 64), (65, 79), (100, 150), (33, 41)):
        for levels in (1, 2, 4, 6):
            pyramid = transform.forward(np.zeros(size, np.float32), nlevels=levels)
            shapes, (low_h, low_w) = module.pyramid_shape_envelope(size[0], size[1], levels)
            for (rh, rw), band in zip(shapes, pyramid.highpasses):
                assert band.shape[0] <= rh and band.shape[1] <= rw
            assert pyramid.lowpass.shape[0] <= low_h and pyramid.lowpass.shape[1] <= low_w

    fixed, per_worker = module.estimate_working_set(512, 512, 4, 8)
    assert fixed > 0 and per_worker > 0
    assert module.estimate_working_set(512, 512, 4, 16)[0] == fixed
    assert module.estimate_working_set(512, 512, 4, 8, new_source_bytes=1024 * 1024)[0] == fixed + 1024 * 1024


# ---------------------------------------------------------------------------
# 4. OpenCL GPU Parity, Fallbacks & Compiled Vote
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype,channels,resize,low_detail", [
    (np.uint8, 1, None, False),
    (np.uint8, 3, None, False),
    (np.uint8, 4, None, False),
    (np.uint8, 3, (51, 49), False),
    (np.uint8, 3, None, True),
    (np.uint16, 1, None, False),
    (np.uint16, 3, None, False),
    (np.float32, 3, None, False),
])
def test_dtcwt_gpu_matches_cpu_and_reports_device(dtype, channels, resize, low_detail, monkeypatch):
    _require_gpu(monkeypatch)
    frames = _focus_stack(shape=(65, 67), dtype=dtype, channels=channels, low_detail=low_detail)
    lazy = [process_frame(f, lambda image: image.copy()) for f in frames]
    options = dict(algorithm="dtcwt", exposure_match=False, base_frame="none", sort_mode="off")
    cpu = MultiFocusFusion(use_gpu=False, **options)
    gpu = MultiFocusFusion(use_gpu=True, **options)

    expected = cpu.fuse(lazy, img_resize=resize, thread_count=1, N=4)
    actual = gpu.fuse(lazy, img_resize=resize, thread_count=1, N=4)

    assert cpu.get_info()["device"] == "CPU"
    assert gpu.get_info()["device"].startswith("OpenCL: ")
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    assert diff.max() <= (2 if dtype == np.uint8 else 0.1)


@pytest.mark.parametrize("nlevels", [1, 2, 3, 4, 5])
def test_dtcwt_gpu_matches_cpu_across_levels(nlevels, monkeypatch):
    _require_gpu(monkeypatch)
    frames = _focus_stack(shape=(65, 67), dtype=np.uint8, channels=3, count=4)
    cpu_out = module._dtcwt_impl(frames, None, nlevels, False, thread_count=1)
    seen = []
    gpu_out = module._dtcwt_impl(frames, None, nlevels, True, thread_count=1, device_callback=seen.append)
    assert len(seen) == 1 and seen[0].startswith("OpenCL: ")
    assert gpu_out.shape == cpu_out.shape and gpu_out.dtype == cpu_out.dtype
    assert np.abs(gpu_out.astype(np.int32) - cpu_out.astype(np.int32)).max() <= 2


def test_dtcwt_gpu_tiled_matches_cpu(monkeypatch):
    _require_gpu(monkeypatch)
    frames = _focus_stack(shape=(96, 112), dtype=np.uint8, channels=3, count=4)
    fixed, worker = module.estimate_working_set(48, 48, 3, len(frames))
    monkeypatch.setattr("core.multi_focus_fusion.memory_budget_bytes", lambda: fixed + worker)
    options = dict(
        algorithm="dtcwt", exposure_match=False, base_frame="none", sort_mode="off",
        tile_enabled=True, tile_block_size=48, tile_overlap=16, tile_threshold=1,
    )
    expected = MultiFocusFusion(use_gpu=False, **options).fuse(frames, thread_count=1, N=3)
    gpu = MultiFocusFusion(use_gpu=True, **options)
    actual = gpu.fuse(frames, thread_count=1, N=3)
    assert gpu.get_info()["device"].startswith("OpenCL: ")
    assert np.abs(actual.astype(np.int32) - expected.astype(np.int32)).max() <= 2


def test_dtcwt_gpu_1ch_streaming_mode_matches_3ch_mode(monkeypatch):
    _require_gpu(monkeypatch)
    import pyopencl as cl
    from core import resource_policy
    from fusion_methods._openfocus_gpu_dtcwt import GpuDtcwt, _plan_levels, _source_staging_bytes

    frames = _focus_stack(shape=(65, 67), dtype=np.uint8, channels=3, count=3)
    full = GpuDtcwt().fuse(frames, 4)

    specs = _plan_levels(65, 67, 4)
    _, per_ch, need_1ch, need_3ch, _ = _openfocus_gpu_dtcwt._estimate_vram_bytes(
        specs, len(frames), frames[0].nbytes, frames[0].nbytes,
    )
    active = len(frames) * len(specs) * 4
    mid_vram = need_1ch + per_ch
    assert need_1ch <= mid_vram < need_3ch

    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda device: (mid_vram, mid_vram * 4))
    monkeypatch.setattr(resource_policy, "vram_budget", lambda snap: mid_vram)
    staging = max(_source_staging_bytes(frames[0]), 2 * frames[0].nbytes) + active + 16 * 1024 * 1024
    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda snap: mid_vram + staging)

    uploads = []
    enqueue_copy = cl.enqueue_copy

    def observe_upload(queue, dest, src, *args, **kwargs):
        if isinstance(src, np.ndarray):
            uploads.append(src.nbytes)
        return enqueue_copy(queue, dest, src, *args, **kwargs)

    monkeypatch.setattr(cl, "enqueue_copy", observe_upload)
    streamed = GpuDtcwt().fuse(frames, 4)
    np.testing.assert_array_equal(streamed, full)
    assert len(uploads) > 2 * len(frames)


@pytest.mark.parametrize("reason", ["missing_opencl", "unknown_vram"])
def test_dtcwt_gpu_falls_back_to_cpu_on_environment_limits(monkeypatch, reason):
    frames = _focus_stack(shape=(48, 52), dtype=np.uint8, channels=3, count=3)
    options = dict(algorithm="dtcwt", exposure_match=False, base_frame="none", sort_mode="off")
    expected = MultiFocusFusion(use_gpu=False, **options).fuse(frames, thread_count=1)

    if reason == "missing_opencl":
        original_import = builtins.__import__

        def without_opencl(name, *args, **kwargs):
            if name == "pyopencl":
                raise ModuleNotFoundError("pyopencl unavailable")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", without_opencl)
    else:
        _require_gpu()
        monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda device: None)
        orig_device = _openfocus_gpu._device

        def discrete_dev(cl):
            d = orig_device(cl)
            if d is not None and getattr(d, "host_unified_memory", False):
                pytest.skip("Host uses unified memory OpenCL device")
            return d

        monkeypatch.setattr(_openfocus_gpu, "_device", discrete_dev)

    fusion = MultiFocusFusion(use_gpu=True, **options)
    actual = fusion.fuse(frames, thread_count=1)
    assert fusion.get_info()["device"] == "CPU"
    np.testing.assert_array_equal(actual, expected)


def test_dtcwt_tiny_budget_falls_back_to_cpu(monkeypatch):
    _require_gpu(monkeypatch)
    from core import resource_policy

    frames = _focus_stack(shape=(48, 52), dtype=np.uint8, channels=3, count=3)
    expected = module._dtcwt_impl(frames, None, 3, False, thread_count=1)
    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda snap: 1024)
    seen = []
    actual = module._dtcwt_impl(frames, None, 3, True, thread_count=1, device_callback=seen.append)
    assert seen == ["CPU"]
    np.testing.assert_array_equal(actual, expected)


def test_dtcwt_device_failure_falls_back_with_monotonic_progress(monkeypatch):
    from fusion_methods._openfocus_gpu_dtcwt import GpuDtcwt

    class DeviceError(Exception):
        pass

    drained = []

    def initialize(self):
        self.cl = SimpleNamespace(Error=DeviceError)
        self.device_name = "FakeCL"

    def fail(self, images, nlevels, cancel, progress):
        self.q = SimpleNamespace(finish=lambda: drained.append(_openfocus_gpu._device_lock.locked()))
        progress(1, 2 * len(images) + 1)
        raise DeviceError("device lost")

    frames = _focus_stack(shape=(48, 52), dtype=np.uint8, channels=3, count=4)
    options = dict(algorithm="dtcwt", exposure_match=False, base_frame="none", sort_mode="off")
    expected = MultiFocusFusion(use_gpu=False, **options).fuse(frames, thread_count=1)
    monkeypatch.setattr(GpuDtcwt, "__init__", initialize)
    monkeypatch.setattr(GpuDtcwt, "_fuse_locked", fail)

    progress = []
    fusion = MultiFocusFusion(use_gpu=True, **options)
    actual = fusion.fuse(frames, thread_count=1, progress_callback=lambda c, t: progress.append((c, t)))
    assert progress
    fracs = [c / max(1, t) for c, t in progress]
    assert fracs == sorted(fracs)
    assert [c for c, _ in progress] == sorted(c for c, _ in progress)
    assert progress[-1][0] == progress[-1][1]
    assert fusion.get_info()["device"] == "CPU"
    assert drained == [True]
    np.testing.assert_array_equal(actual, expected)


def test_dtcwt_cancellation_drains_queue_without_cpu_retry(monkeypatch):
    from fusion_methods._openfocus_gpu_dtcwt import GpuDtcwt

    class DeviceError(Exception):
        pass

    drained = []

    def initialize(self):
        self.cl = SimpleNamespace(Error=DeviceError)

    def cancel(self, *_):
        self.q = SimpleNamespace(finish=lambda: drained.append(_openfocus_gpu._device_lock.locked()))
        raise RegistrationCancelled()

    monkeypatch.setattr(GpuDtcwt, "__init__", initialize)
    monkeypatch.setattr(GpuDtcwt, "_fuse_locked", cancel)
    devices = []
    with pytest.raises(RegistrationCancelled):
        module._dtcwt_impl(_focus_stack(count=2), None, 3, True, device_callback=devices.append)
    assert drained == [True]
    assert devices == []
    assert not _openfocus_gpu._device_lock.locked()


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, 300.0, -300.0])
def test_dtcwt_unbounded_or_nonfinite_float_falls_back(bad_value, monkeypatch):
    _require_gpu(monkeypatch)
    frames = _focus_stack(shape=(36, 40), dtype=np.float32, channels=3, count=3)
    frames[1][5, 5, 0] = bad_value
    expected = module._dtcwt_impl(frames, None, 3, False, thread_count=1)
    seen = []
    actual = module._dtcwt_impl(frames, None, 3, True, thread_count=1, device_callback=seen.append)
    assert seen == ["CPU"]
    np.testing.assert_allclose(actual, expected, atol=1e-5, equal_nan=True)


def test_dtcwt_gpu_cancellation_raises_before_and_during_execution(monkeypatch):
    _require_gpu(monkeypatch)
    frames = _focus_stack(shape=(64, 64), dtype=np.uint8, channels=3, count=4)
    with pytest.raises(RegistrationCancelled):
        module._dtcwt_impl(frames, None, 3, True, should_cancel=lambda: True)

    progress = []
    devices = []
    with pytest.raises(RegistrationCancelled):
        module._dtcwt_impl(
            frames, None, 3, True,
            should_cancel=lambda: bool(progress and progress[-1] >= 1),
            progress_callback=lambda done, _total: progress.append(done),
            device_callback=devices.append,
        )
    assert progress == [0, 1]
    assert devices == []
    module._dtcwt_impl(frames, None, 3, True, device_callback=devices.append)
    assert len(devices) == 1 and devices[0].startswith("OpenCL: ")


def test_dtcwt_gpu_clears_source_cache_and_emits_no_kernel_warnings(monkeypatch):
    _require_gpu(monkeypatch)
    SOURCE_CACHE.clear()
    raw = _focus_stack(shape=(64, 64), dtype=np.uint8, channels=3, count=3)
    lazy = [process_frame(f, lambda img: img.copy()) for f in raw]
    seen = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i in range(2):
            SOURCE_CACHE.put(("dtcwt-probe", i), raw[0])
            module._dtcwt_impl(lazy, None, 3, True, device_callback=seen.append)
            assert SOURCE_CACHE.bytes == 0
    assert len(seen) == 2 and all(device.startswith("OpenCL: ") for device in seen)
    assert [w for w in caught if "RepeatedKernelRetrieval" in str(w.category.__name__)] == []


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (11, 1), (131, 53)])
def test_dtcwt_compiled_vote_matches_scipy_and_python(shape):
    from utils.ndimage import convolve_2d as convolve
    from fusion_methods._dtcwt_kernels import _vote, consistent_vote

    rng = np.random.default_rng(99)
    kernel = np.ones((3, 3), dtype=np.float32)
    vote = consistent_vote()
    for n_labels in (3, 17, 300):
        idx = rng.integers(0, n_labels, shape, dtype=np.int32)
        out = np.empty_like(idx)
        for start in range(0, shape[0], 128):
            vote(idx, out, start, min(start + 128, shape[0]))
        python_out = np.empty_like(idx)
        _vote(idx, python_out, 0, shape[0])
        np.testing.assert_array_equal(out, python_out)

        best_c = best_l = None
        for label in range(n_labels):
            votes = convolve((idx == label).astype(np.float32), kernel, mode="nearest")
            if best_c is None:
                best_c = votes
                best_l = np.full_like(idx, label)
            else:
                win = votes > best_c
                best_c[win] = votes[win]
                best_l[win] = label
        np.testing.assert_array_equal(out, best_l)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("nlevels", [1, 2, 4])
def test_dtcwt_gpu_grayscale_fast_path_and_multi_level_parity(monkeypatch, dtype, nlevels):
    _require_gpu(monkeypatch)
    frames = _focus_stack(shape=(67, 73), dtype=dtype, channels=1, count=3)
    expected = module._dtcwt_impl(frames, None, nlevels, False, thread_count=1)
    seen = []
    actual = module._dtcwt_impl(
        frames, None, nlevels, True, thread_count=1, device_callback=seen.append,
    )
    assert seen and seen[0].startswith("OpenCL: ")
    tol = 1 if dtype == np.uint8 else 1.0
    cmp_dt = np.int16 if dtype == np.uint8 else np.float32
    assert np.max(np.abs(actual.astype(cmp_dt) - expected.astype(cmp_dt))) <= tol


def test_native_row_workers_gate():
    plan = SimpleNamespace(workers=1, native_threads=1, reasons=())
    assert module._resolve_native_row_workers(1024, 1024, 4, plan, None) > 1
    assert module._resolve_native_row_workers(8192, 5464, 4, plan, None) > 1
    assert module._resolve_native_row_workers(1024, 1024, 1, plan, 1) == 1
    assert module._resolve_native_row_workers(768, 768, 4, plan, None) == 1
    tiled = SimpleNamespace(workers=1, native_threads=1, reasons=("tiled child",))
    assert module._resolve_native_row_workers(1024, 1024, 4, tiled, None) == 1


def test_legacy_fallback_caps_channel_workers_by_budget(monkeypatch):
    from core.resource_policy import ExecutionPlan
    state = _observe_forward_threads(monkeypatch)
    monkeypatch.setattr(module, "_use_native_cpu", lambda n: None)
    plan = ExecutionPlan(workers=2, native_threads=1, max_in_flight=2, device_kind="CPU",
                         ram_budget=1024 * 1024)
    module._dtcwt_impl(_focus_stack(count=6, shape=(66, 78), seed=7), None, 3, False,
                       thread_count=4, execution_plan=plan)
    assert state["peak"] <= 1


@pytest.mark.parametrize("shape, thread_count", [((65, 67), 2), ((1024, 1024), 2)])
def test_dtcwt_frame_region_borrows_disk_frames_and_matches_ram(monkeypatch, tmp_path, shape, thread_count):
    import core.frame_storage as frame_storage
    from core.frame_storage import store_frame

    monkeypatch.setattr(frame_storage, "storage_directory", lambda: str(tmp_path))
    frames, _ = normalize_fuse_input(_focus_stack(shape=shape, count=4, active=4))
    disk_frames = [store_frame(f, prefer_ram=False) for f in frames]
    assert all(isinstance(f, np.memmap) for f in disk_frames)

    real_frame_region = module.frame_region
    calls: list = []

    def counting_frame_region(image, *args, **kwargs):
        calls.append(image)
        return real_frame_region(image, *args, **kwargs)

    monkeypatch.setattr(module, "frame_region", counting_frame_region)
    result_disk = module._dtcwt_impl(disk_frames, None, 3, False, thread_count=thread_count)
    assert len(calls) >= 2 * len(disk_frames)

    calls.clear()
    ram_frames = [np.array(f) for f in disk_frames]
    result_ram = module._dtcwt_impl(ram_frames, None, 3, False, thread_count=thread_count)
    np.testing.assert_array_equal(result_disk, result_ram)
