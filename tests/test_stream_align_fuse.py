"""Tests for single-pass streaming alignment + GPU fusion."""
import threading
import time

import cv2
import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion
from core.openfocus_alignment import AlignmentTransform, SourceFingerprint
from core.precision import FAST, precision_scope
from core.registration import ImageRegistration, RegistrationCancelled
from core.stream_align_fuse import (
    StreamingDeviceIngest,
    can_stream_align_and_fuse,
    stream_align_and_fuse,
)


def _shifted_stack(count=4, h=256, w=256):
    rng = np.random.default_rng(42)
    base = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    cv2.circle(base, (w // 2, h // 2), 48, (220, 60, 40), -1)
    cv2.rectangle(base, (40, 40), (110, 110), (40, 180, 230), -1)
    frames = []
    for i in range(count):
        M = np.array([[1.0, 0.0, float(i * 2)], [0.0, 1.0, float(i)]], dtype=np.float32)
        warped = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REFLECT101)
        frames.append(warped)
    return frames


def test_streaming_device_ingest_publish_wait_and_cancel():
    ingest = StreamingDeviceIngest(chain=None, count=3, interpolation='lanczos')
    fp = SourceFingerprint((16, 16, 3), '<u1', '0' * 64)
    tr = AlignmentTransform(0, (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
                            (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0), fp, 0, 0, '')

    def _pub():
        time.sleep(0.03)
        ingest.publish(1, tr)

    t = threading.Thread(target=_pub)
    t.start()
    mat = ingest.matrix(1)
    t.join()
    assert mat.shape == (3, 3)

    cancelled = StreamingDeviceIngest(chain=None, count=2, should_cancel=lambda: True)
    with pytest.raises(RegistrationCancelled):
        cancelled.matrix(0)


@pytest.mark.parametrize('algorithm', [
    'openfocus_a', 'openfocus_b', 'openfocus_c',
    'guided_filter', 'gfgfgf', 'dct', 'dtcwt',
])
def test_stream_align_and_fuse_matches_two_pass(algorithm, monkeypatch):
    from core.multi_focus_fusion import ensure_openfocus_gpu_available
    if not ensure_openfocus_gpu_available():
        pytest.skip('OpenCL GPU not available')

    frames = _shifted_stack(count=3, h=256, w=256)
    reg_params = {
        'max_shift_x_ratio': 0.05, 'max_shift_y_ratio': 0.05,
        'rotation': 0.0, 'magnification': 0.0,
        'auto_crop': True, 'interpolation': 'lanczos', 'reference_frame': 1,
    }
    monkeypatch.setattr('core.stream_align_fuse._MIN_STREAM_PIXELS', 1)
    monkeypatch.setattr(MultiFocusFusion, 'BASE_CORRECTION_DOWNSAMPLE_MIN_PIXELS', 1)
    params = (
        {'smoothing': 4} if algorithm == 'openfocus_c'
        else {'radius': 8, 'smoothing': 4} if algorithm in ('openfocus_a', 'openfocus_b')
        else {}
    )

    with precision_scope(FAST):
        assert can_stream_align_and_fuse(
            steps=('openfocus',), algorithm=algorithm, use_gpu=True,
            tiling=False, mask_regions=None, img_resize=None,
            reg_params=reg_params, sort_mode='asc', base_frame='none',
            save_aligned=False, frames=frames, exposure_match=False,
        )
        fusion_stream = MultiFocusFusion(
            algorithm=algorithm, fusion_parameters=params,
            use_gpu=True, exposure_match=False, tile_enabled=False, base_frame='none', sort_mode='asc',
        )
        stream_out, plan = stream_align_and_fuse(
            frames, fusion=fusion_stream, reg_params=reg_params,
            exposure_match=False, thread_count=1,
        )

        reg = ImageRegistration(method='openfocus', parameters=reg_params, defer_warps=True)
        aligned = reg.process(frames, thread_count=1)
        fusion_two = MultiFocusFusion(
            algorithm=algorithm, fusion_parameters=params,
            use_gpu=True, exposure_match=False, tile_enabled=False, base_frame='none', sort_mode='asc',
        )
        two_out = fusion_two.fuse(aligned, thread_count=1)

    assert plan is not None and len(plan.transforms) == len(frames)
    assert stream_out.shape == two_out.shape
    # Interior (away from the auto_crop border & filter support) matches closely
    interior_s = stream_out[32:-32, 32:-32].astype(np.int16)
    interior_t = two_out[32:-32, 32:-32].astype(np.int16)
    mean_abs = float(np.mean(np.abs(interior_s - interior_t)))
    assert mean_abs <= 2.5, f'{algorithm} interior mean|diff|={mean_abs:.2f}'


def test_stream_align_and_fuse_falls_back_to_two_pass_on_gpu_error(monkeypatch):
    from fusion_methods._openfocus_gpu_base import GpuError

    frames = _shifted_stack(count=3, h=128, w=128)
    reg_params = {
        'max_shift_x_ratio': 0.05, 'max_shift_y_ratio': 0.05,
        'rotation': 0.0, 'magnification': 0.0,
        'auto_crop': True, 'interpolation': 'lanczos', 'reference_frame': 1,
    }
    monkeypatch.setattr('core.stream_align_fuse._MIN_STREAM_PIXELS', 1)

    calls = []

    class _FakeChain:
        pass

    class _FakeFusion:
        algorithm = 'openfocus_b'
        exposure_match = False

        def fuse(self, imgs, img_resize=None, **kwargs):
            calls.append((kwargs.get('_streaming_device_ingest') is not None, type(imgs[0]).__name__))
            if kwargs.get('_streaming_device_ingest') is not None:
                raise GpuError('simulated VRAM pressure')
            return np.asarray(imgs[0]).copy()

    estimate_calls = []
    from core import openfocus_alignment as _ofa
    orig_estimate = _ofa.estimate_alignment_plan

    def _counting_estimate(*args, **kwargs):
        estimate_calls.append(1)
        return orig_estimate(*args, **kwargs)

    monkeypatch.setattr(_ofa, 'estimate_alignment_plan', _counting_estimate)
    monkeypatch.setattr('fusion_methods._openfocus_gpu_post.GpuPostChain', _FakeChain)
    out, plan = stream_align_and_fuse(
        frames, fusion=_FakeFusion(), reg_params=reg_params,
        exposure_match=False, thread_count=1,
    )
    assert [c[0] for c in calls] == [True, False]
    # Fallback reuses the in-flight solved plan instead of re-estimating from frame 0,
    # and defers warps for streaming fusion algorithms instead of materializing all frames.
    assert len(estimate_calls) == 1
    assert calls[1][1] == 'ProcessedFrame'
    assert plan is not None and len(plan.transforms) == len(frames)
    assert out.ndim == 3 and out.shape[2] == 3


def test_fast_depth_map_half_native_pipelined_matches_serial():
    from core._native import load_native
    from fusion_methods import openfocus_depth as depth_mod
    if load_native() is None:
        pytest.skip('Native extension not loaded')

    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 255, (192, 256, 3), dtype=np.uint8) for _ in range(6)]
    with precision_scope(FAST):
        serial = depth_mod.depth_map(
            frames, img_resize=None, kernel_size=17, smoothing=0.96, should_cancel=None, thread_count=1)
        pipelined = depth_mod.depth_map(
            frames, img_resize=None, kernel_size=17, smoothing=0.96, should_cancel=None, thread_count=4)
    np.testing.assert_array_equal(pipelined, serial)
