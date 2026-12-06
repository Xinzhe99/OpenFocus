"""Fuse a synthetic focus stack and compare guided-filter pixels to a baseline.

Tolerant on purpose — float ordering differs slightly across CPUs — but any
structural regression (black seams, wrong frame picked, bit-depth collapse)
moves the metrics by orders of magnitude and fails.
"""
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(PROJECT_ROOT, "tests", "golden")
STACK = os.path.join(FIXTURES, "offline_stack")
BASELINE = os.path.join(FIXTURES, "guided_filter.png")

TOLERANCE_MEAN = 2.0   # mean |diff| in 0-255 units
TOLERANCE_P99 = 32.0   # 99th percentile |diff|


def _load_frames():
    names = sorted(os.listdir(STACK))
    frames = [cv2.imdecode(np.fromfile(os.path.join(STACK, name), dtype=np.uint8),
                           cv2.IMREAD_COLOR) for name in names if name.endswith(".jpg")]
    assert len(frames) == 6
    assert all(frame is not None for frame in frames)
    return frames


def _metrics(a, b):
    a = a.astype(np.int16)
    b = b.astype(np.int16)
    diff = np.abs(a - b)
    return float(diff.mean()), float(np.percentile(diff, 99))


def test_offline_stack_guided_filter_matches_golden():
    from core.multi_focus_fusion import MultiFocusFusion

    assert os.path.isfile(BASELINE), "golden baseline is missing from the checkout"

    # Isolate the guided-filter algorithm from optional exposure matching.
    fusion = MultiFocusFusion(algorithm="guided_filter", use_gpu=False,
                              exposure_match=False)
    fused = fusion.fuse(input_source=_load_frames(), img_resize=None, kernel_size=31)
    assert fused is not None and fused.ndim == 3

    golden = cv2.imread(BASELINE, cv2.IMREAD_COLOR)
    assert golden is not None and golden.shape == fused.shape, \
        "golden baseline shape mismatch — regenerate tests/golden/guided_filter.png"

    mean_diff, p99_diff = _metrics(fused, golden)
    assert mean_diff <= TOLERANCE_MEAN, f"mean diff {mean_diff:.2f}"
    assert p99_diff <= TOLERANCE_P99, f"p99 diff {p99_diff:.2f}"


def test_fusion_is_deterministic():
    """Same input, same output: the tiled/classical paths accumulate in fixed
    frame order (a thread-completion-order bug shipped once)."""
    from core.multi_focus_fusion import MultiFocusFusion

    frames = _load_frames()
    fusion = MultiFocusFusion(algorithm="guided_filter", use_gpu=False)
    a = fusion.fuse(input_source=[f.copy() for f in frames], img_resize=None, kernel_size=31)
    b = fusion.fuse(input_source=[f.copy() for f in frames], img_resize=None, kernel_size=31)
    assert np.array_equal(a, b)
