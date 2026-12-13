"""Resampling plans shared by CPU and OpenCL depth processing."""
from operator import index
from typing import NamedTuple

import numpy as np

from core import _native
from core.algorithm_adapters import DEPTH_KERNEL_STARTUP_BYTES
from core.resource_policy import require_memory


class _AxisPlan(NamedTuple):
    source_length: int
    indices: np.ndarray
    weights: np.ndarray
    counts: np.ndarray


def _axis_plan(source_length, target_length, linear=False):
    taps = 2 if linear else 8
    native = _native.load_native()
    fill = getattr(native, 'of_fill_linear_axis' if linear else 'of_fill_half_axis', None)
    startup = 0
    if fill is None:
        from fusion_methods import _openfocus_resample as fallback
        fill = fallback._fill_linear_axis if linear else fallback._fill_half_axis
        if not fill.signatures:
            startup = DEPTH_KERNEL_STARTUP_BYTES
    require_memory(target_length * (taps * 12 + 8) + startup)
    indices = np.zeros((target_length, taps), dtype=np.int64)
    weights = np.zeros((target_length, taps), dtype=np.float32)
    counts = np.empty(target_length, dtype=np.int64)
    fill(int(source_length), indices, weights, counts)
    indices.flags.writeable = weights.flags.writeable = counts.flags.writeable = False
    return _AxisPlan(source_length, indices, weights, counts)


def half_gray_axes(height, width):
    height, width = index(height), index(width)
    if height <= 0 or width <= 0:
        raise ValueError('Gray source dimensions must be positive')
    return _axis_plan(height, max(1, height // 2)), _axis_plan(width, max(1, width // 2))
