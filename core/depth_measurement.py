"""Physical measurements over the native depth-map grid."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class DepthCalibration:
    spacing_um: tuple[float, float]
    origin_um: float
    z_offsets_um: np.ndarray

    @classmethod
    def from_capture_order(cls, spacing_um, capture_indices, z0_um, step_um, direction):
        spacing = tuple(float(value) for value in spacing_um)
        captures = np.asarray(capture_indices, dtype=np.float64)
        if (len(spacing) != 2 or any(not math.isfinite(value) or value <= 0 for value in spacing)
                or captures.ndim != 1 or len(captures) < 2 or not np.isfinite(captures).all()
                or not math.isfinite(z0_um) or not math.isfinite(step_um) or step_um <= 0
                or direction not in (-1, 1)):
            raise ValueError('Valid XY spacing and confirmed capture positions are required')
        origin = z0_um + captures[0] * step_um * direction
        offsets = (captures - captures[0]) * (step_um * direction)
        if not np.isfinite(origin + offsets).all():
            raise ValueError('Capture positions must be finite')
        offsets.flags.writeable = False
        return cls(spacing, origin, offsets)

    def height_offsets(self, index):
        last = len(self.z_offsets_um) - 1
        return np.interp(index.astype(np.float32, copy=False) * last,
                         np.arange(last + 1, dtype=np.float64), self.z_offsets_um)


@dataclass(frozen=True)
class DepthProfile:
    distance_um: np.ndarray
    height_um: np.ndarray
    x_px: np.ndarray
    y_px: np.ndarray
    valid_count: int

    @property
    def sample_count(self):
        return self.distance_um.size


@dataclass(frozen=True)
class RegionStatistics:
    rect: tuple[int, int, int, int]
    valid_count: int
    mean_um: float | None = None
    stddev_um: float | None = None
    min_um: float | None = None
    max_um: float | None = None

    @property
    def sample_count(self):
        return self.rect[2] * self.rect[3]


@dataclass(frozen=True)
class StepHeight:
    a: RegionStatistics
    b: RegionStatistics
    difference_um: float | None


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise InterruptedError('cancelled')


def _domain_shape(index, mask):
    if index.ndim != 2 or not index.size or (mask is not None and mask.shape != index.shape):
        raise ValueError('Measurement data does not match the depth-map grid')
    return index.shape


def sample_profile(index, mask, calibration, start, end, *, offset=(0, 0), should_cancel=None):
    """Sample physical height along a line in pixel-centre coordinates.

    Use bilinear interpolation of calibrated heights. An invalid contributing
    pixel creates a gap. Distance advances uniformly through valid and missing
    samples alike, with at most one working pixel between samples.
    """
    height, width = _domain_shape(index, mask)
    x0, y0 = start
    x1, y1 = end
    if (not (0 <= x0 <= width - 1 and 0 <= x1 <= width - 1
             and 0 <= y0 <= height - 1 and 0 <= y1 <= height - 1)
            or (x0, y0) == (x1, y1)):
        raise ValueError('Select two distinct pixel centres inside the depth map')
    _check_cancel(should_cancel)
    count = math.ceil(math.hypot(x1 - x0, y1 - y0)) + 1
    dx, dy = calibration.spacing_um
    distance = math.hypot((x1 - x0) * dx, (y1 - y0) * dy)
    if not math.isfinite(distance) or distance == 0:
        raise ValueError('Profile distance must be positive and finite')
    xs = np.linspace(x0, x1, count)
    ys = np.linspace(y0, y1, count)
    heights = np.empty(count, dtype=np.float64)
    valid_count = 0
    for first in range(0, count, 16384):
        _check_cancel(should_cancel)
        block = slice(first, first + 16384)
        x, y = xs[block], ys[block]
        left, top = x.astype(np.intp), y.astype(np.intp)
        right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
        fx, fy = x - left, y - top
        sums = np.zeros(len(x), dtype=np.float64)
        valid = np.ones(len(x), dtype=bool)
        for rows, cols, weight in (
            (top, left, (1 - fx) * (1 - fy)), (top, right, fx * (1 - fy)),
            (bottom, left, (1 - fx) * fy), (bottom, right, fx * fy),
        ):
            active = weight > 0
            if not active.any():
                continue
            row, col = rows[active], cols[active]
            values = index[row, col]
            known = np.isfinite(values)
            if mask is not None:
                known &= mask[row, col]
            valid[active] &= known
            sums[active] += weight[active] * calibration.height_offsets(values)
        sums[~valid] = np.nan
        heights[block] = sums + calibration.origin_um
        valid_count += int(np.count_nonzero(valid))
    _check_cancel(should_cancel)
    xs += offset[0]
    ys += offset[1]
    return DepthProfile(np.linspace(0, distance, count), heights, xs, ys, valid_count)


def _region_statistics(index, mask, calibration, rect, offset, should_cancel):
    x, y, width, height = rect
    rows_per_chunk = max(1, 262144 // width)
    count = 0
    mean = m2 = 0.0
    minimum, maximum = math.inf, -math.inf
    for row in range(y, y + height, rows_per_chunk):
        _check_cancel(should_cancel)
        block = np.s_[row:min(row + rows_per_chunk, y + height), x:x + width]
        part = index[block]
        valid = np.isfinite(part)
        if mask is not None:
            valid &= mask[block]
        samples = part[valid]
        if not samples.size:
            continue
        low, high = samples.min(), samples.max()
        if low == high:
            # Flat patches need one calibration lookup and no variance buffer.
            value = float(calibration.height_offsets(samples[:1])[0])
            batch_min = batch_max = batch_mean = value
            batch_m2 = 0.0
        else:
            values = calibration.height_offsets(samples)
            batch_min, batch_max = float(values.min()), float(values.max())
            batch_mean = float(values.mean())
            values -= batch_mean
            np.square(values, out=values)
            batch_m2 = float(values.sum())
        minimum = min(minimum, batch_min)
        maximum = max(maximum, batch_max)
        delta = batch_mean - mean
        total = count + samples.size
        mean += delta * samples.size / total
        m2 += batch_m2 + delta * delta * count * samples.size / total
        count = total
    source_rect = (x + offset[0], y + offset[1], width, height)
    if not count:
        return RegionStatistics(source_rect, 0), None
    origin = calibration.origin_um
    return RegionStatistics(source_rect, count, mean + origin, math.sqrt(m2 / count),
                            minimum + origin, maximum + origin), mean


def measure_step(index, mask, calibration, a, b, *, offset=(0, 0), should_cancel=None):
    """Measure mean height B minus mean height A over two pixel rectangles."""
    height, width = _domain_shape(index, mask)
    for x, y, w, h in (a, b):
        if not (w > 0 and h > 0 and 0 <= x <= width - w and 0 <= y <= height - h):
            raise ValueError('Select two rectangles inside the depth map')
    stats_a, mean_a = _region_statistics(index, mask, calibration, a, offset, should_cancel)
    stats_b, mean_b = _region_statistics(index, mask, calibration, b, offset, should_cancel)
    _check_cancel(should_cancel)
    difference = mean_b - mean_a if mean_a is not None and mean_b is not None else None
    return StepHeight(stats_a, stats_b, difference)
