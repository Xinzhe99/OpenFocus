"""Project source-frame brush strokes into sparse fusion regions."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from numbers import Real
from operator import attrgetter

import numpy as np

from core.openfocus_alignment import apply_alignment, apply_translation
from core.registration import PerspectiveWarp, _check_cancel
from core.source_frames import ProcessedFrame, RetainedFrame, _crop_pixels


_TILE_EDGE = 256
_Bounds = tuple[int, int, int, int]  # Left, top, right, bottom, half-open.
_Point = tuple[float, float]
_Plane = tuple[float, float, float]


@dataclass(frozen=True)
class MaskRegion:
    rect: tuple[int, int, int, int]
    excluded: tuple[int, ...]
    pixels: np.ndarray


def validate_mask_strokes(value):
    """Return immutable strokes in normalized source edge coordinates."""
    def number(value):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError('Mask stroke numbers must be finite real values')
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError('Mask stroke numbers must be finite real values') from exc
        if not math.isfinite(value):
            raise ValueError('Mask stroke numbers must be finite real values')
        return value

    if not isinstance(value, (list, tuple)):
        raise ValueError('Mask strokes must be a sequence')
    strokes = []
    for stroke in value:
        if not isinstance(stroke, (list, tuple)) or len(stroke) != 4:
            raise ValueError('Invalid mask stroke')
        erase, radius_x, radius_y, points = stroke
        if not isinstance(erase, bool):
            raise ValueError('Mask stroke erase must be a boolean')
        radius_x, radius_y = number(radius_x), number(radius_y)
        if radius_x <= 0 or radius_y <= 0:
            raise ValueError('Mask stroke radii must be positive')
        if not isinstance(points, (list, tuple)) or not points:
            raise ValueError('Mask stroke requires at least one point')
        normalized = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError('Mask stroke points must be coordinate pairs')
            x, y = map(number, point)
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError('Mask stroke points must be within the source')
            normalized.append((x, y))
        strokes.append((erase, radius_x, radius_y, tuple(normalized)))
    return tuple(strokes)


def _processing_chain(frame):
    while isinstance(frame, ProcessedFrame):
        if not isinstance(frame, RetainedFrame):
            yield frame
        frame = frame.source


def _is_alignment(processor):
    return (isinstance(processor, PerspectiveWarp) or
            isinstance(processor, partial) and
            processor.func in (apply_alignment, apply_translation))


def has_alignment_geometry(frame):
    """Whether a frame retains an alignment descriptor in its provenance."""
    return any(_is_alignment(step.processor) for step in _processing_chain(frame))


def _translation(x, y):
    return np.array(((1., 0., x), (0., 1., y), (0., 0., 1.)))


@dataclass(frozen=True)
class _Projection:
    source: np.ndarray
    forward: np.ndarray
    clips: tuple[tuple[np.ndarray, int, int], ...]


def _projection(frame):
    """Compose output pixel centers back to normalized source edge coordinates."""
    inverse = np.eye(3)
    clips = []
    height, width = frame.shape[:2]
    for step in _processing_chain(frame):
        processor = step.processor
        previous_height, previous_width = step.source.shape[:2]
        if isinstance(processor, PerspectiveWarp):
            forward = np.asarray(processor.matrix, dtype=processor.matrix_dtype).reshape(3, 3)
            local = np.linalg.inv(forward.astype(np.float64, copy=False))
        elif isinstance(processor, partial) and processor.func is apply_alignment:
            local = processor.keywords['transform'].inverse_matrix
        elif isinstance(processor, partial) and processor.func is apply_translation:
            transform = processor.keywords['transform']
            local = _translation(-transform.dx, -transform.dy)
        elif isinstance(processor, partial) and processor.func is _crop_pixels:
            local = _translation(processor.keywords['x'], processor.keywords['y'])
        else:
            if step.shape[:2] != step.source.shape[:2]:
                raise ValueError('Mask projection requires a descriptor for changed frame geometry')
            continue
        inverse = local @ inverse
        height, width = previous_height, previous_width
        clips.append((inverse, width, height))
    normalize = np.array(((1. / width, 0., .5 / width),
                          (0., 1. / height, .5 / height), (0., 0., 1.)))
    source = normalize @ inverse
    return _Projection(source, np.linalg.inv(source), tuple(clips[:-1]))


def _project_bounds(forward, point, end, rx, ry, width, height):
    left = max(0., min(point[0], end[0]) - rx)
    right = min(1., max(point[0], end[0]) + rx)
    top = max(0., min(point[1], end[1]) - ry)
    bottom = min(1., max(point[1], end[1]) + ry)
    corners = forward @ ((left, right, right, left), (top, top, bottom, bottom), (1., 1., 1., 1.))
    # A pole through this box can project the brush in both directions.
    if corners[2].min() <= 0 <= corners[2].max():
        return 0, 0, width, height
    with np.errstate(over='ignore', invalid='ignore'):
        corners[:2] /= corners[2]
    if not np.isfinite(corners[:2]).all():
        return 0, 0, width, height
    return (max(0, math.floor(corners[0].min())), max(0, math.floor(corners[1].min())),
            min(width, math.ceil(corners[0].max()) + 1),
            min(height, math.ceil(corners[1].max()) + 1))


@dataclass(frozen=True)
class _Segment:
    frame_index: int
    erase: bool
    radius_x: float
    radius_y: float
    point: _Point
    end: _Point
    bounds: _Bounds
    strip: tuple[_Plane, _Plane, _Plane] | None


def _brush_strip(source, point, end, rx, ry):
    """Pull back a conservative capsule strip to output homogeneous coordinates."""
    nx, ny = point[1] - end[1], end[0] - point[0]
    length = math.hypot(nx, ny)
    nx, ny = nx / length, ny / length
    center = nx * point[0] + ny * point[1]
    extent = math.hypot(nx * rx, ny * ry) + 1e-12
    if not math.isfinite(extent) or extent >= abs(nx) + abs(ny):
        return None
    lower = (nx, ny, extent - center) @ source
    upper = (-nx, -ny, extent + center) @ source
    return tuple(lower), tuple(upper), tuple(source[2])


def _segments(index, strokes, projection, width, height, should_cancel):
    for erase, rx, ry, points in strokes:
        # A single point is a dab. Every other point extends the same stroke.
        point = points[0]
        for n in range(max(1, len(points) - 1)):
            _check_cancel(should_cancel)
            end = points[min(n + 1, len(points) - 1)]
            bounds = _project_bounds(projection.forward, point, end, rx, ry, width, height)
            span_x, span_y = bounds[2] - bounds[0], bounds[3] - bounds[1]
            if span_x > 0 and span_y > 0:
                strip = None
                if min(span_x, span_y) > _TILE_EDGE and point != end:
                    strip = _brush_strip(projection.source, point, end, rx, ry)
                yield _Segment(index, erase, rx, ry, point, end, bounds, strip)
            point = end


def _intersect(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _tile_split(segments, axis, low, high):
    middle = (low + high) // 2
    # Prefer a nearby gap so a small brush that crosses the midpoint stays whole.
    if not any(job.bounds[axis] < middle < job.bounds[axis + 2] for job in segments):
        return middle
    margin = (high - low) // 4
    first, last = low + margin, high - margin
    covered = first
    nearest = None
    intervals = sorted((job.bounds[axis], job.bounds[axis + 2]) for job in segments)
    for start, end in intervals:
        if covered <= start and covered <= last:
            candidate = min(max(middle, covered), start, last)
            if nearest is None or abs(candidate - middle) < abs(nearest - middle):
                nearest = candidate
        covered = max(covered, end)
        if covered > last:
            break
    if covered <= last:
        candidate = max(middle, covered)
        if nearest is None or abs(candidate - middle) < abs(nearest - middle):
            nearest = candidate
    return middle if nearest is None else nearest


def _plane_extreme(plane, box, sign):
    a, b, c = plane
    left, top, right, bottom = box
    x = right - 1 if a * sign > 0 else left
    y = bottom - 1 if b * sign > 0 else top
    return sign * (a * x + b * y + c)


def _may_touch(segment, box):
    if segment.strip is None:
        return True
    lower, upper, denominator = segment.strip
    # At a sign change the strip inequalities cannot cull this box safely.
    if _plane_extreme(denominator, box, -1) < -1e-12:
        sign = 1
    elif _plane_extreme(denominator, box, 1) < -1e-12:
        sign = -1
    else:
        return True
    return (_plane_extreme(lower, box, sign) >= 0 and
            _plane_extreme(upper, box, sign) >= 0)


def _tiles(segments, clip, should_cancel):
    _check_cancel(should_cancel)
    if not segments:
        return
    footprint = (min(job.bounds[0] for job in segments), min(job.bounds[1] for job in segments),
                 max(job.bounds[2] for job in segments), max(job.bounds[3] for job in segments))
    box = _intersect(footprint, clip)
    width, height = box[2] - box[0], box[3] - box[1]
    if max(width, height) <= _TILE_EDGE:
        yield box, segments
        return
    axis = int(height > width)
    split = _tile_split(segments, axis, box[axis], box[axis + 2])
    before, after = list(box), list(box)
    before[axis + 2], after[axis] = split, split
    yield from _tiles([job for job in segments if job.bounds[axis] < split and _may_touch(job, before)],
                      before, should_cancel)
    yield from _tiles([job for job in segments if job.bounds[axis + 2] > split and _may_touch(job, after)],
                      after, should_cancel)


def _coordinates(matrix, x, y, shape):
    def row(values):
        a, b, c = values
        return ((a * x if a else 0.) + (b * y if b else 0.)) + c

    u, v, w = (row(values) for values in matrix)
    if np.ndim(w) or w != 1.:
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            u, v = u / w, v / w
    return np.broadcast_to(u, shape), np.broadcast_to(v, shape)


def _sample_grid(source, clips, box):
    left, top, right, bottom = box
    shape = bottom - top, right - left
    x, y = np.arange(left, right)[None, :], np.arange(top, bottom)[:, None]
    u, v = _coordinates(source, x, y, shape)
    valid = (u >= 0.) & (v >= 0.) & (u <= 1.) & (v <= 1.)
    for matrix, width, height in clips:
        cx, cy = _coordinates(matrix, x, y, shape)
        valid &= (cx >= -.5) & (cy >= -.5) & (cx <= width - .5) & (cy <= height - .5)
    return u, v, valid


def _stroke_pixels(segment, x, y):
    px, py = segment.point
    dx, dy = segment.end[0] - px, segment.end[1] - py
    rx, ry = segment.radius_x, segment.radius_y
    # Work in ellipse units up to an overall scale. Using the smaller radius
    # as that scale avoids overflowing the projection for a small brush.
    radius = min(rx, ry)
    sx, sy = radius / rx, radius / ry
    ux, uy = dx * sx, dy * sy
    length = math.hypot(ux, uy)
    x, y = x - px, y - py
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        if length:
            along = x * (sx * (ux / length)) + y * (sy * (uy / length))
            fraction = np.clip(along, 0., length) / length
            x -= fraction * dx
            y -= fraction * dy
        return np.hypot(x / rx, y / ry) <= 1.


def _frame_mask(segments, projection, box, should_cancel):
    u, v, valid = _sample_grid(projection.source, projection.clips, box)
    painted = np.zeros(valid.shape, dtype=bool)
    for segment in segments:
        _check_cancel(should_cancel)
        x0, y0, x1, y1 = _intersect(segment.bounds, box)
        window = np.s_[y0 - box[1]:y1 - box[1], x0 - box[0]:x1 - box[0]]
        pixels = _stroke_pixels(segment, u[window], v[window])
        pixels &= valid[window]
        painted[window][pixels] = not segment.erase
    return painted


def _add_labels(labels, painted, frame_index, history, population):
    selected = labels[painted]
    counts = np.bincount(selected, minlength=len(history))
    remap = None
    for label in np.flatnonzero(counts):
        count = counts[label]
        excluded = frame_index, history[label]
        if count == population[label]:
            history[label] = excluded
        else:
            if remap is None:
                remap = np.arange(len(history), dtype=labels.dtype)
            remap[label] = len(history)
            history.append(excluded)
            population.append(count)
            population[label] -= count
    if remap is not None:
        labels[painted] = remap[selected]


def _pixel_regions(x, y, excluded, left, top, budget):
    x0, x1 = int(x.min()), int(x.max()) + 1
    y0, y1 = int(y.min()), int(y.max()) + 1
    width, height = x1 - x0, y1 - y0
    # Split scattered combinations only when keeping their rectangles would
    # inflate the combined mask area for this tile.
    if width * height > max(budget, 8 * x.size):
        first = x < (x0 + x1) // 2 if width >= height else y < (y0 + y1) // 2
        yield from _pixel_regions(x[first], y[first], excluded, left, top, budget)
        yield from _pixel_regions(x[~first], y[~first], excluded, left, top, budget)
    else:
        pixels = np.zeros((height, width), dtype=bool)
        pixels[y - y0, x - x0] = True
        yield MaskRegion((left + x0, top + y0, width, height), excluded, pixels)


def _tile_regions(box, segments, projections, should_cancel):
    left, top, right, bottom = box
    labels = np.zeros((bottom - top, right - left), dtype=np.int32)
    history = [None]
    population = [labels.size]
    for frame_index, commands in segments:
        _check_cancel(should_cancel)
        painted = _frame_mask(commands, projections[frame_index], box, should_cancel)
        if painted.any():
            _add_labels(labels, painted, frame_index, history, population)
    groups = len(history) - (history[0] is None)
    if not groups:
        return
    budget = max(_TILE_EDGE, 2 * labels.size // groups)
    # The empty group can acquire an exclusion if a brush covers it entirely.
    occupied = np.flatnonzero(labels) if history[0] is None else np.arange(labels.size)
    order = np.argsort(labels.ravel()[occupied], kind='stable')
    ordered = occupied[order]
    start = 0
    for label, group in enumerate(history):
        _check_cancel(should_cancel)
        if group is None:
            continue
        indices = ordered[start:start + population[label]]
        start += population[label]
        excluded = []
        while group is not None:
            index, group = group
            excluded.append(index)
        y, x = np.divmod(indices, labels.shape[1])
        yield from _pixel_regions(x, y, tuple(reversed(excluded)), left, top, budget)


def mask_regions(frames, strokes_by_index, should_cancel=None):
    """Return disjoint true pixels with their complete frame exclusions.

    The input frames describe the final alignment and ROI grid in fusion order.
    Rectangles are tight around their true pixels and may overlap each other.
    No source pixels are resolved while projecting a mask.
    """
    _check_cancel(should_cancel)
    if len(frames) == 0 or not strokes_by_index:
        return ()
    height, width = frames[0].shape[:2]
    if height == 0 or width == 0:
        return ()
    indexed = strokes_by_index.items() if isinstance(strokes_by_index, Mapping) else enumerate(strokes_by_index)
    projections = {}
    segments = []
    for index, strokes in sorted(indexed):
        _check_cancel(should_cancel)
        if not strokes:
            continue
        if not 0 <= index < len(frames):
            raise ValueError('Mask stroke frame index is out of range')
        frame = frames[index]
        if frame.shape[:2] != (height, width):
            raise ValueError('Mask projection requires a common fusion grid')
        projection = _projection(frame)
        projections[index] = projection
        segments.extend(_segments(index, strokes, projection, width, height, should_cancel))
    regions = []
    for box, commands in _tiles(segments, (0, 0, width, height), should_cancel):
        regions.extend(_tile_regions(box, groupby(commands, attrgetter('frame_index')),
                                     projections, should_cancel))
    _check_cancel(should_cancel)
    return tuple(regions)
