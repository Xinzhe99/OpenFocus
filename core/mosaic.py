"""Bounded microscope and camera mosaics with captured global render plans."""
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import wraps
from itertools import combinations
import math

import cv2
import numpy as np

from core.frame_storage import create_frame, frame_region, require_disk_space, storage_directory
from core.mosaic_blend import blend_tiles, expanded_tile
from core.mosaic_control import MosaicControlPoint, measure_control_points, optimize_control_points
from core.mosaic_hdr import HDRSpec, fit_response, merge_hdr_tile
from core.mosaic_photo import (PhotoObservation, PhotometricSpec, apply_photometric_tile, convert_icc_tile,
                                linear_to_srgb, resolve_icc_policy, solve_photometric)
from core.mosaic_projection import (CameraSpec, PairObservation, ProjectionSpec, camera_rays, distort_points,
                                     fit_cameras, project, rotation_matrix, seed_cameras, source_coordinates,
                                     undistort_points)
from core.mosaic_seam import LowSample, SeamSpec, _LABEL_BLOCK_PIXELS, _label_blocks, build_labels, label_weight
from core.resource_policy import require_memory
from utils.image_utils import thumbnail_bgr

@dataclass(frozen=True)
class MosaicFrame:
    name: str
    image: np.ndarray
    preview: np.ndarray
    source_path: str = ''
    mask: object = None
    icc_profile: bytes = b''
    exif: bytes = b''
    exposure_time: object = None
    bracket_id: object = None

    def __post_init__(self):
        if self.mask is not None:
            mask = np.asarray(self.mask)
            _require(mask.shape == self.image.shape[:2] and mask.dtype in (
                np.dtype('bool'), np.dtype('uint8'), np.dtype('uint16')),
                'Source mask must be bool, uint8 or uint16 at native size')
            view = mask.view()
            view.flags.writeable = False
            object.__setattr__(self, 'mask', view)
        _set_attrs(self, icc_profile=bytes(self.icc_profile or b''), exif=bytes(self.exif or b''))
        if self.exposure_time is not None:
            value = float(self.exposure_time)
            _require(math.isfinite(value) and value > 0, 'Exposure time must be positive seconds')
            object.__setattr__(self, 'exposure_time', value)
        if self.bracket_id is not None:
            hash(self.bracket_id)

@dataclass(frozen=True)
class MosaicAlignment:
    transforms: tuple
    connected: tuple
    matches: tuple
    control_points: tuple = ()
    qa: object = None
    cameras: tuple = ()

@dataclass(frozen=True)
class _ControlPoints:
    source: np.ndarray
    target: np.ndarray

def _project(matrix, points):
    return points @ matrix[:2, :2].T + matrix[:2, 2]

def _cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()

def _report(progress, done, total):
    if progress is not None:
        progress(done, total)

def _require(cond, message):
    if not cond:
        raise ValueError(message)

def _set_attrs(obj, **attrs):
    for key, val in attrs.items():
        object.__setattr__(obj, key, val)

def _translation(x, y=0.0):
    m = np.eye(3, dtype=np.float64)
    m[:2, 2] = (x, y)
    return m

def _translate_interrupts(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except InterruptedError as exc:
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled() from exc
    return wrapper

def make_frame(name, image, source_path='', preview_size=1400, *, mask=None,
               icc_profile=b'', exif=b'', exposure_time=None, bracket_id=None):
    """Prepare one thumbnail without converting an entire 16-bit image."""
    _require(image is not None and image.dtype in (np.uint8, np.uint16), 'Mosaic images must contain 8-bit or 16-bit pixels')
    _require(image.ndim in (2, 3) and (image.ndim != 3 or image.shape[2] in (1, 3, 4)),
             'Mosaic images must be grayscale, BGR or BGRA')
    _require(min(image.shape[:2]) >= 1, 'Mosaic images cannot be empty')
    with frame_region(image) as pixels:
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            h, w = pixels.shape[:2]
            scale = min(1.0, preview_size / max(h, w))
            small = cv2.resize(pixels, (max(1, round(w * scale)), max(1, round(h * scale))),
                               interpolation=cv2.INTER_AREA) if scale < 1 else pixels
            preview = thumbnail_bgr(small, preview_size)
        else:
            preview = thumbnail_bgr(pixels, preview_size)
        preview = np.array(preview, copy=True)
    return MosaicFrame(str(name), image, preview, str(source_path), mask,
                       icc_profile, exif, exposure_time, bracket_id)

def initial_transforms(frames):
    """Place images in input order with room to drag or auto-align them."""
    x, result = 0.0, []
    for frame in frames:
        result.append(_translation(x))
        x += frame.image.shape[1] * 0.8
    return result

def grid_transforms(frames, rows, cols, *, order='byrow',
                    direction='unidirectional', start_corner='topleft', overlap_pct=20):
    """Place capture-order frames in a declared grid without decoding pixels."""
    _require(rows >= 1 and cols >= 1 and rows * cols == len(frames), 'The grid must contain exactly one cell per image')
    _require(order in ('byrow', 'bycolumn'), 'Invalid capture order')
    _require(direction in ('unidirectional', 'zigzag'), 'Invalid capture direction')
    _require(start_corner in ('topleft', 'topright', 'bottomleft', 'bottomright'), 'Invalid start corner')
    _require(math.isfinite(overlap_pct) and 0 <= overlap_pct < 100, 'Overlap must be between 0 and 100 percent')
    row_order, col_order = list(range(rows)), list(range(cols))
    if start_corner.startswith('bottom'):
        row_order.reverse()
    if start_corner.endswith('right'):
        col_order.reverse()
    cells, (major, minor) = [], (row_order, col_order) if order == 'byrow' else (col_order, row_order)
    for index, outer in enumerate(major):
        inner = minor[::-1] if direction == 'zigzag' and index % 2 else minor
        cells.extend((outer, v) if order == 'byrow' else (v, outer) for v in inner)
    widths, heights = [0] * cols, [0] * rows
    for frame, (row, col) in zip(frames, cells):
        widths[col], heights[row] = max(widths[col], frame.image.shape[1]), max(heights[row], frame.image.shape[0])
    spacing = 1 - overlap_pct / 100
    xs, ys = np.cumsum([0] + widths[:-1]) * spacing, np.cumsum([0] + heights[:-1]) * spacing
    return [_translation(xs[col], ys[row]) for row, col in cells]

def _features(frame, detector):
    gray = cv2.cvtColor(frame.preview, cv2.COLOR_BGR2GRAY)
    valid = None
    alpha = frame.image[:, :, 3] if frame.image.ndim == 3 and frame.image.shape[2] == 4 else None
    for source in (frame.mask, alpha):
        if source is None:
            continue
        sy, sx = max(1, source.shape[0] // gray.shape[0]), max(1, source.shape[1] // gray.shape[1])
        small = cv2.resize((source[::sy, ::sx] > 0).astype(np.uint8), (gray.shape[1], gray.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        valid = small if valid is None else valid & small
    keypoints, descriptors = detector.detectAndCompute(gray, None if valid is None else valid * 255)
    if descriptors is None or len(keypoints) < 6:
        return None
    scale = np.array([frame.image.shape[1] / gray.shape[1], frame.image.shape[0] / gray.shape[0]], dtype=np.float64)
    return np.array([item.pt for item in keypoints], dtype=np.float64) * scale, descriptors, float(max(scale))

def _pair_match(first, second, first_features, second_features, cameras=None):
    if first_features is None or second_features is None:
        return None
    (points_a, descriptors_a, scale_a), (points_b, descriptors_b, scale_b) = first_features, second_features
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = [p[0] for p in matcher.knnMatch(descriptors_b, descriptors_a, k=2)
               if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(forward) < 12:
        return None
    candidates = sorted({m.trainIdx for m in forward})
    reciprocal = {candidates[p[0].queryIdx]: p[0].trainIdx
                  for p in matcher.knnMatch(descriptors_a[candidates], descriptors_b, k=2)
                  if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
    if len(good := [m for m in forward if reciprocal.get(m.trainIdx) == m.queryIdx]) < 12:
        return None
    source = np.float64([points_b[item.queryIdx] for item in good])
    target = np.float64([points_a[item.trainIdx] for item in good])
    threshold = max(2.0, 2.0 * max(scale_a, scale_b))
    if cameras is None:
        affine, mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=threshold,
                                                  maxIters=6000, confidence=0.999, refineIters=20)
        if affine is None or mask is None or not 0.5 <= math.hypot(float(affine[0, 0]), float(affine[1, 0])) <= 2.0:
            return None
    else:
        ax, ay, av = undistort_points(target[:, 0], target[:, 1], cameras[0])
        bx, by, bv = undistort_points(source[:, 0], source[:, 1], cameras[1])
        valid = av & bv
        source, target = source[valid], target[valid]
        if len(source) < 12:
            return None
        transform, mask = cv2.findHomography(np.column_stack((bx[valid], by[valid])),
                                             np.column_stack((ax[valid], ay[valid])),
                                             cv2.RANSAC, threshold, maxIters=6000, confidence=0.999)
        if transform is None or mask is None or not np.isfinite(transform).all():
            return None
    selected = mask.ravel().astype(bool)
    if selected.sum() < 12 or selected.mean() < 0.3:
        return None
    source, target = source[selected], target[selected]
    if any(np.any(np.ptp(pts, axis=0) < max(8.0, min(f.image.shape[:2]) * 0.02))
           for pts, f in ((source, second), (target, first))):
        return None
    if len(source) > 512:
        keep = np.lexsort((source[:, 0], source[:, 1]))[np.linspace(0, len(source) - 1, 512, dtype=int)]
        source, target = source[keep], target[keep]
    return _ControlPoints(source, target)

def observations_from_control_points(control_points, frame_count):
    """Collect enabled native CPs into supported, weighted camera pairs."""
    pairs = {}
    for point in control_points:
        _require(max(point.frame_a, point.frame_b) < frame_count, 'Control point references an absent source')
        if not point.enabled:
            continue
        i, j = sorted((point.frame_a, point.frame_b))
        a, b = (point.point_a, point.point_b) if i == point.frame_a else (point.point_b, point.point_a)
        pairs.setdefault((i, j), []).append((a, b, point.weight))
    result = []
    for (i, j), rows in sorted(pairs.items()):
        if len(rows) < 4:
            continue
        a, b = np.asarray([r[0] for r in rows], np.float64), np.asarray([r[1] for r in rows], np.float64)
        if any((s := np.linalg.svd(p - p.mean(axis=0), compute_uv=False))[1] <= max(1e-12, s[0] * 1e-4)
               for p in (a, b)):
            continue
        result.append(PairObservation(i, j, a, b, np.asarray([r[2] for r in rows])))
    return tuple(result)

def measure_camera_control_points(cameras, points, should_cancel=None):
    measured = []
    for point in points:
        _cancel(should_cancel)
        a, b = cameras[point.frame_a], cameras[point.frame_b]
        ax, ay, valid_a = undistort_points(*point.point_a, a, cancel=should_cancel)
        ray, valid_b = camera_rays(*point.point_b, b, cancel=should_cancel)
        local = ray @ rotation_matrix(a)
        _require(bool(valid_a & valid_b) and local[2] > 1e-9, 'Control point does not project into its paired camera')
        bx, by = local[0] / local[2] * a.focal + a.center[0], local[1] / local[2] * a.focal + a.center[1]
        measured.append(replace(point, point_a=(float(ax), float(ay)), point_b=(float(bx), float(by))))
    return measure_control_points([np.eye(3) for _ in cameras], measured, should_cancel=should_cancel)

def _camera_components(count, observations):
    neighbors = [set() for _ in range(count)]
    for obs in observations:
        neighbors[obs.i].add(obs.j)
        neighbors[obs.j].add(obs.i)
    seen = set()
    for root in range(count):
        if root in seen:
            continue
        nodes = [root]
        seen.add(root)
        for node in nodes:
            for other in sorted(neighbors[node]):
                if other not in seen:
                    seen.add(other)
                    nodes.append(other)
        yield nodes

def _fit_camera_points(cameras, points, optimize_fov, should_cancel):
    observations, fitted = observations_from_control_points(points, len(cameras)), list(cameras)
    for nodes in _camera_components(len(cameras), observations):
        if len(nodes) == 1:
            continue
        slots, local_points, homographies = {n: idx for idx, n in enumerate(nodes)}, [], []
        for obs in observations:
            if obs.i not in slots:
                continue
            i, j = slots[obs.i], slots[obs.j]
            local_points.append(PairObservation(i, j, obs.points_i, obs.points_j, obs.weights))
            ideal = []
            for index, values in ((obs.i, obs.points_i), (obs.j, obs.points_j)):
                xx, yy, valid = undistort_points(values[:, 0], values[:, 1], cameras[index], cancel=should_cancel)
                _require(valid.all(), 'Control point is outside a usable lens branch')
                ideal.append(np.column_stack((xx, yy)))
            matrix, _ = cv2.findHomography(ideal[1], ideal[0], cv2.RANSAC, 2.0, maxIters=6000, confidence=0.999)
            if matrix is not None and np.isfinite(matrix).all():
                homographies.append((i, j, matrix))
        local_cameras, reached = tuple(cameras[node] for node in nodes), {0}
        for _ in nodes:
            for i, j, _ in homographies:
                if i in reached or j in reached:
                    reached.update((i, j))
        if len(reached) == len(nodes):
            local_cameras = seed_cameras(local_cameras, homographies, cancel=should_cancel)
        fit = fit_cameras(local_cameras, local_points, optimize_fov=bool(optimize_fov), cancel=should_cancel)
        for node, camera in zip(nodes, fit.cameras):
            fitted[node] = camera
    return tuple(fitted), measure_camera_control_points(tuple(fitted), points, should_cancel)

def _overlapping_pairs(frames, transforms, should_cancel):
    boxes = tuple(_bounds(frame, matrix) for frame, matrix in zip(frames, transforms))
    major = max(range(2), key=lambda ax: (max(b[ax + 2] for b in boxes) - min(b[ax] for b in boxes))
                / max(1, max(b[ax + 2] - b[ax] for b in boxes)))
    minor, active, pairs = 1 - major, [], []
    for index in sorted(range(len(boxes)), key=lambda i: boxes[i][major]):
        _cancel(should_cancel)
        current = boxes[index]
        active = [other for other in active if boxes[other][major + 2] > current[major]]
        pairs.extend(tuple(sorted((index, other))) for other in active
                     if boxes[other][minor] < current[minor + 2] and boxes[other][minor + 2] > current[minor])
        active.append(index)
    return boxes, pairs

def _overlapping_camera_pairs(cameras, should_cancel):
    directions, radii = [], []
    for camera in cameras:
        cx, cy = camera.center
        ux, uy, valid = undistort_points(camera.width - 1 if camera.lens.shift_x <= 0 else 0,
                                         camera.height - 1 if camera.lens.shift_y <= 0 else 0,
                                         camera, cancel=should_cancel)
        if not valid:
            return None
        directions.append(rotation_matrix(camera)[:, 2])
        radii.append(math.atan2(math.hypot(float(ux) - cx, float(uy) - cy), camera.focal))
    if len(directions) < 2:
        return []
    dirs = np.asarray(directions, dtype=np.float64)
    dots = dirs @ dirs.T
    rad_arr = np.asarray(radii, dtype=np.float64)
    pairs = []
    for i, radius in enumerate(radii):
        _cancel(should_cancel)
        thresh = np.cos(radius + rad_arr) - 1e-10
        for j in np.flatnonzero(dots[i] >= thresh):
            j_int = int(j)
            if (radii[j_int], j_int) < (radius, i):
                pairs.append((min(i, j_int), max(i, j_int)))
    return pairs

def _features_near_box(features, positions, box, tolerance):
    if features is None:
        return None
    points, descriptors, scale = features
    x, y = positions.T
    inside = (x >= box[0] - tolerance) & (x < box[2] + tolerance) & (y >= box[1] - tolerance) & (y < box[3] + tolerance)
    if (count := np.count_nonzero(inside)) == len(points):
        return features
    return (points[inside], descriptors[inside], scale) if count >= 12 else None

def _extract_candidate_matches(frames, original, boxes, calibrated, cameras, features, world, points, progress, total, done, should_cancel, pairs):
    for i, j in pairs:
        _cancel(should_cancel)
        first, second = features[i], features[j]
        if calibrated:
            tolerance = max(16.0, .10 * min(*frames[i].image.shape[:2], *frames[j].image.shape[:2]))
            first = _features_near_box(first, world.get(i), boxes[j], tolerance)
            second = _features_near_box(second, world.get(j), boxes[i], tolerance)
        match = _pair_match(frames[i], frames[j], first, second, (cameras[i], cameras[j]) if cameras else None)
        if match is not None and calibrated:
            close = np.linalg.norm(_project(original[i], match.target) - _project(original[j], match.source), axis=1) <= tolerance
            if (accepted := np.count_nonzero(close)) < 12:
                match = None
            elif accepted < len(close):
                match = _ControlPoints(match.source[close], match.target[close])
        if match is not None:
            points.extend(MosaicControlPoint(i, j, tuple(a), tuple(b), source='auto', weight=1.0)
                          for a, b in zip(match.target, match.source))
        _report(progress, done := done + 1, total)
    return done

@_translate_interrupts
def auto_align(frames, transforms=None, should_cancel=None, progress=None, *,
               control_points=(), cameras=(), optimize_fov=False,
               detect_features=True, overlap_only=False, use_placements=True):
    """Detect CPs, or fit exactly the edited records without resurrecting them."""
    if not (frames := tuple(frames)):
        return MosaicAlignment((), (), ())
    original = tuple(np.array(m, np.float64, copy=True)
                     for m in (transforms if transforms is not None else initial_transforms(frames)))
    _require(len(original) == len(frames), 'Each mosaic image needs one placement')
    cameras = tuple(cameras)
    _require(not cameras or len(cameras) == len(frames), 'Each panorama image needs one camera')
    points = [p for p in control_points if not detect_features or p.source != 'auto']
    if detect_features:
        count, largest_preview = len(frames), max(f.preview.shape[0] * f.preview.shape[1] for f in frames)
        calibrated, all_pair_count, candidates, boxes = overlap_only and not cameras, count * (count - 1) // 2, None, ()
        if calibrated or (use_placements and transforms is not None and not cameras):
            boxes, candidates = _overlapping_pairs(frames, original, should_cancel)
        elif use_placements and cameras and any((c.yaw, c.pitch) != (cameras[0].yaw, cameras[0].pitch) for c in cameras):
            candidates = _overlapping_camera_pairs(cameras, should_cancel)
        if placed := candidates is not None:
            if not calibrated:
                candidates.sort()
            pair_count = len(candidates)
        else:
            candidates, pair_count = combinations(range(count), 2), all_pair_count
        feature_indices = sorted({i for p in candidates for i in p}) if calibrated else range(count)
        feature_limit = min(12000, max(500, largest_preview // 16)) if calibrated else 12000
        feature_count = len(feature_indices)
        require_memory(feature_count * (feature_limit * 520) + pair_count * 512 * 512
                       + (largest_preview * 128 if feature_count else 0))
        detector = cv2.SIFT_create(nfeatures=feature_limit, contrastThreshold=0.008)
        features, total, done, world = {}, feature_count + pair_count + 1, 0, {}
        _report(progress, 0, total)
        for index in feature_indices:
            _cancel(should_cancel)
            features[index] = _features(frames[index], detector)
            if calibrated and features[index] is not None:
                world[index] = _project(original[index], features[index][0])
            _report(progress, done := done + 1, total)
        manual_count = len(points)
        done = _extract_candidate_matches(frames, original, boxes, calibrated, cameras, features, world,
                                          points, progress, total, done, should_cancel, candidates)
        if placed and not calibrated and pair_count < all_pair_count:
            connected = (len(next(_camera_components(count, observations_from_control_points(points, count)))) == count
                         if cameras else all(measure_control_points(original, points, should_cancel=should_cancel).connected))
            if not connected:
                require_memory((remaining := all_pair_count - pair_count) * 512 * 512)
                _report(progress, done, total := total + remaining)
                tried = set(candidates)
                done = _extract_candidate_matches(
                    frames, original, boxes, calibrated, cameras, features, world, points, progress, total, done,
                    should_cancel, (pair for pair in combinations(range(count), 2) if pair not in tried))
                points[manual_count:] = sorted(points[manual_count:], key=lambda p: (p.frame_a, p.frame_b))
    else:
        _report(progress, 0, total := 1)
    if cameras:
        fitted_cameras, qa = _fit_camera_points(cameras, points, optimize_fov, should_cancel)
        result = tuple(np.frombuffer(m.tobytes(), np.float64).reshape(3, 3) for m in original)
    else:
        fit = optimize_control_points(original, points,
                                      dimensions=tuple((f.image.shape[1], f.image.shape[0]) for f in frames),
                                      should_cancel=should_cancel)
        result, qa, fitted_cameras = fit.transforms, fit.qa, ()
    _cancel(should_cancel)
    _report(progress, total, total)
    matches = tuple((p.frame_a, p.frame_b, p.count, p.median) for p in qa.pairs)
    return MosaicAlignment(result, qa.connected, matches, tuple(points), qa, fitted_cameras)

def _bounds(frame, transform):
    height, width = frame.image.shape[:2]
    projected = transform @ np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]], dtype=np.float64).T
    _require(np.all(np.isfinite(projected)) and np.allclose(projected[2], 1), 'Invalid mosaic placement')
    return (float(projected[0].min()), float(projected[1].min()),
            float(projected[0].max()), float(projected[1].max()))

def canvas_bounds(frames, transforms):
    _require(frames and len(frames) == len(transforms), 'Each mosaic image needs one placement')
    bounds = [_bounds(frame, matrix) for frame, matrix in zip(frames, transforms)]
    left, top = math.floor(min(b[0] for b in bounds)), math.floor(min(b[1] for b in bounds))
    right, bottom = math.ceil(max(b[2] for b in bounds)), math.ceil(max(b[3] for b in bounds))
    _require(right > left and bottom > top, 'Mosaic canvas is empty')
    return left, top, right, bottom

@dataclass(frozen=True)
class BlendSpec:
    mode: str = 'multiband'
    levels: int = 5

    def __post_init__(self):
        _require(self.mode in ('multiband', 'feather', 'hard'), 'Unknown mosaic blend mode')
        _require(isinstance(self.levels, int) and 1 <= self.levels <= 7, 'Mosaic pyramid levels must be between one and seven')

@dataclass(frozen=True)
class OutputSpec:
    dtype: object = None
    icc_policy: str = 'auto'
    preserve_exif: bool = True
    scale: float = 1.0
    crop: tuple = (0.0, 0.0, 1.0, 1.0)
    alpha: str = 'auto'
    canvas_bounds: tuple = ()

    def __post_init__(self):
        if self.dtype is not None:
            _require((dtype := np.dtype(self.dtype)) in (np.dtype('uint8'), np.dtype('uint16')),
                     'Mosaic output must be uint8 or uint16')
            object.__setattr__(self, 'dtype', dtype)
        _require(self.icc_policy in ('auto', 'srgb', 'keep_first', 'drop'), 'Unknown mosaic ICC policy')
        _require(math.isfinite(self.scale) and 0.01 <= self.scale <= 10, 'Mosaic output scale must lie between 0.01 and 10')
        crop = tuple(float(v) for v in self.crop)
        _require(len(crop) == 4 and all(map(math.isfinite, crop)) and 0 <= crop[0] < crop[2] <= 1
                 and 0 <= crop[1] < crop[3] <= 1, 'Mosaic crop must be a normalized nonempty rectangle')
        _require(self.alpha in ('auto', 'on', 'off'), 'Unknown mosaic transparency policy')
        _set_attrs(self, crop=crop)
        if self.canvas_bounds:
            bounds = tuple(float(v) for v in self.canvas_bounds)
            _require(len(bounds) == 4 and all(map(math.isfinite, bounds)) and bounds[0] < bounds[2]
                     and bounds[1] < bounds[3], 'Mosaic canvas bounds must be finite and nonempty')
            _set_attrs(self, canvas_bounds=bounds)

@dataclass(frozen=True)
class RenderSpec:
    seam: SeamSpec = field(default_factory=SeamSpec)
    blend: BlendSpec = field(default_factory=BlendSpec)
    photometric: PhotometricSpec = field(default_factory=PhotometricSpec)
    output: OutputSpec = field(default_factory=OutputSpec)
    tile_size: int = 512
    halo: object = None
    projection: object = None
    cameras: tuple = ()
    hdr: HDRSpec = field(default_factory=HDRSpec)
    bracket_size: int = 1
    bracket_groups: tuple = ()

    def __post_init__(self):
        _require(isinstance(self.tile_size, int) and 32 <= self.tile_size <= 1024, 'Mosaic tile size must be between 32 and 1024')
        _require(self.halo is None or (isinstance(self.halo, int) and self.halo >= 0), 'Mosaic halo must be a nonnegative integer')
        if self.projection is not None and not isinstance(self.projection, ProjectionSpec):
            raise TypeError('Expected a supported ProjectionSpec')
        _set_attrs(self, cameras=tuple(self.cameras), bracket_groups=tuple(tuple(g) for g in self.bracket_groups))
        _require(not (self.projection is None and self.cameras), 'Camera models require panorama projection mode')
        _require(isinstance(self.bracket_size, int) and self.bracket_size >= 1, 'HDR bracket size must be positive')
        if self.hdr.mode != 'off':
            _require(not self.photometric.linear, 'HDR expects encoded input; disable linear-light blending')
            _require(not (self.hdr.mode == 'debevec' and self.photometric.mode != 'off'),
                     'Calibrated HDR requires exposure compensation to be off')
            _require(self.hdr.levels <= 7, 'HDR pyramid levels must not exceed seven')

@dataclass(frozen=True)
class MosaicPlan:
    frames: tuple
    transforms: tuple
    spec: RenderSpec
    origin: tuple
    size: tuple
    boxes: tuple
    labels: np.ndarray
    low_samples: tuple
    photometric: object
    icc: object
    dtype: np.dtype
    has_alpha: bool
    exif: bytes
    projection: object
    groups: tuple
    response: object
    directory: str
    control_points: tuple = ()
    qa: object = None

    @property
    def icc_profile(self):
        return self.icc.output_profile

def _immutable_transform(matrix):
    value = np.array(matrix, dtype=np.float64, copy=True)
    _require(value.shape == (3, 3) and np.isfinite(value).all() and np.array_equal(value[2], (0, 0, 1))
             and abs(np.linalg.det(value[:2, :2])) >= 1e-12,
             'Mosaic placements must be finite nonsingular affine matrices')
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(3, 3)

def _camera_box(camera, projection, cancel):
    count = 257
    xs, ys = np.linspace(0, camera.width - 1, count), np.linspace(0, camera.height - 1, count)
    x = np.concatenate((xs, xs, np.zeros(count), np.full(count, camera.width - 1)))
    y = np.concatenate((np.zeros(count), np.full(count, camera.height - 1), ys, ys))
    rays, visible = camera_rays(x, y, camera, cancel=cancel)
    _require(not (projection.kind == 'rectilinear' and np.any(rays[visible, 2] <= 1e-6)),
             'Rectilinear panorama crosses its horizon; choose another projection')
    px, py, projected = project(rays, projection, cancel=cancel)
    _require(np.any(valid := visible & projected), 'A source camera lies outside the selected projection')
    bounds = [float(px[valid].min()), float(py[valid].min()), float(px[valid].max() + 1), float(py[valid].max() + 1)]
    if projection.kind in ('cylindrical', 'equirectangular'):
        rotation = rotation_matrix(camera)
        for sign in (-1, 1):
            local = np.array([0., float(sign), 0.]) @ rotation
            if local[2] <= 1e-12:
                continue
            sx, sy, usable = distort_points(local[0] / local[2] * camera.focal + camera.center[0],
                                            local[1] / local[2] * camera.focal + camera.center[1], camera, cancel=cancel)
            if not bool(usable) or not (0 <= sx <= camera.width - 1 and 0 <= sy <= camera.height - 1):
                continue
            _require(projection.kind != 'cylindrical', 'Cylindrical panorama contains a pole; use equirectangular projection')
            bounds[0] = min(bounds[0], projection.center_x - math.pi * projection.focal)
            bounds[2] = max(bounds[2], projection.center_x + math.pi * projection.focal + 1)
            pole_y = projection.center_y + sign * math.pi / 2 * projection.focal
            bounds[1 if sign < 0 else 3] = min(bounds[1], pole_y) if sign < 0 else max(bounds[3], pole_y + 1)
    return tuple(bounds)

def _geometry(frames, transforms, spec, cancel):
    _require(frames and len(frames) == len(transforms), 'Each mosaic source needs one placement')
    scaling = np.diag([spec.output.scale, spec.output.scale, 1.0])
    matrices = tuple(_immutable_transform(scaling @ np.asarray(m)) for m in transforms)
    if (projection := spec.projection) is None:
        boxes = tuple(_bounds(frame, matrix) for frame, matrix in zip(frames, matrices))
    else:
        _require(len(spec.cameras) == len(frames), 'Provide one camera per panorama source')
        for camera, frame in zip(spec.cameras, frames):
            _require(isinstance(camera, CameraSpec) and (camera.height, camera.width) == frame.image.shape[:2],
                     'Camera dimensions must match their source images')
        projection = replace(projection, focal=projection.focal * spec.output.scale,
                             center_x=projection.center_x * spec.output.scale,
                             center_y=projection.center_y * spec.output.scale)
        boxes = tuple(_camera_box(camera, projection, cancel) for camera in spec.cameras)
    boxes_for_extent = ((*boxes, tuple(v * spec.output.scale for v in spec.output.canvas_bounds))
                        if spec.output.canvas_bounds else boxes)
    left, top = (math.floor(min(b[axis] for b in boxes_for_extent)) for axis in (0, 1))
    right, bottom = (math.ceil(max(b[axis] for b in boxes_for_extent)) for axis in (2, 3))
    width, height, crop = right - left, bottom - top, spec.output.crop
    origin = (left + math.floor(crop[0] * width), top + math.floor(crop[1] * height))
    size = (left + math.ceil(crop[2] * width) - origin[0], top + math.ceil(crop[3] * height) - origin[1])
    _require(min(size) >= 1, 'Mosaic canvas is empty')
    return matrices, projection, boxes, origin, size

def _maps(frames, matrices, cameras, projection, index, xx, yy, cancel):
    if projection is None:
        inv = np.linalg.inv(matrices[index])
        mx, my = inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2], inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]
        sh, sw = frames[index].image.shape[:2]
        return mx, my, (mx >= 0) & (my >= 0) & (mx < sw) & (my < sh)
    return source_coordinates(xx, yy, cameras[index], projection, cancel=cancel)

def _native_masked_sample_kernel():
    try:
        from core._native import load_native
        module = load_native()
        return None if module is None else getattr(module, 'of_mosaic_masked_sample', None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _masked_sample(source, mask, mx, my, valid, cancel):
    sh, sw, maximum = *source.shape[:2], float(np.iinfo(source.dtype).max)
    if isinstance(valid, np.ndarray) and valid.dtype == np.bool_ and valid.ndim == 2 \
            and valid.flags.c_contiguous and isinstance(source, np.ndarray) \
            and source.dtype in (np.uint8, np.uint16) and source.ndim in (2, 3) \
            and (source.ndim == 2 or source.shape[2] in (1, 3, 4)) \
            and source.shape[0] > 0 and source.shape[1] > 0 and source.flags.c_contiguous \
            and isinstance(mx, np.ndarray) and isinstance(my, np.ndarray) \
            and mx.dtype == np.float64 and my.dtype == np.float64 \
            and mx.shape == my.shape == valid.shape and mx.ndim == 2 \
            and mx.flags.c_contiguous and my.flags.c_contiguous \
            and (mask is None or (isinstance(mask, np.ndarray)
                                  and mask.dtype in (np.bool_, np.uint8, np.uint16)
                                  and mask.shape == source.shape[:2] and mask.flags.c_contiguous)):
        if (native := _native_masked_sample_kernel()) is not None:
            _cancel(cancel)
            colors = np.empty((*valid.shape, 3), np.float32)
            opacity = np.empty(valid.shape, np.float32)
            if native(source, mask, mx, my, valid, colors, opacity, 0) == 0:
                _cancel(cancel)
                return colors, opacity
    fx, fy = np.rint(np.where(valid, mx, 0) * 32) / 32, np.rint(np.where(valid, my, 0) * 32) / 32
    bx, by = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    fx, fy = fx - bx, fy - by
    colors, opacity = np.zeros((*valid.shape, 3), np.float32), np.zeros(valid.shape, np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            _cancel(cancel)
            iy, ix = np.clip(by + dy, 0, sh - 1), np.clip(bx + dx, 0, sw - 1)
            sample = source[iy, ix]
            if sample.ndim == 2:
                sample = np.repeat(sample[:, :, None], 3, axis=2)
            elif sample.shape[2] == 1:
                sample = np.repeat(sample, 3, axis=2)
            alpha = (sample[:, :, 3].astype(np.float32) / maximum
                     if sample.shape[2] == 4 else np.ones(valid.shape, np.float32))
            if mask is not None:
                masked = mask[iy, ix].astype(np.float32)
                if mask.dtype != np.bool_:
                    masked /= float(np.iinfo(mask.dtype).max)
                alpha *= masked
            alpha *= ((fx if dx else 1 - fx) * (fy if dy else 1 - fy) * valid).astype(np.float32)
            colors += sample[:, :, :3] * alpha[:, :, None]
            opacity += alpha
    np.divide(colors, opacity[:, :, None], out=colors, where=opacity[:, :, None] > 0)
    return colors, opacity

def _sample(frames, matrices, cameras, projection, icc, dtype, index, xx, yy, photo, cancel):
    _cancel(cancel)
    frame = frames[index]
    image, (sh, sw) = frame.image, frame.image.shape[:2]
    mx, my, valid = _maps(frames, matrices, cameras, projection, index, xx, yy, cancel)
    shape, maximum = valid.shape, float(np.iinfo(dtype).max)
    if not np.any(valid):
        return np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32), mx, my
    x0, y0 = max(0, math.floor(np.min(mx, where=valid, initial=np.inf)) - 1), max(0, math.floor(np.min(my, where=valid, initial=np.inf)) - 1)
    x1, y1 = min(sw, math.ceil(np.max(mx, where=valid, initial=-np.inf)) + 2), min(sh, math.ceil(np.max(my, where=valid, initial=-np.inf)) + 2)
    if frame.mask is not None or (image.ndim == 3 and image.shape[2] == 4) or max(x1 - x0, y1 - y0) >= 32767:
        with frame_region(image) as source, frame_region(frame.mask) as mask:
            colors, alpha = _masked_sample(source, mask, mx, my, valid, cancel)
        if icc.convert_frames[index]:
            colors = convert_icc_tile(np.rint(np.clip(colors, 0, 255)).astype(np.uint8),
                                      index, icc, should_cancel=cancel).astype(np.float32)
    else:
        with frame_region(image, np.s_[y0:y1, x0:x1]) as source:
            sample = cv2.remap(source, np.where(valid, mx - x0, -1).astype(np.float32),
                               np.where(valid, my - y0, -1).astype(np.float32),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if sample.ndim == 2 or sample.shape[2] == 1:
            sample = cv2.cvtColor(sample.reshape(shape), cv2.COLOR_GRAY2BGR)
        if icc.convert_frames[index]:
            sample = convert_icc_tile(sample, index, icc, should_cancel=cancel)
        colors, alpha = sample.astype(np.float32), valid.astype(np.float32)
    if (native_max := float(np.iinfo(image.dtype).max)) != maximum:
        colors *= maximum / native_max
    if photo is not None and (photo.spec.mode != 'off' or photo.spec.linear or photo.spec.vignette_coefficients):
        ux = np.clip(np.where(valid, mx, 0) * (2.0 / max(1, sw - 1)) - 1, -1, 1)
        uy = np.clip(np.where(valid, my, 0) * (2.0 / max(1, sh - 1)) - 1, -1, 1)
        colors = apply_photometric_tile(colors / maximum, index, ux, uy, photo) * maximum
    colors[alpha <= 0] = 0
    return colors, alpha, mx, my

def _low_box(box, origin, size, scale):
    cx, cy = math.ceil(size[0] / scale), math.ceil(size[1] / scale)
    x0, y0 = min(cx, max(0, math.floor((box[0] - origin[0]) / scale))), min(cy, max(0, math.floor((box[1] - origin[1]) / scale)))
    return x0, y0, max(x0, min(cx, math.ceil((box[2] - origin[0]) / scale))), max(y0, min(cy, math.ceil((box[3] - origin[1]) / scale)))

def _low_sources(frames, matrices, projection, boxes, origin, size, spec, icc, dtype, directory, photo, cancel):
    p, maximum, result = spec.seam.precision, float(np.iinfo(dtype).max), []
    for index, box in enumerate(boxes):
        _cancel(cancel)
        x0, y0, x1, y1 = _low_box(box, origin, size, p)
        shape = (y1 - y0, x1 - x0)
        if not all(shape):
            result.append(LowSample(index, np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32), (x0, y0)))
            continue
        colors, opacity = create_frame((*shape, 3), np.float32, directory=directory), create_frame(shape, np.float32, directory=directory)
        for y in range(y0, y1, 128):
            _cancel(cancel)
            yy = origin[1] + np.minimum((np.arange(y, min(y1, y + 128))[:, None] + .5) * p - .5, size[1] - 1)
            for x in range(x0, x1, 256):
                xx = origin[0] + np.minimum((np.arange(x, min(x1, x + 256))[None, :] + .5) * p - .5, size[0] - 1)
                sample, alpha, _, _ = _sample(frames, matrices, spec.cameras, projection, icc, dtype,
                                              index, xx, yy, photo, cancel)
                region = np.s_[y - y0:y - y0 + sample.shape[0], x - x0:x - x0 + sample.shape[1]]
                with frame_region(colors, region, write=True) as target:
                    target[:] = sample / maximum
                with frame_region(opacity, region, write=True) as target:
                    target[:] = alpha
        result.append(LowSample(index, colors, opacity, (x0, y0)))
    return tuple(result)

def _photo_observations(frames, matrices, projection, origin, spec, lows, cancel):
    used = 0
    for i, first in enumerate(lows):
        for j in range(i + 1, len(lows)):
            _cancel(cancel)
            a, b = first.box, (second := lows[j]).box
            x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
            area = max(0, x1 - x0) * max(0, y1 - y0)
            cap = min(spec.photometric.max_samples_per_observation, spec.photometric.max_total_samples - used)
            if not area or cap <= 0:
                continue
            candidates = np.linspace(0, area - 1, min(area, cap * 4), dtype=np.int64)
            ys, xs = candidates // (x1 - x0) + y0, candidates % (x1 - x0) + x0
            al, bl = first.alpha[ys - a[1], xs - a[0]], second.alpha[ys - b[1], xs - b[0]]
            if not len(keep := np.flatnonzero((al > 0) & (bl > 0))[:cap]):
                continue
            xs, ys = xs[keep], ys[keep]
            xx, yy = origin[0] + (xs + 0.5) * spec.seam.precision - 0.5, origin[1] + (ys + 0.5) * spec.seam.precision - 0.5
            uv = []
            for index in (i, j):
                mx, my, _ = _maps(frames, matrices, spec.cameras, projection, index, xx, yy, cancel)
                sh, sw = frames[index].image.shape[:2]
                uv.append(np.clip(np.column_stack((mx * (2 / max(1, sw - 1)) - 1,
                                                   my * (2 / max(1, sh - 1)) - 1)), -1, 1))
            used += len(keep)
            yield PhotoObservation(i, j, uv[0], uv[1], first.colors[ys - a[1], xs - a[0]],
                                   second.colors[ys - b[1], xs - b[0]], weights=np.minimum(al[keep], bl[keep]))

def _brackets(frames, spec):
    if spec.hdr.mode == 'off':
        return tuple((i,) for i in range(len(frames)))
    groups = spec.bracket_groups
    if not groups and any(frame.bracket_id is not None for frame in frames):
        metadata = {}
        for index, frame in enumerate(frames):
            _require(frame.bracket_id is not None, 'Every HDR source needs a bracket ID or explicit groups')
            metadata.setdefault(frame.bracket_id, []).append(index)
        groups = tuple(tuple(g) for g in metadata.values())
    if not groups:
        _require(spec.bracket_size >= 2 and not len(frames) % spec.bracket_size,
                 'Declare complete HDR groups of at least two sources')
        groups = tuple(tuple(range(i, i + spec.bracket_size)) for i in range(0, len(frames), spec.bracket_size))
    indices = tuple(index for group in groups for index in group)
    _require(not any(len(g) < 2 for g in groups)
             and not any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in indices)
             and sorted(indices) == list(range(len(frames))),
             'HDR groups must include each source exactly once')
    return tuple(tuple(int(i) for i in g) for g in groups)

def _hdr_times(frames, spec):
    values = spec.hdr.exposure_times or (tuple(f.exposure_time for f in frames) if spec.hdr.mode == 'debevec' else ())
    _require(not values or len(values) == len(frames), 'Provide one exposure time per mosaic source')
    _require(spec.hdr.mode != 'debevec' or (values and not any(v is None or not math.isfinite(v) or v <= 0 for v in values)),
             'Calibrated HDR needs a positive exposure time for every source')
    return tuple(values)

def _group_box(group, boxes):
    return (min(boxes[i][0] for i in group), min(boxes[i][1] for i in group),
            max(boxes[i][2] for i in group), max(boxes[i][3] for i in group))

def _group_grid_box(boxes, group, grid, canvas_shape):
    return (min(boxes[i][0] for i in group) // grid * grid, min(boxes[i][1] for i in group) // grid * grid,
            min(canvas_shape[1], math.ceil(max(boxes[i][2] for i in group) / grid) * grid),
            min(canvas_shape[0], math.ceil(max(boxes[i][3] for i in group) / grid) * grid))

def _calibrate_response(lows, groups, times, cancel):
    for group in groups:
        _cancel(cancel)
        x0, y0 = max(lows[i].box[0] for i in group), max(lows[i].box[1] for i in group)
        x1, y1 = min(lows[i].box[2] for i in group), min(lows[i].box[3] for i in group)
        if x1 <= x0 or y1 <= y0:
            continue
        area = (x1 - x0) * (y1 - y0)
        pos = np.linspace(0, area - 1, min(area, 4096), dtype=np.int64)
        xs, ys, valid, values = pos % (x1 - x0) + x0, pos // (x1 - x0) + y0, np.ones(len(pos), bool), []
        for index in group:
            sample = lows[index]
            lx, ly = sample.origin
            with frame_region(sample.alpha) as alpha, frame_region(sample.colors) as colors:
                valid &= alpha[ys - ly, xs - lx] > 0
                values.append(colors[ys - ly, xs - lx])
        if not np.any(valid):
            continue
        matched = np.clip(np.stack(values)[:, valid], 0, 1)
        matched = matched[:, np.linspace(0, matched.shape[1] - 1, min(256, matched.shape[1]), dtype=int)]
        informative = (matched > 0) & (matched < 1)
        lo = np.min(np.where(informative, matched, np.inf), axis=0)
        hi = np.max(np.where(informative, matched, -np.inf), axis=0)
        if np.all(np.any(hi - lo > 1e-6, axis=0)):
            return fit_response(matched, tuple(times[i] for i in group), should_cancel=cancel)
    raise ValueError('No visible HDR bracket has matched unclipped exposure variation')

def _hdr_low_groups(lows, groups, times, spec, response, directory, cancel, canvas_shape):
    if spec.hdr.mode == 'off':
        return lows
    result, low_levels = [], max(1, spec.hdr.levels - int(math.log2(spec.seam.precision)))
    grid, boxes = 1 << (low_levels - 1), tuple(sample.box for sample in lows)
    for number, group in enumerate(groups):
        _cancel(cancel)
        x0, y0, x1, y1 = _group_grid_box(boxes, group, grid, canvas_shape)
        shape = (y1 - y0, x1 - x0)
        if not all(shape):
            result.append(LowSample(number, np.empty((*shape, 3), np.float32), np.empty(shape, np.float32), (x0, y0)))
            continue
        require_memory(math.prod(shape) * len(group) * 64)
        with ExitStack() as regions:
            images, alpha = [], []
            for index in group:
                _cancel(cancel)
                sample = lows[index]
                colors = create_frame((*shape, 3), np.float32, directory=directory)
                opacity = create_frame(shape, np.float32, directory=directory)
                image = regions.enter_context(frame_region(colors, write=True))
                mask = regions.enter_context(frame_region(opacity, write=True))
                image.fill(0)
                mask.fill(0)
                sx, sy, ex, ey = sample.box
                with frame_region(sample.colors) as sc, frame_region(sample.alpha) as sa:
                    image[sy - y0:ey - y0, sx - x0:ex - x0] = sc
                    mask[sy - y0:ey - y0, sx - x0:ex - x0] = sa
                np.clip(image, 0, 1, out=image)
                if not images:
                    merged_colors, merged_alpha = colors, opacity
                images.append(image)
                alpha.append(mask)
            hdr = replace(spec.hdr, levels=low_levels,
                          exposure_times=tuple(times[i] for i in group) if times else ())
            values, coverage = merge_hdr_tile(images, hdr, alpha=alpha, response=response, should_cancel=cancel)
            images[0][:], alpha[0][:] = values, coverage
            del values, coverage
        result.append(LowSample(number, merged_colors, merged_alpha, (x0, y0)))
    return tuple(result)

def _planning_disk_bytes(low_boxes, low_shape, groups, spec, output_bytes):
    original = sum((box[2] - box[0]) * (box[3] - box[1]) for box in low_boxes) * 16
    labels, peak, retained = math.prod(low_shape) * 2, original, 0
    if spec.hdr.mode != 'off':
        grid = 1 << (max(1, spec.hdr.levels - int(math.log2(spec.seam.precision))) - 1)
        for group in groups:
            x0, y0, x1, y1 = _group_grid_box(low_boxes, group, grid, low_shape)
            merged = (x1 - x0) * (y1 - y0) * 16
            peak = max(peak, original + retained + merged * len(group))
            retained += merged
    else:
        retained = original
    return max(peak, retained + labels, retained + labels + output_bytes)

def _labels_have_holes(labels, cancel):
    for key in _label_blocks(labels.shape):
        _cancel(cancel)
        with frame_region(labels, key) as block:
            if np.any(block == 0):
                return True
    return False

@_translate_interrupts
def plan_mosaic(frames, transforms, *, spec=RenderSpec(), alignment=None,
                should_cancel=None, progress=None, streamed_output=False):
    frames = tuple(frames)
    _cancel(should_cancel)
    if alignment is not None:
        _require(isinstance(alignment, MosaicAlignment) and len(alignment.transforms) == len(frames)
                 and len(transforms) == len(frames)
                 and not any(not np.allclose(a, b, rtol=0, atol=1e-8) for a, b in zip(transforms, alignment.transforms)),
                 'Alignment no longer matches source placements')
        transforms = alignment.transforms
        if spec.projection is not None:
            _require(len(alignment.cameras) == len(frames), 'Panorama alignment needs fitted cameras')
            spec = replace(spec, cameras=alignment.cameras)
    directory = storage_directory()
    matrices, projection, boxes, origin, size = _geometry(frames, transforms, spec, should_cancel)
    groups, times = _brackets(frames, spec), _hdr_times(frames, spec)
    if times != spec.hdr.exposure_times:
        spec = replace(spec, hdr=replace(spec.hdr, exposure_times=times))
    dtype = spec.output.dtype or np.dtype(
        'uint16' if spec.hdr.mode != 'off' or any(f.image.dtype == np.uint16 for f in frames) else 'uint8')
    has_alpha = spec.output.alpha == 'on' or (spec.output.alpha == 'auto' and (
        projection is not None or any(f.mask is not None or (f.image.ndim == 3 and f.image.shape[2] == 4)
                                      for f in frames)))
    p = spec.seam.precision
    low_shape = (math.ceil(size[1] / p), math.ceil(size[0] / p))
    low_boxes = tuple(_low_box(box, origin, size, p) for box in boxes)
    largest = max(((b[2] - b[0]) * (b[3] - b[1]) for b in low_boxes), default=0)
    output_bytes = 0 if streamed_output else size[0] * size[1] * 4 * dtype.itemsize
    require_disk_space(_planning_disk_bytes(low_boxes, low_shape, groups, spec, output_bytes) + 64 * 1024**2,
                       directory)
    require_memory(max(largest * 96, 128 * 256 * 128, _LABEL_BLOCK_PIXELS))
    icc = resolve_icc_policy([frame.icc_profile for frame in frames], spec.output.icc_policy)
    _require(not any(icc.convert_frames[i] and f.image.dtype != np.uint8 for i, f in enumerate(frames)),
             'Mixed 16-bit ICC conversion is unavailable; explicitly choose keep_first or drop')
    _report(progress, 0, 4)
    lows = _low_sources(frames, matrices, projection, boxes, origin, size, spec, icc, dtype, directory, None, should_cancel)
    model = solve_photometric(_photo_observations(frames, matrices, projection, origin, spec, lows, should_cancel),
                              len(frames), spec.photometric, should_cancel)
    _report(progress, 1, 4)
    if model.spec.mode != 'off' or model.spec.linear or model.spec.vignette_coefficients:
        lows = ()
        lows = _low_sources(frames, matrices, projection, boxes, origin, size, spec, icc, dtype, directory, model, should_cancel)
    response = _calibrate_response(lows, groups, times, should_cancel) if spec.hdr.mode == 'debevec' else None
    lows = _hdr_low_groups(lows, groups, times, spec, response, directory, should_cancel, low_shape)
    _report(progress, 2, 4)
    labels = build_labels(lows, low_shape, spec.seam,
                          allocate=lambda shape, kind: create_frame(shape, kind, directory=directory),
                          should_cancel=should_cancel)
    _report(progress, 3, 4)
    labels.flags.writeable = False
    if spec.output.alpha == 'auto' and _labels_have_holes(labels, should_cancel):
        has_alpha = True
        if not streamed_output:
            require_disk_space(size[0] * size[1] * 4 * dtype.itemsize + 64 * 1024**2, directory)
    _report(progress, 4, 4)
    return MosaicPlan(frames, matrices, spec, origin, size, boxes, labels, lows, model, icc, dtype,
                      has_alpha, frames[0].exif if spec.output.preserve_exif else b'', projection,
                      groups, response, directory, alignment.control_points if alignment is not None else (),
                      alignment.qa if alignment is not None else None)

def _edge_distance(mx, my, sw, sh, mask):
    local = np.nan_to_num(np.minimum(np.minimum(mx + .5, sw - .5 - mx), np.minimum(my + .5, sh - .5 - my)), nan=0)
    return np.where(mask, local, 0)

def _feather_weight(distance, band):
    return np.clip(np.maximum(distance, .5) / max(1, band), 0, 1).astype(np.float32)

def _tile_sources(plan, candidates, x0, y0, x1, y1, cancel):
    spec, origin, maximum = plan.spec, plan.origin, float(np.iinfo(plan.dtype).max)
    xx = np.arange(origin[0] + x0, origin[0] + x1, dtype=np.float64)[None, :]
    yy = np.arange(origin[1] + y0, origin[1] + y1, dtype=np.float64)[:, None]
    for number in candidates:
        group = plan.groups[number]
        _cancel(cancel)
        colors, opacities, distance = [], [], None
        for index in group:
            sample, alpha, mx, my = _sample(plan.frames, plan.transforms, spec.cameras, plan.projection,
                                            plan.icc, plan.dtype, index, xx, yy, plan.photometric, cancel)
            colors.append(sample)
            opacities.append(alpha)
            sh, sw = plan.frames[index].image.shape[:2]
            local = _edge_distance(mx, my, sw, sh, alpha > 0)
            distance = local if distance is None else np.maximum(distance, local)
        if len(group) == 1:
            image, alpha = colors[0], opacities[0]
        else:
            hdr = replace(spec.hdr, exposure_times=tuple(spec.hdr.exposure_times[i] for i in group)
                          if spec.hdr.exposure_times else ())
            image, alpha = merge_hdr_tile([np.clip(v / maximum, 0, 1) for v in colors], hdr,
                                          alpha=opacities, response=plan.response, should_cancel=cancel)
            image *= maximum
        if not np.any(alpha > 0):
            continue
        if spec.seam.mode == 'feather':
            weight = _feather_weight(distance, spec.seam.band)
        else:
            weight = label_weight(plan.labels, number, origin=origin, scale=spec.seam.precision,
                                  x=origin[0] + x0, y=origin[1] + y0, width=x1 - x0, height=y1 - y0,
                                  band=0 if spec.blend.mode == 'hard' else spec.seam.band)
            xs = np.clip(np.arange(x0, x1) // spec.seam.precision, 0, plan.labels.shape[1] - 1)
            ys = np.clip(np.arange(y0, y1) // spec.seam.precision, 0, plan.labels.shape[0] - 1)
            weight = np.where(plan.labels[ys[:, None], xs[None, :]] == 0, 1.0, weight).astype(np.float32)
        yield image, alpha, weight

def _render_tiles(plan, tile, should_cancel, progress):
    width, height = plan.size
    levels = max(plan.spec.blend.levels, plan.spec.hdr.levels if plan.spec.hdr.mode != 'off' else 1)
    band = max(plan.spec.seam.band, 4 * (1 << (levels - 1))) if plan.spec.hdr.mode != 'off' else plan.spec.seam.band
    _require(32 <= tile <= 1024, 'Mosaic tile size must be between 32 and 1024')
    margin = max(4 * (1 << (levels - 1)), 2 * band + 16, plan.spec.halo or 0)
    require_memory((tile + 2 * margin + (1 << levels)) ** 2 * (192 + max(map(len, plan.groups)) * 48))
    group_boxes = tuple(_group_box(group, plan.boxes) for group in plan.groups)
    total, done, maximum = math.ceil(width / tile) * math.ceil(height / tile), 0, float(np.iinfo(plan.dtype).max)
    _report(progress, 0, total)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            _cancel(should_cancel)
            tw, th = min(tile, width - x), min(tile, height - y)
            (x0, y0, x1, y1), crop = expanded_tile(x, y, tw, th, width, height, levels=levels,
                                                   band=band, halo=plan.spec.halo)
            if x == 0:
                top, bottom = plan.origin[1] + y0, plan.origin[1] + y1
                row_sources = [(i, box) for i, box in enumerate(group_boxes) if box[3] > top and box[1] < bottom]
            left, right = plan.origin[0] + x0, plan.origin[0] + x1
            candidates = [i for i, box in row_sources if box[2] > left and box[0] < right]
            colors = opacity = None
            if candidates:
                colors, alpha = blend_tiles(_tile_sources(plan, candidates, x0, y0, x1, y1, should_cancel),
                                            shape=(y1 - y0, x1 - x0), mode=plan.spec.blend.mode,
                                            levels=plan.spec.blend.levels, should_cancel=should_cancel)
                colors = colors[crop]
                if plan.photometric.spec.linear:
                    colors = linear_to_srgb(colors / maximum, preserve_alpha=False) * maximum
                np.clip(colors, 0, maximum, out=colors)
                np.rint(colors, out=colors)
                if plan.has_alpha:
                    opacity = np.rint(np.clip(alpha[crop], 0, 1) * maximum)
            _report(progress, done := done + 1, total)
            yield x, y, tw, th, colors, opacity
    _cancel(should_cancel)

@_translate_interrupts
def render_mosaic(frames, transforms, *, plan=None, spec=None, feather=64,
                  tile_size=512, should_cancel=None, progress=None):
    """Render one captured global plan into a bounded, disk-backed canvas."""
    if plan is None:
        if spec is None:
            has_any_alpha = any(f.mask is not None or (f.image.ndim == 3 and f.image.shape[2] == 4) for f in frames)
            spec = RenderSpec(
                seam=SeamSpec(mode='feather', precision=8, band=max(0, int(feather))),
                blend=BlendSpec(mode='feather', levels=1),
                output=OutputSpec(alpha='on' if has_any_alpha else 'off'),
                tile_size=max(32, min(1024, int(tile_size))),
            )
        plan = plan_mosaic(frames, transforms, spec=spec, should_cancel=should_cancel)
    width, height = plan.size
    tile = int(tile_size if spec is None else plan.spec.tile_size)
    _require(32 <= tile <= 1024, 'Mosaic tile size must be between 32 and 1024')
    _cancel(should_cancel)
    output = create_frame((height, width, 4 if plan.has_alpha else 3), plan.dtype, directory=plan.directory)
    for x, y, tw, th, colors, opacity in _render_tiles(plan, tile, should_cancel, progress):
        with frame_region(output, np.s_[y:y + th, x:x + tw], write=True) as target:
            if colors is None:
                target.fill(0)
            else:
                target[:, :, :3] = colors
                if opacity is not None:
                    target[:, :, 3] = opacity
    output.flush()
    return output, plan.origin

def _draw_preview_overlays(preview, opacity, plan, xx, yy, step, shape, p,
                           show_seams, show_masks, show_numbers, selected_points, should_cancel):
    xs = np.clip(np.floor((xx[0] - plan.origin[0] + .5) / p).astype(int), 0, plan.labels.shape[1] - 1)
    ys = np.clip(np.floor((yy[:, 0] - plan.origin[1] + .5) / p).astype(int), 0, plan.labels.shape[0] - 1)
    with frame_region(plan.labels) as labels:
        ids = labels[ys[:, None], xs[None, :]].copy()
    if show_seams:
        edges = np.zeros(shape, bool)
        edges[:, 1:] |= ids[:, 1:] != ids[:, :-1]
        edges[1:] |= ids[1:] != ids[:-1]
        preview[edges & (opacity > 0)] = (0, 255, 255)
    if show_masks:
        excluded = np.zeros(shape, bool)
        for index, frame in enumerate(plan.frames):
            has_rgba = frame.image.ndim == 3 and frame.image.shape[2] == 4
            if frame.mask is None and not has_rgba:
                continue
            _cancel(should_cancel)
            sx, sy, valid = _maps(plan.frames, plan.transforms, plan.spec.cameras, plan.projection, index, xx, yy, should_cancel)
            sh, sw = frame.image.shape[:2]
            ix = np.clip(np.rint(np.where(valid, sx, 0)).astype(int), 0, sw - 1)
            iy = np.clip(np.rint(np.where(valid, sy, 0)).astype(int), 0, sh - 1)
            for plane, is_rgba in ((frame.mask, False), (frame.image if has_rgba else None, True)):
                if plane is not None:
                    with frame_region(plane) as arr:
                        excluded |= valid & ((arr[iy, ix, 3] if is_rgba else arr[iy, ix]) == 0)
        preview[excluded] = np.rint(preview[excluded] * .55 + np.array([0, 0, 255]) * .45)
        opacity[excluded] = np.maximum(opacity[excluded], .5)
    if show_numbers:
        for sample, group in zip(plan.low_samples, plan.groups):
            moments = cv2.moments(((ids == sample.index + 1) & (opacity > 0)).astype(np.uint8), binaryImage=True)
            if moments['m00'] == 0:
                continue
            pos = (round(moments['m10'] / moments['m00']), round(moments['m01'] / moments['m00']))
            text = ','.join(str(index + 1) for index in group)
            for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(preview, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, color, thickness, cv2.LINE_AA)
    for point in selected_points:
        positions = []
        for index, value in ((point.frame_a, point.point_a), (point.frame_b, point.point_b)):
            if plan.projection is None:
                px, py = _project(plan.transforms[index], np.asarray([value]))[0]
            else:
                ray, valid = camera_rays(*value, plan.spec.cameras[index], cancel=should_cancel)
                px, py, projected = project(ray, plan.projection, cancel=should_cancel)
                if not bool(valid & projected):
                    continue
            pos = (round((float(px) - plan.origin[0] + .5) / step - .5),
                   round((float(py) - plan.origin[1] + .5) / step - .5))
            positions.append(pos)
            cv2.circle(preview, pos, 5, (255, 0, 255), 2, cv2.LINE_AA)
        if len(positions) == 2:
            cv2.line(preview, positions[0], positions[1], (0, 255, 0), 1, cv2.LINE_AA)

@_translate_interrupts
def preview_mosaic(plan, *, max_edge=1200, show_seams=False, show_numbers=False,
                   show_masks=False, selected_points=(), should_cancel=None):
    """Blend the captured corrected low groups, without allocating full output."""
    _require(isinstance(max_edge, int) and max_edge >= 1, 'Preview size must be a positive integer')
    _cancel(should_cancel)
    step = max(1, math.ceil(max(plan.size) / max_edge))
    width, height = math.ceil(plan.size[0] / step), math.ceil(plan.size[1] / step)
    shape, p = (height, width), plan.spec.seam.precision
    xx = plan.origin[0] + (np.arange(width)[None, :] + .5) * step - .5
    yy = plan.origin[1] + (np.arange(height)[:, None] + .5) * step - .5
    require_memory(width * height * 192 + max((s.colors.nbytes * 3 for s in plan.low_samples), default=0))

    def samples():
        for sample, group in zip(plan.low_samples, plan.groups):
            _cancel(should_cancel)
            if not sample.alpha.size:
                continue
            mx = (xx - plan.origin[0] + .5) / p - .5 - sample.origin[0]
            my = (yy - plan.origin[1] + .5) / p - .5 - sample.origin[1]
            mapx, mapy = np.broadcast_to(mx, shape).astype(np.float32), np.broadcast_to(my, shape).astype(np.float32)
            with frame_region(sample.colors) as source, frame_region(sample.alpha) as opacity:
                color = cv2.remap(source * opacity[:, :, None], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                alpha = cv2.remap(opacity, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            alpha *= (mx >= -.5) & (my >= -.5) & (mx < sample.alpha.shape[1] - .5) & (my < sample.alpha.shape[0] - .5)
            if not np.any(alpha > 0):
                continue
            np.divide(color, alpha[:, :, None], out=color, where=alpha[:, :, None] > 0)
            if plan.spec.seam.mode == 'feather':
                distance = np.zeros(shape, np.float32)
                for index in group:
                    sx, sy, valid = _maps(plan.frames, plan.transforms, plan.spec.cameras,
                                          plan.projection, index, xx, yy, should_cancel)
                    sh, sw = plan.frames[index].image.shape[:2]
                    distance = np.maximum(distance, _edge_distance(sx, sy, sw, sh, valid))
                weight = _feather_weight(distance, plan.spec.seam.band)
            else:
                weight = label_weight(plan.labels, sample.index, origin=plan.origin, scale=p,
                                      x=float(xx[0, 0]), y=float(yy[0, 0]), width=width, height=height,
                                      band=0 if plan.spec.blend.mode == 'hard' else plan.spec.seam.band,
                                      pixel_step=step)
            yield color, alpha, weight

    levels = max(1, plan.spec.blend.levels - int(math.log2(step)))
    colors, opacity = blend_tiles(samples(), shape=shape, mode=plan.spec.blend.mode,
                                  levels=levels, should_cancel=should_cancel)
    if plan.photometric.spec.linear:
        colors = linear_to_srgb(colors, preserve_alpha=False)
    preview = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
    _draw_preview_overlays(preview, opacity, plan, xx, yy, step, shape, p,
                           show_seams, show_masks, show_numbers, selected_points, should_cancel)
    _cancel(should_cancel)
    return np.dstack((preview, np.rint(np.clip(opacity, 0, 1) * 255).astype(np.uint8))) if plan.has_alpha else preview
