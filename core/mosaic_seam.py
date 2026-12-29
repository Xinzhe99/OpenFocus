"""Global low-resolution content seams; caller owns warping and pixel storage."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
import math
import cv2
import numpy as np
from core.frame_storage import frame_region

_LABEL_BLOCK_PIXELS = 131072

def _label_blocks(shape):
    width = min(shape[1], _LABEL_BLOCK_PIXELS)
    if not width:
        return
    height = max(1, _LABEL_BLOCK_PIXELS // width)
    for y in range(0, shape[0], height):
        for x in range(0, shape[1], width):
            yield np.s_[y:min(y + height, shape[0]), x:min(x + width, shape[1])]

def _clear_labels(labels, cancel):
    for key in _label_blocks(labels.shape):
        _cancel(cancel)
        with frame_region(labels, key, write=True) as block:
            block.fill(0)

def _cancel(callback):
    if callback is not None and callback():
        raise InterruptedError('Mosaic seam planning cancelled')

@dataclass(frozen=True)
class SeamSpec:
    mode: str = 'dp'
    precision: int = 8
    band: int = 64
    cost: str = 'color_gradient'
    loop_refine: bool = False

    def __post_init__(self):
        if self.mode not in ('dp', 'graphcut', 'feather'):
            raise ValueError('Unknown seam mode')
        if self.precision not in (1, 2, 4, 8) or isinstance(self.precision, bool):
            raise ValueError('Seam precision must be 1, 2, 4 or 8')
        if not isinstance(self.band, (int, np.integer)) or not 0 <= self.band <= 2048:
            raise ValueError('Seam band must be an integer between 0 and 2048')
        if self.cost not in ('color', 'color_gradient'):
            raise ValueError('Unknown seam cost')

@dataclass(frozen=True)
class LowSample:
    index: int
    colors: np.ndarray
    alpha: np.ndarray
    origin: tuple

    @property
    def box(self):
        x, y = self.origin
        h, w = self.alpha.shape
        return x, y, x + w, y + h

def _intersection(first, second):
    a, b = first.box, second.box
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    sa = np.s_[y0 - a[1]:y1 - a[1], x0 - a[0]:x1 - a[0]]
    sb = np.s_[y0 - b[1]:y1 - b[1], x0 - b[0]:x1 - b[0]]
    return (x0, y0, x1, y1), sa, sb

def _native_seam_kernel(name: str):
    try:
        from core._native import load_native
        module = load_native()
        return None if module is None else getattr(module, name, None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None

def _path(cost, cancel):
    _cancel(cancel)
    h, w = cost.shape
    if h > 0 and w > 0 and cost.dtype == np.float32:
        fn = _native_seam_kernel('of_mosaic_seam_dp')
        if fn is not None:
            cost_c = np.ascontiguousarray(cost, dtype=np.float32)
            path = np.empty(h, np.int32)
            if fn(cost_c, path) == 0:
                _cancel(cancel)
                return path
    previous = cost[0].copy()
    back = np.zeros((h, w), np.int8)
    columns = np.arange(w)
    for y in range(1, h):
        _cancel(cancel)
        padded = np.pad(previous, 1, constant_values=np.inf)
        candidates = np.stack((padded[:w], padded[1:w + 1], padded[2:w + 2]))
        choice = np.argmin(candidates, axis=0)
        current = cost[y] + candidates[choice, columns]
        if not np.isfinite(current).any():
            current = cost[y].copy()
            choice.fill(1)
        back[y] = choice.astype(np.int8) - 1
        previous = current
    path = np.empty(h, np.int32)
    path[-1] = int(np.argmin(previous))
    for y in range(h - 1, 0, -1):
        path[y - 1] = np.clip(path[y] + back[y, path[y]], 0, w - 1)
    return path

def _child_side(first, second, sa, sb, common, spec, cancel):
    a, b = first.colors[sa], second.colors[sb]
    common_u8 = np.ascontiguousarray(common, dtype=np.uint8)
    dist = cv2.distanceTransform(common_u8, cv2.DIST_L2, 5)
    gradient = None
    if spec.cost == 'color_gradient':
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        gradient = (cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1),
                    cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1))
    cost = None
    fn = _native_seam_kernel('of_mosaic_seam_cost')
    if fn is not None:
        h, w = common.shape
        candidate = np.empty((h, w), np.float32)
        grad_kw = {} if gradient is None else dict(zip(
            ('grad_a_x', 'grad_a_y', 'grad_b_x', 'grad_b_y'), gradient))
        if fn(np.ascontiguousarray(a, dtype=np.float32),
              np.ascontiguousarray(b, dtype=np.float32),
              dist=dist, common=common_u8, out_cost=candidate, **grad_kw) == 0:
            cost = candidate
    if cost is None:
        cost = np.mean(np.abs(a - b), axis=2)
        if gradient is not None:
            gax, gay, gbx, gby = gradient
            cost += (np.abs(gax - gbx) + np.abs(gay - gby)) * 0.125
        cost += 0.5 / (dist + 1.0)
        cost[~common] = np.inf
    h, w = common.shape
    ca = ((first.box[0] + first.box[2]) / 2, (first.box[1] + first.box[3]) / 2)
    cb = ((second.box[0] + second.box[2]) / 2, (second.box[1] + second.box[3]) / 2)
    if abs(cb[0] - ca[0]) >= abs(cb[1] - ca[1]):
        side = np.arange(w)[None, :] >= _path(cost, cancel)[:, None]
        return side if cb[0] >= ca[0] else ~side
    side = np.arange(h)[:, None] >= _path(cost.T, cancel)[None, :]
    return side if cb[1] >= ca[1] else ~side

def build_labels(samples, shape, spec=SeamSpec(), *, allocate=None, should_cancel=None):
    """Solve one global label canvas from already corrected, cropped low warps."""
    _cancel(should_cancel)
    samples = tuple(samples)
    if len(samples) > 65535 or len({s.index for s in samples}) != len(samples):
        raise ValueError('Seam samples need unique indices below 65535')
    labels = np.empty(shape, np.uint16) if allocate is None else allocate(shape, np.uint16)
    _clear_labels(labels, should_cancel)
    for sample in samples:
        _cancel(should_cancel)
        x0, y0, x1, y1 = sample.box
        if (not 0 <= sample.index < 65535 or x0 < 0 or y0 < 0 or x1 > shape[1] or y1 > shape[0]
                or sample.colors.shape != (*sample.alpha.shape, 3)):
            raise ValueError('Invalid low-resolution seam sample')
        with frame_region(labels, np.s_[y0:y1, x0:x1], write=True) as region, frame_region(sample.alpha) as alpha:
            region[(alpha > 0) & (region == 0)] = sample.index + 1
    active = []
    for sample in samples:
        if sample.alpha.size:
            with frame_region(sample.alpha) as alpha:
                if np.any(alpha > 0):
                    active.append(sample)
    if spec.mode == 'feather' or len(active) <= 1:
        return labels
    if spec.mode == 'graphcut':
        factory = getattr(getattr(cv2, 'detail', None), 'GraphCutSeamFinder', None)
        if factory is None:
            raise ValueError('This OpenCV build has no graph-cut seam finder')
        finder = factory('COST_COLOR' if spec.cost == 'color' else 'COST_COLOR_GRAD')
        with ExitStack() as regions:
            colors = [regions.enter_context(frame_region(s.colors)) for s in active]
            alphas = [regions.enter_context(frame_region(s.alpha)) for s in active]
            masks = finder.find(colors, [s.origin for s in active],
                                [(alpha > 0).astype(np.uint8) * 255 for alpha in alphas])
        _cancel(should_cancel)
        _clear_labels(labels, should_cancel)
        for sample, mask in zip(active, masks):
            mask = mask.get() if hasattr(mask, 'get') else np.asarray(mask)
            x0, y0, x1, y1 = sample.box
            _cancel(should_cancel)
            with frame_region(labels, np.s_[y0:y1, x0:x1], write=True) as region, frame_region(sample.alpha) as alpha:
                region[(mask > 0) & (alpha > 0)] = sample.index + 1
        return labels
    edges = []
    for i, first in enumerate(active):
        for j in range(i + 1, len(active)):
            _cancel(should_cancel)
            found = _intersection(first, active[j])
            if found is None:
                continue
            _, sa, sb = found
            with frame_region(first.alpha, sa) as aa, frame_region(active[j].alpha, sb) as ab:
                area = int(np.count_nonzero((aa > 0) & (ab > 0)))
            if area:
                edges.append((area, i, j))
    edges.sort(key=lambda item: (-item[0], item[1], item[2]))
    parent = list(range(len(active)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    neighbors = [[] for _ in active]
    loops = []
    for _, i, j in edges:
        ri, rj = root(i), root(j)
        if ri == rj:
            loops.append((i, j))
        else:
            parent[rj] = ri
            neighbors[i].append(j)
            neighbors[j].append(i)
    order, seen = [], set()
    for first in range(len(active)):
        if first in seen:
            continue
        seen.add(first)
        queue = [first]
        for i in queue:
            for j in sorted(neighbors[i]):
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
                    order.append((i, j))
    if spec.loop_refine:
        order.extend(loops)
    for i, j in order:
        _cancel(should_cancel)
        first, second = active[i], active[j]
        box, sa, sb = _intersection(first, second)
        with frame_region(first.alpha, sa) as aa, frame_region(second.alpha, sb) as ab:
            common = (aa > 0) & (ab > 0)
        if not common.any():
            continue
        with frame_region(first.colors) as a, frame_region(second.colors) as b:
            child = _child_side(replace(first, colors=a), replace(second, colors=b),
                                sa, sb, common, spec, should_cancel)
        x0, y0, x1, y1 = box
        with frame_region(labels, np.s_[y0:y1, x0:x1], write=True) as region:
            update = common & ((region == first.index + 1) | (region == second.index + 1) | (region == 0))
            region[update] = np.where(child[update], second.index + 1, first.index + 1)
    _cancel(should_cancel)
    return labels

def label_weight(labels, index, *, origin, scale, x, y, width, height, band, pixel_step=1.0):
    """Sample one source's seam weight using absolute full-resolution centers."""
    if not math.isfinite(pixel_step) or pixel_step <= 0:
        raise ValueError('Seam sampling step must be positive')
    px = x + np.arange(width, dtype=np.float64) * pixel_step
    py = y + np.arange(height, dtype=np.float64) * pixel_step
    if band == 0:
        xs = np.floor((px - origin[0]) / scale).astype(np.int64)
        ys = np.floor((py - origin[1]) / scale).astype(np.int64)
        selected = labels[np.clip(ys, 0, labels.shape[0] - 1)[:, None],
                          np.clip(xs, 0, labels.shape[1] - 1)[None, :]] == index + 1
        return (selected & ((ys >= 0) & (ys < labels.shape[0]))[:, None]
                & ((xs >= 0) & (xs < labels.shape[1]))[None, :]).astype(np.float32)
    radius = int(math.ceil(band / scale)) + 3
    lx0 = max(0, int(math.floor((x - origin[0]) / scale)) - radius)
    ly0 = max(0, int(math.floor((y - origin[1]) / scale)) - radius)
    lx1 = min(labels.shape[1], int(math.ceil((px[-1] + pixel_step - origin[0]) / scale)) + radius)
    ly1 = min(labels.shape[0], int(math.ceil((py[-1] + pixel_step - origin[1]) / scale)) + radius)
    if lx1 <= lx0 or ly1 <= ly0:
        return np.zeros((height, width), np.float32)
    mask = (labels[ly0:ly1, lx0:lx1] == index + 1).astype(np.uint8)
    if not mask.any():
        return np.zeros((height, width), np.float32)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    weight = np.clip(0.5 + (inside - outside) * (scale / (2.0 * band)), 0, 1)
    mx = (px - origin[0] + 0.5) / scale - 0.5 - lx0
    my = (py - origin[1] + 0.5) / scale - 0.5 - ly0
    fn = _native_seam_kernel('of_mosaic_sample_separable_bilinear')
    if fn is not None:
        out = np.empty((height, width), np.float32)
        if fn(np.ascontiguousarray(weight, dtype=np.float32),
              mx.astype(np.float32), my.astype(np.float32), out) == 0:
            return out
    return cv2.remap(weight, np.broadcast_to(mx[None, :], (height, width)).astype(np.float32),
                     np.broadcast_to(my[:, None], (height, width)).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
