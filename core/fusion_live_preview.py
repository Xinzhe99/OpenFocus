"""Sample the focus positions produced during OpenFocus fusion."""
from functools import lru_cache
from time import monotonic

import numpy as np

from utils.logging_setup import get_logger


LIVE_PREVIEW_EDGE = 512
_MIN_EMIT_INTERVAL = 0.25
PREVIEW_MODE_FRAMES = 0
PREVIEW_MODE_BLEND = 1
PREVIEW_MODE_TILES = 2
_LOG = get_logger(__name__)


def preview_shape(height, width):
    edge = max(height, width)
    if edge <= LIVE_PREVIEW_EDGE:
        return height, width
    scale = LIVE_PREVIEW_EDGE / edge
    return max(1, round(height * scale)), max(1, round(width * scale))


@lru_cache(maxsize=4)
def _sample_axes(height, width):
    rows, cols = preview_shape(height, width)
    y = (2 * np.arange(rows, dtype=np.intp) + 1) * height // (2 * rows)
    x = (2 * np.arange(cols, dtype=np.intp) + 1) * width // (2 * cols)
    return y[:, None], x[None, :]


def _sample(plane):
    if max(plane.shape) <= LIVE_PREVIEW_EDGE:
        return plane
    return plane[_sample_axes(*plane.shape)]


class LiveFusionPreview:
    """Publish bounded grayscale maps with a fixed scale across the stack."""

    def __init__(self, sink):
        self._sink = sink
        self._best = None
        self._layers = None
        self._seen = -1
        self._blend_seen = -1
        self._tile_seen = 0
        self._next_emit = -float('inf')

    def ready(self):
        return self._sink is not None and monotonic() >= self._next_emit

    def tracks(self):
        return self._sink is not None

    def update_best(self, best, index, total, *, sampled=False):
        """Track layer changes from the cumulative maximum used by A and C."""
        if not self.tracks():
            return
        try:
            scores = best if sampled else _sample(best)
            if self._best is None or index == 0:
                self._best = scores.copy()
                self._layers = np.zeros(scores.shape, dtype=np.uint8)
            else:
                shade = round(255 * index / max(1, total - 1))
                np.copyto(self._layers, np.uint8(shade), where=scores > self._best)
                np.copyto(self._best, scores)
            if self.ready() and index > self._seen:
                self._seen = index
                self._publish(self._layers, index, total)
        except MemoryError:
            self.unavailable()

    def show_positions(self, positions, index, total, maximum, *, sampled=False):
        if not self.ready() or index <= self._seen:
            return
        try:
            if not sampled:
                positions = _sample(positions)
            gray = positions * np.float32(255 / max(1, maximum))
            np.minimum(gray, 255, out=gray)
            np.rint(gray, out=gray)
            self._seen = index
            self._publish(gray.astype(np.uint8), index, total)
        except MemoryError:
            self.unavailable()

    def show_blend(self, depth, index, total):
        """Reveal the layer shades as reconstruction reaches each pixel."""
        if not self.ready() or index <= self._blend_seen:
            return
        try:
            step = 65535 // (total - 1)
            positions = _sample(depth)
            # Reveal the fixed depth shade with the same two-layer coverage
            # used by the merge. Completed pixels retain their focus detail.
            coverage = positions.astype(np.int32)
            np.subtract((index + 1) * step, coverage, out=coverage)
            np.clip(coverage, 0, step, out=coverage)
            gray = positions * np.float32(255 / (step * (total - 1)))
            gray *= coverage
            gray *= np.float32(1 / step)
            np.minimum(gray, 255, out=gray)
            np.rint(gray, out=gray)
            self._blend_seen = index
            self._publish(gray.astype(np.uint8), index, total, blending=True)
        except MemoryError:
            self.unavailable()

    def show_tiles(self, gray, done, total, *, sampled=False):
        """Publish a tiled assembly snapshot with tile progress instead of frame progress."""
        if not self.ready() or done <= self._tile_seen:
            return
        try:
            tile_map = gray if sampled else _sample(gray)
            arr = np.asarray(tile_map)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            self._tile_seen = done
            self._publish(arr, done - 1, total, blending=PREVIEW_MODE_TILES)
        except MemoryError:
            self.unavailable()

    def _publish(self, gray, index, total, *, blending=False):
        self._sink(gray, index + 1, total, blending)
        self._next_emit = monotonic() + _MIN_EMIT_INTERVAL

    def unavailable(self):
        _LOG.warning('Could not continue displaying the live focus map', exc_info=True)
        self._sink = self._best = self._layers = None


class TileLivePreview(LiveFusionPreview):
    """Capture the latest bounded preview map for a single fusion tile."""

    def __init__(self) -> None:
        super().__init__(self._capture)
        self.latest_gray: np.ndarray | None = None

    def ready(self) -> bool:
        return self._sink is not None

    def _capture(self, gray: np.ndarray, _index: int, _total: int, _blending: bool) -> None:
        self.latest_gray = gray.copy()
