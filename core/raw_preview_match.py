"""Give a RAW file's embedded camera preview the colours OpenFocus shows.

The camera's embedded JPEG is quick to show, but the camera styles it differently
from the developed sensor data that replaces it. One developed frame per stack is
enough to learn the difference, because a stack shares its camera and light.
"""
import cv2
import numpy as np

from utils.image_utils import to_display_uint8

_FIT_EDGE = 96
_RIDGE = 1e-7
_SHADOW_FLOOR = .05
_TABLE_SIZE = 33


def embedded_raw_source(frame):
    """Return the RAW source whose current preview is the camera's own JPEG, if any."""
    from core.source_frames import ProcessedFrame, SourceFrame
    while isinstance(frame, ProcessedFrame):
        frame = frame.source
    return frame if isinstance(frame, SourceFrame) and frame._preview_is_embedded else None


def _terms(pixels):
    b, g, r = (pixels[:, channel] for channel in range(3))
    return np.stack((np.ones_like(b), b, g, r, b * b, g * g, r * r, b * g, b * r, g * r), axis=1)


def _is_bgr8(image):
    return isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3


def _fit_pixels(image, size):
    # Blurring keeps small framing, lens-correction and sharpening differences out of the fit.
    small = cv2.resize(cv2.GaussianBlur(image, (0, 0), 3), size, interpolation=cv2.INTER_AREA)
    return small.reshape(-1, 3).astype(np.float32) / 255


def _colour_table(coefficients):
    """Tabulate the mapping so a preview needs a single native call.

    Each separate array operation would hand Python's lock to a busy render thread and
    wait for it again, which can freeze the window for hundreds of milliseconds.
    """
    from PIL import ImageFilter
    axis = np.linspace(0, 1, _TABLE_SIZE, dtype=np.float32)
    third, second, first = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack((first, second, third), axis=-1).reshape(-1, 3)
    return ImageFilter.Color3DLUT(_TABLE_SIZE, np.clip(grid + _terms(grid) @ coefficients, 0, 1).ravel().tolist())


class RawPreviewMatch:
    """A colour mapping for one stack; without a table previews stay as the camera made them."""

    def __init__(self, paths, table=None):
        self.paths, self.table = frozenset(paths), table

    def covers(self, source):
        return source.path in self.paths

    def apply(self, frame, image):
        source = embedded_raw_source(frame)
        if self.table is None or source is None or not self.covers(source) or not _is_bgr8(image):
            return image
        from PIL import Image
        # The table was built in BGR order, so the channel names Pillow assumes do not matter.
        return np.array(Image.fromarray(image).filter(self.table))


def fit_raw_preview_match(embedded, developed, paths):
    """Fit the camera's preview colours to the developed ones."""
    if not _is_bgr8(embedded) or not _is_bgr8(developed):
        return RawPreviewMatch(paths)
    h, w = embedded.shape[:2]
    factor = min(1., _FIT_EDGE / max(h, w))
    size = max(1, round(w * factor)), max(1, round(h * factor))
    source, target = _fit_pixels(embedded, size), _fit_pixels(developed, size)
    # Judge errors relative to brightness: a small miss in a dark background visibly shifts its saturation.
    weight = 1 / (target.mean(axis=1, keepdims=True).astype(np.float64) + _SHADOW_FLOOR)
    weight /= np.sqrt(np.mean(weight * weight))
    terms, residual = _terms(source) * weight, (target - source) * weight
    count = len(terms)
    coefficients = np.linalg.solve(
        terms.T @ terms / count + _RIDGE * np.eye(terms.shape[1]), terms.T @ residual / count)
    return RawPreviewMatch(paths, _colour_table(coefficients.astype(np.float32)))


def develop_raw_preview_match(frame, paths):
    """Develop one bounded RAW frame and learn its stack's preview colours."""
    from core.raw_look import finish_raw_look, frame_look
    from core.source_frames import _decode_raw_preview, ensure_preview
    developed = finish_raw_look(_decode_raw_preview(frame, None, develop=True), frame_look(frame))
    return fit_raw_preview_match(ensure_preview(frame), to_display_uint8(developed), paths)
