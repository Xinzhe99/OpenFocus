"""Immutable provenance for a rendered fusion result."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from threading import Lock
import time
from typing import TYPE_CHECKING, Iterable, Optional, Sequence, Tuple
import uuid

if TYPE_CHECKING:
    from utils.sensor_cleanup import DefectRepairReport

import cv2
import numpy as np
from core.algorithms import alignment_steps
from core.frame_storage import create_frame, frame_region, is_mapped_frame, store_frame
from core.source_coverage import SourceCoverage
from core.source_frames import (
    ProcessedFrame,
    SourceFrame as LazySourceFrame,
    crop_frame,
    resolve_frame,
    store_preview,
    without_retained_pixels,
)


@dataclass(frozen=True, eq=False)
class _SourceRegion(LazySourceFrame):
    source: object = None
    region: tuple = ()

    def full_resolution(self, *, should_cancel=None):
        _check_cancel(should_cancel)
        x, y, width, height = self.region
        image = resolve_frame(self.source, should_cancel=should_cancel)
        _check_cancel(should_cancel)
        return image[y:y + height, x:x + width]


def display_image(image):
    """Bounded display pixels for a lazy frame, working with or without PyQt6."""
    try:
        from utils.frame_pixels import preview_pixels
    except ImportError:
        from core.source_frames import display_image as direct
        return direct(image)
    return preview_pixels(image)


def _source_region(image, x, y, width, height):
    if not isinstance(image, (LazySourceFrame, ProcessedFrame)):
        return image[y:y + height, x:x + width]
    width, height = min(width, image.shape[1] - x), min(height, image.shape[0] - y)
    if width <= 0 or height <= 0:
        return np.empty((0, 0) + image.shape[2:], dtype=image.dtype)
    if isinstance(image, ProcessedFrame):
        return crop_frame(image, x, y, width, height)
    crop = _sample_source_region(display_image(image), image.shape, x, y, width, height)
    values = {item.name: getattr(image, item.name) for item in fields(LazySourceFrame)}
    values.update(shape=(height, width) + image.shape[2:], preview=store_preview(crop),
                  source=image, region=(x, y, width, height))
    return _SourceRegion(**values)


def _sample_source_region(preview, source_shape, x, y, width, height):
    sx, sy = preview.shape[1] / source_shape[1], preview.shape[0] / source_shape[0]
    pw, ph = max(1, round(width * sx)), max(1, round(height * sy))
    if sx == sy == 1:
        return preview[y:y + height, x:x + width]
    dx, dy = width * sx / pw, height * sy / ph
    inverse = np.array([[dx, 0., x * sx + (dx - 1.) / 2.], [0., dy, y * sy + (dy - 1.) / 2.]])
    return cv2.warpAffine(preview, inverse, (pw, ph),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def new_context_id() -> str:
    return uuid.uuid4().hex


@dataclass
class SourceFrame:
    """One frame as it participated in a render."""
    frame_id: str
    name: str
    image: np.ndarray
    offset_x: int = 0
    offset_y: int = 0
    aligned: bool = False
    page: Optional[int] = None
    coverage: Optional[SourceCoverage] = None

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    def contains(self, x: float, y: float) -> bool:
        lx, ly = x - self.offset_x, y - self.offset_y
        return 0 <= lx < self.width and 0 <= ly < self.height

    def local_point(self, x: float, y: float) -> Tuple[float, float]:
        return x - self.offset_x, y - self.offset_y

    def valid_mask(self, *, display=None, should_cancel=None) -> Optional[np.ndarray]:
        """Boolean mask in native or display coordinates, or None if all pixels are valid."""
        if not self.aligned:
            return None
        image = self.image if display is None else display
        if self.coverage is not None:
            return self.coverage.mask(self.image.shape, image.shape, should_cancel=should_cancel)
        # Older projects and aligned pixel snapshots may only have the rendered pixels.
        return _alignment_valid_mask(image, should_cancel=should_cancel)


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _has_black_border(color):
    if not color.size:
        return False
    for edge in (color[0], color[-1], color[:, 0], color[:, -1]):
        black = edge == 0
        if (black.all(axis=-1) if color.ndim == 3 else black).any():
            return True
    return False


def _alignment_valid_mask(image: np.ndarray, *, should_cancel=None) -> Optional[np.ndarray]:
    """Mark border-connected all-zero regions as invalid; keep interior black sampleable."""
    _check_cancel(should_cancel)
    image = resolve_frame(image, should_cancel=should_cancel)
    _check_cancel(should_cancel)
    if image.size == 0:
        return None
    color = image[..., :3] if image.ndim == 3 else image
    if not _has_black_border(color):
        return None
    height, width = color.shape[:2]
    padded = np.empty((height + 2, width + 2), np.uint8)
    padded[0, :] = padded[-1, :] = padded[:, 0] = padded[:, -1] = 255
    zero = padded[1:-1, 1:-1]
    if (color.ndim == 2 or color.shape[2] == 3) and color.dtype in (np.uint8, np.uint16, np.float32, np.float64):
        zeros = (0,) * (1 if color.ndim == 2 else 3)
        cv2.inRange(color, zeros, zeros, dst=zero)
    else:
        zero[:] = (np.all(color == 0, axis=2) if color.ndim == 3 else color == 0) * 255
    cv2.floodFill(padded, None, (0, 0), 127, flags=8)
    _check_cancel(should_cancel)
    return zero != 127


@dataclass(frozen=True)
class RegistrationDispatch:
    """Devices used by a completed registration step."""
    method: str
    estimation: str
    warp: str
    resize_accelerator: Optional[str] = None
    resize_fallback: bool = False


@dataclass(frozen=True)
class RegistrationDetails:
    """The original dispatch, and how this result obtained its alignment."""
    dispatch: Tuple[RegistrationDispatch, ...] = ()
    reuse: Optional[str] = None
    applied_warp: Optional[str] = None


@dataclass(frozen=True)
class FusionDetails:
    """Parameters and spatial domain of a completed fusion dispatch."""
    algorithm: str
    input_size: Tuple[int, int]
    parameters: tuple
    options: tuple
    tile_grid: Optional[Tuple[int, int, int]] = None
    defect_repair: Optional[DefectRepairReport] = None
    device: Optional[str] = None
    cpu_fallback: bool = False
    fallback_reasons: Tuple[str, ...] = ()
    tile_request: Optional[Tuple[int, int]] = None
    #: Brightness factor that the render gave each photo, where it knows them all at the end.
    exposure_gains: Optional[tuple] = None


@dataclass(frozen=True)
class RenderedDepth:
    index: np.ndarray
    valid_rect: Tuple[int, int, int, int]
    reverse_order: bool
    parameters: dict
    valid_mask: Optional[np.ndarray] = None


def _exact_fill_bounds(frame, crop):
    """Find a rectangle whose exterior is guaranteed to be warp fill."""
    from functools import partial
    from core.openfocus_alignment import (
        AlignmentTransform, TranslationTransform, apply_alignment, apply_translation,
    )
    from core.registration import PerspectiveWarp, _ORIGINAL_PERSPECTIVE_CALL
    from core.source_frames import _ExposureGain, _unwrap_region_target

    height, width = frame.shape[:2]
    x, y, width, height = crop if crop is not None else (0, 0, width, height)
    while type(frame) is ProcessedFrame:
        region = _unwrap_region_target(frame, x, y, width, height, None, None)
        if region is None:
            return None
        frame, x, y, _, _, _, _ = region
        if type(frame) is not ProcessedFrame:
            return None
        processor = frame.processor
        if not isinstance(processor, _ExposureGain):
            break
        if processor.gain is None or not np.isfinite(processor.gain) or processor.gain <= 0:
            return None
        frame = frame.source
    else:
        return None
    if isinstance(frame.source, ProcessedFrame):
        return None
    if (type(processor) is PerspectiveWarp and PerspectiveWarp.__call__ is _ORIGINAL_PERSPECTIVE_CALL
            and frame.source.dtype in (np.uint8, np.uint16)):
        a, b, tx, c, d, ty, p, q, r = processor.matrix
        if (a != 1 or d != 1 or r != 1 or b != 0 or c != 0 or p != 0 or q != 0
                or not np.isfinite([tx, ty]).all() or int(tx) != tx or int(ty) != ty):
            return None
        src_h, src_w = frame.source.shape[:2]
        left, top, right, bottom = int(tx), int(ty), int(tx) + src_w, int(ty) + src_h
    elif isinstance(processor, partial):
        transform = processor.keywords.get('transform')
        if processor.func is apply_translation and isinstance(transform, TranslationTransform):
            left, top, right, bottom = transform.valid_bounds
        elif processor.func is apply_alignment and isinstance(transform, AlignmentTransform):
            left, top, right, bottom = transform.valid_bounds
            if transform.f8[4] != 0 and not (left <= x and top <= y and x + width <= right and y + height <= bottom):
                return None
        else:
            return None
    else:
        return None
    left, top = max(0, left - x), max(0, top - y)
    right, bottom = min(width, right - x), min(height, bottom - y)
    return (left, top, right, bottom) if left < right and top < bottom else (0, 0, 0, 0)


class RenderAlignmentMask:
    """Accumulate exact aligned validity while fusion borrows source pixels."""

    def __init__(self, frames, crop, should_cancel):
        self._crop = crop
        self._should_cancel = should_cancel
        self._lock = Lock()
        self._mask = None
        self._failed = False
        self._pending = {id(frame): frame for frame in frames}
        self._fill_bounds = {}
        self._intersection = None
        self._domain_shape = None
        for key, frame in self._pending.items():
            _check_cancel(should_cancel)
            if (bounds := _exact_fill_bounds(frame, crop)) is not None:
                self._fill_bounds[key] = bounds
        if self._pending:
            frame = next(iter(self._pending.values()))
            self._domain_shape = frame.shape[:2] if crop is None else (crop[3], crop[2])

    def _accumulate_bounds(self, bounds):
        left, top, right, bottom = bounds
        height, width = self._domain_shape
        if bounds == (0, 0, width, height):
            return
        if self._intersection is not None:
            x0, y0, x1, y1 = self._intersection
            left, top, right, bottom = max(x0, left), max(y0, top), min(x1, right), min(y1, bottom)
        self._intersection = left, top, right, bottom

    def _apply_bounds(self):
        if self._intersection is None:
            return
        left, top, right, bottom = self._intersection
        if self._mask is None:
            self._mask = create_frame(self._domain_shape, np.bool_)
            self._mask[top:bottom, left:right] = True
        self._mask[:top] = False
        self._mask[bottom:] = False
        self._mask[top:bottom, :left] = False
        self._mask[top:bottom, right:] = False
        self._intersection = None

    def _mark_failed(self):
        self._failed = True
        self._mask = None

    def capture(self, frame, pixels):
        key = id(frame)
        if key not in self._pending:
            return
        with self._lock:
            if self._pending.pop(key, None) is None or self._failed:
                return
            if self._crop is not None:
                x, y, width, height = self._crop
                pixels = pixels[y:y + height, x:x + width]
            try:
                _check_cancel(self._should_cancel)
                bounds = self._fill_bounds.pop(key, None)
                if bounds is not None and pixels.shape[:2] == self._domain_shape:
                    left, top, right, bottom = bounds
                    inside = pixels[top:bottom, left:right]
                    if not _has_black_border(inside[..., :3] if inside.ndim == 3 else inside):
                        self._accumulate_bounds(bounds)
                        return
                valid = _alignment_valid_mask(pixels, should_cancel=self._should_cancel)
                if valid is not None:
                    if self._mask is None:
                        self._mask = create_frame(valid.shape, np.bool_)
                        self._mask[:] = valid
                    else:
                        np.logical_and(self._mask, valid, out=self._mask)
            except (OSError, MemoryError):
                self._mark_failed()

    def complete(self):
        """Visit only sources a tiled or cached backend never borrowed whole."""
        for key, frame in list(self._pending.items()):
            if self._failed:
                break
            if (bounds := self._fill_bounds.pop(key, None)) is not None:
                self._pending.pop(key, None)
                self._accumulate_bounds(bounds)
                continue
            try:
                self.capture(frame, resolve_frame(frame, should_cancel=self._should_cancel))
            except (OSError, MemoryError):
                self._mark_failed()
        _check_cancel(self._should_cancel)
        if not self._failed:
            try:
                self._apply_bounds()
            except (OSError, MemoryError):
                self._mark_failed()
        _check_cancel(self._should_cancel)
        if self._mask is not None:
            self._mask.flags.writeable = False
        return self._mask, self._failed


def store_rendered_focus(positions, scale, domain_shape, *, crop=None, transparent=None, should_cancel=None):
    """Normalize merger-owned positions, reusing their mapping when possible."""
    height, width = domain_shape
    x0, y0, x1, y1 = 0, 0, width, height
    if transparent is not None:
        _, _, y0, y1, x0, x1, _ = transparent
    if positions.shape != (y1 - y0, x1 - x0):
        raise ValueError('Merger focus positions do not match the fusion domain')
    x, y, w, h = crop if crop is not None else (0, 0, width, height)
    left, top, right, bottom = max(x, x0), max(y, y0), min(x + w, x1), min(y + h, y1)
    if right <= left or bottom <= top:
        return None
    valid_rect = left - x, top - y, right - left, bottom - top
    if (valid_rect == (0, 0, w, h) and crop is None and positions.dtype == np.float32
            and positions.flags.writeable and is_mapped_frame(positions)):
        index = positions
    else:
        index = create_frame((h, w), np.float32)
    if valid_rect != (0, 0, w, h):
        index[...] = 0
    for row in range(top, bottom, 128):
        _check_cancel(should_cancel)
        stop = min(row + 128, bottom)
        dest = index[row - y:stop - y, left - x:right - x]
        np.divide(positions[row - y0:stop - y0, left - x0:right - x0],
                  np.float32(scale), out=dest, dtype=np.float32)
        np.clip(dest, 0, 1, out=dest)
    return index, valid_rect


@dataclass
class RenderContext:
    """What a result was made from, in result pixel coordinates."""
    context_id: str
    algorithm: str
    alignment_steps: Tuple[str, ...]
    width: int
    height: int
    dtype: np.dtype
    frames: Tuple[SourceFrame, ...]
    roi_rect: Optional[Tuple[int, int, int, int]] = None
    roi_mode: Optional[str] = None
    parent_output_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    pixel_size_um: Optional[float] = None
    source_px_um: Optional[float] = None
    source_scale_factor: float = 1.0
    source_indices: Tuple[int, ...] = ()
    source_revision: int = 0
    source_content_revision: Optional[int] = None
    parameters: dict = field(default_factory=dict)
    icc_profile: bytes = b""
    #: Raw EXIF of the first participating source, snapshotted at publish time.
    source_exif: bytes = b""
    #: Raw EXIF per context frame, same order as ``frames``.
    frame_exif: Tuple[bytes, ...] = ()
    frame_icc_profiles: Tuple[bytes, ...] = ()
    linear_dng_metadata: object = None
    source_paths: Tuple[str, ...] = ()
    rendered_depth: Optional[RenderedDepth] = None
    fusion_details: Optional[FusionDetails] = None
    registration_details: Optional[RegistrationDetails] = None
    #: Where masks kept which photos out (``fusion_masks.SourceExclusions``), in pixels of the frames.
    source_exclusions: object = None

    @property
    def alignment(self) -> str:
        if self.alignment_steps:
            return "+".join(self.alignment_steps)
        return "cached" if any(frame.aligned for frame in self.frames) else "none"

    @property
    def source_count(self) -> int:
        return len(self.frames)

    def frame_at(self, index: int) -> SourceFrame:
        return self.frames[index]

    def iter_frames(self) -> Iterable[SourceFrame]:
        return iter(self.frames)

    def matches_stack(self, revision, indices, *, content_revision=None):
        if self.source_indices != tuple(indices):
            return False
        if self.source_revision == revision:
            return True
        return (content_revision is not None and self.source_content_revision is not None
                and self.source_content_revision == content_revision)

    def matches_registration(self, alignment, parameters, downscale, reverse):
        steps = alignment_steps(alignment)
        if steps != self.alignment_steps or bool(steps) != any(f.aligned for f in self.frames):
            return False
        if not steps:
            return True
        from core.workers import _ordered_openfocus_registration
        return (self.parameters.get('registration_parameters') == parameters
                and self.parameters.get('reg_downscale_width') == downscale
                and _ordered_openfocus_registration(
                    steps, self.algorithm, self.parameters.get('sort_mode')) == reverse)

    def same_depth_domain(self, other):
        """Both maps must refer to the same registered frame grid and order."""
        from core.workers import _ordered_openfocus_registration
        return (self.matches_stack(other.source_revision, other.source_indices)
                and (self.width, self.height, self.dtype) == (other.width, other.height, other.dtype)
                and self.roi_rect == other.roi_rect
                and (self.roi_rect is None or self.roi_mode == other.roi_mode)
                and len(self.frames) == len(other.frames)
                and all((a.frame_id, a.name, a.aligned, a.width, a.height, a.offset_x, a.offset_y) ==
                        (b.frame_id, b.name, b.aligned, b.width, b.height, b.offset_x, b.offset_y)
                        for a, b in zip(self.frames, other.frames))
                and self.parameters.get('defect_mask_path') == other.parameters.get('defect_mask_path')
                and bool(self.parameters.get('auto_defect_repair')) == bool(
                    other.parameters.get('auto_defect_repair'))
                and not self.parameters.get('defect_mask_path')
                and self.matches_registration(
                    other.alignment_steps, other.parameters.get('registration_parameters'),
                    other.parameters.get('reg_downscale_width'),
                    _ordered_openfocus_registration(
                        other.alignment_steps, other.algorithm, other.parameters.get('sort_mode'))))

    def matching_depth(self, method, parameters):
        depth = self.rendered_depth
        return depth if depth is not None and self.algorithm == method and depth.parameters == parameters else None


def _clamp_roi(roi_rect, shape: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
    if roi_rect is None:
        return None
    h, w = shape[:2]
    try:
        rx, ry, rw, rh = (int(float(v)) for v in roi_rect)
    except (TypeError, ValueError):
        return None
    from utils.validators import intersect_roi
    region = intersect_roi(rx, ry, rw, rh, w, h)
    if region is None:
        raise ValueError(f"ROI ({rx}, {ry}, {rw}x{rh}) does not intersect the image {w}x{h}")
    return region


def _frame_name(names: Sequence[str], index: int) -> str:
    return str(names[index]) if 0 <= index < len(names) and names[index] else f"frame_{index + 1:04d}"


def _pad_bytes_tuple(seq: Optional[Sequence[bytes]], count: int) -> Tuple[bytes, ...]:
    items = tuple(seq or ())
    return (items + (b"",) * count)[:count]


def build_render_context(
    processed_images: Sequence[np.ndarray],
    result: np.ndarray,
    *,
    filenames: Optional[Sequence[str]] = None,
    algorithm: str = "unknown",
    alignment_options: Optional[Sequence[str]] = None,
    aligned: bool = False,
    roi_rect=None,
    roi_mode: Optional[str] = None,
    parent_output_id: Optional[str] = None,
    pixel_size_um: Optional[float] = None,
    source_px_um: Optional[float] = None,
    source_scale_factor: float = 1.0,
    source_indices: Optional[Sequence[int]] = None,
    source_revision: int = 0,
    source_content_revision: Optional[int] = None,
    parameters: Optional[dict] = None,
    frame_ids: Optional[Sequence[str]] = None,
    icc_profile: bytes = b"",
    source_exif: bytes = b"",
    frame_exif: Optional[Sequence[bytes]] = None,
    frame_icc_profiles: Optional[Sequence[bytes]] = None,
    linear_dng_metadata=None,
    source_paths: Optional[Sequence[str]] = None,
    rendered_depth: Optional[dict] = None,
    fusion_details: Optional[FusionDetails] = None,
    registration_details: Optional[RegistrationDetails] = None,
    source_exclusions=None,
    fusion_color=None,
    should_cancel=None,
) -> Optional[RenderContext]:
    """Build the provenance context for one completed fusion."""
    if result is None or not processed_images:
        return None
    frames_in = [without_retained_pixels(image) for image in processed_images]
    if not frames_in or not isinstance(frames_in[0], (np.ndarray, LazySourceFrame, ProcessedFrame)):
        return None
    names = list(filenames or [])
    result_h, result_w = result.shape[:2]
    roi = _clamp_roi(roi_rect, frames_in[0].shape[:2])
    paste = roi is not None and roi_mode == "paste"
    frames = []
    for index, image in enumerate(frames_in):
        _check_cancel(should_cancel)
        if image is None or not isinstance(image, (np.ndarray, LazySourceFrame, ProcessedFrame)):
            return None
        ox = oy = 0
        source = image
        if roi is not None:
            rx, ry, rw, rh = roi
            source = _source_region(image, rx, ry, rw, rh)
            if paste:
                ox, oy = rx, ry
        sh, sw = source.shape[:2]
        if not paste:
            if sw < result_w or sh < result_h:
                return None
            if (sw, sh) != (result_w, result_h):
                source = _source_region(source, 0, 0, result_w, result_h)
        else:
            if ox + sw > result_w:
                source = _source_region(source, 0, 0, max(1, result_w - ox), source.shape[0])
            if oy + sh > result_h:
                source = _source_region(source, 0, 0, source.shape[1], max(1, result_h - oy))
        if source.size == 0:
            return None
        if source is not image:
            if is_mapped_frame(source):
                with frame_region(source) as crop:
                    source = store_frame(crop)
            elif isinstance(source, np.ndarray):
                source = source.copy()
        if fusion_color is not None:
            source = fusion_color.frame(source, index)
        name = _frame_name(names, index)
        fid = str(frame_ids[index]) if frame_ids is not None and index < len(frame_ids) else f"{index}:{name}"
        frames.append(SourceFrame(frame_id=fid, name=name, image=source,
                                  offset_x=ox, offset_y=oy, aligned=bool(aligned),
                                  coverage=SourceCoverage.from_frame(source) if aligned else None))
        _check_cancel(should_cancel)

    frame_exif_t = _pad_bytes_tuple(frame_exif, len(frames))
    source_exif_b = bytes(source_exif or (frame_exif_t[0] if frame_exif_t else b""))
    frame_icc_t = _pad_bytes_tuple(frame_icc_profiles, len(frames))
    if fusion_color is not None:
        icc_profile = fusion_color.output_profile
        frame_icc_t = (icc_profile,) * len(frames)
    depth = None
    if (rendered_depth is not None and len(frames) == rendered_depth['frame_count']
            and algorithm == rendered_depth['method'] and roi == rendered_depth['roi_rect']):
        idx_arr = rendered_depth['index']
        origin = frames[0].offset_x, frames[0].offset_y
        if all(f.image.shape[:2] == idx_arr.shape and (f.offset_x, f.offset_y) == origin for f in frames):
            depth = RenderedDepth(idx_arr, rendered_depth['valid_rect'], rendered_depth['reverse_order'],
                                  rendered_depth['parameters'], rendered_depth.get('valid_mask'))
    return RenderContext(
        context_id=new_context_id(), algorithm=str(algorithm or "unknown"),
        alignment_steps=alignment_steps(alignment_options or ()),
        width=int(result_w), height=int(result_h), dtype=np.dtype(result.dtype),
        frames=tuple(frames), roi_rect=roi, roi_mode=roi_mode, parent_output_id=parent_output_id,
        pixel_size_um=pixel_size_um, source_px_um=source_px_um, source_scale_factor=source_scale_factor,
        source_indices=tuple(source_indices or range(len(frames))),
        source_revision=source_revision, source_content_revision=source_content_revision,
        parameters=dict(parameters or {}), icc_profile=icc_profile,
        source_exif=source_exif_b, frame_exif=frame_exif_t, frame_icc_profiles=frame_icc_t,
        linear_dng_metadata=linear_dng_metadata,
        source_paths=tuple(str(p) if p else "" for p in (source_paths or ())),
        rendered_depth=depth, fusion_details=fusion_details, registration_details=registration_details,
        source_exclusions=source_exclusions,
    )
