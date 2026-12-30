"""Fast, low-RAM, defocus- and exposure-invariant static-stack motion scoring.

Samples a small bounded set of frames (default K=5) at <=160 px grayscale,
applies low-pass smoothing to suppress Z-defocus edge changes, normalizes
per-frame luminance to ignore exposure drift, and scores structural displacement
on an intuitive [0, 100] scale (0 = static, ~7-14 = static microscopy stack,
25+ = noticeable motion, 40+ = severe motion artifacts).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from core import _native
from utils.logging_setup import get_logger

logger = get_logger(__name__)

MOTION_MIN = 5
MOTION_MAX = 100
MOTION_PRESET_STRICT = 15
MOTION_PRESET_BALANCED = 25
MOTION_PRESET_RELAXED = 40
DEFAULT_MAX_MOTION = MOTION_PRESET_BALANCED
SAMPLE_FRAMES = 5
THUMB_MAX_EDGE = 160

_JPEG_EXTS = frozenset((".jpg", ".jpeg", ".jpe", ".jfif"))
_FAST_CV2_EXTS = frozenset((".png", ".bmp", ".webp", ".ppm", ".pgm", ".pbm", ".pnm"))


@dataclass(frozen=True)
class BatchMotionFilter:
    """Configuration for skipping non-static stacks in batch processing."""

    enabled: bool = False
    max_motion: float = float(DEFAULT_MAX_MOTION)
    keep_keys: tuple[str, ...] = ()

    def normalized(self) -> "BatchMotionFilter":
        threshold = min(float(MOTION_MAX), max(float(MOTION_MIN), float(self.max_motion)))
        seen: dict[str, None] = {}
        for k in self.keep_keys:
            if k:
                seen[str(k)] = None
        return BatchMotionFilter(
            enabled=bool(self.enabled),
            max_motion=threshold,
            keep_keys=tuple(seen.keys()),
        )

    def should_skip(self, key: str, score: Optional[float]) -> bool:
        if not self.enabled or score is None:
            return False
        if key and key in self.keep_keys:
            return False
        return float(score) > float(self.max_motion)

    def to_dict(self) -> dict[str, Any]:
        norm = self.normalized()
        return {
            "enabled": norm.enabled,
            "max_motion": norm.max_motion,
            "keep_keys": list(norm.keep_keys),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "BatchMotionFilter":
        if isinstance(data, cls):
            return data.normalized()
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            max_motion=float(data.get("max_motion", DEFAULT_MAX_MOTION) or DEFAULT_MAX_MOTION),
            keep_keys=tuple(str(k) for k in (data.get("keep_keys") or ()) if k),
        ).normalized()


def source_cache_key(source: Any) -> str:
    """Canonical cache/override key for a folder, video file, OME group, or split stack."""
    if isinstance(source, str):
        return os.path.normcase(os.path.abspath(source))
    if isinstance(source, Sequence) and source:
        first = source[0]
        if isinstance(first, (tuple, list)) and first:
            return f"split:{os.path.normcase(os.path.abspath(str(first[0])))}:{len(source)}"
        return f"paths:{os.path.normcase(os.path.abspath(str(first)))}:{len(source)}"
    return str(source)


def _check_cancel(should_cancel: Optional[Callable[[], bool]]) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("Motion scan cancelled")


def _to_gray_thumb(image: Optional[np.ndarray], max_edge: int = THUMB_MAX_EDGE) -> Optional[np.ndarray]:
    if image is None or image.size == 0:
        return None
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2GRAY)
        else:
            arr = arr[..., 0]
    elif arr.ndim != 2:
        return None
    if arr.dtype == np.uint16:
        arr = (arr >> 8).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest > max_edge:
        scale = max_edge / float(longest)
        arr = cv2.resize(
            arr,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _read_image_thumb(path: str, *, max_edge: int = THUMB_MAX_EDGE,
                      should_cancel: Optional[Callable[[], bool]] = None) -> Optional[np.ndarray]:
    """Decode one still image to a tiny <=160 px uint8 grayscale thumbnail with bounded RAM."""
    _check_cancel(should_cancel)
    ext = os.path.splitext(path)[1].lower()
    if ext in _JPEG_EXTS:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size:
            decoded = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_8)
            if decoded is not None:
                return _to_gray_thumb(decoded, max_edge)
    elif ext in _FAST_CV2_EXTS:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size:
            decoded = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if decoded is not None:
                return _to_gray_thumb(decoded, max_edge)
    # Fallback through unified OpenFocus source preview scanner (handles TIFF, BigTIFF, RAW, HEIC, 16-bit).
    try:
        from core import source_frames
        frames = source_frames.scan_source(path, scale=1.0, header_only=False, should_cancel=should_cancel)
        if frames:
            preview = frames[0].preview_image()
            if preview is not None:
                return _to_gray_thumb(preview, max_edge)
            full = frames[0].load(should_cancel=should_cancel)
            return _to_gray_thumb(full, max_edge)
    except InterruptedError:
        raise
    except Exception:
        logger.debug("Motion thumbnail fallback failed for %s", path, exc_info=True)
        return None
    return None


def _box_blur_5x5_py(arr: np.ndarray) -> np.ndarray:
    return cv2.boxFilter(arr, ddepth=cv2.CV_32F, ksize=(5, 5), borderType=cv2.BORDER_REPLICATE)


def score_thumbnails(thumbs: Sequence[np.ndarray]) -> Optional[float]:
    """Compute motion score in [0, 100] from K grayscale uint8 thumbnails."""
    valid = [t for t in thumbs if t is not None and t.ndim == 2 and t.size > 0]
    if len(valid) < 2:
        return None
    ref_h, ref_w = valid[0].shape[:2]
    aligned = [
        t if t.shape[:2] == (ref_h, ref_w)
        else cv2.resize(t, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        for t in valid
    ]
    cube = np.ascontiguousarray(np.stack(aligned, axis=0), dtype=np.uint8)

    native_fn = _native.misc_kernel("of_stack_motion_score")
    if native_fn is not None:
        return float(native_fn(cube))

    normed = []
    for i in range(cube.shape[0]):
        blurred = _box_blur_5x5_py(_box_blur_5x5_py(cube[i].astype(np.float32)))
        mean = float(blurred.mean())
        std = float(blurred.std())
        normed.append(np.zeros_like(blurred) if std < 1e-3 else (blurred - mean) / std)
    pairs = [(i, i + 1) for i in range(len(normed) - 1)]
    if len(normed) >= 3:
        pairs.append((0, len(normed) - 1))
    max_ncc_diff = 0.0
    max_p95_diff = 0.0
    for i, j in pairs:
        a, b = normed[i], normed[j]
        ncc = float(np.mean(a * b))
        max_ncc_diff = max(max_ncc_diff, max(0.0, 1.0 - ncc))
        max_p95_diff = max(max_p95_diff, float(np.percentile(np.abs(a - b), 95)))
    raw = 0.55 * max_ncc_diff + 0.45 * (max_p95_diff / 3.0)
    return float(np.clip(raw * 100.0, 0.0, 100.0))


def _sample_indices(total: int, count: int = SAMPLE_FRAMES) -> list[int]:
    if total <= 0:
        return []
    k = min(max(2, int(count)), total)
    return sorted(set(int(i) for i in np.linspace(0, total - 1, k, dtype=int)))


def score_image_files(paths: Sequence[str], *, max_frames: int = SAMPLE_FRAMES,
                      should_cancel: Optional[Callable[[], bool]] = None) -> Optional[float]:
    """Score a sequence of image file paths by sampling up to ``max_frames`` thumbnails."""
    if len(paths) < 2:
        return None
    thumbs = []
    for idx in _sample_indices(len(paths), max_frames):
        _check_cancel(should_cancel)
        thumb = _read_image_thumb(paths[idx], should_cancel=should_cancel)
        if thumb is not None:
            thumbs.append(thumb)
    return score_thumbnails(thumbs)


def score_video_file(path: str, *, max_frames: int = SAMPLE_FRAMES,
                     frame_range: Any = None,
                     should_cancel: Optional[Callable[[], bool]] = None) -> Optional[float]:
    """Score a video focus stack with fast sequential grab() (no GOP re-decode penalty)."""
    _check_cancel(should_cancel)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 2:
            return None
        lo, hi = 0, total
        if frame_range is not None and getattr(frame_range, "is_active", False):
            try:
                sl = frame_range.resolve_slice(total, min_frames=2)
                lo, hi = sl.start or 0, sl.stop if sl.stop is not None else total
            except Exception:
                logger.debug("Frame range slice fallback during video motion scan", exc_info=True)
                lo, hi = 0, total
        span = hi - lo
        if span < 2:
            return None
        want = [lo + i for i in _sample_indices(span, max_frames)]
        want_set = set(want)
        max_idx = want[-1]
        thumbs = []
        # Sequential grab() avoids FFmpeg MKV GOP re-decode overhead (~8.8x faster than seeking).
        if max_idx <= 120:
            for i in range(max_idx + 1):
                _check_cancel(should_cancel)
                if not cap.grab():
                    break
                if i in want_set:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        thumb = _to_gray_thumb(frame)
                        if thumb is not None:
                            thumbs.append(thumb)
        else:
            for i in want:
                _check_cancel(should_cancel)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if ok and frame is not None:
                    thumb = _to_gray_thumb(frame)
                    if thumb is not None:
                        thumbs.append(thumb)
        return score_thumbnails(thumbs)
    finally:
        cap.release()


def score_ome_group(tif, group, *, max_frames: int = SAMPLE_FRAMES,
                    frame_range: Any = None,
                    should_cancel: Optional[Callable[[], bool]] = None) -> Optional[float]:
    """Score one OME-TIFF Z-stack group by sampling up to ``max_frames`` Z-planes."""
    depth = int(getattr(group.series, "depth", 0) or 0)
    if depth < 2:
        return None
    lo, hi = 0, depth
    if frame_range is not None and getattr(frame_range, "is_active", False):
        try:
            sl = frame_range.resolve_slice(depth, min_frames=2)
            lo, hi = sl.start or 0, sl.stop if sl.stop is not None else depth
        except Exception:
            logger.debug("Frame range slice fallback during OME motion scan", exc_info=True)
            lo, hi = 0, depth
    if hi - lo < 2:
        return None
    from core.ome_tiff import read_ome_plane
    thumbs = []
    for z in (lo + i for i in _sample_indices(hi - lo, max_frames)):
        _check_cancel(should_cancel)
        try:
            plane = read_ome_plane(tif, group, z)
        except Exception:
            logger.debug("Skipping unreadable OME plane %d during motion scan", z, exc_info=True)
            continue
        thumb = _to_gray_thumb(plane)
        if thumb is not None:
            thumbs.append(thumb)
    return score_thumbnails(thumbs)


def score_batch_source(source: Any, *, exclude_paths: Sequence[str] = (),
                       frame_range: Any = None,
                       should_cancel: Optional[Callable[[], bool]] = None) -> Optional[float]:
    """Score a batch source: image folder, video file, or explicit sequence of image paths."""
    _check_cancel(should_cancel)
    if isinstance(source, str):
        from core.video_import import is_video_file
        if os.path.isfile(source):
            if is_video_file(source):
                return score_video_file(source, frame_range=frame_range, should_cancel=should_cancel)
            return None
        if os.path.isdir(source):
            from core.image_loader import ImageStackLoader
            from utils.sorting import natural_sort_key
            loader = ImageStackLoader()
            files = sorted(
                loader.folder_image_files(source, exclude_paths),
                key=lambda item: natural_sort_key(item[0]),
            )
            paths = [p for _, p in files]
            if frame_range is not None and getattr(frame_range, "is_active", False):
                try:
                    paths = list(frame_range.slice_sequence(paths, min_frames=2))
                except Exception:
                    logger.debug("Frame range slice fallback during folder motion scan", exc_info=True)
            return score_image_files(paths, should_cancel=should_cancel)
        return None
    if isinstance(source, Sequence):
        paths = [str(item[0]) if isinstance(item, (tuple, list)) else str(item) for item in source]
        if frame_range is not None and getattr(frame_range, "is_active", False):
            try:
                paths = list(frame_range.slice_sequence(paths, min_frames=2))
            except Exception:
                logger.debug("Frame range slice fallback during split motion scan", exc_info=True)
        return score_image_files(paths, should_cancel=should_cancel)
    return None
