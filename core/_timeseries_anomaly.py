"""Fast, low-RAM temporal inter-stack anomaly / occlusion scoring for time-series comparison.

Detects frames whose fused appearance deviates sharply from their local temporal
neighborhood (e.g. drifting leaves, floating algae, passing organisms, sudden
illumination flashes, blackouts, or severe motion-corrupted stacks), while staying
immune to slow natural scene evolution across hours of microscopy capture.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

ANOMALY_MIN = 5
ANOMALY_MAX = 100
ANOMALY_PRESET_STRICT = 18
ANOMALY_PRESET_BALANCED = 28
ANOMALY_PRESET_RELAXED = 45
DEFAULT_MAX_ANOMALY = ANOMALY_PRESET_BALANCED

# Downsampled working resolution for temporal median baseline (64x48x3 float32 = 36 KB/frame)
_THUMB_MAX_EDGE = 96
# Guard gap around index t so a leaf lingering for 2-4 consecutive frames cannot pollute its own baseline.
_INNER_GAP = 2
_OUTER_RADIUS = 8
_JPEG_EXTS = frozenset((".jpg", ".jpeg", ".jpe", ".jfif"))
_FAST_CV2_EXTS = frozenset((".png", ".bmp", ".webp", ".ppm", ".pgm", ".pbm", ".pnm"))
# Above this frame count, cooperative cancellation checks beat native bulk scoring.
_NATIVE_CANCEL_FRAME_LIMIT = 512


def _check_cancel(should_cancel: Optional[Callable[[], bool]]) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("Temporal anomaly scan cancelled")


def read_fused_thumb_rgb(path: str, *, max_edge: int = _THUMB_MAX_EDGE,
                         should_cancel: Optional[Callable[[], bool]] = None) -> Optional[np.ndarray]:
    """Read one fused frame into a compact low-pass smoothed uint8 BGR thumbnail."""
    _check_cancel(should_cancel)
    ext = os.path.splitext(path)[1].lower()
    img = None
    try:
        if ext in _JPEG_EXTS:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size:
                img = cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_8)
        elif ext in _FAST_CV2_EXTS:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size:
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            from core._timeseries_scan import decode_still, to_bgr8
            img = to_bgr8(decode_still(path))
    except InterruptedError:
        raise
    except Exception:
        logger.debug("Temporal anomaly thumbnail decode failed for %s", path, exc_info=True)
        return None
    if img is None or img.size == 0:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_edge:
        s = max_edge / float(longest)
        img = cv2.resize(
            img,
            (max(16, int(round(w * s))), max(16, int(round(h * s)))),
            interpolation=cv2.INTER_AREA,
        )
    # Mild 3x3 smoothing suppresses sensor noise / micro-jitter while preserving leaves & occlusions.
    return np.ascontiguousarray(cv2.blur(img, (3, 3)), dtype=np.uint8)


def _native_temporal_anomaly():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_timeseries_temporal_anomaly", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _split_neighbors(idx: int, total: int, valid_mask: np.ndarray,
                     inner_gap: int = _INNER_GAP, outer_radius: int = _OUTER_RADIUS) -> tuple[list[int], list[int]]:
    if total <= 1:
        return [], []
    left = [j for j in range(max(0, idx - outer_radius), max(0, idx - inner_gap)) if valid_mask[j]]
    right = [j for j in range(min(total, idx + inner_gap + 1), min(total, idx + outer_radius + 1)) if valid_mask[j]]
    if len(left) >= 2 and len(right) >= 2:
        return left, right
    # Near sequence boundaries (or very short sequences), shrink guard gap to 1 so
    # the available side keeps enough clean samples and stays temporally close to idx.
    gap = 1
    b_left = [j for j in range(max(0, idx - outer_radius), max(0, idx - gap)) if valid_mask[j]]
    b_right = [j for j in range(min(total, idx + gap + 1), min(total, idx + outer_radius + 1)) if valid_mask[j]]
    if len(b_left) + len(b_right) >= 3:
        return b_left, b_right
    fallback = [j for j in range(max(0, idx - outer_radius), min(total, idx + outer_radius + 1)) if j != idx and valid_mask[j]]
    return fallback, []


def score_temporal_thumbnails(thumbs: Sequence[Optional[np.ndarray]], *,
                              should_cancel: Optional[Callable[[], bool]] = None) -> list[Optional[float]]:
    """Score each frame's inter-stack temporal dissimilarity in [0, 100] against its local rolling median.

    Uses a guard-gapped two-sided neighborhood ``[t-8..t-3] U [t+3..t+8]`` whose
    balanced midpoint cancels smooth illumination or biological drift while
    highlighting transient occlusions (drifting leaves, floating debris, flashes)
    even when they persist for 2-5 consecutive frames.
    """
    total = len(thumbs)
    if total < 2:
        return [0.0 if t is not None else None for t in thumbs]

    valid_shapes = [t.shape[:2] for t in thumbs if t is not None and t.ndim == 3 and t.size > 0]
    if len(valid_shapes) < 2:
        return [None] * total

    # Harmonize to a compact common grid (<= 64x64) so rolling median over 2,000 frames is <0.3s.
    med_h = int(np.median([s[0] for s in valid_shapes]))
    med_w = int(np.median([s[1] for s in valid_shapes]))
    scale = min(1.0, 64.0 / float(max(med_h, med_w)))
    gh, gw = max(12, int(round(med_h * scale))), max(12, int(round(med_w * scale)))

    cube = np.zeros((total, gh, gw, 3), dtype=np.uint8)
    valid_mask = np.zeros(total, dtype=np.uint8)
    for i, t in enumerate(thumbs):
        _check_cancel(should_cancel)
        if t is None or t.ndim != 3 or t.size == 0:
            continue
        arr = t if t.shape[:2] == (gh, gw) else cv2.resize(t, (gw, gh), interpolation=cv2.INTER_AREA)
        cube[i] = arr
        valid_mask[i] = 1

    fn = _native_temporal_anomaly()
    if fn is not None and not (should_cancel is not None and total > _NATIVE_CANCEL_FRAME_LIMIT):
        out_scores = np.empty(total, dtype=np.float32)
        try:
            _check_cancel(should_cancel)
            rc = int(fn(cube, valid_mask, out_scores, _INNER_GAP, _OUTER_RADIUS, 0))
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Native temporal anomaly fallback: %s", exc)
        else:
            if rc == 0:
                _check_cancel(should_cancel)
                return [float(out_scores[i]) if valid_mask[i] else None for i in range(total)]
            logger.debug("Native temporal anomaly returned error code %d; using fallback", rc)

    # Pure-NumPy fallback (also preserves fine-grained cancellation on huge inputs).
    grid = cube.astype(np.float32) * (1.0 / 255.0)
    scores: list[Optional[float]] = [None] * total
    for i in range(total):
        if i % 32 == 0:
            _check_cancel(should_cancel)
        if not valid_mask[i]:
            continue
        left, right = _split_neighbors(i, total, valid_mask)
        if len(left) >= 2 and len(right) >= 2:
            # Midpoint of left & right temporal medians cancels smooth linear drift.
            ref = 0.5 * (np.median(grid[left], axis=0) + np.median(grid[right], axis=0))
        else:
            nbrs = left + right
            if not nbrs:
                scores[i] = 0.0
                continue
            ref = np.median(grid[nbrs], axis=0)
        # Per-pixel RGB mean absolute difference in [0, 1]
        diff_map = np.mean(np.abs(grid[i] - ref), axis=2)
        mean_diff = float(np.mean(diff_map))
        p95_diff = float(np.percentile(diff_map, 95))
        # Combine localized occlusion sensitivity (P95 catches a leaf covering >=5% of frame)
        # with global brightness/color shift (mean_diff catches flash/blackout/wipe).
        raw = 0.65 * p95_diff + 0.35 * mean_diff
        # Scale so normal smooth time-lapse evolution scores ~2-12, occlusion/leaf scores ~30-90+.
        scores[i] = float(np.clip(raw * 220.0, 0.0, 100.0))
    return scores
