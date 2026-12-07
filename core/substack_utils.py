"""Pure helpers for substack range partitioning and nested output stacking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from core.source_frames import resolve_frame

MIN_SUBSTACK_STACK_FRAMES = 4
MIN_SUBSTACK_SIZE = 2


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class SubstackRange:
    """One contiguous substack slice of an ordered active source stack."""

    index: int
    total: int
    start: int
    end: int
    frame_indices: tuple[int, ...] = ()

    @property
    def count(self) -> int:
        return self.end - self.start

    @property
    def display_start(self) -> int:
        return self.start + 1

    @property
    def display_end(self) -> int:
        return self.end

    @property
    def label_range(self) -> str:
        return f"{self.display_start}-{self.display_end}"


def max_overlap_for_chunk(chunk_size: int) -> int:
    """Maximum allowed overlap for a given chunk size: 0..half-chunk."""
    return chunk_size // 2 if _is_int(chunk_size) and chunk_size >= MIN_SUBSTACK_SIZE else 0


def max_substack_count(frame_count: int) -> int:
    """Maximum substack count that guarantees at least 2 frames per substack."""
    if not _is_int(frame_count) or frame_count < MIN_SUBSTACK_SIZE:
        return 1
    return max(1, frame_count // MIN_SUBSTACK_SIZE)


def max_overlap_for_count(frame_count: int, substack_count: int) -> int:
    """Maximum allowed overlap when partitioning ``frame_count`` into ``substack_count``."""
    if not _is_int(frame_count) or not _is_int(substack_count):
        return 0
    if frame_count < MIN_SUBSTACK_STACK_FRAMES or substack_count < 2:
        return 0
    count = min(substack_count, max_substack_count(frame_count))
    return max(0, (frame_count // count) // 2)


def default_chunk_size(frame_count: int) -> int:
    """Sensible default substack chunk size for ``frame_count`` active frames."""
    if frame_count <= MIN_SUBSTACK_SIZE:
        return MIN_SUBSTACK_SIZE
    return 30 if frame_count >= 60 else max(MIN_SUBSTACK_SIZE, (frame_count + 1) // 2)


def default_substack_count(frame_count: int) -> int:
    """Sensible default substack count for ``frame_count`` active frames."""
    limit = max_substack_count(frame_count)
    return 1 if limit <= 1 else min(limit, max(2, round(frame_count / 30)))


def partition_substacks(
    frame_count: int, *, mode: str = "chunk_size", chunk_size: int = 30,
    substack_count: int = 2, overlap: int = 1, included_indices: Sequence[int] | None = None,
) -> list[SubstackRange]:
    """Partition an active frame sequence into overlapping ``SubstackRange`` slices."""
    if not _is_int(frame_count) or frame_count < MIN_SUBSTACK_SIZE:
        raise ValueError(f"frame_count must be an integer >= {MIN_SUBSTACK_SIZE}")
    if mode not in ("chunk_size", "count"):
        raise ValueError(f"Unsupported substack split mode: {mode!r}")
    if not _is_int(overlap) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if included_indices is not None:
        mapped = tuple(int(i) for i in included_indices)
        if len(mapped) != frame_count:
            raise ValueError("included_indices length must equal frame_count")
    else:
        mapped = tuple(range(frame_count))

    raw_ranges: list[tuple[int, int]] = []
    if mode == "chunk_size":
        if not _is_int(chunk_size) or chunk_size < MIN_SUBSTACK_SIZE:
            raise ValueError(f"chunk_size must be an integer >= {MIN_SUBSTACK_SIZE}")
        eff_chunk = min(chunk_size, frame_count)
        max_ov = max_overlap_for_chunk(eff_chunk)
        if overlap > max_ov:
            raise ValueError(f"overlap ({overlap}) cannot exceed half chunk size ({max_ov})")
        step, start = eff_chunk - overlap, 0
        while start < frame_count:
            end = min(start + eff_chunk, frame_count)
            if end - start < MIN_SUBSTACK_SIZE and raw_ranges:
                raw_ranges[-1] = (raw_ranges[-1][0], frame_count)
                break
            raw_ranges.append((start, end))
            if end >= frame_count:
                break
            start += step
    else:
        limit = max_substack_count(frame_count)
        if not _is_int(substack_count) or not 1 <= substack_count <= limit:
            raise ValueError(f"substack_count must be an integer between 1 and {limit}")
        if substack_count == 1:
            raw_ranges.append((0, frame_count))
        else:
            max_ov = max_overlap_for_count(frame_count, substack_count)
            if overlap > max_ov:
                raise ValueError(f"overlap ({overlap}) cannot exceed {max_ov} for {substack_count} substacks")
            base, rem = divmod(frame_count + (substack_count - 1) * overlap, substack_count)
            pos = 0
            for idx in range(substack_count):
                end = min(frame_count, pos + base + (1 if idx < rem else 0))
                raw_ranges.append((pos, end))
                pos = end - overlap
    total = len(raw_ranges)
    return [
        SubstackRange(index=idx + 1, total=total, start=s, end=e, frame_indices=mapped[s:e])
        for idx, (s, e) in enumerate(raw_ranges)
    ]


def read_substack_plan(plan, frame_count: int) -> dict:
    """Validate and normalize persisted spans over a queue job's ordered frames."""
    if (not isinstance(plan, dict) or type(plan.get("auto_restack")) is not bool
            or not isinstance(plan.get("ranges"), (list, tuple)) or not plan["ranges"]
            or frame_count < MIN_SUBSTACK_STACK_FRAMES):
        raise ValueError("Invalid queued substack plan")
    ranges, prev_start, prev_end = [], -1, 0
    for span in plan["ranges"]:
        if not isinstance(span, (list, tuple)) or len(span) != 2 or any(type(v) is not int for v in span):
            raise ValueError("Invalid queued substack range")
        start, end = span
        if not prev_start < start <= prev_end < end <= frame_count or end - start < MIN_SUBSTACK_SIZE:
            raise ValueError("Invalid queued substack range")
        ranges.append((start, end))
        prev_start, prev_end = start, end
    if prev_end != frame_count:
        raise ValueError("Queued substack ranges must cover all frames")
    return {"ranges": tuple(ranges), "auto_restack": plan["auto_restack"]}


def _normalize_channels(image: np.ndarray, target_channels: int) -> np.ndarray:
    if target_channels == 1:
        return image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    if target_channels == 3:
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image[..., :3].copy() if image.shape[2] == 4 else image
    return image


def _normalize_dtype(image: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    if image.dtype == target_dtype:
        return image
    if image.dtype == np.uint8 and target_dtype == np.uint16:
        return image.astype(np.uint16) * 257
    if image.dtype == np.uint16 and target_dtype == np.uint8:
        return (image >> 8).astype(np.uint8)
    return image.astype(target_dtype)


def _center_crop(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h == target_h and w == target_w:
        return image
    top, left = max(0, (h - target_h) // 2), max(0, (w - target_w) // 2)
    return image[top:top + target_h, left:left + target_w].copy()


def prepare_output_images_for_stacking(images: Sequence[Any]) -> tuple[list[Any], bool]:
    """Prepare selected output pixel buffers for direct OpenFocus fusion."""
    items = list(images)
    if len(items) < 2:
        raise ValueError("At least 2 output images are required for stacking")
    shapes_hw = [(int(img.shape[0]), int(img.shape[1])) for img in items]
    channels = [1 if len(img.shape) == 2 else int(img.shape[2]) for img in items]
    dtypes = [np.dtype(img.dtype) for img in items]
    same_hw, same_ch, same_dt = len(set(shapes_hw)) == 1, len(set(channels)) == 1, len(set(dtypes)) == 1
    if same_hw and same_ch and same_dt:
        return items, False
    target_ch = 3 if any(ch >= 3 for ch in channels) else 1
    target_dt = np.dtype(np.uint16) if any(dt == np.uint16 for dt in dtypes) else np.dtype(np.uint8)
    min_h, min_w = min(h for h, _ in shapes_hw), min(w for _, w in shapes_hw)
    if min_h < 1 or min_w < 1:
        raise ValueError("Output images must have non-zero dimensions")
    normalized = []
    for img in items:
        cur = _normalize_dtype(_normalize_channels(np.asarray(resolve_frame(img)), target_ch), target_dt)
        normalized.append(cur if same_hw else _center_crop(cur, min_h, min_w))
    return normalized, (not same_hw)
