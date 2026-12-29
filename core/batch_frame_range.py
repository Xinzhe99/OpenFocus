"""Headless frame-range / head-tail trim rules and sample-stack helpers for batch processing."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

_logger = get_logger(__name__)

MODE_ALL = "all"
MODE_RANGE = "range"
MODE_TRIM = "trim"
VALID_MODES = frozenset((MODE_ALL, MODE_RANGE, MODE_TRIM))


class FrameRangeError(ValueError):
    """Raised when applying a BatchFrameRange leaves too few frames for processing."""

    def __init__(
        self,
        message: str,
        *,
        total: int,
        kept: int,
        min_frames: int,
        mode: str,
        start: int = 1,
        end: int = 0,
        trim_start: int = 0,
        trim_end: int = 0,
    ) -> None:
        super().__init__(message)
        self.total = int(total)
        self.kept = int(kept)
        self.min_frames = int(min_frames)
        self.mode = str(mode)
        self.start = int(start)
        self.end = int(end)
        self.trim_start = int(trim_start)
        self.trim_end = int(trim_end)


def _as_int(value: Any, name: str, *, minimum: int, allow_none: bool = False, default: int = 0) -> int:
    if value is None:
        if allow_none:
            return default
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class BatchFrameRange:
    """Declarative per-stack frame subset applied in natural input order before fusion.

    Modes:
    - ``all``: Keep all frames.
    - ``range``: Keep 1-based inclusive ``[start, end]`` (``end == 0`` means through the last frame).
      When a stack has fewer than ``end`` frames, ``end`` clamps to the stack length.
    - ``trim``: Drop ``trim_start`` leading frames and ``trim_end`` trailing frames.
    """

    mode: str = MODE_ALL
    start: int = 1
    end: int = 0
    trim_start: int = 0
    trim_end: int = 0

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported frame range mode: {self.mode!r}")
        if self.mode == MODE_RANGE:
            if self.start < 1:
                raise ValueError("start must be >= 1")
            if self.end < 0:
                raise ValueError("end must be >= 0")
            if self.end > 0 and self.end < self.start:
                raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        elif self.mode == MODE_TRIM:
            if self.trim_start < 0 or self.trim_end < 0:
                raise ValueError("trim_start and trim_end must be >= 0")

    @property
    def is_active(self) -> bool:
        if self.mode == MODE_RANGE:
            return self.start > 1 or self.end > 0
        if self.mode == MODE_TRIM:
            return self.trim_start > 0 or self.trim_end > 0
        return False

    @classmethod
    def from_dict(cls, raw: Any) -> BatchFrameRange:
        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("frame_range must be a mapping or BatchFrameRange")
        mode = str(raw.get("mode") or MODE_ALL).strip().lower()
        if mode == MODE_ALL:
            return cls()
        if mode == MODE_RANGE:
            start = _as_int(raw.get("start", 1), "start", minimum=1)
            end = _as_int(raw.get("end", 0), "end", minimum=0, allow_none=True, default=0)
            return cls(mode=MODE_RANGE, start=start, end=end)
        if mode == MODE_TRIM:
            trim_start = _as_int(raw.get("trim_start", 0), "trim_start", minimum=0)
            trim_end = _as_int(raw.get("trim_end", 0), "trim_end", minimum=0)
            return cls(mode=MODE_TRIM, trim_start=trim_start, trim_end=trim_end)
        raise ValueError(f"Unsupported frame range mode: {mode!r}")

    def to_dict(self) -> Optional[dict[str, Any]]:
        if self.mode == MODE_ALL:
            return None
        if self.mode == MODE_RANGE:
            return {"mode": MODE_RANGE, "start": self.start, "end": self.end}
        return {"mode": MODE_TRIM, "trim_start": self.trim_start, "trim_end": self.trim_end}

    def raw_bounds(self, total_frames: int) -> tuple[int, int]:
        """Return unclamped 0-based half-open ``[lo, hi)`` for ``total_frames``."""
        total = max(0, int(total_frames))
        if self.mode == MODE_ALL:
            return (0, total)
        if self.mode == MODE_RANGE:
            lo = self.start - 1
            hi = total if self.end <= 0 else min(total, self.end)
            return (lo, hi)
        lo = self.trim_start
        hi = total - self.trim_end
        return (lo, hi)

    def resolve_slice(self, total_frames: int, *, min_frames: int = 1) -> tuple[int, int]:
        """Resolve 0-based half-open ``(lo, hi)`` slice or raise ``FrameRangeError``."""
        total = max(0, int(total_frames))
        required = max(1, int(min_frames))
        lo, hi = self.raw_bounds(total)
        kept = max(0, hi - lo) if 0 <= lo <= total and 0 <= hi <= total else 0
        if kept < required:
            if self.mode == MODE_RANGE:
                end_text = str(self.end) if self.end > 0 else "end"
                msg = (
                    f"Frame range {self.start}-{end_text} leaves {kept} of {total} frame(s); "
                    f"at least {required} required"
                )
            elif self.mode == MODE_TRIM:
                msg = (
                    f"Trim ({self.trim_start} leading, {self.trim_end} trailing) leaves {kept} of "
                    f"{total} frame(s); at least {required} required"
                )
            else:
                msg = f"Stack has {total} frame(s); at least {required} required"
            raise FrameRangeError(
                msg,
                total=total,
                kept=kept,
                min_frames=required,
                mode=self.mode,
                start=self.start,
                end=self.end,
                trim_start=self.trim_start,
                trim_end=self.trim_end,
            )
        return (lo, hi)

    def slice_sequence(self, items: Sequence[Any], *, min_frames: int = 1) -> list[Any]:
        lo, hi = self.resolve_slice(len(items), min_frames=min_frames)
        return list(items[lo:hi])

    def preview_indices(self, total_frames: int, *, min_frames: int = 1) -> tuple[int, int, int, bool]:
        """Return ``(lo_idx, hi_idx, kept_count, valid)`` for UI slider display."""
        total = max(0, int(total_frames))
        if total == 0:
            return (0, 0, 0, False)
        lo, hi = self.raw_bounds(total)
        kept = max(0, min(hi, total) - max(lo, 0)) if lo < hi else 0
        valid = kept >= max(1, int(min_frames))
        if lo < hi and lo < total and hi > 0:
            lo_idx = max(0, min(total - 1, lo))
            hi_idx = max(lo_idx, min(total - 1, hi - 1))
        else:
            lo_idx = max(0, min(total - 1, lo))
            hi_idx = lo_idx
        return (lo_idx, hi_idx, kept, valid)

    @classmethod
    def from_slider_bounds(
        cls,
        mode: str,
        left_idx: int,
        right_idx: int,
        total_frames: int,
    ) -> BatchFrameRange:
        """Convert 0-based inclusive slider indices back into a ``BatchFrameRange``."""
        total = max(1, int(total_frames))
        lo = max(0, min(total - 1, int(left_idx)))
        hi = max(lo, min(total - 1, int(right_idx)))
        if mode == MODE_TRIM:
            return cls(mode=MODE_TRIM, trim_start=lo, trim_end=max(0, total - 1 - hi))
        return cls(mode=MODE_RANGE, start=lo + 1, end=hi + 1)


def compute_frame_sharpness(image: np.ndarray, *, max_edge: int = 320) -> float:
    """Compute per-frame Laplacian-variance focus score matching the workspace curve."""
    if image is None or getattr(image, "size", 0) == 0:
        return 0.0
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= 0:
        return 0.0
    if max_edge > 0 and longest > max_edge:
        scale = float(max_edge) / float(longest)
        small = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image
    if small.ndim == 3 and small.shape[2] == 4:
        gray = cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY)
    elif small.ndim == 3:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    else:
        gray = small
    deviation = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_64F))[1].item()
    return float(deviation * deviation)


@dataclass(frozen=True)
class PreviewStackDescriptor:
    """Lightweight description of one batch stack that can be inspected in range preview."""

    kind: str  # "folder" | "video" | "split_stack" | "ome_group"
    label: str
    source: Any
    exclude_paths: tuple[str, ...] = ()


def _downscale_max_edge(image: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    longest = max(h, w)
    if max_edge <= 0 or longest <= max_edge:
        return image
    scale = float(max_edge) / float(longest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def list_preview_frames(
    descriptor: PreviewStackDescriptor,
    *,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> list[tuple[str, Any]]:
    """Return ``[(display_name, handle), ...]`` for every frame in ``descriptor`` without full decode."""
    from core.focus_order import order_items_by_focus
    cancel = should_cancel or (lambda: False)
    if descriptor.kind == "folder":
        from core.image_loader import ImageStackLoader
        loader = ImageStackLoader()
        files = sorted(
            loader.folder_image_files(str(descriptor.source), descriptor.exclude_paths),
            key=lambda item: natural_sort_key(item[0]),
        )
        files = order_items_by_focus(files, lambda item: item[1], cancelled=cancel)
        if len(files) == 1 and os.path.splitext(files[0][1])[1].lower() in (".tif", ".tiff"):
            try:
                import tifffile
                from core.image_loader import tiff_source_pages
                with tifffile.TiffFile(files[0][1]) as tif:
                    pages = [idx for idx, _ in tiff_source_pages(tif)]
                if len(pages) > 1:
                    base = os.path.splitext(files[0][0])[0]
                    return [(f"{base} [P{p + 1}]", ("tiff_page", files[0][1], p)) for p in pages]
            except Exception as exc:
                _logger.debug("Multi-page TIFF preview scan fallback: %s", exc)
        return [(name, ("file", path)) for name, path in files]

    if descriptor.kind == "split_stack":
        entries = order_items_by_focus(descriptor.source or (), lambda item: item[0] if len(item) > 0 else "", cancelled=cancel)
        out = []
        for idx, item in enumerate(entries):
            if cancel():
                break
            path = item[0] if len(item) > 0 else ""
            frame = item[1] if len(item) > 1 else None
            export_name = item[3] if len(item) > 3 and item[3] else path
            label = os.path.basename(str(export_name)) if export_name else f"Frame {idx + 1}"
            out.append((label, ("entry", frame, path)))
        return out

    if descriptor.kind == "video":
        from core.video_import import probe_video_metadata
        video_path = str(descriptor.source)
        meta = probe_video_metadata(video_path)
        count = int(meta.get("frame_count", 0) or 0)
        stem = os.path.splitext(os.path.basename(video_path))[0]
        return [(f"{stem} #{idx + 1:04d}", ("video_frame", video_path, idx)) for idx in range(count)]

    if descriptor.kind == "ome_group":
        group = descriptor.source
        page_indices = list(group.indices())
        return [
            (f"{group.name}_Z{z + 1:03d}", ("ome_page", group.series.source, page_idx, group.series.samples))
            for z, page_idx in enumerate(page_indices)
        ]

    return []


def _to_uint8_bgr(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint16:
        arr = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        arr = np.clip(image, 0, 255).astype(np.uint8)
    else:
        arr = image
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(arr)


def decode_preview_handle(
    handle: Any,
    *,
    max_edge: int = 960,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Optional[np.ndarray]:
    """Decode one preview frame bounded to ``max_edge`` pixels (uint8 BGR)."""
    cancel = should_cancel or (lambda: False)
    if cancel() or not handle:
        return None
    kind = handle[0]

    if kind == "entry":
        from core import source_frames
        frame, path = handle[1], handle[2]
        if isinstance(frame, source_frames.SourceFrame):
            if getattr(frame, "preview", None) is not None and frame.preview_ready:
                img = frame.preview.get()
            else:
                img = source_frames.ensure_preview(frame, should_cancel=cancel)
            if img is not None:
                return _to_uint8_bgr(_downscale_max_edge(img, max_edge))
        elif isinstance(frame, np.ndarray):
            return _to_uint8_bgr(_downscale_max_edge(frame, max_edge))
        if path:
            handle = ("file", path)
            kind = "file"
        else:
            return None

    if kind == "file":
        path = handle[1]
        from core import _stream_batch_bridge, image_loader, source_frames
        ext = os.path.splitext(path)[1].lower()
        img = None
        if max_edge <= 400 and ext in (".jpg", ".jpeg", ".jpe", ".jfif"):
            img = _stream_batch_bridge.decode_jpeg_thumbnail(path)
        if img is None and ext in (".jpg", ".jpeg", ".jpe", ".jfif"):
            try:
                img = image_loader.decode_jpeg_reduced(path, max_edge)
            except Exception:
                img = None
        if img is None:
            try:
                if frames := source_frames.scan_source(path, page_index=0, should_cancel=cancel):
                    if getattr(frames[0], "preview_is_available", True):
                        img = source_frames.ensure_preview(frames[0], should_cancel=cancel)
            except InterruptedError:
                return None
            except Exception as exc:
                _logger.debug("preview scan_source failed for %s: %s", path, exc)
        if img is None and not cancel():
            img = image_loader.decode_image(path)
        return _to_uint8_bgr(_downscale_max_edge(img, max_edge)) if img is not None else None

    if kind == "tiff_page":
        import tifffile
        from core.image_loader import _orient_tiff_pixels
        path, page_idx = handle[1], int(handle[2])
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[page_idx]
            img = page.asarray(maxworkers=1)
            if img.ndim == 3 and img.shape[2] >= 3:
                img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)
            img = _orient_tiff_pixels(page, img)
        return _to_uint8_bgr(_downscale_max_edge(img, max_edge))

    if kind == "ome_page":
        import tifffile
        from core.image_loader import _orient_tiff_pixels
        path, page_idx, samples = handle[1], int(handle[2]), int(handle[3])
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[page_idx]
            img = page.asarray(maxworkers=1)
            if samples == 3:
                if int(page.planarconfig) == 2:
                    img = np.moveaxis(img, 0, -1)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif int(page.photometric) == 0:
                img = np.iinfo(img.dtype).max - img
            img = _orient_tiff_pixels(page, img)
        return _to_uint8_bgr(_downscale_max_edge(img, max_edge))

    if kind == "video_frame":
        from core.video_import import _open_video_capture
        video_path, target_idx = handle[1], int(handle[2])
        cap, _ = _open_video_capture(video_path)
        try:
            if not cap.isOpened():
                return None
            if target_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                for _i in range(target_idx + 1):
                    if cancel():
                        return None
                    ret, frame = cap.read()
                    if not ret:
                        return None
            return _to_uint8_bgr(_downscale_max_edge(frame, max_edge))
        finally:
            cap.release()

    return None
