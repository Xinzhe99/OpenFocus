"""Fast focus-stack-aware adaptive splitting for single-folder batch mode."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import math
import os
import struct
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

_JPEG_EXTENSIONS = frozenset({'.jpg', '.jpeg', '.jpe', '.jfif'})
_TIFF_EXTENSIONS = frozenset({'.tif', '.tiff'})
_DESCRIPTOR_SIZE = 64
_BORDER_TRIM = 4
_SHIFT_OFFSETS = (-2, 0, 2)
_MAX_WORKERS = 8

_HARD_SPLIT_THRESHOLD = 0.68
_ADAPTIVE_CEILING = 0.80
_MIN_ADAPTIVE_DROP = 0.14
_MAD_MULTIPLIER = 6.0
_TWO_FRAME_SPLIT_THRESHOLD = 0.60
_TIMESTAMP_MIN_GAP_SECONDS = 30.0
_TIMESTAMP_GAP_MULTIPLIER = 12.0
_TIMESTAMP_VISUAL_CEILING = 0.84
_TIMESTAMP_MIN_VISUAL_DROP = 0.08
_GLITCH_NEIGHBOR_SIMILARITY = 0.82

_ORIENT_OPS = {
    2: lambda im: np.ascontiguousarray(im[:, ::-1]),
    3: lambda im: cv2.rotate(im, cv2.ROTATE_180),
    4: lambda im: np.ascontiguousarray(im[::-1, :]),
    5: lambda im: np.ascontiguousarray(np.rot90(im[:, ::-1], 1)),
    6: lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
    7: lambda im: np.ascontiguousarray(np.rot90(im[::-1, :], 1)),
    8: lambda im: cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE),
}
_RAW_FLIP_TO_ORIENT = {3: 3, 5: 8, 6: 6}

@dataclass(frozen=True)
class FrameDescriptor:
    """Compact low-frequency visual signature for one frame."""
    spatial_lab: np.ndarray
    histogram: np.ndarray
    aspect_ratio: float
    source: str = "disk"

def _apply_exif_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    op = _ORIENT_OPS.get(orientation)
    return img if op is None else op(img)

def _parse_ifd0_orientation(tiff_bytes: bytes) -> int:
    if len(tiff_bytes) < 14 or (endian := {'II': '<', 'MM': '>'}.get(tiff_bytes[:2].decode('latin1', errors='ignore'))) is None:
        return 1
    try:
        magic, ifd_offset = struct.unpack_from(endian + 'HI', tiff_bytes, 2)
        if magic != 42 or ifd_offset + 2 > len(tiff_bytes):
            return 1
        entry_count = struct.unpack_from(endian + 'H', tiff_bytes, ifd_offset)[0]
        for idx in range(min(entry_count, 128)):
            pos = ifd_offset + 2 + idx * 12
            if pos + 12 > len(tiff_bytes):
                break
            tag, field_type, count = struct.unpack_from(endian + 'HHI', tiff_bytes, pos)
            if tag == 0x0112 and field_type == 3 and count >= 1:
                value = struct.unpack_from(endian + 'H', tiff_bytes, pos + 8)[0]
                return value if 1 <= value <= 8 else 1
    except struct.error:
        return 1
    return 1

def _read_jpeg_header_info(path: str) -> tuple[Optional[bytes], int, Optional[tuple[int, int]]]:
    try:
        with open(path, 'rb') as stream:
            head = stream.read(131072)
    except OSError:
        return None, 1, None
    if len(head) < 4 or head[:2] != b'\xff\xd8':
        return None, 1, None
    thumb_bytes, orientation, sof_size, pos, limit = None, 1, None, 2, len(head)
    while pos + 4 <= limit and head[pos] == 0xFF:
        while pos + 1 < limit and head[pos + 1] == 0xFF:
            pos += 1
        if pos + 1 >= limit or (marker := head[pos + 1]) in (0xDA, 0xD9):
            break
        if marker == 0x01 or (0xD0 <= marker <= 0xD7):
            pos += 2
            continue
        if pos + 4 > limit or (seg_len := struct.unpack_from('>H', head, pos + 2)[0]) < 2:
            break
        seg_start, seg_end = pos + 4, pos + 2 + seg_len
        if marker == 0xE1 and seg_start + 6 <= limit and head[seg_start:seg_start + 6] == b'Exif\x00\x00':
            app1 = head[seg_start + 6:min(seg_end, limit)]
            orientation = _parse_ifd0_orientation(app1)
            if (soi := app1.find(b'\xff\xd8\xff')) >= 0 and (eoi := app1.find(b'\xff\xd9', soi + 3)) >= 0:
                thumb_bytes = app1[soi:eoi + 2]
        elif sof_size is None and marker in (0xC0, 0xC1, 0xC2, 0xC3) and seg_start + 5 <= limit:
            height, width = struct.unpack_from('>HH', head, seg_start + 1)
            if width > 0 and height > 0:
                sof_size = (width, height)
        if thumb_bytes is not None and sof_size is not None:
            break
        pos = seg_end
    return thumb_bytes, orientation, sof_size

def _decode_reduced_jpeg_bytes(buf: np.ndarray, *, min_edge: int = 48) -> Optional[np.ndarray]:
    for flag in (cv2.IMREAD_REDUCED_COLOR_8, cv2.IMREAD_REDUCED_COLOR_4, cv2.IMREAD_COLOR):
        if (img := cv2.imdecode(buf, flag)) is not None and min(img.shape[:2]) >= min_edge:
            return img
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def _to_bgr_uint8(img: np.ndarray) -> Optional[np.ndarray]:
    if img is None or img.size == 0:
        return None
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img[:, :, :3] if img.ndim == 3 and img.shape[2] >= 3 else None

def _extract_jpeg_thumbnail(path: str) -> tuple[Optional[np.ndarray], str]:
    thumb_bytes, orientation, sof_size = _read_jpeg_header_info(path)
    if thumb_bytes is not None:
        thumb = cv2.imdecode(np.frombuffer(thumb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if thumb is not None and min(thumb.shape[:2]) >= 48:
            usable = sof_size is None or abs(math.log(
                (sof_size[0] / max(sof_size[1], 1) + 1e-6) / (thumb.shape[1] / max(thumb.shape[0], 1) + 1e-6))) <= 0.35
            if usable:
                return _apply_exif_orientation(thumb, orientation), "exif"
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None, "error"
    if data.size == 0 or (img := _decode_reduced_jpeg_bytes(data)) is None:
        return None, "error"
    return _apply_exif_orientation(img, orientation), "reduced"

def _extract_raw_thumbnail(path: str) -> tuple[Optional[np.ndarray], str]:
    try:
        import rawpy
    except ImportError:
        return None, "error"
    try:
        with rawpy.RawPy() as raw:
            raw.open_file(os.fspath(path))
            orientation = _RAW_FLIP_TO_ORIENT.get(int(getattr(getattr(raw, 'sizes', None), 'flip', 0) or 0), 1)
            try:
                thumb = raw.extract_thumb()
            except Exception:
                thumb = None
            if thumb is not None:
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    if (img := _decode_reduced_jpeg_bytes(np.frombuffer(thumb.data, dtype=np.uint8))) is not None:
                        return _apply_exif_orientation(img, orientation), "raw_thumb"
                elif thumb.format == rawpy.ThumbFormat.BITMAP and (arr := np.asarray(thumb.data)).ndim == 3 and arr.shape[2] >= 3:
                    return _apply_exif_orientation(cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR), orientation), "raw_thumb"
            raw.unpack()
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=True, half_size=True)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "fallback"
    except Exception:
        _logger.debug('RAW thumbnail extraction failed', exc_info=True)
        return None, "error"

def _extract_tiff_thumbnail(path: str, page_index: Optional[int] = None) -> tuple[Optional[np.ndarray], str]:
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            if tif.is_dng:
                return _extract_raw_thumbnail(path)
            from core._source_frame_tiff import is_tiff_auxiliary_page
            full_pages, reduced, primary = [], [], None
            for i, p in enumerate(tif.pages):
                if is_tiff_auxiliary_page(p, primary, page_index=i):
                    if not getattr(p, 'is_mask', False):
                        reduced.append(p)
                else:
                    if primary is None:
                        primary = p
                    full_pages.append(i)
            if len(full_pages) == 1 and reduced and (page_index is None or page_index == full_pages[0]):
                candidates = sorted(reduced, key=lambda p: max(int(getattr(p, 'imagewidth', 0)), int(getattr(p, 'imagelength', 0))))
                chosen = next((p for p in candidates if min(int(getattr(p, 'imagewidth', 0)), int(getattr(p, 'imagelength', 0))) >= 48), candidates[-1])
                arr = chosen.asarray(maxworkers=1)
                bgr = cv2.cvtColor(_to_bgr_uint8(arr), cv2.COLOR_RGB2BGR) if arr.ndim == 3 and arr.shape[2] >= 3 else _to_bgr_uint8(arr)
                if bgr is not None:
                    tag = tif.pages[full_pages[0]].tags.get('Orientation')
                    return _apply_exif_orientation(bgr, int(tag.value) if tag is not None else 1), "tiff_thumb"
    except Exception:
        _logger.debug('TIFF thumbnail extraction failed', exc_info=True)
    try:
        from core.image_loader import decode_tiff_page
        return _to_bgr_uint8(decode_tiff_page(path, page_index=page_index, maxworkers=1)), "fallback"
    except Exception:
        _logger.debug('TIFF fallback page decode failed', exc_info=True)
        return None, "error"

def _extract_general_thumbnail(path: str) -> tuple[Optional[np.ndarray], str]:
    if os.path.splitext(path)[1].lower() == '.png':
        try:
            import imagecodecs
            with open(path, 'rb') as stream:
                raw_bytes = stream.read()
            if len(raw_bytes) >= 33 and raw_bytes[:8] == b'\x89PNG\r\n\x1a\n' and raw_bytes[24] == 8:
                decoder = getattr(imagecodecs, 'spng_decode', None)
                decoded = decoder(raw_bytes) if decoder is not None else None
                bgr = _to_bgr_uint8(decoded) if decoded is not None else None
                if bgr is not None:
                    return (cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR) if decoded.ndim == 3 and decoded.shape[2] >= 3 else bgr), "reduced"
        except Exception:
            _logger.debug('PNG thumbnail decode failed', exc_info=True)
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size > 0 and (img := cv2.imdecode(data, cv2.IMREAD_COLOR)) is not None:
            return img, "fallback"
    except OSError:
        pass
    try:
        from core.image_loader import decode_image
        return _to_bgr_uint8(decode_image(path)), "fallback"
    except Exception:
        _logger.debug('General fallback decode failed', exc_info=True)
        return None, "error"

def extract_fast_thumbnail(path: str, frame_obj=None) -> tuple[Optional[np.ndarray], str]:
    """Load a small uint8 BGR representation of one frame without full decoding."""
    if frame_obj is not None:
        from core.source_frames import SourceFrame, display_image, preview_ready
        if isinstance(frame_obj, np.ndarray):
            return _to_bgr_uint8(frame_obj), "memory"
        if isinstance(frame_obj, SourceFrame) and preview_ready(frame_obj):
            try:
                if (prev := display_image(frame_obj)) is not None and prev.size > 0:
                    return _to_bgr_uint8(prev), "preview"
            except Exception:
                _logger.debug('Frame preview display failed', exc_info=True)
    if not path or not os.path.isfile(path):
        return None, "error"
    ext = os.path.splitext(path)[1].lower()
    if ext in _JPEG_EXTENSIONS:
        return _extract_jpeg_thumbnail(path)
    from core.image_loader import RAW_FORMATS
    if ext in RAW_FORMATS:
        return _extract_raw_thumbnail(path)
    if ext in _TIFF_EXTENSIONS:
        return _extract_tiff_thumbnail(path, page_index=getattr(frame_obj, 'page', None))
    return _extract_general_thumbnail(path)

def descriptor_from_bgr(img: np.ndarray, *, source: str = "memory") -> Optional[FrameDescriptor]:
    """Build a compact focus-stack-tolerant Lab spatial + histogram descriptor."""
    bgr = _to_bgr_uint8(img)
    if bgr is None or bgr.shape[0] < 2 or bgr.shape[1] < 2:
        return None
    aspect_ratio = float(bgr.shape[1]) / float(max(bgr.shape[0], 1))
    small = cv2.resize(bgr, (_DESCRIPTOR_SIZE, _DESCRIPTOR_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32)
    core = np.ascontiguousarray(cv2.GaussianBlur(lab, (0, 0), sigmaX=2.0)[_BORDER_TRIM:-_BORDER_TRIM, _BORDER_TRIM:-_BORDER_TRIM, :])
    native_hist = _native_adaptive_histogram()
    hist = np.empty(48, dtype=np.float32)
    try:
        native_ok = native_hist is not None and native_hist(lab, hist) == 0
    except (RuntimeError, ValueError, TypeError):
        native_ok = False
    if not native_ok:
        hist = np.concatenate([np.histogram(lab[:, :, ch], bins=16, range=(0.0, 256.0))[0].astype(np.float32) for ch in range(3)])
        if (total := float(hist.sum())) > 0.0:
            hist /= total
    return FrameDescriptor(spatial_lab=core, histogram=hist, aspect_ratio=aspect_ratio, source=source)

def compute_frame_descriptor(entry) -> Optional[FrameDescriptor]:
    """Extract a ``FrameDescriptor`` from a single-folder entry tuple or file path."""
    path, frame_obj = (entry, None) if isinstance(entry, str) else (entry[0] if entry else "", entry[1] if len(entry) > 1 else None)
    thumb, source = extract_fast_thumbnail(path, frame_obj=frame_obj)
    return None if thumb is None else descriptor_from_bgr(thumb, source=source)

def extract_descriptors_parallel(
    entries: Sequence, *, thread_count: int = 0,
    should_cancel: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> list[Optional[FrameDescriptor]]:
    """Compute descriptors in input order using a bounded thread pool."""
    items, total = list(entries), len(entries)
    if total == 0:
        return []

    def _on_cancel(cancelled):
        if cancelled:
            raise InterruptedError("Adaptive split cancelled")

    if progress_callback is not None:
        progress_callback(0, total)
    try:
        requested = int(thread_count or 0)
    except (TypeError, ValueError):
        requested = 0
    max_workers = max(1, min(_MAX_WORKERS, requested if requested > 0 else (os.cpu_count() or 4), total))
    def cancelled():
        return bool(should_cancel is not None and should_cancel())
    if max_workers == 1 or total <= 2:
        results = []
        for idx, entry in enumerate(items, 1):
            _on_cancel(cancelled())
            results.append(compute_frame_descriptor(entry))
            if progress_callback is not None:
                progress_callback(idx, total)
        return results
    results, done = [None] * total, 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending, next_idx = deque(), 0
        try:
            while next_idx < min(total, max_workers * 2):
                _on_cancel(cancelled())
                pending.append((next_idx, pool.submit(compute_frame_descriptor, items[next_idx])))
                next_idx += 1
            while pending:
                idx, future = pending.popleft()
                while not future.done():
                    _on_cancel(cancelled())
                    wait((future,), timeout=0.05)
                _on_cancel(cancelled())
                results[idx] = future.result()
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total)
                if next_idx < total and not cancelled():
                    pending.append((next_idx, pool.submit(compute_frame_descriptor, items[next_idx])))
                    next_idx += 1
        except InterruptedError:
            for _, future in pending:
                future.cancel()
            raise
    return results

def _native_adaptive_histogram():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_adaptive_lab_hist_3x16", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _native_adaptive_pair_similarity():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_adaptive_pair_similarity", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def pair_similarity(first: Optional[FrameDescriptor], second: Optional[FrameDescriptor]) -> float:
    """Focus-stack-aware multi-cue similarity in [0.0, 1.0]."""
    if first is None or second is None:
        return 0.0
    c1, c2 = first.spatial_lab, second.spatial_lab
    h1, h2_hist = first.histogram, second.histogram
    if (
        isinstance(c1, np.ndarray) and isinstance(c2, np.ndarray)
        and isinstance(h1, np.ndarray) and isinstance(h2_hist, np.ndarray)
        and c1.dtype == np.float32 and c2.dtype == np.float32
        and h1.dtype == np.float32 and h2_hist.dtype == np.float32
        and c1.ndim == 3 and c2.ndim == 3 and c1.shape == c2.shape and c1.shape[2] == 3
        and c1.shape[0] >= 5 and c1.shape[1] >= 5
        and h1.ndim == 1 and h2_hist.ndim == 1 and h1.shape == h2_hist.shape
        and c1.flags.c_contiguous and c2.flags.c_contiguous
        and h1.flags.c_contiguous and h2_hist.flags.c_contiguous
    ):
        fn = _native_adaptive_pair_similarity()
        if fn is not None:
            try:
                return float(fn(c1, c2, h1, h2_hist, float(first.aspect_ratio), float(second.aspect_ratio)))
            except (RuntimeError, ValueError, TypeError) as exc:
                _logger.debug("Native adaptive pair_similarity fallback: %s", exc)
    a = c1[2:-2, 2:-2, :]
    a_zm = a - a.mean(axis=(0, 1), keepdims=True)
    a_zm[:, :, 1:] *= 2.0
    a_norm = float(np.linalg.norm(a_zm))
    a_ab = a[:, :, 1:] - a[:, :, 1:].mean(axis=(0, 1), keepdims=True)
    a_ab_norm = float(np.linalg.norm(a_ab))
    best_spatial, best_structure, (h2, w2) = -1.0, 0.0, c2.shape[:2]
    for dy in _SHIFT_OFFSETS:
        for dx in _SHIFT_OFFSETS:
            b = c2[2 + dy:h2 - 2 + dy, 2 + dx:w2 - 2 + dx, :]
            b_zm = b - b.mean(axis=(0, 1), keepdims=True)
            b_zm[:, :, 1:] *= 2.0
            b_norm = float(np.linalg.norm(b_zm))
            ncc_lab = (0.95 if a_norm < 120.0 and b_norm < 120.0
                       else max(0.0, float(np.sum(a_zm * b_zm) / (a_norm * b_norm + 1e-6))))
            b_ab = b[:, :, 1:] - b[:, :, 1:].mean(axis=(0, 1), keepdims=True)
            b_ab_norm = float(np.linalg.norm(b_ab))
            if max(a_ab_norm, b_ab_norm) > 120.0:
                ab_cos = max(0.0, float(np.sum(a_ab * b_ab) / (a_ab_norm * b_ab_norm + 1e-6)))
                chroma_struct = 0.70 * ab_cos + 0.30 * min(a_ab_norm, b_ab_norm) / (max(a_ab_norm, b_ab_norm) + 1e-6)
            else:
                chroma_struct = 1.0
            luma_sim = max(0.0, 1.0 - float(np.mean(np.abs(a[:, :, 0] - b[:, :, 0]))) / 90.0)
            chroma_abs = max(0.0, 1.0 - float(np.mean(np.abs(a[:, :, 1:] - b[:, :, 1:]))) / 30.0)
            spatial = 0.50 * ncc_lab + 0.25 * chroma_struct + 0.15 * chroma_abs + 0.10 * luma_sim
            if spatial > best_spatial:
                best_spatial, best_structure = spatial, min(ncc_lab, 0.50 * ncc_lab + 0.50 * chroma_struct)
    sim = 0.78 * best_spatial + 0.22 * float(np.minimum(first.histogram, second.histogram).sum())
    b_center = c2[2:-2, 2:-2, :]
    if a_norm > 200.0 and float(np.linalg.norm(b_center - b_center.mean(axis=(0, 1), keepdims=True))) > 200.0:
        sim = min(sim, 0.55 * best_structure + 0.45 * sim)
    if (ar_ratio := abs(math.log((first.aspect_ratio + 1e-6) / (second.aspect_ratio + 1e-6)))) > 0.15:
        sim *= max(0.20, 1.0 - ar_ratio)
    return float(max(0.0, min(1.0, sim)))

def detect_split_boundaries(
    descriptors: Sequence[Optional[FrameDescriptor]],
    timestamps: Optional[Sequence[Optional[float]]] = None,
) -> tuple[list[int], list[float]]:
    """Return 1-based split start indices and consecutive similarity scores."""
    count = len(descriptors)
    if count <= 1:
        return [], []
    sims = [pair_similarity(descriptors[i], descriptors[i + 1]) for i in range(count - 1)]
    if count == 2:
        return ([1] if descriptors[0] is not None and descriptors[1] is not None and sims[0] < _TWO_FRAME_SPLIT_THRESHOLD else []), sims
    valid_sims = [sims[i] for i in range(count - 1) if descriptors[i] is not None and descriptors[i + 1] is not None]
    if not valid_sims:
        return [], sims
    arr = np.asarray(valid_sims, dtype=np.float64)
    med, q75 = float(np.median(arr)), float(np.percentile(arr, 75))
    upper = arr[arr >= med]
    mad = max(float(np.median(np.abs(upper - q75))) if upper.size else 0.0, 0.015)
    time_gaps: list[Optional[float]] = [None] * (count - 1)
    med_dt: Optional[float] = None
    if timestamps is not None and len(timestamps) == count:
        positive_dts = []
        for i in range(count - 1):
            if timestamps[i] is not None and timestamps[i + 1] is not None:
                dt = float(timestamps[i + 1]) - float(timestamps[i])
                time_gaps[i] = dt
                if dt > 0.0:
                    positive_dts.append(dt)
        if positive_dts:
            med_dt = float(np.clip(np.median(positive_dts), 0.5, 30.0))
    raw_cuts: list[int] = []
    for i, sim in enumerate(sims):
        if descriptors[i] is None or descriptors[i + 1] is None:
            continue
        drop = q75 - sim
        is_valley = (i == 0 or sim <= sims[i - 1] - 0.05) or (i == count - 2 or sim <= sims[i + 1] - 0.05)
        is_adaptive = sim < _ADAPTIVE_CEILING and drop > max(_MIN_ADAPTIVE_DROP, _MAD_MULTIPLIER * mad) and is_valley
        is_time = (med_dt is not None and time_gaps[i] is not None
                   and time_gaps[i] > max(_TIMESTAMP_MIN_GAP_SECONDS, _TIMESTAMP_GAP_MULTIPLIER * med_dt)
                   and sim < _TIMESTAMP_VISUAL_CEILING and drop > max(_TIMESTAMP_MIN_VISUAL_DROP, 4.0 * mad))
        if sim < _HARD_SPLIT_THRESHOLD or is_adaptive or is_time:
            raw_cuts.append(i + 1)
    if not raw_cuts:
        return [], sims
    cut_set, filtered_cuts, idx = set(raw_cuts), sorted(set(raw_cuts)), 0
    while idx < len(filtered_cuts) - 1:
        c0, c1 = filtered_cuts[idx], filtered_cuts[idx + 1]
        if c1 == c0 + 1 and 0 < c0 < count - 1 and pair_similarity(descriptors[c0 - 1], descriptors[c0 + 1]) >= _GLITCH_NEIGHBOR_SIMILARITY:
            cut_set.discard(c0)
            cut_set.discard(c1)
            idx += 2
            continue
        idx += 1
    return sorted(cut_set), sims

def split_entries_adaptive(
    entries: Sequence, *, descriptors: Optional[Sequence[Optional[FrameDescriptor]]] = None,
    thread_count: int = 0, should_cancel: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[list[list], list[Optional[FrameDescriptor]], list[float]]:
    """Split sorted single-folder entries into focus stacks adaptively."""
    items = list(entries)
    if not items:
        return [], [], []
    if len(items) == 1:
        if progress_callback is not None:
            progress_callback(1, 1)
        return [items], list(descriptors) if descriptors is not None else [None], []
    computed = (list(descriptors) if descriptors is not None and len(descriptors) == len(items)
                else extract_descriptors_parallel(items, thread_count=thread_count,
                                                  should_cancel=should_cancel, progress_callback=progress_callback))
    timestamps = [(item[2] if (not isinstance(item, str) and len(item) > 2) else None) for item in items]
    boundaries, sims = detect_split_boundaries(computed, timestamps=timestamps)
    stacks, start = [], 0
    for cut in boundaries:
        if cut > start:
            stacks.append(items[start:cut])
            start = cut
    if start < len(items):
        stacks.append(items[start:])
    return stacks, computed, sims
